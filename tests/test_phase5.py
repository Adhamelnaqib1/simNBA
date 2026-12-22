"""Tests for simnba.phase5: headline rules, and an end-to-end run on a synthetic league.

The synthetic league covers 2008-09..2023-24 with a planted era shift from 2016-17 (3PA share of
FGA 0.10 -> 0.40, FTA/FGA 0.32 -> 0.24). Season range, worked-example constants and the
rule-change candidates are shrunk by monkeypatching, and ``main`` gets every path explicitly.
"""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from simnba import era_data, era_segments, era_translate, phase5, three_point
from simnba.exposure import COUNT_STATS
from simnba.report_util import fmt
from simnba.stats_util import clustered_se, wilson

N_PLAYERS = 120
HEAVY_PLAYERS = 40  # players 1..40 also play ten high-volume games a season (>= 100 3PA)
SHIFT_YEAR = 2016
EXAMPLE_SEASON = "2010-11"
CANDIDATES = {"2012-13": "placebo", "2016-17": "planted shift"}


# ------------------------------------------------------------------ headline rules


def _translation_summary(gains: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Hand-built summary: ``stat -> (gain vs B1, gain vs B2)``, every SE 1.0."""
    return pd.DataFrame(
        [
            {
                "stat": stat,
                "gain_b1": b1,
                "se_b1": 1.0,
                "gain_b2": b2,
                "se_b2": 1.0,
                "coverage": 0.9,
            }
            for stat, (b1, b2) in gains.items()
        ]
    )


def test_translation_headline_names_every_loss_and_ties_below_1_96_se() -> None:
    summary = _translation_summary({"pts": (3.0, -3.0), "fga": (-1.9, 0.5), "ast": (-2.0, -2.5)})
    text = phase5.translation_headline(summary)
    assert text == "Translation loses to raw carry-over on ast and to pace-only on pts, ast."


def test_translation_headline_says_so_when_nothing_loses() -> None:
    summary = _translation_summary({"pts": (3.0, 0.0)})
    assert phase5.translation_headline(summary) == (
        "Translation loses to neither raw carry-over nor pace-only on any stat."
    )


def test_three_headline_names_losses() -> None:
    row = {"gain_b1": -3.0, "se_b1": 1.0, "gain_ablation": 0.1, "se_ablation": 1.0}
    assert phase5.three_headline(row) == "3-point skill loses to raw carry-over (B1)."
    row = {"gain_b1": 3.0, "se_b1": 1.0, "gain_ablation": -3.0, "se_ablation": 1.0}
    assert phase5.three_headline(row) == "3-point skill loses to the no-FT ablation."
    row = {"gain_b1": 3.0, "se_b1": 1.0, "gain_ablation": 0.0, "se_ablation": 1.0}
    assert phase5.three_headline(row) == (
        "3-point skill loses to neither raw carry-over (B1) nor the no-FT ablation."
    )


def test_check_jumps_rejects_a_disagreeing_jump() -> None:
    z = pd.DataFrame({"f": [0.0, 1.0, 3.0]}, index=["2008-09", "2009-10", "2010-11"])
    good = era_segments.season_jumps(z)
    phase5.check_jumps(good, z, ["2009-10", "2010-11"])
    bad = good.assign(jump=good["jump"] + 1e-9)
    with pytest.raises(RuntimeError, match="2010-11"):
        phase5.check_jumps(bad, z, ["2010-11"])


def test_widening_tables_bin_by_gap_and_distance_tertile() -> None:
    units = pd.DataFrame(
        {
            "gap": [0, 1, 2, 3, 5, 6],
            "distance": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
            "y": [1.0, 1.0, 1.0, 1.0, 9.0, 9.0],
            "lo": [0.0] * 6,
            "hi": [2.0] * 6,
            "sigma": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }
    )
    by_dist, by_gap = phase5.widening_tables(units)
    assert by_dist["bin"].tolist() == ["low", "mid", "high"]
    assert by_dist["n"].tolist() == [2, 2, 2]
    assert by_dist["coverage"].tolist() == [1.0, 1.0, 0.0]
    assert by_dist["mean_sigma"].tolist() == pytest.approx([0.15, 0.35, 0.55])
    # g + 1 = 1 | 2, 3 | 4, 6 | 7
    assert by_gap["bin"].tolist() == ["1", "2-3", "4-6", "7+"]
    assert by_gap["n"].tolist() == [1, 2, 2, 1]


@pytest.mark.parametrize(
    ("upper", "wanted"),
    [
        ((0.96, 0.97, 0.95), "none of the 3 stats"),
        ((0.94, 0.97, 0.95), "1 of 3 stats"),
        ((0.94, 0.93, 0.949), "all 3 stats"),
    ],
)
def test_coverage_clause_counts_stats_whose_wilson_upper_bound_is_below_nominal(
    upper: tuple[float, ...], wanted: str
) -> None:
    summary = pd.DataFrame({"coverage_hi": upper})
    assert phase5.coverage_clause(summary) == (
        f"below the nominal 0.95 for {wanted} (Wilson upper bound < 0.95)"
    )


def _interval_models(distance: dict[str, float]) -> pd.DataFrame:
    return pd.DataFrame({"stat": list(distance), "distance": list(distance.values())})


def _centre_models(rows: list[tuple[str, float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stat": [r[0] for r in rows],
            "intercept": [r[1] for r in rows],
            "slope": [r[2] for r in rows],
        }
    )


def test_centre_sentence_gives_the_fixed_point_range_over_the_stats_with_a_slope_below_one() -> (
    None
):
    # Fixed points Phi(a/(1-b)): pts Phi(0.1/0.3), fga Phi(-0.1/0.2).
    models = _centre_models([("pts", 0.1, 0.7), ("fga", -0.1, 0.8)])
    sentence = phase5.centre_sentence(models)
    assert "run from 0.700 to 0.800" in sentence
    pts, fga = ndtr(0.1 / 0.3), ndtr(-0.1 / 0.2)
    assert f"source rank {fga:.3f} (fga) to {pts:.3f} (pts)" in sentence
    assert "above its fixed point is pulled down" in sentence
    assert "no fixed point" not in sentence


def test_centre_sentence_stays_true_when_a_slope_is_one_or_more() -> None:
    models = _centre_models([("pts", 0.1, 0.7), ("ast", 0.2, 1.05)])
    sentence = phase5.centre_sentence(models)
    assert "run from 0.700 to 1.050" in sentence
    assert "Stats with b ≥ 1 have no such pull: ast." in sentence
    assert f"source rank {ndtr(0.1 / 0.3):.3f} (pts) to {ndtr(0.1 / 0.3):.3f} (pts)" in sentence
    none = phase5.centre_sentence(_centre_models([("ast", 0.2, 1.05)]))
    assert "No stat has b < 1" in none and "fixed point" in none


def test_widening_sentence_names_the_stats_with_a_zero_distance_coefficient() -> None:
    text = phase5.widening_sentence(_interval_models({"fga": 0.0, "ast": 0.1, "pts": 0.0}))
    assert text.startswith("The fitted distance coefficient is exactly 0 for fga, pts: ")
    assert "does not widen with era distance itself" in text
    assert "sigma² split in the translation section" in text
    assert "season gap" not in text
    assert "target minutes equal to source minutes (D6)" in text
    assert "ast" not in text


def test_widening_sentence_handles_none_and_all() -> None:
    none = phase5.widening_sentence(_interval_models({"fga": 0.2, "ast": 0.1}))
    assert none == (
        "The fitted distance coefficient is above 0 for all 2 stats, so each stat's interval "
        "widens with era distance itself."
    )
    every = phase5.widening_sentence(_interval_models({"fga": 0.0, "ast": 0.0}))
    assert every.startswith("The fitted distance coefficient is exactly 0 for all 2 stats: ")
    assert "target minutes equal to source minutes (D6)" in every


def _rise_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """One stat, one pair per distance tertile; sigma² = const + D·distance + h·inv + z²·rank."""
    models = pd.DataFrame(
        {
            "stat": ["a"],
            "const": [0.5],
            "distance": [0.2],
            "inv_minutes": [0.01],
            "rank_sq": [0.1],
        }
    )
    distance = np.array([0.0, 1.0, 2.0])
    z_s = np.array([0.0, 0.0, 1.0])
    min_s = np.array([1000.0, 1000.0, 1000.0])
    min_t = np.array([1000.0, 1000.0, 500.0])
    h = 1000.0 / min_s + 1000.0 / min_t
    sigma = np.sqrt(0.5 + 0.2 * distance + 0.01 * h + 0.1 * z_s**2)
    units = pd.DataFrame(
        {
            "stat": "a",
            "gap": np.array([0, 2, 5]),
            "distance": distance,
            "min_s": min_s,
            "min_t": min_t,
            "z_s": z_s,
            "sigma": sigma,
        }
    )
    return units, models


def test_variance_rise_splits_the_rise_into_terms_that_sum_to_the_total() -> None:
    units, models = _rise_inputs()
    rise = phase5.variance_rise(units, models)
    # High tertile is the last pair, low is the first: distance 2·0.2, minutes (3 - 2)·0.01,
    # rank 0.1·(1² - 0²).
    assert rise["distance"] == pytest.approx(0.4)
    assert rise["minutes"] == pytest.approx(0.01)
    assert rise["stat mix"] == pytest.approx(0.0)
    assert rise["rank"] == pytest.approx(0.1)
    assert rise["total"] == pytest.approx(0.51)
    assert set(rise) == {"distance", "minutes", "stat mix", "rank", "total"}
    parts = rise["distance"] + rise["minutes"] + rise["stat mix"] + rise["rank"]
    assert parts == pytest.approx(rise["total"], abs=1e-12)


def test_rise_sentence_names_the_largest_positive_term() -> None:
    rise = {"distance": 0.3, "minutes": 0.2, "stat mix": 0.0, "rank": 0.0, "total": 0.5}
    assert phase5.rise_sentence(rise) == (
        "Mean sigma² changes by +0.500 from the low to the high era-distance tertile: distance "
        "+0.300, minutes +0.200, stat mix +0.000, rank +0.000. The largest positive term in the "
        "sigma² rise is distance (+0.300)."
    )
    none = {"distance": 0.0, "minutes": -0.2, "stat mix": 0.0, "rank": -0.1, "total": -0.3}
    assert phase5.largest_term_sentence(none) == "No term in the sigma² rise is positive."


def test_three_coverage_distance_splits_large_volume_pairs_by_distance_tertile() -> None:
    # Hand-built units: the synthetic league never reaches 100 target attempts, so the >= 100
    # group is checked here on a frame that has such pairs.
    n = 12
    distance = np.arange(n, dtype=float)
    fg3a_t = np.where(np.arange(n) % 2 == 0, 150.0, 40.0)
    y = np.full(n, 0.35)
    lo = np.where(np.arange(n) % 3 == 0, 0.5, 0.2)  # misses y on every third pair
    hi = np.full(n, 0.5)
    units = pd.DataFrame({"distance": distance, "fg3a_t": fg3a_t, "y": y, "lo": lo, "hi": hi})
    table = phase5.three_coverage_distance(units)
    assert table["group"].unique().tolist() == ["all pairs", "at least 100 target 3PA"]
    all_rows = table[table["group"] == "all pairs"].reset_index(drop=True)
    assert all_rows["n"].tolist() == [4, 4, 4]
    assert all_rows["max_distance"].tolist() == [
        pytest.approx(np.quantile(distance, 1 / 3)),
        pytest.approx(np.quantile(distance, 2 / 3)),
        11.0,
    ]
    large = table[table["group"] != "all pairs"].reset_index(drop=True)
    # Even pairs (150 attempts) fall in tertiles 0-3, 4-7, 8-11: 2, 2 and 2 of them.
    assert large["n"].tolist() == [2, 2, 2]
    covered = (y >= lo) & (y <= hi)
    assert large.loc[0, "coverage"] == pytest.approx(covered[[0, 2]].mean())
    assert large.loc[1, "coverage"] == pytest.approx(covered[[4, 6]].mean())


def test_three_widening_sentence_depends_on_the_fitted_drift() -> None:
    assert phase5.three_widening_sentence(0.0) == (
        "The fitted 3P skill drift is 0, so the 3P interval does not widen with era distance."
    )
    text = phase5.three_widening_sentence(0.00676)
    assert text.startswith("The 3P interval widens with era distance through the fitted skill")
    assert "c3 = 0.00676 per unit era distance" in text


def test_grid_sentence_excludes_non_finite_bic_and_takes_the_best_of_the_rest() -> None:
    grid = pd.DataFrame(
        {
            "k": [2, 3, 4, 5],
            "cov_type": ["full", "tied", "diag", "full"],
            "bic": [9.0, np.inf, 7.5, 8.0],
        }
    )
    assert phase5.grid_sentence(grid) == (
        "Excluded: 1 of 4 grid configurations (non-finite BIC). The best of the rest is K = 4 "
        "(diag)."
    )


def test_large_volume_clause_keeps_pairs_with_at_least_100_target_attempts() -> None:
    units = pd.DataFrame(
        {
            "fg3a_t": [99.0, 100.0, 150.0, 400.0],
            "y": [0.1, 0.2, 0.3, 0.9],
            "lo": [0.0] * 4,
            "hi": [0.5] * 4,
        }
    )
    lo, hi = wilson(2, 3)
    assert phase5.large_volume_clause(units) == (
        f"0.667 [{lo:.3f}, {hi:.3f}] for the 3 pairs with at least 100 target-season 3PA"
    )


# ------------------------------------------------------------------ synthetic league


def _player_logs(rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    # Own generator for the heavy games, so the base league (and every value the tests pin) is
    # the same as before the heavy players were added.
    heavy_rng = np.random.default_rng(11)
    for pid in range(1, N_PLAYERS + 1):
        first = int(rng.integers(2008, 2016))
        length = int(rng.integers(6, 13))
        skill = rng.lognormal(0.0, 0.25, size=6)
        ft_pct = float(np.clip(rng.normal(0.76, 0.07), 0.5, 0.92))
        fg3_pct = float(np.clip(0.35 + 0.4 * (ft_pct - 0.76), 0.2, 0.45))
        for year in range(first, min(first + length, 2024)):
            late = year >= SHIFT_YEAR
            season = f"{year}-{(year + 1) % 100:02d}"
            share = (0.40 if late else 0.10) * rng.normal(1.0, 0.03)
            fta_rate = (0.24 if late else 0.32) * rng.normal(1.0, 0.03)
            team = int(rng.integers(1, 5))
            for game in range(6):
                minutes = float(rng.uniform(15.0, 36.0))
                fga = int(rng.poisson(0.40 * minutes * skill[0] * (1.1 if late else 1.0)))
                fg3a = int(rng.binomial(fga, min(0.9, share * skill[1])))
                fg3m = int(rng.binomial(fg3a, fg3_pct))
                fgm = fg3m + int(rng.binomial(fga - fg3a, 0.49 if late else 0.45))
                fta = int(rng.poisson(fga * fta_rate))
                ftm = int(rng.binomial(fta, ft_pct))
                rows.append(
                    {
                        "season": season,
                        "player_id": pid,
                        "player_name": f"Player {pid}",
                        "team_id": team,
                        "game_id": f"{season}-{team}-{game}",
                        "min": minutes,
                        "fga": fga,
                        "fgm": fgm,
                        "fg3a": fg3a,
                        "fg3m": fg3m,
                        "fta": fta,
                        "ftm": ftm,
                        "ast": int(rng.poisson((0.13 if late else 0.10) * minutes * skill[2])),
                        "oreb": int(rng.poisson((0.02 if late else 0.04) * minutes * skill[3])),
                        "dreb": int(rng.poisson(0.12 * minutes * skill[3])),
                        "tov": int(rng.poisson(0.06 * minutes * skill[4])),
                        "stl": int(rng.poisson(0.03 * minutes * skill[5])),
                        "blk": int(rng.poisson(0.02 * minutes * skill[5])),
                        "pf": int(rng.poisson(0.09 * minutes)),
                        "pts": 2 * fgm + fg3m + ftm,
                    }
                )
                if pid <= HEAVY_PLAYERS:
                    rows.extend(_heavy_games(heavy_rng, season, pid, team, fg3_pct))
    return pd.DataFrame(rows)


def _heavy_games(
    rng: np.random.Generator, season: str, pid: int, team: int, fg3_pct: float
) -> list[dict[str, object]]:
    """Ten 36-minute games with 12 3PA each, so the season reaches 100 attempts.

    Makes are drawn at the player's own 3P% so that the 3P model sees real variation; fixed
    makes would push its concentration to the bound.
    """
    rows: list[dict[str, object]] = []
    for game in range(10):
        fg3m = int(rng.binomial(12, fg3_pct))
        fgm = fg3m + 6
        ftm = int(rng.binomial(4, 0.76))
        rows.append(
            {
                "season": season,
                "player_id": pid,
                "player_name": f"Player {pid}",
                "team_id": team,
                "game_id": f"{season}-{team}-h{game}",
                "min": 36.0,
                "fga": 25,
                "fgm": fgm,
                "fg3a": 12,
                "fg3m": fg3m,
                "fta": 4,
                "ftm": ftm,
                "ast": 3,
                "oreb": 1,
                "dreb": 4,
                "tov": 2,
                "stl": 1,
                "blk": 0,
                "pf": 3,
                "pts": 2 * fgm + fg3m + ftm,
            }
        )
    return rows


def _team_logs(rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for year in range(2008, 2024):
        season = f"{year}-{(year + 1) % 100:02d}"
        for team in range(1, 5):
            for game in range(5):
                rows.append(
                    {
                        "season": season,
                        "team_id": team,
                        "game_id": f"{season}-{team}-{game}",
                        "wl": "W",
                        "min": 240.0,
                        "fga": float(rng.integers(78, 95)),
                        "fta": float(rng.integers(18, 30)),
                        # first season has no offensive rebounds: pace must come out NaN
                        "oreb": np.nan if year == 2008 else float(rng.integers(8, 14)),
                        "tov": float(rng.integers(11, 18)),
                    }
                )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("p5")
    rng = np.random.default_rng(7)
    players, teams = _player_logs(rng), _team_logs(rng)
    db = root / "s.duckdb"
    con = duckdb.connect(str(db))
    for name, frame in (("raw_leaguegamelog__p", players), ("raw_leaguegamelog__t", teams)):
        con.register("frame", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM frame")
        con.unregister("frame")
    con.close()
    phase2 = root / "phase2"
    phase2.mkdir()
    (phase2 / "systems_summary.json").write_text(json.dumps({"possession_coef": 0.38}))
    return {"root": root, "db": db, "phase2": phase2}


def _shrink(mp: pytest.MonkeyPatch) -> None:
    mp.setattr(phase5, "SEASONS_FIRST", "2008-09")
    mp.setattr(phase5, "SEASONS_LAST", "2023-24")
    mp.setattr(phase5, "EXAMPLE_SEASON", EXAMPLE_SEASON)
    mp.setattr(phase5, "EXAMPLE_TEAM", 1)
    mp.setattr(era_segments, "CANDIDATES", CANDIDATES)


def _argv(world: dict[str, Path], out: Path) -> list[str]:
    return [
        "--db", str(world["db"]),
        "--phase2-dir", str(world["phase2"]),
        "--outputs-dir", str(out / "outputs"),
        "--models-dir", str(out / "models"),
        "--report", str(out / "phase5.md"),
        "--n-perm", "50",
        "--n-draws", "200",
    ]  # fmt: skip


@pytest.fixture(scope="module")
def run(world: dict[str, Path]) -> Path:
    out = world["root"] / "run"
    with pytest.MonkeyPatch.context() as mp:
        _shrink(mp)
        assert phase5.main(_argv(world, out)) == 0
    return out


def _read(run: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(run / "outputs" / f"{name}.parquet")


def _json(path: Path) -> dict[str, object]:
    loaded: dict[str, object] = json.loads(path.read_text())
    return loaded


OUTPUT_COLUMNS = {
    "era_features": [
        "season",
        *era_data.FEATURES,
        *(f"cov_{f}" for f in era_data.FEATURES),
        *(f"z_{f}" for f in era_data.FEATURES),
    ],
    "league_pace": ["season", "pace", "n_used", "n_played"],
    "eras": ["season", "era_id", "era_first", "era_last", "era_label", "gmm_label", "max_post"],
    "era_bic": ["k", "cov_type", "bic"],
    "era_jumps": ["season", "jump", "rank", "top_feature", "top_delta"],
    "era_candidates": ["candidate", "change", "jump", "rank", "n_jumps", "nearest_break"],
    "heldout_players": ["player_id"],
    "interval_models": [
        "stat",
        "const",
        "distance",
        "inv_minutes",
        "rank_sq",
        "intercept",
        "slope",
        "q_lo",
        "q_hi",
        "n_pairs",
        "n_cross",
        "mean_e",
        "rho",
    ],
    "translation_units": [
        "stat",
        "player_id",
        "season_s",
        "season_t",
        "z_s",
        "y",
        "pred_model",
        "lo",
    ],
    "translation_coverage_rank": ["bin", "n", "n_players", "coverage", "se", "below", "above"],
    "translation_summary": [
        "stat",
        "n_pairs",
        "n_players",
        "n_excluded_pace",
        "rmse_model",
        "rmse_b1",
        "rmse_b2",
        "gain_b1",
        "se_b1",
        "z_b1",
        "gain_b2",
        "se_b2",
        "z_b2",
        "coverage",
        "coverage_lo",
        "coverage_hi",
    ],
    "translation_coverage_distance": ["bin", "n", "coverage", "coverage_lo", "mean_sigma"],
    "translation_coverage_gap": ["bin", "n", "coverage", "coverage_hi", "mean_sigma"],
    "three_posterior": ["season", "player_id", "alpha", "beta", "median", "lo", "hi"],
    "three_units": [
        "player_id",
        "y",
        "distance",
        "pred_model",
        "pred_ablation",
        "pred_b1",
        "lo",
        "hi",
    ],
    "three_coverage_distance": [
        "group",
        "bin",
        "n",
        "coverage",
        "coverage_lo",
        "coverage_hi",
        "max_distance",
    ],
    "three_summary": [
        "n_pairs",
        "n_players",
        "mse_model",
        "mse_ablation",
        "mse_b1",
        "gain_b1",
        "se_b1",
        "z_b1",
        "gain_ablation",
        "se_ablation",
        "z_ablation",
        "coverage",
        "coverage_lo",
        "coverage_hi",
        "n_b1_fallback",
    ],
    "three_width_rate": ["rate_bin", "n", "mean_width", "median_width"],
    "three_width_era": ["era_id", "n", "mean_width"],
    "example_chi_1995_96": [
        "player_id",
        "player_name",
        "minutes",
        "member",
        "stat",
        "target",
        "source_rate",
        "point",
        "lo",
        "hi",
    ],
}


def test_every_output_and_model_is_written(run: Path) -> None:
    for name, columns in OUTPUT_COLUMNS.items():
        frame = _read(run, name)
        assert set(columns) <= set(frame.columns), name
        assert len(frame), name
    summary = _json(run / "outputs" / "phase5_summary.json")
    for key in (
        "seed git_commit created_at seasons n_players n_heldout heldout_share coef tiers n_perm "
        "n_draws q k cov_type breakpoints ari wall_seconds"
    ).split():
        assert key in summary, key
    assert summary["tiers"] == ["box"]
    assert summary["k"] >= 2  # type: ignore[operator]
    assert "2016-17" in summary["breakpoints"]  # type: ignore[operator]
    keys = {
        "era_model": "features mean sd eigenvalues null_q95 q loadings k cov_type breakpoints "
        "seed n_perm tiers train_seasons git_commit",
        "translation_model": "stats MINUTES_UNIT note seed tiers train_seasons git_commit",
        "three_point": "ft_prior a b kappa x_mean ablation nll n_rows drift seed tiers "
        "train_seasons git_commit",
    }
    for name, wanted in keys.items():
        assert set(wanted.split()) <= set(_json(run / "models" / f"{name}.json")), name


@dataclass(frozen=True)
class _Truth:
    """What the runner should have used, rebuilt from the database without the runner."""

    box: pd.DataFrame
    held: frozenset[int]
    train: frozenset[int]
    eras: dict[str, int]
    z: pd.DataFrame


@pytest.fixture(scope="module")
def truth(run: Path, world: dict[str, Path]) -> _Truth:
    eras = _read(run, "eras")
    con = duckdb.connect(str(world["db"]), read_only=True)
    box = era_data.player_season_box(con, sorted(eras["season"]))
    con.close()
    held = era_data.heldout_players(box["player_id"].unique())
    features = _read(run, "era_features").set_index("season")
    z = features[[f"z_{f}" for f in era_data.FEATURES]]
    z.columns = pd.Index(era_data.FEATURES)
    return _Truth(
        box=box,
        held=held,
        train=frozenset(int(i) for i in box["player_id"]) - held,
        eras=dict(zip(eras["season"], eras["era_id"], strict=True)),
        z=z,
    )


def _interval_model(run: Path, stat: str) -> era_translate.IntervalModel:
    row = _read(run, "interval_models").set_index("stat").loc[stat]
    return era_translate.IntervalModel(
        stat=stat,
        coef={term: float(row[term]) for term in era_translate.VAR_TERMS},
        intercept=float(row["intercept"]),
        slope=float(row["slope"]),
        q_lo=float(row["q_lo"]),
        q_hi=float(row["q_hi"]),
        n_pairs=int(row["n_pairs"]),
        n_cross=int(row["n_cross"]),
        mean_e=float(row["mean_e"]),
        rho=float(row["rho"]),
    )


def test_held_out_players_stay_out_of_every_fit(run: Path, truth: _Truth) -> None:
    assert set(_read(run, "heldout_players")["player_id"]) == truth.held
    box, train = truth.box, truth.train

    # translation: references, interval model and predictions come from training players only
    r = era_translate.rates(box, "pts")
    refs = era_translate.build_refs(r, train)
    errors = era_translate.training_errors(r, refs, train, truth.z)
    fitted = era_translate.fit_interval_model(errors, "pts", truth.eras)
    saved = _interval_model(run, "pts")
    assert saved.n_pairs == fitted.n_pairs
    assert saved.n_cross == fitted.n_cross
    assert saved.coef == pytest.approx(fitted.coef, rel=1e-9, abs=1e-12)
    assert saved.intercept == pytest.approx(fitted.intercept, rel=1e-9, abs=1e-12)
    assert saved.slope == pytest.approx(fitted.slope, rel=1e-9, abs=1e-12)
    assert saved.q_lo == pytest.approx(fitted.q_lo, rel=1e-9)
    assert saved.q_hi == pytest.approx(fitted.q_hi, rel=1e-9)
    units = _read(run, "translation_units")
    units = units[units["stat"] == "pts"]
    source = r.set_index(["season", "player_id"])
    expected = []
    for unit in units.to_dict("records"):
        row = source.loc[(unit["season_s"], unit["player_id"])]
        u = refs[unit["season_s"]].outsider_midrank([row["rate"]], [row["weight"]])
        expected.append(float(refs[unit["season_t"]].quantile(u)[0]))
    assert units["pred_model"].tolist() == pytest.approx(expected, abs=1e-12)

    # 3-point: FT prior, model and width tables
    saved_three = _json(run / "models" / "three_point.json")
    prior = three_point.fit_ft_prior(box, train)
    for season, (mu, kappa) in prior.items():
        entry = saved_three["ft_prior"][season]  # type: ignore[index]
        assert (entry["mu"], entry["kappa"]) == pytest.approx((mu, kappa), rel=1e-9), season
    model = three_point.fit_three_point(box, prior, train)
    assert saved_three["a"] == pytest.approx(model.a, rel=1e-9)
    post_fit = three_point.posterior(box, prior, model)
    drift = three_point.fit_drift(post_fit, model, train, phase5._season_distances(truth.z))
    assert saved_three["drift"]["c"] == pytest.approx(drift.c, rel=1e-9, abs=1e-12)  # type: ignore[index]
    assert saved_three["n_rows"] == int((box["player_id"].isin(train) & (box["fg3a_p"] >= 1)).sum())
    post = _read(run, "three_posterior")
    wide = post[post["player_id"].isin(train) & (post["min_fg3_p"] > 0)]
    for name in ("three_width_rate", "three_width_era"):
        table = _read(run, name)
        assert table["n"].sum() == len(wide), name
        total = (table["n"] * table["mean_width"].fillna(0.0)).sum()
        assert total == pytest.approx((wide["hi"] - wide["lo"]).sum()), name

    assert set(units["player_id"]) <= truth.held
    assert set(_read(run, "three_units")["player_id"]) <= truth.held


def test_ablation_is_the_fit_without_the_ft_covariate(run: Path, truth: _Truth) -> None:
    prior = three_point.fit_ft_prior(truth.box, truth.train)
    refit = three_point.fit_three_point(truth.box, prior, truth.train, use_ft=False)
    saved = _json(run / "models" / "three_point.json")
    ablation: Any = saved["ablation"]
    assert ablation["a"] == pytest.approx(refit.a, rel=1e-9)
    assert ablation["kappa"] == pytest.approx(refit.kappa, rel=1e-9)
    assert saved["b"] != 0.0
    assert ablation["kappa"] != pytest.approx(saved["kappa"], rel=1e-9)


def _by_hand(units: pd.DataFrame, weight: str, other: str) -> tuple[float, float, float, float]:
    """``(mse_model, mse_other, gain, player-clustered CR1 se)``, written out from plan M4."""
    w = units[weight].to_numpy(dtype=float)
    sq_model = (units["pred_model"] - units["y"]).to_numpy(dtype=float) ** 2
    sq_other = (units[other] - units["y"]).to_numpy(dtype=float) ** 2
    mse_model = float((w * sq_model).sum() / w.sum())
    mse_other = float((w * sq_other).sum() / w.sum())
    n = len(units)
    values = n * w * (sq_other - sq_model) / w.sum()
    sums = pd.Series(values - values.mean()).groupby(units["player_id"].to_numpy()).sum()
    g = len(sums)
    se = float(np.sqrt(g / (g - 1) * (sums**2).sum()) / n)
    return mse_model, mse_other, mse_other - mse_model, se


def test_translation_metrics_recomputed_from_the_saved_units(run: Path) -> None:
    units = _read(run, "translation_units")
    for row in _read(run, "translation_summary").to_dict("records"):
        used = units[(units["stat"] == row["stat"]) & units["pred_b2"].notna()]
        for base in ("b1", "b2"):
            mse_model, mse_other, gain, se = _by_hand(used, "weight", f"pred_{base}")
            found = [row[f"{k}_{base}"] for k in ("rmse", "gain", "se", "z")]
            wanted = [np.sqrt(mse_other), gain, se, gain / se]
            assert found == pytest.approx(wanted, rel=1e-9), (row["stat"], base)
            assert row["rmse_model"] == pytest.approx(np.sqrt(mse_model))


def test_three_point_metrics_recomputed_from_the_saved_units(run: Path) -> None:
    units = _read(run, "three_units")
    row = _read(run, "three_summary").to_dict("records")[0]
    for base in ("b1", "ablation"):
        mse_model, mse_other, gain, se = _by_hand(units, "fg3a_t", f"pred_{base}")
        found = [row[f"{k}_{base}"] for k in ("mse", "gain", "se", "z")]
        assert found == pytest.approx([mse_other, gain, se, gain / se], rel=1e-9), base
        assert row["mse_model"] == pytest.approx(mse_model, rel=1e-9)
    n = len(units)
    p = float(((units["y"] >= units["lo"]) & (units["y"] <= units["hi"])).mean())
    z = 1.96
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    assert [row["coverage"], row["coverage_lo"], row["coverage_hi"]] == pytest.approx(
        [p, centre - half, centre + half], abs=1e-4
    )
    assert (row["n_pairs"], row["n_players"]) == (n, units["player_id"].nunique())
    assert row["n_b1_fallback"] == int((units["fg3a_s"] == 0).sum())


def _last_era(run: Path) -> tuple[str, list[str]]:
    eras = _read(run, "eras")
    last = eras[eras["era_id"] == eras["era_id"].max()]
    return str(last["era_label"].iloc[0]), list(last["season"])


def test_worked_example_takes_the_team_s_top_minutes_and_the_last_era(
    run: Path, world: dict[str, Path], truth: _Truth
) -> None:
    con = duckdb.connect(str(world["db"]), read_only=True)
    team = [
        row[0]
        for row in con.execute(
            "SELECT DISTINCT player_id FROM raw_leaguegamelog__p WHERE season = ? AND team_id = 1",
            [EXAMPLE_SEASON],
        ).fetchall()
    ]
    con.close()
    season = truth.box[truth.box["season"] == EXAMPLE_SEASON]
    on_team = season[season["player_id"].isin(team)]
    wanted = set(on_team.nlargest(8, "minutes")["player_id"])
    # the world must be able to tell the right eight from the wrong ones
    assert len(on_team) > 8
    assert wanted != set(on_team.nsmallest(8, "minutes")["player_id"])
    assert wanted != set(season.nlargest(8, "minutes")["player_id"])
    example = _read(run, "example_chi_1995_96")
    assert set(example["player_id"]) == wanted
    assert set(example["target"]) == {"2023-24", _last_era(run)[0]}


def test_worked_example_values_use_training_references(run: Path, truth: _Truth) -> None:
    label, last_seasons = _last_era(run)
    targets = {"2023-24": ["2023-24"], label: last_seasons}
    example = _read(run, "example_chi_1995_96")
    post = _read(run, "three_posterior")
    post = post[post["season"] == EXAMPLE_SEASON].set_index("player_id")
    three_json: Any = _json(run / "models" / "three_point.json")
    a: Any = three_json["a"]
    drift_c = float(three_json["drift"]["c"])
    for stat in COUNT_STATS:
        r = era_translate.rates(truth.box, stat)
        refs = era_translate.build_refs(r, truth.train)
        source = r[r["season"] == EXAMPLE_SEASON].set_index("player_id")
        model = _interval_model(run, stat)
        for target, seasons in targets.items():
            target_ref = era_translate.pooled_ref(r, truth.train, seasons)
            rows = example[(example["stat"] == stat) & (example["target"] == target)]
            for row in rows.to_dict("records"):
                pid = row["player_id"]
                wanted = era_translate.translate_hypothetical(
                    float(source.at[pid, "rate"]),
                    float(source.at[pid, "weight"]),
                    EXAMPLE_SEASON,
                    seasons,
                    refs,
                    target_ref,
                    model,
                    truth.z,
                    member=pid not in truth.held,
                )
                assert [row["point"], row["lo"], row["hi"]] == pytest.approx(
                    list(wanted), abs=1e-12
                ), (stat, target, pid)
    for target, seasons in targets.items():
        a_target = float(np.mean([a[x] for x in seasons]))
        drift_var = drift_c * era_translate.era_distance(truth.z, EXAMPLE_SEASON, seasons)
        rows = example[(example["stat"] == "fg3_pct") & (example["target"] == target)]
        for row in rows.to_dict("records"):
            p = post.loc[row["player_id"]]
            wanted_pct = three_point.translate_interval(
                p["median"], p["lo"], p["hi"], a[EXAMPLE_SEASON], a_target, drift_var
            )
            assert [row["point"], row["lo"], row["hi"]] == pytest.approx(
                list(wanted_pct), abs=1e-12
            ), (target, row["player_id"])


def test_translation_summary_uses_only_pairs_with_a_defined_pace(run: Path) -> None:
    units = _read(run, "translation_units")
    summary = _read(run, "translation_summary").set_index("stat")
    assert summary.index.tolist() == list(COUNT_STATS)
    one = units[units["stat"] == "fg3a"]
    used = one[one["pred_b2"].notna()]
    row = summary.loc["fg3a"]
    assert row["n_excluded_pace"] == len(one) - len(used) > 0
    assert row["n_pairs"] == len(used)
    assert row["n_players"] == used["player_id"].nunique()
    for column, pred in (("rmse_model", "pred_model"), ("rmse_b1", "pred_b1")):
        mse = np.average((used[pred] - used["y"]) ** 2, weights=used["weight"])
        assert row[column] == pytest.approx(np.sqrt(mse))
    inside = (used["y"] >= used["lo"]) & (used["y"] <= used["hi"])
    assert row["coverage"] == pytest.approx(inside.mean())
    n_pooled = _read(run, "translation_coverage_gap")["n"].sum()
    assert n_pooled == summary["n_pairs"].sum()


def test_worked_example_has_every_player_stat_and_target(run: Path) -> None:
    example = _read(run, "example_chi_1995_96")
    assert len(example) == 8 * 12 * 2
    assert example["player_id"].nunique() == 8
    assert set(example["stat"]) == {*COUNT_STATS, "fg3_pct"}
    assert "2023-24" in set(example["target"])
    assert (example["lo"] <= example["point"] + 1e-9).all()
    assert (example["point"] <= example["hi"] + 1e-9).all()


HEADINGS = [
    "## Summary",
    "## Data and tiers",
    "## Eras",
    "## Translation back-test",
    "## 3-point skill",
    "## Worked example: 1995-96 Bulls",
    "## Disclosures",
    "## Provenance",
]
DISCLOSURE_KEYWORDS = [
    "Box (game logs) only",
    "available-case",
    "within-season rank",
    "regression to the mean",
    "age–period–cohort",
    "unverified recall",
    "2024-25 and 2025-26 are not used",
    "two-stage",
    "3PA-vs-FTA",
    "plain BIC",
    "5-fold cross-validation",
]


def test_report_has_every_heading_and_disclosure(run: Path) -> None:
    text = (run / "phase5.md").read_text()
    assert [line for line in text.splitlines() if line.startswith("## ")] == HEADINGS
    disclosures = text.split("## Disclosures")[1].split("## Provenance")[0]
    for keyword in DISCLOSURE_KEYWORDS:
        assert keyword in disclosures, keyword
    assert disclosures.count("\n- ") == 11
    summary = text.split("## Summary")[1].split("## Data and tiers")[0]
    bullets = [line[2:] for line in summary.splitlines() if line.startswith("- ")]
    translation = _read(run, "translation_summary")
    assert bullets[1].startswith(phase5.translation_headline(translation) + " ")
    three = _read(run, "three_summary").to_dict("records")[0]
    assert bullets[2].startswith(phase5.three_headline(three) + " ")


def test_report_says_where_the_intervals_fall_short(run: Path) -> None:
    text = (run / "phase5.md").read_text()
    summary = text.split("## Summary")[1].split("## Data and tiers")[0]
    back_test = text.split("## Translation back-test")[1].split("## 3-point skill")[0]
    translation = _read(run, "translation_summary")
    widening = phase5.widening_sentence(_read(run, "interval_models"))
    assert phase5.coverage_clause(translation) in summary
    assert widening in summary
    assert widening in back_test


def test_report_warns_that_wilson_intervals_are_too_narrow(run: Path) -> None:
    text = (run / "phase5.md").read_text()
    back_test = text.split("## Translation back-test")[1].split("## 3-point skill")[0]
    three_text = text.split("## 3-point skill")[1].split("## Worked example")[0]
    translation = _read(run, "translation_summary")
    pairs, players = translation["n_pairs"].max(), translation["n_players"].max()
    three = _read(run, "three_summary").to_dict("records")[0]
    for section, n_pairs, n_players in (
        (back_test, pairs, players),
        (three_text, three["n_pairs"], three["n_players"]),
    ):
        assert "Wilson treats pairs as independent, but many pairs share a player" in section
        assert f"{n_pairs} pairs from {n_players} players" in section
        assert "too narrow" in section


def test_report_prints_three_point_counts_as_integers(run: Path) -> None:
    text = (run / "phase5.md").read_text()
    row = _read(run, "three_summary").to_dict("records")[0]
    assert f"Back-test: {row['n_pairs']} held-out cross-era pairs, {row['n_players']} " in text
    assert f"n_b1_fallback = {row['n_b1_fallback']} pairs" in text


def test_report_only_is_byte_identical_and_needs_no_database(run: Path, tmp_path: Path) -> None:
    again = tmp_path / "again.md"
    code = phase5.main(
        [
            "--report-only",
            "--outputs-dir",
            str(run / "outputs"),
            "--models-dir",
            str(run / "models"),
            "--report",
            str(again),
            "--db",
            str(tmp_path / "missing.duckdb"),
        ]  # fmt: skip
    )
    assert code == 0
    assert again.read_bytes() == (run / "phase5.md").read_bytes()


def test_a_season_after_2023_24_is_refused(
    world: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shrink(monkeypatch)
    monkeypatch.setattr(phase5, "SEASONS_LAST", "2024-25")
    with pytest.raises(ValueError, match="2024-25"):
        phase5.main(_argv(world, tmp_path))


def test_the_runner_checks_the_candidate_jumps(
    world: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _Checked(Exception):
        pass

    def spy(jumps: pd.DataFrame, z: pd.DataFrame, candidates: dict[str, str]) -> None:
        raise _Checked(sorted(candidates))

    _shrink(monkeypatch)
    monkeypatch.setattr(phase5, "check_jumps", spy)
    with pytest.raises(_Checked, match="2016-17"):
        phase5.main(_argv(world, tmp_path))


def test_k_at_the_grid_edge_stops_the_run(
    world: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shrink(monkeypatch)
    monkeypatch.setattr(era_segments, "K_MAX", 2)
    with pytest.raises(RuntimeError, match="grid edge"):
        phase5.main(_argv(world, tmp_path))


def _sections(run: Path) -> dict[str, str]:
    """Report text split on its ``## `` headings (heading text without the marker)."""
    parts = (run / "phase5.md").read_text().split("\n## ")
    return {part.split("\n", 1)[0].removeprefix("## "): part for part in parts[1:]}


def _used_translation_units(run: Path) -> pd.DataFrame:
    units = _read(run, "translation_units")
    return units[units["pred_b2"].notna()]


def test_summary_carries_the_wilson_caveat_and_the_largest_rise_term(run: Path) -> None:
    summary = _sections(run)["Summary"]
    translation = _read(run, "translation_summary")
    pairs, players = translation["n_pairs"].max(), translation["n_players"].max()
    rise = phase5.variance_rise(_used_translation_units(run), _read(run, "interval_models"))
    assert f"many pairs share a player ({pairs} pairs from {players} players)" in summary
    assert phase5.largest_term_sentence(rise) in summary


def test_translation_section_splits_the_sigma_rise_into_terms_that_sum_to_the_total(
    run: Path,
) -> None:
    rise = phase5.variance_rise(_used_translation_units(run), _read(run, "interval_models"))
    parts = rise["distance"] + rise["minutes"] + rise["stat mix"] + rise["rank"]
    assert parts == pytest.approx(rise["total"], abs=1e-9)
    assert phase5.rise_sentence(rise) in _sections(run)["Translation back-test"]


def test_three_point_section_states_the_drift_and_gives_100_attempt_coverage(
    run: Path,
) -> None:
    section = _sections(run)["3-point skill"]
    summary = _sections(run)["Summary"]
    drift_c = float(_json(run / "models" / "three_point.json")["drift"]["c"])  # type: ignore[index]
    widening = phase5.three_widening_sentence(drift_c)
    assert widening in section
    assert widening in summary
    assert "season-gap" not in widening
    assert phase5.large_volume_clause(_read(run, "three_units")) in section
    assert phase5.large_volume_clause(_read(run, "three_units")) in summary
    assert "100 is a reporting bin only" in section


def _wilson_by_hand(k: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for k successes in n trials, written out from the formula (z = 1.96)."""
    z = 1.96
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def test_three_point_coverage_by_distance_is_recomputed_from_the_saved_units(run: Path) -> None:
    units = _read(run, "three_units")
    table = _read(run, "three_coverage_distance")
    large_label = f"at least {phase5.MIN_TARGET_ATTEMPTS} target 3PA"
    edges = table.loc[table["group"] == "all pairs", "max_distance"].to_numpy()
    d = units["distance"].to_numpy()
    bins = [d <= edges[0], (d > edges[0]) & (d <= edges[1]), d > edges[1]]
    large = units["fg3a_t"].to_numpy() >= phase5.MIN_TARGET_ATTEMPTS
    assert large.sum() >= 20  # the synthetic league must have enough large-volume pairs
    for group, subset in (("all pairs", np.ones(len(units), dtype=bool)), (large_label, large)):
        rows = table[table["group"] == group].to_dict("records")
        assert len(rows) == 3
        assert sum(row["n"] for row in rows) == subset.sum()
        for mask, row in zip(bins, rows, strict=True):
            sub = units[mask & subset]
            k = int(((sub["y"] >= sub["lo"]) & (sub["y"] <= sub["hi"])).sum())
            assert row["n"] == len(sub)
            assert row["coverage"] == pytest.approx(k / len(sub), abs=1e-12)
            lo, hi = _wilson_by_hand(k, len(sub))
            assert row["coverage_lo"] == pytest.approx(lo, abs=1e-9)
            assert row["coverage_hi"] == pytest.approx(hi, abs=1e-9)


def test_three_point_large_volume_clause_is_recomputed_by_hand(run: Path) -> None:
    units = _read(run, "three_units")
    large = units[units["fg3a_t"] >= phase5.MIN_TARGET_ATTEMPTS]
    k = int(((large["y"] >= large["lo"]) & (large["y"] <= large["hi"])).sum())
    lo, hi = _wilson_by_hand(k, len(large))
    assert len(large) >= 20
    assert phase5._covered(large) == pytest.approx((len(large), k / len(large), lo, hi))


def test_three_point_distance_is_the_era_distance_between_the_two_seasons(run: Path) -> None:
    features = _read(run, "era_features").set_index("season")
    z = features[[f"z_{name}" for name in era_data.FEATURES]]
    z.columns = list(era_data.FEATURES)
    units = _read(run, "three_units").drop_duplicates(["season_s", "season_t"])
    assert len(units) > 0
    for row in units.itertuples():
        expected = era_translate.era_distance(z, row.season_s, [row.season_t])
        assert row.distance == pytest.approx(expected, abs=1e-12)


def test_coverage_bins_include_exactly_the_pairs_with_100_target_attempts() -> None:
    fg3a = [99.0, 100.0, 101.0]
    units = pd.DataFrame(
        {
            "distance": [0.1, 0.2, 0.3],
            "fg3a_t": fg3a,
            "y": [0.3, 0.3, 0.3],
            "lo": [0.2, 0.2, 0.2],
            "hi": [0.4, 0.4, 0.4],
        }
    )
    large = phase5.three_coverage_distance(units)
    large = large[large["group"] == f"at least {phase5.MIN_TARGET_ATTEMPTS} target 3PA"]
    assert int(large["n"].sum()) == 2


def test_worked_example_states_the_four_limits(run: Path) -> None:
    section = _sections(run)["Worked example: 1995-96 Bulls"]
    for phrase in (
        "not a forecast that he would shoot that much",
        "Each stat is mapped alone",
        "The box interval has no separate season-gap term",
        "Target minutes are set equal to source minutes (D6)",
        "The 3P% interval is for the player's skill",
        "observed rate",
    ):
        assert phrase in section, phrase


def test_eras_section_counts_the_excluded_bic_configurations(run: Path) -> None:
    assert phase5.grid_sentence(_read(run, "era_bic")) in _sections(run)["Eras"]


def test_disclosure_names_both_hypothetical_settings(run: Path) -> None:
    disclosures = _sections(run)["Disclosures"]
    assert "target minutes equal to source minutes (D6)" in disclosures
    assert "gap 0" not in disclosures


def test_coverage_reading_says_which_way_the_interval_misses_in_either_direction() -> None:
    nominal = phase5.NOMINAL_COVERAGE
    above = phase5.coverage_reading("Pooled", 0.97, 0.955, 0.98)
    assert f"above nominal {nominal}" in above
    assert "because its Wilson lower bound 0.955 is over 0.95" in above
    assert "wider than it needs to be" in above
    below = phase5.coverage_reading("Pooled", 0.91, 0.89, 0.935)
    assert f"below nominal {nominal}" in below
    assert "because its Wilson upper bound 0.935 is under 0.95" in below
    assert "too narrow" in below
    assert "wider" not in below


def test_coverage_reading_decides_from_the_wilson_bounds_not_the_point() -> None:
    # A point above nominal whose lower bound reaches nominal, and a point below nominal whose
    # upper bound does, are both consistent with nominal: the wording must not call them misses.
    above_point = phase5.coverage_reading("Pooled", 0.97, 0.94, 0.985)
    below_point = phase5.coverage_reading("Pooled", 0.91, 0.87, 0.96)
    for text in (above_point, below_point):
        assert "consistent with nominal 0.95" in text
        assert "above nominal" not in text
        assert "below nominal" not in text
    assert "(Wilson 95% [0.940, 0.985])" in above_point


def test_gap_sentence_calls_the_longest_gap_bin_below_nominal_only_when_its_upper_bound_is() -> (
    None
):
    def table(hi: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "bin": ["1", "2-3", "4-6", "7+"],
                "n": [10, 10, 10, 10],
                "coverage": [0.96, 0.96, 0.95, 0.93],
                "coverage_lo": [0.9, 0.9, 0.9, 0.9],
                "coverage_hi": [0.99, 0.99, 0.99, hi],
            }
        )

    below = phase5.gap_sentence(table(0.94))
    assert "(7+ seasons apart) covers 0.930" in below
    assert "which is below nominal because its Wilson upper bound 0.940 is under 0.95" in below
    short = phase5.gap_clause(table(0.94))
    assert "below nominal (Wilson upper bound 0.940)" in short
    not_below = phase5.gap_sentence(table(0.96))
    assert "which is not below nominal because its Wilson upper bound 0.960 is at least 0.95" in (
        not_below
    )
    assert "not below nominal (Wilson upper bound 0.960)" in phase5.gap_clause(table(0.96))


def test_three_point_section_reads_pooled_and_large_volume_coverage_by_direction(
    run: Path,
) -> None:
    section = _sections(run)["3-point skill"]
    three = _read(run, "three_summary").to_dict("records")[0]
    units = _read(run, "three_units")
    large = units[units["fg3a_t"] >= phase5.MIN_TARGET_ATTEMPTS]
    _, large_cov, large_lo, large_hi = phase5._covered(large)
    subject = f"Pairs with at least {phase5.MIN_TARGET_ATTEMPTS} target 3PA (n = {len(large)})"
    assert (
        phase5.coverage_reading(
            "Pooled", three["coverage"], three["coverage_lo"], three["coverage_hi"]
        )
        in section
    )
    assert phase5.coverage_reading(subject, large_cov, large_lo, large_hi) in section


def test_count_clause_appears_only_with_the_box_text(run: Path) -> None:
    text = (run / "phase5.md").read_text()
    clause = "count of stats below nominal may be overstated"
    assert clause in _sections(run)["Summary"]
    assert clause in _sections(run)["Translation back-test"]
    assert clause not in _sections(run)["3-point skill"]
    assert text.count(clause) == 2


def test_back_test_and_summary_give_the_longest_gap_bin(run: Path) -> None:
    by_gap = _read(run, "translation_coverage_gap")
    assert phase5.gap_sentence(by_gap) in _sections(run)["Translation back-test"]
    assert phase5.gap_clause(by_gap) in _sections(run)["Summary"]


def _minutes_pairs(min_t: float, covered: int, missed: int, *, pace: bool = True) -> pd.DataFrame:
    """Back-test pairs at one target-minutes value: ``covered`` inside [-1, 1], the rest outside."""
    n = covered + missed
    y = np.zeros(n)
    y[covered:] = 5.0
    return pd.DataFrame(
        {
            "min_t": np.full(n, min_t),
            "y": y,
            "lo": np.full(n, -1.0),
            "hi": np.full(n, 1.0),
            "pred_b2": np.full(n, 1.0 if pace else np.nan),
        }
    )


def test_minutes_sentence_reads_each_bin_against_nominal_by_its_wilson_bounds() -> None:
    units = pd.concat(
        [
            _minutes_pairs(100.0, covered=8, missed=2),
            _minutes_pairs(250.0, covered=20, missed=0),
            _minutes_pairs(1000.0, covered=5, missed=0),
            _minutes_pairs(1500.0, covered=980, missed=20),
            _minutes_pairs(3000.0, covered=0, missed=5, pace=False),
        ],
        ignore_index=True,
    )
    sentence = phase5.minutes_coverage_sentence(units)
    assert sentence == (
        "Pooled coverage by target minutes: under 250 minutes 0.800 "
        "(Wilson 95% [0.490, 0.943], n = 10, below nominal 0.95); "
        "250 to 1000 minutes 1.000 (Wilson 95% [0.867, 1.000], n = 25, "
        "consistent with nominal 0.95); "
        "over 1000 minutes 0.980 (Wilson 95% [0.969, 0.987], n = 1000, "
        "above nominal 0.95). Reporting bins only; they do not enter the fit."
    )


def test_minutes_sentence_says_when_a_bin_has_no_pairs() -> None:
    sentence = phase5.minutes_coverage_sentence(_minutes_pairs(100.0, covered=3, missed=0))
    assert "250 to 1000 minutes has no pairs" in sentence
    assert "over 1000 minutes has no pairs" in sentence


def test_back_test_section_carries_the_minutes_sentence(run: Path) -> None:
    units = _read(run, "translation_units")
    assert phase5.minutes_coverage_sentence(units) in _sections(run)["Translation back-test"]


def test_worked_example_has_no_gap_term_sentence_and_the_noise_level_sentence(run: Path) -> None:
    section = _sections(run)["Worked example: 1995-96 Bulls"]
    assert "add no width" not in section
    assert "has no separate season-gap term" in section
    assert "probably wide" in section
    assert "ageing and role change between seasons" in section
    assert "rescaling every reference season to the noise of the player's own minutes" in section
    assert "a few-minute season no longer enters at its raw rate" in section
    assert "though its rescaled rate can still set an end" in section


def test_disclosure_four_says_pooled_era_targets_are_not_back_tested(run: Path) -> None:
    disclosures = _sections(run)["Disclosures"]
    bullet = [line for line in disclosures.splitlines() if line.startswith("- ")][3]
    assert "not back-tested" in bullet


def test_disclosure_eleven_names_the_second_look_the_ageing_and_the_ends_method(run: Path) -> None:
    disclosures = _sections(run)["Disclosures"]
    bullet = [line for line in disclosures.splitlines() if line.startswith("- ")][10]
    assert "changed twice" in bullet
    assert "Amendment 2026-12-22b" in bullet
    assert "repeat look, not a fresh test" in bullet
    assert "more than one version of the method" in bullet
    assert "in place of one learned multiplier" in bullet
    assert "prompted by the first held-out result for top-ranked players" in bullet
    assert "second look" not in bullet
    assert "a + b·z_s replaces the source rank" in bullet
    assert "two learned quantiles" in bullet
    assert "fit on both time directions" in bullet
    assert "Ageing is no longer in the centre" in bullet
    assert "misses lean" in bullet
    assert "ageing between seasons" in bullet
    assert "M3c" in bullet
    assert "rescaling every reference season to the noise of the player's own minutes" in bullet
    assert "a few-minute season no longer enters at its raw rate" in bullet


def test_translation_annotation_points_to_the_ends_method(run: Path) -> None:
    assert "ends from M3c" in _sections(run)["Translation back-test"]


def test_largest_term_sentence_ignores_a_negative_term_however_large() -> None:
    rise = {"distance": 0.2, "minutes": -0.5, "stat mix": 0.1, "rank": -0.1, "total": -0.3}
    assert phase5.largest_term_sentence(rise) == (
        "The largest positive term in the sigma² rise is distance (+0.200)."
    )


# ------------------------------------------------------------------ M3d: source-rank coverage


def _rank_units() -> pd.DataFrame:
    """Hand-built pace-defined pairs: source ranks in the low, middle and top bins, plus one NaN."""
    z_s = np.array([-2.0, -0.5, 0.0, 2.0, 2.0, 2.0, 2.0])
    return pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4, 4, 5, 6],
            "z_s": z_s,
            "y": [1.0, 5.0, 9.0, 0.0, 8.0, 12.0, 20.0],
            "lo": [0.5, 4.0, 6.0, 1.0, 1.0, 1.0, 1.0],
            "hi": [2.0, 8.0, 8.0, 9.0, 9.0, 9.0, 9.0],
            "min_s": [900.0, 900.0, 900.0, 1500.0, 1500.0, 1500.0, 500.0],
            "min_t": [900.0, 900.0, 900.0, 1500.0, 1200.0, 1500.0, 1500.0],
            "pred_model": [1.5, 6.0, 7.0, 5.0, 5.0, 5.0, 5.0],
            "pred_b2": [1.0, 1.0, np.nan, 1.0, 1.0, 1.0, 1.0],
        }
    )


def test_rank_coverage_bins_by_source_rank_and_drops_pairs_without_pace() -> None:
    table = phase5.rank_coverage(_rank_units()).set_index("bin")
    assert table.index.tolist() == [
        "< 5%",
        "5–25%",
        "25–75%",
        "75–90%",
        "90–95%",
        "≥ 95%",
        phase5.TOP_LARGE_LABEL,
    ]
    # Player 3 has no pace-only baseline and is dropped; the first row is the low tail.
    assert table.loc["< 5%", "n"] == 1
    assert table.loc["< 5%", "coverage"] == 1.0
    assert table.loc["25–75%", "n"] == 1
    assert table.loc["25–75%", "coverage"] == 1.0  # y 5 inside [4, 8]
    assert table.loc["≥ 95%", "n"] == 4
    assert table.loc["≥ 95%", "n_players"] == 3
    # Top bin, four pairs: y 0 is below [1, 9], y 8 is inside, y 12 and y 20 are above.
    assert table.loc["≥ 95%", "below"] == pytest.approx(1 / 4)
    assert table.loc["≥ 95%", "above"] == pytest.approx(2 / 4)
    assert table.loc["≥ 95%", "coverage"] == pytest.approx(1 / 4)
    # Both seasons over 1000 minutes: the top pairs except player 6, whose min_s is 500.
    assert table.loc[phase5.TOP_LARGE_LABEL, "n"] == 3
    assert table["n"].iloc[:6].sum() == 6


def test_rank_coverage_is_clustered_by_player() -> None:
    units = _rank_units()
    table = phase5.rank_coverage(units).set_index("bin")
    top = units[(units["pred_b2"].notna()) & (units["z_s"] >= 1.645)]
    covered = ((top["y"] >= top["lo"]) & (top["y"] <= top["hi"])).to_numpy(dtype=float)
    expected = clustered_se(covered, top["player_id"].to_numpy())
    assert table.loc["≥ 95%", "se"] == pytest.approx(expected, abs=1e-12)


def test_point_end_count_counts_pairs_with_an_end_at_the_point() -> None:
    units = _rank_units()
    units.loc[0, "lo"] = 1.5  # pred_model 1.5: the lower end sits at the point
    units.loc[1, "hi"] = 6.0  # pred_model 6.0: the upper end sits at the point
    counted, total = phase5.point_end_count(units)
    assert (counted, total) == (2, 6)


def test_rank_reading_reads_in_either_direction() -> None:
    below = {"bin": "≥ 95%", "coverage": 0.928, "se": 0.007}
    above = {"bin": "≥ 95%", "coverage": 0.972, "se": 0.007}
    level = {"bin": "≥ 95%", "coverage": 0.95, "se": 0.01}
    assert phase5.rank_reading(below).endswith("which is below the nominal 0.95.")
    assert phase5.rank_reading(above).endswith("which is above the nominal 0.95.")
    assert phase5.rank_reading(level).endswith("which is consistent with the nominal 0.95.")
    assert "0.928 (player-clustered SE 0.007" in phase5.rank_reading(below)


def _all_inside(units: pd.DataFrame) -> pd.DataFrame:
    out = units.copy()
    out["y"] = (out["lo"] + out["hi"]) / 2.0
    return out


def test_direction_coverage_hand_checked_on_the_rank_units() -> None:
    forward = _rank_units()
    backward = _all_inside(forward)
    table = phase5.direction_coverage(forward, backward)
    assert list(table.columns) == [
        "direction",
        "bin",
        "n",
        "n_players",
        "coverage",
        "se",
        "below",
        "above",
    ]
    fwd = table[table["direction"] == "forward"].set_index("bin")
    # Top bin: four pace-defined pairs from players 4, 4, 5 and 6; only one has y inside [lo, hi].
    assert fwd.loc["≥ 95%", "n"] == 4
    assert fwd.loc["≥ 95%", "n_players"] == 3
    assert fwd.loc["≥ 95%", "coverage"] == pytest.approx(0.25)
    # Full-time: both seasons > 1000 min; player 6 (500 min in the source) is out.
    assert fwd.loc[phase5.TOP_LARGE_LABEL, "n"] == 3
    assert fwd.loc[phase5.TOP_LARGE_LABEL, "coverage"] == pytest.approx(1.0 / 3.0)
    assert fwd.loc["all", "n"] == 6
    bwd = table[table["direction"] == "backward"].set_index("bin")
    assert bwd.loc["≥ 95%", "coverage"] == pytest.approx(1.0)


def test_direction_rows_keep_forward_and_backward_apart() -> None:
    forward = _rank_units()
    backward = _all_inside(forward)
    table = phase5.direction_coverage(forward, backward).set_index(["direction", "bin"])
    assert (
        table.loc[("forward", "≥ 95%"), "coverage"] != table.loc[("backward", "≥ 95%"), "coverage"]
    )


def test_full_time_bin_reads_the_target_minutes_too() -> None:
    units = _rank_units()
    units.loc[4, "min_s"] = 1500.0
    units.loc[4, "min_t"] = 800.0  # source is large, target is not: out of the full-time bin
    table = phase5.direction_coverage(units, units).set_index(["direction", "bin"])
    assert table.loc[("forward", phase5.TOP_LARGE_LABEL), "n"] == 2


def test_bin_edge_at_95_percent_sits_between_adjacent_pairs() -> None:
    edge = float(ndtri(0.95))
    units = _rank_units().iloc[:2].copy()
    units["stat"] = "pts"
    units["z_s"] = [edge + 1e-6, edge - 1e-6]
    units["pred_b2"] = 1.0
    units["lo"], units["hi"] = 0.0, 100.0
    units["y"] = 50.0
    table = phase5.star_stat_coverage(units, units).set_index(["direction", "bin"])
    assert table.loc[("forward", phase5.TOP_RANK_LABEL), "n"] == 1
    units["z_s"] = [float(ndtri(0.945)), float(ndtri(0.955))]
    table = phase5.star_stat_coverage(units, units).set_index(["direction", "bin"])
    assert table.loc[("forward", phase5.TOP_RANK_LABEL), "n"] == 1


def test_star_stat_coverage_is_per_stat_and_top_bin_only() -> None:
    forward = _rank_units()
    forward["stat"] = np.where(forward["player_id"] == 6, "ast", "pts")
    backward = _all_inside(forward)
    table = phase5.star_stat_coverage(forward, backward)
    assert set(table.columns) >= {"direction", "stat", "bin", "coverage", "se", "below", "above"}
    assert set(table["bin"]) == {phase5.TOP_RANK_LABEL}
    fwd = table[(table["direction"] == "forward") & (table["stat"] == "ast")].iloc[0]
    assert fwd["n"] == 1 and fwd["coverage"] == pytest.approx(0.0)  # y = 20 is above hi = 9
    assert len(table) == 4


def test_worst_top_cell_names_the_lowest_coverage_with_its_se_and_n() -> None:
    star = pd.DataFrame(
        {
            "direction": ["forward", "backward", "forward"],
            "stat": ["pts", "fga", "fga"],
            "bin": [phase5.TOP_RANK_LABEL] * 3,
            "n": [40, 30, 20],
            "n_players": [9, 8, 7],
            "coverage": [0.9, 0.86, 0.80],
            "se": [0.02, 0.03, 0.04],
            "below": [0.05, 0.1, 0.1],
            "above": [0.05, 0.04, 0.1],
        }
    )
    sentence = phase5.worst_top_cell_sentence(star)
    assert "fga forward at 0.800" in sentence
    assert "SE 0.040" in sentence and "20 pairs" in sentence and "7 players" in sentence


def test_rank_verdict_says_the_se_is_undefined_when_it_is_nan() -> None:
    row = {"bin": "≥ 95%", "coverage": 0.9, "se": float("nan")}
    assert "undefined" in phase5.rank_verdict(row)
    assert "nominal" not in phase5.rank_verdict(row)


def test_miss_lean_reads_the_side_the_table_shows() -> None:
    assert phase5.miss_lean({"below": 0.04, "above": 0.01}) == "below"
    assert phase5.miss_lean({"below": 0.01, "above": 0.04}) == "above"
    assert phase5.miss_lean({"below": 0.02, "above": 0.02}) == "on neither side"


def test_direction_sentences_say_which_side_each_direction_misses_on() -> None:
    rows = []
    for direction, below, above in (("forward", 0.03, 0.02), ("backward", 0.01, 0.05)):
        for label in ("all", phase5.RANK_BINS[0][0], phase5.TOP_RANK_LABEL, phase5.TOP_LARGE_LABEL):
            rows.append(
                {
                    "direction": direction,
                    "bin": label,
                    "n": 100,
                    "n_players": 50,
                    "coverage": 0.93,
                    "se": 0.01,
                    "below": below,
                    "above": above,
                }
            )
    table = pd.DataFrame(rows)
    star = pd.DataFrame(
        [
            {
                "direction": "forward",
                "stat": "pts",
                "bin": phase5.TOP_RANK_LABEL,
                "n": 100,
                "n_players": 50,
                "coverage": 0.9,
                "se": 0.01,
                "below": 0.05,
                "above": 0.05,
            }
        ]
    )
    text = phase5.direction_sentences(table, star)
    assert "Over all pace-defined forward pairs, misses lean below" in text
    assert "Over all pace-defined backward pairs, misses lean above" in text
    assert "The weakest top-5% cell is pts forward at 0.900" in text


def test_report_says_the_point_keeps_the_rank_and_names_no_q95(run: Path) -> None:
    text = (run / "phase5.md").read_text()
    assert "q95" not in text
    back_test = _sections(run)["Translation back-test"]
    assert "keeps the player's rank" in back_test
    assert "moves each source rank toward its fixed point" in back_test


def test_report_back_test_has_the_rank_table_and_the_top_bin_sentence(run: Path) -> None:
    back_test = _sections(run)["Translation back-test"]
    table = _read(run, "translation_coverage_rank")
    top = table.loc[table["bin"] == "≥ 95%"].iloc[0].to_dict()
    assert phase5.rank_reading(top) in back_test
    assert phase5.rank_clause(top) in _sections(run)["Summary"]
    counted, total = phase5.point_end_count(_read(run, "translation_units"))
    assert f"Held-out stat-pairs with an end equal to the point: {counted} of {total} " in back_test


def _rendered_rows(text: str, header_start: str) -> list[list[str]]:
    """Cells of the markdown table whose header line starts with ``header_start``, as strings."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header_start))
    rows: list[list[str]] = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return rows


def test_rendered_coefficient_table_prints_each_term_in_its_own_column(run: Path) -> None:
    rows = {
        r[0]: r for r in _rendered_rows(_sections(run)["Translation back-test"], "| stat | const")
    }
    models = _read(run, "interval_models").set_index("stat")
    assert set(rows) == set(models.index)
    for stat, m in models.iterrows():
        expected = [
            fmt(m["const"], ".4f"),
            fmt(m["distance"], ".4f"),
            fmt(m["inv_minutes"], ".4f"),
            fmt(m["rank_sq"], ".4f"),
            fmt(m["intercept"], ".4f"),
            fmt(m["slope"], ".4f"),
            fmt(m["q_lo"], ".3f"),
            fmt(m["q_hi"], ".3f"),
            str(int(m["n_pairs"])),
            str(int(m["n_cross"])),
            fmt(m["mean_e"]),
            fmt(m["rho"]),
        ]
        assert rows[stat][1:] == expected, stat


def test_translation_model_json_quantiles_and_line_match_the_saved_table(run: Path) -> None:
    stats = _json(run / "models" / "translation_model.json")["stats"]
    assert isinstance(stats, dict)
    for stat, m in _read(run, "interval_models").set_index("stat").iterrows():
        assert stats[stat]["q_lo"] == pytest.approx(float(m["q_lo"]))
        assert stats[stat]["q_hi"] == pytest.approx(float(m["q_hi"]))
        assert stats[stat]["intercept"] == pytest.approx(float(m["intercept"]))
        assert stats[stat]["slope"] == pytest.approx(float(m["slope"]))


def _printed_coverage(text: str, header_start: str, table: pd.DataFrame, keys: list[str]) -> None:
    """Every printed row matches the saved row with the same keys, value by value."""
    rows = _rendered_rows(text, header_start)
    assert len(rows) == len(table)
    for printed, (_, saved) in zip(rows, table.iterrows(), strict=True):
        assert [str(saved[k]) for k in keys] == printed[: len(keys)]
        expected = [
            str(int(saved["n"])),
            str(int(saved["n_players"])),
            fmt(saved["coverage"]),
            fmt(saved["se"]),
            fmt(saved["below"]),
            fmt(saved["above"]),
        ]
        assert printed[len(keys) :] == expected


def test_printed_rank_table_matches_the_saved_coverage_below_and_above(run: Path) -> None:
    table = _read(run, "translation_coverage_rank")
    _printed_coverage(
        _sections(run)["Translation back-test"],
        "| source rank |",
        table,
        ["bin"],
    )


def test_printed_direction_and_star_tables_match_the_saved_tables(run: Path) -> None:
    text = _sections(run)["Translation back-test"]
    direction = _read(run, "translation_coverage_direction")
    rows = _rendered_rows(text, "| direction | bin |")
    assert [r[:2] for r in rows] == [
        [d, b] for d, b in zip(direction["direction"], direction["bin"], strict=True)
    ]
    _printed_coverage(text, "| direction | bin |", direction, ["direction", "bin"])
    star = _read(run, "translation_coverage_star_stat")
    _printed_coverage(text, "| direction | stat |", star, ["direction", "stat"])


def test_printed_centre_sentence_gives_the_slope_range_in_order(run: Path) -> None:
    slopes = _read(run, "interval_models")["slope"]
    text = _sections(run)["Translation back-test"]
    assert (
        f"run from {fmt(float(slopes.min()), '.3f')} to {fmt(float(slopes.max()), '.3f')}" in text
    )


def test_forward_top_bin_in_the_direction_table_is_the_forward_units_coverage(run: Path) -> None:
    units = _used_translation_units(run)
    rank = ndtr(units["z_s"].to_numpy(dtype=np.float64))
    top = rank >= 0.95
    inside = (units["y"] >= units["lo"]) & (units["y"] <= units["hi"])
    table = _read(run, "translation_coverage_direction").set_index(["direction", "bin"])
    assert table.loc[("forward", phase5.TOP_RANK_LABEL), "n"] == int(top.sum())
    assert table.loc[("forward", phase5.TOP_RANK_LABEL), "coverage"] == pytest.approx(
        float(inside[top].mean())
    )
    large = top & (units["min_s"] > 1000.0).to_numpy() & (units["min_t"] > 1000.0).to_numpy()
    assert table.loc[("forward", phase5.TOP_LARGE_LABEL), "n"] == int(large.sum())


def test_summary_names_top_coverage_in_both_directions_and_the_weakest_stat(run: Path) -> None:
    table = _read(run, "translation_coverage_direction").set_index(["direction", "bin"])
    star = _read(run, "translation_coverage_star_stat")
    worst = star.loc[star["coverage"].idxmin()]
    summary = _sections(run)["Summary"]
    fwd = fmt(table.loc[("forward", phase5.TOP_RANK_LABEL), "coverage"])
    bwd = fmt(table.loc[("backward", phase5.TOP_RANK_LABEL), "coverage"])
    assert f"Top-5% coverage is {fwd} forward and {bwd} backward" in summary
    assert f"the weakest top-5% stat is {worst['stat']} ({worst['direction']}, " in summary


def test_translation_model_json_carries_the_m3d_terms(run: Path) -> None:
    model = _json(run / "models" / "translation_model.json")
    stats = model["stats"]
    assert isinstance(stats, dict)
    first = stats["pts"]
    assert set(first) == {
        "coef",
        "intercept",
        "slope",
        "q_lo",
        "q_hi",
        "n_pairs",
        "n_cross",
        "mean_e",
        "rho",
    }
    assert set(first["coef"]) == set(era_translate.VAR_TERMS)
    assert "q95" not in first


# ------------------------------------------------------------------ direction and rendered text


def test_saved_direction_tables_come_from_units_in_the_named_time_direction(
    run: Path, truth: _Truth
) -> None:
    # Rebuilt from the saved models: swapping the two directions, or using one twice, fails here.
    saved = _read(run, "translation_units")
    assert (saved["season_s"] < saved["season_t"]).all()
    pace = _read(run, "league_pace").set_index("season")["pace"]
    parts: dict[bool, list[pd.DataFrame]] = {False: [], True: []}
    for stat in COUNT_STATS:
        r = era_translate.rates(truth.box, stat)
        refs = era_translate.build_refs(r, truth.train)
        model = _interval_model(run, stat)
        for reverse, bucket in parts.items():
            bucket.append(
                era_translate.backtest_units(
                    r, refs, truth.held, truth.eras, truth.z, pace, model, stat, reverse=reverse
                )
            )
    forward, backward = (pd.concat(parts[k], ignore_index=True) for k in (False, True))
    assert (backward["season_s"] > backward["season_t"]).all()
    for name, table in (
        ("translation_coverage_direction", phase5.direction_coverage(forward, backward)),
        ("translation_coverage_star_stat", phase5.star_stat_coverage(forward, backward)),
    ):
        pd.testing.assert_frame_equal(_read(run, name), table, check_dtype=False)


def test_star_stat_coverage_keeps_the_two_directions_apart() -> None:
    forward = _rank_units().assign(stat="pts")
    table = phase5.star_stat_coverage(forward, _all_inside(forward)).set_index("direction")
    assert table.loc["forward", "coverage"] == pytest.approx(0.25)
    assert table.loc["backward", "coverage"] == pytest.approx(1.0)
    # A top-ranked pair without a pace-only baseline is dropped, as in every other table.
    forward.loc[3, "pred_b2"] = np.nan
    assert phase5.star_stat_coverage(forward, forward)["n"].tolist() == [3, 3]


def test_rank_bins_leave_no_gap_and_full_time_reads_both_minutes() -> None:
    ranks = [0.049, 0.051, 0.249, 0.251, 0.749, 0.751, 0.899, 0.901, 0.949, 0.951]
    units = pd.DataFrame(
        {
            "player_id": range(len(ranks)),
            "z_s": ndtri(np.array(ranks)),
            "y": 1.0,
            "lo": 0.0,
            "hi": 2.0,
            "min_s": 1500.0,
            "min_t": 800.0,
            "pred_b2": 1.0,
        }
    )
    n = phase5.rank_coverage(units).set_index("bin")["n"]
    assert n.tolist() == [1, 2, 2, 2, 2, 1, 0]
    direction = phase5.direction_coverage(units, units).set_index(["direction", "bin"])["n"]
    assert direction.loc[("forward", "< 5%")] == 1


def _distinct_direction_table() -> pd.DataFrame:
    """Eight cells with a different value everywhere, so that a wrong cell shows."""
    labels = ("all", "< 5%", phase5.TOP_RANK_LABEL, phase5.TOP_LARGE_LABEL)
    rows = [
        {
            "direction": direction,
            "bin": label,
            "n": 100 + 10 * i + j,
            "n_players": 50,
            "coverage": 0.80 + 0.04 * i + 0.01 * j,
            "se": 0.011 + 0.004 * i + 0.001 * j,
            "below": (0.03 if i == 0 else 0.01) + 0.001 * j,
            "above": (0.01 if i == 0 else 0.03) + 0.002 * j,
        }
        for i, direction in enumerate(("forward", "backward"))
        for j, label in enumerate(labels)
    ]
    return pd.DataFrame(rows)


def test_direction_sentences_read_the_cell_they_name() -> None:
    table = _distinct_direction_table()
    star = table[table["bin"] == phase5.TOP_RANK_LABEL].assign(stat="pts")
    text = phase5.direction_sentences(table, star)
    cells = table.set_index(["direction", "bin"])
    for direction in ("forward", "backward"):
        for label, name in (
            ("< 5%", "Bottom-5% source ranks"),
            (phase5.TOP_LARGE_LABEL, "Full-time top-5% stars (both seasons > 1000 min)"),
        ):
            c = cells.loc[(direction, label)]
            assert (
                f"{name} ({direction}) cover {fmt(c['coverage'])} (player-clustered SE "
                f"{fmt(c['se'])}, n {int(c['n'])} pairs)"
            ) in text
            assert f"under lo and over hi are {fmt(c['below'])} and {fmt(c['above'])}." in text


def test_disclosure_eleven_reads_each_direction_from_its_own_row(run: Path, tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    shutil.copytree(run / "outputs", out)
    _distinct_direction_table().to_parquet(out / "translation_coverage_direction.parquet")
    text = phase5.render_report(out, run / "models")
    assert "Over all pace-defined forward pairs, misses lean below." in text
    assert "Over all pace-defined backward pairs, misses lean above." in text


def test_translation_model_json_coefficients_match_the_saved_table(run: Path) -> None:
    stats = _json(run / "models" / "translation_model.json")["stats"]
    assert isinstance(stats, dict)
    for stat, m in _read(run, "interval_models").set_index("stat").iterrows():
        for term in era_translate.VAR_TERMS:
            assert stats[stat]["coef"][term] == pytest.approx(float(m[term]), abs=1e-12)


def test_rank_reading_is_a_sentence_when_the_se_is_undefined() -> None:
    row = {"bin": "≥ 95%", "coverage": 0.2, "se": float("nan")}
    assert phase5.rank_reading(row) == (
        "Top-5% source ranks (≥ 95%) cover 0.200; the SE is undefined, so there is no verdict."
    )


def test_counts_words_each_outcome_once_and_prints_loses() -> None:
    # a win, a tie and a loss on the 1.96 SE band; the report prints "loses", not "loses to"
    pairs = [(0.5, 0.1), (0.1, 0.1), (-0.5, 0.1)]
    assert phase5._counts(pairs) == "beats 1, ties 1, loses 1"
