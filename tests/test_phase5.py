"""Tests for simnba.phase5: headline rules, and an end-to-end run on a synthetic league.

The synthetic league covers 2008-09..2023-24 with a planted era shift from 2016-17 (3PA share of
FGA 0.10 -> 0.40, FTA/FGA 0.32 -> 0.24). Season range, worked-example constants and the
rule-change candidates are shrunk by monkeypatching, and ``main`` gets every path explicitly.
"""

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba import era_data, era_segments, phase5
from simnba.exposure import COUNT_STATS

N_PLAYERS = 120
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


# ------------------------------------------------------------------ synthetic league


def _player_logs(rng: np.random.Generator) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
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
    return pd.DataFrame(rows)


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
        "gap",
        "distance",
        "inv_minutes",
        "n_pairs",
        "mean_e",
        "rho",
    ],
    "translation_units": ["stat", "player_id", "season_s", "season_t", "y", "pred_model", "lo"],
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
    "three_units": ["player_id", "y", "pred_model", "pred_ablation", "pred_b1", "lo", "hi"],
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
        "translation_model": "stats Z95 MINUTES_UNIT note seed tiers train_seasons git_commit",
        "three_point": "ft_prior a b kappa x_mean ablation nll n_rows seed tiers train_seasons "
        "git_commit",
    }
    for name, wanted in keys.items():
        assert set(wanted.split()) <= set(_json(run / "models" / f"{name}.json")), name


def test_held_out_players_stay_out_of_every_fit(run: Path, world: dict[str, Path]) -> None:
    held = set(_read(run, "heldout_players")["player_id"])
    con = duckdb.connect(str(world["db"]), read_only=True)
    box = era_data.player_season_box(con, sorted(_read(run, "eras")["season"]))
    con.close()
    assert held == era_data.heldout_players(box["player_id"].unique())
    train = box[~box["player_id"].isin(held)]
    assert _json(run / "models" / "three_point.json")["n_rows"] == int((train["fg3a_p"] >= 1).sum())
    per_player = train[train["min_pts"] > 0].groupby("player_id").size()
    n_pairs = _read(run, "interval_models").set_index("stat").loc["pts", "n_pairs"]
    assert n_pairs == int((per_player * (per_player - 1) // 2).sum())
    assert set(_read(run, "translation_units")["player_id"]) <= held
    assert set(_read(run, "three_units")["player_id"]) <= held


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
]


def test_report_has_every_heading_and_disclosure(run: Path) -> None:
    text = (run / "phase5.md").read_text()
    assert [line for line in text.splitlines() if line.startswith("## ")] == HEADINGS
    disclosures = text.split("## Disclosures")[1].split("## Provenance")[0]
    for keyword in DISCLOSURE_KEYWORDS:
        assert keyword in disclosures, keyword
    assert disclosures.count("\n- ") == 10
    summary = text.split("## Summary")[1].split("## Data and tiers")[0]
    assert phase5.translation_headline(_read(run, "translation_summary")) in summary
    assert phase5.three_headline(_read(run, "three_summary").iloc[0].to_dict()) in summary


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


def test_k_at_the_grid_edge_stops_the_run(
    world: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _shrink(monkeypatch)
    monkeypatch.setattr(era_segments, "K_MAX", 2)
    with pytest.raises(RuntimeError, match="grid edge"):
        phase5.main(_argv(world, tmp_path))
