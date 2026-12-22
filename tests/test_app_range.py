"""Tests for the learned miss behind the team ranges (M7). Synthetic data only, offline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import norm
from test_rapm import make_stints, make_truth

from simnba.app_model import fit_app_rapm
from simnba.app_range import (
    TeamDraws,
    backtest_origin,
    backtest_rows,
    centre_errors,
    change_band_means,
    change_miss,
    change_pairs,
    coverage,
    mixture_ends,
    range_ends,
    require_learning_seasons,
    run_backtest,
    team_draws,
    team_miss,
)
from simnba.projection import oncourt_shares, project_teams, team_ratings

LAM = 1e3
RATINGS = ("ortg", "drtg", "net")
BASE = 100.0


def _stints(seasons: tuple[str, ...], n_games: int = 150) -> pd.DataFrame:
    truth = make_truth()
    return pd.concat(
        [
            make_stints(truth, seed=k, n_games=n_games, season=s, game_prefix=s)
            for k, s in enumerate(seasons)
        ],
        ignore_index=True,
    )


def _write_world(processed: Path, stints: pd.DataFrame) -> Path:
    """Write stints in the derived layout ``read_stints`` reads, one file per season."""
    for season, frame in stints.groupby("season"):
        path = processed / "derived" / "stints" / f"season={season}" / "data.parquet"
        path.parent.mkdir(parents=True)
        frame.drop(columns=["season"]).to_parquet(path, index=False)
    return processed


def _level_rows(
    seed: int, n: int, miss_sd: float, noise_sd: float, draw_sd: float, b: int = 100
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Synthetic team-seasons whose true error is a draw from the mixture plus planted miss.

    The true error for each team is one of its own bootstrap draws plus N(0, noise^2 + miss^2),
    so the mixture the app builds is the right distribution by construction.
    """
    rng = np.random.default_rng(seed)
    keys = pd.DataFrame({"season": "2011-12", "team_id": np.arange(n)})
    draws = {r: BASE + rng.normal(0.0, draw_sd, (n, b)) for r in RATINGS}
    proj = TeamDraws(keys=keys, hat={r: np.full(n, BASE) for r in RATINGS}, draws=draws)
    actual = keys.copy()
    for r in RATINGS:
        pick = rng.integers(0, b, n)
        dev = draws[r][np.arange(n), pick] - BASE
        actual[r] = BASE + dev + rng.normal(0.0, np.hypot(noise_sd, miss_sd), n)
    rows, row_draws = backtest_rows(
        "2010-11", "2011-12", proj, actual, {r: noise_sd for r in RATINGS}
    )
    return centre_errors(rows), row_draws


def _ends(rows: pd.DataFrame, draws: dict[str, np.ndarray], rating: str, miss: float) -> tuple:
    """Ranges on the error scale: mixture of draw deviations with sd sqrt(noise^2 + miss^2)."""
    dev = draws[rating] - rows[f"proj_{rating}"].to_numpy()[:, None]
    sd = np.sqrt(rows[f"noise_var_{rating}"].to_numpy() + miss**2)
    return mixture_ends(dev, sd)


def _pairs_world(n_teams: int, n_seasons: int = 2) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Rows and shares for one origin with two target seasons per team (team t -> id t)."""
    seasons = ["2011-12", "2012-13"][:n_seasons]
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": [s for _ in range(n_teams) for s in seasons],
            "team_id": [t for t in range(n_teams) for _ in seasons],
        }
    )
    for r in RATINGS:
        rows[f"e_{r}"] = 0.0
        rows[f"noise_var_{r}"] = 1.0
    return rows, pd.DataFrame()


def _share_rows(season: str, team: int, shares: dict[int, float]) -> list[dict[str, object]]:
    return [
        {
            "season": season,
            "team_id": team,
            "player_id": p,
            "share_o": v,
            "share_d": v,
        }
        for p, v in shares.items()
    ]


# --- projection: the draws reproduce project_teams --------------------------------------


def _fitted() -> tuple[pd.DataFrame, object]:
    stints = _stints(("2010-11", "2011-12"))
    return stints, fit_app_rapm(stints, LAM, B=6, seed=42)


def test_team_draws_match_project_teams_point_and_zero_noise() -> None:
    stints, fit = _fitted()
    season = "2011-12"
    shares = oncourt_shares(stints[stints["season"] == season])
    players = [int(p) for p in fit.table["player_id"]]
    args = (shares, fit.table, fit.level[season], fit.home[season], fit.draws_o, fit.draws_d)
    proj = project_teams(*args, players, dict.fromkeys(RATINGS, 0.0), seed=42)
    mine = team_draws(*args, players)
    assert list(mine.keys["team_id"]) == list(proj["team_id"])
    for r in RATINGS:
        np.testing.assert_allclose(mine.hat[r], proj[f"{r}_hat"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            np.percentile(mine.draws[r], 2.5, axis=1), proj[f"{r}_lo"], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            np.percentile(mine.draws[r], 97.5, axis=1), proj[f"{r}_hi"], rtol=0, atol=1e-10
        )


def test_nan_draw_uses_the_point_estimate_as_project_teams_does() -> None:
    stints, fit = _fitted()
    season = "2011-12"
    shares = oncourt_shares(stints[stints["season"] == season])
    players = [int(p) for p in fit.table["player_id"]]
    args = (shares, fit.table, fit.level[season], fit.home[season])
    holed = fit.draws_o.copy()
    holed[0, 0] = np.nan
    filled = fit.draws_o.copy()
    filled[0, 0] = fit.table["o_rapm"].iloc[0]
    a = team_draws(*args, holed, fit.draws_d, players)
    b = team_draws(*args, filled, fit.draws_d, players)
    for r in RATINGS:
        assert np.isfinite(a.draws[r]).all()
        np.testing.assert_allclose(a.draws[r], b.draws[r], rtol=0, atol=1e-12)


def test_backtest_rows_projection_equals_project_teams_and_draw_variance_is_direct() -> None:
    stints, fit = _fitted()
    season = "2011-12"
    target = stints[stints["season"] == season]
    shares = oncourt_shares(target)
    players = [int(p) for p in fit.table["player_id"]]
    level, home = fit.level[season], fit.home[season]
    noise = {"ortg": 1.1, "drtg": 1.2, "net": 1.5}
    proj = team_draws(shares, fit.table, level, home, fit.draws_o, fit.draws_d, players)
    actual = team_ratings(target)
    rows, draws = backtest_rows("2010-11", season, proj, actual, noise)
    point = project_teams(
        shares, fit.table, level, home, fit.draws_o, fit.draws_d, players, noise, seed=42
    )
    merged = rows.merge(point, on=["season", "team_id"], suffixes=("", "_pt"))
    assert len(merged) == len(rows) == len(point)
    for r in RATINGS:
        np.testing.assert_allclose(merged[f"proj_{r}"], merged[f"{r}_hat"], atol=1e-10)
        np.testing.assert_allclose(merged[f"noise_var_{r}"], noise[r] ** 2)
        np.testing.assert_allclose(
            merged[f"draw_var_{r}"], np.var(draws[r], axis=1, ddof=1), rtol=1e-12
        )
    assert (rows["origin"] == "2010-11").all()


def test_backtest_rows_refuses_a_team_with_no_actual_rating() -> None:
    keys = pd.DataFrame({"season": ["2011-12", "2011-12"], "team_id": [1, 2]})
    proj = TeamDraws(
        keys=keys,
        hat={r: np.zeros(2) for r in RATINGS},
        draws={r: np.zeros((2, 3)) for r in RATINGS},
    )
    actual = pd.DataFrame({"season": ["2011-12"], "team_id": [1], **dict.fromkeys(RATINGS, 0.0)})
    with pytest.raises(ValueError, match="no actual rating"):
        backtest_rows("2010-11", "2011-12", proj, actual, dict.fromkeys(RATINGS, 1.0))


# --- errors and the team miss -----------------------------------------------------------


def test_centre_errors_removes_the_origin_season_mean_for_ortg_and_drtg_only() -> None:
    rows, _ = _level_rows(seed=3, n=50, miss_sd=0.0, noise_sd=1.0, draw_sd=1.0)
    raw_net = rows["actual_net"] - rows["proj_net"]
    raw_ortg = rows["actual_ortg"] - rows["proj_ortg"]
    out = centre_errors(rows)
    assert abs(out["e_ortg"].mean()) < 1e-12
    assert abs(out["e_drtg"].mean()) < 1e-12
    np.testing.assert_allclose(out["e_net"], raw_net)
    np.testing.assert_allclose(out["e_ortg"], raw_ortg - raw_ortg.mean())


def test_team_miss_recovers_a_planted_team_miss_of_3() -> None:
    # Tolerance 0.2: SE of mean(e^2) is sqrt(2)*v/sqrt(N) with v ~ 11.4, N = 3000, so SE of
    # miss^2 ~ 0.30 and SE of miss ~ 0.05; 0.2 is about 4 SE. Centring on 200 teams a season
    # biases miss^2 down by v/200 ~ 0.06, i.e. miss by ~0.01.
    rows, _ = _level_rows(seed=11, n=3000, miss_sd=3.0, noise_sd=1.2, draw_sd=1.0)
    miss = team_miss(rows)
    for r in RATINGS:
        assert abs(miss[r] - 3.0) < 0.2, (r, miss[r])


def test_team_miss_is_near_zero_when_none_is_planted_and_never_negative() -> None:
    # N = 30000: SE of miss^2 ~ sqrt(2)*11.4/sqrt(30000) ~ 0.09, so a sd above 0.6 (miss^2
    # about 0.36, four SE) would need an unlucky draw.
    rows, _ = _level_rows(seed=12, n=30000, miss_sd=0.0, noise_sd=1.2, draw_sd=1.0)
    miss = team_miss(rows)
    for r in RATINGS:
        assert 0.0 <= miss[r] < 0.6, (r, miss[r])


def test_team_miss_is_exactly_zero_when_the_errors_are_smaller_than_the_draws_and_noise() -> None:
    rows, _ = _level_rows(seed=13, n=500, miss_sd=0.0, noise_sd=1.2, draw_sd=1.0)
    rows[[f"e_{r}" for r in RATINGS]] = 0.0  # every error zero: mean(e^2 - draw - noise) < 0
    miss = team_miss(rows)
    assert miss == {r: 0.0 for r in RATINGS}


# --- the change miss --------------------------------------------------------------------


def _planted_pairs(seed: int, n: int, slope: float, noise_var: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.0, 2.0, n)
    de = rng.normal(0.0, np.sqrt(noise_var + slope * c))
    return pd.DataFrame(
        {
            "rating": "net",
            "origin": "2010-11",
            "team_id": rng.integers(0, 30, n),
            "season_a": "2011-12",
            "season_b": "2012-13",
            "de": de,
            "C": c,
            "noise_var": noise_var,
        }
    )


def test_change_miss_recovers_a_planted_per_share_miss_of_2() -> None:
    # slope = 4 gives sd 2. The fit reports its own clustered SE, and the estimate must sit
    # within 4 of those SEs (about 0.3 at N = 3000, so sd within about 0.3 of 2).
    out = change_miss(_planted_pairs(seed=21, n=3000, slope=4.0, noise_var=2.5))["net"]
    assert abs(out["slope"] - 4.0) < 4 * out["se_slope"], out
    assert abs(out["sd"] - 2.0) < 0.3, out


def test_change_miss_is_near_zero_with_no_planted_miss_and_never_negative_variance() -> None:
    # N = 30000: SE of the slope ~ 0.1, so sd = sqrt(slope) stays below 0.6 (slope 0.36).
    out = change_miss(_planted_pairs(seed=22, n=30000, slope=0.0, noise_var=2.5))["net"]
    assert 0.0 <= out["sd"] < 0.6, out
    flipped = change_miss(_planted_pairs(seed=23, n=3000, slope=0.0, noise_var=40.0))["net"]
    assert flipped["sd"] == 0.0
    assert flipped["slope"] < 0.0


# --- pairs and the share distance C -----------------------------------------------------


def test_c_for_one_full_time_player_replaced_is_two_and_for_no_change_is_zero() -> None:
    rows, _ = _pairs_world(n_teams=2)
    shares_frame = pd.DataFrame(
        _share_rows("2011-12", 0, {1: 1.0, 2: 0.0})
        + _share_rows("2012-13", 0, {1: 0.0, 2: 1.0})
        + _share_rows("2011-12", 1, {1: 1.0, 2: 0.0})
        + _share_rows("2012-13", 1, {1: 1.0, 2: 0.0})
    )
    pairs = change_pairs(rows, shares_frame)
    swap = pairs[(pairs["team_id"] == 0) & (pairs["rating"] == "net")]
    still = pairs[(pairs["team_id"] == 1) & (pairs["rating"] == "net")]
    assert swap["C"].item() == pytest.approx(2.0)
    assert still["C"].item() == pytest.approx(0.0)
    for r in RATINGS:
        mine = pairs[(pairs["team_id"] == 0) & (pairs["rating"] == r)]
        assert mine["C"].item() == pytest.approx(2.0)


def test_team_missing_one_target_season_gives_no_pair() -> None:
    rows, _ = _pairs_world(n_teams=2)
    rows = rows[~((rows["team_id"] == 1) & (rows["season"] == "2012-13"))]
    shares_frame = pd.DataFrame(
        _share_rows("2011-12", 0, {1: 1.0})
        + _share_rows("2012-13", 0, {1: 1.0})
        + _share_rows("2011-12", 1, {1: 1.0})
    )
    pairs = change_pairs(rows, shares_frame)
    assert set(pairs["team_id"]) == {0}


def test_change_band_means_are_paired_draw_changes_around_the_point() -> None:
    rows = pd.DataFrame(
        {
            "origin": ["2010-11", "2010-11"],
            "season": ["2011-12", "2012-13"],
            "team_id": [7, 7],
            "proj_net": [1.0, 3.0],
        }
    )
    draws = {"net": np.array([[2.0, 0.0], [5.0, 4.0]])}
    pairs = pd.DataFrame(
        {
            "rating": ["net"],
            "origin": ["2010-11"],
            "team_id": [7],
            "season_a": ["2011-12"],
            "season_b": ["2012-13"],
        }
    )
    means = change_band_means(rows, draws, pairs, "net")
    # deviations from the point: season a [1, -1], season b [2, 1]; change = b - a
    np.testing.assert_allclose(means, [[1.0, 2.0]])


# --- ranges and coverage ----------------------------------------------------------------


def test_range_ends_match_scipy_for_one_normal_and_for_one_draw() -> None:
    lo, hi = range_ends(np.array([0.0]), 1.0)
    z = norm.ppf(0.975)
    assert lo == pytest.approx(-z, abs=1e-8)
    assert hi == pytest.approx(z, abs=1e-8)
    lo, hi = range_ends(np.array([2.0]), 0.5)
    assert lo == pytest.approx(2.0 - 0.5 * z, abs=1e-8)
    assert hi == pytest.approx(2.0 + 0.5 * z, abs=1e-8)


def test_range_ends_match_scipy_root_finding_for_a_two_draw_mixture() -> None:
    means = np.array([-1.0, 2.0])

    def cdf(x: float) -> float:
        return float(np.mean(norm.cdf(x - means)))

    lo, hi = range_ends(means, 1.0)
    assert lo == pytest.approx(brentq(lambda x: cdf(x) - 0.025, -20, 20), abs=1e-8)
    assert hi == pytest.approx(brentq(lambda x: cdf(x) - 0.975, -20, 20), abs=1e-8)


def test_mixture_ends_rowwise_equal_range_ends() -> None:
    rng = np.random.default_rng(5)
    means = rng.normal(0.0, 2.0, (4, 30))
    sd = np.array([0.5, 1.0, 2.0, 3.0])
    lo, hi = mixture_ends(means, sd)
    for i in range(4):
        one_lo, one_hi = range_ends(means[i], float(sd[i]))
        assert lo[i] == pytest.approx(one_lo, abs=1e-9)
        assert hi[i] == pytest.approx(one_hi, abs=1e-9)


def test_range_ends_refuse_a_zero_sd() -> None:
    with pytest.raises(ValueError, match="sd"):
        range_ends(np.array([0.0]), 0.0)


def test_coverage_wilson_interval_matches_the_textbook_value() -> None:
    cov = coverage(np.array([0.0, 0.0, 5.0, 5.0]), np.full(4, -1.0), np.full(4, 1.0))
    assert cov.hits == 2
    assert cov.n == 4
    assert cov.rate == pytest.approx(0.5)
    assert cov.wilson_lo == pytest.approx(0.150, abs=1e-3)
    assert cov.wilson_hi == pytest.approx(0.850, abs=1e-3)


def test_learned_miss_gives_about_95_percent_on_fresh_teams_and_clearly_less_without() -> None:
    learn_rows, _ = _level_rows(seed=31, n=4000, miss_sd=3.0, noise_sd=1.2, draw_sd=1.0)
    miss = team_miss(learn_rows)
    fresh, draws = _level_rows(seed=32, n=4000, miss_sd=3.0, noise_sd=1.2, draw_sd=1.0)
    for r in RATINGS:
        lo, hi = _ends(fresh, draws, r, miss[r])
        cov = coverage(fresh[f"e_{r}"].to_numpy(), lo, hi)
        assert 0.93 <= cov.rate <= 0.97, (r, cov)
        lo0, hi0 = _ends(fresh, draws, r, 0.0)
        without = coverage(fresh[f"e_{r}"].to_numpy(), lo0, hi0)
        assert without.rate < 0.80, (r, without)


# --- learning guard and determinism -----------------------------------------------------


def test_learning_refuses_a_held_out_season() -> None:
    require_learning_seasons(["2010-11", "2023-24"])
    with pytest.raises(ValueError, match="held-out"):
        require_learning_seasons(["2023-24", "2024-25"])


def test_backtest_origin_refuses_targets_that_are_held_out(tmp_path: Path) -> None:
    from simnba.app_range import BacktestJob

    job = BacktestJob(
        processed_dir=tmp_path,
        first="2010-11",
        origin="2023-24",
        targets=("2024-25",),
        lam=LAM,
        B=2,
        seed=42,
    )
    with pytest.raises(ValueError, match="held-out"):
        backtest_origin(job)


def test_run_backtest_refuses_a_held_out_target_before_any_fit(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="held-out"):
        run_backtest(
            tmp_path,
            first="2010-11",
            origins=["2023-24"],
            last="2025-26",
            lam=LAM,
            B=2,
            seed=42,
            workers=1,
        )


def test_one_and_three_workers_give_the_same_backtest(tmp_path: Path) -> None:
    seasons = ("2007-08", "2008-09", "2009-10", "2010-11", "2011-12", "2012-13")
    processed = _write_world(tmp_path, _stints(seasons, n_games=60))
    kwargs = {
        "first": "2007-08",
        "origins": ["2008-09", "2009-10", "2010-11"],
        "last": "2012-13",
        "lam": LAM,
        "B": 4,
        "seed": 42,
    }
    one = run_backtest(processed, workers=1, **kwargs)
    three = run_backtest(processed, workers=3, **kwargs)
    pd.testing.assert_frame_equal(one.rows, three.rows)
    for r in RATINGS:
        np.testing.assert_array_equal(one.draws[r], three.draws[r])
    pd.testing.assert_frame_equal(one.shares, three.shares)


def test_held_out_points_must_match_the_saved_phase4_points() -> None:
    from simnba.app_range import _attach_phase4

    rows = pd.DataFrame({"season": ["2024-25"], "team_id": [1]})
    for r in RATINGS:
        rows[f"proj_{r}"] = 1.0
        rows[f"actual_{r}"] = 1.0
    saved = pd.DataFrame({"season": ["2024-25"], "team_id": [1]})
    for r in RATINGS:
        saved[f"{r}_hat"] = 1.0
        saved[f"{r}_lo"] = 0.0
        saved[f"{r}_hi"] = 2.0
    merged = _attach_phase4(rows, saved)
    assert merged["p4_lo_net"].item() == 0.0
    saved["net_hat"] = 1.001
    with pytest.raises(ValueError, match="Phase 4"):
        _attach_phase4(rows, saved)


def test_targets_are_the_next_two_seasons_capped_at_the_last_learning_season() -> None:
    from simnba.app_range import _targets

    assert _targets("2010-11", "2023-24") == ("2011-12", "2012-13")
    assert _targets("2022-23", "2023-24") == ("2023-24",)
