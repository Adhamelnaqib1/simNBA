"""Tests for the learned miss (M7) and the learned shrink (M8). Synthetic data only, offline."""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from scipy.stats import norm
from test_rapm import make_stints, make_truth

from simnba import app_export, app_lineups, app_range
from simnba.app_model import fit_app_rapm
from simnba.app_range import (
    BacktestJob,
    OriginFit,
    TeamDraws,
    _criterion,
    backtest_origin,
    backtest_rows,
    centre_errors,
    change_band_means,
    change_miss,
    change_pairs,
    coverage,
    fit_origin,
    forward_stage,
    held_change_block,
    held_levels,
    learn_shrink,
    level_ends,
    mixture_ends,
    project_all,
    project_target,
    range_ends,
    require_learning_seasons,
    run,
    run_backtest,
    scale_ratings,
    team_draws,
    team_miss,
)
from simnba.config import PBP_BACKFILL_FIRST_SEASON
from simnba.phase2 import HELDOUT_SEASONS
from simnba.projection import oncourt_shares, project_teams, rating_noise_sd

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


def _world(tmp_path: Path, seasons: tuple[str, ...], n_games: int = 60) -> Path:
    """Write stints in the derived layout ``read_stints`` reads, one file per season."""
    stints = _stints(seasons, n_games=n_games)
    for season, frame in stints.groupby("season"):
        path = tmp_path / "derived" / "stints" / f"season={season}" / "data.parquet"
        path.parent.mkdir(parents=True)
        frame.drop(columns=["season"]).to_parquet(path, index=False)
    return tmp_path


def _fitted(seasons: tuple[str, ...] = ("2010-11", "2011-12"), b: int = 6):  # type: ignore[no-untyped-def]
    stints = _stints(seasons)
    return stints, fit_app_rapm(stints, LAM, B=b, seed=42)


def _level_rows(
    seed: int, n: int, miss_sd: float, noise_sd: float, draw_sd: float, b: int = 100
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Synthetic team-seasons whose true error is one draw of the mixture plus planted miss."""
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


def _share_rows(
    season: str, team: int, shares: dict[int, tuple[float, float]]
) -> list[dict[str, object]]:
    return [
        {"season": season, "team_id": team, "player_id": p, "share_o": so, "share_d": sd}
        for p, (so, sd) in shares.items()
    ]


# --- the hand-computed pair -----------------------------------------------------------------
# Team 1 changes from 2011-12 (a) to 2012-13 (b). Shares as (share_o, share_d):
#   a: p1 (0.6, 0.3), p2 (0.4, 0.7)        b: p1 (0.2, 0.9), p2 (0.8, 0.1)
# Share changes: offence -0.4 / +0.4, defence +0.6 / -0.6, net (mean of the two) -0.1 / +0.1.
# So C = 0.32 for ortg, 0.72 for drtg, 0.02 for net. Team 2 has the same shares and zero errors,
# so each origin-season group has two teams and n / (n - 1) = 2 for ortg and drtg.
# Centred errors: ortg a 0.5, b -1.5 (de -2); drtg a 2.0, b 1.0 (de -1); net a 1.0, b 3.0 (de 2).
# Noise variances a 1, b 4 (sum 5). Team 1's four draws: a = [0, 1, 0, 1], b = [0, 0, 2, 2], so
# the paired change is [0, -1, 2, 1] with sample variance 5 / 3.


def _hand_world() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": ["2011-12", "2012-13", "2011-12", "2012-13"],
            "team_id": [1, 1, 2, 2],
            "e_ortg": [0.5, -1.5, 0.0, 0.0],
            "e_drtg": [2.0, 1.0, 0.0, 0.0],
            "e_net": [1.0, 3.0, 0.0, 0.0],
        }
    )
    for r in RATINGS:
        rows[f"noise_var_{r}"] = [1.0, 4.0, 1.0, 4.0]
    base = {1: (0.6, 0.3), 2: (0.4, 0.7)}
    after = {1: (0.2, 0.9), 2: (0.8, 0.1)}
    shares = pd.DataFrame(
        _share_rows("2011-12", 1, base)
        + _share_rows("2012-13", 1, after)
        + _share_rows("2011-12", 2, base)
        + _share_rows("2012-13", 2, after)
    )
    # one row per team-season, in the order of ``rows``; four draws each
    per_row = np.array(
        [
            [0.0, 1.0, 0.0, 1.0],  # team 1, 2011-12
            [0.0, 0.0, 2.0, 2.0],  # team 1, 2012-13
            [0.0, 0.0, 0.0, 0.0],  # team 2, 2011-12
            [0.0, 0.0, 0.0, 0.0],  # team 2, 2012-13
        ]
    )
    draws = {r: per_row.copy() for r in RATINGS}
    return rows, shares, draws


# --- projection: the draws reproduce project_teams --------------------------------------


def test_app_start_seasons_follow_the_play_by_play_backfill_config() -> None:
    # The play-by-play tier starts in PBP_BACKFILL_FIRST_SEASON; the app must not keep 2007-08.
    assert app_export.FIRST_FIELD_SEASON == PBP_BACKFILL_FIRST_SEASON
    assert app_lineups.STINT_FIRST == PBP_BACKFILL_FIRST_SEASON
    assert app_range.FIRST_SEASON == PBP_BACKFILL_FIRST_SEASON


def test_team_draws_match_project_teams_point_and_zero_noise() -> None:
    stints, fit = _fitted()
    season = "2011-12"
    shares = oncourt_shares(stints[stints["season"] == season])
    players = [int(p) for p in fit.table["player_id"]]
    args = (shares, fit.table, fit.level[season], fit.home[season])
    proj = project_teams(
        *args, fit.draws_o, fit.draws_d, players, dict.fromkeys(RATINGS, 0.0), seed=42
    )
    mine = team_draws(*args, fit.draws_o, fit.draws_d, players)
    assert list(mine.keys["team_id"]) == list(proj["team_id"])
    for r in RATINGS:
        np.testing.assert_allclose(mine.hat[r], proj[f"{r}_hat"], rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            np.percentile(mine.draws[r], 2.5, axis=1), proj[f"{r}_lo"], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            np.percentile(mine.draws[r], 97.5, axis=1), proj[f"{r}_hi"], rtol=0, atol=1e-10
        )


def test_scale_ratings_refuses_draws_that_do_not_match_the_table() -> None:
    stints, app = _fitted()
    shares = oncourt_shares(stints[stints["season"] == "2011-12"])
    short = replace(app, draws_o=app.draws_o[:, :-1], draws_d=app.draws_d[:, :-1])
    with pytest.raises(ValueError, match="one column per table player"):
        scale_ratings(short, "2010-11", shares, 0.8)
    uneven = replace(app, draws_d=app.draws_d[:-1])
    with pytest.raises(ValueError, match="same shape"):
        scale_ratings(uneven, "2010-11", shares, 0.8)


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
    proj = project_teams(*args, holed, fit.draws_d, players, dict.fromkeys(RATINGS, 0.0), seed=42)
    for r in RATINGS:
        assert np.isfinite(a.draws[r]).all()
        np.testing.assert_allclose(a.draws[r], b.draws[r], rtol=0, atol=1e-12)
        np.testing.assert_allclose(
            np.percentile(a.draws[r], 2.5, axis=1), proj[f"{r}_lo"], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            np.percentile(a.draws[r], 97.5, axis=1), proj[f"{r}_hi"], rtol=0, atol=1e-10
        )


# --- shrink (M8) ----------------------------------------------------------------------------


def test_scale_ratings_at_one_changes_nothing_bit_for_bit() -> None:
    stints, app = _fitted()
    shares = oncourt_shares(stints[stints["season"] == "2011-12"])
    same = scale_ratings(app, "2010-11", shares, 1.0)
    pd.testing.assert_frame_equal(same.table, app.table)
    np.testing.assert_array_equal(same.draws_o, app.draws_o)
    np.testing.assert_array_equal(same.draws_d, app.draws_d)
    assert same.level == app.level["2010-11"]
    assert same.home == app.home["2010-11"]


def test_scaled_ratings_are_league_mean_plus_k_times_the_deviation_point_and_draws() -> None:
    stints, app = _fitted()
    shares = oncourt_shares(stints[stints["season"] == "2011-12"])
    players = [int(p) for p in app.table["player_id"]]
    k = 0.7
    raw = team_draws(
        shares,
        app.table,
        app.level["2010-11"],
        app.home["2010-11"],
        app.draws_o,
        app.draws_d,
        players,
    )
    scaled = scale_ratings(app, "2010-11", shares, k)
    new = team_draws(
        shares, scaled.table, scaled.level, scaled.home, scaled.draws_o, scaled.draws_d, players
    )
    # League mean at the point: level + home / 2 + Obar - Dbar, unscaled.
    unscaled = scale_ratings(app, "2010-11", shares, 1.0)
    mean = unscaled.level + unscaled.home / 2.0 + unscaled.obar - unscaled.dbar
    for r in ("ortg", "drtg"):
        np.testing.assert_allclose(new.hat[r], mean + k * (raw.hat[r] - mean), rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            new.draws[r], mean + k * (raw.draws[r] - mean), rtol=0, atol=1e-9
        )
    np.testing.assert_allclose(new.hat["net"], k * raw.hat["net"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(new.draws["net"], k * raw.draws["net"], rtol=0, atol=1e-9)


def test_league_means_and_table_are_scaled_and_the_level_moves_by_one_minus_k() -> None:
    stints, app = _fitted()
    shares = oncourt_shares(stints[stints["season"] == "2011-12"])
    raw = scale_ratings(app, "2010-11", shares, 1.0)
    out = scale_ratings(app, "2010-11", shares, 0.5)
    assert out.obar == pytest.approx(0.5 * raw.obar)
    assert out.dbar == pytest.approx(0.5 * raw.dbar)
    np.testing.assert_allclose(out.draws_obar, 0.5 * raw.draws_obar, rtol=0, atol=1e-12)
    np.testing.assert_allclose(out.draws_dbar, 0.5 * raw.draws_dbar, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        out.table["o_rapm"].to_numpy(), 0.5 * app.table["o_rapm"].to_numpy(), rtol=0, atol=1e-12
    )
    assert out.level == pytest.approx(app.level["2010-11"] + 0.5 * (raw.obar - raw.dbar), abs=1e-12)
    np.testing.assert_allclose(
        out.table["net_rapm"].to_numpy(), 0.5 * app.table["net_rapm"].to_numpy(), rtol=0, atol=1e-12
    )


def test_unrated_players_contribute_zero_and_do_not_change_the_projection() -> None:
    stints, app = _fitted()
    shares = oncourt_shares(stints[stints["season"] == "2011-12"])
    team = int(shares["team_id"].iloc[0])
    extra = pd.DataFrame(
        {
            "season": ["2011-12"],
            "team_id": [team],
            "player_id": [999_999],
            "share_o": [0.5],
            "share_d": [0.5],
            "team_poss_o": [shares.loc[shares["team_id"] == team, "team_poss_o"].iloc[0]],
            "team_poss_d": [shares.loc[shares["team_id"] == team, "team_poss_d"].iloc[0]],
        }
    )
    with_extra = pd.concat([shares, extra], ignore_index=True)
    players = [int(p) for p in app.table["player_id"]]
    plain = scale_ratings(app, "2010-11", shares, 0.8)
    padded = scale_ratings(app, "2010-11", with_extra, 0.8)
    a = team_draws(
        shares, plain.table, plain.level, plain.home, plain.draws_o, plain.draws_d, players
    )
    b = team_draws(
        with_extra, padded.table, padded.level, padded.home, padded.draws_o, padded.draws_d, players
    )
    assert padded.level == plain.level
    for r in RATINGS:
        np.testing.assert_allclose(a.hat[r], b.hat[r], rtol=0, atol=1e-12)
        np.testing.assert_allclose(a.draws[r], b.draws[r], rtol=0, atol=1e-12)


def test_learn_shrink_centres_each_side_on_its_origin_season_mean() -> None:
    # One origin-season group: actual net 11, 12, 14 and projected 5.5, 6, 6.5. Centred on the
    # group means, sum(a p) / sum(p^2) = 1.5 / 0.5 = 3. Uncentred it is about 2.06.
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": "2011-12",
            "team_id": [1, 2, 3],
            "actual_net": [11.0, 12.0, 14.0],
            "proj_net": [5.5, 6.0, 6.5],
        }
    )
    shifted = rows.assign(
        season="2012-13", actual_net=rows["actual_net"] + 10.0, proj_net=rows["proj_net"] + 4.0
    )
    out = learn_shrink(pd.concat([rows, shifted], ignore_index=True))
    assert out["factor"] == pytest.approx(3.0, abs=1e-9)
    assert out["n"] == 6


def test_learn_shrink_interval_is_a_seeded_team_bootstrap_around_the_point() -> None:
    rng = np.random.default_rng(3)
    n = 60
    p = rng.normal(0.0, 5.0, n)
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": "2011-12",
            "team_id": np.arange(n) % 30,
            "proj_net": p,
            "actual_net": 0.7 * p + rng.normal(0.0, 3.0, n),
        }
    )
    first = learn_shrink(rows)
    assert first == learn_shrink(rows)
    assert first["lo"] < first["factor"] < first["hi"]
    assert first["se"] > 0.0


def test_learn_shrink_refuses_a_group_with_no_spread() -> None:
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": "2011-12",
            "team_id": [1, 2],
            "actual_net": [3.0, 3.0],
            "proj_net": [1.0, 1.0],
        }
    )
    with pytest.raises(ValueError, match="no spread"):
        learn_shrink(rows)


# --- centring, n / (n - 1) and the team miss -------------------------------------------------


def test_centring_is_within_each_origin_and_season_even_when_seasons_are_shared() -> None:
    rows = pd.DataFrame(
        {
            "origin": ["A", "A", "B", "B"],
            "season": ["2012-13"] * 4,
            "team_id": [1, 2, 1, 2],
            "actual_ortg": [10.0, 12.0, 105.0, 111.0],
            "proj_ortg": [9.0, 9.0, 99.0, 99.0],
            "actual_drtg": [0.0] * 4,
            "proj_drtg": [0.0] * 4,
            "actual_net": [0.0] * 4,
            "proj_net": [0.0] * 4,
        }
    )
    out = centre_errors(rows)
    # origin A errors 1 and 3 centre to -1 and +1; origin B errors 6 and 12 centre to -3 and +3
    np.testing.assert_allclose(out["e_ortg"], [-1.0, 1.0, -3.0, 3.0])


def test_team_miss_uses_n_over_n_minus_one_for_ortg_and_drtg_but_not_net() -> None:
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": "2011-12",
            "team_id": [1, 2],
            "e_ortg": [1.0, -1.0],
            "e_drtg": [1.0, -1.0],
            "e_net": [1.0, -1.0],
        }
    )
    for r in RATINGS:
        rows[f"draw_var_{r}"] = 0.0
        rows[f"noise_var_{r}"] = 0.0
    miss = team_miss(rows)
    assert miss["ortg"] == pytest.approx(np.sqrt(2.0))
    assert miss["drtg"] == pytest.approx(np.sqrt(2.0))
    assert miss["net"] == pytest.approx(1.0)


def test_team_miss_recovers_a_planted_team_miss_of_3() -> None:
    rows, _ = _level_rows(seed=11, n=3000, miss_sd=3.0, noise_sd=1.2, draw_sd=1.0)
    miss = team_miss(rows)
    for r in RATINGS:
        assert abs(miss[r] - 3.0) < 0.2, (r, miss[r])


def test_team_miss_is_near_zero_when_none_is_planted() -> None:
    rows, _ = _level_rows(seed=12, n=30000, miss_sd=0.0, noise_sd=1.2, draw_sd=1.0)
    miss = team_miss(rows)
    for r in RATINGS:
        assert 0.0 <= miss[r] < 0.6, (r, miss[r])


def test_team_miss_is_exactly_zero_when_the_errors_are_smaller_than_the_draws_and_noise() -> None:
    rows, _ = _level_rows(seed=13, n=500, miss_sd=0.0, noise_sd=1.2, draw_sd=1.0)
    rows[[f"e_{r}" for r in RATINGS]] = 0.0
    assert team_miss(rows) == {r: 0.0 for r in RATINGS}


# --- change learning (M7 correction) --------------------------------------------------------


def test_change_pairs_hand_computed_values_for_one_team() -> None:
    rows, shares, draws = _hand_world()
    pairs = change_pairs(rows, shares, draws).set_index(["team_id", "rating"])
    one = pairs.loc[1]
    assert one.loc["ortg", "de"] == pytest.approx(-2.0)
    assert one.loc["drtg", "de"] == pytest.approx(-1.0)
    assert one.loc["net", "de"] == pytest.approx(2.0)
    assert one.loc["ortg", "C"] == pytest.approx(0.32)
    assert one.loc["drtg", "C"] == pytest.approx(0.72)
    assert one.loc["net", "C"] == pytest.approx(0.02)
    for r in RATINGS:
        assert one.loc[r, "noise_var"] == pytest.approx(5.0)
        assert one.loc[r, "draw_var"] == pytest.approx(5.0 / 3.0)
    assert one.loc["ortg", "scale"] == pytest.approx(2.0)
    assert one.loc["drtg", "scale"] == pytest.approx(2.0)
    assert one.loc["net", "scale"] == pytest.approx(1.0)


def test_change_pairs_with_no_share_change_has_zero_share_distance() -> None:
    rows, shares, draws = _hand_world()
    still = shares.copy()
    later = still["season"] == "2012-13"
    still.loc[later, ["share_o", "share_d"]] = still.loc[~later, ["share_o", "share_d"]].to_numpy()
    assert (change_pairs(rows, still, draws)["C"] == 0.0).all()


def test_team_missing_one_target_season_gives_no_pair() -> None:
    rows, shares, draws = _hand_world()
    keep = ~((rows["team_id"] == 2) & (rows["season"] == "2012-13")).to_numpy()
    # team 3 appears in 2012-13 only, so that origin-season group keeps two teams (n/(n-1) is
    # defined) and team 3 has no pair of its own
    extra = pd.DataFrame(
        {
            "origin": ["2010-11"],
            "season": ["2012-13"],
            "team_id": [3],
            "e_ortg": [0.0],
            "e_drtg": [0.0],
            "e_net": [0.0],
            **{f"noise_var_{r}": [1.0] for r in RATINGS},
        }
    )
    rows2 = pd.concat([rows[keep], extra], ignore_index=True)
    draws2 = {r: np.vstack([draws[r][keep], np.zeros((1, 4))]) for r in RATINGS}
    pairs = change_pairs(rows2, shares, draws2)
    assert set(pairs["team_id"]) == {1}


def test_change_miss_recovers_slope_intercept_and_sd_with_planted_draw_variance() -> None:
    # E[de^2] = noise_a + noise_b + draw_var + intercept + slope * C, with draw_var = 1 + 3C
    # growing with C, so an unsubtracted draw variance would show up as a larger slope. Planted
    # slope 2, intercept 0.5, sd sqrt(2). The slope tolerance is 4 of the fit's clustered SE;
    # the intercept tolerance 0.5 is about 4 of its SE at n = 20000; the sd tolerance 0.3 is
    # about 4 SE of sqrt(slope).
    rng = np.random.default_rng(21)
    n = 20_000
    c = rng.uniform(0.0, 2.0, n)
    nv_a = 1.0 + rng.uniform(0.0, 1.0, n)
    nv_b = 3.0 + rng.uniform(0.0, 1.0, n)
    dv = 1.0 + 3.0 * c
    de = rng.normal(0.0, np.sqrt(nv_a + nv_b + dv + 0.5 + 2.0 * c))
    pairs = pd.DataFrame(
        {
            "rating": "net",
            "origin": "2010-11",
            "team_id": rng.integers(0, 30, n),
            "season_a": "2011-12",
            "season_b": "2012-13",
            "de": de,
            "C": c,
            "noise_var": nv_a + nv_b,
            "draw_var": dv,
            "scale": 1.0,
        }
    )
    out = change_miss(pairs)["net"]
    assert abs(out["slope"] - 2.0) < 4 * out["se_slope"], out
    assert abs(out["intercept"] - 0.5) < 0.5, out
    assert abs(out["sd"] - np.sqrt(2.0)) < 0.3, out


def test_change_miss_is_near_zero_with_no_planted_miss_and_never_negative_variance() -> None:
    rng = np.random.default_rng(22)
    n = 30_000
    c = rng.uniform(0.0, 2.0, n)
    dv = 1.0 + 3.0 * c
    de = rng.normal(0.0, np.sqrt(2.5 + dv))
    pairs = pd.DataFrame(
        {
            "rating": "net",
            "origin": "2010-11",
            "team_id": rng.integers(0, 30, n),
            "season_a": "2011-12",
            "season_b": "2012-13",
            "de": de,
            "C": c,
            "noise_var": 2.5,
            "draw_var": dv,
            "scale": 1.0,
        }
    )
    out = change_miss(pairs)["net"]
    assert 0.0 <= out["sd"] < 0.6, out
    flipped = change_miss(pairs.assign(noise_var=40.0))["net"]
    assert flipped["sd"] == 0.0
    assert flipped["slope"] < 0.0


def test_change_miss_learns_from_the_scaled_squared_change() -> None:
    # No noise and no draw variance: scale * de^2 = 2 * (0.5 + 2 C) = 1 + 4 C exactly. Without the
    # scale (n / (n - 1) for ortg and drtg) the fit would give slope 2 and intercept 0.5.
    c = np.linspace(0.1, 2.0, 20)
    pairs = pd.DataFrame(
        {
            "rating": "ortg",
            "origin": "2010-11",
            "team_id": np.arange(20),
            "season_a": "2011-12",
            "season_b": "2012-13",
            "de": np.sqrt(0.5 + 2.0 * c),
            "C": c,
            "noise_var": 0.0,
            "draw_var": 0.0,
            "scale": 2.0,
        }
    )
    out = change_miss(pairs)["ortg"]
    assert out["slope"] == pytest.approx(4.0)
    assert out["intercept"] == pytest.approx(1.0)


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
    # deviations from the point: season a [1, -1], season b [2, 1]; change = b - a
    np.testing.assert_allclose(change_band_means(rows, draws, pairs, "net"), [[1.0, 2.0]])


def _block_world() -> tuple[
    pd.DataFrame, pd.DataFrame, dict[str, dict[str, float]], dict[str, np.ndarray]
]:
    rows = pd.DataFrame(
        {
            "origin": ["2010-11", "2010-11"],
            "season": ["2011-12", "2012-13"],
            "team_id": [1, 1],
            "proj_net": [0.0, 0.0],
        }
    )
    draws = {"net": np.zeros((2, 2))}
    pairs = pd.DataFrame(
        {
            "rating": ["net"],
            "origin": ["2010-11"],
            "team_id": [1],
            "season_a": ["2011-12"],
            "season_b": ["2012-13"],
            "de": [4.0],
            "C": [3.0],
            "noise_var": [2.0],
            "draw_var": [0.0],
            "scale": [1.0],
        }
    )
    change = {"net": {"slope": 1.0, "intercept": -4.5, "sd": 1.0, "se_slope": 0.1}}
    return rows, pairs, change, draws


def test_held_change_block_counts_each_variance_term() -> None:
    rows, pairs, change, draws = _block_world()
    block = held_change_block(rows, draws, pairs, change)["net"]
    # de = 4. Without the miss sd^2 = 2 (band 2.77): outside. Slope only, sd^2 = 2 + 3 (band
    # 4.38): inside. With the intercept, sd^2 = 2 - 4.5 + 3 = 0.5 (band 1.39): outside.
    assert block["before_no_miss"]["hits"] == 0
    assert block["after_slope"]["hits"] == 1
    assert block["after_intercept"]["hits"] == 0


def test_held_change_block_refuses_a_negative_variance_with_a_clear_message() -> None:
    rows, pairs, change, draws = _block_world()
    change["net"]["intercept"] = -6.0  # 2 - 6 + 3 = -1
    with pytest.raises(ValueError, match="negative variance"):
        held_change_block(rows, draws, pairs, change)


# --- ranges, zero sd and coverage -----------------------------------------------------------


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


def test_zero_sd_gives_the_plain_percentiles_of_the_draws() -> None:
    draws = np.array([3.0, 1.0, 7.0, 5.0, 9.0])
    lo, hi = range_ends(draws, 0.0)
    assert lo == pytest.approx(np.percentile(draws, 2.5))
    assert hi == pytest.approx(np.percentile(draws, 97.5))


def test_mixture_ends_rowwise_equal_range_ends() -> None:
    rng = np.random.default_rng(5)
    means = rng.normal(0.0, 2.0, (4, 30))
    sd = np.array([0.5, 1.0, 2.0, 3.0])
    lo, hi = mixture_ends(means, sd)
    for i in range(4):
        one_lo, one_hi = range_ends(means[i], float(sd[i]))
        assert lo[i] == pytest.approx(one_lo, abs=1e-9)
        assert hi[i] == pytest.approx(one_hi, abs=1e-9)


def test_coverage_wilson_interval_matches_the_textbook_value() -> None:
    cov = coverage(np.array([0.0, 0.0, 5.0, 5.0]), np.full(4, -1.0), np.full(4, 1.0))
    assert cov.hits == 2
    assert cov.n == 4
    assert cov.rate == pytest.approx(0.5)
    assert cov.wilson_lo == pytest.approx(0.150, abs=1e-3)
    assert cov.wilson_hi == pytest.approx(0.850, abs=1e-3)


def _two_point_ends(sd: float) -> tuple[float, float]:
    means = np.array([-1.0, 1.0])

    def cdf(x: float) -> float:
        return float(np.mean(norm.cdf((x - means) / sd)))

    return (
        brentq(lambda x: cdf(x) - 0.025, -30, 30),
        brentq(lambda x: cdf(x) - 0.975, -30, 30),
    )


def test_level_ends_use_noise_and_the_miss_in_the_mixture_scale() -> None:
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": "2011-12",
            "team_id": [1],
            "proj_net": [0.0],
            "noise_var_net": [1.0],
        }
    )
    draws = {"net": np.array([[-1.0, 1.0]])}
    lo, hi = level_ends(rows, draws, "net", 0.0)
    assert (lo[0], hi[0]) == pytest.approx(_two_point_ends(1.0), abs=1e-7)
    lo, hi = level_ends(rows, draws, "net", 1.0)
    assert (lo[0], hi[0]) == pytest.approx(_two_point_ends(np.sqrt(2.0)), abs=1e-7)
    lo, hi = level_ends(rows.assign(noise_var_net=0.0), draws, "net", 1.0)
    assert (lo[0], hi[0]) == pytest.approx(_two_point_ends(1.0), abs=1e-7)


def test_level_ends_with_no_spread_at_all_are_the_draw_percentiles() -> None:
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": "2011-12",
            "team_id": [1],
            "proj_net": [0.0],
            "noise_var_net": [0.0],
        }
    )
    draws = {"net": np.array([[-1.0, 3.0, 5.0]])}
    lo, hi = level_ends(rows, draws, "net", 0.0)
    assert lo[0] == pytest.approx(np.percentile(draws["net"][0], 2.5))
    assert hi[0] == pytest.approx(np.percentile(draws["net"][0], 97.5))


# --- the backtest wiring ---------------------------------------------------------------------


def test_origin_fit_trains_on_its_past_only_and_projects_with_its_own_level(tmp_path: Path) -> None:
    seasons = ("2007-08", "2008-09", "2009-10", "2010-11", "2011-12")
    processed = _world(tmp_path, seasons)
    fit = fit_origin(processed, "2007-08", "2009-10", ("2010-11", "2011-12"), LAM, 4, 42)
    train = _stints(seasons[:3], n_games=60)
    assert fit.app.seasons == ("2007-08", "2008-09", "2009-10")
    direct = fit_app_rapm(train, LAM, B=4, seed=42)
    pd.testing.assert_frame_equal(fit.app.table, direct.table)
    for r in RATINGS:
        assert fit.noise_sd[r] == pytest.approx(rating_noise_sd(train)[r])
    target = fit.targets[0]
    assert target.season == "2010-11"
    proj = project_target(fit, target, 1.0)
    players = [int(p) for p in direct.table["player_id"]]
    point = project_teams(
        target.shares,
        direct.table,
        direct.level["2009-10"],
        direct.home["2009-10"],
        direct.draws_o,
        direct.draws_d,
        players,
        dict.fromkeys(RATINGS, 0.0),
        seed=42,
    )
    merged = proj.rows.merge(point, on=["season", "team_id"])
    assert len(merged) == len(point)
    for r in RATINGS:
        np.testing.assert_allclose(merged[f"proj_{r}"], merged[f"{r}_hat"], atol=1e-9)
    assert set(proj.rows["origin"]) == {"2009-10"}
    assert set(proj.rows["season"]) == {"2010-11"}


def test_origin_fit_rows_use_the_noise_of_the_training_seasons(tmp_path: Path) -> None:
    seasons = ("2007-08", "2008-09", "2009-10", "2010-11")
    processed = _world(tmp_path, seasons)
    fit = fit_origin(processed, "2007-08", "2008-09", ("2009-10",), LAM, 4, 42)
    proj = project_target(fit, fit.targets[0], 1.0)
    train_noise = rating_noise_sd(_stints(seasons[:2], n_games=60))
    for r in RATINGS:
        np.testing.assert_allclose(proj.rows[f"noise_var_{r}"], train_noise[r] ** 2)


def test_project_target_applies_the_shrink_once(tmp_path: Path) -> None:
    fit = _forward_fits(tmp_path)[0]
    target = fit.targets[0]
    k = 0.7
    raw = project_target(fit, target, 1.0)
    shrunk = project_target(fit, target, k)
    # Both league means are the same M, so net' = k * net exactly, at the point and in each draw.
    # A factor applied twice would give k^2 * net and fail here.
    np.testing.assert_allclose(shrunk.rows["proj_net"], k * raw.rows["proj_net"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(shrunk.draws["net"], k * raw.draws["net"], rtol=0, atol=1e-9)
    unscaled = scale_ratings(fit.app, fit.origin, target.shares, 1.0)
    mean = unscaled.level + unscaled.home / 2.0 + unscaled.obar - unscaled.dbar
    for r in ("ortg", "drtg"):
        np.testing.assert_allclose(
            shrunk.rows[f"proj_{r}"], mean + k * (raw.rows[f"proj_{r}"] - mean), rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(
            shrunk.draws[r], mean + k * (raw.draws[r] - mean), rtol=0, atol=1e-9
        )


def _forward_fits(tmp_path: Path) -> list[OriginFit]:
    seasons = ("2007-08", "2008-09", "2009-10", "2010-11", "2011-12", "2012-13", "2013-14")
    processed = _world(tmp_path, seasons)
    jobs = [
        ("2008-09", ("2009-10", "2010-11")),
        ("2009-10", ("2010-11", "2011-12")),
        ("2010-11", ("2011-12", "2012-13")),
        ("2011-12", ("2012-13", "2013-14")),
    ]
    return [fit_origin(processed, "2007-08", o, t, LAM, 4, 42) for o, t in jobs]


def test_forward_results_do_not_move_when_seasons_after_their_targets_change(
    tmp_path: Path,
) -> None:
    fits = _forward_fits(tmp_path)

    # Times 3 rather than a shift: a shift adds the same number to every team, which the centring
    # of ortg and drtg removes, so a k learned from all rows would not notice it.
    def scaled_later(fit: OriginFit) -> OriginFit:
        targets = []
        for t in fit.targets:
            if t.season == "2013-14":
                targets.append(
                    replace(t, actual=t.actual.assign(**{r: t.actual[r] * 3.0 for r in RATINGS}))
                )
            else:
                targets.append(t)
        return replace(fit, targets=tuple(targets))

    base = forward_stage(fits, ["2010-11"])
    moved = forward_stage([scaled_later(f) for f in fits], ["2010-11"])
    assert base["by_origin"]["2010-11"]["k"] == moved["by_origin"]["2010-11"]["k"]
    assert base["by_origin"]["2010-11"]["miss_sd"] == moved["by_origin"]["2010-11"]["miss_sd"]
    assert base["by_origin"]["2010-11"]["coverage"] == moved["by_origin"]["2010-11"]["coverage"]
    assert base["by_origin"] == moved["by_origin"]
    assert base["criterion"] == moved["criterion"]


def test_backtest_targets_come_after_their_origin(tmp_path: Path) -> None:
    bt = project_all(_forward_fits(tmp_path), 1.0)
    assert (bt.rows["season"] > bt.rows["origin"]).all()


def test_learning_refuses_a_held_out_season() -> None:
    require_learning_seasons(["2010-11", "2023-24"])
    with pytest.raises(ValueError, match="held-out"):
        require_learning_seasons(["2023-24", "2024-25"])


def test_backtest_origin_refuses_targets_that_are_held_out(tmp_path: Path) -> None:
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
    processed = _world(tmp_path, seasons)
    kwargs = {
        "first": "2007-08",
        "origins": ["2008-09", "2009-10", "2010-11"],
        "last": "2012-13",
        "lam": LAM,
        "B": 4,
        "seed": 42,
    }
    one = project_all(run_backtest(processed, workers=1, **kwargs), 1.0)
    three = project_all(run_backtest(processed, workers=3, **kwargs), 1.0)
    pd.testing.assert_frame_equal(one.rows, three.rows)
    for r in RATINGS:
        np.testing.assert_array_equal(one.draws[r], three.draws[r])


# --- learned miss on fresh teams -----------------------------------------------------------


def test_learned_miss_gives_about_95_percent_on_fresh_teams_and_clearly_less_without() -> None:
    learn_rows, _ = _level_rows(seed=31, n=4000, miss_sd=3.0, noise_sd=1.2, draw_sd=1.0)
    miss = team_miss(learn_rows)
    fresh, draws = _level_rows(seed=32, n=4000, miss_sd=3.0, noise_sd=1.2, draw_sd=1.0)
    for r in RATINGS:
        lo, hi = level_ends(fresh, draws, r, miss[r])
        cov = coverage(fresh[f"e_{r}"].to_numpy(), lo, hi)
        assert 0.93 <= cov.rate <= 0.97, (r, cov)
        lo0, hi0 = level_ends(fresh, draws, r, 0.0)
        without = coverage(fresh[f"e_{r}"].to_numpy(), lo0, hi0)
        assert without.rate < 0.80, (r, without)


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
    assert _attach_phase4(rows, saved)["p4_lo_net"].item() == 0.0
    saved["net_hat"] = 1.001
    with pytest.raises(ValueError, match="Phase 4"):
        _attach_phase4(rows, saved)


def test_targets_are_the_next_two_seasons_capped_at_the_last_learning_season() -> None:
    from simnba.app_range import backtest_targets

    assert backtest_targets("2010-11", "2023-24") == ("2011-12", "2012-13")
    assert backtest_targets("2022-23", "2023-24") == ("2023-24",)


def test_mixture_ends_refuse_a_negative_sd() -> None:
    with pytest.raises(ValueError, match="sd"):
        mixture_ends(np.zeros((1, 3)), np.array([-1.0]))


def test_forward_stage_evaluates_each_requested_origin(tmp_path: Path) -> None:
    fits = _forward_fits(tmp_path)
    out = forward_stage(fits, ["2010-11", "2011-12"])
    assert list(out["by_origin"]) == ["2010-11", "2011-12"]
    assert out["from"] == "2010-11"
    assert set(out["criterion"]) >= {"z", "met", "net_rmse_unscaled", "net_rmse_scaled"}
    assert np.isfinite(out["criterion"]["z"])
    assert np.isfinite(out["by_origin"]["2010-11"]["k"]["factor"])


def test_forward_gain_is_unscaled_minus_scaled_squared_net_error(tmp_path: Path) -> None:
    # The gate's gain is the unscaled squared error minus the scaled one (positive = the shrink
    # helps). Recomputed here by hand from the same k, which is learned from earlier rows only.
    fits = _forward_fits(tmp_path)
    o = "2010-11"
    base = project_all(fits, 1.0)
    k = learn_shrink(base.rows[base.rows["season"] <= o])["factor"]
    own0 = centre_errors(base.rows)
    own0 = own0[own0["origin"] == o]
    scaled = centre_errors(project_all(fits, k).rows)
    own1 = scaled[scaled["origin"] == o]
    expected = float(np.mean(own0["e_net"].to_numpy() ** 2 - own1["e_net"].to_numpy() ** 2))
    out = forward_stage(fits, [o])
    assert out["criterion"]["mean_sq_gain"] == pytest.approx(expected, rel=1e-12)


# --- the criterion gate (M8) -------------------------------------------------------------------
# Hand-made arrays. Unless a test says otherwise, the rmse of the scaled ortg and drtg is 0.9
# times the unscaled one, and the z comes from d_net alone.


def _gate(d_net: np.ndarray, *, o_ratio: float = 0.9, d_ratio: float = 0.9) -> dict[str, Any]:
    n = d_net.size
    teams = np.arange(n)
    base = np.linspace(-3.0, 3.0, n)
    return _criterion(d_net, teams, base, base * o_ratio, base, base * d_ratio, base, base)


_NOISE = np.random.default_rng(42).standard_normal(200)


def test_criterion_is_met_when_z_is_high_and_both_rmse_fall() -> None:
    out = _gate(1.0 + _NOISE)
    assert out["z"] >= 1.96
    assert out["met"] is True
    assert out["ortg_rmse_scaled"] < out["ortg_rmse_unscaled"]
    assert out["drtg_rmse_scaled"] < out["drtg_rmse_unscaled"]


def test_criterion_is_not_met_when_z_is_below_1_96() -> None:
    out = _gate(0.1 + _NOISE)
    assert 0.0 < out["z"] < 1.96
    assert out["met"] is False


def test_criterion_is_not_met_when_ortg_rmse_is_higher_even_with_z_high() -> None:
    out = _gate(1.0 + _NOISE, o_ratio=1.2)
    assert out["z"] >= 1.96
    assert out["ortg_rmse_scaled"] > out["ortg_rmse_unscaled"]
    assert out["met"] is False


def test_criterion_is_not_met_when_drtg_rmse_is_higher_even_with_z_high() -> None:
    out = _gate(1.0 + _NOISE, d_ratio=1.2)
    assert out["z"] >= 1.96
    assert out["drtg_rmse_scaled"] > out["drtg_rmse_unscaled"]
    assert out["met"] is False


def test_criterion_rmse_equal_counts_as_not_higher() -> None:
    assert _gate(1.0 + _NOISE, o_ratio=1.0, d_ratio=1.0)["met"] is True


def test_criterion_gain_has_the_sign_of_the_scaled_model_being_better() -> None:
    better = _gate(1.0 + _NOISE)
    worse = _gate(-(1.0 + _NOISE))
    assert better["mean_sq_gain"] > 0.0 and better["z"] > 0.0
    assert worse["mean_sq_gain"] < 0.0 and worse["z"] < 0.0
    assert worse["met"] is False


def test_criterion_z_is_clustered_by_team() -> None:
    # Team 0 has gains 3 and -1, team 1 has 1 and -1. Mean 0.5. The team sums of the deviations
    # are +1 and -1, so se = sqrt(2) / 4 and z = sqrt(2). Independent rows would give 0.60.
    d = np.array([3.0, -1.0, 1.0, -1.0])
    zeros = np.zeros(4)
    out = _criterion(d, np.array([0, 0, 1, 1]), zeros, zeros, zeros, zeros, zeros, zeros)
    assert out["mean_sq_gain"] == pytest.approx(0.5)
    assert out["z"] == pytest.approx(np.sqrt(2.0))
    assert out["met"] is False


def test_criterion_with_no_spread_in_the_gain_has_no_z_and_is_not_met() -> None:
    out = _gate(np.full(20, 0.5))
    assert math.isnan(out["z"])
    assert out["met"] is False


def _no_json_constants(token: str) -> None:
    raise ValueError(f"not strict JSON: {token}")


def test_range_json_is_strict_json_with_non_finite_values_written_as_null(tmp_path: Path) -> None:
    app_range._write_range(tmp_path, {"z": math.nan, "inner": {"a": [1.0, math.inf]}, "ok": 2.5})
    doc = json.loads((tmp_path / "range.json").read_text(), parse_constant=_no_json_constants)
    assert doc == {"z": None, "inner": {"a": [1.0, None]}, "ok": 2.5}


def _run_args(tmp_path: Path) -> argparse.Namespace:
    """Arguments for ``run`` on a synthetic world under ``tmp_path``, with the phase 3 lambda."""
    phase3 = tmp_path / "phase3"
    phase3.mkdir()
    (phase3 / "rapm_pooled.json").write_text(json.dumps({"lam": LAM}))
    return argparse.Namespace(
        processed_dir=tmp_path / "world",
        phase3_models=phase3,
        phase4_outputs=tmp_path / "phase4",
        models_dir=tmp_path / "models",
        outputs_dir=tmp_path / "outputs",
        B=2,
        seed=42,
        workers=1,
    )


def _stub_run(
    monkeypatch: pytest.MonkeyPatch, fits: list[OriginFit], criterion: dict[str, Any]
) -> list[tuple[str, ...]]:
    """Replace the back-test and the gate with stubs; return the held-out fits that were started."""
    started: list[tuple[str, ...]] = []

    def spy(*args: Any, **kwargs: Any) -> Any:
        started.append(tuple(args[3]))
        raise _Stop

    monkeypatch.setattr(app_range, "run_backtest", lambda *a, **k: fits)
    monkeypatch.setattr(app_range, "forward_stage", lambda *a, **k: {"criterion": criterion})
    monkeypatch.setattr(app_range, "fit_origin", spy)
    return started


class _Stop(Exception):
    """Raised by a stub to end ``run`` at the start of the held-out stage."""


def test_run_stops_before_the_held_out_stage_when_the_criterion_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = _forward_fits(tmp_path / "world")
    monkeypatch.setattr(app_range, "run_backtest", lambda *a, **k: fits)
    monkeypatch.setattr(
        app_range, "forward_stage", lambda *a, **k: {"criterion": _gate(np.full(20, 0.5))}
    )
    started: list[tuple[str, ...]] = []
    monkeypatch.setattr(app_range, "fit_origin", lambda *a, **k: started.append(tuple(a[3])))
    with pytest.raises(RuntimeError, match="criterion not met"):
        run(_run_args(tmp_path))
    assert started == []  # no fit at all: the held-out stage never starts
    doc = json.loads(
        (tmp_path / "models" / "range.json").read_text(), parse_constant=_no_json_constants
    )
    assert doc["criterion_met"] is False
    assert "shrink" not in doc and "miss_sd" not in doc
    assert doc["criterion"]["z"] is None
    assert not (tmp_path / "outputs").exists()


def test_heldout_record_is_appended_before_the_held_out_stage_starts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = _forward_fits(tmp_path / "world")
    monkeypatch.setattr(app_range, "git_commit", lambda: "abc123")
    monkeypatch.setattr(app_range, "_tree_state", lambda: "changed")
    started = _stub_run(monkeypatch, fits, _gate(1.0 + _NOISE))
    args = _run_args(tmp_path)
    # run reads the saved phase 4 projection once the log is written; an empty one is enough here
    args.phase4_outputs.mkdir()
    pd.DataFrame({"season": ["2024-25"], "team_id": [1]}).to_parquet(
        args.phase4_outputs / "projection.parquet", index=False
    )
    with pytest.raises(_Stop):
        run(args)
    lines = (tmp_path / "outputs" / "heldout_log.jsonl").read_text().splitlines()
    assert len(lines) == 1
    record = json.loads(lines[0])
    assert record["commit"] == "abc123"
    assert record["tree"] == "changed"
    assert record["arguments"]["B"] == 2
    assert record["arguments"]["outputs_dir"] == str(tmp_path / "outputs")
    assert len(started) == 1 and started[0] == tuple(HELDOUT_SEASONS)
    assert not (tmp_path / "outputs" / "rows.parquet").exists()


def test_heldout_log_gets_one_line_per_run_and_keeps_the_old_ones(tmp_path: Path) -> None:
    args = _run_args(tmp_path)
    now = datetime(2026, 12, 22, 12, 0, tzinfo=UTC)
    first = app_range.heldout_record(args, commit="abc", tree="clean", now=now)
    later = app_range.heldout_record(args, commit="def", tree="changed", now=now)
    path = tmp_path / "outputs" / app_range.HELDOUT_LOG
    app_range.append_heldout_log(path, first)
    app_range.append_heldout_log(path, later)
    lines = [json.loads(ln) for ln in path.read_text().splitlines()]
    assert lines == [first, later]
    assert first["time"] == "2026-12-22T12:00:00+00:00"
    assert first["arguments"]["processed_dir"] == str(tmp_path / "world")
    assert first["arguments"]["seed"] == 42


def test_centre_errors_centres_ortg_and_drtg_only() -> None:
    rows = pd.DataFrame(
        {
            "origin": "2010-11",
            "season": ["2011-12", "2011-12"],
            "team_id": [1, 2],
            "proj_ortg": [100.0, 100.0],
            "actual_ortg": [101.0, 103.0],
            "proj_drtg": [100.0, 100.0],
            "actual_drtg": [99.0, 101.0],
            "proj_net": [0.0, 0.0],
            "actual_net": [1.0, 3.0],
        }
    )
    out = centre_errors(rows)
    assert out["e_ortg"].tolist() == [-1.0, 1.0]
    assert out["e_net"].tolist() == [1.0, 3.0]


def test_coverage_counts_a_value_on_either_bound() -> None:
    cov = coverage(np.array([0.0, 1.0, 2.0]), np.zeros(3), np.ones(3))
    assert cov.hits == 2


def test_backtest_rows_draw_variance_is_the_sample_variance() -> None:
    keys = pd.DataFrame({"season": ["2011-12"], "team_id": [1]})
    draws = {r: np.array([[0.0, 2.0, 4.0]]) for r in RATINGS}
    proj = TeamDraws(keys=keys, hat={r: np.array([2.0]) for r in RATINGS}, draws=draws)
    actual = pd.DataFrame(
        {"season": ["2011-12"], "team_id": [1], "ortg": [2.0], "drtg": [2.0], "net": [0.0]}
    )
    rows, _ = backtest_rows("2010-11", "2011-12", proj, actual, {r: 1.0 for r in RATINGS})
    # sample variance of [0, 2, 4] is 4 (ddof 1); the population variance 8/3 would fail
    assert rows["draw_var_net"].iloc[0] == pytest.approx(4.0)


def _held_rows() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rng = np.random.default_rng(3)
    seasons = [s for s in HELDOUT_SEASONS for _ in range(30)]
    teams = [t for _ in HELDOUT_SEASONS for t in range(1, 31)]
    rows = pd.DataFrame({"origin": "2023-24", "season": seasons, "team_id": teams})
    n = len(rows)
    for r in RATINGS:
        rows[f"proj_{r}"] = rng.normal(size=n)
        rows[f"actual_{r}"] = rows[f"proj_{r}"] + 3.0 * rng.normal(size=n)
        rows[f"noise_var_{r}"] = 0.5
        rows[f"p4_lo_{r}"] = rows[f"proj_{r}"] - 2.0
        rows[f"p4_hi_{r}"] = rows[f"proj_{r}"] + 2.0
    draws = {r: rng.normal(size=(n, 4)) for r in RATINGS}
    return centre_errors(rows), draws


def test_held_levels_before_no_miss_is_computed_without_the_miss() -> None:
    base, draws = _held_rows()
    miss = {r: 3.0 for r in RATINGS}
    out = held_levels(base, draws, base, draws, miss)
    for r in RATINGS:
        lo, hi = level_ends(base, draws, r, 0.0)
        expected = coverage(base[f"e_{r}"].to_numpy(dtype="float64"), lo, hi).to_dict()
        assert expected["hits"] < expected["n"]  # the check has teeth only if misses occur
        assert out[r]["before_no_miss"]["by_season"]["both"] == expected


def _shrunk_held_rows() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Held-out rows before the shrink, and a copy whose projections are halved (the 'after')."""
    base, draws = _held_rows()
    scaled = base.copy()
    for r in RATINGS:
        scaled[f"proj_{r}"] = base[f"proj_{r}"] * 0.5
    return base, centre_errors(scaled), {r: draws[r] * 0.5 for r in RATINGS}


def test_held_levels_after_block_uses_the_scaled_rows_and_draws() -> None:
    base, scaled, scaled_draws = _shrunk_held_rows()
    base_draws = _held_rows()[1]
    miss = {r: 1.0 for r in RATINGS}
    out = held_levels(base, base_draws, scaled, scaled_draws, miss)
    for r in RATINGS:
        lo, hi = level_ends(scaled, scaled_draws, r, miss[r])
        expected = coverage(scaled[f"e_{r}"].to_numpy(dtype="float64"), lo, hi).to_dict()
        wrong_lo, wrong_hi = level_ends(base, base_draws, r, miss[r])
        wrong = coverage(base[f"e_{r}"].to_numpy(dtype="float64"), wrong_lo, wrong_hi).to_dict()
        assert wrong["hits"] != expected["hits"]  # the check has teeth only if they differ
        assert out[r]["after"]["by_season"]["both"] == expected


def test_held_levels_as_published_blocks_use_uncentred_errors() -> None:
    base, _ = _held_rows()
    base = centre_errors(base.assign(actual_ortg=base["actual_ortg"] + 5.0))
    base_draws = _held_rows()[1]
    scaled = base.copy()
    for r in RATINGS:
        scaled[f"proj_{r}"] = base[f"proj_{r}"] * 0.5
    scaled = centre_errors(scaled)
    scaled_draws = {r: base_draws[r] * 0.5 for r in RATINGS}
    out = held_levels(base, base_draws, scaled, scaled_draws, {r: 1.0 for r in RATINGS})
    r = "ortg"
    proj_b = base[f"proj_{r}"].to_numpy(dtype="float64")
    saved = (
        base[f"p4_lo_{r}"].to_numpy(dtype="float64") - proj_b,
        base[f"p4_hi_{r}"].to_numpy(dtype="float64") - proj_b,
    )
    raw = (base[f"actual_{r}"] - base[f"proj_{r}"]).to_numpy(dtype="float64")
    expected = coverage(raw, *saved).to_dict()
    centred = coverage(base[f"e_{r}"].to_numpy(dtype="float64"), *saved).to_dict()
    assert centred["hits"] != expected["hits"]  # the check has teeth only if they differ
    assert out[r]["before_phase4_as_published"]["by_season"]["both"] == expected
    assert out[r]["before_phase4_as_published"]["errors"] == "as published"
    raw_s = (scaled[f"actual_{r}"] - scaled[f"proj_{r}"]).to_numpy(dtype="float64")
    lo_s, hi_s = level_ends(scaled, scaled_draws, r, 1.0)
    assert (
        out[r]["after_as_published"]["by_season"]["both"] == coverage(raw_s, lo_s, hi_s).to_dict()
    )


# --- runner breaks: the learned miss and the held-out points must use the learned factor -----


def _spy_project_all(monkeypatch: pytest.MonkeyPatch, stop_at: int | None = None) -> list[float]:
    """Record the factor of each ``project_all`` call; raise _Stop on call number ``stop_at``."""
    real = app_range.project_all
    factors: list[float] = []

    def spy(fits: Any, factor: float) -> Any:
        factors.append(factor)
        if stop_at is not None and len(factors) == stop_at:
            raise _Stop
        return real(fits, factor)

    monkeypatch.setattr(app_range, "project_all", spy)
    return factors


def _learned_factor(tmp_path: Path) -> float:
    doc = json.loads((tmp_path / "models" / "range.json").read_text())
    factor = float(doc["shrink"]["factor"])
    assert abs(factor - 1.0) > 1e-6  # otherwise the factor 1.0 and the learned one cannot differ
    return factor


def test_run_learns_the_miss_from_the_scaled_projections(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = _forward_fits(tmp_path / "world")
    monkeypatch.setattr(app_range, "git_commit", lambda: "abc123")
    monkeypatch.setattr(app_range, "_tree_state", lambda: "clean")
    _stub_run(monkeypatch, fits, _gate(1.0 + _NOISE))
    factors = _spy_project_all(monkeypatch)
    args = _run_args(tmp_path)
    args.phase4_outputs.mkdir()
    pd.DataFrame({"season": ["2024-25"], "team_id": [1]}).to_parquet(
        args.phase4_outputs / "projection.parquet", index=False
    )
    with pytest.raises(_Stop):
        run(args)
    # call 1 is the unscaled back-test (for the shrink); call 2 is the scaled rows the miss is
    # learned from, so it must carry the learned factor and not 1.0
    assert factors[:2] == [1.0, _learned_factor(tmp_path)]


def test_run_projects_the_held_out_teams_with_the_learned_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fits = _forward_fits(tmp_path / "world")
    monkeypatch.setattr(app_range, "run_backtest", lambda *a, **k: fits)
    monkeypatch.setattr(
        app_range, "forward_stage", lambda *a, **k: {"criterion": _gate(1.0 + _NOISE)}
    )
    monkeypatch.setattr(app_range, "fit_origin", lambda *a, **k: fits[-1])
    monkeypatch.setattr(app_range, "_attach_phase4", lambda rows, phase4: rows)
    monkeypatch.setattr(app_range, "git_commit", lambda: "abc123")
    monkeypatch.setattr(app_range, "_tree_state", lambda: "clean")
    factors = _spy_project_all(monkeypatch, stop_at=4)
    args = _run_args(tmp_path)
    args.phase4_outputs.mkdir()
    pd.DataFrame({"season": ["2024-25"], "team_id": [1]}).to_parquet(
        args.phase4_outputs / "projection.parquet", index=False
    )
    with pytest.raises(_Stop):
        run(args)
    # calls 3 and 4 project the held-out teams: unscaled, then with the learned factor
    assert factors == [1.0, _learned_factor(tmp_path), 1.0, _learned_factor(tmp_path)]


def test_forward_stage_learns_the_miss_from_the_scaled_rows(tmp_path: Path) -> None:
    fits = _forward_fits(tmp_path)
    o = "2010-11"
    base = project_all(fits, 1.0)
    k = learn_shrink(base.rows[base.rows["season"] <= o])["factor"]
    scaled = centre_errors(project_all(fits, k).rows)
    expected = team_miss(scaled[scaled["season"] <= o].reset_index(drop=True))
    unscaled = team_miss(
        centre_errors(base.rows)[lambda r: r["season"] <= o].reset_index(drop=True)
    )
    out = forward_stage(fits, [o])
    for r in RATINGS:
        assert out["by_origin"][o]["miss_sd"][r] == pytest.approx(expected[r], rel=1e-12)
    assert any(abs(expected[r] - unscaled[r]) > 1e-9 for r in RATINGS)  # the choice matters here


def test_disclosure_gives_this_runs_net_hits_without_the_miss_and_shrink() -> None:
    text = app_range._disclosure(36, 60)
    assert text.startswith(
        "The miss and the shrink were added after the first held-out test had shown the ranges "
        "too narrow (without them, 36 of 60 for net in this run). "
    )
    assert "as published" not in text
