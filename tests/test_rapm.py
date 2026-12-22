"""Tests for simnba.rapm: design, ridge fit, bootstrap, prediction and validation."""

import os
from collections.abc import Sequence
from dataclasses import dataclass, replace

import duckdb
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from simnba.config import DUCKDB_PATH
from simnba.rapm import (
    RapmFit,
    _gram,
    _nan_percentiles,
    _season_terms,
    _side_prediction,
    _solve,
    bootstrap_rapm,
    bootstrap_rapm_draws,
    fit_rapm,
    predict_offence,
    rapm_design,
    validate_rapm,
)

N_TEAMS = 10
ROSTER = 15
N_PLAYERS = N_TEAMS * ROSTER
PLAYER0 = 1000
BASE = 110.0
HOME = 2.0
LOW, HIGH = 0, 1  # same planted effect, very different exposure
LAMS = [1e2, 1e3, 1e4, 1e5]


@dataclass(frozen=True)
class Truth:
    o: np.ndarray
    d: np.ndarray


def make_truth(seed: int = 7) -> Truth:
    rng = np.random.default_rng(seed)
    o = rng.normal(0, 3, N_PLAYERS)
    d = rng.normal(0, 3, N_PLAYERS)
    o[[LOW, HIGH]] = 6.0
    d[[LOW, HIGH]] = 6.0
    return Truth(o, d)


def make_stints(
    truth: Truth,
    seed: int,
    n_games: int,
    season: str,
    game_prefix: str = "g",
    *,
    base: float = BASE,
    home: float = HOME,
    absent: Sequence[int] = (),
) -> pd.DataFrame:
    """Random 5-v-5 stints; rating = base + home*is_home + sum O(off) - sum D(def), Poisson points.

    ``absent`` lists roster slots (0..ROSTER-1) that never play in this season, so a player can
    be seen in some seasons only.
    """
    rng = np.random.default_rng(seed)
    per_game = 12
    n = n_games * per_game
    game = np.repeat(np.arange(n_games), per_game)
    home_team = rng.integers(0, N_TEAMS, n_games)
    away_team = (home_team + rng.integers(1, N_TEAMS, n_games)) % N_TEAMS
    prob = np.ones(ROSTER)
    prob[LOW] = 0.03  # team 0 slot 0 is almost never on court
    prob[list(absent)] = 0.0

    def lineups(team: np.ndarray) -> np.ndarray:
        # Gumbel top-k = weighted sampling without replacement, vectorised over stints.
        with np.errstate(divide="ignore"):  # absent slots have prob 0, so log = -inf
            score = np.log(prob) + rng.gumbel(size=(n, ROSTER))
        slots = np.sort(np.argsort(-score, axis=1)[:, :5], axis=1)
        return np.asarray(team[:, None] * ROSTER + slots)

    h_idx, a_idx = lineups(home_team[game]), lineups(away_team[game])
    h_poss, a_poss = rng.integers(4, 13, n), rng.integers(4, 13, n)
    h_rate = base + home + truth.o[h_idx].sum(1) - truth.d[a_idx].sum(1)
    a_rate = base + truth.o[a_idx].sum(1) - truth.d[h_idx].sum(1)
    out = pd.DataFrame(
        {
            "game_id": [f"{game_prefix}{g:05d}" for g in game],
            "stint": np.tile(np.arange(per_game), n_games),
            "start": 0,
            "end": 1,
            "home_team_id": home_team[game] + 1,
            "away_team_id": away_team[game] + 1,
        }
    )
    for k in range(5):
        out[f"home_p{k + 1}"] = h_idx[:, k] + PLAYER0
    for k in range(5):
        out[f"away_p{k + 1}"] = a_idx[:, k] + PLAYER0
    out["home_pts"] = rng.poisson(h_rate / 100 * h_poss)
    out["away_pts"] = rng.poisson(a_rate / 100 * a_poss)
    out["home_poss"] = h_poss
    out["away_poss"] = a_poss
    out["season"] = season
    return out


@pytest.fixture(scope="module")
def truth() -> Truth:
    return make_truth()


@pytest.fixture(scope="module")
def train(truth: Truth) -> pd.DataFrame:
    return make_stints(truth, seed=1, n_games=2000, season="2023-24")


@pytest.fixture(scope="module")
def fit(train: pd.DataFrame) -> RapmFit:
    return fit_rapm(train, lams=LAMS)


def _est(fit: RapmFit, col: str) -> np.ndarray:
    t = fit.table.set_index("player_id").sort_index()
    return t[col].to_numpy()


def test_design_shape_and_columns(train: pd.DataFrame) -> None:
    d = rapm_design(train.head(40))
    n_players = len(d.players)
    assert d.players == sorted(d.players)
    assert d.x.shape == (2 * 40, 2 * n_players + 2)  # one level + one home column
    assert d.columns[0] == f"O:{d.players[0]}"
    assert d.columns[n_players] == f"D:{d.players[0]}"
    assert d.columns[-2:] == ["level:2023-24", "home_off:2023-24"]
    assert (np.asarray(d.x.sum(axis=1)).ravel() == 12).sum() == 40  # home-offence rows
    assert (np.asarray(d.x.sum(axis=1)).ravel() == 11).sum() == 40  # away-offence rows
    assert len(d.y) == len(d.w) == len(d.groups) == 80


def test_recovery_of_planted_effects(fit: RapmFit, truth: Truth) -> None:
    corr_o = np.corrcoef(_est(fit, "o_rapm"), truth.o)[0, 1]
    corr_d = np.corrcoef(_est(fit, "d_rapm"), truth.d)[0, 1]
    home = fit.home["2023-24"]
    print(f"recovery corr_o={corr_o:.3f} corr_d={corr_d:.3f} home={home:.3f} lam={fit.lam}")
    assert corr_o >= 0.9
    assert corr_d >= 0.9
    assert home == pytest.approx(HOME, abs=0.5)  # planted +2, unpenalised
    assert fit.seed == 42
    assert fit.seasons == ("2023-24",)
    # net = O + D on the table
    t = fit.table
    assert np.allclose(t["net_rapm"], t["o_rapm"] + t["d_rapm"])


def test_sign_convention_good_defender_is_positive(fit: RapmFit) -> None:
    d = fit.table.set_index("player_id")["d_rapm"]
    assert d[PLAYER0 + HIGH] > 0  # planted D = +6 reduces opponents' points


def test_low_possession_player_shrinks_more(fit: RapmFit) -> None:
    t = fit.table.set_index("player_id")
    low, high = t.loc[PLAYER0 + LOW], t.loc[PLAYER0 + HIGH]
    assert low.poss_o < 0.1 * high.poss_o
    assert abs(low.o_rapm) < 0.5 * abs(high.o_rapm)
    assert abs(low.d_rapm) < 0.5 * abs(high.d_rapm)
    assert bool(low.low_info) and not bool(high.low_info)


def test_zero_possession_rows_dropped_and_counted() -> None:
    rows = {
        "game_id": ["a", "a", "b"],
        "stint": [0, 1, 0],
        "home_team_id": 1,
        "away_team_id": 2,
        "home_pts": [4, 3, 2],
        "away_pts": [2, 5, 0],
        "home_poss": [2, 0, 3],
        "away_poss": [2, 3, 0],
        "season": "2023-24",
    }
    for k in range(5):
        rows[f"home_p{k + 1}"] = 10 + k
        rows[f"away_p{k + 1}"] = 20 + k
    d = rapm_design(pd.DataFrame(rows))
    # 6 offence rows, two with zero possessions: home of a1 (3 pts) and away of b0 (0 pts)
    assert d.n_dropped_zero_poss == 2
    assert d.pts_dropped_zero_poss == 3
    assert len(d.y) == 4
    assert (d.w > 0).all()


def test_zero_possession_points_counted_exactly() -> None:
    rows = {
        "game_id": ["a"],
        "stint": [0],
        "home_team_id": 1,
        "away_team_id": 2,
        "home_pts": [3],
        "away_pts": [5],
        "home_poss": [0],
        "away_poss": [4],
        "season": "2023-24",
    }
    for k in range(5):
        rows[f"home_p{k + 1}"] = 10 + k
        rows[f"away_p{k + 1}"] = 20 + k
    d = rapm_design(pd.DataFrame(rows))
    assert (d.n_dropped_zero_poss, d.pts_dropped_zero_poss) == (1, 3)
    assert len(d.y) == 1 and d.y[0] == pytest.approx(125.0)


@pytest.mark.parametrize("season", ["2024-25", "2025-26"])
def test_heldout_season_is_refused(train: pd.DataFrame, season: str) -> None:
    bad = train.head(60).assign(season=season)
    with pytest.raises(ValueError, match="held-out"):
        fit_rapm(bad, lams=[1e3])


def test_missing_season_column_is_refused(train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="season"):
        fit_rapm(train.head(60).drop(columns="season"), lams=[1e3])


def test_bootstrap_deterministic_and_covers_truth(
    fit: RapmFit, train: pd.DataFrame, truth: Truth
) -> None:
    a = bootstrap_rapm(train, fit, B=30, seed=42)
    b = bootstrap_rapm(train, fit, B=30, seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert list(a.columns) == [
        "player_id",
        "o_lo",
        "o_hi",
        "d_lo",
        "d_hi",
        "net_lo",
        "net_hi",
        "n_draws_present",
    ]
    a = a.sort_values("player_id").reset_index(drop=True)
    o_cover = ((a.o_lo <= truth.o) & (truth.o <= a.o_hi)).mean()
    d_cover = ((a.d_lo <= truth.d) & (truth.d <= a.d_hi)).mean()
    print(f"bootstrap coverage o={o_cover:.3f} d={d_cover:.3f}")
    assert o_cover >= 0.75
    assert d_cover >= 0.75
    assert (a.o_lo <= a.o_hi).all()
    # HIGH plays in many games, so every draw contains it
    assert a.n_draws_present.iloc[HIGH] == 30


def _frozen_bootstrap_rapm(stints: pd.DataFrame, fit: RapmFit, B: int, seed: int) -> pd.DataFrame:
    """Verbatim copy of ``bootstrap_rapm`` before it was split, to prove the refactor is exact."""
    d = rapm_design(stints)
    p = len(d.players)
    games, game_idx = np.unique(d.groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    o = np.full((B, p), np.nan)
    dd = np.full((B, p), np.nan)
    for b in range(B):
        counts = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games))
        w = d.w * counts[game_idx]
        xtwx, xtwy = _gram(d.x, d.y, w)
        coef = _solve(xtwx, xtwy, fit.lam, d.n_penalised)
        exposure = np.asarray(d.x.T @ w).ravel()
        o[b] = np.where(exposure[:p] > 0, coef[:p], np.nan)
        dd[b] = np.where(exposure[p : 2 * p] > 0, -coef[p : 2 * p], np.nan)
    net = o + dd
    out = pd.DataFrame({"player_id": d.players})
    for name, draws in (("o", o), ("d", dd), ("net", net)):
        lo, hi = _nan_percentiles(draws)
        out[f"{name}_lo"], out[f"{name}_hi"] = lo, hi
    out["n_draws_present"] = np.isfinite(net).sum(axis=0).astype("int64")
    return out


def test_bootstrap_output_unchanged_by_refactor(fit: RapmFit, train: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(
        bootstrap_rapm(train, fit, B=20, seed=42),
        _frozen_bootstrap_rapm(train, fit, B=20, seed=42),
        check_exact=True,
    )


def test_bootstrap_draws_shape_order_and_determinism(fit: RapmFit, train: pd.DataFrame) -> None:
    o1, d1 = bootstrap_rapm_draws(train, fit, B=12, seed=42)
    o2, d2 = bootstrap_rapm_draws(train, fit, B=12, seed=42)
    o3, _ = bootstrap_rapm_draws(train, fit, B=12, seed=43)
    assert o1.shape == d1.shape == (12, len(fit.table))
    np.testing.assert_array_equal(o1, o2)
    np.testing.assert_array_equal(d1, d2)
    assert not np.array_equal(o1, o3, equal_nan=True)
    # the percentile summary is built from exactly these draws, in fit.table order
    lo, hi = _nan_percentiles(o1)
    summary = bootstrap_rapm(train, fit, B=12, seed=42)
    assert list(summary["player_id"]) == [int(v) for v in fit.table["player_id"]]
    np.testing.assert_array_equal(summary["o_lo"].to_numpy(), lo)
    np.testing.assert_array_equal(summary["o_hi"].to_numpy(), hi)


def test_bootstrap_draw_means_track_point_estimate(fit: RapmFit, train: pd.DataFrame) -> None:
    o, d = bootstrap_rapm_draws(train, fit, B=60, seed=42)
    t = fit.table
    # Players present in every draw. A game bootstrap re-weights the same data, so the draw mean
    # should differ from the full-data estimate only by Monte Carlo error sd/sqrt(B). In those
    # units |z| averages 0.8 for pure noise (measured 0.85); over ~150 players the maximum of
    # |z| exceeds 4.5 with probability about 1e-3 (measured 3.4). Bounds: mean < 1.2, max < 4.5.
    full = np.isfinite(o).all(axis=0)
    assert full.sum() > 0.8 * len(t)
    for draws, col in ((o, "o_rapm"), (d, "d_rapm")):
        z = (draws[:, full].mean(axis=0) - t[col].to_numpy()[full]) / (
            draws[:, full].std(axis=0, ddof=1) / np.sqrt(len(draws))
        )
        assert np.abs(z).mean() < 1.2
        assert np.abs(z).max() < 4.5


def test_bootstrap_draws_reject_stints_that_do_not_match_fit(
    fit: RapmFit, train: pd.DataFrame
) -> None:
    with pytest.raises(ValueError, match="different players"):
        bootstrap_rapm_draws(train.head(300), fit, B=3)


def test_bootstrap_player_absent_from_some_draws_is_nan_not_zero(train: pd.DataFrame) -> None:
    rare = 99999
    sub = train[train.game_id < "g00300"].copy()
    sub.loc[sub.index[5], "home_p1"] = rare  # one stint in one game
    f = fit_rapm(sub, lams=[1e3])
    b = bootstrap_rapm(sub, f, B=30, seed=42).set_index("player_id")
    # a draw misses that game with probability about 0.37, so the player is in some draws only
    assert 0 < b.loc[rare, "n_draws_present"] < 30
    assert b.loc[rare, ["o_lo", "o_hi"]].notna().all()
    assert (b.drop(index=rare)["n_draws_present"] == 30).sum() > 0


def test_bootstrap_rejects_stints_that_do_not_match_fit(fit: RapmFit, train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="players"):
        bootstrap_rapm(train.head(300), fit, B=3)


def test_lambda_edge_flag(train: pd.DataFrame) -> None:
    sub = train[train.game_id < "g00600"]
    # Heavy shrinkage only: the best of the grid is its smallest value, so the edge is hit.
    edge = fit_rapm(sub, lams=[1e7, 1e8, 1e9])
    assert edge.lam == 1e7 and edge.lam_at_edge
    inner = fit_rapm(sub, lams=[1e1, 1e3, 1e5, 1e7, 1e9])
    assert not inner.lam_at_edge
    assert list(inner.cv_table.columns) == ["lam", "cv_mse", "cv_se"]
    assert len(inner.cv_table) == 5


def test_predict_offence_signs_and_unseen_players(fit: RapmFit, truth: Truth) -> None:
    new = make_stints(truth, seed=5, n_games=3, season="2023-24").head(4).copy()
    new.loc[new.index[0], "home_p1"] = 99999  # a player the fit never saw
    pred = predict_offence(fit, new)
    assert len(pred) == 8
    assert pred["n_unseen"].tolist() == [1, 0, 0, 0, 1, 0, 0, 0]  # one row per side of stint 0
    t = fit.table.set_index("player_id")
    r = new.iloc[1]
    home = [int(r[f"home_p{k}"]) for k in range(1, 6)]
    away = [int(r[f"away_p{k}"]) for k in range(1, 6)]
    expected = (
        fit.level["2023-24"]
        + fit.home["2023-24"]
        + t.loc[home, "o_rapm"].sum()
        - t.loc[away, "d_rapm"].sum()
    )
    got = pred[(pred.stint == r.stint) & (pred.offence == "home")]["pred"].iloc[0]
    assert got == pytest.approx(expected)


def test_validate_beats_league_average_on_planted_data(
    fit: RapmFit, truth: Truth, train: pd.DataFrame
) -> None:
    held = make_stints(truth, seed=3, n_games=800, season="2024-25", game_prefix="h")
    # team rating from the planted effects, as a stand-in for last season's net rating
    team_net = pd.DataFrame(
        {
            "team_id": np.arange(1, N_TEAMS + 1),
            "net": [
                (truth.o + truth.d)[t * ROSTER : (t + 1) * ROSTER].mean() * 5
                for t in range(N_TEAMS)
            ],
        }
    )
    v = validate_rapm(fit, held, team_net.iloc[1:])  # team 1 missing
    assert list(v.predictor) == ["model", "B1", "B2"]
    r = v.set_index("predictor")
    print(v.to_string())
    assert r.loc["model", "rmse"] < r.loc["B1", "rmse"]
    assert r.loc["B1", "rmse_diff"] > 0 and r.loc["B1", "se_diff"] > 0
    assert r.loc["B2", "n_missing_team"] > 0
    assert r.loc["model", "n_missing_team"] == 0
    assert np.isnan(r.loc["model", "se_diff"])
    assert r.loc["B1", "se_diff_iid"] > 0 and r.loc["B1", "n_games"] == held["game_id"].nunique()


def test_validate_refuses_training_season(fit: RapmFit, train: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="training season"):
        validate_rapm(fit, train.head(20), pd.DataFrame({"team_id": [1], "net": [0.0]}))


def _hand_fit() -> RapmFit:
    home_ids, away_ids = [1, 2, 3, 4, 5], [6, 7, 8, 9, 10]
    table = pd.DataFrame(
        {
            "player_id": home_ids + away_ids,
            "o_rapm": [1.0] * 5 + [0.0] * 5,
            "d_rapm": [0.5] * 5 + [1.0] * 5,
            "net_rapm": [1.5] * 5 + [1.0] * 5,
            "poss_o": 100.0,
            "poss_d": 100.0,
            "low_info": True,
        }
    )
    return RapmFit(
        table=table,
        level={"2023-24": 100.0},
        home={"2023-24": 2.0},
        lam=1.0,
        lam_at_edge=False,
        cv_table=pd.DataFrame({"lam": [1.0], "cv_mse": [0.0], "cv_se": [0.0]}),
        seasons=("2023-24",),
        seed=42,
        n_rows=0,
        n_dropped_zero_poss=0,
        pts_dropped_zero_poss=0,
        train_mean_margin=1.0,
    )


def test_validate_hand_computed_three_stints() -> None:
    rows = {
        "game_id": ["a", "a", "b"],
        "stint": [0, 1, 0],
        "home_team_id": 100,
        "away_team_id": 200,
        "home_pts": [10, 5, 9],
        "away_pts": [8, 10, 9],
        "home_poss": [10, 10, 8],
        "away_poss": [10, 10, 12],
        "season": "2024-25",
    }
    for k in range(5):
        rows[f"home_p{k + 1}"] = 1 + k
        rows[f"away_p{k + 1}"] = 6 + k
    stints = pd.DataFrame(rows)
    net = pd.DataFrame({"team_id": [100, 200], "net": [3.0, -1.0]})
    v = validate_rapm(_hand_fit(), stints, net).set_index("predictor")
    # model: home 100+2+5-5 = 102, away 100+0-2.5 = 97.5, margin 4.5
    # stint margins 20, -50, 0 (all p-bar 10); B1 = 1; B2 = 1 + (3 - -1) = 5
    margin = np.array([20.0, -50.0, 0.0])
    e_m, e_1, e_2 = margin - 4.5, margin - 1.0, margin - 5.0
    assert v.loc["model", "rmse"] == pytest.approx(np.sqrt(np.mean(e_m**2)))
    assert v.loc["B1", "rmse"] == pytest.approx(np.sqrt(np.mean(e_1**2)))
    assert v.loc["B2", "rmse"] == pytest.approx(np.sqrt(np.mean(e_2**2)))
    assert v["n_stints"].tolist() == [3, 3, 3]
    assert v["poss"].tolist() == [30.0, 30.0, 30.0]
    d = e_1**2 - e_m**2
    se_mse = np.sqrt(np.sum(100 * (d - d.mean()) ** 2)) / 30
    assert v.loc["B1", "rmse_diff"] == pytest.approx(
        np.sqrt(np.mean(e_1**2)) - np.sqrt(np.mean(e_m**2))
    )
    assert v.loc["B1", "se_diff_iid"] == pytest.approx(
        se_mse / (np.sqrt(np.mean(e_1**2)) + np.sqrt(np.mean(e_m**2)))
    )
    # Game-clustered (CR1): z_u = pbar_u (d_u - dbar) summed within game; games a = {0, 1}, b = {2}.
    z = 10 * (d - d.mean())
    s_a, s_b = z[0] + z[1], z[2]
    se_mse_cl = np.sqrt(2 / 1 * (s_a**2 + s_b**2)) / 30
    assert v.loc["B1", "se_diff"] == pytest.approx(
        se_mse_cl / (np.sqrt(np.mean(e_1**2)) + np.sqrt(np.mean(e_m**2)))
    )
    assert v["n_games"].tolist() == [2, 2, 2]
    assert np.isnan(v.loc["model", "se_diff"]) and np.isnan(v.loc["model", "se_diff_iid"])


def test_validate_clustered_se_equals_iid_when_every_game_has_one_stint() -> None:
    rows = {
        "game_id": ["a", "b", "c", "d"],
        "stint": [0, 0, 0, 0],
        "home_team_id": 100,
        "away_team_id": 200,
        "home_pts": [10, 5, 9, 7],
        "away_pts": [8, 10, 9, 12],
        "home_poss": [10, 10, 8, 11],
        "away_poss": [10, 10, 12, 9],
        "season": "2024-25",
    }
    for k in range(5):
        rows[f"home_p{k + 1}"] = 1 + k
        rows[f"away_p{k + 1}"] = 6 + k
    net = pd.DataFrame({"team_id": [100, 200], "net": [3.0, -1.0]})
    v = validate_rapm(_hand_fit(), pd.DataFrame(rows), net).set_index("predictor")
    g = 4
    for name in ("B1", "B2"):
        assert v.loc[name, "se_diff"] == pytest.approx(
            v.loc[name, "se_diff_iid"] * np.sqrt(g / (g - 1))
        )


def test_validate_clustered_se_is_larger_when_stints_in_a_game_share_their_error() -> None:
    # Two games of three stints; within a game every stint has the same sign of d, so the
    # clustered SE must exceed the iid SE.
    rows = {
        "game_id": ["a"] * 3 + ["b"] * 3,
        "stint": [0, 1, 2] * 2,
        "home_team_id": 100,
        "away_team_id": 200,
        "home_pts": [20, 20, 20, 0, 0, 0],
        "away_pts": [0, 0, 0, 20, 20, 20],
        "home_poss": 10,
        "away_poss": 10,
        "season": "2024-25",
    }
    for k in range(5):
        rows[f"home_p{k + 1}"] = 1 + k
        rows[f"away_p{k + 1}"] = 6 + k
    net = pd.DataFrame({"team_id": [100, 200], "net": [0.0, 0.0]})
    v = validate_rapm(_hand_fit(), pd.DataFrame(rows), net).set_index("predictor")
    assert v.loc["B1", "se_diff"] > v.loc["B1", "se_diff_iid"]


def test_validate_drops_stints_without_possessions() -> None:
    rows = {
        "game_id": ["a", "a"],
        "stint": [0, 1],
        "home_team_id": 100,
        "away_team_id": 200,
        "home_pts": [10, 2],
        "away_pts": [8, 0],
        "home_poss": [10, 0],
        "away_poss": [10, 0],
        "season": "2024-25",
    }
    for k in range(5):
        rows[f"home_p{k + 1}"] = 1 + k
        rows[f"away_p{k + 1}"] = 6 + k
    net = pd.DataFrame({"team_id": [100, 200], "net": [0.0, 0.0]})
    v = validate_rapm(_hand_fit(), pd.DataFrame(rows), net)
    assert v["n_stints"].tolist() == [1, 1, 1]


HOME_COLS = [f"home_p{k}" for k in range(1, 6)]
AWAY_COLS = [f"away_p{k}" for k in range(1, 6)]


def _one_stint(home_ids: list[int], home_pts: float, away_pts: float) -> pd.DataFrame:
    """One held-out stint of 20 possessions a side, so the margin is 5 * (home_pts - away_pts)."""
    row: dict[str, object] = {
        "game_id": "a",
        "stint": 0,
        "home_team_id": 100,
        "away_team_id": 200,
        "home_pts": home_pts,
        "away_pts": away_pts,
        "home_poss": 20.0,
        "away_poss": 20.0,
        "season": "2024-25",
    }
    row.update(dict(zip(HOME_COLS, home_ids, strict=True)))
    row.update({c: 6 + k for k, c in enumerate(AWAY_COLS)})
    return pd.DataFrame([row])


def test_validate_predicted_margin_uses_signed_terms_and_counts_unseen_player() -> None:
    # Hand fit: home offence 100 + 2 + 5 * 1.0 - 5 * 1.0 = 102, away offence 100 + 5 * 0 - 5 * 0.5
    # = 97.5, so the predicted margin is 4.5. The margin is 5, so the model RMSE is 0.5.
    net = pd.DataFrame({"team_id": [100, 200], "net": [0.0, 0.0]})
    v = validate_rapm(_hand_fit(), _one_stint([1, 2, 3, 4, 5], 11.0, 10.0), net)
    assert v.set_index("predictor").loc["model", "rmse"] == pytest.approx(0.5)
    assert v.set_index("predictor").loc["model", "n_unseen_players"] == 0

    # A home player the fit never saw adds 0: home offence 101, away offence 100 - 4 * 0.5 = 98,
    # predicted margin 3, so the model RMSE is 2.
    v = validate_rapm(_hand_fit(), _one_stint([99999, 2, 3, 4, 5], 11.0, 10.0), net)
    assert v.set_index("predictor").loc["model", "rmse"] == pytest.approx(2.0)
    assert v.set_index("predictor").loc["model", "n_unseen_players"] == 1


def test_side_prediction_adds_known_terms_and_counts_unseen_per_row() -> None:
    stints = _one_stint([99999, 2, 3, 4, 5], 11.0, 10.0)
    pred, unseen = _side_prediction(_hand_fit(), stints, HOME_COLS, AWAY_COLS, 1.0)
    # 100 + 2 (home term) + 4 known home offence (1.0 each) - 5 away defence (1.0 each) = 101
    assert pred.tolist() == pytest.approx([101.0])
    assert unseen.tolist() == [1]
    pred, unseen = _side_prediction(_hand_fit(), stints, AWAY_COLS, HOME_COLS, 0.0)
    # 100 + 0 + 0 away offence - 4 known home defenders (0.5 each) = 98; the unseen home
    # player is a defender on this side, so it is counted here too
    assert pred.tolist() == pytest.approx([98.0])
    assert unseen.tolist() == [1]


def test_season_terms_uses_own_season_and_latest_training_season_for_unknown() -> None:
    fit = replace(
        _hand_fit(),
        seasons=("2022-23", "2023-24"),
        level={"2022-23": 90.0, "2023-24": 100.0},
        home={"2022-23": 1.0, "2023-24": 2.0},
    )
    stints = pd.DataFrame({"season": ["2022-23", "2023-24", "2019-20", "2030-31"]})
    level, home, fallback = _season_terms(fit, stints)
    np.testing.assert_array_equal(level, [90.0, 100.0, 100.0, 100.0])
    np.testing.assert_array_equal(home, [1.0, 2.0, 2.0, 2.0])
    np.testing.assert_array_equal(fallback, [False, False, True, True])


def _weighted_residual(ctrl: np.ndarray, w: np.ndarray, target: np.ndarray) -> np.ndarray:
    coef = np.linalg.solve(
        ctrl.T @ (w[:, None] * ctrl), ctrl.T @ (w[:, None] * target.reshape(len(w), -1))
    )
    return np.asarray(target - (ctrl @ coef).reshape(target.shape))


def test_matches_sklearn_ridge_with_unpenalised_intercept_and_home(train: pd.DataFrame) -> None:
    """Single season: the exact solve equals sklearn Ridge on the same objective, to 1e-6.

    sklearn penalises every column except the intercept, so the unpenalised home column is
    handled by Frisch-Waugh: residualise y and the player columns on [1, home_off] (weighted),
    ridge the player block without intercept, then recover level and home by weighted least
    squares on the player-adjusted response.
    """
    sub = train[train.game_id < "g00100"]
    f = fit_rapm(sub, lams=[3e3])
    d = rapm_design(sub)
    p = len(d.players)
    dense = d.x.toarray()
    players, ctrl = dense[:, : 2 * p], dense[:, 2 * p :]
    y_res = _weighted_residual(ctrl, d.w, d.y)
    x_res = _weighted_residual(ctrl, d.w, players)
    ridge = Ridge(alpha=3e3, fit_intercept=False, solver="cholesky")
    ridge.fit(x_res, y_res, sample_weight=d.w)
    coef = np.asarray(ridge.coef_)
    got = f.table.set_index("player_id").loc[d.players]
    gap = max(
        float(np.abs(got["o_rapm"].to_numpy() - coef[:p]).max()),
        float(np.abs(got["d_rapm"].to_numpy() + coef[p:]).max()),
    )
    level_home = np.linalg.solve(
        ctrl.T @ (d.w[:, None] * ctrl), ctrl.T @ (d.w * (d.y - players @ coef))
    )
    print(f"sklearn agreement: max |coef gap| = {gap:.2e}")
    assert gap < 1e-6
    assert f.level["2023-24"] == pytest.approx(level_home[0], abs=1e-6)
    assert f.home["2023-24"] == pytest.approx(level_home[1], abs=1e-6)


ERAS = ("2020-21", "2021-22", "2022-23")
ERA_BASE = (100.0, 108.0, 116.0)  # 8 per 100 apart
ERA_HOME = (3.0, 2.0, 1.0)
EARLY_ONLY = (10, 11, 12)  # roster slots seen only in the first season
LATE_ONLY = (13, 14)  # roster slots seen only in the last season
ABSENT = (LATE_ONLY, (*EARLY_ONLY, *LATE_ONLY), EARLY_ONLY)


@pytest.fixture(scope="module")
def eras(truth: Truth) -> pd.DataFrame:
    parts = [
        make_stints(
            truth,
            10 + k,
            700,
            ERAS[k],
            f"e{k}",
            base=ERA_BASE[k],
            home=ERA_HOME[k],
            absent=ABSENT[k],
        )
        for k in range(3)
    ]
    return pd.concat(parts, ignore_index=True)


def _late_bias(f: RapmFit, truth: Truth) -> tuple[float, float]:
    """Mean estimate minus mean planted effect over the players seen only in the last season."""
    ids = [PLAYER0 + t * ROSTER + s for t in range(N_TEAMS) for s in LATE_ONLY]
    t = f.table.set_index("player_id").loc[ids]
    idx = np.array(ids) - PLAYER0
    return (
        float(t["o_rapm"].mean() - truth.o[idx].mean()),
        float(t["d_rapm"].mean() - truth.d[idx].mean()),
    )


def test_pooled_recovery_has_no_era_bias_and_single_level_does(
    eras: pd.DataFrame, truth: Truth
) -> None:
    pooled = fit_rapm(eras, lams=LAMS)
    single = fit_rapm(eras.assign(season=ERAS[0]), lams=LAMS)
    o_bias, d_bias = _late_bias(pooled, truth)
    so_bias, sd_bias = _late_bias(single, truth)
    print(
        f"late-only mean bias per 100: pooled O {o_bias:+.3f} D {d_bias:+.3f}; "
        f"single level O {so_bias:+.3f} D {sd_bias:+.3f}"
    )
    # 1.0 is about 3 SE of the mean of 20 late-only estimates (planted SD 3, shrunk), and well
    # below the single-level bias of about 3
    assert abs(o_bias) < 1.0 and abs(d_bias) < 1.0
    late = [PLAYER0 + t * ROSTER + s for t in range(N_TEAMS) for s in LATE_ONLY]
    lt = pooled.table.set_index("player_id").loc[late]
    lidx = np.array(late) - PLAYER0
    # a shrink-everything-to-zero estimator has no bias but no correlation either
    assert np.corrcoef(lt["o_rapm"], truth.o[lidx])[0, 1] >= 0.6
    assert np.corrcoef(lt["d_rapm"], truth.d[lidx])[0, 1] >= 0.6
    assert abs(so_bias) > 2 * abs(o_bias) and abs(so_bias) > 2.0
    assert abs(sd_bias) > 2 * abs(d_bias) and abs(sd_bias) > 2.0
    print(f"levels {pooled.level} home {pooled.home} lam {pooled.lam}")
    assert pooled.seasons == ERAS
    for k, season in enumerate(ERAS):
        assert pooled.level[season] - pooled.level[ERAS[0]] == pytest.approx(
            ERA_BASE[k] - ERA_BASE[0],
            abs=1.0,  # ridge shrinks each season's roster mean toward 0; the level absorbs the rest
        )
        assert pooled.home[season] == pytest.approx(ERA_HOME[k], abs=1.5)
    # players on court in all three seasons (slots 1..9; slot 0 is the low-exposure one)
    full = np.array([i % ROSTER in range(1, 10) for i in range(N_PLAYERS)])
    assert np.corrcoef(_est(pooled, "o_rapm")[full], truth.o[full])[0, 1] >= 0.9
    assert np.corrcoef(_est(pooled, "d_rapm")[full], truth.d[full])[0, 1] >= 0.9


def test_unseen_season_uses_latest_training_season_and_is_counted(
    eras: pd.DataFrame, truth: Truth
) -> None:
    f = fit_rapm(eras, lams=[1e3])
    assert f.level[ERAS[0]] != f.level[ERAS[2]]
    new = make_stints(truth, seed=5, n_games=2, season="2024-25").head(3)
    pred = predict_offence(f, new)
    assert pred["season_fallback"].all()
    t = f.table.set_index("player_id")
    r = new.iloc[0]
    home = [int(r[f"home_p{k}"]) for k in range(1, 6)]
    away = [int(r[f"away_p{k}"]) for k in range(1, 6)]
    expected = (
        f.level[ERAS[2]]
        + f.home[ERAS[2]]
        + t.loc[home, "o_rapm"].sum()
        - t.loc[away, "d_rapm"].sum()
    )
    got = pred[(pred.stint == r.stint) & (pred.offence == "home")]["pred"].iloc[0]
    assert got == pytest.approx(expected)
    assert not predict_offence(f, eras.head(3))["season_fallback"].any()


def test_validate_counts_season_fallback(fit: RapmFit, truth: Truth) -> None:
    held = make_stints(truth, seed=3, n_games=20, season="2024-25", game_prefix="h")
    v = validate_rapm(fit, held, pd.DataFrame({"team_id": [1], "net": [0.0]}))
    assert v["n_season_fallback"].tolist() == [len(held), 0, 0]


def test_non_positive_definite_system_raises(train: pd.DataFrame) -> None:
    # A season whose every row has zero possessions leaves an empty level column.
    empty = train.head(24).assign(season="2022-23", home_poss=0, away_poss=0)
    mixed = pd.concat([train.head(200), empty], ignore_index=True)
    with pytest.raises(ValueError, match="positive definite"):
        fit_rapm(mixed, lams=[1e3])


@pytest.mark.parametrize("col", ["home_team_id", "away_team_id", "stint"])
def test_require_checks_team_and_stint_columns(train: pd.DataFrame, col: str) -> None:
    with pytest.raises(ValueError, match=col):
        rapm_design(train.head(20).drop(columns=col))


def test_duplicate_team_in_prev_net_raises(fit: RapmFit, truth: Truth) -> None:
    held = make_stints(truth, seed=3, n_games=5, season="2024-25", game_prefix="h")
    dup = pd.DataFrame({"team_id": [1, 1, 2], "net": [0.0, 1.0, 2.0]})
    with pytest.raises(ValueError, match="duplicate"):
        validate_rapm(fit, held, dup)


REAL_DB = os.environ.get("SIMNBA_DUCKDB")


@pytest.mark.skipif(not REAL_DB, reason="SIMNBA_DUCKDB not set")
def test_real_2023_24_fit_runs() -> None:
    from simnba.stints import build_season_stints

    con = duckdb.connect(REAL_DB or str(DUCKDB_PATH), read_only=True)
    try:
        stints, _ = build_season_stints(con, "2023-24")
    finally:
        con.close()
    fit = fit_rapm(stints)
    assert fit.n_rows + fit.n_dropped_zero_poss == 2 * len(stints)
    assert fit.table["net_rapm"].notna().all()
    assert fit.seed == 42
