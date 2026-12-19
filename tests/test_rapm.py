"""Tests for simnba.rapm: design, ridge fit, bootstrap, prediction and validation."""

import os
from dataclasses import dataclass

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba.config import DUCKDB_PATH
from simnba.rapm import (
    RapmFit,
    bootstrap_rapm,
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
    truth: Truth, seed: int, n_games: int, season: str, game_prefix: str = "g"
) -> pd.DataFrame:
    """Random 5-v-5 stints; rating = BASE + HOME*home + sum O(off) - sum D(def), Poisson points."""
    rng = np.random.default_rng(seed)
    per_game = 12
    n = n_games * per_game
    game = np.repeat(np.arange(n_games), per_game)
    home_team = rng.integers(0, N_TEAMS, n_games)
    away_team = (home_team + rng.integers(1, N_TEAMS, n_games)) % N_TEAMS
    prob = np.ones(ROSTER)
    prob[LOW] = 0.03  # team 0 slot 0 is almost never on court

    def lineups(team: np.ndarray) -> np.ndarray:
        # Gumbel top-k = weighted sampling without replacement, vectorised over stints.
        score = np.log(prob) + rng.gumbel(size=(n, ROSTER))
        slots = np.sort(np.argsort(-score, axis=1)[:, :5], axis=1)
        return np.asarray(team[:, None] * ROSTER + slots)

    h_idx, a_idx = lineups(home_team[game]), lineups(away_team[game])
    h_poss, a_poss = rng.integers(4, 13, n), rng.integers(4, 13, n)
    h_rate = BASE + HOME + truth.o[h_idx].sum(1) - truth.d[a_idx].sum(1)
    a_rate = BASE + truth.o[a_idx].sum(1) - truth.d[h_idx].sum(1)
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
    assert d.x.shape == (2 * 40, 2 * n_players + 1)
    assert d.columns[0] == f"O:{d.players[0]}"
    assert d.columns[n_players] == f"D:{d.players[0]}"
    assert d.columns[-1] == "home_off"
    assert (np.asarray(d.x.sum(axis=1)).ravel() == 11).sum() == 40  # home-offence rows
    assert (np.asarray(d.x.sum(axis=1)).ravel() == 10).sum() == 40  # away-offence rows
    assert len(d.y) == len(d.w) == len(d.groups) == 80


def test_recovery_of_planted_effects(fit: RapmFit, truth: Truth) -> None:
    corr_o = np.corrcoef(_est(fit, "o_rapm"), truth.o)[0, 1]
    corr_d = np.corrcoef(_est(fit, "d_rapm"), truth.d)[0, 1]
    print(f"recovery corr_o={corr_o:.3f} corr_d={corr_d:.3f} home={fit.home_off:.3f} lam={fit.lam}")
    assert corr_o >= 0.9
    assert corr_d >= 0.9
    assert 0 < fit.home_off < 4  # planted +2, slightly shrunk by the ridge penalty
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
    # the low-exposure player is absent from some draws; the high-exposure player from none
    assert a.n_draws_present.iloc[HIGH] == 30
    assert a.n_draws_present.iloc[LOW] <= 30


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
        fit.intercept + fit.home_off + t.loc[home, "o_rapm"].sum() - t.loc[away, "d_rapm"].sum()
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
        intercept=100.0,
        home_off=2.0,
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
    assert v.loc["B1", "se_diff"] == pytest.approx(
        se_mse / (np.sqrt(np.mean(e_1**2)) + np.sqrt(np.mean(e_m**2)))
    )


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
