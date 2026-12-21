"""Tests for simnba.simulator: points distribution, tilt, usage rescale, simulation, scoring."""

import math

import numpy as np
import pandas as pd
import pytest

from simnba.simulator import (
    _interp_cdf,
    _points_table,
    fit_margin_normal,
    fit_rating_logistic,
    lineup_table,
    normal_prob,
    points_distribution,
    rating_logistic_prob,
    reliability,
    score_probs,
    simulate_games,
    tilt,
    usage_adjustment,
)
from simnba.usage_curve import UsageCurve

PI = np.array([0.45, 0.10, 0.28, 0.14, 0.03])


def _stint(home_pts: int, home_poss: int, away_pts: int, away_poss: int) -> dict[str, object]:
    return {
        "game_id": "1", "stint": 0, "home_team_id": 1, "away_team_id": 2,
        "home_p1": 1, "home_p2": 2, "home_p3": 3, "home_p4": 4, "home_p5": 5,
        "away_p1": 6, "away_p2": 7, "away_p3": 8, "away_p4": 9, "away_p5": 10,
        "home_pts": home_pts, "away_pts": away_pts,
        "home_poss": home_poss, "away_poss": away_poss, "season": "2023-24",
    }  # fmt: skip


def test_points_distribution_counts_one_possession_rows_and_drops_over_four() -> None:
    stints = pd.DataFrame(
        [
            _stint(0, 1, 2, 1),  # two usable rows: 0 and 2 points
            _stint(2, 1, 5, 1),  # 2 usable, 5 points dropped
            _stint(3, 2, 3, 0),  # not single-possession rows
        ]
    )
    pi, n_rows, n_dropped = points_distribution(stints)
    assert n_rows == 4
    assert n_dropped == 1
    assert pi.shape == (5,)
    np.testing.assert_allclose(pi, [1 / 3, 0, 2 / 3, 0, 0])
    assert pi.sum() == pytest.approx(1.0)


def test_tilt_hits_requested_mean_exactly() -> None:
    mu = np.array([0.05, 0.6, 1.0, 1.2, 1.9, 3.0, 3.99999])
    p = tilt(PI, mu)
    assert p.shape == (len(mu), 5)
    np.testing.assert_allclose(p.sum(axis=1), 1.0, atol=1e-12)
    assert np.all(np.abs(p @ np.arange(5) - mu) < 1e-9)
    assert np.all(p >= 0)


def test_tilt_at_own_mean_returns_pi() -> None:
    p = tilt(PI, np.array([float(PI @ np.arange(5))]))
    np.testing.assert_allclose(p[0], PI, atol=1e-9)


def test_tilt_respects_zero_mass_support() -> None:
    pi = np.array([0.5, 0.0, 0.3, 0.2, 0.0])
    p = tilt(pi, np.array([1.0]))
    assert p[0, 1] == 0.0 and p[0, 4] == 0.0
    assert abs(p[0] @ np.arange(5) - 1.0) < 1e-9


@pytest.mark.parametrize("mu", [0.0, -0.1, 4.0, 4.5])
def test_tilt_rejects_mean_outside_open_support(mu: float) -> None:
    with pytest.raises(ValueError, match="outside"):
        tilt(PI, np.array([mu]))


def test_lineup_table_sorts_players_and_sums_possessions_by_side() -> None:
    a = _stint(2, 10, 3, 8)
    b = _stint(0, 4, 1, 5)
    b["home_p1"], b["home_p2"] = 2, 1  # same home five in a different order
    out = lineup_table(pd.DataFrame([a, b]))
    key = ["season", "team_id", "side", "p1", "p2", "p3", "p4", "p5"]
    got = out.set_index(key)["weight"]
    assert got[("2023-24", 1, "o", 1, 2, 3, 4, 5)] == 14  # own possessions, both stints
    assert got[("2023-24", 1, "d", 1, 2, 3, 4, 5)] == 13  # opponent possessions faced
    assert got[("2023-24", 2, "o", 6, 7, 8, 9, 10)] == 13
    assert got[("2023-24", 2, "d", 6, 7, 8, 9, 10)] == 14
    assert len(out) == 4


def _curve() -> UsageCurve:
    # g(u) = u - 0.2 exactly: linear basis, coef 0.1 on z = (u - 0.2) / 0.1.
    return UsageCurve(
        basis="linear", knots=(), center=0.2, scale=0.1, coef=(0.1,), band={}, k=0.44,
        seed=42, n_boot=0, train_seasons=("2000-01",), cv_mse={}, cv_fold_mse={},
        cv_diff_se={}, n_rows=0, n_players=0,
    )  # fmt: skip


def _lineups(*fives: tuple[int, ...]) -> pd.DataFrame:
    return pd.DataFrame(fives, columns=["p1", "p2", "p3", "p4", "p5"])


def test_usage_adjustment_zero_when_usage_already_sums_to_one() -> None:
    usage = pd.DataFrame({"player_id": range(1, 6), "usg": [0.3, 0.25, 0.2, 0.15, 0.1], "a": 0.9})
    u, n_missing = usage_adjustment(_lineups((1, 2, 3, 4, 5)), usage, _curve())
    assert u == pytest.approx([0.0], abs=1e-12)
    assert n_missing == 0


def test_usage_adjustment_matches_hand_value_when_usage_is_rescaled() -> None:
    # five players at 0.24 -> u' = 0.2 each, g(u') - g(u) = -0.04,
    # U = 100 * 5 * 0.2 * 0.9 * 2 * -0.04 = -7.2
    usage = pd.DataFrame({"player_id": range(1, 6), "usg": 0.24, "a": 0.9})
    u, _ = usage_adjustment(_lineups((1, 2, 3, 4, 5)), usage, _curve())
    assert u == pytest.approx([-7.2])


def test_usage_adjustment_missing_player_gives_zero_and_is_counted() -> None:
    usage = pd.DataFrame({"player_id": range(1, 6), "usg": 0.24, "a": 0.9})
    u, n_missing = usage_adjustment(_lineups((1, 2, 3, 4, 5), (1, 2, 3, 4, 99)), usage, _curve())
    assert u[1] == 0.0 and u[0] != 0.0
    assert n_missing == 1


def test_rescaled_usage_sums_to_one_within_each_lineup() -> None:
    # With g(u) = u - 0.2 and a_i = S / (2 u_i) (S = sum of the five usages), each term is
    # u'_i a_i 2 (u'_i - u_i) = u'_i - u_i, so U = 100 (sum u' - S) and sum u' = 1 gives
    # U = 100 (1 - S) for every lineup, whatever the individual usages.
    rng = np.random.default_rng(5)
    u = rng.uniform(0.1, 0.35, size=(6, 5))
    s = u.sum(axis=1)
    usage = pd.DataFrame(
        {
            "player_id": np.arange(30),
            "usg": u.ravel(),
            "a": (s[:, None] / (2.0 * u)).ravel(),
        }
    )
    fives = [tuple(range(5 * i, 5 * i + 5)) for i in range(6)]
    got, n_missing = usage_adjustment(_lineups(*fives), usage, _curve())
    assert n_missing == 0
    np.testing.assert_allclose(got, 100.0 * (1.0 - s), atol=1e-9)


# ---------------------------------------------------------------- simulate_games

SEASON = "2023-24"


def _world(
    o_edge: float = 0.0, n_lineups: int = 2
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[int]]:
    """Two teams (ids 1, 2), each with ``n_lineups`` units; team 1's players carry O = o_edge."""
    rows = []
    for team in (1, 2):
        for j in range(n_lineups):
            ids = [team * 100 + j * 5 + i for i in range(5)]
            for side in ("o", "d"):
                rows.append((SEASON, team, side, *ids, 10.0 + j, 0.0))
    lineups = pd.DataFrame(
        rows, columns=["season", "team_id", "side", "p1", "p2", "p3", "p4", "p5", "weight", "u_adj"]
    )
    players = sorted({int(x) for c in ["p1", "p2", "p3", "p4", "p5"] for x in lineups[c]})
    o = np.zeros((4, len(players)))
    for k, pid in enumerate(players):
        if pid < 200:
            o[:, k] = o_edge / 5  # five players sum to o_edge
    games = pd.DataFrame(
        {"game_id": ["0022300001"], "season": [SEASON], "home_team_id": [1], "away_team_id": [2]}
    )
    return games, lineups, o, np.zeros_like(o), players


PACE = {(SEASON, 1): 100.0, (SEASON, 2): 100.0}


def _run(games: pd.DataFrame, lineups: pd.DataFrame, o: np.ndarray, d: np.ndarray,
         players: list[int], **kw: object) -> pd.DataFrame:  # fmt: skip
    args: dict[str, object] = {"level": 110.0, "home": 0.0, "n_sims": 4000}
    args.update(kw)
    return simulate_games(games, lineups, o, d, players, pi=PI, pace=PACE, **args)  # type: ignore[arg-type]


def test_equal_teams_on_neutral_court_split_evenly() -> None:
    games, lineups, o, d, players = _world()
    out = _run(games, lineups, o, d, players)
    se = np.sqrt(0.25 / 4000)
    assert abs(out.loc[0, "p_home"] - 0.5) < 3 * se
    assert abs(out.loc[0, "margin_mean"]) < 3 * 12 / np.sqrt(4000)  # margin SD is ~ 12


def _pmf(mu: float, n: int) -> np.ndarray:
    """Points pmf over n possessions by repeated convolution of the tilted per-possession pmf."""
    one = tilt(PI, np.array([mu]))[0]
    out = np.array([1.0])
    for _ in range(n):
        out = np.convolve(out, one)
    return out


def _exact_p_home(mu_home: float, mu_away: float, n: int, n_ot: int) -> float:
    def margin_probs(m: int) -> tuple[float, float]:
        h, a = _pmf(mu_home, m), _pmf(mu_away, m)
        diff = np.convolve(h, a[::-1])  # index j <-> margin j - (len(a) - 1)
        zero = len(a) - 1
        return float(diff[zero + 1 :].sum()), float(diff[zero])

    win, tie = margin_probs(n)
    win_ot, tie_ot = margin_probs(n_ot)
    # repeated overtimes: P(home wins | tie) = win_ot / (1 - tie_ot); 20-OT cap is ~tie_ot**20
    return win + tie * win_ot / (1 - tie_ot)


def test_planted_offence_edge_matches_exact_convolution() -> None:
    games, lineups, o, d, players = _world(o_edge=3.0)
    n_sims = 6000
    out = _run(games, lineups, o, d, players, n_sims=n_sims)
    exact = _exact_p_home(1.13, 1.10, n=100, n_ot=10)
    se = np.sqrt(exact * (1 - exact) / n_sims)
    assert 0.55 < exact < 0.75  # the planted edge matters
    assert abs(out.loc[0, "p_home"] - exact) < 3 * se
    assert out.loc[0, "n_clipped"] == 0 and out.loc[0, "n_unresolved"] == 0


def test_defence_draws_are_subtracted() -> None:
    games, lineups, o, d, players = _world()
    d_good = np.zeros_like(d)
    for k, pid in enumerate(players):
        if pid < 200:
            d_good[:, k] = 3.0 / 5  # home defence is good: the away offence scores less
    base = _run(games, lineups, o, d, players)
    out = _run(games, lineups, o, d_good, players)
    assert out.loc[0, "p_home"] > base.loc[0, "p_home"] + 0.04


def test_usage_adjustment_applies_only_when_requested() -> None:
    games, lineups, o, d, players = _world()
    lineups = lineups.assign(u_adj=np.where(lineups["team_id"] == 1, 3.0, 0.0))
    on = _run(games, lineups, o, d, players, use_usage=True)
    off = _run(games, lineups, o, d, players, use_usage=False)
    assert on.loc[0, "p_home"] > 0.55  # +3 per 100 is worth ~ +8 points of win probability
    assert abs(off.loc[0, "p_home"] - 0.5) < 3 * np.sqrt(0.25 / 4000)


def test_same_seed_is_identical_and_splitting_games_gives_same_rows() -> None:
    games, lineups, o, d, players = _world(o_edge=1.0)
    games = pd.DataFrame(
        {
            "game_id": ["0022300001", "0022300002", "0022300003"],
            "season": SEASON,
            "home_team_id": [1, 2, 1],
            "away_team_id": [2, 1, 2],
        }
    )
    whole = _run(games, lineups, o, d, players, n_sims=500)
    pd.testing.assert_frame_equal(whole, _run(games, lineups, o, d, players, n_sims=500))
    split = pd.concat(
        [
            _run(games.iloc[:1], lineups, o, d, players, n_sims=500),
            _run(games.iloc[1:], lineups, o, d, players, n_sims=500),
        ],
        ignore_index=True,
    )
    pd.testing.assert_frame_equal(whole, split)
    assert whole.attrs["seed"] == 42
    other = _run(games, lineups, o, d, players, n_sims=500, seed=7)
    assert not np.allclose(whole["margin_mean"], other["margin_mean"])


def test_nan_draws_raise() -> None:
    games, lineups, o, d, players = _world()
    o[1, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        _run(games, lineups, o, d, players, n_sims=10)


def test_unreachable_mu_is_clipped_and_counted() -> None:
    games, lineups, o, d, players = _world()
    out = _run(games, lineups, o, d, players, level=1000.0, n_sims=50)
    # every regulation possession of both teams (more in the overtimes of tied sims)
    assert out.loc[0, "n_clipped"] >= 50 * 100 * 2
    assert out.loc[0, "p_home"] == pytest.approx(0.5, abs=0.3)


def test_output_columns_and_interval_order() -> None:
    games, lineups, o, d, players = _world()
    out = _run(games, lineups, o, d, players, n_sims=300)
    assert list(out.columns) == [
        "game_id", "p_home", "margin_mean", "margin_lo", "margin_hi", "n_clipped", "n_unresolved",
    ]  # fmt: skip
    assert out.loc[0, "margin_lo"] <= out.loc[0, "margin_mean"] <= out.loc[0, "margin_hi"]


# ---------------------------------------------------------------- baselines and scoring


def test_logistic_recovers_planted_coefficients_on_20000_games() -> None:
    rng = np.random.default_rng(1)
    diff = rng.normal(0.0, 2.0, 20_000)
    win = (rng.random(20_000) < 1 / (1 + np.exp(-(0.3 + 0.5 * diff)))).astype(float)
    a, b = fit_rating_logistic(diff, win)
    # SEs are ~0.015 (a) and ~0.007 (b); the tolerances are about four SEs
    assert abs(a - 0.3) < 0.06
    assert abs(b - 0.5) < 0.03
    np.testing.assert_allclose(
        rating_logistic_prob(a, b, np.array([0.0, 1.0])),
        1 / (1 + np.exp(-(a + b * np.array([0.0, 1.0])))),
    )


def test_margin_normal_recovers_planted_mean_and_sd() -> None:
    rng = np.random.default_rng(2)
    pred = rng.normal(0.0, 5.0, 20_000)
    margin = pred + rng.normal(2.5, 11.0, 20_000)
    hca, sigma = fit_margin_normal(pred, margin)
    assert abs(hca - 2.5) < 0.1  # SE 0.08
    assert abs(sigma - 11.0) < 0.2  # SE 0.06
    assert normal_prob(np.array([0.0]), hca, sigma)[0] == pytest.approx(
        0.5 * (1 + math.erf(hca / sigma / math.sqrt(2)))
    )


def _tiny_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": "2023-24",
            "game_id": ["a", "b", "c", "d"],
            "home_team_id": [1, 1, 2, 2],
            "home_win": [1, 0, 1, 0],
            "ref": [0.5, 0.5, 0.5, 0.5],
            "pred": [0.8, 0.4, 0.6, 0.1],
        }
    )


def test_score_probs_matches_hand_computation() -> None:
    out = score_probs(_tiny_frame(), ["ref", "pred"], reference="ref")
    row = out[(out["season"] == "2023-24") & (out["predictor"] == "pred")].iloc[0]
    assert row["n"] == 4
    assert row["brier"] == pytest.approx((0.04 + 0.16 + 0.16 + 0.01) / 4)
    log_loss = -(math.log(0.8) + math.log(0.6) + math.log(0.6) + math.log(0.9)) / 4
    assert row["log_loss"] == pytest.approx(log_loss)
    # paired differences pred - ref: -0.21, -0.09, -0.09, -0.24 (mean -0.1575, negative = better)
    assert row["brier_diff"] == pytest.approx(-0.1575)
    assert row["se_game"] == pytest.approx(math.sqrt(0.018675 / 3) / 2)
    # two home-team clusters with deviation sums 0.015 and -0.015: sqrt(2/1 * 0.00045) / 4
    assert row["se_team"] == pytest.approx(math.sqrt(2 * 0.00045) / 4)
    assert row["z"] == pytest.approx(-0.1575 / row["se_game"])
    ref = out[(out["season"] == "2023-24") & (out["predictor"] == "ref")].iloc[0]
    assert ref["brier"] == pytest.approx(0.25)
    assert ref["brier_diff"] == 0.0


def test_score_probs_has_season_rows_and_both_and_clips_log_loss() -> None:
    frame = pd.concat([_tiny_frame(), _tiny_frame().assign(season="2024-25")])
    frame.loc[frame.index[0], "pred"] = 0.0  # a certain miss must not give infinite loss
    out = score_probs(frame, ["ref", "pred"], reference="ref")
    assert set(out["season"]) == {"2023-24", "2024-25", "both"}
    assert np.isfinite(out["log_loss"]).all()
    both = out[(out["season"] == "both") & (out["predictor"] == "pred")].iloc[0]
    assert both["n"] == 8


def test_reliability_bins_partition_the_games() -> None:
    rng = np.random.default_rng(3)
    frame = pd.DataFrame({"p": rng.random(500), "home_win": rng.integers(0, 2, 500)})
    frame.loc[0, "p"] = 1.0  # the right edge belongs to the last bin
    out = reliability(frame, "p", bins=10)
    assert len(out) == 10 and out["n"].sum() == 500
    assert out.loc[9, "hi"] == 1.0 and out.loc[0, "lo"] == 0.0
    sub = frame[(frame["p"] >= 0.3) & (frame["p"] < 0.4)]
    assert out.loc[3, "n"] == len(sub)
    assert out.loc[3, "mean_pred"] == pytest.approx(sub["p"].mean())
    assert out.loc[3, "observed"] == pytest.approx(sub["home_win"].mean())


# ---------------------------------------------------------------- input validation


def test_tilt_rejects_malformed_pi() -> None:
    mu = np.array([1.0])
    for bad in (
        np.array([0.5, 0.3, 0.2]),  # wrong length
        np.array([0.45, 0.10, 0.28, 0.14, np.nan]),
        np.array([0.45, 0.10, 0.28, 0.14, np.inf]),
        np.array([0.55, 0.10, 0.28, 0.14, -0.07]),  # negative mass, sums to 1
        np.array([0.4, 0.1, 0.28, 0.14, 0.03]),  # sums to 0.95
    ):
        with pytest.raises(ValueError, match="pi"):
            tilt(bad, mu)


def test_simulate_games_rejects_malformed_pi() -> None:
    games, lineups, o, d, players = _world()
    with pytest.raises(ValueError, match="pi"):
        simulate_games(games, lineups, o, d, players, 110.0, 0.0, PI * 2, PACE, n_sims=10)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_simulate_games_rejects_non_finite_level_or_home(bad: float) -> None:
    games, lineups, o, d, players = _world()
    with pytest.raises(ValueError, match="level"):
        _run(games, lineups, o, d, players, n_sims=10, level=bad)
    with pytest.raises(ValueError, match="home"):
        _run(games, lineups, o, d, players, n_sims=10, home=bad)


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0])
def test_simulate_games_rejects_bad_lineup_weight(bad: float) -> None:
    games, lineups, o, d, players = _world()
    lineups.loc[0, "weight"] = bad
    with pytest.raises(ValueError, match="weight"):
        _run(games, lineups, o, d, players, n_sims=10)


def test_simulate_games_rejects_team_with_zero_total_weight() -> None:
    games, lineups, o, d, players = _world()
    lineups.loc[(lineups["team_id"] == 1) & (lineups["side"] == "o"), "weight"] = 0.0
    with pytest.raises(ValueError, match="weight"):
        _run(games, lineups, o, d, players, n_sims=10)


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_simulate_games_rejects_non_finite_usage_adjustment_when_used(bad: float) -> None:
    games, lineups, o, d, players = _world()
    lineups.loc[(lineups["side"] == "o").idxmax(), "u_adj"] = bad
    with pytest.raises(ValueError, match="u_adj"):
        _run(games, lineups, o, d, players, n_sims=10, use_usage=True)
    # ignored (as documented) when usage is switched off
    _run(games, lineups, o, d, players, n_sims=10, use_usage=False)


def test_missing_pace_key_names_the_season_and_team() -> None:
    games, lineups, o, d, players = _world()
    with pytest.raises(ValueError, match=r"pace.*2023-24.*2"):
        simulate_games(
            games, lineups, o, d, players, 110.0, 0.0, PI, {(SEASON, 1): 100.0}, n_sims=10
        )


def test_score_probs_identical_predictor_gives_nan_z_not_a_crash() -> None:
    frame = _tiny_frame().assign(twin=[0.5, 0.5, 0.5, 0.5])
    out = score_probs(frame, ["ref", "twin"], reference="ref")
    row = out[(out["season"] == "2023-24") & (out["predictor"] == "twin")].iloc[0]
    assert row["brier_diff"] == 0.0
    assert math.isnan(row["z"])


@pytest.mark.parametrize("bad", [np.nan, -0.1, 1.1])
def test_reliability_rejects_nan_or_out_of_range_probabilities(bad: float) -> None:
    frame = pd.DataFrame({"p": [0.2, 0.5, bad], "home_win": [0, 1, 1]})
    with pytest.raises(ValueError, match="probabilit"):
        reliability(frame, "p")


# ---------------------------------------------------------------- behaviours the sims must have
# Each test plants an effect many MC SEs wide (margin SD ~ 12, so SE ~ 0.19 at 4,000 sims).


def _custom_world(
    home_o: list[float], home_w: list[float], n_draws: int = 1
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, list[int]]:
    """Team 1 has one offence unit per entry of ``home_o`` (its O sum, per draw: shape
    (n_draws, n_units) if a nested list is given) weighted by ``home_w``; team 2 is neutral."""
    rows = []
    for j, w in enumerate(home_w):
        ids = [100 + j * 5 + i for i in range(5)]
        rows += [(SEASON, 1, "o", *ids, w, 0.0), (SEASON, 1, "d", *ids, 1.0, 0.0)]
    rows += [(SEASON, 2, s, 200, 201, 202, 203, 204, 1.0, 0.0) for s in ("o", "d")]
    lineups = pd.DataFrame(
        rows, columns=["season", "team_id", "side", "p1", "p2", "p3", "p4", "p5", "weight", "u_adj"]
    )
    players = [100 + k for k in range(5 * len(home_w))] + [200, 201, 202, 203, 204]
    o = np.zeros((n_draws, len(players)))
    for j, val in enumerate(np.asarray(home_o, dtype="float64").reshape(n_draws, -1).T):
        o[:, 5 * j : 5 * j + 5] = (val / 5)[:, None]
    games = pd.DataFrame(
        {"game_id": ["0022300001"], "season": [SEASON], "home_team_id": [1], "away_team_id": [2]}
    )
    return games, lineups, o, np.zeros_like(o), players


def test_offence_lineups_are_sampled_by_possession_weight() -> None:
    # 95% of possessions use the +10 unit, 5% the -10 unit: mean O is +9 per 100, not 0
    games, lineups, o, d, players = _custom_world([10.0, -10.0], [95.0, 5.0])
    out = _run(games, lineups, o, d, players)
    assert abs(out.loc[0, "margin_mean"] - 9.0) < 1.0  # +9 per 100 possessions x 100 possessions


def test_home_advantage_goes_to_the_home_offence_only() -> None:
    games, lineups, o, d, players = _world()
    out = _run(games, lineups, o, d, players, home=3.0)
    # +3 per 100 on the home offence only: +3 points over 100 possessions
    assert abs(out.loc[0, "margin_mean"] - 3.0) < 0.8


def test_possessions_use_the_mean_of_both_teams_pace() -> None:
    games, lineups, o, d, players = _world(o_edge=20.0)  # +0.2 points per possession
    pace = {(SEASON, 1): 100.0, (SEASON, 2): 60.0}  # mean 80 possessions each
    out = simulate_games(
        games, lineups, o, d, players, 110.0, 0.0, PI, pace, n_sims=4000, use_usage=False
    )
    assert abs(out.loc[0, "margin_mean"] - 16.0) < 1.0  # 100 would give 20, 60 would give 12


def test_players_outside_the_draw_matrix_contribute_zero() -> None:
    games, lineups, o, d, players = _world()
    keep = [k for k, pid in enumerate(players) if pid >= 200]  # team 1 has no draws at all
    out = _run(games, lineups, o[:, keep], d[:, keep], [players[k] for k in keep])
    assert abs(out.loc[0, "margin_mean"]) < 3 * 12 / np.sqrt(4000)
    assert abs(out.loc[0, "p_home"] - 0.5) < 3 * np.sqrt(0.25 / 4000)


def test_simulation_s_uses_rapm_draw_s_mod_b() -> None:
    # draw 0: home offence +0, draw 1: +20; sims alternate, so the margin averages (0 + 20) / 2
    # per 100 possessions x 100 possessions = +10 (a single draw would give 0 or +20)
    games, lineups, o, d, players = _custom_world([[0.0], [20.0]], [1.0], n_draws=2)
    out = _run(games, lineups, o, d, players)
    assert abs(out.loc[0, "margin_mean"] - 10.0) < 1.0
    odd = _run(games, lineups, o, d, players, n_sims=3999)  # draw 0 gets one more sim than 1
    assert abs(odd.loc[0, "margin_mean"] - 10.0) < 1.0


def test_interpolated_cdf_reproduces_the_requested_mean_between_grid_points() -> None:
    # Grid spacing is ~1e-3 in mu, so a table lookup without interpolation is off by up to
    # ~1e-3 in the mean; interpolation brings it below 1e-5. E[X] = 4 - sum_k P(X < k + 1).
    table = _points_table(PI)
    mu = table.mu_min + table.step * (np.arange(0.0, 3500.0, 37.0) + 0.5)  # mid-cell
    got = 4.0 - _interp_cdf(table, mu).sum(axis=1)
    np.testing.assert_allclose(got, mu, atol=1e-5)


def test_overtimes_play_n_times_five_over_forty_eight_possessions() -> None:
    # Every possession is clipped to ~4 points, so regulation ties almost always and sims go
    # to overtime until the 20-overtime cap. Possessions played per sim are therefore bounded
    # by 2 (n + 20 n_ot); doubling the overtime length would break the bound.
    games, lineups, o, d, players = _world()
    pace = {(SEASON, 1): 48.0, (SEASON, 2): 48.0}  # n = 48, n_ot = round(5) = 5
    n_sims = 200
    out = simulate_games(
        games, lineups, o, d, players, 1000.0, 0.0, PI, pace, n_sims=n_sims, use_usage=False
    )
    clipped = out.loc[0, "n_clipped"]
    assert 2 * 48 * n_sims < clipped <= 2 * n_sims * (48 + 20 * 5)
