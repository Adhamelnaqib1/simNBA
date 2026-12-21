"""Tests for simnba.simulator: points distribution, tilt, usage rescale, simulation, scoring."""

import numpy as np
import pandas as pd
import pytest

from simnba.simulator import (
    lineup_table,
    points_distribution,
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
