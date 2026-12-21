"""Tests for simnba.simulator: points distribution, tilt, usage rescale, simulation, scoring."""

import numpy as np
import pandas as pd
import pytest

from simnba.simulator import lineup_table, points_distribution, tilt, usage_adjustment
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
