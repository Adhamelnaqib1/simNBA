"""Tests for simnba.app_lineups: the minutes-based five-man sampler and its comparison checks.

Synthetic data only: no files, no network. The real comparison is run by the runner, not here.
"""

import numpy as np
import pandas as pd
import pytest

from simnba.app_lineups import (
    check_against_saved_sim,
    sample_fives,
    sampled_lineup_table,
    verdict,
)
from simnba.simulator import lineup_table, simulate_games, usage_adjustment
from simnba.usage_curve import UsageCurve

SEASON = "2023-24"
PI = np.array([0.45, 0.10, 0.28, 0.14, 0.03])
SHARES = np.array([1.0, 0.0, 0.9, 0.7, 0.6, 0.5, 0.4, 0.3, 0.3, 0.2, 0.1])  # sums to 5


def _curve() -> UsageCurve:
    # g(u) = u - 0.2 exactly: linear basis, coef 0.1 on z = (u - 0.2) / 0.1.
    return UsageCurve(
        basis="linear", knots=(), center=0.2, scale=0.1, coef=(0.1,), band={}, k=0.44,
        seed=42, n_boot=0, train_seasons=("2000-01",), cv_mse={}, cv_fold_mse={},
        cv_diff_se={}, n_rows=0, n_players=0,
    )  # fmt: skip


def _shares_table(teams: dict[int, list[int]]) -> pd.DataFrame:
    """Each team's ten players share 0.5 of every side's possessions (sums to 5)."""
    rows = []
    for team, ids in teams.items():
        for pid in ids:
            rows.append((SEASON, team, pid, 0.5, 0.5))
    return pd.DataFrame(rows, columns=["season", "team_id", "player_id", "share_o", "share_d"])


# ---------------------------------------------------------------- sample_fives


def test_every_row_has_five_different_players() -> None:
    picked = sample_fives(SHARES, 5000, np.random.default_rng(1))
    assert picked.shape == (5000, 5)
    assert (np.diff(picked, axis=1) > 0).all()  # strictly ascending, so no repeats


def test_inclusion_frequency_matches_each_share_within_four_standard_errors() -> None:
    n = 200_000
    picked = sample_fives(SHARES, n, np.random.default_rng(2))
    freq = np.bincount(picked.ravel(), minlength=len(SHARES)) / n
    for i, share in enumerate(SHARES):
        if share == 1.0:
            assert freq[i] == 1.0  # always in
        elif share == 0.0:
            assert freq[i] == 0.0  # never in
        else:
            se = np.sqrt(share * (1.0 - share) / n)
            assert abs(freq[i] - share) < 4.0 * se, (i, freq[i], share)


def test_exactly_five_full_shares_give_those_five_every_time() -> None:
    shares = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    picked = sample_fives(shares, 1000, np.random.default_rng(3))
    assert (picked == np.arange(5)).all()


def test_same_seed_gives_the_same_fives() -> None:
    a = sample_fives(SHARES, 500, np.random.default_rng(7))
    b = sample_fives(SHARES, 500, np.random.default_rng(7))
    np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize(
    "bad",
    [
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, -0.5, 0.5]),  # negative share
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, np.nan, 0.0]),  # NaN
        np.array([1.0, 1.0, 1.0, 1.0, 1.0, np.inf, 0.0]),  # infinite
        np.array([1.0, 1.0, 1.0, 1.0, 1.2, 0.0, -0.2]),  # above 1 (sum still 5)
        np.array([1.0, 1.0, 1.0, 1.0, 0.9]),  # sums to 4.9
        np.array([1.0, 1.0, 1.0, 1.0, 1.1]),  # sums to 5.1
        np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]),  # fewer than five positive shares
        np.array([[1.0, 1.0, 1.0, 1.0, 1.0]]),  # not one-dimensional
    ],
)
def test_invalid_shares_raise(bad: np.ndarray) -> None:
    with pytest.raises(ValueError):
        sample_fives(bad, 10, np.random.default_rng(0))


def test_n_must_be_positive() -> None:
    with pytest.raises(ValueError, match="n"):
        sample_fives(SHARES, 0, np.random.default_rng(0))


# ---------------------------------------------------------------- sampled_lineup_table


def test_table_has_lineup_table_format_and_weights_count_the_samples() -> None:
    table = sampled_lineup_table(_shares_table({1: list(range(10, 20))}), n=400, seed=42)
    assert list(table.columns) == [
        "season", "team_id", "side", "p1", "p2", "p3", "p4", "p5", "weight",
    ]  # fmt: skip
    assert set(table["side"]) == {"o", "d"}
    for _, block in table.groupby("side"):
        assert block["weight"].sum() == pytest.approx(400.0)
    players = table[["p1", "p2", "p3", "p4", "p5"]].to_numpy()
    assert (np.diff(players, axis=1) > 0).all()  # sorted ascending, no repeats


def test_same_seed_same_table_and_other_seed_differs() -> None:
    shares = _shares_table({1: list(range(10, 20)), 2: list(range(30, 40))})
    pd.testing.assert_frame_equal(
        sampled_lineup_table(shares, n=300, seed=42),
        sampled_lineup_table(shares, n=300, seed=42),
    )
    assert not sampled_lineup_table(shares, n=300, seed=42).equals(
        sampled_lineup_table(shares, n=300, seed=43)
    )


def test_a_team_table_does_not_depend_on_the_other_teams_in_the_call() -> None:
    team_one = _shares_table({1: list(range(10, 20))})
    both = _shares_table({1: list(range(10, 20)), 2: list(range(30, 40))})
    alone = sampled_lineup_table(team_one, n=300, seed=42).reset_index(drop=True)
    together = sampled_lineup_table(both, n=300, seed=42)
    together = together[together["team_id"] == 1].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, together)


def test_sampled_table_is_accepted_by_usage_adjustment_and_simulate_games() -> None:
    shares = _shares_table({1: list(range(10, 20)), 2: list(range(30, 40))})
    lineups = sampled_lineup_table(shares, n=300, seed=42)
    lineups["u_adj"] = 0.0
    usage = pd.DataFrame(
        {"player_id": list(range(10, 20)) + list(range(30, 40)), "usg": 0.2, "a": 0.9}
    )
    offence = lineups[lineups["side"] == "o"]
    u_adj, n_missing = usage_adjustment(offence, usage[["player_id", "usg", "a"]], _curve())
    assert u_adj.shape == (len(offence),) and np.isfinite(u_adj).all() and n_missing == 0
    lineups.loc[lineups["side"] == "o", "u_adj"] = u_adj

    players = sorted(usage["player_id"].tolist())
    games = pd.DataFrame(
        {"game_id": ["0022300001"], "season": [SEASON], "home_team_id": [1], "away_team_id": [2]}
    )
    draws = np.zeros((4, len(players)))
    pace = {(SEASON, 1): 100.0, (SEASON, 2): 100.0}
    out = simulate_games(games, lineups, draws, draws, players, 110.0, 0.0, PI, pace, n_sims=200)
    assert 0.0 <= out.loc[0, "p_home"] <= 1.0


def test_sampled_and_actual_tables_share_one_format() -> None:
    stints = pd.DataFrame(
        {
            "game_id": ["1"], "stint": [0], "home_team_id": [1], "away_team_id": [2],
            "home_pts": [2], "away_pts": [1], "home_poss": [1], "away_poss": [1],
            "season": [SEASON],
            **{f"home_p{i}": [10 + i] for i in range(1, 6)},
            **{f"away_p{i}": [30 + i] for i in range(1, 6)},
        }
    )  # fmt: skip
    actual = lineup_table(stints)
    five_each = pd.DataFrame(
        [(SEASON, t, pid, 1.0, 1.0) for t, ids in ((1, range(11, 16)), (2, range(31, 36)))
         for pid in ids],
        columns=["season", "team_id", "player_id", "share_o", "share_d"],
    )  # fmt: skip
    sampled = sampled_lineup_table(five_each, n=50, seed=1)
    assert list(sampled.columns) == list(actual.columns)
    assert sampled["team_id"].dtype == actual["team_id"].dtype
    assert np.issubdtype(sampled["weight"].dtype, np.number)
    assert sampled["weight"].sum() == 2 * 2 * 50  # two teams, two sides, 50 draws each


# ---------------------------------------------------------------- verdict and proof


def test_verdict_turns_at_one_point_nine_six() -> None:
    assert verdict(1.95999) == "sampled_ok"
    assert verdict(1.96) == "sampled_worse"
    assert verdict(-5.0) == "sampled_ok"  # only a sampled loss counts as worse


def test_verdict_rejects_nan() -> None:
    with pytest.raises(ValueError):
        verdict(float("nan"))


def test_proof_passes_on_identical_probabilities() -> None:
    probs = np.array([0.1, 0.5, 0.93])
    assert check_against_saved_sim(probs, probs.copy()) == 0.0


def test_proof_raises_when_a_probability_changed() -> None:
    probs = np.array([0.1, 0.5, 0.93])
    changed = probs.copy()
    changed[1] += 1e-9
    with pytest.raises(ValueError, match="1e-12"):
        check_against_saved_sim(probs, changed)


def test_proof_raises_on_length_mismatch() -> None:
    with pytest.raises(ValueError):
        check_against_saved_sim(np.array([0.1, 0.2]), np.array([0.1]))
