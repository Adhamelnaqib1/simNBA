"""Tests for simnba.app_lineups: the minutes-based five-man sampler and its comparison checks.

Synthetic data only: no files, no network. The real comparison is run by the runner, not here.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from simnba import app_lineups
from simnba.app_lineups import (
    SIMULATION_NOISE_NOTE,
    _check_settings,
    _with_usage,
    baseline_scores,
    check_against_saved_sim,
    comparison_verdict,
    load_factor,
    margin_coverage,
    missing_usage_share,
    pair_scores,
    run_comparison,
    run_scaled_comparison,
    sample_fives,
    sampled_lineup_table,
    scaled_season_ratings,
    score_comparison,
    simulate_scaled,
    two_way_se,
    verdict,
)
from simnba.phase4 import games_from_stints
from simnba.projection import oncourt_shares
from simnba.simulator import lineup_table, score_probs, simulate_games, usage_adjustment
from simnba.stats_util import clustered_se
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


# ---------------------------------------------------------------- sampler: more cases


class _TopRng:
    """Generator whose per-row uniform draws sit just below 1: the worst case for the edge."""

    def __init__(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)

    def random(self, size: Any = None) -> Any:
        if isinstance(size, tuple):
            return self._rng.random(size)
        return np.full(size, 1.0 - 2.0**-53)


def test_share_above_one_raises_on_its_own() -> None:
    with pytest.raises(ValueError, match="0, 1"):
        sample_fives(np.array([1.0, 1.0, 1.0, 0.8, 1.2]), 10, np.random.default_rng(0))


def test_sum_off_by_more_than_a_nanoshare_raises() -> None:
    with pytest.raises(ValueError, match="sum to 5"):
        sample_fives(np.array([1.0, 1.0, 1.0, 1.0, 0.9999999]), 10, np.random.default_rng(0))


def test_ten_half_shares_reach_all_252_fives() -> None:
    picked = sample_fives(np.full(10, 0.5), 5000, np.random.default_rng(4))
    seen = {tuple(row) for row in picked.tolist()}
    assert len(seen) == 252  # C(10, 5); a missing per-row shuffle reaches far fewer


def test_total_a_hair_under_five_neither_repeats_nor_drops_a_player() -> None:
    # Total 5 - 1e-10 (inside the tolerance) with the point u + 4 past it. Without the edge
    # guard the last point overflows the roster or lands on an already-chosen player.
    shares = np.array([1.0, 1.0, 1.0, 1.0, 1.0 - 1e-10])
    picked = sample_fives(shares, 2000, _TopRng(0))
    assert (picked == np.arange(5)).all()


def test_each_side_takes_its_own_share_column() -> None:
    ids = list(range(10, 20))
    rows = [
        (SEASON, 1, pid, 1.0 if i < 5 else 0.0, 1.0 if i >= 5 else 0.0) for i, pid in enumerate(ids)
    ]
    shares = pd.DataFrame(rows, columns=["season", "team_id", "player_id", "share_o", "share_d"])
    table = sampled_lineup_table(shares, n=200, seed=3)
    cols = ["p1", "p2", "p3", "p4", "p5"]
    offence = table[table["side"] == "o"][cols].to_numpy()
    defence = table[table["side"] == "d"][cols].to_numpy()
    assert (offence == [10, 11, 12, 13, 14]).all()
    assert (defence == [15, 16, 17, 18, 19]).all()


def test_team_two_drawn_alone_equals_team_two_drawn_with_team_one() -> None:
    both = _shares_table({1: list(range(10, 20)), 2: list(range(30, 40))})
    alone = sampled_lineup_table(both[both["team_id"] == 2], n=300, seed=42)
    together = sampled_lineup_table(both, n=300, seed=42)
    together = together[together["team_id"] == 2].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone.reset_index(drop=True), together)


def test_seasons_and_sides_draw_differently_from_the_same_shares() -> None:
    base = _shares_table({1: list(range(10, 20))})
    table = sampled_lineup_table(
        pd.concat([base, base.assign(season="2024-25")], ignore_index=True), n=300, seed=42
    )

    def block(season: str, side: str) -> np.ndarray:
        # Only the five players and the weight: the season and side labels always differ.
        rows = table[(table["season"] == season) & (table["side"] == side)]
        cols = ["p1", "p2", "p3", "p4", "p5", "weight"]
        return np.asarray(rows.sort_values(cols[:5])[cols].to_numpy())

    assert not np.array_equal(block(SEASON, "o"), block("2024-25", "o"))
    assert not np.array_equal(block(SEASON, "o"), block(SEASON, "d"))


# ---------------------------------------------------------------- usage fill and settings


def test_usage_adjustment_is_filled_on_offence_rows_only() -> None:
    usage = pd.DataFrame({"player_id": range(10, 20), "usg": 0.24, "a": 0.9})
    lineups = pd.DataFrame(
        [
            ("2024-25", 1, "o", 10, 11, 12, 13, 14, 3),
            ("2024-25", 1, "d", 15, 16, 17, 18, 19, 2),
        ],
        columns=["season", "team_id", "side", "p1", "p2", "p3", "p4", "p5", "weight"],
    )
    out, n_missing = _with_usage(lineups, usage, _curve())
    # five players at 0.24: U = -7.2 (see test_usage_adjustment_matches_hand_value...)
    assert out.loc[out["side"] == "o", "u_adj"].tolist() == pytest.approx([-7.2])
    assert out.loc[out["side"] == "d", "u_adj"].tolist() == [0.0]
    assert n_missing == 0


def test_settings_check_raises_on_each_mismatch() -> None:
    args = argparse.Namespace(B=100, seed=42, n_sims=2000)
    meta: dict[str, Any] = {"B": 100, "seed": 42, "n_sims": 2000}
    _check_settings(args, meta)
    for key in ("B", "seed", "n_sims"):
        with pytest.raises(ValueError, match=key):
            _check_settings(args, {**meta, key: meta[key] + 1})


def test_missing_usage_share_is_possession_weighted_and_offence_only() -> None:
    usage = pd.DataFrame({"player_id": range(1, 10), "usg": 0.2, "a": 0.9})
    lineups = pd.DataFrame(
        [
            ("2024-25", 1, "o", 1, 2, 3, 4, 5, 3),
            ("2024-25", 1, "o", 6, 7, 8, 9, 99, 1),  # player 99 has no usage row
            ("2024-25", 1, "d", 1, 2, 3, 4, 99, 50),  # defence rows do not count
        ],
        columns=["season", "team_id", "side", "p1", "p2", "p3", "p4", "p5", "weight"],
    )
    assert missing_usage_share(lineups, usage) == pytest.approx(0.25)


def test_simulation_noise_note_states_no_measured_numbers() -> None:
    # The note used to quote shuffle numbers that no run measured; it now states only what holds.
    assert "0.0000" not in SIMULATION_NOISE_NOTE
    assert "shuffl" not in SIMULATION_NOISE_NOTE
    assert "seed" in SIMULATION_NOISE_NOTE


# ---------------------------------------------------------------- scoring (pure)


def _cr1_se(d: np.ndarray, teams: np.ndarray) -> float:
    """CR1 SE of the mean of d clustered by home team, written out from the formula."""
    g = len(np.unique(teams))
    per_team = pd.Series(d - d.mean()).groupby(teams).sum().to_numpy()
    return float(np.sqrt(g / (g - 1) * np.sum(per_team**2)) / len(d))


def _comparison_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": [str(i) for i in range(6)],
            "season": ["2024-25"] * 3 + ["2025-26"] * 3,
            "home_team_id": [1, 1, 2, 2, 3, 3],
            "away_team_id": [4, 5, 6, 5, 6, 4],
            "home_win": [1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            "margin": [4.0, -2.0, 6.0, -1.0, 3.0, 8.0],
            "actual": [0.6, 0.4, 0.7, 0.3, 0.55, 0.5],
            "sampled": [0.5, 0.5, 0.9, 0.2, 0.6, 0.45],
            "actual_margin_mean": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "actual_margin_lo": [-10.0] * 6,
            "actual_margin_hi": [10.0] * 6,
            "sampled_margin_mean": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "sampled_margin_lo": [-20.0] * 6,
            "sampled_margin_hi": [20.0] * 6,
        }
    )


def test_score_comparison_difference_is_sampled_minus_actual() -> None:
    frame = _comparison_frame()
    _, stats = score_comparison(frame)
    y = frame["home_win"].to_numpy()
    d = (frame["sampled"].to_numpy() - y) ** 2 - (frame["actual"].to_numpy() - y) ** 2
    assert stats["difference"] == pytest.approx(d.mean())
    assert stats["difference"] > 0  # sampled is the worse source on this frame


def test_score_comparison_z_uses_the_clustered_se_not_the_iid_one() -> None:
    frame = _comparison_frame()
    _, stats = score_comparison(frame)
    y = frame["home_win"].to_numpy()
    d = (frame["sampled"].to_numpy() - y) ** 2 - (frame["actual"].to_numpy() - y) ** 2
    se_cluster = _cr1_se(d, frame["home_team_id"].to_numpy())
    se_iid = d.std(ddof=1) / np.sqrt(len(d))
    assert se_cluster != pytest.approx(se_iid)  # the frame must tell the two apart
    assert stats["se_clustered"] == pytest.approx(se_cluster)
    assert stats["se_iid"] == pytest.approx(se_iid)
    assert stats["z_clustered"] == pytest.approx(stats["difference"] / se_cluster)
    assert stats["z_iid"] == pytest.approx(stats["difference"] / se_iid)


def test_score_comparison_verdict_follows_the_clustered_z() -> None:
    _, stats = score_comparison(_comparison_frame())
    assert stats["verdict"] == verdict(stats["z_clustered"])


def test_score_comparison_margins_come_from_each_sources_own_columns() -> None:
    _, stats = score_comparison(_comparison_frame())
    s2024 = stats["per_season"]["2024-25"]
    s2025 = stats["per_season"]["2025-26"]
    assert s2024["actual"]["margin_mean"] == pytest.approx(2.0)  # mean of 1, 2, 3
    assert s2024["sampled"]["margin_mean"] == pytest.approx(20.0)  # mean of 10, 20, 30
    assert s2025["actual"]["margin_mean"] == pytest.approx(5.0)
    assert s2025["sampled"]["margin_mean"] == pytest.approx(50.0)
    assert s2024["sampled"]["margin_sd_implied"] == pytest.approx(40.0 / 3.92)
    assert s2024["actual"]["margin_sd_implied"] == pytest.approx(20.0 / 3.92)
    assert s2024["realised_margin_mean"] == pytest.approx((4.0 - 2.0 + 6.0) / 3)


# ---------------------------------------------------------------- two-way (dyadic) SE


def _pair_games(n_teams: int = 6, n_games: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Home and away team ids of a small league: each game pairs two different teams."""
    home = np.array([k % n_teams + 1 for k in range(n_games)])
    away = np.array([(k % n_teams + 1 + 1 + k // n_teams) % n_teams + 1 for k in range(n_games)])
    assert (home != away).all()
    return home, away


def test_two_way_se_matches_a_brute_force_double_loop_over_games() -> None:
    home, away = _pair_games()
    d = np.random.default_rng(3).normal(size=len(home))
    e = d - d.mean()
    teams = [{h, a} for h, a in zip(home, away, strict=True)]
    total = 0.0
    for i in range(len(d)):  # every ordered pair, the diagonal included
        for j in range(len(d)):
            if teams[i] & teams[j]:
                total += e[i] * e[j]
    g = len(set(home) | set(away))
    expected = np.sqrt(g / (g - 1) * total) / len(d)
    assert two_way_se(d, home, away) == pytest.approx(expected, rel=1e-12)


def test_two_way_se_is_larger_than_the_home_only_se_when_away_teams_carry_an_effect() -> None:
    # The planted effect sits on the away team, which the home-only clustering does not see.
    home, away = _pair_games(n_games=24)
    effect = np.where(np.isin(np.arange(1, 7), [1, 2, 3]), 1.0, -1.0)
    noise = np.sin(np.arange(len(home)) * 1.7) * 0.05
    d = effect[away - 1] + noise
    two = two_way_se(d, home, away)
    home_only = clustered_se(d, home)
    assert two > home_only  # the home-only clusters miss the away teams' shared error
    assert two > 1.2 * home_only  # and by a clear margin, not by rounding


def test_two_way_se_refuses_a_variance_that_is_not_positive() -> None:
    # Three teams who all meet: every pair of games shares a team, so the form is the square of
    # the centred sum, which is zero. The SE is undefined and must not be reported as zero.
    home = np.array([1, 2, 3, 1])
    away = np.array([2, 3, 1, 3])
    with pytest.raises(ValueError, match="not positive"):
        two_way_se(np.array([0.1, -0.2, 0.3, 0.0]), home, away)
    # Rounding can leave a tiny positive number in place of that zero; it is refused too.
    for d in np.random.default_rng(0).normal(size=(200, 4)).round(1):
        with pytest.raises(ValueError, match="not positive"):
            two_way_se(d, home, away)
    with pytest.raises(ValueError, match="at least two teams"):
        two_way_se(np.array([0.1]), np.array([1]), np.array([1]))


def test_two_way_se_does_not_depend_on_the_scale_of_the_differences() -> None:
    home, away = _pair_games()
    d = np.random.default_rng(3).normal(size=len(home))
    assert two_way_se(d * 1e-9, home, away) == pytest.approx(
        1e-9 * two_way_se(d, home, away), rel=1e-9
    )


def test_two_way_table_has_each_candidate_per_season_and_pooled_and_no_test_for_references() -> (
    None
):
    frame = _comparison_frame()
    frame["r1"] = [0.5, 0.45, 0.55, 0.5, 0.4, 0.6]
    frame["unscaled"] = [0.62, 0.38, 0.7, 0.33, 0.5, 0.52]
    scores = pair_scores(frame, [("actual", "r1"), ("unscaled", "r1")])
    for predictor in ("actual", "unscaled"):
        rows = scores[(scores["predictor"] == predictor) & (scores["reference"] == "r1")]
        assert sorted(rows["season"]) == ["2024-25", "2025-26", "both"]
        assert rows["se_two_team"].notna().all() and (rows["se_two_team"] > 0).all()
        assert (rows["z_two_team"] - rows["brier_diff"] / rows["se_two_team"]).abs().max() < 1e-9
        assert set(rows["verdict_two_team"]) <= {"worse", "tie", "better"}
    reference = scores[scores["predictor"] == "r1"]
    assert reference["se_two_team"].isna().all()


def test_pair_scores_home_only_columns_are_the_same_as_score_probs_alone() -> None:
    # The two-way fields are added beside the Phase 4 columns, which must not move.
    frame = _comparison_frame()
    frame["r1"] = [0.5, 0.45, 0.55, 0.5, 0.4, 0.6]
    alone = score_probs(frame, ["actual", "r1"], reference="r1")
    both = pair_scores(frame, [("actual", "r1")]).set_index(["predictor", "season"])
    for col in ("brier", "log_loss", "brier_diff", "se_team", "z"):
        expected = alone.set_index(["predictor", "season"]).loc[("actual", "both"), col]
        assert both.loc[("actual", "both"), col] == expected


# ---------------------------------------------------------------- scaled ratings (--range)

HELD_SEASONS = ("2024-25", "2025-26")


def _scaling_inp(heldout: tuple[str, ...] = HELD_SEASONS[:1]) -> SimpleNamespace:
    """Two teams of five; league means away from zero (offence 6.5, 3.5; defence 2.5, -2.5)."""
    players = list(range(1, 11))
    o_point = np.array([1.3] * 5 + [0.7] * 5)
    d_point = np.array([0.5] * 5 + [-0.5] * 5)
    table = pd.DataFrame(
        {"player_id": players, "o_rapm": o_point, "d_rapm": d_point, "net_rapm": o_point + d_point}
    )
    return SimpleNamespace(
        fit=SimpleNamespace(table=table),
        draws_o=np.tile(o_point, (4, 1)),
        draws_d=np.tile(d_point, (4, 1)),
        level=0.5,
        home=1.2,
        heldout=list(heldout),
        lam=10.0,
        train=pd.DataFrame({"game_id": ["g1", "g2"]}),
        players=players,
        pi=PI,
    )


def _scaling_shares(possessions: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """Team 1 holds players 1-5 and team 2 players 6-10; each season has its own team weights."""
    rows = []
    for season, (w1, w2) in possessions.items():
        for team, ids, w in ((1, range(1, 6), w1), (2, range(6, 11), w2)):
            for pid in ids:
                rows.append((season, team, pid, 1.0, 1.0, w, w))
    return pd.DataFrame(
        rows,
        columns=[
            "season",
            "team_id",
            "player_id",
            "share_o",
            "share_d",
            "team_poss_o",
            "team_poss_d",
        ],
    )


def _league_mean(inp: SimpleNamespace, shares: pd.DataFrame) -> tuple[float, float]:
    """Possession-weighted league means of offence and defence, written out from the formulas."""
    point_o = dict(zip(inp.fit.table["player_id"], inp.fit.table["o_rapm"], strict=True))
    point_d = dict(zip(inp.fit.table["player_id"], inp.fit.table["d_rapm"], strict=True))
    o_t, d_t, w_o, w_d = [], [], [], []
    for _, team in shares.groupby("team_id", sort=True):
        o_t.append(sum(r.share_o * point_o[r.player_id] for r in team.itertuples()))
        d_t.append(sum(r.share_d * point_d[r.player_id] for r in team.itertuples()))
        w_o.append(team["team_poss_o"].iloc[0])
        w_d.append(team["team_poss_d"].iloc[0])
    return float(np.average(o_t, weights=w_o)), float(np.average(d_t, weights=w_d))


def test_factor_one_gives_the_unscaled_ratings_bit_for_bit() -> None:
    inp = _scaling_inp()
    shares = _scaling_shares({HELD_SEASONS[0]: (100.0, 100.0)})
    scaled = scaled_season_ratings(inp, shares, 1.0, 42)[HELD_SEASONS[0]]
    point_o = inp.fit.table["o_rapm"].to_numpy(dtype="float64")
    point_d = inp.fit.table["d_rapm"].to_numpy(dtype="float64")
    draws_o = np.where(np.isnan(inp.draws_o), point_o[None, :], inp.draws_o)
    draws_d = np.where(np.isnan(inp.draws_d), point_d[None, :], inp.draws_d)
    assert np.array_equal(scaled.o_draws, draws_o)
    assert np.array_equal(scaled.d_draws, draws_d)
    assert scaled.level == inp.level
    assert scaled.home == inp.home


def test_factor_one_simulation_equals_the_unscaled_simulation_bit_for_bit() -> None:
    stints = _league_stints("2024-25", 1)
    games = games_from_stints(stints)
    lineups = lineup_table(stints)
    lineups["u_adj"] = 0.3  # usage on: a zero adjustment would hide a run that drops it
    inp = _league_inp(stints)
    args = SimpleNamespace(n_sims=50, seed=42)
    unscaled = app_lineups._simulate(inp, lineups, games, args)  # type: ignore[arg-type]
    ratings = scaled_season_ratings(inp, oncourt_shares(stints), 1.0, 42)
    scaled = simulate_scaled(inp, lineups, games, args, ratings)  # type: ignore[arg-type]
    for col in ("p_home", "margin_mean", "margin_lo", "margin_hi"):
        assert np.array_equal(scaled[col].to_numpy(), unscaled[col].to_numpy()), col


def test_scaling_halves_the_point_margin_spread_around_the_league_mean() -> None:
    inp = _scaling_inp()
    shares = _scaling_shares({HELD_SEASONS[0]: (100.0, 100.0)})

    def margins(factor: float) -> np.ndarray:
        r = scaled_season_ratings(inp, shares, factor, 42)[HELD_SEASONS[0]]
        out = []
        for team in (1, 2):
            ids = range(1, 6) if team == 1 else range(6, 11)
            cols = [p - 1 for p in ids]
            o = r.o_draws[0, cols].sum()  # shares are 1 for each player
            d = r.d_draws[0, cols].sum()
            out.append(r.level + o - d)
        return np.asarray(out)

    base, half = margins(1.0), margins(0.5)
    assert np.allclose(half - half.mean(), 0.5 * (base - base.mean()), rtol=0, atol=1e-12)
    assert np.ptp(base) > 0


def test_level_moves_by_one_minus_k_times_each_seasons_own_league_margin() -> None:
    inp = _scaling_inp(heldout=HELD_SEASONS)
    # Same players, different team weights: the second season's league means differ from the first.
    shares = _scaling_shares({HELD_SEASONS[0]: (100.0, 100.0), HELD_SEASONS[1]: (300.0, 100.0)})
    k = 0.5
    got = scaled_season_ratings(inp, shares, k, 42)
    levels = []
    for season in HELD_SEASONS:
        obar, dbar = _league_mean(inp, shares[shares["season"] == season])
        expected = inp.level + (1.0 - k) * (obar - dbar)
        assert got[season].level == pytest.approx(expected, rel=0, abs=1e-12)
        levels.append(got[season].level)
    assert levels[0] != pytest.approx(levels[1])  # the seasons really differ, so this is a test


def test_the_home_term_is_not_scaled() -> None:
    inp = _scaling_inp(heldout=HELD_SEASONS)
    shares = _scaling_shares({s: (100.0, 100.0) for s in HELD_SEASONS})
    got = scaled_season_ratings(inp, shares, 0.5, 42)
    for season in HELD_SEASONS:
        assert got[season].home == inp.home


def test_scaled_ratings_pass_the_run_seed_to_scale_ratings(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[int] = []
    real = app_lineups.scale_ratings

    def spy(ratings: Any, season: str, shares: pd.DataFrame, factor: float) -> Any:
        seen.append(ratings.seed)
        return real(ratings, season, shares, factor)

    monkeypatch.setattr(app_lineups, "scale_ratings", spy)
    inp = _scaling_inp()
    shares = _scaling_shares({HELD_SEASONS[0]: (100.0, 100.0)})
    scaled_season_ratings(inp, shares, 0.5, 7)
    assert seen == [7]


def test_a_factor_learned_on_a_held_out_season_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "range.json"
    path.write_text(json.dumps({
        "criterion_met": True, "shrink": {"factor": 0.7},
        "seasons": {"learning": ["2023-24", "2024-25"], "heldout": ["2025-26"]},
    }))  # fmt: skip
    with pytest.raises(ValueError, match="held-out"):
        load_factor(path)


def test_a_range_with_criterion_not_met_is_refused_even_when_a_shrink_is_written(
    tmp_path: Path,
) -> None:
    path = tmp_path / "range.json"
    path.write_text(json.dumps({
        "criterion_met": False, "shrink": {"factor": 0.7},
        "seasons": {"learning": ["2007-08", "2023-24"], "heldout": ["2024-25"]},
    }))  # fmt: skip
    with pytest.raises(ValueError, match="no learned shrink"):
        load_factor(path)


def test_a_range_that_does_not_name_its_learning_seasons_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "range.json"
    path.write_text(json.dumps({"criterion_met": True, "shrink": {"factor": 0.7}}))
    with pytest.raises(ValueError, match="does not name"):
        load_factor(path)


def test_a_training_factor_is_read_from_range_json(tmp_path: Path) -> None:
    path = tmp_path / "range.json"
    path.write_text(json.dumps({
        "criterion_met": True, "shrink": {"factor": 0.72},
        "seasons": {"learning": ["2007-08", "2023-24"], "heldout": ["2024-25", "2025-26"]},
    }))  # fmt: skip
    assert load_factor(path) == 0.72


def test_margin_coverage_counts_realised_margins_inside_their_intervals_inclusive() -> None:
    frame = pd.DataFrame(
        {
            "margin": [1.0, 5.0, -3.0, 10.0],
            "actual_margin_lo": [0.0, 6.0, -4.0, 10.0],
            "actual_margin_hi": [2.0, 8.0, -2.0, 10.0],
        }
    )
    got = margin_coverage(frame, "actual")
    assert (got.hits, got.n) == (3, 4)  # the 5 misses its [6, 8]; the 10 sits on the bound


def test_comparison_verdict_is_a_tie_below_one_point_nine_six_either_way() -> None:
    assert comparison_verdict(1.95) == "tie"
    assert comparison_verdict(-1.95) == "tie"
    assert comparison_verdict(1.96) == "worse"
    assert comparison_verdict(-1.96) == "better"
    with pytest.raises(ValueError, match="finite"):
        comparison_verdict(float("nan"))


def test_missing_usage_is_also_reported_per_season() -> None:
    lineups = pd.DataFrame(
        {
            "season": ["2024-25", "2024-25", "2025-26", "2025-26"],
            "side": ["o", "o", "o", "o"],
            "weight": [1, 3, 2, 2],
            "p1": [1, 9, 1, 1], "p2": [2, 2, 2, 2], "p3": [3, 3, 3, 3],
            "p4": [4, 4, 4, 4], "p5": [5, 5, 5, 5],
        }
    )  # fmt: skip
    usage = pd.DataFrame({"player_id": [1, 2, 3, 4, 5], "usg": 0.2, "a": 0.9})
    tables = app_lineups._Tables(
        games=pd.DataFrame({"season": ["2024-25", "2025-26"]}),
        shares=pd.DataFrame(),
        actual=lineups,
        sampled=lineups,
        usage=usage,
        n_missing_actual=0,
        n_missing_sampled=0,
    )
    got = app_lineups._missing_usage_summary(tables)
    assert got["missing_usage_possession_share"]["actual"] == pytest.approx(3 / 8)
    by = got["missing_usage_possession_share_by_season"]
    assert by["2024-25"]["actual"] == pytest.approx(3 / 4)  # player 9 holds weight 3 of 4
    assert by["2025-26"]["actual"] == pytest.approx(0.0)


# ---------------------------------------------------------------- runner wiring (league stints)


N_TEAMS = 30  # the held-out seasons have 30 teams; a smaller league can give a zero dyadic variance


def _league_stints(
    season: str, first_id: int, n_teams: int = N_TEAMS, n_games: int = 30
) -> pd.DataFrame:
    """A league of ``n_teams``: each game pairs two teams of five; one stint per game, no ties."""
    rows = []
    for k in range(n_games):
        home = k % n_teams + 1
        away = (k % n_teams + 1 + 1 + k // n_teams) % n_teams + 1
        home_pts = 100 + (k * 3) % 7
        away_pts = 100 + (k * 2) % 5 + (1 if (k * 2) % 5 == (k * 3) % 7 else 0)
        row: dict[str, object] = {
            "game_id": f"{first_id + 2 * k:04d}", "stint": 0, "home_team_id": home,
            "away_team_id": away, "home_pts": home_pts, "away_pts": away_pts, "home_poss": 3,
            "away_poss": 3, "season": season,
        }  # fmt: skip
        row.update({f"home_p{i}": 10 * home + i for i in range(1, 6)})
        row.update({f"away_p{i}": 10 * away + i for i in range(1, 6)})
        rows.append(row)
    return pd.DataFrame(rows)


def _probs(games: pd.DataFrame, base: float) -> np.ndarray:
    """Probabilities that vary game by game, so the Brier differences are not constant."""
    return base + 0.02 * ((np.arange(len(games)) * 7) % 10) / 10.0


def _sim_out(games: pd.DataFrame, p: np.ndarray, lo: float, hi: float) -> pd.DataFrame:
    return pd.DataFrame(
        {"game_id": games["game_id"].to_numpy(), "p_home": p, "margin_mean": 1.0,
         "margin_lo": lo, "margin_hi": hi}
    )  # fmt: skip


def _league_players(stints: pd.DataFrame) -> list[int]:
    cols = [c for c in stints.columns if c.startswith(("home_p", "away_p"))]
    return sorted({int(v) for c in cols for v in stints[c]})


def _league_inp(stints: pd.DataFrame, heldout: tuple[str, ...] = ("2024-25",)) -> SimpleNamespace:
    """Inputs for a league: a RAPM table over every player, draws, one pace row per team."""
    players = _league_players(stints)
    n = np.arange(len(players))
    o_point = 0.3 + 0.2 * np.sin(n)
    d_point = 0.2 * np.cos(n)
    table = pd.DataFrame(
        {"player_id": players, "o_rapm": o_point, "d_rapm": d_point, "net_rapm": o_point + d_point}
    )
    rng = np.random.default_rng(5)
    draws_o = o_point + 0.05 * rng.standard_normal((6, len(players)))
    draws_d = d_point + 0.05 * rng.standard_normal((6, len(players)))
    draws_o[0, 0] = np.nan  # a player missing from one bootstrap draw
    ratings = {
        s: pd.DataFrame({"team_id": range(1, N_TEAMS + 1), "poss_o": 96.0, "games": 1.0})
        for s in heldout
    }
    return SimpleNamespace(
        held=stints, heldout=list(heldout), train_seasons=["2007-08"],
        fit=SimpleNamespace(table=table), draws_o=draws_o, draws_d=draws_d, level=0.5, home=1.2,
        lam=10.0, train=pd.DataFrame({"game_id": ["g1", "g2"]}), players=players, pi=PI,
        ratings=ratings,
    )  # fmt: skip


def _run_args(tmp_path: Path, stints: pd.DataFrame, range_factor: float | None = None) -> Any:
    saved_dir = tmp_path / "phase4"
    saved_dir.mkdir(exist_ok=True)
    return argparse.Namespace(
        phase3_models_dir=tmp_path, phase4_outputs_dir=saved_dir, outputs_dir=tmp_path / "out",
        processed_dir=tmp_path, n_lineups=50, n_sims=10, B=5, seed=42,
    )  # fmt: skip


def _write_saved(args: argparse.Namespace, games: pd.DataFrame, **cols: np.ndarray) -> None:
    saved = pd.DataFrame({"game_id": games["game_id"].to_numpy(), **cols})
    saved.to_parquet(args.phase4_outputs_dir / "sim_games.parquet", index=False)


def _patch_runner(monkeypatch: pytest.MonkeyPatch, actual_weight: int) -> None:
    """Usage and curve are stubbed; the git commit is fixed. The sims are set by each test."""
    usage = pd.DataFrame({"player_id": range(1, 400), "usg": 0.24, "a": 0.9})
    monkeypatch.setattr(app_lineups, "_usage", lambda con, curve: usage)
    monkeypatch.setattr(app_lineups.UsageCurve, "load", lambda path: _curve())
    monkeypatch.setattr(app_lineups, "git_commit", lambda: "test-commit")
    monkeypatch.setattr(app_lineups, "_tree_state", lambda: "clean")


def _is_actual(lineups: pd.DataFrame, actual_weight: int) -> bool:
    return int(lineups["weight"].sum()) == actual_weight


def test_run_comparison_scores_the_tables_it_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = _league_stints("2024-25", 1)
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)

    def fake(_inp: object, lineups: pd.DataFrame, games: pd.DataFrame, _a: object) -> pd.DataFrame:
        if _is_actual(lineups, actual_weight):
            return _sim_out(games, _probs(games, 0.6), -10.0, 10.0)
        return _sim_out(games, _probs(games, 0.4), -10.0, 10.0)

    monkeypatch.setattr(app_lineups, "_simulate", fake)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.6))

    summary = run_comparison(_league_inp(stints), None, args)  # type: ignore[arg-type]

    frame = pd.read_parquet(tmp_path / "out" / "games.parquet")
    y = frame["home_win"].to_numpy()
    expected = float(np.mean((frame["sampled"] - y) ** 2 - (frame["actual"] - y) ** 2))
    assert summary["difference"] == pytest.approx(expected, rel=1e-12)
    assert summary["proof_difference"] == 0.0


def test_run_comparison_sends_each_table_to_its_own_probability_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = _league_stints("2024-25", 1)
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    base = {"actual": 0.6, "sampled": 0.4}

    def fake(_inp: object, lineups: pd.DataFrame, games: pd.DataFrame, _a: object) -> pd.DataFrame:
        key = "actual" if _is_actual(lineups, actual_weight) else "sampled"
        return _sim_out(games, _probs(games, base[key]), -10.0, 10.0)

    monkeypatch.setattr(app_lineups, "_simulate", fake)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.6))

    run_comparison(_league_inp(stints), None, args)  # type: ignore[arg-type]

    out = pd.read_parquet(tmp_path / "out" / "games.parquet")
    assert np.array_equal(
        out["actual"].to_numpy(), _probs(games, 0.6)
    )  # actual table, actual column
    assert np.array_equal(out["sampled"].to_numpy(), _probs(games, 0.4))  # sampled table, sampled


def _scaled_fakes(
    monkeypatch: pytest.MonkeyPatch, actual_weight: int, *, scaled_lo: float = -10.0
) -> dict[str, list[Any]]:
    """Distinct probabilities and margins for each of the four sims, so a swap shows."""
    seen: dict[str, list[Any]] = {"unscaled": [], "scaled": [], "scaling": []}
    table = {
        ("unscaled", True): (0.62, -1.0, 1.0), ("unscaled", False): (0.38, -21.0, 21.0),
        ("scaled", True): (0.55, scaled_lo, 9.0), ("scaled", False): (0.45, -7.0, 7.0),
    }  # fmt: skip

    def unscaled(
        _inp: object, lineups: pd.DataFrame, games: pd.DataFrame, _a: object
    ) -> pd.DataFrame:
        p, lo, hi = table[("unscaled", _is_actual(lineups, actual_weight))]
        seen["unscaled"].append(int(lineups["weight"].sum()))
        return _sim_out(games, _probs(games, p), lo, hi)

    def scaled(_inp: object, lineups: pd.DataFrame, games: pd.DataFrame, _a: object,
               ratings: object) -> pd.DataFrame:  # fmt: skip
        p, lo, hi = table[("scaled", _is_actual(lineups, actual_weight))]
        seen["scaled"].append(ratings)
        return _sim_out(games, _probs(games, p), lo, hi)

    monkeypatch.setattr(app_lineups, "_simulate", unscaled)
    monkeypatch.setattr(app_lineups, "simulate_scaled", scaled)

    def scaling(_inp: object, shares: pd.DataFrame, factor: float, seed: int) -> str:
        seen["scaling"].append((shares, factor, seed))
        return "ratings"

    monkeypatch.setattr(app_lineups, "scaled_season_ratings", scaling)
    return seen


def test_run_scaled_passes_each_table_with_the_scaled_ratings_of_its_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = _league_stints("2024-25", 1)
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    seen = _scaled_fakes(monkeypatch, actual_weight)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.62), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip

    run_scaled_comparison(_league_inp(stints), None, args, 0.5, tmp_path / "range.json")  # type: ignore[arg-type]

    assert seen["scaled"] == ["ratings", "ratings"]  # both tables, the scaled ratings
    assert seen["unscaled"][0] == actual_weight  # the unscaled actual table is simulated first
    assert seen["unscaled"][1] == 50 * N_TEAMS * 2  # 50 draws for each team, two sides
    out = pd.read_parquet(tmp_path / "out" / "scaled" / "games.parquet")
    assert np.array_equal(out["actual"].to_numpy(), _probs(games, 0.55))
    assert np.array_equal(out["sampled"].to_numpy(), _probs(games, 0.45))


def test_run_scaled_scales_the_held_out_shares_with_the_learned_factor_and_the_run_seed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = pd.concat(
        [_league_stints("2024-25", 1), _league_stints("2025-26", 2)], ignore_index=True
    )
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    seen = _scaled_fakes(monkeypatch, actual_weight)
    args = _run_args(tmp_path, stints)
    args.seed = 7  # not the default, so a run that passes 42 is caught
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.62), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip

    run_scaled_comparison(
        _league_inp(stints, HELD_SEASONS), None, args, 0.5, tmp_path / "range.json"
    )  # type: ignore[arg-type]

    [(shares, factor, seed)] = seen["scaling"]  # one scaling call for the whole run
    assert factor == 0.5  # the learned factor, not 1.0
    assert seed == 7  # the run's seed
    assert set(shares["season"].astype(str)) == set(HELD_SEASONS)
    pd.testing.assert_frame_equal(shares, oncourt_shares(stints))


def test_run_scaled_takes_r1_r2_and_unscaled_from_their_own_sources(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = _league_stints("2024-25", 1)
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    _scaled_fakes(monkeypatch, actual_weight)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.62), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip

    summary = run_scaled_comparison(_league_inp(stints), None, args, 0.5, tmp_path / "range.json")  # type: ignore[arg-type]

    out = pd.read_parquet(tmp_path / "out" / "scaled" / "games.parquet")
    assert np.array_equal(out["r1"].to_numpy(), _probs(games, 0.5))  # r1 from r1, not r2
    assert np.array_equal(out["r2"].to_numpy(), _probs(games, 0.52))
    assert np.array_equal(out["unscaled"].to_numpy(), _probs(games, 0.62))  # actual, not sampled
    assert np.array_equal(out["unscaled_sampled"].to_numpy(), _probs(games, 0.38))
    assert np.array_equal(out["unscaled_margin_lo"].to_numpy(), np.full(len(games), -1.0))
    assert summary["baselines"]["r1"]["both"]["reference_brier"] == pytest.approx(
        float(np.mean((_probs(games, 0.5) - out["home_win"]) ** 2)), rel=1e-12
    )
    assert summary["baselines"]["r2"]["both"]["reference_brier"] != pytest.approx(
        summary["baselines"]["r1"]["both"]["reference_brier"]
    )


def test_scaled_coverage_reads_its_own_margins_not_the_unscaled_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = _league_stints("2024-25", 1)
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    _scaled_fakes(monkeypatch, actual_weight, scaled_lo=-100.0)  # covers every margin
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.62), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip

    summary = run_scaled_comparison(_league_inp(stints), None, args, 0.5, tmp_path / "range.json")  # type: ignore[arg-type]

    n = len(games)
    assert summary["coverage"]["scaled_actual"]["both"]["hits"] == n
    assert summary["coverage"]["unscaled_actual"]["both"]["hits"] < n  # its own, narrower bands


def test_run_scaled_writes_one_log_line_marked_as_a_held_out_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = _league_stints("2024-25", 1)
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    _scaled_fakes(monkeypatch, actual_weight)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.62), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip

    run_scaled_comparison(_league_inp(stints), None, args, 0.5, tmp_path / "range.json")  # type: ignore[arg-type]

    lines = [
        json.loads(x)
        for x in (tmp_path / "out" / "scaled" / "heldout_runs.jsonl").read_text().splitlines()
    ]
    assert len(lines) == 1
    assert lines[0]["kind"] == "heldout"
    assert lines[0]["factor"] == 0.5
    assert lines[0]["tree"] == "clean"
    assert lines[0]["commit"] == "test-commit"


def test_run_scaled_refuses_a_saved_phase4_sim_it_does_not_reproduce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = _league_stints("2024-25", 1)
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    _scaled_fakes(monkeypatch, actual_weight)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.5), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip
    with pytest.raises(ValueError, match="tested simulator"):
        run_scaled_comparison(_league_inp(stints), None, args, 0.5, tmp_path / "range.json")  # type: ignore[arg-type]


def test_simulate_scaled_returns_rows_in_the_games_order() -> None:
    # Game ids alternate between two seasons, so a season-by-season result differs from games.
    stints = pd.concat(
        [_league_stints("2024-25", 1), _league_stints("2025-26", 2)], ignore_index=True
    )
    games = games_from_stints(stints)
    assert list(games["season"].astype(str))[:3] == ["2024-25", "2025-26", "2024-25"]
    lineups = lineup_table(stints)
    lineups["u_adj"] = 0.0
    inp = _league_inp(stints, HELD_SEASONS)
    ratings = scaled_season_ratings(inp, oncourt_shares(stints), 0.7, 42)
    out = simulate_scaled(inp, lineups, games, SimpleNamespace(n_sims=20, seed=42), ratings)  # type: ignore[arg-type]
    assert out["game_id"].tolist() == games["game_id"].tolist()


def test_main_range_runs_the_scaled_comparison_with_the_learned_factor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: dict[str, Any] = {}
    phase4 = tmp_path / "phase4"
    phase4.mkdir()
    (phase4 / "sim.json").write_text(json.dumps({"B": 100, "seed": 42, "n_sims": 2000}))
    range_path = tmp_path / "range.json"
    range_path.write_text(json.dumps({
        "criterion_met": True, "shrink": {"factor": 0.5},
        "seasons": {"learning": ["2007-08", "2023-24"], "heldout": ["2024-25", "2025-26"]},
    }))  # fmt: skip

    class _StubInputs:
        def __init__(self, args: argparse.Namespace) -> None:
            calls["inputs"] = True

    class _StubConnection:
        def close(self) -> None:
            calls["closed"] = True

    def stub_scaled(
        inp: object, con: object, args: object, factor: float, path: Path
    ) -> dict[str, Any]:
        calls["factor"], calls["range"] = factor, path
        return {}

    def stub_unscaled(inp: object, con: object, args: object) -> dict[str, Any]:
        calls["unscaled"] = True
        return {}

    monkeypatch.setattr(app_lineups, "_Inputs", _StubInputs)
    monkeypatch.setattr(app_lineups.duckdb, "connect", lambda *a, **k: _StubConnection())
    monkeypatch.setattr(app_lineups, "run_scaled_comparison", stub_scaled)
    monkeypatch.setattr(app_lineups, "run_comparison", stub_unscaled)
    base = ["--phase4-models-dir", str(phase4), "--db", str(tmp_path / "x.duckdb")]

    assert app_lineups.main([*base, "--range", str(range_path)]) == 0
    assert calls["factor"] == 0.5 and calls["range"] == range_path
    assert "unscaled" not in calls

    calls.clear()
    assert app_lineups.main(base) == 0
    assert calls.get("unscaled") is True and "factor" not in calls


def test_rescore_takes_no_range_and_rejects_one(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        app_lineups.main(["--rescore", "--range", str(tmp_path / "r.json")])


def test_rescore_reproduces_every_old_number_and_logs_a_rescore_line(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = pd.concat(
        [_league_stints("2024-25", 1), _league_stints("2025-26", 2)], ignore_index=True
    )
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    _scaled_fakes(monkeypatch, actual_weight)
    monkeypatch.setattr(app_lineups, "_read_stints", lambda d, s: stints[stints["season"] == s])
    monkeypatch.setattr(app_lineups, "TARGETS", HELD_SEASONS)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.62), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip
    inp = _league_inp(stints)
    inp.heldout = list(HELD_SEASONS)
    run_comparison(inp, None, args)  # type: ignore[arg-type]  # the unscaled files a rescore reads
    old = run_scaled_comparison(inp, None, args, 0.5, tmp_path / "range.json")  # type: ignore[arg-type]
    old_scores = pd.read_parquet(tmp_path / "out" / "scaled" / "scores.parquet")

    new = app_lineups.rescore_scaled(None, args)  # type: ignore[arg-type]

    assert new["baselines"] == old["baselines"]
    assert new["sampled_check"] == old["sampled_check"]
    assert new["missing_usage_possession_share"] == old["missing_usage_possession_share"]
    new_scores = pd.read_parquet(tmp_path / "out" / "scaled" / "scores.parquet")
    assert len(new_scores) >= len(old_scores)
    log = tmp_path / "out" / "scaled" / "heldout_runs.jsonl"
    kinds = [json.loads(x)["kind"] for x in log.read_text().splitlines()]
    assert kinds == ["heldout", "rescore"]  # the run's own line stays; the rescore is its own line


def test_rescore_refuses_a_saved_number_it_cannot_reproduce(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = pd.concat(
        [_league_stints("2024-25", 1), _league_stints("2025-26", 2)], ignore_index=True
    )
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    _scaled_fakes(monkeypatch, actual_weight)
    monkeypatch.setattr(app_lineups, "_read_stints", lambda d, s: stints[stints["season"] == s])
    monkeypatch.setattr(app_lineups, "TARGETS", HELD_SEASONS)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.62), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip
    inp = _league_inp(stints)
    inp.heldout = list(HELD_SEASONS)
    run_comparison(inp, None, args)  # type: ignore[arg-type]
    run_scaled_comparison(inp, None, args, 0.5, tmp_path / "range.json")  # type: ignore[arg-type]
    path = tmp_path / "out" / "scaled" / "summary.json"
    doc = json.loads(path.read_text())
    doc["baselines"]["r1"]["2024-25"]["difference"] += 1e-9  # one bit off is still a change
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="rescore changed"):
        app_lineups.rescore_scaled(None, args)  # type: ignore[arg-type]


def _fresh_two_season_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """A fresh unscaled run and a fresh scaled run on a two-season league; returns the args."""
    stints = pd.concat(
        [_league_stints("2024-25", 1), _league_stints("2025-26", 2)], ignore_index=True
    )
    actual_weight = int(lineup_table(stints)["weight"].sum())
    _patch_runner(monkeypatch, actual_weight)
    _scaled_fakes(monkeypatch, actual_weight)
    monkeypatch.setattr(app_lineups, "_read_stints", lambda d, s: stints[stints["season"] == s])
    monkeypatch.setattr(app_lineups, "TARGETS", HELD_SEASONS)
    args = _run_args(tmp_path, stints)
    games = games_from_stints(stints)
    _write_saved(args, games, sim=_probs(games, 0.62), r1=_probs(games, 0.5),
                 r2=_probs(games, 0.52))  # fmt: skip
    inp = _league_inp(stints)
    inp.heldout = list(HELD_SEASONS)
    run_comparison(inp, None, args)  # type: ignore[arg-type]
    run_scaled_comparison(inp, None, args, 0.5, tmp_path / "range.json")  # type: ignore[arg-type]
    return args


def test_rescore_refuses_a_saved_score_it_cannot_reproduce_and_writes_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _fresh_two_season_run(tmp_path, monkeypatch)
    out = tmp_path / "out" / "scaled"
    scores = pd.read_parquet(out / "scores.parquet")
    scores["brier_diff"] = scores["brier_diff"] + 1e-9  # one part in a billion is still a change
    scores.to_parquet(out / "scores.parquet", index=False)
    names = ("games.parquet", "scores.parquet", "summary.json", "heldout_runs.jsonl")
    before = {name: (out / name).read_bytes() for name in names}

    with pytest.raises(ValueError, match="rescore changed scores column 'brier_diff'"):
        app_lineups.rescore_scaled(None, args)  # type: ignore[arg-type]

    assert {name: (out / name).read_bytes() for name in names} == before


def test_rescore_keeps_every_column_and_key_the_fresh_run_wrote(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    args = _fresh_two_season_run(tmp_path, monkeypatch)
    out = tmp_path / "out" / "scaled"
    games_before = pd.read_parquet(out / "games.parquet")
    summary_before = json.loads((out / "summary.json").read_text())
    assert "unscaled_sampled" in games_before.columns  # the fresh run saves it

    app_lineups.rescore_scaled(None, args)  # type: ignore[arg-type]

    games_after = pd.read_parquet(out / "games.parquet")
    summary_after = json.loads((out / "summary.json").read_text())
    pd.testing.assert_frame_equal(games_after, games_before)
    assert set(summary_before) <= set(summary_after)  # keys only ever added
    for key, value in summary_before.items():
        assert summary_after[key] == value, key


# ---------------------------------------------------------------- scoring pieces


def test_gap_that_cannot_be_absorbed_raises() -> None:
    # Five shares just under 1 leave a gap of 5e-10 that no interval could take without
    # holding two points, so the sampler refuses rather than repeat a player.
    with pytest.raises(ValueError, match="rounding gap"):
        sample_fives(np.full(5, 1.0 - 1e-10), 10, np.random.default_rng(0))


def test_baseline_scores_are_candidate_minus_reference_with_both_clustered_zs() -> None:
    frame = pd.DataFrame(
        {
            "season": ["2024-25"] * 6,
            "game_id": ["1", "2", "3", "4", "5", "6"],
            "home_team_id": [1, 3, 5, 2, 4, 6],
            "away_team_id": [2, 4, 6, 1, 1, 3],
            "home_win": [1.0, 0.0, 1.0, 0.0, 1.0, 1.0],
            "actual": [0.9, 0.2, 0.6, 0.4, 0.7, 0.5],
            "r1": [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        }
    )
    out = baseline_scores(frame, ["r1"])
    row = out[(out["predictor"] == "actual") & (out["season"] == "both")].iloc[0]
    d = (frame["actual"] - frame["home_win"]) ** 2 - (frame["r1"] - frame["home_win"]) ** 2
    assert row["brier_diff"] == pytest.approx(float(d.mean()), rel=1e-12)
    assert row["z_clustered"] == pytest.approx(row["brier_diff"] / row["se_team"], rel=1e-12)
    assert row["z_two_team"] == pytest.approx(row["brier_diff"] / row["se_two_team"], rel=1e-12)
    assert row["verdict"] == comparison_verdict(row["z_clustered"])
    assert out.loc[out["predictor"] == "r1", "verdict"].isna().all()  # the reference has no test
