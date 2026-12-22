"""Tests for simnba.app_lineups: the minutes-based five-man sampler and its comparison checks.

Synthetic data only: no files, no network. The real comparison is run by the runner, not here.
"""

import argparse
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
    check_against_saved_sim,
    missing_usage_share,
    run_comparison,
    sample_fives,
    sampled_lineup_table,
    score_comparison,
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


def test_simulation_noise_note_is_the_reviewed_text() -> None:
    assert SIMULATION_NOISE_NOTE == (
        "Shuffling the row order of the real lineup table, which changes nothing real, moves "
        "the Brier score by -0.00002 to +0.00021 (three shuffles, review of T3). The gap of "
        "sampled lineups is of the same size."
    )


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


# ---------------------------------------------------------------- run_comparison wiring


def _held_stints() -> pd.DataFrame:
    """Two games, team 1 vs team 2 and back; every player is on court for all possessions."""
    rows = []
    # Game 1 is a home win and game 2 a home loss, so the clustered SE is not degenerate.
    games = [
        ("1", 1, 2, range(1, 6), range(6, 11), 2, 1),
        ("2", 2, 1, range(6, 11), range(1, 6), 1, 2),
    ]
    for game_id, home, away, home_ids, away_ids, home_pts, away_pts in games:
        row: dict[str, object] = {
            "game_id": game_id, "stint": 0, "home_team_id": home, "away_team_id": away,
            "home_pts": home_pts, "away_pts": away_pts, "home_poss": 3, "away_poss": 3,
            "season": "2024-25",
        }  # fmt: skip
        row.update({f"home_p{i}": pid for i, pid in enumerate(home_ids, 1)})
        row.update({f"away_p{i}": pid for i, pid in enumerate(away_ids, 1)})
        rows.append(row)
    return pd.DataFrame(rows)


def test_run_comparison_scores_the_sampled_table_it_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stints = _held_stints()
    inp = SimpleNamespace(held=stints, heldout=["2024-25"], train_seasons=["2007-08"])
    usage = pd.DataFrame({"player_id": range(1, 11), "usg": 0.24, "a": 0.9})
    monkeypatch.setattr(app_lineups, "_usage", lambda con, curve: usage)
    monkeypatch.setattr(app_lineups.UsageCurve, "load", lambda path: _curve())
    monkeypatch.setattr(app_lineups, "git_commit", lambda: "test-commit")

    def prob(lineups: pd.DataFrame) -> float:
        return float(1.0 / (1.0 + np.exp(-0.001 * lineups["weight"].sum())))

    calls: list[pd.DataFrame] = []

    def fake_simulate(
        _inp: object, lineups: pd.DataFrame, games: pd.DataFrame, _args: object
    ) -> pd.DataFrame:
        calls.append(lineups)
        p = prob(lineups)
        return pd.DataFrame(
            {
                "game_id": games["game_id"].to_numpy(),
                "p_home": p,
                "margin_mean": 1.0,
                "margin_lo": -10.0,
                "margin_hi": 10.0,
            }
        )

    monkeypatch.setattr(app_lineups, "_simulate", fake_simulate)
    saved_dir = tmp_path / "phase4"
    saved_dir.mkdir()
    saved = pd.DataFrame(
        {"game_id": ["1", "2"], "sim": prob(lineup_table(stints))}
    )  # the Phase 4 run used the actual lineups
    saved.to_parquet(saved_dir / "sim_games.parquet", index=False)
    args = argparse.Namespace(
        phase3_models_dir=tmp_path, phase4_outputs_dir=saved_dir, outputs_dir=tmp_path / "out",
        n_lineups=50, n_sims=10, B=5, seed=42,
    )  # fmt: skip

    summary = run_comparison(inp, None, args)  # type: ignore[arg-type]

    actual_table, sampled_table = calls
    assert actual_table["weight"].sum() == lineup_table(stints)["weight"].sum()
    per_side = sampled_table.groupby(["team_id", "side"])["weight"].sum()
    assert (per_side == 50).all()  # every team-side got its n draws
    assert summary["difference"] != 0.0
    assert summary["proof_difference"] == 0.0
    assert (tmp_path / "out" / "summary.json").exists()


def test_gap_that_cannot_be_absorbed_raises() -> None:
    # Five shares just under 1 leave a gap of 5e-10 that no interval could take without
    # holding two points, so the sampler refuses rather than repeat a player.
    with pytest.raises(ValueError, match="rounding gap"):
        sample_fives(np.full(5, 1.0 - 1e-10), 10, np.random.default_rng(0))
