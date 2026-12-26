"""Tests for simnba.season_sim: the whole-season simulator, its schedule and its scores.

Synthetic data only: an in-memory DuckDB with the game-log columns, and arrays built in the test.
No files, no network, no sleeps.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from simnba import season_sim
from simnba.config import HELDOUT_SEASONS, TRAIN_LAST, season_id
from simnba.phase4 import n_possessions
from simnba.season_sim import (
    _parser,
    _write_atomic,
    carry_over_wins,
    check_heldout_allowed,
    game_win_prob,
    n_possessions_per_game,
    real_wins,
    run,
    score_block,
    season_rows,
    season_schedule,
    select_seasons,
    simulate_seasons,
    wins_summary,
)
from simnba.simulator import normal_prob
from simnba.stats_util import clustered_se

FloatArray = npt.NDArray[np.float64]

LAL = 1610612747
GSW = 1610612744
BOS = 1610612738
MIA = 1610612748
WAS = 1610612764

ALTERNATING = np.array([[0, 1], [1, 0]] * 615, dtype=np.int64)  # 1,230 games, venue alternates


def _sim(
    net: FloatArray,
    games: npt.ArrayLike,
    *,
    miss: float | FloatArray = 0.0,
    pace: float = 100.0,
    hca: float = 0.0,
    sigma: float = 12.0,
    sims: int = 2000,
    seed: int = 1,
) -> npt.NDArray[np.int64]:
    teams = net.shape[1]
    return simulate_seasons(
        net,
        miss,
        np.full(teams, pace),
        np.asarray(games, dtype=np.int64),
        hca=hca,
        sigma=sigma,
        sims=sims,
        seed=seed,
    )


# ---------------------------------------------------------------- simulate_seasons


def test_every_simulated_season_has_one_win_per_game() -> None:
    net = np.array([[2.0, -1.0, 0.5, 0.0]])
    games = np.array([[0, 1], [1, 2], [2, 3], [3, 0], [0, 2], [1, 3]] * 20, dtype=np.int64)
    wins = _sim(net, games, miss=3.0, sims=500, seed=7)
    assert wins.shape == (500, 4)
    assert np.all(wins.sum(axis=1) == len(games))
    assert np.all(wins >= 0)


def test_equal_teams_without_home_court_split_their_games_evenly() -> None:
    wins = _sim(np.zeros((1, 2)), ALTERNATING, sims=2000)
    team0 = wins[:, 0].astype(float)
    se = team0.std(ddof=1) / np.sqrt(len(team0))
    assert abs(team0.mean() - 615) < 3 * se


def test_planted_net_gap_gives_the_normal_win_share() -> None:
    net = np.array([[3.0, 0.0]])
    wins = _sim(net, ALTERNATING, sigma=12.0, sims=2000)
    team0 = wins[:, 0].astype(float)
    expected = 1230 * float(game_win_prob(3.0, 0.0, 100, 0.0, 12.0))
    se = team0.std(ddof=1) / np.sqrt(len(team0))
    assert abs(team0.mean() - expected) < 3 * se


def test_same_seed_gives_the_same_seasons_and_another_seed_gives_others() -> None:
    net = np.array([[1.0, -1.0, 0.0]])
    games = np.array([[0, 1], [1, 2], [2, 0]] * 30, dtype=np.int64)
    first = _sim(net, games, miss=2.0, sims=300, seed=42)
    again = _sim(net, games, miss=2.0, sims=300, seed=42)
    other = _sim(net, games, miss=2.0, sims=300, seed=43)
    assert np.array_equal(first, again)
    assert not np.array_equal(first, other)


def test_miss_widens_the_range_of_wins() -> None:
    net = np.zeros((1, 2))
    narrow = _sim(net, ALTERNATING, miss=0.0, sims=2000)
    wide = _sim(net, ALTERNATING, miss=5.0, sims=2000)
    _, lo_n, hi_n = wins_summary(narrow)
    _, lo_w, hi_w = wins_summary(wide)
    assert (hi_w[0] - lo_w[0]) > (hi_n[0] - lo_n[0])


def test_miss_may_be_one_sd_per_team() -> None:
    # Two teams' wins always add to the games, so the spread is checked on three teams.
    net = np.zeros((1, 3))
    games = np.array([[0, 1], [1, 2], [2, 0]] * 300, dtype=np.int64)
    wins = _sim(net, games, miss=np.array([0.0, 0.0, 8.0]), sims=2000)
    assert wins[:, 2].std() > wins[:, 0].std()
    assert wins[:, 2].std() > wins[:, 1].std()


def test_home_team_is_the_first_position_of_each_game() -> None:
    # Team 0 is far stronger at home only: home advantage of 10 points, nothing else.
    wins_home = _sim(np.zeros((1, 2)), np.array([[0, 1]] * 50), hca=10.0, sigma=1.0, sims=200)
    wins_away = _sim(np.zeros((1, 2)), np.array([[1, 0]] * 50), hca=10.0, sigma=1.0, sims=200)
    assert np.all(wins_home[:, 0] == 50)
    assert np.all(wins_away[:, 1] == 50)


def test_net_sign_is_home_minus_away() -> None:
    # Team 0 is 50 points per 100 better. It wins every game wherever it plays.
    net = np.array([[50.0, 0.0]])
    wins_home = _sim(net, np.array([[0, 1]] * 40), sigma=1.0, sims=100)
    wins_away = _sim(net, np.array([[1, 0]] * 40), sigma=1.0, sims=100)
    assert np.all(wins_home[:, 0] == 40)
    assert np.all(wins_away[:, 1] == 0)
    assert np.all(wins_away[:, 0] == 40)


def test_pace_sets_the_possessions_behind_the_margin() -> None:
    # Net gap 2 per 100: over 150 possessions a 3-point margin, over 50 a 1-point margin.
    net = np.array([[2.0, 0.0]])
    games = np.array([[0, 1]] * 1000, dtype=np.int64)
    fast = simulate_seasons(net, 0.0, np.full(2, 150.0), games, 0.0, 12.0, 2000, 3)
    slow = simulate_seasons(net, 0.0, np.full(2, 50.0), games, 0.0, 12.0, 2000, 3)
    for wins, pace in ((fast, 150.0), (slow, 50.0)):
        expected = 1000 * float(game_win_prob(2.0, 0.0, pace, 0.0, 12.0))
        se = wins[:, 0].std(ddof=1) / np.sqrt(len(wins))
        assert abs(wins[:, 0].mean() - expected) < 3 * se


def test_n_possessions_per_game_matches_phase4() -> None:
    pace = np.array([95.2, 101.7, 110.5, 111.5, 99.0])
    games = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 0]], dtype=np.int64)
    got = n_possessions_per_game(pace, games)
    want = [n_possessions(pace[h], pace[a]) for h, a in games]
    assert got.tolist() == want


def _valid_call() -> dict[str, Any]:
    return {
        "net_draws": np.zeros((1, 2)),
        "miss_sd": 0.0,
        "pace": np.full(2, 100.0),
        "games": np.array([[0, 1]], dtype=np.int64),
        "hca": 0.0,
        "sigma": 12.0,
        "sims": 10,
        "seed": 0,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"net_draws": np.array([[np.nan, 0.0]])},
        {"net_draws": np.zeros(2)},
        {"net_draws": np.zeros((0, 2))},
        {"miss_sd": -1.0},
        {"miss_sd": np.nan},
        {"miss_sd": np.array([1.0, 2.0, 3.0])},
        {"sigma": 0.0},
        {"sigma": -2.0},
        {"hca": np.inf},
        {"sims": 0},
        {"pace": np.array([-5.0, 100.0])},
        {"pace": np.array([np.nan, 100.0])},
        {"pace": np.array([100.0])},
        {"games": np.array([[0, 2]])},
        {"games": np.array([[0, 0]])},
        {"games": np.array([[0, 1, 1]])},
        {"games": np.array([[0.5, 1.0]])},
        {"games": np.zeros((0, 2), dtype=np.int64)},
    ],
)
def test_malformed_inputs_are_refused(change: dict[str, Any]) -> None:
    args = {**_valid_call(), **change}
    with pytest.raises(ValueError):
        simulate_seasons(
            args["net_draws"],
            args["miss_sd"],
            args["pace"],
            args["games"],
            args["hca"],
            args["sigma"],
            args["sims"],
            args["seed"],
        )


# ---------------------------------------------------------------- probabilities and summaries


def test_game_win_prob_reuses_the_normal_model_with_home_first() -> None:
    got = float(game_win_prob(5.0, 0.0, 100.0, 2.0, 10.0))
    assert got == pytest.approx(float(normal_prob(np.array([5.0]), 2.0, 10.0)[0]))
    swapped = float(game_win_prob(0.0, 5.0, 100.0, 2.0, 10.0))
    assert swapped == pytest.approx(float(normal_prob(np.array([-5.0]), 2.0, 10.0)[0]))


def test_game_win_prob_scales_the_gap_by_possessions() -> None:
    # 2 points per 100 over 150 possessions is a 3-point margin.
    assert float(game_win_prob(2.0, 0.0, 150.0, 0.0, 12.0)) == pytest.approx(
        float(normal_prob(np.array([3.0]), 0.0, 12.0)[0])
    )


def test_game_win_prob_refuses_zero_sigma() -> None:
    with pytest.raises(ValueError):
        game_win_prob(1.0, 0.0, 100.0, 0.0, 0.0)


def test_wins_summary_gives_mean_and_the_95_percent_ends() -> None:
    wins = np.arange(1, 101, dtype=np.int64).reshape(100, 1)
    mean, lo, hi = wins_summary(wins)
    assert mean[0] == pytest.approx(50.5)
    assert lo[0] == pytest.approx(np.percentile(np.arange(1, 101), 2.5))
    assert hi[0] == pytest.approx(np.percentile(np.arange(1, 101), 97.5))


def test_carry_over_uses_the_win_share_and_this_seasons_games() -> None:
    last_wins = np.array([6.0, 41.0])
    last_games = np.array([10.0, 82.0])
    this_games = np.array([12.0, 82.0])
    assert carry_over_wins(last_wins, last_games, this_games).tolist() == pytest.approx([7.2, 41.0])


def test_carry_over_refuses_a_season_with_no_games() -> None:
    with pytest.raises(ValueError):
        carry_over_wins(np.array([1.0]), np.array([0.0]), np.array([82.0]))


# ---------------------------------------------------------------- schedule and results


def _log_db(
    rows: list[tuple[Any, ...]], schedule: list[tuple[Any, ...]] | None = None
) -> duckdb.DuckDBPyConnection:
    """In-memory game log, and the schedule table (empty unless ``schedule`` rows are given)."""
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_leaguegamelog__t (season VARCHAR, season_id VARCHAR, game_id VARCHAR, "
        'team_id BIGINT, matchup VARCHAR, wl VARCHAR, "min" BIGINT)'
    )
    con.executemany("INSERT INTO raw_leaguegamelog__t VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.execute(
        "CREATE TABLE raw_scheduleleaguev2__seasongames (game_id VARCHAR, season VARCHAR, "
        "home_team__team_id BIGINT, away_team__team_id BIGINT)"
    )
    if schedule:
        con.executemany(
            "INSERT INTO raw_scheduleleaguev2__seasongames VALUES (?, ?, ?, ?)", schedule
        )
    return con


def _game(
    season: str, game: str, home: int, away: int, *, wl: str = "W", minutes: int = 240
) -> list[tuple[Any, ...]]:
    sid = f"2{season[:4]}"
    return [
        (season, sid, game, home, "H vs. A", wl, minutes),
        (season, sid, game, away, "A @ H", "W" if wl == "L" else "L", minutes),
    ]


def test_schedule_takes_home_from_the_vs_row() -> None:
    # The away row comes first on purpose: home must come from "vs.", not from row order.
    rows = [
        ("2024-25", "22024", "0022400001", GSW, "GSW @ LAL", "L", 240),
        ("2024-25", "22024", "0022400001", LAL, "LAL vs. GSW", "W", 240),
    ]
    frame = season_schedule(_log_db(rows), "2024-25")
    assert frame.to_dict("records") == [
        {"game_id": "0022400001", "home_team_id": LAL, "away_team_id": GSW}
    ]


def test_schedule_keeps_only_the_season_asked_and_played_games() -> None:
    rows = [
        *_game("2024-25", "0022400001", LAL, GSW),
        *_game("2023-24", "0022300001", BOS, MIA),
        # A cancelled game: both rows have no minutes and no result. It was not played.
        *_game("2024-25", "0022400002", BOS, MIA, wl="L", minutes=0),
    ]
    con = _log_db(rows)
    con.execute(
        "UPDATE raw_leaguegamelog__t SET wl = NULL WHERE game_id = '0022400002'",
    )
    frame = season_schedule(con, "2024-25")
    assert frame["game_id"].tolist() == ["0022400001"]


def test_schedule_refuses_a_game_with_two_home_rows() -> None:
    rows = [
        ("2024-25", "22024", "0022400001", LAL, "LAL vs. GSW", "W", 240),
        ("2024-25", "22024", "0022400001", GSW, "GSW vs. LAL", "L", 240),
    ]
    with pytest.raises(ValueError, match="0022400001"):
        season_schedule(_log_db(rows), "2024-25")


NEUTRAL_LOG = [
    ("2024-25", "22024", "0022400147", MIA, "MIA @ WAS", "W", 240),
    ("2024-25", "22024", "0022400147", WAS, "WAS @ MIA", "L", 240),
]


def test_neutral_game_takes_home_and_away_from_the_schedule() -> None:
    # The log lists MIA first; the schedule names WAS as home. The schedule decides.
    schedule = [("0022400147", "2024-25", WAS, MIA)]
    frame = season_schedule(_log_db(NEUTRAL_LOG, schedule), "2024-25")
    assert frame.to_dict("records") == [
        {"game_id": "0022400147", "home_team_id": WAS, "away_team_id": MIA}
    ]


def test_neutral_game_keeps_the_schedules_order_when_it_matches_the_log() -> None:
    schedule = [("0022400147", "2024-25", MIA, WAS)]
    frame = season_schedule(_log_db(NEUTRAL_LOG, schedule), "2024-25")
    assert frame.loc[0, "home_team_id"] == MIA
    assert frame.loc[0, "away_team_id"] == WAS


def test_neutral_game_without_a_schedule_row_is_refused() -> None:
    with pytest.raises(ValueError, match="0022400147"):
        season_schedule(_log_db(NEUTRAL_LOG), "2024-25")


def test_neutral_game_whose_schedule_names_other_teams_is_refused() -> None:
    schedule = [("0022400147", "2024-25", WAS, BOS)]
    with pytest.raises(ValueError, match="0022400147"):
        season_schedule(_log_db(NEUTRAL_LOG, schedule), "2024-25")


def test_neutral_game_with_a_duplicated_schedule_row_is_refused() -> None:
    schedule = [("0022400147", "2024-25", WAS, MIA), ("0022400147", "2024-25", MIA, WAS)]
    with pytest.raises(ValueError, match="0022400147"):
        season_schedule(_log_db(NEUTRAL_LOG, schedule), "2024-25")


def test_schedule_refuses_a_matchup_it_cannot_read() -> None:
    rows = [
        ("2024-25", "22024", "0022400001", LAL, "LAL ?? GSW", "W", 240),
        ("2024-25", "22024", "0022400001", GSW, "GSW vs. LAL", "L", 240),
    ]
    with pytest.raises(ValueError):
        season_schedule(_log_db(rows), "2024-25")


def test_schedule_refuses_a_season_with_no_games() -> None:
    with pytest.raises(ValueError):
        season_schedule(_log_db(_game("2023-24", "0022300001", LAL, GSW)), "2024-25")


def test_real_wins_counts_wins_and_games_per_team() -> None:
    rows = [
        *_game("2024-25", "0022400001", LAL, GSW, wl="W"),
        *_game("2024-25", "0022400002", LAL, BOS, wl="L"),
        *_game("2024-25", "0022400003", LAL, MIA, wl="W"),
    ]
    frame = real_wins(_log_db(rows), "2024-25").set_index("team_id")
    assert frame.loc[LAL, "wins"] == 2
    assert frame.loc[LAL, "games"] == 3
    assert frame.loc[GSW, "wins"] == 0
    assert frame.loc[GSW, "games"] == 1


# ---------------------------------------------------------------- scoring


def _frame(
    real: FloatArray,
    model_err: FloatArray,
    base_err: FloatArray,
    *,
    season: str = "2019-20",
    lo_pad: float = 4.0,
) -> pd.DataFrame:
    teams = np.arange(len(real))
    sim_mean = real + model_err
    return pd.DataFrame(
        {
            "season": season,
            "team_id": teams,
            "sim_mean": sim_mean,
            "sim_lo": sim_mean - lo_pad,
            "sim_hi": sim_mean + lo_pad,
            "real_wins": real,
            "baseline_wins": real + base_err,
        }
    )


def test_score_block_says_beats_when_the_model_is_planted_better() -> None:
    rng = np.random.default_rng(0)
    real = np.round(rng.uniform(20, 60, 30))
    frame = _frame(real, rng.normal(0, 0.5, 30), rng.normal(0, 5.0, 30))
    block = score_block(frame)
    assert block["diff"] > 0
    assert block["z"] > 0
    assert block["verdict"] == "beats"
    assert block["rmse"] < block["baseline_rmse"]


def test_score_block_says_loses_when_the_baseline_is_planted_better() -> None:
    rng = np.random.default_rng(1)
    real = np.round(rng.uniform(20, 60, 30))
    frame = _frame(real, rng.normal(0, 5.0, 30), rng.normal(0, 0.5, 30))
    block = score_block(frame)
    assert block["diff"] < 0
    assert block["z"] < 0
    assert block["verdict"] == "loses to"


def test_score_block_says_ties_when_both_are_equally_wrong() -> None:
    rng = np.random.default_rng(2)
    real = np.round(rng.uniform(20, 60, 30))
    err = rng.normal(0, 3.0, 30)
    block = score_block(_frame(real, err, err))
    assert block["diff"] == 0
    assert block["verdict"] == "ties"


def test_coverage_counts_the_real_wins_inside_each_range() -> None:
    real = np.array([40.0, 50.0, 30.0, 20.0])
    frame = _frame(real, np.zeros(4), np.zeros(4), lo_pad=5.0)
    frame.loc[3, "sim_lo"] = 25.0  # 20 wins sits outside this team's range
    block = score_block(frame)
    assert block["coverage"]["held"] == 3
    assert block["coverage"]["n"] == 4


def test_score_block_gives_each_season_its_own_block() -> None:
    rng = np.random.default_rng(3)
    real = np.round(rng.uniform(20, 60, 30))
    a = _frame(real, rng.normal(0, 0.5, 30), rng.normal(0, 5.0, 30), season="2019-20")
    b = _frame(real, rng.normal(0, 0.5, 30), rng.normal(0, 5.0, 30), season="2020-21")
    block = score_block(pd.concat([a, b], ignore_index=True))
    assert [row["season"] for row in block["by_season"]] == ["2019-20", "2020-21"]
    assert all(row["n"] == 30 for row in block["by_season"])


# ---------------------------------------------------------------- season selection and held-out


def _rows(pairs: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"origin": o, "season": s, "team_id": 1} for o, s in pairs],
    )


def test_selection_never_puts_a_held_out_season_in_forward() -> None:
    rows = _rows([("2022-23", "2023-24"), *((TRAIN_LAST, s) for s in HELDOUT_SEASONS)])
    forward, heldout = select_seasons(rows, heldout=True)
    assert forward == ["2023-24"]
    assert heldout == list(HELDOUT_SEASONS)


def test_selection_reads_no_held_out_season_without_the_flag() -> None:
    rows = _rows([("2022-23", "2023-24"), *((TRAIN_LAST, s) for s in HELDOUT_SEASONS)])
    forward, heldout = select_seasons(rows, heldout=False)
    assert forward == ["2023-24"]
    assert heldout == []


def test_selection_scores_only_one_season_ahead_of_each_origin() -> None:
    # The range file also holds longer-horizon targets; S2 scores only the season after origin.
    rows = _rows([("2021-22", "2023-24"), ("2022-23", "2023-24"), ("2021-22", "2022-23")])
    forward, _ = select_seasons(rows, heldout=False)
    assert forward == ["2022-23", "2023-24"]
    assert season_rows(rows, "2023-24", "2022-23")["origin"].tolist() == ["2022-23"]


def test_selection_refuses_a_held_out_season_with_the_wrong_origin() -> None:
    rows = _rows([("2022-23", HELDOUT_SEASONS[0])])
    with pytest.raises(ValueError):
        select_seasons(rows, heldout=True)


# ---------------------------------------------------------------- one-time held-out guard


def test_held_out_refused_when_the_log_already_has_a_line() -> None:
    with pytest.raises(ValueError, match="runs once"):
        check_heldout_allowed(None, 1, heldout=True, repeat=None)


def test_held_out_refused_when_season_json_holds_a_block() -> None:
    with pytest.raises(ValueError, match="runs once"):
        check_heldout_allowed({"heldout": {"n": 60}}, 0, heldout=True, repeat=None)


def test_held_out_allowed_once_with_an_empty_log() -> None:
    check_heldout_allowed(None, 0, heldout=True, repeat=None)
    check_heldout_allowed({"heldout": None}, 0, heldout=True, repeat=None)


def test_repeat_needs_a_reason_and_passes_with_one() -> None:
    with pytest.raises(ValueError):
        check_heldout_allowed(None, 1, heldout=True, repeat="   ")
    check_heldout_allowed(None, 1, heldout=True, repeat="schedule fixed")


def test_forward_run_refused_when_it_would_erase_a_held_out_block() -> None:
    with pytest.raises(ValueError, match="erase"):
        check_heldout_allowed({"heldout": {"n": 60}}, 1, heldout=False, repeat=None)


def test_repeat_without_heldout_is_refused() -> None:
    with pytest.raises(ValueError):
        check_heldout_allowed(None, 0, heldout=False, repeat="why")


def test_failed_write_leaves_no_part_file(tmp_path: Path) -> None:
    target = tmp_path / "season.json"

    def broken(part: Path) -> None:
        part.write_text("partial")
        raise OSError("disk full")

    with pytest.raises(OSError):
        _write_atomic(target, broken)
    assert not target.exists()
    assert not (tmp_path / "season.json.tmp").exists()


def test_successful_write_replaces_the_file(tmp_path: Path) -> None:
    target = tmp_path / "x.json"
    _write_atomic(target, lambda part: part.write_text("ok"))
    assert target.read_text() == "ok"
    assert not (tmp_path / "x.json.tmp").exists()


def test_real_wins_keeps_only_the_season_asked() -> None:
    rows = [
        *_game("2024-25", "0022400001", LAL, GSW, wl="W"),
        *_game("2023-24", "0022300001", LAL, BOS, wl="L"),
        *_game("2023-24", "0022300002", LAL, MIA, wl="L"),
    ]
    frame = real_wins(_log_db(rows), "2024-25").set_index("team_id")
    assert frame.loc[LAL, "games"] == 1
    assert frame.loc[LAL, "wins"] == 1


# ---------------------------------------------------------------- shared draw and clustered SE


def test_all_teams_share_one_rating_draw_per_season() -> None:
    # Two draws that swap which team is strong. With one draw per season, each season has one
    # strong and one weak team, so team 0 never ends in the middle. Drawn per team it would.
    net = np.array([[20.0, -20.0], [-20.0, 20.0]])
    games = np.array([[0, 1], [1, 0]] * 100, dtype=np.int64)
    wins = simulate_seasons(net, 0.0, np.full(2, 100.0), games, 0.0, 1.0, 2000, 5)
    team0 = wins[:, 0]
    assert not ((team0 > 60) & (team0 < 140)).any()
    assert (team0 > 100).any() and (team0 < 100).any()


def test_se_is_clustered_by_team_when_teams_repeat() -> None:
    rng = np.random.default_rng(4)
    teams = np.tile(np.arange(30), 3)
    offset = rng.normal(0, 5, 30)[teams]  # a team's baseline error persists across its seasons
    real = np.round(rng.uniform(20, 60, 90))
    frame = pd.DataFrame(
        {
            "season": np.repeat(["2019-20", "2020-21", "2021-22"], 30),
            "team_id": teams,
            "sim_mean": real + rng.normal(0, 0.5, 90),
            "sim_lo": real - 5.0,
            "sim_hi": real + 5.0,
            "real_wins": real,
            "baseline_wins": real + offset,
        }
    )
    gain = offset**2 - (frame["sim_mean"].to_numpy() - real) ** 2
    iid = gain.std(ddof=1) / np.sqrt(len(gain))
    block = score_block(frame)
    assert block["se"] == pytest.approx(clustered_se(gain, teams))
    # Three seasons per team can inflate the SE by at most sqrt(3), about 1.73.
    assert block["se"] > 1.5 * iid


# ---------------------------------------------------------------- end to end on a synthetic league

# (home, away, winner) for the six pairs of four teams, three games each.
_PRIOR = [(1, 2, 1), (1, 3, 3), (1, 4, 4), (2, 3, 2), (2, 4, 2), (3, 4, 4)]
_THIS = [(1, 2, 2), (1, 3, 1), (1, 4, 1), (2, 3, 3), (2, 4, 4), (3, 4, 3)]
_PRIOR_WINS = [1.0, 2.0, 1.0, 2.0]  # teams 1 to 4 in _PRIOR
_THIS_WINS = [2.0, 1.0, 2.0, 1.0]
_PACE = [100.0, 104.0, 96.0, 110.0]


def _league_db(path: Path) -> None:
    seasons = {
        "2011-12": _PRIOR,
        "2012-13": _THIS,
        "2023-24": _PRIOR,
        "2024-25": _THIS,
        "2025-26": _PRIOR,
    }
    con = duckdb.connect(str(path))
    con.execute(
        "CREATE TABLE raw_leaguegamelog__t (season VARCHAR, season_id VARCHAR, game_id VARCHAR, "
        'team_id BIGINT, matchup VARCHAR, wl VARCHAR, "min" BIGINT)'
    )
    con.execute(
        "CREATE TABLE raw_scheduleleaguev2__seasongames (game_id VARCHAR, season VARCHAR, "
        "home_team__team_id BIGINT, away_team__team_id BIGINT)"
    )
    for season, games in seasons.items():
        for i, (home, away, winner) in enumerate(games):
            gid = f"{season[:4]}{i:06d}"
            sid = season_id(season)
            con.execute(
                "INSERT INTO raw_leaguegamelog__t VALUES (?, ?, ?, ?, ?, ?, 240), "
                "(?, ?, ?, ?, ?, ?, 240)",
                [
                    season, sid, gid, home, f"T{home} vs. T{away}", "W" if winner == home else "L",
                    season, sid, gid, away, f"T{away} @ T{home}", "W" if winner == away else "L",
                ],
            )  # fmt: skip
            con.execute(
                "INSERT INTO raw_scheduleleaguev2__seasongames VALUES (?, ?, ?, ?)",
                [gid, season, home, away],
            )
    con.close()


def _setup(tmp: Path) -> None:
    _league_db(tmp / "league.duckdb")
    (tmp / "main/models/phase4").mkdir(parents=True)
    (tmp / "main/models/phase4/sim.json").write_text(
        json.dumps(
            {"r2": {"hca": 2.5, "sigma": 12.0}, "r1_r2_train_seasons": ["2011-12", "2012-13"]}
        )
    )
    (tmp / "app/models/app").mkdir(parents=True)
    (tmp / "app/models/app/range.json").write_text(
        json.dumps(
            {
                "miss_sd": {"net": 2.0, "ortg": 9.0},
                "disclosure": "Test disclosure: the shrink was learned on the same rows.",
            }
        )
    )
    (tmp / "app/outputs/app_range").mkdir(parents=True)
    rows = []
    for origin, season in [("2011-12", "2012-13"), ("2023-24", "2024-25"), ("2023-24", "2025-26")]:
        for team, net, draw in [(1, 3.0, 1.0), (2, -1.0, 2.0), (3, 2.0, 0.5), (4, -4.0, 1.5)]:
            rows.append(
                {"origin": origin, "season": season, "team_id": team, "proj_net": net,
                 "draw_var_net": draw}
            )  # fmt: skip
    rows.append({"origin": "2010-11", "season": "2012-13", "team_id": 1, "proj_net": 0.0,
                 "draw_var_net": 1.0})  # fmt: skip
    pd.DataFrame(rows).to_parquet(tmp / "app/outputs/app_range/rows.parquet", index=False)


def _args(tmp: Path, *extra: str) -> argparse.Namespace:
    return _parser().parse_args(
        [
            "--db", str(tmp / "league.duckdb"),
            "--main", str(tmp / "main"),
            "--app", str(tmp / "app"),
            "--models-dir", str(tmp / "models/app_season"),
            "--outputs-dir", str(tmp / "outputs/app_season"),
            *extra,
        ]
    )  # fmt: skip


@pytest.fixture
def league(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A synthetic league with its stints replaced by per-team pace; the real pace code runs."""
    _setup(tmp_path)
    stints_table = pd.DataFrame(
        {"team_id": [1, 2, 3, 4], "poss_o": [p * 10.0 for p in _PACE], "games": [10] * 4}
    )
    monkeypatch.setattr(season_sim, "read_stints", lambda processed, season: pd.DataFrame())
    monkeypatch.setattr(season_sim, "team_ratings", lambda stints: stints_table)
    return tmp_path


def test_forward_run_end_to_end(league: Path) -> None:
    doc = run(_args(league))
    season = json.loads((league / "models/app_season/season.json").read_text())
    assert season == json.loads(json.dumps(doc, allow_nan=False))
    assert season["miss_sd"]["net"] == 2.0  # the net miss, not the ortg one
    assert season["heldout"] is None and season["heldout_seasons"] is None
    assert season["forward_seasons"] == ["2012-13"]
    assert "in-sample" in season["forward"]["disclosure"].lower()
    assert "Test disclosure" in season["forward"]["disclosure"]
    assert season["tree"] in {"clean", "changed", "unknown"}
    table = pd.read_parquet(league / "outputs/app_season/rows.parquet")
    assert table["season"].unique().tolist() == ["2012-13"]
    assert table["stage"].unique().tolist() == ["forward"]
    assert table["pace"].tolist() == _PACE  # the real pace, not 100
    assert table["baseline_wins"].tolist() == _PRIOR_WINS  # last season's share, not this one's
    assert table["real_wins"].tolist() == _THIS_WINS
    draw = np.array([1.0, 2.0, 0.5, 1.5])
    assert table["sd_net"].to_numpy() == pytest.approx(np.sqrt(2.0**2 + draw))
    assert (table["sim_lo"] <= table["sim_mean"]).all() and (
        table["sim_mean"] <= table["sim_hi"]
    ).all()


def test_rows_are_written_before_the_season_file(
    league: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    order: list[str] = []
    real_write = season_sim._write_atomic

    def recording(path: Path, write: Any) -> None:
        order.append(path.name)
        real_write(path, write)

    monkeypatch.setattr(season_sim, "_write_atomic", recording)
    run(_args(league))
    assert order == ["rows.parquet", "season.json"]


def test_held_out_run_is_logged_and_refused_the_second_time(league: Path) -> None:
    run(_args(league, "--heldout"))
    log = (league / "outputs/app_season/heldout_runs.jsonl").read_text().splitlines()
    assert len(log) == 1
    record = json.loads(log[0])
    assert record["reason"] is None and "tree" in record
    season = json.loads((league / "models/app_season/season.json").read_text())
    assert season["heldout"]["n"] == 8
    assert season["heldout_seasons"] == list(HELDOUT_SEASONS)
    assert "Test disclosure" in season["heldout"]["disclosure"]
    with pytest.raises(ValueError, match="runs once"):
        run(_args(league, "--heldout"))
    with pytest.raises(ValueError, match="erase"):
        run(_args(league))


def test_repeat_held_out_run_needs_a_reason_and_logs_it(league: Path) -> None:
    run(_args(league, "--heldout"))
    run(_args(league, "--heldout", "--repeat-heldout", "schedule fixed"))
    lines = (league / "outputs/app_season/heldout_runs.jsonl").read_text().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[1])["reason"] == "schedule fixed"


def test_crash_after_the_log_line_still_uses_up_the_held_out_run(
    league: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def crash(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(season_sim, "simulate_season", crash)
    with pytest.raises(RuntimeError):
        run(_args(league, "--heldout"))
    assert len((league / "outputs/app_season/heldout_runs.jsonl").read_text().splitlines()) == 1
    monkeypatch.undo()
    with pytest.raises(ValueError, match="runs once"):
        run(_args(league, "--heldout"))


def test_module_uses_the_fixed_2000_seasons() -> None:
    assert season_sim.SIMS == 2000
