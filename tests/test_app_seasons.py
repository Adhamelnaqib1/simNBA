"""Tests for the 2026-27 teams, the season files and the season index (contract version 4).

Every test uses small synthetic data: in-memory DuckDB, no network, nothing from data/.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import duckdb
import pandas as pd
import pytest

from simnba import app_seasons as sea

EAST = [1, 2]
WEST = [3, 4]
CONF = {1: "East", 2: "East", 3: "West", 4: "West"}


def _team(tid: int, abbr: str, roster: list[tuple[int, float]]) -> dict[str, Any]:
    """A team dict as team_records makes it: id, names, pace and a roster of slots."""
    return {
        "id": tid,
        "abbr": abbr,
        "city": "City",
        "name": abbr,
        "pace": 100.0,
        "roster": [{"playerId": p, "minutes": m} for p, m in roster],
    }


# ---------------------------------------------------------------- conferences


def test_conference_map_has_thirty_franchises_fifteen_each() -> None:
    assert len(sea.CONFERENCE_BY_FRANCHISE) == 30
    values = list(sea.CONFERENCE_BY_FRANCHISE.values())
    assert values.count("East") == 15 and values.count("West") == 15
    assert sea.conference_of(1610612738, "2018-19") == "East"  # Boston
    assert sea.conference_of(1610612747, "2018-19") == "West"  # Los Angeles Lakers


def test_unknown_franchise_is_an_error() -> None:
    with pytest.raises(ValueError, match="1234"):
        sea.conference_of(1234, "2018-19")


def test_new_orleans_is_in_the_east_only_in_2002_03_and_2003_04() -> None:
    # The game log meets every East team 3 or 4 times and every West team twice (the rule).
    assert sea.conference_of(1610612740, "2002-03") == "East"
    assert sea.conference_of(1610612740, "2003-04") == "East"
    assert sea.conference_of(1610612740, "2001-02") == "West"
    assert sea.conference_of(1610612740, "2004-05") == "West"


def test_other_franchises_keep_their_conference_in_the_old_seasons() -> None:
    assert sea.conference_of(1610612738, "1996-97") == "East"  # Boston
    assert sea.conference_of(1610612763, "1996-97") == "West"  # Vancouver, now Memphis


CONF6 = {1: "East", 2: "East", 3: "East", 4: "West", 5: "West", 6: "West"}


def _pattern_games(cross: int, same: int) -> list[tuple[int, int]]:
    """Games among six teams, three East (1 to 3) and three West (4 to 6): every pair inside a
    conference meets ``same`` times and every pair across meets ``cross`` times."""
    games: list[tuple[int, int]] = []
    for group in ((1, 2, 3), (4, 5, 6)):
        for i, a in enumerate(group):
            for b in group[i + 1 :]:
                games += [(a, b)] * same
    for a in (1, 2, 3):
        for b in (4, 5, 6):
            games += [(a, b)] * cross
    return games


def test_conference_pattern_passes_when_each_pair_meets_its_rule() -> None:
    sea.check_conference_pattern(_pattern_games(cross=2, same=3), CONF6)
    sea.check_conference_pattern(_pattern_games(cross=2, same=4), CONF6)


def test_conference_pattern_refuses_a_cross_conference_pair_with_three_games() -> None:
    with pytest.raises(ValueError, match="teams 1 and 4 meet 3 times across"):
        sea.check_conference_pattern(_pattern_games(cross=2, same=3) + [(1, 4)], CONF6)


def test_conference_pattern_refuses_a_same_conference_pair_with_two_games() -> None:
    games = _pattern_games(cross=2, same=3)
    games.remove((2, 3))  # teams 2 and 3 now meet twice inside the East
    with pytest.raises(ValueError, match="teams 2 and 3 meet 2 times in one conference"):
        sea.check_conference_pattern(games, CONF6)


def _old_games(cross: int, same: int) -> list[tuple[int, int]]:
    """Games among six teams for an old season: ``same`` meetings inside each conference of
    (1 to 3) and (4 to 6), ``cross`` meetings for each pair across."""
    return _pattern_games(cross=cross, same=same)


def test_82_game_old_pattern_passes_for_two_across_and_three_to_five_within() -> None:
    for same in (3, 4, 5):
        sea.check_past_conference_pattern(_old_games(cross=2, same=same), CONF6, 82)


def test_82_game_old_pattern_refuses_one_team_moved_to_the_other_conference() -> None:
    # Team 3 moved to the West: its meetings with the East now count as across (3 or 4 times).
    moved = {**CONF6, 3: "West"}
    with pytest.raises(ValueError, match="across conferences, expected 2"):
        sea.check_past_conference_pattern(_old_games(cross=2, same=3), moved, 82)


def test_82_game_old_pattern_refuses_a_same_conference_pair_with_two_games() -> None:
    games = _old_games(cross=2, same=3)
    games.remove((2, 3))
    with pytest.raises(ValueError, match="teams 2 and 3 meet 2 times in one conference"):
        sea.check_past_conference_pattern(games, CONF6, 82)


def test_50_game_old_pattern_allows_zero_or_one_across_and_three_or_four_within() -> None:
    sea.check_past_conference_pattern(_old_games(cross=0, same=3), CONF6, 50)
    sea.check_past_conference_pattern(_old_games(cross=1, same=4), CONF6, 50)


def test_50_game_old_pattern_refuses_two_meetings_across() -> None:
    with pytest.raises(ValueError, match="across conferences, expected 0 or 1"):
        sea.check_past_conference_pattern(_old_games(cross=2, same=3), CONF6, 50)


def test_old_pattern_refuses_a_season_length_it_was_not_checked_on() -> None:
    with pytest.raises(ValueError, match="no schedule rule for 60 games"):
        sea.check_past_conference_pattern(_old_games(cross=2, same=3), CONF6, 60)


def test_season_conference_map_is_the_franchise_map_with_the_season_exception() -> None:
    assert sea.season_conference_map("2002-03", [1610612740, 1610612738]) == {
        1610612740: "East",
        1610612738: "East",
    }
    assert sea.season_conference_map("2004-05", [1610612740]) == {1610612740: "West"}


def test_conference_map_names_milwaukee_east_and_dallas_west() -> None:
    assert sea.conference_of(1610612749, "2018-19") == "East"  # Milwaukee Bucks
    assert sea.conference_of(1610612742, "2018-19") == "West"  # Dallas Mavericks
    assert sea.conference_of(1610612738, "2018-19") == "East"  # Boston Celtics
    assert sea.conference_of(1610612747, "2018-19") == "West"  # Los Angeles Lakers


# ---------------------------------------------------------------- minutes


def test_allocated_minutes_sum_to_240_and_leave_out_players_without_minutes() -> None:
    weights = {p: 1000.0 for p in range(1, 9)} | {9: 0.0, 10: 500.0}
    minutes = sea.allocate_minutes(weights)
    assert sum(minutes.values()) == 240.0
    assert 9 not in minutes
    assert minutes[10] < minutes[1]


def test_a_player_above_48_minutes_is_an_error_never_clipped() -> None:
    with pytest.raises(ValueError, match="above 48"):
        sea.allocate_minutes({1: 100.0})


def test_five_equal_players_get_48_minutes_each() -> None:
    minutes = sea.allocate_minutes({p: 10.0 for p in range(1, 6)})
    assert minutes == {p: 48.0 for p in range(1, 6)}


def test_team_without_any_minutes_is_an_error() -> None:
    with pytest.raises(ValueError, match="no minutes"):
        sea.allocate_minutes({1: 0.0, 2: 0.0})


def test_traded_player_minutes_all_go_to_his_current_team() -> None:
    # Player 5 played 1,000 minutes this season for three teams and is on team A's roster only.
    # The weight is his whole-season total, so team A carries all of it and team B none.
    roster = pd.DataFrame(
        {"player_id": [5, 6, 7, 8, 9, 10, 11, 12, 13, 14], "team_id": [1] * 5 + [2] * 5}
    )
    minutes = {p: 1000.0 for p in range(5, 15)}
    info = pd.DataFrame(
        {
            "team_id": [1, 2],
            "abbr": ["AAA", "BBB"],
            "city": ["A", "C"],
            "name": ["B", "D"],
        }
    )
    teams = sea.current_team_records(info, roster, minutes, {1: 100.0, 2: 100.0})
    by_abbr = {t["abbr"]: t for t in teams}
    slots_a = {s["playerId"]: s["minutes"] for s in by_abbr["AAA"]["roster"]}
    slots_b = {s["playerId"]: s["minutes"] for s in by_abbr["BBB"]["roster"]}
    assert slots_a[5] == 48.0
    assert 5 not in slots_b
    assert sum(slots_a.values()) == 240.0 and sum(slots_b.values()) == 240.0


# ---------------------------------------------------------------- rosters


def _info(*ids: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "team_id": list(ids),
            "abbr": [f"T{i}" for i in ids],
            "city": ["A"] * len(ids),
            "name": ["B"] * len(ids),
        }
    )


def test_roster_with_a_team_missing_is_an_error() -> None:
    roster = pd.DataFrame({"player_id": [1, 2], "team_id": [1, 1]})
    with pytest.raises(ValueError, match="team 2 has no roster"):
        sea.current_team_records(_info(1, 2), roster, {1: 10.0, 2: 10.0}, {1: 100.0, 2: 100.0})


def test_player_listed_twice_on_one_roster_is_an_error() -> None:
    roster = pd.DataFrame({"player_id": [1, 1], "team_id": [1, 1]})
    with pytest.raises(ValueError, match="player 1"):
        sea.check_current_rosters(roster, {1})


def test_player_on_two_rosters_is_an_error() -> None:
    roster = pd.DataFrame({"player_id": [1, 1], "team_id": [1, 2]})
    with pytest.raises(ValueError, match="player 1"):
        sea.check_current_rosters(roster, {1, 2})


def test_roster_row_without_a_player_or_team_is_an_error() -> None:
    roster = pd.DataFrame({"player_id": [1, None], "team_id": [1, 1]})
    with pytest.raises(ValueError, match="missing"):
        sea.check_current_rosters(roster, {1})


def test_roster_row_for_an_unknown_team_is_an_error() -> None:
    roster = pd.DataFrame({"player_id": [1], "team_id": [9]})
    with pytest.raises(ValueError, match="team 9"):
        sea.check_current_rosters(roster, {1})


# ---------------------------------------------------------------- games


def test_games_are_put_in_date_order_then_game_id_as_positions() -> None:
    schedule = pd.DataFrame(
        {
            "game_id": ["0021", "0022", "0023"],
            "game_date": pd.to_datetime(["2025-01-02", "2025-01-01", "2025-01-02"]),
            "home_team_id": [2, 1, 1],
            "away_team_id": [1, 2, 2],
        }
    )
    games = sea.ordered_games(schedule)
    assert games == [(1, 2), (2, 1), (1, 2)]


@pytest.fixture
def small_map(monkeypatch: pytest.MonkeyPatch) -> dict[int, str]:
    """Teams 1 and 2 East, 3 and 4 West, so the season tests need no real franchise ids."""
    monkeypatch.setattr(sea, "CONFERENCE_BY_FRANCHISE", dict(CONF))
    return CONF


def _season_teams() -> list[dict[str, Any]]:
    return [
        _team(1, "AAA", [(10, 240.0)]),
        _team(2, "BBB", [(20, 240.0)]),
        _team(3, "CCC", [(30, 240.0)]),
        _team(4, "DDD", [(40, 240.0)]),
    ]


def test_past_season_file_has_conference_record_and_games_as_positions(
    small_map: dict[int, str],
) -> None:
    teams = _season_teams()
    # Each team plays three games in total: the 2-game cycle 1-2, 3-4 and 1-3 gives each team 3.
    records = {1: (2, 1), 2: (1, 2), 3: (2, 1), 4: (1, 2)}
    games = [(1, 2), (3, 4), (1, 3), (2, 4), (1, 4), (2, 3)]
    doc = sea.season_file("2024-25", teams, records, games)
    assert doc["season"] == "2024-25"
    by_id = {t["id"]: t for t in doc["teams"]}
    assert by_id[3]["conf"] == "West" and by_id[3]["record"] == {"w": 2, "l": 1}
    assert doc["games"] == [[0, 1], [2, 3], [0, 2], [1, 3], [0, 3], [1, 2]]  # home first


def test_season_file_refuses_games_that_disagree_with_the_game_log(
    small_map: dict[int, str],
) -> None:
    teams = _season_teams()
    records = {1: (2, 1), 2: (1, 2), 3: (2, 1), 4: (1, 2)}
    with pytest.raises(ValueError, match="game log"):
        sea.season_file("2024-25", teams, records, [(1, 2), (3, 4)])


def test_season_file_refuses_a_team_outside_the_conference_map(small_map: dict[int, str]) -> None:
    teams = [_team(1, "AAA", [(10, 240.0)]), _team(99, "ZZZ", [(20, 240.0)])]
    with pytest.raises(ValueError, match="99"):
        sea.season_file("2024-25", teams, {1: (0, 0), 99: (0, 0)}, [])


def test_current_season_file_refuses_a_team_with_the_wrong_number_of_games(
    small_map: dict[int, str],
) -> None:
    teams = _season_teams()
    games = [(1, 2), (3, 4), (1, 3), (2, 4)]  # two games for each team
    with pytest.raises(ValueError, match="3 games"):
        sea.current_season_file(teams, games, games_per_team=3)


def test_current_season_file_records_are_null_and_games_as_positions(
    small_map: dict[int, str],
) -> None:
    teams = _season_teams()
    games = [(1, 2), (3, 4), (1, 3), (2, 4)]
    doc = sea.current_season_file(teams, games, games_per_team=2)
    assert doc["season"] == "2026-27"
    assert all(t["record"] is None for t in doc["teams"])
    assert doc["games"] == [[0, 1], [2, 3], [0, 2], [1, 3]]


# ---------------------------------------------------------------- season index


def _season_doc(**overrides: Any) -> dict[str, Any]:
    doc: dict[str, Any] = {
        "hca": 2.5,
        "sigma": 12.2,
        "miss_sd": {"net": 2.7},
        "sims": 2000,
        "seed": 42,
        "heldout_seasons": ["2024-25", "2025-26"],
        "heldout": {
            "rmse": 9.86,
            "baseline_rmse": 12.74,
            "z": 2.53,
            "verdict": "beats",
            "n": 60,
            "coverage": {"held": 54, "n": 60},
        },
    }
    doc.update(overrides)
    return doc


def test_season_index_lists_seasons_newest_first_with_the_model_and_its_test() -> None:
    index = sea.season_index(
        _season_doc(), ["2026-27", "2025-26"], "Test seasons 2024-25 and 2025-26"
    )
    assert index["seasons"] == ["2026-27", "2025-26"]
    assert index["model"] == {"hca": 2.5, "sigma": 12.2, "missSd": 2.7, "sims": 2000, "seed": 42}
    assert index["test"] == {
        "rmse": 9.86,
        "baselineRmse": 12.74,
        "z": 2.53,
        "verdict": "beats",
        "n": 60,
        "held": 54,
        "heldout": "Test seasons 2024-25 and 2025-26",
    }


def test_season_json_without_a_held_out_block_is_refused() -> None:
    with pytest.raises(ValueError, match="heldout"):
        sea.season_index(_season_doc(heldout=None), ["2025-26"], "Test season 2025-26")


def test_season_index_verdict_must_agree_with_its_z() -> None:
    doc = _season_doc()
    doc["heldout"]["verdict"] = "loses"
    with pytest.raises(ValueError, match="verdict"):
        sea.season_index(doc, ["2025-26"], "Test season 2025-26")


def test_newest_roster_row_replaces_the_older_one_for_names_and_positions() -> None:
    old = pd.DataFrame({"player_id": [1, 2], "name": ["Old One", "Old Two"], "pos": ["G", "F"]})
    new = pd.DataFrame({"player_id": [1], "name": ["New One"], "pos": ["C"]})
    merged = sea.newest_names(old, new)
    by_id = {int(r.player_id): r for r in merged.itertuples(index=False)}
    assert by_id[1].name == "New One" and by_id[1].pos == "C"
    assert by_id[2].name == "Old Two" and by_id[2].pos == "F"


# ---------------------------------------------------------------- readers on a small database


def _season_db() -> duckdb.DuckDBPyConnection:
    """An in-memory database with the tables the 2026-27 readers and season_pairs read."""
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_leaguegamelog__p (season VARCHAR, season_id VARCHAR, "
        'player_id BIGINT, team_id BIGINT, game_id VARCHAR, "min" DOUBLE)'
    )
    # Player 1 was traded: 10 minutes for team 10 and 20 for team 20. Player 2 played 0 minutes.
    # Player 3 has minutes only in 2025-26, which the 2026-27 total must not count.
    con.execute(
        "INSERT INTO raw_leaguegamelog__p VALUES "
        "('2026-27', '22026', 1, 10, '0022600001', 10.0), "
        "('2026-27', '22026', 1, 20, '0022600002', 20.0), "
        "('2026-27', '22026', 2, 10, '0022600001', 0.0), "
        "('2026-27', '22026', 3, 10, '0022600001', 5.0), "
        "('2025-26', '22025', 3, 10, '0022500001', 99.0)"
    )
    con.execute(
        "CREATE TABLE raw_scheduleleaguev2__seasongames (game_id VARCHAR, season VARCHAR, "
        "game_date_est VARCHAR, home_team__team_id BIGINT, away_team__team_id BIGINT, "
        "is_neutral BOOLEAN)"
    )
    con.execute(
        "INSERT INTO raw_scheduleleaguev2__seasongames VALUES "
        "('0012600001', '2026-27', '2026-10-03T00:00:00Z', 1, 2, false), "  # preseason
        "('0022600001', '2026-27', '2026-10-20T00:00:00Z', 1, 2, false), "
        "('0022600002', '2026-27', '2026-10-20T00:00:00Z', 3, 1, true), "  # neutral, same day
        "('0062600001', '2026-27', '2026-12-11T00:00:00Z', 2, 3, false), "  # knockout
        "('0022500001', '2025-26', '2025-10-20T00:00:00Z', 4, 5, false)"
    )
    con.execute(
        "CREATE TABLE raw_leaguegamelog__t (season VARCHAR, season_id VARCHAR, "
        'team_id BIGINT, game_id VARCHAR, "min" DOUBLE, wl VARCHAR)'
    )
    con.execute(
        "INSERT INTO raw_leaguegamelog__t VALUES "
        "('2024-25', '22024', 1, '0022400001', 240.0, 'W'), "
        "('2024-25', '22024', 2, '0022400001', 240.0, 'L'), "
        "('2024-25', '12024', 1, '0012400001', 240.0, 'W'), "  # preseason, not a season game
        "('2024-25', '12024', 2, '0012400001', 240.0, 'L'), "
        "('2024-25', '22024', 3, '0022400002', 240.0, 'W'), "
        "('2024-25', '22024', 2, '0022400002', 240.0, 'L'), "
        "('2024-25', '22024', 2, '0022400003', NULL, NULL)"  # not played: no minutes, no result
    )
    return con


def test_current_minutes_add_a_traded_players_minutes_over_every_team() -> None:
    con = _season_db()
    minutes = sea.current_minutes(con)
    # Player 1: 10 + 20 over two teams. Player 2 has 0 minutes; player 3 has none this season.
    assert minutes == {1: 30.0, 3: 5.0}


def test_current_schedule_takes_regular_season_games_with_their_named_home_side() -> None:
    con = _season_db()
    games = sea.current_schedule(con).sort_values("game_id").reset_index(drop=True)
    assert games["game_id"].tolist() == ["0022600001", "0022600002"]
    assert games["home_team_id"].tolist() == [1, 3]  # home as the schedule names it
    assert games["away_team_id"].tolist() == [2, 1]
    assert [d.date() for d in games["game_date"]] == [date(2026, 10, 20), date(2026, 10, 20)]


def test_season_pairs_are_the_played_regular_season_games_of_one_season() -> None:
    con = _season_db()
    pairs = sorted(tuple(sorted(p)) for p in sea.season_pairs(con, "2024-25"))
    assert pairs == [(1, 2), (2, 3)]  # the preseason game and the unplayed game are left out


def test_last_played_date_is_the_latest_played_2026_27_game() -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_leaguegamelog__t (season VARCHAR, team_id BIGINT, "
        'game_id VARCHAR, game_date VARCHAR, "min" DOUBLE, wl VARCHAR)'
    )
    con.execute(
        "INSERT INTO raw_leaguegamelog__t VALUES "
        "('2026-27', 1, '0022600001', '2026-12-24T00:00:00Z', 240.0, 'W'), "
        "('2026-27', 1, '0022600009', '2026-12-25T00:00:00Z', 240.0, 'L'), "
        "('2026-27', 1, '0022600010', '2026-12-30T00:00:00Z', NULL, NULL)"  # not played yet
    )
    assert sea.last_played_date(con) == date(2026, 12, 25)


def test_box_paces_is_the_mean_possessions_per_game_not_the_median() -> None:
    # Possessions are fga + coef * fta - oreb + tov; fta, oreb and tov are 0 so each game is its
    # fga: 90, 100, 130. The mean is 320 / 3 (106.7) and the median 100, so the two differ.
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_leaguegamelog__t (season VARCHAR, team_id BIGINT, game_id VARCHAR, "
        'fga DOUBLE, fta DOUBLE, oreb DOUBLE, tov DOUBLE, "min" DOUBLE, wl VARCHAR)'
    )
    con.execute(
        "INSERT INTO raw_leaguegamelog__t VALUES "
        "('2026-27', 1, '0022600001', 90, 0, 0, 0, 240, 'W'), "
        "('2026-27', 1, '0022600002', 100, 0, 0, 0, 240, 'L'), "
        "('2026-27', 1, '0022600003', 130, 0, 0, 0, 240, 'W')"
    )
    con.execute(
        "CREATE TABLE raw_leaguegamelog__p (season VARCHAR, team_id BIGINT, game_id VARCHAR, "
        '"min" DOUBLE)'
    )
    con.execute(
        "INSERT INTO raw_leaguegamelog__p VALUES "
        "('2026-27', 1, '0022600001', 240), "
        "('2026-27', 1, '0022600002', 240), "
        "('2026-27', 1, '0022600003', 240)"
    )
    paces = sea.box_paces(con, "2026-27", 0.44)
    assert list(paces) == [1]
    assert paces[1] == pytest.approx(320 / 3)
