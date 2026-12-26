"""Tests for simnba.parse: snake-casing and result-set -> DataFrame conversion."""

from typing import Any

import pandas as pd
import pytest
from conftest import FIXTURE_DIR, load_fixture

from simnba.parse import frames, snake

ALL_FIXTURES = sorted(p.stem for p in FIXTURE_DIR.glob("*.json"))


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("FG_PCT", "fg_pct"),
        ("TeamID", "team_id"),
        ("gameId", "game_id"),
        ("PLAYER_ID", "player_id"),
        ("In The Paint (Non-RA)", "in_the_paint_non_ra"),
        ("Less Than 6Ft", "less_than_6ft"),
        ("3 Pointers", "3_pointers"),
        ("Four Factors", "four_factors"),
        ("xLegacy", "x_legacy"),
        ("gameDateUTC", "game_date_utc"),
        ("Above the Break 3", "above_the_break_3"),
        ("sp_work_OFF_RATING", "sp_work_off_rating"),
    ],
)
def test_snake(raw: str, expected: str) -> None:
    assert snake(raw) == expected


def test_fixture_dir_is_populated() -> None:
    assert len(ALL_FIXTURES) == 63


@pytest.mark.parametrize("name", ALL_FIXTURES)
def test_frames_parses_every_fixture(name: str) -> None:
    result = frames(load_fixture(name))
    assert result
    for df in result.values():
        assert len(df.columns) > 0
        assert df.columns.is_unique
        assert all(p == snake(p) for c in df.columns for p in c.split("__"))


def test_plain_result_set_keyed_by_original_name() -> None:
    result = frames(load_fixture("LeagueDashPlayerStats__Advanced_1996-97"))
    assert list(result) == ["LeagueDashPlayerStats"]
    df = result["LeagueDashPlayerStats"]
    assert len(df) == 5
    assert {"player_id", "team_id", "fg_pct", "sp_work_off_rating"} <= set(df.columns)


def test_multi_set_endpoint_returns_every_set() -> None:
    result = frames(load_fixture("CommonTeamRoster__2023-24_1610612749"))
    assert set(result) == {"CommonTeamRoster", "Coaches"}
    assert "team_id" in result["CommonTeamRoster"].columns


def test_empty_result_set_keeps_columns() -> None:
    df = frames(load_fixture("LeagueDashPlayerStats__Base_1995-96"))["LeagueDashPlayerStats"]
    assert len(df) == 0
    assert "player_id" in df.columns


def test_shot_locations_player_grouped_columns() -> None:
    df = frames(load_fixture("LeagueDashPlayerShotLocations__1996-97"))["ShotLocations"]
    assert len(df) == 5
    assert {"player_id", "team_id", "nickname"} <= set(df.columns)
    assert {"restricted_area__fgm", "above_the_break_3__fg_pct", "backcourt__fga"} <= set(
        df.columns
    )
    assert len(df.columns) == 6 + 8 * 3


def test_shot_locations_empty_keeps_grouped_columns() -> None:
    df = frames(load_fixture("LeagueDashPlayerShotLocations__1995-96"))["ShotLocations"]
    assert len(df) == 0
    assert "restricted_area__fgm" in df.columns


def test_shot_locations_team_opponent_columns() -> None:
    df = frames(load_fixture("LeagueDashTeamShotLocations__Opponent_1996-97"))["ShotLocations"]
    assert {"team_id", "restricted_area__opp_fga", "mid_range__opp_fg_pct"} <= set(df.columns)


def test_shot_locations_surplus_group_names_are_ignored() -> None:
    env = load_fixture("LeagueDashTeamShotLocations__Opponent_1996-97")
    # Drop the last column group (3 stats) so the data carries 7 groups for 8 names.
    hdr = env["response"]["resultSets"]["headers"][1]
    hdr["columnNames"] = hdr["columnNames"][:-3]
    env["response"]["resultSets"]["rowSet"] = [
        r[:-3] for r in env["response"]["resultSets"]["rowSet"]
    ]
    df = frames(env)["ShotLocations"]
    assert "backcourt__opp_fga" in df.columns
    assert "corner_3__opp_fga" not in df.columns
    assert len(df.columns) == 2 + 7 * 3


def test_shot_locations_more_groups_than_names_raises() -> None:
    env = load_fixture("LeagueDashTeamShotLocations__Opponent_1996-97")
    env["response"]["resultSets"]["headers"][0]["columnNames"] = ["Restricted Area"]
    with pytest.raises(ValueError, match="shot location"):
        frames(env)


def test_playbyplay_v3_frame() -> None:
    df = frames(load_fixture("PlayByPlayV3__0022300062"))["PlayByPlay"]
    assert len(df) == 40
    assert {"action_number", "period", "clock", "person_id", "x_legacy", "shot_distance"} <= set(
        df.columns
    )
    assert set(df["game_id"]) == {"0022300062"}


def test_playbyplay_v3_empty_keeps_columns() -> None:
    df = frames(load_fixture("PlayByPlayV3__0029500001"))["PlayByPlay"]
    assert len(df) == 0
    assert {"game_id", "action_number", "x_legacy"} <= set(df.columns)


def test_playbyplay_labels_are_trimmed_and_nothing_else_is() -> None:
    # Real 2000-01 rows: 11 games have action labels padded to 40 characters.
    envelope = load_fixture("PlayByPlayV3__0020000374")
    raw_actions = envelope["response"]["game"]["actions"]
    df = frames(envelope)["PlayByPlay"]

    assert any(a["actionType"] != a["actionType"].strip() for a in raw_actions)
    assert list(df["action_type"]) == [a["actionType"].strip() for a in raw_actions]
    assert list(df["sub_type"]) == [a["subType"].strip() for a in raw_actions]
    for key in raw_actions[0]:
        if key in ("actionType", "subType"):
            continue
        for value, raw in zip(df[snake(key)], (a[key] for a in raw_actions), strict=True):
            assert value == raw or (pd.isna(value) and raw is None), key


def test_schedule_flattens_one_level_and_drops_lists() -> None:
    df = frames(load_fixture("ScheduleLeagueV2__2024-25"))["SeasonGames"]
    assert len(df) == 3
    assert {"game_id", "home_team__team_id", "away_team__score", "game_date_est"} <= set(df.columns)
    assert "points_leaders" not in df.columns
    assert not any(c.startswith("broadcasters") for c in df.columns)


def test_duplicate_columns_raise_naming_them() -> None:
    env: dict[str, Any] = {
        "endpoint": "X",
        "response": {"resultSets": [{"name": "S", "headers": ["TeamID", "TEAM_ID"], "rowSet": []}]},
    }
    with pytest.raises(ValueError, match="team_id"):
        frames(env)


def test_unexpected_shape_raises() -> None:
    with pytest.raises(ValueError, match="resultSet"):
        frames({"endpoint": "X", "response": {"nope": 1}})


# --- fix round 1: hostile input, collisions, constants, grouping ---------------------------


def _env(response: dict[str, Any], endpoint: str = "X") -> dict[str, Any]:
    return {"endpoint": endpoint, "response": response}


def _rs(headers: Any, rows: Any) -> dict[str, Any]:
    return _env({"resultSets": [{"name": "S", "headers": headers, "rowSet": rows}]})


def _schedule(games: Any, dates: Any = None) -> dict[str, Any]:
    gd = dates if dates is not None else [{"gameDate": "d", "games": games}]
    return _env({"leagueSchedule": {"gameDates": gd}}, "ScheduleLeagueV2")


def _pbp(actions: Any, game: Any = None) -> dict[str, Any]:
    g = game if game is not None else {"gameId": "0021", "actions": actions}
    return _env({"game": g}, "PlayByPlayV3")


@pytest.mark.parametrize(
    "env",
    [
        _rs(["A", 3], []),
        _rs(["A", ""], []),
        _rs("PLAYER_ID", []),
        _rs(None, []),
        _rs(["A", "B"], [[1]]),
        _rs(["A", "B"], ["xy"]),
        _rs(["A", "B"], [{"A": 1, "B": 2}]),
        _rs(["A", "B"], "rows"),
        _rs(["A", "-"], []),
        _env({"resultSets": "oops"}),
        _env({"resultSets": [5]}),
        _env({"resultSet": 5}),
    ],
)
def test_hostile_result_sets_raise_value_error(env: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        frames(env)


@pytest.mark.parametrize(
    "env",
    [
        _schedule([], dates="nope"),
        _schedule([], dates=[{"gameDate": "d"}]),
        _schedule("nope"),
        _schedule([5]),
        _schedule([], dates=[7]),
        _env({"leagueSchedule": "x"}, "ScheduleLeagueV2"),
        _env({"leagueSchedule": {}}, "ScheduleLeagueV2"),
        _pbp([], game={"gameId": "1"}),
        _pbp("nope"),
        _pbp([5]),
        _pbp([], game="x"),
        _pbp([{"actionNumber": 1}, {"actionNumber": 1, "extra": 2}]),
    ],
)
def test_hostile_pbp_and_schedule_raise_value_error(env: dict[str, Any]) -> None:
    with pytest.raises(ValueError):
        frames(env)


def test_schedule_snake_collision_names_both_keys_and_column() -> None:
    with pytest.raises(ValueError, match=r"gameId.*game_id|game_id.*gameId") as exc:
        frames(_schedule([{"gameId": "1", "game_id": "2"}]))
    assert "game_id" in str(exc.value)


def test_schedule_flatten_collision_raises() -> None:
    game = {"homeTeam": {"teamId": 1, "team_id": 2}}
    with pytest.raises(ValueError, match="home_team__team_id"):
        frames(_schedule([game]))


def test_schedule_empty_keeps_columns() -> None:
    for env in (_schedule([], dates=[]), _schedule([])):
        df = frames(env)["SeasonGames"]
        assert len(df) == 0
        assert {"game_id", "home_team__team_id", "away_team__team_id"} <= set(df.columns)


def test_schedule_constant_matches_real_fixture() -> None:
    real = frames(load_fixture("ScheduleLeagueV2__2024-25"))["SeasonGames"]
    empty = frames(_schedule([]))["SeasonGames"]
    assert set(empty.columns) == set(real.columns)


def test_pbp_constant_matches_real_fixture() -> None:
    real = frames(load_fixture("PlayByPlayV3__0022300062"))["PlayByPlay"]
    empty = frames(load_fixture("PlayByPlayV3__0029500001"))["PlayByPlay"]
    assert set(empty.columns) == set(real.columns)


def test_pbp_and_schedule_key_order_is_irrelevant() -> None:
    a = {"actionNumber": 1, "period": 2}
    b = {"period": 4, "actionNumber": 3}
    df = frames(_pbp([a, b]))["PlayByPlay"]
    assert df["action_number"].tolist() == [1, 3]
    assert df["period"].tolist() == [2, 4]
    g1 = {"gameId": "1", "day": "Mon"}
    g2 = {"day": "Tue", "gameId": "2"}
    sched = frames(_schedule([g1, g2]))["SeasonGames"]
    assert sched["game_id"].tolist() == ["1", "2"]
    assert sched["day"].tolist() == ["Mon", "Tue"]


def test_shot_locations_wrong_skip_raises() -> None:
    env = load_fixture("LeagueDashTeamShotLocations__Opponent_1996-97")
    env["response"]["resultSets"]["headers"][0]["columnsToSkip"] = 5
    with pytest.raises(ValueError, match="stat names"):
        frames(env)


def test_shot_locations_non_string_group_name_raises() -> None:
    env = load_fixture("LeagueDashTeamShotLocations__Opponent_1996-97")
    env["response"]["resultSets"]["headers"][0]["columnNames"][0] = 7
    with pytest.raises(ValueError, match="shot location"):
        frames(env)


def test_ids_keep_dtypes() -> None:
    log = frames(load_fixture("LeagueGameLog__T_1995-96"))["LeagueGameLog"]
    assert str(log["game_id"].dtype) == "str"
    assert log["game_id"].str.startswith("00").all()
    assert str(log["season_id"].dtype) == "str"
    assert log["team_id"].dtype == "int64"
