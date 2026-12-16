"""Tests for simnba.parse: snake-casing and result-set -> DataFrame conversion."""

from typing import Any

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
    assert len(ALL_FIXTURES) == 62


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
