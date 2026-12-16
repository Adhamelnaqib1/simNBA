"""Tests for simnba.schema: table naming and required-column validation."""

import pytest
from conftest import FIXTURE_DIR, load_fixture

from simnba.parse import frames
from simnba.schema import (
    COMMON_MULTI_SET,
    REQUIRED,
    TABLE_VARIANT_PARAMS,
    SchemaError,
    table_name,
    validate,
)

ALL_FIXTURES = sorted(p.stem for p in FIXTURE_DIR.glob("*.json"))
# Endpoints the fetcher requests (PlayerCareerStats and ShotChartDetail are not fetched in P1).
FETCHED = {
    "LeagueGameLog",
    "LeagueDashPlayerStats",
    "LeagueDashTeamStats",
    "LeagueDashPlayerShotLocations",
    "LeagueDashTeamShotLocations",
    "ScheduleLeagueV2",
    "LeagueDashPtStats",
    "LeagueDashPtDefend",
    "LeagueDashPtTeamDefend",
    "SynergyPlayTypes",
    "LeagueHustleStatsPlayer",
    "LeagueHustleStatsTeam",
    "CommonTeamRoster",
    "LeagueDashLineups",
    "GameRotation",
    "PlayByPlayV3",
}


_MT = "measure_type_detailed_defense"
_PT = "player_or_team"
_PTM = "pt_measure_type"
_POT = "player_or_team_abbreviation"
_LPS = "LeagueDashPlayerStats"
_LSL = "LeagueDashPlayerShotLocations"


@pytest.mark.parametrize(
    ("endpoint", "set_name", "params", "expected"),
    [
        (_LPS, _LPS, {_MT: "Advanced"}, "leaguedashplayerstats__advanced"),
        (_LPS, _LPS, {}, "leaguedashplayerstats__base"),
        (
            "LeagueDashTeamStats",
            "LeagueDashTeamStats",
            {_MT: "Opponent"},
            "leaguedashteamstats__opponent",
        ),
        (
            "LeagueDashPtStats",
            "LeagueDashPtStats",
            {_PT: "Player", _PTM: "CatchShoot"},
            "leaguedashptstats__player__catchshoot",
        ),
        ("LeagueDashPtStats", "LeagueDashPtStats", {}, "leaguedashptstats__team__speeddistance"),
        ("CommonTeamRoster", "Coaches", {"season": "2023-24"}, "commonteamroster__coaches"),
        ("LeagueGameLog", "LeagueGameLog", {_POT: "P"}, "leaguegamelog__p"),
        ("SynergyPlayTypes", "SynergyPlayType", {_POT: "P"}, "synergyplaytypes__p"),
        (
            "LeagueDashPtDefend",
            "LeagueDashPTDefend",
            {"defense_category": "Less Than 6Ft"},
            "leaguedashptdefend__less_than_6ft",
        ),
        ("LeagueDashPtTeamDefend", "LeagueDashPtTeamDefend", {}, "leaguedashptteamdefend__overall"),
        ("PlayByPlayV3", "PlayByPlay", {"game_id": "0022300062"}, "playbyplayv3__playbyplay"),
        ("GameRotation", "HomeTeam", {"game_id": "0022300062"}, "gamerotation__hometeam"),
        ("ScheduleLeagueV2", "SeasonGames", {}, "scheduleleaguev2__seasongames"),
        (
            _LSL,
            "ShotLocations",
            {"measure_type_simple": "Opponent"},
            "leaguedashplayershotlocations__opponent",
        ),
        (
            "LeagueHustleStatsPlayer",
            "HustleStatsPlayer",
            {"season": "2015-16"},
            "leaguehustlestatsplayer",
        ),
    ],
)
def test_table_name(
    endpoint: str, set_name: str, params: dict[str, str | int], expected: str
) -> None:
    assert table_name(endpoint, set_name, params) == expected


def test_multi_set_membership() -> None:
    assert COMMON_MULTI_SET == {
        "PlayerCareerStats",
        "CommonTeamRoster",
        "GameRotation",
        "ShotChartDetail",
        "PlayByPlayV3",
        "ScheduleLeagueV2",
    }


def test_variant_params_cover_expected_endpoints() -> None:
    assert TABLE_VARIANT_PARAMS["LeagueDashPtStats"] == ("player_or_team", "pt_measure_type")
    assert TABLE_VARIANT_PARAMS["LeagueGameLog"] == ("player_or_team_abbreviation",)


def test_required_covers_every_fetched_endpoint() -> None:
    assert {endpoint for endpoint, _ in REQUIRED} == FETCHED
    assert {("CommonTeamRoster", "CommonTeamRoster"), ("CommonTeamRoster", "Coaches")} <= set(
        REQUIRED
    )
    assert {("GameRotation", "AwayTeam"), ("GameRotation", "HomeTeam")} <= set(REQUIRED)


def _fixture_sets() -> list[tuple[str, str, str]]:
    out = []
    for name in ALL_FIXTURES:
        env = load_fixture(name)
        for set_name, df in frames(env).items():
            if len(df):
                out.append((name, env["endpoint"], set_name))
    return out


@pytest.mark.parametrize(("name", "endpoint", "set_name"), _fixture_sets())
def test_validate_passes_on_every_nonempty_fixture_set(
    name: str, endpoint: str, set_name: str
) -> None:
    df = frames(load_fixture(name))[set_name]
    validate(endpoint, set_name, df)


def test_validate_passes_on_empty_frames_with_columns() -> None:
    df = frames(load_fixture("GameRotation__0029500001"))["HomeTeam"]
    validate("GameRotation", "HomeTeam", df)


@pytest.mark.parametrize(("endpoint", "set_name"), sorted(REQUIRED))
def test_validate_names_each_missing_column(endpoint: str, set_name: str) -> None:
    # Build a frame holding exactly the required columns, then drop each in turn.
    import pandas as pd

    required = sorted(REQUIRED[(endpoint, set_name)])
    full = pd.DataFrame({c: [1] for c in required})
    validate(endpoint, set_name, full)
    for col in required:
        with pytest.raises(SchemaError, match=col):
            validate(endpoint, set_name, full.drop(columns=[col]))


def test_validate_on_real_frame_names_dropped_column() -> None:
    df = frames(load_fixture("LeagueGameLog__T_2023-24"))["LeagueGameLog"].drop(columns=["game_id"])
    with pytest.raises(SchemaError, match="game_id"):
        validate("LeagueGameLog", "LeagueGameLog", df)


def test_validate_unknown_endpoint_or_set_is_noop() -> None:
    import pandas as pd

    validate("NoSuchEndpoint", "X", pd.DataFrame())
    validate("LeagueGameLog", "NoSuchSet", pd.DataFrame())


def test_schema_error_is_value_error() -> None:
    assert issubclass(SchemaError, ValueError)
