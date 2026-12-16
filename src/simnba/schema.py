"""Table naming and required-column contracts for parsed stats.nba.com result sets.

``REQUIRED`` lists only the id/key columns downstream code joins on, so an upstream rename or
drop fails loudly at ingest time instead of producing silently wrong data later.
"""

import re
from collections.abc import Mapping

import pandas as pd


class SchemaError(ValueError):
    """A parsed result set is missing columns that downstream code depends on."""


# Endpoints with more than one result set, whose table names therefore include the set name.
COMMON_MULTI_SET: frozenset[str] = frozenset(
    {
        "PlayerCareerStats",
        "CommonTeamRoster",
        "GameRotation",
        "ShotChartDetail",
        "PlayByPlayV3",
        "ScheduleLeagueV2",
    }
)

# Request params whose value changes the returned columns, in table-name order.
TABLE_VARIANT_PARAMS: dict[str, tuple[str, ...]] = {
    "LeagueDashPlayerStats": ("measure_type_detailed_defense",),
    "LeagueDashTeamStats": ("measure_type_detailed_defense",),
    "LeagueDashLineups": ("measure_type_detailed_defense",),
    "LeagueDashPtStats": ("player_or_team", "pt_measure_type"),
    "LeagueDashPtDefend": ("defense_category",),
    "LeagueDashPtTeamDefend": ("defense_category",),
    "LeagueDashPlayerShotLocations": ("measure_type_simple",),
    "LeagueDashTeamShotLocations": ("measure_type_simple",),
    "LeagueGameLog": ("player_or_team_abbreviation",),
    "SynergyPlayTypes": ("player_or_team_abbreviation",),
}

# nba_api's own defaults, applied when a variant param is not passed explicitly.
_VARIANT_DEFAULTS: dict[str, str] = {
    "measure_type_detailed_defense": "Base",
    "player_or_team": "Team",
    "pt_measure_type": "SpeedDistance",
    "defense_category": "Overall",
    "measure_type_simple": "Base",
    "player_or_team_abbreviation": "T",
}

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_ENDPOINT = re.compile(r"[A-Za-z0-9]+")


def _slug(value: str) -> str:
    """Lowercase and collapse punctuation/spaces to ``_``, without splitting camelCase.

    Table names need ``HomeTeam`` -> ``hometeam`` and ``CatchShoot`` -> ``catchshoot``, which
    ``parse.snake`` (``home_team``) would not give.
    """
    out = _NON_ALNUM.sub("_", value.lower()).strip("_")
    if not out:
        raise ValueError(f"cannot build a table name part from {value!r}")
    return out


def table_name(endpoint: str, set_name: str, params: Mapping[str, str | int]) -> str:
    """Return the table for a result set, e.g. ``leaguedashptstats__player__catchshoot``.

    The result feeds Parquet paths and SQL view names, so it is guaranteed to match
    ``[a-z0-9_]+``; an endpoint that is not purely alphanumeric is rejected.
    """
    if not _ENDPOINT.fullmatch(endpoint):
        raise ValueError(f"invalid endpoint name {endpoint!r}: expected letters and digits only")
    parts = [endpoint.lower()]
    if endpoint in COMMON_MULTI_SET:
        parts.append(_slug(set_name))
    for param in TABLE_VARIANT_PARAMS.get(endpoint, ()):
        value = params.get(param, _VARIANT_DEFAULTS[param])
        parts.append(_slug(str(value)))
    return "__".join(parts)


_GAME_LOG = ("season_id", "team_id", "game_id", "game_date", "min")
_ROTATION = ("game_id", "team_id", "person_id", "in_time_real", "out_time_real")

# (endpoint class name, original result set name) -> required snake_case columns. Variants that
# differ by player/team (game log, Synergy, PtStats) only require what every variant carries,
# because validate() cannot see request params (known limitation, accepted for P1).
REQUIRED: dict[tuple[str, str], frozenset[str]] = {
    ("LeagueGameLog", "LeagueGameLog"): frozenset(_GAME_LOG),
    ("LeagueDashPlayerStats", "LeagueDashPlayerStats"): frozenset({"player_id", "team_id", "min"}),
    ("LeagueDashTeamStats", "LeagueDashTeamStats"): frozenset({"team_id", "min"}),
    ("LeagueDashPlayerShotLocations", "ShotLocations"): frozenset({"player_id", "team_id"}),
    ("LeagueDashTeamShotLocations", "ShotLocations"): frozenset({"team_id"}),
    ("ScheduleLeagueV2", "SeasonGames"): frozenset(
        {"game_id", "home_team__team_id", "away_team__team_id"}
    ),
    ("LeagueDashPtStats", "LeagueDashPtStats"): frozenset({"team_id"}),
    ("LeagueDashPtDefend", "LeagueDashPTDefend"): frozenset({"close_def_person_id"}),
    ("LeagueDashPtTeamDefend", "LeagueDashPtTeamDefend"): frozenset({"team_id"}),
    ("SynergyPlayTypes", "SynergyPlayType"): frozenset(
        {"season_id", "team_id", "play_type", "type_grouping", "poss"}
    ),
    ("LeagueHustleStatsPlayer", "HustleStatsPlayer"): frozenset({"player_id", "team_id"}),
    ("LeagueHustleStatsTeam", "HustleStatsTeam"): frozenset({"team_id"}),
    ("CommonTeamRoster", "CommonTeamRoster"): frozenset({"team_id", "player_id"}),
    ("CommonTeamRoster", "Coaches"): frozenset({"team_id", "coach_name", "coach_type"}),
    ("LeagueDashLineups", "Lineups"): frozenset({"group_id", "team_id", "min"}),
    ("GameRotation", "AwayTeam"): frozenset(_ROTATION),
    ("GameRotation", "HomeTeam"): frozenset(_ROTATION),
    ("PlayByPlayV3", "PlayByPlay"): frozenset(
        {"game_id", "action_id", "action_number", "period", "clock", "person_id"}
    ),
}


def validate(endpoint: str, set_name: str, df: pd.DataFrame) -> None:
    """Raise SchemaError naming required columns absent from ``df``.

    Endpoints with no REQUIRED entries are a no-op (we do not depend on them). For a contracted
    endpoint, a result set we have no entry for means the API changed shape, so it raises too.
    """
    required = REQUIRED.get((endpoint, set_name))
    if required is None:
        if any(e == endpoint for e, _ in REQUIRED):
            raise SchemaError(f"unknown result set {set_name} for {endpoint}")
        return
    missing = sorted(required - set(df.columns))
    if missing:
        raise SchemaError(f"{endpoint}/{set_name} is missing required columns {missing}")
