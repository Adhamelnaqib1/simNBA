"""Turn raw stats.nba.com responses (cache envelopes) into snake_case DataFrames.

Responses are treated as hostile: any unexpected shape raises ``ValueError`` with a message that
names what was wrong, rather than yielding a silently wrong frame.
"""

import re
from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

# Column names of a PlayByPlayV3 action, taken from real responses. Used only when a game has no
# actions (pre-tracking seasons), so the empty frame still has the schema downstream code expects.
_PBP_COLUMNS = (
    "actionNumber",
    "clock",
    "period",
    "teamId",
    "teamTricode",
    "personId",
    "playerName",
    "playerNameI",
    "xLegacy",
    "yLegacy",
    "shotDistance",
    "shotResult",
    "isFieldGoal",
    "scoreHome",
    "scoreAway",
    "pointsTotal",
    "location",
    "description",
    "actionType",
    "subType",
    "videoAvailable",
    "shotValue",
    "actionId",
)

# Flattened ScheduleLeagueV2 columns (scalars only), taken from a real response. Used only when the
# schedule lists no games, so the empty frame keeps its schema.
_SCHEDULE_COLUMNS = (
    "game_id",
    "game_code",
    "game_status",
    "game_status_text",
    "game_sequence",
    "game_date_est",
    "game_time_est",
    "game_date_time_est",
    "game_date_utc",
    "game_time_utc",
    "game_date_time_utc",
    "away_team_time",
    "home_team_time",
    "day",
    "month_num",
    "week_number",
    "week_name",
    "if_necessary",
    "series_game_number",
    "game_label",
    "game_sub_label",
    "series_text",
    "arena_name",
    "arena_state",
    "arena_city",
    "postponed_status",
    "branch_link",
    "game_subtype",
    "is_neutral",
    "home_team__team_id",
    "home_team__team_name",
    "home_team__team_city",
    "home_team__team_tricode",
    "home_team__team_slug",
    "home_team__wins",
    "home_team__losses",
    "home_team__score",
    "home_team__seed",
    "away_team__team_id",
    "away_team__team_name",
    "away_team__team_city",
    "away_team__team_tricode",
    "away_team__team_slug",
    "away_team__wins",
    "away_team__losses",
    "away_team__score",
    "away_team__seed",
)

_CAMEL_LOWER_UPPER = re.compile(r"([a-z])([A-Z])")
_ACRONYM_WORD = re.compile(r"([A-Z]+)([A-Z][a-z])")
_NON_ALNUM = re.compile(r"[^A-Za-z0-9]+")


def snake(name: str) -> str:
    """Convert a header such as ``TeamID``, ``gameId`` or ``Less Than 6Ft`` to snake_case.

    Digits never start a new word (``FG3M`` -> ``fg3m``, ``6Ft`` -> ``6ft``).
    """
    spaced = _CAMEL_LOWER_UPPER.sub(r"\1_\2", name)
    spaced = _ACRONYM_WORD.sub(r"\1_\2", spaced)
    return _NON_ALNUM.sub("_", spaced).strip("_").lower()


def _name(raw: Any, where: str) -> str:
    """Snake-case a header; ValueError unless it is a string yielding a non-empty name."""
    if not isinstance(raw, str):
        raise ValueError(f"{where}: header {raw!r} is not a string")
    out = snake(raw)
    if not out:
        raise ValueError(f"{where}: header {raw!r} has no usable characters")
    return out


def _check_unique(columns: Sequence[str], where: str) -> None:
    """Raise ValueError naming every column that appears more than once."""
    seen: set[str] = set()
    dupes: list[str] = []
    for c in columns:
        if c in seen and c not in dupes:
            dupes.append(c)
        seen.add(c)
    if dupes:
        raise ValueError(f"duplicate column names {dupes} in {where}")


def _frame(columns: Sequence[str], rows: Any, where: str) -> pd.DataFrame:
    """Build a frame from already-snake-cased ``columns``; empty ``rows`` keep the columns."""
    _check_unique(columns, where)
    if not isinstance(rows, list):
        raise ValueError(f"{where}: rows must be a list, got {type(rows).__name__}")
    for row in rows:
        if not isinstance(row, list | tuple):
            raise ValueError(f"{where}: row must be a list, got {type(row).__name__}")
        if len(row) != len(columns):
            raise ValueError(f"{where}: row has {len(row)} values for {len(columns)} columns")
    return pd.DataFrame(rows, columns=list(columns))


def _grouped_columns(headers: Sequence[Any], where: str) -> list[str]:
    """Flatten the two-level shot-location headers into ``<group>__<stat>`` column names."""
    if len(headers) != 2 or not all(isinstance(h, Mapping) for h in headers):
        raise ValueError(f"{where}: shot location headers must be two dicts, got {headers!r}")
    group_hdr, col_hdr = headers
    try:
        skip = int(group_hdr["columnsToSkip"])
        span = int(group_hdr["columnSpan"])
        group_names = list(group_hdr["columnNames"])
        flat = list(col_hdr["columnNames"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{where}: malformed shot location headers: {exc!r}") from exc
    grouped = len(flat) - skip
    if skip < 0 or span < 1 or grouped < 0 or grouped % span:
        raise ValueError(
            f"{where}: {len(flat)} shot location columns do not fit skip={skip}, span={span}"
        )
    n_groups = grouped // span
    # Surplus group names are legitimate (the API lists a fixed superset); too few are not.
    if n_groups > len(group_names):
        raise ValueError(
            f"{where}: shot location data has {n_groups} column groups "
            f"but only {len(group_names)} group names"
        )
    out = [_name(c, where) for c in flat[:skip]]
    stat_sets: list[tuple[str, ...]] = []
    for g in range(n_groups):
        prefix = _name(group_names[g], f"{where} shot location group")
        stats = tuple(_name(c, where) for c in flat[skip + g * span : skip + (g + 1) * span])
        stat_sets.append(stats)
        out.extend(f"{prefix}__{s}" for s in stats)
    # A wrong columnsToSkip would shift groups and mislabel every stat. Two cheap checks catch it:
    # every group has identical stat names, and none of those names sits among the skipped
    # columns (a skip off by a multiple of the span still yields identical groups).
    if len(set(stat_sets)) > 1:
        raise ValueError(
            f"{where}: shot location groups carry different stat names {sorted(set(stat_sets))}"
        )
    if stat_sets and set(stat_sets[0]) & set(out[:skip]):
        raise ValueError(
            f"{where}: shot location skipped columns {out[:skip]} include group stat names "
            f"{list(stat_sets[0])}; columnsToSkip={skip} looks wrong"
        )
    return out


def _result_set_frames(response: Mapping[str, Any], endpoint: str) -> dict[str, pd.DataFrame]:
    """Parse the classic ``resultSets`` (list or dict) / ``resultSet`` (dict) layout."""
    raw = response.get("resultSets", response.get("resultSet"))
    if raw is None:
        raise ValueError(f"{endpoint}: response has neither 'resultSets' nor 'resultSet'")
    if isinstance(raw, Mapping):
        sets: list[Any] = [raw]
    elif isinstance(raw, list):
        sets = raw
    else:
        raise ValueError(
            f"{endpoint}: result sets must be a list or dict, got {type(raw).__name__}"
        )
    out: dict[str, pd.DataFrame] = {}
    for s in sets:
        if not isinstance(s, Mapping) or not {"name", "headers", "rowSet"} <= s.keys():
            raise ValueError(f"{endpoint}: malformed result set {str(s)[:120]!r}")
        name = str(s["name"])
        where = f"{endpoint}/{name}"
        headers = s["headers"]
        if not isinstance(headers, list):
            raise ValueError(f"{where}: headers must be a list, got {type(headers).__name__}")
        if headers and isinstance(headers[0], Mapping):
            columns = _grouped_columns(headers, where)
        else:
            columns = [_name(h, where) for h in headers]
        if name in out:
            raise ValueError(f"{endpoint}: duplicate result set name {name!r}")
        out[name] = _frame(columns, s["rowSet"], where)
    return out


def _playbyplay_frames(response: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """PlayByPlayV3: one row per action, tagged with the game id."""
    game = response.get("game")
    if not isinstance(game, Mapping) or "gameId" not in game or "actions" not in game:
        raise ValueError("PlayByPlayV3: response lacks game.gameId / game.actions")
    actions = game["actions"]
    if not isinstance(actions, list) or not all(isinstance(a, Mapping) for a in actions):
        raise ValueError("PlayByPlayV3: game.actions must be a list of dicts")
    keys = list(actions[0]) if actions else list(_PBP_COLUMNS)
    columns = [_name(k, "PlayByPlayV3") for k in keys]
    rows = []
    for a in actions:
        # Compare as sets: key order is not part of the contract.
        if set(a) != set(keys):
            raise ValueError(
                f"PlayByPlayV3: actions have inconsistent keys {sorted(set(a) ^ set(keys))}"
            )
        rows.append([a[k] for k in keys])
    df = _frame(columns, rows, "PlayByPlayV3")
    if "game_id" in df.columns:
        raise ValueError("PlayByPlayV3: action already carries a game_id column")
    # 11 games of 2000-01 pad these labels to 40 characters, so "Turnover" never equals
    # "Turnover   ...". Only the two label columns are trimmed; everything else stays raw.
    for col in ("action_type", "sub_type"):
        if col in df.columns:
            df[col] = df[col].map(lambda v: v.strip() if isinstance(v, str) else v)
    df["game_id"] = str(game["gameId"])
    return {"PlayByPlay": df}


def _flatten_game(game: Mapping[str, Any]) -> dict[str, Any]:
    """Scalars kept, dicts flattened one level to ``parent__child``, lists dropped."""
    rec: dict[str, Any] = {}
    source: dict[str, str] = {}

    def put(column: str, raw: str, value: Any) -> None:
        if column in rec:
            raise ValueError(
                f"ScheduleLeagueV2: keys {source[column]!r} and {raw!r} both map to column "
                f"{column!r}"
            )
        rec[column] = value
        source[column] = raw

    for key, val in game.items():
        parent = _name(key, "ScheduleLeagueV2")
        if isinstance(val, Mapping):
            for child, cval in val.items():
                # Only scalar children: nested lists/dicts (e.g. broadcasters) are dropped.
                if not isinstance(cval, list | Mapping):
                    column = f"{parent}__{_name(child, 'ScheduleLeagueV2')}"
                    put(column, f"{key}.{child}", cval)
        elif not isinstance(val, list):
            put(parent, key, val)
    return rec


def _schedule_frames(response: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """ScheduleLeagueV2: scalars kept, dicts flattened one level, lists dropped."""
    schedule = response.get("leagueSchedule")
    dates = schedule.get("gameDates") if isinstance(schedule, Mapping) else None
    if not isinstance(dates, list):
        raise ValueError("ScheduleLeagueV2: response lacks a leagueSchedule.gameDates list")
    records: list[dict[str, Any]] = []
    for d in dates:
        games = d.get("games") if isinstance(d, Mapping) else None
        if not isinstance(games, list) or not all(isinstance(g, Mapping) for g in games):
            raise ValueError("ScheduleLeagueV2: each gameDates entry needs a 'games' list of dicts")
        records.extend(_flatten_game(g) for g in games)
    columns = list(records[0]) if records else list(_SCHEDULE_COLUMNS)
    rows = []
    for rec in records:
        # Compare as sets: key order is not part of the contract.
        if set(rec) != set(columns):
            diff = sorted(set(rec) ^ set(columns))
            raise ValueError(f"ScheduleLeagueV2: games have inconsistent fields {diff}")
        rows.append([rec[c] for c in columns])
    return {"SeasonGames": _frame(columns, rows, "ScheduleLeagueV2")}


def frames(envelope: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """Parse a cache envelope into ``{result set name: DataFrame}`` with snake_case columns.

    Shot-location sets get ``<group>__<stat>`` columns; PlayByPlayV3 yields ``PlayByPlay`` and
    ScheduleLeagueV2 yields ``SeasonGames``. Empty result sets keep their columns.
    """
    try:
        endpoint = str(envelope["endpoint"])
        response = envelope["response"]
    except KeyError as exc:
        raise ValueError(f"envelope lacks {exc.args[0]!r}") from exc
    if not isinstance(response, Mapping):
        raise ValueError(f"{endpoint}: response is not a dict")
    if endpoint == "PlayByPlayV3":
        return _playbyplay_frames(response)
    if endpoint == "ScheduleLeagueV2":
        return _schedule_frames(response)
    return _result_set_frames(response, endpoint)
