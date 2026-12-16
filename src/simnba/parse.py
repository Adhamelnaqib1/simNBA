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


def _frame(columns: Sequence[str], rows: Sequence[Sequence[Any]], where: str) -> pd.DataFrame:
    """Build a frame from already-snake-cased ``columns``; empty ``rows`` keep the columns."""
    _check_unique(columns, where)
    for row in rows:
        if len(row) != len(columns):
            raise ValueError(f"{where}: row has {len(row)} values for {len(columns)} columns")
    return pd.DataFrame(list(rows), columns=list(columns))


def _grouped_columns(headers: Sequence[Any], where: str) -> list[str]:
    """Flatten the two-level shot-location headers into ``<group>__<stat>`` column names."""
    if len(headers) != 2 or not all(isinstance(h, Mapping) for h in headers):
        raise ValueError(f"{where}: shot location headers must be two dicts, got {headers!r}")
    group_hdr, col_hdr = headers
    try:
        skip = int(group_hdr["columnsToSkip"])
        span = int(group_hdr["columnSpan"])
        group_names: list[str] = list(group_hdr["columnNames"])
        flat: list[str] = list(col_hdr["columnNames"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{where}: malformed shot location headers: {exc!r}") from exc
    grouped = len(flat) - skip
    if span < 1 or grouped < 0 or grouped % span:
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
    out = [snake(c) for c in flat[:skip]]
    for g in range(n_groups):
        prefix = snake(group_names[g])
        out.extend(f"{prefix}__{snake(c)}" for c in flat[skip + g * span : skip + (g + 1) * span])
    return out


def _result_set_frames(response: Mapping[str, Any], endpoint: str) -> dict[str, pd.DataFrame]:
    """Parse the classic ``resultSets`` (list or dict) / ``resultSet`` (dict) layout."""
    raw = response.get("resultSets", response.get("resultSet"))
    if raw is None:
        raise ValueError(f"{endpoint}: response has neither 'resultSets' nor 'resultSet'")
    sets: list[Any] = [raw] if isinstance(raw, Mapping) else list(raw)
    out: dict[str, pd.DataFrame] = {}
    for s in sets:
        if not isinstance(s, Mapping) or not {"name", "headers", "rowSet"} <= s.keys():
            raise ValueError(f"{endpoint}: malformed result set {str(s)[:120]!r}")
        name = str(s["name"])
        where = f"{endpoint}/{name}"
        headers = s["headers"]
        if headers and isinstance(headers[0], Mapping):
            columns = _grouped_columns(headers, where)
        else:
            columns = [snake(str(h)) for h in headers]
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
    keys = list(actions[0]) if actions else list(_PBP_COLUMNS)
    columns = [snake(k) for k in keys]
    rows = []
    for a in actions:
        if list(a) != keys:
            raise ValueError("PlayByPlayV3: actions have inconsistent keys")
        rows.append([a[k] for k in keys])
    df = _frame(columns, rows, "PlayByPlayV3")
    if "game_id" in df.columns:
        raise ValueError("PlayByPlayV3: action already carries a game_id column")
    df["game_id"] = str(game["gameId"])
    return {"PlayByPlay": df}


def _schedule_frames(response: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """ScheduleLeagueV2: scalars kept, dicts flattened one level, lists dropped."""
    try:
        dates = response["leagueSchedule"]["gameDates"]
    except (KeyError, TypeError) as exc:
        raise ValueError("ScheduleLeagueV2: response lacks leagueSchedule.gameDates") from exc
    records: list[dict[str, Any]] = []
    for d in dates:
        for game in d["games"]:
            rec: dict[str, Any] = {}
            for key, val in game.items():
                if isinstance(val, Mapping):
                    for child, cval in val.items():
                        # Only scalar children: nested lists/dicts (e.g. broadcasters) are dropped.
                        if not isinstance(cval, list | Mapping):
                            rec[f"{snake(key)}__{snake(child)}"] = cval
                elif not isinstance(val, list):
                    rec[snake(key)] = val
            records.append(rec)
    if not records:
        raise ValueError("ScheduleLeagueV2: schedule contains no games")
    columns = list(records[0])
    for rec in records:
        if list(rec) != columns:
            raise ValueError("ScheduleLeagueV2: games have inconsistent fields")
    return {"SeasonGames": _frame(columns, [list(r.values()) for r in records], "ScheduleLeagueV2")}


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
