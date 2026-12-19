"""Possession exposure per player-team-season, and player age.

Team possessions per team-game are ``fga + c * fta - oreb + tov`` (``c`` fitted by
``team_features.fit_possession_coef`` on training seasons). A player's on-court possessions in a
game are the team's possessions times five times his share of the team's player minutes:
``poss_ig = poss_g * 5 * min_ig / sum_j min_jg``. The game log's ``min`` is an integer, so the
team's minutes sum to 238-242 rather than 240; normalising by the actual sum makes the shares add
up to exactly ``5 * poss_g``.

Nothing is imputed. A team-game whose team row has NULL stats has undefined possessions and is
dropped for every player of the team; a player-game with a NULL counting stat is dropped from
both exposure and counts so numerators and exposure always cover the same games.
"""

import re
from collections.abc import Sequence

import duckdb
import pandas as pd

from simnba.config import season_start_year
from simnba.games import PLAYED_PREDICATE

_PLAYER_LOG = "raw_leaguegamelog__p"
_TEAM_LOG = "raw_leaguegamelog__t"
_DASH_BASE = "raw_leaguedashplayerstats__base"
_ROSTER = "raw_commonteamroster__commonteamroster"

COUNT_STATS = ("fga", "fg3a", "fta", "ast", "oreb", "dreb", "tov", "stl", "blk", "pf", "pts")
_TEAM_STATS = ("fga", "fta", "oreb", "tov")
_TEAM_NOT_NULL = " AND ".join(f"{s} IS NOT NULL" for s in _TEAM_STATS)
_BIRTH_YEAR = re.compile(r"(\d{4})\s*$")

# Team-games with defined possessions, joined to the minutes of the team's players.
_TEAM_GAME_CTE = f"""
    tg AS (
        SELECT season, team_id, game_id, fga + ? * fta - oreb + tov AS poss
        FROM {_TEAM_LOG}
        WHERE season = any(?) AND {PLAYED_PREDICATE} AND {_TEAM_NOT_NULL}
    ),
    tm AS (
        SELECT season, team_id, game_id, sum("min") AS team_min
        FROM {_PLAYER_LOG} WHERE season = any(?) AND "min" > 0
        GROUP BY season, team_id, game_id
    ),
    team_game AS (
        SELECT tg.season, tg.game_id, tg.team_id, tg.poss, tm.team_min
        FROM tg JOIN tm USING (season, team_id, game_id)
    )
"""


def _validate(seasons: Sequence[str]) -> list[str]:
    """Return ``seasons`` as a list after checking it is non-empty and well formed."""
    if not seasons:
        raise ValueError("seasons must not be empty")
    for season in seasons:
        season_start_year(season)
    return list(seasons)


def _require_all(frame: pd.DataFrame, seasons: list[str], what: str) -> None:
    """Raise ValueError if any requested season has no rows in ``frame``."""
    absent = [s for s in seasons if s not in set(frame["season"])]
    if absent:
        raise ValueError(f"no {what} for seasons {absent}")


def team_game_poss(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], coef: float
) -> pd.DataFrame:
    """Return possessions per played team-game with defined stats.

    Columns: ``season, game_id, team_id, poss, team_min`` where ``team_min`` is the sum of the
    team's player minutes in the game (player rows with ``min > 0``). Unplayed games and games
    whose team row has NULL stats are absent. Seasons are bound as parameters.

    Raises ValueError for empty or malformed seasons, or a season with no such games.
    """
    wanted = _validate(seasons)
    out = con.execute(
        f"WITH {_TEAM_GAME_CTE} SELECT * FROM team_game ORDER BY season, game_id, team_id",
        [coef, wanted, wanted],
    ).df()
    _require_all(out, wanted, "played team-games")
    return out


def excluded_team_games(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Return per-team counts of played team-games that cannot contribute exposure.

    Columns: ``season, team_id, n_games_excluded, n_games_no_player_rows``. The first counts
    played games with NULL team stats (possessions undefined). The second counts played games
    with defined team stats but no player-log row with ``min > 0``, which the exposure join
    would otherwise drop silently. Only teams with at least one such game appear.
    """
    wanted = _validate(seasons)
    return con.execute(
        f"""
        SELECT season, team_id,
               count(*) FILTER (WHERE NOT ({_TEAM_NOT_NULL})) AS n_games_excluded,
               count(*) FILTER (WHERE ({_TEAM_NOT_NULL}) AND NOT EXISTS (
                   SELECT 1 FROM {_PLAYER_LOG} p WHERE p.season = t.season
                   AND p.team_id = t.team_id AND p.game_id = t.game_id AND p."min" > 0
               )) AS n_games_no_player_rows
        FROM {_TEAM_LOG} t
        WHERE season = any(?) AND {PLAYED_PREDICATE}
        GROUP BY season, team_id
        HAVING n_games_excluded > 0 OR n_games_no_player_rows > 0
        ORDER BY season, team_id
        """,
        [wanted],
    ).df()


def player_exposure(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], coef: float
) -> pd.DataFrame:
    """Return on-court possessions and stat counts per (season, player_id, team_id).

    Columns: ``season, player_id, team_id, poss, minutes, games`` and :data:`COUNT_STATS`, then
    ``n_games_null_stat`` and ``n_games_excluded``.

    Rules: only played team-games with defined team possessions count, and only player rows
    with ``min > 0``. A player-game with a NULL in any of :data:`COUNT_STATS` is excluded
    entirely (from ``poss``, ``minutes``, ``games`` and every count) and counted in
    ``n_games_null_stat``, so numerators and exposure cover the same games. ``n_games_excluded``
    and ``n_games_no_player_rows`` are the team's counts of played games dropped for NULL team
    stats and for having no player rows with ``min > 0`` (see :func:`excluded_team_games`); a
    traded player gets one row per team.

    ``team_min`` (the share denominator) includes player-games later dropped for NULL stats, so
    each kept player's on-court share is still correct, but in such a game the kept players'
    ``poss`` sum to less than ``5 * poss_g`` by exactly the dropped players' shares.

    Raises ValueError for empty or malformed seasons, or a season with no played games.
    """
    wanted = _validate(seasons)
    any_null = " OR ".join(f"p.{s} IS NULL" for s in COUNT_STATS)
    cols = ", ".join(f"p.{s}" for s in COUNT_STATS)
    sums = ", ".join(f"sum({s}) FILTER (WHERE NOT has_null) AS {s}" for s in COUNT_STATS)
    sql = f"""
        WITH {_TEAM_GAME_CTE},
        pg AS (
            SELECT p.season, p.player_id, p.team_id, p."min" AS minutes,
                   ({any_null}) AS has_null,
                   tg.poss * 5.0 * p."min" / tg.team_min AS poss, {cols}
            FROM {_PLAYER_LOG} p
            JOIN team_game tg ON tg.season = p.season AND tg.team_id = p.team_id
                              AND tg.game_id = p.game_id
            WHERE p.season = any(?) AND p."min" > 0
        )
        SELECT season, player_id, team_id,
               coalesce(sum(poss) FILTER (WHERE NOT has_null), 0) AS poss,
               coalesce(sum(minutes) FILTER (WHERE NOT has_null), 0) AS minutes,
               count(*) FILTER (WHERE NOT has_null) AS games,
               {sums},
               count(*) FILTER (WHERE has_null) AS n_games_null_stat
        FROM pg GROUP BY season, player_id, team_id
        ORDER BY season, team_id, player_id
    """
    out = con.execute(sql, [coef, wanted, wanted, wanted]).df()
    _require_all(out, wanted, "played team-games")
    excluded = excluded_team_games(con, wanted)
    out = out.merge(excluded, on=["season", "team_id"], how="left")
    for column in ("n_games_excluded", "n_games_no_player_rows"):
        out[column] = out[column].fillna(0).astype("int64")
    return out


def _birth_year(text: object) -> float:
    """Return the four-digit year ending a roster birth date such as ``JUL 23, 1968``, or NaN."""
    match = _BIRTH_YEAR.search(text) if isinstance(text, str) else None
    return float(match.group(1)) if match else float("nan")


def player_age(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Return ``season, player_id, age``: one row per player-season where age is known.

    Age is the LeagueDash base ``age`` where present (1996-97 onwards); otherwise the season
    start year minus the roster birth year (plan M2). A player with neither is absent. A roster
    listing a player with different birth years within a season raises ValueError.
    """
    wanted = _validate(seasons)
    dash = con.execute(
        f"""
        -- min(age): a traded player's per-team rows should agree; take one deterministically
        SELECT season, player_id, min(age) AS age FROM {_DASH_BASE}
        WHERE season = any(?) AND age IS NOT NULL GROUP BY season, player_id
        """,
        [wanted],
    ).df()
    roster = con.execute(
        f"SELECT season, player_id, birth_date FROM {_ROSTER} "
        "WHERE season = any(?) AND player_id IS NOT NULL",
        [wanted],
    ).df()
    roster["birth_year"] = roster["birth_date"].map(_birth_year)
    roster = roster.dropna(subset=["birth_year"])
    spread = roster.groupby(["season", "player_id"])["birth_year"].nunique()
    if (spread > 1).any():
        bad = spread[spread > 1].index.tolist()[:5]
        raise ValueError(f"roster birth years disagree for (season, player_id) {bad}")
    roster = roster.drop_duplicates(["season", "player_id"])
    roster["age"] = roster["season"].map(season_start_year) - roster["birth_year"]
    both = pd.concat([dash[["season", "player_id", "age"]], roster[["season", "player_id", "age"]]])
    out = both.drop_duplicates(["season", "player_id"], keep="first")  # dash rows come first
    _require_all(out, wanted, "age data")
    out = out.astype({"player_id": "int64", "age": "float64"})
    return out.sort_values(["season", "player_id"]).reset_index(drop=True)
