"""Which team-games count as played, and the season check and query helpers shared by the features.

The team game log lists games that were scheduled but never played. Game 0021201214
(BOS v IND, 2013-04-16) was cancelled after the Boston Marathon bombing: both team rows
have ``min = 0`` and ``wl`` NULL, the player log has no rows for it, and Basketball-Reference
credits each team with 81 games. Every input built from team games must skip such rows.

The module also holds the helpers the feature modules share: :func:`check_seasons` (the
season-list check), :func:`ratio` (a division that is NaN on a zero denominator) and :func:`query`
(a parameterised query over a season list). Each is defined here once.
"""

from collections.abc import Sequence

import duckdb
import pandas as pd

from simnba.config import season_start_year

_GAMELOG = "raw_leaguegamelog__t"

PLAYED_PREDICATE = '"min" > 0 AND wl IS NOT NULL'
"""SQL over ``raw_leaguegamelog__t`` that is true for a team-game that was actually played.

A played game has minutes and a result. Scheduled-but-cancelled games appear with zero minutes
and no W/L; they are the only such rows in 1979-80 to 2025-26, so they must not count towards
``n_games``, coach segments or play-by-play coverage.
"""


def check_seasons(seasons: Sequence[str]) -> list[str]:
    """Return ``seasons`` as a list after checking it is non-empty and each entry's format."""
    if not seasons:
        raise ValueError("seasons must not be empty")
    for season in seasons:
        season_start_year(season)
    return list(seasons)


def ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """Return num / den as float, with NaN wherever the denominator is zero or missing."""
    return num.astype("float64") / den.astype("float64").where(den != 0)


def query(con: duckdb.DuckDBPyConnection, sql: str, seasons: Sequence[str]) -> pd.DataFrame:
    """Run ``sql`` (which contains one ``{marks}`` slot) with seasons as bound parameters."""
    marks = ", ".join("?" for _ in seasons)
    return con.execute(sql.format(marks=marks), list(seasons)).df()


def played_team_games(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Return one row per played team-game in ``seasons``.

    Columns: ``season, team_id, team_abbreviation, game_id, game_date, wl``. Unplayed games
    (see :data:`PLAYED_PREDICATE`) are excluded. Seasons are bound as parameters.

    Raises ValueError for empty or malformed seasons, or a season with no played games.
    """
    wanted = check_seasons(seasons)
    out = con.execute(
        "SELECT season, team_id, team_abbreviation, game_id, game_date, wl "
        f"FROM {_GAMELOG} WHERE season = any(?) AND {PLAYED_PREDICATE} "
        "ORDER BY season, game_date, game_id, team_id",
        [wanted],
    ).df()
    absent = [s for s in wanted if s not in set(out["season"])]
    if absent:
        raise ValueError(f"no played games in {_GAMELOG} for seasons {absent}")
    return out
