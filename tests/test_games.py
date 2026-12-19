"""Tests for simnba.games: unplayed team-games are excluded from every input."""

import os
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from simnba import bref_coaches
from simnba.coaches import bref_segments, load_bref_coaches
from simnba.config import DUCKDB_PATH
from simnba.games import PLAYED_PREDICATE, played_team_games

COLUMNS = ["season", "team_id", "team_abbreviation", "game_id", "game_date", "wl"]

Row = tuple[str, str, int, str, str, int, str | None]


def make_con(rows: list[Row]) -> duckdb.DuckDBPyConnection:
    """Rows are (season, game_id, team_id, abbr, date, min, wl)."""
    log = pd.DataFrame(
        rows,
        columns=["season", "game_id", "team_id", "team_abbreviation", "game_date", "min", "wl"],
    )
    con = duckdb.connect()
    con.register("gl_df", log)
    con.execute("create view raw_leaguegamelog__t as select * from gl_df")
    return con


ROWS: list[Row] = [
    ("2023-24", "G1", 1, "AAA", "2024-01-01", 240, "W"),
    ("2023-24", "G1", 2, "BBB", "2024-01-01", 240, "L"),
    ("2023-24", "G2", 1, "AAA", "2024-01-03", 0, None),  # cancelled: never played
    ("2023-24", "G2", 2, "BBB", "2024-01-03", 0, None),
]


def test_predicate_is_the_documented_sql() -> None:
    assert PLAYED_PREDICATE == '"min" > 0 AND wl IS NOT NULL'


def test_unplayed_rows_excluded_and_columns() -> None:
    out = played_team_games(make_con(ROWS), ["2023-24"])
    assert list(out.columns) == COLUMNS
    assert set(out.game_id) == {"G1"}
    assert sorted(out.team_id) == [1, 2]


def test_empty_seasons_raises() -> None:
    with pytest.raises(ValueError, match="empty"):
        played_team_games(make_con(ROWS), [])


def test_malformed_season_raises() -> None:
    with pytest.raises(ValueError, match="invalid season"):
        played_team_games(make_con(ROWS), ["2023-25"])


def test_season_absent_from_log_raises() -> None:
    with pytest.raises(ValueError, match="2022-23"):
        played_team_games(make_con(ROWS), ["2022-23"])


def test_seasons_are_bound_not_interpolated() -> None:
    with pytest.raises(ValueError, match="invalid season"):
        played_team_games(make_con(ROWS), ["2023-24' OR '1'='1"])


# ---- real data (optional) ---------------------------------------------------------------

REAL_BREF_ROOT = Path(os.environ.get("SIMNBA_BREF_CACHE", str(bref_coaches.DEFAULT_CACHE_ROOT)))


def _real_db() -> Path | None:
    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    return path if path.exists() else None


@pytest.mark.skipif(_real_db() is None, reason="simnba.duckdb not available")
def test_real_2012_13_cancelled_boston_game_excluded() -> None:
    db = _real_db()
    assert db is not None
    con = duckdb.connect(str(db), read_only=True)
    try:
        out = played_team_games(con, ["2012-13"])
    finally:
        con.close()
    counts = out.groupby("team_abbreviation").size()
    assert counts[["BOS", "IND"]].tolist() == [81, 81]
    assert (counts.drop(["BOS", "IND"]) == 82).all()
    assert "0021201214" not in set(out.game_id)


@pytest.mark.skipif(
    not (REAL_BREF_ROOT / "bref_coaches" / "2012-13").exists() or _real_db() is None,
    reason="needs cached BR 2012-13 page and the Phase 1 DuckDB",
)
def test_real_2012_13_bref_segments_succeed() -> None:
    db = _real_db()
    assert db is not None
    con = duckdb.connect(str(db), read_only=True)
    try:
        games = played_team_games(con, ["2012-13"])
    finally:
        con.close()
    bref = load_bref_coaches(["2012-13"], cache_root=REAL_BREF_ROOT)
    seg = bref_segments(bref, games.drop(columns="wl"))
    assert not seg.empty
