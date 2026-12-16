"""Parquet store and DuckDB views over the raw cache.

Layout: ``<processed>/raw/<table>/season=<season>/data.parquet``; DuckDB exposes one view
``raw_<table>`` per table directory, and the ``season`` column comes from the hive partition.

Run ``uv run python -m simnba.store --season 2023-24`` to build and print row counts.
"""

import argparse
import os
import re
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from simnba.nba_client import RawCache
from simnba.parse import frames
from simnba.schema import SchemaError, table_name, validate

_SEASON = re.compile(r"^\d{4}-\d{2}$|^none$")
_SAFE_NAME = re.compile(r"^[a-z0-9_]+$")
_PARAM_NAME = re.compile(r"^[A-Za-z0-9_]+$")
# Season is the request's own identity (a hive partition), not a parameter column.
_SKIPPED_PARAMS = frozenset({"season", "season_nullable"})

_REPO_ROOT = Path(__file__).resolve().parents[2]
# Duplicated from simnba.config on purpose (written in parallel); keep the values identical.
_RAW_DIR = _REPO_ROOT / "data" / "raw"
_PROCESSED_DIR = _REPO_ROOT / "data" / "processed"
_DUCKDB_PATH = _REPO_ROOT / "data" / "simnba.duckdb"


def _check_season(season: str) -> str:
    """Return ``season`` if it is ``YYYY-YY`` or ``none``; it flows into file paths."""
    if not _SEASON.fullmatch(season):
        raise ValueError(f"invalid season {season!r}: expected 'YYYY-YY' or 'none'")
    return season


def _check_table(table: str) -> str:
    """Return ``table`` if it is safe to use in a path and as a SQL identifier."""
    if not _SAFE_NAME.fullmatch(table):
        raise ValueError(f"invalid table name {table!r}: expected [a-z0-9_]+")
    return table


def _discover_seasons(cache: RawCache) -> list[str]:
    """List season folder names under ``root/<endpoint>/<season>``, validated and sorted."""
    if not cache.root.is_dir():
        return []
    names = {p.name for p in cache.root.glob("*/*") if p.is_dir()}
    return sorted(_check_season(n) for n in names)


def _stringify_mixed(df: pd.DataFrame) -> pd.DataFrame:
    """Cast object columns holding more than one Python type to str (nulls stay null).

    pyarrow cannot infer one type for e.g. ints mixed with strs. Clean columns are untouched.
    """
    for col in df.columns:
        if df[col].dtype != object:
            continue
        values = df[col]
        present = values.notna()
        if len({type(v) for v in values[present]}) > 1:
            df[col] = values.where(~present, values.astype(str))
    return df


def _tag(df: pd.DataFrame, params: dict[str, Any]) -> pd.DataFrame:
    """Add ``param_<name>`` string columns for the request's params."""
    df = df.copy()
    if "season" in df.columns:
        # Some sets (e.g. CommonTeamRoster) carry their own `season` ("2023"), which would
        # collide with the hive partition column; keep the source value under another name.
        if "source_season" in df.columns:
            raise ValueError("result frame has both 'season' and 'source_season' columns")
        df = df.rename(columns={"season": "source_season"})
    for name, value in params.items():
        if name in _SKIPPED_PARAMS:
            continue
        if not _PARAM_NAME.fullmatch(name):
            raise ValueError(f"invalid param name {name!r}")
        df[f"param_{name}"] = str(value)
    return df


def _write_partition(df: pd.DataFrame, path: Path) -> None:
    """Write ``df`` to ``path`` atomically (tmp file then ``os.replace``)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    try:
        # The season lives in the hive directory name, so it is deliberately not a file column:
        # having both would make DuckDB expose two `season` columns.
        df.to_parquet(tmp, index=False)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def build_raw_tables(
    cache: RawCache, processed_root: Path, *, seasons: Sequence[str] | None = None
) -> dict[str, int]:
    """Write one Parquet partition per (table, season) from the cache; return rows per table.

    Processes one season at a time to bound memory. Empty result sets are skipped. Schema
    violations are collected and, AFTER every valid table has been written, raised together as
    one ``SchemaError`` listing each (table, message). Rebuilding replaces partition files.
    Returns ``{table: rows written}`` summed over seasons; tables with no rows are absent.
    """
    season_list = [_check_season(s) for s in seasons] if seasons is not None else None
    if season_list is None:
        season_list = _discover_seasons(cache)
    totals: dict[str, int] = {}
    errors: list[tuple[str, str]] = []
    for season in season_list:
        buckets: dict[str, list[pd.DataFrame]] = {}
        for env in cache.iter_envelopes(season=season):
            endpoint = str(env["endpoint"])
            params = dict(env["params"])
            for set_name, df in frames(env).items():
                if df.empty:
                    continue
                table = _check_table(table_name(endpoint, set_name, params))
                try:
                    validate(endpoint, set_name, df)
                except SchemaError as exc:
                    errors.append((table, str(exc)))
                    continue
                buckets.setdefault(table, []).append(_tag(df, params))
        for table, parts in buckets.items():
            # concat takes the union of columns; absent values become null.
            combined = _stringify_mixed(pd.concat(parts, ignore_index=True))
            path = processed_root / "raw" / table / f"season={season}" / "data.parquet"
            _write_partition(combined, path)
            totals[table] = totals.get(table, 0) + len(combined)
    if errors:
        detail = "; ".join(f"{table}: {msg}" for table, msg in sorted(set(errors)))
        raise SchemaError(f"{len(set(errors))} table(s) failed validation: {detail}")
    return totals


def connect(db_path: Path, processed_root: Path) -> duckdb.DuckDBPyConnection:
    """Open (creating) the DuckDB file and sync ``raw_<table>`` views with the table directories.

    Views for tables whose directory is gone are dropped.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    raw = processed_root / "raw"
    tables = sorted(p.name for p in raw.iterdir() if p.is_dir()) if raw.is_dir() else []
    present = {_check_table(t) for t in tables}
    existing = con.execute(
        "SELECT view_name FROM duckdb_views() WHERE NOT internal AND view_name LIKE 'raw\\_%' "
        "ESCAPE '\\'"
    ).fetchall()
    for (view,) in existing:
        if view[len("raw_") :] not in present:
            con.execute(f'DROP VIEW IF EXISTS "{_check_table(view)}"')
    for table in sorted(present):
        glob = str(raw / table / "*" / "*.parquet").replace("'", "''")
        con.execute(
            f'CREATE OR REPLACE VIEW "raw_{table}" AS SELECT * FROM read_parquet('
            f"'{glob}', hive_partitioning=true, union_by_name=true)"
        )
    return con


def row_counts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return a ``table, season, rows`` frame over every ``raw_*`` view, sorted."""
    views = con.execute(
        "SELECT view_name FROM duckdb_views() WHERE NOT internal AND view_name LIKE 'raw\\_%' "
        "ESCAPE '\\'"
    ).fetchall()
    selects = []
    for (view,) in views:
        table = _check_table(view[len("raw_") :])
        selects.append(
            f"SELECT '{table}' AS \"table\", CAST(season AS VARCHAR) AS season, "
            f'count(*) AS "rows" FROM "raw_{table}" GROUP BY season'
        )
    if not selects:
        return pd.DataFrame({"table": [], "season": [], "rows": []}).astype(
            {"table": "str", "season": "str", "rows": "int64"}
        )
    df = con.execute(" UNION ALL ".join(selects)).df()
    df["rows"] = df["rows"].astype("int64")
    return df.sort_values(["table", "season"]).reset_index(drop=True)


def main(argv: list[str] | None = None) -> int:
    """CLI: build the raw tables, (re)create views, print row counts. Returns exit code."""
    parser = argparse.ArgumentParser(prog="python -m simnba.store", description=__doc__)
    parser.add_argument("--season", action="append", help="season to build (repeatable)")
    parser.add_argument("--raw-dir", type=Path, default=_RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=_PROCESSED_DIR)
    parser.add_argument("--db", type=Path, default=_DUCKDB_PATH)
    args = parser.parse_args(argv)
    try:
        build_raw_tables(RawCache(args.raw_dir), args.processed_dir, seasons=args.season)
    except SchemaError as exc:
        print(f"schema errors: {exc}", file=sys.stderr)
        return 1
    con = connect(args.db, args.processed_dir)
    try:
        print(row_counts(con).to_string(index=False))
    finally:
        con.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
