"""Parquet store and DuckDB views over the raw cache.

Layout: ``<processed>/raw/<table>/season=<season>/data.parquet``; DuckDB exposes one view
``raw_<table>`` per table directory, and the ``season`` column comes from the hive partition.

Run ``uv run python -m simnba.store --season 2023-24`` to build and print row counts.
"""

import argparse
import os
import re
import sys
from collections.abc import Iterator, Sequence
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
    """Normalise object columns pyarrow cannot type: mixed -> str, int/float mix -> float.

    Only genuinely mixed columns (``mixed``/``mixed-integer``, e.g. ints with strs) become str,
    with nulls kept null. Int/float mixes become float so a numeric column stays numeric across
    seasons; clean numeric, boolean and string columns are untouched.
    """
    for col in df.columns:
        if df[col].dtype != object:
            continue
        values = df[col]
        kind = pd.api.types.infer_dtype(values, skipna=True)
        if kind in ("mixed", "mixed-integer"):
            df[col] = values.where(values.isna(), values.astype(str))
        elif kind == "mixed-integer-float":
            df[col] = values.astype("float64")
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
        # An empty directory would look like a table to connect(); remove what we created.
        for directory in (path.parent, path.parent.parent):
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
        raise


_MAX_LISTED_ENVELOPES = 20


def _season_envelopes(cache: RawCache, season: str) -> Iterator[dict[str, Any]]:
    """Yield the envelopes of one season; ``none`` means the season-less (None) envelopes."""
    if season == "none":
        # iter_envelopes(season="none") would filter on the string, but these store None.
        return (e for e in cache.iter_envelopes() if e.get("season") is None)
    return cache.iter_envelopes(season=season)


def build_raw_tables(
    cache: RawCache, processed_root: Path, *, seasons: Sequence[str] | None = None
) -> dict[str, int]:
    """Write one Parquet partition per (table, season) from the cache; return rows per table.

    Processes one season at a time to bound memory. Empty result sets are skipped. Rebuilding
    replaces partition files, but partitions for table-seasons with no data in the current
    cache are left in place (nothing is ever deleted).

    A (table, season) with ANY frame failing schema validation is not written at all, so its
    previous partition stays untouched. Failures are collected, and AFTER every valid
    table-season has been written one ``SchemaError`` is raised naming each failing table,
    season, endpoint, request params and the validation message (at most 20 envelopes listed
    per table-season, plus a count). Returns ``{table: rows written}`` summed over seasons;
    tables with no rows are absent.
    """
    season_list = [_check_season(s) for s in seasons] if seasons is not None else None
    if season_list is None:
        season_list = _discover_seasons(cache)
    totals: dict[str, int] = {}
    errors: list[str] = []
    for season in season_list:
        buckets: dict[str, list[pd.DataFrame]] = {}
        failed: dict[str, list[tuple[str, dict[str, Any], str]]] = {}
        for env in _season_envelopes(cache, season):
            endpoint = str(env["endpoint"])
            params = dict(env["params"])
            for set_name, df in frames(env).items():
                if df.empty:
                    continue
                table = _check_table(table_name(endpoint, set_name, params))
                try:
                    validate(endpoint, set_name, df)
                except SchemaError as exc:
                    failed.setdefault(table, []).append((endpoint, params, str(exc)))
                    continue
                buckets.setdefault(table, []).append(_tag(df, params))
        for table, parts in buckets.items():
            if table in failed:
                continue  # all-or-nothing per table-season; keep the previous partition
            # concat takes the union of columns; absent values become null.
            combined = _stringify_mixed(pd.concat(parts, ignore_index=True))
            path = processed_root / "raw" / table / f"season={season}" / "data.parquet"
            _write_partition(combined, path)
            totals[table] = totals.get(table, 0) + len(combined)
        for table, items in sorted(failed.items()):
            listed = "; ".join(
                f"{endpoint} params={params}: {msg}"
                for endpoint, params, msg in items[:_MAX_LISTED_ENVELOPES]
            )
            more = len(items) - _MAX_LISTED_ENVELOPES
            tail = f"; ... and {more} more" if more > 0 else ""
            errors.append(
                f"table {table} season {season}: {len(items)} envelope(s) failed, partition "
                f"not written: {listed}{tail}"
            )
    if errors:
        raise SchemaError(f"{len(errors)} table-season(s) failed validation: " + " | ".join(errors))
    return totals


def _raw_views(con: duckdb.DuckDBPyConnection) -> list[str]:
    """Return the names of the ``raw_*`` views in the database."""
    rows = con.execute(
        "SELECT view_name FROM duckdb_views() WHERE NOT internal AND view_name LIKE 'raw\\_%' "
        "ESCAPE '\\'"
    ).fetchall()
    return [_check_table(r[0]) for r in rows]


def connect(db_path: Path, processed_root: Path) -> duckdb.DuckDBPyConnection:
    """Open (creating) the DuckDB file and sync ``raw_<table>`` views with the table directories.

    Table directories holding no ``*.parquet`` are ignored; views whose table directory is gone
    or empty are dropped.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db_path))
    raw = processed_root / "raw"
    dirs = sorted(p for p in raw.iterdir() if p.is_dir()) if raw.is_dir() else []
    present = {_check_table(d.name) for d in dirs if any(d.glob("*/*.parquet"))}
    for view in _raw_views(con):
        if view[len("raw_") :] not in present:
            con.execute(f'DROP VIEW IF EXISTS "{view}"')
    for table in sorted(present):
        glob = str(raw / table / "*" / "*.parquet").replace("'", "''")
        con.execute(
            f'CREATE OR REPLACE VIEW "raw_{table}" AS SELECT * FROM read_parquet('
            f"'{glob}', hive_partitioning=true, union_by_name=true)"
        )
    return con


def row_counts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Return a ``table, season, rows`` frame over every ``raw_*`` view, sorted."""
    selects = []
    for view in _raw_views(con):
        table = view[len("raw_") :]
        selects.append(
            f"SELECT '{table}' AS \"table\", CAST(season AS VARCHAR) AS season, "
            f'count(*) AS "rows" FROM "{view}" GROUP BY season'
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
    for season in args.season or []:
        try:
            _check_season(season)
        except ValueError as exc:
            parser.error(str(exc))  # exits with status 2
    error: SchemaError | None = None
    try:
        build_raw_tables(RawCache(args.raw_dir), args.processed_dir, seasons=args.season)
    except SchemaError as exc:
        error = exc  # good tables were still written; show them before failing
    con = connect(args.db, args.processed_dir)
    try:
        print(row_counts(con).to_string(index=False))
    finally:
        con.close()
    if error is not None:
        print(f"schema errors: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
