"""Tests for the Parquet store and DuckDB views (offline; fixtures seeded into tmp_path)."""

import shutil
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import pytest
from conftest import load_fixture

import simnba.store as store
from simnba.nba_client import RawCache, RequestKey
from simnba.schema import SchemaError
from simnba.store import build_raw_tables, connect, main, row_counts

FIXTURES = [
    "LeagueGameLog__T_2023-24",
    "LeagueDashPlayerStats__Base_1996-97",
    "LeagueDashPlayerStats__Advanced_1996-97",
    "LeagueDashPlayerShotLocations__1996-97",
    "SynergyPlayTypes__OffRebound_P_2023-24_offensive",
    "SynergyPlayTypes__Cut_T_2023-24_defensive",
    "CommonTeamRoster__2023-24_1610612749",
    "GameRotation__0022300062",
    "PlayByPlayV3__0022300062",
    "PlayByPlayV3__0022300100",
    "LeagueDashLineups__2023-24_1610612741",
    "ScheduleLeagueV2__2024-25",
    "LeagueDashPlayerStats__Base_1995-96",  # empty: skipped
]


def seed(cache: RawCache, names: list[str]) -> None:
    for name in names:
        env = load_fixture(name)
        cache.save(RequestKey.make(env["endpoint"], env["params"], env["season"]), env)


@pytest.fixture
def cache(tmp_path: Path) -> RawCache:
    c = RawCache(tmp_path / "raw")
    seed(c, FIXTURES)
    return c


def views(con: duckdb.DuckDBPyConnection) -> list[str]:
    rows = con.execute("SELECT view_name FROM duckdb_views() WHERE NOT internal").fetchall()
    return sorted(r[0] for r in rows)


def test_build_writes_expected_tables(cache: RawCache, tmp_path: Path) -> None:
    out = build_raw_tables(cache, tmp_path / "proc")
    assert out["playbyplayv3__playbyplay"] == 80
    assert out["leaguegamelog__t"] > 0
    assert "leaguedashplayerstats__base" in out
    assert "leaguedashplayerstats__advanced" in out
    # CommonTeamRoster and GameRotation have two sets each
    assert sum(t.startswith("commonteamroster") for t in out) == 2
    assert sum(t.startswith("gamerotation") for t in out) == 2
    assert all(n > 0 for n in out.values())
    # the 1995-96 fixture is empty: no partition is written for it
    assert not list((tmp_path / "proc").glob("raw/*/season=1995-96"))
    assert (tmp_path / "proc/raw/playbyplayv3__playbyplay/season=2023-24/data.parquet").exists()


def test_two_envelopes_concatenated_with_param_columns(cache: RawCache, tmp_path: Path) -> None:
    build_raw_tables(cache, tmp_path / "proc")
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    df = con.execute("SELECT * FROM raw_playbyplayv3__playbyplay").df()
    assert len(df) == 80
    assert df["game_id"].nunique() == 2
    assert df["param_game_id"].nunique() == 2
    assert "param_season" not in df.columns
    assert "param_season_nullable" not in df.columns


def test_param_values_are_strings(cache: RawCache, tmp_path: Path) -> None:
    build_raw_tables(cache, tmp_path / "proc")
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    syn = next(v for v in views(con) if v.startswith("raw_synergyplaytypes"))
    desc = con.execute(f"DESCRIBE {syn}").df().set_index("column_name")
    assert desc.loc["param_play_type_nullable", "column_type"] == "VARCHAR"
    assert desc.loc["param_type_grouping_nullable", "column_type"] == "VARCHAR"
    got = con.execute(f"SELECT DISTINCT param_play_type_nullable FROM {syn}").fetchall()
    assert got == [("OffRebound",)]


def test_rebuild_is_idempotent(cache: RawCache, tmp_path: Path) -> None:
    first = build_raw_tables(cache, tmp_path / "proc")
    second = build_raw_tables(cache, tmp_path / "proc")
    assert first == second
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    pbp = row_counts(con).query("table == 'playbyplayv3__playbyplay'")
    assert pbp["rows"].tolist() == [80]
    assert not list((tmp_path / "proc").rglob("*.tmp"))


def test_season_is_single_clean_column(cache: RawCache, tmp_path: Path) -> None:
    build_raw_tables(cache, tmp_path / "proc")
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    desc = con.execute("DESCRIBE raw_playbyplayv3__playbyplay").df()
    assert desc["column_name"].tolist().count("season") == 1
    assert desc.set_index("column_name").loc["season", "column_type"] == "VARCHAR"
    rows = con.execute("SELECT DISTINCT season FROM raw_playbyplayv3__playbyplay").fetchall()
    got = {r[0] for r in rows}
    assert got == {"2023-24"}


def test_row_counts_sorted(cache: RawCache, tmp_path: Path) -> None:
    build_raw_tables(cache, tmp_path / "proc")
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    df = row_counts(con)
    assert list(df.columns) == ["table", "season", "rows"]
    assert df.equals(df.sort_values(["table", "season"]).reset_index(drop=True))
    assert "leaguedashplayerstats__base" in set(df["table"])


def test_connect_drops_views_of_removed_tables(cache: RawCache, tmp_path: Path) -> None:
    build_raw_tables(cache, tmp_path / "proc")
    db = tmp_path / "t.duckdb"
    connect(db, tmp_path / "proc").close()
    shutil.rmtree(tmp_path / "proc/raw/playbyplayv3__playbyplay")
    con = connect(db, tmp_path / "proc")
    assert "raw_playbyplayv3__playbyplay" not in views(con)
    assert "playbyplayv3__playbyplay" not in set(row_counts(con)["table"])


def test_mixed_object_column_cast_to_str(
    cache: RawCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = store.frames

    def planted(env: Any) -> dict[str, pd.DataFrame]:
        out = real(env)
        if env["endpoint"] == "PlayByPlayV3":
            for df in out.values():
                cycle: list[Any] = [1, "a", None, {"k": 1}, 2.5]
                df["mixed"] = pd.Series([cycle[i % 5] for i in range(len(df))], dtype=object)
                df["clean"] = 1.5
        return out

    monkeypatch.setattr(store, "frames", planted)
    build_raw_tables(cache, tmp_path / "proc")
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    desc = con.execute("DESCRIBE raw_playbyplayv3__playbyplay").df().set_index("column_name")
    assert desc.loc["mixed", "column_type"] == "VARCHAR"
    assert desc.loc["clean", "column_type"] == "DOUBLE"
    query = "SELECT count(*) FROM raw_playbyplayv3__playbyplay WHERE mixed IS NULL"
    row = con.execute(query).fetchone()
    assert row is not None
    assert row[0] == 16  # every 5th of 80 rows: nulls stay null, not the string 'None'


def test_schema_error_after_writing_good_tables(
    cache: RawCache, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = store.frames

    def broken(env: Any) -> dict[str, pd.DataFrame]:
        out = real(env)
        if env["endpoint"] in ("LeagueGameLog", "LeagueDashLineups"):
            out = {k: v.drop(columns=["team_id"]) for k, v in out.items()}
        return out

    monkeypatch.setattr(store, "frames", broken)
    with pytest.raises(SchemaError) as exc:
        build_raw_tables(cache, tmp_path / "proc")
    assert "leaguegamelog__t" in str(exc.value)
    assert "leaguedashlineups" in str(exc.value)
    assert (tmp_path / "proc/raw/playbyplayv3__playbyplay/season=2023-24/data.parquet").exists()
    assert not (tmp_path / "proc/raw/leaguegamelog__t").exists()


def test_bad_season_rejected(tmp_path: Path) -> None:
    c = RawCache(tmp_path / "raw")
    (c.root / "leaguegamelog" / "..evil").mkdir(parents=True)
    with pytest.raises(ValueError, match="season"):
        build_raw_tables(c, tmp_path / "proc")
    with pytest.raises(ValueError, match="season"):
        build_raw_tables(c, tmp_path / "proc", seasons=["2023/24"])


def test_seasons_filter(cache: RawCache, tmp_path: Path) -> None:
    out = build_raw_tables(cache, tmp_path / "proc", seasons=["1996-97"])
    assert "playbyplayv3__playbyplay" not in out
    assert "leaguedashplayerstats__base" in out


def test_main_prints_counts(
    cache: RawCache, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rc = main(
        [
            "--season",
            "2023-24",
            "--raw-dir",
            str(cache.root),
            "--processed-dir",
            str(tmp_path / "proc"),
            "--db",
            str(tmp_path / "x.duckdb"),
        ]
    )
    assert rc == 0
    assert "playbyplayv3__playbyplay" in capsys.readouterr().out


def test_main_returns_1_on_schema_error(
    cache: RawCache,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def boom(*args: Any, **kwargs: Any) -> Any:
        raise SchemaError("bad table x")

    monkeypatch.setattr(store, "build_raw_tables", boom)
    rc = main(
        [
            "--raw-dir",
            str(cache.root),
            "--processed-dir",
            str(tmp_path / "p"),
            "--db",
            str(tmp_path / "x.duckdb"),
        ]
    )
    assert rc == 1
    assert "bad table x" in capsys.readouterr().err


def test_source_season_column_renamed_not_dropped(cache: RawCache, tmp_path: Path) -> None:
    build_raw_tables(cache, tmp_path / "proc")
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    desc = con.execute("DESCRIBE raw_commonteamroster__commonteamroster").df()
    cols = desc["column_name"].tolist()
    assert cols.count("season") == 1
    assert "source_season" in cols
