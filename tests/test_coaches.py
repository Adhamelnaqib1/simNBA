"""Tests for simnba.coaches: loader, head coaches, segments and checks."""

import os
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from conftest import load_fixture

from simnba import bref_coaches
from simnba.coaches import (
    _SEGMENT_COLUMNS,
    CoachDataError,
    bref_segments,
    check_coach_changes,
    coach_segments,
    head_coaches,
    load_bref_coaches,
    load_coach_changes,
    reconcile_coaches,
)
from simnba.config import DUCKDB_PATH
from simnba.nba_client import RawCache, RequestKey

REAL_CSV = Path(__file__).parent.parent / "data" / "reference" / "coach_changes.csv"
HEADER = (
    "season,team_abbreviation,change_date,date_kind,outgoing_coach,incoming_coach,"
    "change_type,date_confidence,notes\n"
)


def make_games(
    abbr: str = "AAA", team_id: int = 1, season: str = "2023-24", n: int = 82
) -> pd.DataFrame:
    """One game every 2 days starting 2023-10-01 (game 1 on Oct 1, game 2 on Oct 3, ...)."""
    dates = pd.date_range("2023-10-01", periods=n, freq="2D")
    return pd.DataFrame(
        {
            "season": season,
            "season_id": "22023",
            "team_id": team_id,
            "team_abbreviation": abbr,
            "game_id": [f"{abbr}{i:04d}" for i in range(1, n + 1)],
            "game_date": [d.strftime("%Y-%m-%d") for d in dates],
        }
    )


def make_changes(*rows: tuple[str, str, str, str, str]) -> pd.DataFrame:
    """Rows are (abbr, date, kind, outgoing, incoming) for season 2023-24."""
    return pd.DataFrame(
        {
            "season": "2023-24",
            "team_abbreviation": [r[0] for r in rows],
            "change_date": pd.to_datetime([r[1] for r in rows]),
            "date_kind": [r[2] for r in rows],
            "outgoing_coach": [r[3] for r in rows],
            "incoming_coach": [r[4] for r in rows],
            "change_type": "fired",
            "date_confidence": "exact",
            "notes": "",
        }
    )


def make_heads(team_to_coach: dict[int, str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": "2023-24",
            "team_id": list(team_to_coach),
            "coach_name": list(team_to_coach.values()),
        }
    )


NO_HEADS = make_heads({})


# ---- load_coach_changes ----------------------------------------------------------------


def test_loads_real_csv() -> None:
    df = load_coach_changes(REAL_CSV)
    assert len(df) > 0
    assert pd.api.types.is_datetime64_any_dtype(df["change_date"])
    assert list(df.columns) == [
        "season",
        "team_abbreviation",
        "change_date",
        "date_kind",
        "outgoing_coach",
        "incoming_coach",
        "change_type",
        "date_confidence",
        "notes",
    ]


def test_rejects_bad_rows_and_lists_all(tmp_path: Path) -> None:
    p = tmp_path / "c.csv"
    p.write_text(
        HEADER
        + "2023-24,AAA,2023-12-01,sometime,A,B,fired,exact,\n"  # bad date_kind
        + "2023-24,BBB,not-a-date,announced,A,B,fired,exact,\n"  # bad date
        + "2023-24,CCC,2023-12-01,announced,A,B,fired,exact,\n"  # fine
        + "2023,DDD,2023-12-01,announced,A,B,fired,maybe,\n"  # bad season + confidence
        + "2023-24,EEE,2023-12-01,announced, ,B,fired,exact,\n"  # empty coach
    )
    with pytest.raises(CoachDataError) as exc:
        load_coach_changes(p)
    msg = str(exc.value)
    for needle in ("date_kind", "change_date", "season", "date_confidence", "outgoing_coach"):
        assert needle in msg
    assert "AAA" in msg and "BBB" in msg and "DDD" in msg and "EEE" in msg
    assert "CCC" not in msg


# ---- head_coaches ----------------------------------------------------------------------


def test_head_coaches_real_mil_fixture() -> None:
    env = load_fixture("CommonTeamRoster__2023-24_1610612749")
    rs = next(r for r in env["response"]["resultSets"] if r["name"] == "Coaches")
    frame = pd.DataFrame(rs["rowSet"], columns=[h.lower() for h in rs["headers"]])
    heads = head_coaches(frame, "2023-24")
    assert list(heads.columns) == ["season", "team_id", "coach_name"]
    assert len(heads) == 1
    row = heads.iloc[0]
    assert (row["season"], row["team_id"], row["coach_name"]) == (
        "2023-24",
        1610612749,
        "Doc Rivers",
    )


# ---- coach_segments --------------------------------------------------------------------


def test_announced_change_starts_next_game_after_date() -> None:
    games = make_games()  # game 11 is on 2023-10-21
    changes = make_changes(("AAA", "2023-10-22", "announced", "Old", "New"))
    seg = coach_segments(changes, games, NO_HEADS)
    assert list(seg["segment"]) == [0, 1]
    assert list(seg["coach"]) == ["Old", "New"]
    assert list(seg["n_games"]) == [11, 71]
    assert seg["n_games"].sum() == 82
    assert list(seg["first_game_id"]) == ["AAA0001", "AAA0012"]
    assert list(seg["last_game_id"]) == ["AAA0011", "AAA0082"]
    assert list(seg["source"]) == ["coach_changes.csv"] * 2
    assert set(seg["team_abbreviation"]) == {"AAA"}


def test_announced_change_on_game_day_excludes_that_game() -> None:
    games = make_games()
    changes = make_changes(("AAA", "2023-10-21", "announced", "Old", "New"))  # game 11 day
    seg = coach_segments(changes, games, NO_HEADS)
    assert list(seg["n_games"]) == [11, 71]
    assert seg.iloc[1]["first_game_id"] == "AAA0012"


def test_first_game_change_on_game_day_includes_that_game() -> None:
    games = make_games()
    changes = make_changes(("AAA", "2023-10-21", "first_game", "Old", "New"))
    seg = coach_segments(changes, games, NO_HEADS)
    assert list(seg["n_games"]) == [10, 72]
    assert seg.iloc[1]["first_game_id"] == "AAA0011"
    assert pd.Timestamp(seg.iloc[1]["first_game_date"]) == pd.Timestamp("2023-10-21")


def test_first_game_change_between_games_uses_next_game() -> None:
    games = make_games()
    changes = make_changes(("AAA", "2023-10-22", "first_game", "Old", "New"))
    seg = coach_segments(changes, games, NO_HEADS)
    assert list(seg["n_games"]) == [11, 71]


def test_interim_then_hire_gives_three_segments() -> None:
    games = make_games()
    changes = make_changes(
        ("AAA", "2023-11-20", "first_game", "Interim", "Hire"),
        ("AAA", "2023-10-22", "announced", "Old", "Interim"),  # out of order on purpose
    )
    seg = coach_segments(changes, games, NO_HEADS)
    assert list(seg["segment"]) == [0, 1, 2]
    assert list(seg["coach"]) == ["Old", "Interim", "Hire"]
    assert seg["n_games"].sum() == 82


def test_segment_with_no_games_is_dropped_and_renumbered() -> None:
    games = make_games()
    # Both changes fall between games 11 (Oct 21) and 12 (Oct 23): interim never coaches.
    changes = make_changes(
        ("AAA", "2023-10-22", "announced", "Old", "Interim"),
        ("AAA", "2023-10-22", "announced", "Interim", "Hire"),
    )
    seg = coach_segments(changes, games, NO_HEADS)
    assert list(seg["segment"]) == [0, 1]
    assert list(seg["coach"]) == ["Old", "Hire"]
    assert seg["n_games"].sum() == 82


def test_team_without_changes_uses_roster_head_coach() -> None:
    games = pd.concat([make_games("AAA", 1), make_games("BBB", 2)], ignore_index=True)
    seg = coach_segments(
        make_changes(("AAA", "2023-10-22", "announced", "Old", "New")),
        games,
        make_heads({2: "Boss B"}),
    )
    b = seg[seg["team_abbreviation"] == "BBB"]
    assert len(b) == 1
    assert b.iloc[0]["coach"] == "Boss B"
    assert b.iloc[0]["source"] == "roster"
    assert b.iloc[0]["n_games"] == 82
    assert b.iloc[0]["segment"] == 0


def test_team_without_changes_or_roster_is_unknown() -> None:
    seg = coach_segments(make_changes(), make_games(), NO_HEADS)
    assert list(seg["coach"]) == ["unknown"]
    assert list(seg["source"]) == ["roster"]


def test_changes_do_not_leak_across_seasons() -> None:
    other = make_games(season="2022-23")
    other["game_date"] = [
        d.strftime("%Y-%m-%d") for d in pd.date_range("2022-10-01", periods=82, freq="2D")
    ]
    games = pd.concat([make_games(), other], ignore_index=True)
    seg = coach_segments(
        make_changes(("AAA", "2023-10-22", "announced", "Old", "New")), games, NO_HEADS
    )
    assert list(seg[seg["season"] == "2023-24"]["segment"]) == [0, 1]
    prev = seg[seg["season"] == "2022-23"]
    assert len(prev) == 1 and prev.iloc[0]["n_games"] == 82


# ---- check_coach_changes ---------------------------------------------------------------


def test_clean_case_has_no_problems() -> None:
    changes = make_changes(
        ("AAA", "2023-10-22", "announced", "Old", "Interim"),
        ("AAA", "2023-11-20", "first_game", " interim ", "HIRE"),
    )
    assert check_coach_changes(changes, make_games(), make_heads({1: "Hire"})) == []


def test_reports_chain_break() -> None:
    changes = make_changes(
        ("AAA", "2023-10-22", "announced", "Old", "Interim"),
        ("AAA", "2023-11-20", "first_game", "Someone Else", "Hire"),
    )
    problems = check_coach_changes(changes, make_games(), make_heads({1: "Hire"}))
    assert len(problems) == 1
    assert "Someone Else" in problems[0] and "Interim" in problems[0]


def test_reports_final_coach_mismatch() -> None:
    changes = make_changes(("AAA", "2023-10-22", "announced", "Old", "New"))
    problems = check_coach_changes(changes, make_games(), make_heads({1: "Other"}))
    assert len(problems) == 1
    assert "New" in problems[0] and "Other" in problems[0]


def test_final_coach_not_checked_without_roster() -> None:
    changes = make_changes(("AAA", "2023-10-22", "announced", "Old", "New"))
    assert check_coach_changes(changes, make_games(), NO_HEADS) == []


def test_reports_out_of_range_date() -> None:
    changes = make_changes(("AAA", "2024-12-01", "announced", "Old", "New"))
    problems = check_coach_changes(changes, make_games(), make_heads({1: "New"}))
    assert len(problems) == 1
    assert "2024-12-01" in problems[0]


def test_reports_unknown_team() -> None:
    changes = make_changes(("ZZZ", "2023-10-22", "announced", "Old", "New"))
    problems = check_coach_changes(changes, make_games(), make_heads({1: "Boss"}))
    assert len(problems) == 1
    assert "ZZZ" in problems[0]


def test_reports_team_with_no_head_coach() -> None:
    games = pd.concat([make_games("AAA", 1), make_games("BBB", 2)], ignore_index=True)
    changes = make_changes(("AAA", "2023-10-22", "announced", "Old", "New"))
    problems = check_coach_changes(changes, games, make_heads({1: "New"}))
    assert problems == [
        "2023-24 BBB: no head coach (no coach_changes.csv rows and no roster Head Coach row)"
    ]


def test_team_with_roster_head_and_no_rows_is_not_flagged() -> None:
    assert check_coach_changes(make_changes(), make_games(), make_heads({1: "Boss"})) == []


def test_team_with_rows_but_no_roster_head_is_not_flagged_as_missing() -> None:
    changes = make_changes(("AAA", "2023-10-22", "announced", "Old", "New"))
    assert check_coach_changes(changes, make_games(), NO_HEADS) == []


# ---- bref_segments ---------------------------------------------------------------------


def make_bref(
    abbr: str, team_id: int, coaches: list[tuple[str, int, int, int]], season: str = "2023-24"
) -> pd.DataFrame:
    """BR rows for one team: coaches are (name, games, wins, losses) in tenure order."""
    return pd.DataFrame(
        {
            "season": season,
            "bref_team": abbr,
            "coach": [c[0] for c in coaches],
            "order": range(len(coaches)),
            "games": [c[1] for c in coaches],
            "wins": [c[2] for c in coaches],
            "losses": [c[3] for c in coaches],
            "team_id": team_id,
            "nba_abbreviation": abbr,
        }
    )


def test_bref_segments_three_coaches_exact_boundaries() -> None:
    games = make_games("AAA", 1, n=12)
    bref = make_bref("AAA", 1, [("A", 5, 0, 0), ("B", 3, 0, 0), ("C", 4, 0, 0)])
    seg = bref_segments(bref, games)
    assert list(seg.columns) == _SEGMENT_COLUMNS
    assert seg["segment"].tolist() == [0, 1, 2]
    assert seg["coach"].tolist() == ["A", "B", "C"]
    assert seg["first_game_id"].tolist() == ["AAA0001", "AAA0006", "AAA0009"]
    assert seg["last_game_id"].tolist() == ["AAA0005", "AAA0008", "AAA0012"]
    assert seg["n_games"].tolist() == [5, 3, 4]
    assert (
        seg["first_game_date"].tolist()
        == pd.to_datetime(["2023-10-01", "2023-10-11", "2023-10-17"]).tolist()
    )
    assert (
        seg["last_game_date"].tolist()
        == pd.to_datetime(["2023-10-09", "2023-10-15", "2023-10-23"]).tolist()
    )
    assert set(seg["source"]) == {"basketball-reference"}
    assert set(seg["team_abbreviation"]) == {"AAA"}
    assert set(seg["team_id"]) == {1}


def test_bref_segments_single_coach_one_segment() -> None:
    seg = bref_segments(make_bref("AAA", 1, [("A", 82, 40, 42)]), make_games("AAA", 1))
    assert len(seg) == 1
    assert seg["n_games"].iloc[0] == 82


def test_bref_segments_games_sum_mismatch_raises() -> None:
    bref = make_bref("AAA", 1, [("A", 5, 0, 0), ("B", 3, 0, 0)])
    with pytest.raises(CoachDataError, match="AAA"):
        bref_segments(bref, make_games("AAA", 1, n=12))


def test_bref_segments_team_missing_from_bref_raises() -> None:
    games = pd.concat([make_games("AAA", 1, n=4), make_games("BBB", 2, n=4)], ignore_index=True)
    with pytest.raises(CoachDataError, match="BBB"):
        bref_segments(make_bref("AAA", 1, [("A", 4, 0, 0)]), games)


def test_bref_segments_bref_team_without_games_raises() -> None:
    bref = pd.concat(
        [make_bref("AAA", 1, [("A", 4, 0, 0)]), make_bref("BBB", 2, [("B", 4, 0, 0)])],
        ignore_index=True,
    )
    with pytest.raises(CoachDataError, match="BBB"):
        bref_segments(bref, make_games("AAA", 1, n=4))


def test_bref_segments_ties_on_date_ordered_by_game_id() -> None:
    games = make_games("AAA", 1, n=4)
    games["game_date"] = "2023-10-01"
    games = games.iloc[::-1].reset_index(drop=True)  # shuffled input order
    seg = bref_segments(make_bref("AAA", 1, [("A", 2, 0, 0), ("B", 2, 0, 0)]), games)
    assert seg["first_game_id"].tolist() == ["AAA0001", "AAA0003"]
    assert seg["last_game_id"].tolist() == ["AAA0002", "AAA0004"]


# ---- reconcile_coaches -----------------------------------------------------------------


def make_wl(games: pd.DataFrame, wins_first: int | None = None) -> pd.DataFrame:
    """Game-log W/L in date order: all wins, or wins for the first ``wins_first`` games only."""
    ordered = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    n_wins = len(ordered) if wins_first is None else wins_first
    return pd.DataFrame(
        {
            "season": ordered["season"],
            "team_id": ordered["team_id"],
            "game_id": ordered["game_id"],
            "wl": ["W" if i < n_wins else "L" for i in range(len(ordered))],
        }
    )


def test_reconcile_clean_returns_empty() -> None:
    games = pd.concat([make_games("AAA", 1, n=10), make_games("BBB", 2, n=10)], ignore_index=True)
    bref = pd.concat(
        [
            make_bref("AAA", 1, [("A", 4, 4, 0), ("B", 6, 0, 6)]),
            make_bref("BBB", 2, [("C", 10, 10, 0)]),
        ],
        ignore_index=True,
    )
    wl = pd.concat(
        [make_wl(games[games["team_id"] == 1], 4), make_wl(games[games["team_id"] == 2])],
        ignore_index=True,
    )
    changes = make_changes(("AAA", "2023-10-09", "first_game", "A", "B"))
    assert reconcile_coaches(bref, changes, games, wl) == []


def test_reconcile_count_mismatch() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 5, 0, 0), ("B", 5, 0, 0)])
    # first_game on Oct 7 -> B starts at game 4, so the CSV implies 3 / 7, BR says 5 / 5.
    changes = make_changes(("AAA", "2023-10-07", "first_game", "A", "B"))
    problems = reconcile_coaches(bref, changes, games)
    assert len(problems) == 2
    assert all("count mismatch" in p and "AAA" in p and "2023-24" in p for p in problems)
    assert "CSV 3 games, BR 5" in problems[0]


def test_reconcile_bref_only_change() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 5, 0, 0), ("B", 5, 0, 0)])
    problems = reconcile_coaches(bref, make_changes(), games)
    assert len(problems) == 1
    assert "BR-only change; consecutive-order assumption unverified" in problems[0]
    assert "AAA" in problems[0]


def test_reconcile_orphan_csv_row_single_coach_in_bref() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 10, 0, 0)])
    changes = make_changes(("AAA", "2023-10-07", "first_game", "A", "B"))
    problems = reconcile_coaches(bref, changes, games)
    assert len(problems) == 1
    assert "CSV change not in BR" in problems[0] and "AAA" in problems[0]
    assert "acting coach" in problems[0]


def test_reconcile_orphan_csv_row_incoming_not_in_bref() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 3, 0, 0), ("B", 7, 0, 0)])
    changes = make_changes(("AAA", "2023-10-07", "first_game", "A", "Zed"))
    problems = reconcile_coaches(bref, changes, games)
    assert len(problems) == 1
    assert "orphan" in problems[0] and "Zed" in problems[0]


def test_reconcile_name_compare_ignores_case_and_whitespace() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 3, 0, 0), ("Bob Smith", 7, 0, 0)])
    changes = make_changes(("AAA", "2023-10-07", "first_game", "a", " bob smith "))
    assert reconcile_coaches(bref, changes, games) == []


def test_reconcile_wl_mismatch_names_team_coach_and_records() -> None:
    games = make_games("AAA", 1, n=10)
    # BR claims A went 4-0 and B 1-5, but the game log has 3 wins then 7 losses.
    bref = make_bref("AAA", 1, [("A", 4, 4, 0), ("B", 6, 1, 5)])
    changes = make_changes(("AAA", "2023-10-09", "first_game", "A", "B"))
    problems = reconcile_coaches(bref, changes, games, make_wl(games, 3))
    assert len(problems) == 2
    assert all("W-L mismatch" in p and "AAA" in p and "2023-24" in p for p in problems)
    assert "A" in problems[0] and "3-1" in problems[0] and "4-0" in problems[0]
    assert "B" in problems[1] and "0-6" in problems[1]


def test_reconcile_ignores_csv_rows_of_seasons_not_in_bref() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 10, 0, 0)])
    changes = make_changes(("AAA", "2023-10-07", "first_game", "A", "B"))
    changes["season"] = "2019-20"
    assert reconcile_coaches(bref, changes, games) == []


def test_reconcile_wl_skipped_without_gamelog() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 4, 4, 0), ("B", 6, 0, 6)])
    changes = make_changes(("AAA", "2023-10-09", "first_game", "A", "B"))
    assert reconcile_coaches(bref, changes, games) == []


# ---- load_bref_coaches -----------------------------------------------------------------

FIXTURE_HTML = Path(__file__).parent / "fixtures" / "bref" / "NBA_2024_coaches.html"


def _cache_page(root: Path, season: str, html: str) -> None:
    params = {"url": bref_coaches.season_url(season)}
    key = RequestKey.make(bref_coaches.ENDPOINT, params, season)
    RawCache(root).save(
        key,
        {
            "endpoint": bref_coaches.ENDPOINT,
            "params": params,
            "season": season,
            "fetched_at": "2026-12-18T00:00:00+00:00",
            "source": bref_coaches.SOURCE,
            "response": {"status": 200, "html": html},
        },
    )


def test_load_bref_coaches_parses_and_maps(tmp_path: Path) -> None:
    _cache_page(tmp_path, "2023-24", FIXTURE_HTML.read_text())
    df = load_bref_coaches(["2023-24"], cache_root=tmp_path)
    assert list(df.columns) == [
        "season",
        "bref_team",
        "coach",
        "order",
        "games",
        "wins",
        "losses",
        "team_id",
        "nba_abbreviation",
    ]
    assert len(df) == 8
    assert set(df.loc[df["bref_team"] == "BRK", "nba_abbreviation"]) == {"BKN"}
    assert df.loc[df["bref_team"] == "MIL", "coach"].tolist() == [
        "Adrian Griffin",
        "Joe Prunty",
        "Doc Rivers",
    ]


def test_load_bref_coaches_uncached_season_raises(tmp_path: Path) -> None:
    _cache_page(tmp_path, "2023-24", FIXTURE_HTML.read_text())
    with pytest.raises(CoachDataError, match="2022-23"):
        load_bref_coaches(["2023-24", "2022-23"], cache_root=tmp_path)


# ---- real data (optional) --------------------------------------------------------------

REAL_BREF_ROOT = Path(os.environ.get("SIMNBA_BREF_CACHE", str(bref_coaches.DEFAULT_CACHE_ROOT)))


def _real_duckdb() -> Path | None:
    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    return path if path.exists() else None


@pytest.mark.skipif(
    not (REAL_BREF_ROOT / "bref_coaches" / "2023-24").exists() or _real_duckdb() is None,
    reason="needs cached BR 2023-24 page and the Phase 1 DuckDB",
)
def test_real_2023_24_segments_and_reconcile() -> None:
    db = _real_duckdb()
    assert db is not None
    con = duckdb.connect(str(db), read_only=True)
    try:
        log = con.execute("SELECT * FROM raw_leaguegamelog__t WHERE season = '2023-24'").df()
    finally:
        con.close()
    team_games = log[["season", "team_id", "team_abbreviation", "game_id", "game_date"]]
    wl = log[["season", "team_id", "game_id", "wl"]]
    bref = load_bref_coaches(["2023-24"], cache_root=REAL_BREF_ROOT)
    seg = bref_segments(bref, team_games)
    counts = seg.groupby("team_abbreviation").size()
    assert counts["MIL"] == 3 and counts["BKN"] == 2 and counts["WAS"] == 2
    assert (counts.drop(["MIL", "BKN", "WAS"]) == 1).all()
    assert seg.loc[seg["team_abbreviation"] == "MIL", "coach"].tolist() == [
        "Adrian Griffin",
        "Joe Prunty",
        "Doc Rivers",
    ]
    problems = reconcile_coaches(bref, load_coach_changes(REAL_CSV), team_games, wl)
    assert problems == []


# ---- review fixes: game-less seasons, non-contiguous stints, name matching -------------


def test_reconcile_team_season_without_games_reports_one_problem() -> None:
    other = make_games("BBB", 2, n=10)  # game data exists, but not for AAA
    bref = pd.concat(
        [
            make_bref("AAA", 1, [("A", 5, 5, 0), ("B", 5, 0, 5)]),
            make_bref("BBB", 2, [("C", 10, 10, 0)]),
        ],
        ignore_index=True,
    )
    changes = make_changes(("AAA", "2023-10-07", "first_game", "A", "B"))
    expected = ["2023-24 AAA: no game-log games; counts not checked"]
    assert reconcile_coaches(bref, changes, other) == expected
    assert reconcile_coaches(bref, changes, other, make_wl(other)) == expected


def test_reconcile_non_contiguous_stint_per_csv() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 8, 0, 0), ("B", 2, 0, 0)])
    # A -> B on game 4 (Oct 7), B -> A on game 6 (Oct 11): B coached games 4-5, A the rest.
    changes = make_changes(
        ("AAA", "2023-10-07", "first_game", "A", "B"),
        ("AAA", "2023-10-11", "first_game", "B", "A"),
    )
    assert reconcile_coaches(bref, changes, games) == [
        "2023-24 AAA: non-contiguous stint per CSV (A); "
        "BR consecutive-order segments misplace games"
    ]


def test_reconcile_outgoing_name_not_in_bref() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("Q", 3, 0, 0), ("B", 7, 0, 0)])
    changes = make_changes(("AAA", "2023-10-07", "first_game", "Nobody", "B"))
    problems = reconcile_coaches(bref, changes, games)
    assert len(problems) == 1
    assert "name not in BR" in problems[0] and "Nobody" in problems[0]


def test_reconcile_suffix_ignored_within_team_season() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("Wes Unseld", 3, 0, 0), ("Bob", 7, 0, 0)])
    changes = make_changes(("AAA", "2023-10-07", "first_game", "Wes Unseld Jr.", "Bob"))
    assert reconcile_coaches(bref, changes, games) == []


def test_reconcile_suffix_not_stripped_when_ambiguous() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("Wes Unseld Sr.", 3, 0, 0), ("Wes Unseld Jr.", 7, 0, 0)])
    changes = make_changes(("AAA", "2023-10-07", "first_game", "Wes Unseld", "Wes Unseld Jr."))
    problems = reconcile_coaches(bref, changes, games)
    assert len(problems) == 1 and "name not in BR" in problems[0]


def test_reconcile_suffix_exact_match_wins_between_sr_and_jr() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("Wes Unseld Sr.", 3, 0, 0), ("Wes Unseld Jr.", 7, 0, 0)])
    changes = make_changes(("AAA", "2023-10-07", "first_game", "Wes Unseld Sr.", "Wes Unseld Jr."))
    assert reconcile_coaches(bref, changes, games) == []


def test_reconcile_wl_games_lacking_gamelog_are_reported() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 4, 4, 0), ("B", 6, 0, 6)])
    changes = make_changes(("AAA", "2023-10-09", "first_game", "A", "B"))
    wl = make_wl(games, 4).iloc[:7]  # three games have no W/L row
    problems = reconcile_coaches(bref, changes, games, wl)
    assert problems == ["2023-24 AAA: 3 game(s) lack game-log W/L"]


def test_reconcile_wl_assign_error_is_reported() -> None:
    games = make_games("AAA", 1, n=10)
    bref = make_bref("AAA", 1, [("A", 4, 4, 0), ("B", 5, 0, 5)])  # 9 != 10 games
    changes = make_changes(("AAA", "2023-10-09", "first_game", "A", "B"))
    problems = reconcile_coaches(bref, changes, games, make_wl(games, 4))
    assert any("BR coach games sum to 9, team played 10" in p for p in problems)


def test_load_bref_coaches_empty_seasons_raises(tmp_path: Path) -> None:
    with pytest.raises(CoachDataError, match="no seasons"):
        load_bref_coaches([], cache_root=tmp_path)


def test_bref_segments_duplicate_team_game_raises() -> None:
    games = make_games("AAA", 1, n=4)
    games = pd.concat([games, games.iloc[[0]]], ignore_index=True)
    with pytest.raises(CoachDataError, match="duplicate"):
        bref_segments(make_bref("AAA", 1, [("A", 5, 0, 0)]), games)


def test_real_csv_rows_corrected_against_bref() -> None:
    changes = load_coach_changes(REAL_CSV)
    barrise = changes[(changes["season"] == "2009-10") & (changes["team_abbreviation"] == "NJN")]
    assert "Tom Barrise" in barrise["incoming_coach"].tolist()
    assert (
        "Tom Barrett" not in barrise["incoming_coach"].tolist() + barrise["outgoing_coach"].tolist()
    )
    chi = changes[(changes["season"] == "2018-19") & (changes["team_abbreviation"] == "CHI")]
    assert "Jim Boylen" in chi["incoming_coach"].tolist()
    was = changes[(changes["season"] == "2023-24") & (changes["team_abbreviation"] == "WAS")]
    assert was["date_kind"].tolist() == ["first_game"]
    assert was["change_date"].dt.strftime("%Y-%m-%d").tolist() == ["2024-01-25"]


def test_rejects_impossible_season_and_lists_it(tmp_path: Path) -> None:
    p = tmp_path / "c.csv"
    p.write_text(
        HEADER
        + "2023-99,FFF,2023-12-01,announced,A,B,fired,exact,\n"  # impossible season suffix
        + "2023-24,GGG,2023-12-01,sometime,A,B,fired,exact,\n"  # bad date_kind
    )
    with pytest.raises(CoachDataError) as exc:
        load_coach_changes(p)
    msg = str(exc.value)
    assert "FFF" in msg and "2023-99" in msg
    assert "GGG" in msg
