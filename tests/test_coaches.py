"""Tests for simnba.coaches: loader, head coaches, segments and checks."""

from pathlib import Path

import pandas as pd
import pytest
from conftest import load_fixture

from simnba.coaches import (
    CoachDataError,
    check_coach_changes,
    coach_segments,
    head_coaches,
    load_coach_changes,
)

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
