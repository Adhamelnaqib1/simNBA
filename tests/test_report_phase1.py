"""Tests for the Phase 1 data report (offline; everything under tmp_path)."""

import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd
import pytest
from conftest import load_fixture

from simnba import report_phase1 as rp
from simnba.config import TIERS
from simnba.fetch.requests import game_requests, season_requests, team_requests, teams_and_games
from simnba.nba_client import RawCache, RequestKey
from simnba.store import build_raw_tables, connect

SEASON = "2023-24"
NOW = datetime(2024, 5, 1, 12, 0, tzinfo=UTC)
HEADER = (
    "season,team_abbreviation,change_date,date_kind,date_confidence,"
    "outgoing_coach,incoming_coach,notes\n"
)


def save(cache: RawCache, endpoint: str, params: dict[str, str | int], season: str) -> None:
    """Cache a minimal envelope for a request (content is irrelevant for coverage)."""
    cache.save(RequestKey.make(endpoint, params, season), {"endpoint": endpoint})


def seed_fixture(cache: RawCache, name: str) -> None:
    """Cache a fixture; the T game log is re-keyed to the planner's exact request."""
    env = load_fixture(name)
    params = env["params"]
    if env["endpoint"] == "LeagueGameLog":
        params = season_requests("gamelogs", env["season"])[0].kwargs()
        env = {**env, "params": params}
    cache.save(RequestKey.make(env["endpoint"], params, env["season"]), env)


# ---------------------------------------------------------------- coverage


def test_coverage_counts_missing_with_partial_cache(tmp_path: Path) -> None:
    cache = RawCache(tmp_path / "raw")
    seed_fixture(cache, "LeagueGameLog__T_2023-24")  # 5 rows: 5 teams, 5 games
    teams_games = teams_and_games(cache, SEASON)
    assert teams_games is not None
    teams, games = teams_games
    for req in game_requests("pbp", SEASON, games)[:2]:
        save(cache, req.endpoint, req.kwargs(), SEASON)
    for req in team_requests("rosters", SEASON, teams)[:1]:
        save(cache, req.endpoint, req.kwargs(), SEASON)
    cov = {c.tier: c for c in rp.coverage(cache, SEASON)}
    assert set(cov) == set(TIERS)
    assert cov["pbp"].expected == len(games) and cov["pbp"].cached == 2
    assert len(cov["pbp"].missing) == len(games) - 2
    assert cov["rosters"].expected == len(teams) and cov["rosters"].cached == 1
    assert cov["gamelogs"].expected == 2 and cov["gamelogs"].cached == 1
    assert cov["playtypes"].expected == len(season_requests("playtypes", SEASON))
    assert cov["playtypes"].cached == 0
    assert cov["lineups"].expected == 2 * len(teams)


def test_coverage_without_game_log_and_unavailable_tier(tmp_path: Path) -> None:
    cache = RawCache(tmp_path / "raw")
    cov = {c.tier: c for c in rp.coverage(cache, "2010-11")}
    assert cov["tracking"].available is False
    assert cov["tracking"].first_season == "2013-14"
    assert cov["pbp"].expected is None and cov["pbp"].note == "team game log (T) not cached"
    text = rp.render_coverage(list(cov.values()), "2010-11")
    assert "not available for 2010-11 (first season 2013-14)" in text
    assert "team game log (T) not cached" in text


def test_render_coverage_caps_missing_list(tmp_path: Path) -> None:
    cache = RawCache(tmp_path / "raw")
    cov = rp.coverage(cache, SEASON)
    text = rp.render_coverage(cov, SEASON)
    playtypes = next(c for c in cov if c.tier == "playtypes")
    assert len(playtypes.missing) > rp.MAX_LISTED
    assert f"and {len(playtypes.missing) - rp.MAX_LISTED} more" in text
    assert "SynergyPlayTypes" in text


# ---------------------------------------------------------------- fetch log


def write_log(path: Path, entries: list[dict[str, object]]) -> None:
    path.write_text("".join(json.dumps(e) + "\n" for e in entries))


def entry(status: str, ts: str, *, game: str = "g1", error: str | None = None) -> dict[str, object]:
    return {
        "ts": ts,
        "endpoint": "PlayByPlayV3",
        "season": SEASON,
        "params": {"game_id": game},
        "status": status,
        "attempts": 1,
        "error": error,
    }


def test_fetch_log_latest_status_and_cached_excluded(tmp_path: Path) -> None:
    cache = RawCache(tmp_path / "raw")
    log = tmp_path / "log.jsonl"
    other = entry("failed", "2024-01-01T00:00:00", game="g9", error="x")
    other["season"] = "2022-23"
    write_log(
        log,
        [
            entry("failed", "2024-01-01T00:00:00", game="g1", error="timeout"),
            entry("ok", "2024-01-02T00:00:00", game="g1"),  # recovered
            entry("ok", "2024-01-01T00:00:00", game="g2"),
            entry("empty", "2024-01-03T00:00:00", game="g2"),  # now a gap
            entry("failed", "2024-01-01T00:00:00", game="g3", error="boom"),  # gap
            entry("failed", "2024-01-01T00:00:00", game="g4", error="cached later"),
            other,
        ],
    )
    save(cache, "PlayByPlayV3", {"game_id": "g4"}, SEASON)
    summary = rp.fetch_log_summary(log, SEASON, cache)
    assert summary is not None
    counts = summary.counts.set_index("endpoint").loc["PlayByPlayV3"]
    assert (counts["ok"], counts["empty"], counts["failed"]) == (2, 1, 3)
    gaps = {g["params"]["game_id"]: g for g in summary.gaps}
    assert set(gaps) == {"g2", "g3"}
    assert gaps["g3"]["error"] == "boom" and gaps["g2"]["status"] == "empty"


def test_fetch_log_missing_file_and_bad_line(tmp_path: Path) -> None:
    cache = RawCache(tmp_path / "raw")
    assert rp.fetch_log_summary(tmp_path / "nope.jsonl", SEASON, cache) is None
    assert "no data" in rp.render_fetch_log(None)
    bad = tmp_path / "bad.jsonl"
    bad.write_text("not json\n")
    with pytest.raises(ValueError, match="line 1"):
        rp.fetch_log_summary(bad, SEASON, cache)


# ---------------------------------------------------------------- games


def gamelog(rows: list[tuple[str, int, str, str, int]]) -> pd.DataFrame:
    """rows: (game_id, team_id, abbr, matchup, pts)."""
    return pd.DataFrame(rows, columns=["game_id", "team_id", "team_abbreviation", "matchup", "pts"])


def pbp(rows: list[tuple[str, int, int, str | None, str | None]]) -> pd.DataFrame:
    """rows: (game_id, action_number, period, score_home, score_away)."""
    return pd.DataFrame(
        rows, columns=["game_id", "action_number", "period", "score_home", "score_away"]
    )


LOG = gamelog(
    [("g1", 1, "BOS", "BOS vs. NYK", 100), ("g1", 2, "NYK", "NYK @ BOS", 90)]
    + [("g2", 1, "BOS", "BOS @ MIA", 80), ("g2", 3, "MIA", "MIA vs. BOS", 85)]
)


def test_games_coverage_lists_missing() -> None:
    p = pbp([("g1", 1, 1, "0", "0")])
    r = pd.DataFrame({"game_id": ["g2"]})
    res = rp.games_coverage(LOG, p, r)
    assert res.n_games == 2
    assert res.n_pbp == 1 and res.missing_pbp == ["g2"]
    assert res.n_rotation == 1 and res.missing_rotation == ["g1"]
    none = rp.games_coverage(LOG, None, None)
    assert none.missing_pbp == ["g1", "g2"] and none.n_pbp == 0


def test_pbp_score_check_reports_planted_mismatch() -> None:
    p = pbp(
        [
            ("g1", 1, 1, "2", "0"),
            ("g1", 2, 4, "100", "90"),
            ("g1", 3, 4, "", ""),  # highest action but no score: ignored
            ("g2", 1, 1, "10", "10"),
            ("g2", 2, 4, "84", "80"),  # home 84 != 85
            ("g2", 3, 4, None, None),
        ]
    )
    res = rp.pbp_score_check(LOG, p)
    assert (res.checked, res.matching) == (2, 1)
    assert len(res.mismatches) == 1
    m = res.mismatches[0]
    assert m["game_id"] == "g2" and (m["pbp_home"], m["pbp_away"]) == (84, 80)
    assert (m["log_home"], m["log_away"]) == (85, 80)


def test_pbp_score_check_ignores_non_chronological_action_number() -> None:
    p = pbp(
        [
            ("g1", 1, 1, "2", "0"),
            ("g1", 2, 4, "100", "90"),
            ("g1", 900, 2, "40", "35"),  # highest action_number, but an earlier score
        ]
    )
    res = rp.pbp_score_check(LOG, p)
    assert (res.checked, res.matching) == (1, 1)
    assert res.mismatches == [] and res.not_in_log == []


def test_pbp_score_check_separates_games_not_in_log() -> None:
    p = pbp([("g1", 1, 4, "100", "90"), ("gX", 1, 4, "50", "40")])
    res = rp.pbp_score_check(LOG, p)
    assert res.mismatches == []
    assert res.not_in_log == ["gX"]
    assert (res.checked, res.matching) == (1, 1)
    text = rp.render_pbp_score(res, 0)
    assert "Not in game log (1)" in text and "gX" in text
    assert "Mismatches: 0" in text


def test_games_with_period_decrease_on_action_number() -> None:
    p = pbp(
        [
            ("ok", 1, 1, "0", "0"),
            ("ok", 2, 2, "5", "5"),
            ("bad", 1, 1, "0", "0"),
            ("bad", 2, 4, "9", "9"),
            ("bad", 3, 2, "4", "4"),
        ]
    )
    assert rp.games_with_period_decrease(p, "action_number") == ["bad"]
    assert rp.games_with_period_decrease(None, "action_number") == []
    text = rp.render_non_chronological(["bad"], 3)
    assert "Games where action_number is not chronological: 1" in text
    assert "bad" in text
    assert "action_id" in text and "never by `action_number`" in text
    assert "(period, clock)" in text  # named as a non-unique order


def pbp_ids(rows: list[tuple[str, int, int]]) -> pd.DataFrame:
    """rows: (game_id, action_id, period)."""
    return pd.DataFrame(rows, columns=["game_id", "action_id", "period"])


def test_games_with_period_decrease_on_action_id() -> None:
    p = pbp_ids(
        [
            ("ok", 1, 1),
            ("ok", 2, 2),
            ("bad", 1, 1),
            ("bad", 2, 4),
            ("bad", 3, 2),  # period falls when ordered by action_id
        ]
    )
    assert rp.games_with_period_decrease(p, "action_id") == ["bad"]
    assert rp.games_with_period_decrease(None, "action_id") == []
    # order of rows in the frame must not matter, only action_id
    assert rp.games_with_period_decrease(p.iloc[::-1], "action_id") == ["bad"]


def test_duplicate_action_ids_counts_extra_rows_per_game_pair() -> None:
    p = pbp_ids([("g1", 1, 1), ("g1", 1, 1), ("g1", 2, 1), ("g2", 1, 1)])
    assert rp.duplicate_action_ids(p) == 1  # (g1, 1) repeated; (g2, 1) is a different pair
    assert rp.duplicate_action_ids(pbp_ids([("g1", 1, 1), ("g1", 2, 1)])) == 0
    assert rp.duplicate_action_ids(None) == 0


def test_render_pbp_score_shows_action_id_checks_with_expected() -> None:
    res = rp.pbp_score_check(LOG, pbp([("g1", 1, 4, "100", "90")]))
    text = rp.render_pbp_score(res, 0, [], ["gBad"], 3)
    assert "Games whose period decreases when ordered by action_id: 1 (expected 0)" in text
    assert "gBad" in text
    assert "Duplicate (game_id, action_id) pairs: 3 (expected 0)" in text
    assert "action_number is not chronological: 0" in text


def test_pbp_score_check_no_data() -> None:
    assert rp.pbp_score_check(LOG, None).checked == 0
    assert "no data" in rp.render_pbp_score(rp.pbp_score_check(LOG, None), 0)


def test_shared_clock_rows_counts_rows_that_share_a_clock_within_a_game() -> None:
    p = pd.DataFrame(
        {
            "game_id": ["g1", "g1", "g1", "g1", "g2", "g2", "g2"],
            "period": [1, 1, 1, 2, 1, 1, 1],
            "clock": [
                "PT11M00.00S",
                "PT11M00.00S",
                "PT10M00.00S",
                "PT10M00.00S",
                "PT11M00.00S",
                "PT11M00.00S",
                "PT10M00.00S",
            ],  # fmt: skip
        }
    )
    # Only g1 p1 11:00 (2 rows) and g2 p1 11:00 (2 rows) share a key. The four 10:00 rows
    # pair with each other only if game_id (g1 p1 and g2 p1) or period (g1 p1 and g1 p2)
    # is dropped from the key, so a count of 4 pins both key columns.
    assert rp.shared_clock_rows(p) == 4
    assert rp.shared_clock_rows(None) == 0
    assert rp.shared_clock_rows(p.iloc[0:0]) == 0


def test_render_non_chronological_states_the_shared_clock_count() -> None:
    text = rp.render_non_chronological([], 321_941)
    assert "321,941 rows share a (game, period, clock) with another row" in text
    zero = rp.render_non_chronological([], 0)
    assert "No rows share a (game, period, clock) with another row" in zero
    assert "321,941" not in zero


def test_main_rejects_season_with_wrong_suffix(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    argv = [
        "--season", "2023-99", "--raw-dir", str(tmp_path / "raw"),
        "--processed-dir", str(tmp_path / "proc"), "--db", str(tmp_path / "t.duckdb"),
        "--fetch-log", str(tmp_path / "log.jsonl"), "--coach-csv", str(tmp_path / "c.csv"),
        "--out-dir", str(tmp_path / "out"),
    ]  # fmt: skip
    with pytest.raises(SystemExit) as exc:
        rp.main(argv)
    assert exc.value.code == 2
    assert "suffix must be 24" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def plant_view(proc: Path, table: str, df: pd.DataFrame) -> None:
    """Write ``df`` as this season's parquet under ``proc/raw/<table>``, as the store does."""
    root = proc / "raw" / table / f"season={SEASON}"
    root.mkdir(parents=True)
    df.to_parquet(root / "data.parquet")


def test_build_report_wires_shared_clock_count_and_order_checks(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    plant_view(
        proc,
        "leaguegamelog__t",
        gamelog([("g1", 1, "BOS", "BOS vs. NYK", 100), ("g2", 2, "MIA", "MIA vs. BOS", 90)]).assign(
            game_date=["2024-01-01", "2024-01-02"]
        ),
    )
    # g1: action_number orders the period 1, 2, 1, so the game fails the action_number check,
    # while action_id orders it 1, 1, 2 and passes. g1 p1 11:00 pairs twice, g2 p1 11:00 pairs
    # twice: 4 shared-clock rows.
    plant_view(
        proc,
        "playbyplayv3__playbyplay",
        pd.DataFrame(
            {
                "game_id": ["g1", "g1", "g1", "g2", "g2"],
                "action_id": [1, 2, 3, 1, 2],
                "action_number": [1, 3, 2, 1, 2],
                "period": [1, 1, 2, 1, 1],
                "clock": ["PT11M00.00S", "PT11M00.00S", "PT12M00.00S"] + ["PT11M00.00S"] * 2,
                "score_home": ["0"] * 5,
                "score_away": ["0"] * 5,
            }
        ),
    )
    csv = tmp_path / "c.csv"
    csv.write_text(HEADER)
    con = connect(tmp_path / "t.duckdb", proc)
    text = rp.build_report(
        SEASON,
        cache=RawCache(tmp_path / "raw"),
        con=con,
        fetch_log=tmp_path / "none.jsonl",
        coach_csv=csv,
        now=NOW,
    )
    assert "4 rows share a (game, period, clock) with another row" in text
    assert "Games where action_number is not chronological: 1" in text
    assert "Games whose period decreases when ordered by action_id: 0 (expected 0)" in text


# ---------------------------------------------------------------- rotation


def rot(game: str, team: int, stints: list[tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": game,
            "team_id": team,
            "person_id": range(len(stints)),
            "in_time_real": [s[0] for s in stints],
            "out_time_real": [s[1] for s in stints],
        }
    )


def test_rotation_check_pass_fail_and_ot() -> None:
    full = [(0.0, 28800.0)] * 5  # 5 players x 2880 s
    ot = [(0.0, 31800.0)] * 5  # 5 x 3180 s (one OT)
    short = [(0.0, 28800.0)] * 4 + [(0.0, 28000.0)]  # 80 s short
    r = pd.concat([rot("g1", 1, full), rot("g1", 2, short), rot("g2", 1, ot), rot("g3", 1, full)])
    p = pbp([("g1", 1, 4, "0", "0"), ("g2", 1, 5, "0", "0")])  # g3 has no PBP
    res = rp.rotation_check(r, p)
    assert res.checked == 4 and res.passing == 3
    assert len(res.failures) == 1
    f = res.failures[0]
    assert (f["game_id"], f["team_id"]) == ("g1", 2)
    assert f["expected_s"] == 14400.0 and f["actual_s"] == 14320.0
    assert res.no_pbp_games == ["g3"]
    # without the OT period count g2 would fail
    r2 = rp.rotation_check(rot("g2", 1, ot), pbp([("g2", 1, 4, "0", "0")]))
    assert r2.passing == 0
    assert rp.expected_game_seconds(6) == 2880 + 600


def test_rotation_tolerance_is_five_seconds() -> None:
    p = pbp([("g1", 1, 4, "0", "0")])
    ok = rot("g1", 1, [(0.0, 28800.0)] * 4 + [(0.0, 28750.0)])  # 5 s short
    bad = rot("g1", 1, [(0.0, 28800.0)] * 4 + [(0.0, 28749.0)])  # 5.1 s short
    assert rp.rotation_check(ok, p).passing == 1
    assert rp.rotation_check(bad, p).passing == 0


# ---------------------------------------------------------------- coaches


def test_coach_section_lists_problems_and_every_team() -> None:
    games = pd.DataFrame(
        {
            "season": SEASON,
            "team_id": [1, 1, 2, 2],
            "team_abbreviation": ["BOS", "BOS", "NYK", "NYK"],
            "game_id": ["g1", "g2", "g1", "g2"],
            "game_date": ["2023-10-24", "2023-10-26", "2023-10-24", "2023-10-26"],
        }
    )
    heads = pd.DataFrame({"season": SEASON, "team_id": [1, 2], "coach_name": ["A", "B"]})
    changes = pd.DataFrame(
        {
            "season": [SEASON],
            "team_abbreviation": ["NYK"],
            "change_date": [pd.Timestamp("2023-10-25")],
            "date_kind": ["first_game"],
            "date_confidence": ["exact"],
            "outgoing_coach": ["Z"],
            "incoming_coach": ["Q"],  # != roster head B -> problem
            "notes": [""],
        }
    )
    text = rp.render_coaches(changes, games, heads)
    assert "final incoming coach" in text
    assert text.count("| BOS ") == 1 and text.count("| NYK ") == 2
    assert "coach_changes.csv" in text and "roster" in text
    clean = rp.render_coaches(changes.iloc[0:0], games, heads)
    assert "Problems: none" in clean


def test_coach_section_starts_with_caveat_note() -> None:
    games = pd.DataFrame(
        {
            "season": SEASON,
            "team_id": [1],
            "team_abbreviation": ["BOS"],
            "game_id": ["g1"],
            "game_date": ["2023-10-24"],
        }
    )
    text = rp.render_coaches(
        pd.DataFrame(
            columns=[
                "season",
                "team_abbreviation",
                "change_date",
                "date_kind",
                "date_confidence",
                "outgoing_coach",
                "incoming_coach",
                "notes",
            ]  # fmt: skip
        ).astype({"change_date": "datetime64[ns]"}),
        games,
        pd.DataFrame({"season": SEASON, "team_id": [1], "coach_name": ["A"]}),
    )
    first = text.split("\n\n")[0].lower()
    assert "compiled from recall" in first and "unverified" in first
    assert "snapshot" in first and "fetch time" in first
    assert "may name the wrong coach" in first


def test_coach_section_date_confidence_column() -> None:
    games = pd.DataFrame(
        {
            "season": SEASON,
            "team_id": [1] * 4 + [2] * 4,
            "team_abbreviation": ["BOS"] * 4 + ["NYK"] * 4,
            "game_id": [f"g{i}" for i in range(1, 5)] * 2,
            "game_date": ["2023-10-24", "2023-10-26", "2023-10-28", "2023-10-30"] * 2,
        }
    )
    heads = pd.DataFrame({"season": SEASON, "team_id": [1, 2], "coach_name": ["A", "Q"]})
    changes = pd.DataFrame(
        {
            "season": [SEASON] * 2,
            "team_abbreviation": ["NYK"] * 2,
            "change_date": pd.to_datetime(["2023-10-25", "2023-10-29"]),
            "date_kind": ["announced", "first_game"],
            "date_confidence": ["exact", "approx"],
            "outgoing_coach": ["Z", "Y"],
            "incoming_coach": ["Y", "Q"],
            "notes": ["", ""],
        }
    )
    text = rp.render_coaches(changes, games, heads)
    assert "date_confidence" in text
    rows = {
        (cells[0], cells[1]): cells
        for line in text.splitlines()
        if line.startswith("| ")
        and len(cells := [c.strip() for c in line.strip("|").split("|")]) == 7
    }
    # columns: team, segment, coach, dates, n_games, source, date_confidence
    assert rows[("BOS", "0")][6] == "-"  # roster-sourced
    assert rows[("NYK", "0")][6] == "-"  # first segment of a CSV season
    assert rows[("NYK", "1")][6] == "exact"
    assert rows[("NYK", "2")][6] == "approx"


def test_known_gaps_cover_final_review_items() -> None:
    gaps = rp.KNOWN_GAPS
    assert "Transition, Cut, OffRebound and Misc" in gaps
    assert "re-made on every rerun" in gaps
    assert "GameRotation is corrupt" in gaps and "out < in" in gaps
    assert "1,396" in gaps and "`002`" in gaps
    assert "fetch-time snapshot" in gaps


def test_coach_section_no_game_log() -> None:
    assert "no data" in rp.render_coaches(pd.DataFrame(), None, pd.DataFrame())


# ---------------------------------------------------------------- play types / views


def test_playtype_counts_and_missing_view() -> None:
    con = duckdb.connect()
    assert "no data" in rp.render_playtypes(rp.playtype_counts(con, SEASON))
    assert rp.read_view(con, "leaguegamelog__t", SEASON) is None
    assert "no data" in rp.render_row_counts(pd.DataFrame(columns=["table", "season", "rows"]))
    with pytest.raises(ValueError, match="invalid table"):
        rp.read_view(con, 'x"; drop', SEASON)


def test_playtype_counts_groups_rows(tmp_path: Path) -> None:
    root = tmp_path / "proc" / "raw" / "synergyplaytypes__p" / f"season={SEASON}"
    root.mkdir(parents=True)
    pd.DataFrame(
        {
            "type_grouping": ["Offensive"] * 3 + ["Defensive"],
            "play_type": ["Cut", "Cut", "Isolation", "Cut"],
        }
    ).to_parquet(root / "data.parquet")
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    counts = rp.playtype_counts(con, SEASON)
    assert counts is not None
    got = {(r.type_grouping, r.play_type): r.players for r in counts.itertuples()}
    assert got == {("Offensive", "Cut"): 2, ("Offensive", "Isolation"): 1, ("Defensive", "Cut"): 1}
    assert "fewer than 10 possessions" in rp.render_playtypes(counts)


# ---------------------------------------------------------------- end to end

FIXTURES = [
    "LeagueGameLog__T_2023-24",
    "CommonTeamRoster__2023-24_1610612749",
    "GameRotation__0022300062",
    "PlayByPlayV3__0022300062",
    "SynergyPlayTypes__OffRebound_P_2023-24_offensive",
]
SECTIONS = [
    "## 1. Header",
    "## 2. Row counts",
    "## 3. Request coverage per tier",
    "## 4. Fetch log summary",
    "## 5. Games",
    "## 6. PBP score check",
    "## 7. Rotation check",
    "## 8. Coach segments",
    "## 9. Play-type censoring",
    "## 10. Known gaps",
]


def test_main_writes_report_with_all_sections(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw, proc, out = tmp_path / "raw", tmp_path / "proc", tmp_path / "out" / "deep"
    cache = RawCache(raw)
    for name in FIXTURES:
        seed_fixture(cache, name)
    build_raw_tables(cache, proc)
    csv = tmp_path / "coach_changes.csv"
    csv.write_text(HEADER)
    log = tmp_path / "log.jsonl"
    write_log(log, [entry("failed", "2024-01-01T00:00:00", error="boom")])
    argv = [
        "--season", SEASON, "--raw-dir", str(raw), "--processed-dir", str(proc),
        "--db", str(tmp_path / "t.duckdb"), "--fetch-log", str(log),
        "--coach-csv", str(csv), "--out-dir", str(out),
    ]  # fmt: skip
    assert rp.main(argv) == 0
    path = out / f"phase1_{SEASON}.md"
    assert capsys.readouterr().out.strip() == str(path)
    text = path.read_text()
    positions = [text.index(s) for s in SECTIONS]
    assert positions == sorted(positions)
    assert "boom" in text and "synergyplaytypes__p" in text


def test_build_report_runs_on_empty_store(tmp_path: Path) -> None:
    cache = RawCache(tmp_path / "raw")
    con = connect(tmp_path / "t.duckdb", tmp_path / "proc")
    csv = tmp_path / "c.csv"
    csv.write_text(HEADER)
    text = rp.build_report(
        SEASON, cache=cache, con=con, fetch_log=tmp_path / "none.jsonl", coach_csv=csv, now=NOW
    )
    assert "2024-05-01" in text
    for s in SECTIONS:
        assert s in text
    assert text.count("no data") >= 5
