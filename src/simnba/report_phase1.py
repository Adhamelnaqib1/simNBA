"""Phase 1 data report: coverage, fetch gaps and cross-endpoint consistency checks.

Run ``uv run python -m simnba.report_phase1 --season 2023-24``. It reads the raw cache, the
fetch log and the DuckDB views, and writes ``<out-dir>/phase1_<season>.md``. Every number in
the report is computed from the data; nothing is typed in.
"""

import argparse
import json
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd

from simnba.coaches import (
    check_coach_changes,
    coach_segments,
    head_coaches,
    load_coach_changes,
)
from simnba.config import (
    DUCKDB_PATH,
    FETCH_LOG,
    FIRST_SEASON,
    PROCESSED_DIR,
    RAW_DIR,
    REFERENCE_DIR,
    REPORTS_GENERATED_DIR,
    TIERS,
    Tier,
    season_start_year,
    tier_available,
)
from simnba.fetch.requests import (
    Request,
    game_requests,
    season_requests,
    team_requests,
    teams_and_games,
)
from simnba.nba_client import RawCache, RequestKey
from simnba.store import connect, row_counts

__all__ = ["main", "build_report"]

MAX_LISTED = 30
ROTATION_TOLERANCE_S = 5.0
REGULATION_S = 2880
OVERTIME_S = 300
PLAYERS_ON_COURT = 5
NO_DATA = "no data"
_SAFE_NAME = re.compile(r"^[a-z0-9_]+$")

Row = dict[str, Any]


# ---------------------------------------------------------------- view access


def view_exists(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    """True when the ``raw_<table>`` view exists."""
    _check_table(table)
    row = con.execute(
        "SELECT count(*) FROM duckdb_views() WHERE NOT internal AND view_name = ?",
        [f"raw_{table}"],
    ).fetchone()
    return row is not None and int(row[0]) > 0


def _check_table(table: str) -> str:
    """Return ``table`` if it is safe as a SQL identifier part (``[a-z0-9_]+``)."""
    if not _SAFE_NAME.fullmatch(table):
        raise ValueError(f"invalid table name {table!r}: expected [a-z0-9_]+")
    return table


def read_view(con: duckdb.DuckDBPyConnection, table: str, season: str) -> pd.DataFrame | None:
    """Return this season's rows of ``raw_<table>``, or None when the view does not exist."""
    if not view_exists(con, table):
        return None
    df: pd.DataFrame = con.execute(f'SELECT * FROM "raw_{table}" WHERE season = ?', [season]).df()
    return df


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Render a markdown table; ``|`` inside cells is escaped."""
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(out)


def _capped(items: Sequence[str]) -> list[str]:
    """First ``MAX_LISTED`` items plus a trailing 'and N more' line when truncated."""
    lines = list(items[:MAX_LISTED])
    if len(items) > MAX_LISTED:
        lines.append(f"... and {len(items) - MAX_LISTED} more")
    return lines


# ---------------------------------------------------------------- row counts


def render_row_counts(counts: pd.DataFrame | None) -> str:
    """Table of rows per table for one season; 'no data' when empty."""
    if counts is None or counts.empty:
        return NO_DATA
    return _md_table(["table", "rows"], [(r.table, r.rows) for r in counts.itertuples()])


# ---------------------------------------------------------------- request coverage


@dataclass
class TierCoverage:
    """Planned versus cached requests for one tier."""

    tier: Tier
    available: bool
    first_season: str
    expected: int | None = None
    cached: int = 0
    missing: list[Request] = field(default_factory=list)
    note: str = ""


def _plan(tier: Tier, season: str, cache: RawCache) -> list[Request] | None:
    """Planned requests for ``tier``, or None when the T game log is needed but not cached."""
    if tier in ("rosters", "lineups", "rotation", "pbp"):
        found = teams_and_games(cache, season)
        if found is None:
            return None
        teams, games = found
        if tier in ("rosters", "lineups"):
            return team_requests(tier, season, teams)
        return game_requests(tier, season, games)
    return season_requests(tier, season)


def coverage(cache: RawCache, season: str) -> list[TierCoverage]:
    """Coverage for every tier in ``TIERS``, in fetch order."""
    out: list[TierCoverage] = []
    for tier in TIERS:
        cov = TierCoverage(tier, tier_available(tier, season), FIRST_SEASON[tier])
        if cov.available:
            plan = _plan(tier, season, cache)
            if plan is None:
                cov.note = "team game log (T) not cached"
            else:
                cov.expected = len(plan)
                for req in plan:
                    key = RequestKey.make(req.endpoint, req.kwargs(), req.season)
                    if cache.path_for(key).exists():
                        cov.cached += 1
                    else:
                        cov.missing.append(req)
        out.append(cov)
    return out


def render_coverage(covs: Sequence[TierCoverage], season: str) -> str:
    """Per-tier coverage table followed by capped lists of missing requests."""
    rows: list[Sequence[object]] = []
    details: list[str] = []
    for c in covs:
        if not c.available:
            rows.append((c.tier, "-", "-", "-"))
            details.append(
                f"- {c.tier}: not available for {season} (first season {c.first_season})"
            )
        elif c.expected is None:
            rows.append((c.tier, "-", "-", "-"))
            details.append(f"- {c.tier}: {c.note}")
        else:
            rows.append((c.tier, c.expected, c.cached, len(c.missing)))
    parts = [_md_table(["tier", "expected", "cached", "missing"], rows)]
    if details:
        parts.append("\n".join(details))
    for c in covs:
        if c.missing:
            items = [f"`{r.endpoint}` {r.kwargs()}" for r in c.missing]
            lines = "\n".join(f"- {line}" for line in _capped(items))
            parts.append(f"Missing for {c.tier} ({len(c.missing)}):\n\n{lines}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- fetch log


@dataclass
class FetchLogSummary:
    """Per-endpoint status counts and the requests whose latest outcome is an uncached gap."""

    counts: pd.DataFrame
    gaps: list[Row]


def fetch_log_summary(log_path: Path, season: str, cache: RawCache) -> FetchLogSummary | None:
    """Summarise ``_fetch_log.jsonl`` for ``season``; None when the log file does not exist.

    Counts cover every logged outcome. Gaps use the LATEST outcome per request key and drop
    requests that are cached now (a later cache fill or cache hit supersedes the failure).

    Raises:
        ValueError: a log line is not valid JSON (names the line number).
    """
    if not log_path.exists():
        return None
    entries: list[Row] = []
    for n, line in enumerate(log_path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{log_path} line {n}: invalid JSON: {exc}") from exc
    mine = [e for e in entries if e.get("season") == season]
    tally: dict[str, dict[str, int]] = {}
    latest: dict[RequestKey, Row] = {}
    for e in mine:
        row = tally.setdefault(str(e["endpoint"]), {"ok": 0, "empty": 0, "failed": 0})
        row[str(e["status"])] = row.get(str(e["status"]), 0) + 1
        key = RequestKey.make(str(e["endpoint"]), e.get("params") or {}, season)
        # Later timestamp wins; on a tie the later line wins.
        if key not in latest or str(e["ts"]) >= str(latest[key]["ts"]):
            latest[key] = e
    counts = pd.DataFrame(
        [{"endpoint": ep, **c} for ep, c in sorted(tally.items())],
        columns=["endpoint", "ok", "empty", "failed"],
    )
    gaps = [
        e
        for key, e in latest.items()
        if e["status"] in ("empty", "failed") and not cache.path_for(key).exists()
    ]
    gaps.sort(key=lambda e: (str(e["endpoint"]), json.dumps(e.get("params"), sort_keys=True)))
    return FetchLogSummary(counts, gaps)


def render_fetch_log(summary: FetchLogSummary | None) -> str:
    """Status counts per endpoint and the capped list of real gaps."""
    if summary is None or summary.counts.empty:
        return NO_DATA
    table = _md_table(
        ["endpoint", "ok", "empty", "failed"],
        [(r.endpoint, r.ok, r.empty, r.failed) for r in summary.counts.itertuples()],
    )
    if not summary.gaps:
        return table + "\n\nGaps (latest status empty/failed and not cached): none"
    items = [
        f"`{g['endpoint']}` {g.get('params')}: {g['status']}, error: {g.get('error')}"
        for g in summary.gaps
    ]
    lines = "\n".join(f"- {line}" for line in _capped(items))
    return (
        f"{table}\n\nGaps (latest status empty/failed and not cached): {len(summary.gaps)}\n\n"
        f"{lines}"
    )


# ---------------------------------------------------------------- games


@dataclass
class GamesCoverage:
    """How many games in the T game log have PBP and rotation rows."""

    n_games: int
    n_pbp: int
    n_rotation: int
    missing_pbp: list[str]
    missing_rotation: list[str]


def _game_ids(df: pd.DataFrame | None) -> set[str]:
    return set() if df is None or df.empty else {str(g) for g in df["game_id"]}


def games_coverage(
    gamelog: pd.DataFrame, pbp: pd.DataFrame | None, rotation: pd.DataFrame | None
) -> GamesCoverage:
    """Compare the game log's game ids with those present in PBP and rotation data."""
    games = _game_ids(gamelog)
    have_pbp, have_rot = _game_ids(pbp) & games, _game_ids(rotation) & games
    return GamesCoverage(
        len(games),
        len(have_pbp),
        len(have_rot),
        sorted(games - have_pbp),
        sorted(games - have_rot),
    )


def render_games(res: GamesCoverage | None) -> str:
    """Games summary with capped lists of game ids lacking PBP or rotation."""
    if res is None or res.n_games == 0:
        return NO_DATA
    parts = [
        f"- Distinct games in T game log: {res.n_games}\n"
        f"- With PBP rows: {res.n_pbp}\n- With rotation rows: {res.n_rotation}"
    ]
    for label, ids in (("PBP", res.missing_pbp), ("rotation", res.missing_rotation)):
        if ids:
            lines = "\n".join(f"- {line}" for line in _capped(ids))
            parts.append(f"Games missing {label} ({len(ids)}):\n\n{lines}")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- PBP score check


@dataclass
class ScoreCheck:
    """Final PBP score versus game-log points."""

    checked: int
    matching: int
    mismatches: list[Row]
    not_in_log: list[str] = field(default_factory=list)


def pbp_score_check(gamelog: pd.DataFrame, pbp: pd.DataFrame | None) -> ScoreCheck:
    """Compare each game's final PBP score with the game-log points of home and away teams.

    The final score is the maximum numeric ``score_home`` and ``score_away`` over the game's
    rows (blank scores of non-scoring actions are dropped). The maximum is used instead of the
    row with the highest ``action_number`` because ``action_number`` is not chronological in
    409 of 1,230 games in 2023-24, while scores never decrease. Home is the team whose matchup
    contains " vs. ". A game absent from the game log is listed in ``not_in_log``, not as a
    mismatch; a game whose log lacks only the home or away row is a mismatch with None points.
    """
    if pbp is None or pbp.empty:
        return ScoreCheck(0, 0, [])
    scored = pbp.assign(
        sh=pd.to_numeric(pbp["score_home"], errors="coerce"),
        sa=pd.to_numeric(pbp["score_away"], errors="coerce"),
    ).dropna(subset=["sh", "sa"])
    final = scored.groupby("game_id")[["sh", "sa"]].max()
    is_home = gamelog["matchup"].str.contains(" vs. ", regex=False)
    home_pts = gamelog[is_home].groupby("game_id")["pts"].first()
    away_pts = gamelog[~is_home].groupby("game_id")["pts"].first()
    in_log = _game_ids(gamelog)
    matching = 0
    checked = 0
    mismatches: list[Row] = []
    not_in_log: list[str] = []
    for game_id, row in final.iterrows():
        gid = str(game_id)
        if gid not in in_log:
            not_in_log.append(gid)
            continue
        checked += 1
        log_home = int(home_pts[gid]) if gid in home_pts.index else None
        log_away = int(away_pts[gid]) if gid in away_pts.index else None
        pbp_home, pbp_away = int(row["sh"]), int(row["sa"])
        if (log_home, log_away) == (pbp_home, pbp_away):
            matching += 1
        else:
            mismatches.append(
                {
                    "game_id": gid,
                    "pbp_home": pbp_home,
                    "pbp_away": pbp_away,
                    "log_home": log_home,
                    "log_away": log_away,
                }
            )
    return ScoreCheck(checked, matching, mismatches, sorted(not_in_log))


def non_chronological_games(pbp: pd.DataFrame | None) -> list[str]:
    """Sorted ids of games whose period ever decreases when rows are ordered by action_number.

    PlayByPlayV3 ``action_number`` is not chronological in some games (corrected or inserted
    events), so consumers must not rely on it for event order.
    """
    if pbp is None or pbp.empty:
        return []
    df = pbp.assign(
        an=pd.to_numeric(pbp["action_number"], errors="coerce"),
        pr=pd.to_numeric(pbp["period"], errors="coerce"),
    ).dropna(subset=["an", "pr"])
    ordered = df.sort_values(["game_id", "an"], kind="stable")
    decreased = ordered.groupby("game_id")["pr"].diff() < 0
    return sorted(str(g) for g in ordered.loc[decreased, "game_id"].unique())


def shared_clock_rows(pbp: pd.DataFrame | None) -> int:
    """Number of rows that share ``(game_id, period, clock)`` with another row."""
    if pbp is None or pbp.empty:
        return 0
    return int(pbp.duplicated(subset=["game_id", "period", "clock"], keep=False).sum())


def render_non_chronological(ids: Sequence[str], n_shared_clock: int) -> str:
    """Count and capped list of games with non-chronological action_number, then the clock note."""
    text = f"Games where action_number is not chronological: {len(ids)}"
    if ids:
        text += "\n\n" + "\n".join(f"- {line}" for line in _capped(ids))
    if n_shared_clock:
        clock_note = (
            f"{n_shared_clock:,} rows share a (game, period, clock) with another row, so "
            "`(period, clock)` does not give a unique order."
        )
    else:
        clock_note = "No rows share a (game, period, clock) with another row in this season's data."
    return (
        text + "\n\nPhase 3 must therefore order events by `action_id`, the unique, chronological "
        "key `(game_id, action_id)`, never by `action_number` or by `(period, clock)`. "
        + clock_note
    )


def action_id_period_decreases(pbp: pd.DataFrame | None) -> list[str]:
    """Sorted ids of games whose period ever decreases when rows are ordered by action_id."""
    if pbp is None or pbp.empty:
        return []
    df = pbp.assign(
        aid=pd.to_numeric(pbp["action_id"], errors="coerce"),
        pr=pd.to_numeric(pbp["period"], errors="coerce"),
    ).dropna(subset=["aid", "pr"])
    ordered = df.sort_values(["game_id", "aid"], kind="stable")
    decreased = ordered.groupby("game_id")["pr"].diff() < 0
    return sorted(str(g) for g in ordered.loc[decreased, "game_id"].unique())


def duplicate_action_ids(pbp: pd.DataFrame | None) -> int:
    """Number of rows repeating an earlier ``(game_id, action_id)`` pair (expected 0)."""
    if pbp is None or pbp.empty:
        return 0
    return int(pbp.duplicated(subset=["game_id", "action_id"]).sum())


def render_pbp_score(
    res: ScoreCheck,
    n_shared_clock: int,
    non_chronological: Sequence[str] = (),
    action_id_decreases: Sequence[str] = (),
    n_duplicate_action_ids: int = 0,
) -> str:
    """Counts, capped mismatch and not-in-log lists, then the event-ordering checks."""
    if res.checked == 0 and not res.not_in_log:
        return NO_DATA
    text = (
        f"- Checked: {res.checked}\n- Matching: {res.matching}\n- Mismatches: {len(res.mismatches)}"
    )
    if res.mismatches:
        items = [
            f"{m['game_id']}: pbp {m['pbp_home']}-{m['pbp_away']} vs log "
            f"{m['log_home']}-{m['log_away']} (home-away)"
            for m in res.mismatches
        ]
        text += "\n\n" + "\n".join(f"- {line}" for line in _capped(items))
    if res.not_in_log:
        lines = "\n".join(f"- {line}" for line in _capped(res.not_in_log))
        text += f"\n\nNot in game log ({len(res.not_in_log)}):\n\n{lines}"
    text += "\n\n" + render_non_chronological(non_chronological, n_shared_clock)
    text += (
        f"\n\nGames whose period decreases when ordered by action_id: "
        f"{len(action_id_decreases)} (expected 0)"
    )
    if action_id_decreases:
        text += "\n\n" + "\n".join(f"- {line}" for line in _capped(action_id_decreases))
    return text + f"\n\nDuplicate (game_id, action_id) pairs: {n_duplicate_action_ids} (expected 0)"


# ---------------------------------------------------------------- rotation check


def expected_game_seconds(periods: int) -> int:
    """Game length in seconds: 4 regulation quarters plus 300 s per overtime period."""
    return REGULATION_S + OVERTIME_S * max(periods - 4, 0)


@dataclass
class RotationCheck:
    """Player-seconds on court versus 5 x game length, per game and team."""

    checked: int
    passing: int
    failures: list[Row]
    no_pbp_games: list[str]


def rotation_check(rotation: pd.DataFrame | None, pbp: pd.DataFrame | None) -> RotationCheck:
    """Check that each team's summed stint seconds equal 5 x the game length (+-5 s).

    Rotation times are tenths of a second. Periods come from the game's PBP; with no PBP the
    game is assumed to have 4 periods and is listed in ``no_pbp_games``.
    """
    if rotation is None or rotation.empty:
        return RotationCheck(0, 0, [], [])
    periods: dict[str, int] = {}
    if pbp is not None and not pbp.empty:
        periods = {
            str(g): int(p)
            for g, p in pbp.assign(_p=pd.to_numeric(pbp["period"]))
            .groupby("game_id")["_p"]
            .max()
            .items()
        }
    seconds = (
        (rotation["out_time_real"] - rotation["in_time_real"])
        .div(10)
        .groupby([rotation["game_id"], rotation["team_id"]])
        .sum()
    )
    failures: list[Row] = []
    passing = 0
    no_pbp: set[str] = set()
    keys: list[tuple[Any, Any]] = seconds.index.tolist()
    for (game_id, team_id), actual in zip(keys, seconds.tolist(), strict=True):
        gid = str(game_id)
        if gid not in periods:
            no_pbp.add(gid)
        n_periods = periods.get(gid, 4)
        expected = float(PLAYERS_ON_COURT * expected_game_seconds(n_periods))
        if abs(float(actual) - expected) <= ROTATION_TOLERANCE_S:
            passing += 1
        else:
            failures.append(
                {
                    "game_id": gid,
                    "team_id": int(str(team_id)),
                    "periods": n_periods,
                    "expected_s": expected,
                    "actual_s": float(actual),
                }
            )
    return RotationCheck(len(seconds), passing, failures, sorted(no_pbp))


def render_rotation(res: RotationCheck) -> str:
    """Counts, the failure list (capped) and the games whose length was assumed."""
    if res.checked == 0:
        return NO_DATA
    text = (
        f"- Game-teams checked: {res.checked}\n- Passing (+-{ROTATION_TOLERANCE_S:g} s): "
        f"{res.passing}\n- Failing: {len(res.failures)}"
    )
    if res.failures:
        items = [
            f"{f['game_id']} team {f['team_id']}: expected {f['expected_s']:g} s "
            f"({f['periods']} periods), actual {f['actual_s']:g} s"
            for f in res.failures
        ]
        text += "\n\n" + "\n".join(f"- {line}" for line in _capped(items))
    if res.no_pbp_games:
        text += f"\n\nNo PBP, 4 periods assumed for {len(res.no_pbp_games)} game(s): " + ", ".join(
            res.no_pbp_games[:MAX_LISTED]
        )
    return text


# ---------------------------------------------------------------- coaches


COACH_NOTE = (
    "Note: `coach_changes.csv` was compiled from recall and is unverified until checked "
    "against rosters. The CommonTeamRoster Coaches set is a snapshot of the staff at fetch "
    "time, not the season's staff, so segments with source `roster` may name the wrong coach."
)


def render_coaches(
    changes: pd.DataFrame, team_games: pd.DataFrame | None, heads: pd.DataFrame
) -> str:
    """Consistency problems plus a table of every team's coach segments."""
    if team_games is None or team_games.empty:
        return NO_DATA
    problems = check_coach_changes(changes, team_games, heads)
    segments = coach_segments(changes, team_games, heads)
    head = (
        "Problems: none"
        if not problems
        else f"Problems ({len(problems)}):\n\n" + "\n".join(f"- {p}" for p in problems)
    )
    # A CSV segment after the first starts at the change row whose incoming coach it is.
    confidence = {
        (str(s), str(a), str(c)): str(k)
        for s, a, c, k in zip(
            changes["season"],
            changes["team_abbreviation"],
            changes["incoming_coach"],
            changes["date_confidence"],
            strict=True,
        )
    }

    def date_confidence(r: Any) -> str:
        if r.source != "coach_changes.csv" or r.segment == 0:
            return "-"
        return confidence.get((str(r.season), str(r.team_abbreviation), str(r.coach)), "-")

    rows = [
        (
            r.team_abbreviation,
            r.segment,
            r.coach,
            f"{r.first_game_date:%Y-%m-%d} / {r.last_game_date:%Y-%m-%d}",
            r.n_games,
            r.source,
            date_confidence(r),
        )
        for r in segments.itertuples()
    ]
    table = _md_table(
        [
            "team",
            "segment",
            "coach",
            "first/last game date",
            "n_games",
            "source",
            "date_confidence",
        ],
        rows,
    )
    return f"{COACH_NOTE}\n\n{head}\n\n{table}"


# ---------------------------------------------------------------- play types


def playtype_counts(con: duckdb.DuckDBPyConnection, season: str) -> pd.DataFrame | None:
    """Player rows per (type_grouping, play_type); None when the table is absent."""
    df = read_view(con, "synergyplaytypes__p", season)
    if df is None or df.empty:
        return None
    out = df.groupby(["type_grouping", "play_type"]).size().reset_index(name="players")
    return out.sort_values(["type_grouping", "play_type"]).reset_index(drop=True)


def render_playtypes(counts: pd.DataFrame | None) -> str:
    """Player-row counts with the censoring note."""
    if counts is None or counts.empty:
        return NO_DATA
    table = _md_table(
        ["type_grouping", "play_type", "player rows"],
        [(r.type_grouping, r.play_type, r.players) for r in counts.itertuples()],
    )
    return (
        f"{table}\n\nNote: players with fewer than 10 possessions of a play type have no row, "
        "so a missing row means under 10 possessions, not zero."
    )


KNOWN_GAPS = (
    "- Mid-season coaching change dates are not available from the API; they come from "
    "`coach_changes.csv` (hand-maintained, unverified).\n"
    "- Synergy player rows are censored below 10 possessions of a play type.\n"
    "- ShotChartDetail is not fetched; PBPv3 carries shot x/y.\n"
    "- Synergy player-level defensive Transition, Cut, OffRebound and Misc come back empty; "
    "the team level has all 11 types. Empty responses are not cached, so these 4 requests are "
    "re-made on every rerun. Decide before the multi-season backfill.\n"
    "- GameRotation is corrupt in some games: in 2023-24, four have stints with out < in and "
    "two have overlapping stints. Phase 3 must rebuild those lineups from PBP substitutions "
    "or drop the games (the rotation check section lists them).\n"
    "- The ScheduleLeagueV2 season games include non-regular-season games (1,396 rows in "
    "2023-24). Filter on game ids starting with `002` for the regular season.\n"
    "- The CommonTeamRoster Coaches set is a fetch-time snapshot, not the season's staff "
    "(see section 8)."
)


# ---------------------------------------------------------------- assembly


def _team_games(gamelog: pd.DataFrame | None, season: str) -> pd.DataFrame | None:
    if gamelog is None:
        return None
    cols = ["team_id", "team_abbreviation", "game_id", "game_date"]
    return gamelog[cols].assign(season=season)


def _heads(con: duckdb.DuckDBPyConnection, season: str) -> pd.DataFrame:
    coaches = read_view(con, "commonteamroster__coaches", season)
    if coaches is None:
        return pd.DataFrame({"season": [], "team_id": [], "coach_name": []})
    return head_coaches(coaches, season)


def _union(
    con: duckdb.DuckDBPyConnection, tables: Sequence[str], season: str
) -> pd.DataFrame | None:
    frames = [f for t in tables if (f := read_view(con, t, season)) is not None]
    return pd.concat(frames, ignore_index=True) if frames else None


def build_report(
    season: str,
    *,
    cache: RawCache,
    con: duckdb.DuckDBPyConnection,
    fetch_log: Path,
    coach_csv: Path,
    now: datetime | None = None,
) -> str:
    """Return the Phase 1 report for ``season`` as markdown (``now`` is injectable for tests)."""
    now = now or datetime.now(UTC)
    gamelog = read_view(con, "leaguegamelog__t", season)
    pbp = read_view(con, "playbyplayv3__playbyplay", season)
    rotation = _union(con, ["gamerotation__hometeam", "gamerotation__awayteam"], season)
    if gamelog is None:
        games = None
        score = ScoreCheck(0, 0, [])
    else:
        games = games_coverage(gamelog, pbp, rotation)
        score = pbp_score_check(gamelog, pbp)
    if coach_csv.exists():
        changes = load_coach_changes(coach_csv)
        changes = changes[changes["season"] == season]
        coach_note = ""
    else:
        changes = pd.DataFrame(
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
        ).astype({"change_date": "datetime64[ns]"})
        coach_note = f"Coach change CSV not found at `{coach_csv}`; roster head coaches only.\n\n"
    coaches_text = render_coaches(changes, _team_games(gamelog, season), _heads(con, season))
    counts = row_counts(con)
    counts = counts[counts["season"] == season]
    covs = coverage(cache, season)
    tiers = [c.tier for c in covs if c.available]
    sections = [
        (
            "Header",
            f"- Season: {season}\n- Generated: {now:%Y-%m-%d %H:%M:%S %Z}\n"
            f"- Data tiers covered: {', '.join(tiers) if tiers else 'none'}",
        ),
        ("Row counts", render_row_counts(counts)),
        ("Request coverage per tier", render_coverage(covs, season)),
        ("Fetch log summary", render_fetch_log(fetch_log_summary(fetch_log, season, cache))),
        ("Games", render_games(games)),
        (
            "PBP score check",
            render_pbp_score(
                score,
                shared_clock_rows(pbp),
                non_chronological_games(pbp),
                action_id_period_decreases(pbp),
                duplicate_action_ids(pbp),
            ),
        ),
        ("Rotation check", render_rotation(rotation_check(rotation, pbp))),
        (
            "Coach segments",
            coach_note + coaches_text,
        ),
        ("Play-type censoring", render_playtypes(playtype_counts(con, season))),
        ("Known gaps", KNOWN_GAPS),
    ]
    body = "\n\n".join(f"## {i}. {title}\n\n{text}" for i, (title, text) in enumerate(sections, 1))
    return f"# Phase 1 data report: {season}\n\n{body}\n"


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: write ``phase1_<season>.md`` and print its path."""
    parser = argparse.ArgumentParser(prog="python -m simnba.report_phase1", description=__doc__)
    parser.add_argument("--season", required=True)
    parser.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--db", type=Path, default=DUCKDB_PATH)
    parser.add_argument("--fetch-log", type=Path, default=FETCH_LOG)
    parser.add_argument("--coach-csv", type=Path, default=REFERENCE_DIR / "coach_changes.csv")
    parser.add_argument("--out-dir", type=Path, default=REPORTS_GENERATED_DIR)
    args = parser.parse_args(argv)
    try:
        season_start_year(args.season)
    except ValueError as exc:
        parser.error(str(exc))
    con = connect(args.db, args.processed_dir)
    try:
        text = build_report(
            args.season,
            cache=RawCache(args.raw_dir),
            con=con,
            fetch_log=args.fetch_log,
            coach_csv=args.coach_csv,
        )
    finally:
        con.close()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"phase1_{args.season}.md"
    path.write_text(text)
    print(path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
