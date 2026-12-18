"""Head-coach segments: Basketball-Reference is the head-coach source.

BR's season coaches page lists each team's head coaches in tenure order with regular-season
games, wins and losses per coach. ``load_bref_coaches`` reads the cached pages and
``bref_segments`` lays those game counts over the team's date-ordered games (coach k takes the
next ``g_k`` games), giving segments with ``source = "basketball-reference"``. That
consecutive-order assumption fails for a coach who missed games mid-season, which
``reconcile_coaches`` catches by comparing game-log W-L with BR's record.

``data/reference/coach_changes.csv`` is maintained by hand from recall and is unverified.
``coach_segments`` still builds segments from it, and ``reconcile_coaches`` cross-checks it
against BR.

The CommonTeamRoster Coaches set is a snapshot of the staff at fetch time, not the season's
staff. For 2023-24 it lists BKN = Jordi Fernandez and PHX = Mike Budenholzer, both 2024-25
hires, and has no Head Coach row for LAL or DET. Segments whose source is ``roster`` are
therefore unverified.

A *segment* is one team's games under one coach within a season.
"""

import re
from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from simnba import bref_coaches
from simnba.nba_client import RawCache, RequestKey

DATE_KINDS = frozenset({"announced", "first_game"})
DATE_CONFIDENCES = frozenset({"exact", "approx"})
_SEASON_RE = re.compile(r"^\d{4}-\d{2}$")
_COACH_COLUMNS = ["outgoing_coach", "incoming_coach"]
_SEGMENT_COLUMNS = [
    "season",
    "team_id",
    "team_abbreviation",
    "segment",
    "coach",
    "first_game_id",
    "last_game_id",
    "first_game_date",
    "last_game_date",
    "n_games",
    "source",
]


class CoachDataError(ValueError):
    """The coach-change CSV contains invalid rows."""


def _norm(name: str) -> str:
    """Normalise a coach name for comparison (case and surrounding whitespace ignored)."""
    return name.strip().casefold()


def load_coach_changes(path: Path) -> pd.DataFrame:
    """Load and validate ``coach_changes.csv``.

    ``change_date`` is parsed to datetime64. Every invalid row is collected, so one failure
    reports all of them.

    Raises:
        CoachDataError: listing every bad row (CSV line number, team and reason).
    """
    # keep_default_na=False: an empty ``notes`` stays "" and a coach named "NA" is not NaN.
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    parsed = pd.to_datetime(df["change_date"], format="%Y-%m-%d", errors="coerce")
    problems: list[str] = []
    for pos, (_, row) in enumerate(df.iterrows()):
        reasons: list[str] = []
        if pd.isna(parsed.iloc[pos]):
            reasons.append(f"change_date {row['change_date']!r} is not YYYY-MM-DD")
        if row["date_kind"] not in DATE_KINDS:
            reasons.append(f"date_kind {row['date_kind']!r} not in {sorted(DATE_KINDS)}")
        if row["date_confidence"] not in DATE_CONFIDENCES:
            reasons.append(
                f"date_confidence {row['date_confidence']!r} not in {sorted(DATE_CONFIDENCES)}"
            )
        if not _SEASON_RE.match(row["season"]):
            reasons.append(f"season {row['season']!r} is not YYYY-YY")
        for col in _COACH_COLUMNS:
            if not row[col].strip():
                reasons.append(f"{col} is empty")
        if reasons:
            # +2: header is line 1 and ``pos`` is 0-based.
            line = pos + 2
            problems.append(
                f"line {line} ({row['season']} {row['team_abbreviation']}): " + "; ".join(reasons)
            )
    if problems:
        raise CoachDataError(f"{path}: {len(problems)} bad row(s):\n" + "\n".join(problems))
    df["change_date"] = parsed
    return df


def head_coaches(coaches_frame: pd.DataFrame, season: str) -> pd.DataFrame:
    """Head coach per team from snake-cased CommonTeamRoster ``Coaches`` rows.

    ``season`` is passed in ("2023-24") because the roster's own ``season`` column holds only
    the start year. Returns columns ``season``, ``team_id``, ``coach_name``.
    """
    heads = coaches_frame.loc[
        coaches_frame["coach_type"] == "Head Coach", ["team_id", "coach_name"]
    ]
    out = heads.reset_index(drop=True)
    out.insert(0, "season", season)
    return out


def _head_lookup(heads: pd.DataFrame) -> dict[tuple[str, int], str]:
    """Map (season, team_id) to the head coach's name."""
    return {
        (str(s), int(t)): str(c)
        for s, t, c in zip(heads["season"], heads["team_id"], heads["coach_name"], strict=True)
    }


def _start_index(dates: pd.Series, change_date: pd.Timestamp, kind: str) -> int:
    """Index (into the team's date-sorted games) where the incoming coach's segment starts."""
    # announced: coach first works the next game after the announcement day;
    # first_game: change_date is itself the incoming coach's first game.
    mask = dates > change_date if kind == "announced" else dates >= change_date
    hits = mask.to_numpy().nonzero()[0]
    return int(hits[0]) if len(hits) else len(dates)


def coach_segments(
    changes: pd.DataFrame, team_games: pd.DataFrame, heads: pd.DataFrame
) -> pd.DataFrame:
    """Split each team-season's games into per-coach segments.

    Changes are matched to games by (season, team_abbreviation) and applied in ``change_date``
    order. Segments with no games are dropped and the rest renumbered from 0. A team-season
    without change rows is one segment coached by its roster head coach ("unknown" if absent).
    """
    games = team_games.copy()
    games["_date"] = pd.to_datetime(games["game_date"])
    ordered_changes = changes.sort_values("change_date", kind="stable")
    head_lookup = _head_lookup(heads)
    rows: list[dict[str, object]] = []
    for (season, team_id, abbr), grp in games.groupby(
        ["season", "team_id", "team_abbreviation"], sort=True
    ):
        grp = grp.sort_values(["_date", "game_id"], kind="stable").reset_index(drop=True)
        ch = ordered_changes[
            (ordered_changes["season"] == season) & (ordered_changes["team_abbreviation"] == abbr)
        ]
        if ch.empty:
            coaches = [head_lookup.get((str(season), int(str(team_id))), "unknown")]
            starts = [0]
            source = "roster"
        else:
            coaches = [str(ch["outgoing_coach"].iloc[0])] + [
                str(c) for c in ch["incoming_coach"].tolist()
            ]
            starts = [0] + [
                _start_index(grp["_date"], pd.Timestamp(d), str(k))
                for d, k in zip(ch["change_date"].tolist(), ch["date_kind"].tolist(), strict=True)
            ]
            source = "coach_changes.csv"
        ends = starts[1:] + [len(grp)]
        seg_no = 0
        for coach, lo, hi in zip(coaches, starts, ends, strict=True):
            if hi <= lo:
                continue
            first, last = grp.iloc[lo], grp.iloc[hi - 1]
            rows.append(
                {
                    "season": season,
                    "team_id": int(str(team_id)),
                    "team_abbreviation": abbr,
                    "segment": seg_no,
                    "coach": coach,
                    "first_game_id": first["game_id"],
                    "last_game_id": last["game_id"],
                    "first_game_date": first["_date"],
                    "last_game_date": last["_date"],
                    "n_games": hi - lo,
                    "source": source,
                }
            )
            seg_no += 1
    return pd.DataFrame(rows, columns=_SEGMENT_COLUMNS)


def check_coach_changes(
    changes: pd.DataFrame, team_games: pd.DataFrame, heads: pd.DataFrame
) -> list[str]:
    """Return human-readable problems in the change table; empty when clean.

    Checks: team abbreviation exists in that season's games; each row's outgoing coach equals
    the previous row's incoming coach; the final incoming coach is the roster head coach (only
    when ``heads`` has that team-season); ``change_date`` lies within the team's game dates;
    every team-season in ``team_games`` has a head coach from the CSV or the roster.
    """
    games = team_games.assign(_date=pd.to_datetime(team_games["game_date"]))
    # (season, abbreviation) -> (team_id, first game date, last game date)
    team_info: dict[tuple[str, str], tuple[int, pd.Timestamp, pd.Timestamp]] = {}
    for (season, abbr), g in games.groupby(["season", "team_abbreviation"]):
        team_info[(str(season), str(abbr))] = (
            int(g["team_id"].iloc[0]),
            pd.Timestamp(g["_date"].min()),
            pd.Timestamp(g["_date"].max()),
        )
    head_lookup = _head_lookup(heads)
    problems: list[str] = []
    with_rows = set(zip(changes["season"].astype(str), changes["team_abbreviation"], strict=True))
    for (season, abbr), (team_id, _, _) in sorted(team_info.items()):
        if (season, abbr) not in with_rows and (season, team_id) not in head_lookup:
            problems.append(
                f"{season} {abbr}: no head coach "
                "(no coach_changes.csv rows and no roster Head Coach row)"
            )
    ordered = changes.sort_values("change_date", kind="stable")
    for (season, abbr), grp in ordered.groupby(["season", "team_abbreviation"], sort=True):
        key = (str(season), str(abbr))
        if key not in team_info:
            problems.append(f"{season} {abbr}: team not found in that season's team_games")
            continue
        team_id, first_date, last_date = team_info[key]
        dates = [pd.Timestamp(d) for d in grp["change_date"].tolist()]
        outgoing = [str(c) for c in grp["outgoing_coach"].tolist()]
        incoming = [str(c) for c in grp["incoming_coach"].tolist()]
        for k in range(1, len(dates)):
            if _norm(outgoing[k]) != _norm(incoming[k - 1]):
                problems.append(
                    f"{season} {abbr}: chain break on {dates[k]:%Y-%m-%d}: outgoing "
                    f"{outgoing[k]!r} != previous incoming {incoming[k - 1]!r}"
                )
        for d in dates:
            if not first_date <= d <= last_date:
                problems.append(
                    f"{season} {abbr}: change_date {d:%Y-%m-%d} outside games "
                    f"{first_date:%Y-%m-%d}..{last_date:%Y-%m-%d}"
                )
        roster = head_lookup.get((str(season), team_id))
        if roster is not None and _norm(incoming[-1]) != _norm(roster):
            problems.append(
                f"{season} {abbr}: final incoming coach {incoming[-1]!r} "
                f"!= roster head coach {roster!r}"
            )
    return problems


# ------------------------------------------------------------------ Basketball-Reference source
def load_bref_coaches(seasons: Sequence[str], cache_root: Path | None = None) -> pd.DataFrame:
    """Parse the cached BR coaches pages for ``seasons`` and map them to NBA teams.

    Reads the raw cache only, never the network. The cache key is built exactly as
    ``BrefClient.get`` builds it. Returns ``season, bref_team, coach, order, games, wins,
    losses, team_id, nba_abbreviation``.

    Raises:
        CoachDataError: naming every season whose page is not cached, or whose page or team
            mapping is invalid.
    """
    cache = RawCache(cache_root if cache_root is not None else bref_coaches.DEFAULT_CACHE_ROOT)
    frames: list[pd.DataFrame] = []
    missing: list[str] = []
    for season in seasons:
        params = {"url": bref_coaches.season_url(season)}
        envelope = cache.load(RequestKey.make(bref_coaches.ENDPOINT, params, season))
        if envelope is None:
            missing.append(season)
            continue
        response = envelope.get("response")
        html = response.get("html") if isinstance(response, dict) else None
        if not isinstance(html, str):
            raise CoachDataError(f"{season}: cached BR page has no response.html")
        try:
            frames.append(bref_coaches.to_nba_teams(bref_coaches.parse_coaches(html, season)))
        except ValueError as exc:
            raise CoachDataError(f"{season}: {exc}") from exc
    if missing:
        raise CoachDataError(f"BR coaches page not cached for season(s): {', '.join(missing)}")
    return pd.concat(frames, ignore_index=True)


def _assign_team_season(bref_rows: pd.DataFrame, grp: pd.DataFrame, label: str) -> pd.DataFrame:
    """Give each game of one team-season (date, game_id order) its BR coach and tenure order.

    Raises:
        CoachDataError: if BR's games sum differs from the team's game count.
    """
    coaches = bref_rows.sort_values("order", kind="stable")
    total = int(coaches["games"].sum())
    if total != len(grp):
        raise CoachDataError(f"{label}: BR coach games sum to {total}, team played {len(grp)}")
    out = grp.copy()
    out["coach"] = coaches["coach"].repeat(coaches["games"].tolist()).to_numpy()
    out["order"] = coaches["order"].repeat(coaches["games"].tolist()).to_numpy()
    return out


def _assign_games(bref: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """Assign every team-game its BR coach; raises CoachDataError on any inconsistency."""
    games = team_games.copy()
    games["_date"] = pd.to_datetime(games["game_date"])
    games = games.sort_values(["_date", "game_id"], kind="stable")
    abbr = {
        (str(s), int(t)): str(a)
        for s, t, a in zip(
            games["season"], games["team_id"], games["team_abbreviation"], strict=True
        )
    }
    bref_abbr = {
        (str(s), int(t)): str(a)
        for s, t, a in zip(bref["season"], bref["team_id"], bref["nba_abbreviation"], strict=True)
    }
    problems = [
        f"{s} {abbr[(s, t)]}: team has games but no BR coaches"
        for s, t in sorted(abbr.keys() - bref_abbr.keys())
    ] + [
        f"{s} {bref_abbr[(s, t)]}: BR team has no games"
        for s, t in sorted(bref_abbr.keys() - abbr.keys())
    ]
    if problems:
        raise CoachDataError("; ".join(problems))
    parts = [
        _assign_team_season(
            bref[(bref["season"] == season) & (bref["team_id"] == team_id)],
            grp,
            f"{season} {abbr[(str(season), int(str(team_id)))]}",
        )
        for (season, team_id), grp in games.groupby(["season", "team_id"], sort=True)
    ]
    return pd.concat(parts, ignore_index=True)


def bref_segments(bref: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame:
    """Per-coach segments from BR game counts laid over each team's date-ordered games.

    Within each (season, team_id) the games are sorted by ``game_date`` then ``game_id`` and
    the BR coaches, in tenure order, take consecutive blocks of ``games`` games. Coaches with
    0 games get no segment; segments are numbered from 0. Returns ``coach_segments``' columns
    with ``source = "basketball-reference"``.

    Raises:
        CoachDataError: if a team's BR games do not sum to its game count, a team with games
            is missing from BR, or a BR team has no games.
    """
    assigned = _assign_games(bref, team_games)
    rows: list[dict[str, object]] = []
    for (season, team_id), grp in assigned.groupby(["season", "team_id"], sort=True):
        for seg_no, (_, stint) in enumerate(grp.groupby("order", sort=True)):
            first, last = stint.iloc[0], stint.iloc[-1]
            rows.append(
                {
                    "season": season,
                    "team_id": int(str(team_id)),
                    "team_abbreviation": first["team_abbreviation"],
                    "segment": seg_no,
                    "coach": first["coach"],
                    "first_game_id": first["game_id"],
                    "last_game_id": last["game_id"],
                    "first_game_date": first["_date"],
                    "last_game_date": last["_date"],
                    "n_games": len(stint),
                    "source": bref_coaches.SOURCE,
                }
            )
    return pd.DataFrame(rows, columns=_SEGMENT_COLUMNS)


def _csv_counts(
    changes: pd.DataFrame, team_games: pd.DataFrame, season: str, abbr: str
) -> dict[str, int]:
    """Games per (normalised) coach implied by the CSV rows of one team-season."""
    rows = changes[(changes["season"] == season) & (changes["team_abbreviation"] == abbr)]
    games = team_games[(team_games["season"] == season) & (team_games["team_abbreviation"] == abbr)]
    heads = pd.DataFrame({"season": [], "team_id": [], "coach_name": []})
    seg = coach_segments(rows, games, heads)
    counts: dict[str, int] = {}
    for coach, n in zip(seg["coach"], seg["n_games"], strict=True):
        counts[_norm(str(coach))] = counts.get(_norm(str(coach)), 0) + int(n)
    return counts


def _reconcile_csv(
    bref: pd.DataFrame, changes: pd.DataFrame, team_games: pd.DataFrame
) -> list[str]:
    """Count mismatches, BR-only changes and orphan CSV rows."""
    problems: list[str] = []
    # CSV rows of seasons without a loaded BR page cannot be judged, so they are out of scope.
    bref_seasons = set(bref["season"].astype(str))
    csv_keys = sorted(
        {
            (s, a)
            for s, a in zip(
                changes["season"].astype(str), changes["team_abbreviation"], strict=True
            )
            if s in bref_seasons
        }
    )
    for season, abbr in csv_keys:
        br = bref[(bref["season"] == season) & (bref["nba_abbreviation"] == abbr)]
        rows = changes[(changes["season"] == season) & (changes["team_abbreviation"] == abbr)]
        br_names = {_norm(str(c)) for c in br["coach"]}
        label = f"{season} {abbr}"
        if len(br) <= 1:
            problems.append(f"{label}: orphan CSV row(s), BR lists {len(br)} coach(es)")
            continue
        unknown = [str(c) for c in rows["incoming_coach"] if _norm(str(c)) not in br_names]
        if unknown:
            problems.append(f"{label}: orphan CSV row, incoming coach {unknown} not in BR")
            continue
        counts = _csv_counts(changes, team_games, season, abbr)
        for coach, games in zip(
            br.sort_values("order")["coach"], br.sort_values("order")["games"], strict=True
        ):
            implied = counts.get(_norm(str(coach)), 0)
            if implied != int(games):
                problems.append(
                    f"{label}: count mismatch for {coach}: CSV {implied} games, BR {games}"
                )
    csv_set = set(csv_keys)
    per_team = bref.groupby(["season", "nba_abbreviation"], sort=True, as_index=False).agg(
        coach=("coach", "count")
    )
    for season, abbr, n in zip(
        per_team["season"], per_team["nba_abbreviation"], per_team["coach"], strict=True
    ):
        if n > 1 and (str(season), str(abbr)) not in csv_set:
            problems.append(
                f"{season} {abbr}: BR-only change; consecutive-order assumption unverified"
            )
    return problems


def _reconcile_wl(bref: pd.DataFrame, team_games: pd.DataFrame, wl: pd.DataFrame) -> list[str]:
    """Compare each coach's game-log W-L under consecutive order with BR's record."""
    problems: list[str] = []
    for (season, team_id), br in bref.groupby(["season", "team_id"], sort=True):
        grp = team_games[(team_games["season"] == season) & (team_games["team_id"] == team_id)]
        label = f"{season} {br['nba_abbreviation'].iloc[0]}"
        try:
            assigned = _assign_games(br, grp)
        except CoachDataError as exc:
            problems.append(str(exc))
            continue
        log = wl[(wl["season"] == season) & (wl["team_id"] == team_id)]
        merged = assigned.merge(log[["game_id", "wl"]], on="game_id", how="left")
        if merged["wl"].isna().any():
            problems.append(f"{label}: {int(merged['wl'].isna().sum())} game(s) lack game-log W/L")
            continue
        for rec in br.sort_values("order").to_dict("records"):
            mine = merged[merged["order"] == rec["order"]]
            won, lost = int((mine["wl"] == "W").sum()), int((mine["wl"] == "L").sum())
            if (won, lost) != (int(rec["wins"]), int(rec["losses"])):
                problems.append(
                    f"{label}: W-L mismatch for {rec['coach']}: game log {won}-{lost} "
                    f"under consecutive order, BR {rec['wins']}-{rec['losses']}"
                )
    return problems


def reconcile_coaches(
    bref: pd.DataFrame,
    changes: pd.DataFrame,
    team_games: pd.DataFrame,
    gamelog_wl: pd.DataFrame | None = None,
) -> list[str]:
    """Cross-check the hand-made CSV and BR; return human-readable problems (empty if clean).

    Problems: (1) CSV-implied games per coach differ from BR's; (2) a BR team-season with
    several coaches has no CSV rows ("BR-only change; consecutive-order assumption
    unverified"); (3) an orphan CSV row, whose team-season has one BR coach or whose incoming
    coach is not in BR; (4) with ``gamelog_wl`` (``season, team_id, game_id, wl``), a coach's
    W-L from the game log under the consecutive-order assumption differs from BR's, which
    exposes non-contiguous stints.
    """
    problems = _reconcile_csv(bref, changes, team_games)
    if gamelog_wl is not None:
        problems += _reconcile_wl(bref, team_games, gamelog_wl)
    return problems
