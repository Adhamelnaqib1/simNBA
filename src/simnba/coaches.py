"""Head-coach segments: Basketball-Reference is the head-coach source.

BR's season coaches page lists each team's head coaches in tenure order with regular-season
games, wins and losses per coach. ``load_bref_coaches`` reads the cached pages and
``bref_segments`` lays those game counts over the team's date-ordered games (coach k takes the
next ``g_k`` games), giving segments with ``source = "basketball-reference"``.

Caveats of that consecutive-order assumption:

- BR merges a returning coach into one row and never lists a coach twice in a team-season, so a
  coach with two separate stints (A, then B, then A again) is misplaced: BR's game counts
  cannot say where B's games sit.
- BR credits an acting coach's games to the head coach of record. 2015-16 GSW: Luke Walton
  coached 43 games but BR lists Kerr for all 82; 2017-18 CHA has the same pattern (Silas).
  BR cannot show those changes.

``data/reference/coach_changes.csv`` is maintained by hand from recall and is unverified.
``coach_segments`` still builds segments from it, and ``reconcile_coaches`` cross-checks it
against BR. Its game-log W-L check can expose a misplaced stint, but only when moving the stint
changes the coach's record; a CSV with one coach in two segments is flagged directly.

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
from simnba.config import season_start_year
from simnba.nba_client import RawCache, RequestKey

DATE_KINDS = frozenset({"announced", "first_game"})
DATE_CONFIDENCES = frozenset({"exact", "approx"})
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
        try:
            season_start_year(row["season"])
        except ValueError as exc:
            reasons.append(str(exc))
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
        CoachDataError: if ``seasons`` is empty, naming every season whose page is not cached,
            or if a page or team mapping is invalid.
    """
    if not seasons:
        raise CoachDataError("load_bref_coaches: no seasons given")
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
    dupes = games[games.duplicated(["season", "team_id", "game_id"], keep=False)]
    if not dupes.empty:
        keys = sorted(
            {
                f"{s} {t} {g}"
                for s, t, g in zip(dupes["season"], dupes["team_id"], dupes["game_id"], strict=True)
            }
        )
        raise CoachDataError(
            "duplicate (season, team_id, game_id) in team_games: " + ", ".join(keys)
        )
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


_SUFFIX_RE = re.compile(r"\s+(?:jr\.?|sr\.?|ii|iii)$")


def _match_coach(name: str, candidates: Sequence[str]) -> str | None:
    """Match a CSV coach name to one of a team-season's own BR coaches, or None.

    Exact (``_norm``) matches win. Otherwise a trailing Jr./Sr./II/III is ignored on both sides,
    but only when that leaves exactly one candidate. The suffix is never stripped globally:
    Wes Unseld Sr. and Jr. both coached the same franchise.
    """
    by_key = {_norm(c): c for c in candidates}
    key = _norm(name)
    if key in by_key:
        return by_key[key]
    base = _SUFFIX_RE.sub("", key)
    hits = [c for k, c in by_key.items() if _SUFFIX_RE.sub("", k) == base]
    return hits[0] if len(hits) == 1 else None


def _csv_counts(
    changes: pd.DataFrame,
    team_games: pd.DataFrame,
    season: str,
    abbr: str,
    bref_coaches_: Sequence[str],
) -> dict[str, int]:
    """Games per BR coach name implied by the CSV rows of one team-season."""
    rows = changes[(changes["season"] == season) & (changes["team_abbreviation"] == abbr)]
    games = team_games[(team_games["season"] == season) & (team_games["team_abbreviation"] == abbr)]
    heads = pd.DataFrame({"season": [], "team_id": [], "coach_name": []})
    seg = coach_segments(rows, games, heads)
    counts: dict[str, int] = {}
    for coach, n in zip(seg["coach"], seg["n_games"], strict=True):
        name = _match_coach(str(coach), bref_coaches_) or str(coach)
        counts[name] = counts.get(name, 0) + int(n)
    return counts


def _game_keys(team_games: pd.DataFrame) -> set[tuple[str, int]]:
    return {
        (str(s), int(t)) for s, t in zip(team_games["season"], team_games["team_id"], strict=True)
    }


def _reconcile_no_games(bref: pd.DataFrame, game_keys: set[tuple[str, int]]) -> list[str]:
    """One problem per BR team-season that ``team_games`` has no games for."""
    teams = bref[["season", "team_id", "nba_abbreviation"]].drop_duplicates()
    return [
        f"{season} {abbr}: no game-log games; counts not checked"
        for season, team_id, abbr in zip(
            teams["season"], teams["team_id"], teams["nba_abbreviation"], strict=True
        )
        if (str(season), int(team_id)) not in game_keys
    ]


def _reconcile_csv(
    bref: pd.DataFrame,
    changes: pd.DataFrame,
    team_games: pd.DataFrame,
    game_keys: set[tuple[str, int]],
) -> list[str]:
    """Orphan rows, unknown names, non-contiguous stints, count mismatches, BR-only changes."""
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
        label = f"{season} {abbr}"
        if len(br) <= 1:
            problems.append(
                f"{label}: CSV change not in BR (BR may credit an acting coach's games to the "
                "head coach of record)"
            )
            continue
        ordered = br.sort_values("order")
        names = [str(c) for c in ordered["coach"]]
        rows = changes[
            (changes["season"] == season) & (changes["team_abbreviation"] == abbr)
        ].sort_values("change_date", kind="stable")
        chain = [str(rows["outgoing_coach"].iloc[0])] + [str(c) for c in rows["incoming_coach"]]
        matched = [_match_coach(c, names) for c in chain]
        unknown = [c for c, m in zip(chain, matched, strict=True) if m is None]
        if unknown:
            problems.append(f"{label}: orphan CSV row, name not in BR: {sorted(set(unknown))}")
            continue
        stints = [m for m in matched if m is not None]
        problems += [
            f"{label}: non-contiguous stint per CSV ({coach}); "
            "BR consecutive-order segments misplace games"
            for coach in dict.fromkeys(stints)
            if stints.count(coach) > 1
        ]
        if (season, int(ordered["team_id"].iloc[0])) not in game_keys:
            continue  # reported once by _reconcile_no_games
        counts = _csv_counts(changes, team_games, season, abbr, names)
        for coach, games in zip(names, ordered["games"], strict=True):
            implied = counts.get(coach, 0)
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


def _reconcile_wl(
    bref: pd.DataFrame,
    team_games: pd.DataFrame,
    wl: pd.DataFrame,
    game_keys: set[tuple[str, int]],
) -> list[str]:
    """Compare each coach's game-log W-L under consecutive order with BR's record."""
    problems: list[str] = []
    for (season, team_id), br in bref.groupby(["season", "team_id"], sort=True):
        if (str(season), int(str(team_id))) not in game_keys:
            continue  # reported once by _reconcile_no_games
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

    Problems: a BR team-season with no games in ``team_games`` (reported once, its counts and
    W-L are skipped); CSV-implied games per coach that differ from BR's; a BR team-season with
    several coaches and no CSV rows ("BR-only change; consecutive-order assumption
    unverified"); an orphan CSV row (the team-season has one BR coach, or a CSV coach name,
    outgoing or incoming, is not among that team-season's BR coaches); a coach with more than
    one segment in the CSV (non-contiguous stint, which BR's consecutive-order segments
    misplace). With ``gamelog_wl`` (``season, team_id, game_id, wl``), a coach whose game-log
    W-L under the consecutive-order assumption differs from BR's. That W-L check can expose a
    misplaced stint, but only when moving it changes the coach's record.
    """
    game_keys = _game_keys(team_games)
    problems = _reconcile_no_games(bref, game_keys)
    problems += _reconcile_csv(bref, changes, team_games, game_keys)
    if gamelog_wl is not None:
        problems += _reconcile_wl(bref, team_games, gamelog_wl, game_keys)
    return problems
