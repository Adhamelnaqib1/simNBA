"""Export the team, rating, league, simulator and test-statement files the site reads.

Writes ``players.json``, ``teams.json`` (2026-27 rosters), ``seasons/<season>.json`` and
``seasons/index.json`` (1996-97 to 2026-27), ``field.json``, ``league.json``, ``sim.json``,
``units.json``, ``draws.bin`` and ``meta.json`` (contract version 4, web/lib/data/types.ts). Reads
saved outputs only, read only; the learned shrink is applied once here, through
``app_range.scale_ratings``, and every number the site shows comes from a saved file. The
2026-27 files and the season files are built in ``app_seasons``.

Run: ``python -m simnba.app_export --db <duckdb> --main <folder> --app <folder> --out <dir>
--current-db <duckdb> --season-model <season.json> --as-of <YYYY-MM-DD>`` where ``--main`` holds
``models/``, ``outputs/`` and ``data/``, ``--app`` holds ``models/app``, ``outputs/app`` and
``outputs/app_lineups``, and ``--current-db`` holds only the 2026-27 tables.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import re
from collections.abc import Mapping, Sequence
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.app_export_eras import ROLE_MODEL, FileRow, Output, require_input, write_outputs
from simnba.app_lineups import SIMULATION_NOISE_NOTE
from simnba.app_model import AppRatings, read_stints, season_range
from simnba.app_range import (
    LAST_LEARNING,
    Z95,
    ScaledRatings,
    backtest_targets,
    scale_ratings,
)
from simnba.app_seasons import (
    OLD_CONFERENCE_SEASONS,
    box_paces,
    check_conference_pattern,
    check_past_conference_pattern,
    current_minutes,
    current_roster_rows,
    current_schedule,
    current_season_file,
    current_team_records,
    game_dates,
    keep_played,
    last_played_date,
    newest_names,
    ordered_games,
    season_conference_map,
    season_file,
    season_index,
    season_pairs,
    team_minutes,
)
from simnba.config import CURRENT_SEASON, PBP_BACKFILL_FIRST_SEASON
from simnba.era_data import load_possession_coef
from simnba.era_regression import ENV as ERA_ENV
from simnba.phase4 import NOMINAL_COVERAGE, pace_map, usage_inputs
from simnba.projection import oncourt_shares, team_ratings
from simnba.season_sim import real_wins, season_schedule
from simnba.simulator import MAX_OVERTIMES, OVERTIME_MINUTES, REGULATION_MINUTES, lineup_table
from simnba.stats_util import clustered_se
from simnba.usage_curve import usage_frame

FloatArray = npt.NDArray[np.float64]


def as_float(value: Any) -> float:
    """A saved or pandas value as a Python float; a value that is not a number raises."""
    return float(value)


def finite_or_none(value: Any) -> float | None:
    """The value as a float, or None when it is missing (never 0)."""
    return None if pd.isna(value) else as_float(value)


def as_int(value: Any) -> int:
    """A saved or pandas value as a Python int; a value that is not a number raises."""
    return int(value)


# Contract version: web/lib/data/types.ts CONTRACT_VERSION. The site refuses any other value.
CONTRACT_VERSION = 4
# The season the site projects and the held-out check is named for (user decision 2026-12-16).
LATEST_SEASON = "2025-26"
# The season of the rosters teams.json and the Player.teams lists are read from (version 4).
ROSTER_SEASON = CURRENT_SEASON
# One Int16 step per draw. The largest rounding error is DRAW_SCALE / 2, about 0.004 points,
# which is below ROUNDING_LIMIT (0.005). The next coarser step would give 0.0078, above it, so
# 2^-7 is the coarsest step allowed. draws.bin holds 2,858 players since 1996-97, and a coarser
# step compresses better, which keeps the first visit of a page under 1.5 MB gzipped. At this
# step the Int16 range is +-256 points.
DRAW_SCALE = 2.0**-7
# Player numbers in players.json (o, d, poss, usg, shot) are rounded to this many decimals. The
# Simulator's first visit must stay under 1,572,864 bytes gzipped, and 4 decimals frees about
# 61,000 bytes (measured); the 0.00005 rounding is far below the 0.1 points the site shows, and
# the team nets move by under 0.001 (measured in the team-season check).
PLAYER_DECIMALS = 4
INT16_MAX = 32767
# The five player columns of a stint (simulator and units use the same order).
FIVE_COLS = ("p1", "p2", "p3", "p4", "p5")
# Two-sided 95% tie band of a verdict: |z| below this is a tie (the brief's rule).
TIE_Z = Z95


def scale_team_ratings(ratings: AppRatings, shares: pd.DataFrame, factor: float) -> ScaledRatings:
    """Apply the learned shrink once to the latest season's ratings and its on-court shares.

    This is the only place the shrink is applied; every exported rating and league mean comes from
    the returned ``ScaledRatings``, never from the unscaled fit.
    """
    return scale_ratings(ratings, LATEST_SEASON, shares, factor)


def shrink_factor(range_doc: Mapping[str, Any]) -> float:
    """The learned shrink factor from ``range.json``; it must be finite, positive, and inside its
    own interval. Anything else is an error, never a default."""
    shrink = range_doc.get("shrink")
    if not isinstance(shrink, dict):
        raise ValueError("range.json has no shrink block")
    factor = as_float(shrink["factor"])
    lo = as_float(shrink["lo"])
    hi = as_float(shrink["hi"])
    if not (np.isfinite(factor) and factor > 0):
        raise ValueError(f"shrink factor must be positive and finite, got {factor}")
    if not lo <= factor <= hi:
        raise ValueError(f"shrink factor {factor} is not between lo and hi ({lo}, {hi})")
    return factor


def fill_draws(draws: FloatArray, point: FloatArray) -> FloatArray:
    """Replace NaN draws (player absent from a bootstrap sample) by the point value.

    Same rule as ``projection._effects``: ``np.where(np.isnan(d), point[p], d)``. ``draws`` is
    B x players and ``point`` one value per player, the scaled point the site shows.
    """
    return np.asarray(np.where(np.isnan(draws), point[None, :], draws), dtype="float64")


def encode_draws(offence: FloatArray, defence: FloatArray, scale: float) -> bytes:
    """Int16 little-endian draws, one player after another: B offence values, then B defence.

    ``offence`` and ``defence`` are players x draws. A value that does not fit the Int16 range at
    this scale is refused; nothing is clipped, because a clipped draw would be a silent error.
    """
    if offence.shape != defence.shape or offence.ndim != 2:
        raise ValueError("offence and defence draws must be players x draws of one shape")
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError(f"draw scale must be positive and finite, got {scale}")
    cells = np.concatenate([offence, defence], axis=1)
    if not np.isfinite(cells).all():
        raise ValueError("a draw is not finite; NaN draws must be filled before encoding")
    units = np.round(cells / scale)
    largest = as_float(np.abs(units).max()) if units.size else 0.0
    if largest > INT16_MAX:
        raise ValueError(
            f"a draw value does not fit Int16 at scale {scale}: needs {largest:.0f} steps "
            f"against a limit of {INT16_MAX}"
        )
    return units.astype("<i2").tobytes()


def verdict_for(z: float) -> str:
    """beats, ties or loses from a signed z where positive means the model is better."""
    if abs(z) < TIE_Z:
        return "ties"
    return "beats" if z > 0 else "loses"


def checked_statement(
    *,
    model: float,
    baseline: float,
    z: float,
    verdict: str,
    lower_is_better: bool,
    label: str,
    z_sign: float = 1.0,
) -> dict[str, object]:
    """One model-against-baseline statement, checked before it is exported.

    ``z_sign`` turns the saved z into the contract's sign (positive = model better); it is applied
    only when the saved source uses the other convention, and the scores below must agree with the
    result. A verdict that disagrees with its z, or a z whose sign disagrees with the two scores,
    is an error with the label named.
    """
    z_out = z_sign * z
    model_better = model < baseline if lower_is_better else model > baseline
    if z_out != 0.0 and (z_out > 0) != model_better:
        raise ValueError(f"{label}: the z sign disagrees with the two scores")
    expected = verdict_for(z_out)
    if verdict != expected:
        raise ValueError(
            f"{label}: verdict {verdict} disagrees with z {z_out:.3f} (expects {expected})"
        )
    return {
        "modelScore": as_float(model),
        "baselineScore": as_float(baseline),
        "z": as_float(z_out),
        "verdict": verdict,
    }


# ---------------------------------------------------------------- inputs

FIRST_FIELD_SEASON = PBP_BACKFILL_FIRST_SEASON  # the first season with stints (play-by-play)
USAGE_FIRST = "1996-97"  # the box tier's usage (LeagueDashPlayerStats) starts here
USAGE_LAST = (
    LATEST_SEASON  # usage is recorded fact, read through the latest season; nothing is fitted on it
)
POSITIONS = ("G", "F", "C", "G-F", "F-G", "F-C", "C-F")  # the contract's Position values
# The one NBA nickname of two words; every other nickname is the last word of the team name.
TWO_WORD_NICKNAMES = ("Trail Blazers",)
ROUNDING_LIMIT = 0.005  # the largest draw rounding error the brief allows (points)
CONFERENCE_CHECK_SEASON = "2018-19"  # the season the conference map was checked on (app_seasons)
PHASE2_DIR = "outputs/phase2"  # holds systems_summary.json, the saved possession coefficient
PHASE4_MODEL = "models/phase4/projection.json"
SIM_MODEL = "models/phase4/sim.json"
ERA_MODEL = "models/era_regression/era_regression.json"
PHASE3_SUMMARY = "outputs/phase3/phase3_summary.json"
RANGE_FILE = "models/app/range.json"
PHASE4_SUMMARY = "outputs/phase4/phase4_summary.json"  # holds the saved style gate decision
RANGE_ROWS = "outputs/app_range/rows.parquet"  # the scaled held-out team rows (stage heldout)
PHASE4_PROJECTION = "outputs/phase4/projection.parquet"  # the unscaled held-out team rows
RATINGS_FILE = "models/app/ratings.json"
SCALED_SUMMARY = "outputs/app_lineups/scaled/summary.json"
SCALED_SCORES = "outputs/app_lineups/scaled/scores.parquet"


def load_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from a saved file; a missing file is an error that names it."""
    loaded: object = json.loads(require_input(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} should hold a JSON object")
    return loaded


def position_code(value: object) -> str | None:
    """The contract's position for a roster code; blank, missing or unknown codes are null."""
    if isinstance(value, str) and value in POSITIONS:
        return value
    return None


def split_team_name(full: str) -> tuple[str, str]:
    """City and nickname from a full team name, e.g. "Oklahoma City Thunder".

    The game log holds only the full name; the nickname is its last word, or the last two words
    for the nicknames in TWO_WORD_NICKNAMES. A name that has no city part is an error.
    """
    for nick in TWO_WORD_NICKNAMES:
        if full.endswith(" " + nick):
            city = full[: -len(nick) - 1]
            return city, nick
    city, _, nick = full.rpartition(" ")
    if not city or not nick:
        raise ValueError(f"team name {full!r} does not split into city and name")
    return city, nick


def team_names(con: duckdb.DuckDBPyConnection, season: str) -> pd.DataFrame:
    """One row per team of a season from the game logs: team_id, abbr and full name."""
    frame = con.execute(
        "SELECT DISTINCT team_id, team_abbreviation AS abbr, team_name AS name "
        "FROM raw_leaguegamelog__t WHERE season = ? ORDER BY team_id",
        [season],
    ).df()
    if frame["team_id"].duplicated().any():
        raise ValueError(f"{season}: a team has more than one name or abbreviation")
    return frame


def roster_latest(con: duckdb.DuckDBPyConnection, season: str) -> pd.DataFrame:
    """Each player's name and position from his latest roster season up to ``season``.

    A player on several teams in that season (a trade) has the same name and position in each
    row; a conflict is an error, never a pick.
    """
    rows = con.execute(
        "SELECT player_id, player AS name, position, season "
        "FROM raw_commonteamroster__commonteamroster WHERE season <= ?",
        [season],
    ).df()
    latest = rows.groupby("player_id")["season"].transform("max")
    last = rows[rows["season"] == latest]
    out = []
    for pid, grp in last.groupby("player_id"):
        names = set(grp["name"].dropna())
        known_codes = (position_code(p) for p in grp["position"])
        codes = {c for c in known_codes if c is not None}
        if len(names) != 1:
            raise ValueError(f"player {pid} has {len(names)} names in {grp['season'].iloc[0]}")
        if len(codes) > 1:
            raise ValueError(f"player {pid} has conflicting positions {sorted(codes)}")
        out.append(
            {
                "player_id": as_int(pid),
                "name": str(next(iter(names))),
                "pos": next(iter(codes)) if codes else None,
                "season": str(grp["season"].iloc[0]),
            }
        )
    return pd.DataFrame(out)


def last_minutes_season(con: duckdb.DuckDBPyConnection, season: str) -> dict[int, str]:
    """Each player's last season with minutes in the game logs (minutes above 0), up to season."""
    rows = con.execute(
        "SELECT player_id, MAX(season) AS last_season FROM raw_leaguegamelog__p "
        "WHERE min > 0 AND season <= ? GROUP BY player_id",
        [season],
    ).fetchall()
    return {as_int(pid): str(last) for pid, last in rows}


def last_on_court(processed: Path, seasons: Sequence[str]) -> dict[int, str]:
    """Each player's last season on court in the stints, the same tier the ratings are fitted on.

    Used with the game logs: a rated player whom the game logs record with no minutes (one player
    in 2025-26's data) takes his last stint season. Seasons are read in ascending order.
    """
    last: dict[int, str] = {}
    for season in seasons:
        stints = read_stints(processed, season)
        for team in ("home", "away"):
            for i in range(1, 6):
                for pid in stints[f"{team}_p{i}"].unique():
                    last[as_int(pid)] = season
    return last


def latest_teams(con: duckdb.DuckDBPyConnection, season: str) -> dict[int, list[int]]:
    """The teams each player played for in ``season``, by his last game for each, latest last.

    A game-log row is a game he was in, also at 0 minutes, which are rounded. A player without a
    game in the season is absent. Two teams with one last date would leave the order a guess, so
    that is an error.
    """
    rows = con.execute(
        "SELECT player_id, team_id, MAX(CAST(game_date AS DATE)) AS last_game "
        "FROM raw_leaguegamelog__p WHERE season = ? "
        "GROUP BY player_id, team_id ORDER BY player_id, last_game",
        [season],
    ).fetchall()
    teams: dict[int, list[int]] = {}
    previous: tuple[int, object] | None = None
    for pid, team_id, last_game in rows:
        player = as_int(pid)
        if previous == (player, last_game):
            raise ValueError(f"player {player} has two teams with the last game on {last_game}")
        previous = (player, last_game)
        teams.setdefault(player, []).append(as_int(team_id))
    return teams


def log_names(con: duckdb.DuckDBPyConnection, season: str) -> dict[int, str]:
    """Each player's name in his latest game-log season up to ``season`` (fallback for names)."""
    rows = con.execute(
        "SELECT player_id, arg_max(player_name, season) FROM raw_leaguegamelog__p "
        "WHERE season <= ? GROUP BY player_id",
        [season],
    ).fetchall()
    return {as_int(pid): str(name) for pid, name in rows}


def latest_usage(con: duckdb.DuckDBPyConnection, curve_k: float) -> pd.DataFrame:
    """Usage and attempt share of each player's latest season with usage, up to 2025-26.

    Usage is a recorded fact used as input: the curve stays as fitted on the training seasons,
    and nothing is fitted on these values (the app's ratings already include 2024-25 and 2025-26,
    approved 2026-12-23). The attempt share is ``phase4.usage_inputs``' ``a`` (the same formula
    as usage_adjustment). Columns: player_id, season, usg, shot. A player without a turnover row
    in that season has no share (null), never 0.
    """
    seasons = season_range(USAGE_FIRST, USAGE_LAST)
    frame = usage_frame(con, seasons, curve_k)
    marks = ", ".join("?" for _ in seasons)
    tov = con.execute(
        "SELECT season, player_id, CAST(tov AS DOUBLE) AS tov "
        f"FROM raw_leaguedashplayerstats__base WHERE season IN ({marks}) "
        "ORDER BY season, player_id",
        seasons,
    ).df()
    use = usage_inputs(frame, tov, curve_k)
    return use.rename(columns={"a": "shot"})[["player_id", "season", "usg", "shot"]]


# ---------------------------------------------------------------- players and teams


def player_number(value: float | None) -> float | None:
    """A number for players.json, rounded to PLAYER_DECIMALS; a missing value stays null."""
    if value is None:
        return None
    # round() keeps the sign of a tiny negative number, and JSON would write -0.0; + 0.0 removes it.
    return round(value, PLAYER_DECIMALS) + 0.0


def player_records(
    rated: pd.DataFrame,
    roster: pd.DataFrame,
    names: Mapping[int, str],
    last_season: Mapping[int, str],
    usage: pd.DataFrame,
    teams: Mapping[int, Sequence[int]],
    current: pd.DataFrame | None = None,
    season_players: Mapping[int, Sequence[int]] | None = None,
) -> list[dict[str, Any]]:
    """players.json rows: drawn players in draw-column order, then the other rated rows, then the
    unrated roster players, by id. ``drawn`` marks the players with possessions on both sides;
    the others are unrated.

    ``roster`` is the latest roster up to 2025-26; the unrated 2025-26 roster players come next,
    as before. ``current`` is the 2026-27 roster (player_id, name, pos): its names and positions
    win over the older roster's, and its players without a rating and with a last season of
    minutes are added after those rows, by id. ``teams`` is each player's team list for the
    rosters of ``current`` (empty when he is on none). ``season_players`` is the 2025-26 team list
    of each player (``latest_teams``): each of them must have a row, or the export is refused.
    A roster player with no minutes in any season is left out and named in the printed summary.
    Usage is null where the player has none (never 0).
    """
    newest = (
        newest_names(roster, current)
        if current is not None
        else roster[["player_id", "name", "pos"]]
    )
    roster_by = {as_int(r.player_id): r for r in newest.itertuples(index=False)}
    usage_by = {as_int(r.player_id): r for r in usage.itertuples(index=False)}
    rows: list[dict[str, Any]] = []

    def name_of(pid: int) -> str:
        if pid in roster_by:
            return str(roster_by[pid].name)
        if pid in names:
            return names[pid]
        raise ValueError(f"player {pid} has no name in the roster or the game logs")

    def record(
        pid: int, draw: int | None, o: float | None, d: float | None, poss: float | None
    ) -> dict[str, Any]:
        if pid not in last_season:
            raise ValueError(f"player {pid} has no season with minutes in the game logs")
        usg = usage_by.get(pid)
        pos = position_code(roster_by[pid].pos) if pid in roster_by else None
        return {
            "id": pid,
            "name": name_of(pid),
            "pos": pos,
            "lastSeason": last_season[pid],
            "teams": list(teams.get(pid, [])),
            "draw": draw,
            "o": player_number(o),
            "d": player_number(d),
            "poss": player_number(poss),
            "usg": None if usg is None else player_number(finite_or_none(usg.usg)),
            "shot": None if usg is None else player_number(finite_or_none(usg.shot)),
        }

    rated_ids = set()
    unplayed: list[int] = []
    draw_column = 0
    for row in rated.itertuples(index=False):
        pid = as_int(row.player_id)
        rated_ids.add(pid)
        if bool(row.drawn):
            rows.append(
                record(pid, draw_column, as_float(row.o), as_float(row.d), as_float(row.poss))
            )
            draw_column += 1
        else:
            # No possessions on one side: unrated (no o, d or draw), its possessions as recorded.
            rows.append(record(pid, None, None, None, as_float(row.poss)))
    for r in roster.sort_values("player_id").itertuples(index=False):
        pid = as_int(r.player_id)
        if str(r.season) == LATEST_SEASON and pid not in rated_ids:
            if pid not in last_season:
                # No minutes in any season, so no last season with minutes to show.
                unplayed.append(pid)
                continue
            rows.append(record(pid, None, None, None, None))
    if current is not None:
        added = {as_int(row["id"]) for row in rows}
        for r in current.sort_values("player_id").itertuples(index=False):
            pid = as_int(r.player_id)
            if pid in added or pid in rated_ids:
                continue
            if pid not in last_season:
                if pid not in unplayed:  # a 2025-26 roster player is already listed
                    unplayed.append(pid)
                continue
            rows.append(record(pid, None, None, None, None))
            added.add(pid)
    if season_players is not None:
        present = {as_int(row["id"]) for row in rows}
        absent = sorted(set(season_players) - present)
        if absent:
            raise ValueError(f"players {absent} have games in {LATEST_SEASON}, not in players.json")
    if unplayed:
        listed = ", ".join(f"{name_of(pid)} ({pid})" for pid in unplayed)
        print(f"roster players with no minutes left out of players.json: {listed}")
    return rows


def current_teams_by_player(roster: pd.DataFrame) -> dict[int, list[int]]:
    """Each rostered 2026-27 player's team list: his current team, the only one on his roster."""
    return {
        as_int(p): [as_int(t)] for p, t in zip(roster["player_id"], roster["team_id"], strict=True)
    }


def minutes_only_players(
    minutes: Mapping[int, float], known: set[int], roster_ids: set[int]
) -> list[int]:
    """2026-27 players with minutes who are on no roster and have no row in players.json.

    They are left out: no file refers to them. The run names them in its summary.
    """
    return sorted(p for p in minutes if p not in known and p not in roster_ids)


def split_names(team_info: pd.DataFrame) -> pd.DataFrame:
    """team_info with the city and nickname split from the full name (for the 2026-27 teams)."""
    parts = [split_team_name(str(full)) for full in team_info["name"]]
    return pd.DataFrame(
        {
            "team_id": team_info["team_id"].to_numpy(),
            "abbr": team_info["abbr"].to_numpy(),
            "city": [city for city, _ in parts],
            "name": [nick for _, nick in parts],
        }
    )


def checked_as_of(value: str, *, last_played: date, today: date) -> str:
    """The roster date as YYYY-MM-DD. It must not be before the last played 2026-27 game (the
    rosters are read after the games they reflect) and not after ``today``. Anything else, or an
    impossible date, is an error."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError(f"--as-of must be a date as YYYY-MM-DD, got {value!r}")
    chosen = date.fromisoformat(value)
    if chosen < last_played:
        raise ValueError(
            f"--as-of {value} is before the last played {CURRENT_SEASON} game ({last_played})"
        )
    if chosen > today:
        raise ValueError(f"--as-of {value} is after today ({today})")
    return value


def past_season_doc(
    con: duckdb.DuckDBPyConnection, processed: Path, season: str, known: set[int]
) -> dict[str, Any]:
    """seasons/<season>.json for one past season, from one season of stints at a time.

    Teams are ``team_records`` of the season: its names, on-court shares and stint pace. Records
    come from the game log and the games from the schedule, in date order.
    """
    stints = read_stints(processed, season)
    shares = oncourt_shares(stints)
    paces = pace_map({season: team_ratings(stints)})
    info = team_names(con, season)
    pace_by_team = {as_int(t): paces[(season, as_int(t))] for t in info["team_id"]}
    teams = team_records(info, shares, pace_by_team, known)
    wins = real_wins(con, season)
    records = {
        as_int(r.team_id): (as_int(r.wins), as_int(r.games) - as_int(r.wins))
        for r in wins.itertuples(index=False)
    }
    schedule = season_schedule(con, season).merge(game_dates(con, season), on="game_id", how="left")
    if schedule["game_date"].isna().any():
        raise ValueError(f"{season}: a scheduled game has no date in the game log")
    games = ordered_games(schedule)
    if season in OLD_CONFERENCE_SEASONS:
        # The old conference map is season by season: check each season's schedule against it.
        lengths = {as_int(g) for g in wins["games"]}
        if len(lengths) != 1:
            raise ValueError(f"{season}: teams play different numbers of games: {sorted(lengths)}")
        conf = season_conference_map(season, sorted(records))
        check_past_conference_pattern(games, conf, lengths.pop())
    return season_file(season, teams, records, games)


def team_records(
    team_info: pd.DataFrame,
    shares: pd.DataFrame,
    paces: Mapping[int, float],
    known: set[int],
) -> list[dict[str, Any]]:
    """teams.json rows: each team's roster with minutes from its on-court shares (to 0.1, summing
    to 240.0), largest first; a player whose minutes round to 0.0 is left out. A traded player is in
    each team with that team's minutes. A roster player who is not in players.json is an error."""
    by_team = {as_int(r.team_id): r for r in team_info.itertuples(index=False)}
    out: list[dict[str, Any]] = []
    for team_id, grp in shares.groupby("team_id"):
        tid = as_int(team_id)
        grp = grp.sort_values("player_id")
        minutes = team_minutes(grp["share_o"].to_numpy(), grp["share_d"].to_numpy())
        keep = keep_played(minutes)
        roster = [
            {"playerId": as_int(pid), "minutes": as_float(m)}
            for pid, m, k in zip(grp["player_id"], minutes, keep, strict=True)
            if k
        ]
        for slot in roster:
            if slot["playerId"] not in known:
                raise ValueError(f"team {tid} plays player {slot['playerId']}, not in players.json")
        roster.sort(key=lambda s: (-as_float(s["minutes"]), as_int(s["playerId"])))
        info = by_team[tid]
        city, nickname = split_team_name(str(info.name))
        out.append(
            {
                "id": tid,
                "abbr": str(info.abbr),
                "city": city,
                "name": nickname,
                "pace": as_float(paces[tid]),
                "roster": roster,
            }
        )
    if len(out) != len(team_info):
        raise ValueError(f"{len(out)} teams have shares, the season has {len(team_info)}")
    return sorted(out, key=lambda t: str(t["abbr"]))


def check_player_teams(
    players: Sequence[Mapping[str, Any]],
    teams: Sequence[Mapping[str, Any]],
    shares: pd.DataFrame,
) -> None:
    """Refuse player team lists (game logs) that disagree with the rosters (stints).

    Every team of a player is in teams.json, and every roster slot has its team in the player's
    list. The other way round a team may have no slot for him only when he has an on-court share
    there: ``team_records`` leaves out a player whose minutes a game round to 0.0.
    """
    team_ids = {as_int(t["id"]) for t in teams}
    slots = {(as_int(s["playerId"]), as_int(t["id"])) for t in teams for s in t["roster"]}
    on_court = {
        (as_int(pid), as_int(tid))
        for pid, tid in zip(shares["player_id"], shares["team_id"], strict=True)
    }
    listed: set[tuple[int, int]] = set()
    for player in players:
        pid = as_int(player["id"])
        for team_id in player["teams"]:
            pair = (pid, as_int(team_id))
            if pair in listed:
                raise ValueError(f"player {pid} lists team {team_id} twice")
            if pair[1] not in team_ids:
                raise ValueError(f"player {pid} lists team {team_id}, which is not in teams.json")
            if pair not in on_court:
                raise ValueError(f"player {pid} lists team {team_id}, where he has no share")
            listed.add(pair)
    unlisted = sorted(slots - listed)
    if unlisted:
        pid, tid = unlisted[0]
        raise ValueError(f"team {tid} has player {pid} on its roster, but not in his team list")


def draws_bytes(scaled: ScaledRatings, drawn: npt.NDArray[np.bool_]) -> tuple[bytes, float]:
    """draws.bin: Int16 per drawn player, B offence values then B defence, with NaN draws filled by
    the scaled point (projection._effects' rule). ``drawn`` selects the players with a draw column;
    the others are unrated and have none. Returns the bytes and the largest rounding error."""
    if len(drawn) != len(scaled.table):
        raise ValueError(f"{len(drawn)} draw flags for {len(scaled.table)} rated players")
    point_o = scaled.table["o_rapm"].to_numpy(dtype="float64")[drawn]
    point_d = scaled.table["d_rapm"].to_numpy(dtype="float64")[drawn]
    offence = fill_draws(scaled.draws_o[:, drawn], point_o).T
    defence = fill_draws(scaled.draws_d[:, drawn], point_d).T
    data = encode_draws(offence, defence, DRAW_SCALE)
    cells = np.concatenate([offence, defence], axis=1)
    decoded = np.frombuffer(data, dtype="<i2").astype("float64").reshape(cells.shape) * DRAW_SCALE
    error = as_float(np.abs(decoded - cells).max()) if cells.size else 0.0
    if error >= ROUNDING_LIMIT:
        raise ValueError(f"draw rounding error {error} is not below {ROUNDING_LIMIT}")
    return data, error


def sim_payload(sim_doc: Mapping[str, Any], summary: Mapping[str, Any]) -> dict[str, Any]:
    """sim.json: the Phase 4 possession probabilities and seed, the overtime rules the simulator
    uses, and the scaled run's held-out lineup check (its z is the two-team one)."""
    check = summary["sampled_check"]
    verdict = {"tie": "sampled_ok", "worse": "sampled_worse"}[str(check["verdict_two_team"])]
    return {
        "pi": [as_float(p) for p in sim_doc["pi"]],
        "sims": as_int(sim_doc["n_sims"]),
        "seed": as_int(sim_doc["seed"]),
        "regulationMinutes": REGULATION_MINUTES,
        "overtimeMinutes": OVERTIME_MINUTES,
        "maxOvertimes": MAX_OVERTIMES,
        "lineupCheck": {
            "verdict": verdict,
            "difference": as_float(check["difference"]),
            "z": as_float(check["z_two_team"]),
            "n": as_int(summary["baselines"]["r1"]["both"]["n"]),
            "note": SIMULATION_NOISE_NOTE,
        },
    }


# ---------------------------------------------------------------- test statements

VERDICT_WORDS = {
    "beats": "beats",
    "better": "beats",
    "ties": "ties",
    "tie": "ties",
    "loses to": "loses",
    "worse": "loses",
}
PAGES_TEAM = ["team", "swap", "trade"]


def season_span(seasons: Sequence[str]) -> str:
    """'2014-15 to 2016-17' for the first and last of a set of seasons, or the one season."""
    ordered = sorted(set(seasons))
    if not ordered:
        raise ValueError("no seasons to name")
    return ordered[0] if len(ordered) == 1 else f"{ordered[0]} to {ordered[-1]}"


def heldout_text(seasons: Sequence[str]) -> str:
    """'Test seasons 2024-25 and 2025-26' from the saved held-out seasons, in their saved order."""
    if not seasons:
        raise ValueError("no held-out seasons to name")
    if len(seasons) == 1:
        return f"Test season {seasons[0]}"
    return f"Test seasons {', '.join(seasons[:-1])} and {seasons[-1]}"


def forward_targets(forward_origins: Sequence[str]) -> list[str]:
    """The seasons the forward projections predict, from the saved forward origins."""
    return sorted({t for o in forward_origins for t in backtest_targets(o, LAST_LEARNING)})


# Words a visitor must not meet: the site is for people who do not know the project's codes.
# Checked on every visitor text (model, target, baseline, metric, heldout, coverage labels).
_JARGON = re.compile(
    r"ortg|drtg|\bR[12]\b|\bB1s?\b|b = 0|ablation|logistic|beta-binomial|held[- ]out"
    r"|learned miss|scaled|Phase \d",
    re.IGNORECASE,
)
_BARE_MEASURE = re.compile(r"\b(RMSE|Brier|MSE)\b")
_MEASURE_WORDS = re.compile(r"\b(miss|error|deviation|squared)\b", re.IGNORECASE)
STAT_NAMES = {
    "fga": "Field-goal attempts",
    "fg3a": "3-point attempts",
    "fta": "Free-throw attempts",
    "ast": "Assists",
    "oreb": "Offensive rebounds",
    "dreb": "Defensive rebounds",
    "tov": "Turnovers",
    "stl": "Steals",
    "blk": "Blocks",
    "pf": "Fouls",
    "pts": "Points",
}
SIM_BASELINES = {
    "r1": "Win chance from both teams' net ratings of the season before",
    "r2": "Points spread from the ratings before the pull, with ordinary game luck",
}


def check_plain(text: str, label: str) -> str:
    """Return a visitor text unchanged, or refuse it when it uses a project code or a bare measure
    name (the measure must say what it measures, and whether lower or higher is better)."""
    if _JARGON.search(text):
        raise ValueError(f"{label}: '{text}' is not in plain words")
    if _BARE_MEASURE.search(text) and not _MEASURE_WORDS.search(text):
        raise ValueError(f"{label}: '{text}' names a measure, not in plain words")
    return text


def verdict_word(text: object) -> str:
    """The contract's verdict word for a saved verdict; an unknown word is an error."""
    if text not in VERDICT_WORDS:
        raise ValueError(f"unknown saved verdict {text!r}")
    return VERDICT_WORDS[str(text)]


def statement(
    *,
    key: str,
    pages: list[str],
    stat: str | None,
    model: str,
    target: str,
    baseline: str,
    metric: str,
    model_score: float,
    baseline_score: float,
    z: float,
    verdict: str,
    n: int,
    heldout: str,
    lower_is_better: bool = True,
    z_sign: float = 1.0,
) -> dict[str, Any]:
    """One checked test statement in the meta.tests shape (contract TestResult). The metric text
    must state the direction in words, matching lower_is_better, because the contract has no
    direction field."""
    direction = "lower is better" if lower_is_better else "higher is better"
    if direction not in metric:
        raise ValueError(f"{key}: metric must say '{direction}' (got '{metric}')")
    for field, text in (
        ("model", model),
        ("target", target),
        ("baseline", baseline),
        ("metric", metric),
        ("heldout", heldout),
    ):
        check_plain(text, f"{key} {field}")
    checked = checked_statement(
        model=model_score,
        baseline=baseline_score,
        z=z,
        verdict=verdict,
        lower_is_better=lower_is_better,
        label=key,
        z_sign=z_sign,
    )
    return {
        "key": key,
        "pages": pages,
        "stat": stat,
        "model": model,
        "target": target,
        "baseline": baseline,
        "metric": metric,
        "modelScore": checked["modelScore"],
        "baselineScore": checked["baselineScore"],
        "z": checked["z"],
        "verdict": checked["verdict"],
        "n": as_int(n),
        "heldout": heldout,
    }


def _range_row(rows: list[dict[str, Any]], predictor: str, rating: str) -> dict[str, Any]:
    """The one held-out row for a predictor and rating over both seasons; a missing or duplicate
    row is an error."""
    found = [
        r
        for r in rows
        if r["predictor"] == predictor and r["rating"] == rating and r["target_season"] == "both"
    ]
    if len(found) != 1:
        raise ValueError(f"expected one held-out row for {predictor} {rating}, found {len(found)}")
    return found[0]


def team_statements(range_doc: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Team projection against the two Phase 4 baselines, both held-out seasons together.

    B1 is last season's rating carried over (the season before each target); B1s is the 2023-24
    rating carried over for every target. Both use the scaled model with its learned miss.
    """
    rows = range_doc["heldout_validation"]["after"]
    heldout = heldout_text(range_doc["seasons"]["heldout"])
    # B1s carries the last learning season's rating over; the season comes from range.json.
    base_season = str(range_doc["seasons"]["learning"][-1])
    specs = [
        (
            "net",
            "team-net-last-season",
            "B1",
            "Last season's rating carried over",
            "Team net rating, both test seasons, given who really played",
        ),
        (
            "net",
            "team-net-base-season",
            "B1s",
            f"The {base_season} rating carried over",
            "Team net rating, both test seasons, given who really played",
        ),
        (
            "ortg",
            "team-ortg-last-season",
            "B1",
            "Last season's rating carried over",
            "Points scored per 100 possessions by a team, both test seasons, given who really "
            "played",
        ),
        (
            "drtg",
            "team-drtg-last-season",
            "B1",
            "Last season's rating carried over",
            "Points allowed per 100 possessions by a team, both test seasons, given who really "
            "played",
        ),
        (
            "ortg_c",
            "team-ortg-last-season-centred",
            "B1",
            "Last season's rating carried over",
            "Offence of a team, compared with the season's average, both test seasons, given who "
            "really played",
        ),
        (
            "drtg_c",
            "team-drtg-last-season-centred",
            "B1",
            "Last season's rating carried over",
            "Defence of a team, compared with the season's average, both test seasons, given who "
            "really played",
        ),
    ]
    out = []
    for rating, key, predictor, baseline, target in specs:
        model_row = _range_row(rows, "model", rating)
        base_row = _range_row(rows, predictor, rating)
        z = as_float(base_row["z"])
        out.append(
            statement(
                key=key,
                pages=PAGES_TEAM,
                stat=None,
                model="Team ratings, pulled toward the average",
                target=target,
                baseline=baseline,
                metric="Typical miss in points per 100 possessions (RMSE), lower is better",
                model_score=as_float(model_row["rmse"]),
                baseline_score=as_float(base_row["rmse"]),
                z=z,
                verdict=verdict_for(z),
                n=as_int(base_row["n"]),
                heldout=heldout,
            )
        )
    return out


def era_statements(era: pd.DataFrame) -> list[dict[str, Any]]:
    """Era regression against rank matching, pace adjustment and no change, for the eleven stats.

    The saved gain is the baseline's MSE minus the regression's, so the saved z is already positive
    when the regression is better; the saved verdict must agree with the scores (checked)."""
    baselines = (("rank", "Rank matching"), ("pace", "Pace adjustment"), ("raw", "No change"))
    out = []
    for row in era.itertuples(index=False):
        for tag, baseline in baselines:
            out.append(
                statement(
                    key=f"era-{row.stat}-{tag}",
                    pages=["eras"],
                    stat=str(row.stat),
                    model="Era translation from league averages",
                    target=(
                        f"{STAT_NAMES[str(row.stat)]} per 36 minutes in a later era; pairs of "
                        f"seasons of {as_int(row.n_players)} test players"
                    ),
                    baseline=baseline,
                    metric="Typical miss per 36 minutes (RMSE), lower is better",
                    model_score=as_float(row.rmse_regression),
                    baseline_score=as_float(getattr(row, f"rmse_{tag}")),
                    z=as_float(getattr(row, f"z_{tag}")),
                    verdict=verdict_word(getattr(row, f"verdict_{tag}")),
                    n=as_int(row.n),
                    heldout="Test players, held back from the fit",
                )
            )
    return out


def three_statements(three: pd.Series) -> list[dict[str, Any]]:
    """3-point skill against the player's own earlier-era percentage (B1) and the no-FT ablation
    (b = 0). Both are
    scored as mean squared error of the season 3-point percentage, lower is better."""
    specs = (
        (
            "three-carry-over",
            "The player's own percentage from an earlier era, unchanged (league percentage when "
            "there were no attempts)",
            "mse_b1",
            "z_b1",
        ),
        ("three-no-prior", "Same model without free throws", "mse_ablation", "z_ablation"),
    )
    out = []
    for key, baseline, mse_col, z_col in specs:
        z = as_float(three[z_col])
        out.append(
            statement(
                key=key,
                pages=["eras"],
                stat="fg3_pct",
                model="3-point percentage estimate, using free-throw percentage as a clue",
                target=(
                    "3-point percentage of players in a later era; pairs of seasons of "
                    f"{as_int(three['n_players'])} test players"
                ),
                baseline=baseline,
                metric="Squared error of 3-point percentage (MSE), lower is better",
                model_score=as_float(three["mse_model"]),
                baseline_score=as_float(three[mse_col]),
                z=z,
                verdict=verdict_for(z),
                n=as_int(three["n_pairs"]),
                heldout="Test player pairs, held back from the fit",
            )
        )
    return out


def usage_statement(usage: pd.DataFrame, pair: Sequence[str]) -> dict[str, Any]:
    """The usage curve against last season's efficiency carried over. The saved difference is the
    carry-over error minus the curve's, so its z = difference / se is positive when the curve is
    better."""
    by = usage.set_index("model")
    diff = by.loc["difference"]
    z = as_float(diff["rmse"]) / as_float(diff["se"])
    return statement(
        key="usage-curve",
        pages=["team"],
        stat=None,
        model="Usage-efficiency curve",
        target=(
            "Shooting efficiency of players in the test season, given how much of the ball they "
            "really used"
        ),
        baseline="Last season's efficiency carried over",
        metric="Typical miss in efficiency (RMSE), lower is better",
        model_score=as_float(by.loc["usage_curve", "rmse"]),
        baseline_score=as_float(by.loc["carry_over", "rmse"]),
        z=z,
        verdict=verdict_for(z),
        n=as_int(by.loc["usage_curve", "n"]),
        heldout=f"Test season {pair[1]}, compared with {pair[0]}",
    )


def fit_statements(
    factors: pd.DataFrame, seasons: Sequence[str], train_last: str
) -> list[dict[str, Any]]:
    """System fit (style terms) against last season's rates and against pace-adjusted rates,
    pooled over the eleven stats and both held-out seasons. Scores are the pooled mean Poisson
    deviance of the counts (phase3 factor_validation); the saved dev_diff_vs_model is baseline
    minus model, so positive z = model better.

    The baselines are the rates of ``train_last`` (the last saved training season) for both
    held-out seasons: factor_validation takes every mover's previous season from that one season,
    so the text names it rather than "last season".
    """
    heldout = heldout_text(seasons)
    pooled = factors[(factors["stat"] == "pooled") & (factors["target_season"] == "both")]
    by = pooled.set_index("predictor")
    specs = (
        ("system-fit-style", "ablation", "The same model without team style"),
        ("system-fit-last-season", "B1", f"The {train_last} rates carried over"),
        ("system-fit-pace", "B2", f"The {train_last} rates with a pace adjustment"),
    )
    players = as_int(by.loc["model", "n_players"])
    target = (
        f"Per-possession stats of players who changed team or head coach since {train_last}: "
        f"player, team and stat rates of {players} players"
    )
    out = []
    for key, predictor, baseline in specs:
        z = as_float(by.loc[predictor, "dev_diff_vs_model"]) / as_float(
            by.loc[predictor, "se_dev_diff"]
        )
        out.append(
            statement(
                key=key,
                pages=["fit"],
                stat=None,
                model="With team style",
                target=target,
                baseline=baseline,
                metric="Average miss score for counts (Poisson deviance), lower is better",
                model_score=as_float(by.loc["model", "mean_dev"]),
                baseline_score=as_float(by.loc[predictor, "mean_dev"]),
                z=z,
                verdict=verdict_for(z),
                n=as_int(by.loc["model", "n"]),
                heldout=heldout,
            )
        )
    return out


def held_out_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The scaled held-out team rows (stage heldout), with the projected and actual net."""
    held = rows.loc[rows["stage"] == "heldout", ["season", "team_id", "proj_net", "actual_net"]]
    if held.empty:
        raise ValueError("the range rows hold no held-out team rows")
    return held.reset_index(drop=True)


def shrink_heldout_statement(
    scaled: pd.DataFrame, unscaled: pd.DataFrame, range_doc: Mapping[str, Any]
) -> dict[str, Any]:
    """Held-out team net error with the pull toward the average against the same ratings without
    it. Paired by team and season; the z is the mean paired difference (unscaled squared error
    minus scaled) over its team-clustered SE, so positive = the pulled ratings are better. The
    two RMSEs must equal the saved range.json rows (checked)."""
    merged = scaled.merge(
        unscaled, on=["season", "team_id"], how="outer", validate="one_to_one", indicator=True
    )
    if not (merged["_merge"] == "both").all():
        raise ValueError("the scaled and unscaled held-out rows do not pair one to one")
    s_err = (merged["actual_net"] - merged["proj_net"]).to_numpy(dtype="float64")
    u_err = (merged["net_actual"] - merged["net_hat"]).to_numpy(dtype="float64")
    model = float(np.sqrt(np.mean(np.square(s_err))))
    baseline = float(np.sqrt(np.mean(np.square(u_err))))
    rows = range_doc["heldout_validation"]
    heldout = heldout_text(range_doc["seasons"]["heldout"])
    for name, got, block in (("scaled", model, "after"), ("unscaled", baseline, "before")):
        saved = as_float(_range_row(rows[block], "model", "net")["rmse"])
        if abs(got - saved) > 1e-6:
            raise ValueError(f"{name} held-out net RMSE {got} does not match range.json {saved}")
    diff = np.square(u_err) - np.square(s_err)
    z = float(diff.mean() / clustered_se(diff, merged["team_id"].to_numpy()))
    return statement(
        key="shrink-heldout",
        pages=[],
        stat=None,
        model="Team ratings after the pull toward the average",
        target="Net rating of teams, both test seasons, given who really played",
        baseline="The same ratings before the pull toward the average",
        metric="Typical miss in net rating, points per 100 possessions (RMSE), lower is better",
        model_score=model,
        baseline_score=baseline,
        z=z,
        verdict=verdict_for(z),
        n=len(merged),
        heldout=heldout,
    )


def shrink_statements(
    range_doc: Mapping[str, Any], summary: Mapping[str, Any]
) -> list[dict[str, Any]]:
    """The learned pull toward the average, against the same ratings without it. Both are shown
    only on the testing page (pages []). Positive z = the pulled ratings are better."""
    crit = range_doc["criterion"]
    z = as_float(crit["z"])
    heldout = heldout_text(range_doc["seasons"]["heldout"])
    targets = forward_targets(range_doc["forward_origins"])
    forward_n = as_int(crit["n"])
    team_seasons = len(targets) * as_int(range_doc["shrink"]["teams"])
    tested = season_span(targets)
    train = statement(
        key="shrink-train",
        pages=[],
        stat=None,
        model="Team ratings after the pull toward the average",
        target=(
            f"Net rating of teams, earlier seasons {tested}: {forward_n} forward projections of "
            f"{team_seasons} team seasons, given who really played"
        ),
        baseline="The same ratings before the pull toward the average",
        metric="Typical miss in net rating, points per 100 possessions (RMSE), lower is better",
        model_score=as_float(crit["net_rmse_scaled"]),
        baseline_score=as_float(crit["net_rmse_unscaled"]),
        z=z,
        verdict=verdict_for(z),
        n=forward_n,
        heldout=f"Earlier seasons, forward tests {tested}",
    )
    both = summary["baselines"]["unscaled"]["both"]
    sim = statement(
        key="simulator-shrink",
        pages=[],
        stat=None,
        model="Simulator with the team ratings, pulled toward the average",
        target="Home win chance, test games, given the real lineups and pace",
        baseline="The same model without the pull toward the average",
        metric="Win chance error (Brier score), lower is better",
        model_score=as_float(both["scaled_brier"]),
        baseline_score=as_float(both["reference_brier"]),
        z=as_float(both["z_two_team"]),
        verdict=verdict_word(both["verdict_two_team"]),
        n=as_int(both["n"]),
        heldout=heldout,
        z_sign=-1.0,
    )
    return [train, sim]


def simulator_statements(summary: Mapping[str, Any], heldout: str) -> list[dict[str, Any]]:
    """Win probabilities against the two rating baselines, on the two-team standard error. The
    simulated games used the real five-man units and pace of the test season, and the target says
    so."""
    specs = (
        ("simulator-rating-only", "r1", SIM_BASELINES["r1"]),
        ("simulator-normal", "r2", SIM_BASELINES["r2"]),
    )
    out = []
    for key, ref, label in specs:
        both = summary["baselines"][ref]["both"]
        out.append(
            statement(
                key=key,
                pages=["simulator"],
                stat=None,
                model="Simulator with the team ratings, pulled toward the average",
                target="Home win chance, test games, given the real lineups and pace",
                baseline=label,
                metric="Win chance error (Brier score), lower is better",
                model_score=as_float(both["scaled_brier"]),
                baseline_score=as_float(both["reference_brier"]),
                z=as_float(both["z_two_team"]),
                verdict=verdict_word(both["verdict_two_team"]),
                n=as_int(both["n"]),
                heldout=heldout,
                z_sign=-1.0,
            )
        )
    return out


# ---------------------------------------------------------------- field, league, units, meta


def field_seasons(
    con: duckdb.DuckDBPyConnection, processed: Path, seasons: list[str]
) -> list[dict[str, Any]]:
    """field.json rows: every real team season's actual ortg, drtg and net (team_ratings of the
    stints, not shrunk: these are what happened). Names are per season from the game logs."""
    rows: list[dict[str, Any]] = []
    for season in seasons:
        ratings = team_ratings(read_stints(processed, season))
        names = team_names(con, season).set_index("team_id")
        for r in ratings.itertuples(index=False):
            tid = as_int(r.team_id)
            if tid not in names.index:
                raise ValueError(f"{season}: team {tid} has ratings but no game-log name")
            rows.append(
                field_row(
                    season,
                    tid,
                    str(names.loc[tid, "abbr"]),
                    str(names.loc[tid, "name"]),
                    r,
                )
            )
    return rows


def field_row(season: str, team_id: int, abbr: str, name: str, r: Any) -> dict[str, Any]:
    """One field.json row from a team season's actual ratings ``r`` (ortg, drtg, net)."""
    return {
        "season": season,
        "teamId": team_id,
        "abbr": abbr,
        "name": name,
        "net": as_float(r.net),
        "ortg": as_float(r.ortg),
        "drtg": as_float(r.drtg),
    }


def league_payload(
    scaled: ScaledRatings,
    ratings_doc: Mapping[str, Any],
    range_doc: Mapping[str, Any],
    projection_doc: Mapping[str, Any],
    curve_doc: Mapping[str, Any],
    pace: float,
) -> dict[str, Any]:
    """league.json: the scaled level and league means, the home term, the league pace, the
    learned spreads and the usage curve. Every mean here is the scaled one (the shrink is applied
    once, in ``scaled``)."""
    change = range_doc["change"]
    return {
        "season": LATEST_SEASON,
        "level": as_float(scaled.level),
        "home": as_float(scaled.home),
        "pace": as_float(pace),
        "oBar": as_float(scaled.obar),
        "dBar": as_float(scaled.dbar),
        "oBarDraws": [as_float(x) for x in scaled.draws_obar],
        "dBarDraws": [as_float(x) for x in scaled.draws_dbar],
        "noiseSd": {r: as_float(projection_doc["noise_sd"][r]) for r in ("ortg", "drtg", "net")},
        "missSd": {r: as_float(range_doc["miss_sd"][r]) for r in ("ortg", "drtg", "net")},
        "changeMissSd": {r: as_float(change[r]["sd"]) for r in ("ortg", "drtg", "net")},
        "usage": {
            "basis": str(curve_doc["basis"]),
            "center": as_float(curve_doc["center"]),
            "scale": as_float(curve_doc["scale"]),
            "knots": [as_float(k) for k in curve_doc["knots"]],
            "coef": [as_float(c) for c in curve_doc["coef"]],
        },
    }


def units_payload(
    stints: pd.DataFrame, season: str, known: set[int], team_ids: set[int]
) -> dict[str, Any]:
    """units.json: each team's real five-man units on both sides, with possession weights. The
    players of a team are listed by id; each five holds positions in that list."""
    table = lineup_table(stints)
    teams = []
    for team_id, grp in table.groupby("team_id"):
        tid = as_int(team_id)
        if tid not in team_ids:
            raise ValueError(f"units for team {tid}, which is not in teams.json")
        teams.append(team_units(tid, grp, known))
    if len(teams) != len(team_ids):
        raise ValueError(f"units for {len(teams)} teams, expected {len(team_ids)}")
    return {"season": season, "teams": sorted(teams, key=lambda t: as_int(t["teamId"]))}


def team_units(tid: int, grp: pd.DataFrame, known: set[int]) -> dict[str, Any]:
    """One team's units on both sides: its players by id, and each side's fives (indexes into
    that list) with their possession weights. A side with no units is an error, never empty."""
    ids = sorted({as_int(p) for col in FIVE_COLS for p in grp[col]})
    missing = [p for p in ids if p not in known]
    if missing:
        raise ValueError(f"team {tid} units use players not in players.json: {missing[:5]}")
    index = {p: i for i, p in enumerate(ids)}
    sides = {}
    for side in ("o", "d"):
        part = grp[grp["side"] == side]
        if part.empty:
            raise ValueError(f"team {tid} has no {side} units")
        sides[side] = {
            "fives": [[index[as_int(p)] for p in row] for row in part[list(FIVE_COLS)].to_numpy()],
            "weights": [as_float(w) for w in part["weight"]],
        }
    return {"teamId": tid, "players": ids, "o": sides["o"], "d": sides["d"]}


COVERAGE_TOLERANCE = 1e-9  # floating-point noise only: the saved rate is hits / n exactly


def coverage_entry(what: str, cell: Mapping[str, Any]) -> dict[str, Any]:
    """One Coverage block from a saved cell (hits, n, rate) at the nominal level of the model.

    The saved rate must be the hits over n; a cell where they disagree is refused, because the
    site would show a coverage the counts do not support.
    """
    hits, n, rate = as_int(cell["hits"]), as_int(cell["n"]), as_float(cell["rate"])
    if n <= 0 or abs(hits / n - rate) > COVERAGE_TOLERANCE:
        raise ValueError(f"coverage '{what}': {hits} hits of {n} does not give rate {rate}")
    return {
        "what": check_plain(what, "coverage"),
        "held": hits,
        "n": n,
        "coverage": rate,
        "nominal": NOMINAL_COVERAGE,
    }


def coverage_block(
    range_doc: Mapping[str, Any], summary: Mapping[str, Any]
) -> dict[str, dict[str, Any]]:
    """meta.coverage: the held-out coverage of each shown range, from the saved range and the
    scaled simulator run. ortg and drtg are relative to the season average (as M7 defines them).

    Each text says what the test was given: the projections used the test season's own on-court
    shares, for a change in both seasons, and the simulated games used the real five-man units
    and the teams' real pace in that season (phase4.pace_map of the held-out seasons).
    """
    levels = range_doc["coverage"]["levels"]
    changes = range_doc["coverage"]["changes"]
    relative = "compared with the season's average"
    given = "given who really played"
    return {
        "net": coverage_entry(
            f"Team net rating, both test seasons, {given}",
            levels["net"]["after"]["by_season"]["both"],
        ),
        "ortg": coverage_entry(
            f"Team offence rating, {relative}, both test seasons, {given}",
            levels["ortg"]["after"]["by_season"]["both"],
        ),
        "drtg": coverage_entry(
            f"Team defence rating, {relative}, both test seasons, {given}",
            levels["drtg"]["after"]["by_season"]["both"],
        ),
        "netBefore": coverage_entry(
            "Team net rating without the error allowance and without the pull toward the average, "
            f"{given}",
            levels["net"]["before_phase4_as_published"]["by_season"]["both"],
        ),
        "change": coverage_entry(
            f"Season-to-season net change against the range shown, {given}",
            changes["net"]["after_slope"],
        ),
        "changeWithSeason": coverage_entry(
            f"Season-to-season net change with a year of drift added, {given}",
            changes["net"]["after_intercept"],
        ),
        "margin": coverage_entry(
            "Simulated game margin inside its 95% interval, given the real lineups and pace",
            summary["coverage"]["scaled_actual"]["both"],
        ),
    }


def shrink_team_seasons(range_doc: Mapping[str, Any]) -> int:
    """Distinct team-seasons behind the learned shrink: the target seasons of every back-test
    origin saved in range.json, up to its last learning season, times the teams. The back-test
    has 25 origin-target pairs, so its 750 rows count each team-season once per origin that
    predicts it."""
    last = str(range_doc["seasons"]["learning"][-1])
    targets = {t for o in range_doc["origins"] for t in backtest_targets(str(o), last)}
    return len(targets) * as_int(range_doc["shrink"]["teams"])


def shrink_block(range_doc: Mapping[str, Any]) -> dict[str, Any]:
    """meta.shrink: the learned factor, its interval and the held-out net errors without and with
    it (root mean square, both held-out seasons, from the saved accuracy table)."""
    shrink = range_doc["shrink"]
    rows = range_doc["heldout_validation"]
    before = _range_row(rows["before"], "model", "net")
    after = _range_row(rows["after"], "model", "net")
    return {
        "factor": as_float(shrink["factor"]),
        "lo": as_float(shrink["lo"]),
        "hi": as_float(shrink["hi"]),
        "n": shrink_team_seasons(range_doc),
        "heldout": {
            "before": as_float(before["rmse"]),
            "after": as_float(after["rmse"]),
            "n": as_int(after["n"]),
        },
    }


def fitted_seasons(doc: Mapping[str, Any]) -> list[str]:
    """The saved training seasons that have a complete league environment, which is the set the
    era regression really used (a season without pace is never used, whatever the list says)."""
    env = doc["league_env"]
    seasons = [s for s in doc["train_seasons"] if all(env[s].get(k) is not None for k in ERA_ENV)]
    if not seasons:
        raise ValueError("the era regression has no season with a complete league environment")
    return seasons


def provenance_entry(doc: Mapping[str, Any]) -> dict[str, Any]:
    """Tiers, first and last training season, seed and commit of one saved model file."""
    seasons = doc["train_seasons"]
    return {
        "tiers": list(doc["tiers"]),
        "trainSeasons": [seasons[0], seasons[-1]],
        "seed": as_int(doc["seed"]),
        "gitCommit": str(doc["git_commit"]),
    }


# The site's tier names for the roles of each role model. player_features.ROLE_FEATURES["full"]
# is the box features plus shot zones, player tracking and play types; the role model the
# export reads (ROLE_MODEL) must have a line here, or fit_tiers refuses to run.
ROLE_MODEL_TIERS = {"roles_full": ("box", "shot zones", "tracking", "play types")}
# The saved fit's tier names. Its roles come from the role model, its style axes from box alone.
SAVED_FIT_TIERS = {
    "box": ("box",),
    "box_style_axes": ("box",),
    "phase2_roles": ROLE_MODEL_TIERS[ROLE_MODEL],
}


def fit_tiers(saved: Sequence[str]) -> list[str]:
    """The site's tier names for the system fit, from the saved tier names in their saved order.

    An unknown saved name is refused, so a fit with a tier this code cannot describe is never
    exported with a wrong "Built from" line.
    """
    out: list[str] = []
    for name in saved:
        if name not in SAVED_FIT_TIERS:
            raise ValueError(f"unknown saved fit tier {name!r}")
        for tier in SAVED_FIT_TIERS[name]:
            if tier not in out:
                out.append(tier)
    return out


def last_train_season(factors_doc: Mapping[str, Any]) -> str:
    """The last training season of the saved system-factor fit; its rates are the baselines."""
    seasons = factors_doc["train_seasons"]
    if not seasons:
        raise ValueError("the saved factor fit names no training seasons")
    return str(seasons[-1])


def build_tests(
    range_doc: Mapping[str, Any],
    summary: Mapping[str, Any],
    era: pd.DataFrame,
    three: pd.Series,
    usage: pd.DataFrame,
    factors: pd.DataFrame,
    scaled_rows: pd.DataFrame,
    unscaled_rows: pd.DataFrame,
    pair: Sequence[str],
    train_last: str,
) -> list[dict[str, Any]]:
    """Every test statement the site shows, each checked. Keys are fixed; pages say where it shows.

    A statement whose saved verdict disagrees with its scores raises here, so nothing inconsistent
    is exported.
    """
    return [
        *team_statements(range_doc),
        *era_statements(era),
        *three_statements(three),
        usage_statement(usage, pair),
        *fit_statements(factors, range_doc["seasons"]["heldout"], train_last),
        *shrink_statements(range_doc, summary),
        shrink_heldout_statement(scaled_rows, unscaled_rows, range_doc),
        *simulator_statements(summary, heldout_text(range_doc["seasons"]["heldout"])),
    ]


def style_test(factors: pd.DataFrame, gate: Mapping[str, Any]) -> dict[str, Any]:
    """meta.styleTest: the pooled style terms against the same model without them (the ablation).

    ``difference`` = ablation minus model in mean Poisson deviance, so positive = the model with
    team style is better; ``z`` has the same sign. ``used`` is the saved Phase 4 gate decision
    (plan M1: style terms are used only if the player-level gain over the ablation is positive and
    at least 1.96 standard errors), not a rule applied here. It is shown beside the pooled
    difference, which is a different measure.
    """
    pooled = factors[(factors["stat"] == "pooled") & (factors["target_season"] == "both")]
    row = pooled.set_index("predictor").loc["ablation"]
    difference = as_float(row["dev_diff_vs_model"])
    z = difference / as_float(row["se_dev_diff"])
    used = gate.get("style_used")
    if not isinstance(used, bool):
        raise ValueError(f"the Phase 4 gate must hold style_used as a boolean, got {used!r}")
    return {"difference": difference, "z": z, "used": used}


# ---------------------------------------------------------------- assembly


def simulator_usage_missing(summary: Mapping[str, Any]) -> float:
    """The share of possessions with no usage in the sampled fives (not the actual fives): the
    simulator's own sample is what the site must disclose."""
    return as_float(summary["missing_usage_possession_share"]["sampled"])


def meta_payload(
    *,
    range_doc: Mapping[str, Any],
    ratings_doc: Mapping[str, Any],
    summary: Mapping[str, Any],
    projection_doc: Mapping[str, Any],
    sim_doc: Mapping[str, Any],
    era_doc: Mapping[str, Any],
    factors_doc: Mapping[str, Any],
    tests: list[dict[str, Any]],
    style: dict[str, Any],
    draws_info: dict[str, Any],
) -> dict[str, Any]:
    """meta.json: the coverage, the shrink, the statements and the provenance of every tool, each
    from a saved file. Nothing here is typed in."""
    seasons = ratings_doc["train_seasons"]
    return {
        "version": CONTRACT_VERSION,
        "latestSeason": LATEST_SEASON,
        "ratings": {
            **provenance_entry(ratings_doc),
            "tiers": list(ratings_doc["tiers"]),
            "gitCommit": str(ratings_doc["git_commit"]),
            "trainSeasons": [seasons[0], seasons[-1]],
            "seed": as_int(ratings_doc["seed"]),
            "lambda": as_float(ratings_doc["lam"]),
            "draws": as_int(ratings_doc["B"]),
            "includesHeldout": bool(ratings_doc["heldout_included"]),
            "testedThrough": str(range_doc["seasons"]["learning"][-1]),
        },
        "drawsFile": draws_info,
        "coverage": coverage_block(range_doc, summary),
        "tests": tests,
        "shrink": shrink_block(range_doc),
        "simulatorUsageMissing": simulator_usage_missing(summary),
        "styleTest": style,
        "provenance": {
            "projection": provenance_entry(projection_doc),
            "simulator": provenance_entry(sim_doc),
            "era": provenance_entry({**era_doc, "train_seasons": fitted_seasons(era_doc)}),
            "fit": provenance_entry(factors_doc),
        },
    }


def _check_shrink_once(range_doc: Mapping[str, Any], summary: Mapping[str, Any]) -> float:
    """The scaled simulator run must have used the same factor as range.json; any other factor
    would mean the shrink was applied twice or from another file."""
    factor = shrink_factor(range_doc)
    used = as_float(summary["factor"])
    if abs(used - factor) > 1e-12:
        raise ValueError(f"scaled run used factor {used}, range.json has {factor}")
    return factor


SAME_SETTINGS = (("lambda", "lam"), ("seed", "seed"), ("B", "B"), ("tiers", "tiers"))


def _field(doc: Mapping[str, Any], key: str, file: str) -> Any:
    """A required field of a saved file; a missing one is named, never defaulted."""
    if key not in doc:
        raise ValueError(f"{file} has no {key} field")
    return doc[key]


def _league_mean_span(
    draws: FloatArray, point: FloatArray, weight: FloatArray
) -> tuple[float, float, float]:
    """The weighted league mean of the points, and the smallest and largest weighted mean over the
    draws. A NaN draw counts as the point, as in ``fill_draws``, so it moves no draw mean."""
    total = float(weight.sum())
    if not total > 0:
        raise ValueError("no possessions on this side, so no league mean to check")
    draw_means = fill_draws(draws, point) @ weight / total
    real = float(point @ weight / total)
    return real, as_float(draw_means.min()), as_float(draw_means.max())


def check_saved_files_fit(
    range_doc: Mapping[str, Any],
    ratings_doc: Mapping[str, Any],
    table: pd.DataFrame,
    players: npt.NDArray[Any],
    draws_o: FloatArray,
    draws_d: FloatArray,
) -> None:
    """Refuse to export unless range.json, ratings.json, ratings.parquet and draws.npz describe one
    fit. Each refusal names the file, the field and the values found; nothing is repaired.

    The league-mean check is the one that catches ratings moved away from their draws: the real
    possession-weighted mean of the points must lie inside the range of the same mean over the
    B draws, separately for offence and defence.
    """
    for range_key, ratings_key in SAME_SETTINGS:
        ours = _field(range_doc, range_key, RANGE_FILE)
        theirs = _field(ratings_doc, ratings_key, RATINGS_FILE)
        if ours != theirs:
            raise ValueError(
                f"{RANGE_FILE} {range_key} {ours!r} differs from "
                f"{RATINGS_FILE} {ratings_key} {theirs!r}"
            )
    trained = set(_field(ratings_doc, "train_seasons", RATINGS_FILE))
    seasons = _field(range_doc, "seasons", RANGE_FILE)
    for field in ("learning", "heldout"):
        for season in _field(seasons, field, RANGE_FILE):
            if season not in trained:
                raise ValueError(
                    f"{RANGE_FILE} seasons.{field} has {season}, which is not in "
                    f"{RATINGS_FILE} train_seasons"
                )
    n_players = as_int(_field(ratings_doc, "n_players", RATINGS_FILE))
    if n_players != len(table):
        raise ValueError(
            f"{RATINGS_FILE} n_players {n_players} differs from {len(table)} rows "
            "of ratings.parquet"
        )
    if draws_o.shape != draws_d.shape or draws_o.shape[1] != len(table):
        raise ValueError(
            f"draws.npz holds {draws_o.shape} offence and {draws_d.shape} defence draws for "
            f"{len(table)} rows of ratings.parquet"
        )
    # The site refuses a meta.ratings.draws that differs from meta.drawsFile.draws (load.ts), so
    # a draws.npz with another count than the saved B is refused here before anything is written.
    saved_b = as_int(_field(ratings_doc, "B", RATINGS_FILE))
    if draws_o.shape[0] != saved_b:
        raise ValueError(
            f"draws.npz holds {draws_o.shape[0]} draws but {RATINGS_FILE} B is {saved_b}"
        )
    ids = table["player_id"].to_numpy()
    if len(players) != len(ids):
        raise ValueError(
            f"draws.npz names {len(players)} players but ratings.parquet has {len(ids)} rows"
        )
    if not np.array_equal(players, ids):
        first = int(np.flatnonzero(players != ids)[0])
        raise ValueError(
            "draws.npz and ratings.parquet players differ in row order: row "
            f"{first}: draws.npz has player {players[first]}, "
            f"ratings.parquet has player {ids[first]}"
        )
    for side, point_col, weight_col, draws in (
        ("offence", "o_rapm", "poss_o", draws_o),
        ("defence", "d_rapm", "poss_d", draws_d),
    ):
        point = table[point_col].to_numpy(dtype="float64")
        weight = table[weight_col].to_numpy(dtype="float64")
        real, low, high = _league_mean_span(draws, point, weight)
        if not low <= real <= high:
            raise ValueError(
                f"{side}: ratings.parquet {point_col} weighted by {weight_col} has league mean "
                f"{real} outside the range {low} to {high} of the same mean over the draws "
                f"in draws.npz"
            )


def rated_frame(
    table: pd.DataFrame, scaled: ScaledRatings, drawn: npt.NDArray[np.bool_]
) -> pd.DataFrame:
    """The per-player frame player_records reads: the scaled points (already shrunk once in
    ``scaled``), the possessions as recorded, and the draw flag."""
    return pd.DataFrame(
        {
            "player_id": table["player_id"].to_numpy(),
            "o": scaled.table["o_rapm"].to_numpy(),
            "d": scaled.table["d_rapm"].to_numpy(),
            "poss": (table["poss_o"] + table["poss_d"]).to_numpy(),
            "drawn": drawn,
        }
    )


def write_draws(out: Path, data: bytes, players: int, draws: int) -> FileRow:
    """Write draws.bin through a temporary name, then move it into place."""
    target = out / "draws.bin"
    temporary = target.with_name(target.name + ".tmp")
    temporary.write_bytes(data)
    os.replace(temporary, target)
    gzip_size = len(gzip.compress(data, compresslevel=9, mtime=0))
    return FileRow("draws.bin", players, len(data), gzip_size)


def meta_from_saved(main: Path, app: Path, draws_info: dict[str, Any]) -> dict[str, Any]:
    """meta.json from the saved files alone: which file feeds which tool is decided here, so it
    can be tested without the game data. ``draws_info`` describes the draws.bin of this run."""
    range_doc = load_json(app / RANGE_FILE)
    summary = load_json(app / SCALED_SUMMARY)
    phase3 = load_json(main / PHASE3_SUMMARY)
    factors_doc = phase3["parts"]["factors"]
    if list(phase3["heldout_seasons"]) != list(range_doc["seasons"]["heldout"]):
        raise ValueError("phase3 and range.json name different held-out seasons")
    outputs = main / "outputs"
    factors = pd.read_parquet(require_input(outputs / "phase3" / "factor_validation.parquet"))
    tests = build_tests(
        range_doc,
        summary,
        era=pd.read_parquet(require_input(outputs / "era_regression" / "summary.parquet")),
        three=pd.read_parquet(require_input(outputs / "phase5" / "three_summary.parquet")).iloc[0],
        usage=pd.read_parquet(require_input(outputs / "phase3" / "usage_validation.parquet")),
        factors=factors,
        scaled_rows=held_out_rows(pd.read_parquet(require_input(app / RANGE_ROWS))),
        unscaled_rows=pd.read_parquet(require_input(main / PHASE4_PROJECTION)).loc[
            :, ["season", "team_id", "net_hat", "net_actual"]
        ],
        pair=phase3["parts"]["usage"]["validation_pair"],
        train_last=last_train_season(factors_doc),
    )
    return meta_payload(
        range_doc=range_doc,
        ratings_doc=load_json(app / RATINGS_FILE),
        summary=summary,
        projection_doc=load_json(main / PHASE4_MODEL),
        sim_doc=load_json(main / SIM_MODEL),
        era_doc=load_json(main / ERA_MODEL),
        factors_doc={**factors_doc, "tiers": fit_tiers(factors_doc["tiers"])},
        tests=tests,
        style=style_test(factors, load_json(main / PHASE4_SUMMARY)["gate"]),
        draws_info=draws_info,
    )


def run(args: argparse.Namespace) -> list[FileRow]:
    """Build every file from the saved inputs and the databases, and write it under ``args.out``."""
    main: Path = args.main
    app: Path = args.app
    require_input(Path(args.db))
    range_doc = load_json(app / RANGE_FILE)
    ratings_doc = load_json(app / RATINGS_FILE)
    summary = load_json(app / SCALED_SUMMARY)
    factor = _check_shrink_once(range_doc, summary)
    table = pd.read_parquet(require_input(app / "outputs" / "app" / "ratings.parquet"))
    draw_arrays = np.load(require_input(app / "outputs" / "app" / "draws.npz"))
    check_saved_files_fit(
        range_doc,
        ratings_doc,
        table,
        np.asarray(draw_arrays["players"]),
        np.asarray(draw_arrays["draws_o"], dtype="float64"),
        np.asarray(draw_arrays["draws_d"], dtype="float64"),
    )
    ratings = AppRatings(
        table=table,
        level={str(k): as_float(v) for k, v in ratings_doc["level"].items()},
        home={str(k): as_float(v) for k, v in ratings_doc["home"].items()},
        draws_o=np.asarray(draw_arrays["draws_o"]),
        draws_d=np.asarray(draw_arrays["draws_d"]),
        seasons=tuple(ratings_doc["train_seasons"]),
        lam=as_float(ratings_doc["lam"]),
        seed=as_int(ratings_doc["seed"]),
        n_games=as_int(ratings_doc["n_games"]),
    )
    projection_doc = load_json(main / PHASE4_MODEL)
    sim_doc = load_json(main / SIM_MODEL)
    curve_doc = load_json(main / "models" / "phase3" / "usage_curve.json")
    processed = main / "data" / "processed"
    stints = read_stints(processed, LATEST_SEASON)
    shares = oncourt_shares(stints)
    scaled = scale_team_ratings(ratings, shares, factor)
    require_input(Path(args.current_db))
    season_doc = load_json(Path(args.season_model))
    coef = load_possession_coef(main / PHASE2_DIR)
    con = duckdb.connect(str(args.db), read_only=True)
    current: duckdb.DuckDBPyConnection | None = None
    try:
        # The conference map must match the 2018-19 schedule pattern it was checked on.
        check_conference_pattern(season_pairs(con, CONFERENCE_CHECK_SEASON))
        current = duckdb.connect(str(args.current_db), read_only=True)
        as_of = checked_as_of(
            str(args.as_of), last_played=last_played_date(current), today=date.today()
        )
        paces = pace_map({LATEST_SEASON: team_ratings(stints)})
        team_info = team_names(con, LATEST_SEASON)
        pace_by_team = {as_int(t): paces[(LATEST_SEASON, as_int(t))] for t in team_info["team_id"]}
        roster = roster_latest(con, LATEST_SEASON)
        names = log_names(con, LATEST_SEASON)
        last = last_minutes_season(con, LATEST_SEASON)
        on_court = last_on_court(processed, season_range(FIRST_FIELD_SEASON, LATEST_SEASON))
        last = {pid: max(last.get(pid, ""), on_court[pid]) for pid in on_court} | {
            pid: season for pid, season in last.items() if pid not in on_court
        }
        usage = latest_usage(con, as_float(curve_doc["k"]))
        # JamesOn Curry (201191) and any player with no possessions on a side: no draw column.
        drawn = ((table["poss_o"] > 0) & (table["poss_d"] > 0)).to_numpy()
        rated = rated_frame(table, scaled, drawn)
        # 2026-27: rosters, minutes and box-score pace from the current database only.
        now_info = split_names(team_names(current, ROSTER_SEASON))
        now_roster = current_roster_rows(current)
        now_minutes = current_minutes(current)
        now_paces = box_paces(current, ROSTER_SEASON, coef)
        last_now = last | {pid: ROSTER_SEASON for pid in now_minutes}
        players = player_records(
            rated,
            roster,
            names,
            last_now,
            usage,
            current_teams_by_player(now_roster),
            current=now_roster,
            season_players=latest_teams(con, LATEST_SEASON),
        )
        known = {as_int(p["id"]) for p in players}
        left_out = minutes_only_players(now_minutes, known, set(now_roster["player_id"].tolist()))
        if left_out:
            names_now = log_names(current, ROSTER_SEASON)
            listed = ", ".join(f"{names_now.get(pid, '?')} ({pid})" for pid in left_out)
            print(f"2026-27 minutes, no roster and no rating, left out of players.json: {listed}")
        teams_now = current_team_records(now_info, now_roster, now_minutes, now_paces)
        check_player_teams(players, teams_now, now_roster[["player_id", "team_id"]])
        past = season_range(FIRST_FIELD_SEASON, LATEST_SEASON)
        file_seasons = season_range(PBP_BACKFILL_FIRST_SEASON, LATEST_SEASON)
        season_files = [past_season_doc(con, processed, s, known) for s in file_seasons]
        current_file = current_season_file(teams_now, ordered_games(current_schedule(current)))
        field = field_seasons(con, processed, past)
        team_ids = {as_int(t) for t in team_info["team_id"]}
        units = units_payload(stints, LATEST_SEASON, known, team_ids)
    finally:
        con.close()
        if current is not None:
            current.close()
    draw_data, draw_error = draws_bytes(scaled, drawn)
    print(f"largest draw rounding error {draw_error:.6f} points (scale {DRAW_SCALE})")
    league_pace = as_float(np.mean(list(pace_by_team.values())))
    league = league_payload(scaled, ratings_doc, range_doc, projection_doc, curve_doc, league_pace)
    sim = sim_payload(sim_doc, summary)
    meta = meta_from_saved(
        main,
        app,
        draws_info={
            "file": "draws.bin",
            "players": as_int(drawn.sum()),
            "draws": as_int(ratings.draws_o.shape[0]),
            "scale": DRAW_SCALE,
        },
    )
    held = season_doc["heldout_seasons"]
    index = season_index(
        season_doc,
        [ROSTER_SEASON, *reversed(file_seasons)],
        heldout_text(held) if held else "",
    )
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = write_outputs(
        out,
        [
            Output("players.json", {"players": players}, len(players)),
            Output(
                "teams.json",
                {"season": ROSTER_SEASON, "asOf": as_of, "teams": teams_now},
                len(teams_now),
            ),
            Output("seasons/index.json", index, len(index["seasons"])),
            *[
                Output(f"seasons/{doc['season']}.json", doc, len(doc["games"]))
                for doc in [*season_files, current_file]
            ],
            Output("field.json", {"seasons": field}, len(field)),
            Output("league.json", league, 1),
            Output("sim.json", sim, 1),
            Output("units.json", units, len(units["teams"])),
            Output("meta.json", meta, len(meta["tests"])),
        ],
    )
    rows.append(write_draws(out, draw_data, int(drawn.sum()), as_int(ratings.draws_o.shape[0])))
    _print_table(rows)
    return rows


def _print_table(rows: Sequence[FileRow]) -> None:
    """One line per written file: rows, bytes and gzip bytes, as the era export prints them."""
    print(f"{'file':<16}{'rows':>8}{'bytes':>12}{'gzip bytes':>12}")
    for row in rows:
        print(f"{row.file:<16}{row.rows:>8}{row.size:>12}{row.gzip_size:>12}")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns 0 when every file was written."""
    parser = argparse.ArgumentParser(description="Export the team, rating and test files.")
    parser.add_argument("--db", type=Path, required=True, help="DuckDB file, opened read only")
    parser.add_argument(
        "--main", type=Path, required=True, help="folder with models/, outputs/, data/"
    )
    parser.add_argument(
        "--app", type=Path, required=True, help="folder with models/app, outputs/app"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="output folder, e.g. web/public/data"
    )
    parser.add_argument(
        "--current-db", type=Path, required=True, help="DuckDB with only the 2026-27 tables"
    )
    parser.add_argument(
        "--season-model", type=Path, required=True, help="models/app_season/season.json"
    )
    parser.add_argument("--as-of", required=True, help="YYYY-MM-DD the 2026-27 rosters were read")
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
