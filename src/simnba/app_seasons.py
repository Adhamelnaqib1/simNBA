"""The 2026-27 teams, the season files and the season index the site reads (contract version 5).

``app_export`` gathers the rows from the databases and the saved files; this module checks them and
builds the documents. It never imports ``app_export`` (that would be a circular import).

Pace of 2026-27 is the box-score estimate (``exposure.team_game_poss`` with the possession
coefficient saved in ``outputs/phase2/systems_summary.json``). The box estimate is higher than the
stint pace used for past seasons: on 2025-26 the mean difference is 0.48 possessions a game (box
minus stint, 30 teams, largest 1.89 for Charlotte). Game 0022500620 has no stints, so the
exporter's input leaves it out; the box score counts it. Without it Charlotte's box pace over its
81 games with stints is 99.78 against a stint pace of 97.90, a gap of 1.88 a game, so that game
does not explain the gap. The gap is kept, not corrected: no correction is fitted, and the page
does not claim the two are equal.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any, cast

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.app_range import Z95
from simnba.config import CURRENT_SEASON, season_id
from simnba.exposure import team_game_poss
from simnba.games import PLAYED_PREDICATE

FloatArray = npt.NDArray[np.float64]

# A team plays five players for 48 minutes: 240 minutes a game, in tenths for exact sums.
TEAM_MINUTES = 240.0
REGULATION = 48.0
TENTHS_PER_TEAM = 2400
# The regular season: game ids starting 002 in the schedule (in-season and neutral games included).
REGULAR_PREFIX = "002"
GAMES_PER_TEAM = 82

# Franchise id to conference. Neither the game log nor the schedule holds a conference, so this
# map comes from knowledge. It was checked on the 2018-19 game log: every pair of teams in
# different conferences plays exactly 2 games, and every pair in one conference plays 3 or 4
# (check_conference_pattern). Ids are franchise ids, so a renamed or moved team keeps its id.
CONFERENCE_BY_FRANCHISE: dict[int, str] = {
    1610612737: "East",  # Atlanta Hawks
    1610612738: "East",  # Boston Celtics
    1610612751: "East",  # Brooklyn Nets (New Jersey Nets before 2012-13)
    1610612766: "East",  # Charlotte Hornets
    1610612741: "East",  # Chicago Bulls
    1610612739: "East",  # Cleveland Cavaliers
    1610612765: "East",  # Detroit Pistons
    1610612754: "East",  # Indiana Pacers
    1610612748: "East",  # Miami Heat
    1610612749: "East",  # Milwaukee Bucks
    1610612752: "East",  # New York Knicks
    1610612753: "East",  # Orlando Magic
    1610612755: "East",  # Philadelphia 76ers
    1610612761: "East",  # Toronto Raptors
    1610612764: "East",  # Washington Wizards
    1610612742: "West",  # Dallas Mavericks
    1610612743: "West",  # Denver Nuggets
    1610612744: "West",  # Golden State Warriors
    1610612745: "West",  # Houston Rockets
    1610612746: "West",  # LA Clippers
    1610612747: "West",  # Los Angeles Lakers
    1610612750: "West",  # Minnesota Timberwolves
    1610612740: "West",  # New Orleans Pelicans
    1610612760: "West",  # Oklahoma City Thunder (Seattle SuperSonics before 2008-09)
    1610612756: "West",  # Phoenix Suns
    1610612757: "West",  # Portland Trail Blazers
    1610612758: "West",  # Sacramento Kings
    1610612759: "West",  # San Antonio Spurs
    1610612762: "West",  # Utah Jazz
    1610612763: "West",  # Memphis Grizzlies
}

# Franchise ids whose conference differs by season. New Orleans (1610612740) was in the East in
# 2002-03 and 2003-04, the only change to the map from 1996-97 to 2006-07: the game log meets
# every East team 3 or 4 times and every West team twice (the old rule, checked on the real log).
CONFERENCE_EXCEPTIONS: dict[tuple[str, int], str] = {
    ("2002-03", 1610612740): "East",
    ("2003-04", 1610612740): "East",
}
# The seasons whose schedule the old rule is checked on (their conference map is season by season).
OLD_CONFERENCE_SEASONS = tuple(f"{y}-{str(y + 1)[-2:]}" for y in range(1996, 2007))
# Allowed meetings of two teams, by the number of games a team plays (1996-97 to 2006-07): across
# conferences, then within one. Measured on the game log: the 82-game seasons have exactly 2 across
# and a pair at 5 within in each 29-team season; the 50-game lockout season 1998-99 has 0 or 1
# across and 3 or 4 within.
OLD_SCHEDULE_RULES: dict[int, tuple[tuple[int, ...], tuple[int, ...]]] = {
    82: ((2,), (3, 4, 5)),
    50: ((0, 1), (3, 4)),
}


def season_pairs(con: duckdb.DuckDBPyConnection, season: str) -> list[tuple[int, int]]:
    """One (team, team) pair per played regular-season game of ``season``, from the game log.

    A game with other than two team rows is an error. Used to check the conference map against
    a real season's schedule pattern.
    """
    rows = con.execute(
        "SELECT game_id, CAST(team_id AS BIGINT) FROM raw_leaguegamelog__t "
        f"WHERE season = ? AND season_id = ? AND {PLAYED_PREDICATE}",
        [season, season_id(season)],
    ).fetchall()
    by_game: dict[str, list[int]] = {}
    for game_id, team_id in rows:
        by_game.setdefault(str(game_id), []).append(int(team_id))
    pairs: list[tuple[int, int]] = []
    for game_id, teams in by_game.items():
        if len(teams) != 2:
            raise ValueError(f"{season}: game {game_id} has {len(teams)} team rows, expected 2")
        pairs.append((teams[0], teams[1]))
    return pairs


def last_played_date(con: duckdb.DuckDBPyConnection) -> date:
    """The date of the last played 2026-27 game: the rosters cannot be read before it."""
    row = con.execute(
        "SELECT MAX(CAST(game_date AS DATE)) FROM raw_leaguegamelog__t "
        f"WHERE season = ? AND {PLAYED_PREDICATE}",
        [CURRENT_SEASON],
    ).fetchone()
    if row is None or row[0] is None:
        raise ValueError(f"no played {CURRENT_SEASON} game in the game log")
    return cast(date, row[0])


def conference_of(team_id: int, season: str) -> str:
    """The conference of a franchise id in ``season``; an id outside the map is an error."""
    if (season, team_id) in CONFERENCE_EXCEPTIONS:
        return CONFERENCE_EXCEPTIONS[(season, team_id)]
    if team_id not in CONFERENCE_BY_FRANCHISE:
        raise ValueError(f"team {team_id} is not in the conference map")
    return CONFERENCE_BY_FRANCHISE[team_id]


def season_conference_map(season: str, team_ids: Sequence[int]) -> dict[int, str]:
    """The conference of each franchise id in ``season``, for a check of one season's schedule."""
    return {t: conference_of(t, season) for t in team_ids}


def check_conference_pattern(
    games: Sequence[tuple[int, int]], conf: Mapping[int, str] = CONFERENCE_BY_FRANCHISE
) -> None:
    """Refuse a set of played games that breaks the schedule rule the map was checked against.

    ``games`` holds one (team, team) pair per game, in either order. Two teams in different
    conferences meet exactly twice; two teams in one conference meet three or four times.
    """
    _check_pairs(games, conf, across=(2,), within=(3, 4))


def check_past_conference_pattern(
    games: Sequence[tuple[int, int]], conf: Mapping[int, str], games_per_team: int
) -> None:
    """Refuse an old season's games that break the rule for its length (OLD_SCHEDULE_RULES).

    Used for 1996-97 to 2006-07, where the conference of a franchise may differ by season (the
    New Orleans exception). A season length with no rule is an error.
    """
    if games_per_team not in OLD_SCHEDULE_RULES:
        raise ValueError(f"no schedule rule for {games_per_team} games a team")
    across, within = OLD_SCHEDULE_RULES[games_per_team]
    _check_pairs(games, conf, across=across, within=within)


def _check_pairs(
    games: Sequence[tuple[int, int]],
    conf: Mapping[int, str],
    *,
    across: tuple[int, ...],
    within: tuple[int, ...],
) -> None:
    """Every pair of teams meets as many times as its conferences allow: ``across`` for teams in
    different conferences, ``within`` for teams in one conference."""
    meetings: Counter[tuple[int, int]] = Counter()
    for a, b in games:
        if a == b:
            raise ValueError(f"team {a} plays itself")
        meetings[(min(a, b), max(a, b))] += 1
    teams = sorted({t for game in games for t in game})
    for i, a in enumerate(teams):
        for b in teams[i + 1 :]:
            n = meetings.get((a, b), 0)
            if _conf(a, conf) != _conf(b, conf):
                if n not in across:
                    raise ValueError(
                        f"teams {a} and {b} meet {n} times across conferences, "
                        f"expected {_one_of(across)}"
                    )
            elif n not in within:
                raise ValueError(
                    f"teams {a} and {b} meet {n} times in one conference, "
                    f"expected {_one_of(within)}"
                )


def _one_of(values: tuple[int, ...]) -> str:
    """The allowed counts in words: "2", "3 or 4", "3, 4 or 5"."""
    words = [str(v) for v in values]
    return words[0] if len(words) == 1 else f"{', '.join(words[:-1])} or {words[-1]}"


def _conf(team_id: int, conf: Mapping[int, str]) -> str:
    if team_id not in conf:
        raise ValueError(f"team {team_id} is not in the conference map")
    return conf[team_id]


# ---------------------------------------------------------------- minutes


def team_minutes(share_o: FloatArray, share_d: FloatArray) -> FloatArray:
    """Minutes per game for one team's players, in tenths, summing to 240.0 exactly.

    A player's minutes are 48 times the mean of his offence and defence shares, because the shares
    of one team sum to 5 players on court on each side. The raw values are rounded to tenths by
    largest remainder, so the total is exactly 2400 tenths and the rounding is the least possible.
    """
    if share_o.shape != share_d.shape or share_o.ndim != 1:
        raise ValueError("offence and defence shares must be one vector per team, of one length")
    for side, shares in (("offence", share_o), ("defence", share_d)):
        if abs(float(shares.sum()) - 5.0) > 1e-6:
            raise ValueError(f"{side} shares of a team must sum to 5, got {shares.sum():.9f}")
    tenths = REGULATION * 10.0 * (share_o + share_d) / 2.0
    floors = np.floor(tenths)
    short = int(round(TENTHS_PER_TEAM - floors.sum()))
    # Largest remainder; ties go to the earlier row so the same inputs always give the same bytes.
    order = np.argsort(-(tenths - floors), kind="stable")
    floors[order[:short]] += 1.0
    return floors / 10.0


def keep_played(minutes: FloatArray) -> npt.NDArray[np.bool_]:
    """Players with minutes above 0.0 after rounding; the rest are left out of the roster."""
    return np.asarray(minutes > 0.0, dtype=bool)


def allocate_minutes(weights: Mapping[int, float]) -> dict[int, float]:
    """A current team's minutes a game for each player with minutes, from his season minutes.

    ``weights`` holds each rostered player's minutes over the whole season, for any team he
    played for. The shares are scaled to 240.0 with the largest-remainder rule. A player with no
    minutes gets no slot. A team with no minutes at all, or a player who would average more than
    48 minutes, is an error: nothing is clipped.
    """
    if not weights:
        raise ValueError("a team has no players to allocate minutes to")
    ids = sorted(weights)
    values = np.array([float(weights[p]) for p in ids], dtype=np.float64)
    if (values < 0).any():
        raise ValueError("a player has negative minutes")
    total = float(values.sum())
    if total <= 0.0:
        raise ValueError("a team has no minutes this season, so it cannot total 240")
    shares = 5.0 * values / total
    minutes = team_minutes(shares, shares)
    if (minutes > REGULATION).any():
        worst = ids[int(np.argmax(minutes))]
        raise ValueError(
            f"player {worst} would average {float(minutes.max()):.1f} minutes, above 48"
        )
    keep = keep_played(minutes)
    return {p: float(m) for p, m, k in zip(ids, minutes, keep, strict=True) if k}


# ---------------------------------------------------------------- 2026-27 rosters and teams


def check_current_rosters(roster: pd.DataFrame, team_ids: set[int]) -> None:
    """Refuse a roster table that is incomplete, doubled or names a team outside the season.

    Every team has at least one roster row, every row names a player and a team, and no player
    is on the roster twice (a trade shows as one row on the current team only).
    """
    if roster[["player_id", "team_id"]].isna().any().any():
        raise ValueError("a roster row is missing its player or team id")
    rostered = {int(t) for t in roster["team_id"]}
    unknown = sorted(rostered - team_ids)
    if unknown:
        raise ValueError(f"team {unknown[0]} is on a roster but not in the season's teams")
    missing = sorted(team_ids - rostered)
    if missing:
        raise ValueError(f"team {missing[0]} has no roster")
    dupes = roster["player_id"].astype("int64")
    doubled = sorted(set(dupes[dupes.duplicated()].tolist()))
    if doubled:
        raise ValueError(f"player {doubled[0]} is on the roster more than once")


def current_team_records(
    team_info: pd.DataFrame,
    roster: pd.DataFrame,
    minutes: Mapping[int, float],
    paces: Mapping[int, float],
) -> list[dict[str, Any]]:
    """teams.json rows for 2026-27: each team's roster with minutes allocated from season minutes.

    ``team_info`` has team_id, abbr, city and name (the nickname). ``roster`` has player_id and
    team_id, one row per rostered player. ``minutes`` maps each player to his season minutes for
    any team; ``paces`` maps each team to its possessions a game. Players with no minutes get no
    slot. Sorted by abbreviation, as team_records sorts them.
    """
    team_ids = {int(t) for t in team_info["team_id"]}
    check_current_rosters(roster, team_ids)
    out: list[dict[str, Any]] = []
    for team_key, grp in roster.groupby("team_id"):
        tid = int(str(team_key))
        weights = {int(p): float(minutes.get(int(p), 0.0)) for p in grp["player_id"]}
        slots = allocate_minutes(weights)
        if tid not in paces:
            raise ValueError(f"team {tid} has no pace")
        info = team_info[team_info["team_id"] == tid].iloc[0]
        roster_out = [{"playerId": p, "minutes": m} for p, m in slots.items()]
        roster_out.sort(key=lambda s: (-float(s["minutes"]), int(s["playerId"])))
        out.append(
            {
                "id": tid,
                "abbr": str(info["abbr"]),
                "city": str(info["city"]),
                "name": str(info["name"]),
                "pace": float(paces[tid]),
                "roster": roster_out,
            }
        )
    return sorted(out, key=lambda t: str(t["abbr"]))


def newest_names(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    """One row per player with name and position from the newer roster where he is on it."""
    cols = ["player_id", "name", "pos"]
    combined = pd.concat([old[cols], new[cols]], ignore_index=True)
    return combined.drop_duplicates("player_id", keep="last").reset_index(drop=True)


# ---------------------------------------------------------------- games and season files


def ordered_games(schedule: pd.DataFrame) -> list[tuple[int, int]]:
    """Games as (home team id, away team id), in date order then game id order.

    ``schedule`` has game_id, game_date, home_team_id and away_team_id, one row per game.
    """
    ordered = schedule.sort_values(["game_date", "game_id"], kind="stable")
    return [
        (int(h), int(a))
        for h, a in zip(ordered["home_team_id"], ordered["away_team_id"], strict=True)
    ]


def _season_teams(teams: Sequence[Mapping[str, Any]], season: str) -> list[dict[str, Any]]:
    """Each team with its conference in ``season``; an id outside the map is an error."""
    return [{**dict(t), "conf": conference_of(int(t["id"]), season)} for t in teams]


def _positions(teams: Sequence[Mapping[str, Any]]) -> dict[int, int]:
    return {int(t["id"]): i for i, t in enumerate(teams)}


def season_file(
    season: str,
    teams: Sequence[Mapping[str, Any]],
    records: Mapping[int, tuple[int, int]],
    games: Sequence[tuple[int, int]],
) -> dict[str, Any]:
    """seasons/<season>.json for a past season: teams with conference and record, and the games.

    ``records`` maps each team to its (wins, losses) from the game log. Each team must appear in
    the games as many times as it has wins plus losses, or the schedule and the game log disagree.
    """
    rows = _season_teams(teams, season)
    position = _positions(rows)
    if set(records) != set(position):
        raise ValueError(f"{season}: the records and the teams differ")
    counts: Counter[int] = Counter(team for game in games for team in game)
    for team_id, (wins, losses) in records.items():
        if counts[team_id] != wins + losses:
            raise ValueError(
                f"{season}: team {team_id} has {counts[team_id]} games in the schedule and "
                f"{wins + losses} in the game log"
            )
    for row in rows:
        wins, losses = records[int(row["id"])]
        row["record"] = {"w": wins, "l": losses}
    return {
        "season": season,
        "teams": rows,
        "games": [[position[h], position[a]] for h, a in games],
    }


def current_season_file(
    teams: Sequence[Mapping[str, Any]],
    games: Sequence[tuple[int, int]],
    games_per_team: int = GAMES_PER_TEAM,
) -> dict[str, Any]:
    """seasons/2026-27.json: the same teams as teams.json, no records yet, every regular game.

    Each team must play ``games_per_team`` games in the schedule. Records are null, since no
    season is over.
    """
    rows = _season_teams(teams, CURRENT_SEASON)
    position = _positions(rows)
    counts: Counter[int] = Counter(team for game in games for team in game)
    if set(counts) != set(position):
        raise ValueError("the schedule's teams differ from the 2026-27 teams")
    for team_id in sorted(position):
        if counts[team_id] != games_per_team:
            raise ValueError(
                f"team {team_id} plays {counts[team_id]} games, expected {games_per_team} games"
            )
    for row in rows:
        row["record"] = None
    return {
        "season": CURRENT_SEASON,
        "teams": rows,
        "games": [[position[h], position[a]] for h, a in games],
    }


# ---------------------------------------------------------------- season index


def _expected_verdict(z: float) -> str:
    """The contract's rule: |z| below the 95% tie band is a tie; otherwise the sign decides."""
    if abs(z) < Z95:
        return "ties"
    return "beats" if z > 0 else "loses"


def season_index(
    season_doc: Mapping[str, Any], seasons: Sequence[str], heldout: str
) -> dict[str, Any]:
    """seasons/index.json: the seasons newest first, the season model and its held-out test.

    ``season_doc`` is season.json; its held-out block is the test. ``heldout`` is the text naming
    the held-out seasons (app_export.heldout_text). A season.json without a held-out block is
    refused, since the page would have no test to show.
    """
    held = season_doc.get("heldout")
    if held is None:
        raise ValueError("season.json has no held-out block (heldout is null), so it is refused")
    ordered = list(seasons)
    if len(set(ordered)) != len(ordered) or ordered != sorted(ordered, reverse=True):
        raise ValueError("seasons must be unique and newest first")
    z = float(held["z"])
    verdict = str(held["verdict"])
    expected = _expected_verdict(z)
    if verdict != expected:
        raise ValueError(f"season test verdict {verdict} disagrees with z {z:.3f} ({expected})")
    miss = season_doc["miss_sd"]["net"]
    return {
        "seasons": ordered,
        "model": {
            "hca": float(season_doc["hca"]),
            "sigma": float(season_doc["sigma"]),
            "missSd": float(miss),
            "sims": int(season_doc["sims"]),
            "seed": int(season_doc["seed"]),
        },
        "test": {
            "rmse": float(held["rmse"]),
            "baselineRmse": float(held["baseline_rmse"]),
            "z": z,
            "verdict": verdict,
            "n": int(held["n"]),
            "held": int(held["coverage"]["held"]),
            "heldout": heldout,
        },
    }


# ---------------------------------------------------------------- database reads (2026-27)


def current_roster_rows(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The 2026-27 CommonTeamRoster rows: team_id, player_id, name and position."""
    return con.execute(
        "SELECT CAST(team_id AS BIGINT) AS team_id, CAST(player_id AS BIGINT) AS player_id, "
        "player AS name, position AS pos "
        "FROM raw_commonteamroster__commonteamroster WHERE season = ?",
        [CURRENT_SEASON],
    ).df()


def current_minutes(con: duckdb.DuckDBPyConnection) -> dict[int, float]:
    """Each player's 2026-27 minutes over every team he played for (rows with minutes above 0)."""
    rows = con.execute(
        'SELECT CAST(player_id AS BIGINT), SUM("min") FROM raw_leaguegamelog__p '
        'WHERE season = ? AND "min" > 0 GROUP BY player_id',
        [CURRENT_SEASON],
    ).fetchall()
    return {int(pid): float(total) for pid, total in rows}


def current_schedule(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The 2026-27 regular-season schedule (game ids starting 002): one row per game.

    Columns: game_id, game_date, home_team_id, away_team_id. The home side is the one the
    schedule names; in-season and neutral games are included.
    """
    return con.execute(
        "SELECT game_id, CAST(CAST(game_date_est AS TIMESTAMP) AS DATE) AS game_date, "
        "CAST(home_team__team_id AS BIGINT) AS home_team_id, "
        "CAST(away_team__team_id AS BIGINT) AS away_team_id "
        "FROM raw_scheduleleaguev2__seasongames "
        "WHERE season = ? AND left(game_id, 3) = ?",
        [CURRENT_SEASON, REGULAR_PREFIX],
    ).df()


def game_dates(con: duckdb.DuckDBPyConnection, season: str) -> pd.DataFrame:
    """Each played regular-season game of a past season with its date: game_id, game_date."""
    return con.execute(
        "SELECT game_id, MIN(CAST(game_date AS DATE)) AS game_date "
        "FROM raw_leaguegamelog__t WHERE season = ? AND season_id = ? AND "
        f"{PLAYED_PREDICATE} GROUP BY game_id",
        [season, season_id(season)],
    ).df()


def box_paces(con: duckdb.DuckDBPyConnection, season: str, coef: float) -> dict[int, float]:
    """Possessions a game for each team from the box score (exposure.team_game_poss)."""
    poss = team_game_poss(con, [season], coef)
    means = poss.groupby("team_id")["poss"].mean()
    return {int(str(t)): float(v) for t, v in means.items()}
