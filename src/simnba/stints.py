"""Stints: constant 5-v-5 lineups with the points and possessions scored in each.

Inputs are GameRotation (``in_time_real`` / ``out_time_real``, tenths of a second of elapsed game
time) for both teams and PlayByPlayV3 rows for one game. Tier: play-by-play (1996-97 onwards in
this project's backfill).

Output layout (one row per stint with exactly five home and five away players)
    ``game_id, stint, start, end`` (seconds of elapsed game time; ``stint`` is the index among
    *all* stints of the game, so an excluded stint leaves a gap), ``home_team_id, away_team_id``,
    ``home_p1..home_p5`` and ``away_p1..away_p5`` (person ids, sorted ascending), ``home_pts,
    away_pts, home_poss, away_poss``, and four game-level columns repeated on every row:
    ``n_excluded_stints, excluded_home_pts, excluded_away_pts`` (stints without 5 + 5 players are
    counted and left out, never padded; their points and possessions are kept here so kept plus
    excluded always equals the final score) and ``n_ft_undetermined``.

Stint boundaries are the union of the in and out times of both teams' rotation intervals of
positive length (a zero-length interval means the player never was on court, so it cannot change
the lineup). A stint covers ``(start, end]``: an event exactly at a substitution belongs to the
earlier stint, as does any event past the last boundary.

Elapsed time. Periods 1-4 last 720 s, each overtime 300 s:
``elapsed = start_of_period + (period_length - clock_seconds)``.

Rotation integrity (season runner only, :func:`build_season_stints`). A game is skipped, with the
reason ``rotation spell runs backwards`` or ``rotation minutes do not add up``, when for either
team a spell ends before it starts or the team's distinct spells (an exact repeat counts once) do
not sum to exactly five players for the whole game (5 x the game length, 4 x 12 minutes plus 5 per
overtime period played). Such rotations are broken source data. They are counted as skipped, never
repaired.

Rows are taken in ``action_id`` order, the order of the response. ``action_number`` is not
chronological (in 2023-24 the clock runs backwards under it in 1,144 of 1,230 games, under
``action_id`` in none).

Points are the changes of ``score_home`` / ``score_away`` between consecutive scoring rows (V3
fills the score only on scoring and bookkeeping rows; the rows that carry one are ordered by total
points, which survives rows filed out of order). A score that goes down is an error. A point is
placed at the time of its row, except free throws: they are placed at the time of the foul that
awarded them (found by walking back over free throws, substitutions, timeouts and replays to a
foul by the other team; later free throws of a trip link to the previous free throw of the trip).
When no foul can be found the free throw keeps its own time and ``ft_undetermined`` counts it.

Possessions are credited to the team that had the ball when it ended, one per ending event:

* a made field goal, unless a ``Free Throw 1 of 1`` of the same team follows at the same clock
  (an and-one, which ends at its free throw instead);
* the last free throw of a trip when made (``Free Throw n of n``), unless the trip keeps the ball
  with the shooting team: flagrant and clear-path free throws, and trips awarded by a Flagrant,
  Clear Path, Transition Take or Away From Play foul (read from the awarding foul's ``sub_type``).
  A missed last free throw of such a trip leaves no pending miss. Technical free throws never
  end or start anything;
* a defensive rebound after a missed field goal or a missed last free throw (the miss is held as
  pending until a rebound row, and an offensive rebound just drops it). A rebound row with
  ``team_id`` 0 is a team rebound; the team is then in ``person_id``. Rebounds with no pending
  miss (after a missed first free throw, for example) are dead-ball and credit nothing;
* a turnover (including offensive-foul turnovers; steal and block rows have an empty
  ``action_type`` and are ignored);
* the end of a period: the team holding the ball gets one more possession.

The ball holder is tracked through the period: the shooter after a shot or a rebound (a team
rebound by the shooting team at 0:00 after a buzzer heave leaves the shooting team holding it),
the free-throw shooter during a trip, and the opponent of the team whose possession an ending
event just closed. A possession with no ending event by the buzzer is therefore credited to the
holder, whether it is a shot that never got a rebound row or simply the ball with no shot. The
exception is a holder who got the ball by an ending event at 0:00.0 itself (made field goal, last
free throw, turnover or defensive rebound at the buzzer): there is no time to use it, so nothing
more is credited. Any time left, even 0.1 s, counts. Periods with no live-ball action credit
nothing.

A pending miss that meets a field goal, free throw trip or turnover by the other team without a
rebound row in between is resolved as if the other team had rebounded it. Trips cut short by a
violation (a double-lane jump ball) credit nothing for the lost free throw. The result is a
diagnostic against the M1 formula ``fga + c * fta - oreb + tov`` (:func:`possession_diagnostic`)
and the NBA's own team possessions, not a model input. (An earlier hypothesis that the gap to M1
came from team rebounds missing in the box score is withdrawn: the gap was the possession in
progress at the buzzer, which the first version left uncredited.)
"""

import re
from collections.abc import Iterable
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from simnba.config import season_start_year
from simnba.games import PLAYED_PREDICATE

REGULATION_PERIOD_TENTHS = 7200
OVERTIME_PERIOD_TENTHS = 3000
REGULATION_PERIODS = 4

_CLOCK_RE = re.compile(r"^PT(\d+)M(\d+(?:\.\d+)?)S$")
_FT_RE = re.compile(r"^Free Throw (?:(Flagrant|Clear Path) )?(\d) of (\d)$")
_ROTATION_COLUMNS = ("game_id", "team_id", "person_id", "in_time_real", "out_time_real")
_PBP_COLUMNS = (
    "game_id",
    "action_id",
    "action_number",
    "clock",
    "period",
    "team_id",
    "person_id",
    "score_home",
    "score_away",
    "action_type",
    "sub_type",
)
_EVENT_COLUMNS = ["time", "period", "home_pts", "away_pts", "home_poss", "away_poss"]
_PLAYERS = [f"{side}_p{i}" for side in ("home", "away") for i in range(1, 6)]
_STINT_COLUMNS = [
    "game_id",
    "stint",
    "start",
    "end",
    "home_team_id",
    "away_team_id",
    *_PLAYERS,
    "home_pts",
    "away_pts",
    "home_poss",
    "away_poss",
    "n_excluded_stints",
    "excluded_home_pts",
    "excluded_away_pts",
    "excluded_home_poss",
    "excluded_away_poss",
    "n_ft_undetermined",
]
# Rows a free-throw foul search may step over; anything else means the foul is not adjacent.
_FT_SKIPPABLE = frozenset(
    {"Free Throw", "Substitution", "Timeout", "Instant Replay", "Ejection", "Violation", ""}
)
# Fouls after which the fouled team keeps the ball once the free throws are done (sub_type
# prefixes in PBP V3; ``Personal Take`` is an ordinary bonus foul and is not in the list).
_RETAINING_FOULS = ("Flagrant", "Clear Path", "Transition Take", "Away From Play")
_FT_TRIP_LOOKBACK = 12
# Skip reasons from the season runner. Constant text (no numbers) so the counts by reason in
# phase 3 stay stable from game to game.
ROTATION_RUNS_BACKWARDS = "rotation spell runs backwards"
ROTATION_MINUTES_DO_NOT_ADD_UP = "rotation minutes do not add up"
# Old PBP files some Charlotte team rows (team_id 0) with New Orleans' id in person_id, although
# Charlotte's id in those games is 1610612766. The remap applies only when New Orleans is not one
# of the game's two teams, so a game with New Orleans playing is never changed.
CHARLOTTE_ID = 1610612766
NEW_ORLEANS_ID = 1610612740


class StintError(ValueError):
    """Raised when rotation or play-by-play input for a game is malformed or inconsistent."""


def elapsed_tenths(period: int, clock: str) -> int:
    """Return elapsed game time in tenths of a second for a V3 ``period`` and ``clock``.

    ``clock`` looks like ``"PT11M45.00S"`` and counts down; overtime periods last 300 s.
    Raises StintError for a malformed clock, a period below 1, or a clock longer than the period.
    """
    if period < 1:
        raise StintError(f"invalid period {period}")
    match = _CLOCK_RE.match(clock)
    if match is None:
        raise StintError(f"invalid clock {clock!r}")
    left = round((int(match.group(1)) * 60 + float(match.group(2))) * 10)
    length = REGULATION_PERIOD_TENTHS if period <= REGULATION_PERIODS else OVERTIME_PERIOD_TENTHS
    if left > length:
        raise StintError(f"clock {clock!r} is longer than period {period}")
    if period <= REGULATION_PERIODS:
        before = (period - 1) * REGULATION_PERIOD_TENTHS
    else:
        before = (
            REGULATION_PERIODS * REGULATION_PERIOD_TENTHS
            + (period - REGULATION_PERIODS - 1) * OVERTIME_PERIOD_TENTHS
        )
    return before + length - left


def _require(df: pd.DataFrame, columns: Iterable[str], name: str) -> None:
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise StintError(f"{name} is missing columns {missing}")


def _score_changes(pbp: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row home and away points from the running score on scoring rows.

    A row's score is the score after that event, but rows are not always filed in the order the
    points were scored (a technical free throw can follow the next trip's free throws in the
    response). So the rows that carry a score are put in order of total points and each row's
    points are its difference from the row before. ``Instant Replay`` rows are filed late with
    the score of the moment they refer to, and a few period-start rows already show the score
    after the period's first basket; neither ever scores, so both are left out. A score that goes
    down in that order (one team losing points) is an error.
    """
    n = len(pbp)
    home = pd.to_numeric(pbp["score_home"], errors="coerce").to_numpy("float64")
    away = pd.to_numeric(pbp["score_away"], errors="coerce").to_numpy("float64")
    replay = pbp["action_type"].fillna("").isin(["Instant Replay", "period"]).to_numpy()
    rows = np.flatnonzero(~replay & ~np.isnan(home) & ~np.isnan(away))
    order = rows[np.argsort(home[rows] + away[rows], kind="stable")]
    out = []
    for score in (home, away):
        diff = np.diff(score[order], prepend=0).astype("int64")
        if (diff < 0).any():
            at = int(pbp["action_id"].iloc[order[int(np.flatnonzero(diff < 0)[0])]])
            raise StintError(f"a team's score goes down at action_id {at}")
        points = np.zeros(n, dtype="int64")
        points[order] = diff
        out.append(points)
    return out[0], out[1]


def _is_and_one(
    i: int,
    period: np.ndarray,
    clock: np.ndarray,
    atype: np.ndarray,
    sub: np.ndarray,
    team: np.ndarray,
) -> bool:
    """True if a ``Free Throw 1 of 1`` by the same team follows row ``i`` at the same clock."""
    j = i + 1
    while j < len(period) and period[j] == period[i] and clock[j] == clock[i]:
        if atype[j] == "Free Throw" and sub[j] == "Free Throw 1 of 1" and team[j] == team[i]:
            return True
        j += 1
    return False


def _free_throw_context(
    time: np.ndarray, atype: np.ndarray, sub: np.ndarray, team: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return, per row, the attribution time, an undetermined flag and a ball-retained flag.

    Only free-throw rows differ from the row's own time. A trip is retained (the shooting team
    keeps the ball after its last free throw) when the free throw itself is flagrant or clear
    path, or the foul that awarded it is in :data:`_RETAINING_FOULS`.
    """
    placed = time.copy()
    undetermined = np.zeros(len(time), dtype=bool)
    retained = np.zeros(len(time), dtype=bool)
    for row in np.flatnonzero(atype == "Free Throw"):
        i = int(row)
        match = _FT_RE.match(sub[i])
        linked = _linked_trip_row(i, atype, sub, team)
        if linked is not None:
            placed[i], retained[i] = placed[linked], retained[linked]
        else:
            foul = _foul_row(i, atype, team)
            if foul is None:
                undetermined[i] = True
            else:
                placed[i] = time[foul]
                retained[i] = sub[foul].startswith(_RETAINING_FOULS)
        retained[i] |= match is not None and match.group(1) is not None
    return placed, undetermined, retained


def _linked_trip_row(i: int, atype: np.ndarray, sub: np.ndarray, team: np.ndarray) -> int | None:
    """Row of the previous free throw of the trip (``n - 1 of m``); None for the first one."""
    match = _FT_RE.match(sub[i])
    if match is None or int(match.group(2)) == 1:
        return None
    wanted = f"{match.group(1) + ' ' if match.group(1) else ''}{int(match.group(2)) - 1} of"
    for j in range(i - 1, max(i - _FT_TRIP_LOOKBACK, 0) - 1, -1):
        if atype[j] == "Free Throw" and team[j] == team[i] and wanted in sub[j]:
            return j
    return None


def _foul_row(i: int, atype: np.ndarray, team: np.ndarray) -> int | None:
    """Row of the foul by the other team that awarded free throw ``i``, or None."""
    for j in range(i - 1, -1, -1):
        if atype[j] == "Foul" and team[j] != team[i]:
            return j
        if atype[j] != "Foul" and atype[j] not in _FT_SKIPPABLE:
            return None
    return None


class _Possessions:
    """Possession credits per event row, with the pending-miss and ball-holder state."""

    def __init__(self, n: int, home_team_id: int, away_team_id: int) -> None:
        self.home_id = home_team_id
        self.away_id = away_team_id
        self.home = np.zeros(n, dtype="int64")
        self.away = np.zeros(n, dtype="int64")
        # team whose missed shot or last free throw awaits a rebound
        self.pending: int | None = None
        # team with the ball in this period, and when it got it by an ending event (-1: unknown)
        self.holder: int | None = None
        self.since = -1

    def _other(self, who: int) -> int:
        if who == self.home_id:
            return self.away_id
        if who == self.away_id:
            return self.home_id
        raise StintError(f"event from team {who}, expected {self.home_id} or {self.away_id}")

    def credit(self, i: int, who: int) -> None:
        """Credit one possession to team ``who`` at row ``i``."""
        self._other(who)
        if who == self.home_id:
            self.home[i] += 1
        else:
            self.away[i] += 1

    def end(self, i: int, t: int, who: int) -> None:
        """Team ``who`` ends its possession at time ``t``; the other team gets the ball."""
        self.credit(i, who)
        self.holder, self.since = self._other(who), t

    def resolve(self, i: int, t: int, who: int) -> None:
        """Settle a pending miss when team ``who`` acts without a rebound row in between."""
        if self.pending is not None and self.pending != who:
            self.end(i, t, self.pending)  # the rebound row is missing: the other team has it
        self.pending = None

    def made_shot(self, i: int, t: int, who: int, and_one: bool) -> None:
        """A made field goal ends the possession, unless its and-one free throw will."""
        self.resolve(i, t, who)
        if and_one:
            self.holder = who
        else:
            self.end(i, t, who)

    def missed_shot(self, i: int, t: int, who: int) -> None:
        """A missed field goal is pending until the rebound."""
        self.resolve(i, t, who)
        self.pending, self.holder = who, who

    def rebound(self, i: int, t: int, who: int) -> None:
        """A rebound by ``who``: defensive if a miss by the other team is pending."""
        if self.pending is None:
            return  # dead-ball rebound
        if self.pending != who:
            self.end(i, t, self.pending)
        self.holder, self.pending = who, None

    def turnover(self, i: int, t: int, who: int) -> None:
        """A turnover ends the possession."""
        self.resolve(i, t, who)
        self.end(i, t, who)

    def free_throw(
        self, i: int, t: int, who: int, sub_type: str, made: bool, retained: bool
    ) -> None:
        """A free throw: only the last of a trip ends, or leaves pending, a possession."""
        match = _FT_RE.match(sub_type)
        if match is None:  # technical free throws keep the ball and the pending state
            return
        self.resolve(i, t, who)
        self.holder = who
        if match.group(2) != match.group(3) or retained:
            return
        if made:
            self.end(i, t, who)
        else:
            self.pending = who

    def period_boundary(self, i: int, t: int, ended: bool) -> None:
        """A period started or ended; at the end the team with the ball gets a last possession.

        Not when it got the ball at the buzzer itself (``since == t``): no time to use it.
        """
        if ended and self.holder is not None and self.since < t:
            self.credit(i, self.holder)
        self.pending, self.holder, self.since = None, None, -1


def _row_teams(pbp: pd.DataFrame, home_team_id: int, away_team_id: int) -> np.ndarray:
    """Team id of each PBP row: ``team_id``, or ``person_id`` for a team row (``team_id`` 0).

    Applies the Charlotte remap described at :data:`CHARLOTTE_ID`. Any other unknown id is left
    as it is and rejected by the possession rules.
    """
    raw_team = pbp["team_id"].to_numpy("int64")
    team = np.where(raw_team == 0, pbp["person_id"].to_numpy("int64"), raw_team)
    game_teams = {home_team_id, away_team_id}
    if CHARLOTTE_ID in game_teams and NEW_ORLEANS_ID not in game_teams:
        team = np.where(team == NEW_ORLEANS_ID, CHARLOTTE_ID, team)
    return team


def game_events(pbp: pd.DataFrame, home_team_id: int, away_team_id: int) -> pd.DataFrame:
    """Return the points and possession credits of one game, placed in elapsed time.

    One row per event that scores, ends a possession or is an unplaced free throw. Columns:
    ``time`` (tenths of a second; free throws at the time of their foul), ``period``,
    ``home_pts, away_pts, home_poss, away_poss``, ``ft_undetermined`` (bool). Rules are in the
    module docstring. Raises StintError for malformed rows, a decreasing score or an event from
    a team other than the two given.
    """
    _require(pbp, _PBP_COLUMNS, "pbp")
    ev = pbp.sort_values("action_id", kind="stable").reset_index(drop=True)
    period = ev["period"].to_numpy("int64")
    clock = ev["clock"].astype(str).to_numpy()
    time = np.array([elapsed_tenths(int(p), c) for p, c in zip(period, clock, strict=True)])
    atype = ev["action_type"].fillna("").astype(str).to_numpy()
    sub = ev["sub_type"].fillna("").astype(str).to_numpy()
    team = _row_teams(ev, home_team_id, away_team_id)
    home_pts, away_pts = _score_changes(ev)
    placed, undetermined, retained = _free_throw_context(time, atype, sub, team)

    poss = _Possessions(len(ev), home_team_id, away_team_id)
    for i in range(len(ev)):
        kind, who, t = atype[i], int(team[i]), int(time[i])
        if kind == "Made Shot":
            poss.made_shot(i, t, who, _is_and_one(i, period, clock, atype, sub, team))
        elif kind == "Missed Shot":
            poss.missed_shot(i, t, who)
        elif kind == "Rebound":
            poss.rebound(i, t, who)
        elif kind == "Turnover":
            poss.turnover(i, t, who)
        elif kind == "Free Throw":
            made = bool(home_pts[i] + away_pts[i] > 0)
            poss.free_throw(i, t, who, sub[i], made, bool(retained[i]))
        elif kind == "period":
            poss.period_boundary(i, t, ended=sub[i] == "end")

    out = pd.DataFrame(
        {
            "time": placed,
            "period": period,
            "home_pts": home_pts,
            "away_pts": away_pts,
            "home_poss": poss.home,
            "away_poss": poss.away,
            "ft_undetermined": undetermined,
        }
    )
    active = out[_EVENT_COLUMNS[2:]].any(axis=1) | out["ft_undetermined"]
    return out[active].reset_index(drop=True)


def _only(values: Iterable[object], what: str) -> int | str:
    """Return the single distinct value in ``values``; StintError if there are none or several."""
    distinct = sorted(set(values), key=str)
    if len(distinct) != 1:
        raise StintError(f"expected one {what}, found {distinct}")
    return distinct[0]  # type: ignore[return-value]


def _intervals(rotation: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return positive-length rotation intervals as integer tenths with person ids."""
    _require(rotation, _ROTATION_COLUMNS, name)
    out = pd.DataFrame(
        {
            "person_id": rotation["person_id"].to_numpy("int64"),
            "start": np.rint(rotation["in_time_real"].to_numpy("float64")).astype("int64"),
            "end": np.rint(rotation["out_time_real"].to_numpy("float64")).astype("int64"),
        }
    )
    if (out["start"] < 0).any():
        raise StintError(f"{name} has a negative in time")
    return out[out["end"] > out["start"]].reset_index(drop=True)


def _on_court(intervals: pd.DataFrame, starts: np.ndarray, ends: np.ndarray) -> pd.DataFrame:
    """Boolean frame (stint x player): the player's interval covers the whole stint."""
    players = np.sort(intervals["person_id"].unique())
    member = np.zeros((len(starts), len(players)), dtype=bool)
    column = {int(p): k for k, p in enumerate(players)}
    for pid, lo, hi in zip(
        intervals["person_id"], intervals["start"], intervals["end"], strict=True
    ):
        member[:, column[int(pid)]] |= (lo <= starts) & (hi >= ends)
    return pd.DataFrame(member, columns=players)


def _lineup_ids(member: pd.DataFrame, valid: np.ndarray) -> np.ndarray:
    """Return an (n_valid, 5) array of sorted person ids of the on-court players."""
    ids = member.columns.to_numpy("int64")
    return np.array([ids[row] for row in member.to_numpy()[valid]], dtype="int64").reshape(-1, 5)


def build_stints(
    rotation_home: pd.DataFrame, rotation_away: pd.DataFrame, pbp: pd.DataFrame
) -> pd.DataFrame:
    """Return the 5-v-5 stints of one game with their points and possessions.

    ``rotation_home`` / ``rotation_away`` are GameRotation rows of one game
    (``game_id, team_id, person_id, in_time_real, out_time_real``) and ``pbp`` its PlayByPlayV3
    rows. Columns of the result and all rules are in the module docstring; a game with no valid
    stint returns an empty frame with the same columns. Raises StintError for malformed input
    or when the three inputs are not one game.
    """
    _require(rotation_home, _ROTATION_COLUMNS, "rotation_home")
    _require(rotation_away, _ROTATION_COLUMNS, "rotation_away")
    _require(pbp, _PBP_COLUMNS, "pbp")
    game_id = str(
        _only([*rotation_home["game_id"], *rotation_away["game_id"], *pbp["game_id"]], "game_id")
    )
    home_id = int(_only(rotation_home["team_id"], "home team_id"))
    away_id = int(_only(rotation_away["team_id"], "away team_id"))
    if home_id == away_id:
        raise StintError(f"home and away rotation are both team {home_id}")
    home = _intervals(rotation_home, "rotation_home")
    away = _intervals(rotation_away, "rotation_away")
    edges = np.concatenate([home[["start", "end"]].to_numpy(), away[["start", "end"]].to_numpy()])
    bounds = np.unique(edges)
    if len(bounds) < 2:
        raise StintError("rotation has no interval of positive length")
    starts, ends = bounds[:-1], bounds[1:]
    events = game_events(pbp, home_id, away_id)
    at = np.minimum(np.searchsorted(ends, events["time"].to_numpy()), len(ends) - 1)
    n = len(starts)
    sums = {
        col: np.bincount(at, weights=events[col].to_numpy(), minlength=n).astype("int64")
        for col in ("home_pts", "away_pts", "home_poss", "away_poss")
    }
    member_home, member_away = _on_court(home, starts, ends), _on_court(away, starts, ends)
    valid = (member_home.sum(axis=1).to_numpy() == 5) & (member_away.sum(axis=1).to_numpy() == 5)
    keep = np.flatnonzero(valid)
    table = pd.DataFrame(
        {
            "game_id": game_id,
            "stint": keep,
            "start": starts[keep] / 10.0,
            "end": ends[keep] / 10.0,
            "home_team_id": home_id,
            "away_team_id": away_id,
        }
    )
    ids = np.hstack([_lineup_ids(member_home, valid), _lineup_ids(member_away, valid)])
    for k, name in enumerate(_PLAYERS):
        table[name] = ids[:, k]
    for col, values in sums.items():
        table[col] = values[keep]
    table["n_excluded_stints"] = int((~valid).sum())
    for col, values in (
        ("excluded_home_pts", sums["home_pts"]),
        ("excluded_away_pts", sums["away_pts"]),
        ("excluded_home_poss", sums["home_poss"]),
        ("excluded_away_poss", sums["away_poss"]),
    ):
        table[col] = int(values[~valid].sum())
    table["n_ft_undetermined"] = int(events["ft_undetermined"].sum())
    return table[_STINT_COLUMNS].reset_index(drop=True)


def _game_length_tenths(pbp: pd.DataFrame) -> int:
    """Length of a game in tenths: regulation, plus one overtime per period beyond the fourth.

    The latest period in the PBP rows gives the number of periods played.
    """
    overtimes = max(int(pbp["period"].max()) - REGULATION_PERIODS, 0)
    return REGULATION_PERIODS * REGULATION_PERIOD_TENTHS + overtimes * OVERTIME_PERIOD_TENTHS


def _rotation_problem(home: pd.DataFrame, away: pd.DataFrame, pbp: pd.DataFrame) -> str | None:
    """Return why a game's rotation is broken, or None when both teams pass.

    A team's spells must run forward, and together they must cover exactly five players for the
    whole game. Times are compared as integer tenths, as in :func:`_intervals`. The sum is over
    distinct (person, in, out) spells because the API sometimes lists a spell twice: in 2008-09
    every Oklahoma City spell appears twice, differing only in its team name, so summing the rows
    would double its minutes. There is no tolerance: over the real 1996-97 games the smallest
    wrong sum is 2,650 tenths, and over the cached 2007-08 to 2025-26 seasons it is 177 (2017-18).
    """
    length = _game_length_tenths(pbp)
    for rotation in (home, away):
        start = np.rint(rotation["in_time_real"].to_numpy("float64")).astype("int64")
        end = np.rint(rotation["out_time_real"].to_numpy("float64")).astype("int64")
        if (end < start).any():
            return ROTATION_RUNS_BACKWARDS
        spells = pd.DataFrame(
            {"person_id": rotation["person_id"].to_numpy("int64"), "start": start, "end": end}
        ).drop_duplicates()
        if int((spells["end"] - spells["start"]).sum()) != 5 * length:
            return ROTATION_MINUTES_DO_NOT_ADD_UP
    return None


def _validate_season(season: str) -> None:
    season_start_year(season)


def _by_game(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {str(g): part for g, part in df.groupby("game_id", sort=True)}


def build_season_stints(
    con: duckdb.DuckDBPyConnection, season: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build the stints of every game in ``season`` that has rotation rows in the store.

    Reads ``raw_gamerotation__hometeam`` / ``__awayteam`` and ``raw_playbyplayv3__playbyplay``
    (season bound as a parameter). Returns ``(stints, skipped)``: ``stints`` has the
    :func:`build_stints` columns plus ``season``; ``skipped`` has ``game_id, reason`` for games
    with a missing input, broken rotation minutes (see the module docstring), malformed data or
    no valid stint. Raises ValueError for a malformed season or one with no rotation rows.
    """
    _validate_season(season)
    rot = ", ".join(_ROTATION_COLUMNS)
    home = con.execute(
        f"SELECT {rot} FROM raw_gamerotation__hometeam WHERE season = ?", [season]
    ).df()
    away = con.execute(
        f"SELECT {rot} FROM raw_gamerotation__awayteam WHERE season = ?", [season]
    ).df()
    if home.empty and away.empty:
        raise ValueError(f"no rotation rows for season {season}")
    cols = ", ".join(_PBP_COLUMNS)
    pbp = con.execute(
        f"SELECT {cols} FROM raw_playbyplayv3__playbyplay WHERE season = ? "
        "ORDER BY game_id, action_id",
        [season],
    ).df()
    homes, aways, pbps = _by_game(home), _by_game(away), _by_game(pbp)
    stints: list[pd.DataFrame] = []
    skipped: list[dict[str, str]] = []
    for game_id in sorted(set(homes) | set(aways)):
        missing = [
            name
            for name, parts in (
                ("home rotation", homes),
                ("away rotation", aways),
                ("play-by-play", pbps),
            )
            if game_id not in parts
        ]
        if missing:
            skipped.append({"game_id": game_id, "reason": f"missing {', '.join(missing)}"})
            continue
        problem = _rotation_problem(homes[game_id], aways[game_id], pbps[game_id])
        if problem is not None:
            skipped.append({"game_id": game_id, "reason": problem})
            continue
        try:
            built = build_stints(homes[game_id], aways[game_id], pbps[game_id])
        except StintError as err:
            skipped.append({"game_id": game_id, "reason": str(err)})
            continue
        if built.empty:
            skipped.append({"game_id": game_id, "reason": "no stint with 5 + 5 players"})
            continue
        stints.append(built.assign(season=season))
    out = (
        pd.concat(stints, ignore_index=True)
        if stints
        else pd.DataFrame(columns=[*_STINT_COLUMNS, "season"])
    )
    return out, pd.DataFrame(skipped, columns=["game_id", "reason"])


def write_stints(df: pd.DataFrame, processed_dir: Path, season: str) -> Path:
    """Write ``df`` to ``<processed_dir>/derived/stints/season=<season>/data.parquet``.

    The file is written to a temporary name and renamed so a reader never sees a partial
    file. Raises ValueError for a malformed season, an empty frame, or rows of another season.
    """
    _validate_season(season)
    if df.empty:
        raise ValueError("no stints to write")
    if "season" not in df.columns or set(df["season"]) != {season}:
        raise ValueError(f"stints must all belong to season {season}")
    path = processed_dir / "derived" / "stints" / f"season={season}" / "data.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)
    return path


def possession_diagnostic(
    con: duckdb.DuckDBPyConnection, stints: pd.DataFrame, coef: float
) -> pd.DataFrame:
    """Compare per-team-game stint possessions with the M1 formula ``fga + coef*fta - oreb + tov``.

    ``stints`` is the output of :func:`build_season_stints`; excluded stints' possessions count
    towards the stint total so the comparison covers the whole game. Returns one row per
    team-game with ``game_id, team_id, stint_poss, m1_poss, abs_diff``. A diagnostic only; there
    is no threshold. Played games only (the game-log predicate in ``simnba.games``).
    """
    games = stints.groupby("game_id").agg(
        home_team_id=("home_team_id", "first"),
        away_team_id=("away_team_id", "first"),
        home=("home_poss", "sum"),
        away=("away_poss", "sum"),
        xh=("excluded_home_poss", "first"),
        xa=("excluded_away_poss", "first"),
    )
    long = pd.concat(
        [
            pd.DataFrame(
                {
                    "game_id": games.index,
                    "team_id": games["home_team_id"].to_numpy(),
                    "stint_poss": (games["home"] + games["xh"]).to_numpy(),
                }
            ),
            pd.DataFrame(
                {
                    "game_id": games.index,
                    "team_id": games["away_team_id"].to_numpy(),
                    "stint_poss": (games["away"] + games["xa"]).to_numpy(),
                }
            ),
        ],
        ignore_index=True,
    )
    log = con.execute(
        "SELECT game_id, team_id, fga, fta, oreb, tov FROM raw_leaguegamelog__t "
        f"WHERE season = any(?) AND {PLAYED_PREDICATE}",
        [sorted(set(stints["season"]))],
    ).df()
    merged = long.merge(log, on=["game_id", "team_id"], how="inner", validate="one_to_one")
    merged["m1_poss"] = merged["fga"] + coef * merged["fta"] - merged["oreb"] + merged["tov"]
    merged["abs_diff"] = (merged["stint_poss"] - merged["m1_poss"]).abs()
    return merged[["game_id", "team_id", "stint_poss", "m1_poss", "abs_diff"]]
