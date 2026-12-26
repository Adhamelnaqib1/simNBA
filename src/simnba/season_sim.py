"""Whole-season simulator for the app: wins over a schedule from team net ratings (plan S1, S2).

Each simulated season draws one rating draw for all teams, adds one season-long miss per team,
and plays every scheduled game with the Phase 4 margin model (R2):
``margin = (net_home - net_away) * n / 100 + hca + N(0, sigma^2)``, with ``n`` the possessions of
the game. Home wins when the margin is above zero. Nothing is fitted here: the runner reads hca and
sigma from ``models/phase4/sim.json`` and the miss from ``models/app/range.json``.

Validation (``python -m simnba.season_sim``, plan S2). The app's range rows hold one projected net
rating per team and its draw variance, not the draws. So the draw enters as N(0, draw_var_net) per
team and is added to the miss in variance: each team's season sd is sqrt(miss_sd^2 + draw_var_net).
With a single draw row, the draw index is always 0.

Data tiers used: pbp and rotation (ratings, minutes, pace), gamelogs (the schedule and the results).
The schedule is the played regular season of the game log; neutral-site games are refused.
"""

import argparse
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.app_model import read_stints
from simnba.app_range import (
    _tree_state,
    append_heldout_log,
    coverage,
    heldout_record,
    require_learning_seasons,
)
from simnba.config import (
    HELDOUT_SEASONS,
    ROOT,
    SEED,
    TRAIN_LAST,
    season_id,
    season_start_year,
    season_str,
)
from simnba.games import PLAYED_PREDICATE
from simnba.phase4 import n_possessions, pace_map
from simnba.projection import team_ratings
from simnba.report_util import git_commit
from simnba.simulator import normal_prob
from simnba.stats_util import clustered_se, usable, verdict

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

SIMS = 2000  # seasons per team set, as the Phase 4 simulator's n_sims
LO_PCT = 2.5  # the range of a team's wins: the 2.5 and 97.5 percentiles
HI_PCT = 97.5
SEASON_TIERS = ("pbp", "rotation", "gamelogs")
_BLOCK_CELLS = (
    1_000_000  # cells of one (seasons x games) array; keeps peak memory well below 200 MB
)
_GAMELOG = "raw_leaguegamelog__t"
_SCHEDULE = "raw_scheduleleaguev2__seasongames"
HELDOUT_RUNS = "heldout_runs.jsonl"
SEASON_FILE = "season.json"
ROWS_FILE = "rows.parquet"
SIM_JSON = Path("models/phase4/sim.json")  # relative to --main
RANGE_JSON = Path("models/app/range.json")  # relative to --app
RANGE_ROWS = Path("outputs/app_range/rows.parquet")  # relative to --app
PROCESSED = Path("data/processed")  # relative to --main
_ROW_COLS = ("origin", "season", "team_id", "proj_net", "draw_var_net")


# ---------------------------------------------------------------- input checks


def _finite_2d(name: str, value: npt.ArrayLike) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or arr.shape[1] < 2:
        raise ValueError(f"{name} must be a 2-D array with at least one row and two teams")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    return arr


def _team_vector(name: str, value: npt.ArrayLike, teams: int, *, positive: bool) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.shape != (teams,):
        raise ValueError(f"{name} must have one value per team ({teams}), got shape {arr.shape}")
    if not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite")
    if positive and not (arr > 0).all():
        raise ValueError(f"{name} must be positive")
    if not positive and (arr < 0).any():
        raise ValueError(f"{name} must not be negative")
    return arr


def _miss_per_team(miss_sd: float | FloatArray, teams: int) -> FloatArray:
    arr = np.asarray(miss_sd, dtype=np.float64)
    if arr.ndim == 0:
        arr = np.full(teams, float(arr))
    return _team_vector("miss_sd", arr, teams, positive=False)


def _games(games: npt.ArrayLike, teams: int) -> IntArray:
    arr = np.asarray(games)
    if not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("games must hold integer team positions")
    if arr.ndim != 2 or arr.shape[1] != 2 or arr.shape[0] < 1:
        raise ValueError("games must be a non-empty (G x 2) array of home and away positions")
    arr = arr.astype(np.int64)
    if ((arr < 0) | (arr >= teams)).any():
        raise ValueError(f"game positions must lie in [0, {teams})")
    if (arr[:, 0] == arr[:, 1]).any():
        raise ValueError("a team cannot play itself: home and away positions must differ")
    return arr


def _check_sigma(sigma: float) -> None:
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be positive and finite, got {sigma}")


# ---------------------------------------------------------------- simulation


def n_possessions_per_game(pace: FloatArray, games: IntArray) -> IntArray:
    """Possessions of each scheduled game: ``phase4.n_possessions`` of the two teams' pace."""
    return np.array([n_possessions(pace[h], pace[a]) for h, a in games], dtype=np.int64)


def simulate_seasons(
    net_draws: FloatArray,
    miss_sd: float | FloatArray,
    pace: FloatArray,
    games: IntArray,
    hca: float,
    sigma: float,
    sims: int,
    seed: int,
) -> IntArray:
    """Wins of every team in ``sims`` simulated seasons: an array of shape (sims, teams).

    Each season picks one row of ``net_draws`` (the same row for every team), adds a miss per
    team ~ N(0, miss_sd^2) and plays ``games`` (positions, home first) with the margin model in
    the module docstring. ``miss_sd`` is one value or one per team. Seasons are processed in
    blocks of a fixed size for the inputs, so the same inputs and seed always give the same wins.
    """
    draws = _finite_2d("net_draws", net_draws)
    teams = draws.shape[1]
    sd = _miss_per_team(miss_sd, teams)
    pace_arr = _team_vector("pace", pace, teams, positive=True)
    game_pos = _games(games, teams)
    if not math.isfinite(hca):
        raise ValueError(f"hca must be finite, got {hca}")
    _check_sigma(sigma)
    if isinstance(sims, bool) or not isinstance(sims, int) or sims < 1:
        raise ValueError(f"sims must be a positive integer, got {sims!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed must be an integer, got {seed!r}")

    home, away = game_pos[:, 0], game_pos[:, 1]
    n_games = len(game_pos)
    scale = n_possessions_per_game(pace_arr, game_pos) / 100.0
    rng = np.random.default_rng(seed)
    wins = np.empty((sims, teams), dtype=np.int64)
    block = max(1, _BLOCK_CELLS // n_games)
    for start in range(0, sims, block):
        size = min(block, sims - start)
        pick = rng.integers(0, draws.shape[0], size=size)
        net = draws[pick] + sd[None, :] * rng.standard_normal((size, teams))
        margin = (
            (net[:, home] - net[:, away]) * scale[None, :]
            + hca
            + sigma * rng.standard_normal((size, n_games))
        )
        winner = np.where(margin > 0, home[None, :], away[None, :])
        flat = (winner + (np.arange(size) * teams)[:, None]).ravel()
        wins[start : start + size] = np.bincount(flat, minlength=size * teams).reshape(size, teams)
    return wins


def game_win_prob(
    net_home: npt.ArrayLike,
    net_away: npt.ArrayLike,
    n: npt.ArrayLike,
    hca: float,
    sigma: float,
) -> FloatArray:
    """P(home wins) = Phi(((net_home - net_away) * n / 100 + hca) / sigma), the R2 margin model."""
    _check_sigma(sigma)
    pred = (np.asarray(net_home, dtype=np.float64) - np.asarray(net_away, dtype=np.float64)) * (
        np.asarray(n, dtype=np.float64) / 100.0
    )
    return normal_prob(pred, hca, sigma)


def wins_summary(wins: npt.ArrayLike) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Mean wins and the 95% range (2.5 and 97.5 percentiles) of each team, from (sims x teams)."""
    arr = np.asarray(wins, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 1 or not np.isfinite(arr).all():
        raise ValueError("wins must be a non-empty, finite (sims x teams) array")
    lo, hi = np.percentile(arr, [LO_PCT, HI_PCT], axis=0)
    return arr.mean(axis=0), np.asarray(lo, dtype=np.float64), np.asarray(hi, dtype=np.float64)


def carry_over_wins(
    last_wins: npt.ArrayLike, last_games: npt.ArrayLike, this_games: npt.ArrayLike
) -> FloatArray:
    """Baseline: last season's win share times this season's games, team by team."""
    won = np.asarray(last_wins, dtype=np.float64)
    played = np.asarray(last_games, dtype=np.float64)
    games = np.asarray(this_games, dtype=np.float64)
    if won.shape != played.shape or won.shape != games.shape:
        raise ValueError(
            "last wins, last games and this season's games must have one entry per team"
        )
    if not (np.isfinite(played).all() and (played > 0).all()):
        raise ValueError("every team needs a positive number of games last season")
    if ((won < 0) | (won > played)).any():
        raise ValueError("last season's wins must lie between 0 and its games")
    return won / played * games


# ---------------------------------------------------------------- schedule and results


def season_schedule(con: duckdb.DuckDBPyConnection, season: str) -> pd.DataFrame:
    """Played regular-season games of ``season``: game_id, home_team_id, away_team_id.

    The home row of a game is the one whose matchup contains "vs.". A game with exactly one home
    and one away row is taken as the log shows it. A neutral-site game lists both teams with "@"
    and no "vs." row; its home and away teams come from the schedule table, which must hold one
    row for it naming the same two teams. Such a game gets the usual home edge although it was
    played on neutral ground, a small simplification of the margin model. Any other shape (for
    example two "vs." rows) raises ValueError, and so does a neutral game the schedule cannot place.
    """
    rows = con.execute(
        f"SELECT game_id, team_id, matchup FROM {_GAMELOG} "
        f"WHERE season = ? AND season_id = ? AND {PLAYED_PREDICATE}",
        [season, season_id(season)],
    ).df()
    if rows.empty:
        raise ValueError(f"no played regular-season games for {season} in {_GAMELOG}")
    matchup = rows["matchup"].astype(str)
    is_home = matchup.str.contains("vs.", regex=False)
    is_away = matchup.str.contains(" @ ", regex=False)
    unknown = matchup[~(is_home | is_away)]
    if len(unknown):
        raise ValueError(f"unreadable matchup in {season}: {unknown.iloc[0]!r}")
    sides = pd.DataFrame(
        {
            "game_id": rows["game_id"].astype(str),
            "team_id": rows["team_id"].astype("int64"),
            "side": np.where(is_home, "home", "away"),
        }
    )
    counts = sides.groupby(["game_id", "side"]).size().unstack(fill_value=0)
    for side in ("home", "away"):
        if side not in counts:
            counts[side] = 0
    regular = (counts["home"] == 1) & (counts["away"] == 1)
    neutral = (counts["home"] == 0) & (counts["away"] == 2)
    bad = counts.index[~(regular | neutral)]
    if len(bad):
        raise ValueError(
            f"{len(bad)} game(s) in {season} have neither one home and one away row nor two "
            f"'@' rows, for example {sorted(bad)[0]}"
        )
    home_of = sides[sides["side"] == "home"].set_index("game_id")["team_id"].to_dict()
    away_of = sides[sides["side"] == "away"].set_index("game_id")["team_id"].to_dict()
    neutral_ids = [str(g) for g in counts.index[neutral]]
    for game, (home, away) in _neutral_sides(con, season, sides, neutral_ids).items():
        home_of[game] = home
        away_of[game] = away
    games = [str(g) for g in counts.index]
    out = pd.DataFrame(
        {
            "game_id": games,
            "home_team_id": np.array([home_of[g] for g in games], dtype="int64"),
            "away_team_id": np.array([away_of[g] for g in games], dtype="int64"),
        }
    )
    same = out["home_team_id"] == out["away_team_id"]
    if same.any():
        raise ValueError(f"game {out.loc[same, 'game_id'].iloc[0]} lists one team as both sides")
    return out.sort_values("game_id", ignore_index=True)


def _neutral_sides(
    con: duckdb.DuckDBPyConnection, season: str, sides: pd.DataFrame, games: list[str]
) -> dict[str, tuple[int, int]]:
    """Home and away team of each neutral-site game, from the schedule table.

    Each game needs exactly one schedule row for ``season`` naming the same two teams as the game
    log. Anything else raises ValueError naming the game.
    """
    if not games:
        return {}
    logged = {
        game: {int(t) for t in team}
        for game, team in sides[sides["side"] == "away"].groupby("game_id")["team_id"]
    }
    marks = ", ".join("?" for _ in games)
    sched = con.execute(
        "SELECT game_id, CAST(home_team__team_id AS BIGINT) AS home, "
        "CAST(away_team__team_id AS BIGINT) AS away "
        f"FROM {_SCHEDULE} WHERE season = ? AND game_id IN ({marks})",
        [season, *games],
    ).df()
    sched["game_id"] = sched["game_id"].astype(str)
    out: dict[str, tuple[int, int]] = {}
    for game in games:
        rows = sched[sched["game_id"] == game]
        if rows.empty:
            raise ValueError(f"neutral-site game {game} in {season} has no schedule row")
        if len(rows) > 1:
            raise ValueError(f"neutral-site game {game} in {season} has {len(rows)} schedule rows")
        home, away = int(rows["home"].iloc[0]), int(rows["away"].iloc[0])
        if {home, away} != logged[game] or home == away:
            raise ValueError(
                f"neutral-site game {game}: the schedule names other teams than the game log"
            )
        out[game] = (home, away)
    return out


def real_wins(con: duckdb.DuckDBPyConnection, season: str) -> pd.DataFrame:
    """Wins and played games of each team in the regular season of ``season``, same table."""
    frame = con.execute(
        "SELECT team_id, count(*) FILTER (WHERE wl = 'W') AS wins, count(*) AS games, "
        "count(*) FILTER (WHERE wl NOT IN ('W', 'L')) AS other "
        f"FROM {_GAMELOG} WHERE season = ? AND season_id = ? AND {PLAYED_PREDICATE} "
        "GROUP BY team_id ORDER BY team_id",
        [season, season_id(season)],
    ).df()
    if frame.empty:
        raise ValueError(f"no played regular-season games for {season} in {_GAMELOG}")
    if (frame["other"] > 0).any():
        raise ValueError(f"a played game in {season} has a result other than W or L")
    return frame[["team_id", "wins", "games"]].astype("int64").reset_index(drop=True)


# ---------------------------------------------------------------- season selection and scores


def _prior(season: str) -> str:
    """The season before ``season``: the origin of its one-year-ahead projection."""
    return season_str(season_start_year(season) - 1)


def select_seasons(rows: pd.DataFrame, *, heldout: bool) -> tuple[list[str], list[str]]:
    """Forward seasons and held-out seasons of the range rows (plan S2).

    A forward season is scored from the rows one season after its origin (season = origin + 1);
    the longer-horizon rows of the same file are not part of S2 and are left out. The held-out
    seasons come only when ``heldout`` is true, so without it they are not read at all. Both are
    projected from the last training season, TRAIN_LAST.
    """
    missing = [c for c in ("origin", "season") if c not in rows.columns]
    if missing:
        raise ValueError(f"range rows are missing columns {missing}")
    pairs = rows[["origin", "season"]].drop_duplicates()
    is_held = pairs["season"].isin(HELDOUT_SEASONS)
    for origin, season in pairs.loc[is_held].itertuples(index=False):
        if origin != TRAIN_LAST:
            raise ValueError(f"held-out season {season} must come from origin {TRAIN_LAST}")
    one_year = [
        season
        for origin, season in pairs.loc[~is_held].itertuples(index=False)
        if season_start_year(season) - 1 == season_start_year(origin)
    ]
    forward = sorted(set(one_year), key=season_start_year)
    require_learning_seasons(forward)
    if not heldout:
        return forward, []
    present = set(pairs.loc[is_held, "season"])
    absent = [s for s in HELDOUT_SEASONS if s not in present]
    if absent:
        raise ValueError(f"range rows lack the held-out seasons {absent}")
    return forward, list(HELDOUT_SEASONS)


def season_rows(rows: pd.DataFrame, season: str, origin: str) -> pd.DataFrame:
    """The range rows of one season projected from one origin."""
    return rows[(rows["season"] == season) & (rows["origin"] == origin)]


def _metrics(frame: pd.DataFrame) -> dict[str, Any]:
    real = frame["real_wins"].to_numpy(dtype=np.float64)
    model = frame["sim_mean"].to_numpy(dtype=np.float64)
    base = frame["baseline_wins"].to_numpy(dtype=np.float64)
    e_model = (model - real) ** 2
    e_base = (base - real) ** 2
    # Positive: the model's squared error is smaller than the baseline's.
    gain = e_base - e_model
    diff = float(gain.mean())
    se = clustered_se(gain, frame["team_id"].to_numpy())
    cov = coverage(
        real, frame["sim_lo"].to_numpy(dtype=np.float64), frame["sim_hi"].to_numpy(dtype=np.float64)
    )
    return {
        "n": int(len(frame)),
        "rmse": float(np.sqrt(e_model.mean())),
        "baseline_rmse": float(np.sqrt(e_base.mean())),
        "diff": diff,
        "se": float(se),
        "z": diff / se if usable(se) else float("nan"),
        "verdict": verdict(diff, se),
        "coverage": {
            "held": cov.hits,
            "n": cov.n,
            "rate": cov.rate,
            "wilson": [cov.wilson_lo, cov.wilson_hi],
        },
    }


def score_block(frame: pd.DataFrame) -> dict[str, Any]:
    """Score simulated wins against real wins and the baseline, pooled and per season.

    ``frame`` has season, team_id, sim_mean, sim_lo, sim_hi, real_wins and baseline_wins (one row
    per team and season). ``diff`` is the mean of the baseline's squared error minus the model's,
    so positive favours the model. ``se`` is the SE clustered by team (CR1). A |z| below TIE_Z is
    a tie. ``coverage`` counts real wins inside the 95% range.
    """
    overall = _metrics(frame)
    by_season = [{"season": str(s), **_metrics(g)} for s, g in frame.groupby("season", sort=True)]
    return {**overall, "by_season": by_season}


IN_SAMPLE_NOTE = (
    "In-sample: the miss, the shrink, hca and sigma were learned on the forward seasons, so only "
    "the held-out block checks them. Minutes are the real ones of the season scored, so this "
    "measures strength given who played, not a preseason forecast."
)


def check_heldout_allowed(
    existing: Mapping[str, Any] | None,
    log_lines: int,
    *,
    heldout: bool,
    repeat: str | None,
) -> None:
    """Refuse a second held-out run, and a forward run that would erase a held-out block.

    A held-out run has happened when the log holds a line (written before scoring, so a run that
    crashed later counts) or season.json holds a held-out block. Repeating it needs
    ``repeat``, a reason that is written into the log.
    """
    block = existing is not None and existing.get("heldout") is not None
    if not heldout:
        if repeat is not None:
            raise ValueError("--repeat-heldout needs --heldout")
        if block:
            raise ValueError("season.json holds a held-out block; a forward run would erase it")
        return
    if repeat is not None and not repeat.strip():
        raise ValueError("--repeat-heldout needs a non-empty reason")
    if (block or log_lines > 0) and repeat is None:
        raise ValueError(
            "the held-out run already happened (see heldout_runs.jsonl); it runs once. "
            'Pass --repeat-heldout "<reason>" to run it again.'
        )


@dataclass(frozen=True)
class Parameters:
    """Learned inputs read from the saved runs: the Phase 4 R2 margin model and the app's miss."""

    hca: float
    sigma: float
    miss_sd: float
    train_seasons: list[str]
    range_disclosure: str


def load_parameters(main: Path, app: Path) -> Parameters:
    """hca and sigma from the Phase 4 R2 fit, miss_sd.net and the disclosure from range.json."""
    sim = json.loads((main / SIM_JSON).read_text())
    hca = float(sim["r2"]["hca"])
    sigma = float(sim["r2"]["sigma"])
    train = [str(s) for s in sim["r1_r2_train_seasons"]]
    require_learning_seasons(train)
    _check_sigma(sigma)
    if not math.isfinite(hca):
        raise ValueError(f"hca in {SIM_JSON} must be finite")
    range_doc = json.loads((app / RANGE_JSON).read_text())
    miss = float(range_doc["miss_sd"]["net"])
    if not (math.isfinite(miss) and miss >= 0):
        raise ValueError(f"miss_sd.net in {RANGE_JSON} must be finite and not negative")
    disclosure = str(range_doc.get("disclosure", "")).strip()
    if not disclosure:
        raise ValueError(f"{RANGE_JSON} has no disclosure to carry")
    return Parameters(
        hca=hca, sigma=sigma, miss_sd=miss, train_seasons=train, range_disclosure=disclosure
    )


def load_rows(app: Path) -> pd.DataFrame:
    """The app's range rows, checked: finite projections and non-negative draw variances."""
    rows = pd.read_parquet(app / RANGE_ROWS)
    missing = [c for c in _ROW_COLS if c not in rows.columns]
    if missing:
        raise ValueError(f"{RANGE_ROWS} is missing columns {missing}")
    if not np.isfinite(rows["proj_net"].to_numpy(dtype=np.float64)).all():
        raise ValueError("proj_net has non-finite values")
    draw = rows["draw_var_net"].to_numpy(dtype=np.float64)
    if not (np.isfinite(draw).all() and (draw >= 0).all()):
        raise ValueError("draw_var_net must be finite and not negative")
    return rows


@dataclass(frozen=True)
class SeasonInput:
    """Everything one simulated season needs, and the real results it is scored against."""

    season: str
    stage: str
    team_ids: IntArray
    proj_net: FloatArray
    sd: FloatArray
    pace: FloatArray
    games: IntArray
    real_wins: FloatArray
    real_games: FloatArray
    baseline: FloatArray


def _real_pace(processed: Path, season: str, team_ids: IntArray) -> FloatArray:
    """The season's real possessions per game for each team (phase4.pace_map of its stints)."""
    paces = pace_map({season: team_ratings(read_stints(processed, season))})
    out: list[float] = []
    for t in team_ids:
        key = (season, int(t))
        if key not in paces:
            raise ValueError(f"{season}: no real pace for team {int(t)}")
        out.append(paces[key])
    return np.asarray(out, dtype=np.float64)


def build_season_input(
    con: duckdb.DuckDBPyConnection,
    processed: Path,
    season: str,
    stage: str,
    rows: pd.DataFrame,
    miss_sd: float,
) -> SeasonInput:
    """Schedule, real pace, real wins and the baseline of one season, checked against each other.

    The schedule and the results must cover the same teams with the same number of games, or the
    season is refused. The baseline is last season's win share times this season's games.
    """
    rows = rows.sort_values("team_id", ignore_index=True)
    team_ids = rows["team_id"].to_numpy(dtype=np.int64)
    if len(set(team_ids.tolist())) != len(team_ids):
        raise ValueError(f"{season} has a team twice in the range rows")
    schedule = season_schedule(con, season)
    position = {int(t): i for i, t in enumerate(team_ids)}
    teams_sched = set(schedule["home_team_id"].tolist()) | set(schedule["away_team_id"].tolist())
    if teams_sched != set(position):
        raise ValueError(f"{season}: schedule teams differ from the range rows")
    games: IntArray = np.column_stack(
        [
            schedule["home_team_id"].map(position).to_numpy(dtype=np.int64),
            schedule["away_team_id"].map(position).to_numpy(dtype=np.int64),
        ]
    ).astype(np.int64)
    this = real_wins(con, season).set_index("team_id").reindex(team_ids)
    last = real_wins(con, _prior(season)).set_index("team_id").reindex(team_ids)
    if this[["wins", "games"]].isna().any().any() or last.isna().any().any():
        raise ValueError(f"{season}: results do not cover every team in the range rows")
    scheduled = np.bincount(games.ravel(), minlength=len(team_ids))
    if not np.array_equal(scheduled, this["games"].to_numpy(dtype=np.int64)):
        raise ValueError(f"{season}: scheduled games differ from the games played")
    draw = rows["draw_var_net"].to_numpy(dtype=np.float64)
    played = this["games"].to_numpy(dtype=np.float64)
    return SeasonInput(
        season=season,
        stage=stage,
        team_ids=team_ids,
        proj_net=rows["proj_net"].to_numpy(dtype=np.float64),
        sd=np.sqrt(miss_sd**2 + draw),
        pace=_real_pace(processed, season, team_ids),
        games=games,
        real_wins=this["wins"].to_numpy(dtype=np.float64),
        real_games=played,
        baseline=carry_over_wins(
            last["wins"].to_numpy(dtype=np.float64),
            last["games"].to_numpy(dtype=np.float64),
            played,
        ),
    )


def simulate_season(item: SeasonInput, hca: float, sigma: float) -> pd.DataFrame:
    """Simulate one season and return its team rows: the range, the real wins and the baseline.

    All teams share one rating draw per season; the per-team sd carries the miss and the draw
    variance (see the module docstring).
    """
    wins = simulate_seasons(
        item.proj_net[None, :], item.sd, item.pace, item.games, hca, sigma, SIMS, SEED
    )
    mean, lo, hi = wins_summary(wins)
    return pd.DataFrame(
        {
            "season": item.season,
            "stage": item.stage,
            "team_id": item.team_ids,
            "proj_net": item.proj_net,
            "sd_net": item.sd,
            "pace": item.pace,
            "games": item.real_games,
            "real_wins": item.real_wins,
            "baseline_wins": item.baseline,
            "sim_mean": mean,
            "sim_lo": lo,
            "sim_hi": hi,
        }
    )


def _json_safe(value: Any) -> Any:
    """Replace NaN and infinite floats by None, so the file is strict JSON."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_json_safe(v) for v in value]
    return value


def _write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write through a temporary name, then move into place. A failed write leaves no part file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    try:
        write(tmp)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _load_existing(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    loaded: dict[str, Any] = json.loads(path.read_text())
    return loaded


def _log_lines(path: Path) -> int:
    """Lines already in the held-out log; the log is never rewritten."""
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Build the season inputs, log a held-out run before it is scored, simulate, score, write.

    Inputs are built before the held-out log line, so a refused or failing input (for example a
    neutral game the schedule cannot place) does not use up the held-out run.
    """
    out: Path = args.outputs_dir
    models: Path = args.models_dir
    params = load_parameters(args.main, args.app)
    existing = _load_existing(models / SEASON_FILE)
    log_path = out / HELDOUT_RUNS
    check_heldout_allowed(
        existing, _log_lines(log_path), heldout=args.heldout, repeat=args.repeat_heldout
    )
    tree = _tree_state()
    rows = load_rows(args.app)
    forward, heldout = select_seasons(rows, heldout=args.heldout)
    processed = args.main / PROCESSED
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        inputs = [
            build_season_input(
                con, processed, s, "forward", season_rows(rows, s, _prior(s)), params.miss_sd
            )
            for s in forward
        ]
        held_inputs = [
            build_season_input(
                con, processed, s, "heldout", season_rows(rows, s, TRAIN_LAST), params.miss_sd
            )
            for s in heldout
        ]
    finally:
        con.close()
    if args.heldout:
        record = heldout_record(args, commit=git_commit(), tree=tree, now=datetime.now(UTC))
        append_heldout_log(
            log_path,
            {**record, "hca": params.hca, "sigma": params.sigma, "reason": args.repeat_heldout},
        )
    frames = [simulate_season(i, params.hca, params.sigma) for i in [*inputs, *held_inputs]]
    table = pd.concat(frames, ignore_index=True)
    disclosure = f"{IN_SAMPLE_NOTE} {params.range_disclosure}"
    forward_block = {
        **score_block(table[table["stage"] == "forward"]),
        "disclosure": disclosure,
    }
    held_block = (
        {**score_block(table[table["stage"] == "heldout"]), "disclosure": disclosure}
        if args.heldout
        else None
    )
    doc = {
        "hca": params.hca,
        "sigma": params.sigma,
        "miss_sd": {"net": params.miss_sd},
        "sims": SIMS,
        "seed": SEED,
        "tiers": list(SEASON_TIERS),
        "train_seasons": params.train_seasons,
        "forward_seasons": forward,
        "heldout_seasons": heldout if args.heldout else None,
        "sources": {"sim": str(SIM_JSON), "range": str(RANGE_JSON), "rows": str(RANGE_ROWS)},
        "git_commit": git_commit(),
        "tree": tree,
        "forward": forward_block,
        "heldout": held_block,
    }
    _write_atomic(out / ROWS_FILE, lambda p: table.to_parquet(p, index=False))
    _write_atomic(
        models / SEASON_FILE,
        lambda p: p.write_text(
            json.dumps(_json_safe(doc), indent=2, sort_keys=True, allow_nan=False) + "\n"
        ),
    )
    return doc


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--db", type=Path, required=True, help="DuckDB file, opened read only")
    p.add_argument("--main", type=Path, required=True, help="the main checkout (sim.json, stints)")
    p.add_argument("--app", type=Path, required=True, help="the app worktree (range rows, json)")
    p.add_argument("--models-dir", type=Path, default=ROOT / "models/app_season")
    p.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs/app_season")
    p.add_argument(
        "--heldout",
        action="store_true",
        help="also score the held-out seasons; this runs once and is logged",
    )
    p.add_argument(
        "--repeat-heldout",
        metavar="REASON",
        default=None,
        help="run the held-out seasons again; REASON is written into the held-out log",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run the season validation; returns 0 on success."""
    args = _parser().parse_args(argv)
    doc = run(args)
    print(json.dumps(_json_safe(doc), indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
