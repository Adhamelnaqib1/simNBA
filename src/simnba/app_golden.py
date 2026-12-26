"""Golden cases for the web app: seeded synthetic input run through the Python model functions.

``python -m simnba.app_golden --out web/tests`` writes ``web/tests/golden/*.json``. Every number is
computed here from seeded synthetic input (never from saved model files), so a rerun gives the
same bytes. The TypeScript tests read these files and must reproduce the expected values.

Projection (``projection.json``): the app holds the league means fixed per draw, while
``project_teams`` recomputes them from the teams it is given. The synthetic league is the six
projected teams themselves, and the league means are their possession-weighted means, so the
means ``project_teams`` computes inside every draw are the ones stored here. Each draw is then
the same league for every team, and the two calculations are the same thing. The stored ends
come from the exact mixture: team ends use rating noise and the learned miss together, and a
before/after change uses the miss scaled by sqrt(C), the squared share movement. A change with no
miss has the plain 2.5 and 97.5 percentiles of its draws (numpy's default linear interpolation).
``projectTeams`` is the same case run through ``project_teams`` with the draws tiled to 1,000,000
rows, which adds the game noise.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize, special, stats

from simnba.config import SEED
from simnba.era_regression import ENV, NUISANCE, EraRegression, LeagueState
from simnba.projection import project_teams
from simnba.season_sim import game_win_prob, simulate_seasons, wins_summary
from simnba.simulator import GRID_MARGIN, simulate_games, tilt, usage_adjustment
from simnba.three_point import translate_interval
from simnba.usage_curve import BASES, UsageCurve

FloatArray = npt.NDArray[np.float64]

GOLDEN_FILES: tuple[str, ...] = (
    "usage.json",
    "tilt.json",
    "usage_adjust.json",
    "projection.json",
    "simulate.json",
    "era.json",
    "three.json",
    "normal.json",
    "season.json",
)

PROJ_FULL_GAME = 48.0
PROJ_SEASON = "2025-26"
PROJ_LEVEL = 113.5
PROJ_HOME = 2.6
# net is not the hypotenuse of ortg and drtg (2.62): it has its own learned value in the app
PROJ_NOISE: dict[str, float] = {"ortg": 1.9, "drtg": 1.8, "net": 3.4}
# Miss beyond rating and game noise, learned in the app; fixed inputs here, one per rating.
PROJ_MISS: dict[str, float] = {"ortg": 1.2, "drtg": 0.8, "net": 2.5}
# Miss per unit of sqrt(C) for a before-and-after change (C is defined in _share_moved).
PROJ_CHANGE_MISS: dict[str, float] = {"ortg": 0.7, "drtg": 0.5, "net": 1.1}
PROJ_PLAYER_IDS: tuple[int, ...] = (201, 205, 209, 212, 214)
# A pair with no miss at all: its ends are the plain percentiles of its draws (see _change_ends).
PROJ_ZERO_MISS: dict[str, float] = {"ortg": 0.0, "drtg": 0.0, "net": 0.0}
PROJ_ZERO_MISS_PAIR: tuple[str, int, str] = ("zero miss: move 10 minutes from 210 to 205", 5,
                                             "shift:210:205:10")  # fmt: skip
PROJ_DRAWS = 100
PROJ_TILED_ROWS = 1_000_000
RATED_IDS: tuple[int, ...] = tuple(range(201, 215))
RATED_INDEX: dict[int, int] = {pid: k for k, pid in enumerate(RATED_IDS)}
UNRATED_ID = 215
PARTLY_ABSENT_ID = 212
PARTLY_ABSENT_DRAWS = 30  # the first draws in which player 212 is absent (NaN in project_teams)
# (player, relative minutes). Weights are scaled to 240 minutes with a 48-minute cap.
PROJ_ROSTERS: dict[int, tuple[tuple[int, float], ...]] = {
    1: (
        (201, 34),
        (202, 32),
        (205, 30),
        (207, 28),
        (209, 26),
        (211, 24),
        (215, 22),
        (213, 20),
        (204, 12),
        (206, 10),
    ),  # fmt: skip
    2: (
        (203, 36),
        (210, 33),
        (201, 30),
        (214, 27),
        (206, 25),
        (208, 24),
        (212, 22),
        (204, 21),
        (202, 22),
    ),  # fmt: skip
    3: (
        (202, 35),
        (204, 31),
        (207, 30),
        (213, 28),
        (209, 22),
        (211, 20),
        (214, 14),
        (205, 12),
        (210, 28),
    ),  # fmt: skip
    4: (
        (208, 34),
        (201, 32),
        (213, 30),
        (211, 27),
        (212, 26),
        (214, 24),
        (206, 18),
        (209, 16),
        (203, 13),
    ),  # fmt: skip
    5: (
        (210, 36),
        (205, 31),
        (207, 29),
        (202, 26),
        (204, 25),
        (215, 19),
        (209, 22),
        (213, 14),
        (208, 18),
    ),  # fmt: skip
    6: (
        (203, 1000),
        (201, 30),
        (210, 28),
        (212, 26),
        (214, 24),
        (207, 22),
        (211, 18),
        (206, 14),
        (208, 10),
    ),  # fmt: skip
}
PROJ_POSS_O: dict[int, int] = {1: 6100, 2: 6200, 3: 6150, 4: 6050, 5: 6300, 6: 6250}
PROJ_POSS_D: dict[int, int] = {1: 6120, 2: 6180, 3: 6170, 4: 6070, 5: 6280, 6: 6240}
# Pairs: (name, team, change). The change is applied to the team's minutes before the rating.
PROJ_PAIR_SPECS: tuple[tuple[str, int, str], ...] = (
    ("swap 212 for unrated 215", 2, "swap:212:215"),
    ("move 10 minutes from 202 to 209", 3, "shift:202:209:10"),
    ("swap 203 (48 min) for 205", 6, "swap:203:205"),
    ("no change", 4, "none"),
    ("move 5 minutes from 201 to 213", 1, "shift:201:213:5"),
)

SIM_SEASON = "2025-26"
SIM_LEVEL = 113.0
SIM_HOME = 2.5
SIM_PI: tuple[float, ...] = (0.25, 0.45, 0.25, 0.04, 0.01)
SIM_TEAMS = 10
SIM_POOL = 16
SIM_DRAWS = 20
SIM_PLAYER_SD = 3.0  # spread of player mean ratings (points per 100 possessions)
SIM_GAMES = 50
SIMULATE_SIMS = 20_000

ERA_SEASONS: tuple[str, ...] = ("1995-96", "2005-06", "2015-16", "2023-24")
ERA_STATS: tuple[str, ...] = ("pts", "dreb")
# Synthetic league states: one row per season in ERA_SEASONS, in ENV order (pace, ortg, fg3_pct,
# fg3a_share), and the per-36 league mean of each stat. Invented values, not league data.
ERA_ENV_TABLE: tuple[tuple[float, ...], ...] = (
    (96.0, 108.0, 0.340, 0.20),
    (93.5, 109.5, 0.350, 0.30),
    (95.0, 111.0, 0.360, 0.38),
    (100.0, 115.0, 0.370, 0.42),
)
ERA_MEAN_TABLE: dict[str, tuple[float, ...]] = {
    "pts": (17.0, 16.0, 15.0, 13.5),
    "dreb": (7.2, 6.9, 6.4, 6.0),
}
ERA_ENV_SD: tuple[float, ...] = (4.0, 3.0, 0.03, 0.10)
ERA_MEAN_SD: dict[str, float] = {"pts": 1.5, "dreb": 0.4}
# Synthetic fits: pts has no environment terms (lambda = inf); dreb has nonzero ones.
ERA_MODEL_SPECS: dict[str, dict[str, Any]] = {
    "pts": {
        "shift": 1.02,
        "stretch": 0.90,
        "env": (0.0, 0.0, 0.0, 0.0),
        "env_rel": (0.0, 0.0, 0.0, 0.0),
        "lam": math.inf,
        "intercept": 0.3,
        "slope": 0.86,
        "var": {"const": 0.1, "distance": 1.0, "inv_minutes": 0.1, "rank_sq": 0.001},
    },
    "dreb": {
        "shift": 1.07,
        "stretch": 0.93,
        "env": (0.30, -0.20, 0.15, 0.10),
        "env_rel": (0.05, 0.02, -0.03, 0.04),
        "lam": 1.0,
        "intercept": 1.3,
        "slope": 0.90,
        "var": {"const": 0.02, "distance": 0.3, "inv_minutes": 0.05, "rank_sq": 0.002},
    },
}
ERA_Q_LO = -1.7
ERA_Q_HI = 1.9
# (label, source, target, rate as a share of the source league mean, minutes). Every case runs
# for both stats, so the file holds two translations per row.
ERA_CASE_SPECS: tuple[tuple[str, str, str, float, float], ...] = (
    ("ordinary, forward", "1995-96", "2015-16", 1.1, 1200.0),
    ("ordinary, backward", "2015-16", "1995-96", 0.9, 1200.0),
    ("rate 0", "2005-06", "2023-24", 0.0, 900.0),
    ("point floored at 0", "1995-96", "2023-24", 0.01, 1000.0),
    ("tiny minutes", "2015-16", "1995-96", 1.0, 30.0),
    ("3,000 minutes", "2023-24", "2005-06", 1.0, 3000.0),
    ("same season to itself", "2015-16", "2015-16", 1.0, 800.0),
    ("low end floored at 0", "2005-06", "2023-24", 0.1, 40.0),
    ("end clipped to the point", "2023-24", "2023-24", 1.0, 3000.0),
    ("forward, large change", "1995-96", "2023-24", 1.2, 2000.0),
    ("backward, large change", "2023-24", "1995-96", 1.2, 2000.0),
    ("backward, middle", "2015-16", "2005-06", 0.8, 500.0),
    ("forward, small rate", "1995-96", "2023-24", 0.3, 150.0),
    ("low end clipped to the point", "2015-16", "2015-16", 1.0, 3000.0),
)
# The three-point cases: (median, lo, hi, source, target, drift variance). Drift is 0 when the
# era distance is 0, which the first case covers.
THREE_CASES: tuple[tuple[float, float, float, float, float, float], ...] = (
    (0.35, 0.28, 0.42, 0.0, 0.0, 0.0),
    (0.35, 0.28, 0.42, 0.0, 0.3, 0.0),
    (0.35, 0.28, 0.42, 0.0, 0.3, 0.01),
    (0.10, 0.05, 0.16, 0.0, -0.4, 0.02),
    (0.60, 0.50, 0.69, 0.2, 0.9, 0.05),
    (0.45, 0.30, 0.61, -0.1, 0.4, 0.2),
    (0.02, 0.01, 0.04, 0.3, -0.2, 0.0),
    (0.80, 0.70, 0.88, 0.1, 0.1, 0.1),
    (0.25, 0.18, 0.33, 0.5, 0.5, 0.03),
    (0.50, 0.42, 0.58, -0.6, -0.1, 0.07),
    (0.15, 0.09, 0.22, 0.0, 1.0, 0.0),
    (0.40, 0.33, 0.47, 0.25, 0.25, 0.0),
)
USAGE_CENTER = 0.20
USAGE_SCALE = 0.05
SPLINE_KNOTS: tuple[float, ...] = (-1.8, -0.6, 0.1, 0.8, 2.0)
USAGE_GRID: FloatArray = np.linspace(0.05, 0.45, 41)
TILT_PI: tuple[float, ...] = (0.25, 0.45, 0.25, 0.04, 0.01)
NORMAL_Z: FloatArray = np.linspace(-8.0, 8.0, 161)
NORMAL_P: tuple[float, ...] = (1e-12, 1e-6, 1e-3, 0.025, 0.5, 0.975, 1 - 1e-6, 1 - 1e-12)


def _rng(section: int) -> np.random.Generator:
    """One independent seeded stream per golden section, so sections do not shift each other."""
    return np.random.default_rng(np.random.SeedSequence(SEED, spawn_key=(section,)))


def _about(file: str, what: str) -> dict[str, Any]:
    return {"generator": "simnba.app_golden", "file": file, "seed": SEED, "what": what}


def dump_json(obj: Any) -> str:
    """Stable JSON text: sorted keys, two-space indent, no NaN, and a final newline."""
    return json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n"


# ---------------------------------------------------------------- usage curve


def _knots(basis: str) -> tuple[float, ...]:
    return SPLINE_KNOTS if basis == "spline" else ()


def _coef_count(basis: str) -> int:
    return {"linear": 1, "quadratic": 2, "spline": len(SPLINE_KNOTS) - 1}[basis]


def build_curves() -> dict[str, UsageCurve]:
    """One usage curve per basis, with seeded coefficients (the curve is not refitted here)."""
    rng = _rng(1)
    curves: dict[str, UsageCurve] = {}
    for basis in BASES:
        coef = rng.normal(0.0, 0.02, size=_coef_count(basis))
        curves[basis] = UsageCurve(
            basis=basis,
            knots=_knots(basis),
            center=USAGE_CENTER,
            scale=USAGE_SCALE,
            coef=tuple(float(c) for c in coef),
            band={},
            k=0.0,
            seed=SEED,
            n_boot=0,
            train_seasons=("2023-24",),
            cv_mse={},
            cv_fold_mse={},
            cv_diff_se={},
            n_rows=0,
            n_players=0,
        )
    return curves


def _curve_record(curve: UsageCurve) -> dict[str, Any]:
    return {
        "basis": curve.basis,
        "knots": list(curve.knots),
        "center": curve.center,
        "scale": curve.scale,
        "coef": list(curve.coef),
    }


def build_usage() -> dict[str, Any]:
    """Curve parameters of all three bases, and g on a grid of 41 usages (anchored at centre)."""
    curves = build_curves()
    out: dict[str, Any] = {}
    for basis, curve in curves.items():
        out[basis] = {
            **_curve_record(curve),
            "usage": USAGE_GRID.tolist(),
            "g": curve.predict(USAGE_GRID).tolist(),
        }
    return {
        "_about": _about("usage.json", "usage curve parameters and g on 41 usages"),
        "curves": out,
    }


# ---------------------------------------------------------------- tilt


def build_tilt() -> dict[str, Any]:
    """pi and tilted distributions at 25 values of mu, both ends of the reachable range included."""
    pi = np.array(TILT_PI)
    mu = np.linspace(GRID_MARGIN, 4.0 - GRID_MARGIN, 25)
    return {
        "_about": _about("tilt.json", "exponential tilt of pi to 25 means, both ends included"),
        "pi": list(TILT_PI),
        "mu": mu.tolist(),
        "p": tilt(pi, mu).tolist(),
    }


# ---------------------------------------------------------------- usage adjustment


def build_usage_adjust() -> dict[str, Any]:
    """Ten fives with usage and shot share; the last one holds a player with no usage row."""
    curve = build_curves()["spline"]
    rng = _rng(4)
    usage = pd.DataFrame(
        {
            "player_id": np.arange(1, 13),
            "usg": rng.uniform(0.08, 0.30, 12),
            "a": rng.uniform(0.03, 0.22, 12),
        }
    )
    fives: list[list[int]] = []
    for k in range(10):
        ids = sorted(int(p) for p in rng.choice(np.arange(1, 13), size=5, replace=False))
        if k == 9:
            ids[-1] = 13  # no usage row: U is 0 and the lineup is counted as missing
        fives.append(ids)
    lineups = pd.DataFrame(fives, columns=["p1", "p2", "p3", "p4", "p5"])
    adj, missing = usage_adjustment(lineups, usage, curve)
    by_id = {int(r["player_id"]): r for _, r in usage.iterrows()}
    records = []
    for ids, value in zip(fives, adj.tolist(), strict=True):
        players = []
        for pid in ids:
            row = by_id.get(pid)
            players.append(
                {
                    "id": pid,
                    "usg": None if row is None else float(row["usg"]),
                    "shot": None if row is None else float(row["a"]),
                }
            )
        records.append({"players": players, "u": float(value)})
    return {
        "_about": _about("usage_adjust.json", "usage rescale U for ten fives, spline curve"),
        "curve": _curve_record(curve),
        "missing": missing,
        "fives": records,
    }


# ---------------------------------------------------------------- projection


def _split_minutes(weights: FloatArray, total: float = 240.0) -> FloatArray:
    """Scale weights to ``total`` minutes, with each player capped at a full game."""
    minutes = np.zeros(len(weights))
    free = np.ones(len(weights), dtype=bool)
    remaining = total
    while True:
        alloc = np.zeros(len(weights))
        alloc[free] = remaining * weights[free] / weights[free].sum()
        over = free & (alloc > PROJ_FULL_GAME)
        if not over.any():
            minutes[free] = alloc[free]
            return minutes
        minutes[over] = PROJ_FULL_GAME
        remaining -= PROJ_FULL_GAME * float(over.sum())
        free &= ~over


def _roster(team: int) -> list[tuple[int, float]]:
    spec = PROJ_ROSTERS[team]
    _check_unique([(pid, 0.0) for pid, _ in spec], f"team {team}")
    weights = np.array([w for _, w in spec], dtype=np.float64)
    minutes = _split_minutes(weights)
    return [(pid, float(m)) for (pid, _), m in zip(spec, minutes, strict=True)]


def _apply_pair(roster: list[tuple[int, float]], spec: str) -> list[tuple[int, float]]:
    kind, *args = spec.split(":")
    out = list(roster)
    if kind == "swap":
        old, new = int(args[0]), int(args[1])
        out = [(new if pid == old else pid, m) for pid, m in out]
    elif kind == "shift":
        src, dst, amount = int(args[0]), int(args[1]), float(args[2])
        out = [
            (pid, m - amount if pid == src else m + amount if pid == dst else m) for pid, m in out
        ]
    elif kind != "none":
        raise ValueError(f"unknown pair change {spec!r}")
    _check_unique(out, spec)
    return out


def _projection_points() -> tuple[FloatArray, FloatArray]:
    """Point RAPM (offence, defence) for the rated players, from one seeded stream."""
    rng = _rng(2)
    o_point = rng.normal(0.0, 2.0, len(RATED_IDS))
    d_point = rng.normal(0.0, 1.6, len(RATED_IDS))
    return o_point, d_point


def projection_rapm() -> pd.DataFrame:
    """Point RAPM for the rated players, one row each."""
    o_point, d_point = _projection_points()
    return pd.DataFrame({"player_id": list(RATED_IDS), "o_rapm": o_point, "d_rapm": d_point})


def _projection_draws() -> tuple[FloatArray, FloatArray]:
    """Bootstrap draws around the point RAPM, with player 212 absent from the first draws."""
    rng = _rng(3)
    o_point, d_point = _projection_points()
    draws_o = o_point + rng.normal(0.0, 0.6, (PROJ_DRAWS, len(RATED_IDS)))
    draws_d = d_point + rng.normal(0.0, 0.5, (PROJ_DRAWS, len(RATED_IDS)))
    col = RATED_INDEX[PARTLY_ABSENT_ID]
    draws_o[:PARTLY_ABSENT_DRAWS, col] = np.nan
    draws_d[:PARTLY_ABSENT_DRAWS, col] = np.nan
    return draws_o, draws_d


def projection_inputs() -> dict[str, FloatArray]:
    """The raw draws, NaN where a player is absent (the input project_teams expects)."""
    draws_o, draws_d = _projection_draws()
    return {"draws_o": draws_o, "draws_d": draws_d}


def filled_draws(raw: dict[str, FloatArray]) -> dict[str, FloatArray]:
    """Absent draws take the point estimate, as draws.bin stores them."""
    point_o, point_d = _projection_points()
    return {
        "o": np.where(np.isnan(raw["draws_o"]), point_o, raw["draws_o"]),
        "d": np.where(np.isnan(raw["draws_d"]), point_d, raw["draws_d"]),
    }


def _team_roster_list() -> list[tuple[int, list[tuple[int, float]]]]:
    return [(team, _roster(team)) for team in sorted(PROJ_ROSTERS)]


def projection_shares() -> pd.DataFrame:
    """On-court shares (minutes / 48) and possessions, one row per team and rostered player."""
    rows = []
    for team, roster in _team_roster_list():
        for pid, m in roster:
            rows.append(
                {
                    "season": PROJ_SEASON,
                    "team_id": team,
                    "player_id": pid,
                    "share_o": m / PROJ_FULL_GAME,
                    "share_d": m / PROJ_FULL_GAME,
                    "team_poss_o": float(PROJ_POSS_O[team]),
                    "team_poss_d": float(PROJ_POSS_D[team]),
                }
            )
    return pd.DataFrame(rows)


def _check_unique(roster: list[tuple[int, float]], label: str) -> None:
    """A player listed twice would have his share assigned, not added: refuse it."""
    ids = [pid for pid, _ in roster]
    if len(set(ids)) != len(ids):
        raise ValueError(f"roster has a repeated player ({label})")


def _share_vector(roster: list[tuple[int, float]]) -> FloatArray:
    _check_unique(roster, "share vector")
    vec = np.zeros(len(RATED_IDS))
    for pid, m in roster:
        if pid in RATED_INDEX:  # an unrated player contributes 0, as project_teams does
            vec[RATED_INDEX[pid]] += m / PROJ_FULL_GAME
    return vec


def _ratings(
    share_o: FloatArray,
    share_d: FloatArray,
    o_vals: FloatArray,
    d_vals: FloatArray,
    league_o: FloatArray | float,
    league_d: FloatArray | float,
) -> dict[str, FloatArray]:
    """The app formula, league means fixed: ortg = base + O - Dbar, drtg = base + Obar - D."""
    base = PROJ_LEVEL + PROJ_HOME / 2.0
    o_team = o_vals @ share_o
    d_team = d_vals @ share_d
    ortg = base + o_team - league_d
    drtg = base + league_o - d_team
    return {"ortg": np.asarray(ortg), "drtg": np.asarray(drtg), "net": np.asarray(ortg - drtg)}


def _league(
    share_o: dict[int, FloatArray], share_d: dict[int, FloatArray], draws: dict[str, FloatArray]
) -> dict[str, Any]:
    """Possession-weighted league means of team O and D, at the point estimate and per draw."""
    po, pd_ = _projection_points()
    teams = sorted(share_o)
    w_o = np.array([PROJ_POSS_O[t] for t in teams], dtype=np.float64)
    w_d = np.array([PROJ_POSS_D[t] for t in teams], dtype=np.float64)
    o_draw = np.stack([draws["o"] @ share_o[t] for t in teams], axis=1)
    d_draw = np.stack([draws["d"] @ share_d[t] for t in teams], axis=1)
    o_point = np.array([po @ share_o[t] for t in teams])
    d_point = np.array([pd_ @ share_d[t] for t in teams])
    return {
        "oBar": float(o_point @ w_o / w_o.sum()),
        "dBar": float(d_point @ w_d / w_d.sum()),
        "oBarDraws": (o_draw @ w_o / w_o.sum()).tolist(),
        "dBarDraws": (d_draw @ w_d / w_d.sum()).tolist(),
    }


def _team_sd(rating: str) -> float:
    """Team range spread: rating noise and the learned miss, as independent normal parts."""
    return float(np.hypot(PROJ_NOISE[rating], PROJ_MISS[rating]))


def _mixture_ends(means: FloatArray, sd: float) -> tuple[float, float]:
    """2.5 and 97.5 percentiles of the equal mixture of N(mean_b, sd^2) (root of the cdf)."""

    def gap(x: float, p: float) -> float:
        return float(np.mean(special.ndtr((x - means) / sd))) - p

    lo_b, hi_b = float(means.min()) - 12.0 * sd, float(means.max()) + 12.0 * sd
    lo = float(optimize.brentq(gap, lo_b, hi_b, args=(0.025,), xtol=1e-12))
    hi = float(optimize.brentq(gap, lo_b, hi_b, args=(0.975,), xtol=1e-12))
    return lo, hi


def _tiled_project_teams(raw: dict[str, FloatArray]) -> pd.DataFrame:
    reps = PROJ_TILED_ROWS // PROJ_DRAWS
    return project_teams(
        projection_shares(),
        projection_rapm(),
        PROJ_LEVEL,
        PROJ_HOME,
        np.tile(raw["draws_o"], (reps, 1)),
        np.tile(raw["draws_d"], (reps, 1)),
        list(RATED_IDS),
        {rating: _team_sd(rating) for rating in PROJ_NOISE},
        seed=SEED,
    ).set_index("team_id")


def _roster_record(roster: list[tuple[int, float]]) -> list[dict[str, Any]]:
    ordered = sorted(roster, key=lambda slot: -slot[1])
    return [{"playerId": pid, "minutes": m} for pid, m in ordered]


def build_projection() -> dict[str, Any]:
    """Six synthetic teams: ratings, draws, league values, exact ends and three pairs."""
    raw = projection_inputs()
    filled = filled_draws(raw)
    teams = _team_roster_list()
    share_o = {t: _share_vector(r) for t, r in teams}
    share_d = share_o  # on-court share is the same on both sides in this synthetic case
    po, pd_ = _projection_points()
    league = _league(share_o, share_d, filled)
    tiled_rows = _tiled_project_teams(raw).to_dict(orient="index")

    points, ends, cross, pairs = [], [], [], []
    for team, _roster in teams:
        point = _ratings(share_o[team], share_d[team], po, pd_, league["oBar"], league["dBar"])
        draws = _ratings(
            share_o[team],
            share_d[team],
            filled["o"],
            filled["d"],
            np.array(league["oBarDraws"]),
            np.array(league["dBarDraws"]),
        )
        row_ends: dict[str, Any] = {"teamId": team}
        row_cross: dict[str, Any] = {"teamId": team}
        row_point: dict[str, Any] = {"teamId": team}
        for rating in ("ortg", "drtg", "net"):
            row_point[rating] = float(point[rating])
            row_ends[rating] = list(_mixture_ends(draws[rating], _team_sd(rating)))
            cross_row = tiled_rows[team]
            row_cross[rating] = [
                float(cross_row[f"{rating}_lo"]),
                float(cross_row[f"{rating}_hi"]),
            ]
        points.append(row_point)
        ends.append(row_ends)
        cross.append(row_cross)

    pair_specs = [(*spec, PROJ_CHANGE_MISS) for spec in PROJ_PAIR_SPECS]
    pair_specs.append((*PROJ_ZERO_MISS_PAIR, PROJ_ZERO_MISS))
    for name, team, spec, miss in pair_specs:
        before = dict(teams)[team]
        after = _apply_pair(before, spec)
        change = _pair_change(before, after, filled, league, po, pd_, miss)
        pairs.append({"name": name, "teamId": team, "before": _roster_record(before),
                      "after": _roster_record(after), "changeMissSd": miss,
                      "change": change})  # fmt: skip

    return {
        "_about": _about(
            "projection.json",
            "project_teams cross-check: league fixed per draw, exact mixture ends, the same case "
            "tiled to 1,000,000 rows through project_teams, six before/after pairs (the last with "
            "no miss, so its ends are the plain 2.5 and 97.5 percentiles of its draws, numpy's "
            "default linear interpolation), and five player net ranges",
        ),
        "season": PROJ_SEASON,
        "level": PROJ_LEVEL,
        "home": PROJ_HOME,
        "noiseSd": PROJ_NOISE,
        "missSd": PROJ_MISS,
        "changeMissSd": PROJ_CHANGE_MISS,
        "drawPlayers": list(RATED_IDS),
        "players": _player_records(po, pd_),
        "league": {k: league[k] for k in ("oBar", "dBar", "oBarDraws", "dBarDraws")},
        "draws": {"o": filled["o"].tolist(), "d": filled["d"].tolist()},
        "teams": [
            {
                "id": team,
                "possO": PROJ_POSS_O[team],
                "possD": PROJ_POSS_D[team],
                "roster": _roster_record(roster),
            }
            for team, roster in teams
        ],
        "points": points,
        "ends": ends,
        "projectTeams": cross,
        "pairs": pairs,
        "playerRanges": _player_ranges(filled, po, pd_),
    }


def _player_records(po: FloatArray, pd_: FloatArray) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for pid, k in RATED_INDEX.items():
        records.append({"id": pid, "draw": k, "o": float(po[k]), "d": float(pd_[k])})
    records.append({"id": UNRATED_ID, "draw": None, "o": None, "d": None})
    records.sort(key=lambda r: (r["draw"] is None, r["draw"] or 0, r["id"]))
    return records


def _share_moved(before: list[tuple[int, float]], after: list[tuple[int, float]]) -> float:
    """C: sum over players on either side of the squared change in on-court share (absent = 0)."""
    b = {pid: m / PROJ_FULL_GAME for pid, m in before}
    a = {pid: m / PROJ_FULL_GAME for pid, m in after}
    return float(sum((a.get(pid, 0.0) - b.get(pid, 0.0)) ** 2 for pid in b.keys() | a.keys()))


def _change_ends(change: FloatArray, miss_sd: float, c: float) -> tuple[float, float]:
    """Ends of the equal mixture of N(change_b, miss^2 * C).

    With C = 0 nothing moved: both ends are 0. With no miss the mixture is just the draws, so the
    ends are their plain 2.5 and 97.5 percentiles (numpy's default linear interpolation).
    """
    if c == 0.0:
        if np.any(change != 0.0):
            raise ValueError("a change with C = 0 must be exactly zero in every draw")
        return 0.0, 0.0
    if miss_sd == 0.0:
        return float(np.percentile(change, 2.5)), float(np.percentile(change, 97.5))
    return _mixture_ends(change, miss_sd * float(np.sqrt(c)))


def _player_ranges(
    filled: dict[str, FloatArray], po: FloatArray, pd_: FloatArray
) -> list[dict[str, Any]]:
    """Net rating of five rated players against an average player at 0: C = 1, no game noise."""
    records: list[dict[str, Any]] = []
    for pid in PROJ_PLAYER_IDS:
        k = RATED_INDEX[pid]
        net = filled["o"][:, k] + filled["d"][:, k]
        lo, hi = _change_ends(net, PROJ_CHANGE_MISS["net"], 1.0)
        records.append({"id": pid, "net": {"point": float(po[k] + pd_[k]), "lo": lo, "hi": hi}})
    return records


def _pair_change(
    before: list[tuple[int, float]],
    after: list[tuple[int, float]],
    filled: dict[str, FloatArray],
    league: dict[str, Any],
    po: FloatArray,
    pd_: FloatArray,
    miss: dict[str, float],
) -> dict[str, Any]:
    """After minus before per rating: the point, the 2.5 / 97.5 ends, and C.

    The same draw is used before and after, with league means fixed per draw and no game noise.
    """
    so_b, sd_b = _share_vector(before), _share_vector(before)
    so_a, sd_a = _share_vector(after), _share_vector(after)
    lo_bar, ld_bar = league["oBar"], league["dBar"]
    lo_draw = np.array(league["oBarDraws"])
    ld_draw = np.array(league["dBarDraws"])
    point_b = _ratings(so_b, sd_b, po, pd_, lo_bar, ld_bar)
    point_a = _ratings(so_a, sd_a, po, pd_, lo_bar, ld_bar)
    draw_b = _ratings(so_b, sd_b, filled["o"], filled["d"], lo_draw, ld_draw)
    draw_a = _ratings(so_a, sd_a, filled["o"], filled["d"], lo_draw, ld_draw)
    c = _share_moved(before, after)
    out: dict[str, Any] = {"C": c}
    for rating in ("ortg", "drtg", "net"):
        lo, hi = _change_ends(draw_a[rating] - draw_b[rating], miss[rating], c)
        out[rating] = {
            "point": float(point_a[rating] - point_b[rating]),
            "lo": lo,
            "hi": hi,
        }
    return out


# ---------------------------------------------------------------- game simulation


def _simulate_inputs() -> dict[str, Any]:
    rng = _rng(5)
    curve = build_curves()["spline"]
    pool = np.arange(1, SIM_POOL + 1)
    usage = pd.DataFrame(
        {
            "player_id": pool,
            "usg": rng.uniform(0.08, 0.30, SIM_POOL),
            "a": rng.uniform(0.03, 0.22, SIM_POOL),
        }
    )
    # Each player has his own mean rating, so the teams differ in strength; draws add noise.
    o_mean = rng.normal(0.0, SIM_PLAYER_SD, SIM_POOL)
    d_mean = rng.normal(0.0, SIM_PLAYER_SD, SIM_POOL)
    o_draws = o_mean + rng.normal(0.0, 0.8, (SIM_DRAWS, SIM_POOL))
    d_draws = d_mean + rng.normal(0.0, 0.8, (SIM_DRAWS, SIM_POOL))
    teams = list(range(1, SIM_TEAMS + 1))
    rows: list[dict[str, Any]] = []
    for team in teams:
        members = sorted(int(p) for p in rng.choice(pool, size=8, replace=False))
        for side in ("o", "d"):
            for _ in range(4):
                five = sorted(int(p) for p in rng.choice(members, size=5, replace=False))
                rows.append(
                    {
                        "season": SIM_SEASON,
                        "team_id": team,
                        "side": side,
                        "weight": float(rng.uniform(5.0, 60.0)),
                        **{f"p{i + 1}": pid for i, pid in enumerate(five)},
                    }
                )
    lineups = pd.DataFrame(rows)
    adj, _ = usage_adjustment(lineups, usage, curve)
    lineups["u_adj"] = adj
    pace = {team: float(rng.uniform(94.0, 100.0)) for team in teams}
    games: list[dict[str, Any]] = []
    for k in range(SIM_GAMES):
        home, away = (int(t) for t in rng.choice(teams, size=2, replace=False))
        games.append(
            {
                "game_id": str(1001 + k),
                "season": SIM_SEASON,
                "home_team_id": home,
                "away_team_id": away,
            }
        )
    return {
        "curve": curve,
        "usage": usage,
        "pool": [int(p) for p in pool],
        "o": o_draws,
        "d": d_draws,
        "lineups": lineups,
        "pace": pace,
        "teams": teams,
        "games": games,
    }


def build_simulate(matchups: Sequence[int] | None, sims: int) -> dict[str, Any]:
    """Match-ups (all 50 by default) with inputs and the simulator's expected results."""
    inp = _simulate_inputs()
    chosen = inp["games"] if matchups is None else [inp["games"][i] for i in matchups]
    games = pd.DataFrame(chosen)
    result = simulate_games(
        games,
        inp["lineups"],
        inp["o"],
        inp["d"],
        inp["pool"],
        SIM_LEVEL,
        SIM_HOME,
        np.array(SIM_PI),
        {(SIM_SEASON, t): p for t, p in inp["pace"].items()},
        n_sims=sims,
        seed=SEED,
        use_usage=True,
    )
    records = []
    for game, (_, row) in zip(chosen, result.iterrows(), strict=True):
        records.append(
            {
                "gameId": str(row["game_id"]),
                "homeTeamId": game["home_team_id"],
                "awayTeamId": game["away_team_id"],
                "expected": {
                    "pHome": float(row["p_home"]),
                    "marginMean": float(row["margin_mean"]),
                    "marginLo": float(row["margin_lo"]),
                    "marginHi": float(row["margin_hi"]),
                },
            }
        )
    return {
        "_about": _about(
            "simulate.json",
            f"{SIM_GAMES} synthetic match-ups, {sims} simulations each, seed {SEED}; real-unit "
            "tables with usage adjustment from the spline curve",
        ),
        "season": SIM_SEASON,
        "level": SIM_LEVEL,
        "home": SIM_HOME,
        "pi": list(SIM_PI),
        "sims": sims,
        "players": inp["pool"],
        "draws": {"o": inp["o"].tolist(), "d": inp["d"].tolist()},
        "curve": _curve_record(inp["curve"]),
        "teams": [{"id": t, "pace": inp["pace"][t]} for t in inp["teams"]],
        "lineups": [
            {
                "teamId": int(r["team_id"]),
                "side": r["side"],
                "players": [int(r[f"p{i}"]) for i in range(1, 6)],
                "weight": float(r["weight"]),
                "uAdj": float(r["u_adj"]),
            }
            for _, r in inp["lineups"].iterrows()
        ],
        "matchups": records,
    }


# ---------------------------------------------------------------- era translation


def _era_model(stat: str) -> EraRegression:
    """A synthetic fit of ``stat`` with the learned terms of ``ERA_MODEL_SPECS``."""
    spec = ERA_MODEL_SPECS[stat]
    return EraRegression(
        stat=stat,
        shift=spec["shift"],
        stretch=spec["stretch"],
        env_coef=dict(zip(ENV, spec["env"], strict=True)),
        env_rel_coef=dict(zip(ENV, spec["env_rel"], strict=True)),
        nuisance=dict.fromkeys(NUISANCE, 0.0),
        lam=spec["lam"],
        env_mean=dict(zip(ENV, _env_mean(), strict=True)),
        env_sd=dict(zip(ENV, ERA_ENV_SD, strict=True)),
        mean_sd=ERA_MEAN_SD[stat],
        intercept=spec["intercept"],
        slope=spec["slope"],
        var_coef=dict(spec["var"]),
        q_lo=ERA_Q_LO,
        q_hi=ERA_Q_HI,
        n_pairs=0,
        n_cross=0,
        n_players=0,
        seed=SEED,
    )


def _env_mean() -> list[float]:
    """The average environment over the synthetic seasons, in ENV order."""
    return [sum(row[j] for row in ERA_ENV_TABLE) / len(ERA_ENV_TABLE) for j in range(len(ENV))]


def _league_state(stat: str, season: str) -> LeagueState:
    """The synthetic league of ``stat`` in ``season``."""
    i = ERA_SEASONS.index(season)
    return LeagueState(
        mean=ERA_MEAN_TABLE[stat][i],
        env=dict(zip(ENV, ERA_ENV_TABLE[i], strict=True)),
    )


def _era_distance(model: EraRegression, source: LeagueState, target: LeagueState) -> float:
    """The league distance of one translation, computed the way ``era_regression`` computes it.

    The formula is the one in ``era_regression._league_change``: the RMS of the four standardised
    environment changes and the mean change over its sd. The golden tests compare every stored
    distance with that function itself, not with a copy of it.
    """
    dz = [(target.env[k] - source.env[k]) / model.env_sd[k] for k in ENV]
    d = (target.mean - source.mean) / model.mean_sd
    return math.sqrt((sum(x * x for x in dz) + d * d) / (len(ENV) + 1))


def _era_model_record(model: EraRegression) -> dict[str, Any]:
    """An ``EraModel`` in the contract's shape (camelCase, ENV order, no fit-only fields)."""
    return {
        "shift": model.shift,
        "stretch": model.stretch,
        "env": [model.env_coef[k] for k in ENV],
        "envRel": [model.env_rel_coef[k] for k in ENV],
        "envSd": [model.env_sd[k] for k in ENV],
        "meanSd": model.mean_sd,
        "intercept": model.intercept,
        "slope": model.slope,
        "variance": {
            "const": model.var_coef["const"],
            "distance": model.var_coef["distance"],
            "invMinutes": model.var_coef["inv_minutes"],
            "pointSq": model.var_coef["rank_sq"],
        },
        "qLo": model.q_lo,
        "qHi": model.q_hi,
    }


def build_era() -> dict[str, Any]:
    """Synthetic era models and league states, and the case translations of ``EraRegression``."""
    models = {stat: _era_model(stat) for stat in ERA_STATS}
    cases = []
    for stat in ERA_STATS:
        model = models[stat]
        for label, source, target, share, minutes in ERA_CASE_SPECS:
            src = _league_state(stat, source)
            tgt = _league_state(stat, target)
            rate = share * src.mean
            point, lo, hi = model.predict(rate, minutes, src, tgt)
            cases.append(
                {
                    "label": label,
                    "stat": stat,
                    "source": source,
                    "target": target,
                    "rate": rate,
                    "minutes": minutes,
                    "distance": _era_distance(model, src, tgt),
                    "point": point,
                    "lo": lo,
                    "hi": hi,
                }
            )
    return {
        "_about": _about(
            "era.json",
            "era translation: synthetic EraRegression models and league states, and "
            "translations through EraRegression.predict",
        ),
        "seasons": list(ERA_SEASONS),
        "stats": list(ERA_STATS),
        "models": {stat: _era_model_record(models[stat]) for stat in ERA_STATS},
        "means": {stat: list(ERA_MEAN_TABLE[stat]) for stat in ERA_STATS},
        "env": [list(row) for row in ERA_ENV_TABLE],
        "cases": cases,
    }


# ---------------------------------------------------------------- three-point


def build_three() -> dict[str, Any]:
    """Twelve translate_interval cases, including zero era distance (drift variance 0)."""
    cases = []
    for median, lo, hi, a_src, a_tgt, drift in THREE_CASES:
        point, new_lo, new_hi = translate_interval(median, lo, hi, a_src, a_tgt, drift)
        cases.append(
            {
                "median": median,
                "lo": lo,
                "hi": hi,
                "aSource": a_src,
                "aTarget": a_tgt,
                "driftVar": drift,
                "expected": {"point": point, "lo": new_lo, "hi": new_hi},
            }
        )
    return {
        "_about": _about("three.json", "three-point translation of posterior intervals (M5b)"),
        "cases": cases,
    }


# ---------------------------------------------------------------- normal


def build_normal() -> dict[str, Any]:
    """Standard normal cdf and inverse cdf (scipy) on the grid the TypeScript code is tested on."""
    return {
        "_about": _about("normal.json", "standard normal cdf and inverse cdf from scipy"),
        "z": NORMAL_Z.tolist(),
        "cdf": stats.norm.cdf(NORMAL_Z).tolist(),
        "p": list(NORMAL_P),
        "ppf": stats.norm.ppf(np.array(NORMAL_P)).tolist(),
    }


# ---------------------------------------------------------------- season

SEASON_SECTION = 6
# Synthetic inputs, as the other sections: the season model's saved values are not used here.
SEASON_HCA = 2.6
SEASON_SIGMA = 12.0
SEASON_MISS = 2.2
SEASON_SEED = SEED
SEASON_SIMS = 20_000
SEASON_DRAWS = 100
# Paces well off 100, so the possession scale n / 100 is visibly not 1.
SEASON_PACE: tuple[float, ...] = (87.0, 88.0, 89.0, 90.0)
SEASON_CONF: tuple[int, ...] = (0, 0, 1, 1)
SEASON_BASE: tuple[float, ...] = (-4.0, 1.0, 3.0, 0.0)  # team mean nets; draws add noise
SEASON_DRAW_SD = 3.0
# (net home, net away, possessions): the per-game chance the TypeScript must reproduce.
SEASON_GAME_CASES: tuple[tuple[float, float, int], ...] = (
    (0.0, 0.0, 100),
    (5.0, -3.0, 98),
    (-7.5, 4.25, 103),
    (12.0, -12.0, 95),
    (1.5, 1.4, 101),
    (-20.0, -19.0, 100),
)


def _season_schedule() -> list[tuple[int, int]]:
    """Unbalanced: each pair meets 15 times, 12 at the lower team's home and 3 at the other's.

    A balanced schedule cancels the home edge out of every team's wins, so the golden league is
    lopsided on purpose: the home edge then moves the wins the test has to detect.
    """
    teams = len(SEASON_PACE)
    games: list[tuple[int, int]] = []
    for a in range(teams):
        for b in range(a + 1, teams):
            games += [(a, b)] * 12 + [(b, a)] * 3
    return games


def build_season() -> dict[str, Any]:
    """Per-game win chances and a small league's season wins, from seeded synthetic nets."""
    rng = _rng(SEASON_SECTION)
    base = np.array(SEASON_BASE)
    net = base + SEASON_DRAW_SD * rng.standard_normal((SEASON_DRAWS, len(base)))
    pace = np.array(SEASON_PACE)
    schedule = _season_schedule()
    games = np.array(schedule, dtype=np.int64)
    wins = simulate_seasons(
        net, SEASON_MISS, pace, games, SEASON_HCA, SEASON_SIGMA, SEASON_SIMS, SEASON_SEED
    )
    mean, lo, hi = wins_summary(wins)
    # Seasons are independent, so the standard error of a mean is the spread over root n. A
    # percentile of integer wins is not smooth, so the range ends are stored as the share of
    # seasons at or below the low end and at or above the high end; the TypeScript test compares
    # those shares with a two-proportion standard error.
    mean_se = wins.std(axis=0, ddof=1) / math.sqrt(SEASON_SIMS)
    # Standard deviation of wins, and its standard error from the normal approximation.
    sd = wins.std(axis=0, ddof=1)
    sd_se = sd / math.sqrt(2 * (SEASON_SIMS - 1))
    lo_share = (wins <= lo).mean(axis=0)
    hi_share = (wins >= hi).mean(axis=0)
    cases = []
    for net_home, net_away, possessions in SEASON_GAME_CASES:
        chance = game_win_prob([net_home], [net_away], [possessions], SEASON_HCA, SEASON_SIGMA)
        cases.append(
            {
                "netHome": net_home,
                "netAway": net_away,
                "n": possessions,
                "expected": float(chance[0]),
            }
        )
    return {
        "_about": _about("season.json", "season game chances and a small league's season wins"),
        "hca": SEASON_HCA,
        "sigma": SEASON_SIGMA,
        "missSd": SEASON_MISS,
        "seed": SEASON_SEED,
        "sims": SEASON_SIMS,
        "games": cases,
        "league": {
            "net": net.tolist(),
            "pace": SEASON_PACE,
            "schedule": [list(game) for game in schedule],
            "conf": list(SEASON_CONF),
        },
        "expected": {
            "mean": mean.tolist(),
            "lo": lo.tolist(),
            "hi": hi.tolist(),
            "meanSe": mean_se.tolist(),
            "sd": sd.tolist(),
            "sdSe": sd_se.tolist(),
            "loShare": lo_share.tolist(),
            "hiShare": hi_share.tolist(),
        },
    }


# ---------------------------------------------------------------- driver


def build_all(
    *, simulate_matchups: Sequence[int] | None = None, simulate_sims: int = SIMULATE_SIMS
) -> dict[str, dict[str, Any]]:
    """Every golden file's content keyed by file name. ``simulate_matchups`` picks a subset."""
    return {
        "usage.json": build_usage(),
        "tilt.json": build_tilt(),
        "usage_adjust.json": build_usage_adjust(),
        "projection.json": build_projection(),
        "simulate.json": build_simulate(simulate_matchups, simulate_sims),
        "era.json": build_era(),
        "three.json": build_three(),
        "normal.json": build_normal(),
        "season.json": build_season(),
    }


def write_golden(
    out: Path,
    *,
    simulate_matchups: Sequence[int] | None = None,
    simulate_sims: int = SIMULATE_SIMS,
) -> None:
    """Write every golden file into ``out / "golden"``."""
    target = out / "golden"
    target.mkdir(parents=True, exist_ok=True)
    for name, content in build_all(
        simulate_matchups=simulate_matchups, simulate_sims=simulate_sims
    ).items():
        (target / name).write_text(dump_json(content))


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: ``python -m simnba.app_golden --out web/tests``."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True, help="directory that receives golden/")
    args = parser.parse_args(argv)
    write_golden(args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
