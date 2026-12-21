"""Possession-level game simulator (Phase 4, H) and the win-probability baselines.

Data tiers used: play-by-play (stints, 2007-08+) for lineups, possessions and the points
distribution; RAPM draws and the usage curve come from the box and play-by-play tiers.

Everything here is a pure function: no database, no file IO. The Phase 4 runner loads the data
and calls these.
"""

import numpy as np
import numpy.typing as npt
import pandas as pd

FloatArray = npt.NDArray[np.float64]

MAX_POINTS = 4  # a one-possession row scores 0..4 points (and-one three, rare four-point play)
_BISECT_STEPS = 100
_THETA_BOUND = 200.0  # bisection bracket for the tilt parameter; far beyond any reachable mean

_STINT_COLS = (
    "game_id", "stint", "home_team_id", "away_team_id", "home_pts", "away_pts",
    "home_poss", "away_poss", "season",
    *(f"home_p{i}" for i in range(1, 6)), *(f"away_p{i}" for i in range(1, 6)),
)  # fmt: skip


def _check_columns(frame: pd.DataFrame, cols: tuple[str, ...], what: str) -> None:
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"{what} is missing columns {missing}")


# ---------------------------------------------------------------- points distribution


def points_distribution(stints: pd.DataFrame) -> tuple[FloatArray, int, int]:
    """Shares pi_k of k = 0..4 points on single-possession offence rows.

    Both offence rows of every stint (home: home_pts/home_poss, away: away_pts/away_poss) with
    exactly one possession are used. Returns (pi, rows used, rows dropped for > 4 points). The
    count of rows used includes the dropped ones; pi is computed on the rest.
    """
    _check_columns(stints, _STINT_COLS, "stints")
    pts = np.concatenate(
        [
            stints.loc[stints["home_poss"] == 1, "home_pts"].to_numpy(),
            stints.loc[stints["away_poss"] == 1, "away_pts"].to_numpy(),
        ]
    ).astype("int64")
    if len(pts) == 0:
        raise ValueError("no single-possession offence rows")
    if (pts < 0).any():
        raise ValueError("negative points in a single-possession row")
    keep = pts <= MAX_POINTS
    counts = np.bincount(pts[keep], minlength=MAX_POINTS + 1).astype("float64")
    if counts.sum() == 0:
        raise ValueError("every single-possession row scored more than 4 points")
    return counts / counts.sum(), len(pts), int((~keep).sum())


# ---------------------------------------------------------------- exponential tilt


def _tilted(log_pi: FloatArray, theta: FloatArray) -> FloatArray:
    """Rows of p_k proportional to pi_k exp(theta k), computed stably in log space."""
    k = np.arange(len(log_pi), dtype="float64")
    logw = log_pi[None, :] + theta[:, None] * k[None, :]
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    return np.asarray(w / w.sum(axis=1, keepdims=True), dtype="float64")


def tilt(pi: FloatArray, mu: FloatArray) -> FloatArray:
    """Exponential tilt p_k proportional to pi_k exp(theta k) with sum_k k p_k = mu exactly.

    The tilted mean is strictly increasing in theta, so theta is found by bisection, run on all
    of ``mu`` at once (100 halvings of [-200, 200] resolve theta far below float precision;
    the mean error is below 1e-9 everywhere the mean can be represented). theta = 0 when mu
    is the mean of pi. ``mu`` must lie in the open interval (min k, max k) with pi_k > 0.
    """
    pi = np.asarray(pi, dtype="float64")
    mu = np.asarray(mu, dtype="float64")
    support = np.flatnonzero(pi > 0)
    if len(support) < 2:
        raise ValueError("pi needs at least two outcomes with positive mass")
    lo_k, hi_k = float(support[0]), float(support[-1])
    if not np.all((mu > lo_k) & (mu < hi_k)):
        raise ValueError(f"mu outside the open interval ({lo_k}, {hi_k})")
    with np.errstate(divide="ignore"):
        log_pi = np.log(pi)
    k = np.arange(len(pi), dtype="float64")
    lo = np.full(len(mu), -_THETA_BOUND)
    hi = np.full(len(mu), _THETA_BOUND)
    for _ in range(_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        below = _tilted(log_pi, mid) @ k < mu
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return _tilted(log_pi, 0.5 * (lo + hi))
