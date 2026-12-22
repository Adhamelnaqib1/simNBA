"""Quantile-mapping era translation, variance interval model and back-test units (M2-M4).

A player-season's per-36-minute box rate is translated from source season ``s`` to target season
``t`` (or pooled target season list ``T``) by preserving its within-season weighted mid-rank:
``r_hat = Q_T(u_s)``. Training players use the member mid-rank in ``R_s``; held-out players and
hypothetical queries use the outsider mid-rank against ``R_s`` (training players only).

Uncertainty is modelled on the normal-score scale: ``z_t | z_s ~ N(a + b * z_s, sigma^2)`` with
``sigma^2 = c0 + cD * D + ch * (1000/min_s + 1000/min_t) + cz * z_s^2`` (all c >= 0), fitted by
Gaussian maximum likelihood on both time directions of every training pair (M3d). For ``b < 1``
the centre moves toward the fixed point ``a / (1 - b)``, so a top-rank player's interval is not
centred on his own rank. The interval is
``Phi(a + b z_s + q * sigma)`` for the learned quantiles ``q_lo`` and ``q_hi`` of the standardised
cross-era training residuals, mapped through ``Q_T``. The season gap is reported but not modelled:
it correlates with distance at 0.74 and a hypothetical has none.
Interval ends are read after rescaling every reference season to the noise of the player's own
minutes (M3c), so a few-minute season no longer enters at its raw rate, though its rescaled rate
can still set an end. The point stays on the unmatched reference.
Point estimates keep the player's rank with no regression to the mean (D5), so the point can sit
near one end of its interval; hypothetical queries use ``min_t = min_s`` (D6), with the same
formula as the back-test.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import optimize, special

from simnba.config import season_start_year
from simnba.factor_validation import _clustered_se

FloatArray = npt.NDArray[np.float64]

# Numerical unit (thousands of minutes) for scaling 1/min_s + 1/min_t, not a weight.
MINUTES_UNIT: float = 1000.0
VAR_TERMS: tuple[str, ...] = ("const", "distance", "inv_minutes", "rank_sq")
# Solver guard against division by a vanishing fitted variance, and the stopping rules.
_VAR_FLOOR: float = 1e-6
_IRLS_TOL: float = 1e-8
# Smallest step length of the damped variance solver (2**-30).
_MIN_STEP: float = 2.0**-30
_MAX_IRLS_ITER: int = 200
_MAX_BLOCK_ROUNDS: int = 200
# Learned quantile levels of the standardised cross-era residuals (M3d).
_Q_LEVELS: tuple[float, float] = (0.025, 0.975)

_PAIR_COLS = [
    "player_id",
    "season_s",
    "season_t",
    "rate_s",
    "rate_t",
    "min_s",
    "min_t",
    "gap",
]
_ERROR_COLS = [
    "player_id",
    "season_s",
    "season_t",
    "gap",
    "distance",
    "min_s",
    "min_t",
    "z_s",
    "z_t",
    "e",
]
_BACKTEST_COLS = [
    "stat",
    "player_id",
    "season_s",
    "season_t",
    "era_s",
    "era_t",
    "gap",
    "distance",
    "min_s",
    "min_t",
    "z_s",
    "weight",
    "y",
    "pred_model",
    "lo",
    "hi",
    "sigma",
    "pred_b1",
    "pred_b2",
]


def rates(box: pd.DataFrame, stat: str) -> pd.DataFrame:
    """Compute per-36-minute rates and minute weights for ``stat`` where ``min_<stat> > 0``."""
    min_col = f"min_{stat}"
    required = ("season", "player_id", stat, min_col)
    missing = [col for col in required if col not in box.columns]
    if missing:
        raise ValueError(f"box frame missing required columns: {missing}")

    sub = box.loc[box[min_col] > 0, list(required)]
    mins = sub[min_col].to_numpy(dtype=np.float64)
    vals = sub[stat].to_numpy(dtype=np.float64)
    return pd.DataFrame(
        {
            "season": sub["season"].to_numpy(),
            "player_id": sub["player_id"].to_numpy(dtype=np.int64),
            "rate": 36.0 * vals / mins,
            "weight": mins,
        }
    )


@dataclass(frozen=True)
class Reference:
    """Weighted empirical distribution for one season (or pooled seasons) of training players."""

    sorted_values: FloatArray
    sorted_weights: FloatArray
    unique_values: FloatArray
    unique_midranks: FloatArray
    total_weight: float

    def member_midrank(self, x: npt.ArrayLike) -> FloatArray:
        """Return weighted mid-ranks for values that are members of this reference."""
        x_arr = np.asarray(x, dtype=np.float64)
        if x_arr.size == 0:
            return np.empty(x_arr.shape, dtype=np.float64)
        idx = np.searchsorted(self.unique_values, x_arr, side="left")
        clipped = np.minimum(idx, len(self.unique_values) - 1)
        found = (idx < len(self.unique_values)) & (self.unique_values[clipped] == x_arr)
        if not np.all(found):
            bad = x_arr[~found]
            raise ValueError(f"value(s) not present in reference: {bad[:5]!r}")
        return np.asarray(self.unique_midranks[clipped], dtype=np.float64)

    def outsider_midrank(self, x: npt.ArrayLike, w: npt.ArrayLike) -> FloatArray:
        """Return weighted mid-ranks for observations ``(x, w)`` not in this reference."""
        x_arr = np.asarray(x, dtype=np.float64)
        w_arr = np.asarray(w, dtype=np.float64)
        if x_arr.shape != w_arr.shape:
            raise ValueError(f"shape mismatch: x {x_arr.shape} vs w {w_arr.shape}")
        if x_arr.size == 0:
            return np.empty(x_arr.shape, dtype=np.float64)
        if not np.all(np.isfinite(x_arr)) or not np.all(np.isfinite(w_arr)):
            raise ValueError("outsider values and weights must be finite")
        if np.any(w_arr < 0):
            raise ValueError("outsider weights must be non-negative")

        cum_w = np.empty(len(self.sorted_weights) + 1, dtype=np.float64)
        cum_w[0] = 0.0
        np.cumsum(self.sorted_weights, out=cum_w[1:])
        left = np.searchsorted(self.sorted_values, x_arr, side="left")
        right = np.searchsorted(self.sorted_values, x_arr, side="right")
        w_less = cum_w[left]
        w_equal = cum_w[right] - w_less
        u = (w_less + 0.5 * w_equal + 0.5 * w_arr) / (self.total_weight + w_arr)
        return np.asarray(u, dtype=np.float64)

    def quantile(self, u: npt.ArrayLike) -> FloatArray:
        """Evaluate the piecewise-linear inverse CDF, clamped constant beyond the ends."""
        return np.asarray(
            np.interp(np.asarray(u, dtype=np.float64), self.unique_midranks, self.unique_values),
            dtype=np.float64,
        )


def build_reference(values: npt.ArrayLike, weights: npt.ArrayLike) -> Reference:
    """Construct a weighted ``Reference``; raises ``ValueError`` on empty, NaN/inf or w <= 0."""
    v = np.asarray(values, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if v.ndim != 1 or w.ndim != 1 or len(v) != len(w):
        raise ValueError("values and weights must be 1-D arrays of the same length")
    if len(v) == 0:
        raise ValueError("reference cannot be empty")
    if not np.all(np.isfinite(v)) or not np.all(np.isfinite(w)):
        raise ValueError("reference values and weights must be finite")
    if np.any(w <= 0):
        raise ValueError("reference weights must be positive")

    order = np.argsort(v, kind="mergesort")
    sv = v[order]
    sw = w[order]
    total_w = float(sw.sum())

    uv, start_idx = np.unique(sv, return_index=True)
    uw = np.add.reduceat(sw, start_idx)
    cum_after = np.cumsum(uw)
    cum_before = cum_after - uw
    unique_midranks = (cum_before + 0.5 * uw) / total_w
    return Reference(
        sorted_values=sv,
        sorted_weights=sw,
        unique_values=uv,
        unique_midranks=unique_midranks,
        total_weight=total_w,
    )


def build_refs(r: pd.DataFrame, train_players: Collection[int]) -> dict[str, Reference]:
    """Build one ``Reference`` per season from training players' rows of ``r``."""
    sub = r.loc[r["player_id"].isin(train_players)]
    refs: dict[str, Reference] = {}
    for season in sorted(sub["season"].unique()):
        g = sub.loc[sub["season"] == season]
        refs[str(season)] = build_reference(
            g["rate"].to_numpy(dtype=np.float64),
            g["weight"].to_numpy(dtype=np.float64),
        )
    return refs


def pooled_ref(
    r: pd.DataFrame,
    train_players: Collection[int],
    seasons: Sequence[str],
) -> Reference:
    """Build one pooled ``Reference`` across ``seasons`` from training players' rows of ``r``."""
    target_set = set(seasons)
    if not target_set:
        raise ValueError("seasons cannot be empty")
    sub = r.loc[r["player_id"].isin(train_players) & r["season"].isin(target_set)]
    return build_reference(
        sub["rate"].to_numpy(dtype=np.float64),
        sub["weight"].to_numpy(dtype=np.float64),
    )


def era_distance(z: pd.DataFrame, source: str, targets: Sequence[str]) -> float:
    """RMS distance between ``source`` and the mean of ``targets`` in standardised feature space."""
    target_list = list(targets)
    if not target_list:
        raise ValueError("targets cannot be empty")
    if source not in z.index:
        raise ValueError(f"source season {source!r} not found in z index")
    missing = [t for t in target_list if t not in z.index]
    if missing:
        raise ValueError(f"target season(s) not found in z index: {missing}")

    z_s = z.loc[source].to_numpy(dtype=np.float64)
    z_t = z.loc[target_list].to_numpy(dtype=np.float64).mean(axis=0)
    return float(np.sqrt(np.mean((z_t - z_s) ** 2)))


def _empty_pairs() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": pd.Series(dtype=np.int64),
            "season_s": pd.Series(dtype=object),
            "season_t": pd.Series(dtype=object),
            "rate_s": pd.Series(dtype=np.float64),
            "rate_t": pd.Series(dtype=np.float64),
            "min_s": pd.Series(dtype=np.float64),
            "min_t": pd.Series(dtype=np.float64),
            "gap": pd.Series(dtype=np.int64),
        }
    )


def player_pairs(
    r: pd.DataFrame,
    players: Collection[int],
    *,
    eras: Mapping[str, int] | None,
) -> pd.DataFrame:
    """Enumerate ordered season pairs ``s < t`` per player (cross-era only when ``eras`` given)."""
    sub = r.loc[r["player_id"].isin(players)].copy()
    if sub.empty:
        return _empty_pairs()
    if sub.duplicated(["player_id", "season"]).any():
        raise ValueError("duplicate (player_id, season) rows in rates frame")

    unique_seasons = sub["season"].unique()
    year_map = {str(s): season_start_year(str(s)) for s in unique_seasons}
    sub["_year"] = sub["season"].astype(str).map(year_map).astype(np.int64)

    if eras is not None:
        missing = [str(s) for s in unique_seasons if str(s) not in eras]
        if missing:
            raise ValueError(f"seasons missing from eras mapping: {missing}")
        sub["_era"] = sub["season"].astype(str).map(eras).astype(np.int64)

    sub = sub.sort_values(["player_id", "_year"], kind="mergesort").reset_index(drop=True)
    pids = sub["player_id"].to_numpy(dtype=np.int64)
    seasons = sub["season"].astype(str).to_numpy()
    years = sub["_year"].to_numpy(dtype=np.int64)
    rate_arr = sub["rate"].to_numpy(dtype=np.float64)
    min_arr = sub["weight"].to_numpy(dtype=np.float64)
    era_arr = sub["_era"].to_numpy(dtype=np.int64) if eras is not None else None

    boundaries = np.flatnonzero(np.diff(pids) != 0) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [len(pids)]))

    idx_s_parts: list[npt.NDArray[np.intp]] = []
    idx_t_parts: list[npt.NDArray[np.intp]] = []
    for start, end in zip(starts, ends, strict=True):
        k = int(end - start)
        if k < 2:
            continue
        i, j = np.triu_indices(k, k=1)
        si = start + i
        sj = start + j
        if era_arr is not None:
            keep = era_arr[si] != era_arr[sj]
            si = si[keep]
            sj = sj[keep]
        if si.size > 0:
            idx_s_parts.append(si)
            idx_t_parts.append(sj)

    if not idx_s_parts:
        return _empty_pairs()

    idx_s = np.concatenate(idx_s_parts)
    idx_t = np.concatenate(idx_t_parts)
    return pd.DataFrame(
        {
            "player_id": pids[idx_s],
            "season_s": seasons[idx_s],
            "season_t": seasons[idx_t],
            "rate_s": rate_arr[idx_s],
            "rate_t": rate_arr[idx_t],
            "min_s": min_arr[idx_s],
            "min_t": min_arr[idx_t],
            "gap": years[idx_t] - years[idx_s] - 1,
        },
        columns=_PAIR_COLS,
    )


def _pairwise_distances(
    season_s: npt.NDArray[Any],
    season_t: npt.NDArray[Any],
    z: pd.DataFrame,
) -> FloatArray:
    """Compute ``era_distance(z, s, [t])`` for each pair, caching unique ``(s, t)`` keys."""
    unique_s = {str(s) for s in np.unique(season_s)}
    unique_t = {str(t) for t in np.unique(season_t)}
    dist_cache: dict[tuple[str, str], float] = {}
    for s in unique_s:
        for t in unique_t:
            if (s, t) not in dist_cache:
                dist_cache[(s, t)] = era_distance(z, s, [t])
    return np.fromiter(
        (dist_cache[(str(s), str(t))] for s, t in zip(season_s, season_t, strict=True)),
        dtype=np.float64,
        count=len(season_s),
    )


def _empty_errors() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "player_id": pd.Series(dtype=np.int64),
            "season_s": pd.Series(dtype=object),
            "season_t": pd.Series(dtype=object),
            "gap": pd.Series(dtype=np.int64),
            "distance": pd.Series(dtype=np.float64),
            "min_s": pd.Series(dtype=np.float64),
            "min_t": pd.Series(dtype=np.float64),
            "z_s": pd.Series(dtype=np.float64),
            "z_t": pd.Series(dtype=np.float64),
            "e": pd.Series(dtype=np.float64),
        },
        columns=_ERROR_COLS,
    )


def training_errors(
    r: pd.DataFrame,
    refs: Mapping[str, Reference],
    train_players: Collection[int],
    z: pd.DataFrame,
) -> pd.DataFrame:
    """Compute normal-score residuals ``e = z_t - z_s`` across all training player pairs (M3)."""
    pairs = player_pairs(r, train_players, eras=None)
    if pairs.empty:
        return _empty_errors()

    n = len(pairs)
    season_s = pairs["season_s"].astype(str).to_numpy()
    season_t = pairs["season_t"].astype(str).to_numpy()
    rate_s = pairs["rate_s"].to_numpy(dtype=np.float64)
    rate_t = pairs["rate_t"].to_numpy(dtype=np.float64)

    u_s = np.empty(n, dtype=np.float64)
    for season in np.unique(season_s):
        mask = season_s == season
        u_s[mask] = refs[str(season)].member_midrank(rate_s[mask])

    u_t = np.empty(n, dtype=np.float64)
    for season in np.unique(season_t):
        mask = season_t == season
        u_t[mask] = refs[str(season)].member_midrank(rate_t[mask])

    z_s = np.asarray(special.ndtri(u_s), dtype=np.float64)
    z_t = np.asarray(special.ndtri(u_t), dtype=np.float64)
    distance = _pairwise_distances(season_s, season_t, z)

    return pd.DataFrame(
        {
            "player_id": pairs["player_id"].to_numpy(dtype=np.int64),
            "season_s": season_s,
            "season_t": season_t,
            "gap": pairs["gap"].to_numpy(dtype=np.int64),
            "distance": distance,
            "min_s": pairs["min_s"].to_numpy(dtype=np.float64),
            "min_t": pairs["min_t"].to_numpy(dtype=np.float64),
            "z_s": z_s,
            "z_t": z_t,
            "e": z_t - z_s,
        },
        columns=_ERROR_COLS,
    )


@dataclass(frozen=True)
class IntervalModel:
    """M3d interval model: ``z_t | z_s ~ N(a + b z_s, sigma^2)`` with learned quantiles."""

    stat: str
    coef: dict[str, float]
    intercept: float
    slope: float
    q_lo: float
    q_hi: float
    n_pairs: int
    n_cross: int
    mean_e: float
    rho: float

    def centre(self, z_s: npt.ArrayLike) -> FloatArray:
        """Fitted normal-score centre ``a + b * z_s``: the source rank regresses to the mean."""
        return np.asarray(
            self.intercept + self.slope * np.asarray(z_s, dtype=np.float64), dtype=np.float64
        )

    def sigma(
        self,
        distance: npt.ArrayLike,
        min_s: npt.ArrayLike,
        min_t: npt.ArrayLike,
        z_s: npt.ArrayLike,
    ) -> FloatArray:
        """Predict the normal-score standard deviation ``sqrt(c0 + cD*D + ch*h + cz*z_s^2)``."""
        d = np.asarray(distance, dtype=np.float64)
        ms = np.asarray(min_s, dtype=np.float64)
        mt = np.asarray(min_t, dtype=np.float64)
        z = np.asarray(z_s, dtype=np.float64)
        h = MINUTES_UNIT / ms + MINUTES_UNIT / mt
        c = self.coef
        var = c["const"] + c["distance"] * d + c["inv_minutes"] * h + c["rank_sq"] * z**2
        return np.asarray(np.sqrt(var), dtype=np.float64)


def _gaussian_nll_gradient(design: FloatArray, y: FloatArray, coef: FloatArray) -> FloatArray:
    """Gradient of the Gaussian NLL, up to the constant 1/2, with floored rows contributing 0."""
    raw = design @ coef
    var = np.maximum(raw, _VAR_FLOOR)
    free = raw >= _VAR_FLOOR
    return np.asarray(design.T @ ((1.0 / var - y / var**2) * free), dtype=np.float64)


def _fit_gaussian_variance(design: FloatArray, y: FloatArray) -> FloatArray:
    """Gaussian ML for ``var = design @ c`` with ``c >= 0``, by damped reweighted NNLS.

    Each step solves the reweighted NNLS problem, whose solution ``n`` gives the direction
    ``d = n - c``. The undamped iteration can cycle (seen on a seeded system), so a step length
    ``t`` is halved from 1 while the gradient at ``c + t d`` points uphill along ``d``, down to
    ``2**-30``. When no step overshoots, this is the undamped iteration. Raises ``RuntimeError`` if
    it does not settle within the iteration cap.
    """
    coef, _ = optimize.nnls(design, y)
    for _ in range(_MAX_IRLS_ITER):
        var = np.maximum(design @ coef, _VAR_FLOOR)
        new, _ = optimize.nnls(design / var[:, None], y / var)
        step = new - coef
        if float(np.max(np.abs(step))) < _IRLS_TOL:
            return np.asarray(new, dtype=np.float64)
        t = 1.0
        while (
            t > _MIN_STEP and float(_gaussian_nll_gradient(design, y, coef + t * step) @ step) > 0.0
        ):
            t /= 2.0
        coef = coef + t * step
    raise RuntimeError(f"variance fit did not converge in {_MAX_IRLS_ITER} iterations")


def _weighted_line(z_s: FloatArray, z_t: FloatArray, var: FloatArray) -> tuple[float, float]:
    """Intercept and slope of the line of ``z_t`` on ``z_s``, weighted by ``1/var``."""
    scale = 1.0 / np.sqrt(var)
    x = np.column_stack([np.ones_like(z_s), z_s]) * scale[:, None]
    coef, *_ = np.linalg.lstsq(x, z_t * scale, rcond=None)
    return float(coef[0]), float(coef[1])


def _fit_centre_and_variance(
    z_s: FloatArray, z_t: FloatArray, distance: FloatArray, h: FloatArray
) -> tuple[float, float, FloatArray]:
    """Gaussian ML for ``(a, b, c)`` in M3d by block coordinate ascent.

    Start from the OLS line. Each round fits ``c`` to the squared residuals (the M3b solver), then
    refits the line with weights ``1/sigma^2``. Stops when the largest change over all six
    parameters is below ``_IRLS_TOL``; raises ``RuntimeError`` after ``_MAX_BLOCK_ROUNDS`` rounds.
    """
    ones = np.ones_like(z_s)
    design = np.column_stack([ones, distance, h, z_s**2])
    start, *_ = np.linalg.lstsq(np.column_stack([ones, z_s]), z_t, rcond=None)
    a, b = float(start[0]), float(start[1])
    c = np.zeros(design.shape[1], dtype=np.float64)
    for _ in range(_MAX_BLOCK_ROUNDS):
        resid = z_t - a - b * z_s
        new_c = _fit_gaussian_variance(design, resid**2)
        var = np.maximum(design @ new_c, _VAR_FLOOR)
        new_a, new_b = _weighted_line(z_s, z_t, var)
        change = max(abs(new_a - a), abs(new_b - b), float(np.max(np.abs(new_c - c))))
        a, b, c = new_a, new_b, new_c
        if change < _IRLS_TOL:
            return a, b, c
    raise RuntimeError(f"centre and variance fit did not converge in {_MAX_BLOCK_ROUNDS} rounds")


@dataclass(frozen=True)
class NoiseModel:
    """Noise of one reference's rates: mean, and Var(rate | w) = tau2 + s2 * 1000 / w (M3c)."""

    mean: float
    tau2: float
    s2: float


# Mixing-weight grid for the noise profile: the two corners, then a logit-spaced interior.
_PROFILE_GRID: FloatArray = np.concatenate(
    ([0.0], special.expit(np.linspace(-12.0, 12.0, 97)), [1.0])
)


def _profile_variance(y: FloatArray, x: FloatArray) -> tuple[float, float]:
    """Gaussian ML for ``Var = tau2 + s2 * x`` (x = 1000/w) by a one-dimensional profile (M3c).

    Write ``Var = k * b(lam)`` with ``b = (1 - lam) + lam * x / mean(x)``, ``lam`` in [0, 1]. For
    fixed ``lam`` the scale ``k = mean(y / b)`` is closed form, so only ``lam`` is searched: on the
    grid ``_PROFILE_GRID``, then bounded refinement between the best point's neighbours, keeping the
    better of the two. All ``y`` zero gives ``(0, 0)``. There is no iteration that can fail.
    """
    if not np.any(y > 0.0):
        return 0.0, 0.0
    x_mean = float(x.mean())
    xs = x / x_mean
    n = len(y)

    def objective(lam: float) -> float:
        b = (1.0 - lam) + lam * xs
        k = float(np.mean(y / b))
        return float(0.5 * (n * np.log(k) + float(np.sum(np.log(b))) + n))

    values = np.array([objective(float(lam)) for lam in _PROFILE_GRID])
    best = int(np.argmin(values))
    lo = float(_PROFILE_GRID[max(best - 1, 0)])
    hi = float(_PROFILE_GRID[min(best + 1, len(_PROFILE_GRID) - 1)])
    refined = optimize.minimize_scalar(
        objective,
        bounds=(lo, hi),
        method="bounded",
        options={"xatol": 1e-10 * (hi - lo) + 1e-14},
    )
    lam = float(refined.x) if float(refined.fun) < values[best] else float(_PROFILE_GRID[best])
    k = float(np.mean(y / ((1.0 - lam) + lam * xs)))
    return k * (1.0 - lam), k * lam / x_mean


def fit_noise_model(ref: Reference) -> NoiseModel:
    """Fit the M3c noise model to a reference's own rows by Gaussian ML on ``(r - m)^2``.

    ``m`` is the minutes-weighted mean rate. Every row counts once, so the fit sees the same rows
    the translation reads. The solver is ``_profile_variance``, which cannot fail to converge.
    """
    values = ref.sorted_values
    weights = ref.sorted_weights
    mean = float(np.sum(values * weights) / weights.sum())
    tau2, s2 = _profile_variance((values - mean) ** 2, MINUTES_UNIT / weights)
    return NoiseModel(mean=mean, tau2=tau2, s2=s2)


def matched_reference(ref: Reference, noise: NoiseModel, minutes: float) -> Reference:
    """Reference whose rows carry the sampling noise of ``minutes`` instead of their own (M3c).

    Each deviation from the mean scales by ``sqrt(Var(minutes) / Var(w))``, with the same
    weights. A row already at ``minutes`` does not move. Where both variances vanish the factor
    is 1, since nothing separates the two exposures.
    """
    if minutes <= 0 or not np.isfinite(minutes):
        raise ValueError("minutes must be positive and finite")
    weights = ref.sorted_weights
    target_var = noise.tau2 + noise.s2 * MINUTES_UNIT / minutes
    own_var = noise.tau2 + noise.s2 * MINUTES_UNIT / weights
    factor = np.sqrt(np.divide(target_var, own_var, out=np.ones_like(own_var), where=own_var > 0.0))
    values = np.maximum(0.0, noise.mean + (ref.sorted_values - noise.mean) * factor)
    return build_reference(values, weights)


def _matched_ends(
    target_ref: Reference,
    noise: NoiseModel,
    z_lo: FloatArray,
    z_hi: FloatArray,
    minutes: FloatArray,
    point: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Interval ends read from the target reference matched to each row's target minutes (M3c).

    ``z_lo`` and ``z_hi`` are the normal scores of the two ends. The ends come from
    ``matched_reference`` at the row's own target minutes, once per unique value, and are then
    clipped so that ``lo <= point <= hi``. The point itself is not matched.
    """
    lo = np.empty_like(point)
    hi = np.empty_like(point)
    for value in np.unique(minutes):
        mask = minutes == value
        matched = matched_reference(target_ref, noise, float(value))
        lo[mask] = matched.quantile(special.ndtr(z_lo[mask]))
        hi[mask] = matched.quantile(special.ndtr(z_hi[mask]))
    return np.minimum(lo, point), np.maximum(hi, point)


def _interval(
    model: IntervalModel,
    target_ref: Reference,
    z_s: FloatArray,
    distance: FloatArray,
    min_s: FloatArray,
    min_t: FloatArray,
    point: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return ``(sigma, lo, hi)`` of the M3d interval for rows translated into ``target_ref``.

    The back-test and the hypothetical both call this, so the formula cannot drift between them.
    The centre is ``a + b z_s`` and the ends are ``centre + q * sigma`` read through the matched
    target reference.
    """
    sigma = model.sigma(distance, min_s, min_t, z_s)
    centre = model.centre(z_s)
    lo, hi = _matched_ends(
        target_ref,
        fit_noise_model(target_ref),
        centre + model.q_lo * sigma,
        centre + model.q_hi * sigma,
        min_t,
        point,
    )
    return sigma, lo, hi


def _require_bracket(stat: str, q_lo: float, q_hi: float) -> None:
    """Raise ``ValueError`` unless the learned quantiles bracket zero strictly (M3d)."""
    if not q_lo < 0.0 < q_hi:
        raise ValueError(f"learned quantiles for {stat!r} do not bracket zero")


def fit_interval_model(
    errors: pd.DataFrame,
    stat: str,
    eras: Mapping[str, int],
) -> IntervalModel:
    """Fit the M3d interval (centre, variance and learned quantiles) on training pairs.

    Every training pair enters the centre, variance and quantile fit twice with equal weight: once
    as (z_s, z_t) and once as (z_t, z_s), so the fit does not depend on which season is called the
    source. ``q_lo`` and ``q_hi`` are the 2.5% and 97.5% points of the standardised residuals over
    the cross-era pairs only, so they are learned rather than assumed normal. The diagnostics
    ``mean_e`` and ``rho`` stay forward-only. Raises ``ValueError`` on an empty frame, when no pair
    crosses eras, or unless the learned quantiles bracket zero.
    """
    if errors.empty:
        raise ValueError(f"errors frame for {stat!r} is empty")

    cross_fwd = np.array(
        [
            eras[str(a)] != eras[str(b)]
            for a, b in zip(errors["season_s"], errors["season_t"], strict=True)
        ],
        dtype=bool,
    )
    n_cross = int(cross_fwd.sum())
    if n_cross == 0:
        raise ValueError(f"no cross-era pairs for {stat!r}; the quantiles cannot be learned")

    fwd_d = errors["distance"].to_numpy(dtype=np.float64)
    fwd_min_s = errors["min_s"].to_numpy(dtype=np.float64)
    fwd_min_t = errors["min_t"].to_numpy(dtype=np.float64)
    fwd_z_s = errors["z_s"].to_numpy(dtype=np.float64)
    fwd_z_t = errors["z_t"].to_numpy(dtype=np.float64)
    e = errors["e"].to_numpy(dtype=np.float64)

    # Both directions: the swapped copy of a pair reads the later season as the source (M3d).
    d = np.concatenate([fwd_d, fwd_d])
    z_s = np.concatenate([fwd_z_s, fwd_z_t])
    z_t = np.concatenate([fwd_z_t, fwd_z_s])
    min_s = np.concatenate([fwd_min_s, fwd_min_t])
    min_t = np.concatenate([fwd_min_t, fwd_min_s])
    cross = np.concatenate([cross_fwd, cross_fwd])

    h = MINUTES_UNIT / min_s + MINUTES_UNIT / min_t
    intercept, slope, coef = _fit_centre_and_variance(z_s, z_t, d, h)
    design = np.column_stack([np.ones(len(d), dtype=np.float64), d, h, z_s**2])
    sigma = np.sqrt(design @ coef)
    standardised = (z_t - intercept - slope * z_s)[cross] / sigma[cross]
    q_lo, q_hi = (float(q) for q in np.quantile(standardised, _Q_LEVELS))
    _require_bracket(stat, q_lo, q_hi)

    # Diagnostics only (never used in the fit): omega-weighted mean error and slope rho.
    omega = fwd_min_s * fwd_min_t / (fwd_min_s + fwd_min_t)
    w_sum = float(omega.sum())
    ws = omega / w_sum
    mean_e = float(np.sum(ws * e))
    dzs = fwd_z_s - float(np.sum(ws * fwd_z_s))
    dzt = fwd_z_t - float(np.sum(ws * fwd_z_t))
    var_zs = float(np.sum(ws * dzs * dzs))
    rho = float(np.sum(ws * dzs * dzt) / var_zs) if var_zs > 0.0 else float("nan")

    return IntervalModel(
        stat=stat,
        coef={term: float(c) for term, c in zip(VAR_TERMS, coef, strict=True)},
        intercept=intercept,
        slope=slope,
        q_lo=q_lo,
        q_hi=q_hi,
        n_pairs=len(errors),
        n_cross=n_cross,
        mean_e=mean_e,
        rho=rho,
    )


def _empty_backtest() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "stat": pd.Series(dtype=object),
            "player_id": pd.Series(dtype=np.int64),
            "season_s": pd.Series(dtype=object),
            "season_t": pd.Series(dtype=object),
            "era_s": pd.Series(dtype=np.int64),
            "era_t": pd.Series(dtype=np.int64),
            "gap": pd.Series(dtype=np.int64),
            "distance": pd.Series(dtype=np.float64),
            "min_s": pd.Series(dtype=np.float64),
            "min_t": pd.Series(dtype=np.float64),
            "z_s": pd.Series(dtype=np.float64),
            "weight": pd.Series(dtype=np.float64),
            "y": pd.Series(dtype=np.float64),
            "pred_model": pd.Series(dtype=np.float64),
            "lo": pd.Series(dtype=np.float64),
            "hi": pd.Series(dtype=np.float64),
            "sigma": pd.Series(dtype=np.float64),
            "pred_b1": pd.Series(dtype=np.float64),
            "pred_b2": pd.Series(dtype=np.float64),
        },
        columns=_BACKTEST_COLS,
    )


def _reversed_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    """Read each pair backwards: the later season becomes the source, with its own minutes."""
    swapped = {
        "season_s": "season_t",
        "season_t": "season_s",
        "rate_s": "rate_t",
        "rate_t": "rate_s",
        "min_s": "min_t",
        "min_t": "min_s",
    }
    return pairs.rename(columns=swapped)[_PAIR_COLS]


def backtest_units(
    r: pd.DataFrame,
    refs: Mapping[str, Reference],
    heldout: Collection[int],
    eras: Mapping[str, int],
    z: pd.DataFrame,
    pace: pd.Series,
    model: IntervalModel,
    stat: str,
    *,
    reverse: bool = False,
) -> pd.DataFrame:
    """Build held-out cross-era back-test units for one stat against B1 and B2 (M4).

    With ``reverse=True`` each unit translates the later season to the earlier one, with its own
    minutes; the gap stays the same non-negative number. The reverse units are for coverage only.
    """
    pairs = player_pairs(r, heldout, eras=eras)
    if pairs.empty:
        return _empty_backtest()
    if reverse:
        pairs = _reversed_pairs(pairs)

    n = len(pairs)
    season_s = pairs["season_s"].astype(str).to_numpy()
    season_t = pairs["season_t"].astype(str).to_numpy()
    rate_s = pairs["rate_s"].to_numpy(dtype=np.float64)
    rate_t = pairs["rate_t"].to_numpy(dtype=np.float64)
    min_s = pairs["min_s"].to_numpy(dtype=np.float64)
    min_t = pairs["min_t"].to_numpy(dtype=np.float64)
    gap = pairs["gap"].to_numpy(dtype=np.int64)

    u_s = np.empty(n, dtype=np.float64)
    for season in np.unique(season_s):
        mask = season_s == season
        u_s[mask] = refs[str(season)].outsider_midrank(rate_s[mask], min_s[mask])

    z_s = np.asarray(special.ndtri(u_s), dtype=np.float64)
    distance = _pairwise_distances(season_s, season_t, z)

    pred_model = np.empty(n, dtype=np.float64)
    sigma = np.empty(n, dtype=np.float64)
    lo = np.empty(n, dtype=np.float64)
    hi = np.empty(n, dtype=np.float64)
    for season in np.unique(season_t):
        mask = season_t == season
        target_ref = refs[str(season)]
        pred_model[mask] = target_ref.quantile(u_s[mask])
        sigma[mask], lo[mask], hi[mask] = _interval(
            model,
            target_ref,
            z_s[mask],
            distance[mask],
            min_s[mask],
            min_t[mask],
            pred_model[mask],
        )

    pace_s = pace.reindex(season_s).to_numpy(dtype=np.float64)
    pace_t = pace.reindex(season_t).to_numpy(dtype=np.float64)
    pred_b2 = rate_s * (pace_t / pace_s)

    era_s = np.fromiter((eras[str(s)] for s in season_s), dtype=np.int64, count=n)
    era_t = np.fromiter((eras[str(t)] for t in season_t), dtype=np.int64, count=n)

    return pd.DataFrame(
        {
            "stat": np.full(n, stat, dtype=object),
            "player_id": pairs["player_id"].to_numpy(dtype=np.int64),
            "season_s": season_s,
            "season_t": season_t,
            "era_s": era_s,
            "era_t": era_t,
            "gap": gap,
            "distance": distance,
            "min_s": min_s,
            "min_t": min_t,
            "z_s": z_s,
            "weight": min_s * min_t / (min_s + min_t),
            "y": rate_t,
            "pred_model": pred_model,
            "lo": lo,
            "hi": hi,
            "sigma": sigma,
            "pred_b1": rate_s,
            "pred_b2": pred_b2,
        },
        columns=_BACKTEST_COLS,
    )


def translate_hypothetical(
    rate: float,
    minutes: float,
    source: str,
    targets: Sequence[str],
    refs: Mapping[str, Reference],
    target_ref: Reference,
    model: IntervalModel,
    z: pd.DataFrame,
    *,
    member: bool,
) -> tuple[float, float, float]:
    """Translate one hypothetical player-season with ``min_t = minutes`` (D6, same M3d formula)."""
    if minutes <= 0 or not np.isfinite(minutes):
        raise ValueError("minutes must be positive and finite")
    src_ref = refs[source]
    r_arr = np.array([rate], dtype=np.float64)
    if member:
        u_s = src_ref.member_midrank(r_arr)
    else:
        u_s = src_ref.outsider_midrank(r_arr, np.array([minutes], dtype=np.float64))

    z_s = np.asarray(special.ndtri(u_s), dtype=np.float64)
    dist = era_distance(z, source, targets)
    minutes_arr = np.array([minutes], dtype=np.float64)
    point = target_ref.quantile(u_s)
    _, lo, hi = _interval(model, target_ref, z_s, np.full(1, dist), minutes_arr, minutes_arr, point)
    return float(point[0]), float(lo[0]), float(hi[0])


def weighted_comparison(
    y: npt.ArrayLike,
    weight: npt.ArrayLike,
    pred_model: npt.ArrayLike,
    pred_other: npt.ArrayLike,
    players: npt.ArrayLike,
) -> tuple[float, float, float, float, float]:
    """Return ``(mse_model, mse_other, gain, se, z)`` with player-clustered SE (M4).

    ``gain = mse_other - mse_model``, so positive favours the model.
    """
    y_arr = np.asarray(y, dtype=np.float64)
    w_arr = np.asarray(weight, dtype=np.float64)
    pm_arr = np.asarray(pred_model, dtype=np.float64)
    po_arr = np.asarray(pred_other, dtype=np.float64)
    p_arr = np.asarray(players)

    n = len(y_arr)
    if n == 0:
        raise ValueError("comparison arrays cannot be empty")
    if not (len(w_arr) == len(pm_arr) == len(po_arr) == len(p_arr) == n):
        raise ValueError("comparison arrays must have equal length")
    if (
        not np.all(np.isfinite(y_arr))
        or not np.all(np.isfinite(w_arr))
        or not np.all(np.isfinite(pm_arr))
        or not np.all(np.isfinite(po_arr))
    ):
        raise ValueError("comparison values and weights must be finite")
    if np.any(w_arr < 0):
        raise ValueError("weights must be non-negative")

    w_sum = float(w_arr.sum())
    if w_sum <= 0.0:
        raise ValueError("sum of weights must be positive")

    sq_model = (pm_arr - y_arr) ** 2
    sq_other = (po_arr - y_arr) ** 2
    mse_model = float(np.sum(w_arr * sq_model) / w_sum)
    mse_other = float(np.sum(w_arr * sq_other) / w_sum)
    gain = mse_other - mse_model

    values = n * w_arr * (sq_other - sq_model) / w_sum
    se = _clustered_se(values, p_arr)
    z_stat = float(gain / se) if np.isfinite(se) and se > 0.0 else float("nan")
    return mse_model, mse_other, gain, se, z_stat
