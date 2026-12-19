"""Penalized Poisson GLM (log link, offset) with grouped CV and a cluster bootstrap.

Model: y_u ~ Poisson(mu_u), log mu = offset + X beta. Minimised objective (Poisson
pseudo-likelihood, constants in y dropped):

    sum_u (mu_u - y_u * eta_u) + lam * sum_{j penalized} beta_j**2,   eta = offset + X beta.

Unpenalized columns (fixed effects, age terms, intercept) stay free. Pseudo-likelihood gives
consistent means under overdispersion; phi = Pearson chi2 / (n - p) is reported alongside.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse
from scipy.optimize import minimize
from sklearn.model_selection import GroupKFold

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

# Numerical guard only, not a model parameter: exp(100) ~ 2.7e43, so mu and its sums over any
# realistic n stay far below the float64 overflow at exp(709). Line searches can probe wild eta.
_ETA_MAX = 100.0


@dataclass(frozen=True)
class PoissonFit:
    """Result of one penalized Poisson fit. `converged` must be checked by the caller."""

    coef: FloatArray
    converged: bool
    n_iter: int
    deviance: float
    pearson_phi: float
    lam: float


def _validate(
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    lam: float,
) -> None:
    n, p = x.shape
    if y.shape != (n,) or offset.shape != (n,):
        raise ValueError(f"shape mismatch: X {x.shape}, y {y.shape}, offset {offset.shape}")
    if not np.all(np.isfinite(y)) or np.any(y < 0):
        raise ValueError("y must be finite and non-negative")
    if not np.all(np.isfinite(offset)):
        raise ValueError("offset must be finite")
    if penalized.dtype != np.bool_ or penalized.shape != (p,):
        raise ValueError(f"penalized must be a bool array of length {p}")
    if not np.isfinite(lam) or lam < 0:
        raise ValueError("lam must be finite and >= 0")


def _mu(beta: FloatArray, x: sparse.csr_matrix, offset: FloatArray) -> FloatArray:
    eta = np.minimum(offset + x @ beta, _ETA_MAX)
    return np.asarray(np.exp(eta), dtype=float)


def objective_and_grad(
    beta: FloatArray,
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    lam: float,
) -> tuple[float, FloatArray]:
    """Penalized Poisson objective and its analytic gradient X'(mu - y) + 2*lam*mask*beta."""
    eta = np.minimum(offset + x @ beta, _ETA_MAX)
    mu = np.exp(eta)
    pen_beta = np.where(penalized, beta, 0.0)
    value = float(np.sum(mu - y * eta) + lam * np.dot(pen_beta, pen_beta))
    grad = np.asarray(x.T @ (mu - y)) + 2.0 * lam * pen_beta
    return value, grad


def poisson_deviance(y: FloatArray, mu: FloatArray) -> FloatArray:
    """Per-unit Poisson deviance 2*[y*log(y/mu) - (y - mu)], with y*log(y/mu) = 0 at y = 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return np.asarray(2.0 * (term - (y - mu)), dtype=float)


def fit_poisson(
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    lam: float,
    *,
    x0: FloatArray | None = None,
) -> PoissonFit:
    """Fit the penalized Poisson GLM with L-BFGS-B. `x0` warm-starts the solver."""
    x = sparse.csr_matrix(x)
    _validate(x, y, offset, penalized, lam)
    n, p = x.shape
    start = np.zeros(p) if x0 is None else np.asarray(x0, dtype=float)
    res = minimize(
        objective_and_grad,
        start,
        args=(x, y, offset, penalized, lam),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 5000, "maxfun": 20000, "ftol": 1e-15, "gtol": 1e-8},
    )
    coef = np.asarray(res.x, dtype=float)
    mu = _mu(coef, x, offset)
    dev = float(np.sum(poisson_deviance(y, mu)))
    dof = max(n - p, 1)
    phi = float(np.sum((y - mu) ** 2 / mu) / dof)
    return PoissonFit(coef, bool(res.success), int(res.nit), dev, phi, float(lam))


def cv_lambda(
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    groups: npt.NDArray[np.generic],
    lams: Sequence[float] | FloatArray,
    n_splits: int = 5,
    seed: int = 42,
) -> tuple[float, pd.DataFrame]:
    """Choose lambda by GroupKFold CV on mean held-out Poisson deviance per unit.

    GroupKFold is deterministic (no shuffle), so `seed` only labels the run; it is stored in
    `table.attrs["seed"]`. Returns (best_lam, table[lam, mean_dev, se_dev, at_edge]); `at_edge`
    is True on the best row when it is the smallest or largest grid value, meaning the grid
    did not bracket the optimum.
    """
    x = sparse.csr_matrix(x)
    grid = np.sort(np.asarray(lams, dtype=float))
    if grid.size < 2:
        raise ValueError("lams needs at least two values")
    _validate(x, y, offset, penalized, float(grid[0]))
    if groups.shape != (x.shape[0],):
        raise ValueError("groups must have one entry per row")
    fold_dev = np.full((n_splits, grid.size), np.nan)
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(x, y, groups)):
        start: FloatArray | None = None
        for i, lam in enumerate(grid):  # ascending lam, warm-started from the previous fit
            fit = fit_poisson(x[tr], y[tr], offset[tr], penalized, float(lam), x0=start)
            start = fit.coef
            mu = _mu(fit.coef, x[te], offset[te])
            fold_dev[k, i] = float(np.mean(poisson_deviance(y[te], mu)))
    mean_dev = fold_dev.mean(axis=0)
    se_dev = fold_dev.std(axis=0, ddof=1) / np.sqrt(n_splits)
    best = int(np.argmin(mean_dev))
    at_edge = np.zeros(grid.size, dtype=bool)
    at_edge[best] = best in (0, grid.size - 1)
    table = pd.DataFrame({"lam": grid, "mean_dev": mean_dev, "se_dev": se_dev, "at_edge": at_edge})
    table.attrs["seed"] = seed
    return float(grid[best]), table


def cluster_bootstrap(
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    groups: npt.NDArray[np.generic],
    lam: float,
    B: int = 200,
    seed: int = 42,
    cols: Sequence[int] | None = None,
) -> FloatArray:
    """Resample groups with replacement, refit at `lam`, return a B x len(cols) coefficient array.

    `cols` defaults to all penalized columns. Each replicate is warm-started from the full-data
    fit. A replicate that fails to converge is returned as a row of NaN (never silently kept or
    dropped) and a RuntimeWarning reports how many; callers can mask with np.isnan.
    """
    x = sparse.csr_matrix(x)
    _validate(x, y, offset, penalized, lam)
    if B < 1:
        raise ValueError("B must be >= 1")
    if groups.shape != (x.shape[0],):
        raise ValueError("groups must have one entry per row")
    use = np.flatnonzero(penalized) if cols is None else np.asarray(cols, dtype=int)
    full = fit_poisson(x, y, offset, penalized, lam)
    uniq, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(uniq.size + 1))
    rng = np.random.default_rng(seed)
    out = np.full((B, use.size), np.nan)
    failed = 0
    for b in range(B):
        drawn = rng.integers(0, uniq.size, size=uniq.size)
        rows = np.concatenate([order[bounds[g] : bounds[g + 1]] for g in drawn])
        fit = fit_poisson(x[rows], y[rows], offset[rows], penalized, lam, x0=full.coef)
        if fit.converged:
            out[b] = fit.coef[use]
        else:
            failed += 1
    if failed:
        warnings.warn(
            f"{failed}/{B} bootstrap replicates did not converge (returned as NaN rows)",
            RuntimeWarning,
            stacklevel=2,
        )
    return out
