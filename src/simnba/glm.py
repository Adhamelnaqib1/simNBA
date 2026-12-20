"""Penalized Poisson GLM (log link, offset) with grouped CV and a cluster bootstrap.

Model: y_u ~ Poisson(mu_u), log mu = offset + X beta. Minimised objective (Poisson
pseudo-likelihood, constants in y dropped):

    sum_u (mu_u - y_u * eta_u) + lam * sum_{j penalized} beta_j**2,   eta = offset + X beta.

Unpenalized columns (fixed effects, age terms, intercept) stay free. Pseudo-likelihood gives
consistent means under overdispersion; phi = Pearson chi2 / (n - p) is reported alongside.

lambda multiplies the *summed* negative log-likelihood, so it is a fixed prior precision on beta
that carries over unchanged between CV folds of different sizes, the full fit and bootstrap
samples. Callers must not rescale it by n.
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
from scipy.sparse.linalg import LinearOperator, minres
from sklearn.model_selection import GroupKFold

FloatArray = npt.NDArray[np.float64]
BoolArray = npt.NDArray[np.bool_]

# Numerical guard only, not a model parameter: exp(100) ~ 2.7e43, so mu and its sums over any
# realistic n stay far below the float64 overflow at exp(709). Line searches can probe wild eta.
# Above it exp is continued linearly (value and slope continuous), so the objective and its
# analytic gradient stay consistent instead of going flat.
ETA_MAX = 100.0

# Scale-free convergence tolerance on the Jacobi-scaled gradient max_j |g_j * s_j|, i.e. roughly
# a Newton step in standard-error units. A numerical tolerance, not a model parameter.
_SCALED_GRAD_TOL = 1e-6

# Floor for mu in deviance and Pearson terms: exp(eta) underflows to 0 below eta ~ -745.
_MU_FLOOR = float(np.finfo(float).tiny)


@dataclass(frozen=True)
class PoissonFit:
    """Result of one penalized Poisson fit. `converged` must be checked by the caller.

    `n_iter` counts L-BFGS iterations plus Newton polish steps.
    """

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


def _mu_and_slope(eta: FloatArray) -> tuple[FloatArray, FloatArray]:
    """mu(eta) = exp(eta) up to ETA_MAX, linear continuation above it, and dmu/deta."""
    over = eta > ETA_MAX
    base = np.exp(np.minimum(eta, ETA_MAX))
    mu = np.where(over, base * (1.0 + eta - ETA_MAX), base)
    return np.asarray(mu, dtype=float), np.asarray(base, dtype=float)


def _mu(beta: FloatArray, x: sparse.csr_matrix, offset: FloatArray) -> FloatArray:
    return _mu_and_slope(offset + x @ beta)[0]


def objective_and_grad(
    beta: FloatArray,
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    lam: float,
) -> tuple[float, FloatArray]:
    """Penalized Poisson objective and its analytic gradient X'(mu'(eta) - y) + 2*lam*mask*beta."""
    eta = offset + x @ beta
    mu, slope = _mu_and_slope(eta)
    pen_beta = np.where(penalized, beta, 0.0)
    value = float(np.sum(mu - y * eta) + lam * np.dot(pen_beta, pen_beta))
    grad = np.asarray(x.T @ (slope - y)) + 2.0 * lam * pen_beta
    return value, grad


def poisson_deviance(y: FloatArray, mu: FloatArray) -> FloatArray:
    """Per-unit Poisson deviance 2*[y*log(y/mu) - (y - mu)], with y*log(y/mu) = 0 at y = 0."""
    mu = np.maximum(mu, _MU_FLOOR)  # underflowed mu would give inf deviance / division by zero
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return np.asarray(2.0 * (term - (y - mu)), dtype=float)


def _jacobi_scale(
    x: sparse.csr_matrix, y: FloatArray, offset: FloatArray, penalized: BoolArray, lam: float
) -> FloatArray:
    """s_j = 1/sqrt(sum_u x_uj^2 mu0_u + 2*lam*mask_j), mu0 from the offset-only fit.

    This is the inverse root of the Hessian diagonal at the null model. Columns with different
    exposure or magnitude then have comparable curvature, which L-BFGS needs to converge.
    Empty columns get s_j = 1.
    """
    total_exposure = float(np.sum(np.exp(offset)))
    shift = np.log(y.sum() / total_exposure) if y.sum() > 0 else 0.0
    mu0 = np.exp(offset + shift)
    diag = np.asarray(x.multiply(x).T @ mu0).ravel() + 2.0 * lam * penalized
    return np.asarray(1.0 / np.sqrt(np.where(diag > 0, diag, 1.0)), dtype=float)


# Newton polish steps after L-BFGS. A numerical safeguard, not a model parameter: with large
# summed counts the objective's float64 resolution (~1e-16 * |f|) exceeds the decrease a
# 1e-6 scaled gradient implies, so f-based line searches stall short of the gradient tolerance.
_POLISH_STEPS = 8


def _newton_polish(
    gamma: FloatArray,
    scale: FloatArray,
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    lam: float,
) -> tuple[FloatArray, int]:
    """Full Newton steps (MINRES on the scaled Hessian), accepted only while the fit improves.

    MINRES, unlike CG, handles the singular symmetric system that a rank-deficient unpenalized
    block (e.g. player effects plus a column for every season) produces.
    """
    p = gamma.size
    steps = 0
    for _ in range(_POLISH_STEPS):
        beta = gamma * scale
        f_old, grad = objective_and_grad(beta, x, y, offset, penalized, lam)
        g = grad * scale
        if np.max(np.abs(g), initial=0.0) < _SCALED_GRAD_TOL:
            break
        _, w = _mu_and_slope(offset + x @ beta)
        pen2 = 2.0 * lam * penalized * scale**2

        def hess_vec(v: FloatArray, w: FloatArray = w, pen2: FloatArray = pen2) -> FloatArray:
            return np.asarray(scale * (x.T @ (w * (x @ (scale * v)))) + pen2 * v)

        delta, _ = minres(LinearOperator((p, p), matvec=hess_vec), g, rtol=1e-12, maxiter=1000)
        trial = gamma - delta
        f_new, g_new = objective_and_grad(trial * scale, x, y, offset, penalized, lam)
        # Numerical guard: refuse a step that raises f beyond float rounding (1e-12 relative).
        if f_new > f_old + 1e-12 * abs(f_old) or np.max(np.abs(g_new * scale)) >= np.max(np.abs(g)):
            break
        gamma = trial
        steps += 1
    return gamma, steps


def fit_poisson(
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    lam: float,
    *,
    x0: FloatArray | None = None,
    maxiter: int = 5000,
) -> PoissonFit:
    """Fit the penalized Poisson GLM with Jacobi-preconditioned L-BFGS-B.

    The optimiser works on gamma = beta / s (same optimum, better conditioned) and the result is
    mapped back. `converged` means the scaled gradient max_j |g_j * s_j| is below 1e-6, a
    scale-free criterion (roughly a Newton step in SE units); it does not depend on the
    optimiser's own status message. A few Newton polish steps finish the solve (see
    _POLISH_STEPS) unless `maxiter` was hit. `x0` warm-starts in beta units. Callers must check
    `converged`; a non-converged fit is never accepted silently.
    """
    x = sparse.csr_matrix(x)
    _validate(x, y, offset, penalized, lam)
    n, p = x.shape
    scale = _jacobi_scale(x, y, offset, penalized, lam)

    def scaled(gamma: FloatArray) -> tuple[float, FloatArray]:
        value, grad = objective_and_grad(gamma * scale, x, y, offset, penalized, lam)
        return value, grad * scale

    start = np.zeros(p) if x0 is None else np.asarray(x0, dtype=float) / scale
    res = minimize(
        scaled,
        start,
        jac=True,
        method="L-BFGS-B",
        options={
            "maxiter": maxiter,
            "maxfun": 4 * maxiter,
            "ftol": 1e-15,
            "gtol": _SCALED_GRAD_TOL,
        },
    )
    gamma = np.asarray(res.x, dtype=float)
    polish_steps = 0
    if res.nit < maxiter:  # an iteration-capped fit must stay visibly non-converged
        gamma, polish_steps = _newton_polish(gamma, scale, x, y, offset, penalized, lam)
    coef = gamma * scale
    converged = bool(np.max(np.abs(scaled(gamma)[1]), initial=0.0) < _SCALED_GRAD_TOL)
    mu = np.maximum(_mu(coef, x, offset), _MU_FLOOR)
    dev = float(np.sum(poisson_deviance(y, mu)))
    phi = float(np.sum((y - mu) ** 2 / mu) / (n - p)) if n > p else float("nan")
    return PoissonFit(coef, converged, int(res.nit) + polish_steps, dev, phi, float(lam))


def _rows_with_nonzero(x: sparse.csr_matrix, cols: npt.NDArray[np.intp]) -> BoolArray:
    """Rows of `x` with a nonzero entry in any of `cols` (stored zeros do not count)."""
    sub = x[:, cols].copy()
    sub.eliminate_zeros()
    return np.asarray(sub.getnnz(axis=1) > 0, dtype=bool)


def _fold_zero_columns(
    x_tr: sparse.csr_matrix, y_tr: FloatArray, penalized: BoolArray
) -> npt.NDArray[np.intp]:
    """Unpenalized columns present in training, all entries >= 0, with y = 0 on every such row.

    The MLE of such an effect (a player who never recorded the stat in training) is -infinity,
    so any finite fit only reflects how far the optimiser has run.
    """
    pruned = x_tr.copy()
    pruned.eliminate_zeros()
    present = pruned.getnnz(axis=0) > 0
    nonneg = np.asarray(x_tr.min(axis=0).toarray()).ravel() >= 0
    y_on = np.asarray(pruned.T @ y_tr).ravel()  # entries >= 0, so 0 iff y = 0 where present
    return np.flatnonzero(present & nonneg & (y_on == 0) & ~penalized)


def _paired_vs_best(fold_dev: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Mean and SE (SD, ddof=1, / sqrt(n_folds)) over folds of deviance minus the best column's.

    The best column is the argmin of the fold-mean deviance. Fold composition dominates the
    unpaired SE; differencing within a fold removes it.
    """
    best = int(np.argmin(fold_dev.mean(axis=0)))
    paired = fold_dev - fold_dev[:, [best]]
    return paired.mean(axis=0), paired.std(axis=0, ddof=1) / np.sqrt(fold_dev.shape[0])


def cv_lambda(
    x: sparse.csr_matrix,
    y: FloatArray,
    offset: FloatArray,
    penalized: BoolArray,
    groups: npt.NDArray[np.generic],
    lams: Sequence[float] | FloatArray,
    n_splits: int = 5,
    seed: int = 42,
    drop_unseen: bool = True,
    *,
    x0: FloatArray | None = None,
) -> tuple[float, pd.DataFrame]:
    """Choose lambda by GroupKFold CV on mean held-out Poisson deviance per unit.

    Pass the grouping that matches the prediction task (e.g. player-team-season units).
    GroupKFold is deterministic (no shuffle), so `seed` only labels the run; it is stored in
    `table.attrs["seed"]`. With `drop_unseen`, held-out rows with a nonzero entry in any column
    that is all zero in the training rows (an effect the fold never saw, e.g. a player) are
    excluded from the held-out deviance. Also with `drop_unseen`, a fold-zero column (unpenalized,
    all entries >= 0, present in the training rows, y = 0 on every such row, e.g. a player who
    never recorded the stat in training) has MLE -infinity, so its fit would only measure how far
    the path has run. Its training rows are dropped from that fold's fit (exact: y = 0 and
    mu -> 0 there) and its held-out rows are excluded from the held-out deviance. Returns
    (best_lam, table) with columns lam, mean_dev, se_dev (SD across folds of each fold's
    deviance: dominated by fold composition), diff_vs_best (mean over folds of the fold's deviance
    at lam minus the same fold's deviance at the best lam), se_diff_vs_best (SD of those paired
    differences, ddof=1, / sqrt(n_splits); the right SE for comparing lambdas; both are 0 at the
    best row), at_edge, n_nonconverged (fits that did
    not converge, summed over folds, with a RuntimeWarning), n_excluded_unseen (summed over
    folds; per fold in `table.attrs["n_excluded_unseen_by_fold"]`) and n_excluded_zero (held-out
    rows excluded for a fold-zero column and not already counted as unseen; per fold in
    `table.attrs["n_excluded_zero_by_fold"]`). A fold left with no training or no held-out rows
    raises ValueError. `at_edge` is True on the best row when it is the smallest or largest grid
    value, meaning the grid did not bracket the optimum.

    `x0` (beta units) starts the first lambda of every fold; later lambdas are warm-started from
    the previous fit. Callers with large, low-exposure units should pass a per-unit rate start:
    from zero, L-BFGS can stop (relative-f rule) with such units far from their optimum.
    `None` starts from zero.
    """
    x = sparse.csr_matrix(x)
    if x0 is not None and np.shape(x0) != (x.shape[1],):
        raise ValueError(f"x0 must have length {x.shape[1]}, got shape {np.shape(x0)}")
    grid = np.sort(np.asarray(lams, dtype=float))
    if grid.size < 2:
        raise ValueError("lams needs at least two values")
    _validate(x, y, offset, penalized, float(grid[0]))
    if groups.shape != (x.shape[0],):
        raise ValueError("groups must have one entry per row")
    fold_dev = np.full((n_splits, grid.size), np.nan)
    nonconverged = np.zeros(grid.size, dtype=int)
    excluded_by_fold: list[int] = []
    excluded_zero_by_fold: list[int] = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=n_splits).split(x, y, groups)):
        x_tr, y_tr, off_tr = x[tr], y[tr], offset[tr]
        x_te = x[te]
        keep = np.ones(te.size, dtype=bool)
        keep_zero = np.ones(te.size, dtype=bool)
        if drop_unseen:
            zero = _fold_zero_columns(x_tr, y_tr, penalized)
            if zero.size:
                # y = 0 on all of these rows and their mu -> 0, so they add nothing to the
                # likelihood or to the gradient of any other parameter: drop them exactly.
                in_zero = _rows_with_nonzero(x_tr, zero)
                x_tr, y_tr, off_tr = x_tr[~in_zero], y_tr[~in_zero], off_tr[~in_zero]
                if y_tr.size == 0:
                    raise ValueError(f"fold {k}: no training rows left after fold-zero drops")
                keep_zero = ~_rows_with_nonzero(x_te, zero)
            # Only unpenalized columns matter: an empty penalized column predicts its prior 0.
            # Stored zeros must not count as data, so test a pruned copy. Fold-zero columns are
            # empty after the drop but are handled above, not as unseen.
            pruned = x_tr.copy()
            pruned.eliminate_zeros()
            empty = (pruned.getnnz(axis=0) == 0) & ~penalized
            empty[zero] = False
            unseen = np.flatnonzero(empty)
            if unseen.size:
                keep = ~_rows_with_nonzero(x_te, unseen)
        excluded_by_fold.append(int((~keep).sum()))
        excluded_zero_by_fold.append(int((keep & ~keep_zero).sum()))
        keep &= keep_zero
        if not keep.any():
            raise ValueError(f"fold {k}: no held-out rows left after unseen/fold-zero exclusions")
        x_te, y_te, off_te = x_te[keep], y[te][keep], offset[te][keep]
        start = x0
        for i, lam in enumerate(grid):  # ascending lam, warm-started from the previous fit
            fit = fit_poisson(x_tr, y_tr, off_tr, penalized, float(lam), x0=start)
            start = fit.coef
            nonconverged[i] += 0 if fit.converged else 1
            fold_dev[k, i] = float(np.mean(poisson_deviance(y_te, _mu(fit.coef, x_te, off_te))))
    if nonconverged.any():
        warnings.warn(
            f"{int(nonconverged.sum())} CV fits did not converge (see n_nonconverged)",
            RuntimeWarning,
            stacklevel=2,
        )
    mean_dev = fold_dev.mean(axis=0)
    se_dev = fold_dev.std(axis=0, ddof=1) / np.sqrt(n_splits)
    best = int(np.argmin(mean_dev))
    diff_vs_best, se_diff_vs_best = _paired_vs_best(fold_dev)
    at_edge = np.zeros(grid.size, dtype=bool)
    at_edge[best] = best in (0, grid.size - 1)
    table = pd.DataFrame(
        {
            "lam": grid,
            "mean_dev": mean_dev,
            "se_dev": se_dev,
            "diff_vs_best": diff_vs_best,
            "se_diff_vs_best": se_diff_vs_best,
            "at_edge": at_edge,
            "n_nonconverged": nonconverged,
            "n_excluded_unseen": sum(excluded_by_fold),
            "n_excluded_zero": sum(excluded_zero_by_fold),
        }
    )
    table.attrs["seed"] = seed
    table.attrs["n_excluded_unseen_by_fold"] = excluded_by_fold
    table.attrs["n_excluded_zero_by_fold"] = excluded_zero_by_fold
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
    *,
    full_fit: PoissonFit | None = None,
    maxiter: int = 5000,
) -> FloatArray:
    """Resample groups with replacement, refit at `lam`, return a B x len(cols) coefficient array.

    `cols` defaults to all penalized columns. Replicates are warm-started from `full_fit` (the
    caller's full-data fit at the same `lam`; computed here if omitted). A RuntimeWarning is
    raised when the full fit did not converge. A replicate that fails to converge is returned as
    a row of NaN (never silently kept or dropped) and a RuntimeWarning reports how many; callers
    can mask with np.isnan.
    """
    x = sparse.csr_matrix(x)
    _validate(x, y, offset, penalized, lam)
    if B < 1:
        raise ValueError("B must be >= 1")
    if groups.shape != (x.shape[0],):
        raise ValueError("groups must have one entry per row")
    use = np.flatnonzero(penalized) if cols is None else np.asarray(cols, dtype=int)
    if np.any(use < 0) or np.any(use >= x.shape[1]):
        raise ValueError(f"cols must lie in [0, {x.shape[1]})")
    if full_fit is not None and full_fit.lam != lam:
        raise ValueError(f"full_fit.lam ({full_fit.lam}) != lam ({lam})")
    full = full_fit or fit_poisson(x, y, offset, penalized, lam, maxiter=maxiter)
    if not full.converged:
        warnings.warn("bootstrap full fit did not converge", RuntimeWarning, stacklevel=2)
    uniq, inverse = np.unique(groups, return_inverse=True)
    order = np.argsort(inverse, kind="stable")
    bounds = np.searchsorted(inverse[order], np.arange(uniq.size + 1))
    rng = np.random.default_rng(seed)
    out = np.full((B, use.size), np.nan)
    failed = 0
    for b in range(B):
        drawn = rng.integers(0, uniq.size, size=uniq.size)
        rows = np.concatenate([order[bounds[g] : bounds[g + 1]] for g in drawn])
        fit = fit_poisson(
            x[rows], y[rows], offset[rows], penalized, lam, x0=full.coef, maxiter=maxiter
        )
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
