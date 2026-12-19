"""Tests for the penalized Poisson GLM solver (glm.py)."""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np
import pytest
from scipy import sparse
from scipy.optimize import check_grad
from sklearn.linear_model import PoissonRegressor

from simnba import glm


def _problem(
    n: int, beta: np.ndarray, seed: int = 42, with_offset: bool = True
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Dense-ish Gaussian design; column 0 is an intercept. Returns X, y, offset, groups."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, len(beta)))
    x[:, 0] = 1.0
    offset = rng.normal(0.0, 0.5, size=n) if with_offset else np.zeros(n)
    y = rng.poisson(np.exp(offset + x @ beta)).astype(float)
    groups = rng.integers(0, max(n // 10, 2), size=n)
    return sparse.csr_matrix(x), y, offset, groups


def _mask(p: int, free: int = 1) -> np.ndarray:
    m = np.ones(p, dtype=bool)
    m[:free] = False
    return m


def test_unpenalized_matches_sklearn() -> None:
    beta = np.array([0.2, 0.3, -0.4, 0.1])
    x, y, offset, _ = _problem(400, beta)
    fit = glm.fit_poisson(x, y, offset, np.zeros(4, dtype=bool), lam=0.0)
    assert fit.converged
    # sklearn has no offset. Poisson with offset log(e) equals a Poisson fit of the rate y/e
    # with sample weights e, since both have score sum_i e_i*(y_i/e_i - exp(xb))*x_i.
    e = np.exp(offset)
    ref = PoissonRegressor(alpha=0, fit_intercept=False, tol=1e-12, max_iter=1000)
    ref.fit(x.toarray(), y / e, sample_weight=e)
    np.testing.assert_allclose(fit.coef, ref.coef_, atol=1e-5)


def test_recovers_planted_coefficients() -> None:
    beta = np.array([0.1, 0.25, -0.3, 0.15, -0.1])
    x, y, offset, _ = _problem(20_000, beta)
    fit = glm.fit_poisson(x, y, offset, _mask(5), lam=0.0)
    assert fit.converged
    assert np.all(np.abs(fit.coef - beta) < 0.03)
    assert fit.pearson_phi == pytest.approx(1.0, abs=0.1)  # data are truly Poisson
    assert fit.deviance > 0


def test_shrinkage_monotone_to_zero() -> None:
    beta = np.array([0.1, 0.4, -0.3])
    x, y, offset, _ = _problem(2_000, beta)
    mask = _mask(3)
    lams = [0.0, 1.0, 10.0, 100.0, 1e3, 1e5, 1e8]
    mags = [np.abs(glm.fit_poisson(x, y, offset, mask, lam).coef[1]) for lam in lams]
    assert all(b <= a + 1e-12 for a, b in zip(mags, mags[1:], strict=False))
    assert mags[-1] < 1e-4
    assert mags[0] > 0.3
    # unpenalized intercept stays free even under extreme shrinkage
    assert abs(glm.fit_poisson(x, y, offset, mask, 1e8).coef[0]) > 0.05


def test_cv_prefers_smaller_lambda_with_signal() -> None:
    rng = np.random.default_rng(7)
    n, p = 3_000, 6
    x = rng.normal(size=(n, p))
    x[:, 0] = 1.0
    groups = rng.integers(0, 300, size=n)
    off = np.zeros(n)
    beta_sig = np.array([0.0, 0.5, -0.5, 0.4, -0.4, 0.3])
    y_sig = rng.poisson(np.exp(x @ beta_sig)).astype(float)
    y_noise = rng.poisson(np.exp(np.zeros(n))).astype(float)
    xs = sparse.csr_matrix(x)
    lams = np.logspace(-1, 5, 7)
    best_sig, tab_sig = glm.cv_lambda(xs, y_sig, off, _mask(p), groups, lams)
    best_noise, tab_noise = glm.cv_lambda(xs, y_noise, off, _mask(p), groups, lams)
    assert best_sig < best_noise
    assert list(tab_sig.columns) >= ["lam", "mean_dev", "se_dev", "at_edge"]
    assert len(tab_sig) == len(lams)
    assert bool(tab_noise["at_edge"].any())  # pure noise wants the heaviest penalty
    assert not bool(tab_sig.loc[tab_sig["lam"] == best_sig, "at_edge"].iloc[0])


def test_bootstrap_deterministic_and_covers_truth() -> None:
    beta = np.array([0.1, 0.3, -0.2])
    x, y, offset, groups = _problem(3_000, beta)
    mask = _mask(3)
    a = glm.cluster_bootstrap(x, y, offset, mask, groups, lam=1.0, B=60, seed=42)
    b = glm.cluster_bootstrap(x, y, offset, mask, groups, lam=1.0, B=60, seed=42)
    c = glm.cluster_bootstrap(x, y, offset, mask, groups, lam=1.0, B=60, seed=43)
    assert a.shape == (60, 2)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.isnan(a).any()
    lo, hi = np.percentile(a, [2.5, 97.5], axis=0)
    assert np.all((lo <= beta[1:]) & (beta[1:] <= hi))
    sub = glm.cluster_bootstrap(x, y, offset, mask, groups, lam=1.0, B=5, cols=[2])
    assert sub.shape == (5, 1)


def test_gradient_matches_finite_differences() -> None:
    beta = np.array([0.1, 0.3, -0.2])
    x, y, offset, _ = _problem(200, beta)
    mask = _mask(3)
    lam = 3.0
    point = np.array([0.05, 0.2, -0.1])

    def f(b: np.ndarray) -> float:
        return glm.objective_and_grad(b, x, y, offset, mask, lam)[0]

    def g(b: np.ndarray) -> np.ndarray:
        return glm.objective_and_grad(b, x, y, offset, mask, lam)[1]

    err = check_grad(f, g, point)
    assert err / np.linalg.norm(g(point)) < 1e-4


def test_validation_errors() -> None:
    x, y, offset, groups = _problem(50, np.array([0.1, 0.2]))
    mask = _mask(2)
    with pytest.raises(ValueError, match="non-negative"):
        glm.fit_poisson(x, -y - 1, offset, mask, 1.0)
    with pytest.raises(ValueError, match="offset"):
        glm.fit_poisson(x, y, np.full(50, np.nan), mask, 1.0)
    with pytest.raises(ValueError, match="shape"):
        glm.fit_poisson(x, y[:-1], offset, mask, 1.0)
    with pytest.raises(ValueError, match="penalized"):
        glm.fit_poisson(x, y, offset, np.ones(3, dtype=bool), 1.0)
    with pytest.raises(ValueError, match="penalized"):
        glm.fit_poisson(x, y, offset, np.ones(2), 1.0)
    with pytest.raises(ValueError, match="lam"):
        glm.fit_poisson(x, y, offset, mask, -1.0)
    with pytest.raises(ValueError, match="groups"):
        glm.cv_lambda(x, y, offset, mask, groups[:-1], [1.0, 2.0])
    with pytest.raises(ValueError, match="B"):
        glm.cluster_bootstrap(x, y, offset, mask, groups, 1.0, B=0)


def _newton_reference(
    x: np.ndarray, y: np.ndarray, offset: np.ndarray, mask: np.ndarray, lam: float
) -> np.ndarray:
    """Dense damped Newton solve of the penalized Poisson objective, to ~1e-12 in the gradient."""
    p = x.shape[1]
    b = np.zeros(p)
    pen = 2.0 * lam * mask
    for _ in range(200):
        mu = np.exp(offset + x @ b)
        grad = x.T @ (mu - y) + pen * b
        if np.abs(grad).max() < 1e-10:
            break
        hess = x.T @ (x * mu[:, None]) + np.diag(pen)
        step = np.linalg.solve(hess, grad)
        t = 1.0
        f0 = np.sum(mu - y * (offset + x @ b)) + lam * np.sum(mask * b * b)
        while True:
            bn = b - t * step
            f1 = np.sum(np.exp(offset + x @ bn) - y * (offset + x @ bn)) + lam * np.sum(
                mask * bn * bn
            )
            if f1 <= f0 or t < 1e-8:
                break
            t /= 2
        b = bn
    return b


def test_badly_scaled_design_converges_to_reference() -> None:
    rng = np.random.default_rng(3)
    n, n_players = 6_000, 300
    player = rng.integers(0, n_players, n)
    fe = sparse.csr_matrix((np.ones(n), (np.arange(n), player)), shape=(n, n_players))
    dense_pen = rng.normal(size=(n, 4))
    x = sparse.hstack([fe, sparse.csr_matrix(dense_pen)]).tocsr()
    offset = np.log(np.exp(rng.uniform(np.log(5), np.log(5_000), n)) / 100)  # >100x exposure range
    beta = np.r_[rng.normal(np.log(15), 0.4, n_players), [0.1, -0.1, 0.05, 0.0]]
    y = rng.poisson(np.exp(offset + x @ beta)).astype(float)
    mask = np.zeros(n_players + 4, dtype=bool)
    mask[n_players:] = True
    lam = 6.0
    fit = glm.fit_poisson(x, y, offset, mask, lam)
    assert fit.converged
    ref = _newton_reference(x.toarray(), y, offset, mask, lam)
    np.testing.assert_allclose(fit.coef, ref, atol=1e-4)


def test_capped_iterations_report_not_converged() -> None:
    beta = np.array([0.1, 0.3, -0.2])
    x, y, offset, _ = _problem(500, beta)
    fit = glm.fit_poisson(x, y, offset, _mask(3), 1.0, maxiter=1)
    assert not fit.converged
    assert fit.n_iter <= 1


def test_bootstrap_nonconverged_returns_nan_rows_and_warns() -> None:
    beta = np.array([0.1, 0.3, -0.2])
    x, y, offset, groups = _problem(500, beta)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = glm.cluster_bootstrap(x, y, offset, _mask(3), groups, 1.0, B=3, maxiter=1)
    assert out.shape == (3, 2)
    assert np.isnan(out).all()
    texts = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    assert any("3/3 bootstrap replicates did not converge" in t for t in texts)
    assert any("full fit did not converge" in t for t in texts)


def test_bootstrap_accepts_full_fit_and_warns_if_it_did_not_converge() -> None:
    beta = np.array([0.1, 0.3, -0.2])
    x, y, offset, groups = _problem(500, beta)
    mask = _mask(3)
    full = glm.fit_poisson(x, y, offset, mask, 1.0)
    a = glm.cluster_bootstrap(x, y, offset, mask, groups, 1.0, B=4, full_fit=full)
    b = glm.cluster_bootstrap(x, y, offset, mask, groups, 1.0, B=4)
    np.testing.assert_allclose(a, b, atol=1e-6)
    bad = dataclasses.replace(full, converged=False)
    with pytest.warns(RuntimeWarning, match="full fit did not converge"):
        glm.cluster_bootstrap(x, y, offset, mask, groups, 1.0, B=2, full_fit=bad)


def test_bootstrap_cols_validated() -> None:
    x, y, offset, groups = _problem(100, np.array([0.1, 0.2, 0.3]))
    with pytest.raises(ValueError, match="cols"):
        glm.cluster_bootstrap(x, y, offset, _mask(3), groups, 1.0, B=2, cols=[3])
    with pytest.raises(ValueError, match="cols"):
        glm.cluster_bootstrap(x, y, offset, _mask(3), groups, 1.0, B=2, cols=[-1])


def test_cv_reports_nonconverged_fits(monkeypatch: pytest.MonkeyPatch) -> None:
    real = glm.fit_poisson

    def fake(*args: Any, **kwargs: Any) -> glm.PoissonFit:
        return dataclasses.replace(real(*args, **kwargs), converged=False)

    monkeypatch.setattr(glm, "fit_poisson", fake)
    x, y, offset, groups = _problem(400, np.array([0.1, 0.3, -0.2]))
    with pytest.warns(RuntimeWarning, match="did not converge"):
        _, table = glm.cv_lambda(x, y, offset, _mask(3), groups, [1.0, 10.0], n_splits=4)
    assert list(table["n_nonconverged"]) == [4, 4]


def test_cv_drop_unseen_excludes_rows_with_columns_absent_from_training() -> None:
    rng = np.random.default_rng(11)
    n = 600
    groups = np.repeat(np.arange(60), 10)
    rare = (groups == 0).astype(float)  # a "player" seen in exactly one group
    x = sparse.csr_matrix(np.column_stack([np.ones(n), rare, rng.normal(size=n)]))
    y = rng.poisson(np.exp(0.2 + 0.3 * x[:, 2].toarray().ravel())).astype(float)
    off = np.zeros(n)
    mask = np.array([False, False, True])
    _, kept = glm.cv_lambda(x, y, off, mask, groups, [1.0, 10.0], n_splits=5)
    assert kept["n_excluded_unseen"].iloc[0] == 10
    assert kept.attrs["n_excluded_unseen_by_fold"].count(10) == 1
    assert np.isfinite(kept["mean_dev"]).all()
    _, allrows = glm.cv_lambda(x, y, off, mask, groups, [1.0, 10.0], n_splits=5, drop_unseen=False)
    assert (allrows["n_excluded_unseen"] == 0).all()


def test_exp_extends_linearly_above_clip() -> None:
    # One row, one column: f(b) = mu(b) - y*b. Past the guard, mu must be linear with slope
    # exp(M), so the objective and analytic gradient agree there.
    x = sparse.csr_matrix(np.ones((1, 1)))
    y = np.array([1.0])
    off = np.zeros(1)
    mask = np.zeros(1, dtype=bool)
    hi = glm.ETA_MAX + 5.0
    f0, g0 = glm.objective_and_grad(np.array([hi]), x, y, off, mask, 0.0)
    f1, _ = glm.objective_and_grad(np.array([hi + 1.0]), x, y, off, mask, 0.0)
    slope = np.exp(glm.ETA_MAX)
    assert np.isfinite(f0)
    assert (f1 - f0) == pytest.approx(slope - 1.0, rel=1e-9)
    assert g0[0] == pytest.approx(slope - 1.0, rel=1e-12)


def test_phi_nan_when_no_residual_dof() -> None:
    x = sparse.csr_matrix(np.array([[1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]))
    fit = glm.fit_poisson(x, np.array([2.0, 3.0]), np.zeros(2), np.zeros(3, dtype=bool), 0.0)
    assert np.isnan(fit.pearson_phi)
