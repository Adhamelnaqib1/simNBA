"""Tests for the penalized Poisson GLM solver (glm.py)."""

from __future__ import annotations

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
