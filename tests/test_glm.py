"""Tests for the penalized Poisson GLM solver (glm.py)."""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse
from scipy.optimize import check_grad
from sklearn.linear_model import PoissonRegressor
from sklearn.model_selection import GroupKFold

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


def test_rank_deficient_unpenalized_block_converges() -> None:
    # Player FE plus a column for *every* season is collinear (both sum to the intercept space).
    rng = np.random.default_rng(5)
    n, n_players, n_seasons = 6_000, 200, 20
    player = rng.integers(0, n_players, n)
    season = rng.integers(0, n_seasons, n)
    rows = np.arange(n)
    fe = sparse.csr_matrix((np.ones(n), (rows, player)), shape=(n, n_players))
    seas = sparse.csr_matrix((np.ones(n), (rows, season)), shape=(n, n_seasons))
    pen = sparse.csr_matrix(rng.normal(size=(n, 3)))
    offset = np.log(np.exp(rng.uniform(np.log(50), np.log(6000), n)) / 100)  # >100x exposure
    beta_pen = np.array([0.2, -0.15, 0.0])
    eta = offset + np.log(10) + 0.02 * season + pen @ beta_pen
    y = rng.poisson(np.exp(eta)).astype(float)
    lam = 3.0
    full = sparse.hstack([fe, seas, pen]).tocsr()
    mask = np.r_[np.zeros(n_players + n_seasons, dtype=bool), np.ones(3, dtype=bool)]
    fit = glm.fit_poisson(full, y, offset, mask, lam)
    assert fit.converged
    reduced = sparse.hstack([fe, seas[:, 1:], pen]).tocsr()
    rmask = np.r_[np.zeros(n_players + n_seasons - 1, dtype=bool), np.ones(3, dtype=bool)]
    ref = glm.fit_poisson(reduced, y, offset, rmask, lam)
    assert ref.converged
    np.testing.assert_allclose(fit.coef[mask], ref.coef[rmask], atol=1e-6)


def test_cv_drop_unseen_ignores_penalized_and_stored_zero_columns() -> None:
    rng = np.random.default_rng(13)
    n = 600
    groups = np.repeat(np.arange(60), 10)
    in0 = groups == 0
    # col 1 (penalized) is nonzero only in group 0: an empty penalized column predicts its prior
    # value 0, so it must not cause exclusions.
    x_pen = sparse.csr_matrix(np.column_stack([np.ones(n), in0.astype(float), rng.normal(size=n)]))
    y = rng.poisson(np.exp(0.2 + 0.3 * x_pen[:, 2].toarray().ravel())).astype(float)
    off = np.zeros(n)
    _, tab = glm.cv_lambda(x_pen, y, off, np.array([False, True, True]), groups, [1.0, 10.0])
    assert (tab["n_excluded_unseen"] == 0).all()
    # col 1 (unpenalized) is nonzero only in group 0 but carries explicit stored zeros elsewhere;
    # those stored zeros must not make the column look seen.
    r = np.r_[np.flatnonzero(in0), np.flatnonzero(groups == 5)]
    v = np.r_[np.ones(10), np.zeros(10)]
    other = np.setdiff1d(np.arange(n), r)
    rr = np.r_[np.arange(n), r, other]
    cc = np.r_[np.zeros(n, dtype=int), np.ones(r.size, dtype=int), np.full(other.size, 2)]
    vv = np.r_[np.ones(n), v, rng.normal(size=other.size)]
    x_zero = sparse.csr_matrix((vv, (rr, cc)), shape=(n, 3))
    assert x_zero.nnz > (x_zero.data != 0).sum()
    _, tab2 = glm.cv_lambda(x_zero, y, off, np.array([False, False, True]), groups, [1.0, 10.0])
    assert tab2["n_excluded_unseen"].iloc[0] == 10


def test_bootstrap_rejects_full_fit_with_different_lambda() -> None:
    x, y, offset, groups = _problem(300, np.array([0.1, 0.3, -0.2]))
    mask = _mask(3)
    full = glm.fit_poisson(x, y, offset, mask, 1.0)
    with pytest.raises(ValueError, match="lam"):
        glm.cluster_bootstrap(x, y, offset, mask, groups, 2.0, B=2, full_fit=full)


# ------------------------------------------------------------------ cv_lambda start vector


def test_cv_lambda_x0_none_equals_zero_start() -> None:
    x, y, off, groups = _problem(300, np.array([0.2, 0.3, -0.4, 0.1]))
    lams = [1.0, 10.0, 100.0]
    best_a, tab_a = glm.cv_lambda(x, y, off, _mask(4), groups, lams)
    best_b, tab_b = glm.cv_lambda(x, y, off, _mask(4), groups, lams, x0=None)
    best_c, tab_c = glm.cv_lambda(x, y, off, _mask(4), groups, lams, x0=np.zeros(4))
    assert best_a == best_b == best_c
    pd.testing.assert_frame_equal(tab_a, tab_b)
    pd.testing.assert_frame_equal(tab_a, tab_c)


def test_cv_lambda_x0_starts_first_lambda_of_every_fold_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y, off, groups = _problem(300, np.array([0.2, 0.3, -0.4, 0.1]))
    start = np.array([0.5, -0.5, 0.25, 0.0])
    real = glm.fit_poisson
    calls: list[tuple[float, np.ndarray | None, np.ndarray]] = []

    def spy(*args: Any, **kwargs: Any) -> glm.PoissonFit:
        fit = real(*args, **kwargs)
        calls.append((float(args[4]), kwargs.get("x0"), fit.coef))
        return fit

    monkeypatch.setattr(glm, "fit_poisson", spy)
    glm.cv_lambda(x, y, off, _mask(4), groups, [1.0, 10.0, 100.0], n_splits=5, x0=start)
    assert len(calls) == 15
    for fold in range(5):
        first, second, third = calls[3 * fold : 3 * fold + 3]
        np.testing.assert_array_equal(first[1], start)
        np.testing.assert_array_equal(second[1], first[2])  # later lambdas warm-start as before
        np.testing.assert_array_equal(third[1], second[2])


def test_cv_lambda_rejects_x0_of_wrong_length() -> None:
    x, y, off, groups = _problem(100, np.array([0.2, 0.3, -0.4, 0.1]))
    with pytest.raises(ValueError, match="x0"):
        glm.cv_lambda(x, y, off, _mask(4), groups, [1.0, 10.0], x0=np.zeros(3))


def _fold_zero_problem() -> tuple[
    sparse.csr_matrix, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """Intercept, one unpenalized 'player' column P, two penalized features.

    P has rows in groups 0..9; only group 0 has y > 0 (y = 6 per row). In the fold that holds
    group 0 out, P is present in training with y = 0 in every row: its alpha runs to -infinity.
    """
    rng = np.random.default_rng(23)
    n_groups, per = 60, 10
    n = n_groups * per
    groups = np.repeat(np.arange(n_groups), per)
    player = (groups < 10).astype(float)
    feats = rng.normal(size=(n, 2))
    x = sparse.csr_matrix(np.column_stack([np.ones(n), player, feats]))
    y = rng.poisson(np.exp(0.5 + 0.3 * feats[:, 0] - 0.2 * feats[:, 1])).astype(float)
    y[player > 0] = 0.0
    y[groups == 0] = 6.0
    penalized = np.array([False, False, True, True])
    start = np.array([np.log(y.mean()), 0.0, 0.0, 0.0])
    return x, y, np.zeros(n), penalized, groups, start


def test_cv_fold_zero_players_are_excluded_and_the_curve_ignores_path_length() -> None:
    x, y, off, mask, groups, start = _fold_zero_problem()
    lams = np.array([0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0])
    _, tab = glm.cv_lambda(x, y, off, mask, groups, lams, n_splits=5, x0=start)
    # Reference: independent per-lambda fits from the same start, on the same fold rows with
    # the fold-zero player's rows removed from training and from the held-out deviance.
    ref = np.zeros((5, lams.size))
    excluded: list[int] = []
    for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(x, y, groups)):
        col = x[:, 1].toarray().ravel()
        zero = col[tr].max() > 0 and y[tr][col[tr] > 0].sum() == 0
        tr_k = tr[col[tr] == 0] if zero else tr
        te_k = te[col[te] == 0] if zero else te
        excluded.append(int(te.size - te_k.size))
        for i, lam in enumerate(lams):
            fit = glm.fit_poisson(x[tr_k], y[tr_k], off[tr_k], mask, float(lam), x0=start)
            assert fit.converged
            mu = np.exp(off[te_k] + x[te_k] @ fit.coef)
            ref[k, i] = float(np.mean(glm.poisson_deviance(y[te_k], mu)))
    np.testing.assert_allclose(tab["mean_dev"].to_numpy(), ref.mean(axis=0), rtol=1e-5)
    assert sum(excluded) > 0  # the planted player really is a fold-zero player in some fold
    assert tab.attrs["n_excluded_zero_by_fold"] == excluded
    assert (tab["n_excluded_zero"] == sum(excluded)).all()
    assert (tab["n_excluded_unseen"] == 0).all()
    assert (tab["n_nonconverged"] == 0).all()


def test_cv_fold_zero_off_keeps_every_row_and_reports_no_exclusions() -> None:
    x, y, off, mask, groups, start = _fold_zero_problem()
    _, tab = glm.cv_lambda(
        x, y, off, mask, groups, [1.0, 10.0], n_splits=5, drop_unseen=False, x0=start
    )
    assert (tab["n_excluded_zero"] == 0).all()
    assert tab.attrs["n_excluded_zero_by_fold"] == [0] * 5


def test_cv_fold_zero_ignores_penalized_and_negative_columns() -> None:
    x, y, off, mask, groups, start = _fold_zero_problem()
    # The same column, penalized: an empty penalized effect predicts its prior 0, no exclusion.
    _, pen = glm.cv_lambda(
        x, y, off, np.array([False, True, True, True]), groups, [1.0, 10.0], x0=start
    )
    assert (pen["n_excluded_zero"] == 0).all()
    # A column with a negative entry is not a nonnegative indicator, so it is not fold-zero.
    neg = x.toarray()
    neg[10:100, 1] = -1.0  # P's y = 0 rows (groups 1..9)
    _, tab = glm.cv_lambda(sparse.csr_matrix(neg), y, off, mask, groups, [1.0, 10.0], x0=start)
    assert (tab["n_excluded_zero"] == 0).all()


def test_cv_fold_zero_raises_when_a_fold_has_no_rows_left() -> None:
    # Every row carries the unpenalized column and y is 0 everywhere: nothing is left to fit.
    n = 100
    groups = np.repeat(np.arange(20), 5)
    x = sparse.csr_matrix(np.column_stack([np.ones(n), np.arange(n) % 3 - 1.0]))
    with pytest.raises(ValueError, match="no training rows"):
        glm.cv_lambda(x, np.zeros(n), np.zeros(n), np.array([False, True]), groups, [1.0, 2.0])


# ------------------------------------------------------------------ paired CV columns


def test_paired_vs_best_on_a_hand_built_fold_table() -> None:
    # 4 folds x 3 lambdas; column 1 has the lowest mean (3.0). Differences from it, by fold:
    # col 0: [1, 2, 0, 3] -> mean 1.5, sd sqrt(5/3); col 2: [0, 1, 1, 2] -> mean 1.0, sd sqrt(2/3).
    fold_dev = np.array(
        [
            [5.0, 4.0, 4.0],
            [2.0, 0.0, 1.0],
            [3.0, 3.0, 4.0],
            [8.0, 5.0, 7.0],
        ]
    )
    diff, se = glm._paired_vs_best(fold_dev, 1)
    np.testing.assert_allclose(diff, [1.5, 0.0, 1.0])
    np.testing.assert_allclose(
        se, [np.sqrt(5.0 / 3.0) / 2.0, 0.0, np.sqrt(2.0 / 3.0) / 2.0], rtol=1e-12
    )


def test_cv_table_has_paired_columns_that_are_zero_at_the_best_row() -> None:
    x, y, offset, groups = _problem(600, np.array([0.1, 0.3, -0.2]))
    best, tab = glm.cv_lambda(x, y, offset, _mask(3), groups, [0.1, 1.0, 10.0, 100.0])
    row = tab[tab["lam"] == best].iloc[0]
    assert row["diff_vs_best"] == 0.0 and row["se_diff_vs_best"] == 0.0
    # the mean of paired differences is the difference of means, and the best has the lowest mean
    np.testing.assert_allclose(
        tab["diff_vs_best"], tab["mean_dev"] - tab["mean_dev"].min(), atol=1e-12
    )
    assert (tab["diff_vs_best"] >= 0).all() and (tab["se_diff_vs_best"] >= 0).all()
    assert {"lam", "mean_dev", "se_dev", "at_edge", "n_nonconverged"} <= set(tab.columns)


def test_cv_fold_fit_receives_exactly_the_kept_training_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, y, off, mask, groups, start = _fold_zero_problem()
    seen: list[tuple[int, float]] = []
    real = glm.fit_poisson

    def spy(xx: sparse.csr_matrix, yy: np.ndarray, *args: Any, **kwargs: Any) -> glm.PoissonFit:
        seen.append((xx.shape[0], float(xx[:, 1].sum())))  # rows, mass of the fold-zero column
        return real(xx, yy, *args, **kwargs)

    monkeypatch.setattr(glm, "fit_poisson", spy)
    glm.cv_lambda(x, y, off, mask, groups, [1.0, 10.0], n_splits=5, x0=start)
    col = x[:, 1].toarray().ravel()
    expected: list[tuple[int, float]] = []
    for tr, _ in GroupKFold(n_splits=5).split(x, y, groups):
        zero = col[tr].max() > 0 and y[tr][col[tr] > 0].sum() == 0
        kept = tr[col[tr] == 0] if zero else tr
        expected += [(kept.size, float(col[kept].sum()))] * 2  # two lambdas per fold
    assert seen == expected
    assert any(m == 0.0 for _, m in seen)  # at least one fold really dropped the player
