"""Weighted Gaussian mixtures, within-season rank-normal transform, selection and mapping.

Players are weighted by minutes instead of being cut at a minimum-minutes threshold (a hand-set
number). sklearn's GaussianMixture has no sample weights, so EM is written here; sklearn is used
only for KMeans initialisation and ``adjusted_rand_score``.
"""

from __future__ import annotations

import json
import os
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NamedTuple

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.linalg import solve_triangular
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

CovType = Literal["full", "tied", "diag"]
FloatArr = NDArray[np.float64]

_LOG_2PI = float(np.log(2.0 * np.pi))


# ------------------------------------------------------------------ rank-normal transform


@dataclass
class _ColumnTable:
    """Reference distribution of one feature in one season."""

    values: FloatArr  # sorted distinct reference values
    lower: FloatArr  # weighted ECDF just below each value
    upper: FloatArr  # weighted ECDF at each value
    n_rows: NDArray[np.int64]  # reference rows per distinct value (>1 means a tie block)
    ref_value: pd.Series  # reference value by row label
    ref_pos: pd.Series  # stored position by row label

    @property
    def mid(self) -> FloatArr:
        """Hazen mid-rank of each distinct value."""
        return 0.5 * (self.lower + self.upper)


class SeasonRankNormal:
    """Weighted rank-normal transform, fitted and applied independently per season.

    Each reference value maps to ``norm.ppf`` of its weighted ECDF position. Exact ties span a
    block (a, b) of the ECDF; instead of collapsing them to one point (which lets a mixture
    component collapse onto it, with a variance set only by ``reg_covar``) each tied row gets a
    uniform draw inside the block: the randomized probability integral transform (Dunn and Smyth,
    1996). Untied values keep the Hazen mid-rank. Draws come from generators seeded by
    ``(seed, season, feature)``, so results are deterministic. Reference rows (same index labels
    and values as in ``fit``) transform to their stored positions; other values interpolate
    linearly on the mid-ranks and clamp to the reference range, except values equal to a
    reference tie block, which draw fresh positions inside that block.
    """

    def __init__(self, seed: int = 42) -> None:
        self.seed = seed
        self._cols: list[str] = []
        self._season = "season"
        self._tables: dict[tuple[str, str], _ColumnTable] = {}

    def _rng(self, season: str, feature: str, stage: int) -> np.random.Generator:
        # crc32, not hash(): Python string hashing is salted per process. Keyed by feature name,
        # not column position, so a feature gets the same draws in every tier.
        key = [self.seed, zlib.crc32(season.encode()), zlib.crc32(feature.encode()), stage]
        return np.random.default_rng(key)

    def fit(
        self, df: pd.DataFrame, cols: Sequence[str], weight: str, season: str = "season"
    ) -> SeasonRankNormal:
        """Build the weighted empirical CDF of each column in each season (NaN rows skipped)."""
        if not df.index.is_unique:
            raise ValueError("rank-normal fit needs a unique index (it keys reference rows)")
        self._cols = list(cols)
        self._season = season
        self._tables = {}
        w_all = df[weight].to_numpy(dtype=float)
        if not np.all(np.isfinite(w_all)) or np.any(w_all <= 0):
            raise ValueError("rank-normal weights must be finite and > 0")
        for s, idx in df.groupby(season).indices.items():
            for col in self._cols:
                x = df[col].to_numpy(dtype=float)[idx]
                if np.isinf(x).any():
                    raise ValueError(f"column {col!r} contains inf in season {s!r}")
                keep = ~np.isnan(x)
                if not keep.any():
                    raise ValueError(f"no non-NaN values of {col!r} in season {s!r}")
                labels = df.index[idx][keep]
                self._tables[(str(s), col)] = self._build_table(
                    x[keep], w_all[idx][keep], labels, self._rng(str(s), col, 0)
                )
        return self

    @staticmethod
    def _build_table(
        x: FloatArr, w: FloatArr, labels: pd.Index, rng: np.random.Generator
    ) -> _ColumnTable:
        u, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
        mass = np.bincount(inverse, weights=w, minlength=len(u))
        below = np.cumsum(mass) - mass
        lower, upper = below / mass.sum(), (below + mass) / mass.sum()
        draws = _open_unit(rng.random(len(x)))
        tied = counts[inverse] > 1
        pos = np.where(
            tied,
            lower[inverse] + draws * (upper[inverse] - lower[inverse]),
            0.5 * (lower[inverse] + upper[inverse]),
        )
        return _ColumnTable(
            u,
            lower,
            upper,
            counts.astype(np.int64),
            pd.Series(x, index=labels),
            pd.Series(pos, index=labels),
        )

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with the fitted columns replaced by their normal scores."""
        seasons = df[self._season].astype(str)
        unseen = sorted(set(seasons) - {s for s, _ in self._tables})
        if unseen:
            raise ValueError(f"seasons not seen in fit: {unseen}")
        out = df.copy()
        for col in self._cols:
            pos = np.full(len(df), np.nan)
            x_all = df[col].to_numpy(dtype=float)
            for s in seasons.unique():
                mask = (seasons == s).to_numpy()
                pos[mask] = self._positions(
                    self._tables[(s, col)], x_all[mask], df.index[mask], self._rng(s, col, 1)
                )
            out[col] = norm.ppf(pos)
        return out

    @staticmethod
    def _positions(
        t: _ColumnTable, x: FloatArr, labels: pd.Index, rng: np.random.Generator
    ) -> FloatArr:
        pos = np.interp(x, t.values, t.mid)  # clamps outside the reference range; NaN stays NaN
        j = np.clip(np.searchsorted(t.values, x), 0, len(t.values) - 1)
        in_tie_block = (t.values[j] == x) & (t.n_rows[j] > 1)
        if in_tie_block.any():
            draws = _open_unit(rng.random(int(in_tie_block.sum())))
            jj = j[in_tie_block]
            pos[in_tie_block] = t.lower[jj] + draws * (t.upper[jj] - t.lower[jj])
        ref_value = t.ref_value.reindex(labels).to_numpy()
        is_reference = ref_value == x  # NaN (unmatched label or NaN value) compares False
        pos[is_reference] = t.ref_pos.reindex(labels).to_numpy()[is_reference]
        return pos


def _open_unit(u: FloatArr) -> FloatArr:
    """Keep uniform draws strictly inside (0, 1) so ``norm.ppf`` stays finite."""
    eps = np.finfo(float).eps
    return np.clip(u, eps, 1.0 - eps)


# ------------------------------------------------------------------ weighted GMM


def kish_n_eff(w: FloatArr) -> float:
    """Kish effective sample size, (sum w)^2 / sum w^2."""
    w = np.asarray(w, dtype=float)
    return float(w.sum() ** 2 / np.sum(w**2))


def _count_params(k: int, d: int, cov_type: CovType) -> int:
    if cov_type == "full":
        return (k - 1) + k * d + k * d * (d + 1) // 2
    if cov_type == "tied":
        return (k - 1) + k * d + d * (d + 1) // 2
    return (k - 1) + 2 * k * d


def _check_xw(x: FloatArr, w: FloatArr) -> tuple[FloatArr, FloatArr]:
    """Validate inputs and return X and weights normalised to mean 1."""
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    if x.ndim != 2:
        raise ValueError("X must be 2-dimensional")
    if w.shape != (x.shape[0],):
        raise ValueError("w must have one entry per row of X")
    if not np.all(np.isfinite(x)):
        raise ValueError("X must be finite")
    if not np.all(np.isfinite(w)) or np.any(w <= 0):
        raise ValueError("weights must be finite and > 0")
    return x, w / w.mean()


def _min_eff_members(cov_type: CovType, d: int) -> int:
    """Smallest effective membership a component needs to be identifiable.

    These are rank minimums, not tuned values. Every component needs enough members to estimate
    its own parameters plus at least one residual degree of freedom: full needs d + 1 (a
    non-singular d x d covariance), diag needs 2 (a variance), and tied needs 2 as well. A single
    member fixes a tied component's mean exactly, but then the component cannot be told apart
    from an outlier of another component.
    """
    return {"full": d + 1, "diag": 2, "tied": 2}[cov_type]


class _Fit(NamedTuple):
    """Result of one EM run."""

    loglik: float
    weights: FloatArr
    means: FloatArr
    covariances: FloatArr
    converged: bool
    n_iter: int
    trace: list[float]


@dataclass
class WeightedGMM:
    """Gaussian mixture fitted by weighted EM (weights scale each row's likelihood term).

    Fitted attributes (set by ``fit``): ``weights_``, ``means_``, ``covariances_``, ``loglik_``,
    ``converged_``, ``n_iter_``, ``loglik_trace_`` (per-iteration loglik of the kept start),
    ``n_failed_starts_`` (starts skipped for a singular covariance), and degeneracy diagnostics
    ``min_mass_`` (smallest N_k), ``min_eff_members_`` (smallest Kish membership of a component),
    ``min_var_ratio_`` (smallest covariance eigenvalue over ``reg_covar``) and ``degenerate_``
    (a component has fewer effective members than its covariance type can estimate).
    """

    k: int
    cov_type: CovType
    seed: int = 42
    n_init: int = 10
    max_iter: int = 500
    tol: float = 1e-6
    reg_covar: float = 1e-6
    weights_: FloatArr = field(init=False, repr=False)
    means_: FloatArr = field(init=False, repr=False)
    covariances_: FloatArr = field(init=False, repr=False)
    loglik_: float = field(init=False, repr=False, default=float("nan"))
    converged_: bool = field(init=False, repr=False, default=False)
    n_iter_: int = field(init=False, repr=False, default=0)
    loglik_trace_: list[float] = field(init=False, repr=False, default_factory=list)
    n_failed_starts_: int = field(init=False, repr=False, default=0)
    min_mass_: float = field(init=False, repr=False, default=float("nan"))
    min_eff_members_: float = field(init=False, repr=False, default=float("nan"))
    min_var_ratio_: float = field(init=False, repr=False, default=float("nan"))
    degenerate_: bool = field(init=False, repr=False, default=False)

    # ---- fitting

    def fit(self, x: FloatArr, w: FloatArr, init_means: FloatArr | None = None) -> WeightedGMM:
        """Fit by weighted EM from ``n_init`` weighted-KMeans starts; keep the best likelihood."""
        x, wt = _check_xw(x, w)
        if init_means is not None:
            starts = [self._gamma_from_means(x, np.asarray(init_means, dtype=float))]
        else:
            starts = [self._gamma_from_kmeans(x, wt, self.seed + j) for j in range(self.n_init)]
        best: _Fit | None = None
        failed = 0
        for gamma in starts:
            try:
                res = self._run_em(x, wt, gamma)
            except np.linalg.LinAlgError:
                failed += 1  # a singular start; counted, other starts may still work
                continue
            if best is None or res.loglik > best.loglik:
                best = res
        if best is None:
            raise ValueError("every initialisation produced a singular covariance")
        self.loglik_, self.weights_, self.means_, self.covariances_ = best[:4]
        self.converged_, self.n_iter_, self.loglik_trace_ = best.converged, best.n_iter, best.trace
        self.n_failed_starts_ = failed
        self._set_degeneracy_diagnostics(x, wt)
        return self

    def _set_degeneracy_diagnostics(self, x: FloatArr, wt: FloatArr) -> None:
        r = wt[:, None] * self.predict_proba(x)
        mass = r.sum(axis=0)
        eff = mass**2 / np.sum(r**2, axis=0)
        if self.cov_type == "diag":
            smallest = float(self.covariances_.min())
        else:
            smallest = float(np.linalg.eigvalsh(self.covariances_).min())
        self.min_mass_ = float(mass.min())
        self.min_eff_members_ = float(eff.min())
        self.min_var_ratio_ = smallest / self.reg_covar
        self.degenerate_ = self.min_eff_members_ < _min_eff_members(self.cov_type, x.shape[1])

    def _gamma_from_kmeans(self, x: FloatArr, wt: FloatArr, seed: int) -> FloatArr:
        km = KMeans(n_clusters=self.k, n_init=1, random_state=seed).fit(x, sample_weight=wt)
        return np.asarray(np.eye(self.k)[km.labels_], dtype=float)

    def _gamma_from_means(self, x: FloatArr, means: FloatArr) -> FloatArr:
        if means.shape != (self.k, x.shape[1]):
            raise ValueError("init_means must have shape (k, d)")
        d2 = ((x[:, None, :] - means[None, :, :]) ** 2).sum(axis=2)
        return np.eye(self.k)[d2.argmin(axis=1)]

    def _run_em(self, x: FloatArr, wt: FloatArr, gamma: FloatArr) -> _Fit:
        n = len(x)
        pi, mu, cov = self._m_step(x, wt, gamma)
        prev = -np.inf
        ll = -np.inf
        trace: list[float] = []
        converged = False
        n_iter = 0
        while n_iter < self.max_iter:
            n_iter += 1
            log_joint = self._log_joint(x, pi, mu, cov)
            lse = logsumexp(log_joint, axis=1)
            ll = float(np.sum(wt * lse))
            trace.append(ll)
            if abs(ll / n - prev / n) < self.tol:
                converged = True
                break
            prev = ll
            pi, mu, cov = self._m_step(x, wt, np.exp(log_joint - lse[:, None]))
        if not converged:
            # report the likelihood of the parameters actually returned
            ll = float(np.sum(wt * logsumexp(self._log_joint(x, pi, mu, cov), axis=1)))
        return _Fit(ll, pi, mu, cov, converged, n_iter, trace)

    def _m_step(
        self, x: FloatArr, wt: FloatArr, gamma: FloatArr
    ) -> tuple[FloatArr, FloatArr, FloatArr]:
        n, d = x.shape
        r = wt[:, None] * gamma
        nk = r.sum(axis=0) + 10 * np.finfo(float).eps
        mu = (r.T @ x) / nk[:, None]
        pi = nk / n
        if self.cov_type == "diag":
            cov = np.stack([(r[:, j] @ (x - mu[j]) ** 2) / nk[j] for j in range(self.k)])
            return pi, mu, cov + self.reg_covar
        scatter = np.zeros((self.k, d, d))
        for j in range(self.k):
            diff = x - mu[j]
            scatter[j] = (r[:, j, None] * diff).T @ diff
        eye = np.eye(d) * self.reg_covar
        if self.cov_type == "tied":
            return pi, mu, scatter.sum(axis=0) / n + eye
        return pi, mu, scatter / nk[:, None, None] + eye

    # ---- density

    def _log_joint(self, x: FloatArr, pi: FloatArr, mu: FloatArr, cov: FloatArr) -> FloatArr:
        """(n, k) matrix of log pi_k + log N(x | mu_k, Sigma_k)."""
        n, d = x.shape
        out = np.empty((n, self.k))
        tied_chol = np.linalg.cholesky(cov) if self.cov_type == "tied" else None
        for j in range(self.k):
            diff = x - mu[j]
            if self.cov_type == "diag":
                maha = np.sum(diff**2 / cov[j], axis=1)
                logdet = float(np.sum(np.log(cov[j])))
            else:
                chol = tied_chol if tied_chol is not None else np.linalg.cholesky(cov[j])
                z = solve_triangular(chol, diff.T, lower=True)
                maha = np.sum(z**2, axis=0)
                logdet = 2.0 * float(np.sum(np.log(np.diag(chol))))
            out[:, j] = np.log(pi[j]) - 0.5 * (d * _LOG_2PI + logdet + maha)
        return out

    def _joint(self, x: FloatArr) -> FloatArr:
        x = np.asarray(x, dtype=float)
        if not hasattr(self, "means_"):
            raise ValueError("model is not fitted")
        return self._log_joint(x, self.weights_, self.means_, self.covariances_)

    def score_samples(self, x: FloatArr) -> FloatArr:
        """Per-row log density, log sum_k pi_k N(x | k)."""
        return np.asarray(logsumexp(self._joint(x), axis=1), dtype=float)

    def predict_proba(self, x: FloatArr) -> FloatArr:
        """Posterior component probabilities (responsibilities), shape (n, k)."""
        lj = self._joint(x)
        return np.asarray(np.exp(lj - logsumexp(lj, axis=1)[:, None]), dtype=float)

    # ---- model selection

    def n_params(self) -> int:
        """Number of free parameters."""
        return _count_params(self.k, self.means_.shape[1], self.cov_type)

    def _loglik(self, x: FloatArr, w: FloatArr) -> float:
        x, wt = _check_xw(x, w)
        return float(np.sum(wt * self.score_samples(x)))

    def bic(self, x: FloatArr, w: FloatArr) -> float:
        """BIC with the likelihood put on the effective sample size.

        ``-2 (n_eff / n) loglik + n_params ln(n_eff)``, where loglik is computed with weights
        normalised to mean 1. Without this rescaling the likelihood term would count n rows while
        the penalty counts n_eff, so heavily weighted data would be under-penalised. Invariant to
        the scale of ``w``; equals the usual BIC when all weights are equal.
        """
        n = len(np.asarray(x))
        n_eff = kish_n_eff(w)
        return -2.0 * (n_eff / n) * self._loglik(x, w) + self.n_params() * float(np.log(n_eff))

    def icl(self, x: FloatArr, w: FloatArr) -> float:
        """Integrated completed likelihood: BIC plus the weighted entropy of the assignments.

        ``bic + 2 (n_eff / n) sum_i w~_i H(gamma_i)`` with ``w~ = w n / sum w`` and
        ``H(gamma_i) = -sum_k gamma_ik log gamma_ik``. Never below BIC; equal for k = 1. It
        penalises overlapping components, so it favours fewer of them than BIC does.
        """
        x, wt = _check_xw(x, w)
        gamma = self.predict_proba(x)
        entropy = -np.sum(gamma * np.log(np.where(gamma > 0, gamma, 1.0)), axis=1)
        return self.bic(x, w) + 2.0 * (kish_n_eff(w) / len(x)) * float(np.sum(wt * entropy))


def select_model(
    x: FloatArr,
    w: FloatArr,
    ks: Iterable[int] = range(1, 16),
    cov_types: Sequence[CovType] = ("full", "tied", "diag"),
    seed: int = 42,
    n_init: int = 10,
    max_iter: int = 500,
) -> tuple[WeightedGMM, pd.DataFrame]:
    """Fit every (k, cov_type); return the min-BIC model and the full grid sorted by BIC.

    Configurations with ``n_params >= n_eff`` cannot be estimated, and fitted configurations
    flagged ``degenerate_`` (a component on too few effective members) are not trustworthy: both
    stay in the grid with ``bic = inf`` (and ``icl = inf``). The selected model is never
    degenerate. Raises ValueError if nothing is selectable.

    The ``loglik`` column is the unscaled weighted log-likelihood l (weights normalised so that
    sum w~ = n), and ``bic = -2 (n_eff / n) l + p ln(n_eff)``. ``icl`` is :meth:`WeightedGMM.icl`.
    Selection is the minimum BIC; ICL is a diagnostic for reports.
    """
    x, _ = _check_xw(x, w)
    n_eff = kish_n_eff(w)
    d = x.shape[1]
    rows: list[dict[str, object]] = []
    models: dict[tuple[int, str], WeightedGMM] = {}
    for cov in cov_types:
        for k in ks:
            p = _count_params(k, d, cov)
            if p >= n_eff:
                rows.append(
                    dict(
                        k=k,
                        cov_type=cov,
                        bic=np.inf,
                        loglik=np.nan,
                        n_params=p,
                        converged=False,
                        degenerate=False,
                        min_mass=np.nan,
                        min_eff_members=np.nan,
                        min_var_ratio=np.nan,
                        n_failed_starts=0,
                        icl=np.inf,
                    )
                )
                continue
            m = WeightedGMM(k, cov, seed=seed, n_init=n_init, max_iter=max_iter).fit(x, w)
            if not m.degenerate_:
                models[(k, cov)] = m
            rows.append(
                dict(
                    k=k,
                    cov_type=cov,
                    bic=np.inf if m.degenerate_ else m.bic(x, w),
                    loglik=m._loglik(x, w),
                    n_params=p,
                    converged=m.converged_,
                    degenerate=m.degenerate_,
                    min_mass=m.min_mass_,
                    min_eff_members=m.min_eff_members_,
                    min_var_ratio=m.min_var_ratio_,
                    n_failed_starts=m.n_failed_starts_,
                    icl=np.inf if m.degenerate_ else m.icl(x, w),
                )
            )
    if not models:
        raise ValueError("no configuration is selectable: all are infeasible or degenerate")
    grid = pd.DataFrame(rows).sort_values("bic", kind="stable").reset_index(drop=True)
    top = grid.iloc[0]
    return models[(int(top["k"]), str(top["cov_type"]))], grid


# ------------------------------------------------------------------ mapping and stability


def map_clusters(
    gamma_src: FloatArr, gamma_tgt: FloatArr, w: FloatArr
) -> tuple[FloatArr, FloatArr]:
    """Soft mapping M[c, k] = sum_i w_i g_src[i,c] g_tgt[i,k] / sum_i w_i g_src[i,c].

    Returns ``(M, source_mass)`` with ``source_mass[c] = sum_i w_i g_src[i,c]``. A source cluster
    with zero mass gets a uniform row; callers judge how sparse a row is from ``source_mass``.
    """
    gamma_src = np.asarray(gamma_src, dtype=float)
    gamma_tgt = np.asarray(gamma_tgt, dtype=float)
    w = np.asarray(w, dtype=float)
    if gamma_src.ndim != 2 or gamma_tgt.ndim != 2:
        raise ValueError("gamma matrices must be 2-dimensional")
    if not (len(gamma_src) == len(gamma_tgt) == len(w)):
        raise ValueError("gamma_src, gamma_tgt and w must have the same number of rows")
    if not np.allclose(gamma_tgt.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("rows of gamma_tgt must sum to 1")
    num = (gamma_src * w[:, None]).T @ gamma_tgt
    mass = num.sum(axis=1)
    empty = mass <= 0
    m = np.empty_like(num)
    m[~empty] = num[~empty] / mass[~empty, None]
    m[empty] = 1.0 / gamma_tgt.shape[1]
    return m, mass


def row_entropy_bits(m: FloatArr) -> FloatArr:
    """Shannon entropy of each row in bits, with 0 log 0 = 0."""
    m = np.asarray(m, dtype=float)
    safe = np.where(m > 0, m, 1.0)
    return np.asarray(-np.sum(m * np.log2(safe), axis=1), dtype=float)


def heldout_mean_loglik(model: WeightedGMM, x: FloatArr, w: FloatArr) -> float:
    """Weighted mean log density of ``x`` under a fitted model (inputs validated as in fit)."""
    x, wt = _check_xw(x, w)
    return float(np.sum(wt * model.score_samples(x)) / wt.sum())


def split_half_ari(
    x: FloatArr,
    w: FloatArr,
    seasons: Sequence[str],
    k: int,
    cov_type: CovType,
    seed: int = 42,
) -> float:
    """Adjusted Rand index between fits on odd- and even-start-year seasons.

    Both fits hard-label every row, so the ARI measures whether the partition is reproducible.
    """
    parity = np.array([int(str(s)[:4]) % 2 for s in seasons])
    halves = [parity == 0, parity == 1]
    if not all(h.any() for h in halves):
        raise ValueError("split-half needs seasons in both halves (odd and even start years)")
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    labels = []
    for h in halves:
        model = WeightedGMM(k, cov_type, seed=seed).fit(x[h], w[h])
        labels.append(model.predict_proba(x).argmax(axis=1))
    return float(adjusted_rand_score(labels[0], labels[1]))


# ------------------------------------------------------------------ persistence


def save_model(path: Path, model: WeightedGMM, meta: Mapping[str, object]) -> None:
    """Write the model as JSON (atomically); ``meta`` is stored unchanged."""
    payload = {
        "config": {
            "k": model.k,
            "cov_type": model.cov_type,
            "seed": model.seed,
            "n_init": model.n_init,
            "max_iter": model.max_iter,
            "tol": model.tol,
            "reg_covar": model.reg_covar,
        },
        "params": {
            "weights": model.weights_.tolist(),
            "means": model.means_.tolist(),
            "covariances": model.covariances_.tolist(),
        },
        "diagnostics": {
            "loglik": model.loglik_,
            "converged": model.converged_,
            "n_iter": model.n_iter_,
            "n_failed_starts": model.n_failed_starts_,
            "min_mass": model.min_mass_,
            "min_eff_members": model.min_eff_members_,
            "min_var_ratio": model.min_var_ratio_,
            "degenerate": model.degenerate_,
        },
        "meta": dict(meta),
    }
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload))
    os.replace(tmp, path)


def load_model(path: Path) -> tuple[WeightedGMM, dict[str, object]]:
    """Read a model written by :func:`save_model`; returns ``(model, meta)``."""
    payload = json.loads(Path(path).read_text())
    model = WeightedGMM(**payload["config"])
    params = payload["params"]
    model.weights_ = np.array(params["weights"], dtype=float)
    model.means_ = np.array(params["means"], dtype=float)
    model.covariances_ = np.array(params["covariances"], dtype=float)
    diag = payload["diagnostics"]
    model.loglik_ = float(diag["loglik"])
    model.converged_ = bool(diag["converged"])
    model.n_iter_ = int(diag["n_iter"])
    model.n_failed_starts_ = int(diag["n_failed_starts"])
    model.min_mass_ = float(diag["min_mass"])
    model.min_eff_members_ = float(diag["min_eff_members"])
    model.min_var_ratio_ = float(diag["min_var_ratio"])
    model.degenerate_ = bool(diag["degenerate"])
    return model, dict(payload["meta"])
