"""Weighted Gaussian mixtures, within-season rank-normal transform, selection and mapping.

Players are weighted by minutes instead of being cut at a minimum-minutes threshold (a hand-set
number). sklearn's GaussianMixture has no sample weights, so EM is written here; sklearn is used
only for KMeans initialisation and ``adjusted_rand_score``.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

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


class SeasonRankNormal:
    """Weighted rank-normal transform, fitted and applied independently per season.

    Each reference value maps to ``norm.ppf`` of its weighted Hazen mid-rank. Other values are
    interpolated linearly on that position and clamped to the reference range.
    """

    def __init__(self) -> None:
        self._cols: list[str] = []
        self._season = "season"
        # (season, column) -> (sorted distinct values, their positions in (0, 1))
        self._tables: dict[tuple[str, str], tuple[FloatArr, FloatArr]] = {}

    def fit(
        self, df: pd.DataFrame, cols: Sequence[str], weight: str, season: str = "season"
    ) -> SeasonRankNormal:
        """Build the weighted empirical CDF of each column in each season (NaN rows skipped)."""
        self._cols = list(cols)
        self._season = season
        self._tables = {}
        w_all = df[weight].to_numpy(dtype=float)
        if not np.all(np.isfinite(w_all)) or np.any(w_all <= 0):
            raise ValueError("rank-normal weights must be finite and > 0")
        for s, idx in df.groupby(season).indices.items():
            for col in self._cols:
                x = df[col].to_numpy(dtype=float)[idx]
                w = w_all[idx]
                keep = ~np.isnan(x)
                if not keep.any():
                    raise ValueError(f"no non-NaN values of {col!r} in season {s!r}")
                self._tables[(str(s), col)] = _hazen_table(x[keep], w[keep])
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Return a copy of ``df`` with the fitted columns replaced by their normal scores."""
        seasons = df[self._season].astype(str)
        unseen = sorted(set(seasons) - {s for s, _ in self._tables})
        if unseen:
            raise ValueError(f"seasons not seen in fit: {unseen}")
        out = df.copy()
        for col in self._cols:
            vals = np.full(len(df), np.nan)
            x = df[col].to_numpy(dtype=float)
            for s in seasons.unique():
                mask = (seasons == s).to_numpy()
                u, p = self._tables[(s, col)]
                vals[mask] = norm.ppf(np.interp(x[mask], u, p))  # clamps outside [u[0], u[-1]]
            out[col] = vals
        return out


def _hazen_table(x: FloatArr, w: FloatArr) -> tuple[FloatArr, FloatArr]:
    """Distinct sorted values and the weighted Hazen mid-rank position of each."""
    u, inverse = np.unique(x, return_inverse=True)
    mass = np.bincount(inverse, weights=w, minlength=len(u))
    below = np.cumsum(mass) - mass
    return u, (below + 0.5 * mass) / mass.sum()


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


@dataclass
class WeightedGMM:
    """Gaussian mixture fitted by weighted EM (weights scale each row's likelihood term)."""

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
    loglik_: float = field(init=False)
    converged_: bool = field(init=False)
    n_iter_: int = field(init=False)

    # ---- fitting

    def fit(self, x: FloatArr, w: FloatArr, init_means: FloatArr | None = None) -> WeightedGMM:
        """Fit by weighted EM from ``n_init`` weighted-KMeans starts; keep the best likelihood."""
        x, wt = _check_xw(x, w)
        if init_means is not None:
            starts = [self._gamma_from_means(x, np.asarray(init_means, dtype=float))]
        else:
            starts = [self._gamma_from_kmeans(x, wt, self.seed + j) for j in range(self.n_init)]
        best: tuple[float, FloatArr, FloatArr, FloatArr, bool, int] | None = None
        for gamma in starts:
            try:
                res = self._run_em(x, wt, gamma)
            except np.linalg.LinAlgError:
                continue  # a degenerate start; other starts may still work
            if best is None or res[0] > best[0]:
                best = res
        if best is None:
            raise ValueError("every initialisation produced a singular covariance")
        self.loglik_, self.weights_, self.means_, self.covariances_ = best[:4]
        self.converged_, self.n_iter_ = best[4], best[5]
        return self

    def _gamma_from_kmeans(self, x: FloatArr, wt: FloatArr, seed: int) -> FloatArr:
        km = KMeans(n_clusters=self.k, n_init=1, random_state=seed).fit(x, sample_weight=wt)
        return np.asarray(np.eye(self.k)[km.labels_], dtype=float)

    def _gamma_from_means(self, x: FloatArr, means: FloatArr) -> FloatArr:
        if means.shape != (self.k, x.shape[1]):
            raise ValueError("init_means must have shape (k, d)")
        d2 = ((x[:, None, :] - means[None, :, :]) ** 2).sum(axis=2)
        return np.eye(self.k)[d2.argmin(axis=1)]

    def _run_em(
        self, x: FloatArr, wt: FloatArr, gamma: FloatArr
    ) -> tuple[float, FloatArr, FloatArr, FloatArr, bool, int]:
        n = len(x)
        pi, mu, cov = self._m_step(x, wt, gamma)
        prev = -np.inf
        ll = -np.inf
        converged = False
        n_iter = 0
        while n_iter < self.max_iter:
            n_iter += 1
            log_joint = self._log_joint(x, pi, mu, cov)
            lse = logsumexp(log_joint, axis=1)
            ll = float(np.sum(wt * lse))
            if abs(ll / n - prev / n) < self.tol:
                converged = True
                break
            prev = ll
            pi, mu, cov = self._m_step(x, wt, np.exp(log_joint - lse[:, None]))
        if not converged:
            # report the likelihood of the parameters actually returned
            ll = float(np.sum(wt * logsumexp(self._log_joint(x, pi, mu, cov), axis=1)))
        return ll, pi, mu, cov, converged, n_iter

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
        """-2 weighted loglik + n_params * ln(Kish n_eff)."""
        return -2.0 * self._loglik(x, w) + self.n_params() * float(np.log(kish_n_eff(w)))


def select_model(
    x: FloatArr,
    w: FloatArr,
    ks: Iterable[int] = range(1, 16),
    cov_types: Sequence[CovType] = ("full", "tied", "diag"),
    seed: int = 42,
    n_init: int = 10,
) -> tuple[WeightedGMM, pd.DataFrame]:
    """Fit every (k, cov_type); return the min-BIC model and the full grid sorted by BIC.

    Configurations with ``n_params >= n_eff`` cannot be estimated: they stay in the grid with
    ``bic = inf`` and ``converged = False``.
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
                    dict(k=k, cov_type=cov, bic=np.inf, loglik=np.nan, n_params=p, converged=False)
                )
                continue
            m = WeightedGMM(k, cov, seed=seed, n_init=n_init).fit(x, w)
            models[(k, cov)] = m
            rows.append(
                dict(
                    k=k,
                    cov_type=cov,
                    bic=m.bic(x, w),
                    loglik=m._loglik(x, w),
                    n_params=p,
                    converged=m.converged_,
                )
            )
    if not models:
        raise ValueError("no configuration is estimable: every n_params >= n_eff")
    grid = pd.DataFrame(rows).sort_values("bic", kind="stable").reset_index(drop=True)
    top = grid.iloc[0]
    return models[(int(top["k"]), str(top["cov_type"]))], grid


# ------------------------------------------------------------------ mapping and stability


def map_clusters(
    gamma_src: FloatArr, gamma_tgt: FloatArr, w: FloatArr
) -> tuple[FloatArr, NDArray[np.bool_]]:
    """Soft mapping M[c, k] = sum_i w_i g_src[i,c] g_tgt[i,k] / sum_i w_i g_src[i,c].

    Returns ``(M, empty_rows)``. A source cluster with zero total weight gets a uniform row and
    is flagged in ``empty_rows`` so callers cannot miss it.
    """
    w = np.asarray(w, dtype=float)
    num = (gamma_src * w[:, None]).T @ gamma_tgt
    den = num.sum(axis=1)
    empty = den <= 0
    m = np.empty_like(num)
    m[~empty] = num[~empty] / den[~empty, None]
    m[empty] = 1.0 / gamma_tgt.shape[1]
    return m, empty


def row_entropy_bits(m: FloatArr) -> FloatArr:
    """Shannon entropy of each row in bits, with 0 log 0 = 0."""
    m = np.asarray(m, dtype=float)
    safe = np.where(m > 0, m, 1.0)
    return np.asarray(-np.sum(m * np.log2(safe), axis=1), dtype=float)


def heldout_mean_loglik(model: WeightedGMM, x: FloatArr, w: FloatArr) -> float:
    """Weighted mean log density of ``x`` under a fitted model."""
    w = np.asarray(w, dtype=float)
    return float(np.sum(w * model.score_samples(x)) / w.sum())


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
    return model, dict(payload["meta"])
