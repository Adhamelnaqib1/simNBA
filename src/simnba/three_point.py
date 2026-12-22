"""3-point shooting skill via beta-binomial shrinkage with an empirical-Bayes FT% prior (M5).

Stage 1 fits a per-season beta-binomial FT% prior on training player-seasons with ``fta_p >= 1``
and computes each player-season's shrunk FT% posterior mean ``ft_post``.

Stage 2 fits a pooled beta-binomial 3P% model across all seasons with season-specific intercepts
``a_s``, a shared FT covariate slope ``b`` (on ``logit(ft_post)`` centred by the season's training
stage-2 mean), and a shared concentration ``kappa``. The ablation sets ``use_ft=False`` (``b = 0``).

Translations between seasons shift skill on the logit scale: ``expit(logit(p) + a_target - a_src)``.

Skill drift (M5b) adds a normal term with variance ``c3 * D`` on that logit scale, where ``D`` is
the era distance between the seasons. ``c3`` is fitted by maximum likelihood on training pairs
only, and it widens the translated interval so that it grows with era distance.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import betaln, digamma, expit, gammaln, logit, polygamma
from scipy.stats import beta as beta_dist
from scipy.stats import norm

from simnba.config import SEED, season_start_year

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

# Initial value for concentration kappa in L-BFGS-B; starting point only, not a model weight.
_KAPPA_INIT = 50.0

# Numerical guards against overflow in exp(log_kappa), lgamma cancellation at huge kappa,
# and underflow in betaln(0, ...).
_LOGIT_BOUNDS: tuple[float, float] = (-12.0, 12.0)
_SLOPE_BOUNDS: tuple[float, float] = (-10.0, 10.0)
_LOG_KAPPA_BOUNDS: tuple[float, float] = (-10.0, 12.0)
_START_P_CLIP = 1e-6

_RATE_BIN_LABELS: tuple[str, ...] = ("0", "(0,1]", "(1,3]", "(3,6]", ">6")

# Gauss-Hermite nodes for the drift integral, and the search edge above which c3 is not a fit.
_DRIFT_NODES = 21
_DRIFT_EDGE = 0.999
_Z95: float = float(norm.ppf(0.975))

_POSTERIOR_COLUMNS: tuple[str, ...] = (
    "season",
    "player_id",
    "fg3a_p",
    "fg3m_p",
    "min_fg3_p",
    "alpha",
    "beta",
    "mean",
    "median",
    "lo",
    "hi",
)

_BACKTEST_COLUMNS: tuple[str, ...] = (
    "player_id",
    "season_s",
    "season_t",
    "era_s",
    "era_t",
    "distance",
    "fg3a_s",
    "fg3m_s",
    "fg3a_t",
    "fg3m_t",
    "y",
    "pred_model",
    "pred_ablation",
    "pred_b1",
    "b1_fallback",
    "lo",
    "hi",
)


@dataclass(frozen=True)
class SkillDrift:
    """Fitted logit-scale skill drift ``c3`` per unit era distance, with its likelihood (M5b)."""

    c: float
    nll: float
    nll_zero: float
    n_pairs: int


@dataclass(frozen=True)
class ThreePointModel:
    """Fitted stage-2 beta-binomial 3-point model (M5)."""

    seasons: list[str]
    a: dict[str, float]
    b: float
    kappa: float
    x_mean: dict[str, float]
    use_ft: bool
    nll: float
    n_rows: int
    converged: bool

    def mu(self, seasons: npt.ArrayLike, x: npt.ArrayLike) -> FloatArray:
        """Return prior mean 3P% ``expit(a[season] + b * x)`` for each input row."""
        s_arr = np.asarray(seasons)
        x_arr = np.asarray(x, dtype=np.float64)
        if s_arr.ndim != 1 or x_arr.ndim != 1 or len(s_arr) != len(x_arr):
            raise ValueError("seasons and x must be 1-D arrays of the same length")
        a_vec = np.empty(len(s_arr), dtype=np.float64)
        for i, season in enumerate(s_arr):
            key = str(season)
            if key not in self.a:
                raise ValueError(f"unknown season {key!r} for ThreePointModel")
            a_vec[i] = self.a[key]
        return np.asarray(expit(a_vec + self.b * x_arr), dtype=np.float64)

    def target_intercept(self, targets: Sequence[str]) -> float:
        """Return the mean intercept ``a_s`` across ``targets``."""
        if not targets:
            raise ValueError("targets must not be empty")
        values: list[float] = []
        for target in targets:
            if target not in self.a:
                raise ValueError(f"unknown season {target!r} for ThreePointModel")
            values.append(self.a[target])
        return float(np.mean(values))


def _validate_counts(k: FloatArray, n: FloatArray) -> None:
    if k.ndim != 1 or n.ndim != 1 or k.shape != n.shape:
        raise ValueError(
            f"k and n must be 1-D arrays with the same shape, got {k.shape}, {n.shape}"
        )
    if not (np.all(np.isfinite(k)) and np.all(np.isfinite(n))):
        raise ValueError("k and n must be finite")
    if np.any(n < 0) or np.any(k < 0) or np.any(k > n):
        raise ValueError("counts must satisfy 0 <= k <= n")


def _safe_start_logit(k_sum: float, n_sum: float) -> float:
    p = float(np.clip(k_sum / n_sum, _START_P_CLIP, 1.0 - _START_P_CLIP))
    return float(logit(p))


def _bb_nll_and_row_grads(
    k: FloatArray,
    n: FloatArray,
    eta: FloatArray,
    log_kappa: float,
) -> tuple[float, FloatArray, float]:
    """Return negative log-likelihood, d(nll)/d(eta_i), and d(nll)/d(log_kappa)."""
    mu = np.asarray(expit(eta), dtype=np.float64)
    kappa = float(np.exp(log_kappa))
    alpha = mu * kappa
    beta_p = (1.0 - mu) * kappa
    ll = betaln(k + alpha, n - k + beta_p) - betaln(alpha, beta_p)
    nll = -float(np.sum(ll))

    psi_nk = digamma(n + kappa)
    psi_k = digamma(kappa)
    # Derivatives of ll_i with respect to alpha_i and beta_i.
    ga = digamma(k + alpha) - psi_nk - digamma(alpha) + psi_k
    gb = digamma(n - k + beta_p) - psi_nk - digamma(beta_p) + psi_k

    # Negate for NLL gradient.
    d_eta = -np.asarray((ga - gb) * kappa * mu * (1.0 - mu), dtype=np.float64)
    d_log_kappa = -float(np.sum(ga * alpha + gb * beta_p))
    return nll, d_eta, d_log_kappa


def fit_beta_prior(k: npt.ArrayLike, n: npt.ArrayLike) -> tuple[float, float]:
    """Fit stage-1 beta-binomial marginal ML prior ``(mu, kappa)`` for one season (M5).

    Uses rows with ``n >= 1``. Raises ``ValueError`` if no row has ``n >= 1`` and
    ``RuntimeError`` if L-BFGS-B fails to converge.
    """
    k_arr = np.asarray(k, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    _validate_counts(k_arr, n_arr)

    mask = n_arr >= 1.0
    if not np.any(mask):
        raise ValueError("fit_beta_prior requires at least one row with n >= 1")
    k_use = k_arr[mask]
    n_use = n_arr[mask]

    theta0 = np.array(
        [_safe_start_logit(float(np.sum(k_use)), float(np.sum(n_use))), float(np.log(_KAPPA_INIT))],
        dtype=np.float64,
    )

    def obj(theta: FloatArray) -> tuple[float, FloatArray]:
        eta = np.full(len(k_use), float(theta[0]), dtype=np.float64)
        nll, d_eta, d_log_kappa = _bb_nll_and_row_grads(k_use, n_use, eta, float(theta[1]))
        grad = np.array([float(np.sum(d_eta)), d_log_kappa], dtype=np.float64)
        return nll, grad

    res = minimize(
        obj,
        theta0,
        method="L-BFGS-B",
        jac=True,
        bounds=[_LOGIT_BOUNDS, _LOG_KAPPA_BOUNDS],
    )
    if not res.success:
        raise RuntimeError(f"fit_beta_prior failed to converge: {res.message}")

    mu_hat = float(expit(res.x[0]))
    kappa_hat = float(np.exp(res.x[1]))
    return mu_hat, kappa_hat


def fit_ft_prior(
    box: pd.DataFrame,
    train_players: Collection[int],
) -> dict[str, tuple[float, float]]:
    """Fit a stage-1 FT% beta-binomial prior for each season using training rows with fta_p >= 1."""
    train_set = frozenset(int(pid) for pid in train_players)
    is_train = box["player_id"].isin(train_set)
    seasons = sorted(str(s) for s in box["season"].unique())

    priors: dict[str, tuple[float, float]] = {}
    for season in seasons:
        sub = box[(box["season"] == season) & is_train & (box["fta_p"] >= 1.0)]
        k = sub["ftm_p"].to_numpy(dtype=np.float64)
        n = sub["fta_p"].to_numpy(dtype=np.float64)
        priors[season] = fit_beta_prior(k, n)
    return priors


def ft_posterior(
    box: pd.DataFrame,
    prior: Mapping[str, tuple[float, float]],
) -> pd.Series:
    """Compute shrunk FT% posterior mean ``(ftm_p + mu*kappa) / (fta_p + kappa)`` for each row."""
    seasons = box["season"].astype(str)
    missing = sorted(set(seasons.unique()) - set(prior.keys()))
    if missing:
        raise KeyError(f"missing FT prior for season(s): {missing}")

    mu = np.array([prior[s][0] for s in seasons], dtype=np.float64)
    kappa = np.array([prior[s][1] for s in seasons], dtype=np.float64)
    ftm = box["ftm_p"].to_numpy(dtype=np.float64)
    fta = box["fta_p"].to_numpy(dtype=np.float64)
    values = (ftm + mu * kappa) / (fta + kappa)
    return pd.Series(values, index=box.index, name="ft_post", dtype=np.float64)


def fit_beta_binomial_regression(
    k: npt.ArrayLike,
    n: npt.ArrayLike,
    season_idx: npt.ArrayLike,
    x: npt.ArrayLike,
    n_seasons: int,
    *,
    use_ft: bool,
) -> tuple[FloatArray, float, float, float, bool]:
    """Fit stage-2 beta-binomial regression on arrays (M5).

    Returns ``(a, b, kappa, nll, converged)``. Raises ``RuntimeError`` if any season
    in ``0..n_seasons-1`` has no rows.
    """
    k_arr = np.asarray(k, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    s_idx = np.asarray(season_idx, dtype=np.int64)
    x_arr = np.asarray(x, dtype=np.float64)

    _validate_counts(k_arr, n_arr)
    if n_seasons < 1:
        raise ValueError(f"n_seasons must be >= 1, got {n_seasons}")
    if s_idx.shape != k_arr.shape or x_arr.shape != k_arr.shape:
        raise ValueError("k, n, season_idx, and x must have identical 1-D shapes")
    if np.any(n_arr < 1.0):
        raise ValueError("stage-2 rows must all have n >= 1")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("x must be finite")
    if np.any(s_idx < 0) or np.any(s_idx >= n_seasons):
        raise ValueError(f"season_idx must lie in [0, {n_seasons - 1}]")

    counts = np.bincount(s_idx, minlength=n_seasons)
    empty = np.flatnonzero(counts == 0)
    if len(empty) > 0:
        raise RuntimeError(f"season index {empty.tolist()} has no stage-2 rows")

    k_by_s = np.bincount(s_idx, weights=k_arr, minlength=n_seasons)
    n_by_s = np.bincount(s_idx, weights=n_arr, minlength=n_seasons)
    a0 = np.array(
        [_safe_start_logit(float(k_by_s[i]), float(n_by_s[i])) for i in range(n_seasons)],
        dtype=np.float64,
    )
    log_k0 = float(np.log(_KAPPA_INIT))

    if use_ft:
        theta0 = np.concatenate([a0, np.array([0.0, log_k0], dtype=np.float64)])
        bounds = [_LOGIT_BOUNDS] * n_seasons + [_SLOPE_BOUNDS, _LOG_KAPPA_BOUNDS]
    else:
        theta0 = np.concatenate([a0, np.array([log_k0], dtype=np.float64)])
        bounds = [_LOGIT_BOUNDS] * n_seasons + [_LOG_KAPPA_BOUNDS]

    def obj(theta: FloatArray) -> tuple[float, FloatArray]:
        a_vec = theta[:n_seasons]
        if use_ft:
            b_val = float(theta[n_seasons])
            log_k = float(theta[n_seasons + 1])
            eta = a_vec[s_idx] + b_val * x_arr
        else:
            log_k = float(theta[n_seasons])
            eta = a_vec[s_idx]

        nll, d_eta, d_log_kappa = _bb_nll_and_row_grads(k_arr, n_arr, eta, log_k)
        grad_a = np.bincount(s_idx, weights=d_eta, minlength=n_seasons)
        if use_ft:
            grad_b = float(np.sum(d_eta * x_arr))
            grad = np.concatenate([grad_a, np.array([grad_b, d_log_kappa], dtype=np.float64)])
        else:
            grad = np.concatenate([grad_a, np.array([d_log_kappa], dtype=np.float64)])
        return nll, grad

    res = minimize(obj, theta0, method="L-BFGS-B", jac=True, bounds=bounds)
    a_hat = np.asarray(res.x[:n_seasons], dtype=np.float64)
    if use_ft:
        b_hat = float(res.x[n_seasons])
        log_k_hat = float(res.x[n_seasons + 1])
    else:
        b_hat = 0.0
        log_k_hat = float(res.x[n_seasons])
    kappa_hat = float(np.exp(log_k_hat))
    return a_hat, b_hat, kappa_hat, float(res.fun), bool(res.success)


def fit_three_point(
    box: pd.DataFrame,
    ft_prior: Mapping[str, tuple[float, float]],
    train_players: Collection[int],
    *,
    use_ft: bool = True,
) -> ThreePointModel:
    """Fit stage-2 3-point beta-binomial model on training player-seasons with fg3a_p >= 1."""
    seasons = sorted(str(s) for s in box["season"].unique())
    if not seasons:
        raise ValueError("box must not be empty")

    train_set = frozenset(int(pid) for pid in train_players)
    is_stage2 = box["player_id"].isin(train_set) & (box["fg3a_p"] >= 1.0)
    sub = box.loc[is_stage2]

    sub_seasons = sub["season"].astype(str)
    for season in seasons:
        if not bool((sub_seasons == season).any()):
            raise RuntimeError(f"season {season} has no training stage-2 rows (fg3a_p >= 1)")

    ft_post = ft_posterior(sub, ft_prior)
    logit_ft = np.asarray(logit(ft_post.to_numpy(dtype=np.float64)), dtype=np.float64)

    x_mean: dict[str, float] = {}
    for season in seasons:
        mask = (sub_seasons == season).to_numpy()
        x_mean[season] = float(np.mean(logit_ft[mask]))

    season_to_idx = {s: i for i, s in enumerate(seasons)}
    season_idx = np.array([season_to_idx[s] for s in sub_seasons], dtype=np.int64)
    x = np.array([logit_ft[i] - x_mean[s] for i, s in enumerate(sub_seasons)], dtype=np.float64)
    k = sub["fg3m_p"].to_numpy(dtype=np.float64)
    n = sub["fg3a_p"].to_numpy(dtype=np.float64)

    a_hat, b_hat, kappa_hat, nll, converged = fit_beta_binomial_regression(
        k, n, season_idx, x, len(seasons), use_ft=use_ft
    )
    if not converged:
        raise RuntimeError("fit_three_point failed to converge")

    a_map = {s: float(a_hat[i]) for i, s in enumerate(seasons)}
    return ThreePointModel(
        seasons=seasons,
        a=a_map,
        b=b_hat,
        kappa=kappa_hat,
        x_mean=x_mean,
        use_ft=use_ft,
        nll=nll,
        n_rows=len(sub),
        converged=converged,
    )


def posterior(
    box: pd.DataFrame,
    ft_prior: Mapping[str, tuple[float, float]],
    model: ThreePointModel,
) -> pd.DataFrame:
    """Compute Beta posterior parameters and summary quantiles for every row in ``box``."""
    if box.empty:
        return pd.DataFrame(columns=list(_POSTERIOR_COLUMNS))

    seasons = box["season"].astype(str)
    missing_x = sorted(set(seasons.unique()) - set(model.x_mean.keys()))
    if missing_x:
        raise KeyError(f"missing model x_mean for season(s): {missing_x}")

    ft_post = ft_posterior(box, ft_prior)
    logit_ft = np.asarray(logit(ft_post.to_numpy(dtype=np.float64)), dtype=np.float64)
    x_mean_arr = np.array([model.x_mean[s] for s in seasons], dtype=np.float64)
    x = logit_ft - x_mean_arr

    mu = model.mu(seasons.to_numpy(), x)
    fg3a = box["fg3a_p"].to_numpy(dtype=np.float64)
    fg3m = box["fg3m_p"].to_numpy(dtype=np.float64)
    alpha = mu * model.kappa + fg3m
    beta_p = (1.0 - mu) * model.kappa + fg3a - fg3m

    mean = alpha / (alpha + beta_p)
    median = np.asarray(beta_dist.ppf(0.5, alpha, beta_p), dtype=np.float64)
    lo = np.asarray(beta_dist.ppf(0.025, alpha, beta_p), dtype=np.float64)
    hi = np.asarray(beta_dist.ppf(0.975, alpha, beta_p), dtype=np.float64)

    return pd.DataFrame(
        {
            "season": seasons.to_numpy(),
            "player_id": box["player_id"].to_numpy(dtype=np.int64),
            "fg3a_p": fg3a,
            "fg3m_p": fg3m,
            "min_fg3_p": box["min_fg3_p"].to_numpy(dtype=np.float64),
            "alpha": alpha,
            "beta": beta_p,
            "mean": mean,
            "median": median,
            "lo": lo,
            "hi": hi,
        }
    )


def _drift_pairs(
    post: pd.DataFrame,
    model: ThreePointModel,
    train_players: Collection[int],
    distances: pd.DataFrame,
) -> pd.DataFrame:
    """Training pairs ``s < t`` with ``fg3a_t >= 1``, each with its source Beta and distance."""
    train_set = frozenset(int(pid) for pid in train_players)
    rows = post.loc[
        post["player_id"].isin(train_set),
        ["season", "player_id", "fg3a_p", "fg3m_p", "alpha", "beta"],
    ].copy()
    rows["season"] = rows["season"].astype(str)
    src = rows.rename(columns={"season": "season_s", "alpha": "alpha_s", "beta": "beta_s"})
    tgt = rows.loc[rows["fg3a_p"] >= 1.0].rename(
        columns={"season": "season_t", "fg3a_p": "fg3a_t", "fg3m_p": "fg3m_t"}
    )
    pairs = src[["season_s", "player_id", "alpha_s", "beta_s"]].merge(
        tgt[["season_t", "player_id", "fg3a_t", "fg3m_t"]], on="player_id"
    )
    years = {s: season_start_year(s) for s in rows["season"].unique()}
    pairs = pairs.loc[pairs["season_s"].map(years) < pairs["season_t"].map(years)]
    if pairs.empty:
        raise ValueError("no pairs (s < t, fg3a_t >= 1) for the drift fit")

    long = pd.DataFrame(
        {
            "season_s": np.repeat(distances.index.astype(str).to_numpy(), len(distances.columns)),
            "season_t": np.tile(distances.columns.astype(str).to_numpy(), len(distances.index)),
            "distance": distances.to_numpy(dtype=np.float64).ravel(),
        }
    )
    pairs = pairs.merge(long, on=["season_s", "season_t"], how="left", validate="many_to_one")
    if pairs["distance"].isna().any():
        raise ValueError("distance table has no entry for a season pair in the drift fit")
    unknown = set(pairs["season_s"]) | set(pairs["season_t"])
    missing_a = sorted(unknown - set(model.a))
    if missing_a:
        raise ValueError(f"no intercept for season(s) in the drift fit: {missing_a}")
    return pairs


def _drift_nll(
    c: float,
    mu: FloatArray,
    var: FloatArray,
    shift: FloatArray,
    distance: FloatArray,
    k: FloatArray,
    n: FloatArray,
    nodes: FloatArray,
    weights: FloatArray,
    log_comb: FloatArray,
) -> float:
    """Negative log-likelihood of the pairs with logit(p_t) ~ N(mu + shift, var + c * D) (M5b).

    The normal integral over the target logit is a Gauss-Hermite sum with normalised weights,
    evaluated in log space on the pairs-by-nodes grid. ``log_comb`` restores the binomial
    coefficients so the value is a true negative log-likelihood.
    """
    scale = np.sqrt(var + c * distance)
    eta = (mu + shift)[:, None] + scale[:, None] * nodes[None, :]
    log_kernel = k[:, None] * eta - n[:, None] * np.logaddexp(0.0, eta)
    top = log_kernel.max(axis=1, keepdims=True)
    log_mix = top[:, 0] + np.log(np.exp(log_kernel - top) @ weights)
    return float(-(log_mix + log_comb).sum())


def fit_drift(
    post: pd.DataFrame,
    model: ThreePointModel,
    train_players: Collection[int],
    distances: pd.DataFrame,
) -> SkillDrift:
    """Fit ``c3`` by maximum likelihood on training pairs ``s < t`` with ``fg3a_t >= 1`` (M5b).

    The source logit is taken as normal with mean ``psi(alpha) - psi(beta)`` and variance
    ``psi1(alpha) + psi1(beta)``. Held-out players never enter. If the likelihood at 0 is at least
    as good as the best ``c3``, ``c3 = 0``. Raises ``RuntimeError`` if the search fails or ends at
    the upper edge, and ``ValueError`` if there are no pairs or the distances are incomplete.
    """
    pairs = _drift_pairs(post, model, train_players, distances)
    alpha = pairs["alpha_s"].to_numpy(dtype=np.float64)
    beta_p = pairs["beta_s"].to_numpy(dtype=np.float64)
    mu = np.asarray(digamma(alpha) - digamma(beta_p), dtype=np.float64)
    var = np.asarray(polygamma(1, alpha) + polygamma(1, beta_p), dtype=np.float64)
    shift = (pairs["season_t"].map(model.a) - pairs["season_s"].map(model.a)).to_numpy(np.float64)
    distance = pairs["distance"].to_numpy(dtype=np.float64)
    k = pairs["fg3m_t"].to_numpy(dtype=np.float64)
    n = pairs["fg3a_t"].to_numpy(dtype=np.float64)
    log_comb = np.asarray(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1), dtype=np.float64)

    nodes, weights = np.polynomial.hermite_e.hermegauss(_DRIFT_NODES)
    weights = weights / weights.sum()

    def nll(c: float) -> float:
        return _drift_nll(c, mu, var, shift, distance, k, n, nodes, weights, log_comb)

    nll_zero = nll(0.0)
    res = minimize_scalar(nll, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6})
    if not res.success:
        raise RuntimeError(f"fit_drift failed to converge: {res.message}")
    if float(res.x) > _DRIFT_EDGE:
        raise RuntimeError(f"fit_drift c3 = {res.x:.6f} is at the search edge")
    if float(res.fun) >= nll_zero:
        return SkillDrift(c=0.0, nll=nll_zero, nll_zero=nll_zero, n_pairs=len(pairs))
    return SkillDrift(c=float(res.x), nll=float(res.fun), nll_zero=nll_zero, n_pairs=len(pairs))


def translate_interval(
    median: float,
    lo: float,
    hi: float,
    a_source: float,
    a_target: float,
    drift_var: float,
) -> tuple[float, float, float]:
    """Translate a posterior ``(median, lo, hi)`` with skill drift of variance ``drift_var`` (M5b).

    On the logit scale the posterior half-widths are combined in quadrature with
    ``Z95 * sqrt(drift_var)``. With ``drift_var = 0`` the interval is the translated posterior
    interval, and the point is always ``translate_pct(median)``.
    """
    if drift_var < 0.0:
        raise ValueError(f"drift_var must be non-negative, got {drift_var}")
    shift = a_target - a_source
    point = float(translate_pct(median, a_source, a_target))
    m = float(logit(median)) + shift
    low = float(logit(lo)) + shift
    high = float(logit(hi)) + shift
    s = _Z95 * float(np.sqrt(drift_var))
    new_lo = float(expit(m - np.hypot(m - low, s)))
    new_hi = float(expit(m + np.hypot(high - m, s)))
    return point, new_lo, new_hi


def translate_pct(p: npt.ArrayLike, a_source: float, a_target: float) -> FloatArray:
    """Translate 3P skill probabilities from source to target season on the logit scale."""
    p_arr = np.asarray(p, dtype=np.float64)
    if a_target == a_source:
        return p_arr.copy()
    return np.asarray(expit(logit(p_arr) + (a_target - a_source)), dtype=np.float64)


def _bin_rate(rate: FloatArray) -> list[str]:
    labels: list[str] = []
    for r in rate:
        if r == 0.0:
            labels.append("0")
        elif r <= 1.0:
            labels.append("(0,1]")
        elif r <= 3.0:
            labels.append("(1,3]")
        elif r <= 6.0:
            labels.append("(3,6]")
        else:
            labels.append(">6")
    return labels


def width_tables(
    post: pd.DataFrame,
    train_players: Collection[int],
    eras: Mapping[str, int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build 95% posterior width summary tables by source 3PA/36 bin and by era (M5)."""
    train_set = frozenset(int(pid) for pid in train_players)
    sub = post[post["player_id"].isin(train_set) & (post["min_fg3_p"] > 0.0)].copy()

    seasons = sub["season"].astype(str)
    missing_eras = sorted(set(seasons.unique()) - set(eras.keys()))
    if missing_eras:
        raise ValueError(f"missing era mapping for season(s): {missing_eras}")

    rate = (
        36.0
        * sub["fg3a_p"].to_numpy(dtype=np.float64)
        / sub["min_fg3_p"].to_numpy(dtype=np.float64)
    )
    width = (sub["hi"] - sub["lo"]).to_numpy(dtype=np.float64)
    sub["rate_bin"] = _bin_rate(rate)
    sub["width"] = width
    sub["era_id"] = np.array([int(eras[s]) for s in seasons], dtype=np.int64)

    rate_rows: list[dict[str, object]] = []
    for label in _RATE_BIN_LABELS:
        vals = sub.loc[sub["rate_bin"] == label, "width"].to_numpy(dtype=np.float64)
        rate_rows.append(
            {
                "rate_bin": label,
                "n": len(vals),
                "mean_width": float(np.mean(vals)) if len(vals) > 0 else float("nan"),
                "median_width": float(np.median(vals)) if len(vals) > 0 else float("nan"),
            }
        )
    by_rate = pd.DataFrame(rate_rows)

    era_rows: list[dict[str, object]] = []
    for era_id in sorted(int(e) for e in sub["era_id"].unique()):
        vals = sub.loc[sub["era_id"] == era_id, "width"].to_numpy(dtype=np.float64)
        era_rows.append(
            {
                "era_id": era_id,
                "n": len(vals),
                "mean_width": float(np.mean(vals)),
            }
        )
    by_era = pd.DataFrame(era_rows, columns=["era_id", "n", "mean_width"])
    return by_rate, by_era


def _translate_rows(p: FloatArray, a_source: FloatArray, a_target: FloatArray) -> FloatArray:
    """Row-wise ``translate_pct``: each row has its own source and target intercepts.

    Equal intercepts return ``p`` unchanged, as ``translate_pct`` does, because
    ``expit(logit(p))`` is not bit-identical to ``p``.
    """
    shift = a_target - a_source
    return np.asarray(np.where(shift == 0.0, p, expit(logit(p) + shift)), dtype=np.float64)


def _raise_first_bad_pair(
    pairs: pd.DataFrame,
    fallback: npt.NDArray[np.bool_],
    league_fg3_pct: pd.Series,
    distances: pd.DataFrame,
) -> None:
    """Raise the error a pair-by-pair walk would hit first, if any pair is bad.

    Pairs are in walk order. Within one pair the checks run in walk order too: league value,
    then distance row, then distance column.
    """
    season_s = pairs["season_s"]
    season_t = pairs["season_t"]
    in_league = season_s.isin(league_fg3_pct.index).to_numpy()
    league_vals = league_fg3_pct.reindex(season_s).to_numpy(dtype=np.float64)
    league_missing = fallback & ~in_league
    league_nonfinite = fallback & in_league & ~np.isfinite(league_vals)
    row_missing = ~season_s.isin(distances.index).to_numpy()
    col_missing = ~season_t.isin(distances.columns).to_numpy()
    bad = league_missing | league_nonfinite | row_missing | col_missing
    if not bad.any():
        return
    i = int(np.argmax(bad))
    if league_missing[i]:
        raise ValueError(f"missing league fg3_pct for fallback season {season_s.iloc[i]!r}")
    if league_nonfinite[i]:
        raise ValueError(f"non-finite league fg3_pct for season {season_s.iloc[i]!r}")
    if row_missing[i]:
        raise KeyError(season_s.iloc[i])
    raise KeyError(season_t.iloc[i])


def _build_pairs(
    post_m: pd.DataFrame,
    model: ThreePointModel,
    ablation: ThreePointModel,
    league_fg3_pct: pd.Series,
    distances: pd.DataFrame,
) -> pd.DataFrame:
    """Pair each player's earlier season with a later season from another era, with predictions.

    ``posterior`` has already checked that every season is in both models, so the intercept
    lookups cannot miss. Rows come back in walk order (player, source start year, target start
    year), which is the order errors are reported in.
    """
    pairs = post_m.merge(post_m, on="player_id", suffixes=("_s", "_t"))
    keep = (
        (pairs["start_year_s"] < pairs["start_year_t"])
        & (pairs["era_id_s"] != pairs["era_id_t"])
        # "Not below one" keeps a NaN target so that the whole-number check rejects it later.
        & ~(pairs["fg3a_p_t"] < 1.0)
    )
    pairs = pairs.loc[keep].sort_values(["player_id", "start_year_s", "start_year_t"])
    pairs = pairs.reset_index(drop=True)
    if pairs.empty:
        return pairs

    season_s = pairs["season_s"]
    season_t = pairs["season_t"]
    fg3a_s = pairs["fg3a_p_s"].to_numpy(dtype=np.float64)
    fg3m_s = pairs["fg3m_p_s"].to_numpy(dtype=np.float64)
    fg3a_t = pairs["fg3a_p_t"].to_numpy(dtype=np.float64)
    fg3m_t = pairs["fg3m_p_t"].to_numpy(dtype=np.float64)
    fallback = fg3a_s == 0.0
    _raise_first_bad_pair(pairs, fallback, league_fg3_pct, distances)

    # Divide only where fg3a_s > 0 so the fallback rows do not produce 0/0 warnings.
    b1_rate = fg3m_s / np.where(fallback, 1.0, fg3a_s)
    league_vals = league_fg3_pct.reindex(season_s).to_numpy(dtype=np.float64)
    a_s = np.asarray(season_s.map(model.a), dtype=np.float64)
    a_t = np.asarray(season_t.map(model.a), dtype=np.float64)
    abl_s = np.asarray(season_s.map(ablation.a), dtype=np.float64)
    abl_t = np.asarray(season_t.map(ablation.a), dtype=np.float64)
    row = distances.index.get_indexer(pd.Index(season_s))
    col = distances.columns.get_indexer(pd.Index(season_t))

    return pd.DataFrame(
        {
            "player_id": pairs["player_id"].to_numpy(dtype=np.int64),
            "season_s": season_s.to_numpy(),
            "season_t": season_t.to_numpy(),
            "era_s": pairs["era_id_s"].to_numpy(dtype=np.int64),
            "era_t": pairs["era_id_t"].to_numpy(dtype=np.int64),
            "distance": distances.to_numpy(dtype=np.float64)[row, col],
            "fg3a_s": fg3a_s,
            "fg3m_s": fg3m_s,
            "fg3a_t": fg3a_t,
            "fg3m_t": fg3m_t,
            "y": fg3m_t / fg3a_t,
            "pred_model": _translate_rows(pairs["median_s"].to_numpy(dtype=np.float64), a_s, a_t),
            "pred_ablation": _translate_rows(
                pairs["ablation_median_s"].to_numpy(dtype=np.float64), abl_s, abl_t
            ),
            "pred_b1": np.where(fallback, league_vals, b1_rate),
            "b1_fallback": fallback,
            "alpha": pairs["alpha_s"].to_numpy(dtype=np.float64),
            "beta": pairs["beta_s"].to_numpy(dtype=np.float64),
            "model_a_s": a_s,
            "model_a_t": a_t,
        }
    )


def backtest_units(
    box: pd.DataFrame,
    ft_prior: Mapping[str, tuple[float, float]],
    model: ThreePointModel,
    ablation: ThreePointModel,
    heldout: Collection[int],
    eras: Mapping[str, int],
    league_fg3_pct: pd.Series,
    drift: SkillDrift,
    distances: pd.DataFrame,
    *,
    seed: int = SEED,
    n_draws: int = 4000,
) -> pd.DataFrame:
    """Build held-out cross-era 3-point back-test pairs with predictive 95% intervals (M5, M5b).

    Each draw is Beta, then a standard normal scaled by ``sqrt(c3 * D)`` on the logit scale, then
    a binomial. Draw order per unit: beta, standard normal, binomial.
    """
    if n_draws < 1:
        raise ValueError(f"n_draws must be >= 1, got {n_draws}")

    heldout_set = frozenset(int(pid) for pid in heldout)
    h_box = box[box["player_id"].isin(heldout_set)].copy()
    if h_box.empty:
        return pd.DataFrame(columns=list(_BACKTEST_COLUMNS))

    seasons_present = sorted(str(s) for s in h_box["season"].unique())
    missing_eras = sorted(set(seasons_present) - set(eras.keys()))
    if missing_eras:
        raise ValueError(f"missing era mapping for season(s): {missing_eras}")

    post_m = posterior(h_box, ft_prior, model)
    post_a = posterior(h_box, ft_prior, ablation)
    # Align ablation median alongside main posterior (same row order as h_box).
    post_m = post_m.copy()
    post_m["ablation_median"] = post_a["median"].to_numpy(dtype=np.float64)
    post_m["era_id"] = np.array([int(eras[str(s)]) for s in post_m["season"]], dtype=np.int64)
    post_m["start_year"] = np.array(
        [season_start_year(str(s)) for s in post_m["season"]], dtype=np.int64
    )

    pairs = _build_pairs(post_m, model, ablation, league_fg3_pct, distances)
    if pairs.empty:
        return pd.DataFrame(columns=list(_BACKTEST_COLUMNS))

    # Exact draw order required by M5: sort by (player_id, season_s, season_t) before sampling.
    # The saved intervals depend on it, so keep one beta, standard normal and binomial call per
    # pair, in that order.
    pairs = pairs.sort_values(["player_id", "season_s", "season_t"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    lo: list[float] = []
    hi: list[float] = []
    for alpha, beta_p, a_src, a_tgt, dist, fg3a_t in zip(
        pairs["alpha"].tolist(),
        pairs["beta"].tolist(),
        pairs["model_a_s"].tolist(),
        pairs["model_a_t"].tolist(),
        pairs["distance"].tolist(),
        pairs["fg3a_t"].tolist(),
        strict=True,
    ):
        if fg3a_t != int(fg3a_t):
            raise ValueError(f"fg3a_t must be a whole number, got {fg3a_t}")
        n_t = int(fg3a_t)
        p_draws = rng.beta(alpha, beta_p, size=n_draws)
        z_draws = rng.standard_normal(size=n_draws)
        logit_t = logit(translate_pct(p_draws, a_src, a_tgt))
        p_t = expit(logit_t + np.sqrt(drift.c * dist) * z_draws)
        k_draws = rng.binomial(n_t, p_t)
        q_lo, q_hi = np.quantile(k_draws / n_t, [0.025, 0.975])
        lo.append(float(q_lo))
        hi.append(float(q_hi))

    pairs["lo"] = lo
    pairs["hi"] = hi
    return pairs[list(_BACKTEST_COLUMNS)]
