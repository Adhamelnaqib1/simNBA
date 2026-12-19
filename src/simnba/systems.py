"""Offensive and defensive team-system models: fit, select, map across tiers, assign segments.

Each (tier, side) is its own Gaussian mixture over the principal-component scores (PCA with
Minka's MLE for the dimension) of within-season rank-normal team features, fitted on training
team-seasons only (weight 1 each): with ~300 training rows and 20+ features, mixtures in the raw
space are not identifiable (plan M5 amendment A). Held-out seasons are scored and assigned, never
fitted; held-out log-likelihoods are reported in the original space (scores plus residual term).
Coach segments are assigned with the fitted model of their tier, never used to fit it.
When the ``full`` tier is fitted, each lower tier is mapped onto it by soft co-assignment on
training team-seasons defined in both, so older seasons can be read in modern cluster terms.
"""

from __future__ import annotations

import json
import subprocess
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.decomposition import PCA

from simnba.clustering import (
    CovType,
    FloatArr,
    SeasonRankNormal,
    WeightedGMM,
    map_clusters,
    row_entropy_bits,
    save_model,
    select_model,
    split_half_ari,
)
from simnba.config import FIRST_SEASON, season_start_year
from simnba.team_features import (
    SYSTEM_FEATURES,
    SYSTEM_TIER_FIRST_SEASON,
    Side,
    SystemTier,
    fit_possession_coef,
    team_features,
)

_SIDES: tuple[Side, ...] = ("O", "D")
_TIER_ORDER: tuple[SystemTier, ...] = ("box", "pbp", "full")
_META_COLUMNS = (
    "season",
    "team_id",
    "team_abbreviation",
    "segment",
    "coach",
    "n_games",
    "n_games_no_pbp",
)
_UNIT_KEY = ["season", "team_id", "side", "tier"]
_WEIGHT = "_w"
_TRANSFORM_NOTE = (
    "SeasonRankNormal per season, fitted on all defined team-season rows of the tier "
    "(held-out seasons are their own reference); coach segments are placed on that ECDF"
)


@dataclass(frozen=True)
class FitConfig:
    """Model-selection grid and EM settings; the seed is recorded with every fitted model."""

    ks: tuple[int, ...] = tuple(range(1, 16))
    cov_types: tuple[CovType, ...] = ("full", "tied", "diag")
    n_init: int = 10
    max_iter: int = 500
    seed: int = 42
    n_permutations: int = 200  # Horn's parallel analysis


@dataclass
class SideTierSystems:
    """One fitted (tier, side) model with its diagnostics, held-out scores and centroids.

    ``model`` is the mixture on the PCA scores (``pca`` was fitted on training rows only);
    ``baseline`` is K=1 full on the transformed features, ``pca_baseline`` K=1 full on the scores.
    ``heldout_loglik`` has one row per held-out season plus ``pooled`` (columns season, n_units,
    model, baseline, pca_baseline, diff, diff_pca: mean log density in the original space of the
    selected model, the K=1 full baseline and the K=1 full PCA Gaussian; diffs are model minus
    each baseline; ``se_diff`` and ``se_diff_pca`` are paired standard errors of the per-unit
    differences, which treat units as independent. That is approximate here: within-season
    ranking couples teams and teams play each other).
    ``grid``, ``top3``, BIC and ICL are on the PCA scores and exclude the constant residual term
    and the PCA's own parameters, so they cannot be compared with ``heldout_loglik``, which is in
    the original space. When K=1 the model is the PCA Gaussian by construction (the scores'
    sample covariance is diagonal), so ``diff_pca`` is set to 0.
    ``pa_axes`` is the number of style axes kept by Horn's parallel analysis (at most the PCA's q):
    the leading eigenvalues of the training covariance that exceed the 95th percentile of the
    same-rank eigenvalue over column-permuted copies (``pa_eigenvalues``, ``pa_null_q95``;
    ``pa_null_mean`` is for reporting).
    ``mapping`` (source cluster x full-tier cluster) is set only for tiers below ``full`` when
    ``full`` is fitted. ``centroids.n_units`` is the hard-assigned training count.
    """

    tier: SystemTier
    side: Side
    features: tuple[str, ...]
    train_seasons: tuple[str, ...]
    heldout_seasons: tuple[str, ...]
    model: WeightedGMM
    baseline: WeightedGMM
    pca: PCA
    pca_baseline: WeightedGMM
    pa_axes: int
    pa_eigenvalues: NDArray[np.float64]
    pa_null_mean: NDArray[np.float64]
    pa_null_q95: NDArray[np.float64]
    grid: pd.DataFrame
    top3: pd.DataFrame
    heldout_loglik: pd.DataFrame
    split_half_ari: float
    mapping: NDArray[np.float64] | None
    source_mass: NDArray[np.float64] | None
    mapping_entropy_bits: NDArray[np.float64] | None
    centroids: pd.DataFrame
    n_units: int
    n_undefined: int
    warnings: list[str]
    n_unassigned_no_reference: int = 0


@dataclass
class SystemResult:
    """All fitted models plus one assignment table (team-seasons and coach segments)."""

    models: dict[tuple[SystemTier, Side], SideTierSystems]
    assignments: pd.DataFrame
    possession_coef: float
    config: FitConfig


@dataclass
class _SideFit:
    """A fitted model with what is needed afterwards to assign and map."""

    systems: SideTierSystems
    rank: SeasonRankNormal
    units: pd.DataFrame  # defined team-season rows, RangeIndex
    gamma: FloatArr  # posteriors of every unit
    scores: FloatArr  # PCA scores of every unit
    is_train: NDArray[np.bool_]


# ------------------------------------------------------------------ fitting


def _check_frame(frame: pd.DataFrame, tier: SystemTier, side: Side, what: str) -> None:
    features = SYSTEM_FEATURES[(tier, side)]
    missing = [c for c in ("season", "team_id", "defined", *features) if c not in frame.columns]
    if missing:
        raise ValueError(f"{what} for ({tier}, {side}) is missing columns {missing}")


def _project(pca: PCA, x: FloatArr) -> FloatArr:
    """Scores s = (x - m) W with the fitted (training) PCA."""
    return np.asarray(pca.transform(x), dtype=float)


def _fit_pca(x_train: FloatArr, tier: SystemTier, side: Side) -> PCA:
    """Minka-MLE PCA on training rows, validated and sign-fixed.

    Each component is flipped so its largest-|loading| feature is positive (determinism only:
    every likelihood is invariant to the flip). A model with no components, or with zero noise
    variance while dropping dimensions, has no defined residual density and is rejected.
    """
    try:
        pca = PCA(n_components="mle", svd_solver="full").fit(x_train)
    except ValueError as exc:  # e.g. fewer training rows than features
        raise ValueError(f"PCA(mle) failed for ({tier}, {side}): {exc}") from exc
    q = int(pca.n_components_)
    if q == 0:
        raise ValueError(
            f"PCA(mle) for ({tier}, {side}) kept no components: "
            "the training features have no variance"
        )
    # The tolerance is numpy.linalg.matrix_rank's floating-point rank tolerance, not a modelling
    # threshold: below it the dropped eigenvalues are round-off, so sigma^2 is numerically zero.
    rank_tol = pca.explained_variance_[0] * max(x_train.shape) * np.finfo(float).eps
    if q < x_train.shape[1] and pca.noise_variance_ <= rank_tol:
        raise ValueError(
            f"PCA(mle) for ({tier}, {side}) has zero noise variance: the training features lie "
            f"in a {q}-dimensional subspace to numerical precision, so the residual density is "
            "undefined"
        )
    # sklearn's svd_flip already uses this convention; the explicit flip pins it across versions
    comps = pca.components_
    pca.components_ = comps * np.sign(comps[np.arange(q), np.abs(comps).argmax(axis=1)])[:, None]
    return pca


def _parallel_analysis(
    x: FloatArr, label: str, seed: int, n_perm: int
) -> tuple[FloatArr, FloatArr, FloatArr, int]:
    """Horn's parallel analysis with Glorfeld's 95th-percentile null.

    Returns the eigenvalues, the null mean (reporting), the null 95th percentile and the axes
    that beat the percentile.

    ``x`` has independent column permutations as its null. The count is of leading eigenvalues,
    consecutively from the first, exceeding the null 95th percentile of the same rank. The
    generator is seeded from ``seed`` and ``label`` (side/tier), so it is deterministic and
    distinct per model.
    """

    def eigenvalues(a: FloatArr) -> FloatArr:
        return np.asarray(np.linalg.eigvalsh(np.atleast_2d(np.cov(a, rowvar=False)))[::-1])

    if n_perm < 1:
        raise ValueError(f"n_permutations must be >= 1, got {n_perm}")
    rng = np.random.default_rng((seed, zlib.crc32(label.encode())))
    null = np.stack([eigenvalues(rng.permuted(x, axis=0)) for _ in range(n_perm)])
    eig, null_mean = eigenvalues(x), null.mean(axis=0)
    null_q95 = np.quantile(null, 0.95, axis=0)
    beaten = eig > null_q95
    return eig, null_mean, null_q95, int(len(beaten) if beaten.all() else np.argmin(beaten))


def _residual_loglik(x: FloatArr, pca: PCA) -> FloatArr:
    """Per-row log density of the part of ``x`` outside the PCA subspace.

    The generative model is x = m + W s + e with e ~ N(0, sigma^2 I) in the orthogonal complement
    of W, so log p(x) = log p_GMM(s) + this term; it is the same for every K and covariance type.
    It is 0 when no dimension is dropped.
    """
    d, q = x.shape[1], int(pca.n_components_)
    if q == d:
        return np.zeros(len(x))
    sigma2 = float(pca.noise_variance_)
    centred = x - pca.mean_
    resid = centred - (centred @ pca.components_.T) @ pca.components_
    sq = np.sum(resid**2, axis=1)
    return np.asarray(-0.5 * (d - q) * np.log(2.0 * np.pi * sigma2) - sq / (2.0 * sigma2))


def _top3(
    grid: pd.DataFrame, x: FloatArr, w: FloatArr, seasons: Sequence[str], seed: int
) -> tuple[pd.DataFrame, list[str]]:
    """Best three configurations by BIC with delta BIC, ICL and split-half ARI.

    ``x`` are the training scores. The split-half refits the mixture on each half but not the PCA
    (it stays the full-training-set subspace), so the ARI measures the stability of the mixture.
    """
    top = grid[np.isfinite(grid["bic"])].head(3).copy()
    top["delta_bic"] = top["bic"] - top["bic"].iloc[0]
    notes: list[str] = []
    aris: list[float] = []
    for k, cov in zip(top["k"], top["cov_type"], strict=True):
        try:
            aris.append(split_half_ari(x, w, seasons, int(k), cov, seed))
        except ValueError as exc:  # one parity half empty, or every start singular
            aris.append(float("nan"))
            notes.append(f"split-half ARI unavailable for k={k} {cov}: {exc}")
    top["split_half_ari"] = aris
    cols = ["k", "cov_type", "bic", "delta_bic", "icl", "loglik", "n_params", "converged"]
    return top[[*cols, "split_half_ari"]].reset_index(drop=True), notes


def _paired_se(per_unit: FloatArr) -> float:
    """Standard error of the mean of per-unit differences; NaN below two units."""
    n = len(per_unit)
    return float(np.std(per_unit, ddof=1) / np.sqrt(n)) if n >= 2 else float("nan")


def _heldout_table(
    model: WeightedGMM,
    baseline: WeightedGMM,
    pca_baseline: WeightedGMM,
    pca: PCA,
    units: pd.DataFrame,
    x: FloatArr,
    seasons: Sequence[str],
) -> pd.DataFrame:
    """Mean original-space log density per held-out season and pooled, all weights 1.

    The mixtures live on the scores, so their density in the original space adds the residual
    term; the K=1 full baseline on ``x`` already is a density in that space. ``se_diff`` and
    ``se_diff_pca`` are std(per-unit difference, ddof=1) / sqrt(n). They treat units as
    independent, which is approximate: within-season ranking couples teams, and teams play each
    other. A K=1 model is the PCA Gaussian by construction, so ``diff_pca`` and its SE are 0.
    """
    s = _project(pca, x)
    resid = _residual_loglik(x, pca)
    log_model = model.score_samples(s) + resid
    log_pca = pca_baseline.score_samples(s) + resid
    log_base = baseline.score_samples(x)
    by_construction = model.k == 1
    rows: list[dict[str, object]] = []
    held = units["season"].isin(seasons).to_numpy()
    groups = [(season, (units["season"] == season).to_numpy()) for season in seasons]
    groups.append(("pooled", held))
    for name, mask in groups:
        if not mask.any():
            continue
        unit_diff_pca = np.zeros(int(mask.sum())) if by_construction else None
        rows.append(
            {
                "season": name,
                "n_units": int(mask.sum()),
                "model": float(log_model[mask].mean()),
                "baseline": float(log_base[mask].mean()),
                "pca_baseline": float(log_pca[mask].mean()),
                "se_diff": _paired_se(log_model[mask] - log_base[mask]),
                "se_diff_pca": _paired_se(
                    unit_diff_pca if unit_diff_pca is not None else log_model[mask] - log_pca[mask]
                ),
            }
        )
    cols = ["season", "n_units", "model", "baseline", "pca_baseline", "se_diff", "se_diff_pca"]
    table = pd.DataFrame(rows, columns=cols)
    table["diff"] = table["model"] - table["baseline"]
    table["diff_pca"] = 0.0 if by_construction else table["model"] - table["pca_baseline"]
    return table[[*cols[:5], "diff", "diff_pca", "se_diff", "se_diff_pca"]]


def _centroids(
    tier: SystemTier,
    side: Side,
    features: Sequence[str],
    model: WeightedGMM,
    pca: PCA,
    raw: FloatArr,
    gamma: FloatArr,
) -> pd.DataFrame:
    """Per-cluster feature means. ``raw_mean`` is the posterior-weighted mean of the M5 features.

    ``z_mean`` is the model's component mean in the transformed feature space, m + W mu_c, not
    an empirical mean of the transformed values as in roles.py: the mixture lives on the PCA
    scores, so its parameter is mu_c and the feature-space mean follows from the subspace model.
    """
    mass = gamma.sum(axis=0)
    hard = np.bincount(gamma.argmax(axis=1), minlength=model.k)
    raw_means = (gamma.T @ raw) / mass[:, None]
    # component means back in the transformed feature space: m + W mu_c
    z_means = pca.mean_ + model.means_ @ pca.components_
    rows = [
        {
            "tier": tier,
            "side": side,
            "cluster": c,
            "feature": f,
            "raw_mean": float(raw_means[c, j]),
            "z_mean": float(z_means[c, j]),
            "share": float(mass[c] / len(gamma)),
            "n_units": int(hard[c]),
        }
        for c in range(model.k)
        for j, f in enumerate(features)
    ]
    return pd.DataFrame(rows)


def _fit_side_tier(
    frame: pd.DataFrame,
    tier: SystemTier,
    side: Side,
    train: Sequence[str],
    heldout: Sequence[str],
    config: FitConfig,
) -> _SideFit:
    _check_frame(frame, tier, side, "frame")
    features = SYSTEM_FEATURES[(tier, side)]
    kept = frame[frame["season"].isin([*train, *heldout])]
    n_undefined = int((~kept["defined"].astype(bool)).sum())
    units = kept[kept["defined"].astype(bool)].reset_index(drop=True)
    if units.duplicated(["season", "team_id"]).any():
        raise ValueError(f"frame for ({tier}, {side}) has more than one row per team-season")
    units[_WEIGHT] = 1.0
    is_train = units["season"].isin(train).to_numpy()
    if not is_train.any():
        raise ValueError(f"no defined training team-seasons for ({tier}, {side})")

    rank = SeasonRankNormal(config.seed).fit(units, list(features), _WEIGHT)
    x = rank.transform(units)[list(features)].to_numpy(dtype=float)
    x_train, w_train = x[is_train], np.ones(int(is_train.sum()))

    # Minka's MLE picks q from the training rows only; held-out rows are only projected.
    pca = _fit_pca(x_train, tier, side)
    q = int(pca.n_components_)
    pa_eig, pa_null, pa_q95, pa_raw = _parallel_analysis(
        x_train, f"{side}/{tier}", config.seed, config.n_permutations
    )
    pa_axes = min(pa_raw, q)
    s_all = _project(pca, x)
    s_train = s_all[is_train]

    model, grid = select_model(
        s_train, w_train, config.ks, config.cov_types, config.seed, config.n_init, config.max_iter
    )
    baseline = WeightedGMM(
        1, "full", seed=config.seed, n_init=config.n_init, max_iter=config.max_iter
    ).fit(x_train, w_train)
    pca_baseline = WeightedGMM(
        1, "full", seed=config.seed, n_init=config.n_init, max_iter=config.max_iter
    ).fit(s_train, w_train)
    top3, notes = _top3(grid, s_train, w_train, units["season"][is_train].tolist(), config.seed)

    warnings = list(notes)
    if pa_raw > q:
        warnings.append(
            f"{side}/{tier}: parallel analysis keeps {pa_raw} axes, more than the PCA's q={q}; "
            f"using {q}"
        )
    if pa_axes == 0:
        warnings.append(
            f"{side}/{tier}: parallel analysis finds no style axis above the permutation null"
        )
    for name, m in (
        ("selected model", model),
        ("baseline", baseline),
        ("PCA-Gaussian baseline", pca_baseline),
    ):
        if not m.converged_:
            warnings.append(f"{name} did not converge in {m.max_iter} iterations")
        if m.n_failed_starts_:
            warnings.append(f"{name}: {m.n_failed_starts_} starts failed (singular covariance)")

    heldout_loglik = _heldout_table(model, baseline, pca_baseline, pca, units, x, heldout)
    for _, row in heldout_loglik[heldout_loglik["diff"] < 0].iterrows():
        warnings.append(
            f"{side}/{tier}: chosen model loses to the 1-Gaussian baseline on held-out "
            f"{row['season']} (diff {row['diff']:.3g}, se {row['se_diff']:.3g})"
        )
    if model.k == 1:
        warnings.append(
            f"{side}/{tier}: chosen model is the PCA Gaussian (K=1); diff_pca is 0 by construction"
        )
    else:
        for _, row in heldout_loglik[heldout_loglik["diff_pca"] < 0].iterrows():
            warnings.append(
                f"{side}/{tier}: chosen model loses to the PCA-Gaussian baseline on held-out "
                f"{row['season']} (diff {row['diff_pca']:.3g}, se {row['se_diff_pca']:.3g})"
            )

    gamma = model.predict_proba(s_all)
    seasons_used = units["season"]
    fitted = SideTierSystems(
        tier=tier,
        side=side,
        features=features,
        # only seasons with defined rows in this tier, not the caller's global lists
        train_seasons=tuple(sorted(set(seasons_used[is_train]))),
        heldout_seasons=tuple(sorted(set(seasons_used[~is_train]))),
        model=model,
        baseline=baseline,
        pca=pca,
        pca_baseline=pca_baseline,
        pa_axes=pa_axes,
        pa_eigenvalues=pa_eig,
        pa_null_mean=pa_null,
        pa_null_q95=pa_q95,
        grid=grid,
        top3=top3,
        heldout_loglik=heldout_loglik,
        split_half_ari=float(top3["split_half_ari"].iloc[0]),
        mapping=None,
        source_mass=None,
        mapping_entropy_bits=None,
        centroids=_centroids(
            tier,
            side,
            features,
            model,
            pca,
            units[list(features)].to_numpy(dtype=float)[is_train],
            gamma[is_train],
        ),
        n_units=len(units),
        n_undefined=n_undefined,
        warnings=warnings,
    )
    return _SideFit(fitted, rank, units, gamma, s_all, is_train)


def _map_to_full(low: _SideFit, full: _SideFit) -> None:
    """Fill ``low.systems`` mapping fields from training team-seasons defined in both tiers."""
    keys = ["season", "team_id"]
    a = low.units.loc[low.is_train, keys].assign(ia=np.flatnonzero(low.is_train))
    b = full.units.loc[full.is_train, keys].assign(ib=np.flatnonzero(full.is_train))
    both = a.merge(b, on=keys)
    if both.empty:
        raise ValueError(
            f"no training team-seasons are defined in both {low.systems.tier!r} and 'full' "
            f"({low.systems.side})"
        )
    m, mass = map_clusters(
        low.gamma[both["ia"].to_numpy()], full.gamma[both["ib"].to_numpy()], np.ones(len(both))
    )
    low.systems.mapping = m
    low.systems.source_mass = mass
    low.systems.mapping_entropy_bits = row_entropy_bits(m)


# ------------------------------------------------------------------ assignment


def _assignment_rows(
    meta: pd.DataFrame,
    gamma: FloatArr,
    axes: FloatArr,
    tier: SystemTier,
    side: Side,
    unit: str,
) -> pd.DataFrame:
    out = meta[[c for c in _META_COLUMNS if c in meta.columns]].reset_index(drop=True)
    out.insert(3, "side", side)
    out.insert(4, "tier", tier)
    out.insert(5, "unit", unit)
    out["cluster"] = gamma.argmax(axis=1)
    out["max_post"] = gamma.max(axis=1)
    p = pd.DataFrame(gamma, columns=[f"p_{j}" for j in range(gamma.shape[1])])
    # axis columns beyond this model's pa_axes are NaN once rows of other models are stacked
    a = pd.DataFrame(axes, columns=[f"axis_{j + 1}" for j in range(axes.shape[1])])
    return pd.concat([out, p, a], axis=1)


def _modern(gamma: FloatArr, fit: _SideFit, full: _SideFit | None) -> pd.DataFrame | None:
    """Posteriors in full-tier cluster terms: identity for ``full``, ``gamma @ M`` below it."""
    if full is None:
        return None
    mapped = gamma if fit.systems.tier == "full" else gamma @ _required(fit.systems.mapping)
    return pd.DataFrame(mapped, columns=[f"modern_p_{j}" for j in range(mapped.shape[1])])


def _required(m: NDArray[np.float64] | None) -> NDArray[np.float64]:
    if m is None:
        raise ValueError("mapping missing although the full tier is fitted")
    return m


def _segment_assignments(
    fit: _SideFit, seg: pd.DataFrame, full: _SideFit | None
) -> tuple[pd.DataFrame, int, list[str]]:
    """Assign coach-segment rows with the tier's fitted model.

    Returns the rows, the undefined count and the season of each defined segment that could not
    be assigned: the transform needs the season's within-season reference, which exists only for
    seasons with fitted team-season units.
    """
    tier, side = fit.systems.tier, fit.systems.side
    if tier == "full":
        raise ValueError("segment units are not available for the 'full' tier")
    _check_frame(seg, tier, side, "segment frame")
    defined = seg["defined"].astype(bool)
    no_reference = defined & ~seg["season"].isin(set(fit.units["season"]))
    kept = seg[defined & ~no_reference].copy()
    # Labels must not collide with the team-season frame's: the transform treats a row with a
    # known label and equal value as a reference row.
    kept.index = pd.RangeIndex(len(kept)) + len(fit.units)
    features = list(fit.systems.features)
    x = fit.rank.transform(kept)[features].to_numpy(dtype=float)
    scores = _project(fit.systems.pca, x)
    gamma = fit.systems.model.predict_proba(scores)
    rows = _assignment_rows(kept, gamma, scores[:, : fit.systems.pa_axes], tier, side, "segment")
    modern = _modern(gamma, fit, full)
    if modern is not None:
        rows = pd.concat([rows, modern], axis=1)
    return rows, int((~defined).sum()), [str(v) for v in seg.loc[no_reference, "season"]]


def _system_change(segment_rows: pd.DataFrame) -> pd.DataFrame:
    """True per (season, team_id, side, tier) with 2+ segments whose hard labels differ."""
    g = segment_rows.groupby(_UNIT_KEY)["cluster"]
    flag = ((g.size() >= 2) & (g.nunique() > 1)).rename("system_change")
    return flag.reset_index()


def _assemble(
    fits: dict[tuple[SystemTier, Side], _SideFit], segment_rows: list[pd.DataFrame]
) -> pd.DataFrame:
    parts = []
    for (tier, side), fit in fits.items():
        full = fits.get(("full", side))
        axes = fit.scores[:, : fit.systems.pa_axes]
        rows = _assignment_rows(fit.units, fit.gamma, axes, tier, side, "team_season")
        modern = _modern(fit.gamma, fit, full)
        parts.append(rows if modern is None else pd.concat([rows, modern], axis=1))
    parts.extend(segment_rows)
    out = pd.concat(parts, ignore_index=True)
    if segment_rows:
        change = _system_change(pd.concat(segment_rows, ignore_index=True))
        out = out.merge(change, on=_UNIT_KEY, how="left")
        out["system_change"] = out["system_change"].fillna(False).astype(bool)
    else:
        out["system_change"] = False
    if "n_games_no_pbp" in out.columns:
        out["n_games_no_pbp"] = out["n_games_no_pbp"].astype("Int64")
    lead = [c for c in (*_META_COLUMNS[:3], "side", "tier", "unit", *_META_COLUMNS[3:]) if c in out]
    rest = [c for c in out.columns if c not in lead]
    return out[[*lead, *rest]]


def fit_systems_from_frames(
    frames: Mapping[tuple[SystemTier, Side], pd.DataFrame],
    *,
    train: Sequence[str],
    heldout: Sequence[str],
    possession_coef: float,
    segment_frames: Mapping[tuple[SystemTier, Side], pd.DataFrame] | None = None,
    config: FitConfig = FitConfig(),
) -> SystemResult:
    """Fit every (tier, side) in ``frames`` on ``train`` seasons only and assign all units.

    ``frames`` hold team-season rows as :func:`team_features` returns them; rows with
    ``defined == False`` are excluded and counted. ``segment_frames`` (box and pbp tiers only) are
    assigned with the fitted models and never used to fit them. Mapping to ``full`` happens only
    when ``full`` is among the frames.
    """
    if not train:
        raise ValueError("train seasons must not be empty")
    if set(train) & set(heldout):
        raise ValueError("train and heldout seasons overlap")
    if not frames:
        raise ValueError("frames must not be empty")
    fits = {
        key: _fit_side_tier(frames[key], key[0], key[1], train, heldout, config)
        for key in sorted(frames, key=lambda k: (_TIER_ORDER.index(k[0]), k[1]))
    }
    for side in _SIDES:
        full = fits.get(("full", side))
        if full is None:
            continue
        for tier in ("box", "pbp"):
            low = fits.get((tier, side))
            if low is not None:
                _map_to_full(low, full)
    segment_rows: list[pd.DataFrame] = []
    for key, seg in (segment_frames or {}).items():
        if key not in fits:
            raise ValueError(f"segment frame for {key} has no fitted model")
        rows, n_undefined, no_reference = _segment_assignments(
            fits[key], seg, fits.get(("full", key[1]))
        )
        systems = fits[key].systems
        if n_undefined:
            systems.warnings.append(
                f"{n_undefined} coach segments with undefined features were not assigned"
            )
        if no_reference:
            systems.n_unassigned_no_reference = len(no_reference)
            systems.warnings.append(
                f"{key[1]}/{key[0]}: {len(no_reference)} defined segments in seasons "
                f"{sorted(set(no_reference))} not assigned "
                "(no fitted team-season for the within-season reference)"
            )
        segment_rows.append(rows)
    return SystemResult(
        {key: fit.systems for key, fit in fits.items()},
        _assemble(fits, segment_rows),
        possession_coef,
        config,
    )


def fit_systems(
    con: duckdb.DuckDBPyConnection,
    *,
    train: Sequence[str],
    heldout: Sequence[str],
    tiers: Sequence[SystemTier] = ("box", "pbp", "full"),
    segments: pd.DataFrame | None = None,
    config: FitConfig = FitConfig(),
) -> SystemResult:
    """Build features for the requested tiers from DuckDB and fit them (see the frames variant).

    The possession coefficient is fitted once on the training seasons from the first box season
    (1996-97) on. Each tier uses the seasons of ``train`` and ``heldout`` it exists for.
    Segments (``coach_segments`` layout) are built for the box and pbp tiers among ``tiers``.
    """
    if not tiers:
        raise ValueError("tiers must not be empty")
    unknown = [t for t in tiers if t not in SYSTEM_TIER_FIRST_SEASON]
    if unknown:
        raise ValueError(f"unknown tiers {unknown}; expected {list(SYSTEM_TIER_FIRST_SEASON)}")
    box_first = season_start_year(FIRST_SEASON["box"])
    coef_seasons = [s for s in train if season_start_year(s) >= box_first]
    if not coef_seasons:
        raise ValueError(
            f"no training season is {FIRST_SEASON['box']} or later: cannot fit the possession "
            "coefficient"
        )
    coef = fit_possession_coef(con, coef_seasons)

    frames: dict[tuple[SystemTier, Side], pd.DataFrame] = {}
    segment_frames: dict[tuple[SystemTier, Side], pd.DataFrame] = {}
    for tier in tiers:
        first = season_start_year(SYSTEM_TIER_FIRST_SEASON[tier])
        in_tier = [s for s in [*train, *heldout] if season_start_year(s) >= first]
        for side in _SIDES:
            frames[(tier, side)] = team_features(con, in_tier, tier, side, coef)
            if segments is not None and tier in ("box", "pbp"):
                wanted = [s for s in in_tier if s in set(segments["season"])]
                if wanted:
                    segment_frames[(tier, side)] = team_features(
                        con,
                        wanted,
                        tier,
                        side,
                        coef,
                        units="segment",
                        segments=segments[segments["season"].isin(wanted)],
                    )
    return fit_systems_from_frames(
        frames,
        train=train,
        heldout=heldout,
        possession_coef=coef,
        segment_frames=segment_frames or None,
        config=config,
    )


# ------------------------------------------------------------------ outputs


def _git_commit() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


def _jsonable(value: Any) -> Any:
    """Make numpy scalars and non-finite floats JSON-safe (non-finite becomes null)."""
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def _summary(result: SystemResult) -> dict[str, Any]:
    models = []
    for fitted in result.models.values():
        pooled = fitted.heldout_loglik[fitted.heldout_loglik["season"] == "pooled"]
        models.append(
            {
                "tier": fitted.tier,
                "side": fitted.side,
                "k": fitted.model.k,
                "cov_type": fitted.model.cov_type,
                "n_units": fitted.n_units,
                "n_undefined": fitted.n_undefined,
                "n_unassigned_no_reference": fitted.n_unassigned_no_reference,
                "split_half_ari": fitted.split_half_ari,
                "heldout_loglik_model": float(pooled["model"].iloc[0]) if len(pooled) else None,
                "heldout_loglik_baseline": float(pooled["baseline"].iloc[0])
                if len(pooled)
                else None,
                "heldout_loglik_pca_baseline": float(pooled["pca_baseline"].iloc[0])
                if len(pooled)
                else None,
                "pca_q": int(fitted.pca.n_components_),
                "pca_explained_variance_ratio_sum": float(
                    np.sum(fitted.pca.explained_variance_ratio_)
                ),
                "pca_noise_variance": float(fitted.pca.noise_variance_),
                "pa_axes": fitted.pa_axes,
                "axis_variance_share": fitted.pca.explained_variance_ratio_[
                    : fitted.pa_axes
                ].tolist(),
                "axis_loadings": {
                    f: fitted.pca.components_[: fitted.pa_axes, j].tolist()
                    for j, f in enumerate(fitted.features)
                },
                "train_seasons": list(fitted.train_seasons),
                "heldout_seasons": list(fitted.heldout_seasons),
                "top3": fitted.top3.to_dict("records"),
                "heldout_loglik": fitted.heldout_loglik.to_dict("records"),
                "warnings": fitted.warnings,
            }
        )
    return {
        "seed": result.config.seed,
        "config": asdict(result.config),
        "possession_coef": result.possession_coef,
        "models": models,
    }


def write_outputs(result: SystemResult, models_dir: Path, outputs_dir: Path) -> None:
    """Write models (JSON), assignment, centroid, BIC and mapping tables and the summary.

    The summary is ``systems_summary.json``; the roles task writes its own summary and the phase
    report combines them.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    commit, created = _git_commit(), datetime.now(UTC).isoformat()
    for (tier, side), fitted in result.models.items():
        meta = {
            "seed": result.config.seed,
            "tier": tier,
            "side": side,
            "features": list(fitted.features),
            "train_seasons": list(fitted.train_seasons),
            "heldout_seasons": list(fitted.heldout_seasons),
            "possession_coef": result.possession_coef,
            "transform": _TRANSFORM_NOTE,
            "pca_q": int(fitted.pca.n_components_),
            "pca_explained_variance_ratio": fitted.pca.explained_variance_ratio_.tolist(),
            "pca_noise_variance": float(fitted.pca.noise_variance_),
            "pca_mean": fitted.pca.mean_.tolist(),
            "pca_components": fitted.pca.components_.tolist(),
            "pa_axes": fitted.pa_axes,
            "pa_eigenvalues": fitted.pa_eigenvalues.tolist(),
            "pa_null_mean": fitted.pa_null_mean.tolist(),
            "pa_null_q95": fitted.pa_null_q95.tolist(),
            "pa_permutations": result.config.n_permutations,
            "git_commit": commit,
            "created_at": created,
        }
        save_model(models_dir / f"systems_{side}_{tier}.json", fitted.model, meta)

    result.assignments.to_parquet(outputs_dir / "systems_assign.parquet", index=False)
    pd.concat([f.centroids for f in result.models.values()], ignore_index=True).to_parquet(
        outputs_dir / "systems_centroids.parquet", index=False
    )
    pd.concat(
        [f.grid.assign(tier=f.tier, side=f.side) for f in result.models.values()],
        ignore_index=True,
    ).to_parquet(outputs_dir / "systems_bic.parquet", index=False)
    mapping_rows = [
        {
            "tier": f.tier,
            "side": f.side,
            "src_cluster": c,
            "tgt_cluster": k,
            "prob": float(f.mapping[c, k]),
            "source_mass": float(f.source_mass[c]),
            "row_entropy_bits": float(f.mapping_entropy_bits[c]),
        }
        for f in result.models.values()
        if f.mapping is not None
        and f.source_mass is not None
        and f.mapping_entropy_bits is not None
        for c in range(f.mapping.shape[0])
        for k in range(f.mapping.shape[1])
    ]
    pd.DataFrame(
        mapping_rows,
        columns=[
            "tier",
            "side",
            "src_cluster",
            "tgt_cluster",
            "prob",
            "source_mass",
            "row_entropy_bits",
        ],
    ).to_parquet(outputs_dir / "systems_mapping.parquet", index=False)
    (outputs_dir / "systems_summary.json").write_text(
        json.dumps(_jsonable(_summary(result)), indent=2)
    )
