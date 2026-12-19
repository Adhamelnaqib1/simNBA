"""Player role models: fit, select, map to the modern roles and assign (Phase 2, model A).

One Gaussian mixture per data tier (box, shots, full) on season rank-normal features, with
minutes as weights. The training seasons alone choose the mixture (min BIC over k and covariance
type); held-out seasons are only transformed (each season is its own reference distribution),
scored and assigned. Older tiers map onto the full tier's ("modern") roles through the soft
mapping of units that are defined in both tiers, so every unit gets a modern-role distribution
without imputing the tracking features it lacks.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

import duckdb
import numpy as np
import pandas as pd
from numpy.typing import NDArray

from simnba.clustering import (
    CovType,
    SeasonRankNormal,
    WeightedGMM,
    heldout_mean_loglik,
    map_clusters,
    row_entropy_bits,
    save_model,
    select_model,
    split_half_ari,
)
from simnba.config import season_start_year
from simnba.player_features import ROLE_FEATURES, TIER_FIRST_SEASON, Tier, player_features

FloatArr = NDArray[np.float64]

_TIER_ORDER: tuple[Tier, ...] = ("box", "shots", "full")
_KEY = ["season", "player_id"]
_FRAME_COLUMNS = ["season", "player_id", "player_name", "minutes", "defined"]
_TRANSFORM = "season rank-normal, randomized-PIT ties"
_HELDOUT_COLUMNS = ["season", "model", "baseline", "diff", "n_units"]
_TOP3_COLUMNS = ["k", "cov_type", "bic", "delta_bic", "icl", "split_half_ari"]
_CENTROID_COLUMNS = [
    "tier",
    "cluster",
    "feature",
    "raw_mean",
    "z_mean",
    "minutes_share",
    "n_units",
]
_MAPPING_COLUMNS = [
    "tier",
    "src_cluster",
    "tgt_cluster",
    "prob",
    "source_mass",
    "row_entropy_bits",
]


@dataclass(frozen=True)
class FitConfig:
    """Search space and optimiser settings for one role fit (seed 42 is recorded with it)."""

    ks: tuple[int, ...] = tuple(range(1, 16))
    cov_types: tuple[CovType, ...] = ("full", "tied", "diag")
    n_init: int = 10
    max_iter: int = 500
    seed: int = 42


@dataclass
class TierRoles:
    """Everything fitted for one tier; ``mapping`` maps its roles (rows) to the full tier's."""

    tier: Tier
    features: tuple[str, ...]
    train_seasons: tuple[str, ...]
    heldout_seasons: tuple[str, ...]
    model: WeightedGMM
    baseline: WeightedGMM
    grid: pd.DataFrame
    top3: pd.DataFrame
    heldout_loglik: pd.DataFrame
    split_half_ari: float
    mapping: FloatArr | None
    source_mass: FloatArr | None
    mapping_entropy_bits: FloatArr | None
    centroids: pd.DataFrame
    n_units: int
    n_undefined: int
    warnings: list[str]


@dataclass
class RoleResult:
    """All tiers plus the stacked per-unit assignments."""

    tiers: dict[Tier, TierRoles]
    assignments: pd.DataFrame
    config: FitConfig


@dataclass
class _Prepared:
    """A tier's defined rows, their transformed features and posteriors (internal)."""

    tier: Tier
    raw: pd.DataFrame
    z: FloatArr
    train_mask: np.ndarray
    gamma: FloatArr
    result: TierRoles


# ------------------------------------------------------------------ fitting


def _validate_inputs(
    frames: Mapping[Tier, pd.DataFrame], train: tuple[str, ...], heldout: tuple[str, ...]
) -> None:
    if not frames:
        raise ValueError("no tier frames given")
    if not train:
        raise ValueError("train seasons must not be empty")
    if set(train) & set(heldout):
        raise ValueError("train and heldout seasons overlap")
    for tier, frame in frames.items():
        missing = [c for c in (*_FRAME_COLUMNS, *ROLE_FEATURES[tier]) if c not in frame.columns]
        if missing:
            raise ValueError(f"{tier} frame is missing columns: {missing}")
        if frame.duplicated(_KEY).any():
            raise ValueError(
                f"{tier} frame has duplicate (season, player_id) rows; keys must be unique"
            )


def _eligible(seasons: Sequence[str], tier: Tier) -> tuple[str, ...]:
    first = season_start_year(TIER_FIRST_SEASON[tier])
    return tuple(s for s in seasons if season_start_year(s) >= first)


def _heldout_table(
    model: WeightedGMM, baseline: WeightedGMM, d: pd.DataFrame, z: FloatArr
) -> pd.DataFrame:
    """Mean held-out log density per season and pooled: chosen model vs 1-Gaussian baseline.

    ``d`` and ``z`` hold only held-out rows; an empty frame gives an empty table.
    """
    if d.empty:
        return pd.DataFrame(columns=_HELDOUT_COLUMNS)
    w = d["minutes"].to_numpy(dtype=float)
    seasons = d["season"].to_numpy()
    groups = [(str(s), seasons == s) for s in sorted(set(seasons))]
    rows = []
    for label, mask in [*groups, ("pooled", np.ones(len(d), dtype=bool))]:
        m = heldout_mean_loglik(model, z[mask], w[mask])
        b = heldout_mean_loglik(baseline, z[mask], w[mask])
        rows.append((label, m, b, m - b, int(mask.sum())))
    return pd.DataFrame(rows, columns=_HELDOUT_COLUMNS)


def _top3(
    tier: Tier, grid: pd.DataFrame, x: FloatArr, w: FloatArr, seasons: np.ndarray, seed: int
) -> tuple[pd.DataFrame, list[str]]:
    """Best three finite-BIC configurations with their BIC gap, ICL and split-half ARI.

    At k=1 "tied" and "full" are the same model, so "tied" is dropped there when "full" is
    present. The split-half ARI of a k=1 fit is trivially 1.0 (one cluster on both halves).
    """
    finite = grid[np.isfinite(grid["bic"])]
    if ((finite["k"] == 1) & (finite["cov_type"] == "full")).any():
        finite = finite[~((finite["k"] == 1) & (finite["cov_type"] == "tied"))]
    best = finite.head(3)
    has_both_halves = len({season_start_year(str(s)) % 2 for s in seasons}) == 2
    rows: list[dict[str, object]] = []
    for _, r in best.iterrows():
        k, cov = int(r["k"]), cast(CovType, str(r["cov_type"]))
        ari = split_half_ari(x, w, list(seasons), k, cov, seed=seed) if has_both_halves else np.nan
        rows.append(
            {
                "k": k,
                "cov_type": cov,
                "bic": float(r["bic"]),
                "delta_bic": float(r["bic"] - best["bic"].iloc[0]),
                "icl": float(r["icl"]),
                "split_half_ari": ari,
            }
        )
    notes = (
        []
        if has_both_halves
        else [f"{tier}: split-half ARI undefined: training seasons lack odd and even start years"]
    )
    return pd.DataFrame(rows, columns=_TOP3_COLUMNS), notes


def _centroids(
    tier: Tier,
    features: tuple[str, ...],
    raw: FloatArr,
    z: FloatArr,
    w: FloatArr,
    gamma: FloatArr,
) -> pd.DataFrame:
    """Soft-weighted (w * gamma) raw and transformed feature means per cluster, long format."""
    sw = gamma * w[:, None]
    mass = sw.sum(axis=0)
    safe = np.where(mass > 0, mass, np.nan)
    raw_mean = (sw.T @ raw) / safe[:, None]
    z_mean = (sw.T @ z) / safe[:, None]
    share = mass / w.sum()
    counts = np.bincount(gamma.argmax(axis=1), minlength=gamma.shape[1])
    rows = [
        (tier, c, f, raw_mean[c, j], z_mean[c, j], share[c], int(counts[c]))
        for c in range(gamma.shape[1])
        for j, f in enumerate(features)
    ]
    return pd.DataFrame(rows, columns=_CENTROID_COLUMNS)


def _prepare_tier(
    tier: Tier,
    frame: pd.DataFrame,
    train: tuple[str, ...],
    heldout: tuple[str, ...],
    config: FitConfig,
) -> _Prepared:
    features = ROLE_FEATURES[tier]
    train_seasons = _eligible(train, tier)
    heldout_seasons = _eligible(heldout, tier)
    if not train_seasons:
        raise ValueError(f"no training season is at or after the {tier!r} tier's first season")
    rows = frame[frame["season"].isin((*train_seasons, *heldout_seasons))]
    defined = rows["defined"].to_numpy(dtype=bool)
    n_undefined = int((~defined).sum())
    # Undefined rows are dropped, never imputed. A unique index is required by the transform.
    d = rows[defined].reset_index(drop=True)
    cols = [*_FRAME_COLUMNS[:4], *features]
    d = d[cols]
    transform = SeasonRankNormal(config.seed).fit(d, features, "minutes")
    z = transform.transform(d)[list(features)].to_numpy(dtype=float)
    w = d["minutes"].to_numpy(dtype=float)
    train_mask = d["season"].isin(train_seasons).to_numpy()
    if not train_mask.any():
        raise ValueError(f"no defined {tier!r} rows in the training seasons")

    x_tr, w_tr = z[train_mask], w[train_mask]
    model, grid = select_model(
        x_tr,
        w_tr,
        ks=config.ks,
        cov_types=config.cov_types,
        seed=config.seed,
        n_init=config.n_init,
        max_iter=config.max_iter,
    )
    baseline = WeightedGMM(
        1, "full", seed=config.seed, n_init=config.n_init, max_iter=config.max_iter
    ).fit(x_tr, w_tr)
    top3, warnings = _top3(tier, grid, x_tr, w_tr, d["season"].to_numpy()[train_mask], config.seed)
    for season in (*train_seasons, *heldout_seasons):
        if not (d["season"] == season).any():
            warnings.append(f"{tier}: season {season} has no defined rows; excluded")
    if not model.converged_:
        warnings.append(f"{tier}: chosen model did not converge within max_iter={config.max_iter}")
    if model.n_failed_starts_ > 0:
        warnings.append(f"{tier}: {model.n_failed_starts_} failed starts in the chosen model")
    heldout_loglik = _heldout_table(model, baseline, d[~train_mask], z[~train_mask])
    for _, row in heldout_loglik.iterrows():
        if row["diff"] < 0:
            warnings.append(
                f"{tier}: chosen model loses to the 1-Gaussian baseline on held-out "
                f"{row['season']} (diff {row['diff']:.3f})"
            )
    gamma = model.predict_proba(z)
    raw = d[list(features)].to_numpy(dtype=float)
    result = TierRoles(
        tier=tier,
        features=tuple(features),
        train_seasons=train_seasons,
        heldout_seasons=heldout_seasons,
        model=model,
        baseline=baseline,
        grid=grid,
        top3=top3,
        heldout_loglik=heldout_loglik,
        split_half_ari=float(top3["split_half_ari"].iloc[0]),
        mapping=None,
        source_mass=None,
        mapping_entropy_bits=None,
        centroids=_centroids(tier, tuple(features), raw[train_mask], x_tr, w_tr, gamma[train_mask]),
        n_units=len(d),
        n_undefined=n_undefined,
        warnings=warnings,
    )
    return _Prepared(tier, d, z, train_mask, gamma, result)


def _attach_mapping(src: _Prepared, tgt: _Prepared) -> None:
    """Soft-map ``src`` roles onto ``tgt`` (full) roles with training units defined in both."""
    s_idx = src.raw.loc[src.train_mask, _KEY].reset_index().rename(columns={"index": "i_src"})
    t_idx = tgt.raw.loc[tgt.train_mask, _KEY].reset_index().rename(columns={"index": "i_tgt"})
    both = s_idx.merge(t_idx, on=_KEY)
    if both.empty:
        src.result.warnings.append(f"{src.tier}: no training unit is defined in the full tier")
        return
    i_src, i_tgt = both["i_src"].to_numpy(), both["i_tgt"].to_numpy()
    w = src.raw["minutes"].to_numpy(dtype=float)[i_src]
    m, mass = map_clusters(src.gamma[i_src], tgt.gamma[i_tgt], w)
    src.result.mapping = m
    src.result.source_mass = mass
    src.result.mapping_entropy_bits = row_entropy_bits(m)


def _assignment_frame(
    p: _Prepared, k_max: int, k_full: int | None, full: _Prepared | None
) -> pd.DataFrame:
    out = p.raw[["season", "player_id", "player_name", "minutes"]].copy()
    out.insert(3, "tier", p.tier)
    k = p.gamma.shape[1]
    out["cluster"] = p.gamma.argmax(axis=1)
    out["max_post"] = p.gamma.max(axis=1)
    probs = np.full((len(out), k_max), np.nan)
    probs[:, :k] = p.gamma
    out = pd.concat([out, pd.DataFrame(probs, columns=[f"p_{i}" for i in range(k_max)])], axis=1)
    if k_full is not None:
        modern = np.full((len(out), k_full), np.nan)
        if p is full:
            modern = p.gamma
        elif p.result.mapping is not None:
            modern = p.gamma @ p.result.mapping
        cols = [f"modern_p_{i}" for i in range(k_full)]
        out = pd.concat([out, pd.DataFrame(modern, columns=cols)], axis=1)
    return out


def fit_roles_from_frames(
    frames: Mapping[Tier, pd.DataFrame],
    *,
    train: Sequence[str],
    heldout: Sequence[str],
    config: FitConfig = FitConfig(),
) -> RoleResult:
    """Fit role models for every tier in ``frames`` (as built by ``player_features``).

    Nothing from ``heldout`` seasons reaches model selection, EM, the split-half check or the
    mapping; those seasons are only rank-normal transformed (against their own season), scored
    against the 1-Gaussian baseline and assigned. Rows with ``defined == False`` are excluded
    and counted. The mapping to the full tier's roles is built only if "full" is present.
    """
    train_t, heldout_t = tuple(train), tuple(heldout)
    _validate_inputs(frames, train_t, heldout_t)
    prepared = {
        tier: _prepare_tier(tier, frames[tier], train_t, heldout_t, config)
        for tier in _TIER_ORDER
        if tier in frames
    }
    full = prepared.get("full")
    if full is not None:
        for tier, p in prepared.items():
            if tier != "full":
                _attach_mapping(p, full)
    k_max = max(p.gamma.shape[1] for p in prepared.values())
    k_full = full.gamma.shape[1] if full is not None else None
    stacked = pd.concat(
        [_assignment_frame(p, k_max, k_full, full) for p in prepared.values()],
        ignore_index=True,
    )
    rank = {t: i for i, t in enumerate(_TIER_ORDER)}
    best = stacked.groupby(_KEY)["tier"].transform(lambda s: max(s, key=rank.__getitem__))
    stacked.insert(list(stacked.columns).index("max_post") + 1, "best_tier", best)
    return RoleResult({t: p.result for t, p in prepared.items()}, stacked, config)


def fit_roles(
    con: duckdb.DuckDBPyConnection,
    *,
    train: Sequence[str],
    heldout: Sequence[str],
    tiers: Sequence[Tier] = ("box", "shots", "full"),
    config: FitConfig = FitConfig(),
) -> RoleResult:
    """Load ``player_features`` for each tier's eligible seasons, then fit with the frames."""
    seasons = (*train, *heldout)
    frames: dict[Tier, pd.DataFrame] = {}
    for tier in tiers:
        eligible = _eligible(seasons, tier)
        if not eligible:
            raise ValueError(f"no requested season is at or after the {tier!r} tier's first season")
        frames[tier] = player_features(con, eligible, tier)
    return fit_roles_from_frames(frames, train=train, heldout=heldout, config=config)


# ------------------------------------------------------------------ outputs


def _git_commit() -> str:
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).resolve().parent,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


def _records(df: pd.DataFrame) -> list[dict[str, object]]:
    """DataFrame rows as plain JSON values (NaN and inf become null)."""
    return list(json.loads(df.replace([np.inf, -np.inf], np.nan).to_json(orient="records")))


def _mapping_long(result: RoleResult) -> pd.DataFrame:
    rows: list[tuple[object, ...]] = []
    for tier, t in result.tiers.items():
        if t.mapping is None or t.source_mass is None or t.mapping_entropy_bits is None:
            continue
        for c in range(t.mapping.shape[0]):
            for k in range(t.mapping.shape[1]):
                rows.append(
                    (tier, c, k, t.mapping[c, k], t.source_mass[c], t.mapping_entropy_bits[c])
                )
    return pd.DataFrame(rows, columns=_MAPPING_COLUMNS)


def write_outputs(result: RoleResult, models_dir: Path, outputs_dir: Path) -> None:
    """Write the model JSONs plus the assignment, centroid, BIC, mapping and summary files."""
    models_dir, outputs_dir = Path(models_dir), Path(outputs_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)
    commit = _git_commit()
    created = datetime.now(UTC).isoformat()
    for tier, t in result.tiers.items():
        meta = {
            "seed": result.config.seed,
            "tier": tier,
            "features": list(t.features),
            "train_seasons": list(t.train_seasons),
            "heldout_seasons": list(t.heldout_seasons),
            "transform": _TRANSFORM,
            "git_commit": commit,
            "created_at": created,
        }
        save_model(models_dir / f"roles_{tier}.json", t.model, meta)
    result.assignments.to_parquet(outputs_dir / "roles_assign.parquet", index=False)
    pd.concat([t.centroids for t in result.tiers.values()], ignore_index=True).to_parquet(
        outputs_dir / "roles_centroids.parquet", index=False
    )
    pd.concat(
        [t.grid.assign(tier=tier) for tier, t in result.tiers.items()], ignore_index=True
    ).to_parquet(outputs_dir / "roles_bic.parquet", index=False)
    _mapping_long(result).to_parquet(outputs_dir / "roles_mapping.parquet", index=False)
    summary = {
        "config": asdict(result.config),
        "tiers": {
            tier: {
                "k": t.model.k,
                "cov_type": t.model.cov_type,
                "top3": _records(t.top3),
                "heldout_loglik": _records(t.heldout_loglik),
                "split_half_ari": None if np.isnan(t.split_half_ari) else t.split_half_ari,
                "n_units": t.n_units,
                "n_undefined": t.n_undefined,
                "warnings": t.warnings,
            }
            for tier, t in result.tiers.items()
        },
    }
    (outputs_dir / "roles_summary.json").write_text(json.dumps(summary, indent=2))
