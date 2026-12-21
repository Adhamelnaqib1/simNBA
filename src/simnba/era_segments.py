"""Era definition by PCA, weighted GMM model selection and exact contiguous segmentation.

League-level style features are standardised (ddof=0), projected onto Horn parallel-analysis
principal components, clustered with the project's ``clustering.select_model`` to pick K (plain
contiguous BIC keeps falling on autocorrelated trends; decision D3), and partitioned into K
contiguous eras by exact dynamic programming. Known rule-change seasons are compared against
the resulting breaks as candidates, never assumed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from simnba.clustering import FloatArr, WeightedGMM, select_model
from simnba.config import SEED
from simnba.systems import _parallel_analysis

# Search bounds for GMM K selection and Horn's parallel analysis (not model thresholds).
K_MAX = 8
N_PERM = 1000

# Unverified recall from planner (decision D7); compared against data-driven breaks only.
CANDIDATES: dict[str, str] = {
    "1994-95": "3-point line shortened",
    "1997-98": "line restored",
    "2001-02": "zone defence legal",
    "2004-05": "hand-check enforcement",
    "2018-19": "freedom of movement",
}

_ERAS_REQUIRED_COLS = ("season", "era_id", "gmm_label", "max_post")
_JUMPS_REQUIRED_COLS = ("season", "jump", "rank")


@dataclass(frozen=True)
class PcaResult:
    """Result of Horn's parallel analysis and SVD PCA on standardised league features."""

    q: int
    eigenvalues: FloatArr
    null_q95: FloatArr
    loadings: FloatArr  # shape (q, d)
    scores: pd.DataFrame  # index season, columns pc1..pc<q>


def standardize(
    features: pd.DataFrame, columns: Sequence[str]
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Standardise selected feature columns to mean 0 and population sd 1 (ddof=0).

    Expects a ``season`` column in ``features``. Returns ``(z, mean, sd)`` where ``z`` is
    indexed by season ascending (str) with columns in ``columns`` order (float64). Raises
    ``ValueError`` on missing columns, empty input, duplicate seasons, NaN/non-finite values
    or zero sd.
    """
    if "season" not in features.columns:
        raise ValueError("features must contain a 'season' column")
    cols = list(columns)
    if not cols:
        raise ValueError("columns must be non-empty")
    missing = [c for c in cols if c not in features.columns]
    if missing:
        raise ValueError(f"features is missing columns: {missing}")
    if len(features) == 0:
        raise ValueError("features must be non-empty")

    ordered = features.assign(season=features["season"].astype(str)).sort_values(
        "season", kind="stable"
    )
    if not ordered["season"].is_unique:
        raise ValueError("features must have unique season values")

    vals = ordered[cols].astype(np.float64)
    if not np.all(np.isfinite(vals.to_numpy())):
        raise ValueError("features contain NaN or non-finite values")

    mean = vals.mean(axis=0)
    sd = vals.std(axis=0, ddof=0)
    zero_cols = [c for c in cols if sd[c] == 0.0]
    if zero_cols:
        raise ValueError(f"columns have zero sd (constant): {zero_cols}")

    z = (vals - mean) / sd
    z.index = pd.Index(ordered["season"].to_numpy(), name="season")
    return z, mean, sd


def pca_scores(z: pd.DataFrame, *, seed: int = SEED, n_perm: int = N_PERM) -> PcaResult:
    """Select PCA dimension q via Horn's parallel analysis and compute sign-fixed scores.

    Imports ``simnba.systems._parallel_analysis`` (Glorfeld 95th percentile null) and uses
    ``np.linalg.svd`` on the standardised feature matrix. Each loading row is flipped so its
    largest-magnitude entry is positive for determinism. Raises ``ValueError`` if ``q == 0``.
    """
    z_array = z.to_numpy(dtype=np.float64)
    if z_array.ndim != 2 or z_array.shape[0] < 2 or z_array.shape[1] < 1:
        raise ValueError("z must be a 2-D frame with at least 2 rows and 1 column")
    if not np.all(np.isfinite(z_array)):
        raise ValueError("z must contain only finite values")

    eig, _, null95, q = _parallel_analysis(z_array, "era", seed, n_perm)
    if q == 0:
        raise ValueError("parallel analysis kept 0 components (q = 0)")

    _, _, vt = np.linalg.svd(z_array, full_matrices=False)
    loadings = np.asarray(vt[:q], dtype=np.float64).copy()
    max_idx = np.abs(loadings).argmax(axis=1)
    loadings = loadings * np.sign(loadings[np.arange(q), max_idx])[:, None]

    score_cols = [f"pc{i + 1}" for i in range(q)]
    scores = pd.DataFrame(
        z_array @ loadings.T,
        index=z.index.copy(),
        columns=score_cols,
        dtype=np.float64,
    )
    return PcaResult(
        q=int(q),
        eigenvalues=np.asarray(eig, dtype=np.float64),
        null_q95=np.asarray(null95, dtype=np.float64),
        loadings=loadings,
        scores=scores,
    )


def select_k(
    scores: np.ndarray, *, seed: int = SEED, k_max: int = K_MAX
) -> tuple[WeightedGMM, pd.DataFrame]:
    """Select GMM era count K and covariance type by BIC on PCA scores.

    Calls ``simnba.clustering.select_model`` with unit weights, ``ks=range(1, k_max + 1)``
    and ``cov_types=("diag", "tied", "full")``.
    """
    arr = np.asarray(scores, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 1:
        raise ValueError("scores must be a non-empty 2-D array")
    weights = np.ones(len(arr), dtype=np.float64)
    return select_model(
        arr,
        weights,
        ks=range(1, k_max + 1),
        cov_types=("diag", "tied", "full"),
        seed=seed,
    )


def _validate_2d(x: np.ndarray) -> FloatArr:
    arr = np.asarray(x, dtype=np.float64)
    if arr.ndim != 2 or len(arr) < 1 or arr.shape[1] < 1:
        raise ValueError("x must be a non-empty 2-D array")
    if not np.all(np.isfinite(arr)):
        raise ValueError("x must contain only finite values")
    return arr


def _validate_starts(starts: Sequence[int], t: int) -> list[int]:
    out = [int(s) for s in starts]
    prev = 0
    for s in out:
        if s <= prev or s >= t:
            raise ValueError(f"starts must be strictly increasing in (0, {t}), got {out}")
        prev = s
    return out


def segment(x: np.ndarray, k: int) -> list[int]:
    """Exact contiguous k-segmentation minimising total within-segment SSE.

    Uses prefix sums and dynamic programming with strict ``<`` comparison so tied splits keep
    the smallest start index ``i``. Returns the sorted segment start indices excluding 0
    (length ``k - 1``). Raises ``ValueError`` if ``k < 1`` or ``k > len(x)``.
    """
    arr = _validate_2d(x)
    t, d = arr.shape
    if k < 1 or k > t:
        raise ValueError(f"k must be in [1, {t}], got {k}")
    if k == 1:
        return []

    # Subtracting the global mean leaves every segment's SSE unchanged and avoids cancellation.
    centered = arr - arr.mean(axis=0)
    pref_sum = np.vstack([np.zeros((1, d), dtype=np.float64), np.cumsum(centered, axis=0)])
    pref_sq = np.concatenate(
        [np.zeros(1, dtype=np.float64), np.cumsum(np.sum(centered * centered, axis=1))]
    )

    def cost(i: int, j: int) -> float:
        s = pref_sum[j] - pref_sum[i]
        return float((pref_sq[j] - pref_sq[i]) - float(np.dot(s, s)) / (j - i))

    dp = np.full((k + 1, t + 1), np.inf, dtype=np.float64)
    prev = np.full((k + 1, t + 1), -1, dtype=np.int64)
    dp[0, 0] = 0.0

    for m in range(1, k + 1):
        for j in range(m, t + 1):
            best = np.inf
            best_i = -1
            for i in range(m - 1, j):
                cand = float(dp[m - 1, i]) + cost(i, j)
                if cand < best:
                    best = cand
                    best_i = i
            dp[m, j] = best
            prev[m, j] = best_i

    starts: list[int] = []
    cur = t
    for m in range(k, 1, -1):
        i = int(prev[m, cur])
        starts.append(i)
        cur = i
    starts.reverse()
    return starts


def segment_sse(x: np.ndarray, starts: Sequence[int]) -> float:
    """Total within-segment sum of squared errors for a contiguous partition."""
    arr = _validate_2d(x)
    clean_starts = _validate_starts(starts, len(arr))
    bounds = [0, *clean_starts, len(arr)]
    total = 0.0
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        seg = arr[a:b]
        diff = seg - seg.mean(axis=0)
        total += float(np.sum(diff * diff))
    return total


def era_table(seasons: Sequence[str], starts: Sequence[int], post: np.ndarray) -> pd.DataFrame:
    """Build the era assignment table per the shared ``eras`` schema."""
    season_list = [str(s) for s in seasons]
    t = len(season_list)
    if t == 0:
        raise ValueError("seasons must be non-empty")
    post_arr = np.asarray(post, dtype=np.float64)
    if post_arr.ndim != 2 or post_arr.shape[0] != t or post_arr.shape[1] < 1:
        raise ValueError(f"post must be 2-D with {t} rows and >= 1 column")
    if not np.all(np.isfinite(post_arr)):
        raise ValueError("post must contain only finite values")

    clean_starts = _validate_starts(starts, t)
    bounds = [0, *clean_starts, t]
    era_ids = np.empty(t, dtype=np.int64)
    era_first: list[str] = [""] * t
    era_last: list[str] = [""] * t
    era_label: list[str] = [""] * t
    for idx, (a, b) in enumerate(zip(bounds[:-1], bounds[1:], strict=True), start=1):
        first, last = season_list[a], season_list[b - 1]
        label = f"{first}…{last}"
        era_ids[a:b] = idx
        for pos in range(a, b):
            era_first[pos] = first
            era_last[pos] = last
            era_label[pos] = label

    gmm_label = post_arr.argmax(axis=1).astype(np.int64)
    max_post = post_arr.max(axis=1).astype(np.float64)
    return pd.DataFrame(
        {
            "season": season_list,
            "era_id": era_ids,
            "era_first": era_first,
            "era_last": era_last,
            "era_label": era_label,
            "gmm_label": gmm_label,
            "max_post": max_post,
        }
    )


def _check_columns(df: pd.DataFrame, required: Sequence[str], name: str) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {missing}")


def gmm_agreement(eras: pd.DataFrame) -> dict[str, object]:
    """Compare DP contiguous eras with GMM MAP labels and report boundary confidences."""
    _check_columns(eras, _ERAS_REQUIRED_COLS, "eras")
    seasons = [str(s) for s in eras["season"].to_numpy()]
    era_id = eras["era_id"].to_numpy(dtype=np.int64)
    gmm_label = eras["gmm_label"].to_numpy(dtype=np.int64)
    max_post = eras["max_post"].to_numpy(dtype=np.float64)

    ari = float(adjusted_rand_score(era_id, gmm_label))
    gmm_changes = [seasons[i] for i in range(1, len(seasons)) if gmm_label[i] != gmm_label[i - 1]]
    dp_breaks = [seasons[i] for i in range(1, len(seasons)) if era_id[i] != era_id[i - 1]]
    differ = sorted(set(gmm_changes) ^ set(dp_breaks))
    boundary_conf = [
        {
            "break": seasons[i],
            "prev_season": seasons[i - 1],
            "prev_max_post": float(max_post[i - 1]),
            "max_post": float(max_post[i]),
        }
        for i in range(1, len(seasons))
        if era_id[i] != era_id[i - 1]
    ]
    return {
        "ari": ari,
        "gmm_changes": gmm_changes,
        "dp_breaks": dp_breaks,
        "differ": differ,
        "boundary_conf": boundary_conf,
    }


def season_jumps(z: pd.DataFrame) -> pd.DataFrame:
    """Compute year-over-year RMS jumps in standardised feature space and rank them."""
    vals = z.to_numpy(dtype=np.float64)
    if vals.ndim != 2 or vals.shape[0] < 2 or vals.shape[1] < 1:
        raise ValueError("z must be a 2-D frame with at least 2 seasons and 1 feature")
    if not np.all(np.isfinite(vals)):
        raise ValueError("z must contain only finite values")

    diffs = vals[1:] - vals[:-1]
    jumps = np.sqrt(np.mean(diffs * diffs, axis=1))
    ranks = pd.Series(jumps).rank(ascending=False, method="min").astype(np.int64).to_numpy()
    top_idx = np.abs(diffs).argmax(axis=1)
    cols = [str(c) for c in z.columns]
    top_feature = [cols[int(j)] for j in top_idx]
    top_delta = diffs[np.arange(len(diffs)), top_idx]
    seasons = [str(s) for s in z.index[1:]]
    return pd.DataFrame(
        {
            "season": seasons,
            "jump": jumps,
            "rank": ranks,
            "top_feature": top_feature,
            "top_delta": top_delta,
        }
    )


def candidate_table(
    jumps: pd.DataFrame,
    eras: pd.DataFrame,
    candidates: Mapping[str, str] = CANDIDATES,
) -> pd.DataFrame:
    """Compare candidate rule-change seasons against year-to-year jumps and era breaks.

    Distance ties go to the earlier DP break. When ``K == 1`` (no breaks), ``nearest_break``
    and ``distance`` are ``None`` and ``dp_break_here`` is ``False``. Raises ``ValueError``
    for any candidate season absent from ``eras`` or ``jumps``.
    """
    _check_columns(jumps, _JUMPS_REQUIRED_COLS, "jumps")
    _check_columns(eras, _ERAS_REQUIRED_COLS, "eras")

    seasons = [str(s) for s in eras["season"].to_numpy()]
    season_to_idx = {s: i for i, s in enumerate(seasons)}
    era_id = eras["era_id"].to_numpy(dtype=np.int64)
    gmm_label = eras["gmm_label"].to_numpy(dtype=np.int64)

    dp_break_indices = [i for i in range(1, len(seasons)) if era_id[i] != era_id[i - 1]]
    dp_break_set = set(dp_break_indices)
    gmm_change_set = {
        seasons[i] for i in range(1, len(seasons)) if gmm_label[i] != gmm_label[i - 1]
    }

    jump_map = {
        str(s): (float(j), int(r))
        for s, j, r in zip(
            jumps["season"].to_numpy(),
            jumps["jump"].to_numpy(),
            jumps["rank"].to_numpy(),
            strict=True,
        )
    }
    n_jumps = len(jumps)

    rows: list[dict[str, object]] = []
    for cand, change in candidates.items():
        if cand not in season_to_idx:
            raise ValueError(f"candidate season {cand!r} is not in eras")
        if cand not in jump_map:
            raise ValueError(f"candidate season {cand!r} is not in jumps")

        idx_c = season_to_idx[cand]
        jump_val, rank_val = jump_map[cand]
        if dp_break_indices:
            nearest_idx = min(dp_break_indices, key=lambda b: (abs(b - idx_c), b))
            nearest_break: str | None = seasons[nearest_idx]
            distance: int | None = nearest_idx - idx_c
            dp_break_here = idx_c in dp_break_set
        else:
            nearest_break = None
            distance = None
            dp_break_here = False

        rows.append(
            {
                "candidate": cand,
                "change": change,
                "jump": jump_val,
                "rank": rank_val,
                "n_jumps": n_jumps,
                "nearest_break": nearest_break,
                "distance": distance,
                "dp_break_here": dp_break_here,
                "gmm_change_here": cand in gmm_change_set,
            }
        )

    return pd.DataFrame(rows)
