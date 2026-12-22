"""Tests for simnba.era_segments: standardisation, PCA, GMM K, DP eras and candidates."""

from __future__ import annotations

import ast
import itertools
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from simnba import era_segments
from simnba.clustering import WeightedGMM
from simnba.era_segments import (
    CANDIDATES,
    K_MAX,
    N_PERM,
    PcaResult,
    candidate_table,
    era_table,
    gmm_agreement,
    pca_scores,
    season_jumps,
    segment,
    select_k,
    standardize,
)


def test_module_constants() -> None:
    assert K_MAX == 8
    assert N_PERM == 1000
    assert list(CANDIDATES.keys()) == [
        "1994-95",
        "1997-98",
        "2001-02",
        "2004-05",
        "2018-19",
    ]
    assert all(isinstance(v, str) and v for v in CANDIDATES.values())


def test_no_wave1_sibling_imports() -> None:
    tree = ast.parse(Path(era_segments.__file__).read_text())
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            imported.add(node.module or "")
            imported.update(f"{node.module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    forbidden = {"simnba.era_data", "simnba.era_translate", "simnba.three_point"}
    assert not imported & forbidden


def test_select_k_passes_plan_grid_to_select_model(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def spy(x: np.ndarray, w: np.ndarray, **kwargs: object) -> tuple[None, None]:
        seen.update(kwargs)
        seen["w"] = w
        return None, None

    monkeypatch.setattr(era_segments, "select_model", spy)
    select_k(np.zeros((6, 2)), seed=7, k_max=5)
    assert list(seen["ks"]) == [1, 2, 3, 4, 5]  # type: ignore[call-overload]
    assert seen["cov_types"] == ("diag", "tied", "full")
    assert seen["seed"] == 7
    np.testing.assert_array_equal(seen["w"], np.ones(6))  # type: ignore[arg-type]


def test_season_jumps_ties_use_min_rank() -> None:
    z = pd.DataFrame({"x": [0.0, 1.0, 3.0, 4.0, 4.5]}, index=[f"200{i}-0{i + 1}" for i in range(5)])
    jumps = season_jumps(z)
    # jumps = [1, 2, 1, 0.5] -> descending min ranks [2, 1, 2, 4]
    assert jumps["rank"].tolist() == [2, 1, 2, 4]


def test_standardize_hand_example_and_sorts_seasons() -> None:
    df = pd.DataFrame(
        {
            "season": ["2002-03", "2000-01", "2001-02"],
            "a": [3.0, 1.0, 2.0],
            "b": [30.0, 10.0, 20.0],
            "extra": [99.0, 98.0, 97.0],
        }
    )
    z, mean, sd = standardize(df, ["b", "a"])

    assert list(z.index) == ["2000-01", "2001-02", "2002-03"]
    assert z.index.name == "season"
    assert list(z.columns) == ["b", "a"]
    assert all(dt == np.float64 for dt in z.dtypes)

    np.testing.assert_allclose(mean.to_numpy(), [20.0, 2.0])
    expected_sd = np.std([1.0, 2.0, 3.0], ddof=0)
    np.testing.assert_allclose(sd.to_numpy(), [10.0 * expected_sd, expected_sd])
    expected_z = np.array(
        [
            [-1.0 / expected_sd, -1.0 / expected_sd],
            [0.0, 0.0],
            [1.0 / expected_sd, 1.0 / expected_sd],
        ]
    )
    np.testing.assert_allclose(z.to_numpy(), expected_z)
    np.testing.assert_allclose(z.mean(axis=0).to_numpy(), 0.0, atol=1e-12)
    np.testing.assert_allclose(z.std(axis=0, ddof=0).to_numpy(), 1.0, atol=1e-12)


def test_standardize_raises_on_constant_column() -> None:
    df = pd.DataFrame(
        {
            "season": ["2000-01", "2001-02", "2002-03"],
            "const": [5.0, 5.0, 5.0],
            "ok": [1.0, 2.0, 3.0],
        }
    )
    with pytest.raises(ValueError, match="zero|constant|sd"):
        standardize(df, ["const", "ok"])


def test_standardize_raises_on_nan_and_missing_columns() -> None:
    df_nan = pd.DataFrame(
        {"season": ["2000-01", "2001-02"], "a": [1.0, np.nan]},
    )
    with pytest.raises(ValueError, match="NaN|finite"):
        standardize(df_nan, ["a"])

    with pytest.raises(ValueError, match="season"):
        standardize(pd.DataFrame({"a": [1.0, 2.0]}), ["a"])

    with pytest.raises(ValueError, match="missing"):
        standardize(pd.DataFrame({"season": ["2000-01", "2001-02"], "a": [1.0, 2.0]}), ["b"])


def test_pca_scores_planted_two_factors_and_sign_rule() -> None:
    rng = np.random.default_rng(1)
    t, d = 40, 8
    f1 = rng.standard_normal(t)
    f2 = rng.standard_normal(t)
    x = rng.standard_normal((t, d))
    x[:, :4] += 2.0 * f1[:, None]
    x[:, 4:] += 2.0 * f2[:, None]
    seasons = [f"{1980 + i}-{(1981 + i) % 100:02d}" for i in range(t)]
    cols = [f"f{j}" for j in range(d)]
    raw = pd.DataFrame(x, columns=cols)
    raw.insert(0, "season", seasons)
    z, _, _ = standardize(raw, cols)

    res = pca_scores(z, seed=42, n_perm=500)
    assert isinstance(res, PcaResult)
    assert res.q == 2
    assert res.eigenvalues.shape == (d,)
    assert res.null_q95.shape == (d,)
    assert res.loadings.shape == (2, d)
    assert list(res.scores.columns) == ["pc1", "pc2"]
    assert list(res.scores.index) == seasons

    # Sign rule: largest-|value| entry in each loading row must be strictly positive.
    for row in res.loadings:
        assert row[np.abs(row).argmax()] > 0.0

    # Orthonormal rows and exact projection.
    np.testing.assert_allclose(res.loadings @ res.loadings.T, np.eye(2), atol=1e-12)
    np.testing.assert_allclose(res.scores.to_numpy(), z.to_numpy() @ res.loadings.T, atol=1e-12)


def test_pca_scores_raises_when_q_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    z = pd.DataFrame(
        rng.standard_normal((10, 3)),
        index=[f"200{i}-0{i + 1}" for i in range(10)],
        columns=["a", "b", "c"],
    )

    def fake_pa(
        x: np.ndarray, label: str, seed: int, n_perm: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
        ones = np.ones(x.shape[1])
        return ones, ones, ones * 2.0, 0

    monkeypatch.setattr(era_segments, "_parallel_analysis", fake_pa)
    with pytest.raises(ValueError, match="0 components|q = 0|no components"):
        pca_scores(z)


def test_select_k_recovers_three_planted_clusters() -> None:
    rng = np.random.default_rng(2)
    centres = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    points = np.vstack([c + rng.standard_normal((10, 2)) for c in centres])

    model, grid = select_k(points, seed=42, k_max=6)
    assert isinstance(model, WeightedGMM)
    assert model.k == 3
    assert set(grid["cov_type"].unique()) == {"diag", "tied", "full"}
    assert set(grid["k"].unique()) == set(range(1, 7))
    assert grid["bic"].iloc[0] == model.bic(points, np.ones(len(points)))


def segment_sse(x: np.ndarray, starts: Sequence[int]) -> float:
    """Total within-segment SSE of a contiguous partition, summed segment by segment.

    Plain NumPy with no prefix sums, so it is independent of ``segment``'s DP and can check it.
    """
    bounds = [0, *starts, len(x)]
    total = 0.0
    for a, b in zip(bounds[:-1], bounds[1:], strict=True):
        seg = x[a:b]
        total += float(np.sum((seg - seg.mean(axis=0)) ** 2))
    return total


def _brute_force_sse(x: np.ndarray, k: int) -> tuple[float, list[list[int]]]:
    t = len(x)
    best = float("inf")
    winners: list[list[int]] = []
    for starts_t in itertools.combinations(range(1, t), k - 1):
        starts = list(starts_t)
        val = segment_sse(x, starts)
        if val < best - 1e-12:
            best = val
            winners = [starts]
        elif abs(val - best) <= 1e-12:
            winners.append(starts)
    return best, winners


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("k", [1, 2, 3, 4])
def test_segment_matches_brute_force(seed: int, k: int) -> None:
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((9, 3))
    starts = segment(x, k)
    dp_sse = segment_sse(x, starts)
    bf_sse, winners = _brute_force_sse(x, k)

    assert len(starts) == k - 1
    assert dp_sse == pytest.approx(bf_sse, rel=1e-10, abs=1e-10)
    if len(winners) == 1:
        assert starts == winners[0]
    else:
        assert starts in winners


def test_segment_tie_breaks_to_smallest_i() -> None:
    # Split at 1: {0} | {1, 2} -> SSE = 0 + 0.5 = 0.5
    # Split at 2: {0, 1} | {2} -> SSE = 0.5 + 0 = 0.5
    # Strict '<' in DP loop keeps smallest i -> [1].
    x = np.array([[0.0], [1.0], [2.0]])
    assert segment(x, 2) == [1]


def test_segment_recovers_planted_changepoints() -> None:
    rng = np.random.default_rng(0)
    seg1 = rng.normal(0.0, 1.0, size=(10, 4))
    seg2 = rng.normal(5.0, 1.0, size=(8, 4))
    seg3 = rng.normal(-5.0, 1.0, size=(12, 4))
    x = np.vstack([seg1, seg2, seg3])

    assert segment(x, 3) == [10, 18]


def test_segment_validates_k() -> None:
    x = np.zeros((5, 2))
    with pytest.raises(ValueError, match="k"):
        segment(x, 0)
    with pytest.raises(ValueError, match="k"):
        segment(x, 6)


def test_era_table_validates_starts() -> None:
    seasons = ["2000-01", "2001-02", "2002-03", "2003-04", "2004-05"]
    post = np.ones((5, 1))
    # Starts must be strictly increasing inside (0, len(seasons)).
    for bad in ([0], [3, 2], [5]):
        with pytest.raises(ValueError, match="strictly increasing"):
            era_table(seasons, bad, post)


def test_segment_sse_matches_manual_variance_sum() -> None:
    x = np.array([[1.0, 2.0], [3.0, 4.0], [10.0, 10.0]])
    # seg [0, 2): mean [2, 3], diffs [-1,-1], [1,1] -> SSE = 4
    # seg [2, 3): SSE = 0
    assert segment_sse(x, [2]) == pytest.approx(4.0)
    assert segment_sse(x, []) == pytest.approx(float(np.sum((x - x.mean(axis=0)) ** 2)))


def test_era_table_schema_and_labels() -> None:
    seasons = ["1990-91", "1991-92", "1992-93", "1993-94", "1994-95"]
    post = np.array(
        [
            [0.9, 0.1],
            [0.7, 0.3],
            [0.4, 0.6],
            [0.2, 0.8],
            [0.1, 0.9],
        ]
    )
    df = era_table(seasons, [2], post)
    assert list(df.columns) == [
        "season",
        "era_id",
        "era_first",
        "era_last",
        "era_label",
        "gmm_label",
        "max_post",
    ]
    assert df["era_id"].dtype == np.int64
    assert df["gmm_label"].dtype == np.int64
    assert df["max_post"].dtype == np.float64
    assert df["era_id"].tolist() == [1, 1, 2, 2, 2]
    assert df["era_first"].tolist() == ["1990-91", "1990-91", "1992-93", "1992-93", "1992-93"]
    assert df["era_last"].tolist() == ["1991-92", "1991-92", "1994-95", "1994-95", "1994-95"]
    assert df["era_label"].tolist() == [
        "1990-91…1991-92",
        "1990-91…1991-92",
        "1992-93…1994-95",
        "1992-93…1994-95",
        "1992-93…1994-95",
    ]
    assert df["gmm_label"].tolist() == [0, 0, 1, 1, 1]
    np.testing.assert_allclose(df["max_post"].to_numpy(), [0.9, 0.7, 0.6, 0.8, 0.9])


def test_gmm_agreement_hand_example() -> None:
    seasons = ["2000-01", "2001-02", "2002-03", "2003-04", "2004-05"]
    post = np.array(
        [
            [0.95, 0.05],
            [0.40, 0.60],  # GMM changes at 2001-02
            [0.10, 0.90],  # DP breaks at 2002-03
            [0.15, 0.85],
            [0.20, 0.80],
        ]
    )
    eras = era_table(seasons, [2], post)
    info = gmm_agreement(eras)

    assert set(info.keys()) == {"ari", "gmm_changes", "dp_breaks", "differ", "boundary_conf"}
    assert info["ari"] == pytest.approx(adjusted_rand_score([1, 1, 2, 2, 2], [0, 1, 1, 1, 1]))
    assert info["gmm_changes"] == ["2001-02"]
    assert info["dp_breaks"] == ["2002-03"]
    assert info["differ"] == ["2001-02", "2002-03"]
    assert info["boundary_conf"] == [
        {
            "break": "2002-03",
            "prev_season": "2001-02",
            "prev_max_post": pytest.approx(0.60),
            "max_post": pytest.approx(0.90),
        }
    ]


def test_season_jumps_hand_example_and_rms() -> None:
    z1 = pd.DataFrame({"x": [0.0, 1.0, 3.0]}, index=["2000-01", "2001-02", "2002-03"])
    j1 = season_jumps(z1)
    assert list(j1.columns) == ["season", "jump", "rank", "top_feature", "top_delta"]
    assert j1["season"].tolist() == ["2001-02", "2002-03"]
    np.testing.assert_allclose(j1["jump"].to_numpy(), [1.0, 2.0])
    assert j1["rank"].tolist() == [2, 1]
    assert j1["top_feature"].tolist() == ["x", "x"]
    np.testing.assert_allclose(j1["top_delta"].to_numpy(), [1.0, 2.0])

    # Multi-feature RMS check (not sum, not max) and negative signed delta.
    z2 = pd.DataFrame(
        {"a": [0.0, 3.0, 3.0], "b": [0.0, -4.0, -4.0]},
        index=["2000-01", "2001-02", "2002-03"],
    )
    j2 = season_jumps(z2)
    assert j2["jump"].iloc[0] == pytest.approx(np.sqrt((9.0 + 16.0) / 2.0))
    assert j2["jump"].iloc[1] == pytest.approx(0.0)
    assert j2["top_feature"].iloc[0] == "b"
    assert j2["top_delta"].iloc[0] == pytest.approx(-4.0)


def test_candidate_table_tie_and_k_one() -> None:
    seasons = ["2000-01", "2001-02", "2002-03", "2003-04", "2004-05"]
    z = pd.DataFrame({"x": [0.0, 1.0, 4.0, 6.0, 6.5]}, index=seasons)
    jumps = season_jumps(z)

    # DP breaks at index 1 ("2001-02") and index 3 ("2003-04").
    # Candidate "2002-03" (index 2) is distance 1 from both -> earlier break "2001-02" wins,
    # signed distance = index(nearest_break) - index(candidate) = 1 - 2 = -1.
    post = np.array(
        [
            [0.9, 0.1, 0.0],
            [0.1, 0.9, 0.0],  # GMM change at 2001-02
            [0.0, 0.9, 0.1],
            [0.0, 0.8, 0.2],
            [0.0, 0.1, 0.9],  # GMM change at 2004-05
        ]
    )
    eras = era_table(seasons, [1, 3], post)
    cands = {"2001-02": "exact", "2002-03": "tie", "2004-05": "after"}
    tbl = candidate_table(jumps, eras, candidates=cands)

    assert list(tbl.columns) == [
        "candidate",
        "change",
        "jump",
        "rank",
        "n_jumps",
        "nearest_break",
        "distance",
        "dp_break_here",
        "gmm_change_here",
    ]
    assert tbl["n_jumps"].tolist() == [4, 4, 4]

    r0 = tbl.iloc[0]
    assert r0["nearest_break"] == "2001-02"
    assert r0["distance"] == 0
    assert bool(r0["dp_break_here"]) is True
    assert bool(r0["gmm_change_here"]) is True

    r1 = tbl.iloc[1]
    assert r1["nearest_break"] == "2001-02"
    assert r1["distance"] == -1
    assert bool(r1["dp_break_here"]) is False
    assert bool(r1["gmm_change_here"]) is False
    assert r1["jump"] == pytest.approx(3.0)
    assert r1["rank"] == 1

    r2 = tbl.iloc[2]
    assert r2["nearest_break"] == "2003-04"
    assert r2["distance"] == -1
    assert bool(r2["dp_break_here"]) is False
    assert bool(r2["gmm_change_here"]) is True

    # K = 1 -> nearest_break is None, distance is missing, dp_break_here is False.
    eras_k1 = era_table(seasons, [], np.ones((5, 1)))
    tbl_k1 = candidate_table(jumps, eras_k1, candidates={"2002-03": "only"})
    assert tbl_k1.iloc[0]["nearest_break"] is None
    assert pd.isna(tbl_k1.iloc[0]["distance"])
    assert bool(tbl_k1.iloc[0]["dp_break_here"]) is False


def test_candidate_table_raises_on_unknown_season() -> None:
    seasons = ["2000-01", "2001-02", "2002-03"]
    z = pd.DataFrame({"x": [0.0, 1.0, 2.0]}, index=seasons)
    jumps = season_jumps(z)
    eras = era_table(seasons, [1], np.array([[0.9, 0.1], [0.1, 0.9], [0.1, 0.9]]))

    with pytest.raises(ValueError, match="1999-00"):
        candidate_table(jumps, eras, candidates={"1999-00": "missing"})

    with pytest.raises(ValueError, match="2000-01"):
        candidate_table(jumps, eras, candidates={"2000-01": "first season has no jump"})
