"""Tests for the weighted GMM, rank-normal transform, selection, mapping and stability."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.metrics import adjusted_rand_score
from sklearn.mixture import GaussianMixture
from synthetic import planted_gaussians

from simnba.clustering import (
    SeasonRankNormal,
    WeightedGMM,
    heldout_mean_loglik,
    kish_n_eff,
    load_model,
    map_clusters,
    row_entropy_bits,
    save_model,
    select_model,
    split_half_ari,
)


def _centers(k: int, d: int = 6, sep: float = 4.0) -> np.ndarray:
    """Cluster centres on distinct axes, each at least ``sep`` from the others."""
    c = np.zeros((k, d))
    for i in range(1, k):
        c[i, (i - 1) % d] = sep * (1 if i <= d else -1)
    return c


# ---------------------------------------------------------------- SeasonRankNormal


def _rn_frame(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "season": np.where(np.arange(n) % 2 == 0, "2022-23", "2023-24"),
            "x": rng.gamma(2.0, size=n),
            "w": rng.uniform(0.5, 3.0, size=n),
        }
    )


def test_rank_normal_weighted_mean_zero_per_season() -> None:
    df = _rn_frame()
    out = SeasonRankNormal().fit(df, ["x"], "w").transform(df)
    for _, g in out.groupby("season"):
        w = df.loc[g.index, "w"]
        assert abs(np.average(g["x"], weights=w)) < 0.05


def test_rank_normal_monotone_across_distinct_values() -> None:
    df = pd.DataFrame(
        {"season": "2022-23", "x": [1.0, 2.0, 2.0, 3.0, 5.0], "w": [1.0, 1.0, 2.0, 1.0, 1.0]}
    )
    out = SeasonRankNormal().fit(df, ["x"], "w").transform(df)["x"].to_numpy()
    assert out[0] < min(out[1], out[2]) and max(out[1], out[2]) < out[3] < out[4]
    assert np.all(np.isfinite(out))


def test_rank_normal_shift_invariant_and_seasons_independent() -> None:
    df = _rn_frame()
    base = SeasonRankNormal().fit(df, ["x"], "w").transform(df)
    shifted = df.copy()
    shifted.loc[shifted["season"] == "2023-24", "x"] += 100.0
    out = SeasonRankNormal().fit(shifted, ["x"], "w").transform(shifted)
    np.testing.assert_allclose(out["x"], base["x"])


def test_rank_normal_interpolates_and_clamps() -> None:
    df = pd.DataFrame({"season": "2022-23", "x": [1.0, 2.0, 3.0, 4.0], "w": 1.0})
    t = SeasonRankNormal().fit(df, ["x"], "w")
    new = pd.DataFrame({"season": "2022-23", "x": [2.5, -50.0, 50.0], "w": 1.0})
    out = t.transform(new)["x"].to_numpy()
    ref = t.transform(df)["x"].to_numpy()
    assert ref[1] < out[0] < ref[2]
    assert out[1] == ref[0]
    assert out[2] == ref[-1]


def test_rank_normal_untied_hazen_and_tied_inside_block() -> None:
    df = pd.DataFrame({"season": "2022-23", "x": [1.0, 2.0, 2.0, 3.0], "w": [1.0, 1.0, 2.0, 2.0]})
    out = SeasonRankNormal().fit(df, ["x"], "w").transform(df)["x"].to_numpy()
    assert out[0] == pytest.approx(norm.ppf(0.5 / 6))
    assert out[3] == pytest.approx(norm.ppf((4 + 1.0) / 6))
    lo, hi = norm.ppf([1 / 6, 4 / 6])  # the tie block spans weighted ECDF (1/6, 4/6)
    assert lo < out[1] < hi and lo < out[2] < hi
    assert out[1] != out[2]


def _zero_inflated(n: int = 4000, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = np.where(rng.random(n) < 0.25, 0.0, rng.gamma(2.0, size=n) + 0.1)
    return pd.DataFrame({"season": "2022-23", "x": x, "w": rng.uniform(0.5, 3.0, size=n)})


def test_rank_normal_ties_are_randomized_and_standard_normal() -> None:
    df = _zero_inflated()
    out = SeasonRankNormal().fit(df, ["x"], "w").transform(df)["x"]
    assert out.nunique() == len(out)  # no repeated values despite 25% exact zeros
    mean = np.average(out, weights=df["w"])
    sd = np.sqrt(np.average((out - mean) ** 2, weights=df["w"]))
    assert abs(mean) < 0.05
    assert abs(sd - 1.0) < 0.05


def test_rank_normal_deterministic_and_seed_recorded() -> None:
    df = _zero_inflated(500)
    a = SeasonRankNormal().fit(df, ["x"], "w").transform(df)
    b = SeasonRankNormal().fit(df, ["x"], "w").transform(df)
    c = SeasonRankNormal(seed=7).fit(df, ["x"], "w")
    pd.testing.assert_frame_equal(a, b)
    assert c.seed == 7
    assert not np.array_equal(a["x"], c.transform(df)["x"])


def test_rank_normal_reference_rows_round_trip_by_index() -> None:
    df = _zero_inflated(500)
    t = SeasonRankNormal().fit(df, ["x"], "w")
    full = t.transform(df)
    rows = [5, 1, 3]
    pd.testing.assert_frame_equal(t.transform(df.iloc[rows]), full.iloc[rows])


def test_rank_normal_new_tied_value_lands_inside_block() -> None:
    df = pd.DataFrame({"season": "2022-23", "x": [0.0] * 5 + [1.0, 2.0, 3.0, 4.0, 5.0], "w": 1.0})
    t = SeasonRankNormal().fit(df, ["x"], "w")
    new = pd.DataFrame({"season": "2022-23", "x": [0.0] * 20, "w": 1.0}, index=range(100, 120))
    out = t.transform(new)["x"].to_numpy()
    assert np.all((out > norm.ppf(0.0)) & (out < norm.ppf(0.5)))
    assert len(set(out)) > 1
    np.testing.assert_array_equal(out, t.transform(new)["x"].to_numpy())  # deterministic


def test_rank_normal_rejects_inf() -> None:
    df = pd.DataFrame({"season": "2022-23", "x": [1.0, np.inf, 2.0], "w": 1.0})
    with pytest.raises(ValueError, match="inf"):
        SeasonRankNormal().fit(df, ["x"], "w")


def test_rank_normal_nan_passthrough_and_excluded_from_fit() -> None:
    df = pd.DataFrame({"season": "2022-23", "x": [1.0, np.nan, 2.0, 3.0], "w": 1.0})
    out = SeasonRankNormal().fit(df, ["x"], "w").transform(df)["x"]
    assert np.isnan(out.iloc[1])
    assert out.iloc[[0, 2, 3]].notna().all()
    assert out.iloc[2] == pytest.approx(0.0)  # median of the 3 non-NaN values


def test_rank_normal_unseen_season_raises() -> None:
    df = pd.DataFrame({"season": "2022-23", "x": [1.0, 2.0], "w": 1.0})
    t = SeasonRankNormal().fit(df, ["x"], "w")
    with pytest.raises(ValueError, match="2021-22"):
        t.transform(df.assign(season="2021-22"))


def test_rank_normal_only_cols_replaced_and_index_kept() -> None:
    df = _rn_frame(20)
    df.index = pd.Index(range(100, 120))
    out = SeasonRankNormal().fit(df, ["x"], "w").transform(df)
    assert out.index.equals(df.index)
    pd.testing.assert_series_equal(out["w"], df["w"])


# ---------------------------------------------------------------- WeightedGMM basics


def test_n_params_formulas() -> None:
    x, _ = planted_gaussians(300, _centers(3, 4), 1.0)
    w = np.ones(len(x))
    k, d = 3, 4
    expected = {
        "full": (k - 1) + k * d + k * d * (d + 1) // 2,
        "tied": (k - 1) + k * d + d * (d + 1) // 2,
        "diag": (k - 1) + 2 * k * d,
    }
    for cov, p in expected.items():
        assert WeightedGMM(k, cov, n_init=1).fit(x, w).n_params() == p  # type: ignore[arg-type]


def test_kish_n_eff() -> None:
    assert kish_n_eff(np.ones(10)) == pytest.approx(10.0)
    assert kish_n_eff(np.array([1.0, 3.0])) == pytest.approx(16 / 10)


@pytest.mark.parametrize("bad", ["zero", "negative", "nan"])
def test_bad_weights_raise(bad: str) -> None:
    x, _ = planted_gaussians(50, _centers(2, 3), 1.0)
    w = np.ones(50)
    w[3] = {"zero": 0.0, "negative": -1.0, "nan": np.nan}[bad]
    with pytest.raises(ValueError):
        WeightedGMM(2, "full", n_init=1).fit(x, w)


def test_nan_in_x_raises() -> None:
    x, _ = planted_gaussians(50, _centers(2, 3), 1.0)
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        WeightedGMM(2, "full", n_init=1).fit(x, np.ones(50))


def test_k1_is_single_gaussian() -> None:
    x, _ = planted_gaussians(500, _centers(1, 3), 2.0)
    m = WeightedGMM(1, "full", n_init=1).fit(x, np.ones(500))
    np.testing.assert_allclose(m.means_[0], x.mean(0), atol=1e-8)
    np.testing.assert_allclose(m.covariances_[0], np.cov(x.T, bias=True), atol=1e-4)
    assert m.weights_[0] == pytest.approx(1.0)


def test_weights_equal_replication() -> None:
    x, _ = planted_gaussians(240, _centers(3, 4), 1.0)
    w = np.tile([1.0, 2.0, 3.0], 80)
    xd = np.repeat(x, w.astype(int), axis=0)
    init = _centers(3, 4) + 0.3
    for cov in ("full", "tied", "diag"):
        a = WeightedGMM(3, cov, tol=1e-12).fit(x, w, init_means=init)  # type: ignore[arg-type]
        b = WeightedGMM(3, cov, tol=1e-12).fit(  # type: ignore[arg-type]
            xd, np.ones(len(xd)), init_means=init
        )
        np.testing.assert_allclose(a.weights_, b.weights_, atol=1e-6)
        np.testing.assert_allclose(a.means_, b.means_, atol=1e-6)
        np.testing.assert_allclose(a.covariances_, b.covariances_, atol=1e-6)


@pytest.mark.parametrize("cov", ["full", "tied", "diag"])
def test_agrees_with_sklearn(cov: str) -> None:
    centers = _centers(3, 4, sep=3.0)
    x, _ = planted_gaussians(900, centers, 1.0)
    init = centers + 0.2
    ref = GaussianMixture(
        3, covariance_type=cov, means_init=init, tol=1e-10, max_iter=1000, reg_covar=1e-6
    ).fit(x)
    ours = WeightedGMM(3, cov, tol=1e-10, max_iter=1000).fit(  # type: ignore[arg-type]
        x, np.ones(900), init_means=init
    )
    assert abs(ours.score_samples(x).mean() - ref.score(x)) < 1e-3


def test_determinism() -> None:
    x, _ = planted_gaussians(400, _centers(3, 4), 1.0)
    w = np.linspace(0.5, 2, 400)
    a = WeightedGMM(3, "full", n_init=3).fit(x, w)
    b = WeightedGMM(3, "full", n_init=3).fit(x, w)
    np.testing.assert_array_equal(a.means_, b.means_)
    np.testing.assert_array_equal(a.covariances_, b.covariances_)


def test_predict_proba_rows_sum_to_one() -> None:
    x, _ = planted_gaussians(300, _centers(3, 4), 1.0)
    m = WeightedGMM(3, "tied", n_init=2).fit(x, np.ones(300))
    np.testing.assert_allclose(m.predict_proba(x).sum(1), 1.0)


# ---------------------------------------------------------------- select_model


def test_select_model_recovers_planted_k3() -> None:
    x, y = planted_gaussians(3000, _centers(3, 6, 6.0), 1.0)  # Bayes-optimal ARI ~0.99
    best, grid = select_model(
        x, np.ones(3000), ks=range(1, 7), cov_types=("full", "diag"), n_init=2
    )
    assert best.k == 3
    assert adjusted_rand_score(y, best.predict_proba(x).argmax(1)) >= 0.95
    assert list(grid.columns) == [
        "k",
        "cov_type",
        "bic",
        "loglik",
        "n_params",
        "converged",
        "degenerate",
        "min_mass",
        "min_eff_members",
        "min_var_ratio",
        "n_failed_starts",
        "icl",
    ]
    assert grid["bic"].is_monotonic_increasing


def test_select_model_single_gaussian_picks_k1() -> None:
    rng = np.random.default_rng(1)
    x = rng.normal(size=(1500, 4))
    best, _ = select_model(x, np.ones(1500), ks=range(1, 5), cov_types=("full", "diag"), n_init=2)
    assert best.k == 1


def test_downweighted_cluster_drops_out() -> None:
    x, y = planted_gaussians(3000, _centers(3, 6, 4.0), 1.0)
    w = np.where(y == 2, 1e-6, 1.0)
    best, _ = select_model(x, w, ks=range(1, 6), cov_types=("full",), n_init=2)
    assert best.k == 2


def test_max_iter_one_not_converged() -> None:
    x, _ = planted_gaussians(500, _centers(3, 4), 1.5)
    m = WeightedGMM(3, "full", max_iter=1, n_init=1).fit(x, np.ones(500))
    assert not m.converged_
    assert m.n_iter_ == 1


def test_select_model_grid_flags_nonconvergence() -> None:
    x, _ = planted_gaussians(500, _centers(3, 4), 1.5)
    _, grid = select_model(
        x, np.ones(500), ks=range(2, 4), cov_types=("full",), n_init=1, max_iter=1
    )
    assert not grid["converged"].any()


def test_select_model_includes_tied() -> None:
    x, y = planted_gaussians(1500, _centers(3, 4, 6.0), 1.0)
    best, grid = select_model(x, np.ones(1500), ks=range(1, 5), cov_types=("tied",), n_init=2)
    assert set(grid["cov_type"]) == {"tied"}
    assert best.k == 3 and best.cov_type == "tied"


def test_infeasible_configs_listed_with_inf_bic() -> None:
    x, _ = planted_gaussians(40, _centers(2, 5), 1.0)
    _, grid = select_model(x, np.ones(40), ks=range(1, 5), cov_types=("full",), n_init=1)
    bad = grid[np.isinf(grid["bic"])]
    assert len(grid) == 4
    assert len(bad) >= 1
    assert (bad["n_params"] >= 40).all()
    assert not bad["converged"].any()


# ---------------------------------------------------------------- mapping


def test_map_clusters_recovers_planted_mapping() -> None:
    rng = np.random.default_rng(0)
    n = 4000
    src = rng.integers(0, 4, n)
    truth = np.array([0, 0, 1, 2])  # src clusters 0,1 -> tgt 0; 2 -> 1; 3 -> 2
    g_src = np.eye(4)[src]
    g_tgt = np.eye(3)[truth[src]]
    w = rng.uniform(1, 2, n)
    m, mass = map_clusters(g_src, g_tgt, w)
    np.testing.assert_allclose(m, np.eye(3)[truth], atol=0.05)
    np.testing.assert_allclose(m.sum(1), 1.0)
    np.testing.assert_allclose(mass, g_src.T @ w)


def test_map_clusters_empty_source_row_uniform_with_zero_mass() -> None:
    g_src = np.array([[1.0, 0.0], [1.0, 0.0]])
    g_tgt = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    m, mass = map_clusters(g_src, g_tgt, np.ones(2))
    np.testing.assert_allclose(m[1], 1 / 3)
    np.testing.assert_allclose(mass, [2.0, 0.0])


def test_map_clusters_validates_inputs() -> None:
    g = np.eye(2)
    with pytest.raises(ValueError):
        map_clusters(g, g[:1], np.ones(2))  # row-count mismatch
    with pytest.raises(ValueError):
        map_clusters(g, g, np.ones(3))  # weight length mismatch
    with pytest.raises(ValueError):
        map_clusters(g, np.full((2, 2), 0.4), np.ones(2))  # target rows do not sum to 1


def test_row_entropy_bits() -> None:
    np.testing.assert_allclose(row_entropy_bits(np.eye(3)), 0.0)
    np.testing.assert_allclose(row_entropy_bits(np.full((1, 4), 0.25)), [2.0])


def test_heldout_mean_loglik_weighted() -> None:
    x, _ = planted_gaussians(300, _centers(2, 3), 1.0)
    m = WeightedGMM(2, "full", n_init=1).fit(x, np.ones(300))
    w = np.linspace(1, 2, 300)
    assert heldout_mean_loglik(m, x, w) == pytest.approx(np.average(m.score_samples(x), weights=w))


def test_heldout_mean_loglik_validates_inputs() -> None:
    x, _ = planted_gaussians(100, _centers(2, 3), 1.0)
    m = WeightedGMM(2, "full", n_init=1).fit(x, np.ones(100))
    with pytest.raises(ValueError):
        heldout_mean_loglik(m, x, np.zeros(100))
    x[0, 0] = np.nan
    with pytest.raises(ValueError):
        heldout_mean_loglik(m, x, np.ones(100))


# ---------------------------------------------------------------- split half


def _season_labels(n: int, n_seasons: int = 6) -> np.ndarray:
    years = 2015 + (np.arange(n) % n_seasons)
    return np.array([f"{y}-{(y + 1) % 100:02d}" for y in years])


def test_split_half_ari_high_on_separated_data() -> None:
    x, _ = planted_gaussians(1800, _centers(3, 6, 5.0), 1.0)
    ari = split_half_ari(x, np.ones(1800), _season_labels(1800), 3, "full")
    assert ari > 0.9


def test_split_half_ari_negative_control_single_gaussian() -> None:
    rng = np.random.default_rng(5)
    x = rng.normal(size=(1800, 6))
    ari = split_half_ari(x, np.ones(1800), _season_labels(1800), 3, "full")
    xs, _ = planted_gaussians(1800, _centers(3, 6, 5.0), 1.0)
    planted = split_half_ari(xs, np.ones(1800), _season_labels(1800), 3, "full")
    assert ari < 0.5
    assert planted - ari > 0.4


def test_split_half_ari_empty_half_raises() -> None:
    x, _ = planted_gaussians(200, _centers(2, 3, 5.0), 1.0)
    seasons = np.array(["2015-16"] * 200)
    with pytest.raises(ValueError, match="half"):
        split_half_ari(x, np.ones(200), seasons, 2, "full")


# ---------------------------------------------------------------- persistence


def test_save_load_round_trip(tmp_path: Path) -> None:
    x, _ = planted_gaussians(400, _centers(3, 4), 1.0)
    for cov in ("full", "tied", "diag"):
        m = WeightedGMM(3, cov, n_init=2).fit(x, np.ones(400))  # type: ignore[arg-type]
        path = tmp_path / f"{cov}.json"
        meta = {"tier": "box", "seasons": ["2023-24"], "n": 400}
        save_model(path, m, meta)
        m2, meta2 = load_model(path)
        np.testing.assert_allclose(m2.means_, m.means_)
        np.testing.assert_allclose(m2.covariances_, m.covariances_)
        np.testing.assert_allclose(m2.predict_proba(x), m.predict_proba(x))
        assert meta2 == meta
        assert (m2.seed, m2.n_init, m2.max_iter, m2.tol, m2.reg_covar) == (42, 2, 500, 1e-6, 1e-6)
        assert m2.converged_ == m.converged_
        assert m2.n_failed_starts_ == m.n_failed_starts_ == 0
        assert m2.loglik_ == pytest.approx(m.loglik_)
    assert not list(tmp_path.glob("*.tmp"))


# ---------------------------------------------------------------- BIC scale, degeneracy, starts


def test_bic_invariant_to_weight_scale_and_unweighted_matches_formula() -> None:
    x, _ = planted_gaussians(400, _centers(3, 4), 1.0)
    w = np.linspace(0.5, 3.0, 400)
    m = WeightedGMM(3, "full", n_init=1).fit(x, w)
    assert m.bic(x, w) == pytest.approx(m.bic(x, 17.0 * w), rel=1e-12)
    m1 = WeightedGMM(3, "full", n_init=1).fit(x, np.ones(400))
    expected = -2.0 * m1.score_samples(x).sum() + m1.n_params() * np.log(400)
    assert m1.bic(x, np.ones(400)) == pytest.approx(expected)


def test_bic_uses_effective_sample_size_for_likelihood() -> None:
    x, _ = planted_gaussians(400, _centers(3, 4), 1.0)
    w = np.linspace(0.5, 3.0, 400)
    m = WeightedGMM(3, "diag", n_init=1).fit(x, w)
    n_eff = kish_n_eff(w)
    mean_ll = np.average(m.score_samples(x), weights=w)
    expected = -2.0 * n_eff * mean_ll + m.n_params() * np.log(n_eff)
    assert m.bic(x, w) == pytest.approx(expected)


def _probe_a() -> tuple[np.ndarray, np.ndarray]:
    """N(0, I5) plus one heavy point far away: a component can collapse onto that point."""
    rng = np.random.default_rng(11)
    x = np.vstack([rng.normal(size=(1500, 5)), np.full((1, 5), 6.0)])
    w = np.concatenate([np.ones(1500), [50.0]])
    return x, w


def test_degenerate_component_on_heavy_point_is_flagged_and_not_selected() -> None:
    x, w = _probe_a()
    m2 = WeightedGMM(2, "full", n_init=3).fit(x, w)
    assert m2.degenerate_
    assert m2.min_eff_members_ < 6
    assert m2.min_var_ratio_ > 0
    best, grid = select_model(x, w, ks=range(1, 4), cov_types=("full", "diag"), n_init=3)
    assert best.k == 1
    assert not best.degenerate_
    flagged = grid[grid["degenerate"]]
    assert len(flagged) >= 1
    assert np.isinf(flagged["bic"]).all()


def _selected_k(z: np.ndarray, w: np.ndarray, reg_covar: float) -> int:
    scored = []
    for cov in ("full", "diag"):
        for k in range(1, 6):
            m = WeightedGMM(k, cov, n_init=2, reg_covar=reg_covar).fit(z, w)  # type: ignore[arg-type]
            if not m.degenerate_:
                scored.append((m.bic(z, w), k))
    return min(scored)[1]


def test_selection_with_25pct_ties_does_not_depend_on_reg_covar() -> None:
    # Structureless data with 25% exact zeros in one feature. With tied rows collapsed to one
    # point, a component sat on that point and the chosen k moved with reg_covar (4 at 1e-6,
    # 3 at 1e-2); with randomized ties the answer is k=1 for both.
    rng = np.random.default_rng(2)
    n = 2000
    df = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    df["a"] = np.where(rng.random(n) < 0.25, 0.0, rng.gamma(2, size=n) + 0.1)
    df["season"] = "2022-23"
    df["w"] = rng.uniform(0.5, 3.0, n)
    z = SeasonRankNormal().fit(df, list("abcd"), "w").transform(df)[list("abcd")].to_numpy()
    assert [_selected_k(z, df["w"].to_numpy(), r) for r in (1e-6, 1e-2)] == [1, 1]


def test_failed_start_is_skipped_and_counted(monkeypatch: pytest.MonkeyPatch) -> None:
    x, _ = planted_gaussians(300, _centers(2, 3, 6.0), 1.0)
    orig = WeightedGMM._run_em
    calls = {"n": 0}

    def flaky(self: WeightedGMM, *args: object, **kwargs: object) -> object:
        calls["n"] += 1
        if calls["n"] == 1:
            raise np.linalg.LinAlgError("planted failure")
        return orig(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(WeightedGMM, "_run_em", flaky)
    m = WeightedGMM(2, "full", n_init=3).fit(x, np.ones(300))
    assert m.n_failed_starts_ == 1


def test_all_starts_failing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(self: WeightedGMM, *args: object, **kwargs: object) -> object:
        raise np.linalg.LinAlgError("planted failure")

    monkeypatch.setattr(WeightedGMM, "_run_em", broken)
    x, _ = planted_gaussians(100, _centers(2, 3), 1.0)
    with pytest.raises(ValueError, match="singular"):
        WeightedGMM(2, "full", n_init=2).fit(x, np.ones(100))


@pytest.mark.parametrize("cov", ["full", "tied", "diag"])
def test_em_loglik_is_monotone(cov: str) -> None:
    x, _ = planted_gaussians(600, _centers(3, 4, 3.0), 1.5)
    w = np.linspace(0.5, 2.0, 600)
    m = WeightedGMM(3, cov, n_init=1, tol=1e-10).fit(x, w)  # type: ignore[arg-type]
    trace = np.asarray(m.loglik_trace_)
    assert len(trace) >= 3
    assert np.all(np.diff(trace) >= -1e-9)


def test_unfitted_model_has_working_repr() -> None:
    assert "WeightedGMM(k=3" in repr(WeightedGMM(3, "full"))


def test_probe_a_with_tied_in_grid_selects_k1_and_flags_tied_k2() -> None:
    x, w = _probe_a()
    best, grid = select_model(x, w, ks=range(1, 4), cov_types=("full", "tied", "diag"), n_init=3)
    assert best.k == 1
    row = grid[(grid["cov_type"] == "tied") & (grid["k"] == 2)].iloc[0]
    assert bool(row["degenerate"])
    assert np.isinf(row["bic"])


# ---------------------------------------------------------------- N1, N2, M1 -> M2 pipeline


def test_rank_normal_tie_draws_keyed_by_feature_name_not_position() -> None:
    df = _zero_inflated(500).assign(y=lambda d: d["x"] * 2.0)
    a = SeasonRankNormal().fit(df, ["x", "y"], "w").transform(df)
    b = SeasonRankNormal().fit(df, ["y", "x"], "w").transform(df)
    np.testing.assert_array_equal(a["x"], b["x"])
    np.testing.assert_array_equal(a["y"], b["y"])


def _icl_fixture() -> tuple[np.ndarray, np.ndarray, WeightedGMM]:
    x, _ = planted_gaussians(600, _centers(3, 4, 2.5), 1.5)
    w = np.linspace(0.5, 3.0, 600)
    return x, w, WeightedGMM(3, "full", n_init=2).fit(x, w)


def test_icl_matches_hand_computation_and_is_at_least_bic() -> None:
    x, w, m = _icl_fixture()
    gamma = m.predict_proba(x)
    ent = -np.sum(gamma * np.log(np.where(gamma > 0, gamma, 1.0)), axis=1)
    wt = w * len(w) / w.sum()
    expected = m.bic(x, w) + 2.0 * (kish_n_eff(w) / len(w)) * float(np.sum(wt * ent))
    assert m.icl(x, w) == pytest.approx(expected)
    assert m.icl(x, w) >= m.bic(x, w)


def test_icl_equals_bic_for_k1_and_is_scale_invariant() -> None:
    x, w, m = _icl_fixture()
    k1 = WeightedGMM(1, "full", n_init=1).fit(x, w)
    assert k1.icl(x, w) == pytest.approx(k1.bic(x, w))
    assert m.icl(x, 17.0 * w) == pytest.approx(m.icl(x, w), rel=1e-12)


def test_select_model_grid_has_icl_column() -> None:
    x, w = _probe_a()
    _, grid = select_model(x, w, ks=range(1, 3), cov_types=("full",), n_init=2)
    assert "icl" in grid.columns
    ok = grid[~grid["degenerate"]]
    assert (ok["icl"] >= ok["bic"] - 1e-9).all()
    assert np.isinf(grid[grid["degenerate"]]["icl"]).all()


def test_rank_normal_then_select_model_recovers_planted_k2() -> None:
    n, d = 3000, 6
    centers = np.zeros((2, d))
    # Euclidean distance 5 along the diagonal. Separating on one axis only is erased by the
    # rank-normal (a bimodal marginal becomes Gaussian); the structure must be joint.
    centers[1] = 5.0 / np.sqrt(d)
    x, y = planted_gaussians(n, centers, 1.0, seed=42)
    rng = np.random.default_rng(42)
    df = pd.DataFrame(x, columns=[f"f{i}" for i in range(d)])
    df["season"] = "2022-23"
    df["w"] = rng.gamma(0.8, 800.0, size=n) + 1.0
    cols = [f"f{i}" for i in range(d)]
    z = SeasonRankNormal().fit(df, cols, "w").transform(df)[cols].to_numpy()
    best, _ = select_model(
        z, df["w"].to_numpy(), ks=range(1, 7), cov_types=("full", "diag"), n_init=2
    )
    ari = adjusted_rand_score(y, best.predict_proba(z).argmax(1))
    assert best.k == 2
    assert ari >= 0.9
