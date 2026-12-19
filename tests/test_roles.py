"""Tests for simnba.roles: fit, select, map and assign player roles."""

import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score
from synthetic import planted_gaussians

import simnba.roles as roles_mod
from simnba.clustering import WeightedGMM, load_model
from simnba.config import DUCKDB_PATH
from simnba.player_features import ROLE_FEATURES, Tier
from simnba.roles import FitConfig, RoleResult, fit_roles, fit_roles_from_frames, write_outputs

FAST = FitConfig(ks=(1, 2, 3, 4, 5, 6), cov_types=("diag", "full"), n_init=2)
SENTINEL = 12345.678
N_LATENT = len(ROLE_FEATURES["full"])

# Rows of a 4x4 Hadamard matrix tiled across the features: every pair of roles differs on half
# of the coordinates of any prefix whose length is a multiple of 4, so roles are separated by a
# direction spread over many features (rank-normal erases separation along one feature).
_H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float)


def planted_centres(amplitude: float = 1.5) -> np.ndarray:
    """Four role centres in the full-tier feature space."""
    return amplitude * np.tile(_H4, (1, N_LATENT // 4 + 1))[:, :N_LATENT]


def make_frames(
    tiers: tuple[Tier, ...],
    seasons: list[str],
    n: int,
    seed: int = 42,
    undefined_every: int | None = None,
) -> tuple[dict[Tier, pd.DataFrame], dict[tuple[str, int], int]]:
    """Synthetic tier frames from one latent draw; box/shots features are prefixes of full's."""
    centres = planted_centres()
    parts: list[pd.DataFrame] = []
    truth: dict[tuple[str, int], int] = {}
    for i, season in enumerate(seasons):
        x, lab = planted_gaussians(n, centres, 1.0, seed=seed + i)
        rng = np.random.default_rng(seed + 100 + i)
        df = pd.DataFrame(x, columns=list(ROLE_FEATURES["full"]))
        df.insert(0, "minutes", rng.gamma(0.8, 800.0, n) + 1.0)
        df.insert(0, "player_name", [f"p{season}-{j}" for j in range(n)])
        df.insert(0, "player_id", np.arange(n) + 1)
        df.insert(0, "season", season)
        parts.append(df)
        truth.update({(season, j + 1): int(lab[j]) for j in range(n)})
    base = pd.concat(parts, ignore_index=True)
    frames: dict[Tier, pd.DataFrame] = {}
    for tier in tiers:
        cols = list(ROLE_FEATURES[tier])
        f = base[["season", "player_id", "player_name", "minutes", *cols]].copy()
        f["defined"] = True
        if undefined_every is not None and tier == "full":
            bad = f.index[::undefined_every]
            f.loc[bad, "defined"] = False
            f.loc[bad, cols[-1]] = np.nan
        frames[tier] = f[["season", "player_id", "player_name", "minutes", "defined", *cols]]
    return frames, truth


# ---- shared fits -------------------------------------------------------------------------

REC_SEASONS = ["2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24"]


@pytest.fixture(scope="module")
def recovery() -> tuple[RoleResult, dict[tuple[str, int], int]]:
    frames, truth = make_frames(("box", "full"), REC_SEASONS, 300)
    res = fit_roles_from_frames(frames, train=REC_SEASONS[:5], heldout=REC_SEASONS[5:], config=FAST)
    return res, truth


SMALL_SEASONS = ["2018-19", "2019-20", "2020-21", "2021-22"]


@pytest.fixture(scope="module")
def small() -> RoleResult:
    frames, _ = make_frames(("box", "shots", "full"), SMALL_SEASONS, 300, undefined_every=7)
    return fit_roles_from_frames(
        frames, train=SMALL_SEASONS[:3], heldout=SMALL_SEASONS[3:], config=FAST
    )


# ---- recovery ----------------------------------------------------------------------------


def test_planted_centres_are_separated() -> None:
    c = planted_centres()
    d = np.linalg.norm(c[:, None] - c[None], axis=2)
    assert d[np.triu_indices(4, 1)].min() >= 5.0


def test_recovery_of_planted_roles(recovery: tuple[RoleResult, dict[tuple[str, int], int]]) -> None:
    res, truth = recovery
    print("selected full:", res.tiers["full"].model.k, res.tiers["full"].model.cov_type)
    a = res.assignments
    full = a[a["tier"] == "full"]
    planted = [truth[(s, p)] for s, p in zip(full["season"], full["player_id"], strict=True)]
    ari = adjusted_rand_score(planted, full["cluster"])
    print("full ARI:", ari)
    assert ari >= 0.9

    box = a[a["tier"] == "box"].set_index(["season", "player_id"])
    full_i = full.set_index(["season", "player_id"])
    m = res.tiers["box"].mapping
    assert m is not None
    for role in range(4):
        keys = [k for k, v in truth.items() if v == role and k in full_i.index]
        dom_box = int(box.loc[keys, "cluster"].mode().iloc[0])
        dom_full = int(full_i.loc[keys, "cluster"].mode().iloc[0])
        print("role", role, "box", dom_box, "full", dom_full, "M", m[dom_box, dom_full])
        assert m[dom_box, dom_full] >= 0.8


# ---- leakage -----------------------------------------------------------------------------


def test_heldout_weights_never_reach_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    frames, _ = make_frames(("box", "full"), SMALL_SEASONS, 100)
    heldout = SMALL_SEASONS[3]
    for f in frames.values():
        f.loc[f["season"] == heldout, "minutes"] = SENTINEL
    seen: list[np.ndarray] = []

    orig_select = roles_mod.select_model
    orig_fit = WeightedGMM.fit
    orig_split = roles_mod.split_half_ari
    orig_map = roles_mod.map_clusters

    def spy_select(x, w, *a, **k):  # type: ignore[no-untyped-def]
        seen.append(np.asarray(w))
        return orig_select(x, w, *a, **k)

    def spy_fit(self, x, w, *a, **k):  # type: ignore[no-untyped-def]
        seen.append(np.asarray(w))
        return orig_fit(self, x, w, *a, **k)

    def spy_split(x, w, *a, **k):  # type: ignore[no-untyped-def]
        seen.append(np.asarray(w))
        return orig_split(x, w, *a, **k)

    def spy_map(g1, g2, w, *a, **k):  # type: ignore[no-untyped-def]
        seen.append(np.asarray(w))
        return orig_map(g1, g2, w, *a, **k)

    monkeypatch.setattr(roles_mod, "select_model", spy_select)
    monkeypatch.setattr(WeightedGMM, "fit", spy_fit)
    monkeypatch.setattr(roles_mod, "split_half_ari", spy_split)
    monkeypatch.setattr(roles_mod, "map_clusters", spy_map)

    cfg = FitConfig(ks=(1, 2), cov_types=("diag",), n_init=1)
    res = fit_roles_from_frames(frames, train=SMALL_SEASONS[:3], heldout=[heldout], config=cfg)
    assert len(seen) > 4
    assert not any(np.isclose(w, SENTINEL).any() for w in seen)
    held = res.assignments[res.assignments["season"] == heldout]
    assert len(held) == 200  # 100 units in each of two tiers
    assert held["cluster"].notna().all()


# ---- contracts ---------------------------------------------------------------------------


def _keys(df: pd.DataFrame) -> set[tuple[str, int]]:
    return set(zip(df["season"], df["player_id"], strict=True))


def test_undefined_rows_excluded_and_counted(small: RoleResult) -> None:
    frames, _ = make_frames(("box", "shots", "full"), SMALL_SEASONS, 300, undefined_every=7)
    full = frames["full"]
    n_bad = int((~full["defined"]).sum())
    assert n_bad > 0
    t = small.tiers["full"]
    assert t.n_undefined == n_bad
    assert t.n_units == len(full) - n_bad
    assert small.tiers["box"].n_undefined == 0
    a = small.assignments
    assert not (_keys(full[~full["defined"]]) & _keys(a[a["tier"] == "full"]))


def test_best_tier(small: RoleResult) -> None:
    a = small.assignments
    full_keys = _keys(a[a["tier"] == "full"])
    for (season, pid), g in a.groupby(["season", "player_id"]):
        expected = "full" if (season, pid) in full_keys else "shots"
        assert set(g["best_tier"]) == {expected}
    assert set(a["best_tier"]) == {"full", "shots"}
    assert set(a["tier"]) == {"box", "shots", "full"}


def test_probability_columns_shapes_and_sums(small: RoleResult) -> None:
    a = small.assignments
    k_max = max(t.model.k for t in small.tiers.values())
    k_full = small.tiers["full"].model.k
    p_cols = [f"p_{i}" for i in range(k_max)]
    m_cols = [f"modern_p_{i}" for i in range(k_full)]
    assert [c for c in a.columns if c.startswith("p_")] == p_cols
    assert [c for c in a.columns if c.startswith("modern_p_")] == m_cols
    for tier, t in small.tiers.items():
        g = a[a["tier"] == tier]
        own = g[p_cols[: t.model.k]].to_numpy()
        assert np.allclose(own.sum(axis=1), 1.0)
        assert g[p_cols[t.model.k :]].isna().all().all()
        assert np.allclose(g[m_cols].to_numpy().sum(axis=1), 1.0)
        assert np.allclose(g["max_post"], own.max(axis=1))
        assert (g["cluster"] == own.argmax(axis=1)).all()
    full_g = a[a["tier"] == "full"]
    assert np.allclose(full_g[m_cols].to_numpy(), full_g[p_cols[:k_full]].to_numpy())


def test_mapping_shapes(small: RoleResult) -> None:
    k_full = small.tiers["full"].model.k
    assert small.tiers["full"].mapping is None
    for tier in ("box", "shots"):
        t = small.tiers[tier]
        assert t.mapping is not None and t.source_mass is not None
        assert t.mapping_entropy_bits is not None
        assert t.mapping.shape == (t.model.k, k_full)
        assert np.allclose(t.mapping.sum(axis=1), 1.0)
        assert t.source_mass.shape == (t.model.k,)
        assert t.mapping_entropy_bits.shape == (t.model.k,)


def test_no_mapping_without_full() -> None:
    frames, _ = make_frames(("box", "shots"), SMALL_SEASONS, 80)
    cfg = FitConfig(ks=(1, 2), cov_types=("diag",), n_init=1)
    res = fit_roles_from_frames(
        frames, train=SMALL_SEASONS[:3], heldout=SMALL_SEASONS[3:], config=cfg
    )
    assert all(t.mapping is None for t in res.tiers.values())
    assert not [c for c in res.assignments.columns if c.startswith("modern_p_")]


def test_centroids(small: RoleResult) -> None:
    for tier, t in small.tiers.items():
        c = t.centroids
        assert list(c.columns) == [
            "tier", "cluster", "feature", "raw_mean", "z_mean", "minutes_share", "n_units"
        ]  # fmt: skip
        assert set(c["feature"]) == set(ROLE_FEATURES[tier])
        per_cluster = c.groupby("cluster")[["minutes_share", "n_units"]].first()
        assert per_cluster["minutes_share"].sum() == pytest.approx(1.0)
        assert len(per_cluster) == t.model.k
        train = small.assignments
        train = train[(train["tier"] == tier) & train["season"].isin(t.train_seasons)]
        assert per_cluster["n_units"].sum() == len(train)


def test_selection_diagnostics(small: RoleResult) -> None:
    t = small.tiers["full"]
    assert list(t.top3.columns) == ["k", "cov_type", "bic", "delta_bic", "icl", "split_half_ari"]
    assert 1 <= len(t.top3) <= 3
    assert t.top3["delta_bic"].iloc[0] == 0.0
    assert (t.top3["delta_bic"].diff().dropna() >= 0).all()
    assert t.split_half_ari == t.top3["split_half_ari"].iloc[0]
    assert t.train_seasons == tuple(SMALL_SEASONS[:3])
    assert t.heldout_seasons == (SMALL_SEASONS[3],)


def test_heldout_loglik_table(small: RoleResult) -> None:
    t = small.tiers["full"]
    h = t.heldout_loglik
    assert list(h.columns) == ["season", "model", "baseline", "diff", "n_units"]
    assert list(h["season"]) == [SMALL_SEASONS[3], "pooled"]
    assert np.allclose(h["diff"], h["model"] - h["baseline"])
    assert t.baseline.k == 1 and t.baseline.cov_type == "full"
    # Planted roles are real structure, so the mixture must beat the one-Gaussian baseline.
    assert (h["diff"] > 0).all()


def test_empty_heldout() -> None:
    frames, _ = make_frames(("box",), SMALL_SEASONS[:3], 80)
    cfg = FitConfig(ks=(1, 2), cov_types=("diag",), n_init=1)
    res = fit_roles_from_frames(frames, train=SMALL_SEASONS[:3], heldout=[], config=cfg)
    h = res.tiers["box"].heldout_loglik
    assert h.empty
    assert list(h.columns) == ["season", "model", "baseline", "diff", "n_units"]
    assert len(res.assignments) == 240


def test_tier_seasons_respect_first_season() -> None:
    frames, _ = make_frames(("box", "full"), ["2011-12", "2012-13", "2013-14", "2014-15"], 300)
    cfg = FitConfig(ks=(1, 2), cov_types=("diag",), n_init=1)
    res = fit_roles_from_frames(
        frames, train=["2011-12", "2012-13", "2013-14"], heldout=["2014-15"], config=cfg
    )
    assert res.tiers["full"].train_seasons == ("2013-14",)
    assert res.tiers["box"].train_seasons == ("2011-12", "2012-13", "2013-14")
    full = res.tiers["full"]
    assert np.isnan(full.split_half_ari)
    assert full.top3["split_half_ari"].isna().all()
    assert any(w.startswith("full: split-half ARI undefined") for w in full.warnings)
    assert not any("split-half" in w for w in res.tiers["box"].warnings)


def test_tier_without_eligible_training_season_raises() -> None:
    frames, _ = make_frames(("full",), ["2011-12", "2012-13", "2013-14"], 50)
    with pytest.raises(ValueError, match="first season"):
        fit_roles_from_frames(frames, train=["2011-12", "2012-13"], heldout=["2013-14"])


def test_non_convergence_warning() -> None:
    frames, _ = make_frames(("box",), SMALL_SEASONS, 100)
    cfg = FitConfig(ks=(1, 2), cov_types=("diag",), n_init=1, max_iter=1)
    res = fit_roles_from_frames(frames, train=SMALL_SEASONS[:3], heldout=[], config=cfg)
    assert any("did not converge" in w for w in res.tiers["box"].warnings)


def test_no_shared_training_units_warns_and_skips_mapping() -> None:
    frames, _ = make_frames(("box", "full"), SMALL_SEASONS, 300)
    frames["full"]["player_id"] += 10_000  # no (season, player_id) shared with box
    res = fit_roles_from_frames(
        frames, train=SMALL_SEASONS[:3], heldout=SMALL_SEASONS[3:], config=FAST
    )
    assert res.tiers["box"].mapping is None
    assert any(
        "no training unit is defined in the full tier" in w for w in res.tiers["box"].warnings
    )
    assert res.assignments.loc[res.assignments["tier"] == "box", "modern_p_0"].isna().all()


def test_losing_to_baseline_is_warned() -> None:
    # Too few units for 34 features: the mixture overfits and loses to the 1-Gaussian baseline.
    frames, _ = make_frames(("box", "shots", "full"), SMALL_SEASONS, 120, undefined_every=7)
    res = fit_roles_from_frames(
        frames, train=SMALL_SEASONS[:3], heldout=SMALL_SEASONS[3:], config=FAST
    )
    losing = [t for t, r in res.tiers.items() if (r.heldout_loglik["diff"] < 0).any()]
    assert "full" in losing
    for tier, r in res.tiers.items():
        warned = any("loses to the 1-Gaussian baseline on held-out" in w for w in r.warnings)
        assert warned == (tier in losing)


def test_season_without_defined_rows_is_warned() -> None:
    frames, _ = make_frames(("box",), SMALL_SEASONS, 100)
    f = frames["box"]
    f.loc[f["season"] == SMALL_SEASONS[3], "defined"] = False
    f.loc[f["season"] == SMALL_SEASONS[3], "fga_pm"] = np.nan
    cfg = FitConfig(ks=(1, 2), cov_types=("diag",), n_init=1)
    res = fit_roles_from_frames(
        frames, train=SMALL_SEASONS[:3], heldout=SMALL_SEASONS[3:], config=cfg
    )
    t = res.tiers["box"]
    assert f"box: season {SMALL_SEASONS[3]} has no defined rows; excluded" in t.warnings
    assert t.heldout_loglik.empty
    assert t.n_undefined == 100


def test_top3_has_no_duplicate_models() -> None:
    cfg = FitConfig(ks=(1,), cov_types=("full", "tied", "diag"), n_init=1)
    frames, _ = make_frames(("box",), SMALL_SEASONS, 100)
    res = fit_roles_from_frames(frames, train=SMALL_SEASONS[:3], heldout=[], config=cfg)
    top = res.tiers["box"].top3
    assert len(top) == 2  # k=1 full and tied are the same model; diag differs
    assert list(top["cov_type"]).count("tied") == 0
    assert (top["split_half_ari"][top["k"] == 1] == 1.0).all()


def test_duplicate_unit_keys_rejected() -> None:
    frames, _ = make_frames(("box",), SMALL_SEASONS, 50)
    dup = pd.concat([frames["box"], frames["box"].iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="unique"):
        fit_roles_from_frames({"box": dup}, train=SMALL_SEASONS[:2], heldout=[])


def test_input_validation() -> None:
    frames, _ = make_frames(("box",), SMALL_SEASONS, 50)
    with pytest.raises(ValueError, match="overlap"):
        fit_roles_from_frames(frames, train=SMALL_SEASONS[:2], heldout=SMALL_SEASONS[1:3])
    with pytest.raises(ValueError, match="train"):
        fit_roles_from_frames(frames, train=[], heldout=SMALL_SEASONS[:1])
    bad = {"box": frames["box"].drop(columns=["fga_pm"])}
    with pytest.raises(ValueError, match="fga_pm"):
        fit_roles_from_frames(bad, train=SMALL_SEASONS[:2], heldout=[])


# ---- write_outputs -----------------------------------------------------------------------


def test_write_outputs_round_trip(small: RoleResult, tmp_path: Path) -> None:
    models, outputs = tmp_path / "models", tmp_path / "outputs"
    write_outputs(small, models, outputs)
    frames, _ = make_frames(("box", "shots", "full"), SMALL_SEASONS, 300, undefined_every=7)
    for tier, t in small.tiers.items():
        model, meta = load_model(models / f"roles_{tier}.json")
        x = np.random.default_rng(0).normal(size=(5, len(ROLE_FEATURES[tier])))
        assert np.allclose(model.predict_proba(x), t.model.predict_proba(x))
        assert set(meta) >= {
            "seed", "tier", "features", "train_seasons", "heldout_seasons", "transform",
            "git_commit", "created_at",
        }  # fmt: skip
        assert meta["seed"] == 42 and meta["tier"] == tier
        assert meta["features"] == list(ROLE_FEATURES[tier])
        assert meta["train_seasons"] == list(SMALL_SEASONS[:3])
    assign = pd.read_parquet(outputs / "roles_assign.parquet")
    assert len(assign) == len(small.assignments)
    cent = pd.read_parquet(outputs / "roles_centroids.parquet")
    assert set(cent["tier"]) == {"box", "shots", "full"}
    bic = pd.read_parquet(outputs / "roles_bic.parquet")
    assert set(bic["tier"]) == {"box", "shots", "full"} and "bic" in bic.columns
    mp = pd.read_parquet(outputs / "roles_mapping.parquet")
    assert list(mp.columns) == [
        "tier", "src_cluster", "tgt_cluster", "prob", "source_mass", "row_entropy_bits"
    ]  # fmt: skip
    assert set(mp["tier"]) == {"box", "shots"}
    sums = mp.groupby(["tier", "src_cluster"])["prob"].sum()
    assert np.allclose(sums, 1.0)
    summary = json.loads((outputs / "roles_summary.json").read_text())
    assert set(summary["tiers"]) == {"box", "shots", "full"}
    full = summary["tiers"]["full"]
    assert full["k"] == small.tiers["full"].model.k
    assert full["cov_type"] == small.tiers["full"].model.cov_type
    assert full["n_undefined"] == int((~frames["full"]["defined"]).sum())
    assert {"top3", "heldout_loglik", "split_half_ari", "n_units", "warnings"} <= set(full)
    assert summary["config"]["seed"] == 42
    assert not (outputs / "phase2_summary.json").exists()


# ---- real data ---------------------------------------------------------------------------


def _real_duckdb() -> Path | None:
    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    return path if path.exists() else None


@pytest.mark.skipif(_real_duckdb() is None, reason="needs the Phase 1 DuckDB")
def test_real_data_smoke() -> None:
    db = _real_duckdb()
    assert db is not None
    con = duckdb.connect(str(db), read_only=True)
    try:
        res = fit_roles(
            con,
            train=["2021-22", "2022-23"],
            heldout=["2023-24"],
            tiers=("box", "full"),
            config=FitConfig(ks=(1, 2, 3), cov_types=("diag",), n_init=1),
        )
    finally:
        con.close()
    a = res.assignments
    assert set(a["season"]) == {"2021-22", "2022-23", "2023-24"}
    prob_cols = [c for c in a.columns if c.startswith("p_")]
    for tier, t in res.tiers.items():
        own = a.loc[a["tier"] == tier, prob_cols[: t.model.k]]
        assert own.notna().all().all()
        print(tier, "k", t.model.k, t.model.cov_type, "\n", t.heldout_loglik)
    box = res.tiers["box"]
    assert box.mapping is not None
    assert np.allclose(box.mapping.sum(axis=1), 1.0)
    assert not a[[c for c in a.columns if c.startswith("modern_p_")]].isna().any().any()
