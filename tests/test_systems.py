"""Tests for simnba.systems: fit, select, map and assign team offence/defence systems."""

import json
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray
from scipy.stats import multivariate_normal
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from synthetic import planted_gaussians

from simnba import systems
from simnba.clustering import SeasonRankNormal, WeightedGMM, load_model
from simnba.config import DUCKDB_PATH, season_start_year, season_str
from simnba.systems import (
    FitConfig,
    SystemResult,
    fit_systems,
    fit_systems_from_frames,
    write_outputs,
)
from simnba.team_features import SYSTEM_FEATURES, Side, SystemTier

FAST = FitConfig(ks=(1, 2, 3, 4), cov_types=("diag", "full"), n_init=3, max_iter=200)
SEASONS = [season_str(y) for y in range(2016, 2024)]  # 8 seasons, the last is held out
TRAIN, HELDOUT = SEASONS[:7], SEASONS[7:]
TEAMS = 30
SIDES: tuple[Side, ...] = ("O", "D")
ALL_FEATURES = {f for feats in SYSTEM_FEATURES.values() for f in feats}


def planted_centers(d: int, amplitude: float = 1.6) -> NDArray[np.float64]:
    """Three centres over d features. Every feature separates every pair of centres.

    Feature j of centre k is ``amplitude * ((k + j) % 3 - 1)``, so any 3 consecutive features add
    6 * amplitude**2 to every squared pairwise distance.
    """
    j = np.arange(d)
    k = np.arange(3)[:, None]
    return amplitude * (((k + j) % 3) - 1).astype(float)


def unit_frame(
    tier: SystemTier, side: Side, x: NDArray[np.float64], seasons: Sequence[str]
) -> pd.DataFrame:
    """Team-season frame in team_features layout; ``x`` has the full tier's columns."""
    feats = SYSTEM_FEATURES[(tier, side)]
    full = SYSTEM_FEATURES[("full", side)]
    assert full[: len(feats)] == feats  # lower tiers are column prefixes of the full tier
    n = len(x)
    per = n // len(seasons)
    frame = pd.DataFrame(
        {
            "season": np.repeat(list(seasons), per),
            "team_id": np.tile(np.arange(1, per + 1), len(seasons)),
        }
    )
    frame["team_abbreviation"] = "T" + frame["team_id"].astype(str)
    frame["segment"] = 0
    frame["coach"] = None
    frame["n_games"] = 82
    frame["defined"] = True
    # Raw scale differs from the normal scores so raw_mean and z_mean are distinguishable.
    raw = pd.DataFrame(50.0 + 5.0 * x[:, : len(feats)], columns=list(feats))
    return pd.concat([frame, raw], axis=1)


def planted_frames(
    tiers: Sequence[SystemTier],
) -> tuple[dict[tuple[SystemTier, Side], pd.DataFrame], dict[Side, NDArray[np.int64]]]:
    """Planted systems over 8 seasons x 30 teams; labels per side in frame row order."""
    frames: dict[tuple[SystemTier, Side], pd.DataFrame] = {}
    labels: dict[Side, NDArray[np.int64]] = {}
    for i, side in enumerate(SIDES):
        d = len(SYSTEM_FEATURES[("full", side)])
        x, labels[side] = planted_gaussians(
            len(SEASONS) * TEAMS, planted_centers(d), 1.0, seed=42 + i
        )
        for tier in tiers:
            frames[(tier, side)] = unit_frame(tier, side, x, SEASONS)
    return frames, labels


@pytest.fixture(scope="module")
def recovery() -> tuple[SystemResult, dict[Side, NDArray[np.int64]]]:
    frames, labels = planted_frames(("box", "full"))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    return result, labels


def team_season_rows(result: SystemResult, tier: SystemTier, side: Side) -> pd.DataFrame:
    a = result.assignments
    rows = a[(a["tier"] == tier) & (a["side"] == side) & (a["unit"] == "team_season")]
    return rows.sort_values(["season", "team_id"]).reset_index(drop=True)


def p_cols(df: pd.DataFrame, prefix: str = "p_") -> list[str]:
    return [c for c in df.columns if c.startswith(prefix) and c[len(prefix) :].isdigit()]


# ------------------------------------------------------------------ recovery


def test_planted_centres_are_far_and_spread() -> None:
    for side in SIDES:
        c = planted_centers(len(SYSTEM_FEATURES[("full", side)]))
        dist = [np.linalg.norm(c[i] - c[j]) for i in range(3) for j in range(i + 1, 3)]
        assert min(dist) >= 5.0
        assert (np.abs(c[0] - c[1]) > 0).all()  # every feature separates the pair


def test_recovery_full_tier_and_mapping(
    recovery: tuple[SystemResult, dict[Side, NDArray[np.int64]]],
) -> None:
    result, labels = recovery
    for side in SIDES:
        rows = team_season_rows(result, "full", side)
        fitted = result.models[("full", side)]
        ari = adjusted_rand_score(labels[side], rows["cluster"])
        print(f"\nfull {side}: K={fitted.model.k} cov={fitted.model.cov_type} ARI={ari:.3f}")
        assert ari >= 0.9
        m = result.models[("box", side)].mapping
        assert m is not None
        print(f"box->full {side} dominant probabilities: {np.round(m.max(axis=1), 3)}")
        assert (m.max(axis=1) >= 0.8).all()
        assert np.allclose(m.sum(axis=1), 1.0)
    assert result.models[("full", "O")].mapping is None


def test_model_reports_baseline_and_top3(
    recovery: tuple[SystemResult, dict[Side, NDArray[np.int64]]],
) -> None:
    result, _ = recovery
    for fitted in result.models.values():
        assert fitted.n_units == TEAMS * len(SEASONS)
        assert fitted.n_undefined == 0
        assert fitted.baseline.k == 1
        assert list(fitted.heldout_loglik["season"]) == [*HELDOUT, "pooled"]
        assert len(fitted.top3) <= 3
        assert fitted.top3["delta_bic"].iloc[0] == 0.0
        assert {"icl", "split_half_ari", "bic"} <= set(fitted.top3.columns)
        assert fitted.split_half_ari == fitted.top3["split_half_ari"].iloc[0]


# ------------------------------------------------------------------ shapes and outputs


def test_posteriors_sum_to_one_and_cluster_is_argmax(
    recovery: tuple[SystemResult, dict[Side, NDArray[np.int64]]],
) -> None:
    result, _ = recovery
    a = result.assignments
    p = a[p_cols(a)].to_numpy(dtype=float)
    assert np.allclose(np.nansum(p, axis=1), 1.0)
    modern = a[p_cols(a, "modern_p_")].to_numpy(dtype=float)
    assert np.allclose(np.nansum(modern, axis=1), 1.0)
    assert (a["max_post"] <= 1.0 + 1e-9).all()
    box = team_season_rows(result, "box", "O")
    k = result.models[("box", "O")].model.k
    assert (box["cluster"] == box[[f"p_{j}" for j in range(k)]].to_numpy().argmax(axis=1)).all()


def test_centroids_shape_and_shares(
    recovery: tuple[SystemResult, dict[Side, NDArray[np.int64]]],
) -> None:
    result, _ = recovery
    for (tier, side), fitted in result.models.items():
        c = fitted.centroids
        assert set(c.columns) >= {
            "tier",
            "side",
            "cluster",
            "feature",
            "raw_mean",
            "z_mean",
            "share",
            "n_units",
        }
        assert len(c) == fitted.model.k * len(fitted.features)
        shares = c.drop_duplicates("cluster")["share"]
        assert shares.sum() == pytest.approx(1.0)
        assert (c["tier"] == tier).all() and (c["side"] == side).all()
        # raw features are 50 + 5 * x, so raw means stay near 50 and z means are in score units
        assert 30 < c["raw_mean"].mean() < 70
        assert c["z_mean"].abs().max() < 5


def test_write_outputs_round_trip(
    recovery: tuple[SystemResult, dict[Side, NDArray[np.int64]]], tmp_path: Path
) -> None:
    result, _ = recovery
    models_dir, outputs_dir = tmp_path / "models", tmp_path / "outputs"
    write_outputs(result, models_dir, outputs_dir)
    for (tier, side), fitted in result.models.items():
        model, meta = load_model(models_dir / f"systems_{side}_{tier}.json")
        assert np.allclose(model.means_, fitted.model.means_)
        for key in (
            "seed",
            "tier",
            "side",
            "features",
            "train_seasons",
            "heldout_seasons",
            "possession_coef",
            "transform",
            "git_commit",
            "created_at",
        ):
            assert key in meta, key
        assert meta["possession_coef"] == 0.44
        assert meta["seed"] == 42
        assert meta["tier"] == tier and meta["side"] == side
        assert meta["train_seasons"] == TRAIN and meta["heldout_seasons"] == HELDOUT
        assert str(meta["created_at"]).endswith("+00:00")
        d = len(fitted.features)
        q = fitted.pca.n_components_
        assert meta["pca_q"] == q == fitted.model.means_.shape[1]
        assert len(meta["pca_explained_variance_ratio"]) == q
        assert meta["pca_noise_variance"] == pytest.approx(fitted.pca.noise_variance_)
        assert np.allclose(meta["pca_mean"], fitted.pca.mean_) and len(meta["pca_mean"]) == d
        comps = np.asarray(meta["pca_components"])
        assert comps.shape == (q, d) and np.allclose(comps, fitted.pca.components_)
        assert meta["pa_axes"] == fitted.pa_axes
        assert meta["pa_permutations"] == 200
        assert len(meta["pa_eigenvalues"]) == d and len(meta["pa_null_mean"]) == d
        assert np.allclose(meta["pa_null_q95"], fitted.pa_null_q95)
        assert np.allclose(meta["pa_eigenvalues"], fitted.pa_eigenvalues)
    assign = pd.read_parquet(outputs_dir / "systems_assign.parquet")
    assert len(assign) == len(result.assignments)
    assert {"tier", "side"} <= set(pd.read_parquet(outputs_dir / "systems_bic.parquet").columns)
    assert not pd.read_parquet(outputs_dir / "systems_centroids.parquet").empty
    mapping = pd.read_parquet(outputs_dir / "systems_mapping.parquet")
    assert list(mapping.columns) == [
        "tier",
        "side",
        "src_cluster",
        "tgt_cluster",
        "prob",
        "source_mass",
        "row_entropy_bits",
    ]
    assert set(mapping["tier"]) == {"box"}
    assert mapping.groupby(["side", "src_cluster"])["prob"].sum().round(8).eq(1.0).all()
    summary = json.loads((outputs_dir / "systems_summary.json").read_text())
    assert summary["possession_coef"] == 0.44
    assert summary["config"]["seed"] == 42 and summary["config"]["ks"] == [1, 2, 3, 4]
    for entry in summary["models"]:
        assert len(entry["top3"]) >= 1 and "split_half_ari" in entry["top3"][0]
        held = {r["season"]: r for r in entry["heldout_loglik"]}
        assert set(held) == {*HELDOUT, "pooled"}
        assert {"model", "baseline", "pca_baseline", "diff", "diff_pca"} <= set(held["pooled"])
        assert entry["pca_q"] >= 1 and entry["pca_noise_variance"] > 0
        assert 0 < entry["pca_explained_variance_ratio_sum"] <= 1.0
        pa = entry["pa_axes"]
        assert pa >= 1
        assert len(entry["axis_variance_share"]) == pa
        assert all(len(v) == pa for v in entry["axis_loadings"].values())
        assert len(entry["axis_loadings"]) == len(SYSTEM_FEATURES[(entry["tier"], entry["side"])])
        assert {"se_diff", "se_diff_pca"} <= set(held["pooled"])
    assert not (outputs_dir / "phase2_summary.json").exists()


# ------------------------------------------------------------------ leakage


def test_heldout_rows_never_reach_fitting(monkeypatch: pytest.MonkeyPatch) -> None:
    """Held-out rows are marked after the rank-normal transform with a +1000 offset.

    Rank-normal scores lie within about +-4, so any array handed to a fitting function that
    contains a value above 100 holds a held-out row. The marker is added inside a
    SeasonRankNormal subclass, so it reaches exactly the rows the pipeline treats as held out.
    """
    heldout_seasons = set(HELDOUT)

    class Marked(SeasonRankNormal):
        def transform(self, df: pd.DataFrame) -> pd.DataFrame:
            out = super().transform(df)
            held = out["season"].isin(heldout_seasons)
            cols = [c for c in out.columns if c in ALL_FEATURES]
            out.loc[held, cols] = out.loc[held, cols] + 1000.0
            return out

    seen: dict[str, list[float]] = {}

    def spy(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            arrays = [np.asarray(a) for a in args if isinstance(a, np.ndarray) and a.ndim == 2]
            arrays += [np.asarray(v) for v in kwargs.values() if isinstance(v, np.ndarray)]
            peak = max((float(np.abs(a).max()) for a in arrays if a.size), default=0.0)
            seen.setdefault(name, []).append(peak)
            return fn(*args, **kwargs)

        return wrapper

    orig_fit = WeightedGMM.fit

    def fit_spy(self: WeightedGMM, x: Any, w: Any, init_means: Any = None) -> WeightedGMM:
        seen.setdefault("WeightedGMM.fit", []).append(float(np.abs(x).max()))
        return orig_fit(self, x, w, init_means)

    pca_rows: list[int] = []
    orig_pca_fit = PCA.fit

    def pca_fit_spy(self: PCA, x: Any, y: Any = None) -> PCA:
        seen.setdefault("PCA.fit", []).append(float(np.abs(x).max()))
        pca_rows.append(len(x))
        return orig_pca_fit(self, x, y)

    monkeypatch.setattr(PCA, "fit", pca_fit_spy)
    monkeypatch.setattr(systems, "SeasonRankNormal", Marked)
    monkeypatch.setattr(systems, "select_model", spy("select_model", systems.select_model))
    monkeypatch.setattr(systems, "split_half_ari", spy("split_half_ari", systems.split_half_ari))
    map_rows: list[int] = []
    orig_map = systems.map_clusters

    def map_spy(gamma_src: Any, gamma_tgt: Any, w: Any) -> Any:
        # posteriors lie in [0, 1], so the value marker cannot show here: check row counts
        map_rows.append(len(w))
        return orig_map(gamma_src, gamma_tgt, w)

    monkeypatch.setattr(systems, "map_clusters", map_spy)
    monkeypatch.setattr(WeightedGMM, "fit", fit_spy)

    frames, _ = planted_frames(("box", "full"))
    cfg = FitConfig(ks=(1, 2), cov_types=("diag",), n_init=1, max_iter=50)
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=cfg
    )
    # one call per side, each on the training team-seasons defined in both tiers only
    assert map_rows == [len(TRAIN) * TEAMS] * 2
    # the PCA sees the training team-seasons of each (tier, side) and nothing else
    assert pca_rows == [len(TRAIN) * TEAMS] * 4
    for name in ("select_model", "WeightedGMM.fit", "split_half_ari", "PCA.fit"):
        assert seen[name], f"{name} was never called"
        assert max(seen[name]) < 100.0, f"held-out rows reached {name}"
    # positive control: the marker is real, held-out rows are scored (hugely badly) afterwards
    pooled = result.models[("box", "O")].heldout_loglik.query("season == 'pooled'")
    assert float(pooled["model"].iloc[0]) < -1e3


def _fake_team_features(calls: list[dict[str, Any]]) -> Callable[..., pd.DataFrame]:
    """A team_features stand-in: planted frames per season, 2 segments per team on request."""

    def fake(
        con: Any,
        seasons: Sequence[str],
        tier: SystemTier,
        side: Side,
        coef: float,
        units: str = "team_season",
        segments: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        calls.append(
            {"tier": tier, "side": side, "seasons": list(seasons), "units": units, "coef": coef}
        )
        parts = []
        for season in seasons:
            d = len(SYSTEM_FEATURES[("full", side)])
            x, _ = planted_gaussians(
                TEAMS, planted_centers(d), 1.0, seed=season_start_year(season) + len(side)
            )
            part = unit_frame(tier, side, x, [season])
            if units == "segment":
                part = pd.concat([part.assign(segment=0), part.assign(segment=1)])
                part["coach"] = np.where(part["segment"] == 0, "A", "B")
            parts.append(part)
        return pd.concat(parts, ignore_index=True)

    return fake


def test_fit_systems_requests_only_tiers_and_training_coef(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    coef_calls: list[list[str]] = []

    def fake_coef(con: Any, seasons: Sequence[str]) -> float:
        coef_calls.append(list(seasons))
        return 0.41

    monkeypatch.setattr(systems, "team_features", _fake_team_features(calls))
    monkeypatch.setattr(systems, "fit_possession_coef", fake_coef)
    cfg = FitConfig(ks=(1, 2), cov_types=("diag",), n_init=2, max_iter=100)
    train = ["1995-96", "1996-97", "2013-14", "2014-15"]
    heldout = ["2015-16"]
    segs = pd.DataFrame({"season": ["2013-14", "2014-15", "2015-16", "1995-96"]})

    result = fit_systems(
        None,  # type: ignore[arg-type]
        train=train,
        heldout=heldout,
        tiers=("box", "full"),
        segments=segs,
        config=cfg,
    )

    assert coef_calls == [["1996-97", "2013-14", "2014-15"]]  # no held-out, none before 1996-97
    assert result.possession_coef == 0.41
    assert {c["tier"] for c in calls} == {"box", "full"}  # pbp never requested
    box_units = [c for c in calls if c["tier"] == "box" and c["units"] == "team_season"]
    assert box_units[0]["seasons"] == [*train, *heldout]
    full_units = [c for c in calls if c["tier"] == "full"]
    assert all(c["units"] == "team_season" for c in full_units)
    assert full_units[0]["seasons"] == ["2013-14", "2014-15", "2015-16"]
    assert all(c["coef"] == 0.41 for c in calls)
    seg_calls = [c for c in calls if c["units"] == "segment"]
    assert {c["tier"] for c in seg_calls} == {"box"}
    assert result.models[("box", "O")].mapping is not None
    assert result.models[("full", "O")].mapping is None
    assert set(result.assignments["unit"]) == {"team_season", "segment"}

    calls.clear()
    only_box = fit_systems(
        None,  # type: ignore[arg-type]
        train=train,
        heldout=heldout,
        tiers=("box",),
        segments=segs,
        config=cfg,
    )
    assert {c["tier"] for c in calls} == {"box"}
    assert set(only_box.models) == {("box", "O"), ("box", "D")}
    assert only_box.models[("box", "O")].mapping is None
    assert not p_cols(only_box.assignments, "modern_p_")


def test_fit_systems_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="1996-97"):
        fit_systems(None, train=["1990-91"], heldout=[])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tiers"):
        fit_systems(None, train=["2020-21"], heldout=[], tiers=())  # type: ignore[arg-type]


# ------------------------------------------------------------------ segments


def segment_frame(frames: dict[tuple[SystemTier, Side], pd.DataFrame]) -> pd.DataFrame:
    """Two-segment team-seasons in the held-out season (and one in a training season).

    Team 1: segment 0 sits on system 0's centre, segment 1 on system 2's (a system change).
    Team 2: both segments sit on system 1's centre (no change).
    Team 3 (training season): changes, so segments sit in a season the model was fitted on.
    The index deliberately collides with the team-season frame's index.
    """
    base = frames[("box", "O")]
    feats = list(SYSTEM_FEATURES[("box", "O")])
    c = planted_centers(len(SYSTEM_FEATURES[("full", "O")]))[:, : len(feats)]
    spec = [
        (HELDOUT[0], 1, 0, 0),
        (HELDOUT[0], 1, 1, 2),
        (HELDOUT[0], 2, 0, 1),
        (HELDOUT[0], 2, 1, 1),
        (TRAIN[0], 3, 0, 0),
        (TRAIN[0], 3, 1, 2),
    ]
    rows = []
    for season, team, seg, system in spec:
        row = base[(base["season"] == season) & (base["team_id"] == team)].iloc[0].copy()
        row["segment"] = seg
        row["coach"] = f"coach{seg}"
        row["n_games"] = 41
        row[feats] = 50.0 + 5.0 * c[system]
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)  # index 0..5 collides with base labels


def test_segments_are_assigned_never_fitted() -> None:
    frames, _ = planted_frames(("box",))
    seg = {("box", "O"): segment_frame(frames)}
    plain = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    with_seg = fit_systems_from_frames(
        frames,
        train=TRAIN,
        heldout=HELDOUT,
        possession_coef=0.44,
        segment_frames=seg,
        config=FAST,
    )
    a, b = plain.models[("box", "O")], with_seg.models[("box", "O")]
    assert np.array_equal(a.model.means_, b.model.means_)
    assert np.array_equal(a.model.covariances_, b.model.covariances_)
    assert np.array_equal(a.model.weights_, b.model.weights_)
    ts_plain = team_season_rows(plain, "box", "O")
    ts_with = team_season_rows(with_seg, "box", "O")
    assert (ts_plain["cluster"].to_numpy() == ts_with["cluster"].to_numpy()).all()

    rows = with_seg.assignments
    segs = rows[(rows["unit"] == "segment") & (rows["side"] == "O")]
    assert len(segs) == 6
    by_team = segs.groupby("team_id")["system_change"].all()
    assert bool(by_team[1]) is True
    assert bool(by_team[2]) is False
    assert bool(by_team[3]) is True
    labels = segs[segs["season"] == HELDOUT[0]].set_index(["team_id", "segment"])["cluster"]
    assert labels[(1, 0)] != labels[(1, 1)]
    assert labels[(2, 0)] == labels[(2, 1)]
    # the flag is on the team-season row too, and false for teams without segments
    ts = team_season_rows(with_seg, "box", "O")
    flag = ts[ts["season"] == HELDOUT[0]].set_index("team_id")["system_change"]
    assert bool(flag[1]) is True and bool(flag[2]) is False and bool(flag[4]) is False
    # defence has no segment frame, so it has only team-season rows
    d_rows = rows[rows["side"] == "D"]
    assert set(d_rows["unit"]) == {"team_season"}
    assert not d_rows["system_change"].any()
    p = segs[p_cols(segs)].to_numpy(dtype=float)
    assert np.allclose(np.nansum(p, axis=1), 1.0)


NO_REF = "1983-84"  # a season with no fitted team-season in the frames


def _fit_with_segments(seg: pd.DataFrame) -> SystemResult:
    frames, _ = planted_frames(("box",))
    return fit_systems_from_frames(
        frames,
        train=TRAIN,
        heldout=HELDOUT,
        possession_coef=0.44,
        segment_frames={("box", "O"): seg},
        config=FAST,
    )


def _no_reference_rows(seg: pd.DataFrame, defined: list[bool]) -> pd.DataFrame:
    extra = seg.iloc[: len(defined)].copy()
    extra["season"] = NO_REF
    extra["defined"] = defined
    extra.loc[~extra["defined"], "pace"] = np.nan
    return pd.concat([seg, extra], ignore_index=True)


def test_all_undefined_segments_in_a_season_without_team_seasons_are_only_undefined() -> None:
    frames, _ = planted_frames(("box",))
    seg = segment_frame(frames)
    base = _fit_with_segments(seg)
    result = _fit_with_segments(_no_reference_rows(seg, [False, False]))
    fitted = result.models[("box", "O")]
    assert "2 coach segments with undefined features were not assigned" in fitted.warnings
    assert fitted.n_unassigned_no_reference == 0
    assert not any(NO_REF in w for w in fitted.warnings)
    pd.testing.assert_frame_equal(result.assignments, base.assignments)


def test_defined_segment_in_a_season_without_team_seasons_is_unassigned_not_an_error() -> None:
    frames, _ = planted_frames(("box",))
    seg = segment_frame(frames)
    base = _fit_with_segments(seg)
    result = _fit_with_segments(_no_reference_rows(seg, [True, False]))
    fitted = result.models[("box", "O")]
    assert "1 coach segments with undefined features were not assigned" in fitted.warnings
    assert fitted.n_unassigned_no_reference == 1
    msgs = [w for w in fitted.warnings if "no fitted team-season" in w]
    assert len(msgs) == 1
    assert "O/box" in msgs[0] and NO_REF in msgs[0] and "1 defined segments" in msgs[0]
    # other seasons' assignments are identical to a run without the extra season
    pd.testing.assert_frame_equal(result.assignments, base.assignments)


def test_undefined_rows_are_excluded_and_counted() -> None:
    frames, _ = planted_frames(("box",))
    f = frames[("box", "O")]
    bad = f.index[[3, 40]]
    f.loc[bad, "defined"] = False
    f.loc[bad, "pace"] = np.nan
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    fitted = result.models[("box", "O")]
    assert fitted.n_undefined == 2
    assert fitted.n_units == len(f) - 2
    assert len(team_season_rows(result, "box", "O")) == len(f) - 2


def test_input_validation() -> None:
    frames, _ = planted_frames(("box",))
    with pytest.raises(ValueError, match="overlap"):
        fit_systems_from_frames(
            frames, train=TRAIN, heldout=[TRAIN[0]], possession_coef=0.44, config=FAST
        )
    with pytest.raises(ValueError, match="train"):
        fit_systems_from_frames(frames, train=[], heldout=HELDOUT, possession_coef=0.44)
    broken = {**frames, ("box", "O"): frames[("box", "O")].drop(columns="pace")}
    with pytest.raises(ValueError, match="pace"):
        fit_systems_from_frames(
            broken, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
        )


# ------------------------------------------------------------------ real data


def _real_duckdb() -> Path | None:
    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    return path if path.exists() else None


@pytest.mark.skipif(_real_duckdb() is None, reason="no DuckDB store")
def test_real_data_smoke_box_tier() -> None:
    path = _real_duckdb()
    assert path is not None
    con = duckdb.connect(str(path), read_only=True)
    result = fit_systems(
        con,
        train=["2021-22", "2022-23"],
        heldout=["2023-24"],
        tiers=("box",),
        config=FitConfig(ks=(1, 2), cov_types=("diag",), n_init=1),
    )
    print(f"\npossession_coef = {result.possession_coef:.4f}")
    assert 0.3 < result.possession_coef < 0.5
    for side in SIDES:
        rows = team_season_rows(result, "box", side)
        fitted = result.models[("box", side)]
        print(
            f"box {side}: {len(rows)} team-seasons, K={fitted.model.k}, "
            f"heldout={fitted.heldout_loglik.to_dict('records')}"
        )
        assert len(rows) == 3 * 30
        assert rows["cluster"].notna().all()


def test_meta_lists_only_seasons_used_by_the_tier(tmp_path: Path) -> None:
    """A tier with no rows (or no defined rows) in a training season must not claim it."""
    frames, _ = planted_frames(("box",))
    frames[("box", "O")] = frames[("box", "O")][lambda f: f["season"] != TRAIN[0]]
    d = frames[("box", "D")]
    d.loc[d["season"] == TRAIN[1], "defined"] = False
    d.loc[d["season"] == TRAIN[1], "pace"] = np.nan
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    assert result.models[("box", "O")].train_seasons == tuple(TRAIN[1:])
    assert result.models[("box", "D")].train_seasons == (TRAIN[0], *TRAIN[2:])
    write_outputs(result, tmp_path / "m", tmp_path / "o")
    _, meta = load_model(tmp_path / "m" / "systems_O_box.json")
    assert meta["train_seasons"] == TRAIN[1:]
    assert meta["heldout_seasons"] == HELDOUT
    summary = json.loads((tmp_path / "o" / "systems_summary.json").read_text())
    by_side = {m["side"]: m for m in summary["models"]}
    assert by_side["O"]["train_seasons"] == TRAIN[1:]


def test_warns_only_when_model_loses_to_baseline() -> None:
    frames, _ = planted_frames(("box",))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    for fitted in result.models.values():
        diff = fitted.heldout_loglik["model"] - fitted.heldout_loglik["baseline"]
        assert np.allclose(fitted.heldout_loglik["diff"], diff)
        lost = [w for w in fitted.warnings if "loses to the 1-Gaussian baseline" in w]
        assert bool((diff < 0).any()) == bool(lost)
        if lost:
            assert lost[0].startswith(f"{fitted.side}/{fitted.tier}: chosen model loses")


def test_warns_only_when_model_loses_to_pca_baseline() -> None:
    frames, _ = planted_frames(("box",))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    for fitted in result.models.values():
        held = fitted.heldout_loglik
        assert fitted.model.k > 1  # planted systems: K=1 is covered by its own test
        assert np.allclose(held["diff_pca"], held["model"] - held["pca_baseline"])
        lost = [w for w in fitted.warnings if "loses to the PCA-Gaussian baseline" in w]
        assert bool((held["diff_pca"] < 0).any()) == bool(lost)
        if lost:
            assert lost[0].startswith(f"{fitted.side}/{fitted.tier}: chosen model loses")
            assert " se " in lost[0]


def test_warning_text_when_baseline_wins() -> None:
    # One shared factor plus noise of very different size per feature: the PCA's isotropic
    # residual (and K=1 diag on scores) cannot beat K=1 full on the raw features: force a loss
    rng = np.random.default_rng(0)
    frames, _ = planted_frames(("box",))
    f = frames[("box", "O")]
    cols = list(SYSTEM_FEATURES[("box", "O")])
    base = rng.normal(size=(len(f), 1))
    noise_scale = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.8])
    f[cols] = 50.0 + 5.0 * (base + noise_scale * rng.normal(size=(len(f), len(cols))))
    cfg = FitConfig(ks=(1,), cov_types=("diag",), n_init=2, max_iter=100)
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=cfg
    )
    warnings = result.models[("box", "O")].warnings
    assert any(
        "O/box: chosen model loses to the 1-Gaussian baseline on held-out" in w for w in warnings
    )
    # the loss is quoted with its paired standard error, both to 3 significant digits
    assert any(re.search(r"\(diff -[\d.e+-]+, se [\d.e+-]+\)$", w) for w in warnings)


def test_segment_modern_posteriors_sum_to_one_when_full_is_fitted() -> None:
    frames, _ = planted_frames(("box", "full"))
    result = fit_systems_from_frames(
        frames,
        train=TRAIN,
        heldout=HELDOUT,
        possession_coef=0.44,
        segment_frames={("box", "O"): segment_frame(frames)},
        config=FAST,
    )
    a = result.assignments
    segs = a[a["unit"] == "segment"]
    assert len(segs) == 6
    modern = segs[p_cols(segs, "modern_p_")].to_numpy(dtype=float)
    assert np.allclose(np.nansum(modern, axis=1), 1.0)


# ------------------------------------------------------------------ reduced space (M5 amendment A)


def _fitted_pca(x: NDArray[np.float64], q: int) -> PCA:
    return PCA(n_components=q, svd_solver="full").fit(x)


def test_residual_loglik_matches_direct_generative_density() -> None:
    """log p_GMM(s) + residual term equals the Gaussian density of x = m + W s + e."""
    rng = np.random.default_rng(3)
    x = rng.normal(size=(60, 5)) @ rng.normal(size=(5, 5))
    pca = _fitted_pca(x, 2)
    s = pca.transform(x)
    gmm = WeightedGMM(1, "full", seed=42, n_init=2).fit(s, np.ones(len(s)))
    w = pca.components_.T
    cov = w @ gmm.covariances_[0] @ w.T + pca.noise_variance_ * (np.eye(5) - w @ w.T)
    direct = multivariate_normal(pca.mean_ + w @ gmm.means_[0], cov).logpdf(x)
    ours = gmm.score_samples(s) + systems._residual_loglik(x, pca)
    assert np.allclose(ours, direct, atol=1e-8)


def test_residual_term_is_zero_when_no_dimension_is_dropped() -> None:
    rng = np.random.default_rng(4)
    x = rng.normal(size=(50, 4)) @ rng.normal(size=(4, 4))
    pca = _fitted_pca(x, 4)
    assert np.array_equal(systems._residual_loglik(x, pca), np.zeros(50))
    s = pca.transform(x)
    on_scores = WeightedGMM(1, "full", seed=42, n_init=2).fit(s, np.ones(50))
    on_x = WeightedGMM(1, "full", seed=42, n_init=2).fit(x, np.ones(50))
    # an orthonormal rotation has Jacobian 1, so the unreduced log-likelihood is unchanged
    assert np.allclose(on_scores.score_samples(s), on_x.score_samples(x), atol=1e-6)


def subspace_frames(
    side: Side,
) -> tuple[dict[tuple[SystemTier, Side], pd.DataFrame], NDArray[np.int64]]:
    """Full-tier frame, d close to n: 3 systems differ only in a 2-dim subspace, noise correlated.

    d = 27 (O) or 22 (D) features against 7 x 30 = 210 training rows, so every full and tied
    configuration has p >= n_eff in the raw space.
    """
    d = len(SYSTEM_FEATURES[("full", side)])
    rng = np.random.default_rng(11 + len(side))
    basis, _ = np.linalg.qr(rng.normal(size=(d, 2)))
    centres2 = 8.0 * np.array([[1.0, 0.0], [-0.5, 0.87], [-0.5, -0.87]])
    labels = rng.integers(0, 3, size=len(SEASONS) * TEAMS)
    loadings = rng.normal(size=(d, 4))
    noise = rng.normal(size=(len(labels), 4)) @ loadings.T + 0.5 * rng.normal(size=(len(labels), d))
    x = centres2[labels] @ basis.T + noise
    return {("full", side): unit_frame("full", side, x, SEASONS)}, labels.astype(np.int64)


@pytest.mark.parametrize("side", SIDES)
def test_reduced_space_makes_full_covariances_selectable_when_d_is_close_to_n(side: Side) -> None:
    frames, labels = subspace_frames(side)
    cfg = FitConfig(ks=(1, 2, 3, 4), cov_types=("full", "tied", "diag"), n_init=3, max_iter=200)
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=cfg
    )
    fitted = result.models[("full", side)]
    d = len(fitted.features)
    q = fitted.pca.n_components_
    grid = fitted.grid
    finite_rich = grid[grid["cov_type"].isin(["full", "tied"]) & np.isfinite(grid["bic"])]
    ari = adjusted_rand_score(labels, team_season_rows(result, "full", side)["cluster"])
    print(f"\n{side}: d={d} q={q} K={fitted.model.k} {fitted.model.cov_type} ARI={ari:.3f}")
    assert q < d
    assert len(finite_rich) > 0
    assert ari >= 0.9


def test_assignment_projects_with_training_pca() -> None:
    frames, _ = planted_frames(("box",))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    fitted = result.models[("box", "O")]
    rows = team_season_rows(result, "box", "O")
    f = frames[("box", "O")].sort_values(["season", "team_id"]).reset_index(drop=True)
    feats = list(fitted.features)
    rank = SeasonRankNormal(42).fit(f.assign(_w=1.0), feats, "_w")
    x = rank.transform(f)[feats].to_numpy(dtype=float)
    expected = fitted.model.predict_proba(fitted.pca.transform(x))
    got = rows[[f"p_{j}" for j in range(fitted.model.k)]].to_numpy(dtype=float)
    assert np.allclose(got, expected, atol=1e-8)


def test_pca_failure_names_the_tier_and_side() -> None:
    """Minka's MLE needs at least as many training rows as features; the error says which model."""
    frames, _ = planted_frames(("full",))
    few = {key: f[(f["season"] != TRAIN[0]) | (f["team_id"] <= 20)] for key, f in frames.items()}
    with pytest.raises(ValueError, match=r"PCA\(mle\) failed for \(full, [OD]\)"):
        fit_systems_from_frames(
            few, train=[TRAIN[0]], heldout=HELDOUT, possession_coef=0.44, config=FAST
        )


def test_pca_with_no_components_is_rejected() -> None:
    """sklearn's MLE returns q = 0 when the spectrum is all zeros: not a usable model."""
    with (
        pytest.warns(RuntimeWarning, match="invalid value"),  # sklearn divides 0 by 0 variance
        pytest.raises(ValueError, match=r"\(box, O\).*no components"),
    ):
        systems._fit_pca(np.zeros((40, 5)), "box", "O")


def test_pca_with_zero_noise_variance_is_rejected() -> None:
    """Features with exactly zero spread give sigma^2 = 0: the residual density is undefined."""
    rng = np.random.default_rng(5)
    x = np.hstack([rng.normal(size=(40, 2)) @ rng.normal(size=(2, 2)), np.zeros((40, 3))])
    with pytest.raises(ValueError, match=r"\(pbp, D\).*noise variance"):
        systems._fit_pca(x, "pbp", "D")


def test_pca_with_numerically_zero_noise_variance_is_rejected() -> None:
    """Exact low-rank data gives sigma^2 ~ 1e-32, below the float rank tolerance of the spectrum."""
    rng = np.random.default_rng(5)
    x = rng.normal(size=(40, 2)) @ rng.normal(size=(2, 5))
    with pytest.raises(ValueError, match=r"\(box, D\).*noise variance"):
        systems._fit_pca(x, "box", "D")


def test_fit_pca_restores_the_sign_convention(monkeypatch: pytest.MonkeyPatch) -> None:
    """The explicit flip pins the convention even if sklearn's own svd_flip changes."""
    orig_fit = PCA.fit

    def negated(self: PCA, x: Any, y: Any = None) -> PCA:
        fitted = orig_fit(self, x, y)
        fitted.components_ = -fitted.components_
        return fitted

    monkeypatch.setattr(PCA, "fit", negated)
    rng = np.random.default_rng(9)
    pca = systems._fit_pca(rng.normal(size=(80, 6)) @ rng.normal(size=(6, 6)), "box", "O")
    comps = pca.components_
    assert (comps[np.arange(len(comps)), np.abs(comps).argmax(axis=1)] > 0).all()


def test_permutation_count_must_be_positive() -> None:
    with pytest.raises(ValueError, match="n_permutations"):
        systems._parallel_analysis(_latent_data(2), "O/box", 42, 0)
    frames, _ = planted_frames(("box",))
    cfg = FitConfig(ks=(1,), cov_types=("diag",), n_init=1, n_permutations=0)
    with pytest.raises(ValueError, match="n_permutations"):
        fit_systems_from_frames(
            frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=cfg
        )


# ------------------------------------------------------------------ review fixes


def _frame_x(
    frames: dict[tuple[SystemTier, Side], pd.DataFrame], fitted: Any
) -> tuple[pd.DataFrame, NDArray[np.float64]]:
    """Sorted frame and its rank-normal features, rebuilt the way the fit does it."""
    f = frames[(fitted.tier, fitted.side)].sort_values(["season", "team_id"]).reset_index(drop=True)
    feats = list(fitted.features)
    rank = SeasonRankNormal(42).fit(f.assign(_w=1.0), feats, "_w")
    return f, rank.transform(f)[feats].to_numpy(dtype=float)


def test_heldout_table_is_original_space_with_residual_term() -> None:
    frames, _ = planted_frames(("box",))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    for fitted in result.models.values():
        f, x = _frame_x(frames, fitted)
        held = f["season"].isin(HELDOUT).to_numpy()
        s = fitted.pca.transform(x)
        resid = systems._residual_loglik(x, fitted.pca)
        assert fitted.pca.n_components_ < x.shape[1] and np.abs(resid[held]).max() > 0
        per_unit = {
            "model": fitted.model.score_samples(s) + resid,
            "pca_baseline": fitted.pca_baseline.score_samples(s) + resid,
            "baseline": fitted.baseline.score_samples(x),
        }
        table = fitted.heldout_loglik.set_index("season")
        for season in [*HELDOUT, "pooled"]:
            mask = held if season == "pooled" else (f["season"] == season).to_numpy()
            for col, values in per_unit.items():
                assert table.loc[season, col] == pytest.approx(values[mask].mean(), abs=1e-9)


def test_k1_model_is_the_pca_gaussian_by_construction_and_se_is_paired() -> None:
    frames, _ = planted_frames(("box",))
    cfg = FitConfig(ks=(1,), cov_types=("full",), n_init=2, max_iter=100)
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=cfg
    )
    for fitted in result.models.values():
        held = fitted.heldout_loglik
        assert fitted.model.k == 1
        assert (held["diff_pca"] == 0.0).all() and (held["se_diff_pca"] == 0.0).all()
        assert not [w for w in fitted.warnings if "loses to the PCA-Gaussian" in w]
        note = (
            f"{fitted.side}/{fitted.tier}: chosen model is the PCA Gaussian (K=1); "
            "diff_pca is 0 by construction"
        )
        assert note in fitted.warnings
        f, x = _frame_x(frames, fitted)
        mask = f["season"].isin(HELDOUT).to_numpy()
        s = fitted.pca.transform(x)
        unit_diff = (
            fitted.model.score_samples(s) + systems._residual_loglik(x, fitted.pca)
        ) - fitted.baseline.score_samples(x)
        n = int(mask.sum())
        expected = float(np.std(unit_diff[mask], ddof=1) / np.sqrt(n))
        assert held.loc[held["season"] == "pooled", "se_diff"].iloc[0] == pytest.approx(expected)


def test_standard_error_is_nan_for_a_single_heldout_unit() -> None:
    frames, _ = planted_frames(("box",))
    frames = {
        key: f[(f["season"] != HELDOUT[0]) | (f["team_id"] == 1)] for key, f in frames.items()
    }
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    held = result.models[("box", "O")].heldout_loglik
    assert (held["n_units"] == 1).all()
    assert held["se_diff"].isna().all() and held["se_diff_pca"].isna().all()


def test_centroid_z_mean_is_the_model_component_mean_in_feature_space() -> None:
    frames, _ = planted_frames(("box",))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    for fitted in result.models.values():
        expected = fitted.pca.mean_ + fitted.model.means_ @ fitted.pca.components_
        c = fitted.centroids.pivot(index="cluster", columns="feature", values="z_mean")
        assert np.allclose(c[list(fitted.features)].to_numpy(), expected)


def test_components_are_signed_so_the_largest_loading_is_positive() -> None:
    frames, _ = planted_frames(("box", "full"))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    for fitted in result.models.values():
        comps = fitted.pca.components_
        biggest = comps[np.arange(len(comps)), np.abs(comps).argmax(axis=1)]
        assert (biggest > 0).all()
    rng = np.random.default_rng(8)
    pca = systems._fit_pca(rng.normal(size=(80, 6)) @ rng.normal(size=(6, 6)), "box", "O")
    biggest = pca.components_[np.arange(len(pca.components_)), np.abs(pca.components_).argmax(1)]
    assert (biggest > 0).all()


def _latent_data(n_factors: int, seed: int = 0) -> NDArray[np.float64]:
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(300, 10))
    if n_factors == 0:
        return noise
    scores = rng.normal(size=(300, n_factors))
    x = 3.0 * scores @ rng.normal(size=(n_factors, 10)) + noise
    return (x - x.mean(axis=0)) / x.std(axis=0)  # unit variance, as after the M1 transform


def test_parallel_analysis_finds_planted_axes_and_is_deterministic() -> None:
    eig, null_mean, null_q95, pa = systems._parallel_analysis(_latent_data(2), "O/box", 42, 200)
    assert pa == 2
    assert len(eig) == len(null_mean) == len(null_q95) == 10 and (np.diff(eig) <= 0).all()
    assert (null_q95 >= null_mean).all()
    again = systems._parallel_analysis(_latent_data(2), "O/box", 42, 200)
    assert np.array_equal(eig, again[0]) and np.array_equal(null_mean, again[1])
    assert np.array_equal(null_q95, again[2])
    other = systems._parallel_analysis(_latent_data(2), "D/full", 42, 200)
    assert not np.array_equal(null_mean, other[1])  # the null is distinct per side x tier


def test_parallel_analysis_false_positive_rate_on_pure_noise_is_small() -> None:
    """The 95th-percentile null gives a first axis on about 5% of noise draws: allow up to 4/20."""
    hits = [
        systems._parallel_analysis(_latent_data(0, seed), "O/box", 42, 200)[3] >= 1
        for seed in range(20)
    ]
    print(f"\npure-noise draws with pa_axes >= 1: {sum(hits)} of 20")
    assert sum(hits) <= 4


def test_axis_scores_are_assigned_to_units_and_segments() -> None:
    frames, _ = planted_frames(("box", "full"))
    seg = segment_frame(frames)
    result = fit_systems_from_frames(
        frames,
        train=TRAIN,
        heldout=HELDOUT,
        possession_coef=0.44,
        segment_frames={("box", "O"): seg},
        config=FAST,
    )
    a = result.assignments
    axis_cols = [c for c in a.columns if re.fullmatch(r"axis_\d+", c)]
    assert len(axis_cols) == max(m.pa_axes for m in result.models.values())
    for (tier, side), fitted in result.models.items():
        assert fitted.pa_axes >= 1
        rows = team_season_rows(result, tier, side)
        f, x = _frame_x(frames, fitted)
        expected = fitted.pca.transform(x)[:, : fitted.pa_axes]
        got = rows[axis_cols[: fitted.pa_axes]].to_numpy(dtype=float)
        assert np.allclose(got, expected)
        assert rows[axis_cols[fitted.pa_axes :]].isna().all().all()
    box = result.models[("box", "O")]
    seg_rows = a[(a["unit"] == "segment") & (a["side"] == "O")]
    f, _ = _frame_x(frames, box)
    reference = SeasonRankNormal(42).fit(f.assign(_w=1.0), list(box.features), "_w")
    kept = seg.copy()
    kept.index = pd.RangeIndex(len(kept)) + len(f)
    s = box.pca.transform(reference.transform(kept)[list(box.features)].to_numpy(dtype=float))
    got = seg_rows[axis_cols[: box.pa_axes]].to_numpy(dtype=float)
    assert np.allclose(got, s[:, : box.pa_axes])
    assert seg_rows[axis_cols[box.pa_axes :]].isna().all().all()


def test_parallel_analysis_above_q_is_capped_with_a_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real = systems._parallel_analysis

    def too_many(x: Any, label: str, seed: int, n_perm: int) -> Any:
        eig, null_mean, null_q95, _ = real(x, label, seed, n_perm)
        return eig, null_mean, null_q95, 99

    monkeypatch.setattr(systems, "_parallel_analysis", too_many)
    frames, _ = planted_frames(("box",))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    for fitted in result.models.values():
        assert fitted.pa_axes == fitted.pca.n_components_
        assert any("parallel analysis" in w for w in fitted.warnings)


def test_no_axes_means_no_axis_columns_and_a_warning(monkeypatch: pytest.MonkeyPatch) -> None:
    real = systems._parallel_analysis

    def none(x: Any, label: str, seed: int, n_perm: int) -> Any:
        eig, null_mean, null_q95, _ = real(x, label, seed, n_perm)
        return eig, null_mean, null_q95, 0

    monkeypatch.setattr(systems, "_parallel_analysis", none)
    frames, _ = planted_frames(("box",))
    result = fit_systems_from_frames(
        frames, train=TRAIN, heldout=HELDOUT, possession_coef=0.44, config=FAST
    )
    assert not [c for c in result.assignments.columns if c.startswith("axis_")]
    for fitted in result.models.values():
        assert fitted.pa_axes == 0
        assert any("no style axis" in w for w in fitted.warnings)
