"""Tests for simnba.phase2: the Phase 2 runner (orchestration) and the Markdown report.

Models are fitted on small synthetic frames with each module's ``fit_*_from_frames`` and a fast
config, written with each module's ``write_outputs``; the CLI is driven with every data access
monkeypatched, so no DuckDB content, coach cache or network is needed.
"""

import json
import math
import os
import re
import shutil
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest
from conftest import real_duckdb
from numpy.typing import NDArray
from synthetic import planted_centers, planted_gaussians
from test_pbp_features import make_con as make_pbp_con
from test_pbp_features import shot as pbp_shot

from simnba import bref_coaches, config, phase2
from simnba import roles as roles_mod
from simnba import systems as systems_mod
from simnba.config import DUCKDB_PATH, season_str
from simnba.player_features import ROLE_FEATURES
from simnba.roles import RoleResult, fit_roles_from_frames
from simnba.systems import SystemResult, fit_systems_from_frames
from simnba.team_features import SYSTEM_FEATURES, Side, SystemTier

ROLE_FAST = roles_mod.FitConfig(ks=(1, 2, 3), cov_types=("diag",), n_init=1)
SYS_FAST = systems_mod.FitConfig(ks=(1, 2, 3), cov_types=("diag",), n_init=1, n_permutations=20)
ROLE_SEASONS = ["2018-19", "2019-20", "2020-21", "2021-22"]
SYS_SEASONS = [season_str(y) for y in range(2016, 2024)]
SYS_TRAIN, SYS_HELDOUT = SYS_SEASONS[:7], SYS_SEASONS[7:]
TEAMS = 30
SIDES: tuple[Side, ...] = ("O", "D")
COEF = 0.44

_H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=float)


# ------------------------------------------------------------------ synthetic fits


def make_role_frames() -> dict[Any, pd.DataFrame]:
    n_feat = len(ROLE_FEATURES["full"])
    centres = 1.5 * np.tile(_H4, (1, n_feat // 4 + 1))[:, :n_feat]
    parts = []
    for i, season in enumerate(ROLE_SEASONS):
        x, _ = planted_gaussians(80, centres, 1.0, seed=42 + i)
        rng = np.random.default_rng(142 + i)
        df = pd.DataFrame(x, columns=list(ROLE_FEATURES["full"]))
        df.insert(0, "minutes", rng.gamma(0.8, 800.0, 80) + 1.0)
        df.insert(0, "player_name", [f"p{j}" for j in range(80)])
        df.insert(0, "player_id", np.arange(80) + 1)
        df.insert(0, "season", season)
        parts.append(df)
    base = pd.concat(parts, ignore_index=True)
    frames = {}
    for tier in ("box", "full"):
        cols = list(ROLE_FEATURES[tier])
        f = base[["season", "player_id", "player_name", "minutes", *cols]].copy()
        f["defined"] = True
        frames[tier] = f[["season", "player_id", "player_name", "minutes", "defined", *cols]]
    return frames


def unit_frame(
    tier: SystemTier, side: Side, x: NDArray[np.float64], seasons: Sequence[str]
) -> pd.DataFrame:
    feats = SYSTEM_FEATURES[(tier, side)]
    per = len(x) // len(seasons)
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
    raw = pd.DataFrame(50.0 + 5.0 * x[:, : len(feats)], columns=list(feats))
    return pd.concat([frame, raw], axis=1)


def segment_frame(base: pd.DataFrame, side: Side) -> pd.DataFrame:
    """Two-segment team-seasons: teams 1 and 3 change system, team 2 does not."""
    feats = list(SYSTEM_FEATURES[("box", side)])
    c = planted_centers(len(SYSTEM_FEATURES[("full", side)]))[:, : len(feats)]
    spec = [
        (SYS_HELDOUT[0], 1, 0, 0),
        (SYS_HELDOUT[0], 1, 1, 2),
        (SYS_HELDOUT[0], 2, 0, 1),
        (SYS_HELDOUT[0], 2, 1, 1),
        (SYS_TRAIN[0], 3, 0, 0),
        (SYS_TRAIN[0], 3, 1, 2),
    ]
    rows = []
    for season, team, seg, system in spec:
        row = base[(base["season"] == season) & (base["team_id"] == team)].iloc[0].copy()
        row["segment"] = seg
        row["coach"] = f"coach{seg}"
        row["n_games"] = 41
        row[feats] = 50.0 + 5.0 * c[system]
        rows.append(row)
    return pd.DataFrame(rows).reset_index(drop=True)


def fit_systems_synthetic(
    tiers: Sequence[SystemTier], config: systems_mod.FitConfig = SYS_FAST
) -> SystemResult:
    frames: dict[tuple[SystemTier, Side], pd.DataFrame] = {}
    for i, side in enumerate(SIDES):
        d = len(SYSTEM_FEATURES[("full", side)])
        x, _ = planted_gaussians(len(SYS_SEASONS) * TEAMS, planted_centers(d), 1.0, seed=42 + i)
        for tier in tiers:
            frames[(tier, side)] = unit_frame(tier, side, x, SYS_SEASONS)
    segs = {("box", s): segment_frame(frames[("box", s)], s) for s in SIDES}
    return fit_systems_from_frames(
        frames,
        train=SYS_TRAIN,
        heldout=SYS_HELDOUT,
        possession_coef=COEF,
        segment_frames=segs,
        config=config,
    )


@dataclass
class Fits:
    roles: RoleResult
    systems: SystemResult  # box + full, with coach segments
    systems_k1: SystemResult  # box only, K forced to 1


@pytest.fixture(scope="module")
def fits() -> Fits:
    roles = fit_roles_from_frames(
        make_role_frames(), train=ROLE_SEASONS[:3], heldout=ROLE_SEASONS[3:], config=ROLE_FAST
    )
    k1 = systems_mod.FitConfig(ks=(1,), cov_types=("diag",), n_init=1, n_permutations=20)
    return Fits(roles, fit_systems_synthetic(("box", "full")), fit_systems_synthetic(("box",), k1))


# ------------------------------------------------------------------ fakes for the CLI


PROBLEMS = [
    "2000-01 AAA: BR-only change; consecutive-order assumption unverified",
    "2001-02 BBB: orphan CSV row, name not in BR: ['Zed']",
    "2002-03 CCC: count mismatch for Amy: CSV 3 games, BR 4",
    "2003-04 DDD: BR-only change; consecutive-order assumption unverified",
]


def fake_positions(roles: RoleResult) -> pd.DataFrame:
    a = roles.assignments
    keys = a[a["tier"] == "full"][["season", "player_id"]].drop_duplicates()
    pos = np.array(["G", "F", "C"])[keys["player_id"].to_numpy() % 3]
    rows = pd.concat(
        [
            keys.assign(position=pos),
            keys.assign(position=pos),
            keys.assign(position=""),  # empty values are ignored
        ],
        ignore_index=True,
    )
    return rows


def fake_coverage() -> pd.DataFrame:
    seasons = [season_str(y) for y in range(1979, 1987)]
    return pd.DataFrame(
        {
            "season": seasons,
            "n_team_seasons": 23,
            "n_incomplete": [23, 21, 18, 12, 9, 5, 0, 0],
            "n_player_seasons": 400,
            "median_box_coverage": np.linspace(0.31, 0.93, 8),
            "min_box_coverage": np.linspace(0.05, 0.4, 8),
        }
    )


class Run:
    """Outcome of one ``phase2.main`` call with every data access faked."""

    def __init__(
        self,
        out: Path,
        calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]],
        segments: pd.DataFrame,
    ):
        self.segments = segments
        self.out = out
        self.calls = calls
        self.models = out / "models"
        self.outputs = out / "outputs"
        self.report = out / "phase2.md"
        self.names = out / "cluster_names.csv"

    @property
    def order(self) -> list[str]:
        return [c[0] for c in self.calls]

    def call(self, name: str) -> tuple[tuple[Any, ...], dict[str, Any]]:
        return next((a, k) for n, a, k in self.calls if n == name)

    def text(self) -> str:
        return self.report.read_text()


def run_main(
    tmp: Path,
    monkeypatch: pytest.MonkeyPatch,
    fits: Fits,
    *,
    sys_result: SystemResult | None = None,
    extra: Sequence[str] = ("--system-tiers", "box,full"),
    names: str | None = None,
) -> Run:
    calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []
    result = sys_result if sys_result is not None else fits.systems
    sentinel_bref = pd.DataFrame({"bref": [1]})
    sentinel_segments = pd.DataFrame(
        [
            {"season": season, "team_id": team, "segment": seg}
            for season, team in [(SYS_HELDOUT[0], 1), (SYS_HELDOUT[0], 2), (SYS_TRAIN[0], 3)]
            + [(SYS_HELDOUT[0], 4)]
            for seg in (0, 1)
        ]
    )
    team_games = pd.DataFrame(
        {
            "season": ["2020-21"],
            "team_id": [1],
            "team_abbreviation": ["AAA"],
            "game_id": ["g1"],
            "game_date": [pd.Timestamp("2021-01-01")],
            "wl": ["W"],
        }
    )

    def recording(name: str, ret: Any) -> Callable[..., Any]:
        def fake(*args: Any, **kwargs: Any) -> Any:
            calls.append((name, args, kwargs))
            return ret

        return fake

    for attr, ret in {
        "played_team_games": team_games,
        "load_bref_coaches": sentinel_bref,
        "bref_segments": sentinel_segments,
        "reconcile_coaches": list(PROBLEMS),
        "fit_roles": fits.roles,
        "fit_systems": result,
        "roster_positions": fake_positions(fits.roles),
        "early_coverage": fake_coverage(),
        "pbp_unknown_share": pd.DataFrame(
            {
                "season": ["2007-08", "2008-09"],
                "unknown_fga": [30, 10],
                "total_fga": [3000, 4000],
                "share": [0.01, 0.0025],
            }
        ),
    }.items():
        monkeypatch.setattr(phase2, attr, recording(attr, ret))
    db = tmp / "empty.duckdb"
    duckdb.connect(str(db)).close()
    names_path = tmp / "cluster_names.csv"
    if names is not None:
        names_path.write_text(names)
    argv = [
        "--db",
        str(db),
        "--models-dir",
        str(tmp / "models"),
        "--outputs-dir",
        str(tmp / "outputs"),
        "--report",
        str(tmp / "phase2.md"),
        "--names",
        str(names_path),
        *extra,
    ]
    assert phase2.main(argv) == 0
    return Run(tmp, calls, sentinel_segments)


@pytest.fixture(scope="module")
def run(fits: Fits, tmp_path_factory: pytest.TempPathFactory) -> Run:
    # patches are undone when the context exits, so the real functions are back for other tests
    with pytest.MonkeyPatch.context() as mp:
        return run_main(tmp_path_factory.mktemp("run"), mp, fits)


def section(text: str, heading: str) -> str:
    """Body of the Markdown section whose heading line starts with ``heading``."""
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(heading))
    level = len(heading) - len(heading.lstrip("#"))
    end = len(lines)
    for j in range(start + 1, len(lines)):
        m = re.match(r"^(#+) ", lines[j])
        if m and len(m.group(1)) <= level:
            end = j
            break
    return "\n".join(lines[start:end])


# ------------------------------------------------------------------ (b) orchestration


def test_constants_match_the_plan() -> None:
    assert phase2.TRAIN_SEASONS[0] == "1979-80"
    assert phase2.TRAIN_SEASONS[-1] == "2023-24"
    assert len(phase2.TRAIN_SEASONS) == 45
    assert phase2.TRAIN_SEASONS == tuple(config.season_range("1979-80", config.TRAIN_LAST))
    assert phase2.HELDOUT_SEASONS == ("2024-25", "2025-26")


def test_call_order_and_arguments(run: Run, fits: Fits) -> None:
    assert run.order == [
        "played_team_games",
        "load_bref_coaches",
        "bref_segments",
        "reconcile_coaches",
        "fit_roles",
        "fit_systems",
        "roster_positions",
        "early_coverage",
    ]
    all_seasons = [*phase2.TRAIN_SEASONS, *phase2.HELDOUT_SEASONS]
    (_, seasons), _ = run.call("played_team_games")
    assert list(seasons) == all_seasons
    (seasons,), kw = run.call("load_bref_coaches")
    assert list(seasons) == all_seasons
    assert kw == {"cache_root": None}  # --bref-cache not given: the default cache is used

    (bref, games), _ = run.call("bref_segments")
    assert list(bref.columns) == ["bref"]
    assert "wl" not in games.columns

    (bref, changes, games, wl), _ = run.call("reconcile_coaches")
    assert "wl" not in games.columns
    assert list(wl.columns) == ["season", "team_id", "game_id", "wl"]
    assert {"outgoing_coach", "incoming_coach"} <= set(changes.columns)

    _, kw = run.call("fit_roles")
    assert tuple(kw["train"]) == phase2.TRAIN_SEASONS
    assert tuple(kw["heldout"]) == phase2.HELDOUT_SEASONS
    assert tuple(kw["tiers"]) == ("box", "shots", "full")
    assert kw["config"].seed == 42

    _, kw = run.call("fit_systems")
    assert tuple(kw["train"]) == phase2.TRAIN_SEASONS
    assert tuple(kw["heldout"]) == phase2.HELDOUT_SEASONS
    assert tuple(kw["tiers"]) == ("box", "full")
    assert kw["segments"] is run.segments
    assert kw["config"].seed == 42

    (_, positions_seasons), _ = run.call("roster_positions")
    assert list(positions_seasons) == all_seasons
    (_, early_seasons, coef), _ = run.call("early_coverage")
    assert list(early_seasons) == [season_str(y) for y in range(1979, 1987)]
    assert coef == COEF  # the coefficient recorded by the systems fit


def test_files_written(run: Run) -> None:
    for name in (
        "roles_summary.json",
        "systems_summary.json",
        "phase2_summary.json",
        "coach_problems.json",
        "roles_position_xtab.parquet",
        "early_coverage.parquet",
        "system_changes.parquet",
        "roles_assign.parquet",
        "systems_assign.parquet",
    ):
        assert (run.outputs / name).exists(), name
    assert not (run.outputs / "pbp_unknown.parquet").exists()  # pbp not fitted
    assert (run.models / "roles_full.json").exists()
    assert (run.models / "systems_O_box.json").exists()
    assert json.loads((run.outputs / "coach_problems.json").read_text()) == PROBLEMS


def test_phase2_summary_merges_and_records_run(run: Run, fits: Fits) -> None:
    s = json.loads((run.outputs / "phase2_summary.json").read_text())
    assert s["seed"] == 42
    assert s["system_tiers"] == ["box", "full"]
    assert s["train_seasons"] == list(phase2.TRAIN_SEASONS)
    assert s["heldout_seasons"] == list(phase2.HELDOUT_SEASONS)
    assert s["created_at"] and s["git_commit"]
    assert set(s["wall_seconds"]) >= {"segments", "roles", "systems"}
    assert s["optional_files"] == [
        "roles_position_xtab.parquet",
        "early_coverage.parquet",
        "system_changes.parquet",
    ]
    assert s["hidden_coach_changes"] == {"O/box": 1, "D/box": 1}
    assert s["roles"] == json.loads((run.outputs / "roles_summary.json").read_text())
    assert s["systems"] == json.loads((run.outputs / "systems_summary.json").read_text())


def test_seed_flows_into_configs(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,full", "--seed", "7"))
    assert r.call("fit_roles")[1]["config"].seed == 7
    assert r.call("fit_systems")[1]["config"].seed == 7
    assert json.loads((r.outputs / "phase2_summary.json").read_text())["seed"] == 7


def test_pbp_tier_writes_unknown_share(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,pbp,full"))
    assert "pbp_unknown_share" in r.order
    assert r.order.index("pbp_unknown_share") > r.order.index("fit_systems")
    seasons = r.call("pbp_unknown_share")[0][1]
    assert seasons[0] == "2007-08" and seasons[-1] == "2025-26"
    assert (r.outputs / "pbp_unknown.parquet").exists()
    sec = section(r.text(), "## PBP unknown-coordinate share")
    assert "2007-08" in sec and "1.00%" in sec


def test_unknown_tier_is_rejected(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(SystemExit):
        run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,bogus"))


def test_fast_flag_shrinks_the_grid(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,full", "--fast"))
    assert max(r.call("fit_roles")[1]["config"].ks) <= 3
    assert max(r.call("fit_systems")[1]["config"].ks) <= 3


# ------------------------------------------------------------------ (c) report-only


def test_report_only_is_byte_identical_and_does_not_fit(
    run: Run, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("report-only must not touch the data or refit")

    for attr in (
        "played_team_games",
        "load_bref_coaches",
        "bref_segments",
        "reconcile_coaches",
        "fit_roles",
        "fit_systems",
        "roster_positions",
        "early_coverage",
        "pbp_unknown_share",
    ):
        monkeypatch.setattr(phase2, attr, boom)
    again = tmp_path / "again.md"
    argv = [
        "--report-only",
        "--outputs-dir",
        str(run.outputs),
        "--report",
        str(again),
        "--names",
        str(run.names),
    ]
    assert phase2.main(argv) == 0
    assert again.read_bytes() == run.report.read_bytes()


def test_report_only_without_outputs_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="phase2_summary.json"):
        phase2.main(["--report-only", "--outputs-dir", str(tmp_path), "--report", "x.md"])


# ------------------------------------------------------------------ (a) report contents


def test_header(run: Run) -> None:
    text = run.text()
    s = json.loads((run.outputs / "phase2_summary.json").read_text())
    assert text.startswith("# Phase 2 report")
    assert "Seed: 42" in text
    assert f"Git commit: {s['git_commit']}" in text
    assert f"Created at: {s['created_at']}" in text
    assert "Train seasons: 1979-80 to 2023-24 (45 seasons)" in text
    assert "Held-out seasons: 2024-25, 2025-26" in text
    assert "System tiers fitted: box, full" in text
    assert "System tier pbp: **pending data**" in text
    assert "System tier box: **pending data**" not in text
    assert "Systems: O side, pbp" not in text


def test_method_notes(run: Run) -> None:
    sec = section(run.text(), "## Method notes")
    assert "rank-normal" in sec and "raw units" in sec  # M1 caveat
    assert "density-optimal" in sec  # M2 amendment
    assert "Synergy" in sec and "censor" in sec
    assert "2024-25" in sec


def test_role_sections_match_outputs(run: Run, fits: Fits) -> None:
    summary = json.loads((run.outputs / "roles_summary.json").read_text())
    cent = pd.read_parquet(run.outputs / "roles_centroids.parquet")
    assign = pd.read_parquet(run.outputs / "roles_assign.parquet")
    assert {"box", "full"} == set(summary["tiers"])
    assert "## Roles: shots tier" not in run.text()  # not in this fit
    for tier, t in summary["tiers"].items():
        sec = section(run.text(), f"## Roles: {tier} tier")
        assert f"Units: {t['n_units']}" in sec
        assert f"undefined: {t['n_undefined']}" in sec
        assert f"Chosen: K={t['k']}, {t['cov_type']}" in sec
        mp = assign[assign["tier"] == tier]["max_post"].mean()
        assert f"Mean max-posterior: {mp:.3f}" in sec
        pooled = next(r for r in t["heldout_loglik"] if r["season"] == "pooled")
        assert f"{pooled['model']:.3f}" in sec
        assert f"{pooled['baseline']:.3f}" in sec
        verdict = "beats baseline by" if pooled["diff"] > 0 else "**loses to baseline**"
        assert verdict in sec
        assert f"Split-half ARI: {t['split_half_ari']:.3f}" in sec
        # top BIC rows, top-3 table, centroid table
        assert "| k | cov_type | bic |" in sec
        assert "Top 3" in sec
        sizes = cent[cent["tier"] == tier].drop_duplicates("cluster")
        for _, r in sizes.iterrows():
            assert f"{r['minutes_share']:.1%}" in sec
        feat = cent[cent["tier"] == tier]["feature"].iloc[0]
        assert feat in sec


def test_lower_tier_mapping_shown(run: Run) -> None:
    mapping = pd.read_parquet(run.outputs / "roles_mapping.parquet")
    sec = section(run.text(), "## Roles: box tier")
    assert "Mapping to the full-tier roles" in sec
    assert "Row entropy (bits)" in sec
    ent = mapping[mapping["tier"] == "box"].drop_duplicates("src_cluster")["row_entropy_bits"]
    assert f"{max(0.0, ent.iloc[0]):.2f}" in sec  # round-off below 0 is clipped
    assert "Mapping to the full-tier roles" not in section(run.text(), "## Roles: full tier")


def test_distinctive_features_follow_largest_abs_z(run: Run) -> None:
    cent = pd.read_parquet(run.outputs / "roles_centroids.parquet")
    c = cent[(cent["tier"] == "box") & (cent["cluster"] == 0)].copy()
    top = c.reindex(c["z_mean"].abs().sort_values(ascending=False, kind="stable").index).head(3)
    sec = section(run.text(), "## Roles: box tier")
    for _, r in top.iterrows():
        assert f"{r['feature']} ({r['z_mean']:+.2f})" in sec


def test_system_sections_match_outputs(run: Run) -> None:
    summary = json.loads((run.outputs / "systems_summary.json").read_text())
    assign = pd.read_parquet(run.outputs / "systems_assign.parquet")
    assert len(summary["models"]) == 4
    for m in summary["models"]:
        sec = section(run.text(), f"## Systems: {m['side']} side, {m['tier']} tier")
        assert f"Units: {m['n_units']}" in sec
        assert f"Chosen: K={m['k']}, {m['cov_type']}" in sec
        rows = assign[
            (assign["tier"] == m["tier"])
            & (assign["side"] == m["side"])
            & (assign["unit"] == "team_season")
        ]
        assert f"Mean max-posterior: {rows['max_post'].mean():.3f}" in sec
        pooled = next(r for r in m["heldout_loglik"] if r["season"] == "pooled")
        assert f"{pooled['pca_baseline']:.3f}" in sec
        assert (
            f"PCA: q={m['pca_q']} of {len(m['axis_loadings'])} features kept, "
            f"explained variance {m['pca_explained_variance_ratio_sum']:.1%}, "
            f"residual variance {m['pca_noise_variance']:.3g}" in sec
        )
        assert m["k"] > 1  # the fixture must exercise the PCA-baseline sentence
        d, se = pooled["diff_pca"], pooled["se_diff_pca"]
        word = "beats" if d > 0 else "**loses to PCA-Gaussian baseline**"
        head = "It beats PCA-Gaussian baseline" if d > 0 else f"It {word}"
        assert f"{head} by {abs(d):.3f} nats/unit (SE {se:.3f}, {abs(d) / se:.1f} SE)" in sec
        if m["tier"] == "box":
            assert "Mapping to the full-tier systems" in sec


def test_style_axes_section(run: Run) -> None:
    summary = json.loads((run.outputs / "systems_summary.json").read_text())
    for m in summary["models"]:
        sec = section(run.text(), f"### Style axes: {m['side']} side, {m['tier']} tier")
        assert f"Interpretable axes (parallel analysis): {m['pa_axes']}" in sec
        for share in m["axis_variance_share"]:
            assert f"{share:.1%}" in sec
        n_bold = sec.count("**") // 2
        assert n_bold == 3 * m["pa_axes"]
        # every loading is rounded to two decimals
        first = next(iter(m["axis_loadings"].items()))
        assert f"{first[1][0]:.2f}" in sec


def test_style_axes_k1_sentence(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(
        tmp_path, monkeypatch, fits, sys_result=fits.systems_k1, extra=("--system-tiers", "box")
    )
    summary = json.loads((r.outputs / "systems_summary.json").read_text())
    assert all(m["k"] == 1 for m in summary["models"])
    text = r.text()
    assert (
        "BIC finds no discrete systems for O/box; the system is described by its position "
        "on the style axes." in text
    )
    assert "System tier full: **pending data**" in text
    assert "System tier pbp: **pending data**" in text


def test_system_changes_sorted_by_shift_z(run: Run) -> None:
    summary = json.loads((run.outputs / "systems_summary.json").read_text())
    assign = pd.read_parquet(run.outputs / "systems_assign.parquet")
    m = next(x for x in summary["models"] if x["side"] == "O" and x["tier"] == "box")
    n_ax = m["pa_axes"]
    seg = assign[
        (assign["side"] == "O") & (assign["tier"] == "box") & (assign["unit"] == "segment")
    ]
    axes = [f"axis_{j + 1}" for j in range(n_ax)]
    expected = []
    for (_, _), g in seg.groupby(["season", "team_id"]):
        g = g.sort_values("segment")
        delta = g[axes].iloc[1].to_numpy() - g[axes].iloc[0].to_numpy()
        expected.append(float(np.sqrt((delta**2).sum())))
    assert len(expected) == 3  # teams 1, 2 (held-out) and 3 (training)
    sec = section(run.text(), "### System changes: O side, box tier")
    rows = [ln for ln in sec.splitlines() if ln.startswith("| ") and "coach0" in ln]
    assert len(rows) == 3
    distances = [float(ln.strip("| ").split("|")[-2]) for ln in rows]  # ..., distance, shift_z
    shift_z = [float(ln.strip("| ").split("|")[-1]) for ln in rows]
    assert shift_z == sorted(shift_z, reverse=True)
    assert sorted(distances) == pytest.approx(sorted(round(e, 3) for e in expected), abs=1e-3)
    assert "system_change" in sec
    assert f"axis_{n_ax}" in sec


def test_coach_section(run: Run) -> None:
    sec = section(run.text(), "## Coach source")
    assert "Basketball-Reference" in sec
    assert "acting coach" in sec  # caveat quoted from the coaches module
    assert "BR-only change: 2" in sec
    assert "orphan CSV row: 1" in sec
    assert "count mismatch: 1" in sec
    assert PROBLEMS[1] in sec and PROBLEMS[2] in sec
    assert PROBLEMS[0] not in sec  # BR-only changes are counted, not listed


def test_coach_section_clean(fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = run_main(tmp_path, monkeypatch, fits)
    (r.outputs / "coach_problems.json").write_text("[]")
    phase2.main(
        [
            "--report-only",
            "--outputs-dir",
            str(r.outputs),
            "--report",
            str(r.report),
            "--names",
            str(r.names),
        ]
    )
    assert "No coach reconciliation problems" in section(r.text(), "## Coach source")


def test_position_crosstab_section(run: Run) -> None:
    xt = pd.read_parquet(run.outputs / "roles_position_xtab.parquet")
    sec = section(run.text(), "## Role by roster position")
    assert {"cluster", "position", "minutes", "share"} <= set(xt.columns)
    for pos in ("C", "F", "G"):
        assert pos in sec
    assert "(unknown)" not in sec or xt["position"].eq("(unknown)").any()
    r0 = xt[xt["cluster"] == 0]
    assert pytest.approx(1.0) == r0["share"].sum()
    top = r0.sort_values("share", ascending=False).iloc[0]
    assert f"{top['share']:.1%}" in sec


def test_early_coverage_section(run: Run) -> None:
    sec = section(run.text(), "## Early-era data coverage")
    cov = fake_coverage()
    assert "available-case" in sec and "no value is imputed" in sec
    for _, r in cov.iterrows():
        assert r["season"] in sec
        assert f"{r['median_box_coverage']:.2f}" in sec
    assert "| 1979-80 | 23 | 23 |" in sec


def test_no_pbp_section_without_pbp_tier(run: Run) -> None:
    assert "PBP unknown-coordinate share" not in run.text()


# ------------------------------------------------------------------ (d) cluster names


NAMES = (
    "model,cluster,name,confidence,evidence\n"
    "roles_full,0,Rim Anchor,high,rebounds and blocks\n"
    'systems_O_box,1,Drive and kick,low,"layups, pace"\n'
    "axes_O_box,1,Pace axis,medium,loads on pace\n"
)


def test_cluster_names_absent_show_unnamed(run: Run) -> None:
    sec = section(run.text(), "## Roles: full tier")
    assert "unnamed" in sec
    assert "Rim Anchor" not in run.text()


def test_cluster_names_present(fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    r = run_main(tmp_path, monkeypatch, fits, names=NAMES)
    text = r.text()
    assert "Rim Anchor (high)" in section(text, "## Roles: full tier")
    assert "Drive and kick (low)" in section(text, "## Systems: O side, box tier")
    assert "Pace axis (medium)" in section(text, "### Style axes: O side, box tier")
    # a cluster without an entry is still shown as unnamed
    assert "unnamed" in section(text, "## Roles: box tier")


def test_malformed_names_file_is_rejected(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="cluster_names"):
        run_main(tmp_path, monkeypatch, fits, names="model,cluster\nroles_full,0\n")


# ------------------------------------------------------------------ final-review disclosures


def report_only(out: Path, report: Path, names: Path) -> str:
    argv = ["--report-only", "--outputs-dir", str(out), "--report", str(report)]
    assert phase2.main([*argv, "--names", str(names)]) == 0
    return report.read_text()


def test_synergy_censoring_bound_is_per_team_and_play_type(run: Run) -> None:
    sec = section(run.text(), "## Method notes")
    assert "at most 10 possessions per team and play type" in sec
    assert "more for traded players" in sec
    assert "10 / total possessions" not in sec


def test_shares_of_exactly_one_are_disclosed(run: Run) -> None:
    sec = section(run.text(), "## Method notes")
    assert "exactly 1.0. They are a censoring artefact" in sec
    assert "only one play type reached 10 possessions" in sec
    assert "17 in 2023-24" not in sec  # no saved output holds this count
    assert "measured in Phase 2" not in sec


def test_possession_coefficient_is_rendered_with_its_caveat(run: Run) -> None:
    s = json.loads((run.outputs / "phase2_summary.json").read_text())
    coef = s["systems"]["possession_coef"]
    sec = section(run.text(), "## Method notes")
    assert f"c = {coef:.3f}" in sec
    assert "fitted on 1996-97…2023-24 team-seasons by least squares" in sec
    assert "partly tracks each era's FTA rate" in sec
    assert "box-tier `pace` depends on it" in sec


def test_full_tier_undefined_units_are_explained_with_a_computed_share(
    run: Run, tmp_path: Path
) -> None:
    out = tmp_path / "outputs"
    shutil.copytree(run.outputs, out)
    a = pd.read_parquet(out / "roles_assign.parquet")
    lost = a["player_id"] % 4 == 0  # these players have no full-tier row: their best tier drops
    a = a[~(lost & (a["tier"] == "full"))].copy()
    a.loc[lost, "best_tier"] = "shots"
    a.to_parquet(out / "roles_assign.parquet", index=False)
    first = a[a["tier"] == "full"]["season"].min()
    units = (
        a[a["season"] >= first]
        .groupby(["season", "player_id"], as_index=False)
        .agg(minutes=("minutes", "max"), best=("best_tier", "first"))
    )
    expected = units[units["best"] != "full"]["minutes"].sum() / units["minutes"].sum()
    assert 0 < expected < 1
    text = report_only(out, tmp_path / "r.md", run.names)
    sec = section(text, "## Roles: full tier")
    assert "no offensive Synergy rows (all play types under 10 possessions)" in sec
    assert f"(about {expected:.1%} of minutes)" in sec
    assert "take their modern role from the shots tier through the mapping" in sec
    assert "no offensive Synergy rows" not in section(text, "## Roles: box tier")


def test_k1_note_only_when_k_is_one(
    run: Run, fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    note = (
        "At K=1, split-half ARI and mean max-posterior are 1 by construction; "
        "the top-3 table lists K=1 covariance variants."
    )
    assert note not in run.text()
    r = run_main(
        tmp_path, monkeypatch, fits, sys_result=fits.systems_k1, extra=("--system-tiers", "box")
    )
    sec = section(r.text(), "## Systems: O side, box tier")
    assert note in sec
    assert note not in section(r.text(), "## Roles: box tier")  # roles have K=3 here


def test_position_crosstab_states_its_seasons(run: Run) -> None:
    a = pd.read_parquet(run.outputs / "roles_assign.parquet")
    seasons = sorted(a[a["tier"] == "full"]["season"].unique())
    sec = section(run.text(), "## Role by roster position")
    assert f"Seasons: {seasons[0]} to {seasons[-1]} ({len(seasons)} seasons)" in sec
    assert "includes the held-out seasons 2021-22" in sec


def test_pbp_table_shows_origin_columns_and_sentence(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,pbp,full"))
    pd.DataFrame(
        {
            "season": ["2007-08", "2008-09"],
            "unknown_fga": [30, 10],
            "total_fga": [3000, 4000],
            "share": [0.01, 0.0025],
            "origin_fga": [750, 8],
            "origin_share": [0.25, 0.002],
        }
    ).to_parquet(r.outputs / "pbp_unknown.parquet", index=False)
    text = report_only(r.outputs, r.report, r.names)
    sec = section(text, "## PBP unknown-coordinate share")
    assert "(0,0) FGA" in sec and "25.00%" in sec and "| 750 |" in sec
    assert "Shots recorded at exactly (0,0) are classed rim" in sec
    assert "their share of FGA is highest in 2007-08 (25.00%)" in sec
    assert "within-season rank transform removes the level shift" in sec


@pytest.mark.parametrize(
    ("shares", "expected"),
    [
        ([0.10, 0.30], "highest in 2008-09 (30.00%)"),  # the top season is read from the table
        ([0.20, 0.20], "highest in 2007-08 (20.00%)"),  # a tie goes to the earliest season
        ([np.nan, np.nan], None),  # no share to quote: the clause is left out
    ],
)
def test_pbp_origin_sentence_follows_the_table(
    shares: list[float],
    expected: str | None,
    fits: Fits,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,pbp,full"))
    pd.DataFrame(
        {
            "season": ["2007-08", "2008-09"],
            "unknown_fga": [30, 10],
            "total_fga": [3000, 4000],
            "share": [0.01, 0.0025],
            "origin_fga": [300, 400],
            "origin_share": shares,
        }
    ).to_parquet(r.outputs / "pbp_unknown.parquet", index=False)
    sec = section(report_only(r.outputs, r.report, r.names), "## PBP unknown-coordinate share")
    assert "Shots recorded at exactly (0,0) are classed rim" in sec
    assert "within-season rank transform removes the level shift" in sec
    if expected is None:
        assert "share of FGA is highest" not in sec and "n/a" in sec
    else:
        assert f"their share of FGA is {expected}" in sec


def test_coefficient_season_range_follows_the_summary(run: Run, tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    shutil.copytree(run.outputs, out)
    summary_path = out / "phase2_summary.json"
    s = json.loads(summary_path.read_text())
    s["train_seasons"] = s["train_seasons"][:-1]  # drop 2023-24 from the training seasons
    summary_path.write_text(json.dumps(s))
    sec = section(report_only(out, tmp_path / "r.md", run.names), "## Method notes")
    assert "fitted on 1996-97…2022-23 team-seasons" in sec
    assert "1996-97…2023-24" not in sec


def test_old_pbp_file_without_origin_columns_renders_without_the_claim(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,pbp,full"))
    sec = section(r.text(), "## PBP unknown-coordinate share")
    assert "(0,0)" not in sec and "origin" not in sec
    assert "1.00%" in sec


def test_refresh_pbp_unknown_recomputes_only_that_file(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,pbp,full"))
    before = {
        p.name: p.read_bytes() for p in r.outputs.iterdir() if p.name != "pbp_unknown.parquet"
    }
    fresh = pd.DataFrame(
        {
            "season": ["2007-08"],
            "unknown_fga": [3],
            "total_fga": [100],
            "share": [0.03],
            "origin_fga": [25],
            "origin_share": [0.25],
        }
    )
    seen: list[Sequence[str]] = []

    def fake_share(con: Any, seasons: Sequence[str]) -> pd.DataFrame:
        seen.append(seasons)
        return fresh

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("refresh must not refit")

    for name in ("fit_roles", "fit_systems", "played_team_games", "early_coverage"):
        monkeypatch.setattr(phase2, name, forbidden)
    monkeypatch.setattr(phase2, "pbp_unknown_share", fake_share)
    r.report.unlink()
    argv = [
        "--refresh-pbp-unknown",
        "--db",
        str(r.out / "empty.duckdb"),
        "--outputs-dir",
        str(r.outputs),
        "--models-dir",
        str(r.models),
        "--report",
        str(r.report),
        "--names",
        str(r.names),
    ]
    assert phase2.main(argv) == 0
    assert seen and seen[0][0] == "2007-08" and seen[0][-1] == "2025-26"
    assert pd.read_parquet(r.outputs / "pbp_unknown.parquet").equals(fresh)
    after = {p.name: p.read_bytes() for p in r.outputs.iterdir() if p.name != "pbp_unknown.parquet"}
    assert after == before  # nothing else was rewritten
    assert "(0,0) FGA" in section(r.text(), "## PBP unknown-coordinate share")


def test_refresh_pbp_unknown_requires_a_pbp_fit(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits)  # box,full: the pbp tier was not fitted
    with pytest.raises(SystemExit):
        phase2.main(
            ["--refresh-pbp-unknown", "--outputs-dir", str(r.outputs), "--report", str(r.report)]
        )


# ------------------------------------------------------------------ (e) loses to baseline


def rerender(run: Run, tmp_path: Path, mutate: Callable[[dict[str, Any]], None]) -> str:
    """Copy the run's outputs, edit the combined summary, re-render with --report-only."""
    out = tmp_path / "outputs"
    shutil.copytree(run.outputs, out)
    path = out / "phase2_summary.json"
    s = json.loads(path.read_text())
    mutate(s)
    path.write_text(json.dumps(s))
    report = tmp_path / "r.md"
    argv = ["--report-only", "--outputs-dir", str(out), "--report", str(report)]
    assert phase2.main([*argv, "--names", str(run.names)]) == 0
    return report.read_text()


def model_of(s: dict[str, Any], side: str, tier: str) -> dict[str, Any]:
    return next(m for m in s["systems"]["models"] if m["side"] == side and m["tier"] == tier)


def test_loses_to_baseline_wording(run: Run, tmp_path: Path) -> None:
    def mutate(s: dict[str, Any]) -> None:
        for rec in s["roles"]["tiers"]["full"]["heldout_loglik"]:
            rec["diff"] = -0.25
            rec["model"] = rec["baseline"] - 0.25
        m = model_of(s, "O", "box")
        assert m["k"] > 1
        for rec in m["heldout_loglik"]:
            rec["diff_pca"] = -0.5
            rec["se_diff_pca"] = 0.25

    text = rerender(run, tmp_path, mutate)
    sec = section(text, "## Roles: full tier")
    assert "**loses to baseline** by 0.250 nats/unit" in sec
    assert "beats baseline" not in sec
    o_box = section(text, "## Systems: O side, box tier")
    assert "**loses to PCA-Gaussian baseline** by 0.500 nats/unit (SE 0.250, 2.0 SE)" in o_box


def test_systems_loses_to_k1_baseline_with_se(run: Run, tmp_path: Path) -> None:
    def mutate(s: dict[str, Any]) -> None:
        for rec in model_of(s, "D", "box")["heldout_loglik"]:
            rec["diff"] = -0.3
            rec["se_diff"] = 0.1

    o = section(rerender(run, tmp_path, mutate), "## Systems: D side, box tier")
    assert "**loses to baseline** by 0.300 nats/unit (SE 0.100, 3.0 SE)" in o


def test_verdict_with_se() -> None:
    assert phase2.verdict(0.003, "baseline", 0.006) == (
        "beats baseline by 0.003 nats/unit (SE 0.006, 0.5 SE)"
    )
    assert phase2.verdict(-0.2, "baseline", 0.1) == (
        "**loses to baseline** by 0.200 nats/unit (SE 0.100, 2.0 SE)"
    )
    assert phase2.verdict(0.2, "baseline", None) == "beats baseline by 0.200 nats/unit"
    assert phase2.verdict(0.2, "baseline", float("nan")) == "beats baseline by 0.200 nats/unit"
    assert phase2.verdict(0.2, "baseline", 0.0) == "beats baseline by 0.200 nats/unit"


def test_verdict_sentence_precedes_the_table_and_se_sits_next_to_diff(run: Run) -> None:
    sec = section(run.text(), "## Systems: O side, box tier")
    held = section(sec, "### Held-out mean log-likelihood")
    assert held.index("Pooled over") < held.index("| season |")
    header = next(ln for ln in held.splitlines() if ln.startswith("| season |"))
    cols = [c.strip() for c in header.strip("|").split("|")]
    assert cols.index("se_diff") == cols.index("diff") + 1
    assert cols.index("se_diff_pca") == cols.index("diff_pca") + 1


def test_beats_baseline_wording() -> None:
    assert phase2.verdict(0.1234, "baseline") == "beats baseline by 0.123 nats/unit"
    assert phase2.verdict(-0.1234, "baseline") == "**loses to baseline** by 0.123 nats/unit"
    assert phase2.verdict(0.0, "baseline") == "equals baseline (0.000 nats/unit)"


# ------------------------------------------------------------------ fix round 1


def test_leftover_optional_files_do_not_render_sections(run: Run, tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    shutil.copytree(run.outputs, out)
    pd.DataFrame(
        {"season": ["2007-08"], "unknown_fga": [5], "total_fga": [100], "share": [0.05]}
    ).to_parquet(out / "pbp_unknown.parquet", index=False)
    report = tmp_path / "r.md"
    argv = ["--report-only", "--outputs-dir", str(out), "--report", str(report)]
    phase2.main([*argv, "--names", str(run.names)])
    assert "PBP unknown-coordinate share" not in report.read_text()
    assert report.read_bytes() == run.report.read_bytes()


def test_early_coverage_is_always_computed(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "full"))
    assert "early_coverage" in r.order
    assert (r.outputs / "early_coverage.parquet").exists()
    assert "## Early-era data coverage" in r.text()


def test_roles_seasons_split_train_and_heldout(run: Run) -> None:
    sec = section(run.text(), "## Roles: box tier")
    assert "Seasons: train 2018-19 to 2020-21 (3), held-out 2021-22" in sec
    assert "2021-22" not in sec.split("Seasons:")[1].split("(3)")[0]


def test_k1_has_no_contrast_and_no_constant_columns(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(
        tmp_path, monkeypatch, fits, sys_result=fits.systems_k1, extra=("--system-tiers", "box")
    )
    sec = section(r.text(), "## Systems: O side, box tier")
    assert "K=1: no contrast" in sec
    assert "- cluster 0" not in sec
    changes = section(r.text(), "### System changes: O side, box tier")
    header = next(ln for ln in changes.splitlines() if ln.startswith("| season |"))
    assert "cluster" not in header and "system_change" not in header
    assert "Δaxis_1" in header
    k1_roles = section(r.text(), "## Roles: box tier")
    assert "K=1: no contrast" not in k1_roles  # roles have K=3 in this fixture


def test_system_changes_capped_at_20_and_full_list_saved(run: Run, tmp_path: Path) -> None:
    out = tmp_path / "outputs"
    shutil.copytree(run.outputs, out)
    full = pd.read_parquet(out / "system_changes.parquet")
    mask = (full["side"] == "O") & (full["tier"] == "box")
    template = full[mask].iloc[[0]]
    big = pd.concat(
        [template.assign(team=f"X{i}", distance=float(i), shift_z=float(i)) for i in range(25)]
    )
    pd.concat([full[~mask], big], ignore_index=True).to_parquet(
        out / "system_changes.parquet", index=False
    )
    report = tmp_path / "r.md"
    phase2.main(
        ["--report-only", "--outputs-dir", str(out), "--report", str(report), "--names", "x"]
    )
    sec = section(report.read_text(), "### System changes: O side, box tier")
    rows = [ln for ln in sec.splitlines() if ln.startswith("| ") and " X" in ln]
    assert len(rows) == 20
    assert "25 changes in total; full list in outputs/phase2/system_changes.parquet" in sec
    assert "| X24 |" in sec and "| X4 |" not in sec  # the largest distances are kept


def test_system_changes_file_holds_every_change(run: Run) -> None:
    full = pd.read_parquet(run.outputs / "system_changes.parquet")
    o_box = full[(full["side"] == "O") & (full["tier"] == "box")]
    assert len(o_box) == 3
    assert {"distance", "from_coach", "to_coach", "delta_1"} <= set(full.columns)


def test_hidden_coach_changes_are_counted(run: Run) -> None:
    sec = section(run.text(), "### System changes: O side, box tier")
    assert "1 coach change hidden: an adjacent segment is undefined or unassigned" in sec
    assert "3 changes in total" in sec


def test_pbp_share_with_zero_total_is_not_nan(
    fits: Fits, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    r = run_main(tmp_path, monkeypatch, fits, extra=("--system-tiers", "box,pbp,full"))
    pd.DataFrame(
        {"season": ["2007-08"], "unknown_fga": [0], "total_fga": [0], "share": [np.nan]}
    ).to_parquet(r.outputs / "pbp_unknown.parquet", index=False)
    argv = ["--report-only", "--outputs-dir", str(r.outputs), "--report", str(r.report)]
    phase2.main([*argv, "--names", str(r.names)])
    sec = section(r.text(), "## PBP unknown-coordinate share")
    assert "nan" not in sec and "n/a" in sec


def test_db_defaults_to_the_config_path() -> None:
    assert phase2.DEFAULT_DB == DUCKDB_PATH


def test_module_docstring_states_the_byte_identity_assumption() -> None:
    assert "docstring is unchanged" in (phase2.__doc__ or "")


# ------------------------------------------------------------------ pure helpers


def test_position_xtab_mode_empty_and_minutes_weights() -> None:
    positions = pd.DataFrame(
        {
            "season": ["s"] * 7,
            "player_id": [1, 1, 1, 2, 2, 3, 4],
            "position": ["G", "G-F", "G", "F", "C", "", None],
        }
    )
    assign = pd.DataFrame(
        {
            "tier": ["full"] * 4 + ["box"],
            "season": ["s"] * 5,
            "player_id": [1, 2, 3, 4, 1],
            "minutes": [300.0, 100.0, 50.0, 50.0, 999.0],
            "cluster": [0, 0, 1, 1, 0],
        }
    )
    xt = phase2.position_xtab(positions, assign)
    got = {(int(r.cluster), r.position): r.share for r in xt.itertuples()}
    # player 1 is G (most common), player 2 ties F/C -> alphabetical C, 3 and 4 have none
    assert got[(0, "G")] == pytest.approx(0.75)
    assert got[(0, "C")] == pytest.approx(0.25)
    assert got[(1, "(unknown)")] == pytest.approx(1.0)
    assert xt["minutes"].sum() == pytest.approx(500.0)  # box-tier rows are ignored


def test_weighted_median() -> None:
    assert phase2.weighted_median(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 1.0])) == 2.0
    assert phase2.weighted_median(np.array([1.0, 10.0]), np.array([1.0, 9.0])) == 10.0
    assert math.isnan(phase2.weighted_median(np.array([]), np.array([])))


def test_early_coverage_counts_and_weights(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_team(con: Any, seasons: Any, tier: Any, side: Any, coef: Any) -> pd.DataFrame:
        seen["team"] = (list(seasons), tier, side, coef)
        return pd.DataFrame(
            {
                "season": ["1979-80"] * 3 + ["1980-81"] * 2,
                "team_id": [1, 2, 3, 1, 2],
                "n_games_incomplete": [5, 0, 2, 0, 0],
            }
        )

    def fake_players(con: Any, seasons: Any, tier: Any) -> pd.DataFrame:
        seen["players"] = (list(seasons), tier)
        return pd.DataFrame(
            {
                "season": ["1979-80"] * 3 + ["1980-81"],
                "player_id": [1, 2, 3, 1],
                "minutes": [100.0, 100.0, 800.0, 10.0],
                "box_coverage": [0.2, 0.4, 0.9, np.nan],
            }
        )

    monkeypatch.setattr(phase2, "team_features", fake_team)
    monkeypatch.setattr(phase2, "player_features", fake_players)
    out = phase2.early_coverage(None, ["1979-80", "1980-81"], 0.44)  # type: ignore[arg-type]
    assert seen["team"] == (["1979-80", "1980-81"], "box", "O", 0.44)
    assert seen["players"] == (["1979-80", "1980-81"], "box")
    a = out.set_index("season")
    assert a.loc["1979-80", "n_team_seasons"] == 3
    assert a.loc["1979-80", "n_incomplete"] == 2
    assert a.loc["1979-80", "median_box_coverage"] == 0.9  # 800 of 1000 minutes
    assert a.loc["1979-80", "min_box_coverage"] == 0.2
    assert a.loc["1980-81", "n_incomplete"] == 0
    assert math.isnan(a.loc["1980-81", "median_box_coverage"])  # NaN coverage is dropped
    assert a.loc["1980-81", "n_player_seasons"] == 0


def pbp_con() -> duckdb.DuckDBPyConnection:
    """Two seasons, one game each: season a has 4 unknown and 2 (0,0) shots, b has 1 (0,0)."""
    log = [("2007-08", "G1", 1), ("2007-08", "G1", 2), ("2008-09", "G2", 1), ("2008-09", "G2", 2)]
    shots = [
        *(pbp_shot(1, 10, 10, game="G1", season="2007-08") for _ in range(5)),
        *(pbp_shot(2, 0, 0, game="G1", season="2007-08") for _ in range(2)),
        *(pbp_shot(1, None, None, game="G1", season="2007-08") for _ in range(4)),
        pbp_shot(2, 0, 0, game="G1", season="2007-08", fg=0),  # not a field-goal attempt
        pbp_shot(1, 0, 5, game="G2", season="2008-09"),  # x = 0 but y != 0 is not the origin
        pbp_shot(2, 0, 0, game="G2", season="2008-09"),
        *(pbp_shot(1, 30, 30, game="G2", season="2008-09") for _ in range(8)),
    ]
    return make_pbp_con(shots, log)


def test_pbp_unknown_share_counts_unknown_and_origin_fga() -> None:
    out = phase2.pbp_unknown_share(pbp_con(), ["2007-08", "2008-09"]).set_index("season")
    assert out.loc["2007-08", "unknown_fga"] == 4
    assert out.loc["2007-08", "total_fga"] == 11
    assert out.loc["2007-08", "share"] == pytest.approx(4 / 11)
    assert out.loc["2007-08", "origin_fga"] == 2
    assert out.loc["2007-08", "origin_share"] == pytest.approx(2 / 11)
    assert out.loc["2008-09", "unknown_fga"] == 0
    assert out.loc["2008-09", "share"] == 0.0
    assert out.loc["2008-09", "origin_fga"] == 1
    assert out.loc["2008-09", "origin_share"] == pytest.approx(1 / 10)


def test_roster_positions_query() -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        "create table raw_commonteamroster__commonteamroster "
        "(season varchar, player_id bigint, position varchar, team_id bigint)"
    )
    con.execute(
        "insert into raw_commonteamroster__commonteamroster values "
        "('2020-21', 1, 'G', 10), ('2020-21', 1, 'F', 11), ('2019-20', 2, 'C', 10)"
    )
    out = phase2.roster_positions(con, ["2020-21"])
    assert list(out.columns) == ["season", "player_id", "position"]
    assert len(out) == 2 and set(out["season"]) == {"2020-21"}


def test_git_commit_is_a_string() -> None:
    assert isinstance(phase2.git_commit(), str)


# ------------------------------------------------------------------ T19 report fixes


def segment_rows(n_from: int, n_to: int, season: str = "2020-21") -> pd.DataFrame:
    base = {
        "side": "O",
        "tier": "box",
        "unit": "segment",
        "season": season,
        "team_id": 1,
        "team_abbreviation": "AAA",
        "system_change": True,
    }
    return pd.DataFrame(
        [
            {**base, "segment": 0, "coach": "a", "n_games": n_from, "cluster": 0}
            | {"axis_1": 0.0, "axis_2": 0.0},
            {**base, "segment": 1, "coach": "b", "n_games": n_to, "cluster": 1}
            | {"axis_1": 3.0, "axis_2": 4.0},
        ]
    )


def test_system_changes_adds_sampling_columns() -> None:
    out = phase2.system_changes(segment_rows(4, 12), {("box", "O"): 2})
    row = out.iloc[0]
    assert (row["from_n_games"], row["to_n_games"]) == (4, 12)
    assert row["distance"] == pytest.approx(5.0)
    assert row["shift_z"] == pytest.approx(5.0 / math.sqrt(1 / 4 + 1 / 12))
    assert phase2.system_changes.__doc__ is not None and "sampling" in phase2.system_changes.__doc__


def with_changes(run: Run, tmp_path: Path, edit: Callable[[pd.DataFrame], pd.DataFrame]) -> str:
    out = tmp_path / "outputs"
    shutil.copytree(run.outputs, out)
    path = out / "system_changes.parquet"
    edit(pd.read_parquet(path)).to_parquet(path, index=False)
    report = tmp_path / "r.md"
    argv = ["--report-only", "--outputs-dir", str(out), "--report", str(report)]
    assert phase2.main([*argv, "--names", str(run.names)]) == 0
    return report.read_text()


def test_report_ranks_changes_by_shift_z(run: Run, tmp_path: Path) -> None:
    def edit(full: pd.DataFrame) -> pd.DataFrame:
        mask = (full["side"] == "O") & (full["tier"] == "box")
        mine = full[mask].iloc[[0, 1]].copy()
        mine["team"] = ["LOWZ", "HIGHZ"]
        mine["distance"] = [5.0, 1.0]
        mine["shift_z"] = [1.0, 9.0]
        mine["from_n_games"] = [2, 40]
        mine["to_n_games"] = [3, 41]
        return pd.concat([full[~mask], mine], ignore_index=True)

    sec = section(with_changes(run, tmp_path, edit), "### System changes: O side, box tier")
    header = next(ln for ln in sec.splitlines() if ln.startswith("| season |"))
    cols = [c.strip() for c in header.strip("|").split("|")]
    assert cols[-4:] == ["from_n_games", "to_n_games", "distance", "shift_z"]
    rows = [ln for ln in sec.splitlines() if "HIGHZ" in ln or "LOWZ" in ln]
    assert ["HIGHZ" in r for r in rows] == [True, False]
    assert rows[0].strip("| ").split("|")[-1].strip() == "9.000"
    assert "Shifts between short segments are noisy" in sec
    assert "distance / √(1/n₁ + 1/n₂)" in sec


def test_report_only_recomputes_missing_sampling_columns(run: Run, tmp_path: Path) -> None:
    def edit(full: pd.DataFrame) -> pd.DataFrame:
        return full.drop(columns=["from_n_games", "to_n_games", "shift_z"])

    assert with_changes(run, tmp_path, edit) == run.text()


def with_coverage(run: Run, tmp_path: Path, n_incomplete: Sequence[int]) -> str:
    """Re-render with early_coverage over the run's change seasons and chosen incomplete counts."""
    out = tmp_path / "outputs"
    shutil.copytree(run.outputs, out)
    cov = fake_coverage().iloc[: len(n_incomplete)].copy()
    cov["season"] = [SYS_HELDOUT[0], SYS_TRAIN[0], "1999-00"][: len(n_incomplete)]
    cov["n_incomplete"] = list(n_incomplete)
    cov.to_parquet(out / "early_coverage.parquet", index=False)
    report = tmp_path / "r.md"
    argv = ["--report-only", "--outputs-dir", str(out), "--report", str(report)]
    assert phase2.main([*argv, "--names", str(run.names)]) == 0
    return report.read_text()


def test_partial_box_seasons_table_and_marker(run: Run, tmp_path: Path) -> None:
    text = with_coverage(run, tmp_path, [20, 0, 3])
    axes = section(text, "## Style axes")
    assert "| season | defined | total |" in axes
    assert f"| {SYS_HELDOUT[0]} | 3 | 23 |" in axes
    assert "| 1999-00 | 20 | 23 |" in axes
    assert SYS_TRAIN[0] not in axes.split("| season | defined | total |")[1]  # fully defined
    assert "not comparable with other seasons" in axes
    changes = section(text, "### System changes: O side, box tier")
    assert f"| {SYS_HELDOUT[0]}† |" in changes
    assert f"| {SYS_TRAIN[0]} |" in changes and f"| {SYS_TRAIN[0]}† |" not in changes
    assert "† " in changes.splitlines()[-1]  # footnote


def test_no_partial_table_when_every_team_is_defined(run: Run, tmp_path: Path) -> None:
    text = with_coverage(run, tmp_path, [0, 0, 0])
    assert "| season | defined | total |" not in text
    assert "†" not in text


def test_inf_bic_note_only_with_an_inf_row() -> None:
    def grid(bics: Sequence[float], degenerate: bool = False) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "k": range(1, len(bics) + 1),
                "cov_type": "diag",
                "bic": list(bics),
                "icl": list(bics),
                "converged": False,
                "degenerate": degenerate,
            }
        )

    note = "bic = inf: skipped, the number of parameters is not below n_eff."
    assert note in phase2._bic_sections(grid([1.0, 2.0, math.inf]), [])
    assert "bic = inf" not in phase2._bic_sections(grid([1.0, 2.0, 3.0]), [])
    degenerate = phase2._bic_sections(grid([1.0, math.inf], degenerate=True), [])
    assert note not in degenerate and "degenerate fit" in degenerate


def test_roles_pooling_is_labelled_minutes_weighted(run: Run) -> None:
    roles = section(run.text(), "## Roles: box tier")
    assert "Pooled (minutes-weighted) over" in roles
    systems = section(run.text(), "## Systems: O side, box tier")
    assert "Pooled over" in systems and "minutes-weighted" not in systems


def test_systems_train_seasons_are_labelled(run: Run) -> None:
    sec = section(run.text(), "## Systems: O side, box tier")
    assert "(7 seasons with defined units)" in sec


def test_tiny_held_out_differences_keep_significant_digits(run: Run, tmp_path: Path) -> None:
    assert phase2.verdict(8.88e-05, "baseline", 1.2e-05) == (
        "beats baseline by 8.88e-05 nats/unit (SE 1.2e-05, 7.4 SE)"
    )
    assert phase2.verdict(-8.88e-05, "baseline").startswith("**loses to baseline** by 8.88e-05")

    def mutate(s: dict[str, Any]) -> None:
        for rec in model_of(s, "D", "box")["heldout_loglik"]:
            rec["diff"] = 8.88e-05
            rec["se_diff"] = 2.5e-05

    sec = section(rerender(run, tmp_path, mutate), "## Systems: D side, box tier")
    held = section(sec, "### Held-out mean log-likelihood")
    assert "8.88e-05 nats/unit (SE 2.5e-05" in held
    assert "| 8.88e-05 | 2.5e-05 |" in held
    assert "0.000 nats/unit" not in held


# ------------------------------------------------------------------ real data (slow)


def _real_bref_cache() -> Path | None:
    path = Path(os.environ.get("SIMNBA_BREF_CACHE", str(bref_coaches.DEFAULT_CACHE_ROOT)))
    return path if path.exists() else None


@pytest.mark.skipif(
    real_duckdb() is None or _real_bref_cache() is None or os.environ.get("SIMNBA_SLOW") != "1",
    reason="needs the DuckDB store, the Basketball-Reference cache and SIMNBA_SLOW=1",
)
def test_real_data_smoke_box_tier(tmp_path: Path) -> None:
    db, cache = real_duckdb(), _real_bref_cache()
    assert db is not None and cache is not None
    argv = [
        "--db",
        str(db),
        "--bref-cache",
        str(cache),
        "--system-tiers",
        "box",
        "--fast",
        "--models-dir",
        str(tmp_path / "models"),
        "--outputs-dir",
        str(tmp_path / "outputs"),
        "--report",
        str(tmp_path / "phase2.md"),
        "--names",
        str(tmp_path / "none.csv"),
    ]
    assert phase2.main(argv) == 0
    text = (tmp_path / "phase2.md").read_text()
    assert "## Roles: full tier" in text
    assert "## Systems: O side, box tier" in text
    assert "System tier pbp: **pending data**" in text


def test_phase2_write_json_keeps_the_key_order_it_was_given(tmp_path: Path) -> None:
    # Phase 2 files are read in insertion order; only the shared Phase 3+ writer sorts keys.
    path = tmp_path / "summary.json"
    phase2._write_json(path, {"zeta": 1, "alpha": 2})
    assert list(json.loads(path.read_text())) == ["zeta", "alpha"]
