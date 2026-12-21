"""Tests for simnba.phase4: pure assembly helpers and an end-to-end run on a tiny synthetic league.

The end-to-end test builds a small DuckDB (only the tables the parts query), stint parquet files,
Phase 2/3 artifacts and gate outputs in tmp_path, shrinks the season ranges by monkeypatching
the module constants (so the run needs 3 training seasons, not 17), and calls ``main`` with every
path given explicitly.
"""

import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba import phase4
from simnba.rapm import fit_rapm
from simnba.usage_curve import UsageCurve

# ---------------------------------------------------------------- pure helpers


def _ratings(season: str, nets: dict[int, float], poss: float = 8000.0, games: int = 80):
    rows = [
        {
            "season": season,
            "team_id": t,
            "poss_o": poss,
            "pts_o": 1.1 * poss,
            "poss_d": poss,
            "pts_d": 1.1 * poss,
            "ortg": 110.0 + n / 2,
            "drtg": 110.0 - n / 2,
            "net": n,
            "games": games,
        }
        for t, n in nets.items()
    ]
    return pd.DataFrame(rows)


def test_baseline_frames_use_previous_season_and_fixed_base() -> None:
    ratings = {
        "2023-24": _ratings("2023-24", {1: 1.0, 2: -1.0}),
        "2024-25": _ratings("2024-25", {1: 5.0, 2: -5.0}),
        "2025-26": _ratings("2025-26", {1: 9.0, 2: -9.0}),
    }
    base = phase4.baseline_frames(ratings, ["2024-25", "2025-26"], "2023-24")
    b1 = base["B1"].set_index(["season", "team_id"])["net"]
    b1s = base["B1s"].set_index(["season", "team_id"])["net"]
    assert b1[("2024-25", 1)] == 1.0  # 2023-24 actual
    assert b1[("2025-26", 1)] == 5.0  # 2024-25 actual, not 2023-24
    assert b1s[("2024-25", 1)] == 1.0
    assert b1s[("2025-26", 1)] == 1.0  # same information as the model: 2023-24 for both
    assert set(base["B1"]["season"]) == {"2024-25", "2025-26"}


def test_prev_net_diff_uses_previous_season_net() -> None:
    ratings = {
        "2023-24": _ratings("2023-24", {1: 1.0, 2: -1.0, 3: 0.0}),
        "2024-25": _ratings("2024-25", {1: 4.0, 2: -2.0}),
    }
    games = pd.DataFrame(
        {
            "season": ["2024-25", "2024-25"],
            "home_team_id": [1, 3],
            "away_team_id": [2, 2],
        }
    )
    diff = phase4.prev_net_diff(games, ratings)
    assert diff.iloc[0] == pytest.approx(1.0 - (-1.0))  # 2023-24 nets, not 2024-25
    assert diff.iloc[1] == pytest.approx(0.0 - (-1.0))


def test_prev_net_diff_is_nan_without_a_previous_rating() -> None:
    ratings = {"2023-24": _ratings("2023-24", {1: 1.0})}
    games = pd.DataFrame({"season": ["2024-25"], "home_team_id": [1], "away_team_id": [9]})
    assert np.isnan(phase4.prev_net_diff(games, ratings).iloc[0])


def _stint_rows(game_id: str, hp: list[int], ap: list[int]) -> list[dict[str, object]]:
    base: dict[str, object] = {
        "game_id": game_id,
        "stint": 0,
        "season": "2023-24",
        "home_team_id": 1,
        "away_team_id": 2,
        "home_poss": 2,
        "away_poss": 2,
    }
    rows = []
    for k, (h, a) in enumerate(zip(hp, ap, strict=True)):
        row = dict(base, stint=k, home_pts=h, away_pts=a)
        row.update({f"home_p{i}": i for i in range(1, 6)})
        row.update({f"away_p{i}": 10 + i for i in range(1, 6)})
        rows.append(row)
    return rows


def test_games_from_stints_sums_points_and_sets_home_win() -> None:
    stints = pd.DataFrame(
        _stint_rows("0022300001", [2, 3], [1, 1]) + _stint_rows("0022300002", [0, 1], [2, 2])
    )
    games = phase4.games_from_stints(stints).set_index("game_id")
    assert games.loc["0022300001", "home_pts"] == 5
    assert games.loc["0022300001", "margin"] == 3
    assert games.loc["0022300001", "home_win"] == 1.0
    assert games.loc["0022300002", "home_win"] == 0.0


def test_games_from_stints_adds_points_of_excluded_stints_to_the_final_score() -> None:
    # real stint tables drop stints without 5 + 5 players; their points sit in excluded_* columns
    # (one per-game value repeated on each row), and only stints + excluded equal the final score
    rows = _stint_rows("0022300001", [2], [2])
    for row in rows:
        row.update(excluded_home_pts=89, excluded_away_pts=93)
    games = phase4.games_from_stints(pd.DataFrame(rows)).set_index("game_id")
    assert games.loc["0022300001", "home_pts"] == 91
    assert games.loc["0022300001", "away_pts"] == 95
    assert games.loc["0022300001", "home_win"] == 0.0


def test_games_from_stints_rejects_a_tie() -> None:
    stints = pd.DataFrame(_stint_rows("0022300001", [2], [2]))
    with pytest.raises(ValueError, match="tied"):
        phase4.games_from_stints(stints)


def test_pace_map_is_possessions_per_game_and_rejects_bad_values() -> None:
    pace = phase4.pace_map({"2024-25": _ratings("2024-25", {1: 0.0}, poss=8200.0, games=82)})
    assert pace[("2024-25", 1)] == pytest.approx(100.0)
    bad = _ratings("2024-25", {1: 0.0}, poss=0.0)
    with pytest.raises(ValueError, match="pace"):
        phase4.pace_map({"2024-25": bad})


def test_usage_inputs_takes_latest_season_and_computes_attempt_share() -> None:
    frame = pd.DataFrame(
        {
            "season": ["2021-22", "2023-24", "2022-23"],
            "player_id": [7, 7, 8],
            "usg": [0.20, 0.25, 0.18],
            "fga": [100.0, 200.0, 50.0],
            "fta": [50.0, 100.0, 10.0],
        }
    )
    tov = pd.DataFrame(
        {"season": ["2021-22", "2023-24", "2022-23"], "player_id": [7, 7, 8], "tov": [10, 30, 5]}
    )
    out = phase4.usage_inputs(frame, tov, k=0.5).set_index("player_id")
    assert out.loc[7, "usg"] == 0.25  # latest training season, not the first
    assert out.loc[7, "a"] == pytest.approx((200 + 50) / (200 + 50 + 30))
    assert out.loc[8, "a"] == pytest.approx((50 + 5) / (50 + 5 + 5))


def test_usage_inputs_drops_players_without_turnovers_rather_than_imputing() -> None:
    frame = pd.DataFrame(
        {"season": ["2023-24"], "player_id": [7], "usg": [0.2], "fga": [10.0], "fta": [2.0]}
    )
    tov = pd.DataFrame({"season": ["2023-24"], "player_id": [99], "tov": [1]})
    assert phase4.usage_inputs(frame, tov, k=0.44).empty


def test_fill_draws_replaces_nan_with_the_column_point_estimate() -> None:
    draws = np.array([[1.0, np.nan], [np.nan, 4.0]])
    out = phase4.fill_draws(draws, np.array([10.0, 20.0]))
    np.testing.assert_allclose(out, [[1.0, 20.0], [10.0, 4.0]])


def _units(model: np.ndarray, ablation: np.ndarray, b1: np.ndarray) -> pd.DataFrame:
    n = len(model)
    return pd.DataFrame(
        {
            "stat": "pts",
            "target_season": "2024-25",
            "player_id": np.arange(n),
            "team_id": 1,
            "dev_model": model,
            "dev_b1": b1,
            "dev_b2": b1,
            "dev_ablation": ablation,
        }
    )


def test_gate_fails_when_model_does_not_beat_ablation() -> None:
    rng = np.random.default_rng(0)
    ablation = rng.uniform(1, 3, 400)
    units = _units(ablation + rng.normal(0, 0.1, 400), ablation, ablation + 0.5)
    gate = phase4.gate_verdict(units)
    assert gate["style_used"] is False
    assert gate["verdict"] == "style_excluded"
    assert gate["ci_hi"] > gate["gain"] > gate["ci_lo"]


def test_gate_fails_when_model_is_worse() -> None:
    rng = np.random.default_rng(1)
    ablation = rng.uniform(1, 3, 400)
    units = _units(ablation + 1.0 + rng.normal(0, 0.1, 400), ablation, ablation + 0.5)
    gate = phase4.gate_verdict(units)
    assert gate["gain"] < 0
    assert gate["style_used"] is False


def test_gate_passes_only_with_positive_gain_and_z_at_least_tie_z() -> None:
    rng = np.random.default_rng(2)
    ablation = rng.uniform(1, 3, 400)
    units = _units(ablation - 0.5 + rng.normal(0, 0.1, 400), ablation, ablation + 0.5)
    gate = phase4.gate_verdict(units)
    assert gate["gain"] == pytest.approx(0.5, abs=0.05)
    assert gate["z"] >= phase4.TIE_Z
    assert gate["style_used"] is True
    assert gate["verdict"] == "style_used"


def test_gate_positive_but_insignificant_gain_is_excluded() -> None:
    units = _units(
        np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([1.1, 1.9, 3.1, 3.9]),
        np.array([2.0, 2.0, 2.0, 2.0]),
    )
    gate = phase4.gate_verdict(units)
    assert gate["gain"] == pytest.approx(0.0, abs=1e-12) or gate["z"] < phase4.TIE_Z
    assert gate["style_used"] is False


def test_expected_false_benchmarks_is_the_null_tail() -> None:
    assert phase4.expected_false_benchmarks(832) == pytest.approx(832 * 0.025, abs=0.1)


def _rel(shift: float) -> pd.DataFrame:
    p = np.linspace(0.05, 0.95, 10)
    return pd.DataFrame(
        {
            "bin": range(10),
            "lo": np.arange(10) / 10,
            "hi": (np.arange(10) + 1) / 10,
            "n": 20,
            "mean_pred": p,
            "observed": np.clip(p + shift, 0, 1),
        }
    )


def test_calibration_svg_is_well_formed_with_one_series_per_predictor() -> None:
    text = phase4.calibration_svg({"sim": _rel(0.0), "r1": _rel(0.02), "r2": _rel(-0.02)})
    root = ET.fromstring(text)
    ns = {"s": "http://www.w3.org/2000/svg"}
    series = root.findall(".//s:g[@class='series']", ns)
    assert [g.get("data-name") for g in series] == ["sim", "r1", "r2"]
    labels = {t.text for t in root.iter("{http://www.w3.org/2000/svg}text")}
    assert {"sim", "r1", "r2"} <= labels  # legend
    assert any("predicted" in (t or "").lower() for t in labels)
    assert any("observed" in (t or "").lower() for t in labels)
    assert text == phase4.calibration_svg({"sim": _rel(0.0), "r1": _rel(0.02), "r2": _rel(-0.02)})


def test_calibration_svg_skips_empty_bins() -> None:
    rel = _rel(0.0)
    rel.loc[0, ["mean_pred", "observed"]] = np.nan
    ET.fromstring(phase4.calibration_svg({"sim": rel}))


# ---------------------------------------------------------------- synthetic league

N_TEAMS = 6
PER_TEAM = 9
TRAIN = ["2021-22", "2022-23", "2023-24"]
HELD = ["2024-25", "2025-26"]
COEF = 0.44
LAM = 50.0
BOX = ["fgm", "fga", "fg3m", "fg3a", "fta", "oreb", "dreb", "tov", "pts"]


def _strength(team: int) -> float:
    return {1: 0.35, 2: 0.1, 3: 0.0, 4: -0.05, 5: -0.1, 6: -0.3}[team]


def _players(team: int) -> list[int]:
    return [team * 100 + i for i in range(PER_TEAM)]


def _season_games(season: str) -> list[tuple[str, int, int]]:
    yy = int(season[:4]) % 100
    games = []
    n = 0
    for _ in range(2):
        for h in range(1, N_TEAMS + 1):
            for a in range(1, N_TEAMS + 1):
                if h != a:
                    n += 1
                    games.append((f"002{yy:02d}{n:05d}", h, a))
    return games


def _world(root: Path) -> dict[str, Path]:
    rng = np.random.default_rng(7)
    stint_rows: dict[str, list[dict[str, object]]] = {}
    team_rows, player_rows, base_rows, adv_rows = [], [], [], []
    for season in [*TRAIN, *HELD]:
        stints = []
        for gid, h, a in _season_games(season):
            tot = {h: 0, a: 0}
            rows = []
            for k in range(6):
                hp = rng.choice(_players(h), 5, replace=False)
                ap = rng.choice(_players(a), 5, replace=False)
                hposs, aposs = int(rng.integers(1, 6)), int(rng.integers(1, 6))
                hpts = int(rng.choice([0, 1, 2, 3], hposs, p=[0.45, 0.1, 0.35, 0.1]).sum())
                apts = int(rng.choice([0, 1, 2, 3], aposs, p=[0.45, 0.1, 0.35, 0.1]).sum())
                if rng.random() < 0.5 + _strength(h) - _strength(a):
                    hpts += 1
                tot[h] += hpts
                tot[a] += apts
                row: dict[str, object] = {
                    "game_id": gid,
                    "stint": k,
                    "start": 0.0,
                    "end": 1.0,
                    "season": season,
                    "home_team_id": h,
                    "away_team_id": a,
                    "home_pts": hpts,
                    "away_pts": apts,
                    "home_poss": hposs,
                    "away_poss": aposs,
                }
                row.update({f"home_p{i + 1}": int(p) for i, p in enumerate(hp)})
                row.update({f"away_p{i + 1}": int(p) for i, p in enumerate(ap)})
                rows.append(row)
            if tot[h] == tot[a]:
                rows[-1]["home_pts"] = int(rows[-1]["home_pts"]) + 1  # type: ignore[call-overload]
                tot[h] += 1
            if gid == _season_games(season)[0][0] and season in HELD:
                pass
            stints.extend(rows)
            for t, opp in ((h, a), (a, h)):
                b = {c: float(rng.integers(20, 45)) for c in BOX}
                b["pts"] = float(tot[t])
                b["fga"] = 85.0
                team_rows.append(
                    {"season": season, "team_id": t, "game_id": gid, "min": 240,
                     "wl": "W" if tot[t] > tot[opp] else "L", **b}
                )  # fmt: skip
                player_rows.append(
                    {"season": season, "team_id": t, "game_id": gid, "min": 240, "player_id": t}
                )
        stint_rows[season] = stints
    for season in [*TRAIN, *HELD]:
        for t in range(1, N_TEAMS + 1):
            for p in _players(t):
                base_rows.append(
                    {"season": season, "player_id": p, "age": 26.0, "pts": 800, "fga": 700,
                     "fta": 200, "tov": 120}
                )  # fmt: skip
                adv_rows.append(
                    {"season": season, "player_id": p, "usg_pct": 0.18 + 0.01 * (p % 5)}
                )
    # one training-season player has no usage row at all: his lineups get U = 0
    adv_rows = [r for r in adv_rows if r["player_id"] != 100]
    base_rows = [r for r in base_rows if r["player_id"] != 100]

    db = root / "world.duckdb"
    con = duckdb.connect(str(db))
    for name, rows in (
        ("raw_leaguegamelog__t", team_rows),
        ("raw_leaguegamelog__p", player_rows),
        ("raw_leaguedashplayerstats__base", base_rows),
        ("raw_leaguedashplayerstats__advanced", adv_rows),
    ):
        frame = pd.DataFrame(rows)
        con.register("df", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
        con.unregister("df")
    # a held-out game in the log with no stints: must be counted and disclosed
    con.execute(
        "INSERT INTO raw_leaguegamelog__t SELECT season, team_id, '0029999999', min, wl, "
        + ", ".join(BOX)
        + " FROM raw_leaguegamelog__t WHERE season = '2024-25' AND game_id = "
        + f"'{_season_games('2024-25')[0][0]}'"
    )
    con.close()

    processed = root / "processed"
    for season, rows in stint_rows.items():
        path = processed / "derived" / "stints" / f"season={season}" / "data.parquet"
        path.parent.mkdir(parents=True)
        pd.DataFrame(rows).to_parquet(path, index=False)

    phase2 = root / "phase2"
    phase2.mkdir()
    (phase2 / "systems_summary.json").write_text(json.dumps({"possession_coef": COEF}))
    axes = []
    for season in [*TRAIN, *HELD]:
        for t in range(1, N_TEAMS + 1):
            for side in "OD":
                axes.append(
                    {"season": season, "team_id": t, "side": side, "tier": "box",
                     "unit": "team_season", "axis_1": rng.normal(), "axis_2": rng.normal()}
                )  # fmt: skip
    pd.DataFrame(axes).to_parquet(phase2 / "systems_assign.parquet", index=False)

    train = pd.concat([pd.DataFrame(stint_rows[s]) for s in TRAIN], ignore_index=True)
    fit = fit_rapm(train, lams=[LAM])
    models, outputs = root / "models3", root / "outputs3"
    models.mkdir()
    outputs.mkdir()
    (models / "rapm_pooled.json").write_text(json.dumps({"lam": fit.lam}))
    fit.table.to_parquet(outputs / "rapm_pooled.parquet", index=False)
    UsageCurve(
        basis="linear", knots=(), center=0.2, scale=0.1, coef=(0.05,), band={}, k=COEF,
        seed=42, n_boot=0, train_seasons=tuple(TRAIN), cv_mse={}, cv_fold_mse={},
        cv_diff_se={}, n_rows=0, n_players=0,
    ).save(models / "usage_curve.json")  # fmt: skip

    gate = root / "gate"
    gate.mkdir()
    ablation = rng.uniform(1, 3, 300)
    _units(ablation + rng.normal(0, 0.2, 300), ablation, ablation + 0.4).to_parquet(
        gate / "factor_validation_units.parquet", index=False
    )
    (gate / "phase3_summary.json").write_text(
        json.dumps(
            {
                "parts": {
                    "factors": {
                        "prior_source_counts": {"box": {"O": {"coach_segment": 5, "none": 1}}}
                    }
                }
            }
        )
    )
    return {"db": db, "processed": processed, "phase2": phase2, "models3": models,
            "outputs3": outputs, "gate": gate}  # fmt: skip


@pytest.fixture(scope="module")
def world(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    return _world(tmp_path_factory.mktemp("world"))


@pytest.fixture()
def small_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(phase4, "BENCH_FIRST", "2021-22")
    monkeypatch.setattr(phase4, "STINT_FIRST", "2021-22")
    monkeypatch.setattr(phase4, "USAGE_FIRST", "2021-22")


def _argv(world: dict[str, Path], out: Path, *extra: str) -> list[str]:
    return [
        "--outputs-dir", str(out / "outputs"),
        "--models-dir", str(out / "models"),
        "--report", str(out / "report.md"),
        "--svg", str(out / "cal.svg"),
        "--phase2-dir", str(world["phase2"]),
        "--phase3-models-dir", str(world["models3"]),
        "--phase3-outputs-dir", str(world["outputs3"]),
        "--gate-dir", str(world["gate"]),
        "--db", str(world["db"]),
        "--processed-dir", str(world["processed"]),
        "--B", "5", "--n-sims", "50",
        *extra,
    ]  # fmt: skip


def test_end_to_end_writes_every_output_and_report_is_reproducible(
    world: dict[str, Path], tmp_path: Path, small_ranges: None
) -> None:
    assert phase4.main(_argv(world, tmp_path)) == 0
    out = tmp_path / "outputs"
    for name in (
        "benchmark_teams.parquet", "benchmark_table.parquet", "benchmark_coverage.parquet",
        "projection.parquet", "projection_validation.parquet", "sim_games.parquet",
        "sim_scores.parquet", "sim_reliability.parquet", "phase4_summary.json",
    ):  # fmt: skip
        assert (out / name).exists(), name
    for name in ("projection.json", "sim.json"):
        model = json.loads((tmp_path / "models" / name).read_text())
        assert model["seed"] == 42
        assert model["gate"]["verdict"] == "style_excluded"
    sim = json.loads((tmp_path / "models" / "sim.json").read_text())
    assert sim["n_sims"] == 50 and sim["B"] == 5 and len(sim["pi"]) == 5
    assert sim["tiers"] == ["pbp", "rotation", "box"]
    report = (tmp_path / "report.md").read_text()
    for needle in (
        "Benchmarks", "Team projection", "Possession simulator", "style_excluded",
        "System features are excluded by the gate",
        "conditional", "vs B1s", "R1 (rating-only logistic)", "R2 (normal margin",
    ):  # fmt: skip
        assert needle in report, needle
    root = ET.fromstring((tmp_path / "cal.svg").read_text())
    names = [g.get("data-name") for g in root.iter("{http://www.w3.org/2000/svg}g")
             if g.get("class") == "series"]  # fmt: skip
    assert names == ["sim", "r1", "r2"]
    assert "cal.svg" in report

    first = (tmp_path / "report.md").read_bytes()
    svg = (tmp_path / "cal.svg").read_bytes()
    assert phase4.main(_argv(world, tmp_path, "--report-only")) == 0
    assert (tmp_path / "report.md").read_bytes() == first
    assert (tmp_path / "cal.svg").read_bytes() == svg


def test_projection_matches_saved_pooled_rapm_and_baselines_cover_both_targets(
    world: dict[str, Path], tmp_path: Path, small_ranges: None
) -> None:
    assert phase4.main(_argv(world, tmp_path, "--parts", "projection")) == 0
    val = pd.read_parquet(tmp_path / "outputs" / "projection_validation.parquet")
    both = val[(val["target_season"] == "both") & (val["rating"] == "net")]
    assert set(both["predictor"]) == {"model", "B1", "B1s"}
    proj = pd.read_parquet(tmp_path / "outputs" / "projection.parquet")
    assert set(proj["season"]) == set(HELD)
    assert proj["net_hat"].notna().all() and proj["net_actual"].notna().all()
    assert not (tmp_path / "outputs" / "sim_games.parquet").exists()


def test_sim_part_discloses_missing_stint_game_and_missing_usage(
    world: dict[str, Path], tmp_path: Path, small_ranges: None
) -> None:
    assert phase4.main(_argv(world, tmp_path, "--parts", "projection,sim")) == 0
    summary = json.loads((tmp_path / "outputs" / "phase4_summary.json").read_text())
    sim = summary["parts"]["sim"]
    assert sim["n_games_no_stints"] == {"2024-25": 1, "2025-26": 0}
    assert sim["n_lineups_no_usage"] > 0
    assert 0 < sim["no_usage_possession_share"] < 1
    games = pd.read_parquet(tmp_path / "outputs" / "sim_games.parquet")
    assert len(games) == sim["n_games"]
    probs = games[["sim", "sim_nousage", "r1", "r2"]].to_numpy()
    assert np.isfinite(probs).all() and ((probs >= 0) & (probs <= 1)).all()


def test_pooled_rapm_mismatch_raises(
    world: dict[str, Path], tmp_path: Path, small_ranges: None
) -> None:
    bad = tmp_path / "outputs3"
    bad.mkdir()
    table = pd.read_parquet(world["outputs3"] / "rapm_pooled.parquet")
    table["o_rapm"] += 1e-3
    table.to_parquet(bad / "rapm_pooled.parquet", index=False)
    args = _argv(world, tmp_path, "--parts", "projection")
    args[args.index("--phase3-outputs-dir") + 1] = str(bad)
    with pytest.raises(ValueError, match="rapm_pooled"):
        phase4.main(args)


def test_gate_pass_asks_for_a_replan(
    world: dict[str, Path], tmp_path: Path, small_ranges: None
) -> None:
    gate = tmp_path / "gate"
    gate.mkdir()
    ablation = np.linspace(1, 3, 300)
    _units(ablation - 0.5 + np.sin(np.arange(300)) * 0.05, ablation, ablation + 1).to_parquet(
        gate / "factor_validation_units.parquet", index=False
    )
    (gate / "phase3_summary.json").write_text(json.dumps({"parts": {"factors": {}}}))
    args = _argv(world, tmp_path, "--parts", "benchmarks")
    args[args.index("--gate-dir") + 1] = str(gate)
    with pytest.raises(NotImplementedError, match="gate passed: re-plan required"):
        phase4.main(args)


def test_missing_stint_file_fails_clearly(
    world: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, small_ranges: None
) -> None:
    monkeypatch.setattr(phase4, "STINT_FIRST", "2019-20")
    with pytest.raises(FileNotFoundError, match="2019-20"):
        phase4.main(_argv(world, tmp_path, "--parts", "projection"))


def test_report_math_helpers_are_finite() -> None:
    assert math.isfinite(phase4.expected_false_benchmarks(10))
