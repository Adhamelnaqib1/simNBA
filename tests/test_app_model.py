"""Tests for simnba.app_model: app ratings (M1), factor draws (M6) and the runner's outputs."""

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest
from test_rapm import HIGH, HOME, PLAYER0, make_stints, make_truth
from test_system_factors import SEASONS, World, make_world

from simnba import app_model
from simnba import system_factors as sf
from simnba.app_model import (
    _saved_lam,
    check_factor_betas,
    check_factor_intervals,
    check_ratings_against_saved,
    fit_app_rapm,
    main,
    read_stints,
    run_factors,
    run_ratings,
    season_range,
)
from simnba.config import PBP_BACKFILL_FIRST_SEASON
from simnba.exposure import COUNT_STATS
from simnba.phase3 import FactorInputs
from simnba.rapm import bootstrap_rapm_draws, fit_rapm

LAM = 1e3
USE = "app display only; not validated; never for accuracy claims"
RATINGS_SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
FACTOR_STATS = ("pts", "dreb")
FACTOR_B = 4


def _write_stints(processed: Path, season: str, stints: pd.DataFrame) -> None:
    path = processed / "derived" / "stints" / f"season={season}" / "data.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    stints.drop(columns=["season"]).to_parquet(path, index=False)


def _files(path: Path) -> list[Path]:
    return sorted(p for p in path.rglob("*") if p.is_file()) if path.exists() else []


def _ratings_world(tmp_path: Path) -> tuple[Path, Path]:
    """Stints for 2022-23..2025-26 and a saved pooled table fitted to 2022-23..2023-24."""
    truth = make_truth()
    processed = tmp_path / "processed"
    for k, season in enumerate(RATINGS_SEASONS):
        stints = make_stints(truth, seed=k, n_games=150, season=season, game_prefix=season)
        _write_stints(processed, season, stints)
    saved = tmp_path / "rapm_pooled.parquet"
    fit_app_rapm(
        pd.concat([read_stints(processed, s) for s in RATINGS_SEASONS[:2]], ignore_index=True),
        LAM,
        B=0,
    ).table.to_parquet(saved, index=False)
    return processed, saved


def _run_ratings(tmp_path: Path, processed: Path, saved: Path, **overrides: object) -> dict:
    kwargs: dict = dict(
        processed_dir=processed,
        first="2022-23",
        train_last="2025-26",
        lam=LAM,
        B=5,
        seed=42,
        saved_pooled=saved,
        outputs_dir=tmp_path / "outputs",
        models_dir=tmp_path / "models",
        check=True,
        commit="testcommit",
    )
    kwargs.update(overrides)
    return run_ratings(**kwargs)


@pytest.fixture(scope="module")
def train_2023() -> pd.DataFrame:
    return make_stints(make_truth(), seed=1, n_games=800, season="2023-24", game_prefix="a")


def test_planted_effects_recovered_through_2025_26() -> None:
    truth = make_truth()
    stints = pd.concat(
        [
            make_stints(truth, seed=1, n_games=1000, season="2023-24", game_prefix="a"),
            make_stints(truth, seed=2, n_games=1000, season="2025-26", game_prefix="b"),
        ],
        ignore_index=True,
    )
    app = fit_app_rapm(stints, LAM, B=0)
    t = app.table.set_index("player_id").sort_index()
    corr_o = np.corrcoef(t["o_rapm"].to_numpy(), truth.o)[0, 1]
    corr_d = np.corrcoef(t["d_rapm"].to_numpy(), truth.d)[0, 1]
    print(f"app recovery corr_o={corr_o:.3f} corr_d={corr_d:.3f} home26={app.home['2025-26']:.3f}")
    assert corr_o >= 0.9
    assert corr_d >= 0.9
    assert app.home["2025-26"] == pytest.approx(HOME, abs=0.5)
    assert app.seasons == ("2023-24", "2025-26")
    assert set(app.level) == {"2023-24", "2025-26"}
    assert t.loc[PLAYER0 + HIGH, "d_rapm"] > 0  # planted D = +6, positive means good defence


def test_matches_fit_rapm_on_training_seasons(train_2023: pd.DataFrame) -> None:
    app = fit_app_rapm(train_2023, LAM, B=0)
    ref = fit_rapm(train_2023, lams=[LAM])
    assert list(app.table.columns) == list(ref.table.columns)
    assert app.table["player_id"].tolist() == ref.table["player_id"].tolist()
    for col in ("o_rapm", "d_rapm", "net_rapm", "poss_o", "poss_d"):
        np.testing.assert_allclose(app.table[col], ref.table[col], rtol=0, atol=1e-10)
    assert app.table["low_info"].tolist() == ref.table["low_info"].tolist()
    assert app.level.keys() == ref.level.keys()
    assert app.level["2023-24"] == pytest.approx(ref.level["2023-24"], abs=1e-10)
    assert app.home["2023-24"] == pytest.approx(ref.home["2023-24"], abs=1e-10)
    assert app.lam == LAM
    assert app.n_games == train_2023["game_id"].nunique()


def test_draws_equal_bootstrap_rapm_draws_exactly(train_2023: pd.DataFrame) -> None:
    app = fit_app_rapm(train_2023, LAM, B=8, seed=42)
    ref = fit_rapm(train_2023, lams=[LAM])
    o, d = bootstrap_rapm_draws(train_2023, ref, B=8, seed=42)
    np.testing.assert_array_equal(app.draws_o, o)
    np.testing.assert_array_equal(app.draws_d, d)
    assert app.draws_o.shape == (8, len(app.table))


def test_accepts_2025_26_while_fit_rapm_still_refuses_held_out_seasons(
    train_2023: pd.DataFrame,
) -> None:
    late = train_2023.assign(season="2025-26")
    app = fit_app_rapm(late, LAM, B=0)
    assert app.seasons == ("2025-26",)
    with pytest.raises(ValueError, match="held-out"):
        fit_rapm(late, lams=[LAM])
    with pytest.raises(ValueError, match="held-out"):
        fit_rapm(train_2023.assign(season="2024-25"), lams=[LAM])


def test_player_absent_from_some_draws_is_nan_not_zero(train_2023: pd.DataFrame) -> None:
    rare = 99999
    sub = train_2023[train_2023.game_id < "a00300"].copy()
    sub.loc[sub.index[5], "home_p1"] = rare  # one stint in one game
    app = fit_app_rapm(sub, LAM, B=30, seed=42)
    col = list(app.table["player_id"]).index(rare)
    absent = np.isnan(app.draws_o[:, col])
    assert 0 < absent.sum() < 30
    assert not (app.draws_o[:, col] == 0.0).any()


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_lam_must_be_positive_and_finite(train_2023: pd.DataFrame, bad: float) -> None:
    with pytest.raises(ValueError, match="lam"):
        fit_app_rapm(train_2023, bad, B=0)


def test_check_against_saved_passes_on_equal_and_raises_on_change(
    train_2023: pd.DataFrame,
) -> None:
    table = fit_app_rapm(train_2023, LAM, B=0).table
    assert check_ratings_against_saved(table, table.copy()) == 0.0
    changed = table.copy()
    changed.loc[0, "o_rapm"] += 1e-6
    with pytest.raises(ValueError, match="differs"):
        check_ratings_against_saved(table, changed)
    reordered = table.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValueError, match="differs"):
        check_ratings_against_saved(table, reordered)


def test_ratings_check_refuses_a_nan_on_one_side_even_with_another_large_change(
    train_2023: pd.DataFrame,
) -> None:
    saved = fit_app_rapm(train_2023, LAM, B=0).table.copy()
    table = saved.copy()
    saved.loc[0, "o_rapm"] = np.nan  # NaN on the saved side only
    table.loc[1, "o_rapm"] += 5.0  # a large change elsewhere must not hide the NaN
    with pytest.raises(ValueError, match="differs"):
        check_ratings_against_saved(table, saved)


def test_factor_betas_check_reports_and_raises() -> None:
    point = {(0, 1): 0.25, (1, 1): -0.5}
    saved = [{"r": 0, "j": 1, "beta": 0.25}, {"r": 1, "j": 1, "beta": -0.5}]
    assert check_factor_betas(point, saved) == 0.0
    saved[1]["beta"] = -0.5 + 1e-5
    with pytest.raises(ValueError, match="beta"):
        check_factor_betas(point, saved)


def test_factor_betas_check_refuses_a_nan_on_one_side_even_with_another_large_change() -> None:
    point = {(0, 1): float("nan"), (1, 1): -0.5}
    saved = [{"r": 0, "j": 1, "beta": 0.25}, {"r": 1, "j": 1, "beta": 4.5}]
    with pytest.raises(ValueError, match="beta"):
        check_factor_betas(point, saved)


def test_factor_intervals_check_reports_and_raises() -> None:
    table = pd.DataFrame(
        {
            "stat": ["ast", "ast"],
            "system_tier": ["box", "box"],
            "r": [0, 1],
            "j": [1, 1],
            "w_lo": [0.9, np.nan],
            "w_hi": [1.1, np.nan],
        }
    )
    assert check_factor_intervals(table, table.copy()) == 0.0
    saved = table.copy()
    saved.loc[0, "w_hi"] = 1.2
    with pytest.raises(ValueError, match="w_hi"):
        check_factor_intervals(table, saved)
    missing_nan = table.copy()
    missing_nan.loc[1, "w_lo"] = 0.8
    with pytest.raises(ValueError, match="w_lo"):
        check_factor_intervals(table, missing_nan)


def test_read_stints_missing_season_is_an_error(tmp_path: Path, train_2023: pd.DataFrame) -> None:
    _write_stints(tmp_path, "2023-24", train_2023)
    with pytest.raises(FileNotFoundError, match="2022-23"):
        read_stints(tmp_path, "2022-23")


@pytest.mark.parametrize("train_last", ["2023-24", "2025-26"])
def test_runner_writes_metadata_and_outputs(tmp_path: Path, train_last: str) -> None:
    processed, saved = _ratings_world(tmp_path)
    outputs, models = tmp_path / "outputs", tmp_path / "models"
    meta = _run_ratings(tmp_path, processed, saved, train_last=train_last)
    written = json.loads((models / "ratings.json").read_text())
    for key in (
        "lam", "seed", "B", "train_seasons", "level", "home", "tiers", "git_commit",
        "n_games", "n_players", "heldout_included", "heldout_seasons_used", "use", "check",
    ):  # fmt: skip
        assert key in written
    assert written == meta
    assert written["seed"] == 42 and written["B"] == 5 and written["lam"] == LAM
    assert written["git_commit"] == "testcommit"
    assert written["tiers"] == ["pbp", "rotation"]
    assert written["use"] == USE
    assert written["heldout_included"] is (train_last == "2025-26")
    assert written["heldout_seasons_used"] == (
        ["2024-25", "2025-26"] if train_last == "2025-26" else []
    )
    assert written["check"]["worst_abs_diff"] <= 1e-8
    if train_last == "2023-24":
        assert written["check"]["covers"] == ("full fit to 2023-24, against the saved pooled RAPM")
    else:
        assert written["check"]["covers"] == (
            "refit to 2023-24 only, against the saved pooled RAPM; "
            "the full fit to 2025-26 is not checked"
        )
    assert pd.read_parquet(outputs / "ratings.parquet").shape[0] == written["n_players"]
    npz = np.load(outputs / "draws.npz")
    assert set(npz.files) == {"players", "draws_o", "draws_d"}
    assert npz["draws_o"].shape == (5, written["n_players"])


def test_run_ratings_refuses_a_changed_saved_table_and_writes_nothing(tmp_path: Path) -> None:
    processed, saved = _ratings_world(tmp_path)
    changed = pd.read_parquet(saved)
    changed.loc[0, "o_rapm"] += 1e-6
    changed.to_parquet(saved, index=False)
    with pytest.raises(ValueError, match="differs"):
        _run_ratings(tmp_path, processed, saved)
    assert _files(tmp_path / "outputs") == []
    assert _files(tmp_path / "models") == []


def test_draws_npz_follows_table_order_and_matches_the_fit(tmp_path: Path) -> None:
    processed, saved = _ratings_world(tmp_path)
    _run_ratings(tmp_path, processed, saved)
    npz = np.load(tmp_path / "outputs" / "draws.npz")
    table = pd.read_parquet(tmp_path / "outputs" / "ratings.parquet")
    ref = fit_app_rapm(
        pd.concat([read_stints(processed, s) for s in RATINGS_SEASONS], ignore_index=True),
        LAM,
        B=5,
        seed=42,
    )
    assert npz["players"].tolist() == table["player_id"].tolist()
    assert npz["players"].tolist() == ref.table["player_id"].tolist()
    np.testing.assert_array_equal(npz["draws_o"], ref.draws_o)
    np.testing.assert_array_equal(npz["draws_d"], ref.draws_d)


def test_saved_lam_reads_the_value_and_errors_when_missing(tmp_path: Path) -> None:
    path = tmp_path / "rapm_pooled.json"
    path.write_text(json.dumps({"lam": 777.5, "seed": 42}))
    assert _saved_lam(path) == 777.5
    path.write_text(json.dumps({"seed": 42}))
    with pytest.raises(ValueError, match="lam"):
        _saved_lam(path)


def test_main_fits_the_ratings_at_the_saved_lambda(tmp_path: Path) -> None:
    truth = make_truth()
    processed = tmp_path / "processed"
    for k, season in enumerate(season_range(PBP_BACKFILL_FIRST_SEASON, "2023-24")):
        stints = make_stints(truth, seed=k, n_games=8, season=season, game_prefix=season)
        _write_stints(processed, season, stints)
    phase3 = tmp_path / "phase3_models"
    phase3.mkdir()
    (phase3 / "rapm_pooled.json").write_text(json.dumps({"lam": 777.0}))
    models, outputs = tmp_path / "models", tmp_path / "outputs"
    code = main(
        [
            "--parts", "ratings", "--train-last", "2023-24", "--no-check", "--B", "3",
            "--processed-dir", str(processed),
            "--phase3-models-dir", str(phase3),
            "--phase3-outputs-dir", str(tmp_path / "phase3_outputs"),
            "--models-dir", str(models), "--outputs-dir", str(outputs),
        ]
    )  # fmt: skip
    assert code == 0
    assert json.loads((models / "ratings.json").read_text())["lam"] == 777.0


def _factor_inputs(world: World) -> FactorInputs:
    """Exposure with a 2024-25 copy of the last season, which the factor fit must not train on."""
    exposure = world.exposure
    late = exposure[exposure["season"] == SEASONS[-1]].assign(season="2024-25")
    return FactorInputs(
        pd.concat([exposure, late], ignore_index=True),
        world.ages,
        pd.Series(dtype="float64"),
    )


def _oracle(world: World) -> tuple[dict[str, sf.FactorFit], pd.DataFrame]:
    """Box-tier fits and table from the public functions, on training seasons only."""
    exposure = world.exposure
    ages, roles, systems = (
        world.ages,
        world.roles,
        world.systems,
    )
    fits = {
        stat: sf.fit_system_factors(
            sf.build_design(exposure, ages, roles, systems, stat, system_tier="box"),
            seed=42,
            B=FACTOR_B,
        )
        for stat in FACTOR_STATS
    }
    ident = sf.identification(exposure, roles, systems, train=SEASONS, system_tier="box")
    return fits, sf.factor_table(list(fits.values()), ident)


def _write_reference(
    models: Path, outputs: Path, fits: dict[str, sf.FactorFit], table: pd.DataFrame
) -> None:
    models.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    for stat, fit in fits.items():
        beta = [{"r": r, "j": j, "beta": b} for (r, j), b in fit.beta().items()]
        (models / f"factors_box_{stat}.json").write_text(json.dumps({"beta": beta}))
    table.to_parquet(outputs / "factor_table.parquet", index=False)


def _factor_run(tmp_path: Path, world: World) -> dict:
    return run_factors(
        _factor_inputs(world),
        world.roles,
        world.systems,
        stats=FACTOR_STATS,
        B=FACTOR_B,
        seed=42,
        phase3_models_dir=tmp_path / "p3_models",
        phase3_outputs_dir=tmp_path / "p3_outputs",
        outputs_dir=tmp_path / "outputs",
        models_dir=tmp_path / "models",
        commit="testcommit",
    )


@pytest.fixture(scope="module")
def factor_world() -> World:
    return _with_coach_segments(make_world(seed=7, n_per_role=15))


def _with_coach_segments(world: World) -> World:
    """Add a box-tier segment row to every team-season, as the real systems table has.

    The head coach is read from segment rows only, so without them `identification` finds no coach
    for any team-season and warns. The copy keeps the team-season's axes and coach; the fits read
    team-season rows only, so their numbers do not change.
    """
    team_seasons = world.systems[world.systems["unit"] == "team_season"]
    segments = team_seasons.assign(unit="segment")
    systems = pd.concat([world.systems, segments], ignore_index=True)
    return World(world.exposure, world.ages, world.roles, systems)


@pytest.fixture(scope="module")
def factor_oracle(factor_world: World) -> tuple[dict[str, sf.FactorFit], pd.DataFrame]:
    return _oracle(factor_world)


def _setup_reference(tmp_path: Path, fits: dict[str, sf.FactorFit], table: pd.DataFrame) -> None:
    _write_reference(tmp_path / "p3_models", tmp_path / "p3_outputs", fits, table)


def test_run_factors_round_trips_terms_beta_and_draws(
    tmp_path: Path, factor_world: World, factor_oracle: tuple[dict[str, sf.FactorFit], pd.DataFrame]
) -> None:
    fits, table = factor_oracle
    _setup_reference(tmp_path, fits, table)
    meta = _factor_run(tmp_path, factor_world)
    npz = np.load(tmp_path / "outputs" / "factor_draws.npz")
    assert list(npz["stats"]) == list(FACTOR_STATS)
    for stat, fit in fits.items():
        terms = fit.design.terms
        assert npz[f"{stat}__terms"].tolist() == [list(t) for t in terms]
        expected_beta = np.array([fit.beta()[t] for t in terms])
        np.testing.assert_allclose(npz[f"{stat}__beta"], expected_beta, rtol=0, atol=1e-10)
        np.testing.assert_allclose(
            npz[f"{stat}__draws"], fit.boot, rtol=0, atol=1e-10, equal_nan=True
        )
        assert meta["lam"][stat] == pytest.approx(fit.lam)
    assert meta["check"]["worst_beta_diff"] <= 1e-10
    assert meta["check"]["worst_interval_diff"] <= 1e-10
    assert meta["train_seasons"][-1] == "2023-24"


def test_run_factors_raises_when_a_saved_beta_is_changed(
    tmp_path: Path, factor_world: World, factor_oracle: tuple[dict[str, sf.FactorFit], pd.DataFrame]
) -> None:
    fits, table = factor_oracle
    _setup_reference(tmp_path, fits, table)
    path = tmp_path / "p3_models" / "factors_box_pts.json"
    saved = json.loads(path.read_text())
    saved["beta"][0]["beta"] += 1e-5
    path.write_text(json.dumps(saved))
    with pytest.raises(ValueError, match="beta"):
        _factor_run(tmp_path, factor_world)
    assert _files(tmp_path / "outputs") == []


def test_run_factors_raises_when_a_saved_interval_is_changed(
    tmp_path: Path, factor_world: World, factor_oracle: tuple[dict[str, sf.FactorFit], pd.DataFrame]
) -> None:
    fits, table = factor_oracle
    _setup_reference(tmp_path, fits, table)
    path = tmp_path / "p3_outputs" / "factor_table.parquet"
    saved = pd.read_parquet(path)
    box = saved.index[saved["system_tier"] == "box"][0]
    saved.loc[box, "w_hi"] += 0.05
    saved.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="w_hi"):
        _factor_run(tmp_path, factor_world)


def _main_args(tmp_path: Path, parts: str) -> list[str]:
    """CLI arguments for ``main`` with every path inside ``tmp_path``; the DuckDB file is real."""
    db = tmp_path / "simnba.duckdb"
    duckdb.connect(str(db)).close()
    return [
        "--parts", parts,
        "--db", str(db),
        "--phase2-dir", str(tmp_path / "phase2"),
        "--phase3-models-dir", str(tmp_path / "p3m"),
        "--phase3-outputs-dir", str(tmp_path / "p3o"),
        "--models-dir", str(tmp_path / "models"),
        "--outputs-dir", str(tmp_path / "outputs"),
    ]  # fmt: skip


def _stub_main_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stub the factor part's Phase 2 and DuckDB loaders, not the logic under test."""
    monkeypatch.setattr(app_model, "_load_phase2", lambda path: (None, None, None))
    monkeypatch.setattr(app_model, "load_factor_data", lambda con, coef, **kw: None)
    monkeypatch.setattr(app_model, "git_commit", lambda: "testcommit")


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        ("factors", ["factors"]),
        ("ratings", ["ratings"]),
        ("ratings,factors", ["ratings", "factors"]),
    ],
)
def test_main_runs_exactly_the_requested_parts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, parts: str, expected: list[str]
) -> None:
    calls: list[str] = []
    _stub_main_inputs(monkeypatch)
    monkeypatch.setattr(
        app_model,
        "run_ratings",
        lambda **kw: calls.append("ratings") or {"n_players": 0, "n_games": 0, "check": None},
    )
    monkeypatch.setattr(
        app_model,
        "run_factors",
        lambda *a, **kw: calls.append("factors") or {"stats": [], "check": None},
    )
    monkeypatch.setattr(app_model, "_saved_lam", lambda path: LAM)
    assert main(_main_args(tmp_path, parts)) == 0
    assert calls == expected


def test_main_factor_part_passes_count_stats_and_the_factor_settings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: dict[str, Any] = {}
    _stub_main_inputs(monkeypatch)
    monkeypatch.setattr(
        app_model, "run_factors", lambda *a, **kw: seen.update(kw) or {"stats": [], "check": None}
    )
    assert main([*_main_args(tmp_path, "factors"), "--B-factors", "7", "--seed", "9"]) == 0
    assert seen["stats"] == COUNT_STATS
    assert seen["B"] == 7
    assert seen["seed"] == 9
    assert seen["phase3_models_dir"] == tmp_path / "p3m"


def test_main_does_not_hide_an_error_from_the_factor_part(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing_factors(*args: object, **kwargs: Any) -> dict[str, Any]:
        raise ValueError("factor beta differs from saved model: max abs diff 1e-02")

    _stub_main_inputs(monkeypatch)
    monkeypatch.setattr(app_model, "run_factors", failing_factors)
    with pytest.raises(ValueError, match="factor beta differs"):
        main(_main_args(tmp_path, "factors"))


def test_main_stops_before_the_factor_part_when_the_ratings_part_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ran: list[str] = []

    def failing_ratings(**kwargs: Any) -> dict[str, Any]:
        raise ValueError("refit differs from saved rapm_pooled")

    _stub_main_inputs(monkeypatch)
    monkeypatch.setattr(app_model, "_saved_lam", lambda path: LAM)
    monkeypatch.setattr(app_model, "run_ratings", failing_ratings)
    monkeypatch.setattr(
        app_model,
        "run_factors",
        lambda *a, **kw: ran.append("factors") or {"stats": [], "check": None},
    )
    with pytest.raises(ValueError, match="rapm_pooled"):
        main(_main_args(tmp_path, "ratings,factors"))
    assert ran == []
