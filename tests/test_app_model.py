"""Tests for simnba.app_model: app ratings (M1), factor draws (M6) and the runner's outputs."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from test_rapm import HIGH, HOME, PLAYER0, make_stints, make_truth

from simnba.app_model import (
    check_factor_betas,
    check_factor_intervals,
    check_ratings_against_saved,
    fit_app_rapm,
    read_stints,
    run_ratings,
)
from simnba.rapm import bootstrap_rapm_draws, fit_rapm

LAM = 1e3


def _write_stints(processed: Path, season: str, stints: pd.DataFrame) -> None:
    path = processed / "derived" / "stints" / f"season={season}" / "data.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    stints.drop(columns=["season"]).to_parquet(path, index=False)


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


def test_factor_betas_check_reports_and_raises() -> None:
    point = {(0, 1): 0.25, (1, 1): -0.5}
    saved = [{"r": 0, "j": 1, "beta": 0.25}, {"r": 1, "j": 1, "beta": -0.5}]
    assert check_factor_betas(point, saved) == 0.0
    saved[1]["beta"] = -0.5 + 1e-5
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
    truth = make_truth()
    processed = tmp_path / "processed"
    seasons = ["2022-23", "2023-24", "2024-25", "2025-26"]
    for k, season in enumerate(seasons):
        _write_stints(
            processed,
            season,
            make_stints(truth, seed=k, n_games=150, season=season, game_prefix=season),
        )
    saved = tmp_path / "rapm_pooled.parquet"
    fit_app_rapm(
        pd.concat([read_stints(processed, s) for s in ("2022-23", "2023-24")], ignore_index=True),
        LAM,
        B=0,
    ).table.to_parquet(saved, index=False)
    outputs, models = tmp_path / "outputs", tmp_path / "models"
    meta = run_ratings(
        processed_dir=processed,
        first="2022-23",
        train_last=train_last,
        lam=LAM,
        B=5,
        seed=42,
        saved_pooled=saved,
        outputs_dir=outputs,
        models_dir=models,
        check=True,
        commit="testcommit",
    )
    written = json.loads((models / "ratings.json").read_text())
    for key in (
        "lam", "seed", "B", "train_seasons", "level", "home", "tiers", "git_commit",
        "n_games", "n_players", "heldout_included", "check",
    ):  # fmt: skip
        assert key in written
    assert written == meta
    assert written["seed"] == 42 and written["B"] == 5 and written["lam"] == LAM
    assert written["git_commit"] == "testcommit"
    assert written["tiers"] == ["pbp", "rotation"]
    assert written["heldout_included"] is (train_last == "2025-26")
    assert written["check"]["worst_abs_diff"] <= 1e-8
    assert pd.read_parquet(outputs / "ratings.parquet").shape[0] == written["n_players"]
    npz = np.load(outputs / "draws.npz")
    assert set(npz.files) == {"players", "draws_o", "draws_d"}
    assert npz["draws_o"].shape == (5, written["n_players"])
