"""Tests for simnba.phase4: pure assembly helpers and an end-to-end run on a tiny synthetic league.

The end-to-end test builds a small DuckDB (only the tables the parts query), stint parquet files,
Phase 2/3 artifacts and gate outputs in tmp_path, shrinks the season ranges by monkeypatching
the module constants (so the run needs 3 training seasons, not 17), and calls ``main`` with every
path given explicitly.
"""

import argparse
import json
import math
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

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


def _val_rows(rows: list[tuple[str, str, str, float, float]]) -> pd.DataFrame:
    """Projection validation rows: (target_season, rating, predictor, mse_diff, se)."""
    return pd.DataFrame(
        [
            {"target_season": t, "rating": r, "predictor": p, "mse_diff": d, "se": se,
             "z": d / se, "rmse": 3.0, "n": 30, "coverage": float("nan")}
            for t, r, p, d, se in rows
        ]
    )  # fmt: skip


def test_projection_losses_are_listed_per_season_and_rating() -> None:
    val = _val_rows(
        [
            ("2024-25", "net", "B1", 5.0, 2.0),  # beats
            ("2025-26", "drtg", "B1", -7.4, 3.4),  # loses, z -2.2
            ("2025-26", "ortg", "B1s", -1.0, 3.0),  # within noise
            ("both", "drtg", "B1", -9.0, 2.0),  # pooled rows are not per-season
        ]
    )
    text = phase4.projection_season_losses(val)
    assert "2025-26" in text and "drtg" in text and "loses to B1" in text
    assert "2024-25" not in text and "ortg" not in text and "both" not in text


def test_projection_losses_say_none_when_there_are_none() -> None:
    val = _val_rows([("2024-25", "net", "B1", 5.0, 2.0), ("2025-26", "net", "B1s", -1.0, 3.0)])
    assert "no per-season losses" in phase4.projection_season_losses(val)


def _both_rows(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """Pooled rows: (rating, predictor, mse_diff, se)."""
    return _val_rows([("both", r, p, d, se) for r, p, d, se in rows])


def test_projection_headline_groups_pooled_ratings_by_verdict_and_lists_losses() -> None:
    pooled = _both_rows(
        [(r, b, 5.0, 2.0) for r in ("net", "ortg_c") for b in ("B1", "B1s")]  # beat
        + [(r, b, 1.0, 3.0) for r in ("drtg_c", "ortg", "drtg") for b in ("B1", "B1s")]  # tie
    )
    seasons = _val_rows(
        [
            ("2025-26", "drtg", "B1", -7.4, 3.4),  # loses z -2.2
            ("2025-26", "drtg_c", "B1", 0.6, 3.0),  # _c ties: a level effect
            ("2025-26", "ortg", "B1s", -8.0, 3.0),  # loses z -2.7
            ("2025-26", "ortg_c", "B1s", -9.0, 3.0),  # _c loses too: not a level effect
            ("2024-25", "net", "B1", -9.0, 3.0),  # net loses, no _c companion
        ]
    )
    text = phase4.projection_headline(pd.concat([pooled, seasons]))
    assert "net and ortg_c beat B1 and B1s" in text
    assert "drtg_c, ortg and drtg tie B1 and B1s" in text
    assert "2025-26 drtg loses to B1 (z -2.2; drtg_c z +0.2, a level effect)" in text
    assert "2025-26 ortg loses to B1s (z -2.7; ortg_c z -3.0, not a level effect)" in text
    assert "2024-25 net loses to B1 (z -3.0)" in text


def test_projection_headline_splits_a_rating_whose_baselines_differ() -> None:
    pooled = _both_rows(
        [("net", "B1", 5.0, 2.0), ("net", "B1s", 1.0, 3.0), ("drtg", "B1", -9.0, 2.0),
         ("drtg", "B1s", -9.0, 2.0)]
    )  # fmt: skip
    text = phase4.projection_headline(pooled)
    assert "net beats B1" in text and "net ties B1s" in text
    assert "drtg loses to B1 and B1s" in text


def test_projection_headline_says_so_when_no_season_loses() -> None:
    pooled = _both_rows([(r, b, 5.0, 2.0) for r in ("net", "drtg") for b in ("B1", "B1s")])
    season = _val_rows([("2025-26", "net", "B1", 1.0, 3.0)])
    text = phase4.projection_headline(pd.concat([pooled, season]))
    assert "net and drtg beat B1 and B1s" in text
    assert "no per-season loss" in text and "loses to" not in text


def test_simulator_information_clause_follows_the_computed_verdicts() -> None:
    both = pd.DataFrame(
        [
            {"predictor": "r1", "brier_diff": 0.02, "se_game": 0.005},
            {"predictor": "r2", "brier_diff": 0.001, "se_game": 0.005},
        ]
    )
    text = phase4.simulator_information_clause(both)
    assert "sees the actual held-out lineups and pace, which R1 does not" in text
    assert "part of its edge over R1 is information" in text
    assert "R2 uses the same information and the simulator ties R2" in text
    both.loc[0, "brier_diff"] = 0.0
    both.loc[1, "brier_diff"] = 0.03
    text = phase4.simulator_information_clause(both)
    assert "part of any edge over R1 is information" in text
    assert "the simulator beats R2" in text


def _score_rows(rows: list[tuple[str, str, float, float]]) -> pd.DataFrame:
    """sim_scores rows: (season, predictor, brier_diff, se_game)."""
    return pd.DataFrame(
        [{"season": s, "predictor": p, "brier_diff": d, "se_game": se} for s, p, d, se in rows]
    )


def test_sim_losses_are_listed_when_a_baseline_beats_the_simulator_in_a_season() -> None:
    scores = _score_rows(
        [
            ("2024-25", "sim", 0.0, float("nan")),
            ("2024-25", "r2", -0.010, 0.003),  # R2 better by 3.3 SE: the simulator loses
            ("2024-25", "r1", 0.008, 0.003),
            ("2025-26", "r2", 0.0004, 0.002),
            ("both", "r2", -0.02, 0.001),
        ]
    )
    text = phase4.sim_season_losses(scores)
    assert "2024-25" in text and "loses to R2" in text
    assert "2025-26" not in text and "both" not in text and "R1" not in text


def test_sim_losses_say_none_when_there_are_none() -> None:
    scores = _score_rows([("2024-25", "r1", 0.008, 0.003), ("2025-26", "r2", -0.001, 0.002)])
    assert "no per-season losses" in phase4.sim_season_losses(scores)


def _cov(rating: str, coverage: float, n: int = 60) -> pd.DataFrame:
    return pd.DataFrame({"rating": [rating], "coverage": [coverage], "n": [n]})


def test_coverage_sentence_flags_intervals_that_are_too_narrow() -> None:
    text = "\n".join(phase4.coverage_lines(_cov("net", 0.60)))
    assert "0.60" in text and "0.95" in text and "Wilson" in text
    assert "too narrow" in text
    assert "year-to-year" in text and "newcomer" in text


def test_coverage_sentence_does_not_flag_consistent_coverage() -> None:
    text = "\n".join(phase4.coverage_lines(_cov("net", 0.95)))
    assert "too narrow" not in text and "consistent with 0.95" in text


def test_unseen_direction_clause_follows_the_sign() -> None:
    neg = phase4.unseen_lines(
        [
            {
                "target_season": "2024-25",
                "n": 30,
                "mean_unseen_share_o": 0.15,
                "corr": -0.2,
                "slope": -7.0,
            }
        ]  # fmt: skip
    )
    pos = phase4.unseen_lines(
        [
            {
                "target_season": "both",
                "n": 60,
                "mean_unseen_share_o": 0.15,
                "corr": 0.2,
                "slope": 7.0,
            }
        ]  # fmt: skip
    )
    assert "negative: teams with more unseen minutes did worse than projected" in neg[0]
    assert "2024-25" in neg[0] and "over-projected" in neg[0]
    assert "positive: teams with more unseen minutes did better than projected" in pos[0]


def test_unseen_wording_is_hedged() -> None:
    neg = phase4.unseen_lines(
        [{"target_season": "2024-25", "n": 30, "mean_unseen_share_o": 0.15,
          "corr": -0.2, "slope": -7.0}]
    )  # fmt: skip
    assert "consistent with newcomers at RAPM 0 being over-projected" in neg[0]
    assert "(newcomers at RAPM 0 are over-projected)" not in neg[0]


def _proj(
    season: str, hat: tuple[float, float], act: tuple[float, float], d_hat: tuple[float, float],
    d_act: tuple[float, float], unseen: tuple[float, float] = (0.1, 0.3),
) -> pd.DataFrame:  # fmt: skip
    """Two teams with 1000 and 3000 possessions; pts_o follows the actual ortg."""
    poss = np.array([1000.0, 3000.0])
    return pd.DataFrame(
        {
            "season": season, "team_id": [1, 2], "poss_o": poss,
            "pts_o": np.array(act) * poss / 100, "ortg_hat": hat, "ortg_actual": act,
            "drtg_hat": d_hat, "drtg_actual": d_act, "unseen_share_o": unseen, "games": 80,
        }
    )  # fmt: skip


def test_raw_level_lines_give_offset_league_level_and_projection_level() -> None:
    proj = pd.concat(
        [
            _proj("2024-25", (108, 116), (110, 120), (97, 108), (100, 110)),
            _proj("2025-26", (112, 112), (111, 111), (110, 110), (108, 108)),
        ]
    )
    text = "\n".join(phase4.raw_level_lines(proj, _val_rows([("2024-25", "net", "B1", 1.0, 1.0)])))
    # 2024-25: ortg offset mean(2, 4) = +3.00, drtg mean(3, 2) = +2.50
    assert "ortg +3.00" in text and "drtg +2.50" in text
    # league actual (1100 + 3600) * 100 / 4000 = 117.50; projection level (108 + 348) / 4 = 114.00
    assert "117.50" in text and "114.00" in text
    # 2025-26: projected above actual, so the offset is negative
    assert "ortg -1.00" in text and "drtg -2.00" in text
    assert "mean unseen offence share 0.200" in text
    assert "`_c`" in text and "season mean" in text
    assert "count as 0" in text and "last training season" in text


def test_raw_level_lines_find_raw_losses_and_coverage_drops_that_the_c_rating_does_not_have() -> (
    None
):
    proj = _proj("2025-26", (112, 112), (115, 115), (110, 110), (110, 110))
    val = _val_rows(
        [
            ("2025-26", "ortg", "B1", -7.4, 3.4),  # raw loss, z -2.18
            ("2025-26", "ortg_c", "B1", 1.0, 3.0),  # _c ties
            ("2025-26", "drtg", "B1", -7.4, 3.4),  # raw loss, but _c also loses
            ("2025-26", "drtg_c", "B1", -9.0, 3.0),
            ("2025-26", "ortg", "B1s", 2.0, 3.0),  # no loss
        ]
    )
    model = pd.DataFrame(
        [
            {"target_season": "2025-26", "rating": r, "predictor": "model", "n": 30,
             "coverage": c, "mse_diff": np.nan, "se": np.nan, "z": np.nan, "rmse": rmse}
            for r, c, rmse in (
                ("ortg", 0.60, 5.0), ("ortg_c", np.nan, 4.0),
                ("drtg", 0.95, 5.0), ("drtg_c", np.nan, 4.0),
            )
        ]
    )  # fmt: skip
    text = "\n".join(phase4.raw_level_lines(proj, pd.concat([val, model])))
    assert "2025-26 ortg vs B1" in text and "_c rating ties or beats" in text
    assert "2025-26 drtg vs B1" not in text  # its _c rating also loses
    # only raw ortg has a Wilson upper end below 0.95 (0.60 on n 30); offset 115 - 112 = +3.00
    # raw MSE = _c MSE + offset^2: 25 = 16 + 9, so the level share is 9 / 25 = 36%
    assert "Raw coverage below nominal, with the share of raw MSE that is level offset" in text
    assert "2025-26 ortg (offset +3.00, RMSE 5.00 raw against 4.00 for _c, level share 36%)" in text
    assert "2025-26 drtg (" not in text and "no saved interval" in text
    assert "mostly not level (level share under half)" in text
    assert "majority" not in text
    assert "too narrow on their own" in text


def test_raw_level_lines_say_when_the_offset_accounts_for_the_majority() -> None:
    proj = _proj("2025-26", (111, 111), (115, 115), (110, 110), (110, 110))  # offset +4.00
    model = pd.DataFrame(
        [
            {"target_season": "2025-26", "rating": r, "predictor": "model", "n": 30,
             "coverage": 0.60, "mse_diff": np.nan, "se": np.nan, "z": np.nan, "rmse": rmse}
            for r, rmse in (("ortg", 5.0), ("ortg_c", 3.0))
        ]
    )  # fmt: skip
    text = "\n".join(phase4.raw_level_lines(proj, model))
    # 25 = 9 + 16: the level share is 16 / 25 = 64%
    assert "level share 64%" in text and "half or more level" in text
    assert "the offset accounts for that share" in text
    assert "mostly not level" not in text


def test_raw_level_lines_say_none_when_no_raw_loss_is_explained() -> None:
    proj = _proj("2025-26", (112, 112), (112, 112), (110, 110), (110, 110))
    text = "\n".join(phase4.raw_level_lines(proj, _val_rows([("2025-26", "ortg", "B1", 1.0, 1.0)])))
    assert "no raw-rating loss" in text
    assert (
        "Raw coverage below nominal, with the share of raw MSE that is level offset: none" in text
    )


def test_sim_level_lines_compare_expected_points_with_actual_and_name_the_cause() -> None:
    proj = _proj("2024-25", (108, 116), (110, 120), (97, 108), (100, 110))
    text = "\n".join(phase4.sim_level_lines(proj, pi_mean=1.05, actual_ppp=1.10))
    assert "114.00" in text and "117.50" in text and "-3.50" in text  # level, actual, gap
    assert "excluding the usage term" in text
    assert "same cause" in text
    assert "1.050" in text and "1.100" in text and "lineup's mu" in text
    assert "only the spread comes from the distribution" not in text


def _games(season: str, margin: list[float], mean: list[float], win: list[int],
           p: list[float]) -> pd.DataFrame:  # fmt: skip
    return pd.DataFrame(
        {
            "season": season, "margin": margin, "margin_mean": mean,
            "margin_lo": np.array(mean) - 5.0, "margin_hi": np.array(mean) + 5.0,
            "home_win": win, "sim": p, "r1": p, "r2": p,
        }
    )  # fmt: skip


def test_margin_lines_attribute_the_mean_margin_to_the_home_term() -> None:
    proj = _proj("2024-25", (108, 116), (110, 120), (97, 108), (100, 110)).assign(
        poss_o=[8000.0, 8000.0], games=80
    )  # n = 100 possessions per team per game
    games = _games("2024-25", [4.0, -2.0, 6.0, 2.0], [2.0, 2.0, 2.0, 2.0], [1, 0, 1, 1],
                   [0.6, 0.6, 0.6, 0.6])  # fmt: skip
    text = "\n".join(
        phase4.margin_lines(games, proj, home=2.0, r2_hca=1.5, r2_train=["2021-22", "2023-24"])
    )
    assert "home term 2.00 per 100" in text and "2.00 expected" in text  # 2.0 * 100 / 100
    assert "mean simulated margin 2.00" in text and "actual 2.50" in text
    assert "predicted home-win share 0.600" in text and "observed 0.750" in text
    # actual mean margin 2.50 exceeds the home term's 2.00, so the simulation is too LOW by 0.50
    assert "is below the held-out home edge" in text and "too low by about 0.50" in text
    assert "the pooled RAPM's 2023-24 home term 2.00" in text
    assert "R1's intercept and R2's hca are fitted on 2021-22 to 2023-24" in text
    assert "R2's hca 1.50" in text and "training-period" not in text
    assert "under-predict home wins" in text  # 0.600 predicted against 0.750 observed


def test_margin_interval_line_reports_wilson_coverage_and_verdict() -> None:
    n = 100
    margin = [0.0] * 60 + [9.0] * 40  # 60 inside the +-5 interval around a mean of 0
    games = _games("2024-25", margin, [0.0] * n, [1] * n, [0.5] * n)
    text = phase4.margin_interval_line(games)
    assert "coverage 0.60" in text and "Wilson 95%" in text and "too narrow" in text
    assert "independent draws" in text and "risk 3" in text
    assert "coverage 0.600 (Wilson 95% [0.502, 0.691]" in text
    wide = _games("2024-25", [0.0] * n, [0.0] * n, [1] * n, [0.5] * n)
    assert "too wide" in phase4.margin_interval_line(wide)
    ok = _games("2024-25", [0.0] * 95 + [9.0] * 5, [0.0] * n, [1] * n, [0.5] * n)
    line = phase4.margin_interval_line(ok)
    assert "too narrow" not in line and "too wide" not in line and "consistent with 0.95" in line
    assert "independent draws" not in line  # the reason is given only when 0.95 is excluded


def test_spiegelhalter_z_matches_a_hand_computation() -> None:
    p = np.array([0.8, 0.6, 0.3, 0.5])
    y = np.array([1.0, 0.0, 0.0, 1.0])
    # numerator -0.12; denominator sqrt(0.0576 + 0.0096 + 0.0336 + 0) = sqrt(0.1008)
    assert phase4.spiegelhalter_z(y, p) == pytest.approx(-0.12 / math.sqrt(0.1008))
    assert math.isnan(phase4.spiegelhalter_z(np.array([1.0, 0.0]), np.array([0.5, 0.5])))


def test_calibration_stat_lines_say_no_evidence_or_miscalibrated() -> None:
    games = _games(
        "2024-25", [0.0] * 6, [0.0] * 6, [1, 0, 0, 1, 1, 0], [0.8, 0.6, 0.3, 0.5, 0.7, 0.4]
    )
    games["r2"] = [0.99, 0.99, 0.99, 0.01, 0.01, 0.99]  # confidently wrong
    text = "\n".join(phase4.calibration_stat_lines(games))
    sim_line = next(x for x in text.split("\n") if x.startswith("sim"))
    r2_line = next(x for x in text.split("\n") if x.startswith("r2"))
    assert "no evidence of miscalibration at n = 6" in sim_line
    assert "miscalibrated" not in sim_line and "(calibrated)" not in sim_line
    assert "miscalibrated" in r2_line and "Spiegelhalter" in text
    flat = _games("2024-25", [0.0] * 2, [0.0] * 2, [1, 0], [0.5, 0.5])
    nan_line = next(x for x in phase4.calibration_stat_lines(flat) if x.startswith("sim"))
    assert "not estimable" in nan_line and "n/a" not in nan_line and "miscalibrated" not in nan_line


def test_training_games_without_stints_counts_from_stint_checks(tmp_path: Path) -> None:
    pd.DataFrame(
        {"season": ["2007-08", "2008-09", "2009-10", "2010-11"],
         "n_log_games": [10, 100, 100, 100], "n_games": [10, 98, 99, 90],
         "n_skipped_games": [0.0, 2.0, 1.0, 9.0], "n_unavailable": [0, 0, 1, 1]}
    ).to_parquet(tmp_path / "stint_checks.parquet")  # fmt: skip
    got = phase4.training_games_without_stints(tmp_path, ["2008-09", "2009-10"])
    # played = log + unavailable = 201; with stints 197; skipped 3; unavailable 1
    assert got == (201, 197, 3, 1)
    assert phase4.training_games_without_stints(tmp_path / "missing", ["2008-09"]) is None


def test_training_sentence_covers_both_branches() -> None:
    seasons = ["2008-09", "2009-10"]
    counted = phase4.train_games_sentence(seasons, (19118, 19067, 49, 2))
    assert "2008-09 to 2009-10" in counted and "2 training seasons" in counted
    assert "19,118 played games" in counted and "19,067 have stints" in counted
    assert "51 do not (49 skipped at build, 2 with no play-by-play)" in counted
    missing = phase4.train_games_sentence(seasons, None)
    assert "not in the saved outputs and is not counted" in missing
    assert "played games" not in missing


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
    assert sim["r1_r2_train_seasons"] == ["2022-23", "2023-24"]
    assert sim["usage_seasons"] == TRAIN
    summary = json.loads((out / "phase4_summary.json").read_text())
    assert summary["parts"]["sim"]["projection_B"] == 5
    assert summary["parts"]["sim"]["projection_seed"] == 42
    for part in ("projection", "sim"):
        assert summary["parts"][part]["setup_seconds"] >= 0
    report = (tmp_path / "report.md").read_text()
    for needle in (
        "Benchmarks", "Team projection", "Possession simulator", "style_excluded",
        "System features are excluded by the gate",
        "conditional", "vs B1s", "R1 (rating-only logistic)", "R2 (normal margin",
        "Per-season losses", "Wilson", "usage rescale acts on",
        "Raw-level offset", "expected points per 100", "Margin interval check",
        "Spiegelhalter", "R1 and R2 are fitted",
        "Raw coverage below nominal, with the share of raw MSE that is level offset",
        "Projection headline (both held-out seasons, pooled)",
        "box possession count (plan M1)", "stint possessions",
        "the pooled RAPM's 2023-24 home term", "are fitted on 2022-23 to 2023-24",
        "no evidence of miscalibration at n =",
        "sees the actual held-out lineups and pace, which R1 does not",
        "R2's hca and sigma are fitted on training games against the same season's ratings",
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


def _perturbed_world(world: dict[str, Path], root: Path) -> dict[str, Path]:
    """Copy of the world whose held-out stints and held-out box rows are all changed."""
    out = dict(world)
    processed = root / "processed"
    shutil.copytree(world["processed"], processed)
    for season in HELD:
        path = processed / "derived" / "stints" / f"season={season}" / "data.parquet"
        frame = pd.read_parquet(path)
        frame["home_pts"] = frame["home_pts"] + 1  # shifts held-out scores, pi rows, noise
        frame["away_pts"] = frame["away_pts"] + (frame["stint"] % 2)
        totals = frame.groupby("game_id")[["home_pts", "away_pts"]].sum()
        tied = totals.index[totals["home_pts"] == totals["away_pts"]]
        last = frame.groupby("game_id")["stint"].transform("max") == frame["stint"]
        frame.loc[last & frame["game_id"].isin(tied), "home_pts"] += 1  # no ties after shifting
        frame.to_parquet(path, index=False)
    db = root / "perturbed.duckdb"
    shutil.copy(world["db"], db)
    con = duckdb.connect(str(db))
    marks = ", ".join(f"'{s}'" for s in HELD)
    con.execute(
        f"UPDATE raw_leaguedashplayerstats__base SET fga = fga + 300 WHERE season IN ({marks})"
    )
    con.execute(
        f"UPDATE raw_leaguedashplayerstats__advanced SET usg_pct = 0.3 WHERE season IN ({marks})"
    )
    con.close()
    out["db"], out["processed"] = db, processed
    return out


def test_nothing_fitted_on_training_data_moves_when_held_out_data_changes(
    world: dict[str, Path], tmp_path: Path, small_ranges: None
) -> None:
    """Leakage pin: noise SD, level, home, pi, R1, R2 and the usage table use training data only."""
    base_out, pert_out = tmp_path / "base", tmp_path / "pert"
    perturbed = _perturbed_world(world, tmp_path / "copy")
    assert phase4.main(_argv(world, base_out, "--parts", "projection,sim")) == 0
    assert phase4.main(_argv(perturbed, pert_out, "--parts", "projection,sim")) == 0
    p0 = json.loads((base_out / "models" / "projection.json").read_text())
    p1 = json.loads((pert_out / "models" / "projection.json").read_text())
    for key in ("noise_sd", "level", "home", "lam"):
        assert p0[key] == p1[key], key
    s0 = json.loads((base_out / "models" / "sim.json").read_text())
    s1 = json.loads((pert_out / "models" / "sim.json").read_text())
    for key in ("pi", "r1", "r2", "level", "home"):
        assert s0[key] == s1[key], key
    # the perturbation did change what it should: held-out outcomes differ
    g0 = pd.read_parquet(base_out / "outputs" / "sim_games.parquet")
    g1 = pd.read_parquet(pert_out / "outputs" / "sim_games.parquet")
    assert not np.array_equal(g0["margin"], g1["margin"])
    curve = UsageCurve.load(world["models3"] / "usage_curve.json")
    tables = []
    for w in (world, perturbed):
        con = duckdb.connect(str(w["db"]), read_only=True)
        tables.append(phase4._usage_table(con, curve))
        con.close()
    pd.testing.assert_frame_equal(tables[0], tables[1])


def test_sim_alone_refuses_a_projection_made_with_another_B(
    world: dict[str, Path], tmp_path: Path, small_ranges: None
) -> None:
    assert phase4.main(_argv(world, tmp_path, "--parts", "projection")) == 0
    args = _argv(world, tmp_path, "--parts", "sim")
    args[args.index("--B") + 1] = "6"
    with pytest.raises(ValueError, match="projection"):
        phase4.main(args)


def _raise(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("part failed")


def _stub_run_parts(monkeypatch: pytest.MonkeyPatch, commit: str) -> None:
    """Replace every heavy step of ``run_parts`` with a stub that returns small counts."""
    gate = {"verdict": "stub"}
    monkeypatch.setattr(phase4, "git_commit", lambda: commit)
    monkeypatch.setattr(phase4, "load_gate", lambda gate_dir: gate)
    monkeypatch.setattr(phase4, "_phase2", lambda phase2_dir: (None, None))
    monkeypatch.setattr(phase4, "_RapmInputs", lambda args: object())
    monkeypatch.setattr(phase4, "run_benchmarks", lambda *a, **k: {"n_rows": 4})
    monkeypatch.setattr(phase4, "run_projection", lambda *a, **k: {"n_rows": 6})
    monkeypatch.setattr(phase4, "run_sim", lambda *a, **k: {"n_rows": 8})


def _run_parts_args(tmp_path: Path, seed: int) -> argparse.Namespace:
    db = tmp_path / "simnba.duckdb"
    duckdb.connect(str(db)).close()
    return argparse.Namespace(
        gate_dir=tmp_path / "gate",
        outputs_dir=tmp_path / "outputs",
        seed=seed,
        phase2_dir=tmp_path / "phase2",
        db=db,
    )


def test_run_parts_saves_part_one_before_part_two_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_run_parts(monkeypatch, commit="new-commit")
    monkeypatch.setattr(phase4, "run_projection", _raise)
    args = _run_parts_args(tmp_path, seed=7)
    summary_path = args.outputs_dir / phase4.SUMMARY_FILE
    summary_path.parent.mkdir(parents=True)
    old = {"parts": {"sim": {"seed": 42, "git_commit": "old-commit"}}, "gate": {"verdict": "old"}}
    summary_path.write_text(json.dumps(old))

    with pytest.raises(RuntimeError, match="part failed"):
        phase4.run_parts(args, ["benchmarks", "projection"])

    saved = json.loads(summary_path.read_text())
    assert saved["parts"]["benchmarks"]["seed"] == 7
    assert saved["parts"]["benchmarks"]["git_commit"] == "new-commit"
    assert saved["parts"]["benchmarks"]["n_rows"] == 4
    assert saved["gate"] == {"verdict": "stub"}
    assert "projection" not in saved["parts"]


def test_run_parts_keeps_the_old_summary_byte_identical_when_part_one_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_run_parts(monkeypatch, commit="new-commit")
    monkeypatch.setattr(phase4, "run_benchmarks", _raise)
    args = _run_parts_args(tmp_path, seed=7)
    summary_path = args.outputs_dir / phase4.SUMMARY_FILE
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text(json.dumps({"parts": {"sim": {"git_commit": "old-commit"}}}))
    before = summary_path.read_bytes()

    with pytest.raises(RuntimeError, match="part failed"):
        phase4.run_parts(args, ["benchmarks", "projection"])

    assert summary_path.read_bytes() == before


def test_run_parts_full_run_records_every_part_with_its_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_run_parts(monkeypatch, commit="new-commit")
    args = _run_parts_args(tmp_path, seed=7)

    phase4.run_parts(args, ["benchmarks", "projection", "sim"])

    saved = json.loads((args.outputs_dir / phase4.SUMMARY_FILE).read_text())
    assert saved["heldout_seasons"] == list(phase4.TARGETS)
    assert saved["gate"] == {"verdict": "stub"}
    assert set(saved["parts"]) == {"benchmarks", "projection", "sim"}
    for part in saved["parts"].values():
        assert part["seed"] == 7
        assert part["git_commit"] == "new-commit"


def test_phase2_rejects_nan_possession_coef(tmp_path: Path) -> None:
    (tmp_path / "systems_summary.json").write_text('{"possession_coef": NaN}')
    with pytest.raises(ValueError, match="possession_coef"):
        phase4._phase2(tmp_path)


def test_phase2_missing_summary_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run Phase 2 first"):
        phase4._phase2(tmp_path)


def test_cli_bad_parts_error_names_the_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        phase4.main(["--parts", "projection,nonsense"])
    assert "--parts must be a non-empty subset" in capsys.readouterr().err


def test_stint_start_is_the_pbp_backfill_start() -> None:
    assert phase4.STINT_FIRST == "1996-97"
