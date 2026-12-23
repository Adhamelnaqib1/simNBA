"""Tests for the team, rating, league, simulator and test-statement exporter (contract v2).

Every test builds small tables by hand, so each expected value can be worked out on paper. The
real-data checks skip unless SIMNBA_MAIN and SIMNBA_APP name the input folders; they read the
source files directly rather than through the exporter's own helpers.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simnba import app_export as ex
from simnba.app_export_eras import dumps, require_input
from simnba.app_model import AppRatings

REAL_MAIN = os.environ.get("SIMNBA_MAIN")
REAL_APP = os.environ.get("SIMNBA_APP")
real = pytest.mark.skipif(
    REAL_MAIN is None or REAL_APP is None, reason="SIMNBA_MAIN/SIMNBA_APP not set"
)


def _ratings(o: list[float], d: list[float], level: float = 100.0) -> AppRatings:
    """Two-team-season fixture: one season, players 1..n, draws with no NaN."""
    n = len(o)
    table = pd.DataFrame(
        {
            "player_id": list(range(1, n + 1)),
            "o_rapm": o,
            "d_rapm": d,
            "net_rapm": [a + b for a, b in zip(o, d, strict=True)],
            "poss_o": [100.0] * n,
            "poss_d": [100.0] * n,
            "low_info": [False] * n,
        }
    )
    draws = np.tile(np.array(o, dtype="float64"), (3, 1))
    return AppRatings(
        table=table,
        level={"2025-26": level},
        home={"2025-26": 2.0},
        draws_o=draws,
        draws_d=np.tile(np.array(d, dtype="float64"), (3, 1)),
        seasons=("2025-26",),
        lam=1.0,
        seed=42,
        n_games=10,
    )


def _shares(rows: list[tuple[int, float, float]]) -> pd.DataFrame:
    """One season of shares for one team: (player_id, share_o, share_d); shares sum to 5."""
    return pd.DataFrame(
        {
            "season": "2025-26",
            "team_id": 1,
            "player_id": [r[0] for r in rows],
            "share_o": [r[1] for r in rows],
            "share_d": [r[2] for r in rows],
            "team_poss_o": 100.0,
            "team_poss_d": 100.0,
        }
    )


# ---------------------------------------------------------------- shrink applied once


def test_shrink_factor_is_read_and_checked() -> None:
    doc = {"shrink": {"factor": 0.72, "lo": 0.65, "hi": 0.80}}
    assert ex.shrink_factor(doc) == pytest.approx(0.72)


def test_shrink_factor_outside_its_interval_is_refused() -> None:
    with pytest.raises(ValueError, match="between lo and hi"):
        ex.shrink_factor({"shrink": {"factor": 0.9, "lo": 0.65, "hi": 0.80}})


def test_exported_rating_is_factor_times_rating_once() -> None:
    # Planted factor 0.5: team 1 has both players at +2 offence, team average is 0. The scaled
    # offence of each player must be 0.5 * 2 = 1.0, once, and the scaled league net stays 0.
    ratings = _ratings(o=[2.0, 2.0, -2.0, -2.0], d=[0.0, 0.0, 0.0, 0.0])
    shares = _shares([(1, 1.25, 1.25), (2, 1.25, 1.25), (3, 1.25, 1.25), (4, 1.25, 1.25)])
    scaled = ex.scale_team_ratings(ratings, shares, 0.5)
    assert scaled.table["o_rapm"].tolist() == pytest.approx([1.0, 1.0, -1.0, -1.0])
    assert scaled.draws_o[0].tolist() == pytest.approx([1.0, 1.0, -1.0, -1.0])


def test_league_average_team_nets_zero_before_and_after_shrink() -> None:
    # Two identical teams are each other's league average: their own offence and defence sums
    # equal the league means, so the projected net is exactly 0 with and without the shrink.
    ratings = _ratings(o=[1.0, -1.0, 0.5, -0.5], d=[0.2, -0.2, 0.1, -0.1], level=100.0)
    rows = [(1, 1.25, 1.25), (2, 1.25, 1.25), (3, 1.25, 1.25), (4, 1.25, 1.25)]
    shares = pd.concat([_shares(rows), _shares(rows).assign(team_id=2)], ignore_index=True)
    for factor in (1.0, 0.5):
        s = ex.scale_team_ratings(ratings, shares, factor)
        o_team = float((s.table["o_rapm"] * 1.25).sum())
        d_team = float((s.table["d_rapm"] * 1.25).sum())
        ortg = s.level + s.home / 2.0 + o_team - s.dbar
        drtg = s.level + s.home / 2.0 + s.obar - d_team
        assert ortg - drtg == pytest.approx(0.0, abs=1e-9)


# ---------------------------------------------------------------- draws


def test_nan_draw_is_filled_with_the_scaled_point() -> None:
    draws = np.array([[np.nan, 2.0], [1.0, np.nan]])
    point = np.array([0.4, -0.6])
    filled = ex.fill_draws(draws, point)
    assert filled.tolist() == [[0.4, 2.0], [1.0, -0.6]]


def test_draws_encode_offence_then_defence_little_endian_int16() -> None:
    offence = np.array([[0.5, -0.5]])  # one player, two draws
    defence = np.array([[1.0, 2.0]])
    data = ex.encode_draws(offence, defence, scale=0.5)
    values = np.frombuffer(data, dtype="<i2").tolist()
    assert values == [1, -1, 2, 4]


def test_draw_value_that_does_not_fit_int16_is_refused() -> None:
    with pytest.raises(ValueError, match="does not fit"):
        ex.encode_draws(np.array([[1000.0]]), np.array([[0.0]]), scale=0.01)


def test_draw_rounding_error_is_below_tolerance() -> None:
    values = np.array([[0.0123456, -3.3333]])
    decoded = (
        np.frombuffer(ex.encode_draws(values, values, scale=ex.DRAW_SCALE), dtype="<i2").astype(
            float
        )
        * ex.DRAW_SCALE
    )
    assert np.abs(decoded[:2] - values[0]).max() < 0.005


# ---------------------------------------------------------------- minutes


def test_team_minutes_add_to_240_exactly() -> None:
    # Shares of one team: each side's shares sum to 5 players on court, each share is at most 1.
    share_o = np.array([1.0, 1.0, 1.0, 0.9, 0.5, 0.3, 0.3])
    share_d = np.array([1.0, 0.95, 1.0, 0.85, 0.6, 0.3, 0.3])
    minutes = ex.team_minutes(share_o, share_d)
    assert np.round(minutes * 10).sum() == 2400
    assert np.allclose(minutes * 10, np.round(minutes * 10))


def test_players_rounding_to_zero_minutes_are_left_out() -> None:
    share = np.array([1.0, 1.0, 1.0, 1.0, 0.5, 0.4995, 0.0005])  # the last player plays 0.024 min
    minutes = ex.team_minutes(share, share)
    assert minutes[6] == 0.0
    assert ex.keep_played(minutes).tolist() == [True, True, True, True, True, True, False]


# ---------------------------------------------------------------- verdicts and statements


def test_verdict_follows_z_with_the_tie_band() -> None:
    assert ex.verdict_for(2.5) == "beats"
    assert ex.verdict_for(-2.5) == "loses"
    assert ex.verdict_for(1.5) == "ties"


def test_statement_whose_verdict_disagrees_with_its_scores_is_an_error() -> None:
    # Model rmse 2.0 against baseline 3.0 is better (lower is better), so z must be positive.
    # A negative z with the word "beats" is a contradiction and must not be exported.
    with pytest.raises(ValueError, match="disagree"):
        ex.checked_statement(
            model=2.0, baseline=3.0, z=-2.5, verdict="beats", lower_is_better=True, label="x"
        )


def test_statement_flips_a_brier_sign_only_when_scores_agree() -> None:
    # Saved z is model minus baseline (negative = better). The contract wants positive = better.
    stmt = ex.checked_statement(
        model=0.2264,
        baseline=0.2334,
        z=-2.0,
        verdict="beats",
        lower_is_better=True,
        label="x",
        z_sign=-1.0,
    )
    assert stmt["z"] == pytest.approx(2.0)
    assert stmt["verdict"] == "beats"


def test_missing_source_file_is_an_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="missing input file"):
        require_input(tmp_path / "absent.json")


def test_same_inputs_give_the_same_bytes() -> None:
    payload = {"b": [1, 2.5], "a": "x"}
    assert dumps(payload) == dumps(payload)
    assert b" " not in dumps({"a": 1})
