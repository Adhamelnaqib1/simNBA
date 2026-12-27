"""Tests for the team, rating, league, simulator and test-statement exporter (contract v3).

Every test builds small tables by hand, so each expected value can be worked out on paper. The
real-data checks skip unless SIMNBA_MAIN and SIMNBA_APP name the input folders; they read the
source files directly rather than through the exporter's own helpers.
"""

from __future__ import annotations

import inspect
import json
import math
import os
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba import app_export as ex
from simnba.app_export_eras import dumps, require_input
from simnba.app_model import AppRatings, read_stints
from simnba.app_seasons import (
    OLD_CONFERENCE_SEASONS,
    check_conference_pattern,
    check_past_conference_pattern,
    last_played_date,
    season_conference_map,
    season_pairs,
)
from simnba.config import PBP_BACKFILL_FIRST_SEASON
from simnba.era_data import load_possession_coef
from simnba.exposure import team_game_poss
from simnba.projection import oncourt_shares, project_teams, team_ratings
from simnba.stats_util import clustered_se

LATEST = "2025-26"
# players.json rounds its numbers to PLAYER_DECIMALS: each is within half a step of its value.
ROUNDING_HALF_STEP = 0.5 * 10.0**-ex.PLAYER_DECIMALS
HELD_SEASONS = ["2024-25", "2025-26"]
HELD = "Test seasons 2024-25 and 2025-26"

REAL_MAIN = os.environ.get("SIMNBA_MAIN")
REAL_APP = os.environ.get("SIMNBA_APP")
REAL_CURRENT_DB = os.environ.get("SIMNBA_CURRENT_DB")
REAL_SEASON_MODEL = os.environ.get("SIMNBA_SEASON_MODEL")
real = pytest.mark.skipif(
    REAL_MAIN is None or REAL_APP is None or REAL_CURRENT_DB is None or REAL_SEASON_MODEL is None,
    reason="SIMNBA_MAIN, SIMNBA_APP, SIMNBA_CURRENT_DB and SIMNBA_SEASON_MODEL not set",
)


def _as_of() -> str:
    """The last played 2026-27 game in the database under test. run() refuses an --as-of before it,
    and a refreshed database moves it, so the date is read here rather than fixed."""
    assert REAL_CURRENT_DB is not None
    con = duckdb.connect(REAL_CURRENT_DB, read_only=True)
    try:
        return last_played_date(con).isoformat()
    finally:
        con.close()


def _current_flags() -> list[str]:
    """The version 4 options of a real run: the 2026-27 database, its season model and the date."""
    assert REAL_CURRENT_DB is not None and REAL_SEASON_MODEL is not None
    return [
        "--current-db",
        REAL_CURRENT_DB,
        "--season-model",
        REAL_SEASON_MODEL,
        "--as-of",
        _as_of(),
    ]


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


def test_draw_scale_is_the_coarsest_power_of_two_whose_rounding_error_is_below_the_limit() -> None:
    # Rounding to a step of s is off by at most s / 2. The scale must keep that below the limit,
    # and the next coarser step (2 * DRAW_SCALE, error DRAW_SCALE) must not, or the file is
    # needlessly larger than it has to be.
    assert ex.DRAW_SCALE / 2 < ex.ROUNDING_LIMIT
    assert ex.DRAW_SCALE >= ex.ROUNDING_LIMIT
    assert ex.DRAW_SCALE == 2.0**-7


# ---------------------------------------------------------------- minutes


def test_team_minutes_add_to_240_exactly() -> None:
    # Shares of one team: each side sums to 5 players on court. 48 x 0.99 = 47.52 and 48 x 0.21 =
    # 10.08 minutes leave fractional tenths, so the largest-remainder step must decide the last one.
    share = np.array([1.0, 1.0, 1.0, 0.99, 0.5, 0.3, 0.21])
    minutes = ex.team_minutes(share, share)
    assert np.round(minutes * 10).sum() == 2400
    assert minutes[6] == 10.1  # the largest remainder (0.8 of a tenth) takes the extra tenth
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


def test_statement_whose_verdict_word_is_wrong_for_its_z_is_an_error() -> None:
    # The scores and the sign agree (model better, z positive) but z = 1.0 is a tie, not a win.
    with pytest.raises(ValueError, match="verdict beats disagrees"):
        ex.checked_statement(
            model=2.0, baseline=3.0, z=1.0, verdict="beats", lower_is_better=True, label="x"
        )


def test_statement_whose_z_sign_contradicts_its_scores_is_an_error() -> None:
    # The verdict matches the z (loses), but the scores say the model is better: the sign is wrong.
    with pytest.raises(ValueError, match="sign disagrees"):
        ex.checked_statement(
            model=2.0, baseline=3.0, z=-2.5, verdict="loses", lower_is_better=True, label="x"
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


# ---------------------------------------------------------------- roster and team rules


def test_unknown_or_blank_position_is_null() -> None:
    assert ex.position_code("G-F") == "G-F"
    assert ex.position_code("X") is None
    assert ex.position_code("") is None
    assert ex.position_code(None) is None


def test_roster_player_without_rating_is_listed_unrated_and_rated_player_takes_log_name() -> None:
    rated = pd.DataFrame(
        {"player_id": [1], "o": [0.5], "d": [-0.25], "poss": [900.0], "drawn": [True]}
    )
    roster = pd.DataFrame(
        {
            "player_id": [1, 2],
            "name": ["Roster Name", "Unrated Player"],
            "pos": ["G", "F"],
            "season": ["2024-25", LATEST],
        }
    )
    names = {1: "Log Name One", 3: "Log Name Three"}
    last = {1: "2025-26", 2: "2025-26"}
    usage = pd.DataFrame({"player_id": [1], "usg": [0.2], "shot": [float("nan")]})
    players = ex.player_records(rated, roster, names, last, usage, {1: [20, 10]})
    assert [p["id"] for p in players] == [1, 2]
    # latest last, in the order given; a player with no game in the season has an empty list
    assert [p["teams"] for p in players] == [[20, 10], []]
    assert players[0]["draw"] == 0 and players[0]["o"] == 0.5 and players[0]["poss"] == 900.0
    assert players[0]["usg"] == 0.2 and players[0]["shot"] is None  # missing stays null
    assert players[1]["draw"] is None and players[1]["o"] is None and players[1]["poss"] is None
    assert players[1]["name"] == "Unrated Player"
    assert [p["pos"] for p in players] == ["G", "F"]


def test_player_numbers_in_players_json_are_rounded_to_four_decimals() -> None:
    rated = pd.DataFrame(
        {
            "player_id": [1],
            "o": [0.123456],
            "d": [-0.2500449],
            "poss": [900.123456],
            "drawn": [True],
        }
    )
    roster = pd.DataFrame(
        {"player_id": [1], "name": ["Roster Name"], "pos": ["G"], "season": [LATEST]}
    )
    usage = pd.DataFrame({"player_id": [1], "usg": [0.2041237], "shot": [0.4449999]})
    players = ex.player_records(rated, roster, {}, {1: LATEST}, usage, {1: [10]})
    assert players[0]["o"] == pytest.approx(0.1235, abs=1e-12)
    assert players[0]["d"] == pytest.approx(-0.25, abs=1e-12)
    assert players[0]["poss"] == pytest.approx(900.1235, abs=1e-12)
    assert players[0]["usg"] == pytest.approx(0.2041, abs=1e-12)
    assert players[0]["shot"] == pytest.approx(0.445, abs=1e-12)


def test_tiny_negative_player_number_is_written_as_zero_not_minus_zero() -> None:
    # Player 203126 has a number a hair below zero; round() keeps the sign, and JSON writes "-0.0".
    value = ex.player_number(-0.00001)
    assert value == 0.0
    assert math.copysign(1.0, value) == 1.0


def test_traded_player_is_on_each_team_with_that_teams_minutes() -> None:
    # Player 5 is on team 1 for a full share and on team 2 for half a share. Each team's
    # shares sum to 5, so each team's minutes sum to 240 and player 5 carries his own minutes.
    team_a = [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0), (5, 1.0)]
    team_b = [(5, 0.5), (6, 1.0), (7, 1.0), (8, 1.0), (9, 1.0), (10, 0.5)]

    def frame(team_id: int, rows: list[tuple[int, float]]) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "season": LATEST,
                "team_id": team_id,
                "player_id": [r[0] for r in rows],
                "share_o": [r[1] for r in rows],
                "share_d": [r[1] for r in rows],
                "team_poss_o": 100.0,
                "team_poss_d": 100.0,
            }
        )

    shares = pd.concat([frame(1, team_a), frame(2, team_b)], ignore_index=True)
    info = pd.DataFrame(
        {
            "team_id": [1, 2],
            "abbr": ["AAA", "BBB"],
            "name": ["Team Alpha", "Team Beta"],
        }
    )
    teams = ex.team_records(info, shares, {1: 100.0, 2: 100.0}, set(range(1, 11)))
    by_abbr = {t["abbr"]: t for t in teams}
    minutes_a = {s["playerId"]: s["minutes"] for s in by_abbr["AAA"]["roster"]}
    minutes_b = {s["playerId"]: s["minutes"] for s in by_abbr["BBB"]["roster"]}
    assert minutes_a[5] == 48.0
    assert minutes_b[5] == 24.0
    assert sum(minutes_a.values()) == 240.0 and sum(minutes_b.values()) == 240.0


def test_missing_saved_json_names_the_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="range.json"):
        ex.load_json(tmp_path / "models" / "app" / "range.json")


@real
def test_real_export_applies_the_shrink_once_and_keeps_its_statements(tmp_path: Path) -> None:
    assert REAL_MAIN is not None and REAL_APP is not None
    app = Path(REAL_APP)
    rc = ex.main(
        [
            "--db",
            f"{REAL_MAIN}/data/simnba.duckdb",
            "--main",
            REAL_MAIN,
            "--app",
            REAL_APP,
            *_current_flags(),
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0
    meta = json.loads((tmp_path / "meta.json").read_text())
    players = json.loads((tmp_path / "players.json").read_text())["players"]
    teams = json.loads((tmp_path / "teams.json").read_text())["teams"]
    factor = ex.shrink_factor(json.loads((app / "models/app/range.json").read_text()))
    ratings = pd.read_parquet(app / "outputs/app/ratings.parquet")
    first = players[0]
    raw = float(ratings.loc[ratings["player_id"] == first["id"], "o_rapm"].iloc[0])
    assert first["o"] == pytest.approx(factor * raw, rel=0, abs=ROUNDING_HALF_STEP)
    for team in teams:
        assert sum(round(s["minutes"] * 10) for s in team["roster"]) == 2400
    for test in meta["tests"]:
        assert test["verdict"] == ex.verdict_for(test["z"]), test["key"]


def test_simulator_z_is_positive_only_when_the_model_is_better() -> None:
    # Saved z is scaled minus reference, so +0.56 says the scaled model is worse (higher Brier).
    # The exported statement must carry the contract sign: negative, because the model loses.
    summary = {
        "baselines": {
            "r1": {"both": _sim_row(scaled=0.2264, ref=0.2334, z=-1.46, verdict="tie")},
            "r2": {"both": _sim_row(scaled=0.2264, ref=0.2247, z=0.56, verdict="tie")},
        }
    }
    by_key = {s["key"]: s for s in ex.simulator_statements(summary, HELD)}
    assert by_key["simulator-normal"]["z"] == pytest.approx(-0.56)
    assert by_key["simulator-rating-only"]["z"] == pytest.approx(1.46)


def _sim_row(scaled: float, ref: float, z: float, verdict: str) -> dict[str, object]:
    return {
        "scaled_brier": scaled,
        "reference_brier": ref,
        "z_two_team": z,
        "verdict_two_team": verdict,
        "n": 2454,
    }


def test_every_metric_states_its_direction_and_matches_the_scores() -> None:
    # The contract has no direction field, so each metric text carries it in words. The text must
    # agree with the scores: for "lower is better", a positive z means the model's score is lower.
    stmt = ex.statement(
        key="direction-check",
        pages=["team"],
        stat=None,
        model="m",
        target="t",
        baseline="b",
        metric="Typical miss in points per 100 possessions (RMSE), lower is better",
        model_score=1.0,
        baseline_score=2.0,
        z=3.0,
        verdict="beats",
        n=10,
        heldout=HELD,
    )
    assert "lower is better" in stmt["metric"]
    with pytest.raises(ValueError, match="direction"):
        ex.statement(
            key="direction-mismatch",
            pages=["team"],
            stat=None,
            model="m",
            target="t",
            baseline="b",
            metric="Typical miss (RMSE), higher is better",
            model_score=1.0,
            baseline_score=2.0,
            z=3.0,
            verdict="beats",
            n=10,
            heldout=HELD,
        )


@real
def test_real_export_metric_texts_state_direction_and_agree_with_scores(tmp_path: Path) -> None:
    assert REAL_MAIN is not None and REAL_APP is not None
    rc = ex.main(
        [
            "--db",
            f"{REAL_MAIN}/data/simnba.duckdb",
            "--main",
            REAL_MAIN,
            "--app",
            REAL_APP,
            *_current_flags(),
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0
    tests = json.loads((tmp_path / "meta.json").read_text())["tests"]
    assert tests
    for test in tests:
        metric = test["metric"]
        assert ("lower is better" in metric) != ("higher is better" in metric), test["key"]
        assert "lower is better" in metric, test["key"]  # every current measure is an error
        lower = test["modelScore"] < test["baselineScore"]
        if test["verdict"] == "beats":
            assert lower and test["z"] > 0, test["key"]
        if test["verdict"] == "loses":
            assert not lower and test["z"] < 0, test["key"]
        assert isinstance(test["heldout"], str) and test["heldout"], test["key"]


def test_latest_usage_reads_through_the_latest_season_and_names_its_season(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Usage is recorded fact read up to the latest season (not fitted on), so the frame is asked
    # for seasons through 2025-26, and each player's usage comes from his latest season.
    captured: list[list[str]] = []

    def fake_frame(con: object, seasons: list[str], k: float) -> pd.DataFrame:
        captured.append(list(seasons))
        return pd.DataFrame(
            {
                "season": ["2023-24", "2025-26", "2024-25"],
                "player_id": [1, 1, 2],
                "usg": [0.15, 0.25, 0.20],
                "fga": [400.0, 500.0, 300.0],
                "fta": [100.0, 120.0, 90.0],
            }
        )

    monkeypatch.setattr(ex, "usage_frame", fake_frame)
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_leaguedashplayerstats__base "
        "(season VARCHAR, player_id BIGINT, tov DOUBLE)"
    )
    con.execute(
        "INSERT INTO raw_leaguedashplayerstats__base VALUES "
        "('2023-24', 1, 40), ('2025-26', 1, 50), ('2024-25', 2, 30)"
    )
    use = ex.latest_usage(con, 0.44)
    assert captured[0][-1] == LATEST
    by = use.set_index("player_id")
    assert by.loc[1, "season"] == "2025-26"
    assert by.loc[1, "usg"] == pytest.approx(0.25)
    assert by.loc[2, "season"] == "2024-25"
    assert list(use.columns) == ["player_id", "season", "usg", "shot"]


# The thirteen back-test origins of range.json (2010-11 to 2022-23), as the export reads them.
BACKTEST_ORIGINS = [f"{y}-{str(y + 1)[-2:]}" for y in range(2010, 2023)]


def test_shrink_count_is_distinct_training_team_seasons_not_backtest_rows() -> None:
    # The shrink is learned from 25 origin-target pairs of 30 teams (750 rows), but those rows are
    # 13 distinct target seasons of 30 teams: 390 team-seasons, which is what the site reports.
    range_doc = {
        "origins": BACKTEST_ORIGINS,
        "seasons": {"learning": ["2007-08", "2023-24"]},
        "shrink": {"factor": 0.72, "lo": 0.65, "hi": 0.80, "n": 750, "teams": 30},
        "heldout_validation": {
            "before": [_net_row("model", 4.42, 60)],
            "after": [_net_row("model", 4.51, 60)],
        },
    }
    assert ex.shrink_block(range_doc)["n"] == 390
    assert ex.shrink_team_seasons(range_doc) == 390


def test_shrink_count_follows_the_origins_range_json_saves() -> None:
    """Three origins with the last learning season 2013-14 predict three distinct seasons, so
    the count is 3 teams-worth of seasons times the teams: the origins come from the file."""
    range_doc = {
        "origins": ["2010-11", "2011-12", "2012-13"],
        "seasons": {"learning": ["2009-10", "2013-14"]},
        "shrink": {"teams": 30},
    }
    assert ex.shrink_team_seasons(range_doc) == 90


def _net_row(predictor: str, rmse: float, n: int) -> dict[str, object]:
    return {"predictor": predictor, "rating": "net", "target_season": "both", "rmse": rmse, "n": n}


def test_era_training_seasons_start_where_the_environment_is_complete() -> None:
    # 1979-80 has no league pace, so the regression never used it: the provenance starts 1980-81.
    full = {"pace": 100.0, "ortg": 105.0, "fg3_pct": 0.25, "fg3a_share": 0.02}
    empty = {"pace": None, "ortg": None, "fg3_pct": 0.28, "fg3a_share": 0.03}
    doc = {
        "train_seasons": ["1979-80", "1980-81", "1981-82"],
        "league_env": {"1979-80": empty, "1980-81": full, "1981-82": full},
        "tiers": ["box"],
        "seed": 42,
        "git_commit": "abc",
    }
    assert ex.fitted_seasons(doc) == ["1980-81", "1981-82"]
    assert ex.provenance_entry({**doc, "train_seasons": ex.fitted_seasons(doc)})[
        "trainSeasons"
    ] == ["1980-81", "1981-82"]


def test_system_fit_tiers_name_the_full_role_model_the_players_use() -> None:
    # The saved fit names its role model "phase2_roles"; the players' roles come from the full
    # model (box, shot zones, tracking, play types) and the style axes from box alone.
    assert ex.fit_tiers(["box", "phase2_roles", "box_style_axes"]) == [
        "box",
        "shot zones",
        "tracking",
        "play types",
    ]


def test_system_fit_tiers_refuse_a_saved_tier_the_export_does_not_know() -> None:
    with pytest.raises(ValueError, match="unknown saved fit tier 'phase2_rolez'"):
        ex.fit_tiers(["box", "phase2_rolez"])


def test_system_fit_tiers_list_each_tier_once_in_saved_order() -> None:
    assert ex.fit_tiers(["box_style_axes", "phase2_roles", "box"]) == [
        "box",
        "shot zones",
        "tracking",
        "play types",
    ]


@pytest.mark.parametrize(
    "jargon",
    [
        "Ortg of a team",
        "ortg_c, centred",
        "drtg_c",
        "R1 (rating-only logistic)",
        "R2 (normal margin)",
        "Last season's B1 carried over",
        "B1s",
        "the no-FT ablation (b = 0)",
        "Logistic win chance",
        "3-point skill, beta-binomial with the FT% prior",
        "Phase 5 held-out pairs",
        "Test seasons, held-out",
        "Scaled ratings with the learned miss",
        "Phase 4 as published",
        "RMSE",
        "Brier",
    ],
)
def test_visitor_text_refuses_jargon(jargon: str) -> None:
    with pytest.raises(ValueError, match="plain words"):
        ex.check_plain(jargon, "probe")


@pytest.mark.parametrize(
    "plain",
    [
        "Offence of a team, compared with the season's average",
        "Win chance from the two ratings alone",
        "Points spread from the ratings with ordinary game luck",
        "Same model without free throws",
        "Typical miss in points per 100 possessions (RMSE), lower is better",
        "Win chance error (Brier score), lower is better",
        "Test seasons 2024-25 and 2025-26",
        "Rank matching",
        "Pace adjustment",
        "No change",
    ],
)
def test_plain_visitor_text_is_accepted(plain: str) -> None:
    assert ex.check_plain(plain, "probe") == plain


def test_statement_refuses_jargon_in_any_visitor_field() -> None:
    base = {
        "key": "k",
        "pages": ["team"],
        "stat": None,
        "model": "Plain model",
        "target": "Plain target",
        "baseline": "Plain baseline",
        "metric": "Typical miss (RMSE), lower is better",
        "model_score": 1.0,
        "baseline_score": 2.0,
        "z": 3.0,
        "verdict": "beats",
        "n": 10,
        "heldout": "Test seasons 2024-25 and 2025-26",
    }
    assert ex.statement(**base)["heldout"] == "Test seasons 2024-25 and 2025-26"
    for field in ("model", "target", "baseline", "metric", "heldout"):
        with pytest.raises(ValueError, match="plain words"):
            ex.statement(**{**base, field: "held-out seasons, RMSE, lower is better"})


def _fit_frame() -> pd.DataFrame:
    """Pooled rows as in phase3 factor_validation: the ablation has the lower deviation here."""
    rows = [
        ("model", 7.538492, 0.0, float("nan"), 1000),
        ("B1", 8.426990, 0.888497, 0.408341, 1000),
        ("B2", 8.484138, 0.945646, 0.396762, 1000),
        ("ablation", 7.431887, -0.106605, 0.039303, 1000),
    ]
    return pd.DataFrame(
        [
            {
                "stat": "pooled",
                "target_season": "both",
                "predictor": p,
                "mean_dev": m,
                "dev_diff_vs_model": d,
                "se_dev_diff": se,
                "n": n,
                "n_players": 123,
            }
            for p, m, d, se, n in rows
        ]
    )


def test_fit_rows_put_the_loss_of_team_style_first_with_its_saved_scores() -> None:
    fit = ex.fit_statements(_fit_frame(), HELD_SEASONS, "2023-24")
    first = fit[0]
    assert first["key"] == "system-fit-style"
    assert first["pages"] == ["fit"]
    assert first["model"] == "With team style"
    assert first["baseline"] == "The same model without team style"
    assert first["modelScore"] == pytest.approx(7.538492)
    assert first["baselineScore"] == pytest.approx(7.431887)
    assert first["z"] == pytest.approx(-0.106605 / 0.039303, abs=1e-9)
    assert first["verdict"] == "loses"
    assert [s["key"] for s in fit] == [
        "system-fit-style",
        "system-fit-last-season",
        "system-fit-pace",
    ]


def test_shrink_statements_show_no_page_and_keep_the_sign_of_the_saved_scores() -> None:
    range_doc = {
        "criterion": {
            "net_rmse_scaled": 3.2564,
            "net_rmse_unscaled": 3.5047,
            "z": 3.5794,
            "n": 570,
            "met": True,
        },
        "forward_origins": ["2013-14", "2014-15"],
        "shrink": {"teams": 2},
        "seasons": {"heldout": ["2024-25", "2025-26"]},
    }
    summary = {
        "baselines": {
            "unscaled": {
                "both": {
                    "scaled_brier": 0.22644,
                    "reference_brier": 0.22394,
                    "z_two_team": 1.7039,
                    "verdict_two_team": "tie",
                    "n": 2454,
                }
            }
        }
    }
    by_key = {s["key"]: s for s in ex.shrink_statements(range_doc, summary)}
    train = by_key["shrink-train"]
    assert train["pages"] == []
    assert train["z"] == pytest.approx(3.5794)
    assert train["verdict"] == "beats"
    sim = by_key["simulator-shrink"]
    assert sim["pages"] == []
    assert sim["baseline"] == "The same model without the pull toward the average"
    assert sim["z"] == pytest.approx(-1.7039)  # the scaled model has the higher Brier score
    assert sim["verdict"] == "ties"


def _real_meta(tmp_path: Path) -> dict[str, Any]:
    assert REAL_MAIN is not None and REAL_APP is not None
    rc = ex.main(
        [
            "--db",
            f"{REAL_MAIN}/data/simnba.duckdb",
            "--main",
            REAL_MAIN,
            "--app",
            REAL_APP,
            *_current_flags(),
            "--out",
            str(tmp_path),
        ]
    )
    assert rc == 0
    return cast(dict[str, Any], json.loads((tmp_path / "meta.json").read_text()))


@real
def test_every_sign_agrees_with_its_scores_in_the_real_export(tmp_path: Path) -> None:
    # Positive z (and a positive difference) always means the model with the extra part is better.
    meta = _real_meta(tmp_path)
    for test in meta["tests"]:
        if test["z"] > 0:
            assert test["modelScore"] < test["baselineScore"], test["key"]
        elif test["z"] < 0:
            assert test["modelScore"] > test["baselineScore"], test["key"]
    style = meta["styleTest"]
    by = {t["key"]: t for t in meta["tests"]}
    style_row = by["system-fit-style"]
    assert (style["difference"] > 0) == (style_row["baselineScore"] > style_row["modelScore"])
    assert (style["z"] > 0) == (style["difference"] > 0)


@real
def test_shrink_team_seasons_match_the_team_seasons_in_the_database() -> None:
    # The count is computed from the schedule; the database must hold exactly that many distinct
    # team-seasons for the shrink's target seasons, 2011-12 to 2023-24.
    assert REAL_MAIN is not None
    con = duckdb.connect(f"{REAL_MAIN}/data/simnba.duckdb", read_only=True)
    (count,) = con.execute(
        "SELECT COUNT(*) FROM (SELECT DISTINCT season, team_id FROM "
        "raw_leaguedashteamstats__base WHERE season BETWEEN '2011-12' AND '2023-24')"
    ).fetchone()
    range_doc = ex.load_json(Path(REAL_APP) / ex.RANGE_FILE)
    assert ex.shrink_team_seasons(range_doc) == count == 390


def _team_range_doc() -> dict[str, Any]:
    """A range document whose ortg and ortg_c (and drtg, drtg_c) rows carry different numbers."""
    values = {
        ("model", "net"): 4.5,
        ("B1", "net"): 5.5,
        ("B1s", "net"): 6.3,
        ("model", "ortg"): 3.3,
        ("B1", "ortg"): 3.8,
        ("model", "ortg_c"): 2.6,
        ("B1", "ortg_c"): 3.7,
        ("model", "drtg"): 3.4,
        ("B1", "drtg"): 3.2,
        ("model", "drtg_c"): 2.7,
        ("B1", "drtg_c"): 3.0,
    }
    # A saved z is positive when the model's miss is smaller; the fixture follows its own scores.
    after = [
        {
            "predictor": pred,
            "rating": rating,
            "target_season": "both",
            "rmse": rmse,
            "n": 60,
            "z": 1.0 if values[("model", rating)] < rmse else -1.0,
        }
        for (pred, rating), rmse in values.items()
    ]
    return {
        "heldout_validation": {"after": after, "before": []},
        "seasons": {"heldout": HELD_SEASONS, "learning": ["2021-22", "2022-23"]},
    }


def test_base_season_baseline_names_the_last_learning_season_of_range_json() -> None:
    by_key = {s["key"]: s for s in ex.team_statements(_team_range_doc())}
    assert by_key["team-net-base-season"]["baseline"] == "The 2022-23 rating carried over"


def test_centred_team_rows_use_their_own_centred_numbers() -> None:
    by_key = {s["key"]: s for s in ex.team_statements(_team_range_doc())}
    centred = by_key["team-ortg-last-season-centred"]
    plain = by_key["team-ortg-last-season"]
    assert centred["modelScore"] == pytest.approx(2.6)
    assert centred["baselineScore"] == pytest.approx(3.7)
    assert plain["modelScore"] == pytest.approx(3.3)
    assert plain["baselineScore"] == pytest.approx(3.8)
    drtg_c = by_key["team-drtg-last-season-centred"]
    assert drtg_c["modelScore"] == pytest.approx(2.7)
    assert drtg_c["baselineScore"] == pytest.approx(3.0)


@real
def test_six_team_rows_match_their_own_rating_in_range_json(tmp_path: Path) -> None:
    assert REAL_APP is not None
    meta = _real_meta(tmp_path)
    range_doc = json.loads((Path(REAL_APP) / "models/app/range.json").read_text())
    rows = range_doc["heldout_validation"]["after"]
    expect = {
        "team-net-last-season": ("model", "net", "B1", "net"),
        "team-net-base-season": ("model", "net", "B1s", "net"),
        "team-ortg-last-season": ("model", "ortg", "B1", "ortg"),
        "team-drtg-last-season": ("model", "drtg", "B1", "drtg"),
        "team-ortg-last-season-centred": ("model", "ortg_c", "B1", "ortg_c"),
        "team-drtg-last-season-centred": ("model", "drtg_c", "B1", "drtg_c"),
    }
    by = {t["key"]: t for t in meta["tests"]}
    for key, (mp, mr, bp, br) in expect.items():
        model = ex._range_row(rows, mp, mr)
        base = ex._range_row(rows, bp, br)
        assert by[key]["modelScore"] == pytest.approx(model["rmse"], abs=1e-12), key
        assert by[key]["baselineScore"] == pytest.approx(base["rmse"], abs=1e-12), key
        assert by[key]["z"] == pytest.approx(base["z"], abs=1e-12), key


def test_shrink_heldout_is_a_paired_team_clustered_comparison_with_no_page() -> None:
    teams = [1, 2, 3, 4]
    seasons = ["2024-25", "2025-26"]
    scaled_err = [1.0, -1.0, 2.0, -2.0, 1.0, -1.0, 2.0, -2.0]  # actual minus projected, scaled
    unscaled_err = [0.5, -0.5, 1.0, -1.0, 0.5, -0.5, 1.0, -1.0]  # the same, unscaled
    rows = pd.DataFrame(
        {
            "season": [s for s in seasons for _ in teams],
            "team_id": teams * 2,
            "proj_net": [0.0] * 8,
            "actual_net": scaled_err,
        }
    )
    proj = pd.DataFrame(
        {
            "season": [s for s in seasons for _ in teams],
            "team_id": teams * 2,
            "net_hat": [0.0] * 8,
            "net_actual": unscaled_err,
        }
    )
    range_doc = {
        "seasons": {"heldout": HELD_SEASONS},
        "heldout_validation": {
            "before": [_net_row("model", float(np.sqrt(np.mean(np.square(unscaled_err)))), 8)],
            "after": [_net_row("model", float(np.sqrt(np.mean(np.square(scaled_err)))), 8)],
        },
    }
    stmt = ex.shrink_heldout_statement(rows, proj, range_doc)
    assert stmt["key"] == "shrink-heldout"
    assert stmt["pages"] == []
    assert stmt["target"] == "Net rating of teams, both test seasons, given who really played"
    assert stmt["modelScore"] == pytest.approx(np.sqrt(np.mean(np.square(scaled_err))))
    assert stmt["baselineScore"] == pytest.approx(np.sqrt(np.mean(np.square(unscaled_err))))
    assert stmt["z"] < 0  # the scaled ratings have the larger error here
    assert stmt["n"] == 8


def test_shrink_heldout_refuses_rows_that_do_not_pair() -> None:
    rows = pd.DataFrame(
        {"season": ["2024-25"], "team_id": [1], "proj_net": [0.0], "actual_net": [1.0]}
    )
    proj = pd.DataFrame(
        {"season": ["2025-26"], "team_id": [1], "net_hat": [0.0], "net_actual": [1.0]}
    )
    with pytest.raises(ValueError, match="do not pair"):
        ex.shrink_heldout_statement(rows, proj, {"heldout_validation": {"before": [], "after": []}})


def test_style_used_is_the_saved_gate_value_not_a_typed_constant() -> None:
    factors = _fit_frame()
    assert ex.style_test(factors, {"style_used": True})["used"] is True
    assert ex.style_test(factors, {"style_used": False})["used"] is False
    with pytest.raises(ValueError, match="style_used"):
        ex.style_test(factors, {"style_used": "yes"})


@real
def test_real_style_used_matches_the_saved_phase4_gate(tmp_path: Path) -> None:
    assert REAL_MAIN is not None
    saved = json.loads((Path(REAL_MAIN) / ex.PHASE4_SUMMARY).read_text())["gate"]["style_used"]
    meta = _real_meta(tmp_path)
    assert meta["styleTest"]["used"] is saved


def test_usage_statement_says_what_the_baseline_predicts() -> None:
    """The carry-over baseline predicts last season's efficiency, so the text must say so."""
    usage = pd.DataFrame(
        [
            {"model": "usage_curve", "rmse": 0.020, "se": 0.0, "n": 100},
            {"model": "carry_over", "rmse": 0.030, "se": 0.0, "n": 100},
            {"model": "difference", "rmse": 0.010, "se": 0.005, "n": 100},
        ]
    )
    row = ex.usage_statement(usage, ["2023-24", "2024-25"])
    assert row["baseline"] == "Last season's efficiency carried over"
    assert row["target"] == (
        "Shooting efficiency of players in the test season, given how much of the ball they "
        "really used"
    )


def test_three_carry_over_names_the_players_own_earlier_era_percentage() -> None:
    three = pd.Series(
        {
            "mse_model": 0.010,
            "mse_b1": 0.012,
            "z_b1": 1.5,
            "mse_ablation": 0.011,
            "z_ablation": 0.5,
            "n_pairs": 261,
            "n_players": 240,
        }
    )
    rows = {r["key"]: r for r in ex.three_statements(three)}
    assert rows["three-carry-over"]["baseline"] == (
        "The player's own percentage from an earlier era, unchanged (league percentage when "
        "there were no attempts)"
    )


def test_system_fit_metric_is_the_poisson_deviance_not_a_squared_deviation() -> None:
    fit = ex.fit_statements(_fit_frame(), HELD_SEASONS, "2023-24")
    for row in fit:
        assert row["metric"] == "Average miss score for counts (Poisson deviance), lower is better"


def test_system_fit_target_names_who_was_tested_and_counts_the_saved_players() -> None:
    """The target names the tested players and their count is the saved n_players (123 here,
    not the real 347), so the text cannot drift from the data."""
    fit = ex.fit_statements(_fit_frame(), HELD_SEASONS, "2023-24")
    for row in fit:
        assert row["target"] == (
            "Per-possession stats of players who changed team or head coach since 2023-24: player, "
            "team and stat rates of 123 players"
        )


def _era_frame(n_players: int) -> pd.DataFrame:
    """One era row shaped as outputs/era_regression/summary.parquet, where the model beats all."""
    row: dict[str, object] = {
        "stat": "fga",
        "n": 6444,
        "n_players": n_players,
        "rmse_regression": 2.0,
        "rmse_rank": 3.0,
        "rmse_pace": 2.5,
        "rmse_raw": 3.5,
    }
    for tag in ("rank", "pace", "raw"):
        row[f"z_{tag}"] = 2.5
        row[f"verdict_{tag}"] = "beats"
    return pd.DataFrame([row])


def test_era_target_says_later_era_and_counts_the_saved_test_players() -> None:
    rows = ex.era_statements(_era_frame(123))
    assert rows[0]["target"] == (
        "Field-goal attempts per 36 minutes in a later era; pairs of seasons of 123 test players"
    )


def test_three_target_says_later_era_and_counts_the_saved_test_players() -> None:
    three = pd.Series(
        {
            "mse_model": 0.002,
            "mse_b1": 0.010,
            "z_b1": 6.2,
            "mse_ablation": 0.0027,
            "z_ablation": 0.8,
            "n_pairs": 5781,
            "n_players": 240,
        }
    )
    for row in ex.three_statements(three):
        assert row["target"] == (
            "3-point percentage of players in a later era; pairs of seasons of 240 test players"
        )


def test_team_and_simulator_targets_say_the_test_season_used_the_real_minutes_and_lineups() -> None:
    """The team projection was given who really played in the test season and the simulator the
    real lineups and pace, so every row scored on them says so in its target. The rating-only
    baseline is a different comparison and keeps its own text."""
    for row in ex.team_statements(_team_range_doc()):
        assert row["target"].endswith(", given who really played"), row["key"]
    summary = {
        "baselines": {
            key: {
                "both": {
                    "scaled_brier": 0.2,
                    "reference_brier": 0.21,
                    "z_two_team": -1.0,
                    "verdict_two_team": "ties",
                    "n": 1000,
                }
            }
            for key in ("r1", "r2")
        }
    }
    sims = {r["key"]: r for r in ex.simulator_statements(summary, HELD)}
    for row in sims.values():
        assert row["target"] == "Home win chance, test games, given the real lineups and pace"
    assert sims["simulator-rating-only"]["baseline"] == (
        "Win chance from both teams' net ratings of the season before"
    )
    assert sims["simulator-normal"]["baseline"] == (
        "Points spread from the ratings before the pull, with ordinary game luck"
    )


def test_rating_only_simulator_baseline_names_the_season_before_net_ratings() -> None:
    """phase4 prev_net_diff compares the two teams' net ratings of the season before, so the
    baseline text must say that and not 'the two ratings alone'."""
    summary = {
        "baselines": {
            "r1": {
                "both": {
                    "scaled_brier": 0.20,
                    "reference_brier": 0.22,
                    "z_two_team": -2.5,
                    "verdict_two_team": "beats",
                    "n": 1000,
                }
            },
            "r2": {
                "both": {
                    "scaled_brier": 0.20,
                    "reference_brier": 0.21,
                    "z_two_team": -1.0,
                    "verdict_two_team": "ties",
                    "n": 1000,
                }
            },
        }
    }
    rows = {r["key"]: r for r in ex.simulator_statements(summary, HELD)}
    assert rows["simulator-rating-only"]["baseline"] == (
        "Win chance from both teams' net ratings of the season before"
    )


def test_team_rows_do_not_claim_the_error_allowance_changes_the_miss() -> None:
    """The fitted error allowance widens the range; it does not change the miss the rows score."""
    rows = ex.team_statements(_team_range_doc())
    assert len(rows) == 6
    for row in rows:
        assert "error allowance" not in row["model"]


def _cell(hits: int, n: int) -> dict[str, float]:
    """A saved coverage cell whose rate is its hits over n."""
    return {"hits": hits, "n": n, "rate": hits / n}


def _coverage_range_doc() -> dict[str, Any]:
    """The coverage part of range.json with every level and change cell present."""
    after = {"by_season": {"both": _cell(55, 60)}}
    level = {
        "after": after,
        "before_no_miss": {"by_season": {"both": _cell(40, 60)}},
        "before_phase4_as_published": {"by_season": {"both": _cell(37, 60)}},
    }
    change = {"after_slope": _cell(50, 60), "after_intercept": _cell(52, 60)}
    return {
        "levels": {"net": level, "ortg": level, "drtg": level},
        "changes": {"net": change},
    }


def test_netbefore_says_it_has_no_allowance_and_no_pull() -> None:
    summary = {"coverage": {"scaled_actual": {"both": _cell(19, 20)}}}
    block = ex.coverage_block({"coverage": _coverage_range_doc()}, summary)
    assert block["netBefore"]["what"] == (
        "Team net rating without the error allowance and without the pull toward the average, "
        "given who really played"
    )
    assert block["netBefore"]["held"] == 37


def test_every_coverage_text_says_what_the_test_was_given() -> None:
    """Both held-out projections behind a level or a change use the season's own on-court shares
    (app_range.fit_origin). The margin comes from the real five-man units and pace (app_lineups
    "scaled_actual" and phase4.pace_map). Each text says so, in the words of the test rows."""
    summary = {"coverage": {"scaled_actual": {"both": _cell(19, 20)}}}
    block = ex.coverage_block({"coverage": _coverage_range_doc()}, summary)
    endings = {key: cell["what"].rsplit(", ", 1)[1] for key, cell in block.items()}
    assert endings.pop("margin") == "given the real lineups and pace"
    assert set(endings) == {"net", "ortg", "drtg", "netBefore", "change", "changeWithSeason"}
    assert set(endings.values()) == {"given who really played"}


def test_sign_is_checked_for_every_nonzero_z_even_inside_the_tie_band() -> None:
    """A small z inside the tie band still has a sign, and it must agree with the two scores."""
    with pytest.raises(ValueError, match="z sign disagrees"):
        ex.checked_statement(
            model=0.30,
            baseline=0.20,
            z=0.5,
            verdict="ties",
            lower_is_better=True,
            label="tie-band-sign",
        )


def test_export_imports_only_public_names_from_simnba() -> None:
    """A private name (leading underscore) belongs to its module; the export takes public names."""
    import ast

    tree = ast.parse(Path(ex.__file__).read_text(encoding="utf-8"))
    private = [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("simnba")
        for alias in node.names
        if alias.name.startswith("_")
    ]
    assert private == []


def test_team_names_come_back_in_team_id_order_whatever_the_insert_order() -> None:
    """DISTINCT has no order of its own; the export writes these rows, so they must be sorted."""
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE raw_leaguegamelog__t "
        "(season VARCHAR, team_id BIGINT, team_abbreviation VARCHAR, team_name VARCHAR)"
    )
    teams = [
        (30, "CHA", "Charlotte Hornets"),
        (20, "ATL", "Atlanta Hawks"),
        (10, "BOS", "Boston Celtics"),
    ]
    for team_id, abbr, name in teams:
        for _ in range(2):  # duplicate game-log rows per team, as the real tier has
            con.execute(
                "INSERT INTO raw_leaguegamelog__t VALUES (?, ?, ?, ?)",
                [LATEST, team_id, abbr, name],
            )
    names = ex.team_names(con, LATEST)
    assert names["team_id"].tolist() == [10, 20, 30]
    con.close()


def test_forward_shrink_target_counts_projections_and_team_seasons_from_the_saved_origins() -> None:
    """570 is the saved count of forward projections; the team seasons come from the forward
    origins' target seasons (2014-15 to 2016-17 here) times the teams in range.json."""
    range_doc = {
        "criterion": {
            "net_rmse_scaled": 3.2564,
            "net_rmse_unscaled": 3.5047,
            "z": 3.5794,
            "n": 570,
            "met": True,
        },
        "forward_origins": ["2013-14", "2014-15"],
        "shrink": {"teams": 2},
        "seasons": {"heldout": ["2024-25", "2025-26"]},
    }
    summary = {
        "baselines": {
            "unscaled": {
                "both": {
                    "scaled_brier": 0.2,
                    "reference_brier": 0.2,
                    "z_two_team": 0.0,
                    "verdict_two_team": "ties",
                    "n": 10,
                }
            }
        }
    }
    train = {s["key"]: s for s in ex.shrink_statements(range_doc, summary)}["shrink-train"]
    assert train["target"] == (
        "Net rating of teams, earlier seasons 2014-15 to 2016-17: 570 forward projections of "
        "6 team seasons, given who really played"
    )
    sim_shrink = {s["key"]: s for s in ex.shrink_statements(range_doc, summary)}["simulator-shrink"]
    assert sim_shrink["target"] == "Home win chance, test games, given the real lineups and pace"
    assert train["heldout"] == "Earlier seasons, forward tests 2014-15 to 2016-17"


def test_held_out_text_is_read_from_the_saved_seasons_not_typed() -> None:
    doc = _team_range_doc()
    doc["seasons"] = {"heldout": ["2030-31", "2031-32"], "learning": ["2029-30"]}
    rows = ex.team_statements(doc)
    assert {r["heldout"] for r in rows} == {"Test seasons 2030-31 and 2031-32"}


def test_fit_held_out_text_comes_from_the_seasons_given() -> None:
    rows = ex.fit_statements(_fit_frame(), ["2030-31", "2031-32"], "2029-30")
    assert {r["heldout"] for r in rows} == {"Test seasons 2030-31 and 2031-32"}


def test_system_fit_baselines_name_the_train_season_they_were_saved_with() -> None:
    """The baseline rates are the last training season's (factor_validation prev_y), so the
    season in the text is the one the caller passes in, never a constant."""
    rows = {s["key"]: s for s in ex.fit_statements(_fit_frame(), HELD_SEASONS, "2019-20")}
    assert rows["system-fit-last-season"]["baseline"] == "The 2019-20 rates carried over"
    assert rows["system-fit-pace"]["baseline"] == "The 2019-20 rates with a pace adjustment"
    for key in ("system-fit-style", "system-fit-last-season", "system-fit-pace"):
        assert "since 2019-20:" in rows[key]["target"]


def test_usage_test_season_and_comparison_come_from_the_saved_pair() -> None:
    usage = pd.DataFrame(
        [
            {"model": "usage_curve", "rmse": 0.020, "se": 0.0, "n": 100},
            {"model": "carry_over", "rmse": 0.030, "se": 0.0, "n": 100},
            {"model": "difference", "rmse": 0.010, "se": 0.005, "n": 100},
        ]
    )
    row = ex.usage_statement(usage, ["2022-23", "2023-24"])
    assert row["heldout"] == "Test season 2023-24, compared with 2022-23"


def test_coverage_entry_whose_hits_do_not_match_its_rate_is_refused() -> None:
    with pytest.raises(ValueError, match="does not give rate"):
        ex.coverage_entry("Team net rating, both test seasons", {"hits": 55, "n": 60, "rate": 0.5})


def test_coverage_entry_with_no_games_is_refused() -> None:
    with pytest.raises(ValueError, match="does not give rate"):
        ex.coverage_entry("Team net rating, both test seasons", {"hits": 0, "n": 0, "rate": 0.0})


def test_player_with_no_offensive_possessions_is_listed_unrated_and_not_drawn() -> None:
    """JamesOn Curry (201191) has 0 offensive and 1 defensive possession in the saved ratings. A
    player with no possessions on one side has no rating: o, d and draw are null, his possessions
    stay as recorded, and the drawn players keep their draw columns in order."""
    rated = pd.DataFrame(
        {
            "player_id": [1, 2, 3],
            "o": [0.5, 0.0, 0.2],
            "d": [0.1, 0.05, 0.3],
            "poss": [100.0, 1.0, 50.0],
            "drawn": [True, False, True],
        }
    )
    roster = pd.DataFrame({"player_id": [], "name": [], "pos": [], "season": []})
    usage = pd.DataFrame({"player_id": [], "usg": [], "shot": []})
    names = {1: "A One", 2: "B Two", 3: "C Three"}
    last = {1: LATEST, 2: LATEST, 3: LATEST}
    rows = {r["id"]: r for r in ex.player_records(rated, roster, names, last, usage, {})}
    assert rows[2]["draw"] is None
    assert rows[2]["o"] is None and rows[2]["d"] is None
    assert rows[2]["poss"] == pytest.approx(1.0)
    assert [rows[1]["draw"], rows[3]["draw"]] == [0, 1]


def _scaled_for_draws(
    o: list[float], d: list[float], draws_o: np.ndarray, draws_d: np.ndarray
) -> ex.ScaledRatings:
    """A ScaledRatings with every field present; only the table and draws matter to draws_bytes."""
    return ex.ScaledRatings(
        factor=0.5,
        table=pd.DataFrame({"o_rapm": o, "d_rapm": d}),
        level=100.0,
        home=2.0,
        draws_o=draws_o,
        draws_d=draws_d,
        obar=0.0,
        dbar=0.0,
        draws_obar=np.zeros(draws_o.shape[0]),
        draws_dbar=np.zeros(draws_o.shape[0]),
    )


def test_draws_skip_unrated_players_and_keep_the_others_in_order() -> None:
    scaled = _scaled_for_draws(
        o=[0.5, 0.0, 0.2],
        d=[0.1, 0.05, 0.3],
        draws_o=np.full((4, 3), 0.5),
        draws_d=np.full((4, 3), 0.1),
    )
    drawn = np.array([True, False, True])
    data, error = ex.draws_bytes(scaled, drawn)
    # two drawn players, 4 offence and 4 defence draws each, Int16 (2 bytes) per value
    assert len(data) == 2 * 8 * 2
    assert error < ex.ROUNDING_LIMIT
    decoded = np.frombuffer(data, dtype="<i2").reshape(2, 8)
    # every draw is the saved value in its own column: offence 0.5 then defence 0.1, for both
    # drawn players, and the unrated middle player has no column at all
    offence = [round(0.5 / ex.DRAW_SCALE)] * 4
    defence = [round(0.1 / ex.DRAW_SCALE)] * 4
    assert decoded[0].tolist() == offence + defence
    assert decoded[1].tolist() == offence + defence


def test_roster_player_with_no_minutes_is_left_out_and_named_in_the_summary(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Thomas Sorber (1642850) has no minutes in any season, so he is left out, and the run says
    who was left out by name and id."""
    rated = pd.DataFrame(
        {"player_id": [1], "o": [0.5], "d": [-0.25], "poss": [900.0], "drawn": [True]}
    )
    roster = pd.DataFrame(
        {
            "player_id": [1, 1642850],
            "name": ["Played Player", "Thomas Sorber"],
            "pos": ["G", "F"],
            "season": ["2024-25", LATEST],
        }
    )
    usage = pd.DataFrame({"player_id": [], "usg": [], "shot": []})
    players = ex.player_records(rated, roster, {1: "Played Player"}, {1: LATEST}, usage, {})
    assert [p["id"] for p in players] == [1]
    assert "Thomas Sorber (1642850)" in capsys.readouterr().out


# ---------------------------------------------------------------- the teams of a traded player


def _log_db(rows: list[tuple[int, int, str, str]]) -> duckdb.DuckDBPyConnection:
    """An in-memory player game log: player_id, team_id, game_date, season."""
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_leaguegamelog__p "
        "(player_id BIGINT, team_id BIGINT, game_date VARCHAR, season VARCHAR)"
    )
    con.executemany("INSERT INTO raw_leaguegamelog__p VALUES (?, ?, ?, ?)", rows)
    return con


def test_latest_teams_are_ordered_by_the_last_game_for_each_latest_last() -> None:
    con = _log_db(
        [
            (7, 10, "2025-10-22", LATEST),
            (7, 30, "2025-12-01", LATEST),
            (7, 20, "2026-01-15", LATEST),
            (7, 10, "2026-02-01", LATEST),  # back at his first team: its last game is the latest
            (8, 30, "2026-04-01", LATEST),
            (8, 20, "2025-04-01", "2024-25"),  # another season does not count
            (9, 20, "2025-04-01", "2024-25"),  # no game in the latest season: absent
        ]
    )
    try:
        assert ex.latest_teams(con, LATEST) == {7: [30, 20, 10], 8: [30]}
    finally:
        con.close()


def test_two_teams_with_the_same_last_game_date_are_refused() -> None:
    """The order would be a guess, and the pages take the last entry as the player's team."""
    con = _log_db([(7, 10, "2026-01-15", LATEST), (7, 20, "2026-01-15", LATEST)])
    try:
        with pytest.raises(ValueError, match="player 7 .*2026-01-15"):
            ex.latest_teams(con, LATEST)
    finally:
        con.close()


def test_a_player_in_the_game_log_but_not_in_players_json_is_refused() -> None:
    rated = pd.DataFrame(
        {"player_id": [1], "o": [0.5], "d": [-0.25], "poss": [900.0], "drawn": [True]}
    )
    roster = pd.DataFrame({"player_id": [], "name": [], "pos": [], "season": []})
    usage = pd.DataFrame({"player_id": [], "usg": [], "shot": []})
    with pytest.raises(ValueError, match="99"):
        ex.player_records(
            rated, roster, {1: "A One"}, {1: LATEST}, usage, {}, season_players={1: [10], 99: [10]}
        )


def _team_check(
    played: dict[int, list[int]], slots: dict[int, list[int]], shares: list[tuple[int, int]]
) -> None:
    """check_player_teams on small data: teams by player, players by team, (team, player) shares."""
    ex.check_player_teams(
        [{"id": pid, "teams": teams} for pid, teams in played.items()],
        [
            {"id": tid, "roster": [{"playerId": pid, "minutes": 1.0} for pid in pids]}
            for tid, pids in slots.items()
        ],
        pd.DataFrame(shares, columns=["team_id", "player_id"]),
    )


def test_player_teams_that_agree_with_the_rosters_pass() -> None:
    # Player 1 is on both rosters. Player 2 played for team 20 too, but his minutes there
    # round to 0.0, so he has a share and no slot. Player 3 did not play.
    _team_check(
        {1: [10, 20], 2: [20, 10], 3: []},
        {10: [1, 2], 20: [1]},
        [(10, 1), (20, 1), (10, 2), (20, 2)],
    )


@pytest.mark.parametrize(
    ("played", "slots", "message"),
    [
        ({1: [10, 99]}, {10: [1]}, "player 1 .*team 99.*not in teams.json"),
        ({1: [10]}, {10: [1], 20: [1]}, "team 20 .*player 1"),
        ({1: [10, 20]}, {10: [1], 20: []}, "player 1 .*team 20.*no share"),
        ({1: [10, 10]}, {10: [1]}, "player 1 .*twice"),
    ],
)
def test_player_teams_that_disagree_with_the_rosters_are_refused(
    played: dict[int, list[int]], slots: dict[int, list[int]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _team_check(played, slots, [(10, 1)])


@real
def test_real_player_teams_are_the_2026_27_roster_team_and_match_the_slots(
    real_export: Path,
) -> None:
    """Contract version 4: a player's teams are his team on the 2026-27 roster, read here from the
    current database directly. A roster player with no minutes has his team and no slot."""
    assert REAL_CURRENT_DB is not None
    players = {p["id"]: p for p in _json(real_export / "players.json")["players"]}
    teams = {t["id"]: t for t in _json(real_export / "teams.json")["teams"]}
    con = duckdb.connect(REAL_CURRENT_DB, read_only=True)
    try:
        roster = con.execute(
            "SELECT player_id, team_id FROM raw_commonteamroster__commonteamroster "
            "WHERE season = '2026-27'"
        ).fetchall()
        minutes = dict(
            con.execute(
                'SELECT player_id, SUM("min") FROM raw_leaguegamelog__p '
                "WHERE season = '2026-27' AND \"min\" > 0 GROUP BY player_id"
            ).fetchall()
        )
    finally:
        con.close()
    rostered = {int(p): int(t) for p, t in roster}
    for pid, player in players.items():
        expected = [rostered[pid]] if pid in rostered else []
        assert player["teams"] == expected, player["name"]
    slots = {(s["playerId"], tid) for tid, t in teams.items() for s in t["roster"]}
    listed = {(pid, tid) for pid, p in players.items() for tid in p["teams"]}
    assert {tid for _, tid in listed} == set(teams)
    assert slots <= listed
    # Listed with no slot: no minutes, or a share that rounds to 0.0 a game (below a tenth).
    team_total: dict[int, float] = {}
    for pid, tid in rostered.items():
        team_total[tid] = team_total.get(tid, 0.0) + float(minutes.get(pid, 0.0))
    no_slot = {pid for pid, _ in listed - slots}
    for pid in no_slot:
        share = float(minutes.get(pid, 0.0)) / team_total[rostered[pid]]
        assert 240.0 * share < 0.1, players[pid]["name"]
    zero = {pid for pid in rostered if pid in players and minutes.get(pid, 0.0) == 0.0}
    assert zero <= no_slot


# A past season's roster must match its game log: the players of that team who played it, and
# nobody else. The check is on the log, so a traded player kept on one team only is caught.
PAST_SLOT_MIN_SHARE = 0.05  # a share that rounds to 0.0 a game at one decimal


def _past_roster_problems(
    rosters: Mapping[str, Mapping[int, set[int]]],
    minutes: Mapping[tuple[str, int, int], float],
    excused: AbstractSet[tuple[str, int, int]] = frozenset(),
) -> list[str]:
    """Every way a past season's rosters disagree with its game log (empty when they agree).

    ``rosters`` is season -> team -> slotted player ids; ``minutes`` is (season, team, player) ->
    minutes in the game log, above 0. A player's share of a game is 240 times his minutes over his
    team's total in that season.
    """
    totals: dict[tuple[str, int], float] = {}
    for (season, team, _), mins in minutes.items():
        totals[(season, team)] = totals.get((season, team), 0.0) + mins
    problems: list[str] = []
    for (season, team, player), mins in sorted(minutes.items()):
        slotted = player in rosters.get(season, {}).get(team, set())
        share = 240.0 * mins / totals[(season, team)]
        if not slotted and share >= PAST_SLOT_MIN_SHARE and (season, team, player) not in excused:
            problems.append(
                f"{season} team {team}: player {player} played {share:.2f} a game, no slot"
            )
    for season, teams in sorted(rosters.items()):
        for team, players in sorted(teams.items()):
            for player in sorted(players):
                if (season, team, player) not in minutes:
                    problems.append(f"{season} team {team}: slot for player {player}, no minutes")
    return problems


def test_past_roster_check_passes_when_slots_match_the_log() -> None:
    minutes = {("2000-01", 10, 1): 1000.0, ("2000-01", 10, 2): 1000.0}
    minutes |= {("2000-01", 20, 1): 500.0, ("2000-01", 20, 3): 1500.0}
    rosters = {"2000-01": {10: {1, 2}, 20: {1, 3}}}
    assert _past_roster_problems(rosters, minutes) == []


def test_past_roster_check_names_a_traded_player_kept_on_one_team() -> None:
    # Player 1 played 500 of team 20's 2000 minutes, about 60 a game, but has no slot there.
    minutes = {("2000-01", 10, 1): 1000.0, ("2000-01", 10, 2): 1000.0}
    minutes |= {("2000-01", 20, 1): 500.0, ("2000-01", 20, 3): 1500.0}
    rosters = {"2000-01": {10: {1, 2}, 20: {3}}}
    problems = _past_roster_problems(rosters, minutes)
    assert problems == ["2000-01 team 20: player 1 played 60.00 a game, no slot"]


def test_past_roster_check_names_a_slot_with_no_minutes() -> None:
    minutes = {("2000-01", 10, 1): 1000.0, ("2000-01", 10, 2): 1000.0}
    rosters = {"2000-01": {10: {1, 2, 99}}}
    assert _past_roster_problems(rosters, minutes) == [
        "2000-01 team 10: slot for player 99, no minutes"
    ]


def test_past_roster_check_allows_a_share_that_rounds_to_zero() -> None:
    # 1 minute of 10,000 is 0.02 a game, under the 0.05 limit, so no slot is needed.
    minutes = {("2000-01", 10, 1): 5000.0, ("2000-01", 10, 2): 4999.0, ("2000-01", 10, 3): 1.0}
    rosters = {"2000-01": {10: {1, 2}}}
    assert _past_roster_problems(rosters, minutes) == []


@real
def test_real_past_season_rosters_match_the_game_logs(real_export: Path) -> None:
    """Every past season file: its slots are players of that team in the game log, and every
    player of the log without a slot rounds to 0.0 minutes a game. Minutes come only from games
    that have stints (play-by-play): the exporter cannot share out the minutes of a game it has no
    stints for. The lost players (PAST_LOST_PLAYERS) and the rounding cases (PAST_ROUNDING_CASES)
    are pinned, so any other change in the slots fails. The 2026-27 file is not checked here: its
    minutes come from the current database, not this log."""
    assert REAL_MAIN is not None
    rosters: dict[str, dict[int, set[int]]] = {}
    for path in sorted((real_export / "seasons").glob("*.json")):
        if path.name == "index.json" or path.stem == "2026-27":
            continue
        doc = _json(path)
        rosters[doc["season"]] = {
            int(t["id"]): {int(s["playerId"]) for s in t["roster"]} for t in doc["teams"]
        }
    con = duckdb.connect(f"{REAL_MAIN}/data/simnba.duckdb", read_only=True)
    try:
        rows = con.execute(
            'SELECT season, game_id, team_id, player_id, "min" FROM raw_leaguegamelog__p '
            "WHERE season BETWEEN '1996-97' AND '2025-26' AND \"min\" > 0"
        ).fetchall()
    finally:
        con.close()
    minutes, lost = _minutes_with_stints(rows)
    assert len(rosters) == 30
    assert lost == PAST_LOST_PLAYERS
    # Each rounding case is still unslotted with its measured share (under a tenth), and no
    # other player is: the pins fail as soon as a case gets a slot or a new case appears.
    assert _past_roster_problems(rosters, minutes) == _rounding_case_lines(minutes)
    assert _past_roster_problems(rosters, minutes, PAST_ROUNDING_CASES.keys()) == []


def _rounding_case_lines(minutes: Mapping[tuple[str, int, int], float]) -> list[str]:
    """The problem line of each pinned rounding case; asserts its measured share and the tenth."""
    totals: dict[tuple[str, int], float] = {}
    for (season, team, _), mins in minutes.items():
        totals[(season, team)] = totals.get((season, team), 0.0) + mins
    lines = []
    for key in sorted(PAST_ROUNDING_CASES):
        season, team, player = key
        share = 240.0 * minutes[key] / totals[(season, team)]
        assert round(share, 4) == PAST_ROUNDING_CASES[key], key
        assert share < 0.1, key
        lines.append(f"{season} team {team}: player {player} played {share:.2f} a game, no slot")
    return lines


# Players whose games all lack stints (play-by-play): the exporter has no minutes for them, so
# they have no slot. Pinned by (season, team, player): another lost player fails the check.
PAST_LOST_PLAYERS: set[tuple[str, int, int]] = {
    ("1996-97", 1610612743, 1425),
    ("1996-97", 1610612744, 511),
    ("1996-97", 1610612753, 140),
    ("1996-97", 1610612753, 280),
}
# Players above the 0.05 limit with no slot. The exporter gives tenths of a minute by largest
# remainder on the possession shares, so a player whose exact share is under 0.1 a game can end
# with 0 when the leftover tenths go to larger remainders. Value: the measured share a game.
PAST_ROUNDING_CASES: dict[tuple[str, int, int], float] = {
    ("1997-98", 1610612766, 1075): 0.0503,
    ("1999-00", 1610612743, 1511): 0.0604,
}


def _minutes_with_stints(
    rows: list[tuple[Any, ...]],
) -> tuple[dict[tuple[str, int, int], float], set[tuple[str, int, int]]]:
    """(season, team, player) minutes from the games that have stints, and the (season, team,
    player) keys whose games all lack stints. A stint-less game is never counted as minutes."""
    assert REAL_MAIN is not None
    with_stints: dict[str, set[str]] = {}
    for season in {str(r[0]) for r in rows}:
        stints = read_stints(Path(REAL_MAIN) / "data" / "processed", season)
        with_stints[season] = {str(g) for g in stints["game_id"]}
    minutes: dict[tuple[str, int, int], float] = {}
    seen: set[tuple[str, int, int]] = set()
    for season, game, team, player, mins in rows:
        key = (str(season), int(team), int(player))
        seen.add(key)
        if str(game) in with_stints[str(season)]:
            minutes[key] = minutes.get(key, 0.0) + float(mins)
    return minutes, seen - set(minutes)


# Players of a past season's game log whose games all lack stints (play-by-play), by season.
# The exporter has no minutes for them, so they have no slot; the count is pinned so that another
# player who lost his slot for another reason still fails the check.


def _season_index_problems(index_seasons: list[str], files: list[str]) -> list[str]:
    """Seasons listed in seasons/index.json that have no file, and files not listed."""
    listed, present = set(index_seasons), set(files)
    problems = [f"{season} is listed with no file" for season in sorted(listed - present)]
    problems += [f"{season} has a file but is not listed" for season in sorted(present - listed)]
    return problems


@real
def test_real_season_index_lists_exactly_the_season_files(real_export: Path) -> None:
    """A year in seasons/index.json without its file lets the page offer a season it cannot load."""
    index = _json(real_export / "seasons" / "index.json")["seasons"]
    files = [p.stem for p in (real_export / "seasons").glob("*.json") if p.name != "index.json"]
    assert _season_index_problems(index, files) == []
    assert index == sorted(files, reverse=True)
    assert len(set(index)) == len(index)


def test_season_index_check_names_a_listed_year_without_its_file() -> None:
    assert _season_index_problems(["2026-27", "1999-00"], ["2026-27"]) == [
        "1999-00 is listed with no file"
    ]


def test_season_index_check_names_a_file_the_index_leaves_out() -> None:
    assert _season_index_problems(["2026-27"], ["2026-27", "1999-00"]) == [
        "1999-00 has a file but is not listed"
    ]


@real
def test_real_run_refuses_team_lists_that_disagree_with_the_rosters(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """run() itself does the check, before it writes: here every team list comes back empty."""
    main, app = _real_inputs()
    monkeypatch.setattr(ex, "current_teams_by_player", lambda roster: {})
    out = tmp_path / "out"
    args = SimpleNamespace(
        db=main / "data" / "simnba.duckdb",
        main=main,
        app=app,
        out=out,
        current_db=Path(REAL_CURRENT_DB or ""),
        season_model=Path(REAL_SEASON_MODEL or ""),
        as_of=_as_of(),
    )
    with pytest.raises(ValueError, match="not in his team list"):
        ex.run(args)
    assert not out.exists()


# ---------------------------------------------------------------- real data, from the sources
# These checks read the saved sources themselves, never through app_export helpers, and compare
# the exported files with them. They skip unless SIMNBA_MAIN and SIMNBA_APP are set.

ROUND_LIMIT_POINTS = 0.005  # the brief's largest draw rounding error (points), restated here
NORMAL_95 = 1.96  # |z| below this is a tie; restated here, not imported
SAVED_WORDS = {"beats": "beats", "better": "beats", "ties": "ties", "tie": "ties"}
SAVED_WORDS["loses to"] = "loses"
TEAM_ROWS = (
    ("team-net-last-season", "net", "B1"),
    ("team-net-base-season", "net", "B1s"),
    ("team-ortg-last-season", "ortg", "B1"),
    ("team-drtg-last-season", "drtg", "B1"),
    ("team-ortg-last-season-centred", "ortg_c", "B1"),
    ("team-drtg-last-season-centred", "drtg_c", "B1"),
)
FIT_ROWS = (
    ("system-fit-style", "ablation"),
    ("system-fit-last-season", "B1"),
    ("system-fit-pace", "B2"),
)
ERA_STATS = ("fga", "fg3a", "fta", "ast", "oreb", "dreb", "tov", "stl", "blk", "pf", "pts")


def _band(z: float) -> str:
    """The verdict a signed z gives: a tie inside the 95% band, else beats or loses."""
    if abs(z) < NORMAL_95:
        return "ties"
    return "beats" if z > 0 else "loses"


def _real_inputs() -> tuple[Path, Path]:
    assert REAL_MAIN is not None and REAL_APP is not None
    return Path(REAL_MAIN), Path(REAL_APP)


@pytest.fixture(scope="module")
def real_export(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """One export of the real sources into a fresh folder, shared by the real-data checks."""
    if REAL_MAIN is None or REAL_APP is None:
        pytest.skip("SIMNBA_MAIN/SIMNBA_APP not set")
    out = tmp_path_factory.mktemp("real-export")
    rc = ex.main(
        [
            "--db",
            f"{REAL_MAIN}/data/simnba.duckdb",
            "--main",
            REAL_MAIN,
            "--app",
            REAL_APP,
            *_current_flags(),
            "--out",
            str(out),
        ]
    )
    assert rc == 0
    return out


def _json(path: Path) -> dict[str, Any]:
    loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return loaded


def _drawn(ratings: pd.DataFrame) -> np.ndarray:
    """A player has a draw column only with possessions on both sides (independent restatement)."""
    return ((ratings["poss_o"] > 0) & (ratings["poss_d"] > 0)).to_numpy()


@real
def test_real_draws_are_the_saved_draws_times_the_shrink_once(real_export: Path) -> None:
    main, app = _real_inputs()
    k = float(_json(app / "models/app/range.json")["shrink"]["factor"])
    ratings = pd.read_parquet(app / "outputs/app/ratings.parquet")
    saved = np.load(app / "outputs/app/draws.npz")
    assert [int(x) for x in saved["players"]] == [int(x) for x in ratings["player_id"]]
    drawn = _drawn(ratings)
    meta = _json(real_export / "meta.json")["drawsFile"]
    raw = np.fromfile(real_export / "draws.bin", dtype="<i2")
    assert meta["players"] == int(drawn.sum())
    cells = raw.reshape(int(drawn.sum()), 2, int(meta["draws"])).astype(float) * float(
        meta["scale"]
    )
    point_o = ratings["o_rapm"].to_numpy(dtype=float)[drawn] * k
    point_d = ratings["d_rapm"].to_numpy(dtype=float)[drawn] * k
    want_o = np.where(
        np.isnan(saved["draws_o"][:, drawn].T * k),
        point_o[:, None],
        saved["draws_o"][:, drawn].T * k,
    )
    want_d = np.where(
        np.isnan(saved["draws_d"][:, drawn].T * k),
        point_d[:, None],
        saved["draws_d"][:, drawn].T * k,
    )
    assert np.abs(cells[:, 0, :] - want_o).max() < ROUND_LIMIT_POINTS
    assert np.abs(cells[:, 1, :] - want_d).max() < ROUND_LIMIT_POINTS


@real
def test_real_players_carry_the_scaled_saved_points_and_unrated_rows_are_empty(
    real_export: Path,
) -> None:
    _, app = _real_inputs()
    k = float(_json(app / "models/app/range.json")["shrink"]["factor"])
    ratings = pd.read_parquet(app / "outputs/app/ratings.parquet")
    drawn = _drawn(ratings)
    by_id = {p["id"]: p for p in _json(real_export / "players.json")["players"]}
    column = 0
    for row, is_drawn in zip(ratings.itertuples(index=False), drawn, strict=True):
        player = by_id[int(row.player_id)]
        if is_drawn:
            assert player["draw"] == column
            assert player["o"] == pytest.approx(k * row.o_rapm, abs=ROUNDING_HALF_STEP)
            assert player["d"] == pytest.approx(k * row.d_rapm, abs=ROUNDING_HALF_STEP)
            assert player["poss"] == pytest.approx(row.poss_o + row.poss_d, abs=ROUNDING_HALF_STEP)
            column += 1
        else:
            assert player["draw"] is None and player["o"] is None and player["d"] is None
    assert column == int(drawn.sum())
    assert by_id[201191]["name"] == "JamesOn Curry" and by_id[201191]["draw"] is None


@real
def test_real_league_level_and_bars_follow_the_scaled_formula(real_export: Path) -> None:
    main, app = _real_inputs()
    k = float(_json(app / "models/app/range.json")["shrink"]["factor"])
    ratings = pd.read_parquet(app / "outputs/app/ratings.parquet")
    rating_doc = _json(app / "models/app/ratings.json")
    shares = oncourt_shares(read_stints(main / "data/processed", "2025-26"))
    o_pt = dict(zip(ratings["player_id"].astype(int), ratings["o_rapm"], strict=True))
    d_pt = dict(zip(ratings["player_id"].astype(int), ratings["d_rapm"], strict=True))
    team = (
        shares.assign(
            o=shares["player_id"].map(o_pt).fillna(0.0) * shares["share_o"],
            d=shares["player_id"].map(d_pt).fillna(0.0) * shares["share_d"],
        )
        .groupby("team_id")
        .agg(
            o=("o", "sum"), d=("d", "sum"), wo=("team_poss_o", "first"), wd=("team_poss_d", "first")
        )
    )
    obar = float((team["o"] * team["wo"]).sum() / team["wo"].sum())
    dbar = float((team["d"] * team["wd"]).sum() / team["wd"].sum())
    league = _json(real_export / "league.json")
    level = float(rating_doc["level"]["2025-26"])
    assert league["level"] == pytest.approx(level + (1 - k) * (obar - dbar), abs=1e-6)
    assert league["oBar"] == pytest.approx(k * obar, abs=1e-6)
    assert league["dBar"] == pytest.approx(k * dbar, abs=1e-6)
    assert league["home"] == pytest.approx(float(rating_doc["home"]["2025-26"]))
    assert abs(league["oBar"] - league["dBar"]) > 0.1  # the two bars are not the same number


@real
def test_real_miss_sds_are_the_saved_ones(real_export: Path) -> None:
    _, app = _real_inputs()
    rng = _json(app / "models/app/range.json")
    league = _json(real_export / "league.json")
    for name in ("ortg", "drtg", "net"):
        assert league["missSd"][name] == pytest.approx(float(rng["miss_sd"][name]), abs=1e-12)
        assert league["changeMissSd"][name] == pytest.approx(
            float(rng["change"][name]["sd"]), abs=1e-12
        )


@real
def test_real_coverage_cells_are_the_saved_cells(real_export: Path) -> None:
    main, app = _real_inputs()
    rng = _json(app / "models/app/range.json")
    summary = _json(app / "outputs/app_lineups/scaled/summary.json")
    levels = rng["coverage"]["levels"]
    changes = rng["coverage"]["changes"]
    cells = {
        "net": levels["net"]["after"]["by_season"]["both"],
        "ortg": levels["ortg"]["after"]["by_season"]["both"],
        "drtg": levels["drtg"]["after"]["by_season"]["both"],
        "netBefore": levels["net"]["before_phase4_as_published"]["by_season"]["both"],
        "change": changes["net"]["after_slope"],
        "changeWithSeason": changes["net"]["after_intercept"],
        "margin": summary["coverage"]["scaled_actual"]["both"],
    }
    exported = _json(real_export / "meta.json")["coverage"]
    assert set(exported) == set(cells)
    for name, cell in cells.items():
        assert exported[name]["held"] == int(cell["hits"]), name
        assert exported[name]["n"] == int(cell["n"]), name
        assert exported[name]["coverage"] == pytest.approx(float(cell["rate"]), abs=1e-12), name
    # netBefore: the 36 of 60 held-out team seasons whose actual net sits in the published range.
    proj = pd.read_parquet(main / "outputs/phase4/projection.parquet")
    held = proj[proj["season"].isin(["2024-25", "2025-26"])]
    inside = (held["net_actual"] >= held["net_lo"]) & (held["net_actual"] <= held["net_hi"])
    assert int(inside.sum()) == int(cells["netBefore"]["hits"]) == 36


@real
def test_real_meta_provenance_is_each_models_own_saved_file(real_export: Path) -> None:
    """The tiers, first and last training season, seed and commit behind each tool, from the file
    of the model that made its numbers. The projection and the simulator were saved by one commit
    over the same seasons, so only their tiers tell them apart: the simulator also uses box."""
    main, app = _real_inputs()

    def expected(doc: dict[str, Any], seasons: list[str], tiers: list[str]) -> dict[str, Any]:
        return {
            "tiers": tiers,
            "trainSeasons": [seasons[0], seasons[-1]],
            "seed": doc["seed"],
            "gitCommit": doc["git_commit"],
        }

    projection = _json(main / "models/phase4/projection.json")
    simulator = _json(main / "models/phase4/sim.json")
    era = _json(main / "models/era_regression/era_regression.json")
    factors = _json(main / "outputs/phase3/phase3_summary.json")["parts"]["factors"]
    # The regression uses a season only when its whole league environment is known.
    era_seasons = [
        s for s in era["train_seasons"] if all(v is not None for v in era["league_env"][s].values())
    ]
    meta = _json(real_export / "meta.json")
    assert meta["provenance"] == {
        "projection": expected(projection, projection["train_seasons"], ["pbp", "rotation"]),
        "simulator": expected(simulator, simulator["train_seasons"], ["pbp", "rotation", "box"]),
        "era": expected(era, era_seasons, ["box"]),
        # Typed out: the saved names (box, phase2_roles, box_style_axes) are not the site's.
        "fit": expected(
            factors, factors["train_seasons"], ["box", "shot zones", "tracking", "play types"]
        ),
    }
    assert projection["tiers"] == ["pbp", "rotation"]
    assert simulator["tiers"] == ["pbp", "rotation", "box"]
    assert era["tiers"] == ["box"]

    ratings = _json(app / "models/app/ratings.json")
    assert meta["ratings"] == {
        **expected(ratings, ratings["train_seasons"], ratings["tiers"]),
        "lambda": ratings["lam"],
        "draws": ratings["B"],
        "includesHeldout": ratings["heldout_included"],
        # The accuracy tests used the Phase 4 ratings, whose own file says where they stop.
        "testedThrough": projection["train_seasons"][-1],
    }
    assert set(HELD_SEASONS) <= set(ratings["train_seasons"])
    assert not set(HELD_SEASONS) & set(projection["train_seasons"])


@real
def test_real_shrink_errors_and_noise_sds_are_the_saved_ones(real_export: Path) -> None:
    """The errors without and with the pull are worked out again from the 60 test team seasons."""
    main, app = _real_inputs()
    unscaled = pd.read_parquet(main / "outputs/phase4/projection.parquet")
    rows = pd.read_parquet(app / "outputs/app_range/rows.parquet")
    scaled = rows[rows["stage"] == "heldout"]
    before = float(np.sqrt(((unscaled["net_actual"] - unscaled["net_hat"]) ** 2).mean()))
    after = float(np.sqrt(((scaled["actual_net"] - scaled["proj_net"]) ** 2).mean()))
    saved = _json(app / "models/app/range.json")["shrink"]
    shrink = _json(real_export / "meta.json")["shrink"]
    assert [shrink[k] for k in ("factor", "lo", "hi")] == [saved[k] for k in ("factor", "lo", "hi")]
    assert shrink["heldout"]["n"] == len(unscaled) == len(scaled) == 60
    assert shrink["heldout"]["before"] == pytest.approx(before, abs=1e-9)
    assert shrink["heldout"]["after"] == pytest.approx(after, abs=1e-9)
    noise = _json(main / "models/phase4/projection.json")["noise_sd"]
    assert _json(real_export / "league.json")["noiseSd"] == noise


@real
def test_real_field_names_and_player_positions_are_the_source_ones(real_export: Path) -> None:
    """Every past team season carries the name and abbreviation of its own season's game logs, and
    every player the position of his newest roster season (2026-27 when he is on it), null when
    that roster gives none."""
    main, _ = _real_inputs()
    assert REAL_CURRENT_DB is not None
    con = duckdb.connect(str(main / "data" / "simnba.duckdb"), read_only=True)
    current = duckdb.connect(REAL_CURRENT_DB, read_only=True)
    try:
        logs = con.execute(
            "SELECT DISTINCT season, team_id, team_abbreviation, team_name "
            "FROM raw_leaguegamelog__t WHERE season BETWEEN ? AND '2025-26'",
            [PBP_BACKFILL_FIRST_SEASON],
        ).fetchall()
        rosters = con.execute(
            "SELECT player_id, season, position FROM raw_commonteamroster__commonteamroster "
            "WHERE season <= '2025-26' ORDER BY season"
        ).fetchall()
        rosters += current.execute(
            "SELECT player_id, season, position FROM raw_commonteamroster__commonteamroster "
            "WHERE season = '2026-27' ORDER BY season"
        ).fetchall()
    finally:
        con.close()
        current.close()
    names = {(str(s), int(t)): (str(abbr), str(name)) for s, t, abbr, name in logs}
    field = _json(real_export / "field.json")["seasons"]
    assert {(r["season"], r["teamId"]): (r["abbr"], r["name"]) for r in field} == names
    latest: dict[int, tuple[str, set[str]]] = {}
    for pid, season, position in rosters:
        if int(pid) not in latest or latest[int(pid)][0] != season:
            latest[int(pid)] = (str(season), set())
        if position:
            latest[int(pid)][1].add(str(position))
    players = _json(real_export / "players.json")["players"]
    for player in players:
        codes = latest[player["id"]][1] if player["id"] in latest else set()
        assert codes == ({player["pos"]} if player["pos"] else set()), player["name"]
    assert {p["pos"] is None for p in players} == {True, False}  # both kinds were compared


def _expected_tests(main: Path, app: Path) -> dict[str, dict[str, Any]]:
    """Every meta.tests row as its own saved source gives it: model and baseline scores, z (positive
    = model better), verdict from z, and n. Nothing is read from app_export."""
    rng = _json(app / "models/app/range.json")
    after = rng["heldout_validation"]["after"]
    out: dict[str, dict[str, Any]] = {}

    def team_cell(rows: list[dict[str, Any]], predictor: str, rating: str) -> dict[str, Any]:
        found = [
            r
            for r in rows
            if r["predictor"] == predictor
            and r["rating"] == rating
            and r["target_season"] == "both"
        ]
        assert len(found) == 1, (predictor, rating)
        return found[0]

    for key, rating, predictor in TEAM_ROWS:
        model = team_cell(after, "model", rating)
        base = team_cell(after, predictor, rating)
        out[key] = {
            "model": model["rmse"],
            "baseline": base["rmse"],
            "z": base["z"],
            "n": base["n"],
        }
    crit = rng["criterion"]
    out["shrink-train"] = {
        "model": crit["net_rmse_scaled"],
        "baseline": crit["net_rmse_unscaled"],
        "z": crit["z"],
        "n": crit["n"],
    }
    rows = pd.read_parquet(app / "outputs/app_range/rows.parquet")
    held = rows[rows["stage"] == "heldout"][["season", "team_id", "proj_net", "actual_net"]]
    unscaled = pd.read_parquet(main / "outputs/phase4/projection.parquet")[
        ["season", "team_id", "net_hat", "net_actual"]
    ]
    pair = held.merge(unscaled, on=["season", "team_id"], how="inner", validate="one_to_one")
    assert len(pair) == 60
    s_err = (pair["actual_net"] - pair["proj_net"]).to_numpy(dtype=float)
    u_err = (pair["net_actual"] - pair["net_hat"]).to_numpy(dtype=float)
    diff = u_err**2 - s_err**2
    se = clustered_se(diff, pair["team_id"].to_numpy())
    out["shrink-heldout"] = {
        "model": float(np.sqrt(np.mean(s_err**2))),
        "baseline": float(np.sqrt(np.mean(u_err**2))),
        "z": float(diff.mean() / se),
        "n": len(pair),
    }
    era = pd.read_parquet(main / "outputs/era_regression/summary.parquet")
    for row in era.itertuples(index=False):
        for tag in ("rank", "pace", "raw"):
            out[f"era-{row.stat}-{tag}"] = {
                "model": row.rmse_regression,
                "baseline": getattr(row, f"rmse_{tag}"),
                "z": getattr(row, f"z_{tag}"),
                "n": row.n,
                "word": getattr(row, f"verdict_{tag}"),
            }
    three = pd.read_parquet(main / "outputs/phase5/three_summary.parquet").iloc[0]
    out["three-carry-over"] = {
        "model": three["mse_model"],
        "baseline": three["mse_b1"],
        "z": three["z_b1"],
        "n": three["n_pairs"],
    }
    out["three-no-prior"] = {
        "model": three["mse_model"],
        "baseline": three["mse_ablation"],
        "z": three["z_ablation"],
        "n": three["n_pairs"],
    }
    usage = pd.read_parquet(main / "outputs/phase3/usage_validation.parquet").set_index("model")
    out["usage-curve"] = {
        "model": usage.loc["usage_curve", "rmse"],
        "baseline": usage.loc["carry_over", "rmse"],
        "z": usage.loc["difference", "rmse"] / usage.loc["difference", "se"],
        "n": usage.loc["usage_curve", "n"],
    }
    factors = pd.read_parquet(main / "outputs/phase3/factor_validation.parquet")
    pooled = factors[(factors["stat"] == "pooled") & (factors["target_season"] == "both")]
    by = pooled.set_index("predictor")
    for key, predictor in FIT_ROWS:
        out[key] = {
            "model": by.loc["model", "mean_dev"],
            "baseline": by.loc[predictor, "mean_dev"],
            "z": by.loc[predictor, "dev_diff_vs_model"] / by.loc[predictor, "se_dev_diff"],
            "n": by.loc["model", "n"],
        }
    summary = _json(app / "outputs/app_lineups/scaled/summary.json")
    for key, ref in (
        ("simulator-rating-only", "r1"),
        ("simulator-normal", "r2"),
        ("simulator-shrink", "unscaled"),
    ):
        both = summary["baselines"][ref]["both"]
        out[key] = {
            "model": both["scaled_brier"],
            "baseline": both["reference_brier"],
            "z": -float(both["z_two_team"]),
            "n": both["n"],
        }
    return out


BASELINE_TEXT = {
    "team-net-last-season": "Last season's rating carried over",
    "team-net-base-season": "The 2023-24 rating carried over",
    "team-ortg-last-season": "Last season's rating carried over",
    "team-drtg-last-season": "Last season's rating carried over",
    "team-ortg-last-season-centred": "Last season's rating carried over",
    "team-drtg-last-season-centred": "Last season's rating carried over",
    "shrink-train": "The same ratings before the pull toward the average",
    "shrink-heldout": "The same ratings before the pull toward the average",
    "simulator-shrink": "The same model without the pull toward the average",
    "simulator-rating-only": "Win chance from both teams' net ratings of the season before",
    "simulator-normal": "Points spread from the ratings before the pull, with ordinary game luck",
    "usage-curve": "Last season's efficiency carried over",
    "three-carry-over": (
        "The player's own percentage from an earlier era, unchanged (league percentage when "
        "there were no attempts)"
    ),
    "three-no-prior": "Same model without free throws",
    "system-fit-style": "The same model without team style",
    "system-fit-last-season": "The 2023-24 rates carried over",
    "system-fit-pace": "The 2023-24 rates with a pace adjustment",
}
ERA_BASELINE_TEXT = {"rank": "Rank matching", "pace": "Pace adjustment", "raw": "No change"}


def _baseline_text(key: str) -> str:
    """The plain-words baseline each test row names; era rows name their own comparison."""
    if key.startswith("era-"):
        return ERA_BASELINE_TEXT[key.rsplit("-", 1)[1]]
    return BASELINE_TEXT[key]


@real
def test_real_meta_tests_are_the_saved_rows_with_their_own_verdicts(real_export: Path) -> None:
    main, app = _real_inputs()
    expected = _expected_tests(main, app)
    exported = {t["key"]: t for t in _json(real_export / "meta.json")["tests"]}
    assert len(exported) == 50
    assert set(exported) == set(expected)
    for key, want in expected.items():
        got = exported[key]
        assert got["modelScore"] == pytest.approx(float(want["model"]), rel=1e-9, abs=1e-12), key
        assert got["baselineScore"] == pytest.approx(
            float(want["baseline"]), rel=1e-9, abs=1e-12
        ), key
        assert got["z"] == pytest.approx(float(want["z"]), rel=1e-9, abs=1e-12), key
        assert got["n"] == int(want["n"]), key
        assert got["baseline"] == _baseline_text(key), key
        band = _band(float(want["z"]))
        assert got["verdict"] == band, key
        if "word" in want:
            assert SAVED_WORDS[str(want["word"])] == band, key  # the saved word agrees with its z


@real
def test_real_lineup_style_and_missing_usage_are_the_saved_values(real_export: Path) -> None:
    main, app = _real_inputs()
    summary = _json(app / "outputs/app_lineups/scaled/summary.json")
    check = summary["sampled_check"]
    sim = _json(real_export / "sim.json")["lineupCheck"]
    assert sim["verdict"] == check["verdict"]
    assert sim["difference"] == pytest.approx(float(check["difference"]), rel=1e-12)
    assert sim["z"] == pytest.approx(float(check["z_two_team"]), rel=1e-12)
    assert sim["n"] == sum(int(s["n_games"]) for s in check["per_season"].values()) == 2451
    assert sim["verdict"] == (
        "sampled_worse" if float(check["z_two_team"]) >= NORMAL_95 else "sampled_ok"
    )
    meta = _json(real_export / "meta.json")
    assert meta["simulatorUsageMissing"] == pytest.approx(
        float(summary["missing_usage_possession_share"]["sampled"]), rel=1e-12
    )
    phase4 = _json(main / "outputs/phase4/phase4_summary.json")
    factors = pd.read_parquet(main / "outputs/phase3/factor_validation.parquet")
    pooled = factors[(factors["stat"] == "pooled") & (factors["target_season"] == "both")]
    by = pooled.set_index("predictor")
    style = meta["styleTest"]
    assert style["used"] is bool(phase4["gate"]["style_used"]) is False
    assert style["difference"] == pytest.approx(
        float(by.loc["ablation", "dev_diff_vs_model"]), rel=1e-12
    )
    assert style["z"] == pytest.approx(
        float(by.loc["ablation", "dev_diff_vs_model"] / by.loc["ablation", "se_dev_diff"]),
        rel=1e-12,
    )


@real
def test_real_field_and_units_and_pace_match_the_stints(real_export: Path) -> None:
    main, _ = _real_inputs()
    assert REAL_CURRENT_DB is not None
    field = _json(real_export / "field.json")["seasons"]
    con = duckdb.connect(str(main / "data" / "simnba.duckdb"), read_only=True)
    try:
        (team_seasons,) = con.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT season, team_id FROM raw_leaguegamelog__t "
            "WHERE season BETWEEN ? AND '2025-26')",
            [PBP_BACKFILL_FIRST_SEASON],
        ).fetchone()
    finally:
        con.close()
    assert len(field) == team_seasons
    by_season: dict[str, dict[int, dict[str, Any]]] = {}
    for row in field:
        by_season.setdefault(row["season"], {})[int(row["teamId"])] = row
    for season, rows in by_season.items():
        ratings = team_ratings(read_stints(main / "data/processed", season)).set_index("team_id")
        for team_id, row in rows.items():
            tr = ratings.loc[team_id]
            assert row["ortg"] == pytest.approx(float(tr["ortg"]), abs=1e-9), (season, team_id)
            assert row["drtg"] == pytest.approx(float(tr["drtg"]), abs=1e-9), (season, team_id)
            assert row["net"] == pytest.approx(float(tr["net"]), abs=1e-9), (season, team_id)
    latest = team_ratings(read_stints(main / "data/processed", "2025-26")).set_index("team_id")
    teams = {int(t["id"]): t for t in _json(real_export / "teams.json")["teams"]}
    assert len(teams) == 30
    # 2026-27 pace is the box-score estimate (exposure.team_game_poss), computed here directly.
    current_con = duckdb.connect(REAL_CURRENT_DB, read_only=True)
    try:
        poss = team_game_poss(
            current_con, ["2026-27"], load_possession_coef(main / "outputs" / "phase2")
        )
    finally:
        current_con.close()
    box = poss.groupby("team_id")["poss"].mean()
    for team_id, team in teams.items():
        assert team["pace"] == pytest.approx(float(box.loc[team_id]), abs=1e-9)
    units = {int(t["teamId"]): t for t in _json(real_export / "units.json")["teams"]}
    for team_id, unit in units.items():
        assert sum(unit["o"]["weights"]) == pytest.approx(
            float(latest.loc[team_id, "poss_o"]), rel=1e-6
        )
        assert sum(unit["d"]["weights"]) == pytest.approx(
            float(latest.loc[team_id, "poss_d"]), rel=1e-6
        )


@real
def test_real_oklahoma_city_rebuilt_from_the_exported_files_matches_project_teams(
    real_export: Path,
) -> None:
    main, app = _real_inputs()
    k = float(_json(app / "models/app/range.json")["shrink"]["factor"])
    ratings = pd.read_parquet(app / "outputs/app/ratings.parquet")
    saved = np.load(app / "outputs/app/draws.npz")
    rating_doc = _json(app / "models/app/ratings.json")
    shares = oncourt_shares(read_stints(main / "data/processed", "2025-26"))
    scaled_table = ratings[["player_id", "o_rapm", "d_rapm"]].copy()
    scaled_table[["o_rapm", "d_rapm"]] = scaled_table[["o_rapm", "d_rapm"]] * k
    league = _json(real_export / "league.json")
    projected = project_teams(
        shares,
        scaled_table,
        float(league["level"]),
        float(league["home"]),
        saved["draws_o"] * k,
        saved["draws_d"] * k,
        [int(x) for x in saved["players"]],
        {"ortg": 0.0, "drtg": 0.0, "net": 0.0},
    ).set_index("team_id")
    # 2025-26 is the season the ratings and the projection are for; its team is in its season file.
    okc = next(
        t for t in _json(real_export / "seasons" / "2025-26.json")["teams"] if t["abbr"] == "OKC"
    )
    players = {int(p["id"]): p for p in _json(real_export / "players.json")["players"]}
    o_sum = d_sum = 0.0
    for slot in okc["roster"]:
        player = players[int(slot["playerId"])]
        assert player["o"] is not None, f"unrated player {slot['playerId']} in the OKC roster"
        o_sum += slot["minutes"] / 48 * player["o"]
        d_sum += slot["minutes"] / 48 * player["d"]
    half_home = float(league["home"]) / 2
    rebuilt_o = float(league["level"]) + half_home + o_sum - float(league["dBar"])
    rebuilt_d = float(league["level"]) + half_home + float(league["oBar"]) - d_sum
    team_id = int(okc["id"])
    assert abs(rebuilt_o - float(projected.loc[team_id, "ortg_hat"])) < 0.05
    assert abs(rebuilt_d - float(projected.loc[team_id, "drtg_hat"])) < 0.05
    assert rating_doc["level"]["2025-26"] > 0


EXPORTED_FILES = (
    "meta.json",
    "players.json",
    "teams.json",
    "field.json",
    "league.json",
    "sim.json",
    "units.json",
    "draws.bin",
)


@real
def test_real_export_twice_writes_the_same_bytes(tmp_path: Path) -> None:
    assert REAL_MAIN is not None and REAL_APP is not None
    runs = []
    for name in ("first", "second"):
        out = tmp_path / name
        rc = ex.main(
            [
                "--db",
                f"{REAL_MAIN}/data/simnba.duckdb",
                "--main",
                REAL_MAIN,
                "--app",
                REAL_APP,
                *_current_flags(),
                "--out",
                str(out),
            ]
        )
        assert rc == 0
        runs.append(out)
    for file in EXPORTED_FILES:
        assert (runs[0] / file).read_bytes() == (runs[1] / file).read_bytes(), file


# ---------------------------------------------------------------- saved files belong together


def _fit_docs() -> tuple[dict[str, Any], dict[str, Any]]:
    """A range.json and a ratings.json that describe one fit (hand-written, three seasons)."""
    range_doc: dict[str, Any] = {
        "lambda": 2.5,
        "seed": 42,
        "B": 4,
        "tiers": ["pbp", "rotation"],
        "seasons": {"learning": ["2023-24"], "heldout": ["2024-25", "2025-26"]},
    }
    ratings_doc: dict[str, Any] = {
        "lam": 2.5,
        "seed": 42,
        "B": 4,
        "tiers": ["pbp", "rotation"],
        "n_players": 3,
        "train_seasons": ["2023-24", "2024-25", "2025-26"],
    }
    return range_doc, ratings_doc


def _fit_arrays() -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Three players; the real weighted mean of offence is 40/600 and of defence -10/600.

    The four draws move every point by -0.1, -0.02, +0.02 and +0.1 (the same shift for each
    player), so the draw means run from about -0.03 to +0.17 around the real mean.
    """
    point_o = np.array([0.5, -0.2, 0.1])
    point_d = np.array([0.3, 0.0, -0.1])
    table = pd.DataFrame(
        {
            "player_id": [11, 22, 33],
            "o_rapm": point_o,
            "d_rapm": point_d,
            "poss_o": [100.0, 200.0, 300.0],
            "poss_d": [100.0, 200.0, 300.0],
        }
    )
    shifts = np.array([-0.1, -0.02, 0.02, 0.1])[:, None]
    draws_o = point_o[None, :] + shifts
    draws_d = point_d[None, :] + shifts
    players = np.array([11, 22, 33])
    return table, players, draws_o, draws_d


def _check(
    range_doc: dict[str, Any] | None = None,
    ratings_doc: dict[str, Any] | None = None,
    table: pd.DataFrame | None = None,
    players: np.ndarray | None = None,
    draws_o: np.ndarray | None = None,
    draws_d: np.ndarray | None = None,
) -> None:
    """Run the fit check on the consistent set, with any one part replaced."""
    base_range, base_ratings = _fit_docs()
    base_table, base_players, base_o, base_d = _fit_arrays()
    ex.check_saved_files_fit(
        range_doc or base_range,
        ratings_doc or base_ratings,
        table if table is not None else base_table,
        players if players is not None else base_players,
        draws_o if draws_o is not None else base_o,
        draws_d if draws_d is not None else base_d,
    )


def test_consistent_fit_passes() -> None:
    _check()


@pytest.mark.parametrize(
    ("range_key", "ratings_key", "value"),
    [("lambda", "lam", 2.6), ("seed", "seed", 7), ("B", "B", 5), ("tiers", "tiers", ["pbp"])],
)
def test_settings_that_differ_between_range_and_ratings_are_refused(
    range_key: str, ratings_key: str, value: object
) -> None:
    range_doc, ratings_doc = _fit_docs()
    range_doc[range_key] = value
    with pytest.raises(ValueError, match=rf"{range_key}.*{ratings_key}"):
        _check(range_doc=range_doc, ratings_doc=ratings_doc)


def test_settings_refusal_names_both_values() -> None:
    range_doc, ratings_doc = _fit_docs()
    range_doc["seed"] = 7
    with pytest.raises(ValueError, match="range.json.*seed 7.*ratings.json.*seed 42"):
        _check(range_doc=range_doc, ratings_doc=ratings_doc)


@pytest.mark.parametrize("field", ["learning", "heldout"])
def test_season_missing_from_the_training_seasons_is_refused(field: str) -> None:
    range_doc, ratings_doc = _fit_docs()
    range_doc["seasons"][field] = [*range_doc["seasons"][field], "2019-20"]
    with pytest.raises(ValueError, match=rf"seasons\.{field}.*2019-20"):
        _check(range_doc=range_doc, ratings_doc=ratings_doc)


def test_player_count_that_differs_from_the_rows_is_refused() -> None:
    _, ratings_doc = _fit_docs()
    ratings_doc["n_players"] = 4
    with pytest.raises(ValueError, match="n_players 4.*3 rows"):
        _check(ratings_doc=ratings_doc)


def test_draw_players_out_of_order_are_refused() -> None:
    with pytest.raises(
        ValueError, match="row 0: draws.npz has player 22, ratings.parquet has player 11"
    ):
        _check(players=np.array([22, 11, 33]))


def test_draw_count_that_differs_from_the_saved_B_is_refused() -> None:
    """The site refuses meta.ratings.draws different from meta.drawsFile.draws (load.ts), so the
    export refuses draws.npz with another count than ratings.json's B before it writes."""
    range_doc, ratings_doc = _fit_docs()
    table, players, draws_o, draws_d = _fit_arrays()
    with pytest.raises(ValueError, match="draws.npz holds 3 draws but .*ratings.json B is 4"):
        ex.check_saved_files_fit(range_doc, ratings_doc, table, players, draws_o[:3], draws_d[:3])


def test_offence_ratings_raised_by_one_are_refused() -> None:
    table, _, _, _ = _fit_arrays()
    table["o_rapm"] = table["o_rapm"] + 1.0
    with pytest.raises(ValueError, match="offence"):
        _check(table=table)


def test_defence_ratings_raised_by_one_are_refused() -> None:
    table, _, _, _ = _fit_arrays()
    table["d_rapm"] = table["d_rapm"] + 1.0
    with pytest.raises(ValueError, match="defence"):
        _check(table=table)


def test_nan_draws_are_filled_with_the_point_before_the_league_mean_is_taken() -> None:
    table, players, draws_o, draws_d = _fit_arrays()
    draws_o = draws_o.copy()
    draws_o[0, 1] = np.nan
    _check(table=table, players=players, draws_o=draws_o, draws_d=draws_d)


def _real_fit_inputs() -> tuple[dict[str, Any], dict[str, Any], pd.DataFrame, Any]:
    """The saved files exactly as run() loads them; nothing is written."""
    _, app = _real_inputs()
    range_doc = _json(app / ex.RANGE_FILE)
    ratings_doc = _json(app / ex.RATINGS_FILE)
    table = pd.read_parquet(app / "outputs" / "app" / "ratings.parquet")
    arrays = np.load(app / "outputs" / "app" / "draws.npz")
    return range_doc, ratings_doc, table, arrays


@real
def test_real_saved_files_pass_the_fit_check() -> None:
    range_doc, ratings_doc, table, arrays = _real_fit_inputs()
    ex.check_saved_files_fit(
        range_doc,
        ratings_doc,
        table,
        arrays["players"],
        arrays["draws_o"],
        arrays["draws_d"],
    )


@real
def test_real_offence_raised_by_one_is_refused() -> None:
    range_doc, ratings_doc, table, arrays = _real_fit_inputs()
    table["o_rapm"] = table["o_rapm"] + 1.0
    with pytest.raises(ValueError, match="offence"):
        ex.check_saved_files_fit(
            range_doc, ratings_doc, table, arrays["players"], arrays["draws_o"], arrays["draws_d"]
        )


@real
def test_real_defence_raised_by_one_is_refused() -> None:
    range_doc, ratings_doc, table, arrays = _real_fit_inputs()
    table["d_rapm"] = table["d_rapm"] + 1.0
    with pytest.raises(ValueError, match="defence"):
        ex.check_saved_files_fit(
            range_doc, ratings_doc, table, arrays["players"], arrays["draws_o"], arrays["draws_d"]
        )


# ---------------------------------------------------------------- rules checked without real data
# Each test below works its expected value out by hand; together they catch the planted errors
# in the scratch harness without any saved file (see the report for the list).

FOUR_SHARES = [(1, 1.25, 1.25), (2, 1.25, 1.25), (3, 1.25, 1.25), (4, 1.25, 1.25)]


def test_draws_are_shrunk_exactly_once_on_their_way_to_draws_bin() -> None:
    # Factor 0.5 on draws of +2 and -2 offence and +4 and -4 defence: the saved draws are 1, -1
    # and 2, -2, once. A second shrink would give 0.5 and 1, no shrink would give 2 and 4.
    ratings = _ratings(o=[2.0, 2.0, -2.0, -2.0], d=[4.0, 4.0, -4.0, -4.0])
    scaled = ex.scale_team_ratings(ratings, _shares(FOUR_SHARES), 0.5)
    data, _ = ex.draws_bytes(scaled, np.ones(4, dtype=bool))
    decoded = np.frombuffer(data, dtype="<i2").reshape(4, 6).astype("float64") * ex.DRAW_SCALE
    assert decoded[:, 0].tolist() == pytest.approx([1.0, 1.0, -1.0, -1.0])  # offence draws
    assert decoded[:, 3].tolist() == pytest.approx([2.0, 2.0, -2.0, -2.0])  # defence draws


def test_rated_frame_carries_each_scaled_point_once() -> None:
    # Points of +2 and +4 with factor 0.5 are 1 and 2 in the scaled table; the frame must not
    # shrink them again, and its possessions are offence plus defence as recorded.
    ratings = _ratings(o=[2.0, 2.0, -2.0, -2.0], d=[4.0, 4.0, -4.0, -4.0])
    scaled = ex.scale_team_ratings(ratings, _shares(FOUR_SHARES), 0.5)
    drawn = np.array([True, True, True, False])
    rated = ex.rated_frame(ratings.table, scaled, drawn)
    assert rated["o"].tolist() == pytest.approx([1.0, 1.0, -1.0, -1.0])
    assert rated["d"].tolist() == pytest.approx([2.0, 2.0, -2.0, -2.0])
    assert rated["poss"].tolist() == [200.0] * 4
    assert rated["drawn"].tolist() == [True, True, True, False]


def _league_range_doc() -> dict[str, Any]:
    return {
        "miss_sd": {"ortg": 1.5, "drtg": 2.5, "net": 3.5},
        "change": {r: {"sd": 9.0} for r in ("ortg", "drtg", "net")},
    }


def test_league_level_and_bars_are_the_scaled_ones_and_miss_sd_is_the_saved_one() -> None:
    scaled = ex.ScaledRatings(
        factor=0.5,
        table=pd.DataFrame(),
        level=80.0,
        home=2.0,
        draws_o=np.zeros((2, 1)),
        draws_d=np.zeros((2, 1)),
        obar=0.3,
        dbar=-0.1,
        draws_obar=np.array([0.25, 0.35]),
        draws_dbar=np.array([-0.15, -0.05]),
    )
    ratings_doc = {"level": {LATEST: 100.0}}
    projection_doc = {"noise_sd": {"ortg": 0.1, "drtg": 0.1, "net": 0.1}}
    curve_doc = {"basis": "b", "center": 0.2, "scale": 0.1, "knots": [0.1], "coef": [1.0]}
    league = ex.league_payload(
        scaled, ratings_doc, _league_range_doc(), projection_doc, curve_doc, pace=99.0
    )
    assert league["level"] == pytest.approx(80.0)  # the scaled level, not the saved 100
    assert league["oBar"] == pytest.approx(0.3)
    assert league["dBar"] == pytest.approx(-0.1)
    assert league["oBarDraws"] == pytest.approx([0.25, 0.35])
    assert league["dBarDraws"] == pytest.approx([-0.15, -0.05])
    assert league["missSd"] == {"ortg": 1.5, "drtg": 2.5, "net": 3.5}  # not the change sd of 9
    assert league["changeMissSd"] == {"ortg": 9.0, "drtg": 9.0, "net": 9.0}


def test_net_row_and_net_before_row_read_their_own_saved_cells() -> None:
    coverage = _coverage_range_doc()
    coverage["levels"]["net"]["after"] = {"by_season": {"both": _cell(51, 60)}}
    summary = {"coverage": {"scaled_actual": {"both": _cell(19, 20)}}}
    block = ex.coverage_block({"coverage": coverage}, summary)
    assert block["net"]["held"] == 51  # the after cell; before_no_miss holds 40
    assert block["netBefore"]["held"] == 37  # the netBefore cell; before_no_miss holds 40


def test_field_row_takes_offence_and_defence_from_their_own_columns() -> None:
    rating = SimpleNamespace(net=10.0, ortg=115.0, drtg=105.0)
    row = ex.field_row("2025-26", 1, "BOS", "Boston Celtics", rating)
    assert row == {
        "season": "2025-26",
        "teamId": 1,
        "abbr": "BOS",
        "name": "Boston Celtics",
        "net": 10.0,
        "ortg": 115.0,
        "drtg": 105.0,
    }


def test_team_units_put_offence_and_defence_under_their_own_keys() -> None:
    grp = pd.DataFrame(
        {
            "team_id": [1, 1],
            "side": ["o", "d"],
            "p1": [1, 2],
            "p2": [2, 3],
            "p3": [3, 4],
            "p4": [4, 5],
            "p5": [5, 6],
            "weight": [10.0, 7.0],
        }
    )
    unit = ex.team_units(1, grp, known={1, 2, 3, 4, 5, 6})
    assert unit["players"] == [1, 2, 3, 4, 5, 6]
    assert unit["o"] == {"fives": [[0, 1, 2, 3, 4]], "weights": [10.0]}
    assert unit["d"] == {"fives": [[1, 2, 3, 4, 5]], "weights": [7.0]}


def test_each_team_carries_its_own_pace() -> None:
    shares = pd.concat([_shares(FOUR_SHARES), _shares(FOUR_SHARES).assign(team_id=2)])
    team_info = pd.DataFrame({"team_id": [1, 2], "abbr": ["AAA", "BBB"], "name": ["A B", "C D"]})
    out = ex.team_records(team_info, shares, {1: 98.5, 2: 101.25}, known={1, 2, 3, 4})
    assert {t["abbr"]: t["pace"] for t in out} == {"AAA": 98.5, "BBB": 101.25}


def test_simulator_usage_missing_is_the_sampled_share_not_the_actual_one() -> None:
    summary = {"missing_usage_possession_share": {"sampled": 0.07, "actual": 0.02}}
    assert ex.simulator_usage_missing(summary) == pytest.approx(0.07)


@pytest.mark.parametrize(
    ("verdict", "expected"), [("tie", "sampled_ok"), ("worse", "sampled_worse")]
)
def test_lineup_check_verdict_follows_the_saved_word(verdict: str, expected: str) -> None:
    sim_doc = {"pi": [0.1, 0.2], "n_sims": 1000, "seed": 42}
    summary = {
        "sampled_check": {"verdict_two_team": verdict, "difference": -0.5, "z_two_team": -2.5},
        "baselines": {"r1": {"both": {"n": 60}}},
    }
    lineup = ex.sim_payload(sim_doc, summary)["lineupCheck"]
    assert lineup["verdict"] == expected
    assert lineup["z"] == pytest.approx(-2.5)
    assert lineup["n"] == 60


def _era_stat_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "stat": "pts",
                "n_players": 10,
                "n": 50,
                "rmse_regression": 1.0,
                "rmse_rank": 1.5,
                "rmse_pace": 1.2,
                "rmse_raw": 2.0,
                "z_rank": 2.5,
                "z_pace": 0.5,
                "z_raw": 3.0,
                "verdict_rank": "beats",
                "verdict_pace": "ties",
                "verdict_raw": "beats",
            }
        ]
    )


def test_era_rows_name_each_baseline_with_its_own_score_and_text() -> None:
    rows = {s["key"]: s for s in ex.era_statements(_era_stat_frame())}
    expected = {"rank": ("Rank matching", 1.5), "pace": ("Pace adjustment", 1.2)}
    expected["raw"] = ("No change", 2.0)
    for tag, (text, score) in expected.items():
        row = rows[f"era-pts-{tag}"]
        assert row["baseline"] == text
        assert row["baselineScore"] == pytest.approx(score)
        assert row["modelScore"] == pytest.approx(1.0)


def test_three_rows_name_carry_over_and_no_prior_with_their_own_scores() -> None:
    three = pd.Series(
        {
            "mse_model": 0.010,
            "mse_b1": 0.012,
            "mse_ablation": 0.015,
            "z_b1": 2.5,
            "z_ablation": 0.4,
            "n_players": 30,
            "n_pairs": 40,
        }
    )
    rows = {s["key"]: s for s in ex.three_statements(three)}
    assert rows["three-carry-over"]["baselineScore"] == pytest.approx(0.012)
    assert rows["three-carry-over"]["z"] == pytest.approx(2.5)
    assert rows["three-no-prior"]["baselineScore"] == pytest.approx(0.015)
    assert rows["three-no-prior"]["z"] == pytest.approx(0.4)
    assert rows["three-no-prior"]["baseline"] == "Same model without free throws"


def _fit_pooled() -> pd.DataFrame:
    base = {
        "stat": "pooled",
        "target_season": "both",
        "n_players": 50,
        "n": 900,
        "se_dev_diff": 0.1,
    }
    return pd.DataFrame(
        [
            {**base, "predictor": "model", "mean_dev": 1.0, "dev_diff_vs_model": np.nan},
            {**base, "predictor": "ablation", "mean_dev": 1.5, "dev_diff_vs_model": 0.5},
            {**base, "predictor": "B1", "mean_dev": 1.2, "dev_diff_vs_model": 0.2},
            {**base, "predictor": "B2", "mean_dev": 1.1, "dev_diff_vs_model": 0.1},
        ]
    )


def test_fit_rows_each_read_their_own_predictor_score_and_text() -> None:
    rows = {
        s["key"]: s for s in ex.fit_statements(_fit_pooled(), ["2024-25", "2025-26"], "2023-24")
    }
    style = rows["system-fit-style"]
    assert style["baseline"] == "The same model without team style"
    assert style["baselineScore"] == pytest.approx(1.5)
    last = rows["system-fit-last-season"]
    assert last["baselineScore"] == pytest.approx(1.2)
    assert last["z"] == pytest.approx(2.0)
    pace = rows["system-fit-pace"]
    assert pace["baseline"] == "The 2023-24 rates with a pace adjustment"
    assert pace["baselineScore"] == pytest.approx(1.1)
    assert pace["z"] == pytest.approx(1.0)


def test_run_refuses_a_mismatched_fit_before_it_writes_anything(tmp_path: Path) -> None:
    """run() checks that the saved files are one fit before it uses the ratings or writes. Here
    ratings.json's lam differs from range.json's lambda. The small ratings.json has no level, so
    with the check deleted, or moved to any later place, run() stops where it builds the ratings,
    on KeyError 'level', and the ValueError expected below never comes. It never gets as far as
    the main folder, which is absent, or the database, which is an empty file."""
    range_doc, ratings_doc = _fit_docs()
    range_doc["shrink"] = {"factor": 0.8, "lo": 0.5, "hi": 1.0}
    ratings_doc["lam"] = 9.0
    table, players, draws_o, draws_d = _fit_arrays()
    app = tmp_path / "app"
    (app / "models" / "app").mkdir(parents=True)
    (app / "outputs" / "app").mkdir(parents=True)
    (app / "outputs" / "app_lineups" / "scaled").mkdir(parents=True)
    (app / ex.RANGE_FILE).write_text(json.dumps(range_doc))
    (app / ex.RATINGS_FILE).write_text(json.dumps(ratings_doc))
    (app / ex.SCALED_SUMMARY).write_text(json.dumps({"factor": 0.8}))
    table.to_parquet(app / "outputs" / "app" / "ratings.parquet")
    np.savez(
        app / "outputs" / "app" / "draws.npz", players=players, draws_o=draws_o, draws_d=draws_d
    )
    db = tmp_path / "simnba.duckdb"
    db.write_bytes(b"")
    out = tmp_path / "out"
    args = SimpleNamespace(
        db=db,
        main=tmp_path / "main",
        app=app,
        out=out,
        current_db=tmp_path / "current.duckdb",
        season_model=tmp_path / "season.json",
        as_of="2026-12-26",
    )
    with pytest.raises(ValueError, match="lambda"):
        ex.run(args)
    assert not out.exists()


# ---------------------------------------------------------------- fields the review found untested


def _roster_db(rows: list[tuple[int, str, str, str]]) -> duckdb.DuckDBPyConnection:
    """An in-memory game of the roster table: player_id, player, position, season."""
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_commonteamroster__commonteamroster "
        "(player_id BIGINT, player VARCHAR, position VARCHAR, season VARCHAR)"
    )
    con.executemany("INSERT INTO raw_commonteamroster__commonteamroster VALUES (?, ?, ?, ?)", rows)
    return con


def test_roster_position_and_season_come_from_the_latest_roster_season() -> None:
    con = _roster_db([(1, "Ann Lee", "G", "2023-24"), (1, "Ann Lee", "F", "2025-26")])
    try:
        row = ex.roster_latest(con, "2025-26").iloc[0]
    finally:
        con.close()
    assert (row["pos"], row["season"]) == ("F", "2025-26")


def test_last_season_with_minutes_is_the_latest_one_in_the_game_logs() -> None:
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE raw_leaguegamelog__p (player_id BIGINT, season VARCHAR, min DOUBLE)")
    con.executemany(
        "INSERT INTO raw_leaguegamelog__p VALUES (?, ?, ?)",
        [
            (7, "2023-24", 20.0),
            (7, "2024-25", 10.0),
            (7, "2025-26", 0.0),  # no minutes: does not count as a season with minutes
            (8, "2025-26", 12.0),
            (9, "2025-26", 0.0),  # never played in the window: absent, not 0
        ],
    )
    try:
        last = ex.last_minutes_season(con, "2025-26")
    finally:
        con.close()
    assert last == {7: "2024-25", 8: "2025-26"}


def test_field_team_names_are_the_names_of_the_season_each_row_is_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_leaguegamelog__t "
        "(season VARCHAR, team_id BIGINT, team_abbreviation VARCHAR, team_name VARCHAR)"
    )
    con.executemany(
        "INSERT INTO raw_leaguegamelog__t VALUES (?, ?, ?, ?)",
        [("2023-24", 1, "OLD", "Old Name"), ("2025-26", 1, "NEW", "New Name")],
    )
    monkeypatch.setattr(ex, "read_stints", lambda processed, season: season)
    monkeypatch.setattr(
        ex,
        "team_ratings",
        lambda season: pd.DataFrame([{"team_id": 1, "ortg": 110.0, "drtg": 105.0, "net": 5.0}]),
    )
    try:
        rows = ex.field_seasons(con, Path("unused"), ["2023-24"])
    finally:
        con.close()
    assert [(r["season"], r["abbr"], r["name"]) for r in rows] == [("2023-24", "OLD", "Old Name")]


def test_no_noise_sd_is_taken_from_the_miss_sd_of_the_range_file() -> None:
    scaled = SimpleNamespace(
        level=1.0,
        home=0.5,
        obar=110.0,
        dbar=110.0,
        draws_obar=[110.0],
        draws_dbar=[110.0],
    )
    sds = {"ortg": 2.1, "drtg": 2.2, "net": 2.3}
    range_doc = {
        "miss_sd": sds,
        "change": {r: {"sd": 3.0 + i} for i, r in enumerate(("ortg", "drtg", "net"))},
    }
    projection_doc = {"noise_sd": {"ortg": 1.1, "drtg": 1.2, "net": 1.3}}
    curve_doc = {
        "basis": "spline",
        "center": 0.2,
        "scale": 0.1,
        "knots": [-1.0, 0.0, 1.0],
        "coef": [0.0, 0.1, 0.2],
    }
    league = ex.league_payload(scaled, {}, range_doc, projection_doc, curve_doc, 100.0)
    assert league["noiseSd"] == {"ortg": 1.1, "drtg": 1.2, "net": 1.3}
    assert league["missSd"] == sds


def test_team_minutes_are_48_times_the_mean_of_offence_and_defence_shares() -> None:
    """Offence and defence shares differ here, so the minutes must average the two: offence
    alone would give 72 and 24 minutes where the mean gives 48 each."""
    share_o = np.array([1.5, 1.5, 1.0, 0.5, 0.5, 0.0])
    share_d = np.array([0.5, 0.5, 1.0, 1.5, 1.5, 0.0])
    minutes = ex.team_minutes(share_o, share_d)
    assert minutes.tolist() == [48.0, 48.0, 48.0, 48.0, 48.0, 0.0]


def test_offence_check_weights_each_player_by_his_offence_possessions() -> None:
    """A draw shift for one player moves the draw means by his share of the weights. Here he
    has a tiny share of offence possessions and a large share of defence ones, so weighting
    offence by defence possessions moves the draw means out of reach of the point mean and
    refuses a consistent fit. (Shifts that are the same for every player cannot tell the two
    apart, since the check weights both sides alike.)
    """
    range_doc, ratings_doc = _fit_docs()
    table, players, draws_o, draws_d = _fit_arrays()
    table["poss_o"] = [100.0, 1.0, 100.0]
    table["poss_d"] = [100.0, 300.0, 100.0]
    draws_o = draws_o.copy()
    draws_o[:, 1] += 1.0
    ex.check_saved_files_fit(range_doc, ratings_doc, table, players, draws_o, draws_d)


def _shrink_range_doc(before: float, after: float, teams: int) -> dict[str, Any]:
    """A range.json with the shrink block and one held-out net row before and after the pull."""

    def row(rmse: float) -> dict[str, Any]:
        return {
            "predictor": "model",
            "rating": "net",
            "target_season": "both",
            "rmse": rmse,
            "n": 60,
            "z": 1.0,
        }

    return {
        "origins": BACKTEST_ORIGINS,
        "shrink": {"factor": 0.8, "lo": 0.5, "hi": 1.0, "teams": teams},
        "heldout_validation": {"before": [row(before)], "after": [row(after)]},
        "seasons": {"learning": ["2023-24"], "heldout": ["2024-25", "2025-26"]},
    }


def test_shrink_block_gives_the_held_out_error_before_and_after_the_pull() -> None:
    block = ex.shrink_block(_shrink_range_doc(3.5, 3.2, 30))
    assert block["heldout"] == {"before": 3.5, "after": 3.2, "n": 60}
    # 13 back-test origins times 30 teams: the team-seasons behind the learned shrink.
    assert block["n"] == 390


def test_meta_provenance_and_test_seasons_come_from_their_own_saved_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(ex, "coverage_block", lambda range_doc, summary: {})
    range_doc = _shrink_range_doc(3.5, 3.2, 30)
    summary = {"missing_usage_possession_share": {"sampled": 0.0}}
    ratings_doc = {
        "train_seasons": ["2023-24"],
        "tiers": ["pbp", "rotation"],
        "seed": 42,
        "git_commit": "ratings-commit",
        "lam": 2.5,
        "B": 4,
        "heldout_included": True,
    }
    projection_doc = {
        "train_seasons": ["2023-24"],
        "tiers": ["box"],
        "seed": 1,
        "git_commit": "projection-commit",
    }
    sim_doc = {"train_seasons": ["2023-24"], "tiers": ["box"], "seed": 2, "git_commit": "sim"}
    era_env = {"1979-80": dict.fromkeys(ex.ERA_ENV), "1980-81": dict.fromkeys(ex.ERA_ENV, 1.0)}
    era_env["1981-82"] = dict.fromkeys(ex.ERA_ENV, 1.0)
    era_doc = {
        "train_seasons": ["1979-80", "1980-81", "1981-82"],
        "league_env": era_env,
        "tiers": ["box"],
        "seed": 3,
        "git_commit": "era-commit",
    }
    factors_doc = {
        "train_seasons": ["1985-86", "2023-24"],
        "tiers": ["box", "shot zones"],
        "seed": 4,
        "git_commit": "fit-commit",
    }

    def meta(held: bool) -> dict[str, Any]:
        return ex.meta_payload(
            range_doc=range_doc,
            ratings_doc={**ratings_doc, "heldout_included": held},
            summary=summary,
            projection_doc=projection_doc,
            sim_doc=sim_doc,
            era_doc=era_doc,
            factors_doc=factors_doc,
            tests=[],
            style={},
            draws_info={},
        )

    out = meta(True)
    assert out["ratings"]["includesHeldout"] is True
    assert out["ratings"]["testedThrough"] == "2023-24"
    assert meta(False)["ratings"]["includesHeldout"] is False
    assert out["provenance"]["projection"]["gitCommit"] == "projection-commit"
    assert out["provenance"]["projection"]["tiers"] == ["box"]
    assert out["provenance"]["fit"]["gitCommit"] == "fit-commit"
    assert out["provenance"]["fit"]["tiers"] == ["box", "shot zones"]
    assert out["provenance"]["era"]["trainSeasons"] == ["1980-81", "1981-82"]


def test_meta_reads_each_model_from_its_own_file_and_names_the_saved_last_training_season(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The wiring from the saved files to meta.json, on small files that all differ: each tool's
    provenance is its own model's, the fit's tiers are translated, and the test statements get
    the last training season of the fit, not a held-out one."""
    given: dict[str, Any] = {}
    signature = inspect.signature(ex.build_tests)

    def record_inputs(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        given.update(signature.bind(*args, **kwargs).arguments)
        return []

    monkeypatch.setattr(ex, "build_tests", record_inputs)
    monkeypatch.setattr(ex, "coverage_block", lambda range_doc, summary: {})

    def model(name: str, tiers: list[str], first: str) -> dict[str, Any]:
        seasons = [first, "2023-24"]
        return {"train_seasons": seasons, "tiers": tiers, "seed": 42, "git_commit": name}

    main, app = tmp_path / "main", tmp_path / "app"
    env = {s: dict.fromkeys(ex.ERA_ENV, 1.0) for s in ("1980-81", "2023-24")}
    factors_doc = model("fit", ["box", "phase2_roles", "box_style_axes"], "1985-86")
    documents = {
        app / ex.RANGE_FILE: _shrink_range_doc(3.5, 3.2, 30),
        app / ex.RATINGS_FILE: model("ratings", ["pbp", "rotation"], "2007-08")
        | {"train_seasons": ["2007-08", LATEST], "lam": 2.5, "B": 4, "heldout_included": True},
        app / ex.SCALED_SUMMARY: {"missing_usage_possession_share": {"sampled": 0.03}},
        main / ex.PHASE4_MODEL: model("projection", ["pbp"], "2008-09"),
        main / ex.SIM_MODEL: model("simulator", ["pbp", "box"], "2009-10"),
        main / ex.ERA_MODEL: model("era", ["box"], "1980-81") | {"league_env": env},
        main / ex.PHASE3_SUMMARY: {
            "heldout_seasons": HELD_SEASONS,
            "parts": {
                "factors": factors_doc,
                "usage": {"validation_pair": ["2022-23", "2023-24"]},
            },
        },
        main / ex.PHASE4_SUMMARY: {"gate": {"style_used": False}},
    }
    for path, document in documents.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(document))
    row = {"season": "2024-25", "team_id": 1}
    frames = {
        main / "outputs/era_regression/summary.parquet": pd.DataFrame({"stat": ["pts"]}),
        main / "outputs/phase5/three_summary.parquet": pd.DataFrame({"mse_model": [0.5]}),
        main / "outputs/phase3/usage_validation.parquet": pd.DataFrame({"model": ["carry_over"]}),
        main / "outputs/phase3/factor_validation.parquet": _fit_pooled(),
        main / ex.PHASE4_PROJECTION: pd.DataFrame([row | {"net_hat": 1.0, "net_actual": 2.0}]),
        app / ex.RANGE_ROWS: pd.DataFrame(
            [row | {"stage": "heldout", "proj_net": 0.5, "actual_net": 2.0}]
        ),
    }
    for path, frame in frames.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_parquet(path)

    meta = ex.meta_from_saved(main, app, {"file": "draws.bin"})
    provenance = meta["provenance"]
    assert {tool: p["gitCommit"] for tool, p in provenance.items()} == {
        "projection": "projection",
        "simulator": "simulator",
        "era": "era",
        "fit": "fit",
    }
    assert {tool: p["trainSeasons"][0] for tool, p in provenance.items()} == {
        "projection": "2008-09",
        "simulator": "2009-10",
        "era": "1980-81",
        "fit": "1985-86",
    }
    assert provenance["fit"]["tiers"] == ["box", "shot zones", "tracking", "play types"]
    assert meta["ratings"]["gitCommit"] == "ratings"
    assert meta["ratings"]["trainSeasons"] == ["2007-08", LATEST]
    assert meta["ratings"]["testedThrough"] == "2023-24"  # not the last season of the ratings
    assert meta["drawsFile"] == {"file": "draws.bin"}
    assert given["train_last"] == "2023-24"
    assert given["pair"] == ["2022-23", "2023-24"]
    assert given["scaled_rows"]["proj_net"].tolist() == [0.5]
    assert given["unscaled_rows"]["net_hat"].tolist() == [1.0]


@real
def test_real_team_names_are_the_latest_season_game_log_names(real_export: Path) -> None:
    """Each team's abbreviation and full name in teams.json are the game logs' 2025-26 names,
    compared with the source directly rather than through the exporter's own helpers."""
    assert REAL_MAIN is not None
    teams = json.loads((real_export / "teams.json").read_text())["teams"]
    con = duckdb.connect(str(Path(REAL_MAIN) / "data" / "simnba.duckdb"), read_only=True)
    try:
        rows = con.execute(
            "SELECT DISTINCT team_id, team_abbreviation, team_name FROM raw_leaguegamelog__t "
            "WHERE season = '2025-26'"
        ).fetchall()
    finally:
        con.close()
    expected = {int(tid): (str(abbr), str(name)) for tid, abbr, name in rows}
    got = {t["id"]: (t["abbr"], f"{t['city']} {t['name']}") for t in teams}
    assert got == expected


@real
def test_real_last_season_is_never_earlier_than_the_last_season_with_minutes(
    real_export: Path,
) -> None:
    """No player's lastSeason is earlier than his last game-log season with minutes up to
    2025-26; the export may only add a later on-court season, never drop one."""
    assert REAL_MAIN is not None
    players = json.loads((real_export / "players.json").read_text())["players"]
    con = duckdb.connect(str(Path(REAL_MAIN) / "data" / "simnba.duckdb"), read_only=True)
    try:
        rows = con.execute(
            "SELECT player_id, MAX(season) FROM raw_leaguegamelog__p "
            "WHERE min > 0 AND season <= '2025-26' GROUP BY player_id"
        ).fetchall()
    finally:
        con.close()
    last = {int(pid): str(season) for pid, season in rows}
    behind = [p["id"] for p in players if p["id"] in last and p["lastSeason"] < last[p["id"]]]
    assert behind == []


# ---------------------------------------------------------------- contract version 4: 2026-27


def test_contract_is_version_four_with_2026_27_rosters_and_2025_26_ratings() -> None:
    assert ex.CONTRACT_VERSION == 4
    assert ex.ROSTER_SEASON == "2026-27"
    assert ex.LATEST_SEASON == "2025-26"


def test_current_roster_takes_the_newer_name_and_team_and_adds_new_players_after_the_rows() -> None:
    rated = pd.DataFrame(
        {"player_id": [1], "o": [0.5], "d": [-0.25], "poss": [900.0], "drawn": [True]}
    )
    roster = pd.DataFrame(
        {
            "player_id": [1, 2],
            "name": ["Old One", "Old Two"],
            "pos": ["G", "F"],
            "season": ["2024-25", LATEST],
        }
    )
    current = pd.DataFrame(
        {
            "player_id": [1, 3, 4],
            "name": ["New One", "New Three", "New Four"],
            "pos": ["C", "G", None],
        }
    )
    # Player 4 is on the 2026-27 roster with no minutes in any season: he is not added.
    last = {1: LATEST, 2: LATEST, 3: "2026-27"}
    usage = pd.DataFrame({"player_id": [], "usg": [], "shot": []})
    players = ex.player_records(
        rated,
        roster,
        {},
        last,
        usage,
        {1: [30], 3: [30], 4: [30]},
        current=current,
        season_players={1: [10]},
    )
    assert [p["id"] for p in players] == [1, 2, 3]
    by_id = {p["id"]: p for p in players}
    assert by_id[1]["name"] == "New One" and by_id[1]["pos"] == "C"
    assert by_id[1]["teams"] == [30] and by_id[1]["draw"] == 0
    assert by_id[2]["teams"] == [] and by_id[2]["name"] == "Old Two"
    assert by_id[3]["lastSeason"] == "2026-27" and by_id[3]["teams"] == [30]
    assert by_id[3]["draw"] is None and by_id[3]["o"] is None and by_id[3]["poss"] is None


def test_a_2025_26_player_missing_from_players_json_is_still_refused() -> None:
    rated = pd.DataFrame({"player_id": [], "o": [], "d": [], "poss": [], "drawn": []})
    roster = pd.DataFrame({"player_id": [], "name": [], "pos": [], "season": []})
    current = pd.DataFrame({"player_id": [], "name": [], "pos": []})
    usage = pd.DataFrame({"player_id": [], "usg": [], "shot": []})
    with pytest.raises(ValueError, match="99"):
        ex.player_records(
            rated,
            roster,
            {},
            {},
            usage,
            {},
            current=current,
            season_players={99: [10]},
        )


def test_player_with_2026_27_minutes_on_no_roster_is_named_and_left_out() -> None:
    assert ex.minutes_only_players({1: 10.0, 2: 5.0, 3: 7.0}, {1}, {2}) == [3]


def test_roster_date_must_be_an_iso_date() -> None:
    last, today = date(2026, 12, 25), date(2026, 12, 26)
    assert ex.checked_as_of("2026-12-26", last_played=last, today=today) == "2026-12-26"
    for bad in ["26/12/2026", "2026-12-26 ", "2026-02-30"]:
        with pytest.raises(ValueError):
            ex.checked_as_of(bad, last_played=last, today=today)


def test_roster_date_must_not_be_before_the_last_played_game_or_after_today() -> None:
    last, today = date(2026, 12, 25), date(2026, 12, 26)
    with pytest.raises(ValueError, match="before the last played"):
        ex.checked_as_of("2026-12-24", last_played=last, today=today)
    with pytest.raises(ValueError, match="after today"):
        ex.checked_as_of("2026-12-27", last_played=last, today=today)
    assert ex.checked_as_of("2026-12-25", last_played=last, today=today) == "2026-12-25"


def test_each_rostered_player_has_his_current_team_as_his_only_team() -> None:
    roster = pd.DataFrame({"player_id": [5, 6], "team_id": [10, 20]})
    assert ex.current_teams_by_player(roster) == {5: [10], 6: [20]}


def test_team_names_split_into_city_and_nickname_for_the_2026_27_teams() -> None:
    info = pd.DataFrame(
        {
            "team_id": [1, 2],
            "abbr": ["POR", "OKC"],
            "name": ["Portland Trail Blazers", "Oklahoma City Thunder"],
        }
    )
    out = ex.split_names(info)
    assert out["city"].tolist() == ["Portland", "Oklahoma City"]
    assert out["name"].tolist() == ["Trail Blazers", "Thunder"]


def test_player_on_a_roster_but_not_listed_with_that_team_is_refused() -> None:
    players = [{"id": 1, "teams": []}]
    teams = [{"id": 10, "roster": [{"playerId": 1, "minutes": 48.0}]}]
    roster_pairs = pd.DataFrame({"player_id": [1], "team_id": [10]})
    with pytest.raises(ValueError, match="not in his team list"):
        ex.check_player_teams(players, teams, roster_pairs)


def test_a_roster_player_with_no_minutes_is_named_once_when_on_two_rosters(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rated = pd.DataFrame({"player_id": [], "o": [], "d": [], "poss": [], "drawn": []})
    roster = pd.DataFrame(
        {"player_id": [7], "name": ["Never Played"], "pos": ["G"], "season": [LATEST]}
    )
    current = pd.DataFrame({"player_id": [7], "name": ["Never Played"], "pos": ["G"]})
    usage = pd.DataFrame({"player_id": [], "usg": [], "shot": []})
    players = ex.player_records(rated, roster, {}, {}, usage, {}, current=current)
    assert players == []
    assert capsys.readouterr().out.count("Never Played (7)") == 1


# ---------------------------------------------------------- one past season, from a small database

BOS, MIL, LAL, DAL = 1610612738, 1610612749, 1610612747, 1610612742
SEASON_LINEUPS = {
    BOS: [1, 2, 3, 4, 5],
    MIL: [11, 12, 13, 14, 15],
    LAL: [21, 22, 23, 24, 25],
    DAL: [31, 32, 33, 34, 35],
}


def _past_season_db() -> duckdb.DuckDBPyConnection:
    """2024-25 in memory: four teams and four games, two of them on 2025-01-01, one neutral game
    with its schedule row, and a preseason game (season id 12024) that must not count."""
    con = duckdb.connect(":memory:")
    con.execute(
        "CREATE TABLE raw_leaguegamelog__t (season VARCHAR, season_id VARCHAR, team_id BIGINT, "
        "team_abbreviation VARCHAR, team_name VARCHAR, game_id VARCHAR, game_date VARCHAR, "
        'matchup VARCHAR, wl VARCHAR, "min" DOUBLE)'
    )
    games = [
        # game, date, season id, home team, away team, home abbr, away abbr, wl home, wl away
        ("0022400001", "2025-01-01", "22024", BOS, MIL, "BOS", "MIL", "W", "L"),
        ("0022400004", "2025-01-01", "22024", MIL, DAL, "MIL", "DAL", "W", "L"),
        ("0022400002", "2025-01-03", "22024", LAL, DAL, "LAL", "DAL", "W", "L"),
        ("0022400003", "2025-01-05", "22024", BOS, LAL, "BOS", "LAL", "W", "L"),  # neutral
        ("0012400001", "2024-10-05", "12024", BOS, MIL, "BOS", "MIL", "W", "L"),  # preseason
    ]
    names = {
        BOS: "Boston Celtics",
        MIL: "Milwaukee Bucks",
        LAL: "Los Angeles Lakers",
        DAL: "Dallas Mavericks",
    }
    for game_id, date_, sid, home, away, h_abbr, a_abbr, h_wl, a_wl in games:
        neutral = game_id == "0022400003"
        rows = [
            (home, h_abbr, f"{h_abbr} @ {a_abbr}" if neutral else f"{h_abbr} vs. {a_abbr}", h_wl),
            (away, a_abbr, f"{a_abbr} @ {h_abbr}", a_wl),
        ]
        for team, abbr, matchup, wl in rows:
            con.execute(
                "INSERT INTO raw_leaguegamelog__t VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 240.0)",
                ["2024-25", sid, team, abbr, names[team], game_id, date_, matchup, wl],
            )
    con.execute(
        "CREATE TABLE raw_scheduleleaguev2__seasongames (game_id VARCHAR, season VARCHAR, "
        "home_team__team_id BIGINT, away_team__team_id BIGINT)"
    )
    con.execute(
        "INSERT INTO raw_scheduleleaguev2__seasongames VALUES ('0022400003', '2024-25', ?, ?)",
        [BOS, LAL],
    )
    return con


def _past_season_stints() -> pd.DataFrame:
    """One stint per game, five players a side. Possessions per side: A 100, D 104, B 96, C 100."""
    plan = [
        ("0022400001", BOS, MIL, 100.0),
        ("0022400004", MIL, DAL, 104.0),
        ("0022400002", LAL, DAL, 96.0),
        ("0022400003", BOS, LAL, 100.0),
    ]
    rows = []
    for game_id, home, away, poss in plan:
        row: dict[str, Any] = {
            "season": "2024-25",
            "game_id": game_id,
            "home_team_id": home,
            "away_team_id": away,
            "home_pts": 100.0,
            "away_pts": 98.0,
            "home_poss": poss,
            "away_poss": poss,
        }
        for i, pid in enumerate(SEASON_LINEUPS[home], 1):
            row[f"home_p{i}"] = pid
        for i, pid in enumerate(SEASON_LINEUPS[away], 1):
            row[f"away_p{i}"] = pid
        rows.append(row)
    return pd.DataFrame(rows)


def test_past_season_file_has_names_conferences_records_pace_and_games_in_date_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    con = _past_season_db()
    monkeypatch.setattr(ex, "read_stints", lambda processed, season: _past_season_stints())
    known = {pid for lineup in SEASON_LINEUPS.values() for pid in lineup}
    doc = ex.past_season_doc(con, Path("unused"), "2024-25", known)
    con.close()
    by_id = {t["id"]: t for t in doc["teams"]}
    # Team order is by abbreviation: BOS, DAL, LAL, MIL.
    assert [t["abbr"] for t in doc["teams"]] == ["BOS", "DAL", "LAL", "MIL"]
    # Pace is possessions a game from the stints: BOS (100, 100), MIL (100, 104), DAL (104, 96).
    assert by_id[BOS]["pace"] == pytest.approx(100.0)
    assert by_id[MIL]["pace"] == pytest.approx(102.0)
    assert by_id[DAL]["pace"] == pytest.approx(100.0)
    assert by_id[LAL]["pace"] == pytest.approx(98.0)
    # Wins and losses from the game log: Boston 2-0, Milwaukee 1-1, Dallas 0-2, Lakers 1-1.
    assert by_id[BOS]["record"] == {"w": 2, "l": 0}
    assert by_id[DAL]["record"] == {"w": 0, "l": 2}
    assert by_id[MIL]["record"] == {"w": 1, "l": 1}
    assert by_id[LAL]["record"] == {"w": 1, "l": 1}
    # Conferences: Boston and Milwaukee East, Dallas and the Lakers West.
    assert by_id[MIL]["conf"] == "East" and by_id[DAL]["conf"] == "West"
    assert by_id[BOS]["conf"] == "East" and by_id[LAL]["conf"] == "West"
    # Games as [home, away] positions: A and D (both 2025-01-01, by game id), B, then C (neutral,
    # home from the schedule table). The preseason game is not listed.
    assert doc["games"] == [[0, 3], [3, 1], [2, 1], [0, 2]]


# ---------------------------------------------------------------- real data: the season files


@real
def test_real_past_season_files_have_the_game_log_records_and_home_sides(real_export: Path) -> None:
    """Each team's wins and losses, and each game's home side, against the game log. A neutral
    game has no 'vs.' row, so its home side comes from the schedule table."""
    main, _ = _real_inputs()
    con = duckdb.connect(str(main / "data" / "simnba.duckdb"), read_only=True)
    try:
        rows = con.execute(
            "SELECT season, game_id, team_id, matchup, wl FROM raw_leaguegamelog__t "
            "WHERE season BETWEEN '1996-97' AND '2025-26' "
            "AND season_id = '2' || substr(season, 1, 4) AND \"min\" > 0 AND wl IS NOT NULL"
        ).fetchall()
        schedule = {
            (str(season), str(game_id)): (int(home), int(away))
            for season, game_id, home, away in con.execute(
                "SELECT season, game_id, home_team__team_id, away_team__team_id "
                "FROM raw_scheduleleaguev2__seasongames "
                "WHERE season BETWEEN '1996-97' AND '2025-26'"
            ).fetchall()
        }
    finally:
        con.close()
    by_season: dict[str, dict[str, list[tuple[int, str, str]]]] = {}
    for season, game_id, team_id, matchup, wl in rows:
        by_season.setdefault(str(season), {}).setdefault(str(game_id), []).append(
            (int(team_id), str(matchup), str(wl))
        )
    assert sorted(by_season) == sorted(_season_names())
    for season, games in by_season.items():
        doc = _json(real_export / "seasons" / f"{season}.json")
        ids = [int(t["id"]) for t in doc["teams"]]
        wins = {tid: [0, 0] for tid in ids}
        pairs = []
        for game_id, sides in games.items():
            assert len(sides) == 2, (season, game_id)
            for tid, _, wl in sides:
                wins[tid][0 if wl == "W" else 1] += 1
            homes = [tid for tid, matchup, _ in sides if "vs." in matchup]
            if len(homes) == 1:
                home = homes[0]
                away = next(tid for tid, _, _ in sides if tid != home)
            else:
                home, away = schedule[(season, game_id)]
                assert {home, away} == {tid for tid, _, _ in sides}, (season, game_id)
            pairs.append((home, away))
        for team in doc["teams"]:
            won, lost = wins[int(team["id"])]
            assert team["record"] == {"w": won, "l": lost}, (season, team["abbr"])
        file_pairs = [(ids[h], ids[a]) for h, a in doc["games"]]
        assert sorted(file_pairs) == sorted(pairs), season


def _season_names() -> list[str]:
    return [f"{year}-{str(year + 1)[-2:]}" for year in range(1996, 2026)]


@real
def test_real_2026_27_games_are_the_schedule_table_regular_season(real_export: Path) -> None:
    assert REAL_CURRENT_DB is not None
    con = duckdb.connect(REAL_CURRENT_DB, read_only=True)
    try:
        schedule = con.execute(
            "SELECT CAST(home_team__team_id AS BIGINT), CAST(away_team__team_id AS BIGINT) "
            "FROM raw_scheduleleaguev2__seasongames WHERE season = '2026-27' "
            "AND left(game_id, 3) = '002'"
        ).fetchall()
    finally:
        con.close()
    doc = _json(real_export / "seasons" / "2026-27.json")
    ids = [int(t["id"]) for t in doc["teams"]]
    assert len(doc["games"]) == len(schedule) == 1230
    file_pairs = sorted((ids[h], ids[a]) for h, a in doc["games"])
    assert file_pairs == sorted((int(h), int(a)) for h, a in schedule)


@real
def test_real_past_pace_of_every_season_file_is_the_stint_pace(real_export: Path) -> None:
    main, _ = _real_inputs()
    for season in _season_names():
        doc = _json(real_export / "seasons" / f"{season}.json")
        latest = team_ratings(read_stints(main / "data/processed", season)).set_index("team_id")
        for team in doc["teams"]:
            tr = latest.loc[int(team["id"])]
            assert team["pace"] == pytest.approx(float(tr["poss_o"] / tr["games"]), abs=1e-9), (
                season,
                team["abbr"],
            )


@real
def test_real_2026_27_minutes_are_the_season_totals_shared_out(real_export: Path) -> None:
    """Each slot is the team's 240 minutes shared by season minutes, to within one tenth."""
    assert REAL_CURRENT_DB is not None
    con = duckdb.connect(REAL_CURRENT_DB, read_only=True)
    try:
        roster = dict(
            con.execute(
                "SELECT player_id, team_id FROM raw_commonteamroster__commonteamroster "
                "WHERE season = '2026-27'"
            ).fetchall()
        )
        totals = dict(
            con.execute(
                'SELECT player_id, SUM("min") FROM raw_leaguegamelog__p '
                "WHERE season = '2026-27' AND \"min\" > 0 GROUP BY player_id"
            ).fetchall()
        )
    finally:
        con.close()
    teams = _json(real_export / "teams.json")["teams"]
    for team in teams:
        members = [int(p) for p, t in roster.items() if int(t) == int(team["id"])]
        team_total = sum(float(totals.get(p, 0.0)) for p in members)
        for slot in team["roster"]:
            pid = int(slot["playerId"])
            assert pid in members, (team["abbr"], pid)
            exact = 240.0 * float(totals[pid]) / team_total
            assert abs(float(slot["minutes"]) - exact) < 0.1, (team["abbr"], pid)


@real
def test_real_conference_map_matches_the_2018_19_schedule_pattern() -> None:
    main, _ = _real_inputs()
    con = duckdb.connect(str(main / "data" / "simnba.duckdb"), read_only=True)
    try:
        check_conference_pattern(season_pairs(con, "2018-19"))
    finally:
        con.close()


@real
@pytest.mark.parametrize("season", OLD_CONFERENCE_SEASONS)
def test_real_old_season_schedule_matches_the_conference_map(season: str) -> None:
    """Each season 1996-97 to 2006-07 has its schedule rule on the real game log, with the
    29-team or 30-team league and the 82-game or 50-game length the map was checked on."""
    main, _ = _real_inputs()
    con = duckdb.connect(str(main / "data" / "simnba.duckdb"), read_only=True)
    try:
        games = season_pairs(con, season)
    finally:
        con.close()
    teams = sorted({t for game in games for t in game})
    per_team = set(_games_per_team(games).values())
    assert len(per_team) == 1
    assert len(teams) == (29 if season <= "2003-04" else 30)
    games_per_team = per_team.pop()
    assert games_per_team == (50 if season == "1998-99" else 82)
    conf = season_conference_map(season, teams)
    check_past_conference_pattern(games, conf, games_per_team)


def _games_per_team(games: list[tuple[int, int]]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for a, b in games:
        counts[a] = counts.get(a, 0) + 1
        counts[b] = counts.get(b, 0) + 1
    return counts


@real
def test_real_2002_03_fails_when_new_orleans_is_put_in_the_west() -> None:
    main, _ = _real_inputs()
    con = duckdb.connect(str(main / "data" / "simnba.duckdb"), read_only=True)
    try:
        games = season_pairs(con, "2002-03")
    finally:
        con.close()
    teams = sorted({t for game in games for t in game})
    conf = {**season_conference_map("2002-03", teams), 1610612740: "West"}
    with pytest.raises(ValueError, match="across conferences|in one conference"):
        check_past_conference_pattern(games, conf, 82)


@real
def test_real_every_team_moved_to_the_other_conference_fails_its_season() -> None:
    """A single team in the wrong conference breaks the old rule, whichever team it is."""
    main, _ = _real_inputs()
    con = duckdb.connect(str(main / "data" / "simnba.duckdb"), read_only=True)
    try:
        games = season_pairs(con, "1999-00")
    finally:
        con.close()
    teams = sorted({t for game in games for t in game})
    conf = season_conference_map("1999-00", teams)
    for team in teams:
        moved = {**conf, team: "West" if conf[team] == "East" else "East"}
        with pytest.raises(ValueError):
            check_past_conference_pattern(games, moved, 82)
