"""Tests for the team, rating, league, simulator and test-statement exporter (contract v2).

Every test builds small tables by hand, so each expected value can be worked out on paper. The
real-data checks skip unless SIMNBA_MAIN and SIMNBA_APP name the input folders; they read the
source files directly rather than through the exporter's own helpers.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba import app_export as ex
from simnba.app_export_eras import dumps, require_input
from simnba.app_model import AppRatings

LATEST = "2025-26"
HELD_SEASONS = ["2024-25", "2025-26"]
HELD = "Test seasons 2024-25 and 2025-26"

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
    players = ex.player_records(rated, roster, names, last, usage)
    assert [p["id"] for p in players] == [1, 2]
    assert players[0]["draw"] == 0 and players[0]["o"] == 0.5 and players[0]["poss"] == 900.0
    assert players[0]["usg"] == 0.2 and players[0]["shot"] is None  # missing stays null
    assert players[1]["draw"] is None and players[1]["o"] is None and players[1]["poss"] is None
    assert players[1]["name"] == "Unrated Player"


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
    assert first["o"] == pytest.approx(factor * raw, rel=0, abs=1e-12)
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


def test_shrink_count_is_distinct_training_team_seasons_not_backtest_rows() -> None:
    # The shrink is learned from 25 origin-target pairs of 30 teams (750 rows), but those rows are
    # 13 distinct target seasons of 30 teams: 390 team-seasons, which is what the site reports.
    assert ex.shrink_team_seasons(teams=30) == 390
    range_doc = {
        "shrink": {"factor": 0.72, "lo": 0.65, "hi": 0.80, "n": 750, "teams": 30},
        "heldout_validation": {
            "before": [_net_row("model", 4.42, 60)],
            "after": [_net_row("model", 4.51, 60)],
        },
    }
    assert ex.shrink_block(range_doc)["n"] == 390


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
    fit = ex.fit_statements(_fit_frame(), HELD_SEASONS)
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
    assert ex.shrink_team_seasons(teams=30) == count == 390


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
        "seasons": {"heldout": HELD_SEASONS},
    }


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
        "The player's own percentage from an earlier era, unchanged"
    )


def test_system_fit_metric_is_the_poisson_deviance_not_a_squared_deviation() -> None:
    fit = ex.fit_statements(_fit_frame(), HELD_SEASONS)
    for row in fit:
        assert row["metric"] == "Average miss score for counts (Poisson deviance), lower is better"


def test_system_fit_target_names_who_was_tested_and_counts_the_saved_players() -> None:
    """The target names the tested players and their count is the saved n_players (123 here,
    not the real 347), so the text cannot drift from the data."""
    fit = ex.fit_statements(_fit_frame(), HELD_SEASONS)
    for row in fit:
        assert row["target"] == (
            "Per-possession stats of players who changed team or head coach: player, team and "
            "stat rates of 123 players"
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


def test_netbefore_says_it_has_no_allowance_and_no_pull_as_first_published() -> None:
    summary = {"coverage": {"scaled_actual": {"both": _cell(19, 20)}}}
    block = ex.coverage_block({"coverage": _coverage_range_doc()}, summary)
    assert block["netBefore"]["what"] == (
        "Team net rating without the error allowance and without the pull toward the average, "
        "as first published"
    )
    assert block["netBefore"]["held"] == 37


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
        "6 team seasons"
    )
    assert train["heldout"] == "Earlier seasons, forward tests 2014-15 to 2016-17"


def test_held_out_text_is_read_from_the_saved_seasons_not_typed() -> None:
    doc = _team_range_doc()
    doc["seasons"] = {"heldout": ["2030-31", "2031-32"]}
    rows = ex.team_statements(doc)
    assert {r["heldout"] for r in rows} == {"Test seasons 2030-31 and 2031-32"}


def test_fit_held_out_text_comes_from_the_seasons_given() -> None:
    rows = ex.fit_statements(_fit_frame(), ["2030-31", "2031-32"])
    assert {r["heldout"] for r in rows} == {"Test seasons 2030-31 and 2031-32"}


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
    rows = {r["id"]: r for r in ex.player_records(rated, roster, names, last, usage)}
    assert rows[2]["draw"] is None
    assert rows[2]["o"] is None and rows[2]["d"] is None
    assert rows[2]["poss"] == pytest.approx(1.0)
    assert [rows[1]["draw"], rows[3]["draw"]] == [0, 1]


def test_draws_skip_unrated_players_and_keep_the_others_in_order() -> None:
    scaled = SimpleNamespace(
        table=pd.DataFrame({"o_rapm": [0.5, 0.0, 0.2], "d_rapm": [0.1, 0.05, 0.3]}),
        draws_o=np.full((4, 3), 0.5),
        draws_d=np.full((4, 3), 0.1),
    )
    drawn = np.array([True, False, True])
    data, error = ex.draws_bytes(cast(Any, scaled), drawn)
    # two drawn players, 4 offence and 4 defence draws each, Int16 (2 bytes) per value
    assert len(data) == 2 * 8 * 2
    assert error < ex.ROUNDING_LIMIT
    decoded = np.frombuffer(data, dtype="<i2").reshape(2, 8)
    assert decoded[0, 0] == round(0.5 / ex.DRAW_SCALE)  # first drawn player: offence draws
    assert decoded[1, 4] == round(0.1 / ex.DRAW_SCALE)  # second drawn player: defence draws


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
    players = ex.player_records(rated, roster, {1: "Played Player"}, {1: LATEST}, usage)
    assert [p["id"] for p in players] == [1]
    assert "Thomas Sorber (1642850)" in capsys.readouterr().out
