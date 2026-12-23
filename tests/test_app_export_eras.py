"""Tests for the era files and fit.json exporter (contract version 2).

Every test builds its own small tables; the real-data checks skip unless SIMNBA_MAIN and
SIMNBA_APP name the input folders.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba import app_export_eras as ex
from simnba.era_regression import EraRegression

REAL_MAIN = os.environ.get("SIMNBA_MAIN")
REAL_APP = os.environ.get("SIMNBA_APP")
real = pytest.mark.skipif(
    REAL_MAIN is None or REAL_APP is None, reason="SIMNBA_MAIN/SIMNBA_APP not set"
)


def _env(pace: float | None, ortg: float | None) -> dict[str, float | None]:
    """One season's league environment, in the shape era_regression.json stores it."""
    return {"pace": pace, "ortg": ortg, "fg3_pct": 0.35, "fg3a_share": 0.3, "n_used": 1}


def _box(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """A player_season_box-shaped frame: one row per (season, player) with min_<stat> columns."""
    frame = pd.DataFrame(rows)
    for stat in ex.ERA_STATS:
        if stat not in frame:
            frame[stat] = 0.0
        if f"min_{stat}" not in frame:
            frame[f"min_{stat}"] = 0.0
    return frame


def _row(
    season: str, pid: int, name: str, minutes: float, **stats: tuple[float, float]
) -> dict[str, Any]:
    """A box row; each keyword is stat -> (total, minutes recorded for that stat)."""
    row: dict[str, Any] = {
        "season": season,
        "player_id": pid,
        "player_name": name,
        "minutes": minutes,
    }
    for stat, (total, mins) in stats.items():
        row[stat] = total
        row[f"min_{stat}"] = mins
    return row


def _regression_dict(stat: str) -> dict[str, Any]:
    """Every field EraRegression.from_dict needs, with distinct values so a swap shows."""
    return {
        "stat": stat,
        "shift": 1.5,
        "stretch": 0.75,
        "env_coef": {"pace": 0.1, "ortg": 0.2, "fg3_pct": 0.3, "fg3a_share": 0.4},
        "env_rel_coef": {"pace": 0.5, "ortg": 0.6, "fg3_pct": 0.7, "fg3a_share": 0.8},
        "nuisance": {},
        "lam": "inf",
        "env_mean": {"pace": 96.0, "ortg": 106.0, "fg3_pct": 0.34, "fg3a_share": 0.19},
        "env_sd": {"pace": 4.0, "ortg": 2.8, "fg3_pct": 0.03, "fg3a_share": 0.11},
        "mean_sd": 0.94,
        "intercept": 4.8,
        "slope": 0.67,
        "var_coef": {"const": 2.9, "distance": 5.8, "inv_minutes": 0.78, "rank_sq": 0.014},
        "q_lo": -2.0,
        "q_hi": 2.2,
        "n_pairs": 10,
        "n_cross": 5,
        "n_players": 4,
        "seed": 42,
    }


# ---------------------------------------------------------------- seasons and eras


def test_seasons_without_pace_are_left_out() -> None:
    env = {
        "1979-80": _env(None, None),
        "1980-81": _env(100.0, 105.0),
        "1981-82": _env(101.0, 106.0),
    }
    assert ex.exported_seasons(env) == ["1980-81", "1981-82"]


def test_season_with_missing_ortg_is_left_out() -> None:
    env = {"1980-81": _env(100.0, None), "1981-82": _env(101.0, 106.0)}
    assert ex.exported_seasons(env) == ["1981-82"]


# ---------------------------------------------------------------- season files


def test_traded_player_is_one_row_and_duplicates_are_an_error() -> None:
    # player_season_box already sums a traded player's teams into one (season, player) row.
    box = _box([_row("2010-11", 7, "Trade Man", 2000.0, pts=(1000.0, 2000.0))])
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS))
    assert file["ids"] == [7]
    assert file["names"] == ["Trade Man"]
    duplicated = pd.concat([box, box], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        ex.season_file("2010-11", duplicated, pd.DataFrame(columns=_POSTERIOR_COLUMNS))


def test_stat_not_recorded_for_a_player_is_null_never_zero() -> None:
    box = _box(
        [
            _row("2010-11", 1, "A", 1500.0, pts=(900.0, 1500.0), fg3a=(0.0, 0.0)),
            _row("2010-11", 2, "B", 1200.0, pts=(700.0, 1200.0), fg3a=(120.0, 1200.0)),
        ]
    )
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS))
    assert file["total"]["fg3a"] == [None, 120]
    assert file["minutes"]["fg3a"] == [None, 1200]


def test_stat_nobody_recorded_is_an_absent_key() -> None:
    box = _box([_row("2010-11", 1, "A", 1500.0, pts=(900.0, 1500.0))])
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS))
    assert "stl" not in file["total"]
    assert "stl" not in file["minutes"]
    assert set(file["total"]) == set(file["minutes"]) == {"pts"}


def test_players_without_minutes_are_not_in_the_season_file() -> None:
    box = _box(
        [
            _row("2010-11", 1, "A", 0.0),
            _row("2010-11", 2, "B", 300.0, pts=(200.0, 300.0)),
        ]
    )
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS))
    assert file["ids"] == [2]


def test_totals_are_whole_numbers_and_three_values_come_from_the_posterior() -> None:
    box = _box([_row("2010-11", 3, "C", 900.0, pts=(512.0, 900.0), fg3a=(88.0, 900.0))])
    posterior = pd.DataFrame(
        [{"season": "2010-11", "player_id": 3, "median": 0.3, "lo": 0.2, "hi": 0.4, "fg3a_p": 88.0}]
    )
    file = ex.season_file("2010-11", box, posterior)
    assert file["total"]["pts"] == [512]
    assert isinstance(file["total"]["pts"][0], int)
    assert file["three"] == [{"median": 0.3, "lo": 0.2, "hi": 0.4, "attempts": 88.0}]


def test_three_is_null_without_a_posterior_row() -> None:
    box = _box([_row("2010-11", 3, "C", 900.0, pts=(512.0, 900.0))])
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS))
    assert file["three"] == [None]


def test_players_file_takes_the_latest_name_and_ascending_seasons() -> None:
    files = [
        {"season": "2009-10", "ids": [5], "names": ["Old Name"]},
        {"season": "2010-11", "ids": [5, 6], "names": ["New Name", "Other"]},
    ]
    players = ex.players_file(files, ["2009-10", "2010-11"])
    assert players["players"] == [
        {"id": 5, "name": "New Name", "seasons": [0, 1]},
        {"id": 6, "name": "Other", "seasons": [1]},
    ]


# ---------------------------------------------------------------- three-point distance


def test_three_distance_is_symmetric_with_zero_diagonal() -> None:
    z = pd.DataFrame(
        [[0.0, 1.0], [1.0, -0.5], [2.0, 0.3]],
        index=["1980-81", "1981-82", "1982-83"],
        columns=["a", "b"],
    )
    distance = np.array(ex.three_distance(z, ["1980-81", "1981-82", "1982-83"]))
    assert np.array_equal(distance, distance.T)
    assert np.array_equal(np.diag(distance), np.zeros(3))
    assert distance[0, 1] > 0


# ---------------------------------------------------------------- roles


def test_role_shares_sum_to_one_within_the_loader_tolerance() -> None:
    shares = ex.role_shares([1 / 3, 1 / 3, 1 / 3, 0.0])
    assert abs(sum(shares) - 1.0) <= 1e-6
    assert all(round(s, 5) == s for s in shares)


def test_role_shares_round_to_five_decimals_and_keep_the_order() -> None:
    shares = ex.role_shares([0.123456, 0.2, 0.3, 0.376544])
    assert shares == [0.12346, 0.2, 0.3, 0.37654]


# ---------------------------------------------------------------- fit stats


def test_fit_axis_is_numbered_from_one_in_the_file_and_from_zero_in_the_contract() -> None:
    terms = np.array([[0, 1], [1, 2]], dtype=np.int64)
    beta = np.array([0.1, -0.2])
    draws = np.array([[0.1, -0.2], [0.3, -0.4]])
    payload, dropped = ex.fit_stat_payload("pts", terms, beta, draws, {"o": 2, "d": 2})
    assert payload["terms"] == [{"role": 0, "axis": 0}, {"role": 1, "axis": 1}]
    assert payload["side"] == "o"
    assert dropped == 0


def test_fit_axis_zero_in_the_file_is_an_error() -> None:
    terms = np.array([[0, 0]], dtype=np.int64)
    with pytest.raises(ValueError, match="axis"):
        ex.fit_stat_payload("pts", terms, np.array([0.1]), np.array([[0.1]]), {"o": 2, "d": 2})


def test_nan_draws_are_dropped_and_counted() -> None:
    terms = np.array([[0, 1]], dtype=np.int64)
    draws = np.array([[0.1], [np.nan], [0.3]])
    payload, dropped = ex.fit_stat_payload("pts", terms, np.array([0.2]), draws, {"o": 2, "d": 2})
    assert dropped == 1
    assert payload["draws"] == [[0.1], [0.3]]


def test_defensive_stat_uses_the_defence_side() -> None:
    terms = np.array([[0, 1]], dtype=np.int64)
    payload, _ = ex.fit_stat_payload(
        "stl", terms, np.array([0.2]), np.array([[0.1]]), {"o": 2, "d": 2}
    )
    assert payload["side"] == "d"


# ---------------------------------------------------------------- names and models


def test_csv_name_without_a_short_name_is_an_error() -> None:
    with pytest.raises(ValueError, match="no short name"):
        ex.short_names(["Something new"], ex.ROLE_NAMES)


def test_model_fields_map_to_the_contract_names_in_environment_order() -> None:
    model = EraRegression.from_dict(_regression_dict("pts"))
    payload = ex.model_payload(model)
    assert payload["env"] == [0.1, 0.2, 0.3, 0.4]
    assert payload["envRel"] == [0.5, 0.6, 0.7, 0.8]
    assert payload["envSd"] == [4.0, 2.8, 0.03, 0.11]
    assert payload["variance"] == {
        "const": 2.9,
        "distance": 5.8,
        "invMinutes": 0.78,
        "pointSq": 0.014,
    }
    assert payload["qLo"] == -2.0 and payload["qHi"] == 2.2


# ---------------------------------------------------------------- output


def test_same_payload_gives_the_same_bytes(tmp_path: Path) -> None:
    payload = {"b": [1.5, 2], "a": {"x": None}}
    first = tmp_path / "one"
    second = tmp_path / "two"
    ex.write_outputs(first, [ex.Output("fit.json", payload, 2)])
    ex.write_outputs(second, [ex.Output("fit.json", payload, 2)])
    assert (first / "fit.json").read_bytes() == (second / "fit.json").read_bytes()


def test_nan_is_refused_rather_than_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ex.write_outputs(tmp_path, [ex.Output("fit.json", {"x": float("nan")}, 1)])


def test_missing_input_file_is_named_in_the_error(tmp_path: Path) -> None:
    missing = tmp_path / "models" / "era_regression" / "era_regression.json"
    with pytest.raises(FileNotFoundError, match="era_regression.json"):
        ex.require_input(missing)


# ---------------------------------------------------------------- game logs


def test_team_with_most_minutes_is_the_player_team(tmp_path: Path) -> None:
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE raw_leaguegamelog__p "
        '(season VARCHAR, player_id BIGINT, team_id BIGINT, "min" BIGINT)'
    )
    con.execute(
        "INSERT INTO raw_leaguegamelog__p VALUES "
        "('2025-26', 1, 10, 900), ('2025-26', 1, 20, 1500), "
        "('2025-26', 2, 10, 300), ('2025-26', 2, 20, 300)"
    )
    teams = ex.teams_by_player(con, "2025-26")
    assert teams == {1: 20, 2: None}
    assert 3 not in teams


_POSTERIOR_COLUMNS = ["season", "player_id", "median", "lo", "hi", "fg3a_p"]


# ---------------------------------------------------------------- real data


@real
def test_real_export_has_44_seasons_and_jordan_matches_the_example(tmp_path: Path) -> None:
    assert REAL_MAIN is not None and REAL_APP is not None
    main = Path(REAL_MAIN)
    app = Path(REAL_APP)
    ex.main(
        [
            "--db",
            str(main / "data" / "simnba.duckdb"),
            "--main",
            str(main),
            "--app",
            str(app),
            "--out",
            str(tmp_path),
        ]
    )
    index = json.loads((tmp_path / "eras" / "index.json").read_text(encoding="utf-8"))
    assert len(index["seasons"]) == 44
    example = pd.read_parquet(main / "outputs" / "era_regression" / "example.parquet")
    jordan = example[(example["player_name"] == "Michael Jordan") & (example["stat"] == "pts")]
    season = json.loads((tmp_path / "eras" / "1995-96.json").read_text(encoding="utf-8"))
    idx = season["names"].index("Michael Jordan")
    rate = 36.0 * season["total"]["pts"][idx] / season["minutes"]["pts"][idx]
    assert rate == pytest.approx(float(jordan["source_rate"].iloc[0]), rel=1e-12)
