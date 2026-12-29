"""Tests for the era files and fit.json exporter (contract version 5).

Every test builds its own small tables, so each expected value can be worked out by hand. The
real-data checks skip unless SIMNBA_MAIN and SIMNBA_APP name the input folders; they read the
source files directly rather than through the exporter's own helpers.
"""

from __future__ import annotations

import json
import math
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

_POSTERIOR_COLUMNS = ["season", "player_id", "median", "lo", "hi", "fg3a_p"]
_ROLE_CSV = [
    "Interior big (roll / cut / putback)",
    "Off-ball wing / spot-up shooter",
    "Frontcourt forward (post-up / hybrid)",
    "Primary ball handler (on-ball creator)",
]
_OFFENCE_CSV = ["Interior & physical (vs perimeter spacing)", "Tempo & ball movement"]
_DEFENCE_CSV = ["Pressure / turnover-forcing defence", "Rim protection & three-point denial"]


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


def _games_for(box: pd.DataFrame, games: int = 30) -> pd.DataFrame:
    """A games_played-shaped frame giving every player in ``box`` the same number of games."""
    return pd.DataFrame({"season": box["season"], "player_id": box["player_id"], "games": games})


def _regression_dict(stat: str) -> dict[str, Any]:
    """Every field EraRegression.from_dict needs, with a different value in each field."""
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


def test_a_gap_inside_the_range_is_an_error_not_a_silent_drop() -> None:
    env = {
        "1979-80": _env(None, None),
        "1980-81": _env(100.0, 105.0),
        "1981-82": _env(101.0, None),
        "1982-83": _env(102.0, 107.0),
    }
    with pytest.raises(ValueError, match="1981-82"):
        ex.exported_seasons(env)


def test_era_runs_advance_the_last_season_of_each_era() -> None:
    eras = pd.DataFrame(
        {
            "season": ["1980-81", "1981-82", "1982-83", "1983-84"],
            "era_id": [1, 1, 2, 2],
        }
    )
    runs = ex.era_runs(eras, ["1980-81", "1981-82", "1982-83", "1983-84"])
    assert runs == [
        {"id": 1, "first": "1980-81", "last": "1981-82", "label": "1980-81 to 1981-82"},
        {"id": 2, "first": "1982-83", "last": "1983-84", "label": "1982-83 to 1983-84"},
    ]


def test_era_runs_refuse_a_season_with_no_era() -> None:
    eras = pd.DataFrame({"season": ["1980-81"], "era_id": [1]})
    with pytest.raises(ValueError, match="1981-82"):
        ex.era_runs(eras, ["1980-81", "1981-82"])


# ---------------------------------------------------------------- season files


def test_traded_player_is_one_row_and_duplicates_are_an_error() -> None:
    # player_season_box already sums a traded player's teams into one (season, player) row.
    box = _box([_row("2010-11", 7, "Trade Man", 2000.0, pts=(1000.0, 2000.0))])
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS), _games_for(box))
    assert file["ids"] == [7]
    assert file["names"] == ["Trade Man"]
    duplicated = pd.concat([box, box], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        ex.season_file(
            "2010-11", duplicated, pd.DataFrame(columns=_POSTERIOR_COLUMNS), _games_for(duplicated)
        )


def test_games_and_game_minutes_follow_ids() -> None:
    box = _box(
        [
            _row("2010-11", 5, "Five", 2420.0, pts=(1956.0, 2420.0)),
            _row("2010-11", 2, "Two", 1200.0, pts=(700.0, 1200.0)),
        ]
    )
    games = pd.DataFrame({"season": ["2010-11", "2010-11"], "player_id": [5, 2], "games": [74, 40]})
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS), games)
    assert file["ids"] == [2, 5]
    assert file["games"] == [40, 74]
    assert file["gameMinutes"] == [1200, 2420]
    assert all(isinstance(g, int) for g in file["games"])


def test_a_player_without_games_is_an_error_naming_season_and_player() -> None:
    box = _box([_row("2010-11", 7, "No Games", 900.0, pts=(500.0, 900.0))])
    games = pd.DataFrame({"season": ["2010-11"], "player_id": [8], "games": [10]})
    with pytest.raises(ValueError, match="2010-11 player 7"):
        ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS), games)


def test_zero_games_is_an_error_naming_season_and_player() -> None:
    box = _box([_row("2010-11", 7, "Zero Games", 900.0, pts=(500.0, 900.0))])
    games = pd.DataFrame({"season": ["2010-11"], "player_id": [7], "games": [0]})
    with pytest.raises(ValueError, match="2010-11 player 7"):
        ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS), games)


def test_stat_not_recorded_for_a_player_is_null_never_zero() -> None:
    box = _box(
        [
            _row("2010-11", 1, "A", 1500.0, pts=(900.0, 1500.0), fg3a=(0.0, 0.0)),
            _row("2010-11", 2, "B", 1200.0, pts=(700.0, 1200.0), fg3a=(120.0, 1200.0)),
        ]
    )
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS), _games_for(box))
    assert file["total"]["fg3a"] == [None, 120]
    assert file["minutes"]["fg3a"] == [None, 1200]


def test_stat_nobody_recorded_is_an_absent_key() -> None:
    box = _box([_row("2010-11", 1, "A", 1500.0, pts=(900.0, 1500.0))])
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS), _games_for(box))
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
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS), _games_for(box))
    assert file["ids"] == [2]


def test_totals_are_whole_numbers_and_three_values_come_from_the_posterior() -> None:
    box = _box([_row("2010-11", 3, "C", 900.0, pts=(512.0, 900.0), fg3a=(88.0, 900.0))])
    posterior = pd.DataFrame(
        [
            {
                "season": "2010-11",
                "player_id": 3,
                "median": 0.3,
                "lo": 0.2,
                "hi": 0.4,
                "fg3a_p": 88.0,
            }
        ]
    )
    file = ex.season_file("2010-11", box, posterior, _games_for(box))
    assert file["total"]["pts"] == [512]
    assert isinstance(file["total"]["pts"][0], int)
    assert file["three"] == [{"median": 0.3, "lo": 0.2, "hi": 0.4, "attempts": 88.0}]


def test_three_is_null_without_a_posterior_row() -> None:
    box = _box([_row("2010-11", 3, "C", 900.0, pts=(512.0, 900.0))])
    file = ex.season_file("2010-11", box, pd.DataFrame(columns=_POSTERIOR_COLUMNS), _games_for(box))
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


def test_actual_max_uses_players_strictly_above_1000_minutes_and_their_rate() -> None:
    box = _box(
        [
            _row("2010-11", 1, "A", 1500.0, pts=(600.0, 1500.0)),  # 14.4 per 36, included
            _row("2010-11", 2, "B", 1000.0, pts=(900.0, 1000.0)),  # 32.4, exactly 1000: out
            _row("2010-11", 3, "C", 500.0, pts=(300.0, 500.0)),  # 21.6, under 1000: out
            _row("2011-12", 4, "D", 500.0, pts=(300.0, 500.0)),  # only small minutes
        ]
    )
    assert ex.actual_max(box, "pts", ["2010-11", "2011-12", "2012-13"]) == [
        pytest.approx(14.4),
        None,
        None,
    ]


def test_actual_max_takes_the_rate_not_the_minutes_of_the_best_player() -> None:
    box = _box(
        [
            _row("2010-11", 1, "Long", 3000.0, pts=(300.0, 3000.0)),  # rate 3.6, most minutes
            _row("2010-11", 2, "Hot", 1500.0, pts=(1200.0, 1500.0)),  # rate 28.8
        ]
    )
    (value,) = ex.actual_max(box, "pts", ["2010-11"])
    assert value == pytest.approx(28.8)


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


def test_three_distance_is_the_root_mean_square_by_hand() -> None:
    # Two features, the second season 3 and 4 standard deviations from the first:
    # sqrt((3^2 + 4^2) / 2) = sqrt(12.5).
    z = pd.DataFrame([[0.0, 0.0], [3.0, 4.0]], index=["1980-81", "1981-82"], columns=["a", "b"])
    distance = ex.three_distance(z, ["1980-81", "1981-82"])
    assert distance == [
        [0.0, pytest.approx(math.sqrt(12.5))],
        [pytest.approx(math.sqrt(12.5)), 0.0],
    ]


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


def test_betas_keep_their_order_and_full_precision() -> None:
    terms = np.array([[1, 2], [0, 1]], dtype=np.int64)
    beta = np.array([0.123456789012, -0.4])
    payload, _ = ex.fit_stat_payload("pts", terms, beta, np.array([[0.1, 0.3]]), {"o": 2, "d": 2})
    assert payload["beta"] == [0.123456789012, -0.4]
    assert payload["terms"] == [{"role": 1, "axis": 1}, {"role": 0, "axis": 0}]


def test_draws_round_to_eight_decimals_and_nothing_else_does() -> None:
    terms = np.array([[0, 1]], dtype=np.int64)
    beta = np.array([0.123456789012])
    draws = np.array([[0.123456789012]])
    payload, _ = ex.fit_stat_payload("pts", terms, beta, draws, {"o": 2, "d": 2})
    assert payload["draws"] == [[0.12345679]]
    assert payload["beta"] == [0.123456789012]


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


def test_fit_teams_take_the_box_tier_of_the_latest_season_with_offence_and_defence_apart() -> None:
    systems = pd.DataFrame(
        [
            _system("2025-26", "box", "team_season", "O", 10, 0.5, -0.25),
            _system("2025-26", "box", "team_season", "D", 10, 1.5, -2.5),
            _system("2025-26", "box", "team_season", "O", 20, 0.75, 0.125),
            _system("2025-26", "box", "team_season", "D", 20, 1.25, -1.0),
            # Other seasons, tiers and units must not leak into the latest box team-seasons.
            _system("2025-26", "full", "team_season", "O", 10, 9.0, 9.0),
            _system("2025-26", "box", "segment", "O", 10, 8.0, 8.0),
            _system("2024-25", "box", "team_season", "O", 10, 7.0, 7.0),
            _system("2024-25", "box", "team_season", "D", 10, 7.5, 7.5),
        ]
    )
    teams = ex._fit_teams(systems, 2, 2)
    assert teams == [
        {"teamId": 10, "o": [0.5, -0.25], "d": [1.5, -2.5]},
        {"teamId": 20, "o": [0.75, 0.125], "d": [1.25, -1.0]},
    ]


def _system(
    season: str, tier: str, unit: str, side: str, team: int, axis_1: float, axis_2: float
) -> dict[str, Any]:
    """One systems_assign row, with only the columns the exporter reads."""
    return {
        "season": season,
        "tier": tier,
        "unit": unit,
        "side": side,
        "team_id": team,
        "axis_1": axis_1,
        "axis_2": axis_2,
    }


def test_build_fit_uses_the_latest_season_and_each_players_team() -> None:
    roles = pd.DataFrame(
        [
            _role("2025-26", 1, "box", "box", (0.1, 0.2, 0.3, 0.4)),
            _role("2025-26", 1, "full", "box", (0.9, 0.05, 0.03, 0.02)),  # not the best tier
            _role("2025-26", 2, "shots", "shots", (0.25, 0.25, 0.25, 0.25)),
            _role("2024-25", 1, "box", "box", (0.4, 0.3, 0.2, 0.1)),  # an earlier season
        ]
    )
    fit, dropped = ex.build_fit(
        roles,
        _season_systems(),
        _draws_for_every_stat(),
        {1: 10, 2: None},
        ex.in_order(
            {0: "Interior big", 1: "Off-ball shooter", 2: "Frontcourt forward", 3: "Ball handler"},
            0,
        ),
        ["Inside and physical play", "Tempo and ball movement"],
        ["Pressure and turnovers", "Rim protection"],
    )
    assert fit["season"] == "2025-26"
    assert fit["players"] == [
        {"playerId": 1, "season": "2025-26", "teamId": 10, "roles": [0.1, 0.2, 0.3, 0.4]},
        {"playerId": 2, "season": "2025-26", "teamId": None, "roles": [0.25, 0.25, 0.25, 0.25]},
    ]
    assert fit["teams"] == [{"teamId": 10, "o": [0.5, -0.25], "d": [1.5, -2.5]}]
    assert dropped == {stat: 0 for stat in ex.ERA_STATS}
    pts = next(s for s in fit["stats"] if s["stat"] == "pts")
    assert pts == {
        "stat": "pts",
        "side": "o",
        "terms": [{"role": 1, "axis": 1}, {"role": 0, "axis": 0}],
        "beta": [0.2, -0.4],
        "draws": [[0.1, 0.3]],
    }
    stl = next(s for s in fit["stats"] if s["stat"] == "stl")
    assert stl["side"] == "d"


def test_build_fit_refuses_a_fit_player_with_no_game_log() -> None:
    roles = pd.DataFrame([_role("2025-26", 2, "box", "box", (0.25, 0.25, 0.25, 0.25))])
    with pytest.raises(ValueError, match=r"\[2\]"):
        ex.build_fit(
            roles,
            _season_systems(),
            _draws_for_every_stat(),
            {1: 10},
            ["a", "b", "c", "d"],
            ["x", "y"],
            ["p", "q"],
        )


def _role(season: str, pid: int, tier: str, best: str, shares: tuple[float, ...]) -> dict[str, Any]:
    """One roles_assign row with its modern role shares."""
    row: dict[str, Any] = {"season": season, "player_id": pid, "tier": tier, "best_tier": best}
    for k, share in enumerate(shares):
        row[f"modern_p_{k}"] = share
    return row


def _season_systems() -> pd.DataFrame:
    """Team-seasons for two teams in 2025-26 (box), plus rows the fit must ignore."""
    return pd.DataFrame(
        [
            _system("2025-26", "box", "team_season", "O", 10, 0.5, -0.25),
            _system("2025-26", "box", "team_season", "D", 10, 1.5, -2.5),
            _system("2025-26", "full", "team_season", "O", 10, 9.0, 9.0),
            _system("2025-26", "box", "segment", "O", 10, 8.0, 8.0),
            _system("2024-25", "box", "team_season", "O", 10, 7.0, 7.0),
            _system("2024-25", "box", "team_season", "D", 10, 7.5, 7.5),
        ]
    )


def _draws_for_every_stat() -> dict[str, np.ndarray]:
    """Factor draws for all eleven stats, two terms each, one draw, no failures."""
    arrays: dict[str, np.ndarray] = {}
    for stat in ex.ERA_STATS:
        arrays[f"{stat}__terms"] = np.array([[1, 2], [0, 1]], dtype=np.int64)
        arrays[f"{stat}__beta"] = np.array([0.2, -0.4])
        arrays[f"{stat}__draws"] = np.array([[0.1, 0.3]])
    return arrays


# ---------------------------------------------------------------- names and models


def test_csv_name_without_a_short_name_is_an_error() -> None:
    with pytest.raises(ValueError, match="no short name"):
        ex.short_names(["Something new"], ex.ROLE_NAMES)


def test_csv_names_come_out_as_the_plain_names_in_cluster_order(tmp_path: Path) -> None:
    lines = ["model,cluster,name,confidence,evidence"]
    lines += [f"roles_full,{i},{name},high,x" for i, name in enumerate(_ROLE_CSV)]
    lines += [f"axes_O_box,{i + 1},{name},high,x" for i, name in enumerate(_OFFENCE_CSV)]
    lines += [f"axes_D_box,{i + 1},{name},high,x" for i, name in enumerate(_DEFENCE_CSV)]
    path = tmp_path / "cluster_names.csv"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    roles = ex.short_names(in_order_of(path, "roles_full", 0), ex.ROLE_NAMES)
    offence = ex.short_names(in_order_of(path, "axes_O_box", 1), ex.AXIS_NAMES)
    defence = ex.short_names(in_order_of(path, "axes_D_box", 1), ex.AXIS_NAMES)
    assert roles == ["Interior big", "Off-ball shooter", "Frontcourt forward", "Ball handler"]
    assert offence == ["Inside and physical play", "Tempo and ball movement"]
    assert defence == ["Pressure and turnovers", "Rim protection"]


def in_order_of(path: Path, model: str, first: int) -> list[str]:
    """The csv names of one model in cluster order, as the exporter reads them."""
    return ex.in_order(ex.read_cluster_names(path, model), first)


def test_cluster_numbers_with_a_gap_are_an_error() -> None:
    with pytest.raises(ValueError, match="cluster numbers"):
        ex.in_order({0: "a", 2: "b"}, 0)


def test_model_fields_map_to_the_contract_names_in_environment_order() -> None:
    regression = _regression_dict("pts")
    # Insert the environment keys in a different order: the mapping must go by name.
    regression["env_coef"] = dict(reversed(list(regression["env_coef"].items())))
    payload = ex.model_payload(EraRegression.from_dict(regression))
    assert payload == {
        "shift": 1.5,
        "stretch": 0.75,
        "env": [0.1, 0.2, 0.3, 0.4],
        "envRel": [0.5, 0.6, 0.7, 0.8],
        "envSd": [4.0, 2.8, 0.03, 0.11],
        "meanSd": 0.94,
        "intercept": 4.8,
        "slope": 0.67,
        "variance": {"const": 2.9, "distance": 5.8, "invMinutes": 0.78, "pointSq": 0.014},
        "qLo": -2.0,
        "qHi": 2.2,
    }


def test_index_maps_every_field_from_its_own_source() -> None:
    seasons = ["1980-81", "1981-82"]
    env = {
        "1979-80": _env(None, None),
        "1980-81": {"pace": 96.0, "ortg": 105.0, "fg3_pct": 0.35, "fg3a_share": 0.30, "n_used": 1},
        "1981-82": {"pace": 97.0, "ortg": 106.0, "fg3_pct": 0.36, "fg3a_share": 0.31, "n_used": 1},
    }
    means: dict[str, dict[str, float]] = {}
    for k, stat in enumerate(ex.ERA_STATS):
        means[stat] = {"1980-81": 100.0 * (k + 1), "1981-82": 100.0 * (k + 1) + 1.0}
    regression = {
        "league_env": env,
        "league_means": means,
        "models": {stat: _regression_dict(stat) for stat in ex.ERA_STATS},
    }
    three_point = {
        "a": {"1980-81": -1.0, "1981-82": -1.25},
        "ablation": {"a": {"1980-81": -9.0, "1981-82": -9.5}},
        "drift": {"c": 0.25, "nll": 99.0},
    }
    eras = pd.DataFrame({"season": ["1979-80", "1980-81", "1981-82"], "era_id": [1, 1, 1]})
    z = pd.DataFrame([[0.0, 0.0], [3.0, 4.0]], index=seasons, columns=["a", "b"])
    box = _box([_row("1980-81", 1, "A", 1500.0, pts=(600.0, 1500.0))])

    index = ex.build_index(seasons, regression, three_point, eras, z, box)

    assert index["seasons"] == seasons
    assert index["eras"] == [
        {"id": 1, "first": "1980-81", "last": "1981-82", "label": "1980-81 to 1981-82"}
    ]
    assert index["means"]["pts"] == [100.0, 101.0]
    assert index["means"]["fga"] == [200.0, 201.0]
    assert index["means"]["pf"] == [1100.0, 1101.0]
    assert index["env"] == [[96.0, 105.0, 0.35, 0.30], [97.0, 106.0, 0.36, 0.31]]
    assert index["three"]["intercept"] == [-1.0, -1.25]
    assert index["three"]["drift"] == 0.25
    assert index["three"]["distance"] == [
        [0.0, pytest.approx(math.sqrt(12.5))],
        [pytest.approx(math.sqrt(12.5)), 0.0],
    ]
    assert index["actualMax"]["pts"] == [pytest.approx(14.4), None]
    assert index["actualMax"]["fga"] == [None, None]
    assert index["models"]["pts"] == ex.model_payload(
        EraRegression.from_dict(_regression_dict("pts"))
    )


def test_three_point_drift_is_read_from_c_and_must_not_be_negative() -> None:
    eras = pd.DataFrame({"season": ["1980-81"], "era_id": [1]})
    z = pd.DataFrame([[0.0, 0.0]], index=["1980-81"], columns=["a", "b"])
    regression = {
        "league_env": {"1980-81": _env(96.0, 105.0)},
        "league_means": {s: {"1980-81": 10.0} for s in ex.ERA_STATS},
        "models": {s: _regression_dict(s) for s in ex.ERA_STATS},
    }
    three_point = {
        "a": {"1980-81": -1.0},
        "drift": {"c": -0.5, "nll": 99.0},
    }
    with pytest.raises(ValueError, match="drift"):
        ex.build_index(["1980-81"], regression, three_point, eras, z, _box([]))


# ---------------------------------------------------------------- output


def test_same_payload_gives_the_same_bytes(tmp_path: Path) -> None:
    payload = {"b": [1.5, 2], "a": {"x": None}}
    first = tmp_path / "one"
    second = tmp_path / "two"
    ex.write_outputs(first, [ex.Output("fit.json", payload, 2)])
    ex.write_outputs(second, [ex.Output("fit.json", payload, 2)])
    assert (first / "fit.json").read_bytes() == (second / "fit.json").read_bytes()


def test_outputs_go_through_a_temporary_file_that_is_then_moved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    moves: list[tuple[Path, Path]] = []
    real_replace = os.replace

    def spy(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        moves.append((Path(src), Path(dst)))
        real_replace(src, dst)

    monkeypatch.setattr(ex.os, "replace", spy)
    ex.write_outputs(tmp_path, [ex.Output("fit.json", {"a": 1}, 1)])
    assert moves == [(tmp_path / "fit.json.tmp", tmp_path / "fit.json")]
    assert not (tmp_path / "fit.json.tmp").exists()


def test_nan_is_refused_rather_than_written(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ex.write_outputs(tmp_path, [ex.Output("fit.json", {"x": float("nan")}, 1)])


def test_missing_input_file_is_named_in_the_error(tmp_path: Path) -> None:
    missing = tmp_path / "models" / "era_regression" / "era_regression.json"
    with pytest.raises(FileNotFoundError, match="era_regression.json"):
        ex.require_input(missing)


# ---------------------------------------------------------------- game logs


def test_team_with_most_minutes_is_the_player_team() -> None:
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


def test_games_count_rows_with_minutes_and_sum_a_traded_players_teams() -> None:
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE raw_leaguegamelog__p "
        '(season VARCHAR, player_id BIGINT, team_id BIGINT, "min" BIGINT)'
    )
    con.execute(
        "INSERT INTO raw_leaguegamelog__p VALUES "
        "('2010-11', 1, 10, 30), ('2010-11', 1, 20, 12), ('2010-11', 1, 20, 0), "
        "('2010-11', 2, 10, 0), ('2010-11', 2, 10, 20), ('2009-10', 2, 10, 20)"
    )
    games = ex.games_played(con, ["2010-11"])
    counts = {int(r.player_id): int(r.games) for r in games.itertuples()}
    assert counts == {1: 2, 2: 1}
    assert set(games["season"]) == {"2010-11"}


# ---------------------------------------------------------------- real data


@real
def test_real_export_matches_the_source_files(tmp_path: Path) -> None:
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
    fit = json.loads((tmp_path / "fit.json").read_text(encoding="utf-8"))
    seasons = index["seasons"]
    assert len(seasons) == 44

    # Means and the regression's environment come straight from era_regression.json.
    regression = json.loads(
        (main / "models" / "era_regression" / "era_regression.json").read_text(encoding="utf-8")
    )
    for stat in ex.ERA_STATS:
        assert index["means"][stat] == [regression["league_means"][stat][s] for s in seasons]

    # Both 3-point intercepts: the model's own, not the ablation's.
    three_point = json.loads(
        (main / "models" / "phase5" / "three_point.json").read_text(encoding="utf-8")
    )
    assert index["three"]["intercept"] == [three_point["a"][s] for s in seasons]
    assert index["three"]["intercept"] != [three_point["ablation"]["a"][s] for s in seasons]
    assert index["three"]["drift"] == three_point["drift"]["c"]

    # Season distance against Phase 5's own saved distances, for every pair it covers.
    units = pd.read_parquet(main / "outputs" / "phase5" / "three_units.parquet")
    position = {s: i for i, s in enumerate(seasons)}
    checked = units[units["season_s"].isin(position) & units["season_t"].isin(position)]
    for row in checked.itertuples():
        saved = index["three"]["distance"][position[row.season_s]][position[row.season_t]]
        assert saved == pytest.approx(row.distance, rel=1e-12)

    # Betas and draws against the factor file (draws rounded to eight decimals, nothing else).
    factors = np.load(app / "outputs" / "app" / "factor_draws.npz")
    for stat_out in fit["stats"]:
        stat = stat_out["stat"]
        assert stat_out["beta"] == factors[f"{stat}__beta"].tolist()
        assert stat_out["draws"] == np.round(factors[f"{stat}__draws"], 8).tolist()

    # Team axes against systems_assign, read directly.
    systems = pd.read_parquet(main / "outputs" / "phase2" / "systems_assign.parquet")
    latest = systems[
        (systems["season"] == "2025-26")
        & (systems["tier"] == "box")
        & (systems["unit"] == "team_season")
    ]
    for team in fit["teams"]:
        for side, key in (("O", "o"), ("D", "d")):
            row = latest[(latest["team_id"] == team["teamId"]) & (latest["side"] == side)]
            assert team[key] == [float(row["axis_1"].iloc[0]), float(row["axis_2"].iloc[0])]

    # Actual max against the game logs, recomputed in SQL with the box rule and the 1000 cut.
    con = duckdb.connect(str(main / "data" / "simnba.duckdb"), read_only=True)
    try:
        for stat in ex.ERA_STATS:
            rows = con.execute(
                f"""
                SELECT season, sum({stat}) FILTER (WHERE {stat} IS NOT NULL) AS total,
                       sum("min") FILTER (WHERE {stat} IS NOT NULL) AS mins
                FROM raw_leaguegamelog__p
                WHERE season = ANY(?) AND "min" > 0
                GROUP BY season, player_id
                """,
                [seasons],
            ).fetchall()
            best: dict[str, float] = {}
            for season, total, mins in rows:
                if mins is not None and mins > 1000:
                    rate = 36.0 * total / mins
                    best[season] = max(best.get(season, rate), rate)
            expected = [best.get(s) for s in seasons]
            for got, want in zip(index["actualMax"][stat], expected, strict=True):
                if want is None:
                    assert got is None
                else:
                    assert got == pytest.approx(want, rel=1e-12)
    finally:
        con.close()

    # Games and minutes of one season in the game logs: Curry 2023-24.
    curry = json.loads((tmp_path / "eras" / "2023-24.json").read_text(encoding="utf-8"))
    at = curry["ids"].index(201939)
    assert (curry["games"][at], curry["gameMinutes"][at]) == (74, 2420)

    # Jordan 1995-96 points per 36 equals the regression example's source rate.
    example = pd.read_parquet(main / "outputs" / "era_regression" / "example.parquet")
    jordan = example[(example["player_name"] == "Michael Jordan") & (example["stat"] == "pts")]
    season = json.loads((tmp_path / "eras" / "1995-96.json").read_text(encoding="utf-8"))
    idx = season["names"].index("Michael Jordan")
    rate = 36.0 * season["total"]["pts"][idx] / season["minutes"]["pts"][idx]
    assert rate == pytest.approx(float(jordan["source_rate"].iloc[0]), rel=1e-12)
