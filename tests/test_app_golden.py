"""Golden cases for the web app (Phase 6 T4).

The committed JSON must equal a fresh run, the exact mixture ranges must agree with
project_teams within 0.05, and the fixture data must be internally consistent.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from simnba import app_golden as golden
from simnba.projection import project_teams

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "web" / "tests" / "golden"
FIXTURE_DIR = ROOT / "web" / "tests" / "fixtures" / "data"
AGREE_TOL = 0.05
RATINGS = ("ortg", "drtg", "net")


def _committed(name: str) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((GOLDEN_DIR / name).read_text())
    return data


def test_small_fresh_runs_are_byte_identical(tmp_path: Path) -> None:
    golden.write_golden(tmp_path / "a", simulate_matchups=range(2), simulate_sims=300)
    golden.write_golden(tmp_path / "b", simulate_matchups=range(2), simulate_sims=300)
    for name in golden.GOLDEN_FILES:
        first = (tmp_path / "a" / "golden" / name).read_bytes()
        second = (tmp_path / "b" / "golden" / name).read_bytes()
        assert first == second, name


def test_committed_golden_equals_a_fresh_run() -> None:
    fresh = golden.build_all(simulate_matchups=range(3))
    for name in golden.GOLDEN_FILES:
        committed = (GOLDEN_DIR / name).read_text()
        if name != "simulate.json":
            assert golden.dump_json(fresh[name]) == committed, name
            continue
        # The simulator is re-run for three match-ups only; each game has its own seed.
        saved = json.loads(committed)
        assert fresh[name]["matchups"] == saved["matchups"][:3]
        without = {k: v for k, v in saved.items() if k != "matchups"}
        expect = {k: v for k, v in fresh[name].items() if k != "matchups"}
        assert expect == without


def test_exact_mixture_agrees_with_project_teams_within_tolerance() -> None:
    proj = _committed("projection.json")
    exact = {row["teamId"]: row for row in proj["ends"]}
    tiled = {row["teamId"]: row for row in proj["projectTeams"]}
    assert exact.keys() == tiled.keys()
    for team_id, row in exact.items():
        for rating in RATINGS:
            lo, hi = row[rating]
            assert lo < hi
            assert abs(lo - tiled[team_id][rating][0]) <= AGREE_TOL, (team_id, rating)
            assert abs(hi - tiled[team_id][rating][1]) <= AGREE_TOL, (team_id, rating)


def test_stored_points_are_project_teams_point_estimates() -> None:
    proj = _committed("projection.json")
    shares = pd.DataFrame(
        [
            {
                "season": proj["season"],
                "team_id": team["id"],
                "player_id": slot["playerId"],
                "share_o": slot["minutes"] / golden.PROJ_FULL_GAME,
                "share_d": slot["minutes"] / golden.PROJ_FULL_GAME,
                "team_poss_o": team["possO"],
                "team_poss_d": team["possD"],
            }
            for team in proj["teams"]
            for slot in team["roster"]
        ]
    )
    rapm = pd.DataFrame(
        [
            {"player_id": p["id"], "o_rapm": p["o"], "d_rapm": p["d"]}
            for p in proj["players"]
            if p["draw"] is not None
        ]
    )
    draws_o = np.array(proj["draws"]["o"])
    draws_d = np.array(proj["draws"]["d"])
    hat = project_teams(
        shares,
        rapm,
        proj["level"],
        proj["home"],
        draws_o,
        draws_d,
        proj["drawPlayers"],
        proj["noiseSd"],
        seed=golden.SEED,
    ).set_index("team_id")
    for row in proj["points"]:
        for rating in RATINGS:
            assert abs(hat.loc[row["teamId"], f"{rating}_hat"] - row[rating]) < 1e-9


def test_absent_draws_fall_back_to_the_point_estimate() -> None:
    raw = golden.projection_inputs()
    filled = golden.filled_draws(raw)
    shares = golden.projection_shares()
    rapm = golden.projection_rapm()
    kwargs = {"seed": golden.SEED}
    args = (shares, rapm, golden.PROJ_LEVEL, golden.PROJ_HOME)
    with_nan = project_teams(
        *args, raw["draws_o"], raw["draws_d"], list(golden.RATED_IDS), golden.PROJ_NOISE, **kwargs
    )
    with_fill = project_teams(
        *args, filled["o"], filled["d"], list(golden.RATED_IDS), golden.PROJ_NOISE, **kwargs
    )
    pd.testing.assert_frame_equal(with_nan, with_fill)


def test_fixture_data_is_internally_consistent() -> None:
    meta = json.loads((FIXTURE_DIR / "meta.json").read_text())
    players = json.loads((FIXTURE_DIR / "players.json").read_text())["players"]
    ids = [p["id"] for p in players]
    assert len(set(ids)) == len(ids)
    rated = [p for p in players if p["draw"] is not None]
    n_cols = meta["drawsFile"]["players"]
    n_draws = meta["drawsFile"]["draws"]
    assert sorted(p["draw"] for p in rated) == list(range(n_cols))
    assert (FIXTURE_DIR / "draws.bin").stat().st_size == n_cols * 2 * n_draws * 2

    teams = json.loads((FIXTURE_DIR / "teams.json").read_text())["teams"]
    for team in teams:
        roster_ids = [s["playerId"] for s in team["roster"]]
        assert set(roster_ids) <= set(ids), team["abbr"]
        assert len(set(roster_ids)) == len(roster_ids), team["abbr"]
        assert abs(sum(s["minutes"] for s in team["roster"]) - 240.0) <= 0.01, team["abbr"]

    league = json.loads((FIXTURE_DIR / "league.json").read_text())
    assert len(league["oBarDraws"]) == n_draws == len(league["dBarDraws"])

    field = json.loads((FIXTURE_DIR / "field.json").read_text())["seasons"]
    assert len(field) == 120

    index = json.loads((FIXTURE_DIR / "eras" / "index.json").read_text())
    n_seasons = len(index["seasons"])
    assert len(index["distance"]) == n_seasons
    assert all(len(row) == n_seasons for row in index["distance"])
    for season in index["seasons"]:
        era = json.loads((FIXTURE_DIR / "eras" / f"{season}.json").read_text())
        assert len(era["ids"]) == len(era["names"]) == len(era["train"]) == 40
        for stat, column in era["total"].items():
            assert len(column) == 40, (season, stat)
