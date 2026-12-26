"""Golden cases for the web app (Phase 6 T4).

The committed JSON must equal a fresh run, the exact mixture ranges must agree with
project_teams within 0.05, and the fixture data must be internally consistent.
"""

from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest

from simnba import app_golden as golden
from simnba.era_regression import _league_change
from simnba.projection import project_teams
from simnba.season_sim import game_win_prob, simulate_seasons

ROOT = Path(__file__).resolve().parents[1]
GOLDEN_DIR = ROOT / "web" / "tests" / "golden"
FIXTURE_DIR = ROOT / "web" / "tests" / "fixtures" / "data"
AGREE_TOL = 0.05
RATINGS = ("ortg", "drtg", "net")
FloatArray = npt.NDArray[np.float64]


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


def _assert_same(fresh: Any, saved: Any, where: str) -> None:
    """Same keys, lengths, types and values; floats to 12 digits.

    The last one or two digits differ between macOS and Linux maths libraries.
    """
    assert type(fresh) is type(saved), where
    if isinstance(saved, dict):
        assert list(fresh) == list(saved), where
        for key in saved:
            _assert_same(fresh[key], saved[key], f"{where}.{key}")
    elif isinstance(saved, list):
        assert len(fresh) == len(saved), where
        for i, (a, b) in enumerate(zip(fresh, saved, strict=True)):
            _assert_same(a, b, f"{where}[{i}]")
    elif isinstance(saved, float):
        assert fresh == pytest.approx(saved, rel=1e-12, abs=1e-12, nan_ok=True), where
    else:
        assert fresh == saved, where


def test_committed_golden_equals_a_fresh_run() -> None:
    fresh = golden.build_all(simulate_matchups=range(3))
    for name in golden.GOLDEN_FILES:
        committed = (GOLDEN_DIR / name).read_text()
        saved = json.loads(committed)
        assert golden.dump_json(saved) == committed, name  # the file is laid out as we write it
        if name == "simulate.json":
            # The simulator is re-run for three match-ups only; each game has its own seed.
            saved["matchups"] = saved["matchups"][:3]
        _assert_same(json.loads(golden.dump_json(fresh[name])), saved, name)


def test_the_golden_comparison_sees_a_change_past_rounding() -> None:
    _assert_same({"a": [1.0, 2]}, {"a": [1.0 + 2e-16, 2]}, "x")
    for changed in ({"a": [1.0 + 1e-9, 2]}, {"a": [1.0, 3]}, {"a": [1.0]}, {"b": [1.0, 2]}):
        with pytest.raises(AssertionError):
            _assert_same(changed, {"a": [1.0, 2]}, "x")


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
    assert len(index["three"]["distance"]) == n_seasons
    assert all(len(row) == n_seasons for row in index["three"]["distance"])
    assert len(index["env"]) == n_seasons and all(len(row) == 4 for row in index["env"])
    for stat, means in index["means"].items():
        assert len(means) == n_seasons, stat
    for season in index["seasons"]:
        era = json.loads((FIXTURE_DIR / "eras" / f"{season}.json").read_text())
        assert len(era["ids"]) == len(era["names"]) == 40
        assert "train" not in era
        for stat, column in era["total"].items():
            assert len(column) == 40, (season, stat)


def _normal_cdf(z: FloatArray) -> FloatArray:
    """Phi through math.erf, so the check does not share the generator's special functions."""
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def _mixture_ends(means: FloatArray, sd: float) -> tuple[float, float]:
    """2.5 and 97.5 percentiles of the equal mixture of N(mean_b, sd^2), by bisection."""

    def percentile(p: float) -> float:
        lo = float(means.min()) - 20.0 * sd
        hi = float(means.max()) + 20.0 * sd
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if float(_normal_cdf((mid - means) / sd).mean()) < p:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    return percentile(0.025), percentile(0.975)


def _values(proj: dict[str, Any]) -> dict[int, tuple[FloatArray, FloatArray]]:
    """Each rated player's offence and defence draws, by player id (absent draws already filled)."""
    draws_o = np.array(proj["draws"]["o"])
    draws_d = np.array(proj["draws"]["d"])
    return {pid: (draws_o[:, k], draws_d[:, k]) for k, pid in enumerate(proj["drawPlayers"])}


def _team_draw_sums(
    roster: list[dict[str, Any]], values: dict[int, tuple[FloatArray, FloatArray]]
) -> tuple[FloatArray, FloatArray]:
    """Team offence and defence sums per draw, one slot at a time (unrated players add 0)."""
    n = len(next(iter(values.values()))[0])
    o_sum = np.zeros(n)
    d_sum = np.zeros(n)
    for slot in roster:
        if slot["playerId"] not in values:
            continue
        share = slot["minutes"] / golden.PROJ_FULL_GAME
        o_vals, d_vals = values[slot["playerId"]]
        o_sum += share * o_vals
        d_sum += share * d_vals
    return o_sum, d_sum


def _ratings_per_draw(
    roster: list[dict[str, Any]],
    values: dict[int, tuple[FloatArray, FloatArray]],
    proj: dict[str, Any],
) -> dict[str, FloatArray]:
    """ortg uses the league defence mean, drtg the league offence mean, per draw."""
    o_sum, d_sum = _team_draw_sums(roster, values)
    base = proj["level"] + proj["home"] / 2.0
    league = proj["league"]
    ortg = base + o_sum - np.array(league["dBarDraws"])
    drtg = base + np.array(league["oBarDraws"]) - d_sum
    return {"ortg": ortg, "drtg": drtg, "net": ortg - drtg}


def _shares(roster: list[dict[str, Any]]) -> dict[int, float]:
    return {s["playerId"]: s["minutes"] / golden.PROJ_FULL_GAME for s in roster}


def _share_moved(before: list[dict[str, Any]], after: list[dict[str, Any]]) -> float:
    """Sum over players on either side of the squared change in share; absent counts as 0."""
    b, a = _shares(before), _shares(after)
    return sum((a.get(pid, 0.0) - b.get(pid, 0.0)) ** 2 for pid in set(a) | set(b))


def test_team_range_uses_rating_noise_and_miss_together() -> None:
    proj = _committed("projection.json")
    values = _values(proj)
    for team in proj["teams"]:
        ratings = _ratings_per_draw(team["roster"], values, proj)
        for row in proj["ends"]:
            if row["teamId"] != team["id"]:
                continue
            for rating in RATINGS:
                sd = (proj["noiseSd"][rating] ** 2 + proj["missSd"][rating] ** 2) ** 0.5
                lo, hi = _mixture_ends(ratings[rating], sd)
                assert abs(row[rating][0] - lo) < 1e-6, (team["id"], rating)
                assert abs(row[rating][1] - hi) < 1e-6, (team["id"], rating)


def test_miss_spreads_are_stored_beside_the_noise_and_differ_by_rating() -> None:
    proj = _committed("projection.json")
    for key in ("missSd", "changeMissSd"):
        assert set(proj[key]) == set(RATINGS), key
        assert all(proj[key][r] >= 0 for r in RATINGS), key
    miss = proj["missSd"]
    assert all(abs(miss[r] - proj["noiseSd"][r]) > 0.25 for r in RATINGS)
    assert len({miss[r] for r in RATINGS}) == len(RATINGS)


def _linear_percentile(values: FloatArray, p: float) -> float:
    """The p-th percentile with linear interpolation between order statistics (numpy's default)."""
    ordered = np.sort(values)
    h = (len(ordered) - 1) * p / 100.0
    low = int(np.floor(h))
    high = min(low + 1, len(ordered) - 1)
    return float(ordered[low] + (h - low) * (ordered[high] - ordered[low]))


def _point_ratings(proj: dict[str, Any], roster: list[dict[str, Any]]) -> dict[str, float]:
    """Team ratings at the point estimates, with the stored point league means."""
    point = {p["id"]: (p["o"], p["d"]) for p in proj["players"] if p["draw"] is not None}
    values = {pid: (np.array([o]), np.array([d])) for pid, (o, d) in point.items()}
    league = {"oBarDraws": [proj["league"]["oBar"]], "dBarDraws": [proj["league"]["dBar"]]}
    ratings = _ratings_per_draw(roster, values, {**proj, "league": league})
    return {rating: float(ratings[rating][0]) for rating in RATINGS}


def test_pair_roster_changes_and_ranges_recompute_from_the_draws() -> None:
    proj = _committed("projection.json")
    values = _values(proj)
    teams = {t["id"]: t["roster"] for t in proj["teams"]}
    for pair in proj["pairs"]:
        for roster in (pair["before"], pair["after"]):
            ids = [s["playerId"] for s in roster]
            assert len(set(ids)) == len(ids), pair["name"]
            assert abs(sum(s["minutes"] for s in roster) - 240.0) < 1e-9, pair["name"]
            assert all(0 < s["minutes"] <= 48 for s in roster), pair["name"]
        assert pair["before"] == teams[pair["teamId"]], pair["name"]
        c = _share_moved(pair["before"], pair["after"])
        assert abs(pair["change"]["C"] - c) < 1e-12, pair["name"]
        point_before = _point_ratings(proj, pair["before"])
        point_after = _point_ratings(proj, pair["after"])
        before = _ratings_per_draw(pair["before"], values, proj)
        after = _ratings_per_draw(pair["after"], values, proj)
        for rating in RATINGS:
            point = pair["change"][rating]["point"]
            assert abs(point - (point_after[rating] - point_before[rating])) < 1e-9, (
                pair["name"],
                rating,
            )
            change = after[rating] - before[rating]
            miss = pair["changeMissSd"][rating]
            if c == 0:
                assert np.all(change == 0), (pair["name"], rating)
                lo, hi = 0.0, 0.0
            elif miss == 0:
                lo, hi = _linear_percentile(change, 2.5), _linear_percentile(change, 97.5)
            else:
                lo, hi = _mixture_ends(change, miss * c**0.5)
            assert abs(pair["change"][rating]["lo"] - lo) < 1e-6, (pair["name"], rating)
            assert abs(pair["change"][rating]["hi"] - hi) < 1e-6, (pair["name"], rating)


def test_pairs_cover_no_change_and_minutes_only_moving() -> None:
    proj = _committed("projection.json")
    unchanged = [p for p in proj["pairs"] if p["change"]["C"] == 0]
    assert len(unchanged) == 1
    for rating in RATINGS:
        assert unchanged[0]["change"][rating] == {"point": 0.0, "lo": 0.0, "hi": 0.0}
    minutes_only = [
        p
        for p in proj["pairs"]
        if p["before"] != p["after"]
        and {s["playerId"] for s in p["before"]} == {s["playerId"] for s in p["after"]}
    ]
    assert len(proj["pairs"]) == 6
    assert len(minutes_only) == 3


def test_a_zero_miss_pair_uses_the_plain_percentiles_of_the_draws() -> None:
    proj = _committed("projection.json")
    zero = [p for p in proj["pairs"] if all(v == 0 for v in p["changeMissSd"].values())]
    assert len(zero) == 1
    assert zero[0]["change"]["C"] > 0


def test_player_ranges_are_net_ratings_against_an_average_player() -> None:
    proj = _committed("projection.json")
    values = _values(proj)
    players = {p["id"]: p for p in proj["players"]}
    assert len(proj["playerRanges"]) == 5
    for row in proj["playerRanges"]:
        o_vals, d_vals = values[row["id"]]
        point = players[row["id"]]["o"] + players[row["id"]]["d"]
        assert abs(row["net"]["point"] - point) < 1e-12, row["id"]
        lo, hi = _mixture_ends(o_vals + d_vals, proj["changeMissSd"]["net"])
        assert abs(row["net"]["lo"] - lo) < 1e-6, row["id"]
        assert abs(row["net"]["hi"] - hi) < 1e-6, row["id"]


def test_era_pts_has_no_environment_terms() -> None:
    era = _committed("era.json")
    pts = era["models"]["pts"]
    assert pts["env"] == [0.0, 0.0, 0.0, 0.0]
    assert pts["envRel"] == [0.0, 0.0, 0.0, 0.0]
    assert any(v != 0.0 for v in era["models"]["dreb"]["env"])


def test_era_cases_span_the_regression_edges() -> None:
    cases = _committed("era.json")["cases"]
    assert len(cases) >= 24
    assert any(c["rate"] == 0 and c["point"] == 0 for c in cases)
    assert any(c["rate"] > 0 and c["point"] == 0 for c in cases)
    assert any(c["lo"] == 0 and c["point"] > 0 for c in cases)
    assert any(
        c["label"] == "low end clipped to the point" and c["lo"] == c["point"] > 0 for c in cases
    )
    assert any(c["label"] == "end clipped to the point" and c["hi"] == c["point"] for c in cases)
    assert any(c["minutes"] == 30 for c in cases)
    assert any(c["minutes"] == 3000 for c in cases)
    assert any(c["source"] == c["target"] and c["point"] == c["rate"] for c in cases)
    assert any(c["source"] < c["target"] for c in cases)
    assert any(c["source"] > c["target"] for c in cases)


def test_era_cases_stay_inside_their_bounds() -> None:
    for case in _committed("era.json")["cases"]:
        assert 0.0 <= case["lo"] <= case["point"] <= case["hi"], case["label"]


def test_era_distance_is_the_regression_distance() -> None:
    era = _committed("era.json")
    seasons = era["seasons"]
    env = dict(zip(seasons, era["env"], strict=True))
    for case in era["cases"]:
        model = era["models"][case["stat"]]
        means = era["means"][case["stat"]]
        s, t = seasons.index(case["source"]), seasons.index(case["target"])
        _, distance = _league_change(
            np.array([means[s]]),
            np.array([means[t]]),
            np.array([env[case["source"]]]),
            np.array([env[case["target"]]]),
            np.array(model["envSd"]),
            model["meanSd"],
        )
        assert abs(case["distance"] - float(distance[0])) < 1e-12, case["label"]


def test_interval_models_have_distinct_non_zero_intercepts() -> None:
    era = _committed("era.json")
    intercepts = [model["intercept"] for model in era["models"].values()]
    assert all(value != 0.0 for value in intercepts)
    assert len(set(intercepts)) == len(intercepts)


def test_simulator_win_chances_cover_a_real_range() -> None:
    sim = _committed("simulate.json")
    chances = [m["expected"]["pHome"] for m in sim["matchups"]]
    assert min(chances) <= 0.20
    assert max(chances) >= 0.80


def test_net_noise_is_not_the_hypotenuse_of_ortg_and_drtg() -> None:
    proj = _committed("projection.json")
    noise = proj["noiseSd"]
    assert abs(noise["net"] - (noise["ortg"] ** 2 + noise["drtg"] ** 2) ** 0.5) > 0.25


def _load_fixture_writer() -> Any:
    """Import web/tests/fixtures/make_fixtures.py by path (it is not a package)."""
    path = Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "make_fixtures.py"
    spec = importlib.util.spec_from_file_location("make_fixtures", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_committed_fixture_data_equals_a_fresh_run_of_make_fixtures(tmp_path: Path) -> None:
    writer = _load_fixture_writer()
    fresh = tmp_path / "data"
    writer.write_fixtures(fresh)
    committed = Path(__file__).resolve().parents[1] / "web" / "tests" / "fixtures" / "data"
    fresh_files = sorted(p.relative_to(fresh) for p in fresh.rglob("*") if p.is_file())
    committed_files = sorted(p.relative_to(committed) for p in committed.rglob("*") if p.is_file())
    assert fresh_files == committed_files
    for rel in fresh_files:
        assert (fresh / rel).read_bytes() == (committed / rel).read_bytes(), str(rel)


def test_roster_builders_refuse_a_repeated_player() -> None:
    # A player listed twice would have his share assigned, not added, so both builders refuse.
    with pytest.raises(ValueError):
        golden._share_vector([(205, 10.0), (203, 20.0), (205, 5.0)])
    with pytest.raises(ValueError):
        golden._apply_pair([(203, 48.0), (207, 10.0)], "swap:203:207")


def test_season_wins_add_up_to_the_games_in_every_season() -> None:
    season = _committed("season.json")
    league = season["league"]
    wins = simulate_seasons(
        np.array(league["net"]),
        season["missSd"],
        np.array(league["pace"]),
        np.array(league["schedule"]),
        season["hca"],
        season["sigma"],
        200,
        season["seed"],
    )
    assert (wins.sum(axis=1) == len(league["schedule"])).all()


def test_season_game_chances_are_the_normal_margin_model() -> None:
    season = _committed("season.json")
    for case in season["games"]:
        fresh = game_win_prob(
            [case["netHome"]], [case["netAway"]], [case["n"]], season["hca"], season["sigma"]
        )
        assert fresh[0] == pytest.approx(case["expected"], rel=1e-12, abs=1e-15)


def test_season_stored_numbers_equal_a_fresh_run() -> None:
    fresh = golden.build_season()
    saved = _committed("season.json")
    for key in ("mean", "lo", "hi", "meanSe", "sd", "sdSe", "loShare", "hiShare"):
        assert saved["expected"][key] == pytest.approx(fresh["expected"][key], rel=1e-12)
    assert all(se > 0 for se in saved["expected"]["meanSe"])
