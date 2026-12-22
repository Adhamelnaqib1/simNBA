"""Tests for the league-average era regression: fit, interval and what-if translation.

The synthetic league plants the translation the model should recover: a league-change shift of
1.0, a stretch of 0.5, an environment effect of 0.1 on pace, and ageing. Rates carry noise whose
variance scales with 1000/minutes, the interval's variance term. Held-out players are never
passed to the fit except through the league means, which the caller supplies.
"""

from __future__ import annotations

import json
import math

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba import era_data
from simnba import era_regression as er
from simnba import era_translate as et
from simnba.config import season_start_year

ENV = er.ENV
SEASONS = [f"{year}-{(year + 1) % 100:02d}" for year in range(1990, 2010)]
ERA_OF = {season: 0 if i < 10 else 1 for i, season in enumerate(SEASONS)}
PLANTED_SHIFT = 1.0
PLANTED_STRETCH = 0.5
PLANTED_ENV = 0.1
PLANTED_AGE = 0.2


def _world(
    seed: int, n_players: int = 200, noise: float = 0.3
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return ``(box, means, env)`` for a planted league of ``n_players`` players.

    Rate per 36 for a player in season ``j``: ``m_j + e_i * sqrt(m_j / m_0)`` plus the planted
    environment effect on pace, ageing, and noise with variance ``noise**2 * 1000 / minutes``.

    Source-rate noise attenuates the planted stretch (errors in variables). At noise 0.3,
    attenuation is slight (mean 0.482 over 25 seeds), but the seed-to-seed sd is 0.073, so about
    one seed in five misses 0.5 by more than 0.1. Noise 0.1 keeps the recovery check sharp.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(len(SEASONS), dtype=float)
    # League means move by at most about 8%, where the linear translation is accurate.
    means = pd.Series(12.0 + 0.5 * np.sin(t), index=SEASONS, name="pts")
    env = pd.DataFrame(rng.normal(size=(len(SEASONS), len(ENV))), index=SEASONS, columns=ENV)
    z = ((env - env.mean()) / env.std(ddof=0)).to_numpy()
    years = np.array([season_start_year(s) for s in SEASONS], dtype=float)
    ability = rng.normal(0.0, 3.0, size=n_players)
    birth = rng.integers(1955, 1975, size=n_players).astype(float)
    rows = []
    for pid in range(n_players):
        for j, season in enumerate(SEASONS):
            if rng.random() > 0.7:
                continue
            minutes = float(rng.integers(600, 2001))
            rate = (
                means.iloc[j]
                + ability[pid] * math.sqrt(means.iloc[j] / means.iloc[0])
                + PLANTED_ENV * z[j, 0]
                + PLANTED_AGE * (years[j] - birth[pid]) / 10.0
                + rng.normal(0.0, noise * math.sqrt(1000.0 / minutes))
            )
            rows.append((season, pid, rate * minutes / 36.0, minutes))
    box = pd.DataFrame(rows, columns=["season", "player_id", "pts", "min_pts"])
    return box, means, env


def _hand_world() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, set[int], set[int]]:
    """Planted league with four held-out players, unequal minutes and a non-constant league."""
    box, means, env = _world(seed=8, n_players=60)
    held = {0, 4, 8, 12}
    return box, means, env, set(box.player_id) - held, held


def _model(**overrides: object) -> er.EraRegression:
    """Return a model with no environment terms, unit interval centre and fixed variance."""
    fields: dict[str, object] = {
        "stat": "pts",
        "shift": 1.0,
        "stretch": 0.0,
        "env_coef": dict.fromkeys(ENV, 0.0),
        "env_rel_coef": dict.fromkeys(ENV, 0.0),
        "nuisance": dict.fromkeys(er.NUISANCE, 0.0),
        "lam": math.inf,
        "env_mean": dict.fromkeys(ENV, 0.0),
        "env_sd": dict.fromkeys(ENV, 1.0),
        "mean_sd": 1.0,
        "intercept": 0.0,
        "slope": 1.0,
        "var_coef": dict.fromkeys(et.VAR_TERMS, 0.01),
        "q_lo": -1.96,
        "q_hi": 1.96,
        "n_pairs": 10,
        "n_cross": 4,
        "n_players": 3,
        "seed": 42,
    }
    fields.update(overrides)
    return er.EraRegression(**fields)  # type: ignore[arg-type]


def _state(mean: float, env_value: float = 0.0) -> er.LeagueState:
    return er.LeagueState(mean=mean, env=dict.fromkeys(ENV, env_value))


def _league_con(team_rows: str, player_rows: str) -> duckdb.DuckDBPyConnection:
    """Return an in-memory DuckDB with the two game-log tables the league features read."""
    con = duckdb.connect(":memory:")
    con.execute(
        'CREATE TABLE raw_leaguegamelog__t (season VARCHAR, "min" INTEGER, wl VARCHAR, '
        "fga DOUBLE, fta DOUBLE, oreb DOUBLE, tov DOUBLE, pts DOUBLE)"
    )
    con.execute(
        'CREATE TABLE raw_leaguegamelog__p (season VARCHAR, player_id INTEGER, "min" DOUBLE, '
        "pts DOUBLE, fga DOUBLE, fta DOUBLE, fgm DOUBLE, fg3m DOUBLE, fg3a DOUBLE, "
        "oreb DOUBLE, dreb DOUBLE, tov DOUBLE, ast DOUBLE, stl DOUBLE, blk DOUBLE, "
        "pf DOUBLE, ftm DOUBLE)"
    )
    con.execute(f"INSERT INTO raw_leaguegamelog__t VALUES {team_rows}")
    con.execute(f"INSERT INTO raw_leaguegamelog__p VALUES {player_rows}")
    return con


def test_constants() -> None:
    assert er.ENV == ("pace", "ortg", "fg3_pct", "fg3a_share")
    assert er.LAMBDAS == (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, math.inf)


def test_league_means_per_36_over_minutes_with_zero_minutes_dropped() -> None:
    box = pd.DataFrame(
        {
            "season": ["2000-01", "2000-01", "2000-01", "2001-02"],
            "player_id": [1, 2, 3, 1],
            "pts": [10.0, 5.0, 7.0, 20.0],
            "min_pts": [18.0, 12.0, 0.0, 36.0],
        }
    )
    means = er.league_means(box, "pts")
    assert means.index.tolist() == ["2000-01", "2001-02"]
    assert means["2000-01"] == pytest.approx(36.0 * 15.0 / 30.0, abs=1e-12)
    assert means["2001-02"] == pytest.approx(20.0, abs=1e-12)


def test_league_state_reads_one_season() -> None:
    env = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], index=["2000-01"], columns=list(ENV))
    means = pd.Series([11.0], index=["2000-01"])
    state = er.league_state(env, means, "2000-01")
    assert state.mean == 11.0
    assert dict(state.env) == {"pace": 1.0, "ortg": 2.0, "fg3_pct": 3.0, "fg3a_share": 4.0}


def test_league_env_matches_pace_and_ortg_by_hand() -> None:
    con = _league_con(
        "('2000-01', 240, 'W', 90, 20, 10, 12, 100), "
        "('2000-01', 240, 'L', 80, 10, 8, 14, 90), "
        "('2001-02', 240, 'W', 85, 15, 9, 11, NULL)",
        "('2000-01', 1, 30, 20, 10, 4, 8, 2, 5, 2, 6, 3, 4, 1, 1, 2, 3), "
        "('2001-02', 1, 30, 20, 10, 4, 8, 2, 5, 2, 6, 3, 4, 1, 1, 2, 3)",
    )
    env = er.league_env(con, ["2000-01", "2001-02"], 0.44)
    assert env.index.tolist() == ["2000-01", "2001-02"]
    assert env.loc["2000-01", "n_used"] == 2
    poss = (90 + 0.44 * 20 - 10 + 12) + (80 + 0.44 * 10 - 8 + 14)
    assert env.loc["2000-01", "ortg"] == pytest.approx(100 * (100 + 90) / poss, abs=1e-9)
    # 2001-02 has a usable pace row (fga, fta, oreb, tov present) but NULL pts, so no ORtg.
    assert env.loc["2001-02", "n_used"] == 1
    assert math.isfinite(env.loc["2001-02", "pace"])
    assert math.isnan(env.loc["2001-02", "ortg"])


def test_league_env_pace_is_league_pace() -> None:
    con = _league_con(
        "('2000-01', 240, 'W', 90, 20, 10, 12, 100)",
        "('2000-01', 1, 30, 20, 10, 4, 8, 2, 5, 2, 6, 3, 4, 1, 1, 2, 3)",
    )
    env = er.league_env(con, ["2000-01"], 0.44)
    expected = era_data.league_pace(con, ["2000-01"], 0.44).set_index("season")
    assert env.loc["2000-01", "pace"] == pytest.approx(expected.loc["2000-01", "pace"], abs=1e-12)


def test_recovers_planted_shift_stretch_and_environment_effect() -> None:
    box, means, env = _world(seed=1, noise=0.1)
    model, _, _ = er.fit_regression(box, "pts", set(box.player_id), env, means, ERA_OF, seed=42)
    assert model.shift == pytest.approx(PLANTED_SHIFT, abs=0.1)
    assert model.stretch == pytest.approx(PLANTED_STRETCH, abs=0.1)
    assert model.env_coef["pace"] == pytest.approx(PLANTED_ENV, abs=0.03)


def test_pure_noise_environment_is_shrunk() -> None:
    box, means, env = _world(seed=2)
    rng = np.random.default_rng(7)
    noise_env = pd.DataFrame(rng.normal(size=env.shape), index=env.index, columns=ENV)
    model, _, _ = er.fit_regression(box, "pts", set(box.player_id), noise_env, means, ERA_OF)
    assert model.lam >= 1.0
    assert max(abs(v) for v in model.env_coef.values()) < PLANTED_ENV / 2


def test_constant_environment_picks_infinite_lambda() -> None:
    """Every lambda ties when the environment never moves, so the largest (inf) is chosen."""
    box, means, env = _world(seed=3)
    flat = env.assign(**{k: 0.5 for k in ENV})
    model, cv, _ = er.fit_regression(box, "pts", set(box.player_id), flat, means, ERA_OF)
    assert model.lam == math.inf
    assert np.allclose(cv["mse"].to_numpy(), cv["mse"].iloc[0], rtol=1e-9)


def test_zero_column_does_not_divide_by_zero() -> None:
    box, means, env = _world(seed=3)
    flat = env.assign(fg3a_share=0.5)
    model, cv, units = er.fit_regression(box, "pts", set(box.player_id), flat, means, ERA_OF)
    assert all(math.isfinite(v) for v in model.env_coef.values())
    assert np.isfinite(cv["mse"].to_numpy()).all()
    assert np.isfinite(units["pred_regression"].to_numpy()).all()


def test_season_with_missing_pace_is_in_no_pair() -> None:
    box, means, env = _world(seed=10, n_players=80)
    gap_season = SEASONS[3]
    env = env.copy()
    env.loc[gap_season, "pace"] = np.nan
    held = set(range(0, 80, 4))
    train = set(box.player_id) - held
    _, _, units = er.fit_regression(box, "pts", train, env, means, ERA_OF)
    assert gap_season not in set(units["season_s"]) | set(units["season_t"])
    model, _, _ = er.fit_regression(box, "pts", train, env, means, ERA_OF)
    backtest = er.backtest_units(box, "pts", model, train, held, env, means, ERA_OF)
    assert len(backtest) > 0
    assert gap_season not in set(backtest["season_s"]) | set(backtest["season_t"])


def test_no_league_change_returns_source_rate_exactly() -> None:
    model = _model(stretch=0.5, env_coef=dict.fromkeys(ENV, 0.3))
    same = _state(12.0, env_value=0.7)
    point, lo, hi = model.predict(9.25, 1000.0, same, same)
    assert point == 9.25
    assert lo <= point <= hi


def test_unit_shift_and_stretch_equal_the_league_ratio() -> None:
    model = _model(shift=1.0, stretch=1.0)
    point = model.point(8.0, _state(10.0), _state(13.0))
    assert point == pytest.approx(8.0 * 13.0 / 10.0, abs=1e-12)


def test_unit_shift_without_stretch_adds_league_change() -> None:
    model = _model(shift=1.0, stretch=0.0)
    assert model.point(8.0, _state(10.0), _state(13.0)) == pytest.approx(11.0, abs=1e-12)


def test_point_is_clipped_at_zero() -> None:
    model = _model(shift=1.0, stretch=0.0)
    assert model.point(2.0, _state(10.0), _state(4.0)) == 0.0


def test_interval_lower_end_is_floored_at_zero() -> None:
    """Centre plus q_lo * sigma below zero gives lo == 0, while the point stays put."""
    model = _model(intercept=-10.0, slope=1.0)
    point, lo, hi = model.predict(5.0, 1000.0, _state(10.0), _state(10.0))
    assert point == 5.0
    assert lo == 0.0
    assert hi >= point


def test_interval_widens_with_league_distance_and_fewer_minutes() -> None:
    model = _model()
    near = model.predict(10.0, 1000.0, _state(10.0), _state(10.0, env_value=0.0))
    far = model.predict(10.0, 1000.0, _state(10.0), _state(10.0, env_value=2.0))
    assert (far[2] - far[1]) > (near[2] - near[1])
    many = model.predict(10.0, 2000.0, _state(10.0), _state(10.0))
    few = model.predict(10.0, 200.0, _state(10.0), _state(10.0))
    assert (few[2] - few[1]) > (many[2] - many[1])


def test_predict_rejects_bad_input() -> None:
    model = _model()
    ok = _state(10.0)
    with pytest.raises(ValueError):
        model.predict(10.0, 0.0, ok, ok)
    with pytest.raises(ValueError):
        model.predict(10.0, math.nan, ok, ok)
    with pytest.raises(ValueError):
        model.predict(10.0, -5.0, ok, ok)
    with pytest.raises(ValueError):
        model.predict(10.0, 1000.0, _state(0.0), ok)
    with pytest.raises(ValueError):
        model.predict(10.0, 1000.0, ok, _state(math.inf))
    with pytest.raises(ValueError):
        model.predict(math.nan, 1000.0, ok, ok)


def test_league_state_missing_key_and_negative_rate_raise() -> None:
    model = _model()
    partial = er.LeagueState(mean=10.0, env={"pace": 0.0, "ortg": 0.0, "fg3_pct": 0.0})
    with pytest.raises(ValueError, match="fg3a_share"):
        model.predict(10.0, 1000.0, _state(10.0), partial)
    with pytest.raises(ValueError, match="non-negative"):
        model.predict(-1.0, 1000.0, _state(10.0), _state(10.0))
    with pytest.raises(ValueError, match="non-negative"):
        model.point(-1.0, _state(10.0), _state(10.0))


def test_model_round_trips_through_json_with_infinite_lambda() -> None:
    model = _model(lam=math.inf)
    payload = json.loads(json.dumps(model.to_dict()))
    assert payload["lam"] == "inf"
    assert er.EraRegression.from_dict(payload) == model
    finite = _model(lam=10.0)
    assert er.EraRegression.from_dict(json.loads(json.dumps(finite.to_dict()))) == finite


def test_fit_fails_without_cross_era_pairs() -> None:
    box, means, env = _world(seed=4, n_players=40)
    one_era = dict.fromkeys(SEASONS, 0)
    with pytest.raises(ValueError):
        er.fit_regression(box, "pts", set(box.player_id), env, means, one_era)


def test_held_out_rows_do_not_change_the_fit() -> None:
    box, means, env = _world(seed=5, n_players=120)
    held = set(range(0, 120, 5))
    train = set(box.player_id) - held
    base = er.fit_regression(box, "pts", train, env, means, ERA_OF)
    changed = box.copy()
    mask = changed.player_id.isin(held)
    changed.loc[mask, "pts"] = changed.loc[mask, "pts"] * 50.0 + 7.0
    other = er.fit_regression(changed, "pts", train, env, means, ERA_OF)
    assert base[0] == other[0]
    pd.testing.assert_frame_equal(base[1], other[1])
    pd.testing.assert_frame_equal(base[2], other[2])
    assert not set(base[2]["player_id"]) & held
    dropped = box.loc[~mask]
    without = er.fit_regression(dropped, "pts", train, env, means, ERA_OF)
    assert base[0] == without[0]


def test_backtest_rejects_overlapping_players_and_wrong_stat() -> None:
    box, means, env = _world(seed=11, n_players=60)
    held = set(range(0, 60, 4))
    train = set(box.player_id) - held
    model, _, _ = er.fit_regression(box, "pts", train, env, means, ERA_OF)
    with pytest.raises(ValueError, match="both training and held-out"):
        er.backtest_units(box, "pts", model, train, held | {1}, env, means, ERA_OF)
    with pytest.raises(ValueError, match="model is for 'pts'"):
        er.backtest_units(box, "fga", model, train, held, env, means, ERA_OF)


def test_rank_names_a_missing_reference_season() -> None:
    refs = {"2000-01": et.build_reference(np.array([10.0, 12.0]), np.array([1.0, 1.0]))}
    with pytest.raises(ValueError, match="2001-02"):
        er._rank(
            refs,
            np.array(["2000-01"], dtype=object),
            np.array(["2001-02"], dtype=object),
            np.array([10.0]),
            np.array([1000.0]),
        )


def test_planted_interval_covers_about_95_percent_of_held_out_pairs() -> None:
    box, means, env = _world(seed=6, n_players=300)
    held = set(range(0, 300, 5))
    train = set(box.player_id) - held
    model, _, _ = er.fit_regression(box, "pts", train, env, means, ERA_OF)
    units = er.backtest_units(box, "pts", model, train, held, env, means, ERA_OF)
    assert len(units) > 200
    covered = (units["y"] >= units["lo"]) & (units["y"] <= units["hi"])
    coverage = float(covered.mean())
    assert 0.93 <= coverage <= 0.97, coverage


def test_backtest_units_have_the_contract_columns_and_forward_cross_pairs() -> None:
    box, means, env = _world(seed=8, n_players=120)
    held = set(range(0, 120, 4))
    train = set(box.player_id) - held
    model, _, _ = er.fit_regression(box, "pts", train, env, means, ERA_OF)
    units = er.backtest_units(box, "pts", model, train, held, env, means, ERA_OF)
    assert list(units.columns) == er.BACKTEST_COLS
    assert set(units["player_id"]) <= held
    start_s = units["season_s"].map(season_start_year)
    start_t = units["season_t"].map(season_start_year)
    assert (start_s < start_t).all()
    assert (units["season_s"].map(ERA_OF) != units["season_t"].map(ERA_OF)).all()
    assert (units["lo"] <= units["pred_regression"]).all()
    assert (units["pred_regression"] <= units["hi"]).all()


def test_backtest_matches_hand_computed_values() -> None:
    """Every backtest column, row by row, from the plan's formulas with non-zero coefficients.

    The nuisance block is set to 5.0 and must not move any translation, which checks that the
    translation uses only the league terms.
    """
    box, means, env, train, held = _hand_world()
    env = env.assign(pace=env.pace + 20.0)
    model = _model(
        stretch=0.4,
        env_coef=dict(zip(ENV, (0.3, -0.2, 0.1, 0.0), strict=True)),
        env_rel_coef=dict(zip(ENV, (0.5, 0.0, -0.6, 0.2), strict=True)),
        nuisance=dict.fromkeys(er.NUISANCE, 5.0),
        intercept=1.5,
        slope=0.8,
        mean_sd=0.3,
        var_coef=dict.fromkeys(et.VAR_TERMS, 0.01),
    )
    units = er.backtest_units(box, "pts", model, train, held, env, means, ERA_OF)
    rates = et.rates(box, "pts")
    refs = et.build_refs(rates, train)
    look = rates.set_index(["player_id", "season"])
    expected_pairs = 0
    for pid in held:
        seasons = sorted(box.loc[box.player_id == pid, "season"], key=season_start_year)
        for i, s in enumerate(seasons):
            for t in seasons[i + 1 :]:
                expected_pairs += ERA_OF[s] != ERA_OF[t]
    assert len(units) == expected_pairs > 0

    for row in units.itertuples():
        rs, ms = look.loc[(row.player_id, row.season_s)][["rate", "weight"]]
        rt, mt = look.loc[(row.player_id, row.season_t)][["rate", "weight"]]
        m_s, m_t = means[row.season_s], means[row.season_t]
        dz = (env.loc[row.season_t] - env.loc[row.season_s])[list(ENV)].to_numpy(float)
        rel, d = rs / m_s - 1, m_t - m_s
        dz_coef = np.array([0.3, -0.2, 0.1, 0.0])
        dz_rel_coef = np.array([0.5, 0.0, -0.6, 0.2])
        p = max(0.0, rs + d + 0.4 * rel * d + dz @ dz_coef + rel * (dz @ dz_rel_coef))
        dist = math.sqrt((np.sum(dz**2) + (d / 0.3) ** 2) / 5)
        h = 1000 / ms + 1000 / mt
        sigma = math.sqrt(0.01 * (1 + dist + h + p * p))
        centre = 1.5 + 0.8 * p
        assert row.pred_regression == pytest.approx(p, rel=1e-9)
        assert row.distance == pytest.approx(dist, rel=1e-9)
        assert row.lo == pytest.approx(min(p, max(0.0, centre - 1.96 * sigma)), rel=1e-9)
        assert row.hi == pytest.approx(max(p, centre + 1.96 * sigma), rel=1e-9)
        assert row.min_s == pytest.approx(ms) and row.min_t == pytest.approx(mt)
        assert row.weight == pytest.approx(ms * mt / (ms + mt), rel=1e-12)
        assert row.y == pytest.approx(rt)
        assert row.pred_raw == pytest.approx(rs)
        pace_s, pace_t = env.pace[row.season_s], env.pace[row.season_t]
        assert row.pred_pace == pytest.approx(rs * pace_t / pace_s, rel=1e-12)
        u = refs[row.season_s].outsider_midrank([rs], [ms])
        assert row.pred_rank == pytest.approx(refs[row.season_t].quantile(u)[0], rel=1e-9)
        assert row.stat == "pts"


def test_fit_matches_direct_plan_definition() -> None:
    """Recompute the cv table, coefficients, interval and fold rank from the plan's formulas.

    Independent of the module's private helpers: pairs, design, ridge, era hiding, the
    out-of-fold centre, and the rank references are rebuilt here from the written definitions.
    The interval centre uses the plan-named ``era_translate._fit_centre_and_variance``.
    """
    box, means, env = _world(seed=9, n_players=60, noise=1.0)
    ids = sorted(set(box.player_id))
    model, cv, units = er.fit_regression(box, "pts", ids, env, means, ERA_OF)
    draw = np.random.default_rng(42).permutation(len(ids)) % 5
    fold = dict(zip(ids, draw.tolist(), strict=True))

    rates = et.rates(box, "pts")
    pairs = rates.merge(rates, on="player_id", suffixes=("_s", "_t"))
    pairs = pairs[pairs.season_s != pairs.season_t].reset_index(drop=True)
    z = (env - env.mean()) / env.std(ddof=0)
    start = {s: season_start_year(s) for s in SEASONS}
    first = box.groupby("player_id").season.min().map(start)
    m_s = pairs.season_s.map(means).to_numpy(float)
    m_t = pairs.season_t.map(means).to_numpy(float)
    rel = pairs.rate_s.to_numpy(float) / m_s - 1
    d = m_t - m_s
    dz = z.loc[pairs.season_t].to_numpy(float) - z.loc[pairs.season_s].to_numpy(float)
    gap = (pairs.season_t.map(start) - pairs.season_s.map(start)).to_numpy(float) / 10
    f0 = pairs.player_id.map(first).to_numpy(float)
    ys = pairs.season_s.map(start).to_numpy(float)
    yt = pairs.season_t.map(start).to_numpy(float)
    design = np.column_stack(
        [
            d,
            rel * d,
            dz,
            rel[:, None] * dz,
            gap,
            ((yt - f0) ** 2 - (ys - f0) ** 2) / 100,
            rel,
            rel * np.abs(gap),
            rel * gap,
        ]
    )
    w = (pairs.weight_s * pairs.weight_t / (pairs.weight_s + pairs.weight_t)).to_numpy(float)
    rs = pairs.rate_s.to_numpy(float)
    rt = pairs.rate_t.to_numpy(float)
    era_s = pairs.season_s.map(ERA_OF).to_numpy()
    era_t = pairs.season_t.map(ERA_OF).to_numpy()
    fold_of = pairs.player_id.map(fold).to_numpy()
    cross = era_s != era_t

    def ridge(rows: np.ndarray, lam: float) -> np.ndarray:
        inf = math.isinf(lam)
        cols = np.r_[0:2, 10:15] if inf else np.arange(15)
        x = design[rows][:, cols]
        wr = w[rows]
        scale2 = (wr[:, None] * x**2).sum(axis=0) / wr.sum()
        penalty = (
            np.zeros(len(cols)) if inf else np.r_[np.zeros(2), np.full(8, lam), np.zeros(5)][cols]
        )
        gram = (x * wr[:, None]).T @ x / wr.sum() + np.diag(penalty * scale2)
        rhs = (x * wr[:, None]).T @ (rt - rs)[rows] / wr.sum()
        out = np.zeros(15)
        out[cols] = np.linalg.solve(gram, rhs)
        return out

    mse = []
    for lam in er.LAMBDAS:
        pred = np.full(len(w), np.nan)
        for hidden in np.unique(era_t[cross]):
            for k in range(5):
                score = cross & (era_t == hidden) & (fold_of == k)
                fit = (era_s != hidden) & (era_t != hidden) & (fold_of != k)
                pred[score] = np.maximum(0.0, rs + design[:, :10] @ ridge(fit, lam)[:10])[score]
        mse.append(float(np.sum(w[cross] * (pred[cross] - rt[cross]) ** 2) / w[cross].sum()))
    np.testing.assert_allclose(cv["mse"].to_numpy(), mse, rtol=1e-6)
    best = max(i for i, v in enumerate(mse) if v <= min(mse) * (1 + 1e-12))
    assert model.lam == er.LAMBDAS[best]

    coef = ridge(np.ones(len(w), dtype=bool), model.lam)
    np.testing.assert_allclose(
        [
            model.shift,
            model.stretch,
            *model.env_coef.values(),
            *model.env_rel_coef.values(),
            *model.nuisance.values(),
        ],
        coef,
        atol=1e-7,
    )

    oof = np.empty(len(w))
    for k in range(5):
        oof[fold_of == k] = np.maximum(
            0.0, rs + design[:, :10] @ ridge(fold_of != k, model.lam)[:10]
        )[fold_of == k]
    distance = np.sqrt(((dz**2).sum(axis=1) + (d / means.std(ddof=0)) ** 2) / 5)
    h = 1000 / pairs.weight_s.to_numpy(float) + 1000 / pairs.weight_t.to_numpy(float)
    a, b, c = et._fit_centre_and_variance(oof, rt, distance, h)
    sigma = np.sqrt(c[0] + c[1] * distance + c[2] * h + c[3] * oof**2)
    q_lo, q_hi = np.quantile(((rt - a - b * oof) / sigma)[cross], [0.025, 0.975])
    np.testing.assert_allclose(
        [model.intercept, model.slope, model.q_lo, model.q_hi], [a, b, q_lo, q_hi], atol=1e-5
    )

    rank_refs = {k: et.build_refs(rates, [pid for pid in ids if fold[pid] != k]) for k in range(5)}
    by_key = rates.set_index(["player_id", "season"])
    assert len(units) == int(cross.sum())
    for row in units.itertuples():
        refs = rank_refs[fold[row.player_id]]
        src = by_key.loc[(row.player_id, row.season_s)]
        u = refs[row.season_s].outsider_midrank([src.rate], [src.weight])
        assert row.pred_rank == pytest.approx(refs[row.season_t].quantile(u)[0], rel=1e-9)
        pace_ratio = env.pace[row.season_t] / env.pace[row.season_s]
        assert row.pred_pace == pytest.approx(src.rate * pace_ratio, rel=1e-9)
        dst = by_key.loc[(row.player_id, row.season_t)]
        assert row.y == pytest.approx(dst.rate)
        assert row.pred_raw == pytest.approx(src.rate)
        assert row.weight == pytest.approx(src.weight * dst.weight / (src.weight + dst.weight))
    assert np.average(
        (units.pred_regression - units.y) ** 2, weights=units.weight
    ) == pytest.approx(mse[best], rel=1e-6)
