"""Tests for the system-factor model, identification and table (system_factors.py).

All data is synthetic with planted effects: no real Phase 2 outputs and no network.
"""

from __future__ import annotations

import dataclasses
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from simnba import glm
from simnba import system_factors as sf
from simnba.config import season_start_year, season_str

N_ROLES = 4
N_AXES = 3
TEAMS = list(range(100, 110))
# Six seasons, not five: sklearn's GroupKFold deals equal-size groups out round-robin, so with
# five consecutive rows per player every fold would hold exactly one season and a season column
# would be unseen in training.
SEASONS = ["2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23"]

# (r, j) -> planted beta. Role 3 never moves, so its term is unidentified and must stay at 0
# even though the data-generating process gives it a real effect.
PLANTED: dict[tuple[int, int], float] = {
    (0, 1): math.log(0.8),
    (0, 2): math.log(1.25),
    (1, 1): math.log(1.25),
    (1, 3): math.log(0.8),
    (2, 2): math.log(0.8),
    (2, 3): math.log(1.25),
}
NO_MOVER_TERM = (3, 1)
NO_MOVER_TRUTH = math.log(1.25)


@dataclasses.dataclass
class World:
    exposure: pd.DataFrame
    ages: pd.DataFrame
    roles: pd.DataFrame
    systems: pd.DataFrame


def _systems_frame(
    seasons: list[str], teams: list[int], axes_o: np.ndarray, axes_d: np.ndarray
) -> pd.DataFrame:
    rows = []
    for side, axes in (("O", axes_o), ("D", axes_d)):
        for season in seasons:
            for ti, team in enumerate(teams):
                row: dict[str, Any] = {
                    "season": season,
                    "team_id": team,
                    "side": side,
                    "tier": "box",
                    "unit": "team_season",
                    "segment": 1,
                    "coach": f"coach{team}",
                }
                for j in range(1, N_AXES + 1):
                    row[f"axis_{j}"] = axes[ti, j - 1]
                row["axis_4"] = np.nan  # axes beyond the model's own count are NaN
                rows.append(row)
    return pd.DataFrame(rows)


def make_world(
    seed: int = 7,
    n_per_role: int = 60,
    seasons: list[str] | None = None,
    teams: list[int] | None = None,
    n_movers: dict[int, int] | None = None,
    beta_scale: float = 1.0,
) -> World:
    """Players of 4 hard roles move between teams; role 3 players never change team.

    `n_movers` caps how many players of a role move (the rest stay on their home team);
    the default is everyone but role 3. `beta_scale` multiplies every planted beta (0 plants none).

    Team style axes are fixed per team across seasons, so a role-3 player's x columns are
    constant within the player and absorbed by the player effect (no identification).
    """
    seasons = seasons or SEASONS
    teams = teams or TEAMS
    rng = np.random.default_rng(seed)
    axes_o = rng.normal(size=(len(teams), N_AXES))
    axes_d = rng.normal(size=(len(teams), N_AXES))
    beta = np.zeros((N_ROLES, N_AXES))
    for (r, j), b in {**PLANTED, NO_MOVER_TERM: NO_MOVER_TRUTH}.items():
        beta[r, j - 1] = b * beta_scale
    a2 = -0.01
    exp_rows, age_rows, role_rows = [], [], []
    pid = 0
    movers_of = {r: n_per_role for r in range(N_ROLES - 1)} | {N_ROLES - 1: 0}
    movers_of |= n_movers or {}
    for r in range(N_ROLES):
        for k in range(n_per_role):
            pid += 1
            moves = k < movers_of[r]
            alpha = rng.normal(1.5, 0.3)
            age0 = rng.integers(21, 30)
            home = int(rng.integers(len(teams)))
            for si, season in enumerate(seasons):
                ti = int(rng.integers(len(teams))) if moves else home
                poss = float(rng.uniform(1000, 3000))
                age = float(age0 + si)
                z = (age - 27.0) / 4.0
                log_rate = alpha + 0.05 * si + a2 * z**2 + float(beta[r] @ axes_o[ti])
                log_rate_d = alpha + 0.05 * si + a2 * z**2 + float(beta[r] @ axes_d[ti])
                exp_rows.append(
                    {
                        "season": season,
                        "player_id": pid,
                        "team_id": teams[ti],
                        "poss": poss,
                        "pts": float(rng.poisson(poss / 100 * math.exp(log_rate))),
                        "dreb": float(rng.poisson(poss / 100 * math.exp(log_rate_d))),
                    }
                )
                age_rows.append({"season": season, "player_id": pid, "age": age})
                p = {f"modern_p_{k}": float(k == r) for k in range(N_ROLES)}
                role_rows.append(
                    {
                        "season": season,
                        "player_id": pid,
                        "tier": "full",
                        "best_tier": "full",
                        **p,
                    }
                )
    return World(
        pd.DataFrame(exp_rows),
        pd.DataFrame(age_rows),
        pd.DataFrame(role_rows),
        _systems_frame(seasons, teams, axes_o, axes_d),
    )


def _design(world: World, stat: str = "pts") -> sf.Design:
    return sf.build_design(world.exposure, world.ages, world.roles, world.systems, stat)


@pytest.fixture(scope="module")
def world() -> World:
    return make_world()


@pytest.fixture(scope="module")
def recovered(world: World) -> sf.FactorFit:
    return sf.fit_system_factors(_design(world), B=40)


def _beta_of(fit: sf.FactorFit, term: tuple[int, int]) -> float:
    return float(fit.fit.coef[fit.design.columns.index(f"b_r{term[0]}_j{term[1]}")])


# ---------------------------------------------------------------- recovery


def test_recovery_planted_terms(
    recovered: sf.FactorFit, capsys: pytest.CaptureFixture[str]
) -> None:
    fit = recovered
    assert fit.fit.converged
    est = {t: _beta_of(fit, t) for t in fit.design.terms}
    with capsys.disabled():
        print()
        for t, truth in PLANTED.items():
            print(f"  planted {t}: truth {truth:+.4f} est {est[t]:+.4f}")
        print(
            f"  no-mover {NO_MOVER_TERM}: truth {NO_MOVER_TRUTH:+.4f} est {est[NO_MOVER_TERM]:+.4f}"
        )
    for t, truth in PLANTED.items():
        assert abs(est[t] - truth) < 0.05, (t, est[t], truth)
    # Unplanted terms of the roles that move stay near 0.
    for t in fit.design.terms:
        if t not in PLANTED and t[0] != N_ROLES - 1:
            assert abs(est[t]) < 0.05, (t, est[t])


def test_recovery_no_mover_term_stays_at_zero(recovered: sf.FactorFit) -> None:
    for j in range(1, N_AXES + 1):
        assert abs(_beta_of(recovered, (N_ROLES - 1, j))) < 0.02


def test_recovery_intervals_have_the_right_shape(recovered: sf.FactorFit) -> None:
    fit = recovered
    assert fit.boot.shape == (40, len(fit.design.terms))
    w = np.exp(fit.boot)
    for t in PLANTED:
        lo, hi = np.nanpercentile(w[:, fit.design.terms.index(t)], [2.5, 97.5])
        assert lo < math.exp(_beta_of(fit, t)) < hi, t


# A test tolerance, not a model parameter. Over 50 independent worlds (seeds 8-57) the 95%
# percentile interval covered the planted terms 90.7% of the time at B=40 (a B=40 percentile
# interval sits near the 2nd order statistic, so ~90% is its ceiling) and 92.3% at B=200;
# bootstrap SD matched the Monte Carlo SD (ratio 1.00) and shrinkage bias was ~0.17 SD.
# Seeds 0-7, used here, are an unlucky draw (38/48 = 0.79). This bound only catches gross
# breakage (a halved bootstrap SD gives ~0.63).
MIN_COVERAGE_RATE = 0.70
N_COVERAGE_WORLDS = 8


def test_recovery_interval_coverage_rate_across_worlds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    hits = total = 0
    for seed in range(N_COVERAGE_WORLDS):
        fit = sf.fit_system_factors(_design(make_world(seed=seed)), B=40)
        for t, truth in PLANTED.items():
            lo, hi = np.nanpercentile(np.exp(fit.boot[:, fit.design.terms.index(t)]), [2.5, 97.5])
            hits += lo <= math.exp(truth) <= hi
            total += 1
            assert abs(_beta_of(fit, t) - truth) < 0.05, (seed, t)
    with capsys.disabled():
        print(f"  coverage {hits}/{total} = {hits / total:.3f} over {N_COVERAGE_WORLDS} worlds")
    assert hits / total >= MIN_COVERAGE_RATE


# Test tolerance, not a model parameter: measured ratios 1.00-1.15 across worlds 0, 3, 7.
BOOT_SD_RATIO_BOUNDS = (0.8, 1.25)


def test_bootstrap_sd_matches_monte_carlo_sd() -> None:
    # Fresh Poisson noise on the fitted means with the design fixed gives the true sampling SD
    # of beta-hat at the selected lambda; the player-cluster bootstrap must match it.
    d = _design(make_world(seed=7))
    fit = sf.fit_system_factors(d, B=40)
    mu = np.exp(d.offset + d.x @ fit.fit.coef)
    rng = np.random.default_rng(0)
    k = [d.terms.index(t) for t in PLANTED]
    draws = []
    for _ in range(30):
        g = glm.fit_poisson(
            d.x, rng.poisson(mu).astype(float), d.offset, d.penalized, fit.lam, x0=fit.fit.coef
        )
        assert g.converged
        draws.append(g.coef[d.term_start :][k])
    mc_sd = np.std(np.array(draws), axis=0, ddof=1).mean()
    boot_sd = np.nanstd(fit.boot[:, k], axis=0, ddof=1).mean()
    lo, hi = BOOT_SD_RATIO_BOUNDS
    assert lo < boot_sd / mc_sd < hi


def test_fit_records_seed_lambda_and_overdispersion(recovered: sf.FactorFit) -> None:
    assert recovered.seed == 42
    assert recovered.B == 40
    assert recovered.lam in set(recovered.cv_table["lam"])
    assert recovered.n_boot_failed == int(np.isnan(recovered.boot).any(axis=1).sum())
    assert np.isfinite(recovered.pearson_phi) and recovered.pearson_phi > 0
    assert recovered.lam_at_edge == bool(recovered.cv_table["at_edge"].any())


def _information_by_hand(d: sf.Design) -> np.ndarray:
    """Within-player Fisher information of each penalized column at the rate start."""
    x = d.x.toarray()
    mu = np.exp(d.offset + x @ sf.rate_start(d))
    out = []
    for j in np.flatnonzero(d.penalized):
        total = float(np.sum(mu * x[:, j] ** 2))
        for i in range(len(d.players)):
            rows = d.groups_player == i
            total -= float(np.sum(mu[rows] * x[rows, j])) ** 2 / float(np.sum(mu[rows]))
        out.append(total)
    return np.array(out)


def test_information_grid_equals_the_formula_by_hand() -> None:
    d = _design(_small())
    info = _information_by_hand(d)
    assert np.median(info) > 0
    expected = np.median(info) / 2.0 * 10.0 ** np.arange(-3.0, 2.01, 0.5)
    grid = sf.information_grid(d)
    assert grid.shape == (11,)
    np.testing.assert_allclose(grid, expected, rtol=1e-9)


def test_grid_exponents_equal_the_old_arange_exactly() -> None:
    np.testing.assert_array_equal(sf._GRID_EXPONENTS, np.arange(-3.0, 2.01, 0.5))


def test_information_grid_raises_when_the_median_column_has_no_information() -> None:
    d = _design(_small())
    keep = sparse.diags((~d.penalized).astype(float))  # zero every penalized column: all I = 0
    flat = dataclasses.replace(d, x=sparse.csr_matrix(d.x @ keep))
    with pytest.raises(ValueError, match="no within-player information"):
        sf.information_grid(flat)


def test_default_grid_is_the_information_grid(recovered: sf.FactorFit) -> None:
    grid = recovered.cv_table["lam"].to_numpy()
    assert grid.size == 11
    np.testing.assert_allclose(grid, sf.information_grid(recovered.design))


def test_explicit_lams_override_the_information_grid(world: World) -> None:
    fit = sf.fit_system_factors(_design(world), lams=[5.0, 50.0], B=2)
    np.testing.assert_array_equal(fit.cv_table["lam"].to_numpy(), [5.0, 50.0])


def test_chosen_lambda_is_not_the_largest_value_when_a_strong_beta_is_planted() -> None:
    fit = sf.fit_system_factors(_design(make_world(seed=7, beta_scale=3.0)), B=2)
    assert fit.lam < fit.cv_table["lam"].max()


def test_chosen_lambda_is_not_the_smallest_value_when_no_beta_is_planted() -> None:
    fit = sf.fit_system_factors(_design(make_world(seed=7, beta_scale=0.0)), B=2)
    assert fit.lam > fit.cv_table["lam"].min()


def test_coef_accessors(recovered: sf.FactorFit) -> None:
    alpha = recovered.alpha()
    delta = recovered.delta()
    beta = recovered.beta()
    assert set(alpha) == set(recovered.design.players)
    assert delta[SEASONS[0]] == 0.0 and set(delta) == set(SEASONS)
    assert set(beta) == set(recovered.design.terms)
    assert beta[(0, 1)] == _beta_of(recovered, (0, 1))
    # Season effects were planted rising by 0.05 per season.
    assert delta[SEASONS[-1]] == pytest.approx(0.25, abs=0.05)
    # a2 was planted as -0.01 on the standardised age scale.
    assert recovered.age2() == pytest.approx(-0.01, abs=0.01)


def test_determinism_under_seed(world: World) -> None:
    lams = [10.0, 100.0]
    a = sf.fit_system_factors(_design(world), lams=lams, B=5, seed=3)
    b = sf.fit_system_factors(_design(world), lams=lams, B=5, seed=3)
    np.testing.assert_array_equal(a.fit.coef, b.fit.coef)
    np.testing.assert_array_equal(a.boot, b.boot)
    assert a.lam == b.lam
    c = sf.fit_system_factors(_design(world), lams=lams, B=5, seed=4)
    assert not np.array_equal(a.boot, c.boot)


def test_nonconverged_full_fit_raises(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    real = glm.fit_poisson

    def bad(*args: Any, **kwargs: Any) -> glm.PoissonFit:
        return dataclasses.replace(real(*args, **kwargs), converged=False)

    monkeypatch.setattr(sf.glm, "fit_poisson", bad)
    monkeypatch.setattr(sf.glm, "cv_lambda", lambda *a, **k: (10.0, pd.DataFrame({"lam": [10.0]})))
    with pytest.raises(RuntimeError, match="did not converge"):
        sf.fit_system_factors(_design(world), lams=[10.0, 100.0], B=2)


def test_cv_nonconverged_at_best_is_zero_when_clean(recovered: sf.FactorFit) -> None:
    assert recovered.cv_nonconverged_at_best == 0


def test_cv_nonconverged_at_best_warns_and_is_recorded(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = glm.cv_lambda

    def flagged(*args: Any, **kwargs: Any) -> tuple[float, pd.DataFrame]:
        best, table = real(*args, **kwargs)
        table.loc[table["lam"] == best, "n_nonconverged"] = 3  # 3 of 5 fold fits at best lam
        return best, table

    monkeypatch.setattr(sf.glm, "cv_lambda", flagged)
    with pytest.warns(RuntimeWarning, match="3 CV fold fits"):
        fit = sf.fit_system_factors(_design(world), lams=[10.0, 100.0], B=2)
    assert fit.cv_nonconverged_at_best == 3


# ---------------------------------------------------------------- shrinkage


def test_sparse_cells_shrink_toward_zero_as_lambda_rises(world: World) -> None:
    d = _design(world)
    norms = []
    for lam in (1.0, 1e3, 1e5, 1e8):
        fit = glm.fit_poisson(d.x, d.y, d.offset, d.penalized, lam)
        assert fit.converged
        norms.append(float(np.linalg.norm(fit.coef[d.penalized])))
    assert norms == sorted(norms, reverse=True)
    assert norms[-1] < 1e-3 * norms[0]


# ---------------------------------------------------------------- design


def test_design_layout(world: World) -> None:
    d = _design(world)
    n = len(world.exposure)
    n_players = world.exposure["player_id"].nunique()
    n_terms = N_ROLES * N_AXES
    assert d.x.shape == (n, n_players + (len(SEASONS) - 1) + 1 + n_terms)
    assert d.columns[:3] == ["a_1", "a_2", "a_3"]
    assert d.columns[n_players] == f"d_{SEASONS[1]}"
    assert d.columns[n_players + len(SEASONS) - 1] == "age2"
    assert d.columns[-n_terms:][0] == "b_r0_j1" and d.columns[-1] == f"b_r{N_ROLES - 1}_j{N_AXES}"
    assert d.terms[0] == (0, 1) and d.terms[-1] == (N_ROLES - 1, N_AXES)
    assert d.penalized.sum() == n_terms and not d.penalized[:-n_terms].any()
    assert d.system_tier == "box" and d.side == "O" and d.stat == "pts"
    assert d.seasons == SEASONS
    np.testing.assert_allclose(d.offset, np.log(world.exposure["poss"] / 100))
    np.testing.assert_array_equal(d.y, world.exposure["pts"])
    assert len(set(d.groups_unit)) == n
    assert len(set(d.groups_player)) == n_players
    assert d.n_excluded == {
        "nonpositive_poss": 0,
        "missing_stat": 0,
        "missing_role": 0,
        "missing_axes": 0,
        "missing_age": 0,
        "all_zero_player": 0,
    }
    assert d.all_zero_players == []
    assert d.axis_columns == ["axis_1", "axis_2", "axis_3"]
    assert list(d.units.columns) == ["season", "player_id", "team_id", "poss"]
    # agez^2 uses the stored centre and scale, and linear age is not in the model.
    age = world.ages["age"].to_numpy()
    assert d.age_center == pytest.approx(age.mean())
    assert d.age_scale == pytest.approx(age.std(ddof=0))
    age_col = d.x[:, d.columns.index("age2")].toarray().ravel()
    np.testing.assert_allclose(age_col, ((age - d.age_center) / d.age_scale) ** 2)


def test_design_term_entries_are_role_prob_times_axis(world: World) -> None:
    d = _design(world)
    sys_o = world.systems[world.systems["side"] == "O"].set_index(["season", "team_id"])
    row = 17
    u = d.units.iloc[row]
    axis = sys_o.loc[(u["season"], u["team_id"])]
    r = int(world.roles.iloc[row][[f"modern_p_{k}" for k in range(N_ROLES)]].to_numpy().argmax())
    dense = d.x[row].toarray().ravel()
    for k, (rr, j) in enumerate(d.terms):
        col = dense[d.columns.index(f"b_r{rr}_j{j}")]
        expected = axis[f"axis_{j}"] if rr == r else 0.0
        assert col == pytest.approx(expected), (k, rr, j)


def test_side_routing_dreb_uses_d_axes_and_pts_uses_o_axes(world: World) -> None:
    role = world.roles.set_index(["season", "player_id"])
    xs = {}
    for stat, side in (("pts", "O"), ("dreb", "D")):
        d = _design(world, stat)
        assert d.side == side
        sys_s = world.systems[world.systems["side"] == side].set_index(["season", "team_id"])
        axes = sys_s.loc[list(zip(d.units["season"], d.units["team_id"], strict=True))]
        axis = axes[["axis_1", "axis_2", "axis_3"]].to_numpy()
        r = np.array(
            [
                int(role.loc[(s, p)][[f"modern_p_{k}" for k in range(N_ROLES)]].to_numpy().argmax())
                for s, p in zip(d.units["season"], d.units["player_id"], strict=True)
            ]
        )
        dense = d.x[:, d.term_start :].toarray().reshape(len(r), N_ROLES, N_AXES)
        expected = np.zeros_like(dense)
        expected[np.arange(len(r)), r] = axis
        np.testing.assert_allclose(dense, expected)  # exact side axes in the unit's own role
        xs[stat] = dense
    assert not np.allclose(xs["pts"], xs["dreb"])
    for stat in ("dreb", "stl", "blk", "pf"):
        assert sf.side_for(stat) == "D"
    for stat in ("pts", "fga", "fg3a", "fta", "ast", "oreb", "tov"):
        assert sf.side_for(stat) == "O"


def test_axes_count_is_derived_from_data(world: World) -> None:
    d = _design(world)
    assert max(j for _, j in d.terms) == N_AXES  # axis_4 is all NaN and is not a term
    sy = world.systems.copy()
    sy["axis_4"] = 0.5
    d4 = sf.build_design(world.exposure, world.ages, world.roles, sy, "pts")
    assert max(j for _, j in d4.terms) == 4


def _small() -> World:
    return make_world(seed=1, n_per_role=3, seasons=SEASONS[:3], teams=TEAMS[:4])


def test_all_zero_players_are_excluded_exactly_and_counted(world: World) -> None:
    zero = [1, 70]  # a role-0 and a role-1 player
    ex = world.exposure.copy()
    ex.loc[ex["player_id"].isin(zero), "pts"] = 0.0
    with_zero = sf.build_design(ex, world.ages, world.roles, world.systems, "pts")
    without = sf.build_design(
        ex[~ex["player_id"].isin(zero)], world.ages, world.roles, world.systems, "pts"
    )
    assert with_zero.all_zero_players == zero
    assert with_zero.n_excluded["all_zero_player"] == len(SEASONS) * len(zero)
    assert without.n_excluded["all_zero_player"] == 0
    assert not set(zero) & set(with_zero.players)
    assert with_zero.age_center == without.age_center
    # Excluding by the all-zero rule is the same as removing the players from the input.
    fits = [glm.fit_poisson(d.x, d.y, d.offset, d.penalized, 50.0) for d in (with_zero, without)]
    assert all(f.converged for f in fits)
    np.testing.assert_allclose(fits[0].coef, fits[1].coef, atol=1e-6)


def test_zero_age_variance_raises() -> None:
    w = _small()
    ages = w.ages.assign(age=30.0)
    with pytest.raises(ValueError, match="zero variance"):
        sf.build_design(w.exposure, ages, w.roles, w.systems, "pts")


def test_term_j_follows_the_axis_column_number_not_its_position() -> None:
    w = _small()
    sy = w.systems.copy()
    sy["axis_2"] = np.nan  # axes 1 and 3 carry data
    d = sf.build_design(w.exposure, w.ages, w.roles, sy, "pts")
    assert d.axis_columns == ["axis_1", "axis_3"]
    assert sorted({j for _, j in d.terms}) == [1, 3]
    assert "b_r0_j3" in d.columns and "b_r0_j2" not in d.columns


def test_sparsely_identified_term_shrinks_proportionally_more() -> None:
    # Role 1 has 6 movers of 60; role 0 has 60. Both planted terms are +log(1.25).
    w = make_world(seed=11, n_movers={1: 6})
    d = _design(w)
    free = glm.fit_poisson(d.x, d.y, d.offset, d.penalized, 0.0)
    shrunk = glm.fit_poisson(d.x, d.y, d.offset, d.penalized, 3000.0)
    assert free.converged and shrunk.converged
    ratio = {}
    for t in ((0, 2), (1, 1)):  # well-identified, sparsely identified
        col = d.term_start + d.terms.index(t)
        ratio[t] = shrunk.coef[col] / free.coef[col]
    assert 0.0 < ratio[(1, 1)] < ratio[(0, 2)] < 1.0


def test_exclusions_are_counted_by_reason_and_never_imputed() -> None:
    w = _small()
    ex = w.exposure
    # Team-season whose axes go missing.
    bad_ts = (ex.iloc[0]["season"], ex.iloc[0]["team_id"])
    in_ts = (ex["season"] == bad_ts[0]) & (ex["team_id"] == bad_ts[1])
    others = ex[~in_ts]
    u_role, u_age, u_poss, u_stat = (others.iloc[i] for i in (0, 5, 10, 15))
    assert len({(u["season"], u["player_id"]) for u in (u_role, u_age, u_poss, u_stat)}) == 4

    def pick(frame: pd.DataFrame, u: pd.Series) -> pd.Series:
        return (frame["season"] == u["season"]) & (frame["player_id"] == u["player_id"])

    roles = w.roles[~pick(w.roles, u_role)]
    ages = w.ages[~pick(w.ages, u_age)]
    exposure = ex.copy()
    exposure.loc[pick(exposure, u_poss), "poss"] = 0.0
    exposure.loc[pick(exposure, u_stat), "pts"] = np.nan
    systems = w.systems.copy()
    systems.loc[
        (systems["season"] == bad_ts[0])
        & (systems["team_id"] == bad_ts[1])
        & (systems["side"] == "O"),
        "axis_2",
    ] = np.nan
    d = sf.build_design(exposure, ages, roles, systems, "pts")
    n_axes = int(in_ts.sum())
    assert d.n_excluded == {
        "nonpositive_poss": 1,
        "missing_stat": 1,
        "missing_role": 1,
        "missing_axes": n_axes,
        "missing_age": 1,
        "all_zero_player": 0,
    }
    assert d.x.shape[0] == len(ex) - 4 - n_axes
    assert np.isfinite(d.y).all() and np.isfinite(d.offset).all()
    assert (d.units["poss"] > 0).all()
    assert not d.units.merge(pd.DataFrame([u_role[["season", "player_id"]]])).shape[0]


def test_missing_role_probabilities_count_as_missing_role() -> None:
    w = _small()
    roles = w.roles.copy()
    roles.loc[roles.index[3], "modern_p_1"] = np.nan  # a tier with no mapping gives NaN
    d = sf.build_design(w.exposure, w.ages, roles, w.systems, "pts")
    assert d.n_excluded["missing_role"] == 1


def test_role_row_is_the_best_tier_row() -> None:
    w = _small()
    other = w.roles.copy()
    other["tier"] = "box"  # same player-season, not the best tier: must be ignored
    other["modern_p_0"] = 0.25
    other["modern_p_1"] = 0.25
    other["modern_p_2"] = 0.25
    other["modern_p_3"] = 0.25
    roles = pd.concat([w.roles, other], ignore_index=True)
    a = sf.build_design(w.exposure, w.ages, roles, w.systems, "pts")
    b = sf.build_design(w.exposure, w.ages, w.roles, w.systems, "pts")
    assert (a.x != b.x).nnz == 0


def test_heldout_season_raises() -> None:
    w = _small()
    ex = w.exposure.copy()
    ex.loc[ex.index[0], "season"] = "2024-25"
    with pytest.raises(ValueError, match="held-out"):
        sf.build_design(ex, w.ages, w.roles, w.systems, "pts")
    ex.loc[ex.index[0], "season"] = "2025-26"
    with pytest.raises(ValueError, match="held-out"):
        sf.build_design(ex, w.ages, w.roles, w.systems, "pts")


def test_unknown_stat_and_duplicate_keys_raise() -> None:
    w = _small()
    with pytest.raises(ValueError, match="stat"):
        sf.build_design(w.exposure, w.ages, w.roles, w.systems, "bogus")
    dup = pd.concat([w.systems, w.systems.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        sf.build_design(w.exposure, w.ages, w.roles, dup, "pts")


def test_system_tier_selects_the_rows() -> None:
    w = _small()
    full = w.systems.copy()
    full["tier"] = "full"
    full[["axis_1", "axis_2", "axis_3"]] += 5.0
    both = pd.concat([w.systems, full], ignore_index=True)
    box = sf.build_design(w.exposure, w.ages, w.roles, both, "pts")
    fullfit = sf.build_design(w.exposure, w.ages, w.roles, both, "pts", system_tier="full")
    only_box = sf.build_design(w.exposure, w.ages, w.roles, w.systems, "pts")
    assert (box.x != only_box.x).nnz == 0
    assert fullfit.system_tier == "full" and (fullfit.x != box.x).nnz > 0


# ---------------------------------------------------------------- identification


def _ident_frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hand-built case. K = 2 roles; O side has 1 axis, D side has 2.

    Role 0 (>= 2 training units with p_0 >= 0.5):
      p1: team A -> team B                      mover (team)
      p2: team A, coach c1 -> c2                mover (coach change on the same team)
      p3: team C twice, same coach              not a mover
      p4: a single unit                         not a mover
      p7: p_0 = 0.6 on A, 0.4 on B              one qualifying unit: not a mover
      p8: team D, first-segment coach d1 both seasons; d2 takes over mid 2021-22: not a mover
      p9: C in 2020-21, E in 2022-23 (outside train): single training unit, not a mover
    Role 1: p5 moves A -> B: mover.
    """
    s0, s1, s2 = "2020-21", "2021-22", "2022-23"
    units = [  # player, season, team, poss, p0
        (1, s0, "A", 1000, 1.0),
        (1, s1, "B", 1000, 1.0),
        (2, s0, "A", 1000, 1.0),
        (2, s1, "A", 3000, 1.0),
        (3, s0, "C", 1000, 1.0),
        (3, s1, "C", 1000, 1.0),
        (4, s0, "C", 1000, 1.0),
        (5, s0, "A", 1000, 0.0),
        (5, s1, "B", 1000, 0.0),
        (7, s0, "A", 500, 0.6),
        (7, s1, "B", 500, 0.4),
        (8, s0, "D", 1000, 1.0),
        (8, s1, "D", 1000, 1.0),
        (9, s0, "C", 1000, 1.0),
        (9, s2, "E", 1000, 1.0),
    ]
    exposure = pd.DataFrame(units, columns=["player_id", "season", "team_id", "poss", "p0"])
    roles = exposure[["season", "player_id"]].copy()
    roles["tier"] = "full"
    roles["best_tier"] = "full"
    roles["modern_p_0"] = exposure["p0"]
    roles["modern_p_1"] = 1.0 - exposure["p0"]
    exposure = exposure.drop(columns="p0")
    teams = {  # (season, team) -> (O axis_1, first-segment coach, later coach or None)
        (s0, "A"): (0.0, "c1", None),
        (s1, "A"): (2.0, "c2", "c3"),
        (s1, "B"): (4.0, "b1", None),
        (s0, "B"): (4.0, "b1", None),
        (s0, "C"): (1.0, "c9", None),
        (s1, "C"): (1.0, "c9", None),
        (s0, "D"): (0.0, "d1", None),
        (s1, "D"): (0.0, "d1", "d2"),
        (s2, "E"): (0.0, "e1", None),
    }
    rows: list[dict[str, Any]] = []
    for (season, team), (axis, coach, later) in teams.items():
        for side in ("O", "D"):
            base = {"season": season, "team_id": team, "side": side, "tier": "box"}
            ts = {**base, "unit": "team_season", "segment": 0, "coach": "WRONG"}
            ax = (
                {"axis_1": axis, "axis_2": np.nan}
                if side == "O"
                else {
                    "axis_1": 1.0,
                    "axis_2": axis / 2,
                }
            )
            rows.append({**ts, **ax})
            rows.append({**base, "unit": "segment", "segment": 1, "coach": coach, **ax})
            if later:
                rows.append({**base, "unit": "segment", "segment": 2, "coach": later, **ax})
    return exposure, roles, pd.DataFrame(rows)


def test_identification_counts_movers_coaches_and_shift_sd() -> None:
    exposure, roles, systems = _ident_frames()
    ident = sf.identification(exposure, roles, systems, train=["2020-21", "2021-22"])
    assert list(ident.columns) == [
        "r",
        "j",
        "side",
        "n_movers",
        "axis_shift_raw",
        "axis_sd",
        "axis_shift_sd",
        "exposure_mass",
        "flagged",
        "system_tier",
    ]
    assert len(ident) == 2 * 1 + 2 * 2  # K x J_side summed over both sides
    row = ident.set_index(["side", "r", "j"])
    assert row.loc[("O", 0, 1), "n_movers"] == 2  # p1 (team) and p2 (coach change)
    assert row.loc[("O", 1, 1), "n_movers"] == 1
    # p1: axes 0 and 4 with equal weight; p2: 0 (w=1000) and 2 (w=3000), own mean 1.5.
    expected = math.sqrt((1000 * 4 + 1000 * 4 + 1000 * 2.25 + 3000 * 0.25) / 6000)
    assert row.loc[("O", 0, 1), "axis_shift_raw"] == pytest.approx(expected)
    assert row.loc[("D", 0, 1), "axis_shift_raw"] == pytest.approx(0.0)
    assert row.loc[("D", 0, 2), "axis_shift_raw"] == pytest.approx(expected / 2)
    assert row.loc[("O", 1, 1), "axis_shift_raw"] == pytest.approx(2.0)  # p5: A=0, B=4
    # axis_shift_sd is the raw shift in units of the axis's training SD.
    shift_sd = row["axis_shift_raw"] / row["axis_sd"]
    assert row["axis_shift_sd"].to_numpy() == pytest.approx(shift_sd.to_numpy(), nan_ok=True)
    assert row["flagged"].all()  # all below the 20-mover reporting threshold
    assert set(ident["system_tier"]) == {"box"}
    assert ident.attrs["n_team_seasons_no_coach"] == 0


def test_coach_comes_from_box_segments_whatever_the_system_tier() -> None:
    exposure, roles, systems = _ident_frames()
    train = ["2020-21", "2021-22"]
    # The real systems_assign has segment rows only for the box and pbp tiers.
    full = systems[systems["unit"] == "team_season"].assign(tier="full")
    both = pd.concat([systems, full], ignore_index=True)
    box = sf.identification(exposure, roles, both, train=train, system_tier="box")
    fulltier = sf.identification(exposure, roles, both, train=train, system_tier="full")
    assert set(fulltier["system_tier"]) == {"full"}
    cols = ["side", "r", "j", "n_movers", "axis_shift_raw", "axis_sd", "axis_shift_sd"]
    pd.testing.assert_frame_equal(box[cols], fulltier[cols])
    assert fulltier.set_index(["side", "r", "j"]).loc[("O", 0, 1), "n_movers"] == 2  # coach mover


def test_missing_coach_is_counted_and_warned() -> None:
    exposure, roles, systems = _ident_frames()
    gone = (systems["unit"] == "segment") & (systems["season"] == "2020-21")
    gone &= systems["team_id"] == "A"
    with pytest.warns(RuntimeWarning, match="no coach"):
        ident = sf.identification(exposure, roles, systems[~gone], train=["2020-21", "2021-22"])
    assert ident.attrs["n_team_seasons_no_coach"] == 1


def test_identification_exposure_mass_and_flag_threshold() -> None:
    exposure, roles, systems = _ident_frames()
    train = ["2020-21", "2021-22"]
    ident = sf.identification(exposure, roles, systems, train=train, min_movers=2)
    row = ident.set_index(["side", "r", "j"])
    assert not row.loc[("O", 0, 1), "flagged"] and row.loc[("O", 1, 1), "flagged"]
    tr = exposure[exposure["season"].isin(train)].merge(roles)
    mass0 = float((tr["poss"] * tr["modern_p_0"]).sum() / tr["poss"].sum())
    assert row.loc[("O", 0, 1), "exposure_mass"] == pytest.approx(mass0)
    assert row.loc[("O", 1, 1), "exposure_mass"] == pytest.approx(1 - mass0)
    assert row.loc[("D", 0, 2), "exposure_mass"] == pytest.approx(mass0)


def test_identification_ignores_heldout_and_non_training_seasons() -> None:
    exposure, roles, systems = _ident_frames()
    with pytest.raises(ValueError, match="held-out"):
        sf.identification(exposure, roles, systems, train=["2020-21", "2024-25"])
    wide = sf.identification(exposure, roles, systems, train=["2020-21", "2021-22", "2022-23"])
    narrow = sf.identification(exposure, roles, systems, train=["2020-21", "2021-22"])
    # p9 (C in 2020-21, E in 2022-23) becomes a mover only when 2022-23 is a training season.
    assert wide.set_index(["side", "r", "j"]).loc[("O", 0, 1), "n_movers"] == 3
    assert narrow.set_index(["side", "r", "j"]).loc[("O", 0, 1), "n_movers"] == 2


def test_axis_sd_is_the_sd_over_distinct_training_team_seasons() -> None:
    exposure, roles, systems = _ident_frames()
    train = ["2020-21", "2021-22"]
    ident = sf.identification(exposure, roles, systems, train=train).set_index(["side", "r", "j"])
    # Distinct (season, team) units with a role and the side's axes, one row each: several
    # players share a team-season, which must not be counted twice. O axis_1 per team-season.
    o_axis = np.array([0.0, 2.0, 4.0, 1.0, 1.0, 0.0, 0.0])  # A20 A21 B21 C20 C21 D20 D21
    assert ident.loc[("O", 0, 1), "axis_sd"] == pytest.approx(o_axis.std(ddof=1))
    d_axis_2 = o_axis / 2  # the D side's axis_2 is axis / 2 on the same team-seasons
    assert ident.loc[("D", 0, 2), "axis_sd"] == pytest.approx(d_axis_2.std(ddof=1))
    assert ident.loc[("D", 0, 1), "axis_sd"] == pytest.approx(0.0)
    # The SD is per (side, axis): the same for every role.
    assert ident.loc[("O", 1, 1), "axis_sd"] == ident.loc[("O", 0, 1), "axis_sd"]


def test_axis_sd_excludes_heldout_and_non_training_seasons() -> None:
    exposure, roles, systems = _ident_frames()
    train = ["2020-21", "2021-22"]
    base = sf.identification(exposure, roles, systems, train=train)
    # A held-out 2024-25 unit on an extreme axis score must not move the SD.
    extra_unit = pd.DataFrame(
        {"player_id": [1], "season": ["2024-25"], "team_id": ["Z"], "poss": [1000]}
    )
    extra_role = pd.DataFrame(
        {
            "season": ["2024-25"],
            "player_id": [1],
            "tier": ["full"],
            "best_tier": ["full"],
            "modern_p_0": [1.0],
            "modern_p_1": [0.0],
        }
    )
    extra_sys = pd.DataFrame(
        [
            {
                "season": "2024-25",
                "team_id": "Z",
                "side": side,
                "tier": "box",
                "unit": "team_season",
                "segment": 0,
                "coach": "z",
                "axis_1": 1000.0,
                "axis_2": np.nan if side == "O" else 1000.0,
            }
            for side in ("O", "D")
        ]
    )
    with_heldout = sf.identification(
        pd.concat([exposure, extra_unit], ignore_index=True),
        pd.concat([roles, extra_role], ignore_index=True),
        pd.concat([systems, extra_sys], ignore_index=True),
        train=train,
    )
    key = ["side", "r", "j"]
    pd.testing.assert_series_equal(
        base.set_index(key)["axis_sd"], with_heldout.set_index(key)["axis_sd"]
    )
    wide = sf.identification(exposure, roles, systems, train=[*train, "2022-23"])
    assert (
        wide.set_index(key).loc[("O", 0, 1), "axis_sd"]
        != base.set_index(key).loc[("O", 0, 1), "axis_sd"]
    )


# ---------------------------------------------------------------- factor_table


def _hand_fit(
    stat: str, side: str, coefs: list[float], boot: np.ndarray, tier: str = "box"
) -> sf.FactorFit:
    terms = [(0, 1), (1, 1), (2, 1)]
    columns = ["a_1", "age2", *(f"b_r{r}_j{j}" for r, j in terms)]
    design = sf.Design(
        x=sparse.csr_matrix((0, len(columns))),
        y=np.zeros(0),
        offset=np.zeros(0),
        penalized=np.array([False, False, True, True, True]),
        groups_unit=np.zeros(0, dtype=int),
        groups_player=np.zeros(0, dtype=int),
        columns=columns,
        players=[1],
        seasons=["2020-21"],
        terms=terms,
        stat=stat,
        side=side,
        system_tier=tier,
        age_center=27.0,
        age_scale=4.0,
        n_excluded={},
        all_zero_players=[],
        axis_columns=["axis_1"],
        units=pd.DataFrame(columns=["season", "player_id", "team_id", "poss"]),
    )
    pf = glm.PoissonFit(np.array([0.1, -0.01, *coefs]), True, 1, 0.0, 1.5, 10.0)
    return sf.FactorFit(
        design=design,
        fit=pf,
        lam=10.0,
        cv_table=pd.DataFrame({"lam": [10.0]}),
        lam_at_edge=False,
        boot=boot,
        n_boot_failed=int(np.isnan(boot).any(axis=1).sum()),
        cv_nonconverged_at_best=0,
        pearson_phi=1.5,
        seed=42,
        B=boot.shape[0],
    )


def test_factor_table_columns_percentiles_and_main_terms() -> None:
    rng = np.random.default_rng(0)
    boot = rng.normal([0.2, -0.3, 0.0], 0.05, size=(50, 3))
    boot[7] = np.nan  # a failed replicate is ignored
    fit = _hand_fit("pts", "O", [0.2, -0.3, 0.0], boot)
    ident = pd.DataFrame(
        {
            "r": [0, 1, 2],
            "j": [1, 1, 1],
            "side": ["O"] * 3,
            "n_movers": [30, 12, 3],
            "axis_shift_raw": [1.0, 0.9, 0.5],
            "axis_sd": [1.0, 1.0, 1.0],
            "axis_shift_sd": [1.0, 0.9, 0.5],
            "exposure_mass": [0.55, 0.30, 0.15],
            "flagged": [False, True, True],
        }
    )
    tab = sf.factor_table([fit], ident)
    assert list(tab.columns) == [
        "stat",
        "side",
        "system_tier",
        "r",
        "j",
        "beta",
        "w_per_unit",
        "w_lo",
        "w_hi",
        "axis_sd",
        "w_at_minus1",
        "w_at_minus1_lo",
        "w_at_minus1_hi",
        "w_at_plus1",
        "w_at_plus1_lo",
        "w_at_plus1_hi",
        "n_movers",
        "mass",
        "flagged",
        "main_term",
    ]
    assert len(tab) == 3
    t = tab.set_index("r")
    assert t.loc[0, "stat"] == "pts" and t.loc[0, "side"] == "O"
    assert t.loc[0, "system_tier"] == "box"
    assert t.loc[0, "beta"] == pytest.approx(0.2)
    assert t.loc[0, "w_per_unit"] == pytest.approx(math.exp(0.2))
    lo, hi = np.nanpercentile(np.exp(boot[:, 0]), [2.5, 97.5])
    assert t.loc[0, "w_lo"] == pytest.approx(lo) and t.loc[0, "w_hi"] == pytest.approx(hi)
    assert t.loc[1, "w_at_minus1"] == pytest.approx(math.exp(0.3))
    assert t.loc[1, "w_at_plus1"] == pytest.approx(math.exp(-0.3))
    assert t.loc[2, "w_per_unit"] == pytest.approx(1.0)
    assert list(t["n_movers"]) == [30, 12, 3]
    assert list(t["mass"]) == [0.55, 0.30, 0.15]
    assert list(t["flagged"]) == [False, True, True]
    # Fewest roles reaching 80% of exposure: 0.55 + 0.30 = 0.85.
    assert list(t["main_term"]) == [True, True, False]


def test_factor_table_factors_are_per_sd_of_the_axis() -> None:
    """w at +-1 SD is exp(+-beta*sd) and the intervals map monotonically (final review C1)."""
    rng = np.random.default_rng(1)
    coefs = [0.2, -0.3, 0.0]
    boot = rng.normal(coefs, 0.05, size=(60, 3))
    fit = _hand_fit("pts", "O", coefs, boot)
    sds = [2.0, 0.5, 1.5]
    ident = pd.DataFrame(
        {
            "r": [0, 1, 2],
            "j": [1, 1, 1],
            "side": ["O"] * 3,
            "n_movers": [30, 30, 30],
            "axis_shift_raw": [1.0, 1.0, 1.0],
            "axis_sd": sds,
            "axis_shift_sd": [0.5, 2.0, 1 / 1.5],
            "exposure_mass": [0.6, 0.3, 0.1],
            "flagged": [False] * 3,
        }
    )
    t = sf.factor_table([fit], ident).set_index("r")
    assert list(t["axis_sd"]) == sds
    for r, (beta, sd) in enumerate(zip(coefs, sds, strict=True)):
        row = t.loc[r]
        assert row["w_per_unit"] == pytest.approx(math.exp(beta))
        assert row["w_at_plus1"] == pytest.approx(math.exp(beta * sd))
        assert row["w_at_minus1"] == pytest.approx(math.exp(-beta * sd))
        assert row["w_at_plus1_lo"] == pytest.approx(row["w_lo"] ** sd)
        assert row["w_at_plus1_hi"] == pytest.approx(row["w_hi"] ** sd)
        assert row["w_at_minus1_lo"] == pytest.approx(1 / row["w_hi"] ** sd)
        assert row["w_at_minus1_hi"] == pytest.approx(1 / row["w_lo"] ** sd)
        assert row["w_at_minus1_lo"] <= row["w_at_minus1_hi"]
    assert t.loc[0, "w_at_plus1"] == pytest.approx(math.exp(2 * 0.2))  # SD 2 -> exp(2 beta)


def test_factor_table_requires_axis_sd() -> None:
    fit = _hand_fit("pts", "O", [0.0, 0.0, 0.0], np.zeros((3, 3)))
    ident = pd.DataFrame(
        {
            "r": [0, 1, 2],
            "j": [1, 1, 1],
            "side": ["O"] * 3,
            "n_movers": [1, 1, 1],
            "exposure_mass": [0.4, 0.3, 0.3],
            "flagged": [True] * 3,
        }
    )
    with pytest.raises(ValueError, match="axis_sd"):
        sf.factor_table([fit], ident)


def test_factor_table_main_term_uses_fewest_roles() -> None:
    fit = _hand_fit("pts", "O", [0.0, 0.0, 0.0], np.zeros((3, 3)))
    ident = pd.DataFrame(
        {
            "r": [0, 1, 2],
            "j": [1, 1, 1],
            "side": ["O"] * 3,
            "n_movers": [1, 1, 1],
            "axis_shift_raw": [1.0, 1.0, 1.0],
            "axis_sd": [1.0, 1.0, 1.0],
            "axis_shift_sd": [1.0, 1.0, 1.0],
            "exposure_mass": [0.10, 0.85, 0.05],
            "flagged": [True] * 3,
        }
    )
    t = sf.factor_table([fit], ident).set_index("r")
    assert list(t["main_term"]) == [False, True, False]


def test_factor_table_merges_by_side_and_stacks_fits() -> None:
    boot = np.zeros((3, 3))
    f_o = _hand_fit("pts", "O", [0.1, 0.1, 0.1], boot)
    f_d = _hand_fit("dreb", "D", [-0.1, -0.1, -0.1], boot, tier="full")
    rows = []
    for side, movers in (("O", 5), ("D", 9)):
        for r in range(3):
            rows.append((r, 1, side, movers, 1.0, 1.0, 1.0, 1 / 3, True))
    ident = pd.DataFrame(
        rows,
        columns=[
            "r",
            "j",
            "side",
            "n_movers",
            "axis_shift_raw",
            "axis_sd",
            "axis_shift_sd",
            "exposure_mass",
            "flagged",
        ],
    )
    tab = sf.factor_table([f_o, f_d], ident)
    assert len(tab) == 6
    assert set(tab.loc[tab["stat"] == "pts", "n_movers"]) == {5}
    assert set(tab.loc[tab["stat"] == "dreb", "n_movers"]) == {9}
    assert set(tab.loc[tab["stat"] == "dreb", "system_tier"]) == {"full"}


def test_factor_table_rejects_missing_identification() -> None:
    fit = _hand_fit("pts", "O", [0.0, 0.0, 0.0], np.zeros((3, 3)))
    ident = pd.DataFrame(
        {
            "r": [0],
            "j": [1],
            "side": ["O"],
            "n_movers": [1],
            "axis_shift_raw": [1.0],
            "axis_sd": [1.0],
            "axis_shift_sd": [1.0],
            "exposure_mass": [1.0],
            "flagged": [True],
        }
    )
    with pytest.raises(ValueError, match="identification"):
        sf.factor_table([fit], ident)


# ------------------------------------------------------- player-rate start (T12)


def make_stub_world(n_players: int = 1000, n_stubs: int = 300, scale: float = 50.0) -> World:
    """A world shaped like the real fga failure: big counts plus one-unit, 2-possession players.

    `scale` multiplies every regular unit's possessions (so total counts reach millions). Each
    stub player has one unit with poss = 2 and pts = dreb = 1. From a zero start, L-BFGS stops
    on its relative-f rule with those players far from their optimum.
    """
    rng = np.random.default_rng(3)
    axes_o = rng.normal(size=(len(TEAMS), N_AXES))
    axes_d = rng.normal(size=(len(TEAMS), N_AXES))
    rows, ages, roles = [], [], []
    for pid in range(1, n_players + 1):
        alpha = rng.normal(1.5, 0.3)
        age0 = rng.integers(21, 30)
        for si, season in enumerate(SEASONS):
            poss = float(rng.uniform(1000, 3000)) * scale
            mean = poss / 100 * math.exp(alpha)
            rows.append(
                (season, pid, TEAMS[int(rng.integers(len(TEAMS)))], poss)
                + (float(rng.poisson(mean)), float(rng.poisson(mean)))
            )
            ages.append((season, pid, float(age0 + si)))
            roles.append((season, pid, pid % N_ROLES))
    for k in range(n_stubs):
        pid = n_players + 1 + k
        season = SEASONS[k % len(SEASONS)]
        rows.append((season, pid, TEAMS[k % len(TEAMS)], 2.0, 1.0, 1.0))
        ages.append((season, pid, 25.0))
        roles.append((season, pid, k % N_ROLES))
    role_frame = pd.DataFrame(roles, columns=["season", "player_id", "r"])
    for k in range(N_ROLES):
        role_frame[f"modern_p_{k}"] = (role_frame["r"] == k).astype(float)
    role_frame = role_frame.drop(columns="r").assign(tier="full", best_tier="full")
    return World(
        pd.DataFrame(rows, columns=["season", "player_id", "team_id", "poss", "pts", "dreb"]),
        pd.DataFrame(ages, columns=["season", "player_id", "age"]),
        role_frame,
        _systems_frame(SEASONS, TEAMS, axes_o, axes_d),
    )


@pytest.fixture(scope="module")
def stub_design() -> sf.Design:
    return _design(make_stub_world())


def test_rate_start_values_are_player_log_rates_and_zero_elsewhere(world: World) -> None:
    d = _design(world)
    start = sf.rate_start(d)
    assert start.shape == (d.x.shape[1],)
    n_p = len(d.players)
    assert not start[n_p:].any()
    xc = d.x.tocsc()
    for j in (0, 7, n_p - 1):
        rows = xc[:, j].nonzero()[0]
        expected = math.log(d.y[rows].sum() / np.exp(d.offset[rows]).sum())
        assert start[j] == pytest.approx(expected, rel=1e-12)


def test_rate_start_floors_a_zero_count_player_at_half_a_count() -> None:
    x = sparse.csr_matrix(np.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]]))
    d = dataclasses.replace(
        _design(make_world(n_per_role=2)),
        x=x,
        y=np.array([0.0, 0.0, 3.0]),
        offset=np.log(np.array([1.0, 1.0, 2.0])),
        players=[10, 11],
        seasons=["2017-18"],
        columns=["a_10", "a_11"],
    )
    np.testing.assert_allclose(sf.rate_start(d), [math.log(0.5 / 2.0), math.log(3.0 / 2.0)])


def test_rate_start_can_be_cut_to_a_reduced_design(world: World) -> None:
    d = _design(world)
    assert sf.rate_start(d, n_cols=d.term_start).shape == (d.term_start,)
    np.testing.assert_array_equal(
        sf.rate_start(d, n_cols=d.term_start), sf.rate_start(d)[: d.term_start]
    )


def test_zero_start_fails_on_the_failure_shaped_design_and_rate_start_converges(
    stub_design: sf.Design,
) -> None:
    d = stub_design
    lam = 0.2
    zero = glm.fit_poisson(d.x, d.y, d.offset, d.penalized, lam)
    assert not zero.converged  # reproduces the T9 failure
    rate = glm.fit_poisson(d.x, d.y, d.offset, d.penalized, lam, x0=sf.rate_start(d))
    assert rate.converged


def test_fit_system_factors_fails_from_a_zero_start_on_the_failure_shaped_design(
    stub_design: sf.Design, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        sf, "rate_start", lambda design, n_cols=None: np.zeros(n_cols or design.x.shape[1])
    )
    with pytest.warns(RuntimeWarning), pytest.raises(RuntimeError, match="did not converge"):
        sf.fit_system_factors(stub_design, lams=[0.2, 2.0], B=2)


def test_fit_system_factors_converges_on_the_failure_shaped_design(
    stub_design: sf.Design,
) -> None:
    fit = sf.fit_system_factors(stub_design, lams=[0.2, 2.0], B=2)
    assert fit.fit.converged
    assert fit.cv_table["n_nonconverged"].sum() == 0
    assert fit.n_boot_failed == 0


def test_rate_start_leaves_the_optimum_unchanged_where_zero_start_converged(world: World) -> None:
    d = _design(world)
    for lam in (1.0, 50.0):
        old = glm.fit_poisson(d.x, d.y, d.offset, d.penalized, lam)
        new = glm.fit_poisson(d.x, d.y, d.offset, d.penalized, lam, x0=sf.rate_start(d))
        assert old.converged and new.converged
        assert np.max(np.abs(old.coef - new.coef)) < 1e-6
        assert new.deviance == pytest.approx(old.deviance, abs=1e-6)


def test_fit_system_factors_passes_the_rate_start_to_cv_and_full_fit(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = _design(world)
    seen: dict[str, Any] = {}
    real_cv, real_fit = glm.cv_lambda, glm.fit_poisson
    in_cv = False

    def cv(*args: Any, **kwargs: Any) -> tuple[float, pd.DataFrame]:
        nonlocal in_cv
        seen["cv"] = kwargs["x0"]
        in_cv = True
        try:
            return real_cv(*args, **kwargs)
        finally:
            in_cv = False

    def fit(*args: Any, **kwargs: Any) -> glm.PoissonFit:
        if not in_cv:  # CV fold fits also call fit_poisson; record only the full fit's x0
            seen.setdefault("fit", kwargs.get("x0"))
        return real_fit(*args, **kwargs)

    monkeypatch.setattr(sf.glm, "cv_lambda", cv)
    monkeypatch.setattr(sf.glm, "fit_poisson", fit)
    sf.fit_system_factors(d, lams=[10.0, 100.0], B=2)
    np.testing.assert_array_equal(seen["cv"], sf.rate_start(d))
    np.testing.assert_array_equal(seen["fit"], sf.rate_start(d))


REAL_DB = os.environ.get("SIMNBA_DUCKDB")


@pytest.mark.skipif(not REAL_DB, reason="SIMNBA_DUCKDB not set")
def test_real_fga_box_design_converges_at_the_lowest_grid_lambda() -> None:
    import duckdb

    from simnba import phase3

    db = Path(REAL_DB or "")
    phase2_dir = db.parent.parent / "outputs/phase2"
    if not (phase2_dir / "systems_summary.json").exists():
        pytest.skip("Phase 2 outputs not found")
    roles, systems, coef = phase3._load_phase2(phase2_dir)
    con = duckdb.connect(str(db), read_only=True)
    try:
        inputs = phase3.load_factor_data(con, coef, first="1985-86", last="2023-24")
    finally:
        con.close()
    design = sf.build_design(inputs.exposure, inputs.ages, roles, systems, "fga", system_tier="box")
    lam = float(np.logspace(-2, 3, 10)[0] * design.x.shape[0] / 1000)
    fit = glm.fit_poisson(
        design.x, design.y, design.offset, design.penalized, lam, x0=sf.rate_start(design)
    )
    assert fit.converged


# ---------------------------------------------------------------- prior-season axes

# (season, team_id, coach, segment index, segment axis_1 on side O). A team-season's head coach
# is its first segment's coach; its own team-season axis is 100 + that segment's axis.
_PRIOR_SEGMENTS = [
    ("2021-22", 10, "Z", 0, 1.0),  # first season: no earlier axes at all -> "none"
    ("2022-23", 12, "Z", 0, 2.0),  # Z moved teams, and 2022-23 holds two Z segments on
    ("2022-23", 13, "Z", 0, 2.5),  # different teams: the larger team_id (13) wins the tie
    ("2023-24", 13, "Z", 0, 3.0),  # has Z's earlier segment AND team 13's 2022-23 axes: segment
    ("2024-25", 14, "Z", 0, 4.0),
    ("2022-23", 11, "Q", 0, 5.0),
    ("2023-24", 11, "NEW", 0, 6.0),  # no earlier segment for NEW: team 11's 2022-23 axes
    ("2024-25", 11, "R", 0, 7.0),  # no earlier segment for R: team 11's 2023-24 axes
    ("2022-23", 20, "Y", 0, 8.0),  # Y has two segments on one team: the later segment wins
    ("2022-23", 20, "Y", 1, 9.0),
    ("2023-24", 21, "Y", 0, 10.0),
    ("2023-24", 20, "W", 0, 12.0),  # new coach: team 20's 2022-23 axes (head segment 0 = 8.0)
    ("2021-22", 30, "V", 0, 11.0),  # team 30 skips 2022-23 ...
    ("2023-24", 30, "U", 0, 13.0),  # ... so U gets "none", not the latest earlier season
]


def _prior_systems() -> pd.DataFrame:
    """Box segments + team-seasons and a few full-tier rows, both sides (D is the negated O)."""
    rows: list[dict[str, Any]] = []
    for side, sign in (("O", 1.0), ("D", -1.0)):
        head: dict[tuple[str, int], tuple[str, float]] = {}
        for season, team, coach, seg, a in _PRIOR_SEGMENTS:
            base = {"season": season, "team_id": team, "side": side, "tier": "box", "coach": coach}
            rows.append({**base, "unit": "segment", "segment": seg, "axis_1": sign * a})
            head.setdefault((season, team), (coach, a))  # segments are listed in order
        for (season, team), (coach, a) in head.items():
            base = {"season": season, "team_id": team, "side": side, "tier": "box", "coach": coach}
            rows.append({**base, "unit": "team_season", "segment": 1, "axis_1": sign * (a + 100)})
        for season, team, a in [
            ("2022-23", 13, 204.0),
            ("2023-24", 13, 209.0),
            ("2023-24", 11, 211.0),
        ]:
            rows.append(
                {
                    "season": season,
                    "team_id": team,
                    "side": side,
                    "tier": "full",
                    "unit": "team_season",
                    "segment": 1,
                    "coach": "x",
                    "axis_1": sign * a,
                }  # fmt: skip
            )
    frame = pd.DataFrame(rows)
    frame["axis_2"] = np.nan  # a higher axis the model lacks stays NaN, never filled
    return frame


def _ts(frame: pd.DataFrame, tier: str, season: str, team: int, side: str) -> pd.Series:
    sel = frame[
        (frame["tier"] == tier) & (frame["unit"] == "team_season") & (frame["season"] == season)
        & (frame["team_id"] == team) & (frame["side"] == side)
    ]  # fmt: skip
    assert len(sel) == 1
    return sel.iloc[0]


def test_prior_axes_coach_who_moved_teams_gets_his_latest_earlier_segment() -> None:
    out = sf.prior_axes(_prior_systems(), "box")
    for side, sign in (("O", 1.0), ("D", -1.0)):
        row = _ts(out, "box", "2023-24", 13, side)
        assert row["prior_source"] == "coach_segment"
        # Latest earlier segment, tie by team_id (2.5, not 2.0); coach beats the t-1 team axes
        # (102.5) that team 13 also has; never his own 2023-24 segment (3.0) nor 103.0.
        assert row["axis_1"] == sign * 2.5
    assert math.isnan(_ts(out, "box", "2023-24", 13, "O")["axis_2"])


def test_prior_axes_new_head_coach_gets_the_teams_previous_season() -> None:
    out = sf.prior_axes(_prior_systems(), "box")
    row = _ts(out, "box", "2023-24", 11, "O")
    assert (row["prior_source"], row["axis_1"]) == ("team_fallback", 105.0)
    assert _ts(out, "box", "2023-24", 11, "D")["axis_1"] == -105.0


def test_prior_axes_first_season_is_none_nan_and_counted_as_missing_axes() -> None:
    systems = _prior_systems()
    out = sf.prior_axes(systems, "box")
    row = _ts(out, "box", "2021-22", 10, "O")
    assert row["prior_source"] == "none" and math.isnan(row["axis_1"])
    # build_design excludes exactly the first season's units, as missing_axes, never filled.
    w = make_world()
    base = sf.build_design(w.exposure, w.ages, w.roles, w.systems, "pts")
    prior = sf.build_design(w.exposure, w.ages, w.roles, sf.prior_axes(w.systems, "box"), "pts")
    first = int((w.exposure["season"] == SEASONS[0]).sum())
    assert base.n_excluded["missing_axes"] == 0 and first > 0
    assert prior.n_excluded["missing_axes"] == first
    assert SEASONS[0] not in prior.seasons


def test_prior_axes_never_leaves_a_team_season_with_its_own_axes() -> None:
    systems = _prior_systems()
    out = sf.prior_axes(systems, "box")
    ts = (out["tier"] == "box") & (out["unit"] == "team_season")
    assert out.loc[ts, "prior_source"].isin(["coach_segment", "team_fallback", "none"]).all()
    same = out.loc[ts, "axis_1"].to_numpy() == systems.loc[ts, "axis_1"].to_numpy()
    assert not same.any()


def test_prior_axes_full_tier_never_uses_box_segments_and_leaves_other_rows() -> None:
    systems = _prior_systems()
    out = sf.prior_axes(systems, "full")
    row = _ts(out, "full", "2023-24", 13, "O")
    # Z's box segment (2.0) is another PCA basis; the full tier uses the team's previous season.
    assert (row["prior_source"], row["axis_1"]) == ("team_fallback", 204.0)
    none = _ts(out, "full", "2023-24", 11, "O")  # team 11 has no full 2022-23 row
    assert none["prior_source"] == "none" and math.isnan(none["axis_1"])
    assert not (out.loc[out["tier"] == "full", "prior_source"] == "coach_segment").any()
    rest = out["tier"] != "full"
    assert out.loc[rest, "prior_source"].isna().all()
    pd.testing.assert_frame_equal(out.loc[rest].drop(columns="prior_source"), systems.loc[rest])


def test_prior_axes_tie_breaks_and_exact_previous_season_fallback() -> None:
    out = sf.prior_axes(_prior_systems(), "box")
    for side, sign in (("O", 1.0), ("D", -1.0)):
        # Two segments on one team in 2022-23: the later segment (9.0), not 8.0.
        assert _ts(out, "box", "2023-24", 21, side)["axis_1"] == sign * 9.0
        # New coach W: the team's 2022-23 team-season axes (108.0) from the head segment.
        assert _ts(out, "box", "2023-24", 20, side)["axis_1"] == sign * 108.0
        # Team 30 has no 2022-23 row: exactly t-1 is required, 2021-22 (111.0) is not used.
        gap = _ts(out, "box", "2023-24", 30, side)
        assert gap["prior_source"] == "none" and math.isnan(gap["axis_1"])


def test_prior_axes_agree_with_the_validation_lookup_on_every_box_unit() -> None:
    from simnba import factor_validation as fv

    systems = _prior_systems()
    out = sf.prior_axes(systems, "box")
    coach = sf._team_season_coach(systems)
    checked = 0
    sources: set[str] = set()
    for side in ("O", "D"):
        ts = out[(out["tier"] == "box") & (out["unit"] == "team_season") & (out["side"] == side)]
        for season, group in ts.groupby("season"):
            units = pd.DataFrame(
                {
                    "team_id": group["team_id"].to_numpy(),
                    "new_coach": coach.reindex(
                        pd.MultiIndex.from_arrays([[season] * len(group), group["team_id"]])
                    ).to_numpy(),
                },
                index=group.index,
            )
            train_last = season_str(season_start_year(str(season)) - 1)
            axes, source = fv._system_axes(units, systems, side, ["axis_1"], train_last)
            np.testing.assert_array_equal(group["axis_1"].to_numpy(), axes["axis_1"].to_numpy())
            assert group["prior_source"].tolist() == source.tolist(), (season, side)
            checked += len(group)
            sources |= set(source)
    assert checked == 2 * len({(r[0], r[1]) for r in _PRIOR_SEGMENTS})
    assert sources == {"coach_segment", "team_fallback", "none"}  # every branch is exercised


def test_zero_bootstrap_draws_give_nan_intervals_not_a_crash(world: World) -> None:
    fit = sf.fit_system_factors(_design(world), lams=[10.0, 100.0], B=0)
    assert fit.B == 0 and fit.boot.shape == (0, len(fit.design.terms)) and fit.n_boot_failed == 0
    ident = sf.identification(
        world.exposure, world.roles, world.systems, train=SEASONS, system_tier="box"
    )
    table = sf.factor_table([fit], ident)
    assert len(table) == len(fit.design.terms)
    assert table[["w_lo", "w_hi", "w_at_plus1_lo", "w_at_minus1_hi"]].isna().all().all()
    assert np.isfinite(table["beta"]).all()
