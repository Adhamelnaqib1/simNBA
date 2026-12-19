"""Tests for the system-factor model, identification and table (system_factors.py).

All data is synthetic with planted effects: no real Phase 2 outputs and no network.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from simnba import glm
from simnba import system_factors as sf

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
) -> World:
    """Players of 4 hard roles move between teams; role 3 players never change team.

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
        beta[r, j - 1] = b
    a2 = -0.01
    exp_rows, age_rows, role_rows = [], [], []
    pid = 0
    for r in range(N_ROLES):
        for _ in range(n_per_role):
            pid += 1
            alpha = rng.normal(1.5, 0.3)
            age0 = rng.integers(21, 30)
            home = int(rng.integers(len(teams)))
            for si, season in enumerate(seasons):
                ti = home if r == N_ROLES - 1 else int(rng.integers(len(teams)))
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


def test_recovery_intervals_cover_truth(
    recovered: sf.FactorFit, capsys: pytest.CaptureFixture[str]
) -> None:
    fit = recovered
    assert fit.boot.shape == (40, len(fit.design.terms))
    w = np.exp(fit.boot)
    covered = 0
    for t, truth in PLANTED.items():
        k = fit.design.terms.index(t)
        lo, hi = np.nanpercentile(w[:, k], [2.5, 97.5])
        ok = lo <= math.exp(truth) <= hi
        covered += ok
        with capsys.disabled():
            print(f"  {t}: w truth {math.exp(truth):.3f} interval [{lo:.3f}, {hi:.3f}] {ok}")
        assert ok, (t, lo, hi, math.exp(truth))
    assert covered == len(PLANTED)


def test_fit_records_seed_lambda_and_overdispersion(recovered: sf.FactorFit) -> None:
    assert recovered.seed == 42
    assert recovered.B == 40
    assert recovered.lam in set(recovered.cv_table["lam"])
    assert recovered.n_boot_failed == int(np.isnan(recovered.boot).any(axis=1).sum())
    assert np.isfinite(recovered.pearson_phi) and recovered.pearson_phi > 0
    assert recovered.lam_at_edge == bool(recovered.cv_table["at_edge"].any())


def test_default_grid_is_ten_values_scaled_by_units(recovered: sf.FactorFit) -> None:
    n = recovered.design.x.shape[0]
    grid = recovered.cv_table["lam"].to_numpy()
    np.testing.assert_allclose(grid, np.logspace(-2, 3, 10) * n / 1000)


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
    }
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
    d_pts, d_dreb = _design(world, "pts"), _design(world, "dreb")
    assert (d_pts.side, d_dreb.side) == ("O", "D")
    for stat, side in (("pts", "O"), ("dreb", "D")):
        d = _design(world, stat)
        sys_s = world.systems[world.systems["side"] == side].set_index(["season", "team_id"])
        u = d.units.iloc[5]
        expected = sys_s.loc[(u["season"], u["team_id"]), "axis_1"]
        col = d.x[5].toarray().ravel()[[c.endswith("_j1") for c in d.columns]]
        assert expected in col  # the unit's role-1 column carries the side's axis
    assert not np.array_equal(d_pts.x.toarray(), d_dreb.x.toarray())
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
        "axis_shift_sd",
        "exposure_mass",
        "flagged",
    ]
    assert len(ident) == 2 * 1 + 2 * 2  # K x J_side summed over both sides
    row = ident.set_index(["side", "r", "j"])
    assert row.loc[("O", 0, 1), "n_movers"] == 2  # p1 (team) and p2 (coach change)
    assert row.loc[("O", 1, 1), "n_movers"] == 1
    # p1: axes 0 and 4 with equal weight; p2: 0 (w=1000) and 2 (w=3000), own mean 1.5.
    expected = math.sqrt((1000 * 4 + 1000 * 4 + 1000 * 2.25 + 3000 * 0.25) / 6000)
    assert row.loc[("O", 0, 1), "axis_shift_sd"] == pytest.approx(expected)
    assert row.loc[("D", 0, 1), "axis_shift_sd"] == pytest.approx(0.0)
    assert row.loc[("D", 0, 2), "axis_shift_sd"] == pytest.approx(expected / 2)
    assert row.loc[("O", 1, 1), "axis_shift_sd"] == pytest.approx(2.0)  # 4 vs 4 -> p5: A=0,B=4
    assert row["flagged"].all()  # all below the 20-mover reporting threshold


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
        "w_per_sd",
        "w_lo",
        "w_hi",
        "w_at_minus1",
        "w_at_plus1",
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
    assert t.loc[0, "w_per_sd"] == pytest.approx(math.exp(0.2))
    lo, hi = np.nanpercentile(np.exp(boot[:, 0]), [2.5, 97.5])
    assert t.loc[0, "w_lo"] == pytest.approx(lo) and t.loc[0, "w_hi"] == pytest.approx(hi)
    assert t.loc[1, "w_at_minus1"] == pytest.approx(math.exp(0.3))
    assert t.loc[1, "w_at_plus1"] == pytest.approx(math.exp(-0.3))
    assert t.loc[2, "w_per_sd"] == pytest.approx(1.0)
    assert list(t["n_movers"]) == [30, 12, 3]
    assert list(t["mass"]) == [0.55, 0.30, 0.15]
    assert list(t["flagged"]) == [False, True, True]
    # Fewest roles reaching 80% of exposure: 0.55 + 0.30 = 0.85.
    assert list(t["main_term"]) == [True, True, False]


def test_factor_table_main_term_uses_fewest_roles() -> None:
    fit = _hand_fit("pts", "O", [0.0, 0.0, 0.0], np.zeros((3, 3)))
    ident = pd.DataFrame(
        {
            "r": [0, 1, 2],
            "j": [1, 1, 1],
            "side": ["O"] * 3,
            "n_movers": [1, 1, 1],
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
            rows.append((r, 1, side, movers, 1.0, 1 / 3, True))
    ident = pd.DataFrame(
        rows, columns=["r", "j", "side", "n_movers", "axis_shift_sd", "exposure_mass", "flagged"]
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
            "axis_shift_sd": [1.0],
            "exposure_mass": [1.0],
            "flagged": [True],
        }
    )
    with pytest.raises(ValueError, match="identification"):
        sf.factor_table([fit], ident)
