"""Tests for system-factor validation against baselines (factor_validation.py).

All data is synthetic with planted effects: no real Phase 2 outputs and no network.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats as scipy_stats

from simnba import config, glm
from simnba import factor_validation as fv
from simnba import system_factors as sf

N_ROLES = 4
N_AXES = 3
TEAMS = list(range(100, 110))
N_COACHES = len(TEAMS)
TRAIN = ["2016-17", "2017-18", "2018-19", "2019-20", "2020-21", "2021-22"]
TARGETS = ("2022-23", "2023-24")
TRAIN_LAST = TRAIN[-1]
STATS = ("pts", "dreb")
KEYS = ["season", "player_id", "team_id"]

PLANTED = {
    (0, 1): math.log(0.7),
    (0, 2): math.log(1.4),
    (1, 1): math.log(1.4),
    (1, 3): math.log(0.7),
    (2, 2): math.log(0.7),
    (2, 3): math.log(1.4),
    (3, 1): math.log(1.4),
}


@dataclasses.dataclass
class World:
    exposure: pd.DataFrame
    ages: pd.DataFrame
    roles: pd.DataFrame
    systems: pd.DataFrame
    pace: pd.Series


def make_world(seed: int = 11, planted: bool = True, n_per_role: int = 60) -> World:
    """Every player moves team each season; each coach has fixed axes; coaches move teams.

    A team-season's axes are its coach's axes, so the new head coach's latest training-season
    axes equal the system the player truly plays in (the identification the model relies on).
    """
    rng = np.random.default_rng(seed)
    coach_axes = {s: rng.normal(size=(N_COACHES, N_AXES)) for s in ("O", "D")}
    beta = np.zeros((N_ROLES, N_AXES))
    if planted:
        for (r, j), b in PLANTED.items():
            beta[r, j - 1] = b
    seasons = [*TRAIN, *TARGETS]
    coach_of = {
        (s, TEAMS[t]): int(c) for s in seasons for t, c in enumerate(rng.permutation(N_COACHES))
    }
    sys_rows = []
    for season in seasons:
        for team in TEAMS:
            k = coach_of[(season, team)]
            for side in ("O", "D"):
                axes = {f"axis_{j + 1}": coach_axes[side][k, j] for j in range(N_AXES)}
                for unit, seg in (("team_season", 1), ("segment", 0)):
                    sys_rows.append(
                        {
                            "season": season,
                            "team_id": team,
                            "side": side,
                            "tier": "box",
                            "unit": unit,
                            "segment": seg,
                            "coach": f"c{k}",
                            "axis_4": np.nan,
                            **axes,
                        }
                    )
    exp_rows, age_rows, role_rows = [], [], []
    pid = 0
    for r in range(N_ROLES):
        for _ in range(n_per_role):
            pid += 1
            alpha = rng.normal(1.5, 0.3)
            age0 = int(rng.integers(21, 30))
            for si, season in enumerate(seasons):
                team = TEAMS[int(rng.integers(len(TEAMS)))]
                k = coach_of[(season, team)]
                poss = float(rng.uniform(1000, 3000))
                age = float(age0 + si)
                base = alpha + 0.03 * si - 0.01 * ((age - 27.0) / 4.0) ** 2
                row: dict[str, Any] = {
                    "season": season,
                    "player_id": pid,
                    "team_id": team,
                    "poss": poss,
                }
                for stat, side in (("pts", "O"), ("dreb", "D")):
                    mu = poss / 100 * math.exp(base + float(beta[r] @ coach_axes[side][k]))
                    row[stat] = float(rng.poisson(mu))
                exp_rows.append(row)
                age_rows.append({"season": season, "player_id": pid, "age": age})
                role_rows.append(
                    {
                        "season": season,
                        "player_id": pid,
                        "tier": "full",
                        "best_tier": "full",
                        **{f"modern_p_{q}": float(q == r) for q in range(N_ROLES)},
                    }
                )
    return World(
        pd.DataFrame(exp_rows),
        pd.DataFrame(age_rows),
        pd.DataFrame(role_rows),
        pd.DataFrame(sys_rows),
        pd.Series(100.0, index=TEAMS),
    )


def _fit_all(world: World) -> tuple[dict[str, sf.FactorFit], dict[str, fv.AblationFit]]:
    train = world.exposure[world.exposure["season"].isin(TRAIN)]
    fits, abls = {}, {}
    for stat in STATS:
        design = sf.build_design(train, world.ages, world.roles, world.systems, stat)
        fits[stat] = sf.fit_system_factors(design, B=5)
        abls[stat] = fv.fit_ablation(design)
    return fits, abls


@pytest.fixture(scope="module")
def planted_world() -> World:
    return make_world(planted=True)


@pytest.fixture(scope="module")
def planted_fits(
    planted_world: World,
) -> tuple[dict[str, sf.FactorFit], dict[str, fv.AblationFit]]:
    return _fit_all(planted_world)


def _movers(world: World) -> pd.DataFrame:
    return fv.heldout_movers(world.exposure, world.systems, train_last=TRAIN_LAST, targets=TARGETS)


def _validate(
    world: World,
    fits: dict[str, sf.FactorFit],
    abls: dict[str, fv.AblationFit],
    movers: pd.DataFrame | None = None,
) -> pd.DataFrame:
    return fv.validate_factors_detailed(
        fits,
        abls,
        _movers(world) if movers is None else movers,
        world.roles,
        world.systems,
        world.ages,
        world.pace,
    )[0]


def _row(table: pd.DataFrame, stat: str, season: str, predictor: str) -> pd.Series:
    sel = table[
        (table["stat"] == stat)
        & (table["target_season"] == season)
        & (table["predictor"] == predictor)
    ]
    assert len(sel) == 1
    return sel.iloc[0]


# ---------------------------------------------------------------- movers


def _unit(season: str, player: int, team: int, poss: float, pts: float = 10.0) -> dict[str, Any]:
    return {"season": season, "player_id": player, "team_id": team, "poss": poss, "pts": pts}


def _segments(rows: list[tuple[str, int, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "season": s,
                "team_id": t,
                "side": side,
                "tier": "box",
                "unit": "segment",
                "segment": seg,
                "coach": c,
                "axis_1": 0.0,
            }
            for s, t, seg, c in rows
            for side in ("O", "D")
        ]
    )


def test_heldout_movers_detects_team_coach_and_no_change() -> None:
    systems = _segments(
        [
            ("2023-24", 10, 0, "A"),
            ("2023-24", 10, 1, "A2"),  # later segment: only the first segment's coach counts
            ("2023-24", 12, 0, "C"),
            ("2024-25", 10, 0, "B"),  # coach change on team 10
            ("2024-25", 11, 0, "Z"),
            ("2024-25", 12, 0, "C"),
        ]
    )
    exposure = pd.DataFrame(
        [
            _unit("2023-24", 1, 10, 500),  # p1: team change
            _unit("2024-25", 1, 11, 400),
            _unit("2023-24", 2, 10, 500),  # p2: same team, coach A -> B
            _unit("2024-25", 2, 10, 400),
            _unit("2023-24", 3, 12, 500),  # p3: nothing changes
            _unit("2024-25", 3, 12, 400),
            _unit("2024-25", 4, 10, 400),  # p4: no 2023-24 unit
            _unit("2023-24", 5, 10, 100),  # p5: traded, main team is 12 (900 poss)
            _unit("2023-24", 5, 12, 900),
            _unit("2024-25", 5, 10, 400),  # back on 10 (seen in 2023-24) but coach B != C
        ]
    )
    m = fv.heldout_movers(exposure, systems)
    got = m.set_index("player_id")
    assert sorted(got.index) == [1, 2, 5]
    assert bool(got.loc[1, "team_changed"]) and bool(got.loc[1, "coach_changed"])
    assert got.loc[1, "prev_team_id"] == 10 and got.loc[1, "new_coach"] == "Z"
    assert not got.loc[2, "team_changed"] and got.loc[2, "coach_changed"]
    assert got.loc[2, "new_coach"] == "B"
    assert not got.loc[5, "team_changed"] and got.loc[5, "coach_changed"]
    assert got.loc[5, "prev_team_id"] == 12
    assert got.loc[5, "prev_poss"] == pytest.approx(1000.0)
    assert m.attrs["n_no_train_unit"] == 1
    assert m.attrs["n_non_movers"] == 1
    assert m.attrs["train_last"] == "2023-24"
    assert m.attrs["targets"] == ["2024-25", "2025-26"]


def test_heldout_movers_pools_previous_counts() -> None:
    systems = _segments([("2023-24", 10, 0, "A"), ("2024-25", 11, 0, "Z")])
    exposure = pd.DataFrame(
        [
            _unit("2023-24", 1, 10, 600, pts=30.0),
            _unit("2023-24", 1, 12, 400, pts=10.0),
            _unit("2024-25", 1, 11, 400),
        ]
    )
    m = fv.heldout_movers(exposure, systems)
    assert m["prev_poss"].iloc[0] == pytest.approx(1000.0)
    assert m["prev_pts"].iloc[0] == pytest.approx(40.0)
    assert m["prev_team_id"].iloc[0] == 10  # most possessions


def test_heldout_movers_parameterised_seasons() -> None:
    systems = _segments([("2021-22", 10, 0, "A"), ("2022-23", 11, 0, "Z")])
    exposure = pd.DataFrame(
        [_unit("2021-22", 1, 10, 500), _unit("2022-23", 1, 11, 400), _unit("2023-24", 1, 11, 400)]
    )
    m = fv.heldout_movers(exposure, systems, train_last="2021-22", targets=("2022-23",))
    assert list(m["season"]) == ["2022-23"]
    with pytest.raises(ValueError, match="after train_last"):
        fv.heldout_movers(exposure, systems, train_last="2022-23", targets=("2021-22",))


# ---------------------------------------------------------------- coach system source


def test_heldout_movers_defaults_are_the_config_seasons() -> None:
    params = inspect.signature(fv.heldout_movers).parameters
    assert params["train_last"].default is config.TRAIN_LAST
    assert params["targets"].default is config.HELDOUT_SEASONS


def test_system_axes_use_latest_training_segment_else_team_fallback() -> None:
    def seg(season: str, team: int, segment: int, coach: str, a1: float) -> dict[str, Any]:
        return {
            "season": season,
            "team_id": team,
            "side": "O",
            "tier": "box",
            "unit": "segment",
            "segment": segment,
            "coach": coach,
            "axis_1": a1,
        }

    team_season = {
        "season": "2023-24",
        "team_id": 11,
        "side": "O",
        "tier": "box",
        "unit": "team_season",
        "segment": 1,
        "coach": "x",
        "axis_1": -7.0,
    }
    systems = pd.DataFrame(
        [
            seg("2021-22", 10, 0, "Z", 1.0),
            seg("2022-23", 12, 0, "Z", 2.0),  # on another team, later: this one
            seg("2023-24", 13, 0, "Z", 3.0),
            seg("2024-25", 14, 0, "Z", 99.0),  # not a training season
            seg("2024-25", 11, 0, "NEW", 77.0),  # target-season segment must be ignored
            team_season,
            {**team_season, "season": "2024-25", "axis_1": 55.0},  # so must target team axes
        ]
    )
    movers = pd.DataFrame(
        {
            "season": ["2024-25", "2024-25"],
            "player_id": [1, 2],
            "team_id": [11, 11],
            "new_coach": ["Z", "NEW"],  # NEW has no training segment
        }
    )
    axes, source = fv._system_axes(movers, systems, "O", ["axis_1"], "2023-24")
    assert list(source) == ["coach_segment", "team_fallback"]
    assert axes["axis_1"].tolist() == [3.0, -7.0]
    # With the 2023-24 segment absent the 2022-23 one (other team) is the latest.
    no_2324 = systems[~((systems["season"] == "2023-24") & (systems["unit"] == "segment"))]
    axes2, source2 = fv._system_axes(movers, no_2324, "O", ["axis_1"], "2023-24")
    assert axes2["axis_1"].tolist() == [2.0, -7.0]
    assert list(source2) == ["coach_segment", "team_fallback"]


# ---------------------------------------------------------------- metrics by hand


def test_summarise_hand_computed_three_units() -> None:
    poss = np.array([100.0, 200.0, 100.0])
    y = np.array([5.0, 10.0, 3.0])
    model_rate = np.array([5.0, 5.0, 4.0])  # mu = 5, 10, 4
    b1_rate = np.array([4.0, 6.0, 2.0])  # mu = 4, 12, 2
    rows, _ = fv._summarise(
        "pts",
        "both",
        y,
        poss,
        {"model": model_rate, "B1": b1_rate},
        np.array([1, 2, 3]),
        with_rmse=True,
    )
    by = {r["predictor"]: r for r in rows}

    def dev(y_: float, mu: float) -> float:
        return 2 * (y_ * math.log(y_ / mu) - (y_ - mu))

    d_model = [0.0, 0.0, dev(3, 4)]
    d_b1 = [dev(5, 4), dev(10, 12), dev(3, 2)]
    diffs = [b - m for b, m in zip(d_b1, d_model, strict=True)]
    mean_diff = sum(diffs) / 3
    sd = math.sqrt(sum((d - mean_diff) ** 2 for d in diffs) / 2)
    assert by["model"]["mean_dev"] == pytest.approx(sum(d_model) / 3)
    assert by["B1"]["mean_dev"] == pytest.approx(sum(d_b1) / 3)
    assert by["B1"]["dev_diff_vs_model"] == pytest.approx(mean_diff)
    assert by["B1"]["se_dev_diff_iid"] == pytest.approx(sd / math.sqrt(3))
    assert by["B1"]["n_players"] == 3
    assert by["model"]["rmse"] == pytest.approx(math.sqrt((100 * 0 + 200 * 0 + 100 * 1) / 400))
    assert by["B1"]["rmse"] == pytest.approx(math.sqrt((100 + 200 + 100) / 400))
    assert by["model"]["n"] == 3 and by["model"]["poss"] == pytest.approx(400.0)
    assert math.isnan(by["model"]["dev_diff_vs_model"])


def _dev(y_: float, mu: float) -> float:
    return 2 * (y_ * math.log(y_ / mu) - (y_ - mu)) if y_ > 0 else 2 * mu


def _five_unit_case() -> tuple[Any, ...]:
    poss = np.array([100.0, 100.0, 200.0, 100.0, 100.0])
    y = np.array([5.0, 6.0, 10.0, 3.0, 7.0])
    model = np.array([5.0, 4.0, 5.5, 4.0, 6.0])
    b1 = np.array([4.0, 6.0, 4.0, 2.0, 9.0])
    return y, poss, model, b1


def test_summarise_clustered_se_matches_a_hand_computation_with_repeated_units() -> None:
    y, poss, model, b1 = _five_unit_case()
    players = np.array([7, 7, 8, 8, 9])  # three players, two of them with two units
    rows, _ = fv._summarise(
        "pts", "both", y, poss, {"model": model, "B1": b1}, players, with_rmse=True
    )
    by = {r["predictor"]: r for r in rows}
    d = [
        _dev(yy, b * pp / 100) - _dev(yy, m * pp / 100)
        for yy, pp, m, b in zip(y, poss, model, b1, strict=True)
    ]
    dbar = sum(d) / 5
    sums = [d[0] + d[1] - 2 * dbar, d[2] + d[3] - 2 * dbar, d[4] - dbar]
    expected = math.sqrt(3 / 2 * sum(t * t for t in sums)) / 5
    assert by["B1"]["se_dev_diff"] == pytest.approx(expected)
    assert by["B1"]["n_players"] == 3
    iid = math.sqrt(sum((x - dbar) ** 2 for x in d) / 4) / math.sqrt(5)
    assert by["B1"]["se_dev_diff_iid"] == pytest.approx(iid)
    assert not math.isclose(expected, iid, rel_tol=1e-3)
    assert math.isnan(by["model"]["se_dev_diff"]) and math.isnan(by["model"]["se_dev_diff_iid"])


def test_summarise_clustered_se_equals_iid_when_every_player_has_one_unit() -> None:
    # G/(G-1) = n/(n-1) when G = n, so the two formulas coincide exactly.
    y, poss, model, b1 = _five_unit_case()
    rows, _ = fv._summarise(
        "pts", "both", y, poss, {"model": model, "B1": b1}, np.arange(5), with_rmse=False
    )
    b = next(r for r in rows if r["predictor"] == "B1")
    assert b["n_players"] == 5
    assert b["se_dev_diff"] == pytest.approx(b["se_dev_diff_iid"], rel=1e-12)


def test_summarise_clustered_se_is_nan_with_fewer_than_two_players() -> None:
    y, poss, model, b1 = _five_unit_case()
    rows, _ = fv._summarise(
        "pts", "both", y, poss, {"model": model, "B1": b1}, np.full(5, 7), with_rmse=False
    )
    b = next(r for r in rows if r["predictor"] == "B1")
    assert math.isnan(b["se_dev_diff"]) and b["n_players"] == 1
    assert np.isfinite(b["se_dev_diff_iid"])


def test_validate_returns_per_unit_scores_that_reproduce_the_summary(
    planted_world: World, planted_fits: tuple[dict[str, sf.FactorFit], dict[str, fv.AblationFit]]
) -> None:
    fits, abls = planted_fits
    table, units = fv.validate_factors_detailed(
        fits,
        abls,
        _movers(planted_world),
        planted_world.roles,
        planted_world.systems,
        planted_world.ages,
        planted_world.pace,
    )
    assert table.equals(_validate(planted_world, fits, abls))
    assert list(units.columns) == [
        "stat", "target_season", "player_id", "team_id",
        "dev_model", "dev_b1", "dev_b2", "dev_ablation",
    ]  # fmt: skip
    for stat in STATS:
        u = units[units["stat"] == stat]
        both = _row(table, stat, "both", "B1")
        assert len(u) == both["n"]
        assert (u["dev_b1"] - u["dev_model"]).mean() == pytest.approx(both["dev_diff_vs_model"])
        assert u["player_id"].nunique() == both["n_players"]
    pooled = _row(table, "pooled", "both", "ablation")
    assert pooled["n"] == len(units)
    assert pooled["n_players"] == units["player_id"].nunique()
    d = (units["dev_ablation"] - units["dev_model"]).to_numpy()
    g = units["player_id"].nunique()
    s = pd.Series(d - d.mean()).groupby(units["player_id"].to_numpy()).sum()
    assert pooled["se_dev_diff"] == pytest.approx(
        math.sqrt(g / (g - 1) * float((s**2).sum())) / len(d)
    )


# ---------------------------------------------------------------- ablation


def test_both_fit_classes_share_one_frozen_coefficient_reader() -> None:
    """alpha, delta and age2 are defined once, on a base class both fits inherit."""
    for cls in (sf.FactorFit, fv.AblationFit):
        assert issubclass(cls, sf.FactorFitBase)
        assert cls.__dataclass_params__.frozen
        assert [f.name for f in dataclasses.fields(cls)][:2] == ["design", "fit"]
        for name in ("alpha", "delta", "age2"):
            assert getattr(cls, name) is getattr(sf.FactorFitBase, name)


def test_fit_ablation_drops_terms_and_is_unpenalized(planted_world: World) -> None:
    train = planted_world.exposure[planted_world.exposure["season"].isin(TRAIN)]
    d = sf.build_design(
        train, planted_world.ages, planted_world.roles, planted_world.systems, "pts"
    )
    ab = fv.fit_ablation(d)
    assert ab.fit.converged and ab.fit.lam == 0.0
    assert len(ab.fit.coef) == d.term_start
    assert set(ab.alpha()) == set(d.players)
    assert ab.delta()[d.seasons[0]] == 0.0 and set(ab.delta()) == set(d.seasons)
    assert math.isfinite(ab.age2())


# ---------------------------------------------------------------- prediction


def test_predict_rates_matches_hand_formula_and_counts_exclusions(
    planted_world: World, planted_fits: tuple[dict[str, sf.FactorFit], dict[str, fv.AblationFit]]
) -> None:
    fits, abls = planted_fits
    movers = _movers(planted_world)
    fit = fits["pts"]
    pred = fv.predict_rates(
        fit, movers, planted_world.roles, planted_world.systems, planted_world.ages, "pts"
    )
    assert set(pred["source"]) <= {"coach_segment", "team_fallback"}
    assert (pred["source"] == "coach_segment").all()  # every coach has a training segment
    # hand formula for the first predicted unit
    row = pred.iloc[0]
    d = fit.design
    pid, season, team = int(row["player_id"]), row["season"], int(row["team_id"])
    roles, ages, sysa = planted_world.roles, planted_world.ages, planted_world.systems
    role = roles[(roles["season"] == TRAIN_LAST) & (roles["player_id"] == pid)].iloc[0]
    age = ages[(ages["season"] == season) & (ages["player_id"] == pid)]["age"].iloc[0]
    mv = movers[(movers["season"] == season) & (movers["player_id"] == pid)]
    coach = mv[mv["team_id"] == team]["new_coach"].iloc[0]
    seg = sysa[
        (sysa["unit"] == "segment")
        & (sysa["side"] == "O")
        & (sysa["coach"] == coach)
        & (sysa["season"] == TRAIN_LAST)
    ].iloc[0]
    eta = fit.alpha()[pid] + fit.delta()[TRAIN_LAST]
    eta += fit.age2() * ((age - d.age_center) / d.age_scale) ** 2
    for (r, j), b in fit.beta().items():
        eta += role[f"modern_p_{r}"] * seg[f"axis_{j}"] * b
    assert row["rate"] == pytest.approx(math.exp(eta))
    ab = fv.predict_rates(
        abls["pts"], movers, planted_world.roles, planted_world.systems, planted_world.ages, "pts"
    )
    assert (ab["source"] == "none").all()
    assert set(pred.attrs["n_excluded"]) >= {"all_zero_player", "no_alpha", "missing_age"}


def test_predict_rates_excludes_players_without_alpha(planted_world: World) -> None:
    train = planted_world.exposure[planted_world.exposure["season"].isin(TRAIN)]
    keep = train[train["player_id"] != 1]  # player 1 is not in the fit
    design = sf.build_design(
        keep, planted_world.ages, planted_world.roles, planted_world.systems, "pts"
    )
    fit = sf.fit_system_factors(design, B=5)
    pred = fv.predict_rates(
        fit,
        _movers(planted_world),
        planted_world.roles,
        planted_world.systems,
        planted_world.ages,
        "pts",
    )
    assert 1 not in set(pred["player_id"])
    assert pred.attrs["n_excluded"]["no_alpha"] == 2  # player 1's two target units
    assert np.isfinite(pred["rate"]).all()


# ---------------------------------------------------------------- recovery on movers


def test_model_beats_b1_and_ablation_with_planted_system_effects(
    planted_world: World, planted_fits: tuple[dict[str, sf.FactorFit], dict[str, fv.AblationFit]]
) -> None:
    fits, abls = planted_fits
    table = _validate(planted_world, fits, abls)
    for stat in (*STATS, "pooled"):
        for predictor in ("B1", "ablation"):
            r = _row(table, stat, "both", predictor)
            assert r["dev_diff_vs_model"] > 2 * r["se_dev_diff"] > 0, (stat, predictor, r)
        assert _row(table, stat, "both", "B2")["dev_diff_vs_model"] > 0
    beats = table.attrs["stats_model_beats"]["both"]
    assert beats == {"B1": 2, "B2": 2, "ablation": 2, "n_stats": 2}
    assert set(table["target_season"]) == {*TARGETS, "both"}


def test_model_does_not_systematically_beat_or_lose_to_ablation_without_planted_effects() -> None:
    # The paired SE is optimistic (null z has SD ~1.2-1.5, not 1), so a single-seed |z| < 2 check
    # is fragile. The mean of z over independent null worlds, against its own empirical SD, is not.
    z: dict[str, list[float]] = {stat: [] for stat in (*STATS, "pooled")}
    for seed in range(10):
        world = make_world(seed=seed, planted=False)
        fits, abls = _fit_all(world)
        table = _validate(world, fits, abls)
        for stat in z:
            r = _row(table, stat, "both", "ablation")
            z[stat].append(float(r["dev_diff_vs_model"] / r["se_dev_diff"]))
    t_crit = float(scipy_stats.t.ppf(0.975, 9))  # 10 worlds -> 9 df
    for stat, values in z.items():
        v = np.asarray(values)
        t = v.mean() / (v.std(ddof=1) / math.sqrt(v.size))
        assert abs(t) < t_crit, (stat, t, values)


# ---------------------------------------------------------------- leakage


def test_no_heldout_row_reaches_the_solver(monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end: every solver call sees only training offsets, through fit and validation."""
    world = make_world(planted=True)

    def offsets(seasons: Any) -> set[float]:
        rows = world.exposure[world.exposure["season"].isin(seasons)]
        return set(np.round(np.log(rows["poss"].to_numpy() / 100), 12))

    train_off, tgt_off = offsets(TRAIN), offsets(TARGETS)
    seen: list[tuple[str, set[float]]] = []

    def spied(name: str, real: Any) -> Any:
        def spy(x: Any, y: Any, offset: Any, *a: Any, **k: Any) -> Any:
            seen.append((name, set(np.round(np.asarray(offset), 12))))
            return real(x, y, offset, *a, **k)

        return spy

    monkeypatch.setattr(glm, "fit_poisson", spied("fit_poisson", glm.fit_poisson))
    monkeypatch.setattr(glm, "cv_lambda", spied("cv_lambda", glm.cv_lambda))
    fits, abls = _fit_all(world)
    n_fit = len(seen)
    movers = fv.heldout_movers(
        world.exposure, world.systems, train_last=TRAIN_LAST, targets=TARGETS
    )
    fv.validate_factors_detailed(
        fits, abls, movers, world.roles, world.systems, world.ages, world.pace
    )[0]
    assert {name for name, _ in seen} == {"fit_poisson", "cv_lambda"}
    assert not train_off & tgt_off  # the check below can tell the two apart
    assert all(not (o & tgt_off) for _, o in seen)
    assert all(o <= train_off for _, o in seen)
    assert len(seen) == n_fit  # no solver call during movers or validation


def test_validate_factors_wrapper_is_gone() -> None:
    assert not hasattr(fv, "validate_factors")


def test_validate_rejects_a_fit_that_saw_target_seasons(planted_world: World) -> None:
    leaky = planted_world.exposure[planted_world.exposure["season"] != TARGETS[1]]
    design = sf.build_design(
        leaky, planted_world.ages, planted_world.roles, planted_world.systems, "pts"
    )
    fit = sf.fit_system_factors(design, B=3)
    with pytest.raises(ValueError, match="target"):
        _validate(planted_world, {"pts": fit}, {"pts": fv.fit_ablation(design)})


# ---------------------------------------------------------------- baselines


def test_b2_scales_b1_by_pace_ratio_and_excludes_unknown_pace(
    planted_world: World, planted_fits: tuple[dict[str, sf.FactorFit], dict[str, fv.AblationFit]]
) -> None:
    fits, abls = planted_fits
    pace = pd.Series(np.linspace(95.0, 104.0, len(TEAMS)), index=TEAMS)
    movers = _movers(planted_world)
    args = (movers, planted_world.roles, planted_world.systems, planted_world.ages)
    u, excl, _ = fv._stat_units("pts", fits["pts"], abls["pts"], *args, pace)
    np.testing.assert_allclose(
        u["B2"], u["B1"] * pace[u["team_id"]].to_numpy() / pace[u["prev_team_id"]].to_numpy()
    )
    np.testing.assert_allclose(u["B1"], 100 * u["prev_y"] / u["prev_poss"])
    assert excl["no_pace"] == 0
    u2, excl2, _ = fv._stat_units("pts", fits["pts"], abls["pts"], *args, pace.drop(TEAMS[0]))
    assert excl2["no_pace"] > 0 and len(u2) < len(u)
    assert not (u2["team_id"] == TEAMS[0]).any() and not (u2["prev_team_id"] == TEAMS[0]).any()


# ------------------------------------------------------- rate start (T12)


def test_ablation_fails_from_a_zero_start_and_converges_from_the_rate_start() -> None:
    from test_system_factors import _design, make_stub_world

    design = _design(make_stub_world())
    k = design.term_start
    zero = glm.fit_poisson(
        design.x[:, :k].tocsr(), design.y, design.offset, np.zeros(k, dtype=bool), 0.0
    )
    assert not zero.converged  # reproduces the failure on this design
    ab = fv.fit_ablation(design)
    assert ab.fit.converged
    assert ab.fit.coef.shape == (k,)
    assert ab.fit.deviance <= zero.deviance + 1e-6


def test_ablation_uses_the_shared_rate_start(
    planted_world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    design = sf.build_design(
        planted_world.exposure,
        planted_world.ages,
        planted_world.roles,
        planted_world.systems,
        "pts",
    )
    seen: list[Any] = []
    real = glm.fit_poisson

    def spy(*args: Any, **kwargs: Any) -> glm.PoissonFit:
        seen.append(kwargs.get("x0"))
        return real(*args, **kwargs)

    monkeypatch.setattr(fv.glm, "fit_poisson", spy)
    fv.fit_ablation(design)
    np.testing.assert_array_equal(seen[0], sf.rate_start(design, n_cols=design.term_start))
