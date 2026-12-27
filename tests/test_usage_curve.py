"""Tests for simnba.usage_curve: FT trip coefficient, usage frame, curve fit and validation."""

import dataclasses
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

from simnba.config import DUCKDB_PATH
from simnba.usage_curve import (
    BASES,
    FIRST_PBP_YEAR,
    UsageCurve,
    _arrays,
    _basis_columns,
    _bootstrap,
    _design,
    _make_spec,
    _solve_within,
    classify_ft_sub_type,
    count_ft_trips,
    fit_ft_trip_coef,
    fit_usage_curve,
    usage_frame,
    validate_usage_curve,
)

# ---------------------------------------------------------------- synthetic data

TRUE_B1 = -0.8  # slope of the planted g at usage 0.20
TRUE_B2 = -8.0  # planted curvature (zero for the linear scenario)
USG0 = 0.20


def true_g(usg: np.ndarray | float, b2: float = TRUE_B2) -> np.ndarray | float:
    """Planted usage-efficiency curve."""
    return TRUE_B1 * (usg - USG0) + b2 * (usg - USG0) ** 2


def true_slope(usg: float, b2: float = TRUE_B2) -> float:
    """Derivative of the planted curve."""
    return TRUE_B1 + 2.0 * b2 * (usg - USG0)


def make_panel(seed: int = 7, n_players: int = 700, b2: float = TRUE_B2) -> pd.DataFrame:
    """Players with planted alpha_i correlated with their mean usage (confounding)."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid in range(n_players):
        mu = rng.normal(USG0, 0.04)
        alpha = 1.5 * (mu - USG0) + rng.normal(0, 0.02)  # better shooters get more usage
        start = int(rng.integers(0, 6))
        length = int(rng.integers(4, 8))
        age0 = int(rng.integers(20, 27))
        for t in range(length):
            season_year = 2000 + start + t
            usg = float(np.clip(mu + rng.normal(0, 0.04), 0.05, 0.45))
            age = age0 + t
            delta = 0.004 * (season_year - 2000)
            eff = (
                0.55
                + alpha
                + delta
                + true_g(usg, b2)
                + 0.01 * (age - 25)
                - 0.001 * (age - 25) ** 2
                + rng.normal(0, 0.03)
            )
            attempts = float(rng.uniform(400, 1500))
            rows.append(
                {
                    "season": f"{season_year}-{(season_year + 1) % 100:02d}",
                    "player_id": pid,
                    "usg": usg,
                    "age": float(age),
                    "pts": 2.0 * attempts * eff,
                    "fga": attempts,
                    "fta": 0.0,
                    "attempts": attempts,
                    "eff": eff,
                }
            )
    frame = pd.DataFrame(rows)
    frame.attrs["ft_trip_coef"] = 0.44
    return frame


TRAIN = [f"{y}-{(y + 1) % 100:02d}" for y in range(2000, 2011)]


@pytest.fixture(scope="module")
def quad_curve() -> tuple[UsageCurve, pd.DataFrame]:
    frame = make_panel()
    return fit_usage_curve(frame, train=TRAIN, seed=42), frame


def weighted_slope(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    xc = x - np.average(x, weights=w)
    return float(np.sum(w * xc * (y - np.average(y, weights=w))) / np.sum(w * xc**2))


# ---------------------------------------------------------------- free-throw trips


@pytest.mark.parametrize(
    ("sub_type", "expected"),
    [
        ("Free Throw 1 of 2", True),
        ("Free Throw 2 of 2", False),
        ("Free Throw 1 of 3", True),
        ("Free Throw 3 of 3", False),
        ("Free Throw 1 of 1", False),
        ("Free Throw Technical", False),
        ("Free Throw Technical 1 of 2", False),
        ("Free Throw Flagrant 1 of 2", True),
        ("Free Throw Flagrant 2 of 3", False),
        ("Free Throw Flagrant 1 of 1", False),
        ("Free Throw Clear Path 1 of 2", True),
        ("Free Throw Clear Path 2 of 2", False),
        # bare first shot of a flagrant pair: its "Flagrant 1 of 2" partner starts the trip
        ("Free Throw Clear Path", False),
    ],
)
def test_classify_ft_sub_type(sub_type: str, expected: bool) -> None:
    assert classify_ft_sub_type(sub_type) is expected


@pytest.mark.parametrize(
    "sub_type",
    [
        "",
        "Free Throw",
        "Free Throw Flagrant",
        "Free Throw 4 of 2",
        "Jump Shot",
        "Free Throw X 1 of 2",
    ],
)
def test_classify_ft_sub_type_unknown_raises(sub_type: str) -> None:
    with pytest.raises(ValueError, match="free-throw sub_type"):
        classify_ft_sub_type(sub_type)


def test_flagrant_pair_counts_one_trip_and_two_shots() -> None:
    # Old PBP labels a flagrant pair "Clear Path" (no "n of m") then "Flagrant 1 of 2"
    pbp = pd.DataFrame(
        {
            "season": ["1996-97", "1996-97"],
            "person_id": [213, 213],
            "action_type": ["Free Throw", "Free Throw"],
            "sub_type": ["Free Throw Clear Path", "Free Throw Flagrant 1 of 2"],
        }
    )
    counts = count_ft_trips(pbp)
    assert int(counts["fta"].sum()) == 2
    assert int(counts["trips"].sum()) == 1


def make_pbp(fta_per_player: dict[int, int], season: str = "2015-16") -> pd.DataFrame:
    """PBP-like FT events with exactly 0.4 trips per FTA (F multiple of 5).

    Per player: 0.4F two-shot trips (0.8F FTA), the remaining 0.2F as and-ones / technicals.
    """
    rows = []
    for pid, fta in fta_per_player.items():
        trips = int(0.4 * fta)
        rest = fta - 2 * trips
        for _ in range(trips):
            rows += [(pid, "Free Throw 1 of 2"), (pid, "Free Throw 2 of 2")]
        rows += [(pid, "Free Throw 1 of 1")] * (rest // 2)
        rows += [(pid, "Free Throw Technical")] * (rest - rest // 2)
    pbp = pd.DataFrame(rows, columns=["person_id", "sub_type"])
    pbp["season"] = season
    pbp["action_type"] = "Free Throw"
    return pbp


def test_k_recovers_planted_trips_per_fta() -> None:
    pbp = make_pbp({1: 50, 2: 200, 3: 405, 4: 5, 5: 1000})
    counts = count_ft_trips(pbp)
    assert counts["fta"].sum() == 1660
    con = duckdb.connect(":memory:")
    con.register("pbp_df", pbp)
    con.execute("CREATE VIEW raw_playbyplayv3__playbyplay AS SELECT * FROM pbp_df")
    assert fit_ft_trip_coef(con, ["2015-16"]) == pytest.approx(0.4, abs=1e-12)


def test_count_ft_trips_ignores_non_free_throws_and_other_seasons() -> None:
    pbp = make_pbp({1: 10})
    noise = pd.DataFrame(
        {"person_id": [1], "sub_type": ["Jump Shot"], "season": ["2015-16"], "action_type": ["2pt"]}
    )
    counts = count_ft_trips(pd.concat([pbp, noise], ignore_index=True))
    assert counts["fta"].sum() == 10


def test_fit_ft_trip_coef_rejects_pre_pbp_era_and_empty() -> None:
    con = duckdb.connect(":memory:")
    with pytest.raises(ValueError, match="before"):
        fit_ft_trip_coef(con, ["1995-96"])
    with pytest.raises(ValueError, match="empty"):
        fit_ft_trip_coef(con, [])


def test_fit_ft_trip_coef_rejects_heldout_seasons() -> None:
    con = duckdb.connect(":memory:")
    with pytest.raises(ValueError, match="held-out"):
        fit_ft_trip_coef(con, ["2024-25"])
    with pytest.raises(ValueError, match="held-out"):
        fit_ft_trip_coef(con, ["2022-23", "2025-26"])


# ---------------------------------------------------------------- usage_frame


def make_store(base_rows: list[tuple], adv_rows: list[tuple]) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    base = pd.DataFrame(base_rows, columns=["season", "player_id", "age", "pts", "fga", "fta"])
    adv = pd.DataFrame(adv_rows, columns=["season", "player_id", "usg_pct"])
    con.register("base_df", base)
    con.register("adv_df", adv)
    con.execute("CREATE VIEW raw_leaguedashplayerstats__base AS SELECT * FROM base_df")
    con.execute("CREATE VIEW raw_leaguedashplayerstats__advanced AS SELECT * FROM adv_df")
    return con


def test_usage_frame_formula_and_zero_attempt_drop() -> None:
    con = make_store(
        [("2023-24", 1, 25.0, 1000, 800, 200), ("2023-24", 2, 30.0, 0, 0, 0)],
        [("2023-24", 1, 0.25), ("2023-24", 2, 0.0)],
    )
    frame = usage_frame(con, ["2023-24"], 0.4)
    assert len(frame) == 1
    row = frame.iloc[0]
    assert row["attempts"] == pytest.approx(880.0)
    assert row["eff"] == pytest.approx(1000 / (2 * 880.0))
    assert frame.attrs["n_dropped_zero_attempts"] == 1
    assert frame.attrs["ft_trip_coef"] == 0.4


def test_usage_frame_counts_rows_dropped_by_merge() -> None:
    con = make_store(
        [("2023-24", 1, 25.0, 10, 8, 2), ("2023-24", 3, 25.0, 10, 8, 2)],
        [("2023-24", 1, 0.2), ("2023-24", 4, 0.2)],
    )
    frame = usage_frame(con, ["2023-24"], 0.4)
    assert len(frame) == 1
    assert frame.attrs["n_dropped_unmerged"] == 2  # base-only player 3 and advanced-only player 4


def test_usage_frame_duplicates_and_early_seasons_raise() -> None:
    dup = make_store(
        [("2023-24", 1, 25.0, 10, 8, 2), ("2023-24", 1, 25.0, 10, 8, 2)],
        [("2023-24", 1, 0.2)],
    )
    with pytest.raises(ValueError, match="more than one row"):
        usage_frame(dup, ["2023-24"], 0.4)
    with pytest.raises(ValueError, match="before"):
        usage_frame(dup, ["1995-96"], 0.4)


# ---------------------------------------------------------------- the curve


def test_within_player_slope_recovered_and_pooled_biased(
    quad_curve: tuple[UsageCurve, pd.DataFrame],
) -> None:
    curve, frame = quad_curve
    med = curve.anchor_usg
    truth = true_slope(med)
    est = curve.slope_at(med)
    assert est == pytest.approx(truth, rel=0.10)
    train = frame[frame["season"].isin(TRAIN)]
    pooled = weighted_slope(
        train["usg"].to_numpy(), train["eff"].to_numpy(), train["attempts"].to_numpy()
    )
    # Confounding by alpha pushes the naive slope far from truth; fixed effects do not.
    assert abs(pooled - truth) > abs(est - truth)
    assert abs(pooled - truth) > 0.3


def test_curve_is_anchored_at_median_usage(quad_curve: tuple[UsageCurve, pd.DataFrame]) -> None:
    curve, _ = quad_curve
    assert float(curve.predict(np.array([curve.anchor_usg]))[0]) == pytest.approx(0.0, abs=1e-12)
    assert (
        curve.band["g_lo"][
            curve.band["grid"].index(
                min(curve.band["grid"], key=lambda g: abs(g - curve.anchor_usg))
            )
        ]
        <= 1e-9
    )


def test_planted_curve_shape_recovered(quad_curve: tuple[UsageCurve, pd.DataFrame]) -> None:
    curve, _ = quad_curve
    grid = np.linspace(0.12, 0.28, 9)
    est = curve.predict(grid)
    truth = true_g(grid) - true_g(curve.anchor_usg)
    assert np.max(np.abs(est - truth)) < 0.02


def test_slope_at_matches_finite_difference(quad_curve: tuple[UsageCurve, pd.DataFrame]) -> None:
    curve, _ = quad_curve
    for u in (0.12, curve.anchor_usg, 0.3):
        h = 1e-6
        fd = (curve.predict(np.array([u + h]))[0] - curve.predict(np.array([u - h]))[0]) / (2 * h)
        assert curve.slope_at(u) == pytest.approx(fd, rel=1e-4, abs=1e-6)


def test_basis_selection_quadratic_on_quadratic_data(
    quad_curve: tuple[UsageCurve, pd.DataFrame],
) -> None:
    curve, _ = quad_curve
    assert curve.basis == "quadratic"
    assert set(curve.cv_mse) == {"linear", "quadratic", "spline"}
    assert curve.cv_mse["quadratic"] < curve.cv_mse["linear"]


def test_basis_selection_linear_on_linear_data() -> None:
    frame = make_panel(seed=11, b2=0.0)
    curve = fit_usage_curve(frame, train=TRAIN, seed=42, n_boot=20)
    assert curve.basis == "linear"
    assert curve.slope_at(curve.anchor_usg) == pytest.approx(TRUE_B1, rel=0.10)


def test_bootstrap_deterministic_and_band_covers_truth(
    quad_curve: tuple[UsageCurve, pd.DataFrame],
) -> None:
    curve, frame = quad_curve
    assert curve.seed == 42 and curve.n_boot == 200
    first = fit_usage_curve(frame, train=TRAIN, seed=42, n_boot=20)
    again = fit_usage_curve(frame, train=TRAIN, seed=42, n_boot=20)
    assert again.band == first.band
    other = fit_usage_curve(frame, train=TRAIN, seed=43, n_boot=20)
    assert other.band != first.band
    lo, hi = curve.band["slope_lo"], curve.band["slope_hi"]
    assert lo < true_slope(curve.anchor_usg) < hi
    assert lo < curve.slope_at(curve.anchor_usg) < hi


def test_band_includes_selection_uncertainty(quad_curve: tuple[UsageCurve, pd.DataFrame]) -> None:
    curve, _ = quad_curve
    freq = curve.band["basis_freq"]
    assert set(freq) == set(BASES)
    assert sum(freq.values()) == pytest.approx(1.0)
    # The true curve is quadratic: the quadratic basis is the modal pick and linear is rare.
    assert freq["linear"] < 0.05
    assert freq["quadratic"] > 0.5
    assert freq["quadratic"] > freq["spline"]
    assert curve.basis == "quadratic"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_planted_quadratic_selected_most_often_across_panels(seed: int) -> None:
    curve = fit_usage_curve(make_panel(seed=seed), train=TRAIN, n_boot=60)
    freq = curve.band["basis_freq"]
    assert freq["quadratic"] > freq["spline"] and freq["linear"] < 0.05


def test_bootstrap_cv_keeps_copies_of_a_player_in_one_fold(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Copies of a resampled player must share a CV group, or they leak across folds."""
    import simnba.usage_curve as uc

    frame = make_panel(n_players=60)
    a = _arrays(frame)
    spec = _make_spec(a.usg, a.age, a.season, a.w)
    calls = []
    real = uc._cv_folds

    def spy(arrays, groups=None):  # type: ignore[no-untyped-def]
        calls.append((arrays, groups))
        return real(arrays, groups=groups)

    monkeypatch.setattr(uc, "_cv_folds", spy)
    _bootstrap(a, spec, np.zeros(3), seed=1, n_boot=3)
    assert len(calls) == 3
    for boot, groups in calls:
        assert groups is not None
        n_copies = len(np.unique(boot.codes))
        assert len(np.unique(groups)) < n_copies  # a bootstrap sample has duplicated players
        for g in np.unique(groups):
            copies = np.unique(boot.codes[groups == g])
            # every copy of one original player sits in the same CV group and is identical
            usg = [np.sort(boot.usg[boot.codes == c]) for c in copies]
            assert all(np.array_equal(usg[0], u) for u in usg[1:])
        assert all(len(np.unique(groups[boot.codes == c])) == 1 for c in np.unique(boot.codes))


def test_cv_fold_mse_and_paired_se(quad_curve: tuple[UsageCurve, pd.DataFrame]) -> None:
    curve, _ = quad_curve
    assert set(curve.cv_fold_mse) == set(BASES) == set(curve.cv_diff_se)
    assert all(len(v) == 5 for v in curve.cv_fold_mse.values())
    chosen = np.array(curve.cv_fold_mse[curve.basis])
    assert curve.cv_diff_se[curve.basis] == 0.0
    for basis in BASES:
        if basis == curve.basis:
            continue
        diff = np.array(curve.cv_fold_mse[basis]) - chosen
        assert curve.cv_diff_se[basis] == pytest.approx(np.std(diff, ddof=1) / np.sqrt(5))
        assert curve.cv_diff_se[basis] > 0
    # linear is clearly worse on quadratic data: its mean fold difference is many SEs
    diff_lin = np.mean(np.array(curve.cv_fold_mse["linear"]) - chosen)
    assert diff_lin > 3 * curve.cv_diff_se["linear"]


def test_design_has_no_linear_age_column() -> None:
    frame = make_panel(n_players=120)
    a = _arrays(frame)
    spec = _make_spec(a.usg, a.age, a.season, a.w)
    x = _design(spec, "quadratic", a.usg, a.age, a.season)
    # 2 basis columns + age^2 + one dummy per season after the first
    assert x.shape[1] == 2 + 1 + (len(spec.seasons) - 1)


def test_g_unchanged_by_adding_linear_age(quad_curve: tuple[UsageCurve, pd.DataFrame]) -> None:
    """Age is exactly season - birth year here, so alpha_i + delta_t already absorb linear age."""
    curve, frame = quad_curve
    a = _arrays(frame[frame["season"].isin(TRAIN)].reset_index(drop=True))
    spec = _make_spec(a.usg, a.age, a.season, a.w)
    x = _design(spec, curve.basis, a.usg, a.age, a.season)
    nb = len(curve.coef)
    with_age = np.column_stack([x, (a.age - spec.age_mean) / spec.age_sd])
    beta = _solve_within(with_age, a.eff, a.w, a.codes, a.n_groups)
    assert np.allclose(beta[:nb], curve.coef, atol=1e-6)


def test_exact_within_solve_matches_sparse_lsqr(
    quad_curve: tuple[UsageCurve, pd.DataFrame],
) -> None:
    """The within-player solve is the full player+season fixed-effects WLS (Frisch-Waugh)."""
    curve, frame = quad_curve
    train = frame[frame["season"].isin(TRAIN)].reset_index(drop=True)
    z = (train["usg"].to_numpy() - curve.center) / curve.scale
    cols = _basis_columns(curve.basis, z, curve.knots)
    cols0 = _basis_columns(curve.basis, np.zeros(1), curve.knots)
    basis = cols - cols0
    players = pd.factorize(train["player_id"])[0]
    seasons = pd.factorize(train["season"])[0]
    n = len(train)
    p_dummy = csr_matrix((np.ones(n), (np.arange(n), players)))
    s_dummy = csr_matrix((np.ones(n), (np.arange(n), seasons)))[:, 1:]
    age = train["age"].to_numpy()
    dense = np.column_stack([basis, age - age.mean(), (age - age.mean()) ** 2])
    x = hstack([p_dummy, s_dummy, csr_matrix(dense)]).tocsr()
    sw = np.sqrt(train["attempts"].to_numpy())
    sol = lsqr(
        csr_matrix(x.multiply(sw[:, None])),
        train["eff"].to_numpy() * sw,
        atol=1e-14,
        btol=1e-14,
        iter_lim=20000,
    )[0]
    nb = basis.shape[1]
    off = p_dummy.shape[1] + s_dummy.shape[1]
    assert np.allclose(sol[off : off + nb], curve.coef, atol=2e-4)


def test_fit_uses_only_train_seasons_and_guards_heldout() -> None:
    frame = make_panel(n_players=300)
    late = frame.copy()
    late["season"] = "2024-25"
    both = pd.concat([frame, late], ignore_index=True)
    both.attrs["ft_trip_coef"] = 0.44
    a = fit_usage_curve(frame, train=TRAIN, seed=42, n_boot=10)
    b = fit_usage_curve(both, train=TRAIN, seed=42, n_boot=10)
    assert a.coef == b.coef
    with pytest.raises(ValueError, match="held-out"):
        fit_usage_curve(both, train=[*TRAIN, "2024-25"], seed=42, n_boot=10)
    with pytest.raises(ValueError, match="no rows"):
        fit_usage_curve(frame, train=["2015-16"], seed=42, n_boot=10)


def test_fit_requires_k() -> None:
    frame = make_panel(n_players=100)
    frame.attrs.clear()
    with pytest.raises(ValueError, match="ft_trip_coef"):
        fit_usage_curve(frame, train=TRAIN, n_boot=5)


def test_save_load_roundtrip(quad_curve: tuple[UsageCurve, pd.DataFrame], tmp_path: Path) -> None:
    curve, _ = quad_curve
    path = tmp_path / "curve.json"
    curve.save(path)
    loaded = UsageCurve.load(path)
    assert loaded == curve
    grid = np.linspace(0.1, 0.35, 7)
    assert np.allclose(loaded.predict(grid), curve.predict(grid))
    assert loaded.k == 0.44 and loaded.seed == 42 and loaded.train_seasons == tuple(TRAIN)
    assert loaded.k_tier == "pbp"
    assert loaded.cv_fold_mse == curve.cv_fold_mse and loaded.cv_diff_se == curve.cv_diff_se
    assert json.loads(path.read_text())["k_tier"] == "pbp"


def test_band_reports_bootstrap_median_and_per_basis_slopes(
    quad_curve: tuple[UsageCurve, pd.DataFrame], tmp_path: Path
) -> None:
    curve, _ = quad_curve
    assert set(curve.band["slope_by_basis"]) == set(BASES)
    # the chosen basis's slope is the headline slope, fitted the same way
    assert curve.band["slope_by_basis"][curve.basis] == pytest.approx(
        curve.slope_at(curve.anchor_usg), rel=1e-9
    )
    lo, hi = curve.band["slope_lo"], curve.band["slope_hi"]
    assert lo <= curve.band["slope_median"] <= hi
    path = tmp_path / "curve.json"
    curve.save(path)
    loaded = UsageCurve.load(path)
    assert loaded.band["slope_median"] == curve.band["slope_median"]
    assert loaded.band["slope_by_basis"] == curve.band["slope_by_basis"]


# ---------------------------------------------------------------- validation


def make_heldout(frame: pd.DataFrame, curve: UsageCurve) -> pd.DataFrame:
    """Two extra seasons generated from the same planted model, sharing player ids."""
    rng = np.random.default_rng(99)
    rows = []
    for pid, alpha_rows in frame.groupby("player_id"):
        base = alpha_rows.iloc[-1]
        # Recover alpha implicitly: eff_prior is observed, so only g differences matter.
        u1 = float(np.clip(base["usg"] + rng.normal(0, 0.05), 0.05, 0.45))
        eff1 = base["eff"] + true_g(u1) - true_g(base["usg"]) + rng.normal(0, 0.03)
        rows.append(
            {
                "season": "2024-25",
                "player_id": pid,
                "usg": u1,
                "eff": eff1,
                "attempts": base["attempts"],
            }
        )
    prior = frame.groupby("player_id").tail(1).copy()
    prior["season"] = "2023-24"
    target = pd.DataFrame(rows)
    for col in ("age", "pts", "fga", "fta"):
        target[col] = 0.0
    return pd.concat([prior, target], ignore_index=True)


def test_validate_beats_carry_over_when_curve_is_true(
    quad_curve: tuple[UsageCurve, pd.DataFrame],
) -> None:
    curve, frame = quad_curve
    held = make_heldout(frame, curve)
    out = validate_usage_curve(curve, held, [("2023-24", "2024-25")])
    rows = out.set_index("model")
    assert set(rows.index) == {"usage_curve", "carry_over", "difference"}
    assert rows.loc["usage_curve", "rmse"] < rows.loc["carry_over", "rmse"]
    assert (
        rows.loc["usage_curve", "n"] == rows.loc["carry_over", "n"] == frame["player_id"].nunique()
    )
    assert rows.loc["difference", "rmse"] == pytest.approx(
        rows.loc["carry_over", "rmse"] - rows.loc["usage_curve", "rmse"]
    )
    assert rows.loc["difference", "se"] > 0


def test_validate_rejects_pair_whose_target_was_trained_on(
    quad_curve: tuple[UsageCurve, pd.DataFrame],
) -> None:
    curve, frame = quad_curve
    with pytest.raises(ValueError, match="training"):
        validate_usage_curve(curve, frame, [(TRAIN[0], TRAIN[1])])


def test_validate_rejects_same_prior_and_target(
    quad_curve: tuple[UsageCurve, pd.DataFrame],
) -> None:
    curve, frame = quad_curve
    with pytest.raises(ValueError, match="must differ"):
        validate_usage_curve(curve, frame, [("2023-24", "2023-24")])


def test_validate_paired_se_matches_hand_computation() -> None:
    # g(u) = u - 0.2 exactly: linear basis, coef 0.1 on z = (u - 0.2) / 0.1.
    curve = UsageCurve(
        basis="linear", knots=(), center=0.2, scale=0.1, coef=(0.1,), band={}, k=0.44,
        seed=42, n_boot=0, train_seasons=("2000-01",), cv_mse={}, cv_fold_mse={},
        cv_diff_se={}, n_rows=0, n_players=0,
    )  # fmt: skip
    rows = [  # player, eff_prior, eff_target, usg_prior, usg_target, weight
        (1, 0.50, 0.52, 0.20, 0.22, 1.0),
        (2, 0.60, 0.58, 0.20, 0.20, 2.0),
        (3, 0.55, 0.60, 0.25, 0.20, 1.0),
    ]
    frame = pd.DataFrame(
        [
            {"season": s, "player_id": p, "usg": u, "eff": e, "attempts": w}
            for p, ep, et, up, ut, w in rows
            for s, u, e in (("2023-24", up, ep), ("2024-25", ut, et))
        ]
    )
    out = validate_usage_curve(curve, frame, [("2023-24", "2024-25")]).set_index("model")
    # squared errors: model (0, 0.0004, 0.01), carry-over (0.0004, 0.0004, 0.0025); weights 1,2,1
    mse_model = (0.0 + 2 * 0.0004 + 0.01) / 4
    mse_base = (0.0004 + 2 * 0.0004 + 0.0025) / 4
    d = [0.0004 - 0.0, 0.0, 0.0025 - 0.01]
    d_mean = (1 * d[0] + 2 * d[1] + 1 * d[2]) / 4
    se_mse = math.sqrt(sum(w**2 * (x - d_mean) ** 2 for w, x in zip([1, 2, 1], d, strict=True))) / 4
    assert out.loc["usage_curve", "rmse"] == pytest.approx(math.sqrt(mse_model))
    assert out.loc["carry_over", "rmse"] == pytest.approx(math.sqrt(mse_base))
    assert out.loc["difference", "se"] == pytest.approx(
        se_mse / (math.sqrt(mse_base) + math.sqrt(mse_model))
    )
    assert out.loc["difference", "n"] == 3


# ---------------------------------------------------------------- real data

REAL_DB = os.environ.get("SIMNBA_DUCKDB")
needs_db = pytest.mark.skipif(not REAL_DB, reason="SIMNBA_DUCKDB not set")


@needs_db
def test_real_k_and_usage_frame_2023_24() -> None:
    con = duckdb.connect(str(REAL_DB or DUCKDB_PATH), read_only=True)
    k = fit_ft_trip_coef(con, ["2022-23", "2023-24"])
    print(f"REAL k (2022-23..2023-24) = {k:.4f}")
    assert 0.3 < k < 0.6
    frame = usage_frame(con, ["2023-24"], k)
    print(
        f"REAL usage_frame 2023-24 rows = {len(frame)}, "
        f"dropped zero-attempt = {frame.attrs['n_dropped_zero_attempts']}"
    )
    assert len(frame) > 400
    assert frame["usg"].between(0, 1).all()


def test_run_provenance_fields_roundtrip(
    quad_curve: tuple[UsageCurve, pd.DataFrame], tmp_path: Path
) -> None:
    curve, _ = quad_curve
    assert (curve.git_commit, curve.wall_seconds) == ("unknown", 0.0)
    stamped = dataclasses.replace(curve, git_commit="abc123", wall_seconds=1.5)
    path = tmp_path / "curve.json"
    stamped.save(path)
    raw = json.loads(path.read_text())
    assert (raw["git_commit"], raw["wall_seconds"]) == ("abc123", 1.5)
    assert UsageCurve.load(path) == stamped


def test_usage_guard_starts_at_the_first_heldout_season() -> None:
    import simnba.usage_curve as uc
    from simnba.config import HELDOUT_SEASONS, TRAIN_LAST, season_start_year

    assert uc.FIRST_HELDOUT_YEAR == season_start_year(HELDOUT_SEASONS[0])
    uc._check_not_heldout([TRAIN_LAST])
    with pytest.raises(ValueError, match="held-out"):
        uc._check_not_heldout([HELDOUT_SEASONS[0]])


def test_guards_follow_config_heldout_seasons_in_a_fresh_interpreter() -> None:
    """A year typed into any guard would survive the test above; a patched config must reach it.

    The config is patched before the modules are imported, so each guard must read it at import.
    """
    import simnba.config as config

    src = Path(config.__file__).resolve().parents[1]
    script = (
        "import simnba.config as config\n"
        "config.HELDOUT_SEASONS = ('2022-23', '2023-24')\n"
        "from simnba import rapm, system_factors, usage_curve\n"
        "for module in (usage_curve, rapm, system_factors):\n"
        "    module._check_not_heldout(['2021-22'])\n"
        "    try:\n"
        "        module._check_not_heldout(['2022-23'])\n"
        "    except ValueError:\n"
        "        continue\n"
        "    raise SystemExit(f'{module.__name__} accepted the patched first held-out season')\n"
    )
    env = {**os.environ, "PYTHONPATH": str(src)}
    done = subprocess.run(
        [sys.executable, "-c", script], env=env, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_pbp_era_for_k_starts_in_1996() -> None:
    assert FIRST_PBP_YEAR == 1996


def test_real_flagrant_pair_counts_one_trip_and_two_shots() -> None:
    # Game 0029600007, 1996-97, period 3 at 7:52 (action_ids 269-273): a foul, the bare "Clear
    # Path" free throw, a team rebound, a substitution and "Flagrant 1 of 2".
    rows = [
        ("Foul", "Flagrant Type 1"),
        ("Free Throw", "Free Throw Clear Path"),
        ("Rebound", "Unknown"),
        ("Substitution", ""),
        ("Free Throw", "Free Throw Flagrant 1 of 2"),
    ]
    pbp = pd.DataFrame(
        {
            "season": "1996-97",
            "person_id": 213,
            "action_type": [action for action, _ in rows],
            "sub_type": [sub for _, sub in rows],
        }
    )
    counts = count_ft_trips(pbp)
    assert int(counts["fta"].sum()) == 2
    assert int(counts["trips"].sum()) == 1
