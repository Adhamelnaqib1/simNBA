"""Tests for simnba.usage_curve: FT trip coefficient, usage frame, curve fit and validation."""

import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr
from simnba.usage_curve import (
    UsageCurve,
    _basis_columns,
    classify_ft_sub_type,
    count_ft_trips,
    fit_ft_trip_coef,
    fit_usage_curve,
    usage_frame,
    validate_usage_curve,
)

from simnba.config import DUCKDB_PATH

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
        ("Free Throw 1 of 2", (True, 1)),
        ("Free Throw 2 of 2", (False, 1)),
        ("Free Throw 1 of 3", (True, 1)),
        ("Free Throw 3 of 3", (False, 1)),
        ("Free Throw 1 of 1", (False, 1)),
        ("Free Throw Technical", (False, 1)),
        ("Free Throw Technical 1 of 2", (False, 1)),
        ("Free Throw Flagrant 1 of 2", (True, 1)),
        ("Free Throw Flagrant 2 of 3", (False, 1)),
        ("Free Throw Flagrant 1 of 1", (False, 1)),
        ("Free Throw Clear Path 1 of 2", (True, 1)),
        ("Free Throw Clear Path 2 of 2", (False, 1)),
    ],
)
def test_classify_ft_sub_type(sub_type: str, expected: tuple[bool, int]) -> None:
    assert (classify_ft_sub_type(sub_type), 1) == expected


@pytest.mark.parametrize(
    "sub_type", ["", "Free Throw", "Free Throw 4 of 2", "Jump Shot", "Free Throw X 1 of 2"]
)
def test_classify_ft_sub_type_unknown_raises(sub_type: str) -> None:
    with pytest.raises(ValueError, match="free-throw sub_type"):
        classify_ft_sub_type(sub_type)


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
        fit_ft_trip_coef(con, ["2005-06"])
    with pytest.raises(ValueError, match="empty"):
        fit_ft_trip_coef(con, [])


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
    again = fit_usage_curve(frame, train=TRAIN, seed=42)
    assert again.band == curve.band
    assert curve.seed == 42 and curve.n_boot == 200
    other = fit_usage_curve(frame, train=TRAIN, seed=43, n_boot=30)
    assert other.band != curve.band
    lo, hi = curve.band["slope_lo"], curve.band["slope_hi"]
    assert lo < true_slope(curve.anchor_usg) < hi
    assert lo < curve.slope_at(curve.anchor_usg) < hi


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
