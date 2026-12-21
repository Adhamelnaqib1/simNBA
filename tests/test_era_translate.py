"""Tests for quantile-mapping era translation, interval model and back-test units."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.special import ndtr, ndtri

from simnba import era_translate as et


def _make_box(rows: list[tuple[str, int, float, float]]) -> pd.DataFrame:
    """Build a minimal box DataFrame for one stat ``pts`` from (season, player, pts, min)."""
    return pd.DataFrame(
        [{"season": s, "player_id": pid, "pts": pts, "min_pts": mins} for s, pid, pts, mins in rows]
    )


def _make_z(rows: dict[str, tuple[float, ...]], cols: list[str] | None = None) -> pd.DataFrame:
    seasons = list(rows.keys())
    data = np.array(list(rows.values()), dtype=np.float64)
    if cols is None:
        cols = [f"f{i}" for i in range(data.shape[1])]
    return pd.DataFrame(data, index=pd.Index(seasons, name="season"), columns=cols)


def test_constants() -> None:
    assert et.Z95 == pytest.approx(1.959963984540054, abs=1e-12)
    assert et.MINUTES_UNIT == 1000.0
    assert et.VAR_TERMS == ("const", "gap", "distance", "inv_minutes")


def test_rates_computes_per36_and_drops_nonpositive_minutes() -> None:
    box = _make_box(
        [
            ("2000-01", 1, 10.0, 18.0),
            ("2000-01", 2, 5.0, 0.0),
            ("2001-02", 1, 20.0, 36.0),
        ]
    )
    out = et.rates(box, "pts")
    assert list(out.columns) == ["season", "player_id", "rate", "weight"]
    assert len(out) == 2
    assert out["player_id"].tolist() == [1, 1]
    assert out["rate"].to_numpy() == pytest.approx([20.0, 20.0], abs=1e-12)
    assert out["weight"].to_numpy() == pytest.approx([18.0, 36.0], abs=1e-12)


def test_rates_empty_when_all_zero_minutes() -> None:
    box = _make_box([("2000-01", 1, 0.0, 0.0)])
    out = et.rates(box, "pts")
    assert list(out.columns) == ["season", "player_id", "rate", "weight"]
    assert len(out) == 0


def test_reference_hand_examples() -> None:
    values = np.array([1.0, 2.0, 2.0, 5.0])
    weights = np.array([1.0, 1.0, 2.0, 4.0])
    ref = et.build_reference(values, weights)

    # Member mid-ranks: [0.0625, 0.3125, 0.3125, 0.75]
    u_member = ref.member_midrank(values)
    assert u_member == pytest.approx([0.0625, 0.3125, 0.3125, 0.75], abs=1e-12)

    # Unsorted input produces the exact same sorted reference
    ref_unsorted = et.build_reference(
        np.array([5.0, 2.0, 1.0, 2.0]), np.array([4.0, 2.0, 1.0, 1.0])
    )
    assert ref_unsorted.unique_values == pytest.approx([1.0, 2.0, 5.0], abs=1e-12)
    assert ref_unsorted.unique_midranks == pytest.approx([0.0625, 0.3125, 0.75], abs=1e-12)
    assert ref_unsorted.total_weight == pytest.approx(8.0, abs=1e-12)

    # Member / outsider identity: (x=2, w=2) against [1, 2, 5], weights [1, 1, 4] -> 0.3125
    ref_without = et.build_reference(np.array([1.0, 2.0, 5.0]), np.array([1.0, 1.0, 4.0]))
    u_out_id = ref_without.outsider_midrank(np.array([2.0]), np.array([2.0]))
    assert u_out_id == pytest.approx([0.3125], abs=1e-12)

    # Outsider (x=3, w=2) against the full reference -> 0.5
    u_out = ref.outsider_midrank(np.array([3.0]), np.array([2.0]))
    assert u_out == pytest.approx([0.5], abs=1e-12)

    # Quantile: Q(0.5) = 2 + (0.1875/0.4375)*3, Q(0.01) = 1, Q(0.9) = 5
    q = ref.quantile(np.array([0.5, 0.01, 0.9]))
    assert q == pytest.approx([2.0 + (0.1875 / 0.4375) * 3.0, 1.0, 5.0], abs=1e-12)


def test_reference_validation_errors() -> None:
    with pytest.raises(ValueError, match="empty"):
        et.build_reference(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="positive"):
        et.build_reference(np.array([1.0, 2.0]), np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="positive"):
        et.build_reference(np.array([1.0, 2.0]), np.array([1.0, -1.0]))
    with pytest.raises(ValueError):
        et.build_reference(np.array([1.0, np.nan]), np.array([1.0, 1.0]))
    with pytest.raises(ValueError):
        et.build_reference(np.array([1.0, 2.0]), np.array([1.0, np.nan]))

    ref = et.build_reference(np.array([1.0, 2.0, 5.0]), np.array([1.0, 2.0, 4.0]))
    with pytest.raises(ValueError):
        ref.member_midrank(np.array([3.0]))
    with pytest.raises(ValueError):
        ref.member_midrank(np.array([np.nan]))


def test_era_distance_hand_example() -> None:
    z = _make_z({"1999-00": (0.0, 0.0), "2000-01": (3.0, 4.0)})
    assert et.era_distance(z, "1999-00", ["2000-01"]) == pytest.approx(np.sqrt(12.5), abs=1e-12)
    assert et.era_distance(z, "1999-00", ["1999-00", "2000-01"]) == pytest.approx(
        np.sqrt(3.125), abs=1e-12
    )
    assert et.era_distance(z, "1999-00", ["1999-00"]) == pytest.approx(0.0, abs=1e-12)

    with pytest.raises(ValueError):
        et.era_distance(z, "1999-00", [])
    with pytest.raises(ValueError):
        et.era_distance(z, "1980-81", ["1999-00"])


def test_weighted_comparison_hand_example() -> None:
    # Choose y=0, pred_model=0, pred_other=sqrt(d) so (po-y)^2 - (pm-y)^2 = d = [1, 3]
    y = np.array([0.0, 0.0])
    pm = np.array([0.0, 0.0])
    po = np.array([1.0, np.sqrt(3.0)])
    w = np.array([1.0, 3.0])
    players = np.array([10, 20])
    mse_m, mse_o, gain, se, z_stat = et.weighted_comparison(y, w, pm, po, players)
    assert mse_m == pytest.approx(0.0, abs=1e-12)
    assert mse_o == pytest.approx(2.5, abs=1e-12)
    assert gain == pytest.approx(2.5, abs=1e-12)
    assert se == pytest.approx(2.0, abs=1e-12)
    assert z_stat == pytest.approx(1.25, abs=1e-12)


def test_weighted_comparison_clustered_single_player_is_nan() -> None:
    y = np.array([0.0, 0.0])
    pm = np.array([0.0, 0.0])
    po = np.array([1.0, 2.0])
    w = np.array([1.0, 1.0])
    players = np.array([10, 10])
    _, _, gain, se, z_stat = et.weighted_comparison(y, w, pm, po, players)
    assert gain == pytest.approx(2.5, abs=1e-12)
    assert np.isnan(se)
    assert np.isnan(z_stat)


def test_planted_translation_and_identity() -> None:
    # 2 seasons, same 50 training players, equal weights, distinct rates; season t = 2 * season s
    n = 50
    base = np.linspace(5.0, 30.0, n)
    rows = []
    for i in range(n):
        rows.append(("2000-01", i + 1, base[i], 36.0))
        rows.append(("2001-02", i + 1, 2.0 * base[i], 36.0))
    r = et.rates(_make_box(rows), "pts")
    train = list(range(1, n + 1))
    refs = et.build_refs(r, train)

    r_s = r.loc[r["season"] == "2000-01", "rate"].to_numpy()
    u_s = refs["2000-01"].member_midrank(r_s)
    translated = refs["2001-02"].quantile(u_s)
    assert translated == pytest.approx(2.0 * r_s, abs=1e-12)

    # Identity: s -> s returns r for a member
    identity = refs["2000-01"].quantile(u_s)
    assert identity == pytest.approx(r_s, abs=1e-12)


def test_build_refs_and_pooled_ref_exclude_heldout() -> None:
    rows = [
        ("2000-01", 1, 10.0, 36.0),
        ("2000-01", 2, 20.0, 36.0),
        ("2000-01", 99, 1000.0, 3600.0),  # held-out extreme outlier
        ("2001-02", 1, 15.0, 36.0),
        ("2001-02", 99, 2000.0, 3600.0),
    ]
    r = et.rates(_make_box(rows), "pts")
    train = [1, 2]
    refs = et.build_refs(r, train)
    assert sorted(refs.keys()) == ["2000-01", "2001-02"]
    assert refs["2000-01"].total_weight == pytest.approx(72.0, abs=1e-12)
    assert refs["2000-01"].sorted_values.max() == pytest.approx(20.0, abs=1e-12)

    pooled = et.pooled_ref(r, train, ["2000-01", "2001-02"])
    assert pooled.total_weight == pytest.approx(108.0, abs=1e-12)
    assert pooled.sorted_values.max() == pytest.approx(20.0, abs=1e-12)


def test_nnls_recovery() -> None:
    rng = np.random.default_rng(3)
    n = 200_000
    g = rng.integers(0, 11, size=n).astype(np.float64)
    d = rng.uniform(0.0, 2.0, size=n)
    # fit_interval_model sets omega = min_s * min_t / (min_s + min_t) = 1000 / h, so weights
    # cannot be constant while h varies; bound h away from 0 so minutes and omega stay finite.
    h = rng.uniform(0.05, 1.0, size=n)
    true_var = 0.10 + 0.02 * g + 0.30 * d + 0.50 * h
    e = rng.normal(0.0, np.sqrt(true_var))
    min_s = 2000.0 / h
    min_t = min_s.copy()
    errors = pd.DataFrame(
        {
            "player_id": np.arange(n),
            "season_s": "2000-01",
            "season_t": "2001-02",
            "gap": g,
            "distance": d,
            "min_s": min_s,
            "min_t": min_t,
            "z_s": np.zeros(n),
            "z_t": e,
            "e": e,
        }
    )
    model = et.fit_interval_model(errors, "pts")
    assert model.stat == "pts"
    assert model.n_pairs == n
    assert model.coef["const"] == pytest.approx(0.10, abs=0.02)
    assert model.coef["gap"] == pytest.approx(0.02, abs=0.02)
    assert model.coef["distance"] == pytest.approx(0.30, abs=0.02)
    assert model.coef["inv_minutes"] == pytest.approx(0.50, abs=0.02)


def test_nnls_true_zero_term_is_nonnegative_and_small() -> None:
    rng = np.random.default_rng(3)
    n = 200_000
    g = rng.integers(0, 11, size=n).astype(np.float64)
    d = rng.uniform(0.0, 2.0, size=n)
    h = rng.uniform(0.05, 1.0, size=n)
    true_var = 0.10 + 0.0 * g + 0.30 * d + 0.50 * h
    e = rng.normal(0.0, np.sqrt(true_var))
    min_s = 2000.0 / h
    errors = pd.DataFrame(
        {
            "player_id": np.arange(n),
            "season_s": "2000-01",
            "season_t": "2001-02",
            "gap": g,
            "distance": d,
            "min_s": min_s,
            "min_t": min_s,
            "z_s": np.zeros(n),
            "z_t": e,
            "e": e,
        }
    )
    model = et.fit_interval_model(errors, "ast")
    assert 0.0 <= model.coef["gap"] <= 0.02


def test_fit_interval_model_diagnostics_and_sigma() -> None:
    # Simple weighted diagnostics check
    errors = pd.DataFrame(
        {
            "player_id": [1, 2, 3],
            "season_s": ["2000-01"] * 3,
            "season_t": ["2001-02"] * 3,
            "gap": [0.0, 0.0, 0.0],
            "distance": [0.0, 0.0, 0.0],
            "min_s": [1000.0, 1000.0, 1000.0],
            "min_t": [1000.0, 1000.0, 1000.0],
            "z_s": [-1.0, 0.0, 1.0],
            "z_t": [-0.5, 0.2, 1.5],
            "e": [0.5, 0.2, 0.5],
        }
    )
    model = et.fit_interval_model(errors, "pts")
    assert model.mean_e == pytest.approx(0.4, abs=1e-12)
    # cov([-1, 0, 1], [-0.5, 0.2, 1.5]) = ((-1)*(-0.9) + 0 + 1*(1.1)) / 3 = 2.0/3
    # var([-1, 0, 1]) = 2.0/3 -> rho = 1.0
    assert model.rho == pytest.approx(1.0, abs=1e-12)

    with pytest.raises(ValueError, match="empty"):
        et.fit_interval_model(errors.iloc[:0], "pts")


def test_sigma_zero_gives_degenerate_interval() -> None:
    rows = [
        ("2000-01", 1, 10.0, 1000.0),
        ("2000-01", 2, 20.0, 1000.0),
        ("2001-02", 1, 12.0, 1000.0),
        ("2001-02", 2, 24.0, 1000.0),
    ]
    r = et.rates(_make_box(rows), "pts")
    refs = et.build_refs(r, [1, 2])
    zero_model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.0, "gap": 0.0, "distance": 0.0, "inv_minutes": 0.0},
        n_pairs=1,
        mean_e=0.0,
        rho=1.0,
    )
    z = _make_z({"2000-01": (0.0,), "2001-02": (1.0,)})
    rate_p1_s = float(r.loc[(r["season"] == "2000-01") & (r["player_id"] == 1), "rate"].iloc[0])
    rate_p1_t = float(r.loc[(r["season"] == "2001-02") & (r["player_id"] == 1), "rate"].iloc[0])
    point, lo, hi = et.translate_hypothetical(
        rate_p1_s,
        1000.0,
        "2000-01",
        ["2001-02"],
        refs,
        refs["2001-02"],
        zero_model,
        z,
        member=True,
    )
    assert lo == pytest.approx(point, abs=1e-12)
    assert hi == pytest.approx(point, abs=1e-12)
    assert point == pytest.approx(rate_p1_t, abs=1e-12)

    # Also test backtest_units with sigma = 0
    held_rows = rows + [("2000-01", 9, 15.0, 1000.0), ("2001-02", 9, 18.0, 1000.0)]
    r_all = et.rates(_make_box(held_rows), "pts")
    eras = {"2000-01": 1, "2001-02": 2}
    pace = pd.Series({"2000-01": 90.0, "2001-02": 99.0})
    units = et.backtest_units(r_all, refs, {9}, eras, z, pace, zero_model, "pts")
    assert len(units) == 1
    assert units.loc[0, "sigma"] == pytest.approx(0.0, abs=1e-12)
    assert units.loc[0, "lo"] == pytest.approx(units.loc[0, "pred_model"], abs=1e-12)
    assert units.loc[0, "hi"] == pytest.approx(units.loc[0, "pred_model"], abs=1e-12)
    rate_p9_s = 36.0 * 15.0 / 1000.0
    assert units.loc[0, "pred_b1"] == pytest.approx(rate_p9_s, abs=1e-12)
    assert units.loc[0, "pred_b2"] == pytest.approx(rate_p9_s * 99.0 / 90.0, abs=1e-12)


def test_backtest_units_b2_nan_when_pace_nan_and_exact_columns() -> None:
    rows = [
        ("1979-80", 1, 10.0, 1000.0),
        ("1979-80", 2, 20.0, 1000.0),
        ("1985-86", 1, 12.0, 1000.0),
        ("1985-86", 2, 24.0, 1000.0),
        ("1979-80", 9, 15.0, 500.0),
        ("1985-86", 9, 18.0, 1000.0),
    ]
    r = et.rates(_make_box(rows), "pts")
    refs = et.build_refs(r, [1, 2])
    eras = {"1979-80": 1, "1985-86": 2}
    z = _make_z({"1979-80": (0.0,), "1985-86": (1.0,)})
    pace = pd.Series({"1979-80": np.nan, "1985-86": 102.0})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.04, "gap": 0.0, "distance": 0.0, "inv_minutes": 0.0},
        n_pairs=2,
        mean_e=0.0,
        rho=1.0,
    )
    units = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts")
    expected_cols = [
        "stat",
        "player_id",
        "season_s",
        "season_t",
        "era_s",
        "era_t",
        "gap",
        "distance",
        "min_s",
        "min_t",
        "weight",
        "y",
        "pred_model",
        "lo",
        "hi",
        "sigma",
        "pred_b1",
        "pred_b2",
    ]
    assert list(units.columns) == expected_cols
    assert len(units) == 1
    assert np.isnan(units.loc[0, "pred_b2"])
    # Check interval endpoints map through Phi then Q_T
    rate_p9_s = 36.0 * 15.0 / 500.0
    u_s = refs["1979-80"].outsider_midrank(np.array([rate_p9_s]), np.array([500.0]))[0]
    z_s = float(ndtri(u_s))
    sigma = 0.2
    expected_lo = float(refs["1985-86"].quantile(np.array([ndtr(z_s - et.Z95 * sigma)]))[0])
    expected_hi = float(refs["1985-86"].quantile(np.array([ndtr(z_s + et.Z95 * sigma)]))[0])
    assert units.loc[0, "lo"] == pytest.approx(expected_lo, abs=1e-12)
    assert units.loc[0, "hi"] == pytest.approx(expected_hi, abs=1e-12)
    assert units.loc[0, "weight"] == pytest.approx(500.0 * 1000.0 / 1500.0, abs=1e-12)
    assert units.loc[0, "gap"] == 5


def test_player_pairs_eras_and_gap() -> None:
    rows = [
        ("1999-00", 1, 10.0, 100.0),
        ("2000-01", 1, 12.0, 100.0),
        ("2003-04", 1, 14.0, 100.0),
    ]
    r = et.rates(_make_box(rows), "pts")
    all_pairs = et.player_pairs(r, [1], eras=None)
    assert len(all_pairs) == 3
    gaps = dict(
        zip(
            zip(all_pairs["season_s"], all_pairs["season_t"], strict=True),
            all_pairs["gap"],
            strict=True,
        )
    )
    assert gaps[("1999-00", "2000-01")] == 0
    assert gaps[("2000-01", "2003-04")] == 2
    assert gaps[("1999-00", "2003-04")] == 3

    eras = {"1999-00": 1, "2000-01": 1, "2003-04": 2}
    cross_pairs = et.player_pairs(r, [1], eras=eras)
    assert len(cross_pairs) == 2
    assert list(zip(cross_pairs["season_s"], cross_pairs["season_t"], strict=True)) == [
        ("1999-00", "2003-04"),
        ("2000-01", "2003-04"),
    ]


def test_training_errors_uses_member_midranks() -> None:
    rows = [
        ("2000-01", 1, 10.0, 100.0),
        ("2000-01", 2, 20.0, 100.0),
        ("2001-02", 1, 20.0, 100.0),
        ("2001-02", 2, 10.0, 100.0),
    ]
    r = et.rates(_make_box(rows), "pts")
    refs = et.build_refs(r, [1, 2])
    z = _make_z({"2000-01": (0.0,), "2001-02": (2.0,)})
    errs = et.training_errors(r, refs, [1, 2], z)
    assert len(errs) == 2
    # Equal weights, distinct values -> member midranks are 0.25 and 0.75
    z_lo = float(ndtri(0.25))
    z_hi = float(ndtri(0.75))
    p1 = errs[errs["player_id"] == 1].iloc[0]
    p2 = errs[errs["player_id"] == 2].iloc[0]
    assert p1["z_s"] == pytest.approx(z_lo, abs=1e-12)
    assert p1["z_t"] == pytest.approx(z_hi, abs=1e-12)
    assert p1["e"] == pytest.approx(z_hi - z_lo, abs=1e-12)
    assert p2["e"] == pytest.approx(z_lo - z_hi, abs=1e-12)
    assert p1["distance"] == pytest.approx(2.0, abs=1e-12)
    assert p1["gap"] == 0
    # Wait: member midranks of held-out player shouldn't contaminate training_errors
    rows_plus = rows + [("2000-01", 99, 100.0, 1000.0), ("2001-02", 99, 100.0, 1000.0)]
    r_plus = et.rates(_make_box(rows_plus), "pts")
    errs_plus = et.training_errors(r_plus, refs, [1, 2], z)
    pd.testing.assert_frame_equal(errs, errs_plus)


def test_translate_hypothetical_outsider_vs_member() -> None:
    rows = [
        ("2000-01", 1, 10.0, 500.0),
        ("2000-01", 2, 20.0, 500.0),
        ("2001-02", 1, 15.0, 500.0),
        ("2001-02", 2, 30.0, 500.0),
    ]
    r = et.rates(_make_box(rows), "pts")
    refs = et.build_refs(r, [1, 2])
    z = _make_z({"2000-01": (0.0, 0.0), "2001-02": (3.0, 4.0)})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.01, "gap": 0.5, "distance": 0.0, "inv_minutes": 0.0},
        n_pairs=2,
        mean_e=0.0,
        rho=1.0,
    )
    # gap = 0 so gap coef 0.5 must NOT contribute!
    rate_p1_s = float(r.loc[(r["season"] == "2000-01") & (r["player_id"] == 1), "rate"].iloc[0])
    rate_p1_t = float(r.loc[(r["season"] == "2001-02") & (r["player_id"] == 1), "rate"].iloc[0])
    point_m, lo_m, hi_m = et.translate_hypothetical(
        rate_p1_s, 500.0, "2000-01", ["2001-02"], refs, refs["2001-02"], model, z, member=True
    )
    u_m = 0.25
    sigma = 0.1
    assert point_m == pytest.approx(rate_p1_t, abs=1e-12)
    assert lo_m == pytest.approx(
        float(refs["2001-02"].quantile(np.array([ndtr(ndtri(u_m) - et.Z95 * sigma)]))[0]),
        abs=1e-12,
    )
    assert hi_m == pytest.approx(
        float(refs["2001-02"].quantile(np.array([ndtr(ndtri(u_m) + et.Z95 * sigma)]))[0]),
        abs=1e-12,
    )

    # Outsider midway between player 1 (rate 0.72) and player 2 (rate 1.44): u = 0.5
    mid_rate = 36.0 * 15.0 / 500.0
    point_o, _, _ = et.translate_hypothetical(
        mid_rate, 500.0, "2000-01", ["2001-02"], refs, refs["2001-02"], model, z, member=False
    )
    assert point_o == pytest.approx(36.0 * 22.5 / 500.0, abs=1e-12)


def test_backtest_interval_is_ordered_and_maps_through_phi_then_q() -> None:
    # Rich references so neither endpoint is clamped by the quantile function's end values.
    train = list(range(100, 150))
    rows = [("1979-80", pid, 10.0 + i, 1000.0) for i, pid in enumerate(train)]
    rows += [("1985-86", pid, 20.0 + 2.0 * i, 1000.0) for i, pid in enumerate(train)]
    rows += [("1979-80", 9, 34.5, 1000.0), ("1985-86", 9, 70.0, 1000.0)]
    r = et.rates(_make_box(rows), "pts")
    refs = et.build_refs(r, train)
    eras = {"1979-80": 1, "1985-86": 2}
    z = _make_z({"1979-80": (0.0,), "1985-86": (1.0,)})
    pace = pd.Series({"1979-80": 100.0, "1985-86": 100.0})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.09, "gap": 0.0, "distance": 0.0, "inv_minutes": 0.0},
        n_pairs=2,
        mean_e=0.0,
        rho=1.0,
    )
    units = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts")
    row = units.iloc[0]
    u_s = refs["1979-80"].outsider_midrank(np.array([36.0 * 34.5 / 1000.0]), np.array([1000.0]))
    z_s = float(ndtri(u_s[0]))
    sigma = 0.3
    q = refs["1985-86"].quantile
    assert row["sigma"] == pytest.approx(sigma, abs=1e-12)
    assert row["lo"] == pytest.approx(
        float(q(np.array([ndtr(z_s - et.Z95 * sigma)]))[0]), abs=1e-12
    )
    assert row["hi"] == pytest.approx(
        float(q(np.array([ndtr(z_s + et.Z95 * sigma)]))[0]), abs=1e-12
    )
    assert row["lo"] < row["pred_model"] < row["hi"]
