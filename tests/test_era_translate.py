"""Tests for quantile-mapping era translation, interval model and back-test units."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
from scipy import optimize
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
    assert et.MINUTES_UNIT == 1000.0
    assert et.VAR_TERMS == ("const", "distance", "inv_minutes", "rank_sq")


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


CROSS_ERAS = {"2000-01": 1, "2001-02": 2}
SAME_ERAS = {"2000-01": 1, "2001-02": 2, "1990-91": 1, "1991-92": 1}
# Planted M3d truth for a symmetric bivariate normal: b is the correlation, a = 0, and the
# conditional variance has the const, distance and minutes terms only (rank_sq = 0).
PLANTED = {
    "intercept": 0.0,
    "slope": 0.7,
    "const": 0.1,
    "distance": 0.3,
    "inv_minutes": 0.5,
    "rank_sq": 0.0,
}


def _m3d_errors(
    n: int,
    rng: np.random.Generator,
    *,
    skew: bool = False,
    delta: float = 0.0,
    same_era: int = 0,
    same_era_scale: float = 1.0,
    noise_scale: npt.NDArray[np.float64] | None = None,
) -> pd.DataFrame:
    """Forward training pairs drawn so that the both-direction fit is the right model.

    Each row draws (z_s, z_t) from a bivariate normal with equal variance and correlation
    ``PLANTED["slope"]``, so the swapped pair has the same law. The conditional variance of z_t
    given z_s is ``const + distance*D + inv_minutes*h`` times the row's noise factor. ``delta``
    is ageing: the earlier season sits ``delta/2`` higher and the later one ``delta/2`` lower.
    ``skew`` draws the two underlying shocks from a centred chi-square(2) (mean 0, variance 1), so
    the forward residual is skewed. The first ``n - same_era`` rows cross eras (2000-01 to
    2001-02); the rest stay in one era (1990-91 to 1991-92) with noise times ``same_era_scale``.
    """
    rho = PLANTED["slope"]
    d = rng.uniform(0.0, 2.0, size=n)
    h = rng.uniform(0.05, 1.0, size=n)
    cross = np.arange(n) < n - same_era
    factor = np.where(cross, 1.0, same_era_scale)
    if noise_scale is not None:
        factor = factor * noise_scale
    cond_var = (PLANTED["const"] + PLANTED["distance"] * d + PLANTED["inv_minutes"] * h) * factor**2
    v = cond_var / (1.0 - rho**2)
    if skew:
        u = (rng.chisquare(2, size=n) - 2.0) / 2.0
        w = (rng.chisquare(2, size=n) - 2.0) / 2.0
    else:
        u = rng.standard_normal(n)
        w = rng.standard_normal(n)
    z_s = np.sqrt(v) * u + delta / 2.0
    z_t = np.sqrt(v) * (rho * u + np.sqrt(1.0 - rho**2) * w) - delta / 2.0
    min_s = 2000.0 / h
    return pd.DataFrame(
        {
            "player_id": np.arange(n),
            "season_s": np.where(cross, "2000-01", "1990-91"),
            "season_t": np.where(cross, "2001-02", "1991-92"),
            "gap": np.zeros(n),
            "distance": d,
            "min_s": min_s,
            "min_t": min_s.copy(),
            "z_s": z_s,
            "z_t": z_t,
            "e": z_t - z_s,
        }
    )


def _swap(errors: pd.DataFrame) -> pd.DataFrame:
    """The same pairs read backwards: the later season is the source, the earlier the target."""
    return errors.assign(
        season_s=errors["season_t"],
        season_t=errors["season_s"],
        z_s=errors["z_t"],
        z_t=errors["z_s"],
        min_s=errors["min_t"],
        min_t=errors["min_s"],
        e=-errors["e"],
    )


def _both(errors: pd.DataFrame) -> pd.DataFrame:
    """Every pair once forward and once backward, as the fit sees them."""
    return pd.concat([errors, _swap(errors)], ignore_index=True)


def _cross_mask(frame: pd.DataFrame, eras: Mapping[str, int]) -> np.ndarray:
    return np.array(
        [
            eras[str(s)] != eras[str(t)]
            for s, t in zip(frame["season_s"], frame["season_t"], strict=True)
        ],
        dtype=bool,
    )


def _coverage(model: et.IntervalModel, frame: pd.DataFrame) -> float:
    """Share of pairs whose z_t lies inside the model's normal-score interval."""
    z_s = frame["z_s"].to_numpy()
    z_t = frame["z_t"].to_numpy()
    sigma = model.sigma(
        frame["distance"].to_numpy(), frame["min_s"].to_numpy(), frame["min_t"].to_numpy(), z_s
    )
    centre = model.centre(z_s)
    inside = (z_t >= centre + model.q_lo * sigma) & (z_t <= centre + model.q_hi * sigma)
    return float(inside.mean())


def test_planted_recovery_of_the_centre_and_variance_terms() -> None:
    # Symmetric planted pairs (slope = correlation 0.7, no rank term): recovered within 0.02.
    rng = np.random.default_rng(3)
    errors = _m3d_errors(200_000, rng)
    model = et.fit_interval_model(errors, "pts", CROSS_ERAS)
    assert model.stat == "pts"
    assert model.n_pairs == 200_000
    assert model.n_cross == 200_000
    assert model.intercept == pytest.approx(PLANTED["intercept"], abs=0.02)
    assert model.slope == pytest.approx(PLANTED["slope"], abs=0.02)
    assert set(model.coef) == set(et.VAR_TERMS)
    for term in ("const", "distance", "inv_minutes", "rank_sq"):
        assert model.coef[term] == pytest.approx(PLANTED[term], abs=0.02)


def test_the_fit_does_not_depend_on_which_season_is_called_the_source() -> None:
    rng = np.random.default_rng(21)
    errors = _m3d_errors(5000, rng, delta=0.3)
    model = et.fit_interval_model(errors, "pts", CROSS_ERAS)
    flipped = et.fit_interval_model(_swap(errors), "pts", CROSS_ERAS)
    assert flipped.intercept == pytest.approx(model.intercept, abs=1e-9)
    assert flipped.slope == pytest.approx(model.slope, abs=1e-9)
    assert flipped.q_lo == pytest.approx(model.q_lo, abs=1e-9)
    assert flipped.q_hi == pytest.approx(model.q_hi, abs=1e-9)
    assert flipped.coef == pytest.approx(model.coef, abs=1e-9)
    assert (flipped.n_pairs, flipped.n_cross) == (model.n_pairs, model.n_cross)


def test_ageing_drift_stays_out_of_the_intercept_and_coverage_is_nominal_both_ways() -> None:
    # Earlier seasons sit delta/2 higher. Forward-only, the intercept would absorb about
    # -delta(1 + rho)/2 = -0.255; the both-direction fit leaves it near 0, and the interval covers
    # about 0.95 on average over the two directions.
    rng = np.random.default_rng(22)
    errors = _m3d_errors(200_000, rng, delta=0.3)
    model = et.fit_interval_model(errors, "pts", CROSS_ERAS)
    h = 1000.0 / errors["min_s"].to_numpy() + 1000.0 / errors["min_t"].to_numpy()
    forward_only, *_ = et._fit_centre_and_variance(
        errors["z_s"].to_numpy(), errors["z_t"].to_numpy(), errors["distance"].to_numpy(), h
    )
    assert forward_only == pytest.approx(-0.3 * (1.0 + PLANTED["slope"]) / 2.0, abs=0.02)
    assert abs(model.intercept) < 0.02
    both_ways = (_coverage(model, errors) + _coverage(model, _swap(errors))) / 2.0
    assert both_ways == pytest.approx(0.95, abs=0.02)


def test_planted_zero_distance_term_is_nonnegative_and_small(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(PLANTED, "distance", 0.0)
    rng = np.random.default_rng(3)
    model = et.fit_interval_model(_m3d_errors(200_000, rng), "ast", CROSS_ERAS)
    assert 0.0 <= model.coef["distance"] <= 0.02


def test_learned_quantiles_widen_for_a_variance_mixture() -> None:
    # Half the pairs have 0.2x and half 1.8x the planted variance; the covariates cannot see the
    # mix, so the standardised residuals have fatter tails than a normal (q near 2.2, not 1.96).
    rng = np.random.default_rng(5)
    scale = np.where(rng.random(200_000) < 0.5, np.sqrt(0.2), np.sqrt(1.8))
    model = et.fit_interval_model(_m3d_errors(200_000, rng, noise_scale=scale), "pts", CROSS_ERAS)
    assert model.q_hi > 2.1
    assert model.q_lo < -2.1


def test_normal_errors_give_learned_quantiles_near_plus_minus_1_96() -> None:
    rng = np.random.default_rng(4)
    model = et.fit_interval_model(_m3d_errors(200_000, rng), "pts", CROSS_ERAS)
    assert model.q_lo == pytest.approx(-1.96, abs=0.03)
    assert model.q_hi == pytest.approx(1.96, abs=0.03)


def test_skewed_errors_give_skewed_learned_quantiles() -> None:
    # Centred chi-square(2) shocks: the forward residual is skewed, and so is the stacked one.
    # The learned upper quantile sits further from zero than the lower one.
    rng = np.random.default_rng(5)
    model = et.fit_interval_model(_m3d_errors(200_000, rng, skew=True), "pts", CROSS_ERAS)
    assert model.q_hi > abs(model.q_lo) + 0.2


def test_regression_to_the_mean_top_rank_coverage_is_near_nominal_under_m3d() -> None:
    # Planted slope 0.7 pulls top-rank players toward the average. Centred on the source rank
    # the interval covers fewer top-rank pairs; centred on a + b z_s (M3d) it covers about 0.95.
    rng = np.random.default_rng(6)
    errors = _m3d_errors(200_000, rng)
    model = et.fit_interval_model(errors, "pts", CROSS_ERAS)
    z_s = errors["z_s"].to_numpy()
    z_t = errors["z_t"].to_numpy()
    top = z_s > ndtri(0.95)
    sigma = model.sigma(
        errors["distance"].to_numpy(),
        errors["min_s"].to_numpy(),
        errors["min_t"].to_numpy(),
        z_s,
    )
    centre = model.centre(z_s)
    covered = (z_t >= centre + model.q_lo * sigma) & (z_t <= centre + model.q_hi * sigma)
    assert float(covered[top].mean()) == pytest.approx(0.95, abs=0.02)
    centred_on_source = (z_t >= z_s + model.q_lo * sigma) & (z_t <= z_s + model.q_hi * sigma)
    assert float(centred_on_source[top].mean()) < float(covered[top].mean()) - 0.01


def test_learned_quantiles_are_the_cross_era_percentiles_of_both_directions() -> None:
    # Same-era pairs carry four times the noise and must not enter; the quantiles run over the
    # forward and the swapped copy of every cross-era pair.
    rng = np.random.default_rng(52)
    errors = _m3d_errors(6000, rng, same_era=3000, same_era_scale=4.0)
    model = et.fit_interval_model(errors, "pts", SAME_ERAS)
    both = _both(errors)
    cross = both.loc[_cross_mask(both, SAME_ERAS)]
    sigma = model.sigma(
        cross["distance"].to_numpy(),
        cross["min_s"].to_numpy(),
        cross["min_t"].to_numpy(),
        cross["z_s"].to_numpy(),
    )
    std = (
        cross["z_t"].to_numpy() - model.intercept - model.slope * cross["z_s"].to_numpy()
    ) / sigma
    assert model.n_cross == int((errors["season_s"] == "2000-01").sum())
    assert model.q_lo == pytest.approx(float(np.quantile(std, 0.025)), abs=1e-12)
    assert model.q_hi == pytest.approx(float(np.quantile(std, 0.975)), abs=1e-12)
    # Using every pair, same-era ones included, gives different quantiles.
    sigma_all = model.sigma(
        both["distance"].to_numpy(),
        both["min_s"].to_numpy(),
        both["min_t"].to_numpy(),
        both["z_s"].to_numpy(),
    )
    std_all = (
        both["z_t"].to_numpy() - model.intercept - model.slope * both["z_s"].to_numpy()
    ) / sigma_all
    assert abs(model.q_hi - float(np.quantile(std_all, 0.975))) > 0.05


def test_fit_interval_model_needs_cross_era_pairs() -> None:
    rng = np.random.default_rng(9)
    errors = _m3d_errors(100, rng)
    with pytest.raises(ValueError, match="cross-era"):
        et.fit_interval_model(errors, "pts", {"2000-01": 1, "2001-02": 1})


@pytest.mark.parametrize(
    ("q_lo", "q_hi"),
    [(0.5, 1.0), (-1.0, -0.5), (0.5, -0.5), (0.0, 1.0), (-1.0, 0.0)],
)
def test_learned_quantiles_must_bracket_zero_strictly(q_lo: float, q_hi: float) -> None:
    with pytest.raises(ValueError, match="bracket"):
        et._require_bracket("pts", q_lo, q_hi)


def test_bracketing_quantiles_pass_the_check() -> None:
    et._require_bracket("pts", -1.9, 2.1)


def test_learned_quantiles_must_bracket_zero() -> None:
    # 99% of residuals at +1 and 1% at -99 (mean 0): the 2.5% quantile is positive, so q_lo >= 0.
    n = 2000
    e = np.where(np.arange(n) < 1980, 1.0, -99.0)
    errors = pd.DataFrame(
        {
            "player_id": np.arange(n),
            "season_s": "2000-01",
            "season_t": "2001-02",
            "gap": 0,
            "distance": 0.0,
            "min_s": 1000.0,
            "min_t": 1000.0,
            "z_s": 0.0,
            "z_t": e,
            "e": e,
        }
    )
    with pytest.raises(ValueError, match="bracket"):
        et.fit_interval_model(errors, "pts", CROSS_ERAS)


def test_fit_interval_model_raises_if_irls_does_not_converge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(et, "_MAX_IRLS_ITER", 0)
    rng = np.random.default_rng(11)
    with pytest.raises(RuntimeError, match="converge"):
        et.fit_interval_model(_m3d_errors(500, rng), "pts", CROSS_ERAS)


def _cycling_system() -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Design and squared residuals of seed 121 (n = 600), on which the undamped iteration cycles."""
    rng = np.random.default_rng(121)
    n = 600
    d = rng.uniform(0.0, 2.0, n)
    h = rng.uniform(0.05, 1.0, n)
    z_s = rng.standard_normal(n)
    z_t = 0.7 * z_s + np.sqrt(0.1 + 0.3 * d + 0.5 * h) * rng.standard_normal(n)
    design = np.column_stack([np.ones(n), d, h, z_s**2])
    x = np.column_stack([np.ones(n), z_s])
    line = np.linalg.lstsq(x, z_t, rcond=None)[0]
    return design, (z_t - x @ line) ** 2


def _undamped_iteration(
    design: npt.NDArray[np.float64], y: npt.NDArray[np.float64], cap: int
) -> bool:
    """The M3b loop without a step length: True if it settles within ``cap`` rounds."""
    coef, _ = optimize.nnls(design, y)
    for _ in range(cap):
        var = np.maximum(design @ coef, 1e-6)
        new, _ = optimize.nnls(design / var[:, None], y / var)
        if float(np.max(np.abs(new - coef))) < 1e-8:
            return True
        coef = new
    return False


def _gaussian_nll(
    design: npt.NDArray[np.float64], y: npt.NDArray[np.float64], c: npt.NDArray[np.float64]
) -> float:
    var = np.maximum(design @ c, 1e-6)
    return float(0.5 * np.mean(np.log(var) + y / var))


def _gaussian_gradient(
    design: npt.NDArray[np.float64], y: npt.NDArray[np.float64], c: npt.NDArray[np.float64]
) -> npt.NDArray[np.float64]:
    """Gradient of the mean Gaussian NLL, with floored rows contributing nothing."""
    raw = design @ c
    var = np.maximum(raw, 1e-6)
    free = raw >= 1e-6
    return np.asarray(
        0.5 * design.T @ ((1.0 / var - y / var**2) * free) / len(y), dtype=np.float64
    )


def test_undamped_iteration_cycles_on_the_seeded_system() -> None:
    # Precondition for the damping tests: the M3b loop alone does not settle on this system.
    design, y = _cycling_system()
    assert not _undamped_iteration(design, y, cap=200)


def test_damped_fit_reaches_the_direct_likelihood_optimum_on_the_cycling_system() -> None:
    design, y = _cycling_system()
    coef = et._fit_gaussian_variance(design, y)
    best = optimize.minimize(
        lambda c: _gaussian_nll(design, y, c),
        coef,
        jac=lambda c: _gaussian_gradient(design, y, c),
        method="L-BFGS-B",
        bounds=[(0.0, None)] * design.shape[1],
        options=dict(maxiter=5000, ftol=1e-16, gtol=1e-11),
    )
    assert _gaussian_nll(design, y, coef) <= best.fun + 1e-10
    np.testing.assert_allclose(coef, best.x, atol=1e-5)


def test_damped_fit_satisfies_the_kkt_conditions() -> None:
    design, y = _cycling_system()
    coef = et._fit_gaussian_variance(design, y)
    grad = _gaussian_gradient(design, y, coef)
    interior = coef > 1e-8
    assert interior.any()
    np.testing.assert_allclose(grad[interior], 0.0, atol=1e-7)
    # A coefficient held at its bound 0 must not want to increase: its gradient is >= 0.
    assert np.all(grad[~interior] >= -1e-7)


def test_damped_fit_raises_when_its_rounds_run_out_on_the_cycling_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    design, y = _cycling_system()
    monkeypatch.setattr(et, "_MAX_IRLS_ITER", 1)
    with pytest.raises(RuntimeError, match="converge"):
        et._fit_gaussian_variance(design, y)


def test_block_fit_recovers_a_planted_rank_term_without_stacking() -> None:
    # Forward-only data with a nonzero z_s^2 term: all six parameters of M3d are recovered, so a
    # dropped or mis-scaled rank term would fail here.
    rng = np.random.default_rng(31)
    n = 200_000
    d = rng.uniform(0.0, 2.0, n)
    h = rng.uniform(0.05, 1.0, n)
    z_s = rng.standard_normal(n)
    var = 0.1 + 0.3 * d + 0.5 * h + 0.2 * z_s**2
    z_t = 0.1 + 0.7 * z_s + np.sqrt(var) * rng.standard_normal(n)
    intercept, slope, coef = et._fit_centre_and_variance(z_s, z_t, d, h)
    assert intercept == pytest.approx(0.1, abs=0.02)
    assert slope == pytest.approx(0.7, abs=0.02)
    np.testing.assert_allclose(coef, [0.1, 0.3, 0.5, 0.2], atol=0.02)


def test_block_fit_raises_when_its_rounds_run_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(et, "_MAX_BLOCK_ROUNDS", 0)
    rng = np.random.default_rng(12)
    with pytest.raises(RuntimeError, match="converge"):
        et.fit_interval_model(_m3d_errors(500, rng), "pts", CROSS_ERAS)


def test_sigma_rises_with_distance_and_with_squared_source_rank() -> None:
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.05, "distance": 0.2, "inv_minutes": 0.1, "rank_sq": 0.3},
        intercept=0.0,
        slope=1.0,
        q_lo=-2.0,
        q_hi=2.0,
        n_pairs=1,
        n_cross=1,
        mean_e=0.0,
        rho=1.0,
    )
    sig = model.sigma(np.array([0.0, 0.5, 1.0]), 1000.0, 1000.0, np.zeros(3))
    assert np.all(np.diff(sig) > 0.0)
    by_rank = model.sigma(np.zeros(3), 1000.0, 1000.0, np.array([-2.0, 0.0, 2.0]))
    assert by_rank[1] < by_rank[0] and by_rank[1] < by_rank[2]
    assert by_rank[0] == pytest.approx(by_rank[2], abs=1e-12)


def test_centre_is_the_fitted_line_not_the_source_rank() -> None:
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.0, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        intercept=0.2,
        slope=0.5,
        q_lo=-1.0,
        q_hi=1.0,
        n_pairs=1,
        n_cross=1,
        mean_e=0.0,
        rho=0.5,
    )
    assert model.centre(np.array([2.0, -2.0])) == pytest.approx([1.2, -0.8], abs=1e-12)


def test_fit_interval_model_diagnostics_are_the_weighted_mean_and_slope() -> None:
    # Diagnostics only (never in the fit): omega-weighted mean error and slope rho, by hand.
    rng = np.random.default_rng(13)
    errors = _m3d_errors(2000, rng)
    model = et.fit_interval_model(errors, "pts", CROSS_ERAS)
    omega = errors["min_s"] * errors["min_t"] / (errors["min_s"] + errors["min_t"])
    w = (omega / omega.sum()).to_numpy()
    e = errors["e"].to_numpy()
    z_s = errors["z_s"].to_numpy()
    z_t = errors["z_t"].to_numpy()
    assert model.mean_e == pytest.approx(float(np.sum(w * e)), abs=1e-12)
    dzs = z_s - np.sum(w * z_s)
    dzt = z_t - np.sum(w * z_t)
    assert model.rho == pytest.approx(
        float(np.sum(w * dzs * dzt) / np.sum(w * dzs * dzs)), abs=1e-12
    )
    with pytest.raises(ValueError, match="empty"):
        et.fit_interval_model(errors.iloc[:0], "pts", CROSS_ERAS)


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
        coef={"const": 0.0, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=1,
        n_cross=1,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-1.96,
        q_hi=1.96,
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
        coef={"const": 0.04, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-2.0,
        q_hi=2.0,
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
        "z_s",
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
    expected_lo = float(refs["1985-86"].quantile(np.array([ndtr(z_s - 2.0 * sigma)]))[0])
    expected_hi = float(refs["1985-86"].quantile(np.array([ndtr(z_s + 2.0 * sigma)]))[0])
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
        coef={"const": 0.01, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-2.0,
        q_hi=2.0,
    )
    rate_p1_s = float(r.loc[(r["season"] == "2000-01") & (r["player_id"] == 1), "rate"].iloc[0])
    rate_p1_t = float(r.loc[(r["season"] == "2001-02") & (r["player_id"] == 1), "rate"].iloc[0])
    point_m, lo_m, hi_m = et.translate_hypothetical(
        rate_p1_s, 500.0, "2000-01", ["2001-02"], refs, refs["2001-02"], model, z, member=True
    )
    u_m = 0.25
    sigma = 0.1
    assert point_m == pytest.approx(rate_p1_t, abs=1e-12)
    assert lo_m == pytest.approx(
        float(refs["2001-02"].quantile(np.array([ndtr(ndtri(u_m) - 2.0 * sigma)]))[0]),
        abs=1e-12,
    )
    assert hi_m == pytest.approx(
        float(refs["2001-02"].quantile(np.array([ndtr(ndtri(u_m) + 2.0 * sigma)]))[0]),
        abs=1e-12,
    )

    # Outsider midway between player 1 (rate 0.72) and player 2 (rate 1.44): u = 0.5
    mid_rate = 36.0 * 15.0 / 500.0
    point_o, _, _ = et.translate_hypothetical(
        mid_rate, 500.0, "2000-01", ["2001-02"], refs, refs["2001-02"], model, z, member=False
    )
    assert point_o == pytest.approx(36.0 * 22.5 / 500.0, abs=1e-12)


def test_hypothetical_and_backtest_share_the_interval_formula() -> None:
    # Same distance and equal minutes in both seasons: the hypothetical (D6) and the back-test
    # must return the same point and interval, because they use one formula (M3b).
    train = list(range(100, 150))
    rows = [("1979-80", pid, 10.0 + i, 1000.0) for i, pid in enumerate(train)]
    rows += [("1985-86", pid, 20.0 + 2.0 * i, 1000.0) for i, pid in enumerate(train)]
    rows += [("1979-80", 9, 34.5, 1000.0), ("1985-86", 9, 70.0, 1000.0)]
    r = et.rates(_make_box(rows), "pts")
    refs = et.build_refs(r, train)
    eras = {"1979-80": 1, "1985-86": 2}
    z = _make_z({"1979-80": (0.0, 0.0), "1985-86": (1.0, 2.0)})
    pace = pd.Series({"1979-80": 100.0, "1985-86": 100.0})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.02, "distance": 0.05, "inv_minutes": 0.1, "rank_sq": 0.0},
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-1.7,
        q_hi=1.7,
    )
    row = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts").iloc[0]
    point, lo, hi = et.translate_hypothetical(
        36.0 * 34.5 / 1000.0,
        1000.0,
        "1979-80",
        ["1985-86"],
        refs,
        refs["1985-86"],
        model,
        z,
        member=False,
    )
    assert row["sigma"] > 0.0
    assert (point, lo, hi) == pytest.approx((row["pred_model"], row["lo"], row["hi"]), abs=1e-12)


def test_reverse_units_translate_the_later_season_to_the_earlier_one() -> None:
    # Player 9: 1979-80 at 500 minutes, 1985-86 at 1000. Forward translates 1979-80 -> 1985-86;
    # reverse translates 1985-86 -> 1979-80 with its own minutes and the same gap.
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
    pace = pd.Series({"1979-80": 100.0, "1985-86": 110.0})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.04, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-1.9,
        q_hi=1.9,
    )
    fwd = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts").iloc[0]
    rev = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts", reverse=True).iloc[0]
    assert (rev["season_s"], rev["season_t"]) == ("1985-86", "1979-80")
    assert (rev["era_s"], rev["era_t"]) == (2, 1)
    assert (rev["min_s"], rev["min_t"]) == (1000.0, 500.0)
    assert rev["weight"] == pytest.approx(1000.0 * 500.0 / 1500.0, abs=1e-12)
    assert rev["gap"] == fwd["gap"] == 5
    # The target is now 1979-80 (rate 36 * 15 / 500); the source is 1985-86 (rate 36 * 18 / 1000).
    assert rev["y"] == pytest.approx(36.0 * 15.0 / 500.0, abs=1e-12)
    assert rev["pred_b1"] == pytest.approx(36.0 * 18.0 / 1000.0, abs=1e-12)
    assert rev["pred_b2"] == pytest.approx(36.0 * 18.0 / 1000.0 * 100.0 / 110.0, abs=1e-12)
    assert rev["sigma"] == pytest.approx(np.sqrt(0.04), abs=1e-12)
    assert rev["lo"] <= rev["pred_model"] <= rev["hi"]


def test_forward_units_are_the_default_and_unchanged_by_the_reverse_option() -> None:
    rows = [
        ("1979-80", 1, 10.0, 1000.0),
        ("1985-86", 1, 12.0, 1000.0),
        ("1979-80", 9, 15.0, 500.0),
        ("1985-86", 9, 18.0, 1000.0),
    ]
    r = et.rates(_make_box(rows), "pts")
    refs = et.build_refs(r, [1])
    eras = {"1979-80": 1, "1985-86": 2}
    z = _make_z({"1979-80": (0.0,), "1985-86": (1.0,)})
    pace = pd.Series({"1979-80": 100.0, "1985-86": 110.0})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.04, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=1,
        n_cross=1,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-1.9,
        q_hi=1.9,
    )
    default = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts")
    explicit = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts", reverse=False)
    pd.testing.assert_frame_equal(default, explicit)
    assert default.iloc[0]["season_s"] == "1979-80"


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
        coef={"const": 0.09, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-1.7,
        q_hi=1.7,
    )
    units = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts")
    row = units.iloc[0]
    u_s = refs["1979-80"].outsider_midrank(np.array([36.0 * 34.5 / 1000.0]), np.array([1000.0]))
    z_s = float(ndtri(u_s[0]))
    sigma = 0.3
    q = refs["1985-86"].quantile
    assert row["sigma"] == pytest.approx(sigma, abs=1e-12)
    assert row["lo"] == pytest.approx(float(q(np.array([ndtr(z_s - 1.7 * sigma)]))[0]), abs=1e-12)
    assert row["hi"] == pytest.approx(float(q(np.array([ndtr(z_s + 1.7 * sigma)]))[0]), abs=1e-12)
    assert row["lo"] < row["pred_model"] < row["hi"]


# ------------------------------------------------------------------ M3c: noise-matched ends


def _noise_reference(rng: np.random.Generator, n: int, tau2: float, s2: float) -> et.Reference:
    """Rows with Var(r | w) = tau2 + s2 * 1000 / w and minutes uniform on [100, 3000]."""
    w = rng.uniform(100.0, 3000.0, size=n)
    r = 20.0 + rng.standard_normal(n) * np.sqrt(tau2 + s2 * 1000.0 / w)
    return et.build_reference(r, w)


def test_noise_model_recovers_planted_tau2_and_s2() -> None:
    # Gaussian ML on 200,000 rows: planted tau2 = 0.04 and s2 = 0.5 recovered within 0.01 and 0.05.
    rng = np.random.default_rng(41)
    ref = _noise_reference(rng, 200_000, tau2=0.04, s2=0.5)
    noise = et.fit_noise_model(ref)
    assert noise.tau2 == pytest.approx(0.04, abs=0.01)
    assert noise.s2 == pytest.approx(0.5, abs=0.05)
    assert noise.mean == pytest.approx(20.0, abs=0.05)


def _noise_nll(
    tau2: float, s2: float, weights: npt.NDArray[np.float64], y: npt.NDArray[np.float64]
) -> float:
    """Gaussian negative log-likelihood of squared deviations y with Var = tau2 + s2 * 1000 / w."""
    var = tau2 + s2 * 1000.0 / weights
    return float(0.5 * np.sum(np.log(var) + y / var))


def test_noise_model_is_the_gaussian_ml_on_a_reference_where_irls_cycled() -> None:
    # Seed 5 (60 heavy-tailed rows) makes the old IRLS cycle between corner solutions. The profile
    # solver must reach the maximum: its NLL is no worse than the best of three direct starts.
    rng = np.random.default_rng(5)
    n = int(rng.integers(20, 80))
    w = np.exp(rng.uniform(0.0, np.log(3000.0), size=n))
    scale = np.sqrt(rng.uniform(0.0, 3.0) + rng.uniform(0.0, 3.0) * 1000.0 / w)
    ref = et.build_reference(15.0 + rng.standard_t(2.0, size=n) * scale, w)
    noise = et.fit_noise_model(ref)
    mean = float(np.sum(ref.sorted_values * ref.sorted_weights) / ref.sorted_weights.sum())
    y = (ref.sorted_values - mean) ** 2
    w_rows = ref.sorted_weights
    fitted = _noise_nll(noise.tau2, noise.s2, w_rows, y)
    assert noise.tau2 >= 0.0 and noise.s2 >= 0.0
    scale_start = float(y.mean())
    starts = [(scale_start, 0.0), (0.0, scale_start * w_rows.mean() / 1000.0), (1.0, 1.0)]
    best = min(
        optimize.minimize(
            lambda c: _noise_nll(c[0] ** 2, c[1] ** 2, w_rows, y),
            np.sqrt(np.array(st, dtype=np.float64)) + 1e-6,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 20000},
        ).fun
        for st in starts
    )
    assert fitted <= best + 1e-8


def test_noise_model_recovers_pure_within_season_noise() -> None:
    # s2 = 0 corner: only tau2 is planted (0.25). The ML fit leaves a sampling-noise s2 of order
    # 1e-4 at n = 100,000 (it equals the direct ML to 1e-11), so the tolerance is that noise.
    rng = np.random.default_rng(61)
    w = rng.uniform(100.0, 3000.0, size=100_000)
    ref = et.build_reference(20.0 + 0.5 * rng.standard_normal(100_000), w)
    noise = et.fit_noise_model(ref)
    assert noise.tau2 == pytest.approx(0.25, abs=0.01)
    assert noise.s2 < 0.001


def test_noise_model_recovers_pure_minutes_noise() -> None:
    # tau2 = 0 corner: only s2 is planted (0.5). The ML fit leaves a sampling-noise tau2 of about
    # 4e-3 at n = 100,000 (equal to the direct ML), so the tolerance is that noise.
    rng = np.random.default_rng(62)
    w = rng.uniform(100.0, 3000.0, size=100_000)
    ref = et.build_reference(20.0 + rng.standard_normal(100_000) * np.sqrt(0.5 * 1000.0 / w), w)
    noise = et.fit_noise_model(ref)
    assert noise.s2 == pytest.approx(0.5, abs=0.02)
    assert noise.tau2 < 0.01


def test_noise_model_is_zero_when_every_rate_is_equal() -> None:
    ref = et.build_reference([12.0, 12.0, 12.0], [250.0, 1000.0, 3000.0])
    noise = et.fit_noise_model(ref)
    assert (noise.mean, noise.tau2, noise.s2) == (12.0, 0.0, 0.0)


def test_matched_reference_hand_example_scales_deviations_by_the_noise_ratio() -> None:
    # Rows at 1000 minutes; target 250 minutes. Var(1000) = tau2 + s2, Var(250) = tau2 + 4 s2.
    ref = et.build_reference([16.0, 20.0, 24.0], [1000.0, 1000.0, 1000.0])
    s2_only = et.NoiseModel(mean=20.0, tau2=0.0, s2=1.0)
    matched = et.matched_reference(ref, s2_only, 250.0)
    # factor = sqrt(4 / 1) = 2: deviations -4, 0, +4 become -8, 0, +8
    np.testing.assert_allclose(matched.sorted_values, [12.0, 20.0, 28.0], atol=1e-12)
    np.testing.assert_allclose(matched.sorted_weights, [1000.0, 1000.0, 1000.0], atol=1e-12)

    with_tau2 = et.NoiseModel(mean=20.0, tau2=1.0, s2=1.0)
    matched = et.matched_reference(ref, with_tau2, 250.0)
    # factor = sqrt((1 + 4) / (1 + 1)) = sqrt(2.5), so the top row moves to 20 + 4 sqrt(2.5)
    assert matched.sorted_values[2] == pytest.approx(20.0 + 4.0 * np.sqrt(2.5), abs=1e-12)


def test_matched_reference_floors_rates_at_zero_when_the_deviation_overshoots() -> None:
    # Only the s^2 term, target 250 minutes against 1000: factor 2. The row at 5 sits 15 below the
    # mean 20, so it would move to -10 without the floor; the row at 35 moves to 50.
    ref = et.build_reference([5.0, 20.0, 35.0], [1000.0, 1000.0, 1000.0])
    matched = et.matched_reference(ref, et.NoiseModel(mean=20.0, tau2=0.0, s2=1.0), 250.0)
    np.testing.assert_allclose(matched.sorted_values, [0.0, 20.0, 50.0], atol=1e-12)


def test_matched_reference_leaves_rows_at_the_target_minutes_unchanged() -> None:
    ref = et.build_reference([10.0, 20.0, 30.0, 40.0], [250.0, 1000.0, 3000.0, 1000.0])
    noise = et.NoiseModel(mean=22.0, tau2=0.5, s2=2.0)
    matched = et.matched_reference(ref, noise, 1000.0)
    at_target = ref.sorted_weights == 1000.0
    np.testing.assert_allclose(
        matched.sorted_values[at_target], ref.sorted_values[at_target], atol=1e-12
    )
    assert not np.allclose(matched.sorted_values, ref.sorted_values)


def test_one_minute_outlier_does_not_set_the_upper_end_of_a_long_season() -> None:
    # 200 players with 3,000 minutes near 20 per 36, and one 1-minute player at 108 per 36.
    rng = np.random.default_rng(43)
    rates = np.concatenate([20.0 + 0.5 * rng.standard_normal(200), [108.0]])
    weights = np.concatenate([np.full(200, 3000.0), [1.0]])
    refs = {"A": et.build_reference(rates, weights), "B": et.build_reference(rates, weights)}
    z = _make_z({"A": (0.0,), "B": (1.0,)})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 3.0, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=1,
        n_cross=1,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-1.96,
        q_hi=1.96,
    )
    _, _, hi = et.translate_hypothetical(
        20.0, 3000.0, "A", ["B"], refs, refs["B"], model, z, member=False
    )
    # The 1-minute row's deviation scales by sqrt(Var(3000) / Var(1)) = sqrt(1/3000), so it
    # lands just above the body (about 21.6), not at 108.
    assert hi < 25.0


def _mixed_minutes_league(
    held_out: list[tuple[str, int, float, float]] | None = None,
) -> tuple[pd.DataFrame, dict[str, et.Reference], dict[str, int]]:
    """Training players with noisy rates at mixed minutes in two eras, plus held-out player 9.

    ``held_out`` replaces player 9's rows (season, player, pts, minutes) when given.
    """
    rng = np.random.default_rng(47)
    train = list(range(100, 160))
    rows: list[tuple[str, int, float, float]] = []
    for pid in train:
        for season, shift in (("1979-80", 0.0), ("1985-86", 2.0)):
            minutes = float(rng.uniform(250.0, 3000.0))
            rate = 20.0 + shift + rng.standard_normal() * np.sqrt(0.1 + 2.0 * 1000.0 / minutes)
            rows.append((season, pid, rate * minutes / 36.0, minutes))
    if held_out is None:
        held_out = [("1979-80", 9, 8.0, 250.0), ("1985-86", 9, 30.0, 3000.0)]
    rows += held_out
    r = et.rates(_make_box(rows), "pts")
    return r, et.build_refs(r, train), {"1979-80": 1, "1985-86": 2}


def test_backtest_ends_are_matched_to_the_target_minutes_and_point_is_not() -> None:
    r, refs, eras = _mixed_minutes_league()
    z = _make_z({"1979-80": (0.0,), "1985-86": (1.0,)})
    pace = pd.Series({"1979-80": 100.0, "1985-86": 100.0})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 1.0, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-1.96,
        q_hi=1.96,
    )
    row = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts").iloc[0]
    assert row["min_t"] == 3000.0 and row["min_s"] == 250.0
    ref_t = refs["1985-86"]
    u_s = refs["1979-80"].outsider_midrank(np.array([36.0 * 8.0 / 250.0]), np.array([250.0]))
    z_s = float(ndtri(u_s[0]))
    sigma = float(row["sigma"])
    noise_t = et.fit_noise_model(ref_t)
    matched = et.matched_reference(ref_t, noise_t, 3000.0)
    assert row["pred_model"] == pytest.approx(float(ref_t.quantile(u_s)[0]), abs=1e-12)
    lo_hand = min(
        row["pred_model"], float(matched.quantile(np.array([ndtr(z_s - 1.96 * sigma)]))[0])
    )
    hi_hand = max(
        row["pred_model"], float(matched.quantile(np.array([ndtr(z_s + 1.96 * sigma)]))[0])
    )
    assert row["lo"] == pytest.approx(lo_hand, abs=1e-12)
    assert row["hi"] == pytest.approx(hi_hand, abs=1e-12)
    # Source minutes (250) would match the target reference to a different exposure: the ends
    # then move, so this test tells the two apart.
    at_source = et.matched_reference(ref_t, noise_t, 250.0)
    assert float(at_source.quantile(np.array([ndtr(z_s + 1.96 * sigma)]))[0]) != pytest.approx(
        hi_hand, abs=1e-6
    )


def test_hypothetical_matches_backtest_at_equal_minutes_on_mixed_minutes_league() -> None:
    # Held-out player 9 has 1,500 minutes in both seasons, so min_t = min_s and the D6 shortcut
    # is exact. Matching the ends at any other exposure (e.g. twice the minutes) must fail here.
    # Rates 20 and 24 per 36 (points = rate * minutes / 36), inside the league's body.
    equal = [
        ("1979-80", 9, 20.0 * 1500.0 / 36.0, 1500.0),
        ("1985-86", 9, 24.0 * 1500.0 / 36.0, 1500.0),
    ]
    r, refs, eras = _mixed_minutes_league(equal)
    z = _make_z({"1979-80": (0.0,), "1985-86": (1.0,)})
    pace = pd.Series({"1979-80": 100.0, "1985-86": 100.0})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 1.0, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
        intercept=0.0,
        slope=1.0,
        q_lo=-1.96,
        q_hi=1.96,
    )
    row = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts").iloc[0]
    assert row["min_s"] == row["min_t"] == 1500.0
    point, lo, hi = et.translate_hypothetical(
        20.0,
        1500.0,
        "1979-80",
        ["1985-86"],
        refs,
        refs["1985-86"],
        model,
        z,
        member=False,
    )
    assert row["lo"] < row["pred_model"] < row["hi"]
    assert (point, lo, hi) == pytest.approx((row["pred_model"], row["lo"], row["hi"]), abs=1e-12)


def test_block_fit_satisfies_the_gaussian_ml_score_and_the_weighted_line() -> None:
    # At the fit: the variance coefficients are the Gaussian-ML score (all interior), and (a, b)
    # is the 1/sigma^2-weighted least-squares line.
    rng = np.random.default_rng(51)
    errors = _m3d_errors(400, rng)
    model = et.fit_interval_model(errors, "pts", CROSS_ERAS)
    both = _both(errors)
    d = both["distance"].to_numpy()
    z_s = both["z_s"].to_numpy()
    z_t = both["z_t"].to_numpy()
    h = 1000.0 / both["min_s"].to_numpy() + 1000.0 / both["min_t"].to_numpy()
    ones = np.ones(len(d))
    design = np.column_stack([ones, d, h, z_s**2])
    coef = np.array([model.coef[t] for t in et.VAR_TERMS])
    v = design @ coef
    r = z_t - model.intercept - model.slope * z_s
    score = design.T @ ((r**2 - v) / v**2) / (design.T @ (1.0 / v))
    interior = coef > 0.0
    assert interior.sum() >= 3
    np.testing.assert_allclose(score[interior], 0.0, atol=1e-5)
    # A coefficient held at its bound 0 must not want to increase: its score is <= 0 (KKT).
    assert np.all(score[~interior] <= 1e-5)
    line = np.column_stack([ones, z_s]).T @ (r / v)
    np.testing.assert_allclose(line / np.sum(1.0 / v), 0.0, atol=1e-5)


def test_mixed_era_fit_still_uses_every_training_pair() -> None:
    # The variance and line fit use all pairs with equal weight: dropping the same-era pairs
    # changes the fitted coefficients.
    rng = np.random.default_rng(53)
    errors = _m3d_errors(3000, rng, same_era=1500, same_era_scale=4.0)
    everything = et.fit_interval_model(errors, "pts", SAME_ERAS)
    cross_only = et.fit_interval_model(
        errors.loc[errors["season_s"] == "2000-01"], "pts", SAME_ERAS
    )
    assert everything.n_pairs == 3000
    assert cross_only.n_pairs == 1500
    assert everything.coef["const"] != pytest.approx(cross_only.coef["const"], abs=1e-3)


def test_wider_distance_gives_a_nested_wider_interval_at_every_rank() -> None:
    # Same target reference, centre independent of D: a larger distance contains the smaller.
    train = list(range(100, 150))
    rows = [("1979-80", pid, 10.0 + i, 1000.0) for i, pid in enumerate(train)]
    rows += [("1985-86", pid, 20.0 + 2.0 * i, 1000.0) for i, pid in enumerate(train)]
    r = et.rates(_make_box(rows), "pts")
    refs = et.build_refs(r, train)
    z = _make_z({"1979-80": (0.0,), "1985-86": (0.5,), "2010-11": (2.0,)})
    model = et.IntervalModel(
        stat="pts",
        coef={"const": 0.01, "distance": 0.2, "inv_minutes": 0.0, "rank_sq": 0.05},
        intercept=0.1,
        slope=0.6,
        q_lo=-1.9,
        q_hi=2.0,
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=0.6,
    )
    for rate in (0.2, 1.0, 2.5):  # low, middle and top source ranks
        point_n, lo_n, hi_n = et.translate_hypothetical(
            rate, 1000.0, "1979-80", ["1985-86"], refs, refs["1985-86"], model, z, member=False
        )
        _, lo_f, hi_f = et.translate_hypothetical(
            rate, 1000.0, "1979-80", ["2010-11"], refs, refs["1985-86"], model, z, member=False
        )
        assert lo_f <= lo_n <= point_n <= hi_n <= hi_f


@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_ends_bracket_the_point_for_arbitrary_coefficients(seed: int) -> None:
    r, refs, eras = _mixed_minutes_league()
    rng = np.random.default_rng(seed)
    z = _make_z({"1979-80": (0.0,), "1985-86": (1.0,)})
    pace = pd.Series({"1979-80": 100.0, "1985-86": 100.0})
    model = et.IntervalModel(
        stat="pts",
        coef={
            "const": float(rng.uniform(0.0, 2.0)),
            "distance": float(rng.uniform(0.0, 1.0)),
            "inv_minutes": float(rng.uniform(0.0, 1.0)),
            "rank_sq": float(rng.uniform(0.0, 1.0)),
        },
        intercept=float(rng.normal(0.0, 0.5)),
        slope=float(rng.uniform(0.0, 1.2)),
        q_lo=-float(rng.uniform(0.5, 2.5)),
        q_hi=float(rng.uniform(0.5, 2.5)),
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
    )
    units = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts")
    assert np.all(units["lo"] <= units["pred_model"])
    assert np.all(units["pred_model"] <= units["hi"])


def test_interval_ends_are_read_at_the_fitted_centre_plus_q_times_sigma() -> None:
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
        coef={"const": 0.09, "distance": 0.0, "inv_minutes": 0.0, "rank_sq": 0.0},
        intercept=0.2,
        slope=0.5,
        q_lo=-1.7,
        q_hi=1.7,
        n_pairs=2,
        n_cross=2,
        mean_e=0.0,
        rho=1.0,
    )
    row = et.backtest_units(r, refs, {9}, eras, z, pace, model, "pts").iloc[0]
    u_s = refs["1979-80"].outsider_midrank(np.array([36.0 * 34.5 / 1000.0]), np.array([1000.0]))
    z_s = float(ndtri(u_s[0]))
    centre = 0.2 + 0.5 * z_s
    sigma = 0.3
    q = refs["1985-86"].quantile
    assert row["z_s"] == pytest.approx(z_s, abs=1e-12)
    assert row["sigma"] == pytest.approx(sigma, abs=1e-12)
    assert row["lo"] == pytest.approx(
        float(q(np.array([ndtr(centre - 1.7 * sigma)]))[0]), abs=1e-12
    )
    assert row["hi"] == pytest.approx(
        float(q(np.array([ndtr(centre + 1.7 * sigma)]))[0]), abs=1e-12
    )
    assert row["lo"] < row["pred_model"] < row["hi"]
