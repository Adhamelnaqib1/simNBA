"""Tests for simnba.three_point (M5: FT prior, beta-binomial 3P model, back-test units)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import OptimizeResult
from scipy.special import digamma, expit, logit, polygamma
from scipy.stats import beta as beta_dist

from simnba.three_point import (
    SkillDrift,
    ThreePointModel,
    backtest_units,
    fit_beta_binomial_regression,
    fit_beta_prior,
    fit_drift,
    fit_ft_prior,
    fit_three_point,
    ft_posterior,
    posterior,
    translate_interval,
    translate_pct,
    width_tables,
)


def _no_drift() -> SkillDrift:
    return SkillDrift(c=0.0, nll=0.0, nll_zero=0.0, n_pairs=1)


def _distances(seasons: list[str], value: float) -> pd.DataFrame:
    """Season x season distance table with ``value`` off the diagonal and 0 on it."""
    m = np.full((len(seasons), len(seasons)), value)
    np.fill_diagonal(m, 0.0)
    return pd.DataFrame(m, index=seasons, columns=seasons)


def _make_box_row(
    season: str,
    player_id: int,
    fg3m_p: float,
    fg3a_p: float,
    min_fg3_p: float,
    ftm_p: float,
    fta_p: float,
    min_ft_p: float = 100.0,
) -> dict[str, object]:
    return {
        "season": season,
        "player_id": player_id,
        "player_name": f"Player {player_id}",
        "minutes": max(min_fg3_p, min_ft_p),
        "fg3m_p": float(fg3m_p),
        "fg3a_p": float(fg3a_p),
        "min_fg3_p": float(min_fg3_p),
        "ftm_p": float(ftm_p),
        "fta_p": float(fta_p),
        "min_ft_p": float(min_ft_p),
    }


def _simple_model(
    seasons: list[str] | None = None,
    a: dict[str, float] | None = None,
    b: float = 0.0,
    kappa: float = 100.0,
    x_mean: dict[str, float] | None = None,
    use_ft: bool = True,
) -> ThreePointModel:
    if seasons is None:
        seasons = ["2010-11", "2020-21"]
    if a is None:
        a = {s: float(logit(0.35)) for s in seasons}
    if x_mean is None:
        x_mean = {s: 0.0 for s in seasons}
    return ThreePointModel(
        seasons=seasons,
        a=a,
        b=b,
        kappa=kappa,
        x_mean=x_mean,
        use_ft=use_ft,
        nll=0.0,
        n_rows=0,
        converged=True,
    )


def test_stage1_recovery() -> None:
    rng = np.random.default_rng(4)
    mu_true = 0.75
    kappa_true = 30.0
    n_players = 400
    n = np.full(n_players, 150.0)
    p = rng.beta(mu_true * kappa_true, (1.0 - mu_true) * kappa_true, size=n_players)
    k = rng.binomial(150, p).astype(np.float64)

    mu_hat, kappa_hat = fit_beta_prior(k, n)

    assert abs(mu_hat - mu_true) <= 0.01
    assert abs(kappa_hat - kappa_true) / kappa_true <= 0.25


def test_fit_beta_prior_validation() -> None:
    with pytest.raises(ValueError, match="n >= 1"):
        fit_beta_prior(np.array([0.0, 0.0]), np.array([0.0, 0.0]))
    with pytest.raises(ValueError, match="n >= 1"):
        fit_beta_prior(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="shape"):
        fit_beta_prior(np.array([1.0, 2.0]), np.array([5.0]))
    with pytest.raises(ValueError, match="0 <= k <= n"):
        fit_beta_prior(np.array([6.0]), np.array([5.0]))


def test_stage2_recovery() -> None:
    rng = np.random.default_rng(5)
    a_true = np.array([-1.0, -0.7, -0.5])
    b_true = 0.5
    kappa_true = 150.0
    n_per_season = 2000
    n_seasons = len(a_true)

    season_idx = np.repeat(np.arange(n_seasons), n_per_season)
    x = rng.normal(0.0, 0.5, size=n_seasons * n_per_season)
    mu = expit(a_true[season_idx] + b_true * x)
    p = rng.beta(mu * kappa_true, (1.0 - mu) * kappa_true)
    n = np.full(len(p), 200.0)
    k = rng.binomial(200, p).astype(np.float64)

    a_hat, b_hat, kappa_hat, nll, converged = fit_beta_binomial_regression(
        k, n, season_idx, x, n_seasons, use_ft=True
    )

    assert converged is True
    assert np.isfinite(nll)
    assert np.all(np.abs(a_hat - a_true) <= 0.05)
    assert abs(b_hat - b_true) <= 0.10
    assert abs(kappa_hat - kappa_true) / kappa_true <= 0.30


def test_stage2_ablation_b_is_zero() -> None:
    rng = np.random.default_rng(7)
    n_per_season = 300
    season_idx = np.repeat(np.arange(2), n_per_season)
    x = rng.normal(0.0, 0.5, size=2 * n_per_season)
    mu = expit(np.array([-0.8, -0.5])[season_idx] + 0.6 * x)
    p = rng.beta(mu * 100.0, (1.0 - mu) * 100.0)
    n = np.full(len(p), 100.0)
    k = rng.binomial(100, p).astype(np.float64)

    a_hat, b_hat, kappa_hat, nll, converged = fit_beta_binomial_regression(
        k, n, season_idx, x, 2, use_ft=False
    )

    assert converged is True
    assert b_hat == 0.0
    assert a_hat.shape == (2,)
    assert kappa_hat > 0.0
    assert np.isfinite(nll)


def test_stage2_missing_season_raises() -> None:
    k = np.array([10.0, 20.0])
    n = np.array([30.0, 50.0])
    season_idx = np.array([0, 2])
    x = np.array([0.0, 0.1])
    with pytest.raises(RuntimeError, match="no stage-2 rows"):
        fit_beta_binomial_regression(k, n, season_idx, x, 3, use_ft=True)


def test_posterior_prior_when_zero_attempts_and_width_decreases() -> None:
    season = "2019-20"
    mu = 0.36
    kappa = 200.0
    ft_prior = {season: (0.78, 40.0)}
    model = _simple_model(
        seasons=[season],
        a={season: float(logit(mu))},
        b=0.0,
        kappa=kappa,
        x_mean={season: float(logit(0.78))},
        use_ft=True,
    )
    box = pd.DataFrame(
        [
            _make_box_row(season, 1, 0.0, 0.0, 500.0, 0.0, 0.0),
            _make_box_row(season, 2, 3.6, 10.0, 500.0, 0.0, 0.0),
            _make_box_row(season, 3, 180.0, 500.0, 500.0, 0.0, 0.0),
        ]
    )

    post = posterior(box, ft_prior, model)

    expected_cols = [
        "season",
        "player_id",
        "fg3a_p",
        "fg3m_p",
        "min_fg3_p",
        "alpha",
        "beta",
        "mean",
        "median",
        "lo",
        "hi",
    ]
    assert list(post.columns) == expected_cols

    # Row 0 (fg3a_p == 0) must equal the prior Beta(mu*kappa, (1-mu)*kappa).
    alpha0 = mu * kappa
    beta0 = (1.0 - mu) * kappa
    row0 = post.iloc[0]
    assert row0["alpha"] == pytest.approx(alpha0)
    assert row0["beta"] == pytest.approx(beta0)
    assert row0["mean"] == pytest.approx(mu)
    assert row0["median"] == pytest.approx(float(beta_dist.ppf(0.5, alpha0, beta0)))
    assert row0["lo"] == pytest.approx(float(beta_dist.ppf(0.025, alpha0, beta0)))
    assert row0["hi"] == pytest.approx(float(beta_dist.ppf(0.975, alpha0, beta0)))

    widths = (post["hi"] - post["lo"]).to_numpy()
    assert widths[0] > widths[1] > widths[2]


def test_ft_posterior_zero_fta_and_index_alignment() -> None:
    prior = {"2015-16": (0.76, 50.0)}
    box = pd.DataFrame(
        [
            _make_box_row("2015-16", 10, 0.0, 0.0, 100.0, 0.0, 0.0),
            _make_box_row("2015-16", 20, 0.0, 0.0, 100.0, 45.0, 50.0),
        ],
        index=[101, 202],
    )

    out = ft_posterior(box, prior)

    assert list(out.index) == [101, 202]
    assert out.loc[101] == pytest.approx(0.76)
    expected = (45.0 + 0.76 * 50.0) / (50.0 + 50.0)
    assert out.loc[202] == pytest.approx(expected)

    with pytest.raises(KeyError, match="2099-00"):
        ft_posterior(
            pd.DataFrame([_make_box_row("2099-00", 1, 0, 0, 10, 1, 2)]),
            prior,
        )


def test_translate_pct_properties() -> None:
    p = np.array([0.1, 0.25, 0.3, 0.45, 0.6])
    # Identity when a_source == a_target.
    np.testing.assert_allclose(translate_pct(p, -0.7, -0.7), p, atol=1e-15)

    # Monotone increasing in p.
    translated = translate_pct(p, -0.8, -0.5)
    assert np.all(np.diff(translated) > 0.0)

    # Hand value: expit(logit(0.3) + 0.2).
    expected = float(expit(logit(0.3) + 0.2))
    assert float(translate_pct(np.array([0.3]), -0.7, -0.5)[0]) == pytest.approx(
        expected, abs=1e-15
    )


def test_three_point_model_methods() -> None:
    model = _simple_model(
        seasons=["2000-01", "2010-11", "2020-21"],
        a={"2000-01": -0.8, "2010-11": -0.6, "2020-21": -0.4},
        b=0.25,
    )
    assert model.target_intercept(["2010-11", "2020-21"]) == pytest.approx(-0.5)
    mu_vals = model.mu(np.array(["2000-01", "2020-21"]), np.array([0.4, -0.8]))
    np.testing.assert_allclose(mu_vals, expit(np.array([-0.8 + 0.1, -0.4 - 0.2])), atol=1e-15)

    with pytest.raises(ValueError, match="empty"):
        model.target_intercept([])
    with pytest.raises(ValueError, match="unknown season"):
        model.target_intercept(["1999-00"])
    with pytest.raises(ValueError, match="unknown season"):
        model.mu(np.array(["1999-00"]), np.array([0.0]))
    with pytest.raises(ValueError, match="same length"):
        model.mu(np.array(["2000-01"]), np.array([0.0, 0.1]))


def test_width_tables_bins_and_eras() -> None:
    # Rates: 0, 1.0, 2.0, 6.0, 7.2 for training players; player 99 is held out; player 8 has min 0.
    post = pd.DataFrame(
        [
            ("2000-01", 1, 0.0, 0.0, 36.0, 1.0, 1.0, 0.3, 0.3, 0.10, 0.50),  # rate 0, w=0.40
            ("2000-01", 2, 1.0, 0.0, 36.0, 1.0, 1.0, 0.3, 0.3, 0.15, 0.45),  # rate 1, w=0.30
            ("2010-11", 3, 2.0, 1.0, 36.0, 1.0, 1.0, 0.3, 0.3, 0.20, 0.40),  # rate 2, w=0.20
            ("2010-11", 4, 6.0, 2.0, 36.0, 1.0, 1.0, 0.3, 0.3, 0.22, 0.32),  # rate 6, w=0.10
            ("2010-11", 5, 7.2, 3.0, 36.0, 1.0, 1.0, 0.3, 0.3, 0.25, 0.31),  # rate 7.2, w=0.06
            ("2010-11", 6, 8.0, 4.0, 36.0, 1.0, 1.0, 0.3, 0.3, 0.25, 0.29),  # rate 8.0, w=0.04
            ("2010-11", 8, 5.0, 2.0, 0.0, 1.0, 1.0, 0.3, 0.3, 0.00, 1.00),  # min_fg3_p == 0
            ("2010-11", 99, 5.0, 2.0, 36.0, 1.0, 1.0, 0.3, 0.3, 0.00, 1.00),  # held out
        ],
        columns=[
            "season",
            "player_id",
            "fg3a_p",
            "fg3m_p",
            "min_fg3_p",
            "alpha",
            "beta",
            "mean",
            "median",
            "lo",
            "hi",
        ],
    )
    train = frozenset({1, 2, 3, 4, 5, 6, 8})
    eras = {"2000-01": 1, "2010-11": 2}

    by_rate, by_era = width_tables(post, train, eras)

    assert list(by_rate["rate_bin"]) == ["0", "(0,1]", "(1,3]", "(3,6]", ">6"]
    assert list(by_rate["n"]) == [1, 1, 1, 1, 2]
    assert by_rate.loc[by_rate["rate_bin"] == ">6", "mean_width"].item() == pytest.approx(0.05)
    assert by_rate.loc[by_rate["rate_bin"] == "0", "median_width"].item() == pytest.approx(0.40)

    assert list(by_era["era_id"]) == [1, 2]
    assert list(by_era["n"]) == [2, 4]
    assert by_era.loc[by_era["era_id"] == 1, "mean_width"].item() == pytest.approx(0.35)
    assert by_era.loc[by_era["era_id"] == 2, "mean_width"].item() == pytest.approx(0.10)


def test_b1_fallback_and_reproducibility() -> None:
    s1, s2 = "2005-06", "2015-16"
    ft_prior = {s1: (0.75, 40.0), s2: (0.76, 40.0)}
    model = _simple_model(
        seasons=[s1, s2],
        a={s1: float(logit(0.34)), s2: float(logit(0.36))},
        b=0.2,
        kappa=180.0,
        x_mean={s1: float(logit(0.75)), s2: float(logit(0.76))},
    )
    ablation = _simple_model(
        seasons=[s1, s2],
        a={s1: float(logit(0.34)), s2: float(logit(0.36))},
        b=0.0,
        kappa=180.0,
        x_mean={s1: float(logit(0.75)), s2: float(logit(0.76))},
        use_ft=False,
    )
    box = pd.DataFrame(
        [
            # Player 20: fg3a_s == 0 -> B1 fallback to league fg3_pct.
            _make_box_row(s1, 20, 0.0, 0.0, 500.0, 40.0, 50.0),
            _make_box_row(s2, 20, 40.0, 100.0, 1000.0, 80.0, 100.0),
            # Player 10: fg3a_s > 0 -> B1 is fg3m_s / fg3a_s.
            _make_box_row(s1, 10, 20.0, 50.0, 500.0, 70.0, 100.0),
            _make_box_row(s2, 10, 30.0, 80.0, 800.0, 70.0, 100.0),
            # Player 30: target fg3a_t == 0, so the pair is dropped.
            _make_box_row(s1, 30, 10.0, 25.0, 300.0, 20.0, 30.0),
            _make_box_row(s2, 30, 0.0, 0.0, 300.0, 20.0, 30.0),
        ]
    )
    eras = {s1: 1, s2: 2}
    league_fg3_pct = pd.Series({s1: 0.358, s2: 0.354})
    heldout = frozenset({10, 20, 30})

    dist = _distances([s1, s2], 0.5)
    u1 = backtest_units(
        box,
        ft_prior,
        model,
        ablation,
        heldout,
        eras,
        league_fg3_pct,
        _no_drift(),
        dist,
        seed=42,
        n_draws=1000,
    )
    u2 = backtest_units(
        box,
        ft_prior,
        model,
        ablation,
        heldout,
        eras,
        league_fg3_pct,
        _no_drift(),
        dist,
        seed=42,
        n_draws=1000,
    )

    expected_cols = [
        "player_id",
        "season_s",
        "season_t",
        "era_s",
        "era_t",
        "distance",
        "fg3a_s",
        "fg3m_s",
        "fg3a_t",
        "fg3m_t",
        "y",
        "pred_model",
        "pred_ablation",
        "pred_b1",
        "b1_fallback",
        "lo",
        "hi",
    ]
    assert list(u1.columns) == expected_cols
    assert list(u1["distance"]) == [0.5, 0.5]
    # Sorted by (player_id, season_s, season_t).
    assert list(u1["player_id"]) == [10, 20]

    row10 = u1.iloc[0]
    assert bool(row10["b1_fallback"]) is False
    assert row10["pred_b1"] == pytest.approx(20.0 / 50.0)
    assert row10["y"] == pytest.approx(30.0 / 80.0)

    row20 = u1.iloc[1]
    assert bool(row20["b1_fallback"]) is True
    assert row20["pred_b1"] == pytest.approx(0.358)
    assert row20["y"] == pytest.approx(40.0 / 100.0)

    np.testing.assert_array_equal(u1["lo"].to_numpy(), u2["lo"].to_numpy())
    np.testing.assert_array_equal(u1["hi"].to_numpy(), u2["hi"].to_numpy())


def test_backtest_units_empty() -> None:
    s1 = "2005-06"
    ft_prior = {s1: (0.75, 40.0)}
    model = _simple_model(seasons=[s1], a={s1: -0.6}, x_mean={s1: 1.0})
    box = pd.DataFrame([_make_box_row(s1, 10, 10.0, 30.0, 500.0, 40.0, 50.0)])
    u = backtest_units(
        box,
        ft_prior,
        model,
        model,
        frozenset({10}),
        {s1: 1},
        pd.Series({s1: 0.35}),
        _no_drift(),
        _distances([s1], 0.0),
        seed=42,
        n_draws=200,
    )
    assert u.empty
    assert "b1_fallback" in u.columns
    assert "pred_ablation" in u.columns


def test_predictive_coverage_known_true_params() -> None:
    rng = np.random.default_rng(6)
    s1, s2 = "2000-01", "2020-21"
    a1, a2 = float(logit(0.33)), float(logit(0.37))
    kappa = 120.0
    n_pairs = 2000
    n_s = 150
    n_t = 200

    # Generate true latent skills from the prior in s1, observe s1, translate to s2, observe s2.
    mu1 = float(expit(a1))
    p_s = rng.beta(mu1 * kappa, (1.0 - mu1) * kappa, size=n_pairs)
    k_s = rng.binomial(n_s, p_s)
    p_t = translate_pct(p_s, a1, a2)
    k_t = rng.binomial(n_t, p_t)

    rows = []
    for i in range(n_pairs):
        rows.append(_make_box_row(s1, i + 1, float(k_s[i]), float(n_s), 1000.0, 75.0, 100.0))
        rows.append(_make_box_row(s2, i + 1, float(k_t[i]), float(n_t), 1000.0, 75.0, 100.0))
    box = pd.DataFrame(rows)

    ft_prior = {s1: (0.75, 50.0), s2: (0.75, 50.0)}
    model = _simple_model(
        seasons=[s1, s2],
        a={s1: a1, s2: a2},
        b=0.0,
        kappa=kappa,
        x_mean={s1: float(logit(0.75)), s2: float(logit(0.75))},
        use_ft=False,
    )
    units = backtest_units(
        box,
        ft_prior,
        model,
        model,
        frozenset(range(1, n_pairs + 1)),
        {s1: 1, s2: 2},
        pd.Series({s1: 0.33, s2: 0.37}),
        _no_drift(),
        _distances([s1, s2], 0.0),
        seed=42,
        n_draws=2000,
    )
    cov = float(((units["y"] >= units["lo"]) & (units["y"] <= units["hi"])).mean())
    assert 0.93 <= cov <= 0.995


def test_heldout_rows_excluded_from_every_fit() -> None:
    rng = np.random.default_rng(11)
    seasons = ["2005-06", "2015-16"]
    rows = []
    train_ids = set(range(1, 201))
    heldout_ids = set(range(1001, 1051))

    for s_idx, s in enumerate(seasons):
        for pid in sorted(train_ids):
            fta = 120.0
            ft_p = float(rng.beta(0.76 * 30.0, 0.24 * 30.0))
            ftm = float(rng.binomial(int(fta), ft_p))
            fg3a = 150.0
            base_3p = 0.34 + 0.03 * s_idx
            fg3_p = float(rng.beta(base_3p * 150.0, (1.0 - base_3p) * 150.0))
            fg3m = float(rng.binomial(int(fg3a), fg3_p))
            rows.append(_make_box_row(s, pid, fg3m, fg3a, 1000.0, ftm, fta))

    base_box = pd.DataFrame(rows)
    ft_base = fit_ft_prior(base_box, train_ids)
    m_base = fit_three_point(base_box, ft_base, train_ids, use_ft=True)

    # Add extreme held-out rows (0% FT, 100% 3P).
    extreme_rows = list(rows)
    for s in seasons:
        for pid in sorted(heldout_ids):
            extreme_rows.append(_make_box_row(s, pid, 500.0, 500.0, 2000.0, 0.0, 500.0))
    ext_box = pd.DataFrame(extreme_rows)
    ft_ext = fit_ft_prior(ext_box, train_ids)
    m_ext = fit_three_point(ext_box, ft_ext, train_ids, use_ft=True)

    assert ft_ext == ft_base
    assert m_ext.a == m_base.a
    assert m_ext.b == m_base.b
    assert m_ext.kappa == m_base.kappa
    assert m_ext.x_mean == m_base.x_mean
    assert m_ext.nll == m_base.nll
    assert m_ext.n_rows == m_base.n_rows


def test_backtest_interval_follows_m5_draw_procedure() -> None:
    s1, s2, s3 = "2000-01", "2010-11", "2011-12"
    a = {s1: float(logit(0.30)), s2: float(logit(0.35)), s3: float(logit(0.36))}
    ft_prior = {s: (0.75, 40.0) for s in a}
    x_mean = {s: float(logit(0.75)) for s in a}
    model = _simple_model(seasons=[s1, s2, s3], a=a, b=0.3, kappa=120.0, x_mean=x_mean)
    abl_a = {s1: float(logit(0.31)), s2: float(logit(0.34)), s3: float(logit(0.35))}
    ablation = _simple_model(
        seasons=[s1, s2, s3], a=abl_a, b=0.0, kappa=120.0, x_mean=x_mean, use_ft=False
    )
    box = pd.DataFrame(
        [
            _make_box_row(s1, 7, 15.0, 60.0, 800.0, 70.0, 100.0),
            _make_box_row(s2, 7, 40.0, 110.0, 900.0, 70.0, 100.0),
            _make_box_row(s3, 7, 50.0, 130.0, 900.0, 70.0, 100.0),
        ]
    )
    eras = {s1: 1, s2: 2, s3: 2}
    league = pd.Series({s1: 0.3, s2: 0.35, s3: 0.36})
    n_draws = 500
    drift = SkillDrift(c=0.03, nll=0.0, nll_zero=0.0, n_pairs=1)
    dist = _distances([s1, s2, s3], 0.7)
    units = backtest_units(
        box, ft_prior, model, ablation, {7}, eras, league, drift, dist, seed=42, n_draws=n_draws
    )

    # (s1,s2) and (s1,s3) are cross-era; (s2,s3) is same-era and must be absent.
    assert list(zip(units["season_s"], units["season_t"], strict=True)) == [(s1, s2), (s1, s3)]

    post = posterior(box, ft_prior, model).set_index("season")
    post_a = posterior(box, ft_prior, ablation).set_index("season")
    rng = np.random.default_rng(42)
    for i, tgt in enumerate([s2, s3]):
        alpha, beta_p = post.loc[s1, "alpha"], post.loc[s1, "beta"]
        n_t = int(box.loc[box["season"] == tgt, "fg3a_p"].iloc[0])
        # M5b draw order per unit: beta, standard normal (drift), binomial.
        p_draw = rng.beta(alpha, beta_p, size=n_draws)
        logit_t = logit(translate_pct(p_draw, a[s1], a[tgt]))
        z = rng.standard_normal(size=n_draws)
        p_t = expit(logit_t + np.sqrt(drift.c * 0.7) * z)
        k = rng.binomial(n_t, p_t)
        lo, hi = np.quantile(k / n_t, [0.025, 0.975])
        assert units["lo"].iloc[i] == pytest.approx(lo)
        assert units["hi"].iloc[i] == pytest.approx(hi)
        assert units["pred_model"].iloc[i] == pytest.approx(
            translate_pct(post.loc[s1, "median"], a[s1], a[tgt])
        )
        assert units["pred_ablation"].iloc[i] == pytest.approx(
            translate_pct(post_a.loc[s1, "median"], abl_a[s1], abl_a[tgt])
        )


def test_posterior_centres_ft_covariate_by_training_mean() -> None:
    s = "2010-11"
    ft_prior = {s: (0.75, 40.0)}
    model = _simple_model(
        seasons=[s], a={s: float(logit(0.35))}, b=0.5, kappa=100.0, x_mean={s: 1.3}
    )
    box = pd.DataFrame([_make_box_row(s, 1, 0.0, 0.0, 100.0, 90.0, 100.0)])
    post = posterior(box, ft_prior, model)

    ft_post = (90.0 + 0.75 * 40.0) / (100.0 + 40.0)
    mu = expit(float(logit(0.35)) + 0.5 * (float(logit(ft_post)) - 1.3))
    assert post["alpha"].iloc[0] == pytest.approx(mu * 100.0)
    assert post["beta"].iloc[0] == pytest.approx((1.0 - mu) * 100.0)


def _force_nonconvergence(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_minimize(_fun: object, x0: np.ndarray, **_kwargs: object) -> OptimizeResult:
        return OptimizeResult(x=np.asarray(x0), fun=0.0, success=False, message="forced")

    monkeypatch.setattr("simnba.three_point.minimize", fake_minimize)


def test_fit_beta_prior_raises_when_not_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    _force_nonconvergence(monkeypatch)
    with pytest.raises(RuntimeError, match="failed to converge"):
        fit_beta_prior(np.array([5.0, 8.0]), np.array([10.0, 10.0]))


def test_fit_three_point_raises_when_not_converged(monkeypatch: pytest.MonkeyPatch) -> None:
    s = "2010-11"
    box = pd.DataFrame(
        [_make_box_row(s, pid, 30.0 + pid, 100.0, 900.0, 70.0, 100.0) for pid in range(1, 6)]
    )
    ft_prior = {s: (0.75, 40.0)}
    _force_nonconvergence(monkeypatch)
    with pytest.raises(RuntimeError, match="failed to converge"):
        fit_three_point(box, ft_prior, set(range(1, 6)))


def test_backtest_units_rejects_fractional_attempts() -> None:
    s1, s2 = "2000-01", "2010-11"
    model = _simple_model(seasons=[s1, s2])
    box = pd.DataFrame(
        [
            _make_box_row(s1, 7, 15.0, 60.0, 800.0, 70.0, 100.0),
            _make_box_row(s2, 7, 40.0, 110.5, 900.0, 70.0, 100.0),
        ]
    )
    with pytest.raises(ValueError, match="whole number"):
        backtest_units(
            box,
            {s1: (0.75, 40.0), s2: (0.75, 40.0)},
            model,
            model,
            {7},
            {s1: 1, s2: 2},
            pd.Series({s1: 0.3, s2: 0.35}),
            _no_drift(),
            _distances([s1, s2], 0.0),
            n_draws=10,
        )


_GOLDEN_SEASONS = ("2000-01", "2010-11", "2011-12", "2018-19")
_GOLDEN_EXPECTED: dict[str, list[object]] = {
    "player_id": [
        5,
        5,
        8,
        8,
        8,
        8,
        8,
    ],
    "season_s": [
        "2000-01",
        "2010-11",
        "2000-01",
        "2000-01",
        "2000-01",
        "2010-11",
        "2011-12",
    ],
    "season_t": [
        "2018-19",
        "2018-19",
        "2010-11",
        "2011-12",
        "2018-19",
        "2018-19",
        "2018-19",
    ],
    "era_s": [
        1,
        2,
        1,
        1,
        1,
        2,
        2,
    ],
    "era_t": [
        3,
        3,
        2,
        2,
        3,
        3,
        3,
    ],
    "distance": [
        3.0,
        1.25,
        1.0,
        2.0,
        3.0,
        1.25,
        1.75,
    ],
    "fg3a_s": [
        0.0,
        0.5,
        60.0,
        60.0,
        60.0,
        110.0,
        130.0,
    ],
    "fg3m_s": [
        0.0,
        0.0,
        10.0,
        10.0,
        10.0,
        40.0,
        50.0,
    ],
    "fg3a_t": [
        120.0,
        120.0,
        110.0,
        130.0,
        90.0,
        90.0,
        90.0,
    ],
    "fg3m_t": [
        40.0,
        40.0,
        40.0,
        50.0,
        30.0,
        30.0,
        30.0,
    ],
    "y": [
        0.3333333333333333,
        0.3333333333333333,
        0.36363636363636365,
        0.38461538461538464,
        0.3333333333333333,
        0.3333333333333333,
        0.3333333333333333,
    ],
    "pred_model": [
        0.30874057677984096,
        0.2978846393568177,
        0.29190257679850473,
        0.30101135301316356,
        0.24704773900445148,
        0.29967573047021134,
        0.30588213583886664,
    ],
    "pred_ablation": [
        0.30100153024685,
        0.299989602126456,
        0.30189127261481025,
        0.31117476928929444,
        0.256056573039607,
        0.3067468426261243,
        0.3124129947052536,
    ],
    "pred_b1": [
        0.3,
        0.0,
        0.16666666666666666,
        0.16666666666666666,
        0.16666666666666666,
        0.36363636363636365,
        0.38461538461538464,
    ],
    "b1_fallback": [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
    ],
    "lo": [
        0.16666666666666666,
        0.17895833333333333,
        0.19090909090909092,
        0.1728846153846154,
        0.14444444444444443,
        0.18888888888888888,
        0.18888888888888888,
    ],
    "hi": [
        0.47979166666666606,
        0.44166666666666665,
        0.41818181818181815,
        0.4501923076923075,
        0.3888888888888889,
        0.43333333333333335,
        0.4444444444444444,
    ],
}


def _golden_case() -> dict[str, Any]:
    """Small synthetic back-test input that covers every pair rule.

    Covers unsorted input rows, a zero-attempt source (B1 fallback), a target below one attempt
    (dropped), an equal-era pair (dropped), an equal-intercept pair (translation is the identity),
    a held-out player with one season only (no pairs) and a player outside the held-out set.
    The distance table is asymmetric so that a swapped row/column lookup changes the output.
    """
    s1, s2, s3, s4 = _GOLDEN_SEASONS
    seasons = list(_GOLDEN_SEASONS)
    x_mean = {s: float(logit(0.75)) for s in seasons}
    a = {
        s1: float(logit(0.30)),
        s2: float(logit(0.35)),
        s3: float(logit(0.36)),
        s4: float(logit(0.30)),
    }
    model = _simple_model(seasons=seasons, a=a, b=0.3, kappa=120.0, x_mean=x_mean)
    ablation_a = {s: v + 0.01 for s, v in a.items()}
    ablation = _simple_model(
        seasons=seasons, a=ablation_a, b=0.0, kappa=120.0, x_mean=x_mean, use_ft=False
    )
    box = pd.DataFrame(
        [
            _make_box_row(s4, 5, 40.0, 120.0, 1200.0, 60.0, 80.0),
            _make_box_row(s1, 5, 0.0, 0.0, 500.0, 40.0, 50.0),
            _make_box_row(s2, 5, 0.0, 0.5, 600.0, 30.0, 40.0),
            _make_box_row(s3, 8, 50.0, 130.0, 900.0, 70.0, 100.0),
            _make_box_row(s1, 8, 10.0, 60.0, 800.0, 70.0, 100.0),
            _make_box_row(s4, 8, 30.0, 90.0, 900.0, 80.0, 100.0),
            _make_box_row(s2, 8, 40.0, 110.0, 900.0, 70.0, 100.0),
            _make_box_row(s1, 9, 20.0, 70.0, 900.0, 70.0, 100.0),
            _make_box_row(s3, 12, 10.0, 30.0, 700.0, 70.0, 100.0),
        ]
    )
    distances = pd.DataFrame(
        [
            [0.0, 1.0, 2.0, 3.0],
            [1.5, 0.0, 0.5, 1.25],
            [2.5, 0.75, 0.0, 1.75],
            [3.5, 2.25, 1.0, 0.0],
        ],
        index=seasons,
        columns=seasons,
    )
    return {
        "box": box,
        "ft_prior": {s: (0.75, 40.0) for s in seasons},
        "model": model,
        "ablation": ablation,
        "heldout": frozenset({5, 8, 12}),
        "eras": {s1: 1, s2: 2, s3: 2, s4: 3},
        "league_fg3_pct": pd.Series({s1: 0.30, s2: 0.35, s3: 0.36, s4: 0.37}),
        "drift": SkillDrift(c=0.02, nll=0.0, nll_zero=0.0, n_pairs=1),
        "distances": distances,
        "seed": 42,
        "n_draws": 300,
    }


def test_backtest_units_golden_output_is_unchanged() -> None:
    out = backtest_units(**_golden_case())
    expected = pd.DataFrame(_GOLDEN_EXPECTED)
    # Equal to 12 digits: the last one or two differ between macOS and Linux maths libraries.
    pd.testing.assert_frame_equal(out, expected, check_exact=False, rtol=1e-12, atol=0.0)


def test_backtest_units_missing_league_fallback_season_raises() -> None:
    case = _golden_case()
    case["league_fg3_pct"] = case["league_fg3_pct"].drop(_GOLDEN_SEASONS[0])
    with pytest.raises(ValueError, match="missing league fg3_pct"):
        backtest_units(**case)


def test_backtest_units_non_finite_league_fallback_raises() -> None:
    case = _golden_case()
    league = case["league_fg3_pct"].copy()
    league[_GOLDEN_SEASONS[0]] = np.nan
    case["league_fg3_pct"] = league
    with pytest.raises(ValueError, match="non-finite league fg3_pct"):
        backtest_units(**case)


def test_backtest_units_missing_distance_row_raises() -> None:
    case = _golden_case()
    case["distances"] = case["distances"].drop(index=_GOLDEN_SEASONS[2])
    with pytest.raises(KeyError):
        backtest_units(**case)


def test_backtest_units_missing_distance_column_raises() -> None:
    case = _golden_case()
    case["distances"] = case["distances"].drop(columns=_GOLDEN_SEASONS[3])
    with pytest.raises(KeyError):
        backtest_units(**case)


def test_backtest_units_nan_target_attempts_raises() -> None:
    # A NaN target is not dropped by the "< 1 attempt" rule on purpose: it must reach the
    # whole-number check and be rejected there.
    case = _golden_case()
    box = case["box"].copy()
    box.loc[(box["player_id"] == 8) & (box["season"] == _GOLDEN_SEASONS[3]), "fg3a_p"] = np.nan
    case["box"] = box
    with pytest.raises(ValueError, match="NaN"):
        backtest_units(**case)


def test_backtest_units_league_error_precedes_distance_error_in_same_pair() -> None:
    # Player 5's (2000-01, 2018-19) pair lacks both a league value and a distance row. The
    # league check comes first in pair order, so its error is the one reported.
    case = _golden_case()
    case["league_fg3_pct"] = case["league_fg3_pct"].drop(_GOLDEN_SEASONS[0])
    case["distances"] = case["distances"].drop(index=_GOLDEN_SEASONS[0])
    with pytest.raises(ValueError, match="missing league fg3_pct"):
        backtest_units(**case)


def test_backtest_units_reports_a_league_error_before_a_distance_error() -> None:
    # League values are checked for every pair before any distance is read, so the league error
    # wins although other pairs miss the distance row for 2011-12.
    case = _golden_case()
    case["league_fg3_pct"] = case["league_fg3_pct"].drop(_GOLDEN_SEASONS[0])
    case["distances"] = case["distances"].drop(index=_GOLDEN_SEASONS[2])
    with pytest.raises(ValueError, match="missing league fg3_pct"):
        backtest_units(**case)


def _season_list(n: int) -> list[str]:
    return [f"{1980 + i}-{(81 + i) % 100:02d}" for i in range(n)]


def _drift_fixture(
    c_true: float,
    n_pairs: int,
    seed: int,
    distance_range: tuple[float, float] = (0.3, 1.5),
) -> tuple[pd.DataFrame, ThreePointModel, pd.DataFrame]:
    """Player pairs whose target 3P% follows the M5b drift model exactly, with planted c_true.

    The source logit is drawn from its normal approximation (mean psi(alpha) - psi(beta), variance
    psi1(alpha) + psi1(beta)), so the model is correct and the fit should recover c_true.
    """
    rng = np.random.default_rng(seed)
    seasons = _season_list(40)
    a = {s: float(rng.normal(0.0, 0.3)) for s in seasons}
    dist = pd.DataFrame(0.0, index=seasons, columns=seasons)
    low, high = distance_range
    upper = np.triu(rng.uniform(low, high, size=(len(seasons), len(seasons))), k=1)
    dist.loc[:, :] = upper + upper.T
    model = _simple_model(
        seasons=seasons, a=a, b=0.0, kappa=100.0, x_mean={s: 0.0 for s in seasons}
    )

    s_idx = rng.integers(0, len(seasons) - 1, size=n_pairs)
    t_idx = s_idx + 1 + rng.integers(0, len(seasons) - s_idx - 1)
    alpha = rng.uniform(30.0, 60.0, size=n_pairs)
    beta_p = rng.uniform(40.0, 80.0, size=n_pairs)
    mu = digamma(alpha) - digamma(beta_p)
    var = polygamma(1, alpha) + polygamma(1, beta_p)
    d = dist.to_numpy()[s_idx, t_idx]
    shift = np.array([a[seasons[t]] - a[seasons[s]] for s, t in zip(s_idx, t_idx, strict=True)])
    logit_s = mu + np.sqrt(var) * rng.standard_normal(n_pairs)
    logit_t = logit_s + shift + np.sqrt(c_true * d) * rng.standard_normal(n_pairs)
    n_t = 200
    fg3m_t = rng.binomial(n_t, expit(logit_t))

    rows = []
    for i in range(n_pairs):
        rows.append(
            {
                "season": seasons[s_idx[i]],
                "player_id": i,
                "fg3a_p": 150.0,
                "fg3m_p": 0.0,
                "alpha": alpha[i],
                "beta": beta_p[i],
            }
        )
        rows.append(
            {
                "season": seasons[t_idx[i]],
                "player_id": i,
                "fg3a_p": float(n_t),
                "fg3m_p": float(fg3m_t[i]),
                "alpha": 50.0,
                "beta": 50.0,
            }
        )
    return pd.DataFrame(rows), model, dist


def test_fit_drift_recovers_planted_drift() -> None:
    post, model, dist = _drift_fixture(c_true=0.05, n_pairs=6000, seed=21)
    drift = fit_drift(post, model, range(6000), dist)
    assert drift.c == pytest.approx(0.05, abs=0.01)
    assert drift.n_pairs > 0
    assert drift.nll < drift.nll_zero


def test_fit_drift_recovers_planted_drift_over_a_wide_distance_range() -> None:
    # Distances from 0.2 to 6: a fit that uses D^2 instead of D recovers about 0.012, not 0.05.
    post, model, dist = _drift_fixture(
        c_true=0.05, n_pairs=6000, seed=21, distance_range=(0.2, 6.0)
    )
    drift = fit_drift(post, model, range(6000), dist)
    assert drift.c == pytest.approx(0.05, abs=0.005)


def test_fit_drift_is_zero_when_no_drift_is_planted() -> None:
    post, model, dist = _drift_fixture(c_true=0.0, n_pairs=6000, seed=22)
    drift = fit_drift(post, model, range(6000), dist)
    assert 0.0 <= drift.c < 0.001
    assert drift.nll <= drift.nll_zero + 1e-9


def test_fit_drift_uses_every_target_with_an_attempt_not_only_large_volume_ones() -> None:
    # Targets with 10 attempts are pairs too (fg3a_t >= 1); the fit must keep them.
    post, model, dist = _drift_fixture(c_true=0.05, n_pairs=300, seed=26)
    target = post["fg3a_p"] == 200.0
    # Scale makes with attempts, so each small-volume target keeps its 3P% rate.
    post.loc[target, "fg3m_p"] = np.round(10.0 * post.loc[target, "fg3m_p"] / 200.0)
    post.loc[target, "fg3a_p"] = 10.0
    drift = fit_drift(post, model, range(300), dist)
    assert drift.n_pairs == 300


def test_fit_drift_ignores_heldout_players() -> None:
    post, model, dist = _drift_fixture(c_true=0.05, n_pairs=2000, seed=23)
    base = fit_drift(post, model, range(2000), dist)
    poison = pd.DataFrame(
        [
            {
                "season": s,
                "player_id": 9999,
                "fg3a_p": 300.0,
                "fg3m_p": 300.0,
                "alpha": 50.0,
                "beta": 50.0,
            }
            for s in (post["season"].iloc[0], post["season"].iloc[1])
        ]
    )
    with_heldout = fit_drift(pd.concat([post, poison]), model, range(2000), dist)
    assert with_heldout.c == base.c
    assert with_heldout.n_pairs == base.n_pairs


def test_fit_drift_rejects_missing_distance_and_empty_pairs() -> None:
    post, model, dist = _drift_fixture(c_true=0.05, n_pairs=50, seed=24)
    with pytest.raises(ValueError, match="distance"):
        fit_drift(post, model, range(50), dist.iloc[:5, :5])
    post_no_target = post.assign(fg3a_p=0.0)
    with pytest.raises(ValueError, match="no pairs"):
        fit_drift(post_no_target, model, range(50), dist)


def test_translate_interval_at_zero_drift_is_translated_posterior() -> None:
    a_s, a_t = float(logit(0.30)), float(logit(0.36))
    point, lo, hi = translate_interval(0.31, 0.22, 0.41, a_s, a_t, 0.0)
    assert point == pytest.approx(float(translate_pct(0.31, a_s, a_t)), abs=1e-12)
    assert lo == pytest.approx(float(translate_pct(0.22, a_s, a_t)), abs=1e-12)
    assert hi == pytest.approx(float(translate_pct(0.41, a_s, a_t)), abs=1e-12)


def test_translate_interval_widens_with_drift_and_keeps_order() -> None:
    a_s, a_t = 0.0, 0.2
    base = translate_interval(0.3, 0.2, 0.4, a_s, a_t, 0.0)
    narrow = translate_interval(0.3, 0.2, 0.4, a_s, a_t, 0.01)
    wide = translate_interval(0.3, 0.2, 0.4, a_s, a_t, 0.10)
    # Drift leaves the point alone and pushes both ends outwards, more for more drift.
    assert base[0] == narrow[0] == wide[0]
    assert wide[1] < narrow[1] < base[1]
    assert base[2] < narrow[2] < wide[2]
    for point, lo, hi in (base, narrow, wide):
        assert lo <= point <= hi


def test_translate_interval_matches_monte_carlo() -> None:
    # The logit-scale interval against 400,000 simulated draws of the full model.
    a_s, a_t, drift_var = 0.0, 0.25, 0.05
    alpha, beta_p = 40.0, 93.0
    rng = np.random.default_rng(31)
    p = beta_dist.rvs(alpha, beta_p, size=400_000, random_state=rng)
    sim = expit(logit(p) + (a_t - a_s) + np.sqrt(drift_var) * rng.standard_normal(400_000))
    q_lo, q_hi = np.quantile(sim, [0.025, 0.975])
    _, lo_hat, hi_hat = translate_interval(
        float(beta_dist.ppf(0.5, alpha, beta_p)),
        float(beta_dist.ppf(0.025, alpha, beta_p)),
        float(beta_dist.ppf(0.975, alpha, beta_p)),
        a_s,
        a_t,
        drift_var,
    )
    assert lo_hat == pytest.approx(q_lo, abs=0.003)
    assert hi_hat == pytest.approx(q_hi, abs=0.003)
