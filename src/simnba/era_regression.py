"""League-average era regression: move a player's per-36 rate by the league's averages.

For one box stat, each training player's season-to-season change is regressed on the change in
the league's mean rate per 36 minutes (``d``), the change in four standardised environment
features (``dZ``: pace, ORtg, 3P% and 3PA share), and a nuisance block (ageing and regression to
the mean). The translation terms (``d``, ``rel*d``, ``dZ``, ``rel*dZ``) move a rate to another
league; the nuisance terms are fitted but not used, so the translation answers "same season,
other league". The environment block is ridge-shrunk, with lambda chosen by hiding whole eras.
The interval is a Gaussian centre and variance fitted on out-of-fold points (see
``era_translate._fit_centre_and_variance``).

League means and environment rows come from the caller, so held-out players can take part in
the league averages (plan decision D4) but never in a pair, reference or ridge row.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba import era_data
from simnba import era_translate as et
from simnba.config import SEED, season_start_year
from simnba.games import PLAYED_PREDICATE

FloatArray = npt.NDArray[np.float64]

ENV: tuple[str, ...] = ("pace", "ortg", "fg3_pct", "fg3a_share")
LAMBDAS: tuple[float, ...] = (0.0, 0.01, 0.1, 1.0, 10.0, 100.0, math.inf)
NUISANCE: tuple[str, ...] = ("gap", "age_sq", "rel", "rel_abs_gap", "rel_gap")
N_FOLDS = 5
BACKTEST_COLS: list[str] = [
    "stat",
    "player_id",
    "season_s",
    "season_t",
    "min_s",
    "min_t",
    "weight",
    "distance",
    "y",
    "pred_regression",
    "lo",
    "hi",
    "pred_rank",
    "pred_pace",
    "pred_raw",
]
CV_COLS: list[str] = [
    "player_id",
    "season_s",
    "season_t",
    "weight",
    "y",
    "pred_regression",
    "pred_rank",
    "pred_pace",
    "pred_raw",
]
_N_TERMS = 2 + 2 * len(ENV)
_N_COLS = _N_TERMS + len(NUISANCE)
# Ridge penalty sits on the environment columns only (dZ and rel*dZ), in standardised units.
_PENALTY = np.r_[np.zeros(2), np.ones(2 * len(ENV)), np.zeros(len(NUISANCE))]
_NO_ENV = np.r_[0:2, _N_TERMS:_N_COLS]


@dataclass(frozen=True)
class LeagueState:
    """One league: the stat's average per 36 minutes and the four environment values."""

    mean: float
    env: Mapping[str, float]


@dataclass(frozen=True)
class EraRegression:
    """A fitted translation for one stat, with its interval, scale and fit settings.

    ``shift`` and ``stretch`` multiply the league change ``d`` and ``rel * d``; ``env_coef`` and
    ``env_rel_coef`` multiply the standardised environment change ``dZ`` and ``rel * dZ``. A
    model with ``lam = inf`` has zero environment coefficients.
    """

    stat: str
    shift: float
    stretch: float
    env_coef: dict[str, float]
    env_rel_coef: dict[str, float]
    nuisance: dict[str, float]
    lam: float
    env_mean: dict[str, float]
    env_sd: dict[str, float]
    mean_sd: float
    intercept: float
    slope: float
    var_coef: dict[str, float]
    q_lo: float
    q_hi: float
    n_pairs: int
    n_cross: int
    n_players: int
    seed: int

    def point(self, rate: float, source: LeagueState, target: LeagueState) -> float:
        """Return the translated rate of one player-season from ``source`` to ``target``."""
        rate_a, m_s, m_t, dz, _ = self._hypothetical(rate, source, target)
        return float(_point(self, rate_a, m_s, m_t, dz)[0])

    def predict(
        self, rate: float, minutes: float, source: LeagueState, target: LeagueState
    ) -> tuple[float, float, float]:
        """Return ``(point, lo, hi)`` for a hypothetical player with ``min_s = min_t = minutes``.

        The minutes are the same in both leagues, so the interval depends only on the minutes
        and on the league change. Raises ``ValueError`` on non-finite input, or on non-positive
        minutes or league average.
        """
        if not math.isfinite(minutes) or minutes <= 0:
            raise ValueError(f"minutes must be positive and finite, got {minutes!r}")
        rate_a, m_s, m_t, dz, dist = self._hypothetical(rate, source, target)
        point = _point(self, rate_a, m_s, m_t, dz)
        mins = np.full(1, minutes, dtype=np.float64)
        lo, hi = _interval(self, point, dist, mins, mins)
        return float(point[0]), float(lo[0]), float(hi[0])

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe dict; an infinite lambda is stored as the string ``"inf"``."""
        out = dataclasses.asdict(self)
        out["lam"] = "inf" if math.isinf(self.lam) else self.lam
        return out

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> EraRegression:
        """Rebuild a model from :meth:`to_dict` output (``float("inf")`` reads ``"inf"``)."""
        fields = dict(payload)
        fields["lam"] = float(payload["lam"])
        return cls(**fields)

    def _hypothetical(
        self, rate: float, source: LeagueState, target: LeagueState
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, FloatArray]:
        """Validate one hypothetical and return ``(rate, m_s, m_t, dZ, D)`` as length-1 arrays."""
        for league in (source, target):
            missing = [k for k in ENV if k not in league.env]
            if missing:
                raise ValueError(f"league state is missing environment keys {missing}")
        env_s = np.array([[source.env[k] for k in ENV]], dtype=np.float64)
        env_t = np.array([[target.env[k] for k in ENV]], dtype=np.float64)
        finite = [rate, source.mean, target.mean, *env_s.ravel(), *env_t.ravel()]
        if not all(math.isfinite(v) for v in finite):
            raise ValueError("rate, league averages and environment must be finite")
        if rate < 0:
            raise ValueError(f"rate must be non-negative, got {rate!r}")
        if source.mean <= 0 or target.mean <= 0:
            raise ValueError("league averages must be positive")
        m_s = np.array([source.mean], dtype=np.float64)
        m_t = np.array([target.mean], dtype=np.float64)
        dz, dist = _league_change(m_s, m_t, env_s, env_t, _sd_array(self.env_sd), self.mean_sd)
        return np.array([rate], dtype=np.float64), m_s, m_t, dz, dist


def league_env(con: duckdb.DuckDBPyConnection, seasons: list[str], coef: float) -> pd.DataFrame:
    """Return the four environment features per season, indexed by season.

    ``pace`` and ``n_used`` come from :func:`era_data.league_pace`; ``fg3_pct`` and
    ``fg3a_share`` from :func:`era_data.league_features`. ``ortg`` is
    ``100 * sum(pts) / sum(possessions)`` over the same usable team-games with ``pts`` not NULL.
    Seasons with no usable games are NaN, never imputed.
    """
    wanted = era_data.check_era_seasons(seasons)
    index = sorted(set(wanted))
    pace = era_data.league_pace(con, wanted, coef).set_index("season")
    feats = era_data.league_features(con, wanted).set_index("season")
    sql = f"""
        SELECT season, 100 * sum(pts) / sum(fga + ? * fta - oreb + tov) AS ortg
        FROM raw_leaguegamelog__t
        WHERE season = any(?) AND {PLAYED_PREDICATE}
          AND fga IS NOT NULL AND fta IS NOT NULL AND oreb IS NOT NULL AND tov IS NOT NULL
          AND pts IS NOT NULL
        GROUP BY season
    """
    ortg = con.execute(sql, [coef, wanted]).df().set_index("season")["ortg"]
    out = pd.DataFrame(index=pd.Index(index, name="season"))
    out["pace"] = pace["pace"].reindex(index).astype("float64")
    out["ortg"] = ortg.reindex(index).astype("float64")
    out["fg3_pct"] = feats["fg3_pct"].reindex(index).astype("float64")
    out["fg3a_share"] = feats["fg3a_share"].reindex(index).astype("float64")
    out["n_used"] = pace["n_used"].reindex(index).astype("int64")
    return out


def league_means(box: pd.DataFrame, stat: str) -> pd.Series:
    """Return the league's average ``stat`` per 36 minutes per season, over all rows of ``box``."""
    rows = box.loc[box[f"min_{stat}"] > 0]
    grouped = rows.groupby("season")
    means = 36.0 * grouped[stat].sum() / grouped[f"min_{stat}"].sum()
    return means.astype("float64")


def league_state(env: pd.DataFrame, means: pd.Series, season: str) -> LeagueState:
    """Return the :class:`LeagueState` of ``season`` from the environment and mean frames."""
    if season not in env.index or season not in means.index:
        raise ValueError(f"no league state for season {season!r}")
    return LeagueState(
        mean=float(means.loc[season]),
        env={k: float(env.loc[season, k]) for k in ENV},  # type: ignore[arg-type]
    )


def _sd_array(env_sd: Mapping[str, float]) -> FloatArray:
    """Return the environment standard deviations in :data:`ENV` order."""
    return np.array([env_sd[k] for k in ENV], dtype=np.float64)


def _valid_seasons(env: pd.DataFrame) -> pd.Index:
    """Seasons with every environment feature present (pace, hence usable pairs)."""
    return env.index[env[list(ENV)].notna().all(axis=1)]


def _scale(env: pd.DataFrame, means: pd.Series) -> tuple[dict[str, float], FloatArray, float]:
    """Return the environment mean and sd, and the sd of the league means, over valid seasons.

    A constant series has sd 0; it is stored as 1, which gives a change of exactly 0 anyway.
    """
    valid = _valid_seasons(env)
    if len(valid) == 0:
        raise ValueError("no season has a complete environment row")
    if means.reindex(valid).isna().any():
        raise ValueError("league means missing for a season with an environment row")
    values = env.loc[valid, list(ENV)].to_numpy(dtype=np.float64)
    env_mean = values.mean(axis=0)
    env_sd = values.std(axis=0, ddof=0)
    env_sd = np.where(env_sd > 0, env_sd, 1.0)
    mean_sd = float(means.reindex(valid).std(ddof=0))
    mean_sd = mean_sd if mean_sd > 0 else 1.0
    return dict(zip(ENV, env_mean.tolist(), strict=True)), env_sd, mean_sd


def _league_change(
    m_s: FloatArray,
    m_t: FloatArray,
    env_s: FloatArray,
    env_t: FloatArray,
    env_sd: FloatArray,
    mean_sd: float,
) -> tuple[FloatArray, FloatArray]:
    """Return the standardised environment change ``dZ`` (n, 4) and the league distance ``D``.

    ``D`` is the root mean square of the five league changes: the four ``dZ`` and ``d / sd(m)``.
    """
    dz = (env_t - env_s) / env_sd
    d = m_t - m_s
    distance = np.sqrt((np.sum(dz**2, axis=1) + (d / mean_sd) ** 2) / (len(ENV) + 1))
    return dz, distance


def _terms(rate: FloatArray, m_s: FloatArray, m_t: FloatArray, dz: FloatArray) -> FloatArray:
    """Return the translation columns ``d, rel*d, dZ, rel*dZ`` (n, 10).

    Shared by the fit and by the hypothetical translation, so the two cannot drift apart.
    """
    rel = rate / m_s - 1.0
    d = m_t - m_s
    return np.column_stack([d, rel * d, dz, dz * rel[:, None]])


def _coef_vector(model: EraRegression) -> FloatArray:
    """Return the ten translation coefficients in the column order of :func:`_terms`."""
    return np.array(
        [
            model.shift,
            model.stretch,
            *(model.env_coef[k] for k in ENV),
            *(model.env_rel_coef[k] for k in ENV),
        ],
        dtype=np.float64,
    )


def _point(
    model: EraRegression, rate: FloatArray, m_s: FloatArray, m_t: FloatArray, dz: FloatArray
) -> FloatArray:
    """Return the translated rate ``max(0, rate + translation)`` for hypotheticals."""
    return _clipped(rate, _terms(rate, m_s, m_t, dz), _coef_vector(model))


def _clipped(rate: FloatArray, terms: FloatArray, coef: FloatArray) -> FloatArray:
    """Return ``max(0, rate + terms @ coef)``: the point estimate, never negative."""
    return np.asarray(np.maximum(0.0, rate + terms @ coef), dtype=np.float64)


def _minutes_term(min_s: FloatArray, min_t: FloatArray) -> FloatArray:
    """Return ``h = 1000/min_s + 1000/min_t``, the minutes term of the variance model."""
    return et.MINUTES_UNIT / min_s + et.MINUTES_UNIT / min_t


def _sigma(
    var_coef: Mapping[str, float],
    distance: FloatArray,
    min_s: FloatArray,
    min_t: FloatArray,
    point: FloatArray,
) -> FloatArray:
    """Return the predicted standard deviation ``sqrt(c0 + cD*D + ch*h + cp*point^2)``."""
    h = _minutes_term(min_s, min_t)
    var = (
        var_coef["const"]
        + var_coef["distance"] * distance
        + var_coef["inv_minutes"] * h
        + var_coef["rank_sq"] * point**2
    )
    return np.sqrt(var)


def _interval(
    model: EraRegression,
    point: FloatArray,
    distance: FloatArray,
    min_s: FloatArray,
    min_t: FloatArray,
) -> tuple[FloatArray, FloatArray]:
    """Return ``(lo, hi)``: the centre ``a + b*point`` moved by the learned quantiles.

    ``lo <= point <= hi`` always; ``lo`` is floored at 0.
    """
    sigma = _sigma(model.var_coef, distance, min_s, min_t, point)
    centre = model.intercept + model.slope * point
    lo = np.minimum(point, np.maximum(0.0, centre + model.q_lo * sigma))
    hi = np.maximum(point, centre + model.q_hi * sigma)
    return lo, hi


@dataclass(frozen=True)
class _Pairs:
    """Season pairs of training or held-out players, as arrays, with their league terms."""

    player_id: npt.NDArray[np.int64]
    season_s: npt.NDArray[Any]
    season_t: npt.NDArray[Any]
    era_s: npt.NDArray[np.int64]
    era_t: npt.NDArray[np.int64]
    rate_s: FloatArray
    rate_t: FloatArray
    min_s: FloatArray
    min_t: FloatArray
    m_s: FloatArray
    m_t: FloatArray
    dz: FloatArray
    distance: FloatArray
    terms: FloatArray
    first: FloatArray
    pace_ratio: FloatArray

    @property
    def weight(self) -> FloatArray:
        """Minute weight ``min_s * min_t / (min_s + min_t)`` of each pair."""
        return self.min_s * self.min_t / (self.min_s + self.min_t)

    @property
    def cross(self) -> npt.NDArray[np.bool_]:
        """True where the source and target seasons lie in different eras."""
        return np.asarray(self.era_s != self.era_t, dtype=np.bool_)


def _pair_frame(
    box: pd.DataFrame,
    stat: str,
    players: Collection[int],
    eras: Mapping[str, int],
    env: pd.DataFrame,
    *,
    both_directions: bool,
) -> pd.DataFrame:
    """Return the ordered season pairs of ``players`` with eras, restricted to valid seasons.

    ``both_directions`` adds each pair read backwards (training). Pairs need every environment
    feature in both seasons; the rest are dropped, not imputed.
    """
    pairs = et.player_pairs(et.rates(box, stat), players, eras=None)
    if both_directions:
        pairs = pd.concat([pairs, et._reversed_pairs(pairs)], ignore_index=True)
    seasons = set(pairs["season_s"]) | set(pairs["season_t"])
    missing = sorted(s for s in seasons if s not in eras)
    if missing:
        raise ValueError(f"seasons missing from eras mapping: {missing}")
    valid = _valid_seasons(env)
    keep = pairs["season_s"].isin(valid) & pairs["season_t"].isin(valid)
    pairs = pairs.loc[keep].copy()
    pairs["era_s"] = pairs["season_s"].map(eras).astype("int64")
    pairs["era_t"] = pairs["season_t"].map(eras).astype("int64")
    return pairs.reset_index(drop=True)


def _build(
    pairs: pd.DataFrame,
    box: pd.DataFrame,
    means: pd.Series,
    env: pd.DataFrame,
    env_sd: FloatArray,
    mean_sd: float,
) -> _Pairs:
    """Attach the league means, environment change, terms and player start years to ``pairs``."""
    ss = pairs["season_s"].to_numpy(dtype=object)
    tt = pairs["season_t"].to_numpy(dtype=object)
    rate_s = pairs["rate_s"].to_numpy(dtype=np.float64)
    m_s = means.reindex(ss).to_numpy(dtype=np.float64)
    m_t = means.reindex(tt).to_numpy(dtype=np.float64)
    env_values = env[list(ENV)]
    dz, distance = _league_change(
        m_s,
        m_t,
        env_values.reindex(ss).to_numpy(dtype=np.float64),
        env_values.reindex(tt).to_numpy(dtype=np.float64),
        env_sd,
        mean_sd,
    )
    first = box.groupby("player_id")["season"].min().map(season_start_year)
    pace = env["pace"]
    return _Pairs(
        player_id=pairs["player_id"].to_numpy(dtype=np.int64),
        season_s=ss,
        season_t=tt,
        era_s=pairs["era_s"].to_numpy(dtype=np.int64),
        era_t=pairs["era_t"].to_numpy(dtype=np.int64),
        rate_s=rate_s,
        rate_t=pairs["rate_t"].to_numpy(dtype=np.float64),
        min_s=pairs["min_s"].to_numpy(dtype=np.float64),
        min_t=pairs["min_t"].to_numpy(dtype=np.float64),
        m_s=m_s,
        m_t=m_t,
        dz=dz,
        distance=distance,
        terms=_terms(rate_s, m_s, m_t, dz),
        first=first.reindex(pairs["player_id"]).to_numpy(dtype=np.float64),
        pace_ratio=pace.reindex(tt).to_numpy(dtype=np.float64)
        / pace.reindex(ss).to_numpy(dtype=np.float64),
    )


def _design(p: _Pairs) -> FloatArray:
    """Return the fit matrix: translation terms, then the nuisance block (ageing, RTM)."""
    years_s = np.array([season_start_year(s) for s in p.season_s], dtype=np.float64)
    years_t = np.array([season_start_year(s) for s in p.season_t], dtype=np.float64)
    gap = (years_t - years_s) / 10.0
    age_sq = ((years_t - p.first) ** 2 - (years_s - p.first) ** 2) / 100.0
    rel = p.rate_s / p.m_s - 1.0
    nuisance = np.column_stack([gap, age_sq, rel, rel * np.abs(gap), rel * gap])
    return np.column_stack([p.terms, nuisance])


def _solve(x: FloatArray, y: FloatArray, w: FloatArray, rows: npt.NDArray[np.bool_]) -> FloatArray:
    """Return ridge coefficients for every lambda (rows: LAMBDAS, columns: design columns).

    One weighted Gram matrix serves all lambdas. Columns are scaled by their weighted RMS on
    ``rows``; a zero column gets scale 1. ``lambda = inf`` drops the environment columns.
    """
    xr, yr, wr = x[rows], y[rows], w[rows]
    sw = wr.sum()
    scale = np.sqrt((wr[:, None] * xr**2).sum(axis=0) / sw)
    scale = np.where(scale > 0, scale, 1.0)
    xs = xr / scale
    weighted = xs * wr[:, None]
    gram = weighted.T @ xs / sw
    rhs = weighted.T @ yr / sw
    coefs = np.zeros((len(LAMBDAS), _N_COLS), dtype=np.float64)
    for i, lam in enumerate(LAMBDAS):
        if math.isinf(lam):
            sub = gram[np.ix_(_NO_ENV, _NO_ENV)]
            coefs[i, _NO_ENV] = np.linalg.lstsq(sub, rhs[_NO_ENV], rcond=None)[0] / scale[_NO_ENV]
        else:
            sol = np.linalg.lstsq(gram + lam * np.diag(_PENALTY), rhs, rcond=None)[0]
            coefs[i] = sol / scale
    return coefs


def _folds(players: list[int], seed: int) -> dict[int, int]:
    """Assign players to ``N_FOLDS`` folds: a seeded permutation of the sorted ids, modulo 5."""
    rng = np.random.default_rng(seed)
    return dict(zip(players, (rng.permutation(len(players)) % N_FOLDS).tolist(), strict=True))


def _rank(
    refs: Mapping[str, et.Reference],
    season_s: npt.NDArray[Any],
    season_t: npt.NDArray[Any],
    rate_s: FloatArray,
    min_s: FloatArray,
) -> FloatArray:
    """Return the rank-matching prediction: the source mid-rank read off the target reference."""
    u = np.empty(len(rate_s), dtype=np.float64)
    for s in np.unique(season_s):
        m = season_s == s
        u[m] = _ref(refs, s).outsider_midrank(rate_s[m], min_s[m])
    out = np.empty(len(rate_s), dtype=np.float64)
    for t in np.unique(season_t):
        m = season_t == t
        out[m] = _ref(refs, t).quantile(u[m])
    return out


def _ref(refs: Mapping[str, et.Reference], season: object) -> et.Reference:
    """Return the training reference of ``season``; ValueError names the season if absent."""
    key = str(season)
    if key not in refs:
        raise ValueError(f"no training reference for season {key!r}")
    return refs[key]


def _cv_units(
    p: _Pairs, pred: FloatArray, rank: FloatArray, cross: npt.NDArray[np.bool_]
) -> pd.DataFrame:
    """Return the cross-era cross-validation units with their four predictions."""
    return pd.DataFrame(
        {
            "player_id": p.player_id[cross],
            "season_s": p.season_s[cross],
            "season_t": p.season_t[cross],
            "weight": p.weight[cross],
            "y": p.rate_t[cross],
            "pred_regression": pred[cross],
            "pred_rank": rank[cross],
            "pred_pace": (p.rate_s * p.pace_ratio)[cross],
            "pred_raw": p.rate_s[cross],
        },
        columns=CV_COLS,
    )


def fit_regression(
    box: pd.DataFrame,
    stat: str,
    train: Collection[int],
    env: pd.DataFrame,
    means: pd.Series,
    eras: Mapping[str, int],
    *,
    seed: int = SEED,
) -> tuple[EraRegression, pd.DataFrame, pd.DataFrame]:
    """Fit the translation for ``stat`` on training players, with lambda, interval and CV units.

    ``means`` is :func:`league_means` of the full box (held-out players included, decision D4);
    ``env`` is :func:`league_env`. Returns ``(model, cv, units)``: ``cv`` has one row per lambda
    (``lam, mse, rmse, n``, pooled over cross-era pairs scored with their target era hidden); and
    ``units`` holds the cross-era pairs scored at the chosen lambda. Raises ``ValueError`` when no
    cross-era training pair is usable.
    """
    players = sorted({int(pid) for pid in train})
    pairs = _pair_frame(box, stat, players, eras, env, both_directions=True)
    if pairs.empty:
        raise ValueError("no usable training pairs")
    env_mean, env_sd, mean_sd = _scale(env, means)
    p = _build(pairs, box, means, env, env_sd, mean_sd)
    if not p.cross.any():
        raise ValueError("no cross-era training pairs: nothing to choose lambda with")
    x = _design(p)
    y = p.rate_t - p.rate_s
    w = p.weight
    fold_of = _folds(players, seed)
    f = np.array([fold_of[int(pid)] for pid in p.player_id])
    cross = p.cross

    # R2: hide one era and one player fold at a time; score its cross-era pairs into that era.
    pred = np.full((len(LAMBDAS), len(w)), np.nan)
    for era in np.unique(p.era_t[cross]):
        for k in range(N_FOLDS):
            score = cross & (f == k) & (p.era_t == era)
            if not score.any():
                continue
            fit = (f != k) & (p.era_s != era) & (p.era_t != era)
            coefs = _solve(x, y, w, fit)
            for i in range(len(LAMBDAS)):
                pred[i, score] = _clipped(p.rate_s[score], p.terms[score], coefs[i, :_N_TERMS])
    mse = np.array(
        [
            np.sum(w[cross] * (pred[i, cross] - p.rate_t[cross]) ** 2) / w[cross].sum()
            for i in range(len(LAMBDAS))
        ]
    )
    best = int(np.flatnonzero(np.isclose(mse, mse.min(), rtol=1e-12, atol=0.0)).max())
    cv = pd.DataFrame(
        {
            "lam": LAMBDAS,
            "mse": mse,
            "rmse": np.sqrt(mse),
            "n": np.full(len(LAMBDAS), int(cross.sum())),
        }
    )

    rank = np.full(len(w), np.nan)
    refs_r = et.rates(box, stat)
    for k in range(N_FOLDS):
        rows = cross & (f == k)
        if not rows.any():
            continue
        refs = et.build_refs(refs_r, [pid for pid in players if fold_of[pid] != k])
        rank[rows] = _rank(refs, p.season_s[rows], p.season_t[rows], p.rate_s[rows], p.min_s[rows])
    units = _cv_units(p, pred[best], rank, cross)

    # R3: out-of-fold points on player folds only, then the centre and variance of the target.
    oof = np.empty(len(w))
    for k in range(N_FOLDS):
        rows = f == k
        coef = _solve(x, y, w, ~rows)[best, :_N_TERMS]
        oof[rows] = _clipped(p.rate_s[rows], p.terms[rows], coef)
    h = _minutes_term(p.min_s, p.min_t)
    a, b, c = et._fit_centre_and_variance(oof, p.rate_t, p.distance, h)
    var_coef = dict(zip(et.VAR_TERMS, c.tolist(), strict=True))
    sigma = _sigma(var_coef, p.distance, p.min_s, p.min_t, oof)
    resid = (p.rate_t - (a + b * oof)) / sigma
    q_lo, q_hi = np.quantile(resid[cross], et._Q_LEVELS)

    coef = _solve(x, y, w, np.ones(len(w), dtype=np.bool_))[best]
    model = EraRegression(
        stat=stat,
        shift=float(coef[0]),
        stretch=float(coef[1]),
        env_coef=dict(zip(ENV, coef[2:6].tolist(), strict=True)),
        env_rel_coef=dict(zip(ENV, coef[6:_N_TERMS].tolist(), strict=True)),
        nuisance=dict(zip(NUISANCE, coef[_N_TERMS:].tolist(), strict=True)),
        lam=LAMBDAS[best],
        env_mean=env_mean,
        env_sd=dict(zip(ENV, env_sd.tolist(), strict=True)),
        mean_sd=mean_sd,
        intercept=float(a),
        slope=float(b),
        var_coef=var_coef,
        q_lo=float(q_lo),
        q_hi=float(q_hi),
        n_pairs=len(w),
        n_cross=int(cross.sum()),
        n_players=int(np.unique(p.player_id).size),
        seed=seed,
    )
    return model, cv, units


def backtest_units(
    box: pd.DataFrame,
    stat: str,
    model: EraRegression,
    train: Collection[int],
    heldout: Collection[int],
    env: pd.DataFrame,
    means: pd.Series,
    eras: Mapping[str, int],
) -> pd.DataFrame:
    """Return forward cross-era pairs of held-out players with the model and its baselines.

    Each row is one season pair ``s < t`` with both seasons in valid environment rows and
    different eras. ``pred_regression`` and its ``lo``/``hi`` come from :func:`_point` and
    :func:`_interval`, the same functions :meth:`EraRegression.predict` uses. ``pred_rank``
    matches outsiders against the training references; ``pred_pace`` and ``pred_raw`` are the
    pace-only and raw carry-over baselines. Only ``train`` players enter the references.
    """
    if stat != model.stat:
        raise ValueError(f"model is for {model.stat!r}, not {stat!r}")
    train_ids = {int(pid) for pid in train}
    heldout_ids = {int(pid) for pid in heldout}
    overlap = train_ids & heldout_ids
    if overlap:
        raise ValueError(f"{len(overlap)} player(s) are both training and held-out")
    refs = et.build_refs(et.rates(box, stat), sorted(train_ids))
    pairs = _pair_frame(box, stat, sorted(heldout_ids), eras, env, both_directions=False)
    pairs = pairs.loc[pairs["era_s"] != pairs["era_t"]].reset_index(drop=True)
    if pairs.empty:
        return pd.DataFrame(columns=BACKTEST_COLS)
    p = _build(pairs, box, means, env, _sd_array(model.env_sd), model.mean_sd)
    point = _point(model, p.rate_s, p.m_s, p.m_t, p.dz)
    lo, hi = _interval(model, point, p.distance, p.min_s, p.min_t)
    return pd.DataFrame(
        {
            "stat": np.full(len(point), stat, dtype=object),
            "player_id": p.player_id,
            "season_s": p.season_s,
            "season_t": p.season_t,
            "min_s": p.min_s,
            "min_t": p.min_t,
            "weight": p.weight,
            "distance": p.distance,
            "y": p.rate_t,
            "pred_regression": point,
            "lo": lo,
            "hi": hi,
            "pred_rank": _rank(refs, p.season_s, p.season_t, p.rate_s, p.min_s),
            "pred_pace": p.rate_s * p.pace_ratio,
            "pred_raw": p.rate_s,
        },
        columns=BACKTEST_COLS,
    )
