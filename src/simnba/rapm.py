"""RAPM: regularised adjusted plus-minus from stints (Phase 3, M6 and T11).

Data tier: play-by-play + rotations (stints, 2007-08 onwards in this project's backfill).

Model. Every stint gives two offence rows, one per team on offence. For a row,
``y = 100 * pts_off / poss_off`` with weight ``poss_off``; a row with no possession for the
offence carries no weight and is dropped (rows and points are counted on the design and the fit).
The design is sparse with four blocks: +1 for each of the 5 offensive players (O columns), +1 for
each of the 5 defensive players (D columns), one offence-level column per season (1 on every row
of that season) and one ``home_off`` column per season (1 when the home team is on offence, in that
season's rows). Player columns are ridge-penalised; the season columns are not.

Why per-season terms. League scoring drifts between seasons (about 104.7 per 100 in 2007-08 to
112.5 in 2023-24). With one global intercept in a pooled fit, each season's level is absorbed by its
players: a late-era player looks better on O and worse on D by about the drift divided by 10, so
the O/D split is off by roughly 0.4-0.5 per 100 between eras. Season-level and season-home terms
absorb the drift. A level is not the league average: it is the predicted points per 100 for a
lineup whose player effects are all 0.

Signs. O-RAPM is the O coefficient. D-RAPM is minus the D coefficient, so positive means good
defence (fewer points allowed); net = O + D. A row is therefore predicted as
``level[season] + home[season] * is_home + sum O(offence) - sum D-RAPM(defence)``.

Solver. The penalised weighted normal equations ``(X'WX + lam * D) b = X'Wy`` are solved exactly
with a dense Cholesky factorisation (D is 1 on player columns, 0 on season columns). A system that
is not positive definite (for example a season with no rows) raises ValueError. In CV the fold's
``X'WX`` and ``X'Wy`` are formed once and refactorised per lambda.

Lambda is chosen by 5-fold GroupKFold by game (a game never straddles train and test) on the
held-out weighted MSE. The grid only brackets the choice: the fit reports whether the winner sits
at either end of it.

Seasons in ``config.HELDOUT_SEASONS`` (2024-25 onwards) are held out of every fit;
``validate_rapm`` refuses stints from a training season of the fit. A season that is not in
the fit (a held-out one) is predicted with the level and home terms of the most recent
training season; those rows are counted.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from sklearn.model_selection import GroupKFold

from simnba.config import HELDOUT_SEASONS, SEED, season_start_year

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

N_FOLDS = 5
# 13 log-spaced values; it only brackets the choice and the fit reports a hit on either end.
DEFAULT_LAMS: tuple[float, ...] = tuple(float(v) for v in np.logspace(1, 5, 13))
# Plan M6 reporting label for thin samples; shrinkage does the modelling, not this number.
LOW_INFO_POSS = 500.0
BAND_PERCENTILES = (2.5, 97.5)
_HOME = [f"home_p{k}" for k in range(1, 6)]
_AWAY = [f"away_p{k}" for k in range(1, 6)]
_REQUIRED = [
    "game_id",
    "stint",
    "season",
    "home_team_id",
    "away_team_id",
    *_HOME,
    *_AWAY,
    "home_pts",
    "away_pts",
    "home_poss",
    "away_poss",
]


@dataclass(frozen=True)
class RapmDesign:
    """Sparse RAPM design: ``x`` (csr), ``y``, weights ``w``, ``groups`` (game id per row)."""

    x: sparse.csr_matrix
    y: FloatArray
    w: FloatArray
    groups: npt.NDArray[Any]
    players: list[int]
    columns: list[str]
    seasons: tuple[str, ...]
    n_dropped_zero_poss: int
    pts_dropped_zero_poss: int

    @property
    def n_penalised(self) -> int:
        """Number of leading (player) columns the ridge penalty applies to."""
        return 2 * len(self.players)


@dataclass(frozen=True)
class RapmFit:
    """A fitted RAPM: per-player table plus the choices and counts needed to reproduce it.

    ``level`` and ``home`` map each training season to its offence-level and home-offence
    coefficients (unpenalised). ``level`` is the prediction for a lineup of all-zero player
    effects, not the league average.
    """

    table: pd.DataFrame
    level: dict[str, float]
    home: dict[str, float]
    lam: float
    lam_at_edge: bool
    cv_table: pd.DataFrame
    seasons: tuple[str, ...]
    seed: int
    n_rows: int
    n_dropped_zero_poss: int
    pts_dropped_zero_poss: int
    train_mean_margin: float


def _require(stints: pd.DataFrame) -> None:
    missing = [c for c in _REQUIRED if c not in stints.columns]
    if missing:
        raise ValueError(f"stints are missing columns {missing} (season is required)")


def _check_not_heldout(seasons: Sequence[str]) -> None:
    for season in seasons:
        if season in HELDOUT_SEASONS or season_start_year(season) >= min(
            season_start_year(s) for s in HELDOUT_SEASONS
        ):
            raise ValueError(f"season {season} is held-out and cannot be a training season")


def _offence_rows(stints: pd.DataFrame) -> pd.DataFrame:
    """Home-offence rows then away-offence rows: o1..o5, d1..d5, is_home, pts, poss, ids, season."""
    parts = []
    for off, dfn, is_home, pts, poss in (
        (_HOME, _AWAY, 1.0, "home_pts", "home_poss"),
        (_AWAY, _HOME, 0.0, "away_pts", "away_poss"),
    ):
        part = pd.DataFrame(
            stints[off].to_numpy(dtype="int64"), columns=[f"o{k}" for k in range(1, 6)]
        )
        for k, col in enumerate(dfn, start=1):
            part[f"d{k}"] = stints[col].to_numpy(dtype="int64")
        part["is_home"] = is_home
        part["pts"] = stints[pts].to_numpy(dtype="float64")
        part["poss"] = stints[poss].to_numpy(dtype="float64")
        part["game_id"] = stints["game_id"].to_numpy()
        part["season"] = stints["season"].astype(str).to_numpy()
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def rapm_design(stints: pd.DataFrame) -> RapmDesign:
    """Build the sparse RAPM design from a stint table (two offence rows per stint).

    Rows whose offence had no possession in the stint are dropped; their number and their points
    are returned on the design. Columns are ``O:<id>`` for every player (sorted by id), then
    ``D:<id>``, then ``level:<season>`` and ``home_off:<season>`` for every season in ``stints``
    (sorted). A season whose rows all have zero possessions keeps its (empty) columns, which the
    solver then rejects.
    """
    _require(stints)
    seasons = _seasons(stints)
    rows = _offence_rows(stints)
    zero = rows["poss"] <= 0
    n_dropped = int(zero.sum())
    pts_dropped = int(rows.loc[zero, "pts"].sum())
    rows = rows.loc[~zero].reset_index(drop=True)
    o_cols = [f"o{k}" for k in range(1, 6)]
    d_cols = [f"d{k}" for k in range(1, 6)]
    o_ids = rows[o_cols].to_numpy(dtype="int64")
    d_ids = rows[d_cols].to_numpy(dtype="int64")
    players = np.unique(np.concatenate([o_ids.ravel(), d_ids.ravel()]))
    n, p, n_s = len(rows), len(players), len(seasons)
    season_idx = np.searchsorted(np.array(seasons), rows["season"].to_numpy(dtype=str))
    row_idx = np.repeat(np.arange(n), 5)
    o_col = np.searchsorted(players, o_ids.ravel())
    d_col = p + np.searchsorted(players, d_ids.ravel())
    home_rows = np.flatnonzero(rows["is_home"].to_numpy() == 1.0)
    r = np.concatenate([row_idx, row_idx, np.arange(n), home_rows])
    c = np.concatenate([o_col, d_col, 2 * p + season_idx, 2 * p + n_s + season_idx[home_rows]])
    x = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(n, 2 * p + 2 * n_s), dtype="float64")
    ids = [int(v) for v in players]
    poss = rows["poss"].to_numpy(dtype="float64")
    return RapmDesign(
        x=x,
        y=100.0 * rows["pts"].to_numpy(dtype="float64") / poss,
        w=poss,
        groups=rows["game_id"].to_numpy(),
        players=ids,
        columns=[f"O:{i}" for i in ids]
        + [f"D:{i}" for i in ids]
        + [f"level:{s}" for s in seasons]
        + [f"home_off:{s}" for s in seasons],
        seasons=seasons,
        n_dropped_zero_poss=n_dropped,
        pts_dropped_zero_poss=pts_dropped,
    )


def _gram(x: sparse.csr_matrix, y: FloatArray, w: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Dense ``X'WX`` and ``X'Wy`` for a (sub)set of rows."""
    xw = sparse.diags(w) @ x
    return (x.T @ xw).toarray(), np.asarray(xw.T @ y).ravel()


def _solve(xtwx: FloatArray, xtwy: FloatArray, lam: float, n_penalised: int) -> FloatArray:
    """Solve ``(X'WX + lam * D) b = X'Wy`` exactly; D is 1 on the first ``n_penalised`` columns."""
    a = xtwx.copy()
    idx = np.arange(n_penalised)
    a[idx, idx] += lam
    try:
        factor = cho_factor(a, lower=True)
    except LinAlgError as exc:
        raise ValueError(
            "RAPM normal equations are not positive definite "
            "(a season with no rows, or a collinear unpenalised column)"
        ) from exc
    return np.asarray(cho_solve(factor, xtwy), dtype="float64")


def _cv_table(d: RapmDesign, lams: Sequence[float], seed: int) -> pd.DataFrame:
    folds = list(
        GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed).split(d.x, d.y, d.groups)
    )
    mse = np.empty((len(lams), len(folds)))
    for j, (tr, te) in enumerate(folds):
        xtwx, xtwy = _gram(d.x[tr], d.y[tr], d.w[tr])  # once per fold, refactorised per lambda
        for i, lam in enumerate(lams):
            coef = _solve(xtwx, xtwy, lam, d.n_penalised)
            err = d.y[te] - d.x[te] @ coef
            mse[i, j] = np.average(err**2, weights=d.w[te])
    return pd.DataFrame(
        {
            "lam": [float(v) for v in lams],
            "cv_mse": mse.mean(axis=1),
            "cv_se": mse.std(axis=1, ddof=1) / np.sqrt(len(folds)),
        }
    )


def _train_mean_margin(stints: pd.DataFrame) -> float:
    margin, pbar = _margins(stints)
    if len(pbar) == 0:
        raise ValueError("no stint has a possession; cannot compute the mean margin")
    return float(np.average(margin, weights=pbar))


def _margins(stints: pd.DataFrame) -> tuple[FloatArray, FloatArray]:
    """Stint margin per 100 possessions (home minus away) and its weight p-bar, for p-bar > 0."""
    pbar = (stints["home_poss"] + stints["away_poss"]).to_numpy(dtype="float64") / 2
    diff = (stints["home_pts"] - stints["away_pts"]).to_numpy(dtype="float64")
    keep = pbar > 0
    return 100.0 * diff[keep] / pbar[keep], pbar[keep]


def _seasons(stints: pd.DataFrame) -> tuple[str, ...]:
    return tuple(sorted(str(s) for s in stints["season"].unique()))


def fit_rapm(
    stints: pd.DataFrame, *, lams: Sequence[float] | None = None, seed: int = SEED
) -> RapmFit:
    """Fit ridge RAPM on ``stints`` (one or several seasons pooled; one column per player).

    Each season has its own unpenalised offence level and home-offence term (see module doc).

    Lambda comes from 5-fold GroupKFold by game over ``lams`` (default: 13 log-spaced values from
    1e1 to 1e5), scored by held-out weighted MSE; ``lam_at_edge`` says the winner is at an end of
    the grid. Raises ValueError for a held-out season (``config.HELDOUT_SEASONS``, 2024-25 onwards).
    """
    _require(stints)
    seasons = _seasons(stints)
    _check_not_heldout(seasons)
    grid = list(DEFAULT_LAMS if lams is None else lams)
    if not grid:
        raise ValueError("lams must not be empty")
    d = rapm_design(stints)
    cv = _cv_table(d, grid, seed)
    best = int(cv["cv_mse"].to_numpy().argmin())
    lam = float(cv["lam"].iloc[best])
    xtwx, xtwy = _gram(d.x, d.y, d.w)
    coef = _solve(xtwx, xtwy, lam, d.n_penalised)
    p = len(d.players)
    n_s = len(d.seasons)
    # X'w gives the weight of the rows each column is on court in: the possessions behind it.
    exposure = np.asarray(d.x.T @ d.w).ravel()
    poss_o, poss_d = exposure[:p], exposure[p : 2 * p]
    table = pd.DataFrame(
        {
            "player_id": d.players,
            "o_rapm": coef[:p],
            "d_rapm": -coef[p : 2 * p],
            "poss_o": poss_o,
            "poss_d": poss_d,
        }
    )
    table["net_rapm"] = table["o_rapm"] + table["d_rapm"]
    # Reporting label from the plan, not a model input.
    table["low_info"] = (table["poss_o"] + table["poss_d"]) / 2 < LOW_INFO_POSS
    table = table[["player_id", "o_rapm", "d_rapm", "net_rapm", "poss_o", "poss_d", "low_info"]]
    return RapmFit(
        table=table,
        level=dict(zip(d.seasons, (float(v) for v in coef[2 * p : 2 * p + n_s]), strict=True)),
        home=dict(zip(d.seasons, (float(v) for v in coef[2 * p + n_s :]), strict=True)),
        lam=lam,
        lam_at_edge=best in (0, len(grid) - 1),
        cv_table=cv,
        seasons=d.seasons,
        seed=seed,
        n_rows=len(d.y),
        n_dropped_zero_poss=d.n_dropped_zero_poss,
        pts_dropped_zero_poss=d.pts_dropped_zero_poss,
        train_mean_margin=_train_mean_margin(stints),
    )


def bootstrap_rapm_draws(
    stints: pd.DataFrame, fit: RapmFit, *, B: int = 100, seed: int = SEED
) -> tuple[FloatArray, FloatArray]:
    """Game-bootstrap draws of the offence and defence effects at ``fit.lam``.

    Returns two (B, n_players) matrices, columns in ``fit.table["player_id"]`` order. The
    defence matrix uses the sign of ``fit.table["d_rapm"]`` (positive = good). A player absent
    from a draw has no estimate in it (NaN, not 0). Games are resampled with replacement; a game
    drawn k times multiplies its rows' weights by k, the same objective as duplicating the rows.
    ``stints`` must be the table ``fit`` was made from.
    """
    _require(stints)
    d = rapm_design(stints)
    if d.players != [int(v) for v in fit.table["player_id"]]:
        raise ValueError("stints hold different players than the fit; pass the table it came from")
    p = len(d.players)
    games, game_idx = np.unique(d.groups, return_inverse=True)
    rng = np.random.default_rng(seed)
    o = np.full((B, p), np.nan)
    dd = np.full((B, p), np.nan)
    for b in range(B):
        counts = np.bincount(rng.integers(0, len(games), len(games)), minlength=len(games))
        w = d.w * counts[game_idx]
        xtwx, xtwy = _gram(d.x, d.y, w)
        coef = _solve(xtwx, xtwy, fit.lam, d.n_penalised)
        exposure = np.asarray(d.x.T @ w).ravel()
        o[b] = np.where(exposure[:p] > 0, coef[:p], np.nan)
        dd[b] = np.where(exposure[p : 2 * p] > 0, -coef[p : 2 * p], np.nan)
    return o, dd


def bootstrap_rapm(
    stints: pd.DataFrame, fit: RapmFit, *, B: int = 100, seed: int = SEED
) -> pd.DataFrame:
    """Percentile intervals (2.5, 97.5) per player from a game bootstrap at ``fit.lam``.

    These are percentile intervals of the shrunken ridge estimator, so they are centred on the
    shrunken estimate, not on the truth. On synthetic data with planted effects they covered
    about 93% of the true effects at B=100 (the estimate-on-truth slope was 0.86).

    The draws come from ``bootstrap_rapm_draws``; ``n_draws_present`` counts the draws in which
    a player has an estimate.
    """
    o, dd = bootstrap_rapm_draws(stints, fit, B=B, seed=seed)
    net = o + dd
    out = pd.DataFrame({"player_id": [int(v) for v in fit.table["player_id"]]})
    for name, draws in (("o", o), ("d", dd), ("net", net)):
        lo, hi = _nan_percentiles(draws)
        out[f"{name}_lo"], out[f"{name}_hi"] = lo, hi
    out["n_draws_present"] = np.isfinite(net).sum(axis=0).astype("int64")
    return out


def _nan_percentiles(draws: FloatArray) -> tuple[FloatArray, FloatArray]:
    lo = np.full(draws.shape[1], np.nan)
    hi = np.full(draws.shape[1], np.nan)
    present = np.isfinite(draws).any(axis=0)
    lo[present], hi[present] = np.nanpercentile(draws[:, present], BAND_PERCENTILES, axis=0)
    return lo, hi


def _season_terms(
    fit: RapmFit, stints: pd.DataFrame
) -> tuple[FloatArray, FloatArray, npt.NDArray[np.bool_]]:
    """Per-stint level and home terms; a season not in the fit uses the latest training season."""
    latest = max(fit.seasons, key=season_start_year)
    seasons = stints["season"].astype(str).to_numpy()
    fallback = ~np.isin(seasons, list(fit.level))
    keys = np.where(fallback, latest, seasons)
    level = np.array([fit.level[k] for k in keys], dtype="float64")
    home = np.array([fit.home[k] for k in keys], dtype="float64")
    return level, home, fallback


def _side_prediction(
    fit: RapmFit, stints: pd.DataFrame, off: list[str], dfn: list[str], is_home: float
) -> tuple[FloatArray, IntArray]:
    table = fit.table.set_index("player_id")
    o_ids = stints[off].to_numpy(dtype="int64")
    d_ids = stints[dfn].to_numpy(dtype="int64")
    o_val = table["o_rapm"].reindex(o_ids.ravel()).to_numpy().reshape(o_ids.shape)
    d_val = table["d_rapm"].reindex(d_ids.ravel()).to_numpy().reshape(d_ids.shape)
    unseen = np.isnan(o_val).sum(axis=1) + np.isnan(d_val).sum(axis=1)
    level, home, _ = _season_terms(fit, stints)
    pred = (
        level + home * is_home + np.nan_to_num(o_val).sum(axis=1) - np.nan_to_num(d_val).sum(axis=1)
    )
    return pred.astype("float64"), unseen.astype("int64")


def predict_offence(fit: RapmFit, stints: pd.DataFrame) -> pd.DataFrame:
    """Predicted points per 100 for both offence rows of every stint.

    Each stint uses its own season's level and home terms. A season the fit was not trained on
    uses the most recent training season's terms; ``season_fallback`` marks those rows.

    Columns: ``game_id, stint, offence`` (home or away), ``pred``, ``poss`` (the offence's
    possessions), ``n_unseen`` (players in the row the fit never saw; they contribute 0) and
    ``season_fallback``. No row is dropped, so rows with ``poss`` 0 are included.
    """
    _require(stints)
    fallback = _season_terms(fit, stints)[2]
    parts = []
    for name, off, dfn, is_home, poss in (
        ("home", _HOME, _AWAY, 1.0, "home_poss"),
        ("away", _AWAY, _HOME, 0.0, "away_poss"),
    ):
        pred, unseen = _side_prediction(fit, stints, off, dfn, is_home)
        parts.append(
            pd.DataFrame(
                {
                    "game_id": stints["game_id"].to_numpy(),
                    "stint": stints["stint"].to_numpy(),
                    "offence": name,
                    "pred": pred,
                    "poss": stints[poss].to_numpy(dtype="float64"),
                    "n_unseen": unseen,
                    "season_fallback": fallback,
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def _score(
    name: str,
    margin: FloatArray,
    pred: FloatArray,
    pbar: FloatArray,
    games: npt.NDArray[Any],
    model_sq: FloatArray | None,
) -> tuple[dict[str, Any], FloatArray]:
    sq = (margin - pred) ** 2
    rmse = float(np.sqrt(np.average(sq, weights=pbar)))
    row: dict[str, Any] = {
        "predictor": name,
        "rmse": rmse,
        "n_stints": len(margin),
        "n_games": len(np.unique(games)),
        "poss": float(pbar.sum()),
        "rmse_diff": np.nan,
        "se_diff": np.nan,
        "se_diff_iid": np.nan,
    }
    if model_sq is not None:
        # d_u = baseline sq. error - model sq. error for stint u, weighted by p-bar_u. The
        # weighted mean dbar = sum(p d) / sum(p) is the MSE difference; its score for stint u is
        # z_u = p_u (d_u - dbar). iid SE: sqrt(sum z_u^2) / sum(p). Game-clustered SE (CR1):
        # sqrt(G / (G - 1) * sum_g (sum_{u in g} z_u)^2) / sum(p), since stints of one game share
        # their lineups and opponents. The delta method turns an MSE SE into an RMSE SE:
        # d(rmse) = d(mse) / (rmse_base + rmse_model), as in usage_curve.validate_usage_curve.
        d = sq - model_sq
        d_mean = float(np.average(d, weights=pbar))
        z = pbar * (d - d_mean)
        by_game = np.bincount(np.unique(games, return_inverse=True)[1], weights=z)
        g = len(by_game)
        se_iid = float(np.sqrt(np.sum(z**2)) / np.sum(pbar))
        se_cluster = (
            float(np.sqrt(g / (g - 1) * np.sum(by_game**2)) / np.sum(pbar)) if g > 1 else np.nan
        )
        rmse_model = float(np.sqrt(np.average(model_sq, weights=pbar)))
        row["rmse_diff"] = rmse - rmse_model
        row["se_diff"] = se_cluster / (rmse + rmse_model)
        row["se_diff_iid"] = se_iid / (rmse + rmse_model)
    return row, sq


def validate_rapm(
    fit: RapmFit, heldout_stints: pd.DataFrame, team_prev_net: pd.DataFrame
) -> pd.DataFrame:
    """Held-out stint-margin RMSE of RAPM against two baselines (weighted by p-bar).

    Target: ``100 * (home_pts - away_pts) / p-bar`` with ``p-bar = (home_poss + away_poss) / 2``,
    for stints with p-bar > 0. Model: predicted home-offence minus away-offence rating. B1: the
    weighted mean training margin. B2: B1 plus ``net[home] - net[away]`` from ``team_prev_net``
    (columns ``team_id, net``, the previous season's net rating per 100; a team missing from it
    adds 0 and is counted; a duplicate ``team_id`` raises ValueError). Rows ``model, B1, B2``;
    ``rmse_diff`` is baseline RMSE minus model RMSE (positive favours RAPM) with its paired
    delta-method standard error ``se_diff``, clustered by game (CR1; the stints of a game are
    correlated). The per-stint score is p-bar times the centred squared-error difference, so
    the SE matches the p-bar-weighted RMSE; the independence SE is kept as ``se_diff_iid``.
    Held-out seasons use the latest training season's level and home terms; the model row's
    ``n_season_fallback`` counts those stints.
    Raises ValueError if a stint season is one the fit was trained on.
    """
    _require(heldout_stints)
    if team_prev_net["team_id"].duplicated().any():
        raise ValueError("team_prev_net has a duplicate team_id")
    shared = set(_seasons(heldout_stints)) & set(fit.seasons)
    if shared:
        raise ValueError(f"stints from training season(s) {sorted(shared)} cannot be validated")
    keep = ((heldout_stints["home_poss"] + heldout_stints["away_poss"]) > 0).to_numpy()
    stints = heldout_stints.loc[keep].reset_index(drop=True)
    margin, pbar = _margins(stints)
    games = stints["game_id"].to_numpy()
    home, home_unseen = _side_prediction(fit, stints, _HOME, _AWAY, 1.0)
    away, away_unseen = _side_prediction(fit, stints, _AWAY, _HOME, 0.0)
    net = team_prev_net.set_index("team_id")["net"]
    h_net = net.reindex(stints["home_team_id"].to_numpy())
    a_net = net.reindex(stints["away_team_id"].to_numpy())
    missing = h_net.isna().to_numpy() | a_net.isna().to_numpy()
    b1 = np.full(len(margin), fit.train_mean_margin)
    b2 = b1 + h_net.fillna(0.0).to_numpy() - a_net.fillna(0.0).to_numpy()
    model_row, model_sq = _score("model", margin, home - away, pbar, games, None)
    rows = [model_row]
    for name, pred in (("B1", b1), ("B2", b2)):
        rows.append(_score(name, margin, pred, pbar, games, model_sq)[0])
    out = pd.DataFrame(rows)
    seen = set(int(v) for v in fit.table["player_id"])
    used = np.concatenate([stints[c].to_numpy(dtype="int64") for c in _HOME + _AWAY])
    out["n_unseen_players"] = [len(set(used.tolist()) - seen), 0, 0]
    out["n_missing_team"] = [0, 0, int(missing.sum())]
    out["n_season_fallback"] = [int(_season_terms(fit, stints)[2].sum()), 0, 0]
    return out
