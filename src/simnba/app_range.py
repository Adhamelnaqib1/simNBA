"""Learned miss and learned shrink for the team ranges (M7, M8).

Projections run too far from the league average (M8): in the back-test, actual net moved 0.72 per
projected point. So the app learns one shrink factor k on training seasons and scales every
rating: rating' = league mean + k (rating - league mean). The miss (M7) is learned after that, on
the scaled values. The miss is how far the model itself misses, which the Phase 4 range left out:
on held-out teams it held the truth 37 of 60 times for net.

Pure functions on frames and arrays are first; the runner (``python -m simnba.app_range``)
back-tests the origins in parallel processes, applies the criterion gate, learns k, the miss and
the change miss, then checks the held-out seasons once. Learning code cannot read a held-out
season. Data tiers: play-by-play and rotation stints (``TIERS_RAPM``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from multiprocessing import get_context
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import ndtr

from simnba.app_model import AppRatings, fit_app_rapm, read_stints, season_range
from simnba.config import (
    HELDOUT_SEASONS,
    PBP_BACKFILL_FIRST_SEASON,
    PROCESSED_DIR,
    ROOT,
    SEED,
    season_start_year,
    season_str,
)
from simnba.phase3 import TIERS_RAPM
from simnba.phase4 import baseline_frames
from simnba.projection import (
    oncourt_shares,
    rating_noise_sd,
    team_ratings,
    validate_projection,
)
from simnba.report_util import git_commit

FloatArray = npt.NDArray[np.float64]

RATINGS = ("ortg", "drtg", "net")
LEVEL_RATINGS = ("ortg", "drtg")  # centred on the origin-season mean; net is not
Z95 = NormalDist().inv_cdf(0.975)  # two-sided 95% for the Wilson interval
RANGE_TOLERANCE = 1e-9  # root-finding width for the mixture ends
PAIR_COLUMNS = [
    "rating",
    "origin",
    "team_id",
    "season_a",
    "season_b",
    "de",
    "C",
    "noise_var",
    "draw_var",
    "scale",
]
HELDOUT_LOG = "heldout_log.jsonl"  # one line per held-out run, appended before the stage starts
FIRST_SEASON = PBP_BACKFILL_FIRST_SEASON  # the play-by-play tier's first season
LAST_LEARNING = "2023-24"
ORIGIN_FIRST = "2010-11"
ORIGIN_LAST = "2022-23"
FORWARD_FROM = "2013-14"  # the fourth origin: the first with earlier targets to learn from
MAX_WORKERS = 3
PHASE4_TOLERANCE = 1e-8
BOOT_B = 1000  # team-bootstrap replicates for the shrink interval
BOOT_SEED = 42
CRITERION_Z = Z95  # the shrink criterion: net squared error falls with z of at least this
_BLAS_THREAD_VARS = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)


@dataclass(frozen=True)
class Coverage:
    """Share of actual values inside their ranges, with a 95% Wilson interval."""

    hits: int
    n: int
    rate: float
    wilson_lo: float
    wilson_hi: float

    def to_dict(self) -> dict[str, Any]:
        """Plain values for JSON."""
        return {
            "hits": self.hits,
            "n": self.n,
            "rate": self.rate,
            "wilson_95": [self.wilson_lo, self.wilson_hi],
        }


@dataclass(frozen=True)
class TeamDraws:
    """Projected ratings of each team-season: the point estimate and every bootstrap draw.

    ``keys`` has season and team_id, one row per team-season. ``hat[r]`` is the point estimate
    (N,); ``draws[r]`` is N x B, the noise-free rating under each bootstrap draw.
    """

    keys: pd.DataFrame
    hat: dict[str, FloatArray]
    draws: dict[str, FloatArray]


@dataclass(frozen=True)
class ScaledRatings:
    """Ratings after the shrink (M8): everything a projection needs, with the league means.

    ``obar`` and ``dbar`` are the possession-weighted league means of the projected season at the
    point; ``draws_obar`` and ``draws_dbar`` are their draws. ``level`` is the scaled level.
    """

    factor: float
    table: pd.DataFrame
    level: float
    home: float
    draws_o: FloatArray
    draws_d: FloatArray
    obar: float
    dbar: float
    draws_obar: FloatArray
    draws_dbar: FloatArray


@dataclass(frozen=True)
class TargetData:
    """One held-out or back-test target season: its on-court shares and its actual ratings."""

    season: str
    shares: pd.DataFrame
    actual: pd.DataFrame


@dataclass(frozen=True)
class OriginFit:
    """The ratings fitted on the seasons up to ``origin``, with the noise and the targets."""

    origin: str
    app: AppRatings
    noise_sd: dict[str, float]
    targets: tuple[TargetData, ...]


@dataclass(frozen=True)
class Backtest:
    """Projection rows, their draws (aligned by row) and the on-court shares of their seasons."""

    rows: pd.DataFrame
    draws: dict[str, FloatArray]
    shares: pd.DataFrame


@dataclass(frozen=True)
class BacktestJob:
    """Everything one origin needs. Plain values, so it pickles to a worker process."""

    processed_dir: Path
    first: str
    origin: str
    targets: tuple[str, ...]
    lam: float
    B: int
    seed: int


def require_learning_seasons(seasons: Iterable[str]) -> None:
    """Raise if any season is held out. Learning may only read training seasons."""
    held = sorted({s for s in seasons if s in HELDOUT_SEASONS})
    if held:
        raise ValueError(f"learning must not read held-out seasons: {held}")


def _check_columns(shares: pd.DataFrame, table: pd.DataFrame) -> None:
    need_shares = (
        "season",
        "team_id",
        "player_id",
        "share_o",
        "share_d",
        "team_poss_o",
        "team_poss_d",
    )
    for name, frame, need in (
        ("shares", shares, need_shares),
        ("table", table, ("player_id", "o_rapm", "d_rapm")),
    ):
        missing = [c for c in need if c not in frame.columns]
        if missing:
            raise ValueError(f"{name} is missing required columns: {missing}")


def _check_draws(ratings: AppRatings) -> None:
    """The draws are B x players in table order; a column count that differs from the table
    would silently pair draws with the wrong players."""
    if ratings.draws_o.shape != ratings.draws_d.shape:
        raise ValueError(
            f"draws_o and draws_d must have the same shape, got {ratings.draws_o.shape} and "
            f"{ratings.draws_d.shape}"
        )
    n = len(ratings.table)
    if ratings.draws_o.ndim != 2 or ratings.draws_o.shape[1] != n:
        raise ValueError(
            f"the draws need one column per table player ({n}), got shape {ratings.draws_o.shape}"
        )


def _point_maps(table: pd.DataFrame) -> tuple[dict[int, float], dict[int, float]]:
    point_o = {int(i): float(v) for i, v in zip(table["player_id"], table["o_rapm"], strict=True)}
    point_d = {int(i): float(v) for i, v in zip(table["player_id"], table["d_rapm"], strict=True)}
    return point_o, point_d


def _player_effects(
    players: Sequence[int],
    point: Mapping[int, float],
    draws: FloatArray,
    draw_players: Sequence[int],
) -> FloatArray:
    """B x len(players) effects. As in project_teams: unseen players 0, NaN draws the point."""
    col = {int(p): j for j, p in enumerate(draw_players)}
    out = np.zeros((draws.shape[0], len(players)))
    for k, p in enumerate(players):
        if p not in point:
            continue
        out[:, k] = point[p]
        if p in col:
            d = draws[:, col[p]]
            out[:, k] = np.where(np.isnan(d), point[p], d)
    return out


def _season_means(team_sum: FloatArray, w: FloatArray, season: npt.NDArray[Any]) -> FloatArray:
    """Possession-weighted mean of each draw's team sums, within each season, for every team."""
    out = np.zeros_like(team_sum)
    for s in np.unique(season):
        cols = season == s
        out[:, cols] = (team_sum[:, cols] @ w[cols] / w[cols].sum())[:, None]
    return out


@dataclass(frozen=True)
class _TeamMatrices:
    index: pd.Index
    players: list[int]
    so: FloatArray
    sd: FloatArray
    w_o: FloatArray
    w_d: FloatArray
    season: npt.NDArray[Any]


def _team_matrices(shares: pd.DataFrame) -> _TeamMatrices:
    keys = ["season", "team_id"]
    sh_o = shares.pivot_table(index=keys, columns="player_id", values="share_o", fill_value=0.0)
    sh_d = shares.pivot_table(index=keys, columns="player_id", values="share_d", fill_value=0.0)
    tp = shares.drop_duplicates(keys).set_index(keys).loc[sh_o.index]
    return _TeamMatrices(
        index=sh_o.index,
        players=[int(str(p)) for p in sh_o.columns],
        so=sh_o.to_numpy(dtype="float64"),
        sd=sh_d.to_numpy(dtype="float64"),
        w_o=tp["team_poss_o"].to_numpy(dtype="float64"),
        w_d=tp["team_poss_d"].to_numpy(dtype="float64"),
        season=sh_o.index.get_level_values("season").to_numpy(),
    )


def team_draws(
    shares: pd.DataFrame,
    table: pd.DataFrame,
    level: float,
    home: float,
    draws_o: FloatArray,
    draws_d: FloatArray,
    draw_players: Sequence[int],
) -> TeamDraws:
    """Noise-free projected ratings per team-season under the point estimate and each draw.

    The algebra is the one ``project_teams`` uses (same league-average opponent, same unseen and
    NaN rules); only the noise is left out, because the draws themselves are needed to measure
    their variance. A test holds the point estimates and zero-noise percentiles equal to
    ``project_teams``.
    """
    _check_columns(shares, table)
    m = _team_matrices(shares)
    point_o, point_d = _point_maps(table)
    eff_o = _player_effects(m.players, point_o, draws_o, draw_players)
    eff_d = _player_effects(m.players, point_d, draws_d, draw_players)
    base = level + home / 2.0

    def ratings(o_eff: FloatArray, d_eff: FloatArray) -> dict[str, FloatArray]:
        o_t, d_t = o_eff @ m.so.T, d_eff @ m.sd.T  # rows: draws, columns: teams
        ortg = base + o_t - _season_means(d_t, m.w_d, m.season)
        drtg = base + _season_means(o_t, m.w_o, m.season) - d_t
        return {"ortg": ortg, "drtg": drtg, "net": ortg - drtg}

    point_row_o = np.array([[point_o.get(p, 0.0) for p in m.players]])
    point_row_d = np.array([[point_d.get(p, 0.0) for p in m.players]])
    hat = {r: v[0] for r, v in ratings(point_row_o, point_row_d).items()}
    sims = {r: v.T for r, v in ratings(eff_o, eff_d).items()}
    return TeamDraws(keys=m.index.to_frame(index=False), hat=hat, draws=sims)


def scale_ratings(
    ratings: AppRatings, season: str, shares: pd.DataFrame, factor: float
) -> ScaledRatings:
    """Apply the shrink k to the ratings for one projected season (M8).

    Offence and defence ratings and their draws are multiplied by k, and so are the league means
    Obar and Dbar (point and draws). The level moves by (1 - k)(Obar - Dbar) with the point means,
    so ``level + home/2 + Obar - Dbar`` is the league mean and rating' = league mean +
    k (rating - league mean). Unrated players stay at 0. ``shares`` must hold one season, the one
    being projected; ``season`` names the rating season whose level applies.
    """
    if not (np.isfinite(factor) and factor > 0):
        raise ValueError(f"shrink factor must be positive and finite, got {factor}")
    if season not in ratings.level:
        raise ValueError(f"no fitted level for season {season}")
    if shares["season"].nunique() != 1:
        raise ValueError("scale_ratings takes the shares of one projected season")
    _check_draws(ratings)
    _check_columns(shares, ratings.table)
    m = _team_matrices(shares)
    point_o, point_d = _point_maps(ratings.table)
    draw_players = [int(p) for p in ratings.table["player_id"]]
    o_t = np.array([point_o.get(p, 0.0) for p in m.players]) @ m.so.T
    d_t = np.array([point_d.get(p, 0.0) for p in m.players]) @ m.sd.T
    obar = float(o_t @ m.w_o / m.w_o.sum())
    dbar = float(d_t @ m.w_d / m.w_d.sum())
    eff_o = _player_effects(m.players, point_o, ratings.draws_o, draw_players)
    eff_d = _player_effects(m.players, point_d, ratings.draws_d, draw_players)
    obar_draws = (eff_o @ m.so.T) @ m.w_o / m.w_o.sum()
    dbar_draws = (eff_d @ m.sd.T) @ m.w_d / m.w_d.sum()
    table = ratings.table.copy()
    for col in ("o_rapm", "d_rapm", "net_rapm"):
        table[col] = table[col] * factor
    return ScaledRatings(
        factor=float(factor),
        table=table,
        level=float(ratings.level[season] + (1.0 - factor) * (obar - dbar)),
        home=float(ratings.home[season]),
        draws_o=ratings.draws_o * factor,
        draws_d=ratings.draws_d * factor,
        obar=float(factor * obar),
        dbar=float(factor * dbar),
        draws_obar=factor * obar_draws,
        draws_dbar=factor * dbar_draws,
    )


def backtest_rows(
    origin: str,
    season: str,
    projection: TeamDraws,
    actual: pd.DataFrame,
    noise_sd: Mapping[str, float],
) -> tuple[pd.DataFrame, dict[str, FloatArray]]:
    """One row per team of a target season: projected, actual, draw and noise variances.

    ``draw_var`` is the sample variance (ddof 1) of the noise-free draws, computed directly from
    them. ``noise_var`` is the game-noise variance from ``rating_noise_sd``. The returned draws
    are aligned with the rows. Every team must have an actual rating.
    """
    keys = projection.keys[["season", "team_id"]].reset_index(drop=True)
    act = actual.set_index(["season", "team_id"])[list(RATINGS)]
    aligned = act.reindex(pd.MultiIndex.from_frame(keys))
    if aligned.isna().to_numpy().any():
        raise ValueError(f"a team of {season} has no actual rating; cannot back-test it")
    rows = pd.DataFrame(
        {
            "origin": origin,
            "season": keys["season"].to_numpy(),
            "team_id": keys["team_id"].to_numpy(),
        }
    )
    for r in RATINGS:
        rows[f"proj_{r}"] = projection.hat[r]
        rows[f"actual_{r}"] = aligned[r].to_numpy(dtype="float64")
        rows[f"draw_var_{r}"] = np.var(projection.draws[r], axis=1, ddof=1)
        rows[f"noise_var_{r}"] = float(noise_sd[r]) ** 2
    return rows, {r: projection.draws[r] for r in RATINGS}


def _group_size(rows: pd.DataFrame) -> FloatArray:
    """Teams in each row's origin-season group (the origin and the target season)."""
    return rows.groupby(["origin", "season"])["team_id"].transform("size").to_numpy(dtype="float64")


def _nf(n: float) -> float:
    """n / (n - 1): the variance correction of centred squared errors."""
    if n < 2:
        raise ValueError("origin-season groups need at least two teams for the centred errors")
    return float(n) / float(n - 1)


def centre_errors(rows: pd.DataFrame) -> pd.DataFrame:
    """Add ``e_<r>`` = actual minus projected. ortg and drtg are minus their origin-season mean."""
    out = rows.copy()
    for r in RATINGS:
        err = out[f"actual_{r}"] - out[f"proj_{r}"]
        if r in LEVEL_RATINGS:
            err = err - err.groupby([out["origin"], out["season"]]).transform("mean")
        out[f"e_{r}"] = err
    return out


def team_miss(rows: pd.DataFrame) -> dict[str, float]:
    """Learned miss sd per rating: sqrt(max(0, mean(c e^2 - draw_var - noise_var))).

    ``c`` is n / (n - 1) for the centred ortg and drtg errors (n = the origin-season group size)
    and 1 for net. ``rows`` must carry the errors from ``centre_errors``.
    """
    size = _group_size(rows)
    out: dict[str, float] = {}
    for r in RATINGS:
        c = np.array([_nf(n) for n in size]) if r in LEVEL_RATINGS else np.ones_like(size)
        excess = c * rows[f"e_{r}"].to_numpy(dtype="float64") ** 2
        excess = excess - rows[f"draw_var_{r}"].to_numpy(dtype="float64")
        excess = excess - rows[f"noise_var_{r}"].to_numpy(dtype="float64")
        out[r] = float(np.sqrt(max(0.0, float(excess.mean()))))
    return out


def _pair_positions(rows: pd.DataFrame) -> Iterator[tuple[str, int, int, int]]:
    """(origin, team_id, row of the earlier season, row of the later season) for each team."""
    seasons = [str(s) for s in rows["season"]]
    groups: dict[tuple[str, int], list[int]] = {}
    for i, (origin, team) in enumerate(zip(rows["origin"], rows["team_id"], strict=True)):
        groups.setdefault((str(origin), int(team)), []).append(i)
    for (origin, team), idx in groups.items():
        if len(idx) < 2:
            continue
        if len(idx) > 2:
            raise ValueError(f"team {team} has {len(idx)} rows in origin {origin}; expected 2")
        a, b = sorted(idx, key=lambda i: seasons[i])
        if seasons[a] == seasons[b]:
            raise ValueError(f"team {team} has two rows for one season in origin {origin}")
        yield origin, team, a, b


def change_pairs(
    rows: pd.DataFrame, shares: pd.DataFrame, draws: Mapping[str, FloatArray]
) -> pd.DataFrame:
    """Paired changes of error between two target seasons of one team, per rating.

    ``de`` is e(later) minus e(earlier). ``C`` is the sum over players of the squared change in
    their share (share_o for ortg, share_d for drtg, the mean of the two for net). ``noise_var``
    is the sum of the two seasons' noise variances. ``draw_var`` is the variance over the draws of
    the paired projected change (later minus earlier, same draw). ``scale`` is n / (n - 1) for ortg
    and drtg, averaged over the two seasons' groups, and 1 for net. ``rows`` and ``draws`` are in
    the same order. A team with one target season gives no pair.
    """
    sh = shares[["season", "team_id", "player_id", "share_o", "share_d"]].copy()
    sh["net"] = (sh["share_o"] + sh["share_d"]) / 2.0
    share_col = {"ortg": "share_o", "drtg": "share_d", "net": "net"}
    frame = rows.reset_index(drop=True)
    seasons = [str(s) for s in frame["season"]]
    size = _group_size(frame)
    parts: list[dict[str, Any]] = []
    for r in RATINGS:
        wide = sh.pivot_table(
            index=["season", "team_id"],
            columns="player_id",
            values=share_col[r],
            fill_value=0.0,
        )
        pos = {key: i for i, key in enumerate(wide.index)}
        x = wide.to_numpy(dtype="float64")
        err = frame[f"e_{r}"].to_numpy(dtype="float64")
        nv = frame[f"noise_var_{r}"].to_numpy(dtype="float64")
        dr = draws[r]
        for origin, team, a, b in _pair_positions(frame):
            key_a, key_b = (seasons[a], team), (seasons[b], team)
            if key_a not in pos or key_b not in pos:
                raise ValueError(f"shares missing for team {team} in {key_a} or {key_b}")
            share_change = x[pos[key_b]] - x[pos[key_a]]
            scale = (_nf(size[a]) + _nf(size[b])) / 2.0 if r in LEVEL_RATINGS else 1.0
            parts.append(
                {
                    "rating": r,
                    "origin": origin,
                    "team_id": team,
                    "season_a": seasons[a],
                    "season_b": seasons[b],
                    "de": float(err[b] - err[a]),
                    "C": float((share_change**2).sum()),
                    "noise_var": float(nv[a] + nv[b]),
                    "draw_var": float(np.var(dr[b] - dr[a], ddof=1)),
                    "scale": float(scale),
                }
            )
    return pd.DataFrame(parts, columns=PAIR_COLUMNS)


def change_miss(pairs: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per rating: OLS of scale * de^2 - noise_var - draw_var on [1, C]; sd = sqrt(max(0, slope)).

    ``se_slope`` is the team-clustered (sandwich) standard error of the slope. The intercept is
    reported; the tool ranges do not use it (M7).
    """
    if pairs.empty:
        raise ValueError("no pairs to learn the change miss from")
    out: dict[str, dict[str, float]] = {}
    for r, sub in pairs.groupby("rating"):
        de = sub["de"].to_numpy(dtype="float64")
        y = sub["scale"].to_numpy(dtype="float64") * de**2
        y = y - sub["noise_var"].to_numpy(dtype="float64")
        y = y - sub["draw_var"].to_numpy(dtype="float64")
        c = sub["C"].to_numpy(dtype="float64")
        x = np.column_stack([np.ones_like(c), c])
        bread = np.linalg.inv(x.T @ x)
        beta = bread @ x.T @ y
        resid = y - x @ beta
        meat = np.zeros((2, 2))
        teams = sub["team_id"].to_numpy()
        for t in np.unique(teams):
            m = teams == t
            score = x[m].T @ resid[m]
            meat += np.outer(score, score)
        var = bread @ meat @ bread
        out[str(r)] = {
            "slope": float(beta[1]),
            "intercept": float(beta[0]),
            "sd": float(np.sqrt(max(0.0, float(beta[1])))),
            "se_slope": float(np.sqrt(var[1, 1])),
        }
    return out


def mixture_ends(means: FloatArray, sd: FloatArray) -> tuple[FloatArray, FloatArray]:
    """2.5 and 97.5 percentiles of the equal mixture over draws b of N(means[i, b], sd[i]^2).

    Solved row by row by bisection to ``RANGE_TOLERANCE``. A row with sd 0 gets the plain 2.5 and
    97.5 percentiles of its draws (linear interpolation, as numpy).
    """
    m = np.atleast_2d(np.asarray(means, dtype="float64"))
    s = np.asarray(sd, dtype="float64").reshape(-1)
    if m.shape[0] != s.shape[0]:
        raise ValueError("one sd per row of means is needed")
    if not np.all(np.isfinite(m)):
        raise ValueError("draw means must be finite")
    if np.any(s < 0):
        raise ValueError("sd must not be negative")
    lo = np.empty(s.shape[0])
    hi = np.empty(s.shape[0])
    zero = s == 0
    for i in np.flatnonzero(zero):
        lo[i], hi[i] = np.percentile(m[i], [2.5, 97.5])
    if np.any(~zero):
        lo[~zero] = _mixture_quantile(m[~zero], s[~zero], 0.025)
        hi[~zero] = _mixture_quantile(m[~zero], s[~zero], 0.975)
    return lo, hi


def _mixture_quantile(m: FloatArray, s: FloatArray, p: float) -> FloatArray:
    lo = m.min(axis=1) - 40.0 * s
    hi = m.max(axis=1) + 40.0 * s
    steps = int(np.ceil(np.log2(float((hi - lo).max()) / RANGE_TOLERANCE))) + 1
    for _ in range(steps):
        mid = (lo + hi) / 2.0
        cdf = ndtr((mid[:, None] - m) / s[:, None]).mean(axis=1)
        below = cdf < p
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return (lo + hi) / 2.0


def range_ends(means: FloatArray, sd: float) -> tuple[float, float]:
    """2.5 and 97.5 percentiles of the equal mixture of N(mean_b, sd^2) over one team's draws."""
    lo, hi = mixture_ends(np.asarray(means, dtype="float64").reshape(1, -1), np.array([sd]))
    return float(lo[0]), float(hi[0])


def wilson(hits: int, n: int) -> tuple[float, float]:
    """Wilson 95% interval for a proportion."""
    p = hits / n
    z2 = Z95 * Z95
    denom = 1.0 + z2 / n
    centre = (p + z2 / (2.0 * n)) / denom
    half = Z95 * np.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / denom
    return float(centre - half), float(centre + half)


def coverage(actual: FloatArray, lo: FloatArray, hi: FloatArray) -> Coverage:
    """How often the ends hold the actual value (inclusive), with a Wilson interval."""
    a = np.asarray(actual, dtype="float64")
    n = int(a.size)
    if n == 0:
        raise ValueError("coverage needs at least one value")
    hits = int(np.sum((a >= lo) & (a <= hi)))
    w_lo, w_hi = wilson(hits, n)
    return Coverage(hits=hits, n=n, rate=hits / n, wilson_lo=w_lo, wilson_hi=w_hi)


def level_ends(
    rows: pd.DataFrame, draws: Mapping[str, FloatArray], rating: str, miss_sd: float
) -> tuple[FloatArray, FloatArray]:
    """Ranges on the error scale for one rating: draw deviations with sd sqrt(noise^2 + miss^2)."""
    dev = draws[rating] - rows[f"proj_{rating}"].to_numpy(dtype="float64")[:, None]
    sd = np.sqrt(rows[f"noise_var_{rating}"].to_numpy(dtype="float64") + miss_sd**2)
    return mixture_ends(dev, sd)


def change_band_means(
    rows: pd.DataFrame, draws: Mapping[str, FloatArray], pairs: pd.DataFrame, rating: str
) -> FloatArray:
    """Paired change draws around the point change: (later - earlier) of each draw's deviation.

    One row per pair of ``pairs`` with that rating, in its order; the same draw index is used for
    both seasons, so the change keeps the draws' correlation.
    """
    index = {
        (str(o), str(s), int(t)): i
        for i, (o, s, t) in enumerate(
            zip(rows["origin"], rows["season"], rows["team_id"], strict=True)
        )
    }
    sub = pairs[pairs["rating"] == rating]
    dev = draws[rating] - rows[f"proj_{rating}"].to_numpy(dtype="float64")[:, None]
    a = [
        index[(str(o), str(s), int(t))]
        for o, s, t in zip(sub["origin"], sub["season_a"], sub["team_id"], strict=True)
    ]
    b = [
        index[(str(o), str(s), int(t))]
        for o, s, t in zip(sub["origin"], sub["season_b"], sub["team_id"], strict=True)
    ]
    return np.asarray(dev[b] - dev[a], dtype=np.float64)


def held_change_block(
    rows: pd.DataFrame,
    draws: Mapping[str, FloatArray],
    pairs: pd.DataFrame,
    change: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Coverage of the changes of error, per rating, under three ranges.

    ``before_no_miss``: sd^2 = noise_a + noise_b. ``after_slope``: the range the tools show,
    sd^2 = noise_a + noise_b + max(0, slope) C. ``after_intercept``: also the intercept, for a
    season change in which a year passes. Each draws the paired change of the draws around the
    point change. A negative variance is an error, not a clipped zero.
    """
    out: dict[str, Any] = {}
    present = set(pairs["rating"])
    for r in (x for x in RATINGS if x in present):
        sub = pairs[pairs["rating"] == r]
        de = sub["de"].to_numpy(dtype="float64")
        means = change_band_means(rows, draws, pairs, r)
        nv = sub["noise_var"].to_numpy(dtype="float64")
        c = sub["C"].to_numpy(dtype="float64")
        fit = change[r]
        sd2 = float(fit["sd"]) ** 2
        variances = {
            "before_no_miss": nv,
            "after_slope": nv + sd2 * c,
            "after_intercept": nv + float(fit["intercept"]) + sd2 * c,
        }
        block: dict[str, Any] = {"n": int(len(sub))}
        for name, var in variances.items():
            if np.any(var < 0):
                raise ValueError(
                    f"negative variance for the {r} change band ({name}): the intercept plus "
                    "the noise is below zero"
                )
            lo, hi = mixture_ends(means, np.sqrt(var))
            block[name] = coverage(de, lo, hi).to_dict()
        out[r] = block
    return out


def learn_shrink(rows: pd.DataFrame) -> dict[str, Any]:
    """The shrink factor k (M8): sum(a p) / sum(p^2) on net, centred on each origin-season mean.

    ``a`` and ``p`` are the actual and projected net minus their own origin-season means (the
    groups are the origin and the target season). The 95% interval and the standard error come
    from a bootstrap over teams (``BOOT_B`` replicates, seed ``BOOT_SEED``). ``rows`` must be the
    unscaled back-test rows of training seasons.
    """
    group = ["origin", "season"]
    a = rows["actual_net"] - rows.groupby(group)["actual_net"].transform("mean")
    p = rows["proj_net"] - rows.groupby(group)["proj_net"].transform("mean")
    teams, inv = np.unique(rows["team_id"].to_numpy(), return_inverse=True)
    s_ap = np.bincount(inv, weights=(a * p).to_numpy(dtype="float64"), minlength=len(teams))
    s_pp = np.bincount(inv, weights=(p * p).to_numpy(dtype="float64"), minlength=len(teams))
    if s_pp.sum() <= 0:
        raise ValueError("no spread in the projected net; the shrink cannot be learned")
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(teams), size=(BOOT_B, len(teams)))
    kept = s_pp[idx].sum(axis=1) > 0  # a replicate with no spread in net has no factor: dropped
    sample = idx[kept]
    boot = s_ap[sample].sum(axis=1) / s_pp[sample].sum(axis=1)
    if boot.size < 2:
        raise ValueError(
            "too few bootstrap replicates with spread; the shrink interval is undefined"
        )
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {
        "factor": float(s_ap.sum() / s_pp.sum()),
        "lo": float(lo),
        "hi": float(hi),
        "se": float(np.std(boot, ddof=1)),
        "n": int(len(rows)),
        "teams": int(len(teams)),
        "boot_dropped": int(BOOT_B - boot.size),
        "boot_B": BOOT_B,
        "boot_seed": BOOT_SEED,
    }


def backtest_targets(origin: str, last: str) -> tuple[str, ...]:
    """The two seasons after ``origin`` that exist up to ``last``."""
    start, end = season_start_year(origin), season_start_year(last)
    return tuple(season_str(y) for y in (start + 1, start + 2) if y <= end)


def fit_origin(
    processed_dir: Path,
    first: str,
    origin: str,
    targets: Sequence[str],
    lam: float,
    B: int,
    seed: int,
) -> OriginFit:
    """Fit the ratings on ``first``..``origin`` and read the shares and actuals of ``targets``.

    No held-out guard here: the held-out stage calls it directly. Back-tests go through
    ``backtest_origin``, which refuses held-out seasons.
    """
    train_seasons = season_range(first, origin)
    stints = {s: read_stints(processed_dir, s) for s in [*train_seasons, *targets]}
    train = pd.concat([stints[s] for s in train_seasons], ignore_index=True)
    app = fit_app_rapm(train, lam, B=B, seed=seed)
    noise = rating_noise_sd(train)
    tds = tuple(
        TargetData(season=t, shares=oncourt_shares(stints[t]), actual=team_ratings(stints[t]))
        for t in targets
    )
    return OriginFit(origin=origin, app=app, noise_sd=noise, targets=tds)


def backtest_origin(job: BacktestJob) -> OriginFit:
    """Back-test one origin. Refuses a held-out season before it reads any file."""
    require_learning_seasons([*season_range(job.first, job.origin), *job.targets])
    return fit_origin(
        job.processed_dir, job.first, job.origin, job.targets, job.lam, job.B, job.seed
    )


def project_target(fit: OriginFit, target: TargetData, factor: float) -> Backtest:
    """Project one target season from the ratings of its origin, scaled by ``factor``.

    ``factor`` 1.0 is the unscaled projection; it is bit for bit the projection with no shrink.
    """
    scaled = scale_ratings(fit.app, fit.origin, target.shares, factor)
    players = [int(p) for p in scaled.table["player_id"]]
    proj = team_draws(
        target.shares,
        scaled.table,
        scaled.level,
        scaled.home,
        scaled.draws_o,
        scaled.draws_d,
        players,
    )
    rows, draws = backtest_rows(fit.origin, target.season, proj, target.actual, fit.noise_sd)
    return Backtest(rows, draws, target.shares)


def project_all(fits: Sequence[OriginFit], factor: float) -> Backtest:
    """Every origin's targets, projected at one factor, in origin then target order."""
    parts = [project_target(f, t, factor) for f in fits for t in f.targets]
    rows = pd.concat([p.rows for p in parts], ignore_index=True)
    draws = {r: np.concatenate([p.draws[r] for p in parts]) for r in RATINGS}
    shares = pd.concat([p.shares for p in parts], ignore_index=True).drop_duplicates(
        ["season", "team_id", "player_id"], ignore_index=True
    )
    return Backtest(rows, draws, shares)


def _subset(bt: Backtest, mask: npt.ArrayLike) -> Backtest:
    keep = np.asarray(mask, dtype=bool)
    return Backtest(
        bt.rows[keep].reset_index(drop=True),
        {r: bt.draws[r][keep] for r in RATINGS},
        bt.shares,
    )


def _criterion(
    d_net: FloatArray,
    teams: npt.NDArray[Any],
    ortg0: FloatArray,
    ortg1: FloatArray,
    drtg0: FloatArray,
    drtg1: FloatArray,
    net0: FloatArray,
    net1: FloatArray,
) -> dict[str, Any]:
    """The shrink criterion (M8): net squared error falls with z >= 1.96 (team-clustered SE), and
    ortg and drtg rmse are not higher. ``d_net`` is unscaled minus scaled squared net error."""
    n = int(d_net.size)
    mean = float(d_net.mean())
    dev = d_net - mean
    sums = np.bincount(np.unique(teams, return_inverse=True)[1], weights=dev)
    se = float(np.sqrt((sums**2).sum()) / n)
    z = mean / se if se > 0 else float("nan")
    rmse = {
        "net_rmse_unscaled": float(np.sqrt(np.mean(net0**2))),
        "net_rmse_scaled": float(np.sqrt(np.mean(net1**2))),
        "ortg_rmse_unscaled": float(np.sqrt(np.mean(ortg0**2))),
        "ortg_rmse_scaled": float(np.sqrt(np.mean(ortg1**2))),
        "drtg_rmse_unscaled": float(np.sqrt(np.mean(drtg0**2))),
        "drtg_rmse_scaled": float(np.sqrt(np.mean(drtg1**2))),
    }
    met = bool(
        z >= CRITERION_Z
        and rmse["ortg_rmse_scaled"] <= rmse["ortg_rmse_unscaled"]
        and rmse["drtg_rmse_scaled"] <= rmse["drtg_rmse_unscaled"]
    )
    return {"n": n, "mean_sq_gain": mean, "se": se, "z": z, "met": met, **rmse}


def forward_stage(fits: Sequence[OriginFit], origins: Sequence[str]) -> dict[str, Any]:
    """Each origin, with k and the miss learned only from targets no later than that origin.

    For origin o: k_o from the unscaled rows with target <= o; the miss from the scaled rows with
    target <= o; coverage and the criterion on o's own rows. Pooled over ``origins`` for the
    criterion and the coverage.
    """
    base = project_all(fits, 1.0)
    base_c = centre_errors(base.rows)
    by_origin: dict[str, Any] = {}
    pooled_e: dict[str, list[FloatArray]] = {r: [] for r in RATINGS}
    pooled_lo: dict[str, list[FloatArray]] = {r: [] for r in RATINGS}
    pooled_hi: dict[str, list[FloatArray]] = {r: [] for r in RATINGS}
    crit: dict[str, list[Any]] = {k: [] for k in ("d", "team", "o0", "o1", "d0", "d1", "n0", "n1")}
    for o in origins:
        shrink = learn_shrink(base.rows[base.rows["season"] <= o])
        scaled = project_all(fits, shrink["factor"])
        s_c = centre_errors(scaled.rows)
        learn = _subset(Backtest(s_c, scaled.draws, scaled.shares), s_c["season"] <= o)
        miss = team_miss(learn.rows)
        own_mask = (s_c["origin"] == o).to_numpy()
        own = _subset(Backtest(s_c, scaled.draws, scaled.shares), own_mask)
        cov: dict[str, Any] = {}
        for r in RATINGS:
            lo, hi = level_ends(own.rows, own.draws, r, miss[r])
            e = own.rows[f"e_{r}"].to_numpy(dtype="float64")
            cov[r] = coverage(e, lo, hi).to_dict()
            pooled_e[r].append(e)
            pooled_lo[r].append(lo)
            pooled_hi[r].append(hi)
        own0 = base_c[own_mask]
        crit["d"].append(own0["e_net"].to_numpy() ** 2 - own.rows["e_net"].to_numpy() ** 2)
        crit["team"].append(own.rows["team_id"].to_numpy())
        crit["o0"].append(own0["e_ortg"].to_numpy())
        crit["o1"].append(own.rows["e_ortg"].to_numpy())
        crit["d0"].append(own0["e_drtg"].to_numpy())
        crit["d1"].append(own.rows["e_drtg"].to_numpy())
        crit["n0"].append(own0["e_net"].to_numpy())
        crit["n1"].append(own.rows["e_net"].to_numpy())
        by_origin[o] = {"k": shrink, "miss_sd": miss, "coverage": cov}
    cat = {k: np.concatenate(v) for k, v in crit.items() if k != "team"}
    criterion = _criterion(
        cat["d"],
        np.concatenate(crit["team"]),
        cat["o0"],
        cat["o1"],
        cat["d0"],
        cat["d1"],
        cat["n0"],
        cat["n1"],
    )
    pooled = {
        r: coverage(
            np.concatenate(pooled_e[r]), np.concatenate(pooled_lo[r]), np.concatenate(pooled_hi[r])
        ).to_dict()
        for r in RATINGS
    }
    return {
        "from": origins[0],
        "origins": list(origins),
        "by_origin": by_origin,
        "pooled": pooled,
        "criterion": criterion,
    }


@contextmanager
def _single_threaded() -> Iterator[None]:
    """Give each worker one BLAS thread, so the workers do not oversubscribe the machine."""
    saved = {v: os.environ.get(v) for v in _BLAS_THREAD_VARS}
    os.environ.update(dict.fromkeys(_BLAS_THREAD_VARS, "1"))
    try:
        yield
    finally:
        for var, old in saved.items():
            if old is None:
                os.environ.pop(var, None)
            else:
                os.environ[var] = old


def run_backtest(
    processed_dir: Path,
    *,
    first: str,
    origins: Sequence[str],
    last: str,
    lam: float,
    B: int,
    seed: int,
    workers: int,
) -> list[OriginFit]:
    """Fit every origin in worker processes. The result does not depend on ``workers``.

    Each origin runs in its own spawned process with one BLAS thread, and results come back in
    origin order. Raises before any fit if a held-out season would be read.
    """
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}, got {workers}")
    jobs = [
        BacktestJob(processed_dir, first, o, backtest_targets(o, last), lam, B, seed)
        for o in origins
    ]
    for job in jobs:
        require_learning_seasons([*season_range(first, job.origin), *job.targets])
    with (
        _single_threaded(),
        ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool,
    ):
        return list(pool.map(backtest_origin, jobs))


def _attach_phase4(rows: pd.DataFrame, phase4: pd.DataFrame) -> pd.DataFrame:
    """Add the saved Phase 4 band of each rating (``p4_lo_r``, ``p4_hi_r``) to the held-out rows.

    Raises unless the held-out points equal the saved Phase 4 points within ``PHASE4_TOLERANCE``.
    """
    cols = ["season", "team_id"] + [f"{r}_{s}" for r in RATINGS for s in ("hat", "lo", "hi")]
    merged = rows.merge(phase4[cols], on=["season", "team_id"], how="left", validate="one_to_one")
    if merged[[f"{r}_hat" for r in RATINGS]].isna().to_numpy().any():
        raise ValueError("a held-out team is missing from the saved Phase 4 projection")
    worst = 0.0
    for r in RATINGS:
        worst = max(worst, float(np.max(np.abs(merged[f"proj_{r}"] - merged[f"{r}_hat"]))))
    if worst > PHASE4_TOLERANCE:
        raise ValueError(f"held-out points differ from Phase 4 by {worst:.3g}; not comparable")
    for r in RATINGS:
        merged[f"p4_lo_{r}"] = merged[f"{r}_lo"]
        merged[f"p4_hi_{r}"] = merged[f"{r}_hi"]
    return merged.drop(columns=[c for c in merged.columns if c.endswith(("_hat", "_lo", "_hi"))])


def _by_season(
    e: FloatArray, lo: FloatArray, hi: FloatArray, seasons: npt.NDArray[Any]
) -> dict[str, Any]:
    out: dict[str, Any] = {"both": coverage(e, lo, hi).to_dict()}
    for s in HELDOUT_SEASONS:
        mask = seasons == s
        out[s] = coverage(e[mask], lo[mask], hi[mask]).to_dict()
    return out


def held_levels(
    base: pd.DataFrame,
    base_draws: Mapping[str, FloatArray],
    scaled: pd.DataFrame,
    scaled_draws: Mapping[str, FloatArray],
    miss: Mapping[str, float],
) -> dict[str, Any]:
    """Held-out coverage of each rating, before (unscaled, no miss) and after (scaled, miss).

    Each block says how its errors are taken: ortg and drtg "minus the season mean" (as M7), or
    "as published" (Phase 4's own table, which used uncentred errors). Net is never centred.
    """
    seasons = base["season"].to_numpy()
    out: dict[str, Any] = {}
    for r in RATINGS:
        note = "minus the season mean" if r in LEVEL_RATINGS else "as published"
        raw_b = (base[f"actual_{r}"] - base[f"proj_{r}"]).to_numpy(dtype="float64")
        raw_s = (scaled[f"actual_{r}"] - scaled[f"proj_{r}"]).to_numpy(dtype="float64")
        c_b = base[f"e_{r}"].to_numpy(dtype="float64")
        c_s = scaled[f"e_{r}"].to_numpy(dtype="float64")
        proj_b = base[f"proj_{r}"].to_numpy(dtype="float64")
        saved = (
            base[f"p4_lo_{r}"].to_numpy(dtype="float64") - proj_b,
            base[f"p4_hi_{r}"].to_numpy(dtype="float64") - proj_b,
        )
        nomiss = level_ends(base, base_draws, r, 0.0)
        after = level_ends(scaled, scaled_draws, r, miss[r])
        out[r] = {
            "before_phase4_as_published": {
                "errors": "as published",
                "by_season": _by_season(raw_b, *saved, seasons),
            },
            "before_phase4": {"errors": note, "by_season": _by_season(c_b, *saved, seasons)},
            "before_no_miss": {"errors": note, "by_season": _by_season(c_b, *nomiss, seasons)},
            "after": {"errors": note, "by_season": _by_season(c_s, *after, seasons)},
            "after_as_published": {
                "errors": "as published",
                "by_season": _by_season(raw_s, *after, seasons),
            },
        }
    return out


def _projection_frame(
    rows: pd.DataFrame, draws: Mapping[str, FloatArray] | None, miss: Mapping[str, float] | None
) -> pd.DataFrame:
    """Projection frame for ``validate_projection``: the saved Phase 4 band, or the range with
    the miss when ``miss`` is given."""
    out = rows[["season", "team_id"]].copy()
    for r in RATINGS:
        out[f"{r}_hat"] = rows[f"proj_{r}"].to_numpy(dtype="float64")
        if miss is None or draws is None:
            out[f"{r}_lo"] = rows[f"p4_lo_{r}"].to_numpy(dtype="float64")
            out[f"{r}_hi"] = rows[f"p4_hi_{r}"].to_numpy(dtype="float64")
        else:
            lo, hi = level_ends(rows, draws, r, miss[r])
            out[f"{r}_lo"] = out[f"{r}_hat"] + lo
            out[f"{r}_hi"] = out[f"{r}_hat"] + hi
    return out


def _saved_lam(path: Path) -> float:
    saved = json.loads(path.read_text())
    if "lam" not in saved:
        raise ValueError(f"{path} has no lam; the range needs the saved Phase 3 lambda")
    return float(saved["lam"])


def _json_safe(value: Any) -> Any:
    """Copy of ``value`` with every NaN and infinity replaced by None (JSON null)."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Mapping):
        return {k: _json_safe(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(v) for v in value]
    return value


def _write_range(models_dir: Path, doc: Mapping[str, Any]) -> None:
    """Write range.json as strict JSON: a NaN (e.g. a z with no spread) becomes null."""
    models_dir.mkdir(parents=True, exist_ok=True)
    text = json.dumps(_json_safe(doc), indent=2, sort_keys=True, allow_nan=False)
    (models_dir / "range.json").write_text(text)


def _tree_state() -> str:
    """``clean`` when git reports no changes in the working tree, ``changed`` when it reports some,
    and ``unknown`` when git cannot be run or does not answer in time."""
    try:
        done = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return "changed" if done.stdout.strip() else "clean"


def heldout_record(
    args: argparse.Namespace, *, commit: str, tree: str, now: datetime
) -> dict[str, Any]:
    """One line of the held-out log: when the stage started, the code state and the arguments."""
    arguments = {k: str(v) if isinstance(v, Path) else v for k, v in sorted(vars(args).items())}
    return {
        "time": now.isoformat(timespec="seconds"),
        "commit": commit,
        "tree": tree,
        "arguments": arguments,
    }


def append_heldout_log(path: Path, record: Mapping[str, Any]) -> None:
    """Append one held-out record as a line of strict JSON. Earlier lines are never rewritten."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")


def _disclosure(published_net_hits: int, published_net_n: int) -> str:
    return (
        "The miss and the shrink were added after the first held-out test had shown the ranges "
        f"too narrow ({published_net_hits} of {published_net_n} for net, as published). The shrink "
        "was decided after the unscaled held-out results were known. The shrink criterion was "
        "written after a prototype had met it on the same training rows, so it is a record and "
        "not a fresh test."
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Back-test, apply the criterion gate, learn the shrink, the miss and the change miss on
    training seasons, then check the held-out seasons once."""
    lam = _saved_lam(args.phase3_models / "rapm_pooled.json")
    origins = season_range(ORIGIN_FIRST, ORIGIN_LAST)
    fits = run_backtest(
        args.processed_dir,
        first=FIRST_SEASON,
        origins=origins,
        last=LAST_LEARNING,
        lam=lam,
        B=args.B,
        seed=args.seed,
        workers=args.workers,
    )
    forward_origins = [o for o in origins if o >= FORWARD_FROM]
    fwd = forward_stage(fits, forward_origins)
    crit = fwd["criterion"]
    base_all = project_all(fits, 1.0)
    shrink = learn_shrink(base_all.rows)
    print(f"criterion {crit}", flush=True)
    if not crit["met"]:
        _write_range(
            args.models_dir,
            {
                "criterion": crit,
                "criterion_met": False,
                "status": "stopped: criterion not met, no factor written",
            },
        )
        raise RuntimeError("shrink criterion not met on training rows; stopped before held-out")
    _write_range(
        args.models_dir,
        {
            "criterion": crit,
            "criterion_met": True,
            "shrink": shrink,
            "status": "criterion met; held-out stage not yet run",
        },
    )

    scaled = project_all(fits, shrink["factor"])
    learn = centre_errors(scaled.rows)
    miss = team_miss(learn)
    learn_pairs = change_pairs(learn, scaled.shares, scaled.draws)
    change = change_miss(learn_pairs)
    print(f"shrink {shrink}; miss_sd {miss}; change {change}", flush=True)

    append_heldout_log(
        args.outputs_dir / HELDOUT_LOG,
        heldout_record(args, commit=git_commit(), tree=_tree_state(), now=datetime.now(UTC)),
    )
    phase4 = pd.read_parquet(args.phase4_outputs / "projection.parquet")
    held_fit = fit_origin(
        args.processed_dir, FIRST_SEASON, LAST_LEARNING, HELDOUT_SEASONS, lam, args.B, args.seed
    )
    held_base = project_all([held_fit], 1.0)
    held_base_rows = _attach_phase4(held_base.rows, phase4)
    held_scaled = project_all([held_fit], shrink["factor"])
    h_base = centre_errors(held_base_rows)
    h_scaled = centre_errors(held_scaled.rows)
    pairs_base = change_pairs(h_base, held_base.shares, held_base.draws)
    pairs_scaled = change_pairs(h_scaled, held_scaled.shares, held_scaled.draws)
    levels = held_levels(h_base, held_base.draws, h_scaled, held_scaled.draws, miss)
    changes_base = held_change_block(h_base, held_base.draws, pairs_base, change)
    changes_after = held_change_block(h_scaled, held_scaled.draws, pairs_scaled, change)
    changes = {
        r: {
            "before_no_miss": changes_base[r]["before_no_miss"],
            "after_slope": changes_after[r]["after_slope"],
            "after_intercept": changes_after[r]["after_intercept"],
            "n": changes_after[r]["n"],
        }
        for r in RATINGS
    }

    ratings = {
        s: team_ratings(read_stints(args.processed_dir, s))
        for s in [LAST_LEARNING, *HELDOUT_SEASONS]
    }
    actual = pd.concat([ratings[s] for s in HELDOUT_SEASONS], ignore_index=True)
    baselines = baseline_frames(ratings, list(HELDOUT_SEASONS), LAST_LEARNING)
    val_before = validate_projection(_projection_frame(h_base, None, None), actual, baselines)
    val_after = validate_projection(
        _projection_frame(h_scaled, held_scaled.draws, miss), actual, baselines
    )
    published = levels["net"]["before_phase4_as_published"]["by_season"]["both"]
    coverage_doc = {"levels": levels, "changes": changes, "forward": fwd}
    meta: dict[str, Any] = {
        "shrink": shrink,
        "criterion": crit,
        "criterion_met": True,
        "miss_sd": miss,
        "change": change,
        "heldout_validation": {
            "before": val_before.to_dict(orient="records"),
            "after": val_after.to_dict(orient="records"),
        },
        "coverage": coverage_doc,
        "lambda": lam,
        "B": args.B,
        "seed": args.seed,
        "tiers": list(TIERS_RAPM),
        "seasons": {
            "learning": season_range(FIRST_SEASON, LAST_LEARNING),
            "heldout": list(HELDOUT_SEASONS),
        },
        "origins": origins,
        "forward_origins": forward_origins,
        "git_commit": git_commit(),
        "disclosure": _disclosure(published["hits"], published["n"]),
    }
    _write_outputs(
        args, meta, learn, learn_pairs, h_scaled, pairs_scaled, held_scaled, coverage_doc
    )
    return meta


def _write_outputs(
    args: argparse.Namespace,
    meta: dict[str, Any],
    learn: pd.DataFrame,
    learn_pairs: pd.DataFrame,
    held_rows: pd.DataFrame,
    held_pairs: pd.DataFrame,
    held: Backtest,
    coverage_doc: dict[str, Any],
) -> None:
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.concat(
        [learn.assign(stage="learn"), held_rows.assign(stage="heldout")], ignore_index=True
    )
    pairs = pd.concat(
        [learn_pairs.assign(stage="learn"), held_pairs.assign(stage="heldout")], ignore_index=True
    )
    rows.to_parquet(args.outputs_dir / "rows.parquet", index=False)
    pairs.to_parquet(args.outputs_dir / "pairs.parquet", index=False)
    arrays: dict[str, Any] = {
        "season": held_rows["season"].to_numpy(dtype=str),
        "team_id": held_rows["team_id"].to_numpy(dtype="int64"),
    }
    arrays.update({f"scaled_{r}": held.draws[r] for r in RATINGS})
    np.savez(args.outputs_dir / "heldout_draws.npz", **arrays)
    (args.outputs_dir / "coverage.json").write_text(
        json.dumps(coverage_doc, indent=2, sort_keys=True)
    )
    _write_range(args.models_dir, meta)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: learn the shrink, the miss and the change miss, check the held-out seasons once."""
    parser = argparse.ArgumentParser(prog="python -m simnba.app_range", description=__doc__)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--phase3-models", type=Path, default=ROOT / "models/phase3")
    parser.add_argument("--phase4-outputs", type=Path, default=ROOT / "outputs/phase4")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models/app")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs/app_range")
    parser.add_argument("--B", type=int, default=100)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    args = parser.parse_args(argv)
    if not 1 <= args.workers <= MAX_WORKERS:
        parser.error(f"--workers must be between 1 and {MAX_WORKERS}")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
