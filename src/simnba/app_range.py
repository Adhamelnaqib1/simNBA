"""Learned miss for the team ranges (M7): how far the team projection really misses.

The Phase 4 range counted rating uncertainty (bootstrap draws) and game luck (noise), not the
model's own error. On held-out teams it held the truth 37 of 60 times, so this module learns the
missing part from back-tests on training seasons only:

- ``miss_sd`` per rating: the extra sd that makes the squared errors match the draw and noise
  variances, after centring ortg and drtg on each origin-season mean (the app knows the scoring
  level).
- ``change``: the extra error variance of a change between two seasons of one team, per unit of
  the squared change in on-court shares C (a per-share miss).

Pure functions on frames and arrays are at the top. The runner (``python -m simnba.app_range``)
back-tests origins in parallel processes, learns the miss, then checks it once on the two
held-out seasons. Learning code cannot read a held-out season.

Data tiers: play-by-play and rotation stints, the same as the projection (``TIERS_RAPM``).
"""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from multiprocessing import get_context
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import ndtr

from simnba.app_model import AppRatings, fit_app_rapm, read_stints, season_range
from simnba.config import PROCESSED_DIR, ROOT, SEED, season_start_year, season_str
from simnba.phase2 import HELDOUT_SEASONS, git_commit
from simnba.phase3 import TIERS_RAPM
from simnba.projection import oncourt_shares, rating_noise_sd, team_ratings

FloatArray = npt.NDArray[np.float64]

RATINGS = ("ortg", "drtg", "net")
LEVEL_RATINGS = ("ortg", "drtg")  # centred on the origin-season mean; net is not
Z95 = NormalDist().inv_cdf(0.975)  # two-sided 95% for the Wilson interval
RANGE_TOLERANCE = 1e-9  # root-finding width for the mixture ends
PAIR_COLUMNS = ["rating", "origin", "team_id", "season_a", "season_b", "de", "C", "noise_var"]

FIRST_SEASON = "2007-08"
LAST_LEARNING = "2023-24"
ORIGIN_FIRST = "2010-11"
ORIGIN_LAST = "2022-23"
FORWARD_FROM = "2013-14"  # the fourth origin: the first with earlier targets to learn from
MAX_WORKERS = 3
PHASE4_TOLERANCE = 1e-8
DISCLOSURE = (
    "The miss was added after the first held-out test had shown the ranges too narrow "
    "(37 of 60 for net)."
)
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

    def to_dict(self) -> dict[str, float | int | list[float]]:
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


def require_learning_seasons(seasons: Iterable[str]) -> None:
    """Raise if any season is held out. Learning may only read training seasons."""
    held = sorted({s for s in seasons if s in HELDOUT_SEASONS})
    if held:
        raise ValueError(f"learning must not read held-out seasons: {held}")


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

    The algebra is the one ``project_teams`` uses (same league-average opponent per draw, same
    unseen-player rule, same NaN rule); only the noise is left out, because M7 needs the draws
    themselves to measure their variance. A test holds the point estimates and the zero-noise
    percentiles equal to ``project_teams``.
    """
    _check_columns(shares, table)
    keys = ["season", "team_id"]
    sh_o = shares.pivot_table(index=keys, columns="player_id", values="share_o", fill_value=0.0)
    sh_d = shares.pivot_table(index=keys, columns="player_id", values="share_d", fill_value=0.0)
    players = [int(str(p)) for p in sh_o.columns]
    point_o = {int(i): float(v) for i, v in zip(table["player_id"], table["o_rapm"], strict=True)}
    point_d = {int(i): float(v) for i, v in zip(table["player_id"], table["d_rapm"], strict=True)}
    tp = shares.drop_duplicates(keys).set_index(keys).loc[sh_o.index]
    w_o = tp["team_poss_o"].to_numpy(dtype="float64")
    w_d = tp["team_poss_d"].to_numpy(dtype="float64")
    season = sh_o.index.get_level_values("season").to_numpy()
    so, sd = sh_o.to_numpy(), sh_d.to_numpy()
    base = level + home / 2.0

    def ratings(o_eff: FloatArray, d_eff: FloatArray) -> dict[str, FloatArray]:
        o_t, d_t = o_eff @ so.T, d_eff @ sd.T  # rows: draws, columns: teams
        ortg = base + o_t - _season_means(d_t, w_d, season)
        drtg = base + _season_means(o_t, w_o, season) - d_t
        return {"ortg": ortg, "drtg": drtg, "net": ortg - drtg}

    point_row_o = np.array([[point_o.get(p, 0.0) for p in players]])
    point_row_d = np.array([[point_d.get(p, 0.0) for p in players]])
    hat = {r: v[0] for r, v in ratings(point_row_o, point_row_d).items()}
    eff_o = _player_effects(players, point_o, draws_o, draw_players)
    eff_d = _player_effects(players, point_d, draws_d, draw_players)
    sims = {r: v.T for r, v in ratings(eff_o, eff_d).items()}
    key_frame = sh_o.index.to_frame(index=False)
    return TeamDraws(keys=key_frame, hat=hat, draws=sims)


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
    """Learned miss sd per rating: sqrt(max(0, mean(e^2 - draw_var - noise_var))).

    ``rows`` must carry the centred errors from ``centre_errors``. Zero when the errors are no
    bigger than the draws and noise explain.
    """
    out: dict[str, float] = {}
    for r in RATINGS:
        excess = rows[f"e_{r}"] ** 2 - rows[f"draw_var_{r}"] - rows[f"noise_var_{r}"]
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


def change_pairs(rows: pd.DataFrame, shares: pd.DataFrame) -> pd.DataFrame:
    """Paired changes of error between two target seasons of one team, per rating.

    ``de`` is e(later) minus e(earlier); ``C`` is the sum over players of the squared change in
    their share (share_o for ortg, share_d for drtg, the mean of the two for net); ``noise_var``
    is the sum of the two seasons' noise variances. A team with one target season gives no pair.
    """
    sh = shares[["season", "team_id", "player_id", "share_o", "share_d"]].copy()
    sh["net"] = (sh["share_o"] + sh["share_d"]) / 2.0
    share_col = {"ortg": "share_o", "drtg": "share_d", "net": "net"}
    frame = rows.reset_index(drop=True)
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
        for origin, team, a, b in _pair_positions(frame):
            key_a = (frame["season"].iloc[a], team)
            key_b = (frame["season"].iloc[b], team)
            if key_a not in pos or key_b not in pos:
                raise ValueError(f"shares missing for team {team} in {key_a} or {key_b}")
            c = float(((x[pos[key_b]] - x[pos[key_a]]) ** 2).sum())
            parts.append(
                {
                    "rating": r,
                    "origin": origin,
                    "team_id": team,
                    "season_a": frame["season"].iloc[a],
                    "season_b": frame["season"].iloc[b],
                    "de": float(frame[f"e_{r}"].iloc[b] - frame[f"e_{r}"].iloc[a]),
                    "C": c,
                    "noise_var": float(
                        frame[f"noise_var_{r}"].iloc[a] + frame[f"noise_var_{r}"].iloc[b]
                    ),
                }
            )
    return pd.DataFrame(parts, columns=PAIR_COLUMNS)


def change_miss(pairs: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per rating: OLS of de^2 - noise_var on [1, C]. sd = sqrt(max(0, slope)).

    ``se_slope`` is the team-clustered (sandwich) standard error of the slope. The intercept is
    reported; M7 does not use it in the tool ranges.
    """
    if pairs.empty:
        raise ValueError("no pairs to learn the change miss from")
    out: dict[str, dict[str, float]] = {}
    for r, sub in pairs.groupby("rating"):
        y = sub["de"].to_numpy(dtype="float64") ** 2 - sub["noise_var"].to_numpy(dtype="float64")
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
            "sd": float(np.sqrt(max(0.0, beta[1]))),
            "se_slope": float(np.sqrt(var[1, 1])),
        }
    return out


def mixture_ends(means: FloatArray, sd: FloatArray) -> tuple[FloatArray, FloatArray]:
    """2.5 and 97.5 percentiles of the equal mixture over draws b of N(means[i, b], sd[i]^2).

    Solved row by row by bisection to ``RANGE_TOLERANCE``. ``sd`` must be positive.
    """
    m = np.atleast_2d(np.asarray(means, dtype="float64"))
    s = np.asarray(sd, dtype="float64").reshape(-1)
    if m.shape[0] != s.shape[0]:
        raise ValueError("one sd per row of means is needed")
    if not np.all(np.isfinite(m)):
        raise ValueError("draw means must be finite")
    if not np.all(s > 0):
        raise ValueError("sd must be positive for every range")
    return _mixture_quantile(m, s, 0.025), _mixture_quantile(m, s, 0.975)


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
        index[(str(o), str(sa), int(t))]
        for o, sa, t in zip(sub["origin"], sub["season_a"], sub["team_id"], strict=True)
    ]
    b = [
        index[(str(o), str(sb), int(t))]
        for o, sb, t in zip(sub["origin"], sub["season_b"], sub["team_id"], strict=True)
    ]
    return np.asarray(dev[b] - dev[a], dtype=np.float64)


def _targets(origin: str, last: str) -> tuple[str, ...]:
    """The two seasons after ``origin`` that exist up to ``last``."""
    start, end = season_start_year(origin), season_start_year(last)
    return tuple(season_str(y) for y in (start + 1, start + 2) if y <= end)


@dataclass(frozen=True)
class Backtest:
    """Back-test rows, their draws (aligned by row) and the on-court shares of their seasons."""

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


@dataclass(frozen=True)
class HeldOut:
    """Held-out projections of 2024-25 and 2025-26 from ratings trained to 2023-24."""

    rows: pd.DataFrame
    draws: dict[str, FloatArray]
    shares: pd.DataFrame
    noise_sd: dict[str, float]


def _project_season(
    origin: str,
    target: str,
    stints: pd.DataFrame,
    app: AppRatings,
    noise_sd: Mapping[str, float],
) -> Backtest:
    """Project one target season from the ratings of ``origin`` and check it against actuals."""
    shares = oncourt_shares(stints)
    players = [int(p) for p in app.table["player_id"]]
    proj = team_draws(
        shares,
        app.table,
        app.level[origin],
        app.home[origin],
        app.draws_o,
        app.draws_d,
        players,
    )
    rows, draws = backtest_rows(origin, target, proj, team_ratings(stints), noise_sd)
    return Backtest(rows, draws, shares)


def _concat(parts: Sequence[Backtest]) -> Backtest:
    rows = pd.concat([p.rows for p in parts], ignore_index=True)
    draws = {r: np.concatenate([p.draws[r] for p in parts]) for r in RATINGS}
    shares = pd.concat([p.shares for p in parts], ignore_index=True)
    return Backtest(rows, draws, shares)


def backtest_origin(job: BacktestJob) -> Backtest:
    """Fit the ratings on ``first``..``origin`` and project each target season after it.

    Refuses any held-out season before it reads a file.
    """
    train_seasons = season_range(job.first, job.origin)
    require_learning_seasons([*train_seasons, *job.targets])
    stints = {s: read_stints(job.processed_dir, s) for s in [*train_seasons, *job.targets]}
    train = pd.concat([stints[s] for s in train_seasons], ignore_index=True)
    app = fit_app_rapm(train, job.lam, B=job.B, seed=job.seed)
    noise = rating_noise_sd(train)
    parts = [_project_season(job.origin, t, stints[t], app, noise) for t in job.targets]
    return _concat(parts)


@contextmanager
def _single_threaded() -> Iterator[None]:
    """Give each worker one BLAS thread, so the three workers do not oversubscribe the machine."""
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
) -> Backtest:
    """Back-test every origin, in worker processes. The result does not depend on ``workers``.

    Each origin runs in its own spawned process, with the same one-thread BLAS setting whatever
    the worker count, and results are kept in origin order. Raises before any fit if a held-out
    season would be read.
    """
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f"workers must be between 1 and {MAX_WORKERS}, got {workers}")
    jobs = [BacktestJob(processed_dir, first, o, _targets(o, last), lam, B, seed) for o in origins]
    for job in jobs:
        require_learning_seasons([*season_range(first, job.origin), *job.targets])
    with (
        _single_threaded(),
        ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool,
    ):
        results = list(pool.map(backtest_origin, jobs))
    merged = _concat([Backtest(r.rows, r.draws, r.shares) for r in results])
    shares = merged.shares.drop_duplicates(["season", "team_id", "player_id"], ignore_index=True)
    return Backtest(merged.rows, merged.draws, shares)


def _attach_phase4(rows: pd.DataFrame, phase4: pd.DataFrame) -> pd.DataFrame:
    """Add the saved Phase 4 band of each rating (``p4_lo_r``, ``p4_hi_r``) to the held-out rows.

    Raises unless the held-out points equal the saved Phase 4 points within ``PHASE4_TOLERANCE``:
    the same ratings must give the same projection, or the comparison means nothing.
    """
    cols = ["season", "team_id"] + [f"{r}_{s}" for r in RATINGS for s in ("hat", "lo", "hi")]
    saved = phase4[cols]
    merged = rows.merge(saved, on=["season", "team_id"], how="left", validate="one_to_one")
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


def heldout_stage(
    processed_dir: Path, *, lam: float, B: int, seed: int, phase4: pd.DataFrame
) -> HeldOut:
    """Ratings trained to 2023-24, exactly as Phase 4 did, projected onto 2024-25 and 2025-26.

    Run once, after the miss and change are learned. Held-out stints are read only here.
    """
    train_seasons = season_range(FIRST_SEASON, LAST_LEARNING)
    train = pd.concat([read_stints(processed_dir, s) for s in train_seasons], ignore_index=True)
    app = fit_app_rapm(train, lam, B=B, seed=seed)
    noise = rating_noise_sd(train)
    parts = [
        _project_season(LAST_LEARNING, s, read_stints(processed_dir, s), app, noise)
        for s in HELDOUT_SEASONS
    ]
    held = _concat(parts)
    return HeldOut(
        rows=_attach_phase4(held.rows, phase4),
        draws=held.draws,
        shares=held.shares,
        noise_sd=noise,
    )


def forward_check(
    rows: pd.DataFrame, draws: Mapping[str, FloatArray], origins: Sequence[str]
) -> dict[str, Any]:
    """Each origin's rows, with the miss learned only from targets no later than that origin."""
    pooled: dict[str, list[tuple[FloatArray, FloatArray, FloatArray]]] = {r: [] for r in RATINGS}
    by_origin: dict[str, dict[str, Any]] = {}
    for origin in origins:
        miss = team_miss(rows[rows["season"] <= origin])
        mask = (rows["origin"] == origin).to_numpy()
        sub = rows[mask].reset_index(drop=True)
        sub_draws = {r: draws[r][mask] for r in RATINGS}
        by_origin[origin] = {}
        for r in RATINGS:
            lo, hi = level_ends(sub, sub_draws, r, miss[r])
            e = sub[f"e_{r}"].to_numpy(dtype="float64")
            pooled[r].append((e, lo, hi))
            by_origin[origin][r] = coverage(e, lo, hi).to_dict()
    total: dict[str, Any] = {}
    for r in RATINGS:
        e = np.concatenate([p[0] for p in pooled[r]])
        lo = np.concatenate([p[1] for p in pooled[r]])
        hi = np.concatenate([p[2] for p in pooled[r]])
        total[r] = coverage(e, lo, hi).to_dict()
    return {"from": FORWARD_FROM, "origins": list(origins), "pooled": total, "by_origin": by_origin}


def _by_season(
    e: FloatArray, lo: FloatArray, hi: FloatArray, seasons: npt.NDArray[Any]
) -> dict[str, Any]:
    out: dict[str, Any] = {"both": coverage(e, lo, hi).to_dict()}
    for s in HELDOUT_SEASONS:
        mask = seasons == s
        out[s] = coverage(e[mask], lo[mask], hi[mask]).to_dict()
    return out


def held_level_block(
    rows: pd.DataFrame, draws: Mapping[str, FloatArray], miss: Mapping[str, float]
) -> dict[str, Any]:
    """Coverage of the held-out levels: Phase 4's saved ends, then without and with the miss."""
    out: dict[str, Any] = {}
    seasons = rows["season"].to_numpy()
    for r in RATINGS:
        e = rows[f"e_{r}"].to_numpy(dtype="float64")
        proj = rows[f"proj_{r}"].to_numpy(dtype="float64")
        before = (rows[f"p4_lo_{r}"].to_numpy() - proj, rows[f"p4_hi_{r}"].to_numpy() - proj)
        no_miss = level_ends(rows, draws, r, 0.0)
        after = level_ends(rows, draws, r, miss[r])
        out[r] = {
            "before_phase4": _by_season(e, *before, seasons),
            "before_no_miss": _by_season(e, *no_miss, seasons),
            "after": _by_season(e, *after, seasons),
        }
    return out


def held_change_block(
    rows: pd.DataFrame,
    draws: Mapping[str, FloatArray],
    pairs: pd.DataFrame,
    change: Mapping[str, Mapping[str, float]],
) -> dict[str, Any]:
    """Coverage of the held-out 2024-25 to 2025-26 changes of error, without and with the miss.

    With the miss the sd is sqrt(noise_a + noise_b + max(0, slope) * C + intercept), as M7 states.
    """
    out: dict[str, Any] = {}
    for r in RATINGS:
        sub = pairs[pairs["rating"] == r]
        de = sub["de"].to_numpy(dtype="float64")
        means = change_band_means(rows, draws, pairs, r)
        nv = sub["noise_var"].to_numpy(dtype="float64")
        c = sub["C"].to_numpy(dtype="float64")
        fit = change[r]
        after_sd = np.sqrt(nv + fit["intercept"] + fit["sd"] ** 2 * c)
        before = mixture_ends(means, np.sqrt(nv))
        after = mixture_ends(means, after_sd)
        out[r] = {
            "n": int(len(sub)),
            "before_no_miss": coverage(de, *before).to_dict(),
            "after": coverage(de, *after).to_dict(),
        }
    return out


def _saved_lam(path: Path) -> float:
    saved = json.loads(path.read_text())
    if "lam" not in saved:
        raise ValueError(f"{path} has no lam; the range needs the saved Phase 3 lambda")
    return float(saved["lam"])


def run(args: argparse.Namespace) -> dict[str, Any]:
    """Back-test, learn the miss and change on training seasons, then check the held-out seasons."""
    lam = _saved_lam(args.phase3_models / "rapm_pooled.json")
    origins = season_range(ORIGIN_FIRST, ORIGIN_LAST)
    bt = run_backtest(
        args.processed_dir,
        first=FIRST_SEASON,
        origins=origins,
        last=LAST_LEARNING,
        lam=lam,
        B=args.B,
        seed=args.seed,
        workers=args.workers,
    )
    learn = centre_errors(bt.rows)
    miss = team_miss(learn)
    learn_pairs = change_pairs(learn, bt.shares)
    change = change_miss(learn_pairs)
    print(f"learned miss_sd {miss}; change {change}", flush=True)
    forward = forward_check(learn, bt.draws, [o for o in origins if o >= FORWARD_FROM])
    print(f"forward coverage {forward['pooled']}", flush=True)
    phase4 = pd.read_parquet(args.phase4_outputs / "projection.parquet")
    held = heldout_stage(args.processed_dir, lam=lam, B=args.B, seed=args.seed, phase4=phase4)
    held_rows = centre_errors(held.rows)
    held_pairs = change_pairs(held_rows, held.shares)
    levels = held_level_block(held_rows, held.draws, miss)
    changes = held_change_block(held_rows, held.draws, held_pairs, change)
    print(f"held-out levels {levels}", flush=True)
    print(f"held-out changes {changes}", flush=True)
    coverage_doc = {
        "levels": levels,
        "changes": changes,
        "forward": forward,
    }
    meta = {
        "miss_sd": miss,
        "change": change,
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
        "noise_sd": held.noise_sd,
        "git_commit": git_commit(),
        "disclosure": DISCLOSURE,
    }
    _write_outputs(args, meta, learn, learn_pairs, held_rows, held_pairs, coverage_doc)
    return meta


def _write_outputs(
    args: argparse.Namespace,
    meta: dict[str, Any],
    learn: pd.DataFrame,
    learn_pairs: pd.DataFrame,
    held_rows: pd.DataFrame,
    held_pairs: pd.DataFrame,
    coverage_doc: dict[str, Any],
) -> None:
    args.outputs_dir.mkdir(parents=True, exist_ok=True)
    args.models_dir.mkdir(parents=True, exist_ok=True)
    rows = pd.concat(
        [learn.assign(stage="learn"), held_rows.assign(stage="heldout")], ignore_index=True
    )
    pairs = pd.concat(
        [learn_pairs.assign(stage="learn"), held_pairs.assign(stage="heldout")],
        ignore_index=True,
    )
    rows.to_parquet(args.outputs_dir / "rows.parquet", index=False)
    pairs.to_parquet(args.outputs_dir / "pairs.parquet", index=False)
    (args.outputs_dir / "coverage.json").write_text(
        json.dumps(coverage_doc, indent=2, sort_keys=True)
    )
    (args.models_dir / "range.json").write_text(
        json.dumps({**meta, "coverage": coverage_doc}, indent=2, sort_keys=True)
    )


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: learn the miss and change, check the held-out seasons, write the outputs."""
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
