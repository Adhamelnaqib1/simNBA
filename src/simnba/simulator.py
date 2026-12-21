"""Possession-level game simulator (Phase 4, H) and the win-probability baselines.

Data tiers used: play-by-play (stints, 2007-08+) for lineups, possessions and the points
distribution; RAPM draws and the usage curve come from the box and play-by-play tiers.

Everything here is a pure function: no database, no file IO. The Phase 4 runner loads the data
and calls these.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy.special import ndtr

from simnba.factor_validation import _clustered_se
from simnba.usage_curve import UsageCurve

FloatArray = npt.NDArray[np.float64]

MAX_POINTS = 4  # a one-possession row scores 0..4 points (and-one three, rare four-point play)
_BISECT_STEPS = 100
N_GRID = 4001  # mu grid for the tilted-CDF table (spacing ~1e-3, interpolation error ~1e-7)
GRID_MARGIN = 1e-3  # grid stops this far inside the open mu range; mu beyond it is clipped
MAX_OVERTIMES = 20
PROB_CLIP = 1e-12  # probabilities are clipped to [PROB_CLIP, 1 - PROB_CLIP] for log loss
_NEWTON_STEPS = 50
_NEWTON_TOL = 1e-10
REGULATION_MINUTES = 48
OVERTIME_MINUTES = 5
_PI_SUM_TOL = 1e-9
_THETA_BOUND = 200.0  # bisection bracket for the tilt parameter; far beyond any reachable mean

_STINT_COLS = (
    "game_id", "stint", "home_team_id", "away_team_id", "home_pts", "away_pts",
    "home_poss", "away_poss", "season",
    *(f"home_p{i}" for i in range(1, 6)), *(f"away_p{i}" for i in range(1, 6)),
)  # fmt: skip


def _check_columns(frame: pd.DataFrame, cols: tuple[str, ...], what: str) -> None:
    missing = [c for c in cols if c not in frame.columns]
    if missing:
        raise ValueError(f"{what} is missing columns {missing}")


# ---------------------------------------------------------------- points distribution


def points_distribution(stints: pd.DataFrame) -> tuple[FloatArray, int, int]:
    """Shares pi_k of k = 0..4 points on single-possession offence rows.

    Both offence rows of every stint (home: home_pts/home_poss, away: away_pts/away_poss) with
    exactly one possession are used. Returns (pi, rows used, rows dropped for > 4 points). The
    count of rows used includes the dropped ones; pi is computed on the rest.
    """
    _check_columns(stints, _STINT_COLS, "stints")
    pts = np.concatenate(
        [
            stints.loc[stints["home_poss"] == 1, "home_pts"].to_numpy(),
            stints.loc[stints["away_poss"] == 1, "away_pts"].to_numpy(),
        ]
    ).astype("int64")
    if len(pts) == 0:
        raise ValueError("no single-possession offence rows")
    if (pts < 0).any():
        raise ValueError("negative points in a single-possession row")
    keep = pts <= MAX_POINTS
    counts = np.bincount(pts[keep], minlength=MAX_POINTS + 1).astype("float64")
    if counts.sum() == 0:
        raise ValueError("every single-possession row scored more than 4 points")
    return counts / counts.sum(), len(pts), int((~keep).sum())


# ---------------------------------------------------------------- exponential tilt


def _tilted(log_pi: FloatArray, theta: FloatArray) -> FloatArray:
    """Rows of p_k proportional to pi_k exp(theta k), computed stably in log space."""
    k = np.arange(len(log_pi), dtype="float64")
    logw = log_pi[None, :] + theta[:, None] * k[None, :]
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    return np.asarray(w / w.sum(axis=1, keepdims=True), dtype="float64")


def _check_pi(pi: FloatArray) -> None:
    if pi.shape != (MAX_POINTS + 1,):
        raise ValueError(f"pi must have length {MAX_POINTS + 1}, got shape {pi.shape}")
    if not np.isfinite(pi).all() or (pi < 0).any():
        raise ValueError("pi must be finite and non-negative")
    if abs(pi.sum() - 1.0) > _PI_SUM_TOL:
        raise ValueError(f"pi must sum to 1, got {pi.sum()}")


def tilt(pi: FloatArray, mu: FloatArray) -> FloatArray:
    """Exponential tilt p_k proportional to pi_k exp(theta k) with sum_k k p_k = mu exactly.

    The tilted mean is strictly increasing in theta, so theta is found by bisection, run on all
    of ``mu`` at once (100 halvings of [-200, 200] resolve theta far below float precision;
    the mean error is below 1e-9 everywhere the mean can be represented). theta = 0 when mu
    is the mean of pi. ``mu`` must lie in the open interval (min k, max k) with pi_k > 0.
    """
    pi = np.asarray(pi, dtype="float64")
    _check_pi(pi)
    mu = np.asarray(mu, dtype="float64")
    support = np.flatnonzero(pi > 0)
    if len(support) < 2:
        raise ValueError("pi needs at least two outcomes with positive mass")
    lo_k, hi_k = float(support[0]), float(support[-1])
    if not np.all((mu > lo_k) & (mu < hi_k)):
        raise ValueError(f"mu outside the open interval ({lo_k}, {hi_k})")
    with np.errstate(divide="ignore"):
        log_pi = np.log(pi)
    k = np.arange(len(pi), dtype="float64")
    lo = np.full(len(mu), -_THETA_BOUND)
    hi = np.full(len(mu), _THETA_BOUND)
    for _ in range(_BISECT_STEPS):
        mid = 0.5 * (lo + hi)
        below = _tilted(log_pi, mid) @ k < mu
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    return _tilted(log_pi, 0.5 * (lo + hi))


# ---------------------------------------------------------------- lineups and usage rescale

_PLAYER_COLS = ("p1", "p2", "p3", "p4", "p5")


def lineup_table(stints: pd.DataFrame) -> pd.DataFrame:
    """Five-man units per (season, team, side) with their possession weights.

    side "o": the unit's own possessions on offence; side "d": the opponent's possessions it
    defended. Player ids are sorted ascending. Weights are summed over the stints in ``stints``.
    """
    _check_columns(stints, _STINT_COLS, "stints")
    parts = []
    for team, own_poss, opp_poss in (
        ("home", "home_poss", "away_poss"),
        ("away", "away_poss", "home_poss"),
    ):
        five = np.sort(stints[[f"{team}_p{i}" for i in range(1, 6)]].to_numpy(), axis=1)
        for side, poss in (("o", own_poss), ("d", opp_poss)):
            part = pd.DataFrame(five, columns=list(_PLAYER_COLS))
            part.insert(0, "side", side)
            part.insert(0, "team_id", stints[f"{team}_team_id"].to_numpy())
            part.insert(0, "season", stints["season"].to_numpy())
            part["weight"] = stints[poss].to_numpy()
            parts.append(part)
    keys = ["season", "team_id", "side", *_PLAYER_COLS]
    table = (
        pd.concat(parts, ignore_index=True)
        .groupby(keys, as_index=False)
        .agg(weight=("weight", "sum"))
    )
    return table


def usage_adjustment(
    lineups: pd.DataFrame, usage: pd.DataFrame, curve: UsageCurve
) -> tuple[FloatArray, int]:
    """Usage-rescale adjustment U(L) per 100 possessions for each lineup row (CLAUDE.md 14).

    u'_i = u_i / sum_{j in L} u_j sums to 1 over the five; each player's efficiency moves
    from g(u_i) to g(u'_i) on the fitted curve, weighted by his share of the lineup's
    shots: U = 100 sum_i u'_i a_i 2 (g(u'_i) - g(u_i)). ``usage`` has player_id, usg (fraction)
    and a (attempt share of used possessions). A lineup with a player missing from ``usage``
    gets U = 0; the second return value counts those lineups.
    """
    _check_columns(lineups, _PLAYER_COLS, "lineups")
    _check_columns(usage, ("player_id", "usg", "a"), "usage")
    if usage["player_id"].duplicated().any():
        raise ValueError("usage has duplicate player_id rows")
    table = usage.set_index("player_id")
    ids = lineups[list(_PLAYER_COLS)].to_numpy()
    u = table["usg"].reindex(ids.ravel()).to_numpy().reshape(ids.shape)
    a = table["a"].reindex(ids.ravel()).to_numpy().reshape(ids.shape)
    known = ~np.isnan(u).any(axis=1) & ~np.isnan(a).any(axis=1)
    out = np.zeros(len(lineups))
    if known.any():
        uk, ak = u[known], a[known]
        scaled = uk / uk.sum(axis=1, keepdims=True)
        gain = curve.predict(scaled.ravel()).reshape(scaled.shape) - curve.predict(
            uk.ravel()
        ).reshape(uk.shape)
        out[known] = 100.0 * (scaled * ak * 2.0 * gain).sum(axis=1)
    return out, int((~known).sum())


# ---------------------------------------------------------------- game simulation


@dataclass(frozen=True)
class _Side:
    """One team-season-side's lineups: sampling CDF, per-draw RAPM sums and usage adjustment."""

    cum_weight: FloatArray  # normalised cumulative weights
    sums: FloatArray  # (B, n_lineups) sum of the five players' draws
    u_adj: FloatArray


@dataclass(frozen=True)
class _PointsTable:
    """Tilted CDFs on a mu grid for inverse-CDF sampling of possession points."""

    mu_min: float
    step: float
    cdf: FloatArray  # (N_GRID, MAX_POINTS) cumulative probability of < k+1 points

    @property
    def mu_max(self) -> float:
        return self.mu_min + self.step * (N_GRID - 1)


def _points_table(pi: FloatArray) -> _PointsTable:
    support = np.flatnonzero(pi > 0)
    grid = np.linspace(support[0] + GRID_MARGIN, support[-1] - GRID_MARGIN, N_GRID)
    cdf = np.cumsum(tilt(pi, grid), axis=1)[:, :MAX_POINTS]
    return _PointsTable(float(grid[0]), float(grid[1] - grid[0]), cdf)


def _interp_cdf(table: _PointsTable, mu: FloatArray) -> FloatArray:
    """Cumulative probabilities of < 1..4 points at ``mu`` (clipped into the grid), linearly
    interpolated between grid rows."""
    x = (np.clip(mu, table.mu_min, table.mu_max) - table.mu_min) / table.step
    i = np.minimum(x.astype("int64"), N_GRID - 2)
    w = (x - i)[..., None]
    return np.asarray(table.cdf[i] * (1.0 - w) + table.cdf[i + 1] * w)


def _build_side(
    rows: pd.DataFrame, draws_pad: FloatArray, index: pd.Index, use_usage: bool
) -> _Side:
    weight = rows["weight"].to_numpy(dtype="float64")
    if len(rows) == 0 or weight.sum() <= 0:
        raise ValueError("a team has no lineup weight for this season and side")
    members = index.get_indexer(pd.Index(rows[list(_PLAYER_COLS)].to_numpy().ravel())).reshape(
        -1, 5
    )
    # members of -1 (a player outside `players`) pick the zero pad column: they contribute 0
    sums = draws_pad[:, members].sum(axis=2)
    u_adj = rows["u_adj"].to_numpy(dtype="float64") if use_usage else np.zeros(len(rows))
    return _Side(np.cumsum(weight) / weight.sum(), sums, u_adj)


def _play_possessions(
    rng: np.random.Generator,
    n_poss: int,
    off: _Side,
    dfn: _Side,
    base: float,
    b_idx: npt.NDArray[np.int64],
    table: _PointsTable,
) -> tuple[FloatArray, int]:
    """Points scored over ``n_poss`` possessions in each simulation, and the clipped count."""
    shape = (len(b_idx), n_poss)
    off_l = np.minimum(np.searchsorted(off.cum_weight, rng.random(shape), side="right"),
                       len(off.cum_weight) - 1)  # fmt: skip
    def_l = np.minimum(np.searchsorted(dfn.cum_weight, rng.random(shape), side="right"),
                       len(dfn.cum_weight) - 1)  # fmt: skip
    b = b_idx[:, None]
    mu = (base + off.sums[b, off_l] - dfn.sums[b, def_l] + off.u_adj[off_l]) / 100.0
    n_clipped = int(((mu < table.mu_min) | (mu > table.mu_max)).sum())
    cdf = _interp_cdf(table, mu)
    # u >= cdf_k counts the outcomes below u; ties at a zero-mass boundary resolve upward
    points = (rng.random(shape)[..., None] >= cdf).sum(axis=2)
    return points.sum(axis=1).astype("float64"), n_clipped


def _play_game(
    rng: np.random.Generator,
    n_poss: int,
    b_idx: npt.NDArray[np.int64],
    sides: tuple[tuple[_Side, _Side], tuple[_Side, _Side]],
    base: tuple[float, float],
    table: _PointsTable,
) -> tuple[FloatArray, int]:
    """Home minus away points over ``n_poss`` possessions each, and the clipped count.

    ``sides`` holds (offence, defence) lineups of the home then the away team; ``base`` is the
    level (plus home advantage for the home offence) of each offence.
    """
    (h_off, h_def), (a_off, a_def) = sides
    home_pts, c1 = _play_possessions(rng, n_poss, h_off, a_def, base[0], b_idx, table)
    away_pts, c2 = _play_possessions(rng, n_poss, a_off, h_def, base[1], b_idx, table)
    return home_pts - away_pts, c1 + c2


def _round_half_up(x: float) -> int:
    return int(np.floor(x + 0.5))


def _check_draws(name: str, draws: FloatArray, n_players: int) -> None:
    if draws.ndim != 2 or draws.shape[1] != n_players:
        raise ValueError(f"{name} must be B x len(players) = (B, {n_players}), got {draws.shape}")
    if np.isnan(draws).any():
        raise ValueError(f"{name} contains NaN: fill absent draws with point estimates")


def simulate_games(
    games: pd.DataFrame,
    lineups: pd.DataFrame,
    o_draws: FloatArray,
    d_draws: FloatArray,
    players: Sequence[int],
    level: float,
    home: float,
    pi: FloatArray,
    pace: Mapping[tuple[str, int], float],
    *,
    n_sims: int = 2000,
    seed: int = 42,
    use_usage: bool = True,
) -> pd.DataFrame:
    """Simulate each game ``n_sims`` times, possession by possession.

    Simulation s uses RAPM draw b = s mod B. Each possession samples one offence lineup of the
    offence team ("o" rows, weighted) and one defence lineup of the other team ("d" rows), sets
    mu = (level + home [offence is home] + sum O - sum D + u_adj) / 100 (D draws are positive
    for good defence, so they are subtracted), clips mu into the tilt's reachable range (counted)
    and draws points from the tilt of ``pi`` by inverse CDF on a mu grid. Each team plays
    round((pace_home + pace_away) / 2) possessions; a tie plays round(n 5/48) (at least 1) more
    each, repeated up to 20 overtimes; sims still tied count half a win (counted).

    Randomness: one stream per game, ``SeedSequence(seed, spawn_key=(int(game_id),))`` (the same
    object ``SeedSequence(seed).spawn`` gives for child int(game_id)), so a game's result does
    not depend on which other games are in the call. ``games`` needs game_id (numeric string),
    season, home_team_id, away_team_id; ``lineups`` is ``lineup_table`` output plus u_adj.
    Output rows follow ``games``; the seed is in ``attrs["seed"]``.
    """
    _check_columns(games, ("game_id", "season", "home_team_id", "away_team_id"), "games")
    _check_columns(lineups, ("season", "team_id", "side", "weight", *_PLAYER_COLS), "lineups")
    if use_usage:
        _check_columns(lineups, ("u_adj",), "lineups")
    _check_draws("o_draws", o_draws, len(players))
    _check_draws("d_draws", d_draws, len(players))
    if o_draws.shape != d_draws.shape:
        raise ValueError("o_draws and d_draws must have the same shape")
    if n_sims < 1:
        raise ValueError("n_sims must be positive")
    for name, value in (("level", level), ("home", home)):
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite, got {value}")
    weight = lineups["weight"].to_numpy(dtype="float64")
    if not np.isfinite(weight).all() or (weight < 0).any():
        raise ValueError("lineup weight must be finite and non-negative")
    if use_usage:
        u_adj = lineups.loc[lineups["side"] == "o", "u_adj"].to_numpy(dtype="float64")
        if not np.isfinite(u_adj).all():
            raise ValueError("lineups u_adj must be finite on offence rows (use_usage=True)")
    pi = np.asarray(pi, dtype="float64")
    _check_pi(pi)
    n_draws = o_draws.shape[0]
    index = pd.Index(list(players))
    pads = {
        "o": np.hstack([o_draws, np.zeros((n_draws, 1))]),
        "d": np.hstack([d_draws, np.zeros((n_draws, 1))]),
    }
    table = _points_table(pi)
    grouped = {k: g for k, g in lineups.groupby(["season", "team_id", "side"], sort=False)}
    cache: dict[tuple[str, int, str], _Side] = {}

    def side(season: str, team: int, which: str) -> _Side:
        key = (season, team, which)
        if key not in cache:
            if key not in grouped:
                raise ValueError(f"no lineups for season {season}, team {team}, side {which}")
            cache[key] = _build_side(grouped[key], pads[which], index, use_usage)
        return cache[key]

    b_idx = np.arange(n_sims, dtype="int64") % n_draws
    rows = []
    for game_id, season_raw, home_id, away_id in zip(
        games["game_id"], games["season"], games["home_team_id"], games["away_team_id"],
        strict=True,
    ):  # fmt: skip
        season, h, a = str(season_raw), int(home_id), int(away_id)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(int(game_id),)))
        for team in (h, a):
            if (season, team) not in pace:
                raise ValueError(f"pace has no entry for (season {season}, team_id {team})")
        n = _round_half_up((pace[(season, h)] + pace[(season, a)]) / 2.0)
        n_ot = max(1, _round_half_up(n * OVERTIME_MINUTES / REGULATION_MINUTES))
        sides = (
            (side(season, h, "o"), side(season, h, "d")),
            (side(season, a, "o"), side(season, a, "d")),
        )

        margin, n_clipped = _play_game(rng, n, b_idx, sides, (level + home, level), table)
        for _ in range(MAX_OVERTIMES):
            tied = np.flatnonzero(margin == 0)
            if len(tied) == 0:
                break
            extra, c = _play_game(rng, n_ot, b_idx[tied], sides, (level + home, level), table)
            margin[tied] += extra
            n_clipped += c
        unresolved = int((margin == 0).sum())
        lo, hi = np.percentile(margin, [2.5, 97.5])
        rows.append(
            {
                "game_id": game_id,
                "p_home": float(((margin > 0).sum() + 0.5 * unresolved) / n_sims),
                "margin_mean": float(margin.mean()),
                "margin_lo": float(lo),
                "margin_hi": float(hi),
                "n_clipped": n_clipped,
                "n_unresolved": unresolved,
            }
        )
    out = pd.DataFrame(rows)
    out.attrs["seed"] = seed
    return out


# ---------------------------------------------------------------- baselines and scoring


def fit_rating_logistic(diff: FloatArray, home_win: FloatArray) -> tuple[float, float]:
    """Unpenalised logistic fit P(home win) = 1 / (1 + exp(-(a + b diff))); returns (a, b).

    Newton-Raphson on the log likelihood. Raises if the fit does not converge (separation).
    """
    x = np.column_stack([np.ones(len(diff)), np.asarray(diff, dtype="float64")])
    y = np.asarray(home_win, dtype="float64")
    beta = np.zeros(2)
    for _ in range(_NEWTON_STEPS):
        p = 1.0 / (1.0 + np.exp(-(x @ beta)))
        step = np.linalg.solve(x.T @ (x * (p * (1 - p))[:, None]), x.T @ (y - p))
        beta = beta + step
        if np.abs(step).max() < _NEWTON_TOL:
            return float(beta[0]), float(beta[1])
    raise ValueError("logistic fit did not converge (separation or too few games)")


def rating_logistic_prob(a: float, b: float, diff: FloatArray) -> FloatArray:
    """P(home win) from the fitted rating-only logistic."""
    return np.asarray(1.0 / (1.0 + np.exp(-(a + b * np.asarray(diff, dtype="float64")))))


def fit_margin_normal(pred_margin: FloatArray, margin: FloatArray) -> tuple[float, float]:
    """Home-court advantage and residual SD: (mean, SD with ddof=1) of margin - pred_margin."""
    resid = np.asarray(margin, dtype="float64") - np.asarray(pred_margin, dtype="float64")
    return float(resid.mean()), float(resid.std(ddof=1))


def normal_prob(pred_margin: FloatArray, hca: float, sigma: float) -> FloatArray:
    """P(home win) = Phi((pred_margin + hca) / sigma) for a normal margin."""
    return np.asarray(ndtr((np.asarray(pred_margin, dtype="float64") + hca) / sigma))


def _brier(p: FloatArray, y: FloatArray) -> FloatArray:
    return np.asarray((p - y) ** 2)


def score_probs(frame: pd.DataFrame, cols: Sequence[str], reference: str) -> pd.DataFrame:
    """Brier score and log loss of each probability column, per season and pooled ("both").

    ``frame`` has season, game_id, home_team_id, home_win (0/1) and one column per predictor.
    brier_diff = predictor - reference (positive = the reference is better); se_game is the iid
    SE of the mean paired Brier difference, se_team the CR1 SE clustered by home_team_id, and
    z = brier_diff / se_game. The reference row has a zero difference and NaN SEs and z.
    """
    _check_columns(frame, ("season", "game_id", "home_team_id", "home_win", *cols), "frame")
    if reference not in cols:
        raise ValueError(f"reference {reference!r} is not among the predictor columns")
    rows = []
    groups = [(str(s), g) for s, g in frame.groupby("season", sort=True)] + [("both", frame)]
    for season, g in groups:
        y = g["home_win"].to_numpy(dtype="float64")
        teams = g["home_team_id"].to_numpy()
        ref_brier = _brier(g[reference].to_numpy(dtype="float64"), y)
        for col in cols:
            p = g[col].to_numpy(dtype="float64")
            if np.isnan(p).any():
                raise ValueError(f"column {col!r} has NaN probabilities")
            q = np.clip(p, PROB_CLIP, 1 - PROB_CLIP)
            brier = _brier(p, y)
            d = brier - ref_brier
            is_ref = col == reference
            se_game = float("nan") if is_ref else float(d.std(ddof=1) / np.sqrt(len(d)))
            rows.append(
                {
                    "season": season,
                    "predictor": col,
                    "brier": float(brier.mean()),
                    "log_loss": float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q))),
                    "n": len(y),
                    "brier_diff": float(d.mean()),
                    "se_game": se_game,
                    "se_team": float("nan") if is_ref else _clustered_se(d, teams),
                    "z": float("nan") if is_ref or se_game == 0 else float(d.mean()) / se_game,
                }
            )
    return pd.DataFrame(rows)


def reliability(frame: pd.DataFrame, col: str, bins: int = 10) -> pd.DataFrame:
    """Calibration table: equal-width bins on [0, 1] of ``col`` against the home_win share.

    Columns bin, lo, hi, n, mean_pred, observed (NaN in an empty bin). p = 1 is in the last bin.
    """
    _check_columns(frame, (col, "home_win"), "frame")
    p = frame[col].to_numpy(dtype="float64")
    if not ((p >= 0) & (p <= 1)).all():  # also False for NaN
        raise ValueError(f"column {col!r} has NaN or out-of-range probabilities")
    y = frame["home_win"].to_numpy(dtype="float64")
    which = np.minimum((p * bins).astype("int64"), bins - 1)
    rows = []
    for k in range(bins):
        hit = which == k
        rows.append(
            {
                "bin": k,
                "lo": k / bins,
                "hi": (k + 1) / bins,
                "n": int(hit.sum()),
                "mean_pred": float(p[hit].mean()) if hit.any() else float("nan"),
                "observed": float(y[hit].mean()) if hit.any() else float("nan"),
            }
        )
    return pd.DataFrame(rows)
