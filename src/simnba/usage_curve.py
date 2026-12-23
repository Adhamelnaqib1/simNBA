"""Usage-efficiency curve (Phase 3, M4): within-player g(usg) with a cluster-bootstrap band.

Data tiers used: box (LeagueDashPlayerStats base + advanced, 1996-97+) for the curve, and
play-by-play (PlayByPlayV3, 1996-97+) only to fit the free-throw trip coefficient k.

Model, per player-season, weighted by attempts ``fga + k*fta``::

    eff_it = alpha_i + delta_t + g(usg_it) + a1*age + a2*age^2,   eff = pts / (2*(fga + k*fta))

Age is season minus birth year, so alpha_i + delta_t already absorb the linear term a1*age; only
the standardised age^2 column is fitted (a test shows g is unchanged by adding linear age).
This holds up to data glitches (3 of 2,053 multi-season players have a one-year jump).

Caveat: usage is endogenous (coaches give usage to players who are hot or well matched), so
the curve is descriptive within a player, not causal.

g is identified only up to a constant because alpha_i absorbs it; it is anchored so that
g(weighted median usage) = 0. Slopes are in efficiency per unit of usage fraction (0.01 = 1
usage point).

Solving: the full fixed-effects WLS is solved exactly by absorbing the player effects
(Frisch-Waugh: demean every column and the response within player, using the attempt weights,
then solve the small dense system for the curve, season and age terms). This equals the sparse
player + season dummy design solved by ``lsqr`` (a test checks it) but is exact and fast enough
to bootstrap 200 times. ``rcond`` in the least-squares call is only a numerical guard.

Basis choice: 5-fold GroupKFold by player on the within-player regression. Held-out players
have no known alpha, so each fold fits the demeaned regression on the training players and
scores the held-out rows after demeaning them within player too (attempt-weighted MSE of the
demeaned eff). Players with a single row carry no within-player information and are not scored.
Knots, centre, scale and age standardisation are recomputed from each fold's training rows.
The per-fold MSEs and the paired SE of each basis's fold-wise difference from the chosen basis
are kept on the curve; the bases are close to a statistical tie on real data.

Band: the player-cluster bootstrap repeats the whole selection in every draw (the basis CV is
re-run on the drawn sample, each drawn player being its own group) and fits the winning basis
with the point fit's centre, scale and knots. So the band carries basis-selection uncertainty;
``band["basis_freq"]`` records how often each basis won.

k counts flagrant and clear-path "1 of N" free throws as trips even though the possession is
retained. They are about 0.5% of free throws, so the effect on k is negligible.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.model_selection import GroupKFold

from simnba.config import HELDOUT_SEASONS, PBP_BACKFILL_FIRST_SEASON, SEED, season_start_year

FloatArray = npt.NDArray[np.float64]

BASES = ("linear", "quadratic", "spline")
FIRST_BOX_YEAR = 1996  # LeagueDashPlayerStats (usg_pct) starts in 1996-97
FIRST_PBP_YEAR = season_start_year(PBP_BACKFILL_FIRST_SEASON)  # k is fitted on the PBP era
# Phase 3 plan: every season from the first held-out one on is held out of every fit.
FIRST_HELDOUT_YEAR = min(season_start_year(s) for s in HELDOUT_SEASONS)
N_FOLDS = 5
N_BOOT = 200
SPLINE_QUANTILES = (0.25, 0.50, 0.75)  # the plan's interior knot quantiles
GRID_QUANTILES = tuple(float(q) for q in np.linspace(0.05, 0.95, 19))  # reporting grid only
BAND_PERCENTILES = (2.5, 97.5)
_LSTSQ_RCOND = 1e-10  # numerical rank cutoff (collinear age terms), not a modelling choice
TIERS = ("box",)

_FT_RE = re.compile(r"^Free Throw(?: (Technical|Flagrant|Clear Path))?(?: ([1-3]) of ([1-3]))?$")
# Old-PBP label of the first shot of a flagrant pair (no "n of m"); see classify_ft_sub_type.
_BARE_CLEAR_PATH = "Free Throw Clear Path"


# ---------------------------------------------------------------- free-throw trips


def classify_ft_sub_type(sub_type: str) -> bool:
    """Return True when a free-throw event is the first shot of a 2- or 3-shot trip.

    Regular, flagrant and clear-path "1 of 2" / "1 of 3" start a possession-using trip.
    "1 of 1" (an and-one; the FGA already counts) and technical free throws do not. A bare
    "Free Throw Clear Path" (the first shot of an old-PBP flagrant pair) does not either: its
    "Flagrant 1 of 2" partner starts the trip. Any other pattern, including a bare "Free Throw"
    or "Free Throw Flagrant", raises so a new sub_type cannot be silently misread.
    """
    match = _FT_RE.match(sub_type)
    if match is None:
        raise ValueError(f"unknown free-throw sub_type {sub_type!r}")
    kind, number, total = match.groups()
    if kind == "Technical":
        return False
    if number is None or total is None:
        if sub_type == _BARE_CLEAR_PATH:
            return False
        raise ValueError(f"unknown free-throw sub_type {sub_type!r}")
    if int(number) > int(total):
        raise ValueError(f"unknown free-throw sub_type {sub_type!r}")
    return number == "1" and total in ("2", "3")


def count_ft_trips(pbp: pd.DataFrame) -> pd.DataFrame:
    """Count free-throw attempts and possession-using trips per (season, person_id)."""
    ft = pbp.loc[pbp["action_type"] == "Free Throw", ["season", "person_id", "sub_type"]]
    kinds = {s: classify_ft_sub_type(s) for s in ft["sub_type"].unique()}
    ft = ft.assign(trip=ft["sub_type"].map(kinds).astype("int64"))
    counts = ft.groupby(["season", "person_id"], as_index=False).agg(
        fta=("trip", "size"), trips=("trip", "sum")
    )
    return counts


def fit_ft_trip_coef(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> float:
    """Fit k = sum(trips*FTA) / sum(FTA^2): least squares of trips on FTA through the origin.

    One observation per player-season over ``seasons`` (training seasons only). Replaces the
    conventional 0.44. Fitted once over the PBP era and applied to every season (disclosed).
    """
    _check_seasons(seasons, FIRST_PBP_YEAR, "play-by-play")
    _check_not_heldout(seasons)
    marks = ", ".join("?" for _ in seasons)
    pbp = con.execute(
        "SELECT season, person_id, action_type, sub_type FROM raw_playbyplayv3__playbyplay "
        f"WHERE action_type = 'Free Throw' AND season IN ({marks})",
        list(seasons),
    ).df()
    counts = count_ft_trips(pbp)
    if counts.empty:
        raise ValueError(f"no free-throw events for seasons {list(seasons)}")
    fta = counts["fta"].to_numpy(dtype="float64")
    trips = counts["trips"].to_numpy(dtype="float64")
    return float(np.sum(trips * fta) / np.sum(fta**2))


def _check_not_heldout(seasons: Sequence[str]) -> None:
    for season in seasons:
        if season_start_year(season) >= FIRST_HELDOUT_YEAR:
            raise ValueError(f"season {season} is held-out and cannot be a training season")


def _check_seasons(seasons: Sequence[str], first_year: int, tier: str) -> None:
    if not seasons:
        raise ValueError("seasons must not be empty")
    for season in seasons:
        if season_start_year(season) < first_year:
            raise ValueError(f"season {season} is before the first {tier} season ({first_year})")


# ---------------------------------------------------------------- usage frame

_FRAME_COLUMNS = ("season", "player_id", "usg", "age", "pts", "fga", "fta", "attempts", "eff")


def usage_frame(con: duckdb.DuckDBPyConnection, seasons: Sequence[str], k: float) -> pd.DataFrame:
    """Player-season frame (box tier, 1996-97+) with eff = pts / (2*(fga + k*fta)).

    usg comes from the advanced view, the rest from the base view; each must hold one row per
    (season, player_id). Rows with zero attempts or a missing usg/age are dropped and counted
    in ``frame.attrs`` (``n_dropped_zero_attempts``, ``n_dropped_missing``), as are the rows
    of either view without a partner in the inner merge (``n_dropped_unmerged``);
    ``ft_trip_coef`` records k.
    """
    _check_seasons(seasons, FIRST_BOX_YEAR, "box")
    marks = ", ".join("?" for _ in seasons)
    params = list(seasons)
    base = con.execute(
        "SELECT season, player_id, age, pts, fga, fta FROM raw_leaguedashplayerstats__base "
        f"WHERE season IN ({marks})",
        params,
    ).df()
    adv = con.execute(
        "SELECT season, player_id, usg_pct AS usg FROM raw_leaguedashplayerstats__advanced "
        f"WHERE season IN ({marks})",
        params,
    ).df()
    for name, df in (("base", base), ("advanced", adv)):
        if df.duplicated(["season", "player_id"]).any():
            raise ValueError(f"{name} view has more than one row per (season, player_id)")
    frame = base.merge(adv, on=["season", "player_id"], how="inner", validate="one_to_one")
    n_unmerged = len(base) + len(adv) - 2 * len(frame)
    for col in ("age", "pts", "fga", "fta", "usg"):
        frame[col] = frame[col].astype("float64")
    n_missing = int(frame[["age", "pts", "fga", "fta", "usg"]].isna().any(axis=1).sum())
    frame = frame.dropna(subset=["age", "pts", "fga", "fta", "usg"])
    frame["attempts"] = frame["fga"] + k * frame["fta"]
    n_zero = int((frame["attempts"] <= 0).sum())
    frame = frame[frame["attempts"] > 0].copy()
    frame["eff"] = frame["pts"] / (2.0 * frame["attempts"])
    frame = frame[list(_FRAME_COLUMNS)].sort_values(["season", "player_id"]).reset_index(drop=True)
    frame.attrs.update(
        ft_trip_coef=float(k),
        n_dropped_zero_attempts=n_zero,
        n_dropped_missing=n_missing,
        n_dropped_unmerged=n_unmerged,
    )
    return frame


# ---------------------------------------------------------------- basis


def _weighted_quantile(values: FloatArray, weights: FloatArray, q: float) -> float:
    order = np.argsort(values, kind="stable")
    v, w = values[order], weights[order]
    cum = (np.cumsum(w) - 0.5 * w) / np.sum(w)
    return float(np.interp(q, cum, v))


def _positive_part_cubed(x: FloatArray, knot: float) -> FloatArray:
    return np.maximum(x - knot, 0.0) ** 3


def _basis_columns(basis: str, z: FloatArray, knots: Sequence[float]) -> FloatArray:
    """Basis columns of g at standardised usage ``z`` (no intercept, not yet anchored).

    The spline is the natural cubic spline of Hastie, Tibshirani and Friedman (ESL 5.2.1) on
    knots (boundary min, three interior quantiles, boundary max): linear beyond the boundary
    knots, four columns without the intercept.
    """
    if basis == "linear":
        return z[:, None]
    if basis == "quadratic":
        return np.column_stack([z, z**2])
    if basis == "spline":
        xi = list(knots)
        last = xi[-1]

        def d(k: int) -> FloatArray:
            num = _positive_part_cubed(z, xi[k]) - _positive_part_cubed(z, last)
            return num / (last - xi[k])

        cols = [z] + [d(k) - d(len(xi) - 2) for k in range(len(xi) - 2)]
        return np.column_stack(cols)
    raise ValueError(f"unknown basis {basis!r}; expected one of {BASES}")


def _basis_derivative(basis: str, z: FloatArray, knots: Sequence[float]) -> FloatArray:
    """d(basis columns)/dz, matching ``_basis_columns``."""
    if basis == "linear":
        return np.ones((len(z), 1))
    if basis == "quadratic":
        return np.column_stack([np.ones_like(z), 2.0 * z])
    if basis == "spline":
        xi = list(knots)
        last = xi[-1]

        def dd(k: int) -> FloatArray:
            num = np.maximum(z - xi[k], 0.0) ** 2 - np.maximum(z - last, 0.0) ** 2
            return np.asarray(3.0 * num / (last - xi[k]), dtype="float64")

        cols = [np.ones_like(z)] + [dd(k) - dd(len(xi) - 2) for k in range(len(xi) - 2)]
        return np.column_stack(cols)
    raise ValueError(f"unknown basis {basis!r}; expected one of {BASES}")


@dataclass(frozen=True)
class _Spec:
    """Transform fixed from a set of training rows."""

    center: float  # weighted median usage = anchor
    scale: float  # weighted sd of usage
    knots: tuple[float, ...]  # spline knots in z units
    age_mean: float
    age_sd: float
    seasons: tuple[str, ...]  # dummy levels; the first is the reference


def _make_spec(usg: FloatArray, age: FloatArray, season: npt.NDArray[Any], w: FloatArray) -> _Spec:
    center = _weighted_quantile(usg, w, 0.5)
    mean = float(np.average(usg, weights=w))
    scale = float(np.sqrt(np.average((usg - mean) ** 2, weights=w)))
    z = (usg - center) / scale
    knots = (
        float(z.min()),
        *(_weighted_quantile(z, w, q) for q in SPLINE_QUANTILES),
        float(z.max()),
    )
    if any(b <= a for a, b in zip(knots, knots[1:], strict=False)):
        raise ValueError("spline knots are not strictly increasing; usage has too little spread")
    age_mean = float(np.average(age, weights=w))
    age_sd = float(np.sqrt(np.average((age - age_mean) ** 2, weights=w)))
    return _Spec(center, scale, knots, age_mean, age_sd, tuple(sorted(set(season.tolist()))))


def _design(
    spec: _Spec,
    basis: str,
    usg: FloatArray,
    age: FloatArray,
    season: npt.NDArray[Any],
) -> FloatArray:
    """Columns: anchored g basis, standardised age^2, season dummies (first level dropped).

    Linear age is left out: alpha_i + delta_t absorb it (age = season - birth year) up to data
    glitches (3 of 2,053 multi-season players have a one-year jump).
    """
    z = (usg - spec.center) / spec.scale
    anchored = _basis_columns(basis, z, spec.knots) - _basis_columns(basis, np.zeros(1), spec.knots)
    a = (age - spec.age_mean) / spec.age_sd
    dummies = np.column_stack([(season == s).astype("float64") for s in spec.seasons[1:]])
    return np.column_stack([anchored, a**2, dummies])


# ---------------------------------------------------------------- within-player WLS


def _within(
    mat: FloatArray, w: FloatArray, codes: npt.NDArray[np.int64], n_groups: int
) -> FloatArray:
    """Subtract each group's attempt-weighted mean from every column of ``mat``."""
    totals = np.bincount(codes, weights=w, minlength=n_groups)
    totals = np.where(totals > 0, totals, 1.0)
    cols = mat.reshape(len(mat), -1)
    means = np.column_stack(
        [
            np.bincount(codes, weights=w * cols[:, j], minlength=n_groups) / totals
            for j in range(cols.shape[1])
        ]
    )
    return (cols - means[codes]).reshape(mat.shape)


def _solve_within(
    x: FloatArray, y: FloatArray, w: FloatArray, codes: npt.NDArray[np.int64], n_groups: int
) -> FloatArray:
    """Exact WLS with player fixed effects: demean within player, then least squares."""
    xd = _within(x, w, codes, n_groups)
    yd = _within(y, w, codes, n_groups)
    sw = np.sqrt(w)
    beta = np.linalg.lstsq(xd * sw[:, None], yd * sw, rcond=_LSTSQ_RCOND)[0]
    return beta.astype("float64")


@dataclass(frozen=True)
class _Arrays:
    usg: FloatArray
    age: FloatArray
    season: npt.NDArray[Any]
    eff: FloatArray
    w: FloatArray
    codes: npt.NDArray[np.int64]
    n_groups: int


def _arrays(frame: pd.DataFrame) -> _Arrays:
    codes, uniques = pd.factorize(frame["player_id"])
    return _Arrays(
        usg=frame["usg"].to_numpy(dtype="float64"),
        age=frame["age"].to_numpy(dtype="float64"),
        season=frame["season"].to_numpy(),
        eff=frame["eff"].to_numpy(dtype="float64"),
        w=frame["attempts"].to_numpy(dtype="float64"),
        codes=codes.astype("int64"),
        n_groups=len(uniques),
    )


def _subset(a: _Arrays, rows: npt.NDArray[np.int64]) -> _Arrays:
    codes, uniques = pd.factorize(a.codes[rows])
    return _Arrays(
        a.usg[rows], a.age[rows], a.season[rows], a.eff[rows], a.w[rows],
        codes.astype("int64"), len(uniques),
    )  # fmt: skip


def _fit_basis(a: _Arrays, basis: str, spec: _Spec) -> FloatArray:
    x = _design(spec, basis, a.usg, a.age, a.season)
    return _solve_within(x, a.eff, a.w, a.codes, a.n_groups)


def _n_basis(basis: str, spec: _Spec) -> int:
    return int(_basis_columns(basis, np.zeros(1), spec.knots).shape[1])


def _cv_folds(
    a: _Arrays, groups: npt.NDArray[np.int64] | None = None
) -> tuple[dict[str, FloatArray], FloatArray]:
    """Per-fold held-out within-player SSE per basis, and per-fold weight (5-fold GroupKFold).

    ``groups`` assigns rows to folds (default: the player codes). In a bootstrap draw it must be
    the original player id, so every copy of a resampled player lands in the same fold; the
    per-copy codes in ``a`` are still used for the within-player demeaning.
    """
    sse: dict[str, list[float]] = {basis: [] for basis in BASES}
    weights: list[float] = []
    splitter = GroupKFold(n_splits=N_FOLDS)
    for tr, te in splitter.split(a.usg, groups=a.codes if groups is None else groups):
        train, test = _subset(a, tr), _subset(a, te)
        spec = _make_spec(train.usg, train.age, train.season, train.w)
        keep = np.isin(test.season, list(spec.seasons))
        counts = np.bincount(test.codes, minlength=test.n_groups)
        keep &= counts[test.codes] >= 2  # single-row players have no within-player signal
        test = _subset(test, np.flatnonzero(keep))
        weights.append(float(test.w.sum()))
        y_dm = _within(test.eff, test.w, test.codes, test.n_groups)
        for basis in BASES:
            beta = _fit_basis(train, basis, spec)
            x_dm = _within(_design(spec, basis, test.usg, test.age, test.season),
                           test.w, test.codes, test.n_groups)  # fmt: skip
            resid = y_dm - x_dm @ beta
            sse[basis].append(float(np.sum(test.w * resid**2)))
    return {b: np.array(v) for b, v in sse.items()}, np.array(weights)


def _choose_basis(sse: dict[str, FloatArray], weights: FloatArray) -> tuple[str, dict[str, float]]:
    """Return the basis with the lowest pooled held-out MSE, and every basis's pooled MSE."""
    mse = {basis: float(sse[basis].sum() / weights.sum()) for basis in BASES}
    return min(BASES, key=lambda b: mse[b]), mse


def _paired_diff_se(
    sse: dict[str, FloatArray], weights: FloatArray, chosen: str
) -> dict[str, float]:
    """SE of each basis's fold-wise MSE difference from ``chosen`` (0.0 for the chosen one).

    The SE is the standard error of the mean of 5 fold differences, so it has 4 degrees of
    freedom. The mean of the fold MSEs differs slightly from the pooled ``cv_mse``, which weights
    folds by attempts.
    """
    fold_mse = {b: sse[b] / weights for b in BASES}
    out = {}
    for basis in BASES:
        diff = fold_mse[basis] - fold_mse[chosen]
        out[basis] = 0.0 if basis == chosen else float(np.std(diff, ddof=1) / np.sqrt(len(diff)))
    return out


# ---------------------------------------------------------------- the curve


@dataclass(frozen=True)
class UsageCurve:
    """Fitted within-player usage-efficiency curve g, anchored at g(anchor_usg) = 0.

    ``coef`` multiplies the anchored basis columns of z = (usg - center) / scale. ``band``
    holds the 2.5/97.5% cluster-bootstrap band of g on ``grid`` (g_lo, g_hi) and of the slope at
    the anchor (slope_lo, slope_hi, slope_se, slope_median), ``slope_by_basis`` (the anchor slope
    of each basis fitted on all training rows), plus ``basis_freq``, the share of bootstrap draws
    in which each basis won the CV. ``cv_fold_mse`` holds the per-fold held-out MSE per basis and
    ``cv_diff_se`` the paired SE of each basis's fold-wise difference from the chosen basis.
    Data tiers: box (``TIERS``); k is estimated from play-by-play (``k_tier``).
    """

    basis: str
    knots: tuple[float, ...]
    center: float
    scale: float
    coef: tuple[float, ...]
    band: dict[str, Any]
    k: float
    seed: int
    n_boot: int
    train_seasons: tuple[str, ...]
    cv_mse: dict[str, float]
    cv_fold_mse: dict[str, list[float]]
    cv_diff_se: dict[str, float]
    n_rows: int
    n_players: int
    tiers: tuple[str, ...] = TIERS
    k_tier: str = "pbp"  # k comes from play-by-play, whatever tier the frame itself uses
    # Run provenance, stamped by the Phase 3 runner (``dataclasses.replace``) before saving.
    git_commit: str = "unknown"
    wall_seconds: float = 0.0

    @property
    def anchor_usg(self) -> float:
        """Usage at which g is pinned to zero (attempt-weighted median of training usage)."""
        return self.center

    def predict(self, usg: FloatArray | Sequence[float]) -> FloatArray:
        """g at ``usg`` (usage as a fraction), anchored so g(anchor_usg) = 0."""
        z = (np.asarray(usg, dtype="float64") - self.center) / self.scale
        cols = _basis_columns(self.basis, z, self.knots) - _basis_columns(
            self.basis, np.zeros(1), self.knots
        )
        return np.asarray(cols @ np.asarray(self.coef), dtype="float64")

    def slope_at(self, usg: float) -> float:
        """dg/d(usg) at ``usg``, in efficiency per unit of usage fraction."""
        z = np.array([(usg - self.center) / self.scale])
        deriv = _basis_derivative(self.basis, z, self.knots)[0]
        return float(deriv @ np.asarray(self.coef) / self.scale)

    def save(self, path: Path) -> None:
        """Write the curve (basis, knots, coefficients, band, k, seed, seasons) as JSON."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2, sort_keys=True))

    @classmethod
    def load(cls, path: Path) -> "UsageCurve":
        """Read a curve written by ``save``."""
        raw = json.loads(path.read_text())
        raw["knots"] = tuple(raw["knots"])
        raw["coef"] = tuple(raw["coef"])
        raw["train_seasons"] = tuple(raw["train_seasons"])
        raw["tiers"] = tuple(raw["tiers"])
        return cls(**raw)


def _grid_and_curve(a: _Arrays, spec: _Spec) -> tuple[FloatArray, FloatArray]:
    grid = np.array([_weighted_quantile(a.usg, a.w, q) for q in GRID_QUANTILES])
    z_grid = (grid - spec.center) / spec.scale
    return grid, z_grid


def _g_and_slope(
    basis: str, spec: _Spec, beta: FloatArray, z_grid: FloatArray
) -> tuple[FloatArray, float]:
    nb = _n_basis(basis, spec)
    coef = beta[:nb]
    cols = _basis_columns(basis, z_grid, spec.knots) - _basis_columns(
        basis, np.zeros(1), spec.knots
    )
    slope = _basis_derivative(basis, np.zeros(1), spec.knots)[0] @ coef / spec.scale
    return cols @ coef, float(slope)


def _bootstrap(
    a: _Arrays, spec: _Spec, z_grid: FloatArray, seed: int, n_boot: int
) -> tuple[FloatArray, FloatArray, dict[str, float]]:
    """Player-cluster bootstrap that re-runs the basis selection in every draw.

    Each draw picks its CV-best basis on the drawn sample and fits it with the point fit's
    ``spec`` (centre, scale, knots), so g is always on the same anchor. Returns the g draws, the
    slope draws and how often each basis was selected.
    """
    rng = np.random.default_rng(seed)
    order = np.argsort(a.codes, kind="stable")
    sizes = np.bincount(a.codes, minlength=a.n_groups)
    starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    g_draws = np.empty((n_boot, len(z_grid)))
    slopes = np.empty(n_boot)
    wins = dict.fromkeys(BASES, 0)
    for b in range(n_boot):
        draw = rng.integers(0, a.n_groups, size=a.n_groups)
        rows = np.concatenate([order[starts[p] : starts[p] + sizes[p]] for p in draw])
        # A player drawn twice is two independent units, so each draw gets its own code.
        codes = np.repeat(np.arange(a.n_groups), sizes[draw]).astype("int64")
        boot = _Arrays(a.usg[rows], a.age[rows], a.season[rows], a.eff[rows], a.w[rows],
                       codes, a.n_groups)  # fmt: skip
        # Folds are split by the ORIGINAL player id: copies of one player must not straddle
        # train and test, which would favour the more flexible basis.
        basis, _ = _choose_basis(*_cv_folds(boot, np.repeat(draw, sizes[draw]).astype("int64")))
        wins[basis] += 1
        beta = _fit_basis(boot, basis, spec)
        g_draws[b], slopes[b] = _g_and_slope(basis, spec, beta, z_grid)
    return g_draws, slopes, {basis: wins[basis] / n_boot for basis in BASES}


def fit_usage_curve(
    frame: pd.DataFrame,
    *,
    train: Sequence[str],
    seed: int = SEED,
    n_boot: int = N_BOOT,
    k: float | None = None,
) -> UsageCurve:
    """Fit g on the ``train`` seasons of ``frame`` (other rows are never used).

    The basis is chosen by GroupKFold CV, the band by a player-cluster bootstrap of ``n_boot``
    draws seeded with ``seed``. ``k`` defaults to ``frame.attrs["ft_trip_coef"]`` (set by
    ``usage_frame``) and is stored in the curve. Seasons in ``config.HELDOUT_SEASONS`` (2024-25
    onwards) are held out and raise.
    """
    if not train:
        raise ValueError("train must not be empty")
    _check_not_heldout(train)
    if k is None:
        k = frame.attrs.get("ft_trip_coef")
    if k is None:
        raise ValueError("k unknown: pass k or build the frame with usage_frame (ft_trip_coef)")
    missing = [c for c in _FRAME_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"frame is missing columns {missing}")
    rows = frame[frame["season"].isin(list(train))].reset_index(drop=True)
    absent = sorted(set(train) - set(rows["season"]))
    if absent:
        raise ValueError(f"no rows for training seasons {absent}")
    a = _arrays(rows)
    fold_sse, fold_w = _cv_folds(a)
    basis, cv = _choose_basis(fold_sse, fold_w)
    spec = _make_spec(a.usg, a.age, a.season, a.w)
    beta = _fit_basis(a, basis, spec)
    nb = _n_basis(basis, spec)
    grid, z_grid = _grid_and_curve(a, spec)
    g_draws, slopes, basis_freq = _bootstrap(a, spec, z_grid, seed, n_boot)
    g_lo, g_hi = np.percentile(g_draws, BAND_PERCENTILES, axis=0)
    slope_lo, slope_hi = np.percentile(slopes, BAND_PERCENTILES)
    # Each basis fitted on all training rows with the point fit's spec: the CV winner is close
    # to a tie on real data, so the report shows what every basis says about the slope.
    slope_by_basis = {b: _g_and_slope(b, spec, _fit_basis(a, b, spec), z_grid)[1] for b in BASES}
    band = {
        "grid": grid.tolist(),
        "g_lo": g_lo.tolist(),
        "g_hi": g_hi.tolist(),
        "slope_lo": float(slope_lo),
        "slope_hi": float(slope_hi),
        "slope_se": float(np.std(slopes, ddof=1)),
        "slope_median": float(np.median(slopes)),
        "slope_by_basis": slope_by_basis,
        "percentiles": list(BAND_PERCENTILES),
        "basis_freq": basis_freq,
    }
    return UsageCurve(
        basis=basis,
        knots=spec.knots,
        center=spec.center,
        scale=spec.scale,
        coef=tuple(float(c) for c in beta[:nb]),
        band=band,
        k=float(k),
        seed=seed,
        n_boot=n_boot,
        train_seasons=tuple(train),
        cv_mse=cv,
        cv_fold_mse={b: (fold_sse[b] / fold_w).tolist() for b in BASES},
        cv_diff_se=_paired_diff_se(fold_sse, fold_w, basis),
        n_rows=len(rows),
        n_players=a.n_groups,
    )


# ---------------------------------------------------------------- validation


def validate_usage_curve(
    curve: UsageCurve, frame: pd.DataFrame, heldout_pairs: Sequence[tuple[str, str]]
) -> pd.DataFrame:
    """Held-out check of the curve's shape against carrying last season's efficiency over.

    Each pair is (prior season, target season). For players in both, the model predicts
    eff_target = eff_prior + g(usg_target) - g(usg_prior) and the baseline predicts eff_prior.
    It is a conditional test: it uses the actual held-out usage. Metric: RMSE weighted by the
    target-season attempts. Rows: ``usage_curve`` and ``carry_over`` (rmse, n; se is NaN) and
    ``difference`` (carry_over rmse - usage_curve rmse, so positive favours the curve; ``se`` is
    the paired standard error of that difference from per-player squared-error differences).
    """
    if not heldout_pairs:
        raise ValueError("heldout_pairs must not be empty")
    trained = set(curve.train_seasons)
    parts = []
    for prior, target in heldout_pairs:
        if prior == target:
            raise ValueError(f"prior and target seasons must differ, got {prior!r} twice")
        if target in trained:
            raise ValueError(f"target season {target} was in the curve's training seasons")
        p = frame[frame["season"] == prior]
        t = frame[frame["season"] == target]
        parts.append(p.merge(t, on="player_id", suffixes=("_p", "_t"), validate="one_to_one"))
    both = pd.concat(parts, ignore_index=True)
    if both.empty:
        raise ValueError("no players appear in both seasons of the held-out pairs")
    w = both["attempts_t"].to_numpy(dtype="float64")
    eff_t = both["eff_t"].to_numpy(dtype="float64")
    eff_p = both["eff_p"].to_numpy(dtype="float64")
    pred = (
        eff_p
        + curve.predict(both["usg_t"].to_numpy(dtype="float64"))
        - curve.predict(both["usg_p"].to_numpy(dtype="float64"))
    )
    se_model = (eff_t - pred) ** 2
    se_base = (eff_t - eff_p) ** 2
    mse_model = float(np.average(se_model, weights=w))
    mse_base = float(np.average(se_base, weights=w))
    d = se_base - se_model
    d_mean = float(np.average(d, weights=w))
    se_mse = float(np.sqrt(np.sum(w**2 * (d - d_mean) ** 2)) / np.sum(w))
    rmse_model, rmse_base = np.sqrt(mse_model), np.sqrt(mse_base)
    n = len(both)
    return pd.DataFrame(
        {
            "model": ["usage_curve", "carry_over", "difference"],
            "rmse": [rmse_model, rmse_base, rmse_base - rmse_model],
            "n": [n, n, n],
            # delta method: d(rmse) = d(mse) / (rmse_base + rmse_model)
            "se": [np.nan, np.nan, se_mse / (rmse_base + rmse_model)],
        }
    )
