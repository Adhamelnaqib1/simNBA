"""System-factor model: how a role-r player's per-100 stat s moves with team style axes.

For one stat s (plan M2, as amended 2026-12-19), over units u = player-team-season rows of
`exposure.player_exposure`:

    log E[y_u] = log(poss_u / 100) + alpha_player + delta_season + a2 * agez_u**2
                 + sum_{r,j} p_r(u) * axis_j(u) * beta_{r,j}

p_r is the player-season's modern-role probability (Phase 2 `roles_assign`, the `best_tier` row),
axis_j the team-season style axis score on the stat's side (Phase 2 `systems_assign`, system tier
"box" by default, "full" for the 2013-14+ sensitivity fit). w_{r,j} = exp(beta_{r,j}) is the
multiplicative factor on s for a role-r player per +1 unit of team style axis j (the Phase 2
axes are raw PCA scores, not whitened); per +1 SD of the axis it is w**sd_j, with sd_j from
`identification`. A league-average team (all axes 0) has w = 1 for every role. Only the beta
terms are penalized (L2, toward 0, i.e. w = 1.0); lambda is chosen by 5-fold GroupKFold by
unit, so each held-out unit's player effect comes from that player's other units and the CV
score measures the within-player system terms. Linear age is not in the model: it is collinear
with the player and season effects (age-period-cohort identity). A unit missing a role, an
axis score, an age or a stat, or with poss <= 0, is excluded and counted, never imputed.

Training seasons only: `build_design` raises for any held-out season (`config.HELDOUT_SEASONS`).
"""

from __future__ import annotations

import re
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import sparse

from simnba import glm
from simnba.config import HELDOUT_SEASONS, season_start_year
from simnba.exposure import COUNT_STATS

FloatArray = npt.NDArray[np.float64]

# Stats scored on the team's defensive system; everything else uses the offensive one (plan M2).
_DEFENSIVE_STATS = frozenset({"dreb", "stl", "blk", "pf"})

# Reporting thresholds from the plan (M2 identification), not model parameters: nothing is
# fitted or shrunk with them.
MOVER_ROLE_CUTOFF = 0.5  # a unit counts toward role r when p_r >= this
MIN_MOVERS = 20  # a (role, axis) cell with fewer movers is flagged
MAIN_TERM_MASS = 0.8  # "main" roles: the fewest whose exposure mass reaches this share

_EXCLUSION_ORDER = (
    "nonpositive_poss",
    "missing_stat",
    "missing_role",
    "missing_axes",
    "missing_age",
    "all_zero_player",
)
_ROLE_RE = re.compile(r"^modern_p_(\d+)$")
_AXIS_RE = re.compile(r"^axis_(\d+)$")
_UNIT_KEY = ["season", "player_id", "team_id"]
_COACH_TIER = "box"


def side_for(stat: str) -> str:
    """Return the system side ("D" or "O") whose style axes drive `stat`."""
    return "D" if stat in _DEFENSIVE_STATS else "O"


@dataclass(frozen=True)
class Design:
    """Sparse GLM design for one stat, with everything needed to predict a new unit.

    Column order: one per player (`a_<player_id>`), one per season but the first
    (`d_<season>`), `age2`, then the K*J role-by-axis terms (`b_r<r>_j<j>`), only the last
    penalized. `terms[k] = (r, j)` with r 0-based role and j 1-based axis. A new unit's linear
    predictor is log(poss/100) + alpha[player] + delta[season] + a2 * ((age - age_center) /
    age_scale)**2 + sum_{r,j} p_r * axis_j * beta[r, j].
    """

    x: sparse.csr_matrix
    y: FloatArray
    offset: FloatArray
    penalized: npt.NDArray[np.bool_]
    groups_unit: npt.NDArray[np.int64]
    groups_player: npt.NDArray[np.int64]
    columns: list[str]
    players: list[int]
    seasons: list[str]
    terms: list[tuple[int, int]]
    stat: str
    side: str
    system_tier: str
    age_center: float
    age_scale: float
    n_excluded: dict[str, int]
    units: pd.DataFrame
    all_zero_players: list[int]
    axis_columns: list[str]

    @property
    def term_start(self) -> int:
        """Index of the first role-by-axis column."""
        return len(self.players) + max(len(self.seasons) - 1, 0) + 1


@dataclass(frozen=True)
class FactorFitBase:
    """The design and GLM fit shared by the system-factor fit and its ablation.

    Both classes read one coefficient layout: player effects, then season effects (the first
    season is the reference), then the squared age term, then any role-by-axis terms. The
    readers of that shared layout live here once, so the two models cannot drift apart.
    """

    design: Design
    fit: glm.PoissonFit

    def alpha(self) -> dict[int, float]:
        """Player effects by player_id."""
        return {p: float(self.fit.coef[i]) for i, p in enumerate(self.design.players)}

    def delta(self) -> dict[str, float]:
        """Season effects by season; the first season is the reference (0)."""
        d = self.design
        n_p = len(d.players)
        out = {d.seasons[0]: 0.0}
        for k, season in enumerate(d.seasons[1:]):
            out[season] = float(self.fit.coef[n_p + k])
        return out

    def age2(self) -> float:
        """Coefficient on the squared standardised age."""
        return float(self.fit.coef[self.design.term_start - 1])


@dataclass(frozen=True)
class FactorFit(FactorFitBase):
    """A fitted system-factor model with its CV, overdispersion and bootstrap draws.

    `boot` holds B x n_terms bootstrap draws of beta (NaN rows for replicates that did not
    converge, counted in `n_boot_failed`). `pearson_phi` is Pearson chi2 / (n - p).
    """

    lam: float
    cv_table: pd.DataFrame
    lam_at_edge: bool
    boot: FloatArray
    n_boot_failed: int
    cv_nonconverged_at_best: int
    pearson_phi: float
    seed: int
    B: int

    def beta(self) -> dict[tuple[int, int], float]:
        """Role-by-axis coefficients on the log scale, keyed (r, j)."""
        d = self.design
        coef = self.fit.coef[d.term_start :]
        return {t: float(coef[k]) for k, t in enumerate(d.terms)}


def _check_not_heldout(seasons: Sequence[str]) -> None:
    first_heldout = min(season_start_year(s) for s in HELDOUT_SEASONS)
    bad = sorted(s for s in set(seasons) if season_start_year(s) >= first_heldout)
    if bad:
        raise ValueError(f"held-out seasons {bad} must not enter the system-factor model")


def _numbered(columns: pd.Index, pattern: re.Pattern[str]) -> list[tuple[int, str]]:
    found = [(int(m.group(1)), c) for c in columns if (m := pattern.match(str(c)))]
    return sorted(found)


def _unique_index(frame: pd.DataFrame, keys: list[str], what: str) -> pd.DataFrame:
    if frame.duplicated(keys).any():
        raise ValueError(f"duplicate {what} rows for key {keys}")
    return frame.set_index(keys)


def _axis_number(column: str) -> int:
    """The j of an `axis_<j>` column."""
    match = _AXIS_RE.match(column)
    if match is None:
        raise ValueError(f"not an axis column: {column!r}")
    return int(match.group(1))


def _role_table(roles_assign: pd.DataFrame) -> pd.DataFrame:
    """Modern role probabilities p_0..p_{K-1} per (season, player_id): the best-tier row."""
    found = _numbered(roles_assign.columns, _ROLE_RE)
    if not found:
        raise ValueError("roles_assign has no modern_p_* columns")
    best = roles_assign[roles_assign["tier"] == roles_assign["best_tier"]]
    table = _unique_index(best, ["season", "player_id"], "best-tier role")
    return table[[c for _, c in found]].set_axis([f"p_{k}" for k, _ in found], axis=1)


def _axis_table(systems_assign: pd.DataFrame, side: str, system_tier: str) -> pd.DataFrame:
    """Style axes axis_1..axis_J per (season, team_id) for one side and system tier.

    J is the number of axis columns that carry data on these rows; a model's missing higher
    axes are NaN columns and are dropped, never filled.
    """
    rows = systems_assign[
        (systems_assign["tier"] == system_tier)
        & (systems_assign["unit"] == "team_season")
        & (systems_assign["side"] == side)
    ]
    table = _unique_index(rows, ["season", "team_id"], "team-season system")
    cols = [c for _, c in _numbered(table.columns, _AXIS_RE) if table[c].notna().any()]
    if not cols:
        raise ValueError(f"no axis scores for side {side}, tier {system_tier}")
    return table[cols]


def _team_season_coach(systems_assign: pd.DataFrame) -> pd.Series:
    """Head coach of each team-season: the coach of its first box-tier segment.

    The coach belongs to the team-season, not to a system tier, and the real systems_assign has
    segment rows only for the box and pbp tiers, so the box tier serves every `system_tier`.
    The two sides carry the same coach, so side is ignored.
    """
    seg = systems_assign[
        (systems_assign["tier"] == _COACH_TIER) & (systems_assign["unit"] == "segment")
    ]
    first = seg.sort_values(["season", "team_id", "segment"]).drop_duplicates(["season", "team_id"])
    return first.set_index(["season", "team_id"])["coach"]


def prior_axes(systems_assign: pd.DataFrame, system_tier: str) -> pd.DataFrame:
    """A copy of `systems_assign` whose `system_tier` team-season axes are prior-season axes.

    A team-season's own axes are PCA scores of totals that include its players' own stats, so a
    fit on them mixes system -> player with player -> system. Each team-season row (both sides)
    of `system_tier` instead gets the axes known before the season, with the source in the new
    column `prior_source` (NaN on every other row, whose axes are untouched):

    - "coach_segment": the head coach's latest box-tier segment (same side, any team) in a
      season strictly before the team-season's, with all the tier's axes present; ties within a
      season go to the later segment, then the larger team_id (as `factor_validation`'s
      `_system_axes`). Box tier only: the full and pbp tiers' axes are other PCA bases, so
      segments of another tier are never mixed in. The head coach is `_team_season_coach`.
    - "team_fallback": the same team's `system_tier` team-season axes of the previous season.
    - "none": axes stay NaN, so `build_design` excludes the unit as `missing_axes`.

    No row ever keeps its own season's axes. Axis columns without data on the tier and side
    (higher axes the model lacks) are NaN throughout, as in `_axis_table`.
    """
    out = systems_assign.copy()
    out["prior_source"] = None
    axis_all = [c for _, c in _numbered(out.columns, _AXIS_RE)]
    coach_of = _team_season_coach(systems_assign)
    for side in ("O", "D"):
        base = systems_assign[
            (systems_assign["tier"] == system_tier) & (systems_assign["side"] == side)
        ]
        own = base[base["unit"] == "team_season"]
        if own.empty:
            continue
        cols = [c for c in axis_all if own[c].notna().any()]
        own_idx = own.index
        year = own["season"].map(season_start_year)
        unit = pd.DataFrame(
            {
                "row": own_idx,
                "year": year.to_numpy(),
                "team_id": own["team_id"].to_numpy(),
                "coach": coach_of.reindex(
                    pd.MultiIndex.from_frame(own[["season", "team_id"]])
                ).to_numpy(),
            }
        )
        found: dict[str, pd.DataFrame] = {}
        if system_tier == _COACH_TIER:
            seg = base[base["unit"] == "segment"].dropna(subset=["coach", *cols])
            seg = seg.assign(_year=seg["season"].map(season_start_year).astype("int64"))
            cand = unit.dropna(subset=["coach"]).merge(
                seg[["coach", "_year", "segment", "team_id", *cols]],
                on="coach",
                suffixes=("", "_seg"),
            )
            cand = cand[cand["_year"] < cand["year"]]
            cand = cand.sort_values(["row", "_year", "segment", "team_id_seg"])
            found["coach_segment"] = cand.drop_duplicates("row", keep="last").set_index("row")
        complete = own.dropna(subset=cols)
        prev = complete.assign(_year=year.loc[complete.index] + 1)
        cand = unit.merge(
            prev[["_year", "team_id", *cols]],
            left_on=["year", "team_id"],
            right_on=["_year", "team_id"],
        )
        found["team_fallback"] = cand.set_index("row")
        out.loc[own_idx, axis_all] = np.nan
        out.loc[own_idx, "prior_source"] = "none"
        for source in ("team_fallback", "coach_segment"):  # later assignment wins
            if source in found:
                hit = found[source]
                out.loc[hit.index, cols] = hit[cols]
                out.loc[hit.index, "prior_source"] = source
    return out


def build_design(
    exposure: pd.DataFrame,
    ages: pd.DataFrame,
    roles_assign: pd.DataFrame,
    systems_assign: pd.DataFrame,
    stat: str,
    *,
    system_tier: str = "box",
) -> Design:
    """Assemble the sparse design for `stat` (plan M2). Raises on held-out seasons.

    Each unit is excluded for its first failing reason, in the order of `n_excluded`:
    poss <= 0, missing stat, missing role (no best-tier row or any NaN modern_p_*), missing
    axis scores (no team-season row on the stat's side or any NaN axis), missing age.
    Finally, players whose stat is 0 in every kept unit are excluded (`all_zero_player`, counted
    in units, ids in `all_zero_players`). This is exact, not a filter: such a player's
    unpenalized alpha has MLE -infinity, so their units fit perfectly at any beta, delta and
    a2 and carry no information about them; dropping the units leaves those estimates unchanged
    and the player's own alpha is undefined (T7 must handle these players).
    """
    if stat not in COUNT_STATS:
        raise ValueError(f"unknown stat {stat!r}; expected one of {COUNT_STATS}")
    _check_not_heldout(exposure["season"].unique())
    side = side_for(stat)
    if exposure.duplicated(_UNIT_KEY).any():
        raise ValueError("duplicate player-team-season rows in exposure")
    role = _role_table(roles_assign)
    axes = _axis_table(systems_assign, side, system_tier)
    age = _unique_index(ages, ["season", "player_id"], "age")["age"]
    p_cols, a_cols = list(role.columns), list(axes.columns)

    u = exposure[[*_UNIT_KEY, "poss", stat]].reset_index(drop=True)
    u = u.merge(role.reset_index(), on=["season", "player_id"], how="left")
    u = u.merge(axes.reset_index(), on=["season", "team_id"], how="left")
    u = u.merge(age.reset_index(), on=["season", "player_id"], how="left")
    fail = {
        "nonpositive_poss": ~(u["poss"] > 0),
        "missing_stat": u[stat].isna(),
        "missing_role": u[p_cols].isna().any(axis=1),
        "missing_axes": u[a_cols].isna().any(axis=1),
        "missing_age": u["age"].isna(),
        "all_zero_player": pd.Series(False, index=u.index),  # needs the kept units, see below
    }
    taken = pd.Series(False, index=u.index)
    n_excluded: dict[str, int] = {}
    all_zero_players: list[int] = []
    for reason in _EXCLUSION_ORDER:
        if reason == "all_zero_player":
            total = u[stat].where(~taken).groupby(u["player_id"]).sum(min_count=1)
            all_zero = total.index[total == 0]
            fail[reason] = u["player_id"].isin(all_zero)
            all_zero_players = sorted(int(p) for p in all_zero)
        hit = fail[reason] & ~taken
        n_excluded[reason] = int(hit.sum())
        taken |= hit
    u = u[~taken].reset_index(drop=True)
    if u.empty:
        raise ValueError("no usable units after exclusions")

    n = len(u)
    age_center = float(u["age"].mean())
    age_scale = float(u["age"].std(ddof=0))
    if not age_scale > 0:
        raise ValueError("age has zero variance; the age^2 term is not identified")
    players = sorted(int(p) for p in u["player_id"].unique())
    seasons = sorted(u["season"].unique())
    player_code = pd.Series(range(len(players)), index=players)[u["player_id"]].to_numpy()
    season_code = pd.Series(range(len(seasons)), index=seasons)[u["season"]].to_numpy()
    rows = np.arange(n)

    blocks = [sparse.csr_matrix((np.ones(n), (rows, player_code)), shape=(n, len(players)))]
    later = season_code > 0
    blocks.append(
        sparse.csr_matrix(
            (np.ones(int(later.sum())), (rows[later], season_code[later] - 1)),
            shape=(n, len(seasons) - 1),
        )
    )
    agez2 = ((u["age"].to_numpy(dtype=float) - age_center) / age_scale) ** 2
    blocks.append(sparse.csr_matrix(agez2.reshape(-1, 1)))
    axis_numbers = [_axis_number(c) for c in a_cols]
    terms = [(r, j) for r in range(len(p_cols)) for j in axis_numbers]
    p = u[p_cols].to_numpy(dtype=float)
    ax = u[a_cols].to_numpy(dtype=float)
    blocks.append(
        sparse.csr_matrix(
            np.column_stack([p[:, r] * ax[:, axis_numbers.index(j)] for r, j in terms])
        )
    )
    x = sparse.hstack(blocks, format="csr")

    columns = [
        *(f"a_{pl}" for pl in players),
        *(f"d_{s}" for s in seasons[1:]),
        "age2",
        *(f"b_r{r}_j{j}" for r, j in terms),
    ]
    penalized = np.zeros(len(columns), dtype=bool)
    penalized[-len(terms) :] = True
    return Design(
        x=x,
        y=u[stat].to_numpy(dtype=float),
        offset=np.log(u["poss"].to_numpy(dtype=float) / 100.0),
        penalized=penalized,
        groups_unit=rows.astype(np.int64),  # one row per player-team-season (checked above)
        groups_player=player_code.astype(np.int64),
        columns=columns,
        players=players,
        seasons=seasons,
        terms=terms,
        stat=stat,
        side=side,
        system_tier=system_tier,
        age_center=age_center,
        age_scale=age_scale,
        n_excluded=n_excluded,
        units=u[[*_UNIT_KEY, "poss"]].copy(),
        all_zero_players=all_zero_players,
        axis_columns=a_cols,
    )


def rate_start(design: Design, n_cols: int | None = None) -> FloatArray:
    """Start vector for the GLM: each player's own log rate, 0 on every other column.

    alpha_i = log(max(sum y_i, 0.5) / sum exp(offset_i)) over the rows of player i, found from
    the Design's player columns (the first `len(design.players)`). The 0.5 floor is a numerical
    start value only (it keeps log finite for a player with no counts); the optimum does not
    depend on it, since the solver converges to the same fit from any start. A zero start
    can stop short on units with y = 1 and almost no exposure (the relative-f rule), which
    the full fit then cannot recover from. `n_cols` cuts the vector to a reduced design that
    keeps the leading columns (e.g. `design.term_start` for the no-system ablation).
    """
    n_players = len(design.players)
    xp = design.x[:, :n_players].tocsc()
    y_sum = np.asarray(xp.T @ design.y).ravel()
    expo = np.asarray(xp.T @ np.exp(design.offset)).ravel()
    start = np.zeros(design.x.shape[1])
    start[:n_players] = np.log(np.maximum(y_sum, 0.5) / expo)
    return start if n_cols is None else start[:n_cols]


# Exponents c_k of the default lambda grid: lambda_k = (median_j I_j / 2) * 10**c_k.
_GRID_EXPONENTS = np.linspace(-3.0, 2.0, 11)


def information_grid(design: Design) -> FloatArray:
    """The default lambda grid, derived from the design's information about the betas.

    I_j = sum_u mu_u x_uj^2 - sum_i (sum_{u in i} mu_u x_uj)^2 / sum_{u in i} mu_u is the
    within-player Fisher information of penalized column j (the player effects are profiled
    out), with mu = exp(offset + X rate_start(design)). The grid is
    lambda_k = (median_j I_j / 2) * 10**c_k for c_k = -3, -2.5, ..., 2 (11 values). A penalty
    lambda shrinks a coefficient by about I / (I + 2 lambda), so for the median column this
    factor spans 1 / (1 + 10**-3) = 0.999 to 1 / (1 + 10**2) = 0.0099: from nearly
    unpenalized to nearly fully shrunk. Columns with more or less information than the median
    sit on either side of that range (a column that never varies within a player has I = 0 and
    is simply far to the shrunk side). The median includes the I = 0 columns: it is robust only
    while fewer than half the columns have I = 0, and the function raises ValueError when the
    median is <= 0. The delta and age2 columns are not profiled out of I (measured effect on the
    scale < 1.2% on fga box). Nothing is chosen by hand: the scale is the data's own information,
    and lambda itself is then chosen by cross-validation.
    """
    n_players = len(design.players)
    mu = np.exp(design.offset + design.x @ rate_start(design))
    xp = design.x[:, :n_players].tocsc()
    xb = design.x[:, np.flatnonzero(design.penalized)].tocsc()
    total = np.asarray(xb.multiply(xb).T @ mu).ravel()
    per_player = np.asarray(xp.T @ mu).ravel()
    cross = sparse.csr_matrix(xp.T @ xb.multiply(mu[:, None]).tocsc())
    info = total - np.asarray(cross.multiply(cross).T @ (1.0 / per_player)).ravel()
    scale = float(np.median(info)) / 2.0
    if not scale > 0:
        raise ValueError("the median penalized column carries no within-player information")
    return np.asarray(scale * 10.0**_GRID_EXPONENTS, dtype=float)


def fit_system_factors(
    design: Design,
    *,
    lams: Sequence[float] | FloatArray | None = None,
    seed: int = 42,
    B: int = 200,
) -> FactorFit:
    """Choose lambda by 5-fold GroupKFold CV by unit, refit, and bootstrap by player.

    The default grid is `information_grid(design)`: 11 log-spaced values, (median_j I_j / 2) *
    10**c for c = -3..2, where I_j is the within-player Fisher information of penalized column j
    at the player-rate start (see its docstring). It only brackets the choice (`lam_at_edge`
    reports a grid-edge hit); explicit `lams` override it.
    `B=0` skips the bootstrap (empty `boot`, NaN intervals).
    Raises RuntimeError if the full fit does not converge.
    """
    grid = information_grid(design) if lams is None else np.asarray(lams, dtype=float)
    start = rate_start(design)
    best, table = glm.cv_lambda(
        design.x,
        design.y,
        design.offset,
        design.penalized,
        design.groups_unit,
        grid,
        n_splits=5,
        seed=seed,
        drop_unseen=True,
        x0=start,
    )
    fit = glm.fit_poisson(design.x, design.y, design.offset, design.penalized, best, x0=start)
    if not fit.converged:
        raise RuntimeError(f"full fit for {design.stat} did not converge at lambda={best}")
    cols = list(range(design.term_start, design.term_start + len(design.terms)))
    if B == 0:  # no bootstrap: the intervals are NaN (see `factor_table`), never a crash
        boot = np.empty((0, len(cols)))
    else:
        boot = glm.cluster_bootstrap(
            design.x,
            design.y,
            design.offset,
            design.penalized,
            design.groups_player,
            best,
            B=B,
            seed=seed,
            cols=cols,
            full_fit=fit,
        )
    at_best = int(table.loc[table["lam"] == best, "n_nonconverged"].iloc[0])
    if at_best:
        warnings.warn(
            f"{at_best} CV fold fits did not converge at the selected lambda={best:.4g} "
            f"({design.stat}); the selection used them",
            RuntimeWarning,
            stacklevel=2,
        )
    return FactorFit(
        design=design,
        fit=fit,
        lam=best,
        cv_table=table,
        lam_at_edge=bool(table["at_edge"].any()),
        boot=boot,
        n_boot_failed=int(np.isnan(boot).any(axis=1).sum()),
        cv_nonconverged_at_best=at_best,
        pearson_phi=fit.pearson_phi,
        seed=seed,
        B=B,
    )


def _weighted_sd_about_player_means(q: pd.DataFrame, axis: str) -> float:
    """Poss-weighted SD of `axis` about each player's own poss-weighted mean."""
    if q.empty:
        return float("nan")
    w = q["poss"]
    mean = (w * q[axis]).groupby(q["player_id"]).transform("sum") / w.groupby(
        q["player_id"]
    ).transform("sum")
    return float(np.sqrt((w * (q[axis] - mean) ** 2).sum() / w.sum()))


def identification(
    exposure: pd.DataFrame,
    roles_assign: pd.DataFrame,
    systems_assign: pd.DataFrame,
    *,
    train: Sequence[str],
    system_tier: str = "box",
    min_movers: int = MIN_MOVERS,
) -> pd.DataFrame:
    """Report how well each role x axis cell is identified, for both sides.

    A mover for role r is a player with >= 2 training units with p_r >= 0.5 that differ in
    team_id or in head coach (the first box-tier segment's coach of the team-season, for any
    `system_tier`; an unknown coach is not a difference). The shift is the poss-weighted SD of
    axis_j over those units about each mover's own poss-weighted mean: how far the movers'
    systems actually differ, in axis units (`axis_shift_raw`) and in training SDs of the axis
    (`axis_shift_sd`). `axis_sd` is the SD (ddof=1) of axis_j over the distinct training
    team-season rows (season, team) that carry a role-bearing unit and all axes of the side:
    the system units the fits' designs use. Phase 2 axes are raw PCA scores, so one axis unit
    is not one SD. `exposure_mass` is sum(poss * p_r) as a share of training exposure with a
    role. The 0.5 cut-off and `flagged = n_movers < min_movers` (plan: 20) are reporting
    thresholds only; nothing is fitted with them. Units need a role and all axes of the side to
    count; ages are not required here.
    """
    _check_not_heldout(train)
    role = _role_table(roles_assign)
    p_cols = list(role.columns)
    coach = _team_season_coach(systems_assign).rename("coach")
    u = exposure[exposure["season"].isin(list(train)) & (exposure["poss"] > 0)]
    team_seasons = u[["season", "team_id"]].drop_duplicates()
    known = team_seasons.merge(coach.reset_index(), on=["season", "team_id"], how="left")
    n_no_coach = int(known["coach"].isna().sum())
    if n_no_coach:
        warnings.warn(
            f"{n_no_coach} training team-seasons have no coach information (no box-tier "
            "segment rows); coach changes there cannot create movers",
            RuntimeWarning,
            stacklevel=2,
        )
    u = u[[*_UNIT_KEY, "poss"]].merge(role.reset_index(), on=["season", "player_id"])
    u = u.dropna(subset=p_cols).merge(coach.reset_index(), on=["season", "team_id"], how="left")
    total = float(u["poss"].sum())
    mass = {
        r: float((u["poss"] * u[c]).sum() / total) if total else np.nan
        for r, c in enumerate(p_cols)
    }

    rows: list[dict[str, object]] = []
    for side in ("O", "D"):
        axes = _axis_table(systems_assign, side, system_tier)
        a_cols = list(axes.columns)
        us = u.merge(axes.reset_index(), on=["season", "team_id"]).dropna(subset=a_cols)
        # One row per team-season: several players share a system unit.
        system_units = us.drop_duplicates(["season", "team_id"])
        for r, p_col in enumerate(p_cols):
            q = us[us[p_col] >= MOVER_ROLE_CUTOFF]
            g = q.groupby("player_id")
            moved = (g["team_id"].nunique() > 1) | (g["coach"].nunique() > 1)
            movers = moved.index[(g.size() >= 2) & moved]
            qm = q[q["player_id"].isin(movers)]
            for a_col in a_cols:
                shift = _weighted_sd_about_player_means(qm, a_col)
                axis_sd = float(system_units[a_col].std(ddof=1))
                rows.append(
                    {
                        "r": r,
                        "j": _axis_number(a_col),
                        "side": side,
                        "n_movers": len(movers),
                        "axis_shift_raw": shift,
                        "axis_sd": axis_sd,
                        "axis_shift_sd": shift / axis_sd if axis_sd > 0 else np.nan,
                        "exposure_mass": mass[r],
                        "flagged": len(movers) < min_movers,
                    }
                )
    out = pd.DataFrame(rows)
    out["system_tier"] = system_tier
    out.attrs["n_team_seasons_no_coach"] = n_no_coach
    return out


def _main_roles(mass: pd.Series) -> set[int]:
    """The fewest roles (largest mass first) whose cumulative mass reaches MAIN_TERM_MASS."""
    ordered = mass.sort_values(ascending=False, kind="stable")
    reached = ordered.cumsum().to_numpy() >= MAIN_TERM_MASS - 1e-12
    k = int(np.argmax(reached)) + 1 if reached.any() else len(ordered)
    return {int(r) for r in ordered.index[:k]}


def factor_table(fits: Sequence[FactorFit], ident: pd.DataFrame) -> pd.DataFrame:
    """One row per (stat, role, axis) with w = exp(beta), its bootstrap interval and support.

    `w_per_unit` = exp(beta) is the factor per +1 unit of the raw axis; `w_lo` / `w_hi` are the
    2.5 / 97.5 percentiles of exp(beta draws), ignoring failed replicates, per unit. `axis_sd`
    (from `ident`, the SD of the axis over training system units) converts to per-SD factors:
    `w_at_plus1` = exp(beta * sd) with interval (`w_lo**sd`, `w_hi**sd`), and `w_at_minus1` =
    exp(-beta * sd) with interval (1 / `w_hi**sd`, 1 / `w_lo**sd`): both maps are monotone, so
    they carry the percentiles over exactly. `main_term` marks roles in the fewest set reaching
    80% of training exposure (reporting only). Raises ValueError if `ident` has no `axis_sd`.
    """
    if "axis_sd" not in ident.columns:
        raise ValueError("identification has no axis_sd column; per-SD factors need it")
    keys = ["side", "r", "j"]
    info_by = _unique_index(ident, keys, "identification").to_dict("index")
    frames = []
    for fit in fits:
        d = fit.design
        if "system_tier" in ident.columns and set(ident["system_tier"]) != {d.system_tier}:
            raise ValueError(
                f"identification is for tier {sorted(set(ident['system_tier']))}, "
                f"fit is {d.system_tier!r}"
            )
        beta = fit.beta()
        on_side = ident[ident["side"] == d.side]
        main = _main_roles(on_side.groupby("r")["exposure_mass"].first())
        rows = []
        for k, (r, j) in enumerate(d.terms):
            if (d.side, r, j) not in info_by:
                raise ValueError(f"identification has no row for {(d.side, r, j)}")
            info = info_by[(d.side, r, j)]
            draws = np.exp(fit.boot[:, k])
            have = np.isfinite(draws).any()
            lo, hi = np.nanpercentile(draws, [2.5, 97.5]) if have else (np.nan, np.nan)
            sd = float(info["axis_sd"])
            b = beta[(r, j)]
            rows.append(
                {
                    "stat": d.stat,
                    "side": d.side,
                    "system_tier": d.system_tier,
                    "r": r,
                    "j": j,
                    "beta": b,
                    "w_per_unit": float(np.exp(b)),
                    "w_lo": float(lo),
                    "w_hi": float(hi),
                    "axis_sd": sd,
                    "w_at_minus1": float(np.exp(-b * sd)),
                    "w_at_minus1_lo": float(1.0 / hi**sd),
                    "w_at_minus1_hi": float(1.0 / lo**sd),
                    "w_at_plus1": float(np.exp(b * sd)),
                    "w_at_plus1_lo": float(lo**sd),
                    "w_at_plus1_hi": float(hi**sd),
                    "n_movers": int(info["n_movers"]),
                    "mass": float(info["exposure_mass"]),
                    "flagged": bool(info["flagged"]),
                    "main_term": r in main,
                }
            )
        frames.append(pd.DataFrame(rows))
    return pd.concat(frames, ignore_index=True)
