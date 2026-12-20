"""Validate the system-factor model on held-out movers against named baselines (plan M3).

A target is a player-team unit in a target season (default 2024-25 and 2025-26) of a player who
has a unit in `train_last` (default 2023-24) and who "moved": the unit's team is not one of the
player's `train_last` teams, or the head coach (first box-tier segment) differs from the head
coach of the player's main `train_last` team (the unit with the most possessions). An unknown
coach is not a difference.

Predictors, all scored on the same units per stat so differences are paired:

- model: exp(alpha + delta[train_last] + a2 * agez(t)^2 + sum p_r * axis_j * beta_rj),
  p_r the player's `train_last` modern role, axes those of the new head coach's latest training
  segment (box tier, any team), else the new team's `train_last` team-season axes.
- ablation: the same GLM refit without the role-by-axis terms (beta = 0), own alpha/delta/a2.
- B1: the player's pooled `train_last` per-100 rate. B2: B1 * (new team pace / old main team pace).

Metrics per stat and target season (and "both"): possession-weighted RMSE of the per-100 rate,
mean Poisson deviance with mu = rate * poss / 100, and the paired SE of the per-unit deviance
difference (baseline minus model; positive means the model is better). Units with a baseline or
model prediction that is undefined, or a B1 rate of exactly 0 (mu = 0 gives a deviance
dominated by glm's mu floor, about 709 per count, whenever the target count is positive; no
floor is invented), are excluded from every predictor
for that stat and counted in `attrs["exclusions"]`.

Nothing here fits on target seasons: `validate_factors` refuses fits whose design contains any
target season, and the fits themselves come from `system_factors`, which refuses held-out ones.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba import glm
from simnba.config import season_start_year
from simnba.exposure import COUNT_STATS
from simnba.system_factors import (
    Design,
    FactorFit,
    _role_table,
    _team_season_coach,
    rate_start,
)

FloatArray = npt.NDArray[np.float64]

_KEYS = ["season", "player_id", "team_id"]
_PREDICTORS = ("model", "B1", "B2", "ablation")
_BASELINES = ("B1", "B2", "ablation")
_BOX = "box"
_SYSTEM_SOURCES = ("coach_segment", "team_fallback")


@dataclass(frozen=True)
class AblationFit:
    """The system-factor GLM refit with the role-by-axis terms removed (beta = 0).

    Columns are the design's players, seasons (all but the first) and `age2`; nothing is
    penalized, so lambda is 0 and the fit is deterministic (no seed).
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

    def beta(self) -> dict[tuple[int, int], float]:
        """Role-by-axis coefficients: identically 0 by construction, keyed (r, j)."""
        return {t: 0.0 for t in self.design.terms}


def fit_ablation(design: Design) -> AblationFit:
    """Refit the design without the role-by-axis columns. Raises RuntimeError if not converged."""
    k = design.term_start
    x = design.x[:, :k].tocsr()
    fit = glm.fit_poisson(
        x,
        design.y,
        design.offset,
        np.zeros(k, dtype=bool),
        0.0,
        x0=rate_start(design, n_cols=k),
    )
    if not fit.converged:
        raise RuntimeError(f"ablation fit for {design.stat} did not converge")
    return AblationFit(design=design, fit=fit)


def heldout_movers(
    exposure: pd.DataFrame,
    systems_assign: pd.DataFrame,
    *,
    train_last: str = "2023-24",
    targets: Sequence[str] = ("2024-25", "2025-26"),
) -> pd.DataFrame:
    """Return the target units of movers (see module docstring), one row per unit.

    `exposure` holds `season, player_id, team_id, poss` and the count stats for `train_last`
    and the target seasons. Columns: the exposure columns of the target unit, `prev_team_id`
    (the player's main `train_last` team), `prev_poss` and `prev_<stat>` (pooled over all the
    player's `train_last` units), `team_changed`, `coach_changed`, `new_coach` and
    `prev_coach`. `.attrs` has `train_last`, `targets` and the counts `n_target_units`,
    `n_no_train_unit` (target units of players without a `train_last` unit, excluded),
    `n_non_movers`, `n_unknown_coach` (movers whose new or previous coach is unknown).
    """
    target_list = list(targets)
    if not target_list:
        raise ValueError("targets must not be empty")
    last_year = season_start_year(train_last)
    if any(season_start_year(t) <= last_year for t in target_list):
        raise ValueError(f"every target season must be after train_last {train_last}")
    missing = [c for c in (*_KEYS, "poss") if c not in exposure.columns]
    if missing:
        raise ValueError(f"exposure lacks columns {missing}")
    stats = [s for s in COUNT_STATS if s in exposure.columns]

    prev = exposure[(exposure["season"] == train_last) & (exposure["poss"] > 0)]
    tgt = exposure[exposure["season"].isin(target_list) & (exposure["poss"] > 0)].copy()
    if prev.duplicated(["player_id", "team_id"]).any() or tgt.duplicated(_KEYS).any():
        raise ValueError("duplicate player-team-season rows in exposure")
    coach = _team_season_coach(systems_assign)

    main = (
        prev.sort_values(["player_id", "poss", "team_id"], ascending=[True, False, True])
        .drop_duplicates("player_id")
        .set_index("player_id")["team_id"]
        .rename("prev_team_id")
    )
    pooled = prev.groupby("player_id")[["poss", *stats]].sum()
    pooled.columns = [f"prev_{c}" for c in pooled.columns]
    seen = prev[["player_id", "team_id"]].assign(_seen=True)

    out = tgt.merge(main.reset_index(), on="player_id", how="left")
    n_no_train = int(out["prev_team_id"].isna().sum())
    out = out[out["prev_team_id"].notna()].copy()
    out["prev_team_id"] = out["prev_team_id"].astype("int64")
    out = out.merge(pooled.reset_index(), on="player_id", how="left")
    out = out.merge(seen, on=["player_id", "team_id"], how="left")
    out["team_changed"] = out.pop("_seen").isna()
    out["new_coach"] = coach.reindex(
        pd.MultiIndex.from_frame(out[["season", "team_id"]])
    ).to_numpy()
    out["prev_coach"] = coach.reindex(
        pd.MultiIndex.from_arrays([[train_last] * len(out), out["prev_team_id"]])
    ).to_numpy()
    known = out["new_coach"].notna() & out["prev_coach"].notna()
    out["coach_changed"] = known & (out["new_coach"] != out["prev_coach"])

    is_mover = out["team_changed"] | out["coach_changed"]
    result = out[is_mover].sort_values(_KEYS).reset_index(drop=True)
    result.attrs.update(
        train_last=train_last,
        targets=target_list,
        n_target_units=len(tgt),
        n_no_train_unit=n_no_train,
        n_non_movers=int((~is_mover).sum()),
        n_unknown_coach=int((~known[is_mover]).sum()),
    )
    return result


def _system_axes(
    units: pd.DataFrame,
    systems_assign: pd.DataFrame,
    side: str,
    axis_columns: Sequence[str],
    train_last: str,
) -> tuple[pd.DataFrame, pd.Series]:
    """Axis scores and their source for each row of `units` (`team_id`, `new_coach`).

    Source "coach_segment": the new coach's latest training-season box-tier segment (any
    team; later segment, then team_id, break ties within a season) with all axes present.
    Otherwise "team_fallback": the unit's team's `train_last` box team-season axes. Rows with
    neither get NaN axes and source "none"; they are excluded by the caller, never imputed.
    """
    cols = list(axis_columns)
    last_year = season_start_year(train_last)
    base = systems_assign[(systems_assign["tier"] == _BOX) & (systems_assign["side"] == side)]
    seg = base[base["unit"] == "segment"].dropna(subset=["coach", *cols])
    seg = seg[seg["season"].map(season_start_year) <= last_year].assign(
        _year=lambda f: f["season"].map(season_start_year)
    )
    seg = seg.sort_values(["_year", "segment", "team_id"]).drop_duplicates("coach", keep="last")
    from_coach = units[["new_coach"]].merge(
        seg[["coach", *cols]], left_on="new_coach", right_on="coach", how="left"
    )
    team = base[(base["unit"] == "team_season") & (base["season"] == train_last)]
    team = team.dropna(subset=cols).drop_duplicates("team_id").set_index("team_id")[cols]
    from_team = team.reindex(units["team_id"].to_numpy())
    has_coach = from_coach[cols].notna().all(axis=1).to_numpy()
    has_team = from_team.notna().all(axis=1).to_numpy()
    axes = np.where(has_coach[:, None], from_coach[cols].to_numpy(), from_team.to_numpy()).astype(
        float
    )
    source = np.select([has_coach, has_team], list(_SYSTEM_SOURCES), default="none")
    return (
        pd.DataFrame(axes, columns=cols, index=units.index),
        pd.Series(source, index=units.index, name="source"),
    )


def _train_last(movers: pd.DataFrame) -> str:
    try:
        return str(movers.attrs["train_last"])
    except KeyError:
        raise ValueError("movers must come from heldout_movers (no train_last in attrs)") from None


def predict_rates(
    fit: FactorFit | AblationFit,
    movers: pd.DataFrame,
    roles_assign: pd.DataFrame,
    systems_assign: pd.DataFrame,
    ages: pd.DataFrame,
    stat: str,
) -> pd.DataFrame:
    """Predict the per-100 rate of `stat` for each mover unit that has a finite prediction.

    Returns `season, player_id, team_id, rate, source` (source is "coach_segment",
    "team_fallback", or "none" for the ablation). Excluded units, in this order, are counted in
    `attrs["n_excluded"]`: `all_zero_player` (the design dropped them: alpha is -inf),
    `no_alpha` (player not in the fit), `missing_age`, and for the model `missing_role` (no
    `train_last` best-tier role) and `missing_system` (no axes from coach or team).
    `attrs["source_counts"]` counts the system source over the kept units.
    """
    d = fit.design
    if d.stat != stat:
        raise ValueError(f"fit is for {d.stat!r}, not {stat!r}")
    train_last = _train_last(movers)
    delta = fit.delta()
    if train_last not in delta:
        raise ValueError(f"fit has no season effect for train_last {train_last}")
    alpha = fit.alpha()
    u = movers[[*_KEYS, "new_coach"]].reset_index(drop=True)
    age = ages.set_index(["season", "player_id"])["age"]
    u["age"] = age.reindex(pd.MultiIndex.from_frame(u[["season", "player_id"]])).to_numpy()
    u["alpha"] = u["player_id"].map(alpha)
    fail = {
        "all_zero_player": u["player_id"].isin(d.all_zero_players),
        "no_alpha": u["alpha"].isna(),
        "missing_age": u["age"].isna(),
    }
    eta = (
        u["alpha"] + delta[train_last] + fit.age2() * ((u["age"] - d.age_center) / d.age_scale) ** 2
    )
    source = pd.Series("none", index=u.index)
    if isinstance(fit, FactorFit):
        roles = _role_table(roles_assign)
        role = roles[roles.index.get_level_values("season") == train_last].droplevel("season")
        p = role.reindex(u["player_id"].to_numpy())
        p.index = u.index
        axes, source = _system_axes(u, systems_assign, d.side, d.axis_columns, train_last)
        fail["missing_role"] = pd.Series(p.isna().any(axis=1), index=u.index)
        fail["missing_system"] = pd.Series(axes.isna().any(axis=1), index=u.index)
        for (r, j), b in fit.beta().items():
            eta = eta + p[f"p_{r}"] * axes[f"axis_{j}"] * b
    taken = pd.Series(False, index=u.index)
    n_excluded: dict[str, int] = {}
    for reason, hit in fail.items():
        n_excluded[reason] = int((hit & ~taken).sum())
        taken |= hit
    kept = ~taken
    out = u.loc[kept, _KEYS].copy()
    out["rate"] = np.exp(eta[kept].to_numpy(dtype=float))
    out["source"] = source[kept].to_numpy()
    out = out.reset_index(drop=True)
    out.attrs["n_excluded"] = n_excluded
    out.attrs["source_counts"] = {s: int((out["source"] == s).sum()) for s in _SYSTEM_SOURCES}
    return out


def _weighted_rmse(actual: FloatArray, pred: FloatArray, poss: FloatArray) -> float:
    return float(np.sqrt(np.sum(poss * (pred - actual) ** 2) / np.sum(poss)))


def _clustered_se(diff: FloatArray, players: npt.NDArray[Any]) -> float:
    """Player-clustered SE of the mean of `diff` (CR1: G/(G-1) small-sample factor).

    SE = sqrt(G/(G-1) * sum_g (sum_{u in g} (d_u - dbar))^2) / n. NaN with fewer than two
    players. With one unit per player it equals the independence SE exactly.
    """
    n = len(diff)
    g = len(np.unique(players))
    if g < 2:
        return float("nan")
    per_player = pd.Series(diff - diff.mean()).groupby(players).sum().to_numpy()
    return float(np.sqrt(g / (g - 1) * np.sum(per_player**2)) / n)


def _summarise(
    stat: str,
    season: str,
    y: FloatArray,
    poss: FloatArray,
    rates: Mapping[str, FloatArray],
    players: npt.NDArray[Any],
    *,
    with_rmse: bool,
) -> tuple[list[dict[str, object]], dict[str, FloatArray]]:
    """Score each predictor's per-100 `rates` on units with counts `y` and possessions `poss`.

    `players` gives each unit's player_id. Returns one row per predictor and the per-unit
    deviances. `dev_diff_vs_model` is the mean of (predictor deviance - model deviance) per
    unit. `se_dev_diff` is its player-clustered standard error (a player's stats and seasons are
    correlated); `se_dev_diff_iid` treats units as independent (ddof=1). Both are NaN for the
    model itself, `n_players` counts the clusters.
    """
    actual = 100.0 * y / poss
    dev = {k: glm.poisson_deviance(y, r * poss / 100.0) for k, r in rates.items()}
    n = len(y)
    n_players = int(len(np.unique(players)))
    rows: list[dict[str, object]] = []
    for name, rate in rates.items():
        diff = dev[name] - dev["model"]
        paired = name != "model"
        rows.append(
            {
                "stat": stat,
                "target_season": season,
                "predictor": name,
                "rmse": _weighted_rmse(actual, rate, poss) if with_rmse else np.nan,
                "mean_dev": float(dev[name].mean()),
                "n": n,
                "n_players": n_players,
                "poss": float(poss.sum()),
                "dev_diff_vs_model": float(diff.mean()) if paired else np.nan,
                "se_dev_diff": _clustered_se(diff, players) if paired else np.nan,
                "se_dev_diff_iid": (
                    float(diff.std(ddof=1) / np.sqrt(n)) if paired and n > 1 else np.nan
                ),
            }
        )
    return rows, dev


def _stat_units(
    stat: str,
    fit: FactorFit,
    ablation: AblationFit,
    movers: pd.DataFrame,
    roles_assign: pd.DataFrame,
    systems_assign: pd.DataFrame,
    ages: pd.DataFrame,
    team_pace: pd.Series,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, int]]:
    """Units scored by every predictor for one stat, with exclusion and source counts."""
    args = (movers, roles_assign, systems_assign, ages, stat)
    model = predict_rates(fit, *args).rename(columns={"rate": "model"})
    abl = predict_rates(ablation, *args)[[*_KEYS, "rate"]].rename(columns={"rate": "ablation"})
    exclusions = dict(model.attrs["n_excluded"])
    cols = [*_KEYS, "poss", stat, f"prev_{stat}", "prev_poss", "prev_team_id"]
    u = movers[cols].rename(columns={stat: "y", f"prev_{stat}": "prev_y"})
    u = u.merge(model, on=_KEYS).merge(abl, on=_KEYS)
    exclusions["not_scored_by_model_or_ablation"] = len(movers) - len(u) - sum(exclusions.values())
    u["B1"] = 100.0 * u["prev_y"] / u["prev_poss"]
    pace_new = team_pace.reindex(u["team_id"].to_numpy()).to_numpy()
    pace_old = team_pace.reindex(u["prev_team_id"].to_numpy()).to_numpy()
    u["B2"] = u["B1"] * pace_new / pace_old
    no_b1 = ~(u["B1"] > 0)
    no_pace = ~np.isfinite(u["B2"]) & ~no_b1
    exclusions["b1_zero_or_missing"] = int(no_b1.sum())
    exclusions["no_pace"] = int(no_pace.sum())
    u = u[~(no_b1 | no_pace)].reset_index(drop=True)
    return u, exclusions, dict(model.attrs["source_counts"])


def validate_factors(
    fits: Mapping[str, FactorFit],
    ablations: Mapping[str, AblationFit],
    movers: pd.DataFrame,
    roles_assign: pd.DataFrame,
    systems_assign: pd.DataFrame,
    ages: pd.DataFrame,
    team_pace: pd.Series,
) -> pd.DataFrame:
    """The summary table of `validate_factors_detailed` (see there for the columns)."""
    return validate_factors_detailed(
        fits, ablations, movers, roles_assign, systems_assign, ages, team_pace
    )[0]


def validate_factors_detailed(
    fits: Mapping[str, FactorFit],
    ablations: Mapping[str, AblationFit],
    movers: pd.DataFrame,
    roles_assign: pd.DataFrame,
    systems_assign: pd.DataFrame,
    ages: pd.DataFrame,
    team_pace: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score the model, B1, B2 and the ablation on held-out movers, per stat and pooled.

    `team_pace` maps team_id to mean team possessions per game in `train_last`. Columns:
    `stat, target_season, predictor, rmse, mean_dev, n, n_players, poss, dev_diff_vs_model,
    se_dev_diff, se_dev_diff_iid`; target_season is each target season and "both".
    `se_dev_diff` is the player-clustered SE of the mean paired deviance difference (a player's
    stats and seasons are correlated); `se_dev_diff_iid` is the independence SE, kept for
    comparison. `stat="pooled"` rows pool the stat-units (mean deviance over all of them; RMSE
    is not pooled because the stat scales differ). The table's `attrs`: `exclusions` and
    `system_source` per stat, `stats_model_beats[target_season]` (number of stats whose mean
    deviance the model beats, per baseline, plus `n_stats`).

    Returns `(table, units)`. `units` holds the per-unit paired scores of every scored
    stat-unit, one row each (columns `stat, target_season, player_id, team_id, dev_model,
    dev_b1, dev_b2, dev_ablation`: the Poisson deviance of each predictor). They are returned,
    not kept in `attrs`, because a DataFrame in `attrs` cannot be written to Parquet.
    Raises ValueError if a fit's design contains any target season (leakage).
    """
    if set(fits) != set(ablations):
        raise ValueError("fits and ablations must cover the same stats")
    train_last = _train_last(movers)
    targets: list[str] = list(movers.attrs["targets"])
    first_target = min(season_start_year(t) for t in targets)
    every: dict[str, FactorFit | AblationFit] = {**fits, **ablations}
    for stat, fit in every.items():
        late = [s for s in fit.design.seasons if season_start_year(s) >= first_target]
        if late:
            raise ValueError(f"fit for {stat} contains target seasons {late}")
        if fit.design.seasons[-1] != train_last:
            raise ValueError(f"fit for {stat} ends at {fit.design.seasons[-1]}, not {train_last}")

    rows: list[dict[str, object]] = []
    scored: dict[str, pd.DataFrame] = {}
    exclusions: dict[str, dict[str, int]] = {}
    sources: dict[str, dict[str, int]] = {}
    beats: dict[str, dict[str, int]] = {}
    unit_scores: list[pd.DataFrame] = []
    for stat in fits:
        u, exclusions[stat], sources[stat] = _stat_units(
            stat,
            fits[stat],
            ablations[stat],
            movers,
            roles_assign,
            systems_assign,
            ages,
            team_pace,
        )
        scored[stat] = u
        for label in (*targets, "both"):
            part = u if label == "both" else u[u["season"] == label]
            if part.empty:
                continue
            part_rows, dev = _score(stat, label, part, with_rmse=True)
            rows.extend(part_rows)
            if label == "both":
                unit_scores.append(_unit_scores(stat, part, dev))
    for label in (*targets, "both"):
        parts = [p if label == "both" else p[p["season"] == label] for p in scored.values()]
        allu = pd.concat([p for p in parts if not p.empty], ignore_index=True)
        rows.extend(_score("pooled", label, allu, with_rmse=False)[0])
    table = pd.DataFrame(rows)
    for label in (*targets, "both"):
        sel = table[(table["target_season"] == label) & (table["stat"] != "pooled")]
        counts = {"n_stats": int(sel["stat"].nunique())}
        for base in _BASELINES:
            counts[base] = int((sel[sel["predictor"] == base]["dev_diff_vs_model"] > 0).sum())
        beats[label] = counts
    table.attrs.update(
        exclusions=exclusions,
        system_source=sources,
        stats_model_beats=beats,
        train_last=train_last,
        targets=targets,
    )
    return table, pd.concat(unit_scores, ignore_index=True)


def _unit_scores(stat: str, units: pd.DataFrame, dev: Mapping[str, FloatArray]) -> pd.DataFrame:
    """Per-unit Poisson deviances of every predictor for one stat (the paired scores)."""
    return pd.DataFrame(
        {
            "stat": stat,
            "target_season": units["season"].to_numpy(),
            "player_id": units["player_id"].to_numpy(),
            "team_id": units["team_id"].to_numpy(),
            "dev_model": dev["model"],
            "dev_b1": dev["B1"],
            "dev_b2": dev["B2"],
            "dev_ablation": dev["ablation"],
        }
    )


def _score(
    stat: str, label: str, units: pd.DataFrame, *, with_rmse: bool
) -> tuple[list[dict[str, object]], dict[str, FloatArray]]:
    rates = {k: units[k].to_numpy(dtype=float) for k in _PREDICTORS}
    return _summarise(
        stat,
        label,
        units["y"].to_numpy(dtype=float),
        units["poss"].to_numpy(dtype=float),
        rates,
        units["player_id"].to_numpy(),
        with_rmse=with_rmse,
    )
