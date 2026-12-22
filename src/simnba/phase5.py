"""Phase 5 runner and report: era definition, era translation (I) and 3-point skill.

``python -m simnba.phase5`` builds the league style features and eras, fits the per-stat
translation interval models (M3d) and the 3-point model on training players only, back-tests them on
the held-out players' cross-era season pairs, translates the worked example, writes tables under
``outputs/phase5/`` and model JSON under ``models/phase5/``, and renders the report from those
files alone. ``--report-only`` skips every fit and re-renders byte-identically (seed, commit and
``created_at`` are read from ``phase5_summary.json``; nothing in the report depends on the clock,
git or the database).

Tier: box (game logs) only.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import special

from simnba import era_data, era_segments, era_translate, three_point
from simnba.benchmarks import _wilson
from simnba.config import (
    DUCKDB_PATH,
    REPORTS_GENERATED_DIR,
    ROOT,
    SEED,
    season_start_year,
    season_str,
)
from simnba.exposure import COUNT_STATS
from simnba.factor_validation import _clustered_se
from simnba.phase2 import DEFAULT_OUTPUTS_DIR as PHASE2_OUTPUTS_DIR
from simnba.phase2 import _fmt, _md_table, git_commit
from simnba.phase3 import _model_meta, _write_json, _write_parquet, verdict_clause
from simnba.phase4 import NOMINAL_COVERAGE, previous_season

FloatArray = npt.NDArray[np.float64]

DEFAULT_OUTPUTS_DIR = ROOT / "outputs/phase5"
DEFAULT_MODELS_DIR = ROOT / "models/phase5"
DEFAULT_REPORT = REPORTS_GENERATED_DIR / "phase5.md"
SUMMARY_FILE = "phase5_summary.json"

# Module-level so a test can shrink the ranges; read at call time.
SEASONS_FIRST = era_data.ERA_FIRST
SEASONS_LAST = era_data.ERA_LAST
EXAMPLE_SEASON = "1995-96"
EXAMPLE_TEAM = 1610612741
EXAMPLE_TOP = 8
EXAMPLE_TARGET = "2023-24"

TIERS = ["box"]
FG3_STAT = "fg3_pct"
JUMP_TOLERANCE = 1e-12
TRANSLATION_BASELINES = (("b1", "raw carry-over"), ("b2", "pace-only"))
THREE_BASELINES = (("b1", "raw carry-over (B1)"), ("ablation", "the no-FT ablation"))
_GAP_BINS = ("1", "2-3", "4-6", "7+")
_DISTANCE_BINS = ("low", "mid", "high")
# Reporting bin only: pairs with fewer target-season attempts have wide binomial noise.
MIN_TARGET_ATTEMPTS = 100
RISE_TERMS = ("distance", "minutes", "stat mix", "rank")
# Source-rank reporting bins on Phi(z_s) (M3d). They only describe the back-test: no fit reads them.
RANK_BINS: tuple[tuple[str, float, float], ...] = (
    ("< 5%", 0.0, 0.05),
    ("5–25%", 0.05, 0.25),
    ("25–75%", 0.25, 0.75),
    ("75–90%", 0.75, 0.90),
    ("90–95%", 0.90, 0.95),
    ("≥ 95%", 0.95, np.inf),
)
TOP_RANK_LABEL = "≥ 95%"
TOP_LARGE_LABEL = "≥ 95%, both seasons > 1000 min"
LARGE_MINUTES = 1000.0
# Half-width of the verdict band around a coverage, in player-clustered SEs.
SE_MULTIPLE = 1.96


# ------------------------------------------------------------------ pure helpers


def check_jumps(jumps: pd.DataFrame, z: pd.DataFrame, candidates: Iterable[str]) -> None:
    """Raise RuntimeError unless each candidate's season jump equals its era distance.

    The segmentation (T2) and the translation (T3) compute the same RMS distance between
    consecutive seasons; a disagreement means the two use different feature frames.
    """
    by_season = jumps.set_index("season")["jump"]
    for season in candidates:
        expected = era_translate.era_distance(z, previous_season(season), [season])
        if not abs(float(by_season[season]) - expected) <= JUMP_TOLERANCE:
            raise RuntimeError(
                f"season jump for {season} is {by_season[season]!r} but the era distance is "
                f"{expected!r}"
            )


def _covered(units: pd.DataFrame) -> tuple[int, float, float, float]:
    """Count, share of ``y`` inside ``[lo, hi]`` and its Wilson 95% interval."""
    n = len(units)
    if n == 0:
        return 0, np.nan, np.nan, np.nan
    k = int(((units["y"] >= units["lo"]) & (units["y"] <= units["hi"])).sum())
    lo, hi = _wilson(k, n)
    return n, k / n, lo, hi


def _distance_tertiles(distance: np.ndarray) -> tuple[float, float, list[np.ndarray]]:
    """Upper edges of the distance tertiles and the low, mid and high masks (shared by tables)."""
    q1, q2 = np.quantile(distance, [1 / 3, 2 / 3])
    return q1, q2, [distance <= q1, (distance > q1) & (distance <= q2), distance > q2]


def three_coverage_distance(units: pd.DataFrame) -> pd.DataFrame:
    """3P back-test coverage by era-distance tertile, for all pairs and for large-volume pairs.

    The tertile edges come from all held-out units, so both groups share the same bins.
    """
    distance = units["distance"].to_numpy(dtype=np.float64)
    q1, q2, masks = _distance_tertiles(distance)
    edges = [q1, q2, distance.max()]
    large = units["fg3a_t"].to_numpy(dtype=np.float64) >= MIN_TARGET_ATTEMPTS
    groups = (
        ("all pairs", np.ones(len(units), dtype=bool)),
        (f"at least {MIN_TARGET_ATTEMPTS} target 3PA", large),
    )
    rows = []
    for group, subset in groups:
        for i, (label, mask) in enumerate(zip(_DISTANCE_BINS, masks, strict=True)):
            n, coverage, lo, hi = _covered(units[mask & subset])
            rows.append(
                {
                    "group": group,
                    "bin": label,
                    "n": n,
                    "coverage": coverage,
                    "coverage_lo": lo,
                    "coverage_hi": hi,
                    "max_distance": edges[i],
                }
            )
    return pd.DataFrame(rows)


def widening_tables(units: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Coverage and mean sigma of the pooled pairs by distance tertile and by season gap."""
    distance = units["distance"].to_numpy(dtype=np.float64)
    q1, q2, distance_masks = _distance_tertiles(distance)
    years = units["gap"].to_numpy(dtype=np.int64) + 1
    gap_masks = [years == 1, (years >= 2) & (years <= 3), (years >= 4) & (years <= 6), years >= 7]

    def table(labels: Sequence[str], masks: Sequence[np.ndarray]) -> pd.DataFrame:
        rows = []
        for label, mask in zip(labels, masks, strict=True):
            sub = units[mask]
            n, coverage, lo, hi = _covered(sub)
            rows.append(
                {
                    "bin": label,
                    "n": n,
                    "coverage": coverage,
                    "coverage_lo": lo,
                    "coverage_hi": hi,
                    "mean_sigma": float(sub["sigma"].mean()) if n else np.nan,
                }
            )
        return pd.DataFrame(rows)

    by_distance = table(_DISTANCE_BINS, distance_masks)
    by_distance["max_distance"] = [q1, q2, distance.max()]
    return by_distance, table(_GAP_BINS, gap_masks)


def translation_summary_row(stat: str, units: pd.DataFrame) -> dict[str, Any]:
    """One stat's back-test metrics over the pairs where pace-only (B2) is defined."""
    used = units[units["pred_b2"].notna()]
    row: dict[str, Any] = {
        "stat": stat,
        "n_pairs": len(used),
        "n_players": int(used["player_id"].nunique()),
        "n_excluded_pace": len(units) - len(used),
    }
    for base, _ in TRANSLATION_BASELINES:
        mse_model, mse_base, gain, se, z = era_translate.weighted_comparison(
            used["y"], used["weight"], used["pred_model"], used[f"pred_{base}"], used["player_id"]
        )
        row["rmse_model"] = float(np.sqrt(mse_model))
        row |= {
            f"rmse_{base}": float(np.sqrt(mse_base)),
            f"gain_{base}": gain,
            f"se_{base}": se,
            f"z_{base}": z,
        }
    _, row["coverage"], row["coverage_lo"], row["coverage_hi"] = _covered(used)
    return row


def three_summary_row(units: pd.DataFrame) -> dict[str, Any]:
    """The 3P back-test metrics, weighted by target-season attempts."""
    row: dict[str, Any] = {
        "n_pairs": len(units),
        "n_players": int(units["player_id"].nunique()),
    }
    for base, column in (("b1", "pred_b1"), ("ablation", "pred_ablation")):
        mse_model, mse_base, gain, se, z = era_translate.weighted_comparison(
            units["y"], units["fg3a_t"], units["pred_model"], units[column], units["player_id"]
        )
        row["mse_model"] = mse_model
        row |= {f"mse_{base}": mse_base, f"gain_{base}": gain, f"se_{base}": se, f"z_{base}": z}
    _, row["coverage"], row["coverage_lo"], row["coverage_hi"] = _covered(units)
    row["n_b1_fallback"] = int(units["b1_fallback"].astype(bool).sum())
    return row


def _outcome(gain: float, se: float) -> str:
    """``beats``, ``ties`` or ``loses``, exactly as ``verdict_clause`` words it."""
    clause = verdict_clause(gain, se, "it", "")
    return next((word for word in ("beats", "ties") if clause.startswith(word)), "loses")


def translation_headline(summary: pd.DataFrame) -> str:
    """The Summary's first sentence for translation: every loss, by baseline and stat."""
    parts = []
    for base, name in TRANSLATION_BASELINES:
        lost = [
            str(r["stat"])
            for r in summary.to_dict("records")
            if _outcome(r[f"gain_{base}"], r[f"se_{base}"]) == "loses"
        ]
        if lost:
            parts.append(f"to {name} on {', '.join(lost)}")
    if not parts:
        return "Translation loses to neither raw carry-over nor pace-only on any stat."
    return f"Translation loses {' and '.join(parts)}."


def three_headline(row: Mapping[str, Any]) -> str:
    """The Summary's first sentence for 3-point skill: every loss by name."""
    lost = [
        name
        for base, name in THREE_BASELINES
        if _outcome(row[f"gain_{base}"], row[f"se_{base}"]) == "loses"
    ]
    if not lost:
        return "3-point skill loses to neither raw carry-over (B1) nor the no-FT ablation."
    return f"3-point skill loses to {' and to '.join(lost)}."


def coverage_clause(summary: pd.DataFrame) -> str:
    """How many stats have coverage below nominal even at the Wilson upper bound."""
    n, total = int((summary["coverage_hi"] < NOMINAL_COVERAGE).sum()), len(summary)
    if n == 0:
        which = f"none of the {total} stats"
    elif n == total:
        which = f"all {total} stats"
    else:
        which = f"{n} of {total} stats"
    return (
        f"below the nominal {NOMINAL_COVERAGE} for {which} "
        f"(Wilson upper bound < {NOMINAL_COVERAGE})"
    )


def three_widening_sentence(c: float) -> str:
    """Whether the 3P interval widens with era distance, from the fitted drift c3 (M5b)."""
    if c <= 0.0:
        return (
            "The fitted 3P skill drift is 0, so the 3P interval does not widen with era distance."
        )
    return (
        f"The 3P interval widens with era distance through the fitted skill drift (c3 = "
        f"{_fmt(c, '.5f')} per unit era distance, M5b); at distance 0 it is the translated "
        "posterior interval."
    )


def widening_sentence(models: pd.DataFrame) -> str:
    """Which stats' intervals do not widen with era distance itself (distance coefficient 0)."""
    zero = [str(s) for s in models.loc[models["distance"] == 0.0, "stat"]]
    total = len(models)
    if not zero:
        return (
            f"The fitted distance coefficient is above 0 for all {total} stats, so each stat's "
            "interval widens with era distance itself."
        )
    which = f"all {total} stats" if len(zero) == total else ", ".join(zero)
    return (
        f"The fitted distance coefficient is exactly 0 for {which}: for these stats the interval "
        "does not widen with era distance itself. Any rise across the distance tertiles comes "
        "from the other terms, which the sigma² split in the translation section reports. This "
        "matters for hypothetical translations, which set target minutes equal to source minutes "
        "(D6)."
    )


def large_volume_clause(units: pd.DataFrame) -> str:
    """Coverage over the pairs whose target season has at least ``MIN_TARGET_ATTEMPTS`` 3PA."""
    n, coverage, lo, hi = _covered(units[units["fg3a_t"] >= MIN_TARGET_ATTEMPTS])
    return (
        f"{_fmt(coverage)} {_interval(lo, hi)} for the {n} pairs with at least "
        f"{MIN_TARGET_ATTEMPTS} target-season 3PA"
    )


def variance_rise(units: pd.DataFrame, models: pd.DataFrame) -> dict[str, float]:
    """Rise of mean sigma² from the low to the high distance tertile, split by model term.

    Each pair's sigma² is its stat's const + distance·D + inv_minutes·h + rank_sq·z_s² (M3d), so
    the four terms and the constant add up to the total. The constant is per stat, so its rise is a
    change in stat mix across the tertiles. Pooled over stats; ``units`` must hold the pairs the
    tables use.
    """
    coef = models.set_index("stat").loc[units["stat"].to_numpy()]
    h = (
        era_translate.MINUTES_UNIT / units["min_s"].to_numpy()
        + era_translate.MINUTES_UNIT / units["min_t"].to_numpy()
    )
    terms = pd.DataFrame(
        {
            "distance": coef["distance"].to_numpy() * units["distance"].to_numpy(),
            "minutes": coef["inv_minutes"].to_numpy() * h,
            "stat mix": coef["const"].to_numpy(),
            "rank": coef["rank_sq"].to_numpy() * units["z_s"].to_numpy() ** 2,
            "total": units["sigma"].to_numpy() ** 2,
        }
    )
    _, _, masks = _distance_tertiles(units["distance"].to_numpy(dtype=np.float64))
    low, high = masks[0], masks[2]
    return {
        name: float(terms.loc[high, name].mean() - terms.loc[low, name].mean())
        for name in (*RISE_TERMS, "total")
    }


def largest_term_sentence(rise: Mapping[str, float]) -> str:
    """Names the term that raises sigma² the most, or says that no term raises it."""
    positive = [name for name in RISE_TERMS if rise[name] > 0]
    if not positive:
        return "No term in the sigma² rise is positive."
    name = max(positive, key=lambda term: rise[term])
    return f"The largest positive term in the sigma² rise is {name} ({_fmt(rise[name], '+.3f')})."


def rise_sentence(rise: Mapping[str, float]) -> str:
    """The sigma² rise, its terms, and the largest positive term."""
    parts = ", ".join(f"{name} {_fmt(rise[name], '+.3f')}" for name in RISE_TERMS)
    return (
        f"Mean sigma² changes by {_fmt(rise['total'], '+.3f')} from the low to the high "
        f"era-distance tertile: {parts}. {largest_term_sentence(rise)}"
    )


def grid_sentence(grid: pd.DataFrame) -> str:
    """How many BIC configurations were excluded for a non-finite BIC, and the best of the rest."""
    finite = grid[np.isfinite(grid["bic"].to_numpy(dtype=np.float64))]
    best = finite.nsmallest(1, "bic").iloc[0]
    return (
        f"Excluded: {len(grid) - len(finite)} of {len(grid)} grid configurations (non-finite BIC). "
        f"The best of the rest is K = {int(best['k'])} ({best['cov_type']})."
    )


def _wilson_note(pairs: str, players: str, *, count_clause: bool) -> str:
    """Why the Wilson intervals are too narrow; box text adds that the stat count may be high."""
    note = (
        "Wilson treats pairs as independent, but many pairs share a player "
        f"({pairs} pairs from {players} players), so the Wilson intervals are too narrow"
    )
    if count_clause:
        return note + " and the count of stats below nominal may be overstated."
    return note + "."


def _against_nominal(lo: float, hi: float) -> str:
    """Where a coverage sits against nominal, decided by its Wilson bounds (not the point)."""
    if lo > NOMINAL_COVERAGE:
        return "above"
    if hi < NOMINAL_COVERAGE:
        return "below"
    return "consistent with"


def coverage_reading(subject: str, coverage: float, lo: float, hi: float) -> str:
    """Whether a coverage is above, below or consistent with nominal, and what that means for width.

    The verdict uses the Wilson bounds, as ``gap_sentence`` does: a point estimate on one side
    of nominal is not a miss while its Wilson interval still contains nominal.
    """
    verdict = _against_nominal(lo, hi)
    if verdict == "above":
        side = (
            f"above nominal {NOMINAL_COVERAGE} because its Wilson lower bound {_fmt(lo)} is over "
            f"{NOMINAL_COVERAGE}, so the interval is wider than it needs to be"
        )
    elif verdict == "below":
        side = (
            f"below nominal {NOMINAL_COVERAGE} because its Wilson upper bound {_fmt(hi)} is under "
            f"{NOMINAL_COVERAGE}, so the interval is too narrow"
        )
    else:
        side = f"consistent with nominal {NOMINAL_COVERAGE} (Wilson 95% {_interval(lo, hi)})"
    return f"{subject} coverage {_fmt(coverage)} is {side}."


def minutes_coverage_sentence(units: pd.DataFrame) -> str:
    """Pooled coverage by target minutes, on the pairs where pace-only is defined (reporting only).

    The bins (under 250, 250 to 1000, over 1000 target minutes) only report; they never enter a
    fit. Each bin's verdict comes from its Wilson bounds, so the sentence reads correctly
    whichever bins sit above or below nominal.
    """
    used = units[units["pred_b2"].notna()]
    minutes = used["min_t"].to_numpy(dtype=np.float64)
    bins = (
        ("under 250", minutes < 250.0),
        ("250 to 1000", (minutes >= 250.0) & (minutes <= 1000.0)),
        ("over 1000", minutes > 1000.0),
    )
    parts = []
    for label, mask in bins:
        n, coverage, lo, hi = _covered(used[mask])
        if n == 0:
            parts.append(f"{label} minutes has no pairs")
        else:
            parts.append(
                f"{label} minutes {_fmt(coverage)} (Wilson 95% {_interval(lo, hi)}, n = {n}, "
                f"{_against_nominal(lo, hi)} nominal {NOMINAL_COVERAGE})"
            )
    return (
        "Pooled coverage by target minutes: "
        + "; ".join(parts)
        + ". Reporting bins only; they do not enter the fit."
    )


def gap_sentence(by_gap: pd.DataFrame) -> str:
    """The longest season-gap bin's coverage, with the Wilson upper bound that decides 'below'."""
    row = by_gap.loc[by_gap["bin"] == _GAP_BINS[-1]].iloc[0]
    hi = float(row["coverage_hi"])
    if hi < NOMINAL_COVERAGE:
        verdict = f"which is below nominal because its Wilson upper bound {_fmt(hi)} is under "
        verdict += f"{NOMINAL_COVERAGE}"
    else:
        verdict = f"which is not below nominal because its Wilson upper bound {_fmt(hi)} is at "
        verdict += f"least {NOMINAL_COVERAGE}"
    covers = f"covers {_fmt(row['coverage'])} {_interval(row['coverage_lo'], hi)}"
    return f"The longest gap bin ({row['bin']} seasons apart) {covers}, {verdict}."


def gap_clause(by_gap: pd.DataFrame) -> str:
    """The Summary's short form of ``gap_sentence``: coverage and the nominal verdict."""
    row = by_gap.loc[by_gap["bin"] == _GAP_BINS[-1]].iloc[0]
    hi = float(row["coverage_hi"])
    verdict = "below nominal" if hi < NOMINAL_COVERAGE else "not below nominal"
    return (
        f"the longest gap bin ({row['bin']} seasons apart) covers {_fmt(row['coverage'])}, "
        f"{verdict} (Wilson upper bound {_fmt(hi)})"
    )


def _rank_row(label: str, sub: pd.DataFrame) -> dict[str, Any]:
    """Coverage, player-clustered SE and the below and above shares of one source-rank bin."""
    n = len(sub)
    if n == 0:
        return {
            "bin": label,
            "n": 0,
            "n_players": 0,
            "coverage": np.nan,
            "se": np.nan,
            "below": np.nan,
            "above": np.nan,
        }
    inside = (sub["y"] >= sub["lo"]) & (sub["y"] <= sub["hi"])
    covered: FloatArray = np.asarray(inside, dtype=np.float64)
    return {
        "bin": label,
        "n": n,
        "n_players": int(sub["player_id"].nunique()),
        "coverage": float(covered.mean()),
        "se": _clustered_se(covered, sub["player_id"].to_numpy()),
        "below": float((sub["y"] < sub["lo"]).mean()),
        "above": float((sub["y"] > sub["hi"]).mean()),
    }


def rank_coverage(units: pd.DataFrame) -> pd.DataFrame:
    """Back-test coverage by source rank Phi(z_s), over the pairs with a pace-only baseline (M3d).

    ``below`` and ``above`` are the shares of pairs with ``y`` under ``lo`` and over ``hi``. The
    rank is the source season's, never the target's. Reporting only: no fit reads this table.
    """
    used = units[units["pred_b2"].notna()]
    rank = special.ndtr(used["z_s"].to_numpy(dtype=np.float64))
    rows = [
        _rank_row(label, used[(rank >= lower) & (rank < upper)])
        for label, lower, upper in RANK_BINS
    ]
    top_lower = RANK_BINS[-1][1]
    both_large = (
        (rank >= top_lower)
        & (used["min_s"].to_numpy() > LARGE_MINUTES)
        & (used["min_t"].to_numpy() > LARGE_MINUTES)
    )
    rows.append(_rank_row(TOP_LARGE_LABEL, used[both_large]))
    return pd.DataFrame(rows)


DIRECTION_COLUMNS = ["direction", "bin", "n", "n_players", "coverage", "se", "below", "above"]
STAR_COLUMNS = ["direction", "stat", "bin", "n", "n_players", "coverage", "se", "below", "above"]


def _direction_rows(direction: str, units: pd.DataFrame) -> list[dict[str, Any]]:
    """All, bottom-5%, top-5% and full-time top-5% coverage for one direction (pace-defined)."""
    used = units[units["pred_b2"].notna()]
    rank = special.ndtr(used["z_s"].to_numpy(dtype=np.float64))
    bottom_upper = RANK_BINS[0][2]
    top_lower = RANK_BINS[-1][1]
    both_large = (used["min_s"].to_numpy() > LARGE_MINUTES) & (
        used["min_t"].to_numpy() > LARGE_MINUTES
    )
    masks = [
        ("all", np.ones(len(used), dtype=bool)),
        (RANK_BINS[0][0], rank < bottom_upper),
        (TOP_RANK_LABEL, rank >= top_lower),
        (TOP_LARGE_LABEL, (rank >= top_lower) & both_large),
    ]
    return [{"direction": direction, **_rank_row(label, used[mask])} for label, mask in masks]


def direction_coverage(forward: pd.DataFrame, backward: pd.DataFrame) -> pd.DataFrame:
    """Coverage by direction (forward: earlier to later; backward: later to earlier) and bin.

    Reporting only: no fit reads this table. Both directions use pace-defined pairs.
    """
    rows = _direction_rows("forward", forward) + _direction_rows("backward", backward)
    return pd.DataFrame(rows, columns=DIRECTION_COLUMNS)


def star_stat_coverage(forward: pd.DataFrame, backward: pd.DataFrame) -> pd.DataFrame:
    """Top-5% (``≥ 95%``) coverage per stat and direction, on pace-defined pairs. Reporting only."""
    rows: list[dict[str, Any]] = []
    for direction, units in (("forward", forward), ("backward", backward)):
        used = units[units["pred_b2"].notna()]
        top = special.ndtr(used["z_s"].to_numpy(dtype=np.float64)) >= RANK_BINS[-1][1]
        for stat in used["stat"].unique():
            is_stat = (used["stat"] == stat).to_numpy()
            rows.append(
                {
                    "direction": direction,
                    "stat": str(stat),
                    **_rank_row(TOP_RANK_LABEL, used[is_stat & top]),
                }
            )
    return pd.DataFrame(rows, columns=STAR_COLUMNS)


def worst_top_cell(star: pd.DataFrame) -> pd.Series:
    """The top-5% stat and direction with the lowest coverage, among cells with any pairs."""
    valid = star[star["n"] > 0]
    coverage = valid["coverage"].to_numpy(dtype=np.float64)
    return valid.iloc[int(np.argmin(coverage))]


def worst_top_cell_sentence(star: pd.DataFrame) -> str:
    """Names the worst top-5% cell with its coverage, player-clustered SE, pairs and players."""
    row = worst_top_cell(star)
    return (
        f"The weakest top-5% cell is {row['stat']} {row['direction']} at "
        f"{_fmt(row['coverage'])} (player-clustered SE {_fmt(row['se'])}; {int(row['n'])} pairs, "
        f"{int(row['n_players'])} players)."
    )


def point_end_count(units: pd.DataFrame) -> tuple[int, int]:
    """Pairs with a lower or upper end exactly at the point, and all pace-defined pairs.

    Counts stat-pairs pooled over stats. A point of 0 whose lower end is also 0 counts like any
    other pair with an end at the point.
    """
    used = units[units["pred_b2"].notna()]
    at_point = (used["lo"] == used["pred_model"]) | (used["hi"] == used["pred_model"])
    return int(at_point.sum()), len(used)


def rank_verdict(row: Mapping[str, Any]) -> str:
    """Whether a rank bin's coverage is below, above or consistent with nominal (±1.96 SE)."""
    if not np.isfinite(float(row["se"])):
        return "the SE is undefined, so there is no verdict"
    lo = float(row["coverage"]) - SE_MULTIPLE * float(row["se"])
    hi = float(row["coverage"]) + SE_MULTIPLE * float(row["se"])
    nominal = _fmt(NOMINAL_COVERAGE, ".2f")
    if hi < NOMINAL_COVERAGE:
        return f"below the nominal {nominal}"
    if lo > NOMINAL_COVERAGE:
        return f"above the nominal {nominal}"
    return f"consistent with the nominal {nominal}"


def rank_clause(row: Mapping[str, Any]) -> str:
    """The Summary's short form of the top-bin coverage, its SE and the verdict."""
    return (
        f"source ranks in the top 5% cover {_fmt(row['coverage'])} (SE {_fmt(row['se'])}), "
        f"{rank_verdict(row)}"
    )


def rank_reading(row: Mapping[str, Any]) -> str:
    """The top-bin sentence of the back-test: coverage, its SE, the ±1.96 SE band and verdict."""
    lo = float(row["coverage"]) - SE_MULTIPLE * float(row["se"])
    hi = float(row["coverage"]) + SE_MULTIPLE * float(row["se"])
    if not np.isfinite(float(row["se"])):
        return f"Top-5% source ranks (≥ 95%) cover {_fmt(row['coverage'])}; {rank_verdict(row)}."
    return (
        f"Top-5% source ranks (≥ 95%) cover {_fmt(row['coverage'])} (player-clustered SE "
        f"{_fmt(row['se'])}; 1.96 SE gives {_fmt(lo)} to {_fmt(hi)}), which is {rank_verdict(row)}."
    )


def _span(values: pd.Series) -> str:
    """One number, or ``low to high`` when the values differ."""
    low, high = int(values.min()), int(values.max())
    return str(low) if low == high else f"{low} to {high}"


# ------------------------------------------------------------------ run


@dataclass(frozen=True)
class _Eras:
    z: pd.DataFrame
    mean: pd.Series
    sd: pd.Series
    pca: era_segments.PcaResult
    k: int
    cov_type: str
    grid: pd.DataFrame
    table: pd.DataFrame
    jumps: pd.DataFrame
    candidates: pd.DataFrame
    agreement: dict[str, Any]

    @property
    def by_season(self) -> dict[str, int]:
        return {
            str(s): int(e) for s, e in zip(self.table["season"], self.table["era_id"], strict=True)
        }

    @property
    def breakpoints(self) -> list[str]:
        return list(self.agreement["dp_breaks"])


def _define_eras(features: pd.DataFrame, seed: int, n_perm: int) -> _Eras:
    z, mean, sd = era_segments.standardize(features, era_data.FEATURES)
    pca = era_segments.pca_scores(z, seed=seed, n_perm=n_perm)
    scores = pca.scores.to_numpy()
    model, grid = era_segments.select_k(scores, seed=seed, k_max=era_segments.K_MAX)
    if model.k == era_segments.K_MAX:
        raise RuntimeError(f"BIC chose K = {model.k}, the grid edge; stop and report (S1/S6)")
    starts = era_segments.segment(scores, model.k)
    table = era_segments.era_table(list(z.index), starts, model.predict_proba(scores))
    jumps = era_segments.season_jumps(z)
    wanted = era_segments.CANDIDATES
    candidates = era_segments.candidate_table(jumps, table, wanted)
    check_jumps(jumps, z, wanted)
    return _Eras(
        z=z,
        mean=mean,
        sd=sd,
        pca=pca,
        k=model.k,
        cov_type=str(model.cov_type),
        grid=grid,
        table=table,
        jumps=jumps,
        candidates=candidates,
        agreement=era_segments.gmm_agreement(table),
    )


def _season_distances(z: pd.DataFrame) -> pd.DataFrame:
    """Season x season era distance table, built once from the standardised features."""
    seasons = [str(season) for season in z.index]
    dist = [[era_translate.era_distance(z, s, [t]) for t in seasons] for s in seasons]
    return pd.DataFrame(dist, index=seasons, columns=seasons)


def _translate_stats(
    box: pd.DataFrame,
    train: frozenset[int],
    heldout: frozenset[int],
    eras: _Eras,
    pace: pd.Series,
) -> tuple[dict[str, era_translate.IntervalModel], pd.DataFrame, pd.DataFrame]:
    """Fit each stat's interval model on training players and back-test the held-out ones.

    Returns the models, the forward units (the earlier season to the later, used for every gain
    and RMSE) and the reverse units (later to earlier, used for the direction coverage only).
    """
    models: dict[str, era_translate.IntervalModel] = {}
    forward: list[pd.DataFrame] = []
    reverse: list[pd.DataFrame] = []
    for stat in COUNT_STATS:
        r = era_translate.rates(box, stat)
        refs = era_translate.build_refs(r, train)
        errors = era_translate.training_errors(r, refs, train, eras.z)
        models[stat] = era_translate.fit_interval_model(errors, stat, eras.by_season)
        for direction, bucket in ((False, forward), (True, reverse)):
            bucket.append(
                era_translate.backtest_units(
                    r,
                    refs,
                    heldout,
                    eras.by_season,
                    eras.z,
                    pace,
                    models[stat],
                    stat,
                    reverse=direction,
                )
            )
    return models, pd.concat(forward, ignore_index=True), pd.concat(reverse, ignore_index=True)


@dataclass(frozen=True)
class _ThreeFit:
    prior: dict[str, tuple[float, float]]
    model: three_point.ThreePointModel
    ablation: three_point.ThreePointModel
    posterior: pd.DataFrame
    drift: three_point.SkillDrift


def _fit_three(box: pd.DataFrame, train: frozenset[int], distances: pd.DataFrame) -> _ThreeFit:
    prior = three_point.fit_ft_prior(box, train)
    model = three_point.fit_three_point(box, prior, train)
    ablation = three_point.fit_three_point(box, prior, train, use_ft=False)
    post = three_point.posterior(box, prior, model)
    drift = three_point.fit_drift(post, model, train, distances)
    return _ThreeFit(prior, model, ablation, post, drift)


def _worked_example(
    box: pd.DataFrame,
    team_players: Sequence[int],
    heldout: frozenset[int],
    train: frozenset[int],
    eras: _Eras,
    models: Mapping[str, era_translate.IntervalModel],
    three: _ThreeFit,
) -> pd.DataFrame:
    """Translate the team's top-minute players into one season and into the last era (M6)."""
    season_box = box[box["season"] == EXAMPLE_SEASON]
    top = (
        season_box[season_box["player_id"].isin(team_players)]
        .sort_values(["minutes", "player_id"], ascending=[False, True])
        .head(EXAMPLE_TOP)
    )
    players = top.to_dict("records")
    if not players:
        raise ValueError(f"no players for team {EXAMPLE_TEAM} in {EXAMPLE_SEASON}")
    last = eras.table[eras.table["era_id"] == eras.table["era_id"].max()]
    targets = [
        (EXAMPLE_TARGET, [EXAMPLE_TARGET]),
        (str(last["era_label"].iloc[0]), [str(s) for s in last["season"]]),
    ]
    rows: list[dict[str, Any]] = []

    def add(player: Mapping[Any, Any], stat: str, target: str, values: Sequence[float]) -> None:
        rows.append(
            {
                "player_id": int(player["player_id"]),
                "player_name": str(player["player_name"]),
                "minutes": float(player["minutes"]),
                "member": int(player["player_id"]) not in heldout,
                "stat": stat,
                "target": target,
                **dict(zip(("source_rate", "point", "lo", "hi"), values, strict=True)),
            }
        )

    for stat in COUNT_STATS:
        r = era_translate.rates(box, stat)
        refs = era_translate.build_refs(r, train)
        season_rows = r[r["season"] == EXAMPLE_SEASON]
        source = {int(x["player_id"]): x for x in season_rows.to_dict("records")}
        for target, seasons in targets:
            target_ref = era_translate.pooled_ref(r, train, seasons)
            for player in players:
                pid = int(player["player_id"])
                if pid not in source:
                    add(player, stat, target, [np.nan] * 4)
                    continue
                rate = float(source[pid]["rate"])
                point, lo, hi = era_translate.translate_hypothetical(
                    rate,
                    float(source[pid]["weight"]),
                    EXAMPLE_SEASON,
                    seasons,
                    refs,
                    target_ref,
                    models[stat],
                    eras.z,
                    member=pid not in heldout,
                )
                add(player, stat, target, [rate, point, lo, hi])

    season_post = three.posterior[three.posterior["season"] == EXAMPLE_SEASON]
    post = {int(x["player_id"]): x for x in season_post.to_dict("records")}
    for target, seasons in targets:
        a_target = three.model.target_intercept(seasons)
        distance = era_translate.era_distance(eras.z, EXAMPLE_SEASON, seasons)
        drift_var = three.drift.c * distance
        for player in players:
            p = post[int(player["player_id"])]
            point, lo, hi = three_point.translate_interval(
                p["median"],
                p["lo"],
                p["hi"],
                three.model.a[EXAMPLE_SEASON],
                a_target,
                drift_var,
            )
            observed = p["fg3m_p"] / p["fg3a_p"] if p["fg3a_p"] > 0 else np.nan
            add(player, FG3_STAT, target, [float(observed), point, lo, hi])
    return pd.DataFrame(rows)


def _example_players(con: duckdb.DuckDBPyConnection) -> list[int]:
    found = con.execute(
        "SELECT DISTINCT player_id FROM raw_leaguegamelog__p WHERE season = ? AND team_id = ? "
        'AND "min" > 0',
        [era_data.check_era_seasons([EXAMPLE_SEASON])[0], EXAMPLE_TEAM],
    ).fetchall()
    return [int(row[0]) for row in found]


def run(args: argparse.Namespace) -> None:
    """Fit everything on the real or given database and write outputs, models and summary."""
    started = time.perf_counter()
    first, last = season_start_year(SEASONS_FIRST), season_start_year(SEASONS_LAST)
    seasons = era_data.check_era_seasons([season_str(y) for y in range(first, last + 1)])
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        box = era_data.player_season_box(con, seasons)
        features = era_data.league_features(con, seasons)
        coef = era_data.load_possession_coef(args.phase2_dir)
        pace = era_data.league_pace(con, seasons, coef)
        team_players = _example_players(con)
    finally:
        con.close()

    ids = [int(i) for i in box.loc[box["minutes"] > 0, "player_id"].unique()]
    heldout = era_data.heldout_players(ids, seed=args.seed)
    train = frozenset(ids) - heldout
    eras = _define_eras(features, args.seed, args.n_perm)
    distances = _season_distances(eras.z)
    models, units, reverse_units = _translate_stats(
        box, train, heldout, eras, pace.set_index("season")["pace"]
    )
    summary_rows = pd.DataFrame(
        [translation_summary_row(s, units[units["stat"] == s]) for s in COUNT_STATS]
    )
    by_distance, by_gap = widening_tables(units[units["pred_b2"].notna()])

    three = _fit_three(box, train, distances)
    by_rate, by_era = three_point.width_tables(three.posterior, train, eras.by_season)
    three_units = three_point.backtest_units(
        box,
        three.prior,
        three.model,
        three.ablation,
        heldout,
        eras.by_season,
        features.set_index("season")["fg3_pct"],
        three.drift,
        distances,
        seed=args.seed,
        n_draws=args.n_draws,
    )
    example = _worked_example(box, team_players, heldout, train, eras, models, three)

    out: Path = args.outputs_dir
    z_columns = eras.z.add_prefix("z_").reset_index()
    frames = {
        "era_features": features.merge(z_columns, on="season", validate="1:1"),
        "league_pace": pace,
        "eras": eras.table,
        "era_bic": eras.grid,
        "era_jumps": eras.jumps,
        "era_candidates": eras.candidates,
        "heldout_players": pd.DataFrame({"player_id": sorted(heldout)}),
        "interval_models": pd.DataFrame(
            [
                {
                    "stat": s,
                    **m.coef,
                    "intercept": m.intercept,
                    "slope": m.slope,
                    "q_lo": m.q_lo,
                    "q_hi": m.q_hi,
                    "n_pairs": m.n_pairs,
                    "n_cross": m.n_cross,
                    "mean_e": m.mean_e,
                    "rho": m.rho,
                }
                for s, m in models.items()
            ]
        ),
        "translation_units": units,
        "translation_summary": summary_rows,
        "translation_coverage_rank": rank_coverage(units),
        "translation_coverage_direction": direction_coverage(units, reverse_units),
        "translation_coverage_star_stat": star_stat_coverage(units, reverse_units),
        "translation_coverage_distance": by_distance,
        "translation_coverage_gap": by_gap,
        "three_posterior": three.posterior,
        "three_units": three_units,
        "three_coverage_distance": three_coverage_distance(three_units),
        "three_summary": pd.DataFrame([three_summary_row(three_units)]),
        "three_width_rate": by_rate,
        "three_width_era": by_era,
        "example_chi_1995_96": example,
    }
    for name, frame in frames.items():
        _write_parquet(frame, out / f"{name}.parquet")

    commit = git_commit()
    wall = time.perf_counter() - started
    _write_models(args, seasons, commit, wall, eras, models, three)
    _write_json(
        out / SUMMARY_FILE,
        {
            "seed": args.seed,
            "git_commit": commit,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "seasons": seasons,
            "n_players": len(ids),
            "n_heldout": len(heldout),
            "heldout_share": era_data.HELDOUT_SHARE,
            "coef": coef,
            "tiers": TIERS,
            "n_perm": args.n_perm,
            "n_draws": args.n_draws,
            "q": eras.pca.q,
            "k": eras.k,
            "cov_type": eras.cov_type,
            "breakpoints": eras.breakpoints,
            "ari": eras.agreement["ari"],
            "example_season": EXAMPLE_SEASON,
            "wall_seconds": round(wall, 2),
        },
    )


def _write_models(
    args: argparse.Namespace,
    seasons: Sequence[str],
    commit: str,
    wall: float,
    eras: _Eras,
    models: Mapping[str, era_translate.IntervalModel],
    three: _ThreeFit,
) -> None:
    def meta(draws: int) -> dict[str, Any]:
        return _model_meta(
            seed=args.seed, B=draws, train=seasons, tiers=TIERS, commit=commit, wall=wall
        )

    _write_json(
        args.models_dir / "era_model.json",
        meta(args.n_perm)
        | {
            "n_perm": args.n_perm,
            "features": list(era_data.FEATURES),
            "mean": eras.mean.to_dict(),
            "sd": eras.sd.to_dict(),
            "eigenvalues": eras.pca.eigenvalues,
            "null_q95": eras.pca.null_q95,
            "q": eras.pca.q,
            "loadings": eras.pca.loadings,
            "k": eras.k,
            "cov_type": eras.cov_type,
            "breakpoints": eras.breakpoints,
        },
    )
    _write_json(
        args.models_dir / "translation_model.json",
        meta(0)
        | {
            "stats": {
                s: {
                    "coef": m.coef,
                    "intercept": m.intercept,
                    "slope": m.slope,
                    "q_lo": m.q_lo,
                    "q_hi": m.q_hi,
                    "n_pairs": m.n_pairs,
                    "n_cross": m.n_cross,
                    "mean_e": m.mean_e,
                    "rho": m.rho,
                }
                for s, m in models.items()
            },
            "MINUTES_UNIT": era_translate.MINUTES_UNIT,
            "note": "Quantile references are not stored: rebuild them from the player-season box "
            "table, excluding the ids in heldout_players.parquet.",
        },
    )
    _write_json(
        args.models_dir / "three_point.json",
        meta(args.n_draws)
        | {
            "ft_prior": {s: {"mu": mu, "kappa": k} for s, (mu, k) in three.prior.items()},
            "a": three.model.a,
            "b": three.model.b,
            "kappa": three.model.kappa,
            "x_mean": three.model.x_mean,
            "ablation": {"a": three.ablation.a, "kappa": three.ablation.kappa},
            "nll": three.model.nll,
            "n_rows": three.model.n_rows,
            "drift": {
                "c": three.drift.c,
                "nll": three.drift.nll,
                "nll_zero": three.drift.nll_zero,
                "n_pairs": three.drift.n_pairs,
            },
        },
    )


# ------------------------------------------------------------------ report


def _read(out: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(out / f"{name}.parquet")


def _one_row(out: Path, name: str) -> dict[str, Any]:
    # to_dict("records") keeps counts as integers; iloc[0] would upcast them to float.
    return {str(k): v for k, v in _read(out, name).to_dict("records")[0].items()}


def _top_rank_row(out: Path) -> dict[str, Any]:
    """The top-5% (``≥ 95%``) row of the source-rank table, as a plain dict."""
    table = _read(out, "translation_coverage_rank")
    return {str(k): v for k, v in table.loc[table["bin"] == TOP_RANK_LABEL].iloc[0].items()}


def centre_sentence(models: pd.DataFrame) -> str:
    """What the centre a + b·z_s does, with the fitted slope range and fixed-point ranks (D5, M3d).

    The fixed point Φ(a/(1 − b)) exists only for b < 1, so the ranks are read over those stats.
    Stats with b ≥ 1 are named as having none. The sentence stays true for any slopes.
    """
    slopes = models["slope"].to_numpy(dtype=np.float64)
    text = (
        f"The fitted slopes run from {_fmt(float(slopes.min()), '.3f')} to "
        f"{_fmt(float(slopes.max()), '.3f')}. The point keeps the player's rank (D5), while the "
        "interval centre a + b·z_s moves each source rank toward its fixed point Φ(a/(1 − b)) when "
        "b < 1 and away from it when b > 1, so the point can sit near one end of its interval."
    )
    pulled = models[models["slope"] < 1.0]
    if pulled.empty:
        return text + (" No stat has b < 1, so the centre pulls no rank toward a fixed point.")
    ranks = [
        (float(special.ndtr(a / (1.0 - b))), stat)
        for stat, a, b in zip(pulled["stat"], pulled["intercept"], pulled["slope"], strict=True)
    ]
    low_rank, low_stat = min(ranks)
    high_rank, high_stat = max(ranks)
    text += (
        f" For the stats with b < 1 the fixed points run from source rank {_fmt(low_rank)} "
        f"({low_stat}) to {_fmt(high_rank)} ({high_stat}); a source rank above its fixed point is "
        "pulled down and one below it is pulled up."
    )
    no_fixed = list(models.loc[models["slope"] >= 1.0, "stat"])
    if no_fixed:
        text += f" Stats with b ≥ 1 have no such pull: {', '.join(no_fixed)}."
    return text


def _rank_section_text(out: Path) -> str:
    """Source-rank table, its top-bin sentence and the count of pairs with an end at the point."""
    table = _read(out, "translation_coverage_rank")
    rows = [
        [
            r["bin"],
            r["n"],
            r["n_players"],
            _fmt(r["coverage"]),
            _fmt(r["se"]),
            _fmt(r["below"]),
            _fmt(r["above"]),
        ]
        for r in table.to_dict("records")
    ]
    counted, total = point_end_count(_read(out, "translation_units"))
    return "\n\n".join(
        [
            "Back-test coverage by source rank (pace-defined pairs; bins on Φ(z_s), reporting "
            "only, never in a fit; SE clustered by player; below and above are the shares of pairs "
            "under lo and over hi):",
            _md_table(["source rank", "n", "players", "coverage", "SE", "below", "above"], rows),
            rank_reading(_top_rank_row(out)),
            f"Held-out stat-pairs with an end equal to the point: {counted} of {total} "
            "(pace-defined pairs, all stats pooled). A pair counts when its lower or upper end "
            "equals the point exactly, including a point of 0 whose lower end is also 0.",
        ]
    )


def _direction_cell(table: pd.DataFrame, direction: str, label: str) -> dict[str, Any]:
    sub = table[(table["direction"] == direction) & (table["bin"] == label)]
    return {str(k): v for k, v in sub.iloc[0].items()}


def _verdict_sentence(label: str, direction: str, row: Mapping[str, Any]) -> str:
    return (
        f"{label} ({direction}) cover {_fmt(row['coverage'])} (player-clustered SE "
        f"{_fmt(row['se'])}, n {int(row['n'])} pairs), {rank_verdict(row)}; the shares under lo "
        f"and over hi are {_fmt(row['below'])} and {_fmt(row['above'])}."
    )


def miss_lean(row: Mapping[str, Any]) -> str:
    """Which side the misses fall on, read from the below and above shares of one row."""
    below, above = float(row["below"]), float(row["above"])
    if below > above:
        return "below"
    if above > below:
        return "above"
    return "on neither side"


def direction_sentences(table: pd.DataFrame, star: pd.DataFrame) -> str:
    """The weakest top-5% cell, the bottom-5% and full-time verdicts, and each miss lean.

    The lean is read from the table, so it names whichever side the data shows.
    """
    sentences = [worst_top_cell_sentence(star)]
    for direction in ("forward", "backward"):
        sentences.append(
            _verdict_sentence(
                "Bottom-5% source ranks",
                direction,
                _direction_cell(table, direction, RANK_BINS[0][0]),
            )
        )
        sentences.append(
            _verdict_sentence(
                "Full-time top-5% stars (both seasons > 1000 min)",
                direction,
                _direction_cell(table, direction, TOP_LARGE_LABEL),
            )
        )
    for direction in ("forward", "backward"):
        row = _direction_cell(table, direction, "all")
        sentences.append(
            f"Over all pace-defined {direction} pairs, misses lean {miss_lean(row)} (below "
            f"{_fmt(row['below'])}, above {_fmt(row['above'])})."
        )
    return " ".join(sentences)


def _direction_section_text(out: Path) -> str:
    """Direction and per-stat top-5% tables, with the sentences the report needs (R4, R5)."""
    table = _read(out, "translation_coverage_direction")
    star = _read(out, "translation_coverage_star_stat")
    rows = [
        [
            r["direction"],
            r["bin"],
            r["n"],
            r["n_players"],
            _fmt(r["coverage"]),
            _fmt(r["se"]),
            _fmt(r["below"]),
            _fmt(r["above"]),
        ]
        for r in table.to_dict("records")
    ]
    star_rows = [
        [
            r["direction"],
            r["stat"],
            r["n"],
            r["n_players"],
            _fmt(r["coverage"]),
            _fmt(r["se"]),
            _fmt(r["below"]),
            _fmt(r["above"]),
        ]
        for r in star.to_dict("records")
    ]
    head = ["direction", "n", "players", "coverage", "SE", "below", "above"]
    return "\n\n".join(
        [
            "Coverage by direction (pace-defined pairs; forward is the earlier season as source, "
            "backward the later one; reporting only, SE clustered by player). "
            "Coverage tables without a direction column, and the count of ends at the point, use "
            "forward pairs only:",
            _md_table(["direction", "bin", *head[1:]], rows),
            "Top-5% coverage by stat and direction:",
            _md_table(["direction", "stat", *head[1:]], star_rows),
            direction_sentences(table, star),
        ]
    )


def _rise(out: Path) -> dict[str, float]:
    """The sigma² rise over the pairs with a defined pace-only baseline, as the tables use."""
    units = _read(out, "translation_units")
    return variance_rise(units[units["pred_b2"].notna()], _read(out, "interval_models"))


def _load(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found; run without --report-only first")
    loaded: dict[str, Any] = json.loads(path.read_text())
    return loaded


def _bullets(items: Iterable[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _interval(lo: float, hi: float, spec: str = ".3f") -> str:
    return f"[{_fmt(lo, spec)}, {_fmt(hi, spec)}]"


def _counts(pairs: Iterable[tuple[float, float]]) -> str:
    outcomes = [_outcome(gain, se) for gain, se in pairs]
    return ", ".join(f"{word} {outcomes.count(word)}" for word in ("beats", "ties", "loses"))


def _translation_counts(summary: pd.DataFrame) -> str:
    return "; ".join(
        f"against {name}: "
        + _counts(zip(summary[f"gain_{base}"], summary[f"se_{base}"], strict=True))
        for base, name in TRANSLATION_BASELINES
    )


def _top_both_directions(out: Path) -> str:
    """Top-5% coverage forward and backward, and the weakest top-5% stat (reporting only)."""
    table = _read(out, "translation_coverage_direction")
    star = _read(out, "translation_coverage_star_stat")
    fwd = _direction_cell(table, "forward", TOP_RANK_LABEL)
    bwd = _direction_cell(table, "backward", TOP_RANK_LABEL)
    worst = worst_top_cell(star)
    return (
        f"Top-5% coverage is {_fmt(fwd['coverage'])} forward and {_fmt(bwd['coverage'])} backward; "
        f"the weakest top-5% stat is {worst['stat']} ({worst['direction']}, "
        f"{_fmt(worst['coverage'])})."
    )


def _summary_section(s: Mapping[str, Any], out: Path, three_model: Mapping[str, Any]) -> str:
    summary = _read(out, "translation_summary")
    sigma = _read(out, "translation_coverage_distance")["mean_sigma"].tolist()
    three = _one_row(out, "three_summary")
    rises = "rises" if sigma[-1] > sigma[0] else "does **not** rise"
    breaks = ", ".join(s["breakpoints"]) or "none"
    three_detail = "; ".join(
        verdict_clause(three[f"gain_{base}"], three[f"se_{base}"], name, "(3P%)²")
        for base, name in THREE_BASELINES
    )
    wilson = _wilson_note(_span(summary["n_pairs"]), _span(summary["n_players"]), count_clause=True)
    gap = gap_clause(_read(out, "translation_coverage_gap"))
    widening = widening_sentence(_read(out, "interval_models"))
    return "## Summary\n\n" + _bullets(
        [
            f"Era definition has no baseline to lose to. {s['k']} eras (GMM BIC on {s['q']} "
            f"principal components), new eras starting {breaks}; agreement between the "
            f"segmentation and the GMM labels is ARI {_fmt(s['ari'])}.",
            f"{translation_headline(summary)} Stat counts, {_translation_counts(summary)}. 95% "
            f"intervals cover {_fmt(summary['coverage'].min())} to "
            f"{_fmt(summary['coverage'].max())} of held-out pairs across stats, "
            f"{coverage_clause(summary)}; {gap}. {wilson} "
            f"Mean interval sigma {rises} from the low to "
            f"the high era-distance tertile ({_fmt(sigma[0])} to {_fmt(sigma[-1])}). "
            f"{largest_term_sentence(_rise(out))} {widening} In the back-test, "
            f"{rank_clause(_top_rank_row(out))}. {_top_both_directions(out)}",
            f"{three_headline(three)} The model {three_detail}. Its 95% predictive interval "
            f"covers {_fmt(three['coverage'])} of held-out pairs "
            f"({large_volume_clause(_read(out, 'three_units'))}). "
            f"{three_widening_sentence(three_model['drift']['c'])}",
        ]
    )


def _data_section(s: Mapping[str, Any], out: Path) -> str:
    features = _read(out, "era_features")
    pace = _read(out, "league_pace")
    coverage = []
    for feature in era_data.FEATURES:
        worst = features.iloc[int(features[f"cov_{feature}"].to_numpy().argmin())]
        coverage.append([feature, _fmt(worst[f"cov_{feature}"]), worst["season"]])
    return "\n\n".join(
        [
            "## Data and tiers",
            _bullets(
                [
                    "Data tier: box (game logs).",
                    f"Seasons: {s['seasons'][0]} to {s['seasons'][-1]} ({len(s['seasons'])}).",
                    f"Players with minutes: {s['n_players']}; training "
                    f"{s['n_players'] - s['n_heldout']}, held out {s['n_heldout']}.",
                    f"Possession coefficient c = {s['coef']} (Phase 2).",
                ]
            ),
            "Lowest share of season minutes behind each feature (`cov_<feature>`):",
            _md_table(["feature", "minimum cov", "season"], coverage),
            "League pace (possessions per team per 48 minutes):",
            _md_table(
                ["season", "pace", "n_used", "n_played"],
                [[r.season, _fmt(r.pace, ".2f"), r.n_used, r.n_played] for r in pace.itertuples()],
            ),
        ]
    )


def _eras_section(s: Mapping[str, Any], out: Path, model: Mapping[str, Any]) -> str:
    table = _read(out, "eras")
    grid = _read(out, "era_bic").head(10)
    jumps = _read(out, "era_jumps").sort_values(["rank", "season"]).head(5)
    candidates = _read(out, "era_candidates")
    agreement: Any = era_segments.gmm_agreement(table)
    features = model["features"]
    eras = [
        [e, g["season"].iloc[0], g["season"].iloc[-1], len(g)] for e, g in table.groupby("era_id")
    ]
    eigen = [
        [i + 1, _fmt(e), _fmt(n), "yes" if i < model["q"] else "no"]
        for i, (e, n) in enumerate(zip(model["eigenvalues"], model["null_q95"], strict=True))
    ]
    loadings = [
        [f"pc{i + 1}", *(_fmt(v, ".2f") for v in row)] for i, row in enumerate(model["loadings"])
    ]
    return "\n\n".join(
        [
            "## Eras",
            _md_table(["era", "first", "last", "seasons"], eras),
            f"GMM BIC grid, 10 best (chosen: K = {s['k']}, {s['cov_type']}):",
            _md_table(
                ["K", "covariance", "BIC"],
                [[r.k, r.cov_type, _fmt(r.bic, ".2f")] for r in grid.itertuples()],
            ),
            grid_sentence(_read(out, "era_bic")),
            f"Horn's parallel analysis keeps q = {model['q']} components:",
            _md_table(["component", "eigenvalue", "null 95th", "kept"], eigen),
            "Loadings:",
            _md_table(["component", *features], loadings),
            f"GMM agreement: ARI {_fmt(agreement['ari'])}. Seasons where the GMM label changes "
            "or a segment starts, but not both: "
            f"{', '.join(agreement['differ']) or 'none'}.",
            "Boundary confidence (highest GMM posterior either side of each break):",
            _md_table(
                ["new era starts", "previous season", "previous max_post", "max_post"],
                [
                    [b["break"], b["prev_season"], _fmt(b["prev_max_post"]), _fmt(b["max_post"])]
                    for b in agreement["boundary_conf"]
                ],
            ),
            "Rule-change candidates (unverified recall). Jump = RMS change of the standardised "
            "features from the season before; rank 1 is the largest.",
            _md_table(
                [
                    "season",
                    "change",
                    "jump",
                    "rank",
                    "of",
                    "nearest break",
                    "distance",
                    "break here",
                    "GMM change here",
                ],
                [
                    [
                        r.candidate,
                        r.change,
                        _fmt(r.jump),
                        r.rank,
                        r.n_jumps,
                        r.nearest_break or "n/a",
                        _fmt(r.distance, ".0f"),
                        "yes" if r.dp_break_here else "no",
                        "yes" if r.gmm_change_here else "no",
                    ]
                    for r in candidates.itertuples()
                ],
            ),
            "Five largest season-to-season jumps:",
            _md_table(
                ["season", "jump", "rank", "top feature", "change (sd)"],
                [
                    [r.season, _fmt(r.jump), r.rank, r.top_feature, _fmt(r.top_delta, "+.2f")]
                    for r in jumps.itertuples()
                ],
            ),
        ]
    )


def _translation_section(out: Path) -> str:
    summary = _read(out, "translation_summary")
    rows = []
    for r in summary.to_dict("records"):
        verdicts = [
            f"{_fmt(r[f'gain_{base}'], '.4f')} ± {_fmt(r[f'se_{base}'], '.4f')}: "
            + verdict_clause(r[f"gain_{base}"], r[f"se_{base}"], name, "(per 36)²")
            for base, name in TRANSLATION_BASELINES
        ]
        rows.append(
            [
                r["stat"],
                r["n_pairs"],
                r["n_players"],
                _fmt(r["rmse_model"]),
                _fmt(r["rmse_b1"]),
                _fmt(r["rmse_b2"]),
                *verdicts,
                f"{_fmt(r['coverage'])} {_interval(r['coverage_lo'], r['coverage_hi'])}",
            ]
        )

    def widening(name: str, label: str) -> str:
        table = _read(out, name)
        return _md_table(
            [label, "n", "coverage", "Wilson 95%", "mean sigma"],
            [
                [
                    r["bin"],
                    r["n"],
                    _fmt(r["coverage"]),
                    _interval(r["coverage_lo"], r["coverage_hi"]),
                    _fmt(r["mean_sigma"]),
                ]
                for r in table.to_dict("records")
            ],
        )

    edges = _read(out, "translation_coverage_distance")["max_distance"]
    return "\n\n".join(
        [
            "## Translation back-test",
            "Held-out players, season pairs from two different eras; per 36 minutes, weighted by "
            "min_s·min_t/(min_s+min_t). Every figure, coverage included, uses the pairs where "
            "pace-only is defined; "
            f"{int(summary['n_excluded_pace'].max())} pairs (at most, per stat) are excluded. "
            "Gain = baseline MSE minus model MSE (positive favours the model), SE clustered by "
            "player.",
            _md_table(
                [
                    "stat",
                    "pairs",
                    "players",
                    "RMSE model",
                    "RMSE B1",
                    "RMSE B2",
                    "gain vs raw carry-over (B1)",
                    "gain vs pace-only (B2)",
                    "95% coverage (Wilson)",
                ],
                rows,
            ),
            f"Stat counts, {_translation_counts(summary)}.",
            "Coverage intervals in the table above and the pooled tables below (per stat): "
            + _wilson_note(
                _span(summary["n_pairs"]), _span(summary["n_players"]), count_clause=True
            ),
            "Interval model (M3d): z_t | z_s ~ N(a + b·z_s, sigma²), with sigma² = const + "
            "distance·D + inv_minutes·h + rank_sq·z_s², fitted by Gaussian ML on training players. "
            "Every pair enters twice with equal weight, once in each time direction; n_pairs and "
            "n_cross count it once. The text below the table says what the centre a + b·z_s does. "
            "q_lo and q_hi are the 2.5% and 97.5% points of the standardised residuals over the "
            "cross-era training pairs in both directions, so they are learned rather than normal "
            "(M3d; ends from M3c). mean_e and rho are diagnostics from the forward pairs:",
            _md_table(
                [
                    "stat",
                    "const",
                    "distance",
                    "inv_minutes",
                    "rank_sq",
                    "a",
                    "b",
                    "q_lo",
                    "q_hi",
                    "n_pairs",
                    "n_cross",
                    "mean_e",
                    "rho",
                ],
                [
                    [
                        r.stat,
                        _fmt(r.const, ".4f"),
                        _fmt(r.distance, ".4f"),
                        _fmt(r.inv_minutes, ".4f"),
                        _fmt(r.rank_sq, ".4f"),
                        _fmt(r.intercept, ".4f"),
                        _fmt(r.slope, ".4f"),
                        _fmt(r.q_lo, ".3f"),
                        _fmt(r.q_hi, ".3f"),
                        r.n_pairs,
                        r.n_cross,
                        _fmt(r.mean_e),
                        _fmt(r.rho),
                    ]
                    for r in _read(out, "interval_models").itertuples()
                ],
            ),
            widening_sentence(_read(out, "interval_models")),
            rise_sentence(_rise(out)),
            centre_sentence(_read(out, "interval_models")),
            _rank_section_text(out),
            _direction_section_text(out),
            f"All stats pooled, by era-distance tertile (upper edges {_fmt(edges.iloc[0])}, "
            f"{_fmt(edges.iloc[1])}, {_fmt(edges.iloc[2])}):",
            widening("translation_coverage_distance", "distance"),
            "All stats pooled, by seasons between source and target:",
            widening("translation_coverage_gap", "seasons apart"),
            gap_sentence(_read(out, "translation_coverage_gap")),
            minutes_coverage_sentence(_read(out, "translation_units")),
        ]
    )


def _three_section(out: Path, model: Mapping[str, Any]) -> str:
    three = _one_row(out, "three_summary")
    drift = model["drift"]
    large = large_volume_clause(_read(out, "three_units"))
    units = _read(out, "three_units")
    large_n, large_cov, large_lo, large_hi = _covered(units[units["fg3a_t"] >= MIN_TARGET_ATTEMPTS])
    eras = _read(out, "eras")
    mu = [p["mu"] for p in model["ft_prior"].values()]
    kappa = [p["kappa"] for p in model["ft_prior"].values()]
    intercepts = []
    for era_id, group in eras.groupby("era_id"):
        values = [model["a"][season] for season in group["season"]]
        intercepts.append(
            [
                era_id,
                group["era_label"].iloc[0],
                _fmt(float(np.mean(values))),
                _fmt(min(values)),
                _fmt(max(values)),
            ]
        )
    verdicts = [
        verdict_clause(three[f"gain_{base}"], three[f"se_{base}"], name, "(3P%)²")
        for base, name in THREE_BASELINES
    ]
    return "\n\n".join(
        [
            "## 3-point skill",
            _bullets(
                [
                    f"FT% prior by season: mu {_fmt(min(mu))} to {_fmt(max(mu))}, kappa "
                    f"{_fmt(min(kappa), '.1f')} to {_fmt(max(kappa), '.1f')}.",
                    f"3P model: b = {_fmt(model['b'])}, kappa = {_fmt(model['kappa'], '.1f')} "
                    f"({model['n_rows']} training player-seasons).",
                    f"Skill drift c3 = {_fmt(drift['c'], '.5f')} per unit era distance, fitted by "
                    f"maximum likelihood on {drift['n_pairs']} training pairs (log-likelihood gain "
                    f"{_fmt(drift['nll_zero'] - drift['nll'], '.1f')} over no drift, M5b).",
                ]
            ),
            "Season intercepts a_s by era:",
            _md_table(["era", "seasons", "mean a_s", "min a_s", "max a_s"], intercepts),
            f"Back-test: {three['n_pairs']} held-out cross-era pairs, {three['n_players']} "
            "players, weighted by target-season attempts; SE clustered by player.",
            _md_table(
                ["predictor", "MSE", "gain (predictor minus model)", "SE", "z"],
                [
                    ["model", _fmt(three["mse_model"], ".5f"), "", "", ""],
                    *[
                        [
                            name,
                            _fmt(three[f"mse_{base}"], ".5f"),
                            _fmt(three[f"gain_{base}"], ".6f"),
                            _fmt(three[f"se_{base}"], ".6f"),
                            _fmt(three[f"z_{base}"], ".2f"),
                        ]
                        for base, name in (("ablation", "ablation (b = 0)"), ("b1", "B1"))
                    ],
                ],
            ),
            _bullets(
                [
                    *(f"The model {v}." for v in verdicts),
                    three_widening_sentence(drift["c"]),
                    f"95% predictive coverage {_fmt(three['coverage'])} (Wilson "
                    f"{_interval(three['coverage_lo'], three['coverage_hi'])}) for all pairs, and "
                    f"{large}. Few target attempts "
                    "mean wide binomial noise in the observed 3P%; "
                    f"{MIN_TARGET_ATTEMPTS} is a reporting bin only, and the pooled figure mixes "
                    "pairs with and without that noise. "
                    + _wilson_note(
                        str(three["n_pairs"]), str(three["n_players"]), count_clause=False
                    ),
                    f"n_b1_fallback = {three['n_b1_fallback']} pairs with no source attempts, "
                    "where B1 is the source season's league 3P%.",
                    "Pace-only (B2) equals B1 for a percentage.",
                    coverage_reading(
                        "Pooled",
                        float(three["coverage"]),
                        float(three["coverage_lo"]),
                        float(three["coverage_hi"]),
                    ),
                    coverage_reading(
                        f"Pairs with at least {MIN_TARGET_ATTEMPTS} target 3PA (n = {large_n})",
                        large_cov,
                        large_lo,
                        large_hi,
                    ),
                ]
            ),
            "Predictive 95% coverage by era-distance tertile (upper edges in max_distance):",
            _md_table(
                ["group", "distance", "n", "coverage", "Wilson 95%", "max distance"],
                [
                    [
                        r["group"],
                        r["bin"],
                        r["n"],
                        _fmt(r["coverage"]),
                        _interval(r["coverage_lo"], r["coverage_hi"]),
                        _fmt(r["max_distance"]),
                    ]
                    for r in _read(out, "three_coverage_distance").to_dict("records")
                ],
            ),
            "Posterior 95% width by source 3PA per 36 (training player-seasons):",
            _md_table(
                ["3PA per 36", "n", "mean width", "median width"],
                [
                    [r.rate_bin, r.n, _fmt(r.mean_width), _fmt(r.median_width)]
                    for r in _read(out, "three_width_rate").itertuples()
                ],
            ),
            "Posterior 95% width by era:",
            _md_table(
                ["era", "n", "mean width"],
                [
                    [r.era_id, r.n, _fmt(r.mean_width)]
                    for r in _read(out, "three_width_era").itertuples()
                ],
            ),
        ]
    )


def _example_section(s: Mapping[str, Any], out: Path) -> str:
    example = _read(out, "example_chi_1995_96")
    blocks = [
        "## Worked example: 1995-96 Bulls",
        f"Source season {s['example_season']}; top players by minutes; rates per 36 minutes and "
        "3P% as a share. Box features only. Read the rows with these limits:",
        _bullets(
            [
                "The translation gives a player the volume of whoever holds his rank in the "
                "target season, so a low-volume shooter can get a large 3PA rate; it is not a "
                "forecast that he would shoot that much.",
                "Each stat is mapped alone, so fga, fg3a, 3P% and pts in one row may not fit "
                "together.",
                "The box interval has no separate season-gap term: the distance term already "
                "carries the average ageing and role change between seasons that far apart, so "
                "the interval is probably wide for a same-age hypothetical. Target minutes are set "
                "equal to source minutes (D6).",
                "The 3P% interval is for the player's skill; the other stats' intervals are for a "
                "season's observed rate.",
                "The box interval's centre a + b·z_s moves each rank toward its fixed point (M3d; "
                "the range is in the back-test section), so a top-ranked player's point can sit "
                "near the top of his interval, and a low-ranked player's near the bottom.",
            ]
        ),
        "Interval ends are read after rescaling every reference season to the noise of the "
        "player's own minutes (M3c), so a few-minute season no longer enters at its raw rate, "
        "though its rescaled rate can still set an end.",
    ]
    for target, rows in example.groupby("target", sort=False):
        blocks.append(f"### Target: {target}")
        blocks.append(
            _md_table(
                ["player", "held out", "stat", "source", "translated", "95% interval"],
                [
                    [
                        r["player_name"],
                        "no" if r["member"] else "yes",
                        r["stat"],
                        _fmt(r["source_rate"]),
                        _fmt(r["point"]),
                        _interval(r["lo"], r["hi"]),
                    ]
                    for r in rows.sort_values(
                        ["minutes", "player_id"], ascending=[False, True], kind="stable"
                    ).to_dict("records")
                ],
            )
        )
    return "\n\n".join(blocks)


def _disclosure_section(s: Mapping[str, Any], out: Path) -> str:
    direction = _read(out, "translation_coverage_direction")
    pace = _read(out, "league_pace")
    undefined = ", ".join(pace.loc[pace["pace"].isna(), "season"]) or "no season"
    thin = pace[pace["pace"].notna() & (pace["n_used"] < pace["n_played"])]
    partial = ", ".join(f"{r.season} ({r.n_used} of {r.n_played})" for r in thin.itertuples())
    return "## Disclosures\n\n" + _bullets(
        [
            "Box (game logs) only; no shot, play-by-play or tracking features. Intervals do not "
            "widen for missing tiers because every season uses the same tier.",
            "1979-80…1982-83 use available-case stats (the `cov_*` table). Pace is undefined in "
            f"{undefined}; it comes from only part of the played team-games in "
            f"{partial or 'no other season'}.",
            "Quantile mapping assumes a player's within-season rank is era-invariant. Each stat "
            "is mapped on its own, so translated pts are not forced to agree with translated "
            "fga/fta.",
            "Back-test errors include ageing and regression to the mean (D5; the `rho` "
            "diagnostic). The point keeps the player's rank (D5) while the interval centre "
            "a + b·z_s moves toward its fitted fixed point Φ(a/(1 − b)) when b < 1 (the range is "
            "in the back-test section; M3d). Hypothetical translations (the worked example) set "
            "target minutes equal "
            "to source minutes (D6). The back-test uses the same interval formula with each pair's "
            "own minutes, so it checks that formula, not the equal-minutes shortcut itself. "
            "Pooled-era targets (the worked example's last-era rows) are not back-tested: the "
            "back-test targets single seasons.",
            "Rejected alternative: per-season GLM effects (D1, age–period–cohort).",
            "The rule-change seasons are unverified recall (D7).",
            f"{s['heldout_share']:.0%} of players are held out. League features and pace use all "
            "players (D4). 2024-25 and 2025-26 are not used.",
            "3P model: shared κ and b, two-stage FT covariate (D8); first-stage FT uncertainty is "
            "not propagated into the 3P interval.",
            "Phase 2's emerging 3PA-vs-FTA trade-off (a within-season team covariance) is not "
            "modelled. Quantile mapping does not model cross-stat dependence.",
            "Era count from GMM BIC because plain BIC on contiguous segments does not stop on "
            "trending data (D3).",
            "The interval method has changed twice since the first run (T6) on the same held-out "
            "players, each time by 5-fold cross-validation on training players only (plan: "
            "docs/plans/2026-12-21-simnba-p5-era-translation.md, Amendment 2026-12-22 and "
            "Amendment 2026-12-22b). All held-out coverage here is therefore a repeat look, not a "
            "fresh test: the held-out players were scored in more than one version of the method, "
            "and the second change was prompted by the first held-out result for top-ranked "
            "players. That change has four parts: the centre (a + b·z_s replaces the source rank), "
            "a z_s² term in the variance, two learned quantiles in place of one learned "
            "multiplier, and a fit on both time directions. Ageing is no longer in the centre, so "
            "the misses in each direction can lean to one side. "
            + " ".join(
                f"Over all pace-defined {d} pairs, misses lean "
                f"{miss_lean(_direction_cell(direction, d, 'all'))}."
                for d in ("forward", "backward")
            )
            + " The distance term also carries ageing between seasons, not only era change. The "
            "interval ends are read after rescaling every reference season to the noise of the "
            "player's own minutes (M3c), so a few-minute season no longer enters at its raw rate, "
            "though its rescaled rate can still set an end.",
        ]
    )


def render_report(outputs_dir: Path, models_dir: Path) -> str:
    """Render the Phase 5 report from saved files alone (byte-identical for equal inputs)."""
    s = _load(outputs_dir / SUMMARY_FILE)
    era_model = _load(models_dir / "era_model.json")
    three_model = _load(models_dir / "three_point.json")
    provenance = "## Provenance\n\n" + _bullets(
        [
            f"seed: {s['seed']}",
            f"git commit: {s['git_commit']}",
            f"created_at: {s['created_at']}",
            f"n_perm: {s['n_perm']}",
            f"n_draws: {s['n_draws']}",
            f"held-out share: {s['heldout_share']}",
        ]
    )
    return (
        "\n\n".join(
            [
                "# Phase 5 report: era definition, translation and 3-point skill",
                _summary_section(s, outputs_dir, three_model),
                _data_section(s, outputs_dir),
                _eras_section(s, outputs_dir, era_model),
                _translation_section(outputs_dir),
                _three_section(outputs_dir, three_model),
                _example_section(s, outputs_dir),
                _disclosure_section(s, outputs_dir),
                provenance,
            ]
        )
        + "\n"
    )


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run Phase 5 (unless ``--report-only``) and write the report."""
    parser = argparse.ArgumentParser(prog="python -m simnba.phase5", description=__doc__)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-perm", type=int, default=era_segments.N_PERM)
    parser.add_argument("--n-draws", type=int, default=4000)
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--phase2-dir", type=Path, default=PHASE2_OUTPUTS_DIR)
    parser.add_argument("--db", type=Path, default=DUCKDB_PATH)
    args = parser.parse_args(argv)
    if not args.report_only:
        run(args)
    text = render_report(args.outputs_dir, args.models_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text)
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
