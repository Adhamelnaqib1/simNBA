"""Phase 4 runner and report: benchmarks (F), team projection (G) and the simulator (H).

``python -m simnba.phase4`` runs the parts named by ``--parts`` (default all three), writes
tables under ``outputs/phase4/`` and one JSON per fitted model under ``models/phase4/``, and
renders the report and the calibration SVG from those files alone. ``--report-only`` skips every
fit and re-renders byte-identically (the seed, commit and ``created_at`` are read from
``phase4_summary.json``; nothing in the report depends on the clock, git or the database).

Style gate (plan M1): before any part runs, the box-tier pooled held-out deviance gain of the
system-aware model over its no-system ablation is read from the gate run's Phase 3 outputs.
System features are used downstream only if the gain is positive with player-clustered
z >= 1.96. If they pass, this runner raises ``NotImplementedError``: a system-aware box
projection is outside this plan and needs a re-plan.

Tiers: benchmarks use box game logs and the Phase 2 box axes; the projection uses play-by-play
stints and rotations (RAPM); the simulator adds the box tier for the usage rescale.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
from scipy.special import ndtr

from simnba.benchmarks import (
    _wilson,
    add_axes,
    benchmark_table,
    heldout_coverage,
    is_benchmark,
    team_season_stats,
)
from simnba.config import (
    DUCKDB_PATH,
    PROCESSED_DIR,
    REPORTS_GENERATED_DIR,
    ROOT,
    SEED,
    season_start_year,
    season_str,
)
from simnba.games import PLAYED_PREDICATE
from simnba.phase2 import DEFAULT_OUTPUTS_DIR as PHASE2_OUTPUTS_DIR
from simnba.phase2 import _fmt, _fmt_diff, _md_table, git_commit
from simnba.phase3 import (
    DEFAULT_MODELS_DIR as PHASE3_MODELS_DIR,
)
from simnba.phase3 import (
    DEFAULT_OUTPUTS_DIR as PHASE3_OUTPUTS_DIR,
)
from simnba.phase3 import (
    TARGETS,
    TIE_Z,
    TRAIN_LAST,
    _bullets,
    _by_predictor,
    _ci,
    _model_meta,
    _paired_gain,
    _usable,
    _write_json,
    _write_parquet,
    ablation_gain,
    verdict_clause,
)
from simnba.projection import (
    oncourt_shares,
    project_teams,
    rating_noise_sd,
    team_ratings,
    validate_projection,
)
from simnba.rapm import RapmFit, bootstrap_rapm_draws, fit_rapm
from simnba.simulator import (
    fit_margin_normal,
    fit_rating_logistic,
    lineup_table,
    normal_prob,
    points_distribution,
    rating_logistic_prob,
    reliability,
    score_probs,
    simulate_games,
    usage_adjustment,
)
from simnba.usage_curve import UsageCurve, usage_frame

DEFAULT_OUTPUTS_DIR = ROOT / "outputs/phase4"
DEFAULT_MODELS_DIR = ROOT / "models/phase4"
DEFAULT_REPORT = REPORTS_GENERATED_DIR / "phase4.md"
DEFAULT_SVG = REPORTS_GENERATED_DIR / "phase4_calibration.svg"
DEFAULT_GATE_DIR = DEFAULT_OUTPUTS_DIR / "gate"
SUMMARY_FILE = "phase4_summary.json"
PARTS = ("benchmarks", "projection", "sim")

# Module-level so a test can shrink the ranges; read at call time.
BENCH_FIRST = "1996-97"
STINT_FIRST = "2007-08"
USAGE_FIRST = "1996-97"

TIERS_BENCHMARKS = ["box", "phase2_box_axes"]
TIERS_PROJECTION = ["pbp", "rotation"]
TIERS_SIM = ["pbp", "rotation", "box"]
PREDICTORS = ("sim", "sim_nousage", "r1", "r2")
CALIBRATED = ("sim", "r1", "r2")
RATINGS = ("net", "ortg_c", "drtg_c", "ortg", "drtg")
# Categorical slots 1-3 of the dataviz reference palette (light mode), in fixed order.
SERIES_COLORS = ("#257de0", "#f47230", "#00b894")
_TRADES_SENTENCE = (
    "System features are excluded by the gate, so the trade/signing model equals its no-system "
    "ablation; the held-out mover comparison is the gate comparison above."
)
_GMM_NOTE = (
    "A 1-D Gaussian mixture on centred net rating (832 team-seasons) finds no elite group: BIC "
    "K=1 4997.5, K=2 4994.5 as a 60/40 split, K>=3 worse (plan M2, static method note). The "
    "rule is therefore a significance rule, not a cluster."
)
_SVG_NS = "http://www.w3.org/2000/svg"
NOMINAL_COVERAGE = 0.95  # the intervals are 2.5 / 97.5 percentiles
SIM_LABELS = {
    "r1": "R1 (rating-only logistic)",
    "r2": "R2 (normal margin from the projection)",
    "sim_nousage": "the usage ablation (U = 0)",
}


# ------------------------------------------------------------------ pure helpers


def _season_range(first: str, last: str) -> list[str]:
    return [season_str(y) for y in range(season_start_year(first), season_start_year(last) + 1)]


def previous_season(season: str) -> str:
    """The season before ``season`` (``"2024-25"`` -> ``"2023-24"``)."""
    return season_str(season_start_year(season) - 1)


def expected_false_benchmarks(n_team_seasons: int) -> float:
    """Team-seasons expected above z = 1.96 by chance alone (the null's upper tail)."""
    return float(n_team_seasons * ndtr(-TIE_Z))


def baseline_frames(
    ratings: Mapping[str, pd.DataFrame], targets: Sequence[str], base: str
) -> dict[str, pd.DataFrame]:
    """B1 (each target's previous season) and B1s (``base`` for every target) rating frames.

    Each frame's ``season`` is the target season it predicts, as ``validate_projection`` expects.
    """
    b1, b1s = [], []
    for target in targets:
        b1.append(ratings[previous_season(target)].assign(season=target))
        b1s.append(ratings[base].assign(season=target))
    return {"B1": pd.concat(b1, ignore_index=True), "B1s": pd.concat(b1s, ignore_index=True)}


def games_from_stints(stints: pd.DataFrame) -> pd.DataFrame:
    """One row per game: teams, final points, home margin and ``home_win`` (0/1).

    Final points are the stint sums plus, when the stint table carries them, the points of the
    stints dropped at build time (``excluded_home_pts`` / ``excluded_away_pts``, one per-game
    value repeated on each row; stints plus excluded equal the game log's final score). A tie
    means broken data and raises ValueError.
    """
    keys = ["game_id", "season", "home_team_id", "away_team_id"]
    out = stints.groupby(keys, as_index=False, sort=True).agg(
        home_pts=("home_pts", "sum"), away_pts=("away_pts", "sum")
    )
    for side in ("home", "away"):
        col = f"excluded_{side}_pts"
        if col in stints.columns:
            extra = stints.groupby(keys, sort=True)[col].first().to_numpy()
            out[f"{side}_pts"] = out[f"{side}_pts"] + extra
    out["margin"] = out["home_pts"] - out["away_pts"]
    if (out["margin"] == 0).any():
        tied = out.loc[out["margin"] == 0, "game_id"].tolist()[:5]
        raise ValueError(f"games with tied stint totals (impossible in a final score): {tied}")
    out["home_win"] = (out["margin"] > 0).astype("float64")
    return out


def pace_map(ratings: Mapping[str, pd.DataFrame]) -> dict[tuple[str, int], float]:
    """Possessions per game for each (season, team), from ``team_ratings`` frames.

    Raises ValueError for a pace that is not finite and positive (the simulator would not).
    """
    out: dict[tuple[str, int], float] = {}
    for season, frame in ratings.items():
        pace = frame["poss_o"].to_numpy(dtype="float64") / frame["games"].to_numpy(dtype="float64")
        if not (np.isfinite(pace).all() and (pace > 0).all()):
            raise ValueError(f"pace for {season} is not finite and positive")
        for team, value in zip(frame["team_id"], pace, strict=True):
            out[(str(season), int(team))] = float(value)
    return out


def prev_net_diff(games: pd.DataFrame, ratings: Mapping[str, pd.DataFrame]) -> pd.Series:
    """Home minus away net rating of the previous season, NaN when either has no rating."""
    net = {
        (str(s), int(t)): float(n)
        for s, f in ratings.items()
        for t, n in zip(f["team_id"], f["net"], strict=True)
    }
    nan = float("nan")
    values = [
        net.get((previous_season(str(s)), int(h)), nan)
        - net.get((previous_season(str(s)), int(a)), nan)
        for s, h, a in zip(
            games["season"], games["home_team_id"], games["away_team_id"], strict=True
        )
    ]
    return pd.Series(values, index=games.index, dtype="float64")


def n_possessions(pace_home: float, pace_away: float) -> int:
    """Possessions per team in a game: the rounded (half up) mean of both teams' pace."""
    return int(np.floor((pace_home + pace_away) / 2.0 + 0.5))


def usage_inputs(frame: pd.DataFrame, tov: pd.DataFrame, k: float) -> pd.DataFrame:
    """Per player, usage ``usg`` and attempt share ``a`` in his latest season of ``frame``.

    ``a = (fga + k fta) / (fga + k fta + tov)`` with the turnovers of that same player-season.
    A player without a turnover row is absent (never imputed).
    """
    latest = frame.sort_values("season").drop_duplicates("player_id", keep="last")
    merged = latest.merge(tov, on=["season", "player_id"], how="inner")
    attempts = merged["fga"] + k * merged["fta"]
    merged["a"] = attempts / (attempts + merged["tov"])
    return merged[["player_id", "season", "usg", "a"]].reset_index(drop=True)


def fill_draws(draws: np.ndarray, point: np.ndarray) -> np.ndarray:
    """Replace NaN draws (player absent from a bootstrap sample) by the point estimate."""
    return np.asarray(np.where(np.isnan(draws), point[None, :], draws), dtype="float64")


def gate_verdict(units: pd.DataFrame) -> dict[str, Any]:
    """Plan M1 gate on the box tier: is the model's pooled gain over the ablation real?

    ``gain`` = mean(dev_ablation - dev_model) (positive favours the model), its player-clustered
    SE and z. Style terms are used iff gain > 0 and z >= 1.96. Also the 95% interval of the gain
    and the ablation's pooled gain over B1 (the scale for what a style gain could add).
    """
    gain, se, z = _paired_gain(units, "dev_ablation", "dev_model")
    abl, abl_se, abl_z = ablation_gain(units, "dev_b1")
    used = bool(gain > 0 and _usable(se) and z >= TIE_Z)
    half = TIE_Z * se if _usable(se) else float("nan")
    return {
        "gain": float(gain),
        "se": float(se),
        "z": float(z),
        "ci_lo": float(gain - half),
        "ci_hi": float(gain + half),
        "n_units": len(units),
        "n_players": int(units["player_id"].nunique()),
        "ablation_gain_over_b1": float(abl),
        "ablation_gain_over_b1_se": float(abl_se),
        "ablation_gain_over_b1_z": float(abl_z),
        "style_used": used,
        "verdict": "style_used" if used else "style_excluded",
    }


def load_gate(gate_dir: Path) -> dict[str, Any]:
    """Compute the gate verdict from ``gate_dir``; raise if the style terms pass the gate."""
    units_path = gate_dir / "factor_validation_units.parquet"
    summary_path = gate_dir / "phase3_summary.json"
    for path in (units_path, summary_path):
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run the style gate first")
    gate = gate_verdict(pd.read_parquet(units_path))
    factors = json.loads(summary_path.read_text()).get("parts", {}).get("factors", {})
    gate["prior_source_counts"] = factors.get("prior_source_counts")
    if gate["style_used"]:
        raise NotImplementedError("gate passed: re-plan required")
    return gate


# ------------------------------------------------------------------ report sentences


def projection_season_losses(val: pd.DataFrame) -> str:
    """Bullet listing each single-season (target, rating, baseline) row where the model loses.

    A row loses when its z is at most -1.96 (the same rule as ``verdict_clause``); pooled
    ("both") rows are reported elsewhere. States "no per-season losses" when there are none.
    """
    rows = val[(val["predictor"] != "model") & (val["target_season"] != "both")]
    lost = [
        f"{r['target_season']} {r['rating']}: the model "
        + verdict_clause(float(r["mse_diff"]), float(r["se"]), str(r["predictor"]), "MSE")
        for r in rows.to_dict("records")
        if np.isfinite(r["z"]) and r["z"] <= -TIE_Z
    ]
    if not lost:
        return f"Per-season losses: no per-season losses (no season-rating row has z <= -{TIE_Z})."
    return f"Per-season losses (z <= -{TIE_Z}): " + "; ".join(lost) + "."


def sim_season_losses(scores: pd.DataFrame) -> str:
    """Bullet listing each single-season comparison where the simulator loses on Brier.

    ``brier_diff`` is the predictor minus the simulator, so a loss is a negative difference with
    z = brier_diff / se_game at most -1.96. States "no per-season losses" when there are none.
    """
    rows = scores[(scores["predictor"] != "sim") & (scores["season"] != "both")]
    lost = []
    for r in rows.to_dict("records"):
        diff, se = float(r["brier_diff"]), float(r["se_game"])
        if np.isfinite(se) and se > 0 and diff / se <= -TIE_Z:
            label = SIM_LABELS.get(str(r["predictor"]), str(r["predictor"]))
            lost.append(f"{r['season']}: the simulator " + verdict_clause(diff, se, label, "Brier"))
    if not lost:
        return f"Per-season losses: no per-season losses (no season row has z <= -{TIE_Z})."
    return f"Per-season losses (z <= -{TIE_Z}): " + "; ".join(lost) + "."


def _verdict(diff: float, se: float) -> str:
    """'beats' / 'ties' / 'loses to' by the report's tie rule (same as ``verdict_clause``)."""
    if _usable(se):
        if abs(diff) < TIE_Z * se:
            return "ties"
    elif diff == 0:
        return "ties"
    return "beats" if diff > 0 else "loses to"


def _verdict_group(ratings: list[str], verdict: str, baselines: tuple[str, ...]) -> str:
    """'net and ortg_c beat B1 and B1s' (verb agrees with the number of ratings)."""
    names = ", ".join(ratings[:-1]) + (" and " if len(ratings) > 1 else "") + ratings[-1]
    verb = (
        verdict if len(ratings) == 1 else {"beats": "beat", "ties": "tie"}.get(verdict, "lose to")
    )
    return f"{names} {verb} {' and '.join(baselines)}"


def projection_headline(val: pd.DataFrame) -> str:
    """Headline over every pooled rating against B1 and B1s, plus every per-season loss.

    Pooled rows are grouped by verdict. A per-season raw ortg/drtg loss is called a level effect
    only when its matching ``_c`` rating does not lose (z above -TIE_Z), which is computed here.
    """
    base = val[val["predictor"].isin(("B1", "B1s"))]
    pooled = base[base["target_season"] == "both"]
    verdicts: dict[tuple[str, str], str] = {}
    for r in pooled.to_dict("records"):
        verdicts[(str(r["rating"]), str(r["predictor"]))] = _verdict(
            float(r["mse_diff"]), float(r["se"])
        )
    groups: list[str] = []
    for verdict in ("beats", "ties", "loses to"):
        by_baselines: dict[tuple[str, ...], list[str]] = {}
        for rating in RATINGS:
            names = tuple(b for b in ("B1", "B1s") if verdicts.get((rating, b)) == verdict)
            if names:
                by_baselines.setdefault(names, []).append(rating)
        groups += [_verdict_group(rs, verdict, bs) for bs, rs in by_baselines.items()]
    pooled_text = "; ".join(groups) if groups else "no pooled rating rows"
    z_of = {
        (str(r["target_season"]), str(r["rating"]), str(r["predictor"])): float(r["z"])
        for r in base.to_dict("records")
    }
    lost = []
    for r in base[base["target_season"] != "both"].to_dict("records"):
        season, rating, name, z = (
            str(r["target_season"]),
            str(r["rating"]),
            str(r["predictor"]),
            r["z"],
        )
        if rating not in RATINGS or not (np.isfinite(z) and z <= -TIE_Z):
            continue
        detail = f"z {z:+.1f}"
        c_z = z_of.get((season, f"{rating}_c", name), float("nan"))
        if rating in ("ortg", "drtg") and np.isfinite(c_z):
            reading = "a level effect" if c_z > -TIE_Z else "not a level effect"
            detail += f"; {rating}_c z {c_z:+.1f}, {reading}"
        lost.append(f"{season} {rating} loses to {name} ({detail})")
    season_text = (
        "per season, " + "; ".join(lost)
        if lost
        else f"per season, no per-season loss (no season-rating row has z <= -{TIE_Z})"
    )
    return (
        f"Projection headline (both held-out seasons, pooled): {pooled_text}. "
        f"{season_text[0].upper()}{season_text[1:]}."
    )


def simulator_information_clause(both: pd.DataFrame) -> str:
    """The information caveat on the simulator's edge, worded from the R1 and R2 verdicts."""
    by_pred = _by_predictor(both)
    r1, r2 = by_pred["r1"], by_pred["r2"]
    edge = (
        "its edge"
        if _verdict(float(r1["brier_diff"]), float(r1["se_game"])) == "beats"
        else "any edge"
    )
    word = _verdict(float(r2["brier_diff"]), float(r2["se_game"]))
    return (
        "The simulator sees the actual held-out lineups and pace, which R1 does not, so part of "
        f"{edge} over R1 is information; R2 uses the same information and the simulator {word} R2."
    )


def coverage_lines(cov: pd.DataFrame) -> list[str]:
    """Per rating: interval coverage against the nominal 0.95 with a Wilson 95% interval.

    Says plainly when the Wilson interval excludes 0.95. The intervals carry RAPM parameter
    uncertainty and season sampling noise only; no recalibration is done on held-out data.
    """
    out = []
    for r in cov.to_dict("records"):
        n, coverage = int(r["n"]), float(r["coverage"])
        lo, hi = _wilson(coverage * n, n)
        if hi < NOMINAL_COVERAGE:
            verdict = "the intervals are too narrow"
        elif lo > NOMINAL_COVERAGE:
            verdict = "the intervals are wider than needed"
        else:
            verdict = f"consistent with {NOMINAL_COVERAGE:.2f}"
        out.append(
            f"{r['rating']}: coverage {coverage:.2f} against nominal {NOMINAL_COVERAGE:.2f} "
            f"(Wilson 95% {_ci(lo, hi)}, n {n}): {verdict}."
        )
    out.append(
        "The intervals carry only RAPM parameter uncertainty (bootstrap draws) and season "
        "sampling noise, not year-to-year player change or newcomer error; they are reported as "
        "they are and not widened on held-out data."
    )
    return out


def unseen_lines(diagnostics: Sequence[Mapping[str, Any]]) -> list[str]:
    """One line per season and pooled: residual against unseen share, with its direction."""
    out = []
    for d in diagnostics:
        corr = d["corr"]
        if not np.isfinite(corr) or corr == 0:
            clause = "direction not estimable"
        elif corr < 0:
            clause = (
                "negative: teams with more unseen minutes did worse than projected, "
                "consistent with newcomers at RAPM 0 being over-projected"
            )
        else:
            clause = (
                "positive: teams with more unseen minutes did better than projected, "
                "consistent with newcomers at RAPM 0 being under-projected"
            )
        out.append(
            f"Residual (actual - projected net) against the unseen offence share, "
            f"{d['target_season']} (n {d['n']}, mean share {d['mean_unseen_share_o']:.3f}): "
            f"correlation {_fmt(corr, '.2f')}, OLS slope {_fmt(d['slope'], '.2f')} net points per "
            f"unit share; {clause} (descriptive only, no test)."
        )
    return out


def _season_ortg_drtg(g: pd.DataFrame) -> dict[str, float]:
    """One season's raw-level figures from its projection rows (two sides, both from saved data)."""
    w = g["poss_o"].to_numpy(dtype="float64")
    return {
        "off_ortg": float((g["ortg_actual"] - g["ortg_hat"]).mean()),
        "off_drtg": float((g["drtg_actual"] - g["drtg_hat"]).mean()),
        "league": float(g["pts_o"].sum() * 100.0 / g["poss_o"].sum()),
        "level": float(np.average(g["ortg_hat"], weights=w)),
        "unseen": float(g["unseen_share_o"].mean()),
    }


def _model_wilson_low(val: pd.DataFrame, season: str, rating: str) -> bool:
    """True when the model's per-season coverage of ``rating`` has a Wilson 95% upper end < 0.95."""
    row = val[
        (val["predictor"] == "model") & (val["target_season"] == season) & (val["rating"] == rating)
    ]
    if row.empty or not np.isfinite(row["coverage"].iloc[0]):
        return False
    n = int(row["n"].iloc[0])
    return _wilson(float(row["coverage"].iloc[0]) * n, n)[1] < NOMINAL_COVERAGE


def _model_rmse(val: pd.DataFrame, season: str, rating: str) -> float:
    row = val[
        (val["predictor"] == "model") & (val["target_season"] == season) & (val["rating"] == rating)
    ]
    return float(row["rmse"].iloc[0]) if not row.empty else float("nan")


def _tied_or_better_in_c(val: pd.DataFrame, season: str, rating: str, baseline: str) -> bool:
    row = val[
        (val["target_season"] == season)
        & (val["rating"] == f"{rating}_c")
        & (val["predictor"] == baseline)
    ]
    return not row.empty and bool(row["z"].iloc[0] > -TIE_Z)


def raw_level_lines(proj: pd.DataFrame, val: pd.DataFrame) -> list[str]:
    """Disclosure of the raw ortg/drtg level offset and which raw results it explains.

    Offset = mean over teams of actual - projected. ``_c`` ratings subtract the season mean over
    teams, so they ignore a league-wide level shift. The cross-check between raw and ``_c``
    results is computed from the validation table, not asserted.
    """
    seasons = sorted(proj["season"].unique())
    fig = {s: _season_ortg_drtg(proj[proj["season"] == s]) for s in seasons}
    offsets = "; ".join(
        f"{s} ortg {fig[s]['off_ortg']:+.2f}, drtg {fig[s]['off_drtg']:+.2f}" for s in seasons
    )
    levels = [
        f"{s}: league points per 100 possessions (stint count) {fig[s]['league']:.2f}; the "
        f"projection's own league level (possession-weighted mean ortg_hat) {fig[s]['level']:.2f}; "
        f"mean unseen offence share {fig[s]['unseen']:.3f}."
        for s in seasons
    ]
    per_season = val[(val["predictor"] != "model") & (val["target_season"] != "both")]
    explained, covered = [], []
    for r in per_season.to_dict("records"):
        rating = str(r["rating"])
        if rating not in ("ortg", "drtg") or not (np.isfinite(r["z"]) and r["z"] <= -TIE_Z):
            continue
        if _tied_or_better_in_c(val, str(r["target_season"]), rating, str(r["predictor"])):
            c_z = val[
                (val["target_season"] == r["target_season"])
                & (val["rating"] == f"{rating}_c")
                & (val["predictor"] == r["predictor"])
            ]["z"].iloc[0]
            explained.append(
                f"{r['target_season']} {rating} vs {r['predictor']} "
                f"(raw z {r['z']:.1f}, _c z {c_z:+.1f})"
            )
    mostly_not: list[str] = []
    half_or_more: list[str] = []
    for season in seasons:
        for rating in ("ortg", "drtg"):
            if not _model_wilson_low(val, season, rating):
                continue
            raw, centred = (_model_rmse(val, season, r) for r in (rating, f"{rating}_c"))
            offset = fig[season][f"off_{rating}"]
            # Centring subtracts the mean residual, so raw MSE = _c MSE + offset^2 exactly.
            share = offset**2 / raw**2 if raw > 0 else float("nan")
            cell = (
                f"{season} {rating} (offset {offset:+.2f}, RMSE {_fmt(raw, '.2f')} raw against "
                f"{_fmt(centred, '.2f')} for _c, level share {100 * share:.0f}%)"
            )
            covered.append(cell)
            (half_or_more if share >= 0.5 else mostly_not).append(f"{season} {rating}")
    loss_line = (
        "Raw-level losses (z <= -1.96) where the matching _c rating ties or beats the same "
        "baseline, so the loss is the level offset: " + "; ".join(explained) + "."
        if explained
        else "Raw-level losses: no raw-rating loss has a matching _c rating that ties or beats "
        "the baseline."
    )
    cover_line = (
        "Raw coverage below nominal, with the share of raw MSE that is level offset: "
        + ("; ".join(covered) if covered else "none")
        + " (below nominal means a Wilson 95% upper end under 0.95; raw MSE = _c MSE + offset^2; "
        "the _c ratings have no saved interval, so their coverage is not available)."
    )
    cover_reading = []
    if mostly_not:
        cover_reading.append(
            "mostly not level (level share under half): "
            + ", ".join(mostly_not)
            + "; there the under-coverage is not a level effect and the intervals are too "
            "narrow on their own"
        )
    if half_or_more:
        cover_reading.append(
            "half or more level (level share 0.5 or more): "
            + ", ".join(half_or_more)
            + "; there the offset accounts for that share of the raw MSE"
        )
    if cover_reading:
        cover_line += " Reading by the half split: " + "; ".join(cover_reading) + "."
    return [
        "Raw-level offset (mean over teams of actual - projected; `_c` is a rating minus its "
        "season mean over teams, so the `_c` ratings ignore a league-wide level shift and raw "
        f"ortg and drtg do not): {offsets}.",
        *levels,
        "Cause: players the RAPM never saw count as 0, below the average seen player, so the "
        "projected level falls as the unseen share rises. The last training season's league "
        "level is not saved in the outputs and is not shown.",
        loss_line,
        cover_line,
    ]


def sim_level_lines(proj: pd.DataFrame, pi_mean: float, actual_ppp: float) -> list[str]:
    """The simulator's expected points per 100 possessions (without usage) against the actual."""
    out = []
    for season, g in proj.groupby("season", sort=True):
        fig = _season_ortg_drtg(g)
        out.append(
            f"{season}: the simulator's expected points per 100 possessions excluding the usage "
            f"term (possession-weighted mean ortg_hat) {fig['level']:.2f}; actual "
            f"{fig['league']:.2f}; gap {fig['level'] - fig['league']:+.2f}."
        )
    out.append(
        "The gap has the same cause as the raw-level offset in the projection section: players "
        "the RAPM never saw count as 0."
    )
    out.append(
        f"Points per possession: the training points distribution has mean {pi_mean:.3f} "
        f"against {actual_ppp:.3f} actual in the held-out stints; the tilt moves each "
        "possession's mean to its lineup's mu, so the distribution supplies the spread around "
        "that mean."
    )
    return out


def margin_lines(
    games: pd.DataFrame,
    proj: pd.DataFrame,
    home: float,
    r2_hca: float,
    r2_train: Sequence[str],
) -> list[str]:
    """Per season: the home term explains the simulated mean margin; home-win shares vs observed.

    Expected margin from the home term = home points per 100 possessions x mean possessions per
    team per game / 100 (the level and the ratings cancel between the two teams on average). The
    last line states the conclusion, computed on the pooled held-out games.
    """
    out = []
    for season, g in games.groupby("season", sort=True):
        p = proj[proj["season"] == season]
        poss = float((p["poss_o"] / p["games"]).mean())
        out.append(
            f"{season}: mean simulated margin {g['margin_mean'].mean():.2f} against actual "
            f"{g['margin'].mean():.2f}; the pooled RAPM's {TRAIN_LAST} home term {home:.2f} per "
            "100 possessions x "
            f"{poss:.1f} possessions per team per game = {home * poss / 100:.2f} expected "
            f"from the home term alone; mean predicted home-win share {g['sim'].mean():.3f} "
            f"(sim), {g['r1'].mean():.3f} (r1), {g['r2'].mean():.3f} (r2) against observed "
            f"{g['home_win'].mean():.3f}."
        )
    poss_all = float((proj["poss_o"] / proj["games"]).mean())
    term = home * poss_all / 100
    edge, simulated = float(games["margin"].mean()), float(games["margin_mean"].mean())
    observed = float(games["home_win"].mean())
    r12 = float((games["r1"].mean() + games["r2"].mean()) / 2)
    out.append(
        f"Cause of the mean-margin gap: the pooled RAPM's {TRAIN_LAST} home term "
        f"{home:.2f} per 100 possessions, {term:.2f} points per game, "
        f"{'exceeds' if term > edge else 'is below'} the held-out home edge {edge:.2f}, so the "
        f"simulated mean margin {simulated:.2f} is too {'high' if simulated > edge else 'low'} "
        f"by about {abs(simulated - edge):.2f}. R1's intercept and R2's hca are fitted on "
        f"{r2_train[0]} to {r2_train[-1]} (R2's hca {r2_hca:.2f}), which is why they "
        f"{'over' if r12 > observed else 'under'}-predict home wins (mean predicted "
        f"{r12:.3f} against observed {observed:.3f})."
    )
    return out


def margin_interval_line(games: pd.DataFrame) -> str:
    """Coverage of the 95% margin intervals with a Wilson interval and its verdict."""
    inside = (games["margin_lo"] <= games["margin"]) & (games["margin"] <= games["margin_hi"])
    n, k = len(games), int(inside.sum())
    lo, hi = _wilson(k, n)
    if hi < NOMINAL_COVERAGE:
        verdict = "the margin intervals are too narrow"
    elif lo > NOMINAL_COVERAGE:
        verdict = "the margin intervals are too wide"
    else:
        verdict = f"consistent with {NOMINAL_COVERAGE:.2f}"
    reason = (
        " Possessions are simulated as independent draws from pi, which does not match the "
        "observed spread (plan risk 3)."
        if hi < NOMINAL_COVERAGE or lo > NOMINAL_COVERAGE
        else ""
    )
    return (
        "Margin interval check (actual margin inside the simulator's 95% interval): "
        f"coverage {k / n:.3f} (Wilson 95% {_ci(lo, hi, '.3f')}, n {n}): {verdict}.{reason}"
    )


def spiegelhalter_z(y: np.ndarray, p: np.ndarray) -> float:
    """Spiegelhalter's z for binary outcomes: sum((y-p)(1-2p)) / sqrt(sum((1-2p)^2 p(1-p)))."""
    var = float(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    if var <= 0:
        return float("nan")
    return float(np.sum((y - p) * (1 - 2 * p)) / np.sqrt(var))


def calibration_stat_lines(games: pd.DataFrame) -> list[str]:
    """Spiegelhalter z of the simulator, R1 and R2 on the pooled held-out games."""
    y = games["home_win"].to_numpy(dtype="float64")
    out = [
        "Calibration statistic (Spiegelhalter z on the pooled held-out games; |z| < "
        f"{TIE_Z} reads as no evidence of miscalibration, otherwise miscalibrated):"
    ]
    for col in CALIBRATED:
        z = spiegelhalter_z(y, games[col].to_numpy(dtype="float64"))
        if not np.isfinite(z):
            out.append(f"{col}: z not estimable.")
            continue
        verdict = (
            f"no evidence of miscalibration at n = {len(games)}"
            if abs(z) < TIE_Z
            else "miscalibrated"
        )
        out.append(f"{col}: z {z:+.2f} ({verdict}).")
    return out


def training_games_without_stints(
    phase3_outputs_dir: Path, seasons: Sequence[str]
) -> tuple[int, int, int, int] | None:
    """(played, with stints, skipped at build, no play-by-play) over ``seasons``, or None.

    From Phase 3's stint checks; played games = game-log games + games with no play-by-play
    (``n_unavailable``, which the log count excludes).
    """
    path = phase3_outputs_dir / "stint_checks.parquet"
    if not path.exists():
        return None
    checks = pd.read_parquet(path)
    sel = checks[checks["season"].isin(list(seasons))]
    unavailable = int(sel["n_unavailable"].sum())
    return (
        int(sel["n_log_games"].sum()) + unavailable,
        int(sel["n_games"].sum()),
        int(sel["n_skipped_games"].sum()),
        unavailable,
    )


def train_games_sentence(seasons: Sequence[str], counts: tuple[int, int, int, int] | None) -> str:
    """The R1/R2 training seasons and how many of their games have no stints."""
    head = (
        f"R1 and R2 are fitted on the games of {len(seasons)} training seasons, "
        f"{seasons[0]} to {seasons[-1]}; "
    )
    if counts is None:
        return (
            head + "the number of those games without stints is not in the saved outputs and "
            "is not counted."
        )
    played, stints, skipped, unavailable = counts
    return head + (
        f"{played:,} played games, of which {stints:,} have stints and {played - stints} do not "
        f"({skipped} skipped at build, {unavailable} with no play-by-play); the games without "
        "stints are not used."
    )


# ------------------------------------------------------------------ calibration SVG


def _scale(value: float, lo: float, hi: float, a: float, b: float) -> float:
    return a + (value - lo) / (hi - lo) * (b - a)


def calibration_svg(rel: Mapping[str, pd.DataFrame]) -> str:
    """Reliability diagram as SVG text: one series per predictor, a diagonal, axes, a legend.

    ``rel`` maps predictor name to a ``reliability`` table (mean_pred, observed, n). Empty bins
    are skipped. Colours are the first categorical slots of the dataviz reference palette, in
    fixed order; identity is also carried by the legend and per-point tooltips, not colour alone.
    """
    width, height, left, right, top, bottom = 640, 520, 64, 24, 56, 64
    x0, x1, y0, y1 = left, width - right, height - bottom, top

    def px(v: float) -> str:
        return f"{_scale(v, 0.0, 1.0, x0, x1):.1f}"

    def py(v: float) -> str:
        return f"{_scale(v, 0.0, 1.0, y0, y1):.1f}"

    out = [
        f'<svg xmlns="{_SVG_NS}" viewBox="0 0 {width} {height}" width="{width}" '
        f'height="{height}" role="img" font-family="sans-serif">',
        "<title>Calibration of home-win probabilities on held-out games</title>",
        "<desc>Reliability diagram: mean predicted probability against the observed home-win "
        "share per bin, for each predictor; the diagonal is perfect calibration.</desc>",
        f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
    ]
    for t in np.linspace(0.0, 1.0, 6):
        label = f"{t:.1f}"
        out.append(
            f'<line x1="{px(t)}" y1="{y0}" x2="{px(t)}" y2="{y1}" '
            'stroke="#e5e5e5" stroke-width="1"/>'
        )
        out.append(
            f'<line x1="{x0}" y1="{py(t)}" x2="{x1}" y2="{py(t)}" '
            'stroke="#e5e5e5" stroke-width="1"/>'
        )
        out.append(
            f'<text x="{px(t)}" y="{y0 + 18}" font-size="11" fill="#666666" '
            f'text-anchor="middle">{label}</text>'
        )
        out.append(
            f'<text x="{x0 - 8}" y="{float(py(t)) + 4:.1f}" font-size="11" fill="#666666" '
            f'text-anchor="end">{label}</text>'
        )
    out.append(
        f'<text x="{(x0 + x1) / 2:.1f}" y="{height - 16}" font-size="12" fill="#191919" '
        'text-anchor="middle">Mean predicted home-win probability</text>'
    )
    out.append(
        f'<text transform="translate(18 {(y0 + y1) / 2:.1f}) rotate(-90)" font-size="12" '
        'fill="#191919" text-anchor="middle">Observed home-win share</text>'
    )
    out.append(
        f'<line x1="{px(0)}" y1="{py(0)}" x2="{px(1)}" y2="{py(1)}" stroke="#9c9c9c" '
        'stroke-width="1" stroke-dasharray="4 4"/>'
    )
    legend_x = float(x0)
    for i, (name, table) in enumerate(rel.items()):
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        pts = table.dropna(subset=["mean_pred", "observed"])
        coords = [
            (px(float(p)), py(float(o)))
            for p, o in zip(pts["mean_pred"], pts["observed"], strict=True)
        ]
        out.append(f'<g class="series" data-name="{name}">')
        out.append(
            '<polyline fill="none" stroke="{}" stroke-width="2" points="{}"/>'.format(
                color, " ".join(f"{x},{y}" for x, y in coords)
            )
        )
        for (x, y), p, o, n in zip(
            coords, pts["mean_pred"], pts["observed"], pts["n"], strict=True
        ):
            out.append(
                f'<circle cx="{x}" cy="{y}" r="4" fill="{color}" stroke="#ffffff" '
                f'stroke-width="2"><title>{name}: predicted {float(p):.3f}, observed '
                f"{float(o):.3f}, n={int(n)}</title></circle>"
            )
        out.append("</g>")
        out.append(
            f'<line x1="{legend_x:.1f}" y1="28" x2="{legend_x + 22:.1f}" y2="28" '
            f'stroke="{color}" stroke-width="2"/>'
            f'<circle cx="{legend_x + 11:.1f}" cy="28" r="4" fill="{color}" stroke="#ffffff" '
            'stroke-width="2"/>'
            f'<text x="{legend_x + 28:.1f}" y="32" font-size="12" fill="#191919">{name}</text>'
        )
        legend_x += 28 + 9 * len(name) + 24
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ------------------------------------------------------------------ inputs


def _read_stints(processed_dir: Path, season: str) -> pd.DataFrame:
    path = processed_dir / "derived" / "stints" / f"season={season}" / "data.parquet"
    if not path.exists():
        raise FileNotFoundError(f"stints for {season} not found at {path}")
    frame = pd.read_parquet(path)
    frame["season"] = season
    return frame


def _phase2(phase2_dir: Path) -> tuple[pd.DataFrame, float]:
    summary = phase2_dir / "systems_summary.json"
    if not summary.exists():
        raise FileNotFoundError(f"{summary} not found; run Phase 2 first")
    coef = json.loads(summary.read_text()).get("possession_coef")
    if coef is None:
        raise ValueError(f"{summary} has no possession_coef")
    return pd.read_parquet(phase2_dir / "systems_assign.parquet"), float(coef)


class _RapmInputs:
    """Stints, the refitted pooled RAPM and its bootstrap draws, shared by projection and sim."""

    def __init__(self, args: argparse.Namespace) -> None:
        train_seasons = _season_range(STINT_FIRST, TRAIN_LAST)
        self.train_seasons = train_seasons
        self.heldout = list(TARGETS)
        stints = {s: _read_stints(args.processed_dir, s) for s in [*train_seasons, *self.heldout]}
        self.train = pd.concat([stints[s] for s in train_seasons], ignore_index=True)
        self.held = pd.concat([stints[s] for s in self.heldout], ignore_index=True)
        all_ratings = team_ratings(pd.concat([self.train, self.held], ignore_index=True))
        self.ratings = {str(s): g.reset_index(drop=True) for s, g in all_ratings.groupby("season")}
        saved = json.loads((args.phase3_models_dir / "rapm_pooled.json").read_text())
        self.lam = float(saved["lam"])
        self.fit: RapmFit = fit_rapm(self.train, lams=[self.lam], seed=args.seed)
        _check_pooled(self.fit, args.phase3_outputs_dir / "rapm_pooled.parquet")
        self.draws_o, self.draws_d = bootstrap_rapm_draws(
            self.train, self.fit, B=args.B, seed=args.seed
        )
        self.level = float(self.fit.level[TRAIN_LAST])
        self.home = float(self.fit.home[TRAIN_LAST])
        self.players = [int(p) for p in self.fit.table["player_id"]]


def _check_pooled(fit: RapmFit, path: Path) -> None:
    """Refit must reproduce the saved Phase 3 pooled RAPM (same players, within 1e-8)."""
    saved = pd.read_parquet(path)
    if [int(p) for p in saved["player_id"]] != [int(p) for p in fit.table["player_id"]]:
        raise ValueError(f"refit differs from {path.name}: player sets or order differ")
    for col in ("o_rapm", "d_rapm"):
        worst = float(np.abs(saved[col].to_numpy() - fit.table[col].to_numpy()).max())
        if worst > 1e-8:
            raise ValueError(f"refit differs from rapm_pooled ({col}): max abs diff {worst:.3g}")


# ------------------------------------------------------------------ part: benchmarks


def run_benchmarks(
    con: duckdb.DuckDBPyConnection,
    systems: pd.DataFrame,
    coef: float,
    outputs_dir: Path,
) -> dict[str, Any]:
    """Benchmark teams, the percentile table and the held-out coverage check (plan M2)."""
    train_seasons = _season_range(BENCH_FIRST, TRAIN_LAST)
    train = team_season_stats(con, train_seasons, coef)
    excluded_train = int(train.attrs["games_excluded"])  # attrs do not survive the merge
    train = add_axes(train, systems)
    mask = is_benchmark(train)
    table = benchmark_table(train, mask)
    held = team_season_stats(con, list(TARGETS), coef)
    excluded_held = int(held.attrs["games_excluded"])
    held = add_axes(held, systems)
    coverage = heldout_coverage(table, held)
    teams = pd.concat(
        [
            train.assign(split="train", benchmark=mask.to_numpy()),
            held.assign(split="heldout", benchmark=is_benchmark(held).to_numpy()),
        ],
        ignore_index=True,
    )
    _write_parquet(teams, outputs_dir / "benchmark_teams.parquet")
    _write_parquet(table, outputs_dir / "benchmark_table.parquet")
    _write_parquet(coverage, outputs_dir / "benchmark_coverage.parquet")
    per_season = mask.groupby(train["season"].to_numpy()).sum()
    return {
        "tiers": TIERS_BENCHMARKS,
        "train_seasons": train_seasons,
        "heldout_seasons": list(TARGETS),
        "n_team_seasons": len(train),
        "n_benchmark": int(mask.sum()),
        "expected_false_benchmarks": round(expected_false_benchmarks(len(train)), 1),
        "per_season_benchmarks": {
            "min": int(per_season.min()),
            "median": float(per_season.median()),
            "max": int(per_season.max()),
        },
        "n_heldout_team_seasons": len(held),
        "n_heldout_benchmark": int(is_benchmark(held).sum()),
        "games_excluded": {"train": excluded_train, "heldout": excluded_held},
    }


# ------------------------------------------------------------------ part: projection


def unseen_diagnostic(frame: pd.DataFrame) -> list[dict[str, Any]]:
    """Residual (actual - projected net) against the unseen on-court share, per season and pooled.

    Descriptive only: the correlation and the OLS slope of the residual on ``unseen_share_o``.
    """
    rows = []
    groups = [(str(s), g) for s, g in frame.groupby("season", sort=True)] + [("both", frame)]
    for season, g in groups:
        resid = (g["net_actual"] - g["net_hat"]).to_numpy(dtype="float64")
        unseen = g["unseen_share_o"].to_numpy(dtype="float64")
        ok = len(g) >= 3 and unseen.std() > 0 and resid.std() > 0
        rows.append(
            {
                "target_season": season,
                "n": len(g),
                "mean_unseen_share_o": float(unseen.mean()),
                "corr": float(np.corrcoef(unseen, resid)[0, 1]) if ok else float("nan"),
                "slope": float(np.polyfit(unseen, resid, 1)[0]) if ok else float("nan"),
            }
        )
    return rows


def run_projection(
    inp: _RapmInputs, args: argparse.Namespace, gate: Mapping[str, Any], commit: str
) -> dict[str, Any]:
    """Project held-out team ratings from actual on-court shares and the pooled RAPM (plan M3)."""
    start = time.perf_counter()
    noise = rating_noise_sd(inp.train)
    shares = oncourt_shares(inp.held)
    proj = project_teams(
        shares,
        inp.fit.table,
        inp.level,
        inp.home,
        inp.draws_o,
        inp.draws_d,
        inp.players,
        noise,
        seed=args.seed,
    )
    actual = pd.concat([inp.ratings[s] for s in inp.heldout], ignore_index=True)
    baselines = baseline_frames(inp.ratings, inp.heldout, TRAIN_LAST)
    validation = validate_projection(proj, actual, baselines)
    merged = proj.merge(
        actual.rename(columns={r: f"{r}_actual" for r in ("ortg", "drtg", "net")}),
        on=["season", "team_id"],
        how="left",
    )
    _write_parquet(merged, args.outputs_dir / "projection.parquet")
    _write_parquet(validation, args.outputs_dir / "projection_validation.parquet")
    wall = time.perf_counter() - start
    model = _model_meta(
        seed=args.seed,
        B=args.B,
        train=inp.train_seasons,
        tiers=TIERS_PROJECTION,
        commit=commit,
        wall=wall,
    ) | {
        "lam": inp.lam,
        "level": inp.level,
        "home": inp.home,
        "noise_sd": noise,
        "heldout_seasons": inp.heldout,
        "gate": dict(gate),
    }
    _write_json(args.models_dir / "projection.json", model)
    return {
        "tiers": TIERS_PROJECTION,
        "B": args.B,
        "lam": inp.lam,
        "noise_sd": noise,
        "n_team_seasons": len(merged),
        "n_players": len(inp.players),
        "unseen_share_o_mean": float(merged["unseen_share_o"].mean()),
        "unseen_share_d_mean": float(merged["unseen_share_d"].mean()),
        "unseen_diagnostic": unseen_diagnostic(merged),
    }


# ------------------------------------------------------------------ part: sim


def _usage_table(con: duckdb.DuckDBPyConnection, curve: UsageCurve) -> pd.DataFrame:
    seasons = _season_range(USAGE_FIRST, TRAIN_LAST)
    frame = usage_frame(con, seasons, curve.k)
    tov = con.execute(
        "SELECT season, player_id, tov FROM raw_leaguedashplayerstats__base WHERE season = any(?)",
        [seasons],
    ).df()
    return usage_inputs(frame, tov, curve.k)


def _games_without_stints(con: duckdb.DuckDBPyConnection, games: pd.DataFrame) -> dict[str, int]:
    log = con.execute(
        "SELECT DISTINCT season, game_id FROM raw_leaguegamelog__t "
        f"WHERE season = any(?) AND {PLAYED_PREDICATE}",
        [list(TARGETS)],
    ).df()
    have = set(zip(games["season"], games["game_id"], strict=True))
    out = {s: 0 for s in TARGETS}
    for season, game_id in zip(log["season"], log["game_id"], strict=True):
        if (season, game_id) not in have:
            out[str(season)] += 1
    return out


def _r1_r2_seasons() -> list[str]:
    """Seasons whose games fit R1 and R2 (the first stint season has no previous one)."""
    return _season_range(season_str(season_start_year(STINT_FIRST) + 1), TRAIN_LAST)


def _projection_meta(args: argparse.Namespace) -> dict[str, Any]:
    """Seed and B of the projection the sim reads; raise if they differ from this run's."""
    path = args.models_dir / "projection.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the projection part first")
    meta = json.loads(path.read_text())
    if meta["B"] != args.B or meta["seed"] != args.seed:
        raise ValueError(
            f"projection.json was made with B={meta['B']}, seed={meta['seed']} but this run "
            f"uses B={args.B}, seed={args.seed}; rerun the projection part with the same settings"
        )
    return {"B": meta["B"], "seed": meta["seed"]}


def _r1_r2(
    inp: _RapmInputs, held_games: pd.DataFrame, held_net_hat: pd.Series
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    """Fit R1 and R2 on training games (2008-09 on) and predict the held-out games."""
    seasons = _r1_r2_seasons()
    train_games = games_from_stints(inp.train[inp.train["season"].isin(seasons)])
    diff = prev_net_diff(train_games, inp.ratings)
    usable = diff.notna()
    a, b = fit_rating_logistic(
        diff[usable].to_numpy(), train_games.loc[usable, "home_win"].to_numpy()
    )
    held_diff = prev_net_diff(held_games, inp.ratings)
    if held_diff.isna().any():
        raise ValueError("a held-out game has a team without a previous-season rating")
    r1 = rating_logistic_prob(a, b, held_diff.to_numpy())

    pace = pace_map(inp.ratings)
    net = {
        (s, int(t)): float(n)
        for s, f in inp.ratings.items()
        for t, n in zip(f["team_id"], f["net"], strict=True)
    }

    def pred(frame: pd.DataFrame, net_of: Any) -> np.ndarray:
        values = []
        for s, h, aw in zip(
            frame["season"], frame["home_team_id"], frame["away_team_id"], strict=True
        ):
            n = n_possessions(pace[(s, int(h))], pace[(s, int(aw))])
            values.append((net_of(s, int(h)) - net_of(s, int(aw))) * n / 100.0)
        return np.asarray(values, dtype="float64")

    hca, sigma = fit_margin_normal(
        pred(train_games, lambda s, t: net[(s, t)]), train_games["margin"].to_numpy()
    )
    held_pred = pred(held_games, lambda s, t: float(held_net_hat[(s, t)]))
    params = {
        "r1_a": a,
        "r1_b": b,
        "r1_n_train": int(usable.sum()),
        "r1_n_dropped_no_prior": int((~usable).sum()),
        "r2_hca": hca,
        "r2_sigma": sigma,
        "r2_n_train": len(train_games),
    }
    return params, r1, normal_prob(held_pred, hca, sigma)


def run_sim(
    con: duckdb.DuckDBPyConnection,
    inp: _RapmInputs,
    args: argparse.Namespace,
    gate: Mapping[str, Any],
    commit: str,
) -> dict[str, Any]:
    """Simulate the held-out games and score them against R1, R2 and the usage ablation (M4)."""
    start = time.perf_counter()
    proj_path = args.outputs_dir / "projection.parquet"
    if not proj_path.exists():
        raise FileNotFoundError(f"{proj_path} not found; run the projection part first")
    proj = pd.read_parquet(proj_path)
    net_hat = proj.set_index(["season", "team_id"])["net_hat"]
    net_hat.index = pd.MultiIndex.from_arrays(
        [net_hat.index.get_level_values(0), net_hat.index.get_level_values(1).astype(int)]
    )
    proj_meta = _projection_meta(args)
    pi, n_rows, n_over4 = points_distribution(inp.train)
    curve = UsageCurve.load(args.phase3_models_dir / "usage_curve.json")
    usage_seasons = _season_range(USAGE_FIRST, TRAIN_LAST)
    usage = _usage_table(con, curve)
    r1_r2_seasons = _r1_r2_seasons()

    lineups = lineup_table(inp.held)
    offence = lineups["side"] == "o"
    known = lineups[[f"p{i}" for i in range(1, 6)]].isin(set(usage["player_id"])).all(axis=1)
    u_adj, n_missing = usage_adjustment(lineups[offence], usage[["player_id", "usg", "a"]], curve)
    if n_missing != int((offence & ~known).sum()):
        raise ValueError("usage adjustment and lineup coverage disagree on missing players")
    rapm_players = set(inp.players)
    unseen_lineup = ~lineups[[f"p{i}" for i in range(1, 6)]].isin(rapm_players).all(axis=1)
    no_usage_unseen = int((offence & ~known & unseen_lineup).sum())
    lineups["u_adj"] = 0.0
    lineups.loc[offence, "u_adj"] = u_adj
    off_weight = lineups.loc[offence, "weight"]
    no_usage_share = float(lineups.loc[offence & ~known, "weight"].sum() / off_weight.sum())

    point_o = inp.fit.table["o_rapm"].to_numpy(dtype="float64")
    point_d = inp.fit.table["d_rapm"].to_numpy(dtype="float64")
    o_draws, d_draws = fill_draws(inp.draws_o, point_o), fill_draws(inp.draws_d, point_d)
    games = games_from_stints(inp.held)
    no_stints = _games_without_stints(con, games)
    pace = pace_map({s: inp.ratings[s] for s in inp.heldout})
    common: dict[str, Any] = dict(
        lineups=lineups, o_draws=o_draws, d_draws=d_draws, players=inp.players,
        level=inp.level, home=inp.home, pi=pi, pace=pace, n_sims=args.n_sims, seed=args.seed,
    )  # fmt: skip
    sim = simulate_games(games, use_usage=True, **common)
    nousage = simulate_games(games, use_usage=False, **common)
    params, r1, r2 = _r1_r2(inp, games, net_hat)

    frame = games.merge(sim, on="game_id", how="left", validate="one_to_one")
    frame["sim"] = frame.pop("p_home")
    frame["sim_nousage"] = nousage["p_home"].to_numpy()
    frame["r1"], frame["r2"] = r1, r2
    scores = score_probs(frame, list(PREDICTORS), reference="sim")
    rel = pd.concat(
        [reliability(frame, c).assign(predictor=c) for c in CALIBRATED], ignore_index=True
    )
    _write_parquet(frame, args.outputs_dir / "sim_games.parquet")
    _write_parquet(scores, args.outputs_dir / "sim_scores.parquet")
    _write_parquet(rel, args.outputs_dir / "sim_reliability.parquet")

    resid_sd = float(np.std(frame["margin"] - frame["margin_mean"], ddof=1))
    implied_sd = float(((frame["margin_hi"] - frame["margin_lo"]) / 3.92).mean())
    held_ratings = pd.concat([inp.ratings[s] for s in inp.heldout])
    summary = {
        "tiers": TIERS_SIM,
        "n_sims": args.n_sims,
        "B": args.B,
        "n_games": len(frame),
        "n_games_no_stints": no_stints,
        "pi": pi.tolist(),
        "pi_mean": float(pi @ np.arange(len(pi))),
        "pi_rows_seen": n_rows,
        "pi_rows_over_4": n_over4,
        "actual_ppp": float(held_ratings["pts_o"].sum() / held_ratings["poss_o"].sum()),
        "n_clipped": int(frame["n_clipped"].sum()),
        "n_unresolved": int(frame["n_unresolved"].sum()),
        "n_offence_lineups": int(offence.sum()),
        "n_lineups_no_usage": n_missing,
        "no_usage_lineups_rapm_unseen": no_usage_unseen,
        "usage_seasons": usage_seasons,
        "r1_r2_train_seasons": r1_r2_seasons,
        "projection_B": proj_meta["B"],
        "projection_seed": proj_meta["seed"],
        "no_usage_possession_share": no_usage_share,
        "n_usage_players": len(usage),
        "margin_resid_sd": resid_sd,
        "margin_implied_sd": implied_sd,
        "mean_margin_sim": float(frame["margin_mean"].mean()),
        "mean_margin_actual": float(frame["margin"].mean()),
    } | params
    wall = time.perf_counter() - start
    model = _model_meta(
        seed=args.seed,
        B=args.B,
        train=inp.train_seasons,
        tiers=TIERS_SIM,
        commit=commit,
        wall=wall,
    ) | {
        "n_sims": args.n_sims,
        "pi": pi.tolist(),
        "r1": {"a": params["r1_a"], "b": params["r1_b"]},
        "r2": {"hca": params["r2_hca"], "sigma": params["r2_sigma"]},
        "level": inp.level,
        "home": inp.home,
        "heldout_seasons": inp.heldout,
        "usage_seasons": usage_seasons,
        "r1_r2_train_seasons": r1_r2_seasons,
        "gate": dict(gate),
    }
    _write_json(args.models_dir / "sim.json", model)
    return summary


# ------------------------------------------------------------------ report


def _read(out: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(out / name)


def _gate_section(gate: Mapping[str, Any]) -> str:
    gain, se, z = gate["gain"], gate["se"], gate["z"]
    lines = [
        f"Style gate verdict: **{gate['verdict']}**. Box-tier pooled held-out deviance gain of the "
        f"system-aware model over its no-system ablation: {_fmt_diff(gain)} per unit "
        f"(positive favours the model), player-clustered SE {_fmt_diff(se)}, z {_fmt(z, '.2f')}, "
        f"95% interval {_ci(gate['ci_lo'], gate['ci_hi'], '.3f')} "
        f"({gate['n_units']} units, {gate['n_players']} players).",
        f"Rule fixed in plan M1: style terms are used iff the gain is positive and z >= {TIE_Z}.",
    ]
    if not gate["style_used"]:
        hi, base = gate["ci_hi"], gate["ablation_gain_over_b1"]
        sentence = (
            f"A style gain above {_fmt_diff(hi)} per unit (the upper end of the interval) is "
            "excluded at 95%."
        )
        if np.isfinite(hi) and base > 0:
            sentence += (
                f" That is {100 * hi / base:.1f}% of the ablation's own pooled gain over B1 "
                f"({_fmt_diff(base)} per unit)."
            )
        lines += [sentence, _TRADES_SENTENCE]
    counts = gate.get("prior_source_counts")
    if counts:
        lines.append(f"Prior-axis sources of the gate fit (unit counts): `{json.dumps(counts)}`.")
    return "## Style gate\n\n" + _bullets(lines)


def _benchmarks_section(s: Mapping[str, Any], out: Path) -> str:
    b = s["parts"]["benchmarks"]
    coverage = _read(out, "benchmark_coverage.parquet")
    table = _read(out, "benchmark_table.parquet")
    per = b["per_season_benchmarks"]
    headline = (
        f"Benchmarks: {b['n_benchmark']} of {b['n_team_seasons']} training team-seasons "
        f"({b['train_seasons'][0]} to {b['train_seasons'][-1]}) are benchmark teams (centred net "
        f"rating at least {TIE_Z} SE above the season mean); {b['n_benchmark']} observed against "
        f"{b['expected_false_benchmarks']} expected by chance under the null."
    )
    held = coverage[coverage["n"] > 0]
    off = held[(held["lo"] > held["expected"]) | (held["hi"] < held["expected"])]
    if held.empty:
        cov_sentence = "No held-out benchmark team exists, so coverage is not estimable."
    elif off.empty:
        cov_sentence = (
            "No stat's Wilson 95% interval excludes the expected 0.80: the held-out coverage "
            "is consistent with the benchmark band."
        )
    else:
        cov_sentence = "Stats whose Wilson 95% interval excludes 0.80: " + ", ".join(
            f"{r.stat} ({_fmt(r.inside, '.2f')} {_ci(r.lo, r.hi)})" for r in off.itertuples()
        )
    pivot = table.assign(key=lambda d: d["group"] + "_" + d["q"].round(2).astype(str))
    wide = pivot.pivot_table(index="stat", columns="key", values="value", sort=False)
    rows = [
        [
            stat,
            _fmt(r.get("benchmark_0.1"), ".3f"),
            _fmt(r.get("benchmark_0.5"), ".3f"),
            _fmt(r.get("benchmark_0.9"), ".3f"),
            _fmt(r.get("all_0.5"), ".3f"),
        ]
        for stat, r in wide.iterrows()
    ]
    cov_rows = [
        [r.stat, r.n, _fmt(r.inside, ".2f"), _ci(r.lo, r.hi), _fmt(r.expected, ".2f")]
        for r in coverage.itertuples()
    ]
    return "\n\n".join(
        [
            "## Benchmarks (F)",
            headline,
            _bullets(
                [
                    "Data tiers: box game logs (team possessions from the M1 count) and the "
                    "Phase 2 box-tier style axes.",
                    "Benchmark rule: z = centred net / SE >= 1.96, SE from the team's per-game "
                    "net spread. " + _GMM_NOTE,
                    f"Benchmark teams per season: min {per['min']}, median "
                    f"{_fmt(per['median'], '.1f')}, max {per['max']}.",
                    f"Games excluded for undefined possessions: training "
                    f"{b['games_excluded']['train']}, held-out {b['games_excluded']['heldout']}.",
                    f"Held-out team-seasons {b['n_heldout_team_seasons']}, of which "
                    f"{b['n_heldout_benchmark']} are benchmark teams.",
                    "Possession counts: the benchmarks use the box possession count (plan M1), "
                    "while the projection and the simulator use stint possessions, so benchmark "
                    "floors and projected ratings are not directly comparable.",
                ]
            ),
            "Percentiles of season-centred stats and axes (floor = benchmark p10, typical = p50):",
            _md_table(
                ["stat", "benchmark p10", "benchmark p50", "benchmark p90", "all-team p50"], rows
            ),
            "Held-out coverage of the benchmark p10-p90 band (expected 0.80):",
            cov_sentence,
            _md_table(["stat", "n", "inside", "Wilson 95%", "expected"], cov_rows),
        ]
    )


def _projection_section(s: Mapping[str, Any], out: Path) -> str:
    p = s["parts"]["projection"]
    val = _read(out, "projection_validation.parquet")
    proj = _read(out, "projection.parquet")
    both = val[val["target_season"] == "both"]

    def line(rating: str) -> str:
        sub = _by_predictor(both[both["rating"] == rating])
        model = sub["model"]
        parts = []
        for name in ("B1", "B1s"):
            if name in sub:
                r = sub[name]
                parts.append(
                    f"vs {name} (RMSE {_fmt(r['rmse'], '.2f')}): the model "
                    + verdict_clause(float(r["mse_diff"]), float(r["se"]), name, "MSE")
                )
        return (
            f"{rating}: model RMSE {_fmt(model['rmse'], '.2f')} (n {int(model['n'])}); "
            + "; ".join(parts)
        )

    unseen = p["unseen_share_o_mean"]
    cov_n = both[(both["predictor"] == "model") & ~both["rating"].str.endswith("_c")]
    headline = projection_headline(val)
    val_rows = [
        [
            r.target_season,
            r.rating,
            r.predictor,
            _fmt(r.rmse, ".2f"),
            r.n,
            _fmt_diff(r.mse_diff),
            _fmt_diff(r.se),
            _fmt(r.z, ".1f"),
            _fmt(r.coverage, ".2f"),
        ]
        for r in val.itertuples()
    ]
    tb = []
    for season, g in proj.groupby("season", sort=True):
        ordered = g.sort_values("net_hat", ascending=False)
        for label, sel in (("top", ordered.head(5)), ("bottom", ordered.tail(5))):
            for r in sel.itertuples():
                tb.append(
                    [
                        season,
                        label,
                        r.team_id,
                        f"{r.net_hat:.2f} {_ci(r.net_lo, r.net_hi, '.1f')}",
                        _fmt(r.net_actual, ".2f"),
                    ]
                )
    return "\n\n".join(
        [
            "## Team projection (G)",
            headline,
            _bullets(
                [
                    "Data tiers: play-by-play stints and rotations (pooled RAPM).",
                    "This is a conditional test of the player model: minutes and lineups are the "
                    "actual held-out ones (user decision 2026-12-21), not a forecast; B1 "
                    "(last season) and B1s (2023-24 for both targets) see none of them.",
                    *[line(r) for r in RATINGS],
                    projection_season_losses(val),
                    *raw_level_lines(proj, val),
                    *coverage_lines(cov_n),
                    f"Interval ingredients: B = {p['B']} bootstrap draws plus season sampling "
                    "noise (SD "
                    + ", ".join(f"{k} {v:.2f}" for k, v in p["noise_sd"].items())
                    + ").",
                    f"Unseen on-court share (offence) averages {unseen:.3f}.",
                    *unseen_lines(p["unseen_diagnostic"]),
                    f"Pooled RAPM lambda {p['lam']:.1f} ({p['n_players']} players); a player the "
                    "fit never saw contributes 0.",
                ]
            ),
            "Validation (mse_diff = baseline MSE minus model MSE, positive favours the model; "
            "SE clustered by team):",
            _md_table(
                ["target", "rating", "predictor", "RMSE", "n", "mse_diff", "SE", "z", "coverage"],
                val_rows,
            ),
            "Projected net rating, top and bottom five per season (95% interval; actual):",
            _md_table(["season", "end", "team_id", "projected net", "actual net"], tb),
        ]
    )


def _sim_section(
    s: Mapping[str, Any], out: Path, svg_link: str, models_dir: Path, phase3_outputs_dir: Path
) -> str:
    m = s["parts"]["sim"]
    sim_model_path = models_dir / "sim.json"
    if not sim_model_path.exists():
        raise FileNotFoundError(f"{sim_model_path} not found; the report needs the sim model")
    sim_model = json.loads(sim_model_path.read_text())
    home, r2_hca = float(sim_model["home"]), float(sim_model["r2"]["hca"])
    games = _read(out, "sim_games.parquet")
    proj = _read(out, "projection.parquet")
    scores = _read(out, "sim_scores.parquet")
    rel = _read(out, "sim_reliability.parquet")
    both = scores[scores["season"] == "both"]
    names = SIM_LABELS
    by_pred = _by_predictor(both)
    clauses = []
    for col, label in names.items():
        r = by_pred[col]
        clause = verdict_clause(float(r["brier_diff"]), float(r["se_game"]), label, "Brier")
        se_team = float(r["se_team"])
        z_team = float(r["brier_diff"]) / se_team if se_team > 0 else float("nan")
        clauses.append(
            f"The simulator {clause}; team-clustered SE {_fmt_diff(se_team)} "
            f"(z {_fmt(z_team, '.1f')})."
        )
    clauses.append(simulator_information_clause(both))
    covered = 100 * (1 - m["no_usage_possession_share"])
    clauses.append(
        f"The usage rescale acts on only {covered:.1f}% of offence possessions: the other "
        f"{100 - covered:.1f}% are lineups with U = 0, and "
        f"{100 * m['no_usage_lineups_rapm_unseen'] / max(m['n_lineups_no_usage'], 1):.1f}% of "
        "those lineups contain a player the RAPM never saw, so the ablation tests the rescale "
        "on the remaining share only."
    )
    score_rows = [
        [
            r.season,
            r.predictor,
            r.n,
            _fmt(r.brier, ".4f"),
            _fmt(r.log_loss, ".4f"),
            _fmt_diff(r.brier_diff),
            _fmt_diff(r.se_game),
            _fmt_diff(r.se_team),
            _fmt(r.z, ".1f"),
        ]
        for r in scores.itertuples()
    ]
    rel_rows = [
        [r.predictor, r.bin, f"{r.lo:.1f}-{r.hi:.1f}", r.n, _fmt(r.mean_pred, ".3f"),
         _fmt(r.observed, ".3f")]
        for r in rel.itertuples()
    ]  # fmt: skip
    ratio = m["margin_implied_sd"] / m["margin_resid_sd"]
    direction = "too narrow" if ratio < 1 else "too wide"
    sd_sentence = (
        f"Margin SD check: the actual margin minus the simulated mean has SD "
        f"{m['margin_resid_sd']:.2f}; the simulator's implied SD (mean of (97.5th - 2.5th)/3.92) "
        f"is {m['margin_implied_sd']:.2f}, {abs(1 - ratio) * 100:.0f}% "
        f"{'below' if ratio < 1 else 'above'}"
        f" the actual ({direction}). Mean simulated margin {m['mean_margin_sim']:.2f} against "
        f"actual {m['mean_margin_actual']:.2f}."
    )
    train_seasons = m["r1_r2_train_seasons"]
    counts = training_games_without_stints(phase3_outputs_dir, train_seasons)
    train_sentence = train_games_sentence(train_seasons, counts)
    missing = ", ".join(f"{k}: {v}" for k, v in m["n_games_no_stints"].items())
    return "\n\n".join(
        [
            "## Possession simulator (H)",
            " ".join(clauses),
            _bullets(
                [
                    "Data tiers: play-by-play stints and rotations (lineups, possessions, RAPM "
                    "draws) plus box (usage rescale).",
                    f"{m['n_games']} held-out games, {m['n_sims']} simulations each, RAPM draws "
                    f"B = {m['B']}; R1 fitted on {m['r1_n_train']} training games "
                    f"(a {m['r1_a']:.3f}, b {m['r1_b']:.4f}; {m['r1_n_dropped_no_prior']} dropped "
                    f"without a previous-season rating), R2 on {m['r2_n_train']} "
                    f"(hca {m['r2_hca']:.2f}, sigma {m['r2_sigma']:.2f}).",
                    sim_season_losses(scores),
                    sd_sentence,
                    *margin_lines(games, proj, home, r2_hca, sim_model["r1_r2_train_seasons"]),
                    margin_interval_line(games),
                    *sim_level_lines(proj, m["pi_mean"], m["actual_ppp"]),
                    train_sentence,
                    f"Counts: {m['n_clipped']} possessions with mu clipped into the reachable "
                    f"range; {m['n_unresolved']} simulations still tied after the overtime cap; "
                    f"{m['n_lineups_no_usage']} of {m['n_offence_lineups']} offence lineups have "
                    f"U = 0 for missing usage ({100 * m['no_usage_possession_share']:.1f}% of "
                    f"offence possessions); {m['pi_rows_over_4']} of {m['pi_rows_seen']} "
                    "single-possession rows seen scored more than 4 points and were dropped from "
                    "pi (the count is rows seen, not games).",
                    f"Held-out games in the game log without stints (not simulated): {missing}.",
                ]
            ),
            "Disclosures:",
            _bullets(
                [
                    "Each game's own stints are among the lineups it samples (about 1% of a "
                    "season).",
                    "Possessions per game and lineup weights are the actual held-out ones, so the "
                    "simulator's win probabilities are conditional on them, not forecasts.",
                    "RAPM parameter uncertainty enters through the bootstrap draws (simulation s "
                    "uses draw s mod B); a player the RAPM never saw contributes 0.",
                    "R2 uses the projection's net rating (same information as the simulator's "
                    "ratings) and the game's possession count.",
                    "R2's hca and sigma are fitted on training games against the same season's "
                    "ratings, which contain those games, so sigma is optimistic and R2 is "
                    "over-confident out of sample.",
                ]
            ),
            "Scores (brier_diff = predictor minus simulator, positive favours the simulator; "
            "se_game is the iid SE, se_team the SE clustered by home team):",
            _md_table(
                [
                    "season",
                    "predictor",
                    "n",
                    "Brier",
                    "log loss",
                    "brier_diff",
                    "SE game",
                    "SE team",
                    "z",
                ],
                score_rows,
            ),  # fmt: skip
            f"![Calibration of home-win probabilities]({svg_link})",
            _bullets(calibration_stat_lines(games)),
            "Reliability (10 equal-width bins):",
            _md_table(["predictor", "bin", "range", "n", "mean predicted", "observed"], rel_rows),
        ]
    )


def render_report(
    outputs_dir: Path, svg_link: str, models_dir: Path, phase3_outputs_dir: Path
) -> str:
    """Render the Phase 4 report from saved files alone (byte-identical for equal inputs).

    Reads ``outputs_dir`` plus the sim model's home term from ``models_dir`` and, when present,
    Phase 3's stint checks from ``phase3_outputs_dir``.
    """
    path = outputs_dir / SUMMARY_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the parts first (without --report-only)")
    s: dict[str, Any] = json.loads(path.read_text())
    ran = [p for p in PARTS if p in s["parts"]]
    header = [
        "# Phase 4 report: benchmarks, team projection and possession simulator",
        _bullets(
            [
                f"Held-out seasons: {', '.join(s['heldout_seasons'])}",
                *(
                    f"Part {p}: seed {v['seed']}, git commit {v['git_commit']}, created "
                    f"{v['created_at']}, {v['wall_seconds']} s wall time"
                    + (
                        f" plus {v['setup_seconds']} s shared RAPM setup"
                        if v.get("setup_seconds")
                        else ""
                    )
                    for p in ran
                    for v in [s["parts"][p]]
                ),
                *(f"Part {p}: not run" for p in PARTS if p not in ran),
            ]
        ),
        _gate_section(s["gate"]),
    ]
    sections = []
    if "benchmarks" in ran:
        sections.append(_benchmarks_section(s, outputs_dir))
    if "projection" in ran:
        sections.append(_projection_section(s, outputs_dir))
    if "sim" in ran:
        sections.append(_sim_section(s, outputs_dir, svg_link, models_dir, phase3_outputs_dir))
    return "\n\n".join([*header, *sections]) + "\n"


# ------------------------------------------------------------------ CLI


def _csv(raw: str, allowed: Sequence[str], parser: argparse.ArgumentParser) -> list[str]:
    items = [x.strip() for x in raw.split(",") if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad or not items:
        parser.error(f"--parts must be a non-empty subset of {list(allowed)}")
    return items


def run_parts(args: argparse.Namespace, parts: Sequence[str]) -> None:
    """Run the named parts and merge their summaries into ``phase4_summary.json``."""
    gate = load_gate(args.gate_dir)  # fails (or asks for a re-plan) before any heavy work
    summary_path = args.outputs_dir / SUMMARY_FILE
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text()) if summary_path.exists() else {"parts": {}}
    )
    commit = git_commit()
    summary["heldout_seasons"] = list(TARGETS)
    summary["gate"] = gate
    systems, coef = _phase2(args.phase2_dir)
    con = duckdb.connect(str(args.db), read_only=True)
    inputs: _RapmInputs | None = None

    def stamp(wall: float, setup: float = 0.0) -> dict[str, Any]:
        return {
            "seed": args.seed,
            "git_commit": commit,
            "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "wall_seconds": round(wall, 2),
            "setup_seconds": round(setup, 2),
        }

    try:
        if "benchmarks" in parts:
            t0 = time.perf_counter()
            result = run_benchmarks(con, systems, coef, args.outputs_dir)
            summary["parts"]["benchmarks"] = stamp(time.perf_counter() - t0) | result
            _write_json(summary_path, summary)
        if "projection" in parts or "sim" in parts:
            t0 = time.perf_counter()
            inputs = _RapmInputs(args)
            setup = time.perf_counter() - t0
        if "projection" in parts and inputs is not None:
            t0 = time.perf_counter()
            result = run_projection(inputs, args, gate, commit)
            summary["parts"]["projection"] = stamp(time.perf_counter() - t0, setup) | result
            _write_json(summary_path, summary)
        if "sim" in parts and inputs is not None:
            t0 = time.perf_counter()
            result = run_sim(con, inputs, args, gate, commit)
            summary["parts"]["sim"] = stamp(time.perf_counter() - t0, setup) | result
            _write_json(summary_path, summary)
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: run the parts (unless ``--report-only``), write the report and the SVG."""
    parser = argparse.ArgumentParser(prog="python -m simnba.phase4", description=__doc__)
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--B", type=int, default=100)
    parser.add_argument("--n-sims", type=int, default=2000)
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--svg", type=Path, default=DEFAULT_SVG)
    parser.add_argument("--phase2-dir", type=Path, default=PHASE2_OUTPUTS_DIR)
    parser.add_argument("--phase3-models-dir", type=Path, default=PHASE3_MODELS_DIR)
    parser.add_argument("--phase3-outputs-dir", type=Path, default=PHASE3_OUTPUTS_DIR)
    parser.add_argument("--gate-dir", type=Path, default=DEFAULT_GATE_DIR)
    parser.add_argument("--db", type=Path, default=DUCKDB_PATH)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    args = parser.parse_args(argv)
    parts = _csv(args.parts, PARTS, parser)
    if not args.report_only:
        run_parts(args, parts)
    rel_path = args.outputs_dir / "sim_reliability.parquet"
    svg_link = os.path.relpath(args.svg, args.report.parent)
    if rel_path.exists():
        rel = pd.read_parquet(rel_path)
        svg = calibration_svg({c: rel[rel["predictor"] == c] for c in CALIBRATED})
        args.svg.parent.mkdir(parents=True, exist_ok=True)
        args.svg.write_text(svg)
    text = render_report(args.outputs_dir, svg_link, args.models_dir, args.phase3_outputs_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text)
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
