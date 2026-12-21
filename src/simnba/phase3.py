"""Phase 3 runner and report: system factors, usage curve and RAPM.

``python -m simnba.phase3`` runs the parts named by ``--parts`` (default all three), writes
tables under ``outputs/phase3/`` and one JSON per fitted model under ``models/phase3/``, and
renders the report from those files alone. ``--report-only`` skips every fit and re-renders
byte-identically: nothing in the report depends on the clock, the git state or the database
(the seed, commit and ``created_at`` are read from ``phase3_summary.json``).

Training seasons are every season up to 2023-24; 2024-25 and 2025-26 are held out
(``phase2.HELDOUT_SEASONS``) and reach only the validation functions. A part whose data is not
cached (rotations for RAPM) is reported as "pending data" with the seasons listed, never
imputed or skipped silently.

Tiers per part (declared in every model JSON and report section):

* factors: box game logs, Phase 2 modern roles, box style axes (``full`` style axes in the
  2013-14+ sensitivity fit);
* usage: box (LeagueDash base + advanced ``usg_pct``), with k from play-by-play;
* rapm: play-by-play and rotations (stints).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import re
import time
from collections.abc import Collection, Hashable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from simnba.config import (
    DUCKDB_PATH,
    PROCESSED_DIR,
    REFERENCE_DIR,
    REPORTS_GENERATED_DIR,
    ROOT,
    SEED,
    season_start_year,
    season_str,
)
from simnba.exposure import COUNT_STATS, player_age, player_exposure, team_game_poss
from simnba.factor_validation import (
    AblationFit,
    _clustered_se,
    fit_ablation,
    heldout_movers,
    validate_factors_detailed,
)
from simnba.games import PLAYED_PREDICATE
from simnba.phase2 import (
    DEFAULT_OUTPUTS_DIR as PHASE2_OUTPUTS_DIR,
)
from simnba.phase2 import (
    HELDOUT_SEASONS,
    _fmt,
    _fmt_diff,
    _md_table,
    _timed,
    git_commit,
)
from simnba.rapm import (
    LOW_INFO_POSS,
    RapmFit,
    bootstrap_rapm,
    fit_rapm,
    validate_rapm,
)
from simnba.stints import build_season_stints, possession_diagnostic, write_stints
from simnba.system_factors import (
    MIN_MOVERS,
    FactorFit,
    build_design,
    factor_table,
    fit_system_factors,
    identification,
    prior_axes,
)
from simnba.usage_curve import (
    BASES,
    GRID_QUANTILES,
    UsageCurve,
    fit_ft_trip_coef,
    fit_usage_curve,
    usage_frame,
    validate_usage_curve,
)

DEFAULT_OUTPUTS_DIR = ROOT / "outputs/phase3"
DEFAULT_MODELS_DIR = ROOT / "models/phase3"
DEFAULT_REPORT = REPORTS_GENERATED_DIR / "phase3.md"
SUMMARY_FILE = "phase3_summary.json"
PARTS = ("factors", "usage", "rapm")
AXIS_SOURCES = ("own", "prior")

# Seasons are fixed by the plan before any fitting. They are module-level so tests can shrink
# the ranges; the functions read them at call time.
TRAIN_LAST = "2023-24"
TARGETS: tuple[str, ...] = HELDOUT_SEASONS
EXPOSURE_FIRST = "1985-86"
EXPOSURE_LAST = "2025-26"
SENSITIVITY_FIRST = "2013-14"
K_FIRST = "2007-08"
USAGE_FIRST = "1996-97"
USAGE_SENS_FIRST = "2007-08"
USAGE_LAST = "2025-26"
RAPM_FIRST = "2007-08"
RAPM_LAST = "2025-26"

TIERS_FACTORS_BOX = ["box", "phase2_roles", "box_style_axes"]
TIERS_FACTORS_FULL = ["box", "phase2_roles", "full_style_axes"]
TIERS_USAGE = ["box", "pbp"]
TIERS_RAPM = ["pbp", "rotation"]
_PENDING = "pending data"
_PARTIAL = "partial"
UNAVAILABLE_REASON = "rotation unavailable at source"
DEFAULT_ROTATION_UNAVAILABLE = REFERENCE_DIR / "rotation_unavailable.csv"
_UNAVAILABLE_COLUMNS = ["season", "game_id", "evidence"]
_SEASON_RE = re.compile(r"^(\d{4})-(\d{2})$")
_GAME_ID_RE = re.compile(r"^\d{10}$")
CV_Z = 2.0  # a lambda is "rejected" against the best when its paired z is at least this
_CV_COLUMNS = [
    "stat", "system_tier", "lam", "mean_dev", "se_dev", "diff_vs_best", "se_diff_vs_best",
    "n_nonconverged", "n_excluded_unseen", "n_excluded_zero",
]  # fmt: skip
TIE_Z = 1.96  # a verdict says "ties" inside this many SEs of zero (two-sided 95%)
_BASELINES = ("B1", "B2", "ablation")
AGREE_R = 0.5  # box/full agreement is claimed or denied against this r (a reporting threshold)
_USAGE_POINT = 0.01  # one usage point as a fraction: a unit conversion for display only
_EXCL_ONE = "95% interval excludes 1 at full precision (rounded endpoints may show 1.000)."
# Reporting bins for the interval-width sentence (not model parameters): the plan's low-info
# label at LOW_INFO_POSS, then two wider bins.
_POSS_BANDS = (LOW_INFO_POSS, 2000.0, 10000.0)
_TOP = 15  # rows shown at each end of a RAPM table; the parquet has every player


# ------------------------------------------------------------------ small helpers


def _season_range(first: str, last: str) -> list[str]:
    return [season_str(y) for y in range(season_start_year(first), season_start_year(last) + 1)]


def _train_range(first: str) -> list[str]:
    return _season_range(first, TRAIN_LAST)


def _native(value: Any) -> Any:
    """JSON-safe copy of ``value``: numpy scalars and arrays become Python types."""
    if isinstance(value, Mapping):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_native(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_native(value), indent=2, sort_keys=True))


def _write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def _lam_edge(lam: float, cv_table: pd.DataFrame, at_edge: bool) -> str | None:
    """Which end of the lambda grid the winner sits on ("lower"/"upper"), or None."""
    if not at_edge:
        return None
    return "lower" if lam <= float(cv_table["lam"].min()) else "upper"


def _model_meta(
    *, seed: int, B: int, train: Sequence[str], tiers: Sequence[str], commit: str, wall: float
) -> dict[str, Any]:
    """Provenance every model JSON carries: seed, B, training seasons, tiers, commit, time."""
    return {
        "seed": seed,
        "B": B,
        "train_seasons": list(train),
        "tiers": list(tiers),
        "git_commit": commit,
        "wall_seconds": round(wall, 2),
    }


# ------------------------------------------------------------------ game-log helpers


def team_pace(con: duckdb.DuckDBPyConnection, season: str, coef: float) -> pd.Series:
    """Mean M1 team possessions per game in ``season``, indexed by team_id (B2's pace)."""
    poss = team_game_poss(con, [season], coef)
    return poss.groupby("team_id")["poss"].mean()


def team_prev_net(con: duckdb.DuckDBPyConnection, season: str, coef: float) -> pd.DataFrame:
    """Each team's net rating per 100 M1 possessions in ``season``: columns ``team_id, net``."""
    poss = team_game_poss(con, [season], coef)[["game_id", "team_id", "poss"]]
    scores = con.execute(
        f"""
        WITH g AS (
            SELECT game_id, team_id, pts FROM raw_leaguegamelog__t
            WHERE season = ? AND {PLAYED_PREDICATE}
        )
        SELECT a.game_id, a.team_id, a.pts - b.pts AS margin
        FROM g a JOIN g b ON a.game_id = b.game_id AND a.team_id <> b.team_id
        """,
        [season],
    ).df()
    both = scores.merge(poss, on=["game_id", "team_id"], how="inner", validate="one_to_one")
    by_team = both.groupby("team_id")[["margin", "poss"]].sum()
    out = pd.DataFrame(
        {"team_id": by_team.index, "net": 100.0 * by_team["margin"] / by_team["poss"]}
    )
    return out.reset_index(drop=True)


def points_mismatches(con: duckdb.DuckDBPyConnection, stints: pd.DataFrame) -> tuple[int, int]:
    """Count games whose stint points differ from the game-log final score.

    Kept plus excluded stint points must equal each team's final score exactly. Returns
    ``(mismatched, unmatched)``: games where a score differs, and games with no game-log row
    for one of the teams (not verifiable, so counted apart, never as a pass).
    """
    games = stints.groupby("game_id").agg(
        home=("home_team_id", "first"),
        away=("away_team_id", "first"),
        home_pts=("home_pts", "sum"),
        away_pts=("away_pts", "sum"),
        home_x=("excluded_home_pts", "first"),
        away_x=("excluded_away_pts", "first"),
    )
    log = con.execute(
        "SELECT game_id, team_id, pts FROM raw_leaguegamelog__t "
        f"WHERE season = any(?) AND {PLAYED_PREDICATE}",
        [sorted(set(stints["season"]))],
    ).df()
    final = log.set_index(["game_id", "team_id"])["pts"]
    ids = games.index.to_numpy()
    home_final = final.reindex(pd.MultiIndex.from_arrays([ids, games["home"].to_numpy()]))
    away_final = final.reindex(pd.MultiIndex.from_arrays([ids, games["away"].to_numpy()]))
    unmatched = home_final.isna().to_numpy() | away_final.isna().to_numpy()
    differ = (home_final.to_numpy() != (games["home_pts"] + games["home_x"]).to_numpy()) | (
        away_final.to_numpy() != (games["away_pts"] + games["away_x"]).to_numpy()
    )
    return int((differ & ~unmatched).sum()), int(unmatched.sum())


@dataclass(frozen=True)
class SeasonStints:
    """One season's stints, where they came from, and how many game-log games they cover.

    ``status`` is "cached", "built", "partial" (coverage below 100%, so no stints are returned)
    or "pending data" (no rotation rows). ``n_games`` counts played games covered (stints plus
    recorded skips for a cache file, games with rotation rows for a build) and ``n_log_games``
    the played games in the game log that can be covered: games listed as unavailable at source
    (and present in the played log) are removed from it, not counted as covered, and reported in
    ``n_unavailable``. Listed games that are not played game-log games are ignored and counted in
    ``n_unavailable_ignored`` so a bad entry is visible.
    """

    stints: pd.DataFrame | None
    status: str
    skipped: pd.DataFrame | None
    n_games: int = 0
    n_log_games: int = 0
    unavailable_ids: tuple[str, ...] = ()
    ignored_ids: tuple[str, ...] = ()

    @property
    def n_unavailable(self) -> int:
        """Listed games removed from the coverage denominator."""
        return len(self.unavailable_ids)

    @property
    def n_unavailable_ignored(self) -> int:
        """Listed games that are not played game-log games of this season."""
        return len(self.ignored_ids)

    @property
    def coverage(self) -> float:
        """Share of the season's played games the stints cover (0 when the log has none)."""
        return self.n_games / self.n_log_games if self.n_log_games else 0.0


def _log_games(con: duckdb.DuckDBPyConnection, season: str) -> set[str]:
    rows = con.execute(
        "SELECT DISTINCT game_id FROM raw_leaguegamelog__t "
        f"WHERE season = ? AND {PLAYED_PREDICATE}",
        [season],
    ).fetchall()
    return {str(r[0]) for r in rows}


def _rotation_games(con: duckdb.DuckDBPyConnection, season: str) -> set[str]:
    try:
        rows = con.execute(
            "SELECT game_id FROM raw_gamerotation__hometeam WHERE season = ? UNION "
            "SELECT game_id FROM raw_gamerotation__awayteam WHERE season = ?",
            [season, season],
        ).fetchall()
    except duckdb.CatalogException:
        return set()  # no rotation data has been ingested at all: every season is pending
    return {str(r[0]) for r in rows}


def _empty_unavailable() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype=str) for c in _UNAVAILABLE_COLUMNS})


def load_rotation_unavailable(path: Path) -> pd.DataFrame:
    """Games whose GameRotation is empty at the source: columns season, game_id, evidence.

    A missing file is an empty list. A malformed file raises ValueError (columns, season format
    ``YYYY-YY`` with consecutive years, game_id ten digits, evidence non-empty).
    """
    if not path.exists():
        return _empty_unavailable()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != _UNAVAILABLE_COLUMNS:
        raise ValueError(
            f"{path}: columns must be {_UNAVAILABLE_COLUMNS}, got {list(frame.columns)}"
        )
    for row, season in enumerate(frame["season"], start=2):
        m = _SEASON_RE.match(season)
        if m is None or (int(m[1]) + 1) % 100 != int(m[2]):
            raise ValueError(f"{path} line {row}: season {season!r} is not of the form YYYY-YY")
    for row, game_id in enumerate(frame["game_id"], start=2):
        if not _GAME_ID_RE.match(game_id):
            raise ValueError(f"{path} line {row}: game_id {game_id!r} is not 10 digits")
    for row, evidence in enumerate(frame["evidence"], start=2):
        if not evidence.strip():
            raise ValueError(f"{path} line {row}: evidence is empty")
    return frame


def _stint_cache_path(processed_dir: Path, season: str) -> Path:
    """Where ``write_stints`` keeps a season's cached stints."""
    return processed_dir / "derived" / "stints" / f"season={season}" / "data.parquet"


def load_season_stints(
    con: duckdb.DuckDBPyConnection,
    processed_dir: Path,
    season: str,
    *,
    rebuild: bool = False,
    recorded_skipped: int = 0,
    unavailable: Collection[str] = (),
) -> SeasonStints:
    """Stints for ``season``: the derived parquet if trusted, else built from rotations.

    Coverage is measured against the played games of the game log. A cache file covers the
    distinct games in its stints plus ``recorded_skipped`` games skipped when it was built; a
    build covers the games with rotation rows. Anything below 100% is "partial": it is not
    built, not written and not trusted (a partial cache file is ignored). ``rebuild`` ignores
    the cache and overwrites it through ``write_stints``. A season with no rotation rows (or
    whose games all failed to build) is "pending data". ``skipped`` is only known for a build.
    ``unavailable`` lists game ids with no rotation at the source: those that are played log games
    leave the coverage denominator (they are not "covered"); the rest are counted as ignored.
    """
    full_log = _log_games(con, season)
    listed = {str(g) for g in unavailable}
    log = full_log - listed
    n_un, n_ignored = tuple(sorted(full_log & listed)), tuple(sorted(listed - full_log))
    has_rotation = sorted(set(n_un) & _rotation_games(con, season)) if n_un else []
    if has_rotation:
        raise ValueError(
            f"{season}: listed as rotation unavailable but rotation rows exist for "
            f"{', '.join(has_rotation)}; fix data/reference/rotation_unavailable.csv"
        )
    path = _stint_cache_path(processed_dir, season)
    if path.exists() and not rebuild:
        stints = pd.read_parquet(path)
        covered = min(len(set(stints["game_id"].astype(str)) & log) + recorded_skipped, len(log))
        if not log or covered < len(log):
            return SeasonStints(None, _PARTIAL, None, covered, len(log), n_un, n_ignored)
        return SeasonStints(stints, "cached", None, covered, len(log), n_un, n_ignored)
    rotation = _rotation_games(con, season)
    if not rotation:
        return SeasonStints(None, _PENDING, None, 0, len(log), n_un, n_ignored)
    covered = len(rotation & log)
    if not log or covered < len(log):
        return SeasonStints(None, _PARTIAL, None, covered, len(log), n_un, n_ignored)
    stints, skipped = build_season_stints(con, season)
    if stints.empty:
        return SeasonStints(None, _PENDING, skipped, 0, len(log), n_un, n_ignored)
    write_stints(stints, processed_dir, season)
    return SeasonStints(stints, "built", skipped, covered, len(log), n_un, n_ignored)


# ------------------------------------------------------------------ inputs


@dataclass(frozen=True)
class FitSettings:
    """Settings shared by every factor fit: stats, seed, bootstrap size, model dir, commit."""

    stats: Sequence[str]
    seed: int
    B: int
    models_dir: Path
    commit: str
    axis_source: str = "own"


@dataclass(frozen=True)
class FactorInputs:
    """Exposure, ages and 2023-24 team pace for the system-factor part."""

    exposure: pd.DataFrame
    ages: pd.DataFrame
    team_pace: pd.Series


def load_factor_data(
    con: duckdb.DuckDBPyConnection, coef: float, *, first: str, last: str
) -> FactorInputs:
    """Load M1 exposure and ages for ``first``..``last`` and the 2023-24 team pace."""
    seasons = _season_range(first, last)
    return FactorInputs(
        player_exposure(con, seasons, coef),
        player_age(con, seasons),
        team_pace(con, TRAIN_LAST, coef),
    )


def _load_phase2(phase2_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    summary = phase2_dir / "systems_summary.json"
    if not summary.exists():
        raise FileNotFoundError(f"{summary} not found; run Phase 2 first")
    coef = json.loads(summary.read_text()).get("possession_coef")
    if coef is None:
        raise ValueError(f"{summary} has no possession_coef")
    return (
        pd.read_parquet(phase2_dir / "roles_assign.parquet"),
        pd.read_parquet(phase2_dir / "systems_assign.parquet"),
        float(coef),
    )


# ------------------------------------------------------------------ part: factors


def _factor_model_json(
    fit: FactorFit, tiers: Sequence[str], commit: str, wall: float, axis_source: str = "own"
) -> dict[str, Any]:
    d = fit.design
    return {
        **_model_meta(
            seed=fit.seed,
            B=fit.B,
            train=[d.seasons[0], d.seasons[-1]],
            tiers=tiers,
            commit=commit,
            wall=wall,
        ),  # fmt: skip
        "stat": d.stat,
        "side": d.side,
        "system_tier": d.system_tier,
        "axis_source": axis_source,
        "alpha": fit.alpha(),
        "delta": fit.delta(),
        "age2": fit.age2(),
        "age_center": d.age_center,
        "age_scale": d.age_scale,
        "beta": [{"r": r, "j": j, "beta": b} for (r, j), b in fit.beta().items()],
        "lam": fit.lam,
        "lam_at_edge": fit.lam_at_edge,
        "lam_edge": _lam_edge(fit.lam, fit.cv_table, fit.lam_at_edge),
        "cv_nonconverged_at_best": fit.cv_nonconverged_at_best,
        "n_boot_failed": fit.n_boot_failed,
        "pearson_phi": fit.pearson_phi,
        "n_excluded": d.n_excluded,
        "all_zero_players": d.all_zero_players,
        "n_units": int(d.x.shape[0]),
        "axis_columns": d.axis_columns,
    }


def _fit_factor_tier(
    inputs: FactorInputs,
    roles: pd.DataFrame,
    systems: pd.DataFrame,
    *,
    tier: str,
    first: str,
    cfg: FitSettings,
    ablate: bool,
) -> tuple[
    dict[str, FactorFit],
    dict[str, AblationFit],
    pd.DataFrame,
    pd.DataFrame,
    dict[str, Any],
    pd.DataFrame,
]:
    """Fit every stat on the training seasons ``first``..2023-24 for one system tier.

    The last element is the tier's CV tables, stacked (columns ``_CV_COLUMNS``).
    """
    train = _train_range(first)
    exposure = inputs.exposure[inputs.exposure["season"].isin(train)]
    tiers = TIERS_FACTORS_BOX if tier == "box" else TIERS_FACTORS_FULL
    fits: dict[str, FactorFit] = {}
    ablations: dict[str, AblationFit] = {}
    per_stat: dict[str, Any] = {}
    cv_tables: list[pd.DataFrame] = []
    for stat in cfg.stats:
        timings: dict[str, float] = {}
        with _timed(timings, "fit"):
            design = build_design(exposure, inputs.ages, roles, systems, stat, system_tier=tier)
            fit = fit_system_factors(design, seed=cfg.seed, B=cfg.B)
            if ablate:  # only the validated main tier needs the no-system baseline
                ablations[stat] = fit_ablation(design)
        fits[stat] = fit
        cv_tables.append(fit.cv_table.assign(stat=stat, system_tier=tier)[_CV_COLUMNS])
        meta = _factor_model_json(fit, tiers, cfg.commit, timings["fit"], cfg.axis_source)
        _write_json(cfg.models_dir / f"factors_{tier}_{stat}.json", meta)
        per_stat[stat] = {
            key: meta[key]
            for key in (
                "side",
                "lam",
                "lam_at_edge",
                "lam_edge",
                "pearson_phi",
                "n_units",
                "cv_nonconverged_at_best",
                "n_boot_failed",
                "n_excluded",
                "wall_seconds",
            )  # fmt: skip
        } | {"n_all_zero": len(meta["all_zero_players"])}
    ident = identification(exposure, roles, systems, train=train, system_tier=tier)
    table = factor_table(list(fits.values()), ident)
    return fits, ablations, ident, table, per_stat, pd.concat(cv_tables, ignore_index=True)


def _unit_multipliers(fit: FactorFit) -> pd.DataFrame:
    """Unit system multiplier m_u = x_u[penalized] . beta, with the unit's keys, for one fit."""
    d = fit.design
    penalized = np.flatnonzero(d.penalized)
    m = d.x[:, penalized] @ fit.fit.coef[penalized]
    return d.units[["season", "player_id", "team_id"]].assign(m=np.asarray(m, dtype=float))


def tier_agreement(
    box_fits: Mapping[str, FactorFit], full_fits: Mapping[str, FactorFit], *, first: str
) -> pd.DataFrame:
    """Correlation of the box and full tiers' unit system multipliers, per stat.

    Units are the training player-team-seasons from ``first`` on that appear in both tiers'
    designs (matched on season, player_id and team_id). Columns: ``stat, side, n_units, r``
    (Pearson), ``sd_box, sd_full`` (sample SDs of the multipliers on the log scale).
    """
    first_year = season_start_year(first)
    rows: list[dict[str, Any]] = []
    for stat, box in box_fits.items():
        b = _unit_multipliers(box)
        b = b[b["season"].map(season_start_year) >= first_year]
        both = b.merge(
            _unit_multipliers(full_fits[stat]),
            on=["season", "player_id", "team_id"],
            suffixes=("_box", "_full"),
        )
        rows.append(
            {
                "stat": stat,
                "side": box.design.side,
                "n_units": len(both),
                "r": float(both["m_box"].corr(both["m_full"])),
                "sd_box": float(both["m_box"].std(ddof=1)),
                "sd_full": float(both["m_full"].std(ddof=1)),
            }
        )
    return pd.DataFrame(rows)


def _range(values: pd.Series) -> str:
    return f"r {values.min():.2f}–{values.max():.2f}"


def tier_agreement_sentence(agree: pd.DataFrame) -> str:
    """Computed sentence on box/full agreement of the unit multipliers, by side.

    Claims "agree" for D stats only if their minimum r is at least ``AGREE_R``, and "do not
    agree" for O stats only if their maximum r is below it; otherwise it states the ranges. It
    does not read agreement as evidence of a stable system effect: the D features overlap
    across the two tiers, so D-side agreement is partly mechanical.
    """
    d_r, o_r = agree[agree["side"] == "D"]["r"], agree[agree["side"] == "O"]["r"]
    d_ok = bool(len(d_r)) and bool(d_r.min() >= AGREE_R)
    o_bad = bool(len(o_r)) and bool(o_r.max() < AGREE_R)
    d_text = f"agree for D stats ({_range(d_r)})" if d_ok else f"have {_range(d_r)} for D stats"
    head = "Box and full-tier style multipliers "
    overlap = (
        " The D features overlap across the tiers (stl, blk and dreb rates are in both), so "
        "D-side agreement is not independent evidence of a system effect."
    )
    if d_ok and o_bad:
        return (
            f"{head}{d_text} but not for O stats ({_range(o_r)}); the offensive style terms "
            f"depend on the axis basis.{overlap}"
        )
    o_text = (
        f"do not agree for O stats ({_range(o_r)})" if o_bad else f"have {_range(o_r)} for O stats"
    )
    return f"{head}{d_text} and {o_text}.{overlap}"


def prior_source_counts(
    exposure: pd.DataFrame, prior: pd.DataFrame, tier: str, first: str
) -> dict[str, dict[str, int]]:
    """Count `prior_source` per side over the tier's training team-seasons that have exposure."""
    teams = exposure[exposure["season"].isin(_train_range(first))][["season", "team_id"]]
    rows = prior[(prior["tier"] == tier) & (prior["unit"] == "team_season")]
    used = rows.merge(teams.drop_duplicates(), on=["season", "team_id"])
    return {
        str(side): {str(k): int(n) for k, n in g["prior_source"].value_counts().items()}
        for side, g in used.groupby("side")
    }


def axis_source_sentence(f: Mapping[str, Any]) -> str:
    """One sentence saying which axes the factor designs used (counts for "prior")."""
    if f.get("axis_source", "own") != "prior":
        return "Design axes: each team-season's own axes (`--axis-source own`)."
    parts = []
    for tier, by_side in f["prior_source_counts"].items():
        for side, counts in sorted(by_side.items()):
            text = ", ".join(f"{k} {n}" for k, n in sorted(counts.items()))
            parts.append(f"{tier} {side}: {text}")
    return (
        "Design axes: prior-season axes (`--axis-source prior`). Box: the head coach's latest "
        "earlier segment, else the team's previous season; the full and pbp tiers use only the "
        "team's previous season. Training team-seasons by source: " + "; ".join(parts) + "."
    )


def run_factors(
    inputs: FactorInputs,
    roles: pd.DataFrame,
    systems: pd.DataFrame,
    *,
    stats: Sequence[str],
    seed: int,
    B: int,
    outputs_dir: Path,
    models_dir: Path,
    commit: str,
    coef: float,
    axis_source: str = "own",
) -> dict[str, Any]:
    """Fit the main (box) and sensitivity (full) system-factor models; validate the main one.

    `axis_source` "own" designs each fit on the team-season's own axes; "prior" on
    `prior_axes` (axes known before the season). Movers and validation always use `systems`
    (validation builds its own prior axes).
    """
    if axis_source not in AXIS_SOURCES:
        raise ValueError(f"axis_source must be one of {AXIS_SOURCES}, got {axis_source!r}")
    start = time.perf_counter()
    cfg = FitSettings(stats, seed, B, models_dir, commit, axis_source)
    prior = axis_source == "prior"
    box_systems = prior_axes(systems, "box") if prior else systems
    full_systems = prior_axes(systems, "full") if prior else systems
    fits, ablations, ident, table, per_stat, cv = _fit_factor_tier(
        inputs, roles, box_systems, tier="box", first=EXPOSURE_FIRST, cfg=cfg, ablate=True
    )
    # Held-out rows are used only here, by the movers and the validation.
    last = inputs.exposure[inputs.exposure["season"].isin([TRAIN_LAST, *TARGETS])]
    movers = heldout_movers(last, systems, train_last=TRAIN_LAST, targets=TARGETS)
    validation, unit_scores = validate_factors_detailed(
        fits, ablations, movers, roles, systems, inputs.ages, inputs.team_pace
    )
    s_fits, _, s_ident, s_table, s_per_stat, s_cv = _fit_factor_tier(
        inputs, roles, full_systems, tier="full", first=SENSITIVITY_FIRST, cfg=cfg, ablate=False
    )
    _write_parquet(
        pd.concat([table, s_table], ignore_index=True), outputs_dir / "factor_table.parquet"
    )
    _write_parquet(
        pd.concat([ident, s_ident], ignore_index=True), outputs_dir / "identification.parquet"
    )
    _write_parquet(pd.concat([cv, s_cv], ignore_index=True), outputs_dir / "factor_cv.parquet")
    _write_parquet(validation, outputs_dir / "factor_validation.parquet")
    _write_parquet(unit_scores, outputs_dir / "factor_validation_units.parquet")
    _write_parquet(
        tier_agreement(fits, s_fits, first=SENSITIVITY_FIRST),
        outputs_dir / "factor_tier_agreement.parquet",
    )
    _write_parquet(movers, outputs_dir / "movers.parquet")
    return {
        "tiers": TIERS_FACTORS_BOX,
        "sensitivity_tiers": TIERS_FACTORS_FULL,
        "stats": list(stats),
        "B": B,
        "axis_source": axis_source,
        "prior_source_counts": (
            {
                "box": prior_source_counts(inputs.exposure, box_systems, "box", EXPOSURE_FIRST),
                "full": prior_source_counts(
                    inputs.exposure, full_systems, "full", SENSITIVITY_FIRST
                ),
            }
            if prior
            else None
        ),
        "possession_coef": coef,
        "train_seasons": _train_range(EXPOSURE_FIRST),
        "sensitivity_train_seasons": _train_range(SENSITIVITY_FIRST),
        "per_stat": per_stat,
        "sensitivity_per_stat": s_per_stat,
        "n_team_seasons_no_coach": int(ident.attrs.get("n_team_seasons_no_coach", 0)),
        "validation": {
            "exclusions": validation.attrs["exclusions"],
            "system_source": validation.attrs["system_source"],
            "mover_counts": {
                **{k: int(v) for k, v in movers.attrs.items() if str(k).startswith("n_")},
                "n_movers": len(movers),
                "by_season": {str(k): int(v) for k, v in movers["season"].value_counts().items()},
            },
        },
        "wall_seconds": round(time.perf_counter() - start, 2),
    }


# ------------------------------------------------------------------ part: usage


def run_usage(
    con: duckdb.DuckDBPyConnection,
    *,
    seed: int,
    B: int,
    outputs_dir: Path,
    models_dir: Path,
    commit: str,
) -> dict[str, Any]:
    """Fit k, the headline and 2007-08+ sensitivity usage curves, and validate on 2024-25."""
    start = time.perf_counter()
    k_seasons = _season_range(K_FIRST, TRAIN_LAST)
    k = fit_ft_trip_coef(con, k_seasons)
    frame = usage_frame(con, _season_range(USAGE_FIRST, USAGE_LAST), k)
    summary: dict[str, Any] = {
        "tiers": TIERS_USAGE,
        "k": k,
        "k_seasons": [k_seasons[0], k_seasons[-1]],
        "frame_drops": {key: int(v) for key, v in frame.attrs.items() if str(key).startswith("n_")},
        "B": B,
        "curves": {},
    }
    curves: dict[str, UsageCurve] = {}
    for name, first in (("usage_curve", USAGE_FIRST), ("usage_curve_2007", USAGE_SENS_FIRST)):
        train = _season_range(first, TRAIN_LAST)
        # Only training rows are handed to the fit: a held-out row never reaches it.
        train_frame = frame[frame["season"].isin(train)].reset_index(drop=True)
        timings: dict[str, float] = {}
        with _timed(timings, "fit"):
            curve = fit_usage_curve(train_frame, train=train, seed=seed, n_boot=B, k=k)
        curve = dataclasses.replace(
            curve, git_commit=commit, wall_seconds=timings["fit"], tiers=tuple(TIERS_USAGE)
        )
        curve.save(models_dir / f"{name}.json")
        curves[name] = curve
        summary["curves"][name] = {"train_seasons": [train[0], train[-1]]}
    validation = validate_usage_curve(curves["usage_curve"], frame, [(TRAIN_LAST, TARGETS[0])])
    _write_parquet(validation, outputs_dir / "usage_validation.parquet")
    summary["validation_pair"] = [TRAIN_LAST, TARGETS[0]]
    summary["wall_seconds"] = round(time.perf_counter() - start, 2)
    return summary


# ------------------------------------------------------------------ part: rapm


def _rapm_model_json(
    fit: RapmFit, *, B: int, tiers: Sequence[str], commit: str, wall: float
) -> dict[str, Any]:
    return {
        **_model_meta(seed=fit.seed, B=B, train=fit.seasons, tiers=tiers, commit=commit, wall=wall),
        "lam": fit.lam,
        "lam_at_edge": fit.lam_at_edge,
        "lam_edge": _lam_edge(fit.lam, fit.cv_table, fit.lam_at_edge),
        "level": fit.level,
        "home": fit.home,
        "n_rows": fit.n_rows,
        "n_players": len(fit.table),
        "n_dropped_zero_poss": fit.n_dropped_zero_poss,
        "pts_dropped_zero_poss": fit.pts_dropped_zero_poss,
        "train_mean_margin": fit.train_mean_margin,
    }


def undetermined_fts(stints: pd.DataFrame) -> float:
    """Free throws whose foul-time stint could not be determined, summed over games.

    ``stints`` stores the count per game, repeated on each of the game's stints, so each game is
    counted once. NaN when the cached stints predate the column.
    """
    if "n_ft_undetermined" not in stints.columns:
        return float("nan")
    return float(stints.groupby("game_id")["n_ft_undetermined"].first().sum())


def _stint_check_row(
    con: duckdb.DuckDBPyConnection,
    season: str,
    got: SeasonStints,
    coef: float,
    n_skipped: float,
) -> dict[str, Any]:
    nan = float("nan")
    row: dict[str, Any] = {
        "season": season,
        "status": got.status,
        "coverage": got.coverage,
        "n_covered_games": got.n_games,
        "n_log_games": got.n_log_games,
        "n_unavailable": got.n_unavailable,
        "n_unavailable_ignored": got.n_unavailable_ignored,
    }
    keys = ("n_games", "n_stints", "n_skipped_games", "n_points_mismatch", "n_points_unmatched",
            "n_team_games", "poss_diff_mean", "poss_abs_diff_mean", "poss_abs_diff_median",
            "poss_abs_diff_p95", "n_ft_undetermined")  # fmt: skip
    if got.stints is None:
        return row | dict.fromkeys(keys, nan)
    stints = got.stints
    mismatched, unmatched = points_mismatches(con, stints)
    diag = possession_diagnostic(con, stints, coef)
    signed = diag["stint_poss"] - diag["m1_poss"]
    return row | {
        "n_games": int(stints["game_id"].nunique()),
        "n_stints": len(stints),
        "n_skipped_games": n_skipped,
        "n_points_mismatch": mismatched,
        "n_points_unmatched": unmatched,
        "n_team_games": len(diag),
        "poss_diff_mean": float(signed.mean()),
        "poss_abs_diff_mean": float(diag["abs_diff"].mean()),
        "poss_abs_diff_median": float(diag["abs_diff"].median()),
        "poss_abs_diff_p95": float(diag["abs_diff"].quantile(0.95)),
        "n_ft_undetermined": undetermined_fts(stints),
    }


def run_rapm(
    con: duckdb.DuckDBPyConnection,
    *,
    coef: float,
    processed_dir: Path,
    seed: int,
    B: int,
    outputs_dir: Path,
    models_dir: Path,
    commit: str,
    rebuild: bool = False,
    unavailable: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Build or read stints, check them, fit per-season and pooled RAPM, validate on 2024-25."""
    start = time.perf_counter()
    seasons = _season_range(RAPM_FIRST, RAPM_LAST)
    last_train = season_start_year(TRAIN_LAST)
    stints: dict[str, pd.DataFrame] = {}
    checks: list[dict[str, Any]] = []
    skipped: list[pd.DataFrame] = []
    listed_rows: list[dict[str, str]] = []
    unrecorded: list[str] = []  # cached partial seasons with no skip record to trust
    listing = unavailable if unavailable is not None else _empty_unavailable()
    evidence = {
        (str(r["season"]), str(r["game_id"])): str(r["evidence"])
        for r in listing.to_dict("records")
    }
    prior_path = outputs_dir / "stint_skipped.parquet"
    prior = (
        pd.read_parquet(prior_path)
        if prior_path.exists()
        else pd.DataFrame({"season": [], "reason": [], "n_games": []})
    )
    for season in seasons:
        # unavailable games are recomputed from the listing each run, never carried forward
        carried = prior[(prior["season"] == season) & (prior["reason"] != UNAVAILABLE_REASON)][
            ["season", "reason", "n_games"]
        ]
        got = load_season_stints(
            con,
            processed_dir,
            season,
            rebuild=rebuild,
            recorded_skipped=int(carried["n_games"].sum()),
            unavailable=set(listing.loc[listing["season"] == season, "game_id"]),
        )
        # a partial cache file without the skip record cannot be told from a real gap: stop
        if (
            got.status == _PARTIAL
            and not rebuild
            and not prior_path.exists()
            and _stint_cache_path(processed_dir, season).exists()
        ):
            unrecorded.append(season)
        if got.skipped is not None:  # a fresh build knows its skipped games
            counts = got.skipped.groupby("reason").size().rename("n_games").reset_index()
            kept = counts.assign(season=season)[["season", "reason", "n_games"]]
            n_skipped = float(len(got.skipped))
        elif not carried.empty:  # a cache file keeps the record of its earlier build
            kept, n_skipped = carried, float(carried["n_games"].sum())
        elif prior_path.exists() and got.status == "cached":
            # a cached season with no record in an existing skip file had no skipped games
            kept, n_skipped = None, 0.0
        else:
            kept, n_skipped = None, float("nan")
        listed_rows += [
            {"season": season, "game_id": g, "evidence": evidence[(season, g)], "status": status}
            for status, ids in (("excluded", got.unavailable_ids), ("ignored", got.ignored_ids))
            for g in ids
        ]
        if got.n_unavailable:
            kept = pd.concat(
                [
                    *([] if kept is None else [kept]),
                    pd.DataFrame(
                        {
                            "season": [season],
                            "reason": [UNAVAILABLE_REASON],
                            "n_games": [got.n_unavailable],
                        }
                    ),
                ],
                ignore_index=True,
            )
        if kept is not None and not kept.empty:
            skipped.append(kept)
        checks.append(_stint_check_row(con, season, got, coef, n_skipped))
        if got.stints is not None:
            stints[season] = got.stints
    if unrecorded:  # raised before any write, so a rerun cannot pass silently
        raise ValueError(
            f"cached stints look partial for {', '.join(unrecorded)} but "
            f"{prior_path} does not exist, so their skipped games are unknown; "
            "rerun with --rebuild-stints"
        )
    _write_parquet(pd.DataFrame(checks), outputs_dir / "stint_checks.parquet")
    skipped_table = (
        pd.concat(skipped, ignore_index=True)
        if skipped
        else pd.DataFrame({"season": [], "reason": [], "n_games": []})
    )
    _write_parquet(skipped_table, outputs_dir / "stint_skipped.parquet")
    _write_parquet(
        pd.DataFrame(listed_rows, columns=["season", "game_id", "evidence", "status"]),
        outputs_dir / "stint_unavailable.parquet",
    )

    training = {s: df for s, df in stints.items() if season_start_year(s) <= last_train}
    summary: dict[str, Any] = {
        "tiers": TIERS_RAPM,
        "B": B,
        "seasons": seasons,
        "pending_seasons": [c["season"] for c in checks if c["status"] == _PENDING],
        "partial_seasons": {
            c["season"]: [c["n_covered_games"], c["n_log_games"]]
            for c in checks
            if c["status"] == _PARTIAL
        },
        "fitted_seasons": sorted(training),
        "pooled": None,
        "validation": _PENDING,
        "validation_note": None,
    }
    held_check = next((c for c in checks if c["season"] == TARGETS[0]), None)
    if held_check is not None and held_check["status"] == _PARTIAL:
        summary["validation_note"] = (
            f"partial: {held_check['n_covered_games']}/{held_check['n_log_games']} games"
        )
    draw_failed: dict[str, dict[str, int]] = {}
    for season, frame in sorted(training.items()):
        timings: dict[str, float] = {}
        with _timed(timings, "fit"):
            fit = fit_rapm(frame, seed=seed)
            bounds = bootstrap_rapm(frame, fit, B=B, seed=seed)
        merged = fit.table.merge(bounds, on="player_id", how="left", validate="one_to_one")
        draw_failed[season] = draw_failures(merged, B)
        _write_parquet(merged, outputs_dir / f"rapm_{season}.parquet")
        _write_json(
            models_dir / f"rapm_{season}.json",
            _rapm_model_json(fit, B=B, tiers=TIERS_RAPM, commit=commit, wall=timings["fit"]),
        )
    if training:
        pooled_stints = pd.concat([training[s] for s in sorted(training)], ignore_index=True)
        timings = {}
        with _timed(timings, "fit"):
            pooled = fit_rapm(pooled_stints, seed=seed)
            bounds = bootstrap_rapm(pooled_stints, pooled, B=B, seed=seed)
        merged_pooled = pooled.table.merge(
            bounds, on="player_id", how="left", validate="one_to_one"
        )
        draw_failed["pooled"] = draw_failures(merged_pooled, B)
        _write_parquet(merged_pooled, outputs_dir / "rapm_pooled.parquet")
        _write_json(
            models_dir / "rapm_pooled.json",
            _rapm_model_json(pooled, B=B, tiers=TIERS_RAPM, commit=commit, wall=timings["fit"]),
        )
        summary["pooled"] = {"seasons": list(pooled.seasons)}
        held = TARGETS[0]
        if held in stints:
            prev = team_prev_net(con, TRAIN_LAST, coef)
            validation = validate_rapm(pooled, stints[held], prev)
            _write_parquet(validation, outputs_dir / "rapm_validation.parquet")
            summary["validation"] = {"season": held, "previous_net_season": TRAIN_LAST}
    summary["draw_failures"] = draw_failed
    summary["wall_seconds"] = round(time.perf_counter() - start, 2)
    return summary


def draw_failures(table: pd.DataFrame, B: int) -> dict[str, int]:
    """Bootstrap draw failures of a RAPM table: players with fewer than B draws, and with none.

    A player absent from a resampled set of games has no estimate in that draw, so
    ``n_draws_present`` can fall below B (see ``rapm.bootstrap_rapm``).
    """
    present = table["n_draws_present"]
    return {
        "n_players": len(table),
        "n_below_B": int((present < B).sum()),
        "n_zero": int((present == 0).sum()),
    }


# ------------------------------------------------------------------ report: verdict lines


def _usable(se: float) -> bool:
    return bool(np.isfinite(se) and se > 0)


def _beats(diff: float, se: float) -> bool:
    """True when the difference is positive and outside the tie band."""
    return diff >= TIE_Z * se if _usable(se) else diff > 0


def verdict_clause(diff: float, se: float, name: str, unit: str) -> str:
    """Sentence fragment for a paired difference (baseline minus model; positive favours the model).

    Reporting rule: "ties" when |diff| < 1.96 SE (two-sided 95%), otherwise "beats" or "loses".
    Without a usable SE the sign decides.
    """
    amount = f"{_fmt_diff(abs(diff))} {unit}"
    if not _usable(se):
        if diff == 0:
            return f"ties {name}"
        return f"beats {name} by {amount}" if diff > 0 else f"**loses to {name}** by {amount}"
    noise = f"SE {_fmt_diff(se)}, {abs(diff) / se:.1f} SE"
    if abs(diff) < TIE_Z * se:
        return f"ties {name} (difference {_fmt_diff(diff)} {unit}; {noise})"
    if diff > 0:
        return f"beats {name} by {amount} ({noise})"
    return f"**loses to {name}** by {amount} ({noise})"


def _on_its_own(per_stat: pd.DataFrame, direction: int) -> str:
    """Count of stats where the model's side wins alone (clustered |z| >= 1.96) and by sign.

    ``direction`` is +1 to count stats the model beats the baseline on, -1 for stats it loses.
    """
    diff = direction * per_stat["dev_diff_vs_model"].to_numpy(dtype=float)
    se = per_stat["se_dev_diff"].to_numpy(dtype=float)
    alone = sum(_beats(float(d), float(e)) for d, e in zip(diff, se, strict=True))
    verb = "beats" if direction > 0 else "loses to"
    return (
        f"({verb} it on its own, clustered |z| ≥ {TIE_Z}, for {alone} of {len(per_stat)} stats; "
        f"same sign for {int((diff > 0).sum())} of {len(per_stat)})"
    )


def factor_verdict(validation: pd.DataFrame) -> str:
    """One-line verdict per baseline on pooled held-out deviance (both target seasons).

    ``dev_diff_vs_model`` is baseline minus model mean Poisson deviance per unit, so positive
    favours the model; ``se_dev_diff`` is the player-clustered SE, which the tie rule uses. After
    each clause, the number of stats that win on their own (clustered |z| >= 1.96) and that
    share the sign, in the pooled row's direction. The no-system ablation sentence fires when
    the model only ties or loses. Raises ValueError if the validation table has no pooled row
    for a baseline.
    """
    both = validation[validation["target_season"] == "both"]
    parts: list[str] = []
    ablation_beaten = False
    for baseline in _BASELINES:
        label = "the no-system ablation" if baseline == "ablation" else baseline
        found = both[(both["stat"] == "pooled") & (both["predictor"] == baseline)]
        if found.empty:
            raise ValueError(f"validation has no pooled row for {baseline!r} (target 'both')")
        pooled = found.iloc[0]
        per_stat = both[(both["stat"] != "pooled") & (both["predictor"] == baseline)]
        diff, se = float(pooled["dev_diff_vs_model"]), float(pooled["se_dev_diff"])
        clause = verdict_clause(diff, se, label, "mean Poisson deviance per unit")
        parts.append(f"{clause} {_on_its_own(per_stat, 1 if diff >= 0 else -1)}")
        if baseline == "ablation":
            ablation_beaten = _beats(diff, se)
    line = "The model " + "; ".join(parts) + "."
    if not ablation_beaten:
        line += (
            " The no-system ablation ties or beats the model, so the style terms add nothing "
            "measurable on held-out movers."
        )
    return line


def rmse_sentence(validation: pd.DataFrame) -> str:
    """Name each stat whose model RMSE (both targets) is above B1's or B2's, and each stat where
    the no-system ablation's RMSE is below the model's."""
    both = validation[(validation["target_season"] == "both") & (validation["stat"] != "pooled")]
    model = both[both["predictor"] == "model"].set_index("stat")["rmse"]
    clauses = []
    for baseline in ("B1", "B2"):
        base = both[both["predictor"] == baseline].set_index("stat")["rmse"]
        worse = [str(stat) for stat in model.index if model[stat] > base[stat]]
        if worse:
            clauses.append(f"worse than {baseline} for {', '.join(worse)}")
    first = (
        "On RMSE the model is " + " and ".join(clauses) + "."
        if clauses
        else "On RMSE the model is not worse than B1 or B2 for any stat."
    )
    ablation = both[both["predictor"] == "ablation"].set_index("stat")["rmse"]
    lower = [str(stat) for stat in model.index if ablation[stat] < model[stat]]
    return f"{first} The no-system ablation has a lower RMSE than the model for " + (
        f"{', '.join(lower)}." if lower else "no stat."
    )


def _paired_gain(units: pd.DataFrame, worse: str, better: str) -> tuple[float, float, float]:
    """Mean of ``units[worse] - units[better]``, its player-clustered SE (CR1) and z.

    z is NaN without a usable SE.
    """
    diff = (units[worse] - units[better]).to_numpy(dtype=float)
    se = _clustered_se(diff, units["player_id"].to_numpy())
    mean = float(diff.mean())
    return mean, se, (mean / se if _usable(se) else float("nan"))


def ablation_gain(units: pd.DataFrame, baseline: str) -> tuple[float, float, float]:
    """Mean paired deviance difference (baseline minus ablation), its clustered SE and z.

    ``units`` is ``factor_validation_units.parquet`` (one row per stat-unit); ``baseline`` is the
    deviance column, ``dev_b1`` or ``dev_b2``. Positive favours the ablation. The SE is
    clustered by player, as in the factor validation (CR1). z is NaN without a usable SE.
    """
    return _paired_gain(units, baseline, "dev_ablation")


def _gain_verdict(diff: float, se: float) -> str:
    """ "beats", "ties" or "loses to" by the verdict rule; without a usable SE the sign decides."""
    if not _usable(se):
        return "ties" if diff == 0 else ("beats" if diff > 0 else "loses to")
    if abs(diff) < TIE_Z * se:
        return "ties"
    return "beats" if diff > 0 else "loses to"


def _gain_text(verb: str, name: str, diff: float, se: float, z: float) -> str:
    ztext = f"clustered z {z:.1f}" if _usable(se) else "clustered z n/a"
    if verb == "ties":
        return f"ties {name} (difference {_fmt_diff(diff)}; {ztext})"
    return f"{verb} {name} by {_fmt_diff(abs(diff))} ({ztext})"


def gain_source_sentence(units: pd.DataFrame) -> str:
    """Where the model's gain over carry-over comes from: the ablation, or the style terms.

    Compares the no-system ablation with B1 and B2, and the model with the ablation, on pooled
    held-out deviance per unit (tie rule as in ``verdict_clause``: within 1.96 clustered SE is a
    tie; SEs clustered by player). "Not the style terms" is said only when the ablation beats
    both baselines and the model does not beat the ablation; when it does, the sentence gives
    what the style terms add on top.
    """
    clauses, beaten = [], 0
    for baseline, column in (("B1", "dev_b1"), ("B2", "dev_b2")):
        diff, se, z = ablation_gain(units, column)
        verb = _gain_verdict(diff, se)
        beaten += verb == "beats"
        clauses.append(_gain_text(verb, baseline, diff, se, z))
    head = (
        f"The no-system ablation alone {' and '.join(clauses)} in mean Poisson deviance per unit "
        "over all held-out stat-units (SE clustered by player)"
    )
    m_diff, m_se, m_z = _paired_gain(units, "dev_ablation", "dev_model")
    m_verb = _gain_verdict(m_diff, m_se)
    vs_ablation = _gain_text(m_verb, "the ablation", m_diff, m_se, m_z)
    if m_verb == "beats":
        m_ztext = f"clustered z {m_z:.1f}" if _usable(m_se) else "clustered z n/a"
        return (
            f"{head}. The full model {vs_ablation}, so the style terms add {_fmt_diff(m_diff)} "
            f"per unit ({m_ztext}) over the ablation."
        )
    if beaten == 2:
        return (
            f"{head}, and the full model {vs_ablation}, so the model's gain over carry-over "
            "comes from the player, season and age structure, not the style terms."
        )
    return f"{head}, so the ablation does not beat both baselines; the full model {vs_ablation}."


def target_verdict_line(validation: pd.DataFrame) -> str:
    """Pooled verdict against each baseline for each target season alone, with signed z."""
    targets = [t for t in validation["target_season"].unique() if t != "both"]
    parts = []
    for target in targets:
        rows = validation[
            (validation["target_season"] == target) & (validation["stat"] == "pooled")
        ]
        clauses = []
        for baseline in _BASELINES:
            label = "the no-system ablation" if baseline == "ablation" else baseline
            r = rows[rows["predictor"] == baseline].iloc[0]
            diff, se = float(r["dev_diff_vs_model"]), float(r["se_dev_diff"])
            if _usable(se) and abs(diff) < TIE_Z * se:
                verb = "ties"
            else:
                verb = "beats" if diff > 0 else "loses to"
            z = f"z {diff / se:.2f}" if _usable(se) else "z n/a"
            clauses.append(f"{verb} {label} ({z})")
        parts.append(f"{target} alone: " + ", ".join(clauses))
    return "; ".join(parts) + "."


def rapm_verdict(validation: pd.DataFrame | None, pending_note: str | None = None) -> str:
    """One-line RAPM verdict against B1 and B2 (``rmse_diff`` > 0 favours RAPM)."""
    if validation is None:
        if pending_note:
            return f"RAPM held-out validation: **{_PENDING} ({pending_note})**."
        return f"RAPM held-out validation: **{_PENDING}** (no {TARGETS[0]} stints cached yet)."
    by = _by_predictor(validation)
    clauses = [
        verdict_clause(float(by[b]["rmse_diff"]), float(by[b]["se_diff"]), b, "RMSE points per 100")
        for b in ("B1", "B2")
    ]
    return "RAPM " + "; ".join(clauses) + " on held-out stint margin (SE clustered by game)."


def _plural(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def interval_width_sentence(table: pd.DataFrame, B: int) -> str:
    """Median net-interval width by possession band, draw failures and what the intervals mean.

    Possessions are (poss_o + poss_d) / 2, as the low-information flag uses. The bands are
    reporting bins (``_POSS_BANDS``). A player with no draw has no interval and is left out of
    the median but counted in ``n``.
    """
    poss = (table["poss_o"] + table["poss_d"]) / 2
    width = table["net_hi"] - table["net_lo"]
    edges = [-np.inf, *_POSS_BANDS, np.inf]
    labels = [
        f"< {_POSS_BANDS[0]:.0f}",
        f"{_POSS_BANDS[0]:.0f}–{_POSS_BANDS[1] / 1000:.0f}k",
        f"{_POSS_BANDS[1] / 1000:.0f}k–{_POSS_BANDS[2] / 1000:.0f}k",
        f"≥ {_POSS_BANDS[2] / 1000:.0f}k",
    ]
    cells = []
    for label, lo, hi in zip(labels, edges[:-1], edges[1:], strict=True):
        in_band = (poss >= lo) & (poss < hi)
        median = width[in_band].median()
        cells.append(f"{label}: {_fmt(median, '.2f') if np.isfinite(median) else 'n/a'} "
                     f"(n {int(in_band.sum())})")  # fmt: skip
    failed = draw_failures(table, B)
    below, none = failed["n_below_B"], failed["n_zero"]
    return (
        "Median width of the pooled net 95% interval by possessions per player "
        f"((O + D) / 2): {'; '.join(cells)}. "
        f"{_plural(below, 'player has', 'players have')} fewer than B = {B} draws "
        f"(absent from some resampled sets of games) and {none} {'has' if none == 1 else 'have'} "
        "none. Intervals of low-information players describe the spread of the shrunken "
        "estimate across game resamples, not uncertainty about the player's true effect: the "
        "ridge pulls a thinly observed player toward 0, which narrows the interval."
    )


def home_term_sentence(home: Mapping[str, float]) -> str:
    """Per-season home terms are noisy; held-out seasons borrow the latest training season's."""
    values = np.array(list(home.values()), dtype=float)
    latest = max(home, key=season_start_year)
    spread = f" (SD {_fmt(values.std(ddof=1))})" if len(values) > 1 else ""
    return (
        f"Per-season home terms are noisy: across {len(values)} training seasons they range from "
        f"{_fmt(values.min())} to {_fmt(values.max())}{spread}, each rests on one season of "
        "stints and no SE is computed for the level or home terms. The held-out seasons use "
        f"the {latest} level and home terms (home {_fmt(home[latest])})."
    )


def skip_reason_note(skipped: pd.DataFrame) -> str | None:
    """Note that games skipped for "event from team 0" have complete rotations, or None."""
    n = int(skipped.loc[skipped["reason"].str.startswith("event from team 0"), "n_games"].sum())
    if not n:
        return None
    return (
        f'{_plural(n, "game", "games")} skipped as "event from team 0" have complete '
        "rotations: the event is an Excess Timeout Turnover logged with team_id 0 (T10 output "
        "validation), which the stint builder does not resolve, so they are dropped although "
        "no rotation data is missing."
    )


def usage_verdict(validation: pd.DataFrame) -> str:
    """One-line verdict of the usage curve against carry-over (``difference`` > 0 favours it)."""
    diff = _by_predictor(validation.rename(columns={"model": "predictor"}))["difference"]
    clause = verdict_clause(float(diff["rmse"]), float(diff["se"]), "carry-over", "RMSE")
    return f"The usage curve {clause} on held-out player-seasons."


def usage_basis_sentence(
    cv_mse: Mapping[str, float], cv_diff_se: Mapping[str, float], chosen: str
) -> str:
    """Each other basis against the chosen one on CV MSE: paired z, "tied" inside 1.96.

    ``cv_diff_se`` is the paired SE of the MSE difference over CV folds (0 for the chosen
    basis). A basis with no usable SE has z n/a and is not called tied.
    """
    parts, all_tied = [], True
    for basis in BASES:
        if basis == chosen:
            continue
        diff, se = cv_mse[basis] - cv_mse[chosen], cv_diff_se[basis]
        if _usable(se):
            z = diff / se
            tied = abs(z) < TIE_Z
            parts.append(
                f"{basis} ({'tied' if tied else 'not tied'}: MSE {diff:+.2e}, paired z {z:.1f})"
            )
            all_tied &= tied
        else:
            parts.append(f"{basis} (MSE {diff:+.2e}, paired z n/a)")
            all_tied = False
    lead = "the three bases are tied" if all_tied else "bases differ"
    return (
        f"Against the chosen basis {chosen} on CV MSE, {lead} (tied means |z| < {TIE_Z}): "
        + "; ".join(parts)
        + "."
    )


def usage_band_zero_sentence(
    quantiles: Sequence[float],
    grid: Sequence[float],
    g_lo: Sequence[float],
    g_hi: Sequence[float],
    anchor: float,
) -> str:
    """Usage deciles whose 95% band of g includes 0, the curve's value at the anchor usage.

    The anchor's own decile is left out: g is 0 there by construction. Only the deciles the
    report tabulates (quantiles that are multiples of 10%) are considered.
    """
    includes = [
        f"{q:.0%}"
        for q, x, lo, hi in zip(quantiles, grid, g_lo, g_hi, strict=True)
        if abs(q * 10 - round(q * 10)) < 1e-9 and abs(x - anchor) > 1e-12 and lo <= 0 <= hi
    ]
    if not includes:
        return "The 95% band of g includes 0 at no decile other than the anchor."
    return (
        f"The 95% band of g includes 0 (its value at the anchor usage) at the "
        f"{', '.join(includes)} usage {'decile' if len(includes) == 1 else 'deciles'}: there "
        "the curve is not distinguishable from its level at the anchor."
    )


def usage_range_sentence(slope_by_basis: Mapping[str, float]) -> str:
    """The range of anchor slopes across bases, in efficiency per usage point."""
    lo = min(slope_by_basis.values()) * _USAGE_POINT
    hi = max(slope_by_basis.values()) * _USAGE_POINT
    return (
        f"Across bases the slope at the median usage ranges from {lo:.4f} to {hi:.4f} "
        "efficiency per usage point."
    )


def lam_edge_sentence(per_stat: Mapping[str, Mapping[str, Any]]) -> str | None:
    """Sentence on stats whose lambda sits at a grid edge, or None when none do."""
    n = len(per_stat)
    lower = sum(1 for v in per_stat.values() if v["lam_edge"] == "lower")
    upper = sum(1 for v in per_stat.values() if v["lam_edge"] == "upper")
    out = []
    if lower:
        out.append(
            f"λ selected at the lower grid edge for {lower} of {n} stats (effectively "
            "unpenalized). Compare with the ablation result above."
        )
    if upper:
        out.append(
            f"λ selected at the upper grid edge for {upper} of {n} stats: the style terms are "
            "shrunk as far as the grid allows."
        )
    return " ".join(out) or None


def _paired_z(diff: np.ndarray, se: np.ndarray) -> np.ndarray:
    """diff / se, except that a zero se gives +inf when diff > 0 and 0 when diff == 0.

    A zero paired SE off the best row means every fold agrees on the difference: a positive
    difference is then rejected with certainty, and a zero difference is a tie.
    """
    safe = np.where(se > 0, se, 1.0)
    return np.where(se > 0, diff / safe, np.where(diff > 0, np.inf, 0.0))


def cv_diagnostics(cv: pd.DataFrame) -> pd.DataFrame:
    """Per-stat reading of one tier's paired CV tables (``factor_cv.parquet`` rows of one tier).

    Columns: stat; k, n_grid (the chosen lambda is the k-th of n_grid); upper_rejected_from (the
    smallest lambda above the best with paired z = diff / se >= ``CV_Z``, NaN for none);
    lower_flat (every lambda below the best has z < ``CV_Z``; True when the best is the smallest
    lambda); top_rejected (the largest lambda has z >= ``CV_Z``); n_excluded_zero (held-out rows
    excluded for fold-zero players, summed over folds; identical on every row of a table).
    """
    rows = []
    for stat, g in cv.groupby("stat", sort=False):
        g = g.sort_values("lam")
        lam = g["lam"].to_numpy()
        best = int(np.argmin(g["mean_dev"].to_numpy()))
        z = _paired_z(g["diff_vs_best"].to_numpy(), g["se_diff_vs_best"].to_numpy())
        above = np.flatnonzero(z[best + 1 :] >= CV_Z)
        rows.append(
            {
                "stat": stat,
                "k": best + 1,
                "n_grid": len(g),
                "upper_rejected_from": float(lam[best + 1 + above[0]]) if above.size else np.nan,
                "lower_flat": bool((z[:best] < CV_Z).all()),
                "top_rejected": bool(z[-1] >= CV_Z),
                "n_excluded_zero": int(g["n_excluded_zero"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def cv_sentence(diag: pd.DataFrame) -> str:
    """The computed sentence on what the paired CV curves identify, for one tier."""
    m = len(diag)
    n, k = int(diag["lower_flat"].sum()), int(diag["top_rejected"].sum())
    head = (
        f"For {n} of {m} stats CV cannot distinguish the chosen λ from the smallest grid value "
        f"(paired z < 2 below the best); the largest grid value is rejected (paired z ≥ 2) for "
        f"{k} of {m}."
    )
    if 2 * n >= m and 2 * k >= m:
        return (
            f"{head} λ is identified from above: strong shrinkage is rejected, "
            "near-unpenalized fits are not."
        )
    need = math.ceil(m / 2)
    return (
        f"{head} The 'identified from above' reading needs both counts to be at least {need}; "
        "it is not stated here."
    )


# ------------------------------------------------------------------ report: sections


def _by_predictor(frame: pd.DataFrame) -> dict[str, dict[Any, Any]]:
    return {str(r["predictor"]): r for r in frame.to_dict("records")}


def _ci(lo: object, hi: object, spec: str = ".2f") -> str:
    return f"[{_fmt(lo, spec)}, {_fmt(hi, spec)}]"


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {item}" for item in items)


def _read(out: Path, name: str) -> pd.DataFrame:
    return pd.read_parquet(out / name)


def _fit_table(per_stat: Mapping[str, Mapping[str, Any]], diag: pd.DataFrame) -> str:
    by_stat = diag.set_index("stat")
    rows = []
    for stat, v in per_stat.items():
        d = by_stat.loc[stat]
        upper = d["upper_rejected_from"]
        excl = ", ".join(f"{k} {n}" for k, n in v["n_excluded"].items() if n)
        rows.append(
            [
                stat,
                v["side"],
                v["n_units"],
                f"{v['lam']:.4g}",
                v["lam_edge"] or "interior",
                f"{d['k']} of {d['n_grid']}",
                "none" if np.isnan(upper) else f"{upper:.4g}",
                "yes" if d["lower_flat"] else "no",
                _fmt(v["pearson_phi"], ".2f"),
                v["cv_nonconverged_at_best"],
                d["n_excluded_zero"],
                v["n_boot_failed"],
                excl or "none",
                v["n_all_zero"],
            ]  # fmt: skip
        )
    return _md_table(
        ["stat", "side", "units", "λ", "edge", "λ index", "upper rejected from", "lower flat",
         "φ", "CV non-converged at best λ", "Σ n_excluded_zero", "bootstrap failed",
         "units excluded (by reason)", "all-zero players"],
        rows,
    )  # fmt: skip


def _main_term_table(table: pd.DataFrame, tier: str) -> str:
    """Main terms with per-SD factors and intervals; "excl. 1" follows the per-SD interval."""
    sel = table[(table["system_tier"] == tier) & table["main_term"]]
    rows = []
    for r in sel.to_dict("records"):
        flags = [f"fewer than {MIN_MOVERS} movers"] if r["flagged"] else []
        if r["w_at_plus1_lo"] > 1 or r["w_at_plus1_hi"] < 1:
            flags.append("excl. 1")
        rows.append(
            [
                r["stat"],
                f"R{r['r']}",
                f"axis {r['j']}",
                _fmt(r["axis_sd"]),
                f"{_fmt(r['w_at_minus1'])} {_ci(r['w_at_minus1_lo'], r['w_at_minus1_hi'], '.3f')}",
                f"{_fmt(r['w_at_plus1'])} {_ci(r['w_at_plus1_lo'], r['w_at_plus1_hi'], '.3f')}",
                r["n_movers"],
                "; ".join(flags),
            ]  # fmt: skip
        )
    return _md_table(
        ["stat", "role", "axis", "axis SD", "w at -1 SD", "w at +1 SD", "n_movers", "flags"], rows
    )


def axis_sd_sentence(ident: pd.DataFrame, tier: str) -> str:
    """Caption naming the per-SD unit and printing each axis's training SD, by side."""
    sel = ident[ident["system_tier"] == tier].drop_duplicates(["side", "j"])
    sides = []
    for side in ("O", "D"):
        axes = sel[sel["side"] == side].sort_values("j")
        if len(axes):
            listed = ", ".join(
                f"axis {r['j']} {_fmt(r['axis_sd'])}" for r in axes.to_dict("records")
            )
            sides.append(f"{side}: {listed}")
    return (
        "Factors are per SD of the axis (training SD over system units). System units are the "
        "team-seasons of the fit's training seasons; Phase 2 axes are raw PCA scores, so one "
        f"axis unit is not one SD. Axis SDs: {'; '.join(sides)}."
    )


def _ident_table(ident: pd.DataFrame, tier: str) -> str:
    sel = ident[ident["system_tier"] == tier]
    rows = [
        [
            r["side"],
            f"R{r['r']}",
            f"axis {r['j']}",
            r["n_movers"],
            _fmt(r["axis_sd"]),
            _fmt(r["axis_shift_raw"]),
            _fmt(r["axis_shift_sd"]),
            _fmt(r["exposure_mass"]),
            "FLAGGED" if r["flagged"] else "",
        ]  # fmt: skip
        for r in sel.to_dict("records")
    ]
    return _md_table(
        ["side", "role", "axis", "n_movers", "axis SD", "axis shift (axis units)",
         "axis shift (SD units)", "exposure mass", f"< {MIN_MOVERS}"],
        rows,
    )  # fmt: skip


def _validation_table(val: pd.DataFrame) -> str:
    rows = []
    for (stat, season), g in val.groupby(["stat", "target_season"], sort=False):
        by = _by_predictor(g)

        def d(name: str, by: dict[str, dict[Any, Any]] = by) -> str:
            diff = _fmt_diff(by[name]["dev_diff_vs_model"])
            return f"{diff} ({_fmt_diff(by[name]['se_dev_diff'])})"

        rows.append(
            [
                stat,
                season,
                int(by["model"]["n"]),
                int(by["model"]["n_players"]),
                _fmt(by["model"]["mean_dev"]),
                d("B1"),
                d("B2"),
                d("ablation"),
                *(_fmt(by[p]["rmse"]) for p in ("model", "B1", "B2", "ablation")),
            ]  # fmt: skip
        )
    return _md_table(
        ["stat", "target", "n units", "n players", "model mean dev",
         "B1 − model dev (clustered SE)", "B2 − model dev (clustered SE)",
         "ablation − model dev (clustered SE)", "RMSE model", "RMSE B1",
         "RMSE B2", "RMSE ablation"],
        rows,
    )  # fmt: skip


def _factors_section(s: Mapping[str, Any], out: Path) -> str:
    if "factors" not in s["parts"]:
        return "## 1. System factors (box)\n\nNot run in this invocation."
    f = s["parts"]["factors"]
    val, table, ident = (
        _read(out, "factor_validation.parquet"),
        _read(out, "factor_table.parquet"),
        _read(out, "identification.parquet"),
    )
    agree = _read(out, "factor_tier_agreement.parquet")
    diag = cv_diagnostics(_read(out, "factor_cv.parquet").query("system_tier == 'box'"))
    v = f["validation"]
    edge = lam_edge_sentence(f["per_stat"])
    movers = v["mover_counts"]
    source_rows = [
        [stat, *(c.get(k, 0) for k in ("coach_segment", "team_fallback"))]
        for stat, c in v["system_source"].items()
    ]
    excl_keys = sorted({x for e in v["exclusions"].values() for x in e})
    excl_rows = [[stat, *(c.get(k, 0) for k in excl_keys)] for stat, c in v["exclusions"].items()]
    parts = [
        "## 1. System factors (box)",
        factor_verdict(val),
        gain_source_sentence(_read(out, "factor_validation_units.parquet")),
        rmse_sentence(val),
        target_verdict_line(val),
        f"Tiers: {', '.join(f['tiers'])}. Training seasons {f['train_seasons'][0]} to "
        f"{f['train_seasons'][-1]}; held-out movers in {', '.join(TARGETS)}; B = {f['B']}; "
        f"possession coefficient c = {_fmt(f['possession_coef'])}.",
        axis_source_sentence(f),
        *([edge] if edge else []),
        "SEs are clustered by player: a player's stats and seasons are correlated.",
        tier_agreement_sentence(agree),
        "### Main terms\n\n"
        "Roles covering at least 80% of training exposure, "
        + ("with 95% player-cluster bootstrap intervals" if f["B"] else "B = 0: no intervals")
        + f"; terms with fewer than {MIN_MOVERS} movers are flagged (a reporting "
        'threshold only). "excl. 1" marks a term whose '
        + _EXCL_ONE
        + "\n\n"
        + axis_sd_sentence(ident, "box")
        + "\n\n"
        + _main_term_table(table, "box"),
        "### Identification\n\n" + _ident_table(ident, "box"),
        "### Per-stat fit diagnostics\n\n"
        + _fit_table(f["per_stat"], diag)
        + "\n\n"
        + cv_sentence(diag),
        "### Held-out validation\n\nDifferences are baseline minus model mean Poisson deviance per "
        "unit (positive favours the model), with the player-clustered paired SE; RMSE is per 100 "
        "possessions.\n\n" + _validation_table(val),
        "### Movers and system source\n\n"
        + _bullets(
            [
                f"Mover units scored: {movers['n_movers']} "
                f"({', '.join(f'{k}: {n}' for k, n in sorted(movers['by_season'].items()))}); "
                f"target units {movers.get('n_target_units', 'n/a')}, without a training unit "
                f"{movers.get('n_no_train_unit', 'n/a')}, non-movers "
                f"{movers.get('n_non_movers', 'n/a')}, unknown coach "
                f"{movers.get('n_unknown_coach', 'n/a')}.",
                f"Team-seasons with no coach information (cannot create movers): "
                f"{f['n_team_seasons_no_coach']}.",
            ]
        )
        + "\n\n"
        + _md_table(["stat", "coach segment", "team fallback"], source_rows)
        + "\n\nMover units excluded before scoring, by reason:\n\n"
        + _md_table(["stat", *excl_keys], excl_rows),
    ]
    return "\n\n".join(parts)


def _sensitivity_section(s: Mapping[str, Any], out: Path) -> str:
    head = "## 2. System factors (full-tier sensitivity)"
    if "factors" not in s["parts"]:
        return f"{head}\n\nNot run in this invocation."
    f = s["parts"]["factors"]
    table, ident = _read(out, "factor_table.parquet"), _read(out, "identification.parquet")
    agree = _read(out, "factor_tier_agreement.parquet")
    diag = cv_diagnostics(_read(out, "factor_cv.parquet").query("system_tier == 'full'"))
    return "\n\n".join(
        [
            head,
            f"Tiers: {', '.join(f['sensitivity_tiers'])}. Training seasons "
            f"{f['sensitivity_train_seasons'][0]} to {f['sensitivity_train_seasons'][-1]}. "
            "Factor table and identification only, with no held-out validation: the main box "
            "fit above is the pre-specified validated model, and this one only shows whether "
            "the richer style axes change the picture.",
            "`three_contest_share` duplicates `opp_fg3a_share` (r = 0.99998) in the D/full "
            "axes, so 3PA share is counted twice there (Phase 2 final review M6).",
            "### Box versus full multipliers\n\nCorrelation, over the training units in both "
            "tiers' designs, of the unit system multiplier (the sum of the style terms, on the "
            "log scale) from the box fit and from the full fit.\n\n"
            + _md_table(
                ["stat", "side", "n units", "r", "SD box", "SD full"],
                [
                    [
                        r["stat"],
                        r["side"],
                        r["n_units"],
                        _fmt(r["r"], ".2f"),
                        _fmt(r["sd_box"]),
                        _fmt(r["sd_full"]),
                    ]
                    for r in agree.to_dict("records")
                ],
            )  # fmt: skip
            + "\n\n"
            + tier_agreement_sentence(agree),
            '### Main terms\n\n"excl. 1" marks a term whose '
            + _EXCL_ONE
            + "\n\n"
            + axis_sd_sentence(ident, "full")
            + "\n\n"
            + _main_term_table(table, "full"),
            "### Identification\n\n" + _ident_table(ident, "full"),
            "### Per-stat fit diagnostics\n\n"
            + _fit_table(f["sensitivity_per_stat"], diag)
            + "\n\n"
            + cv_sentence(diag),
        ]
    )


def _curve_column(curve: UsageCurve) -> list[str]:
    slope = curve.slope_at(curve.anchor_usg) * _USAGE_POINT
    band = curve.band
    lo, hi = band["slope_lo"] * _USAGE_POINT, band["slope_hi"] * _USAGE_POINT
    return [
        f"{curve.train_seasons[0]} to {curve.train_seasons[-1]}",
        f"{curve.n_rows} / {curve.n_players}",
        curve.basis,
        f"{_fmt(curve.anchor_usg, '.3f')}",
        f"{slope:.4f} [{lo:.4f}, {hi:.4f}]",
        f"{band['slope_median'] * _USAGE_POINT:.4f}",
        ", ".join(f"{b} {band['basis_freq'][b]:.2f}" for b in BASES),
    ]


def _usage_section(s: Mapping[str, Any], out: Path, models: Path) -> str:
    head = "## 3. Usage curve"
    if "usage" not in s["parts"]:
        return f"{head}\n\nNot run in this invocation."
    u = s["parts"]["usage"]
    curve = UsageCurve.load(models / "usage_curve.json")
    sens = UsageCurve.load(models / "usage_curve_2007.json")
    band = curve.band
    anchor = curve.anchor_usg
    per_basis = [
        [b, f"{band['slope_by_basis'][b] * _USAGE_POINT:.4f}", _fmt(curve.cv_mse[b], ".2e"),
         _fmt(curve.cv_mse[b] - curve.cv_mse[curve.basis], ".2e"), _fmt(curve.cv_diff_se[b], ".2e")]
        for b in BASES
    ]  # fmt: skip
    deciles = [i for i, q in enumerate(GRID_QUANTILES) if abs(q * 10 - round(q * 10)) < 1e-9]
    grid = np.asarray(band["grid"])
    g = curve.predict(grid)
    decile_rows = [
        [f"{GRID_QUANTILES[i]:.0%}", _fmt(grid[i], ".3f"), _fmt(g[i], ".4f"),
         _ci(band["g_lo"][i], band["g_hi"][i], ".4f")]
        for i in deciles
    ]  # fmt: skip
    labels = ["train seasons", "rows / players", "CV-chosen basis", "anchor usage (median)",
              "slope at anchor per usage point [95% band]", "bootstrap median slope",
              "basis frequency in bootstrap"]  # fmt: skip
    side = [
        [lab, a, b]
        for lab, a, b in zip(labels, _curve_column(curve), _curve_column(sens), strict=True)
    ]
    val = {r["model"]: r for r in _read(out, "usage_validation.parquet").to_dict("records")}
    diff = val["difference"]
    names = {"usage_curve": "usage curve", "carry_over": "carry over"}
    val_rows = [
        [label, _fmt(val[key]["rmse"], ".5f"), int(val[key]["n"]), ""]
        for key, label in names.items()
    ]
    val_rows.append(
        [
            "carry over − curve (positive favours the curve)",
            _fmt(diff["rmse"], ".5f"),
            int(diff["n"]),
            _fmt(diff["se"], ".5f"),
        ]  # fmt: skip
    )
    pair = u["validation_pair"]
    return "\n\n".join(
        [
            head,
            usage_verdict(_read(out, "usage_validation.parquet")),
            f"Tiers: {', '.join(u['tiers'])}. k (free-throw trips per FTA, fitted on play-by-play "
            f"{u['k_seasons'][0]} to {u['k_seasons'][1]}) = {_fmt(u['k'], '.4f')}; B = {u['B']}.",
            f"Headline: basis **{curve.basis}** (CV argmin). Slope at the anchor usage "
            f"{_fmt(anchor, '.3f')} is {curve.slope_at(anchor) * _USAGE_POINT:.4f} efficiency per "
            f"usage point, 95% band [{band['slope_lo'] * _USAGE_POINT:.4f}, "
            f"{band['slope_hi'] * _USAGE_POINT:.4f}]. Bootstrap median slope "
            f"{band['slope_median'] * _USAGE_POINT:.4f}; the basis chosen in bootstrap draws: "
            + ", ".join(f"{b} {band['basis_freq'][b]:.2f}" for b in BASES)
            + ".",
            "### Per-basis slopes\n\nEach basis fitted on all training rows; the MSE difference "
            "is from the chosen basis, with the paired SE over CV folds.\n\n"
            + _md_table(
                ["basis", "slope per usage point", "CV MSE", "MSE − chosen", "paired SE"], per_basis
            ),
            usage_range_sentence(band["slope_by_basis"]),
            usage_basis_sentence(curve.cv_mse, curve.cv_diff_se, curve.basis),
            "### Band at usage deciles\n\n"
            + _md_table(["usage quantile", "usage", "g (anchored)", "95% band of g"], decile_rows)
            + "\n\n"
            + usage_band_zero_sentence(
                GRID_QUANTILES, band["grid"], band["g_lo"], band["g_hi"], anchor
            ),
            f"### Headline beside the {sens.train_seasons[0]}+ sensitivity fit\n\n"
            + _md_table(["", "headline", "sensitivity"], side),
            f"### Validation: {pair[0]} to {pair[1]}\n\nThe model predicts the change in "
            "efficiency from the change in usage; the baseline carries efficiency over. RMSE "
            "is weighted by target-season attempts; the SE is paired.\n\n"
            + _md_table(["predictor", "RMSE", "n", "SE"], val_rows),
            "Caveats: the usage-efficiency relationship is endogenous (coaches give usage to hot "
            "shooters), so the curve is descriptive within a player, not causal. k is fitted once "
            f"over {u['k_seasons'][0]} to {u['k_seasons'][1]} and applied to every season.",
        ]
    )


def _stint_coverage(check: Mapping[Hashable, Any]) -> str:
    """Games with stints over played games, as "n/N (share)"; n/a for a season with no stints."""
    n, total = check["n_games"], check["n_log_games"]
    if not np.isfinite(n) or not total:
        return "n/a"
    return f"{int(n)}/{int(total)} ({n / total:.1%})"


def _rapm_rows(table: pd.DataFrame, intervals: bool) -> list[list[object]]:
    rows: list[list[object]] = []
    for r in table.to_dict("records"):
        poss = (r["poss_o"] + r["poss_d"]) / 2
        base = [r["player_id"], _fmt(r["o_rapm"], ".2f"), _fmt(r["d_rapm"], ".2f"),
                _fmt(r["net_rapm"], ".2f")]  # fmt: skip
        extra = (
            [_ci(r["net_lo"], r["net_hi"]), _ci(r["o_lo"], r["o_hi"]), _ci(r["d_lo"], r["d_hi"])]
            if intervals
            else []
        )
        rows.append([*base, *extra, f"{poss:.0f}", "low-info" if r["low_info"] else ""])
    return rows


def _top_bottom(table: pd.DataFrame, intervals: bool) -> str:
    headers = ["player_id", "O", "D", "net"]
    if intervals:
        headers += ["net 95%", "O 95%", "D 95%"]
    headers += ["possessions", "flag"]
    top = _md_table(headers, _rapm_rows(table.nlargest(_TOP, "net_rapm"), intervals))
    bottom = _md_table(headers, _rapm_rows(table.nsmallest(_TOP, "net_rapm"), intervals))
    return f"Top {_TOP} by net:\n\n{top}\n\nBottom {_TOP} by net:\n\n{bottom}"


def _rapm_section(s: Mapping[str, Any], out: Path, models: Path) -> str:
    head = "## 4. RAPM"
    if "rapm" not in s["parts"]:
        return f"{head}\n\nNot run in this invocation."
    r = s["parts"]["rapm"]
    checks = _read(out, "stint_checks.parquet")
    skipped = _read(out, "stint_skipped.parquet")
    listed = _read(out, "stint_unavailable.parquet")
    val = _read(out, "rapm_validation.parquet") if r["validation"] != _PENDING else None
    pending, partial = r["pending_seasons"], r["partial_seasons"]
    usable = [c for c in r["seasons"] if c not in pending and c not in partial]
    partial_text = ", ".join(f"{k} ({n}/{N} games)" for k, (n, N) in partial.items()) or "none"
    parts = [
        head,
        rapm_verdict(val, r["validation_note"]),
        f"Tiers: {', '.join(r['tiers'])}. Seasons with stints: {', '.join(usable) or 'none'}. "
        f"**Pending data** (no rotation rows yet): {', '.join(pending) or 'none'}. "
        f"**Partial** (stint coverage below 100% of the game log, so not cached, fitted or "
        f"validated; a stale cache file is ignored until rebuilt with --rebuild-stints): "
        f"{partial_text}. "
        f"Low-information means under {LOW_INFO_POSS:.0f} possessions (a reporting label); "
        "player ids only, names are not joined.",
    ]
    if val is not None:
        v = r["validation"]
        fallback = int(_by_predictor(val)["model"]["n_season_fallback"])
        parts.append(
            f"### Validation: {v['season']}\n\nStint margin per 100, weighted by possessions; "
            f"B1 is the training mean margin, B2 adds each team's {v['previous_net_season']} net "
            "rating. `rmse_diff` is baseline minus model RMSE (positive favours RAPM). "
            f"{fallback} of the model's {_by_predictor(val)['model']['n_stints']} held-out "
            "stints use the latest training season's level and home terms, because the "
            "held-out season has none of its own. "
            + home_term_sentence(json.loads((models / "rapm_pooled.json").read_text())["home"])
            + " The SE is clustered by game (`se_diff`; `se_diff_iid` treats stints as "
            "independent). Per stint, d is the baseline's squared error minus the model's, "
            "weighted by p-bar like the RMSE; the SE is that weighted mean's CR1 SE, then the "
            "delta method for the RMSE.\n\n"
            + _md_table(
                list(val.columns),
                [
                    [_fmt(x, ".4g") if isinstance(x, float) else x for x in row]
                    for row in val.to_numpy(dtype=object).tolist()
                ],
            )
        )
    if r["pooled"] is not None:
        pooled = _read(out, "rapm_pooled.parquet")
        meta = json.loads((models / "rapm_pooled.json").read_text())
        level_rows = [[ss, _fmt(meta["level"][ss]), _fmt(meta["home"][ss])] for ss in meta["level"]]
        parts += [
            "### Pooled fit\n\n"
            + _bullets(
                [
                    f"Seasons: {', '.join(r['pooled']['seasons'])}; B = {r['B']}.",
                    f"λ = {meta['lam']:.4g} ({meta['lam_edge'] or 'interior of the grid'}).",
                    f"Rows {meta['n_rows']}; dropped for zero possessions: "
                    f"{meta['n_dropped_zero_poss']} "
                    f"rows, {meta['pts_dropped_zero_poss']} points.",
                ]
            )
            + "\n\n"
            + "A season's level is the prediction for a lineup whose player effects are all 0, "
            "not the league offensive rating.\n\n"
            + _md_table(["season", "level", "home offence"], level_rows)
            + "\n\n"
            + _top_bottom(pooled, True),
            "Bootstrap intervals are percentile intervals of the shrunken estimator. In synthetic "
            "tests they covered about 93% at nominal 95% (B=100), so they are slightly narrow. "
            "They describe the spread of the shrunken estimate, not uncertainty about a "
            "player's true effect, and so say least about the players seen least.",
            interval_width_sentence(pooled, r["B"]),
        ]
    for season in r["fitted_seasons"]:
        meta = json.loads((models / f"rapm_{season}.json").read_text())
        failed = r["draw_failures"][season]
        parts.append(
            f"### {season}\n\nλ = {meta['lam']:.4g} ({meta['lam_edge'] or 'interior'}); rows "
            f"{meta['n_rows']}; dropped for zero possessions {meta['n_dropped_zero_poss']} rows, "
            f"{meta['pts_dropped_zero_poss']} points. "
            f"{failed['n_below_B']} of {failed['n_players']} players have fewer than "
            f"B = {meta['B']} bootstrap draws and "
            f"{_plural(failed['n_zero'], 'has', 'have')} none.\n\n"
            + _top_bottom(_read(out, f"rapm_{season}.parquet"), True)
        )
    check_rows = [
        [
            c["season"],
            c["status"],
            f"{c['n_covered_games']}/{c['n_log_games']} ({c['coverage']:.1%}"
            + (f"; {c['n_unavailable']} unavailable at source)" if c["n_unavailable"] else ")"),
            _stint_coverage(c),
            *(
                _fmt(c[k], ".0f")
                for k in (
                    "n_games",
                    "n_skipped_games",
                    "n_points_mismatch",
                    "n_points_unmatched",
                    "n_ft_undetermined",
                )
            ),
            *(
                _fmt(c[k], ".2f")
                for k in ("poss_diff_mean", "poss_abs_diff_median", "poss_abs_diff_p95")
            ),
        ]  # fmt: skip
        for c in checks.to_dict("records")
    ]
    total = int(checks["n_points_mismatch"].sum())
    with_stints = checks[checks["n_games"].notna()]
    n_none = int((with_stints["n_log_games"] - with_stints["n_games"]).sum())
    parts.append(
        "### Stint checks\n\nStint points (kept plus excluded) must equal the game-log final "
        f"score for every game: **{total} mismatching games** in total (the gate is 0). "
        "Rotation coverage counts a game as covered when it has rotation rows or a recorded "
        "skip; stint coverage is the games that have stints. Across the seasons with stints, "
        f"{n_none} of {int(with_stints['n_log_games'].sum())} played games are games without "
        "stints (skipped by the builder; games unavailable at source are not in the "
        "denominator). "
        "Possession difference is stint possessions minus the M1 formula per team-game "
        "(a diagnostic, not a threshold).\n\n"
        + _md_table(
            [
                "season",
                "status",
                "rotation coverage (covered/log games)",
                "games with stints / played games",
                "games",
                "skipped games",
                "points mismatches",
                "unmatched",
                "undetermined free throws",
                "mean diff",
                "median abs diff",
                "p95 abs diff",
            ],
            check_rows,
        )  # fmt: skip
    )
    if not skipped.empty:
        note = skip_reason_note(skipped)
        parts.append(
            "Skipped games by reason:\n\n"
            + _md_table(["season", "reason", "games"], skipped.to_numpy(dtype=object).tolist())
            + (f"\n\n{note}" if note else "")
        )
    if not listed.empty:
        lines = [
            f"{r['season']!s} {r['game_id']!s}: {r['evidence']!s}"
            for r in listed[listed["status"] == "excluded"].to_dict("records")
        ]
        for season, g in listed[listed["status"] == "ignored"].groupby("season"):
            lines.append(
                f"{season!s}: {len(g)} listing ignored (not a played game this season): "
                + ", ".join(map(str, g["game_id"]))
            )
        parts.append(
            "Rotation unavailable at source (removed from the coverage denominator, not counted "
            "as covered):\n\n" + _bullets(lines)
        )
    return "\n\n".join(parts)


def _notes_section(s: Mapping[str, Any]) -> str:
    return "## 5. Method notes and disclosures\n\n" + _bullets(
        [
            "**System-factor intervals.** In synthetic tests (50 worlds) the 95% percentile "
            "bootstrap interval covered 92.3% of planted terms at B=200; bootstrap SD matched "
            "the Monte Carlo SD (ratio 1.00); shrinkage bias was about 0.17 SD. Calibration on "
            "real data structure is not tested.",
            "**λ grid.** (median_j I_j / 2) × 10^k for k = −3, −2.5, …, 2, where I_j is "
            "the within-player Fisher information of style term j at the player-rate start; the "
            "shrink factor I/(I+2λ) spans about 0.999 to 0.0099.",
            "**Fold-zero players.** In each CV fold, a player whose training rows all have a "
            "zero count has an infinite-negative effect; those training rows are dropped (exact "
            "in the limit) and the player's held-out rows are excluded and counted "
            "(n_excluded_zero).",
            "**All-zero players.** Players whose stat is 0 in every unit are excluded. This is "
            "the exact limiting MLE, not a filter. The count per stat is in the per-stat "
            "diagnostics tables.",
            "**Covariance drift (Phase 2 finding).** Phase 2 found a covariance drift in 2024-26 "
            "along a fg3a_share / fta_per_fga direction that sits outside the box O axes. "
            "Held-out factor validation for fg3a and fta may be affected.",
            "**Ageing.** Linear age is not in the GLM or the usage curve, because of the "
            "age–period–cohort identity. Only the curvature a₂·age² is fitted: linear age is "
            "absorbed by the player and season effects. Age is the LeagueDash in-season age from "
            "1996-97 and the season start year minus the birth year before, so the definition "
            "shifts at 1996-97.",
            "**Own-contribution feedback.** In training, each unit's own team-season style axes "
            "include the player's own counting stats (the box style features are team totals of "
            "the modelled stats), so a style β mixes the system's effect on the player with the "
            "player's effect on the system. Validation predicts from prior-season (coach or team) "
            "axes, which never contain the player's target-season stats. A leave-player-out or "
            "coach-prior-axis sensitivity fit is a Phase 4 follow-up, and the style β should not "
            "feed Phase 4 until it runs.",
            "**Per-SD factors.** Phase 2 axes are raw PCA scores, so exp(β) is the factor per "
            "unit of the axis. The report's factors are per SD of the axis: exp(±β·sd) with "
            "sd the SD (ddof 1) of the axis over the distinct training team-seasons of the "
            "fit; intervals map monotonically (w_lo^sd, w_hi^sd). The axis shift of movers is "
            "in the same SD units.",
            f"**RAPM reporting bins.** The interval-width bands (under {_POSS_BANDS[0]:.0f}, "
            f"{_POSS_BANDS[0]:.0f}–{_POSS_BANDS[1]:.0f}, {_POSS_BANDS[1]:.0f}–"
            f"{_POSS_BANDS[2]:.0f}, {_POSS_BANDS[2]:.0f}+ possessions) are reporting bins, not "
            "fitted quantities.",
            "**Verdict rule.** A verdict says 'ties' when the mean paired difference is within "
            "1.96 SE of zero (two-sided 95%); otherwise it says 'beats' or 'loses'. SEs of the "
            "factor validation are clustered by player (G/(G−1) small-sample factor); the "
            "independence SE is kept as se_dev_diff_iid in factor_validation.parquet. A stat "
            "wins 'on its own' when its clustered |z| is at least 1.96.",
            f"**Box and full-tier agreement.** The sentence says the tiers 'agree' for D stats "
            f"only if the smallest D-side r is at least {AGREE_R}, and 'do not agree' for O "
            f"stats only if the largest O-side r is below {AGREE_R}. {AGREE_R} is a reporting "
            "threshold, not a fitted quantity; otherwise the ranges are stated alone.",
            f"**Held-out seasons.** {', '.join(TARGETS)}. Nothing from them enters a fit, a CV "
            "or a bootstrap; they reach only the validation functions.",
        ]
    )


def render_report(outputs_dir: Path, models_dir: Path) -> str:
    """Render the Phase 3 report from the files in ``outputs_dir`` and ``models_dir``."""
    path = outputs_dir / SUMMARY_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the fit first (without --report-only)")
    s: dict[str, Any] = json.loads(path.read_text())
    ran = [p for p in PARTS if p in s["parts"]]
    header = [
        "# Phase 3 report: system factors, usage curve and RAPM",
        _bullets(
            [
                f"Held-out seasons: {', '.join(s['heldout_seasons'])}",
                *(
                    f"Part {p}: seed {v['seed']}, git commit {v['git_commit']}, created "
                    f"{v['created_at']}, {v['wall_seconds']} s wall time"
                    for p in ran
                    for v in [s["parts"][p]]
                ),
                *(f"Part {p}: not run" for p in PARTS if p not in ran),
            ]
        ),
    ]
    sections = [
        _factors_section(s, outputs_dir),
        _sensitivity_section(s, outputs_dir),
        _usage_section(s, outputs_dir, models_dir),
        _rapm_section(s, outputs_dir, models_dir),
        _notes_section(s),
    ]
    return "\n\n".join([*header, *sections]) + "\n"


# ------------------------------------------------------------------ CLI


def _csv(raw: str, allowed: Sequence[str], flag: str, parser: argparse.ArgumentParser) -> list[str]:
    items = [x.strip() for x in raw.split(",") if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad or not items:
        parser.error(f"{flag} must be a non-empty subset of {list(allowed)}")
    return items


def run_parts(args: argparse.Namespace, parts: Sequence[str], stats: Sequence[str]) -> None:
    """Run the named parts and merge their summaries into ``phase3_summary.json``."""
    unavailable = load_rotation_unavailable(args.rotation_unavailable)  # fail before any fit
    summary_path = args.outputs_dir / SUMMARY_FILE
    summary: dict[str, Any] = (
        json.loads(summary_path.read_text()) if summary_path.exists() else {"parts": {}}
    )
    commit = git_commit()
    summary["heldout_seasons"] = list(TARGETS)
    # Provenance is per part: a rerun of one part must not relabel the others.
    stamp = {
        "seed": args.seed,
        "git_commit": commit,
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    roles, systems, coef = _load_phase2(args.phase2_dir)
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        common: dict[str, Any] = dict(
            seed=args.seed, outputs_dir=args.outputs_dir, models_dir=args.models_dir, commit=commit
        )
        if "factors" in parts:
            inputs = load_factor_data(con, coef, first=EXPOSURE_FIRST, last=EXPOSURE_LAST)
            summary["parts"]["factors"] = stamp | run_factors(
                inputs,
                roles,
                systems,
                stats=stats,
                B=args.B_factors,
                coef=coef,
                axis_source=args.axis_source,
                **common,
            )
            _write_json(summary_path, summary)
        if "usage" in parts:
            summary["parts"]["usage"] = stamp | run_usage(con, B=args.B_usage, **common)
            _write_json(summary_path, summary)
        if "rapm" in parts:
            summary["parts"]["rapm"] = stamp | run_rapm(
                con,
                coef=coef,
                processed_dir=args.processed_dir,
                B=args.B_rapm,
                rebuild=args.rebuild_stints,
                unavailable=unavailable,
                **common,
            )
            _write_json(summary_path, summary)
    finally:
        con.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: fit (unless ``--report-only``), then write the report and print its path."""
    parser = argparse.ArgumentParser(prog="python -m simnba.phase3", description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument("--stats", default=",".join(COUNT_STATS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--rebuild-stints",
        action="store_true",
        help="rebuild stints from the database and overwrite any cached file",
    )
    parser.add_argument(
        "--rotation-unavailable",
        type=Path,
        default=DEFAULT_ROTATION_UNAVAILABLE,
        help="CSV (season, game_id, evidence) of played games whose rotation is empty at source",
    )
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--phase2-dir", type=Path, default=PHASE2_OUTPUTS_DIR)
    parser.add_argument("--db", type=Path, default=DUCKDB_PATH)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument(
        "--axis-source",
        choices=AXIS_SOURCES,
        default="own",
        help="style axes of the factor designs: the unit's own team-season, or prior-season",
    )
    parser.add_argument("--B-factors", type=int, default=200)
    parser.add_argument("--B-rapm", type=int, default=100)
    parser.add_argument("--B-usage", type=int, default=200)
    args = parser.parse_args(argv)
    parts = _csv(args.parts, PARTS, "--parts", parser)
    stats = _csv(args.stats, COUNT_STATS, "--stats", parser)
    if not args.report_only:
        run_parts(args, parts, stats)
    text = render_report(args.outputs_dir, args.models_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text)
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
