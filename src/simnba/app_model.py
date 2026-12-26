"""Model outputs for the Phase 6 app: player ratings (M1) and system-factor draws (M6).

Data tiers. Ratings: play-by-play and rotation stints from 1996-97. Factor draws: the box tier,
fitted on 1985-86 to 2023-24 exactly as Phase 3 did.

Ratings. The saved Phase 3 pooled RAPM is trained on 1996-97 to 2023-24, and ``fit_rapm`` refuses
later seasons on purpose. The app needs the same model trained through 2025-26 so that players who
arrived since are rated. ``fit_app_rapm`` therefore never calls ``fit_rapm``, and the held-out guard
in ``rapm.py`` is left as it is. The two held-out seasons enter here with the user's approval
(2026-12-22). These ratings are never used for an accuracy claim. Lambda is read from the saved fit
and is never tuned here.

Factor draws. The app's System fit page combines several betas, so it needs the bootstrap draws
that Phase 3 held only in memory. ``regenerate_factor_draws`` refits the box-tier models with the
same public functions and settings as Phase 3, and raises unless it reproduces the saved point
betas and percentile intervals.
"""

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.config import (
    DUCKDB_PATH,
    HELDOUT_SEASONS,
    PROCESSED_DIR,
    ROOT,
    SEED,
    TRAIN_LAST,
    season_start_year,
    season_str,
)
from simnba.exposure import COUNT_STATS
from simnba.phase3 import (
    EXPOSURE_FIRST,
    EXPOSURE_LAST,
    RAPM_FIRST,
    TIERS_FACTORS_BOX,
    TIERS_RAPM,
    FactorInputs,
    _load_phase2,
    load_factor_data,
)

# Private helpers of rapm.py: the app must use the same design, solver and penalty as Phase 3,
# and copying the maths would let the two drift apart. Only these three are imported.
from simnba.rapm import (
    LOW_INFO_POSS,
    RapmFit,
    _gram,
    _solve,
    _train_mean_margin,
    bootstrap_rapm_draws,
    rapm_design,
)
from simnba.report_util import git_commit
from simnba.system_factors import (
    FactorFit,
    build_design,
    factor_table,
    fit_system_factors,
    identification,
)

FloatArray = npt.NDArray[np.float64]

FACTOR_TIER = "box"
APP_USE = "app display only; not validated; never for accuracy claims"
LATEST_TRAIN_CHOICES = ("2023-24", "2025-26")
PARTS = ("ratings", "factors")
# Tolerances for proving the rebuilt fits equal the saved Phase 3 ones. Both are numerical
# round-off allowances, not modelling choices.
CHECK_TOLERANCE = 1e-8  # ratings against the saved pooled RAPM
FACTOR_TOLERANCE = 1e-6  # betas and interval endpoints against the saved factor fits
DEFAULT_PHASE2_DIR = ROOT / "outputs/phase2"
DEFAULT_PHASE3_MODELS_DIR = ROOT / "models/phase3"
DEFAULT_PHASE3_OUTPUTS_DIR = ROOT / "outputs/phase3"
DEFAULT_MODELS_DIR = ROOT / "models/app"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs/app"
_TABLE_COLUMNS = [
    "player_id",
    "o_rapm",
    "d_rapm",
    "net_rapm",
    "poss_o",
    "poss_d",
    "low_info",
]


@dataclass(frozen=True)
class AppRatings:
    """Player ratings at a fixed lambda over several seasons, with their bootstrap draws.

    ``table`` has the columns of ``RapmFit.table``. ``draws_o`` and ``draws_d`` are B x n_players
    with players in ``table`` order and defence positive = good. A player absent from a draw is
    NaN. ``level`` and ``home`` map each season to its offence-level and home-offence terms.
    """

    table: pd.DataFrame
    level: dict[str, float]
    home: dict[str, float]
    draws_o: FloatArray
    draws_d: FloatArray
    seasons: tuple[str, ...]
    lam: float
    seed: int
    n_games: int


@dataclass(frozen=True)
class StatDraws:
    """One stat's box-tier factor fit: ``terms[k]`` is (r, j), ``beta[k]`` its point estimate.

    ``draws[b, k]`` is the bootstrap draw of beta on the log scale, NaN where a replicate did not
    converge. The app takes exp() of these for the multiplier.
    """

    stat: str
    terms: list[tuple[int, int]]
    beta: FloatArray
    draws: FloatArray
    lam: float
    n_boot_failed: int


@dataclass(frozen=True)
class FactorDraws:
    """Rebuilt box-tier factor fits by stat, and the worst differences against the saved ones."""

    by_stat: dict[str, StatDraws]
    worst_beta_diff: float
    worst_interval_diff: float


def season_range(first: str, last: str) -> list[str]:
    """Every season from ``first`` to ``last`` inclusive, as "YYYY-YY" strings."""
    return [season_str(y) for y in range(season_start_year(first), season_start_year(last) + 1)]


def read_stints(processed_dir: Path, season: str) -> pd.DataFrame:
    """Stints of one season from the derived store. A missing file is an error, never skipped."""
    path = processed_dir / "derived" / "stints" / f"season={season}" / "data.parquet"
    if not path.exists():
        raise FileNotFoundError(f"stints for {season} not found at {path}")
    frame = pd.read_parquet(path)
    frame["season"] = season
    return frame


def _ratings_table(players: list[int], coef: FloatArray, exposure: FloatArray) -> pd.DataFrame:
    """Same columns and sign convention as the table ``fit_rapm`` builds."""
    p = len(players)
    table = pd.DataFrame(
        {
            "player_id": players,
            "o_rapm": coef[:p],
            "d_rapm": -coef[p : 2 * p],
            "poss_o": exposure[:p],
            "poss_d": exposure[p : 2 * p],
        }
    )
    table["net_rapm"] = table["o_rapm"] + table["d_rapm"]
    table["low_info"] = (table["poss_o"] + table["poss_d"]) / 2 < LOW_INFO_POSS
    return table[_TABLE_COLUMNS]


def fit_app_rapm(stints: pd.DataFrame, lam: float, *, B: int = 100, seed: int = SEED) -> AppRatings:
    """Ridge RAPM at the fixed ``lam`` on the seasons in ``stints``, with game-bootstrap draws.

    The model is the one ``fit_rapm`` fits (same design, solver and penalty). Lambda is not
    chosen here, so no grid edge applies. Raises ValueError for a lambda that is not positive and
    finite.
    """
    if not (np.isfinite(lam) and lam > 0):
        raise ValueError(f"lam must be a positive finite number, got {lam}")
    d = rapm_design(stints)
    xtwx, xtwy = _gram(d.x, d.y, d.w)
    coef = _solve(xtwx, xtwy, lam, d.n_penalised)
    p, n_s = len(d.players), len(d.seasons)
    exposure = np.asarray(d.x.T @ d.w).ravel()
    # The bootstrap reads only the table's player order and lam, so a RapmFit carries them.
    fit = RapmFit(
        table=_ratings_table(d.players, coef, exposure),
        level=dict(zip(d.seasons, (float(v) for v in coef[2 * p : 2 * p + n_s]), strict=True)),
        home=dict(zip(d.seasons, (float(v) for v in coef[2 * p + n_s :]), strict=True)),
        lam=lam,
        lam_at_edge=False,
        cv_table=pd.DataFrame(),
        seasons=d.seasons,
        seed=seed,
        n_rows=len(d.y),
        n_dropped_zero_poss=d.n_dropped_zero_poss,
        pts_dropped_zero_poss=d.pts_dropped_zero_poss,
        train_mean_margin=_train_mean_margin(stints),
    )
    draws_o, draws_d = bootstrap_rapm_draws(stints, fit, B=B, seed=seed)
    return AppRatings(
        table=fit.table,
        level=fit.level,
        home=fit.home,
        draws_o=draws_o,
        draws_d=draws_d,
        seasons=d.seasons,
        lam=lam,
        seed=seed,
        n_games=int(stints["game_id"].nunique()),
    )


def check_ratings_against_saved(table: pd.DataFrame, saved: pd.DataFrame) -> float:
    """Worst |difference| of o_rapm and d_rapm against the saved Phase 3 pooled RAPM.

    Raises ValueError if the players or their order differ, or if the worst difference is above
    ``CHECK_TOLERANCE``.
    """
    if [int(p) for p in saved["player_id"]] != [int(p) for p in table["player_id"]]:
        raise ValueError("refit differs from saved rapm_pooled: player sets or order differ")
    worst = max(
        _nan_aware_diff(saved[col].to_numpy(dtype="float64"), table[col].to_numpy(dtype="float64"))
        for col in ("o_rapm", "d_rapm")
    )
    if worst > CHECK_TOLERANCE:
        raise ValueError(f"refit differs from saved rapm_pooled: max abs diff {worst:.3g}")
    return worst


def _nan_aware_diff(a: FloatArray, b: FloatArray) -> float:
    """Largest |a - b|. NaN matches NaN; NaN against a number counts as infinitely wrong."""
    both_nan = np.isnan(a) & np.isnan(b)
    diff = np.where(both_nan, 0.0, np.abs(a - b))
    diff = np.where(np.isnan(diff), np.inf, diff)
    return float(diff.max()) if diff.size else 0.0


def check_factor_betas(
    point: Mapping[tuple[int, int], float], saved: Sequence[Mapping[str, Any]]
) -> float:
    """Worst |difference| of point betas against a saved model's ``beta`` list.

    Raises ValueError if the (role, axis) terms differ or the worst difference is above
    ``FACTOR_TOLERANCE``.
    """
    saved_map = {(int(row["r"]), int(row["j"])): float(row["beta"]) for row in saved}
    if saved_map.keys() != point.keys():
        raise ValueError("factor fit and saved model have different (role, axis) terms")
    keys = list(point)
    worst = _nan_aware_diff(
        np.array([point[k] for k in keys], dtype="float64"),
        np.array([saved_map[k] for k in keys], dtype="float64"),
    )
    if worst > FACTOR_TOLERANCE:
        raise ValueError(f"factor beta differs from saved model: max abs diff {worst:.3g}")
    return worst


def check_factor_intervals(table: pd.DataFrame, saved: pd.DataFrame) -> float:
    """Worst |difference| of the box-tier interval ends (w_lo, w_hi) against ``factor_table``.

    Raises ValueError if the (stat, role, axis) cells differ or an end is off by more than
    ``FACTOR_TOLERANCE``.
    """
    keys = ["stat", "r", "j"]
    mine = table.loc[table["system_tier"] == FACTOR_TIER, [*keys, "w_lo", "w_hi"]]
    theirs = saved.loc[saved["system_tier"] == FACTOR_TIER, [*keys, "w_lo", "w_hi"]]
    merged = mine.merge(theirs, on=keys, how="outer", suffixes=("", "_saved"), indicator=True)
    if not (merged["_merge"] == "both").all():
        raise ValueError("factor draws and saved factor_table cover different (stat, role, axis)")
    worst = 0.0
    for col in ("w_lo", "w_hi"):
        diff = _nan_aware_diff(
            merged[col].to_numpy(dtype="float64"),
            merged[f"{col}_saved"].to_numpy(dtype="float64"),
        )
        if diff > FACTOR_TOLERANCE:
            raise ValueError(f"factor interval {col} differs from saved factor_table: {diff:.3g}")
        worst = max(worst, diff)
    return worst


def regenerate_factor_draws(
    inputs: FactorInputs,
    roles: pd.DataFrame,
    systems: pd.DataFrame,
    *,
    stats: Sequence[str] = COUNT_STATS,
    B: int = 200,
    seed: int = SEED,
    phase3_models_dir: Path,
    phase3_outputs_dir: Path,
) -> FactorDraws:
    """Refit the box-tier factor models as Phase 3 did and check them against the saved ones.

    Training is 1985-86 to 2023-24, own axes, as in ``run_factors``. Raises ValueError (with the
    worst difference) if the point betas or the interval ends differ from the saved Phase 3 files.
    """
    train = season_range(EXPOSURE_FIRST, TRAIN_LAST)
    exposure = inputs.exposure[inputs.exposure["season"].isin(train)]
    fits: dict[str, FactorFit] = {}
    for stat in stats:
        design = build_design(exposure, inputs.ages, roles, systems, stat, system_tier=FACTOR_TIER)
        fits[stat] = fit_system_factors(design, seed=seed, B=B)
    ident = identification(exposure, roles, systems, train=train, system_tier=FACTOR_TIER)
    table = factor_table(list(fits.values()), ident)
    by_stat: dict[str, StatDraws] = {}
    worst_beta = 0.0
    for stat, fit in fits.items():
        point = fit.beta()
        saved = json.loads((phase3_models_dir / f"factors_{FACTOR_TIER}_{stat}.json").read_text())
        worst_beta = max(worst_beta, check_factor_betas(point, saved["beta"]))
        by_stat[stat] = StatDraws(
            stat=stat,
            terms=list(fit.design.terms),
            beta=np.array([point[t] for t in fit.design.terms], dtype="float64"),
            draws=fit.boot,
            lam=float(fit.lam),
            n_boot_failed=fit.n_boot_failed,
        )
    saved_table = pd.read_parquet(phase3_outputs_dir / "factor_table.parquet")
    worst_interval = check_factor_intervals(table, saved_table)
    return FactorDraws(by_stat, worst_beta, worst_interval)


def _write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True))


def _saved_lam(path: Path) -> float:
    saved = json.loads(path.read_text())
    if "lam" not in saved:
        raise ValueError(f"{path} has no lam; the app ratings need the saved Phase 3 lambda")
    return float(saved["lam"])


def _check_covers(full_fit: bool, train_last: str) -> str:
    """What the ratings check reproduces, worded for the fit that was actually written.

    The check refits 2023-24 only. That is the whole fit when ``train_last`` is 2023-24, and the
    fit to ``train_last`` is otherwise not checked.
    """
    if full_fit:
        return f"full fit to {train_last}, against the saved pooled RAPM"
    return (
        f"refit to {TRAIN_LAST} only, against the saved pooled RAPM; "
        f"the full fit to {train_last} is not checked"
    )


def run_ratings(
    *,
    processed_dir: Path,
    first: str,
    train_last: str,
    lam: float,
    B: int,
    seed: int,
    saved_pooled: Path,
    outputs_dir: Path,
    models_dir: Path,
    check: bool,
    commit: str,
) -> dict[str, Any]:
    """Fit the app ratings on ``first``..``train_last``, write them and return their metadata.

    With ``check``, the same design is also fitted to 2023-24 (B = 0) and must reproduce the saved
    pooled RAPM. Every season's stint file must exist; a missing one raises before any fit.
    """
    seasons = season_range(first, train_last)
    stints = pd.concat([read_stints(processed_dir, s) for s in seasons], ignore_index=True)
    app = fit_app_rapm(stints, lam, B=B, seed=seed)
    check_result: dict[str, Any] | None = None
    if check:
        check_seasons = [
            s for s in seasons if season_start_year(s) <= season_start_year(TRAIN_LAST)
        ]
        check_fit = fit_app_rapm(stints[stints["season"].isin(check_seasons)], lam, B=0, seed=seed)
        worst = check_ratings_against_saved(check_fit.table, pd.read_parquet(saved_pooled))
        check_result = {
            "reference": saved_pooled.name,
            "fit_seasons": check_seasons,
            "tolerance": CHECK_TOLERANCE,
            "worst_abs_diff": worst,
            "covers": _check_covers(check_seasons == seasons, train_last),
        }
    meta: dict[str, Any] = {
        "lam": lam,
        "seed": seed,
        "B": B,
        "train_seasons": seasons,
        "level": app.level,
        "home": app.home,
        "tiers": list(TIERS_RAPM),
        "git_commit": commit,
        "n_games": app.n_games,
        "n_players": len(app.table),
        "heldout_included": any(s in HELDOUT_SEASONS for s in seasons),
        "heldout_seasons_used": [s for s in seasons if s in HELDOUT_SEASONS],
        "use": APP_USE,
        "check": check_result,
    }
    outputs_dir.mkdir(parents=True, exist_ok=True)
    app.table.to_parquet(outputs_dir / "ratings.parquet", index=False)
    np.savez(
        outputs_dir / "draws.npz",
        players=np.asarray(app.table["player_id"], dtype="int64"),
        draws_o=app.draws_o,
        draws_d=app.draws_d,
    )
    _write_json(models_dir / "ratings.json", meta)
    return meta


def run_factors(
    inputs: FactorInputs,
    roles: pd.DataFrame,
    systems: pd.DataFrame,
    *,
    stats: Sequence[str],
    B: int,
    seed: int,
    phase3_models_dir: Path,
    phase3_outputs_dir: Path,
    outputs_dir: Path,
    models_dir: Path,
    commit: str,
) -> dict[str, Any]:
    """Write the box-tier factor draws (``factor_draws.npz``) and ``factors.json``."""
    draws = regenerate_factor_draws(
        inputs,
        roles,
        systems,
        stats=stats,
        B=B,
        seed=seed,
        phase3_models_dir=phase3_models_dir,
        phase3_outputs_dir=phase3_outputs_dir,
    )
    arrays: dict[str, Any] = {"stats": np.array(list(draws.by_stat))}
    for stat, sd in draws.by_stat.items():
        arrays[f"{stat}__terms"] = np.array(sd.terms, dtype="int64").reshape(-1, 2)
        arrays[f"{stat}__beta"] = sd.beta
        arrays[f"{stat}__draws"] = sd.draws
    outputs_dir.mkdir(parents=True, exist_ok=True)
    np.savez(outputs_dir / "factor_draws.npz", **arrays)
    meta: dict[str, Any] = {
        "seed": seed,
        "B": B,
        "train_seasons": season_range(EXPOSURE_FIRST, TRAIN_LAST),
        "tiers": list(TIERS_FACTORS_BOX),
        "axis_source": "own",
        "git_commit": commit,
        "stats": list(draws.by_stat),
        "lam": {stat: sd.lam for stat, sd in draws.by_stat.items()},
        "n_boot_failed": {stat: sd.n_boot_failed for stat, sd in draws.by_stat.items()},
        "check": {
            "reference": "outputs/phase3/factor_table.parquet and factors_box_<stat>.json",
            "tolerance": FACTOR_TOLERANCE,
            "worst_beta_diff": draws.worst_beta_diff,
            "worst_interval_diff": draws.worst_interval_diff,
        },
    }
    _write_json(models_dir / "factors.json", meta)
    return meta


def main(argv: Sequence[str] | None = None) -> int:
    """CLI: write the app ratings and/or the box-tier factor draws, and print the files written."""
    parser = argparse.ArgumentParser(prog="python -m simnba.app_model", description=__doc__)
    parser.add_argument("--parts", default=",".join(PARTS))
    parser.add_argument("--train-last", choices=LATEST_TRAIN_CHOICES, default="2025-26")
    parser.add_argument("--B", type=int, default=100)
    parser.add_argument("--B-factors", type=int, default=200)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--db", type=Path, default=DUCKDB_PATH)
    parser.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    parser.add_argument("--phase3-models-dir", type=Path, default=DEFAULT_PHASE3_MODELS_DIR)
    parser.add_argument("--phase3-outputs-dir", type=Path, default=DEFAULT_PHASE3_OUTPUTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    args = parser.parse_args(argv)
    parts = [p.strip() for p in args.parts.split(",")]
    unknown = [p for p in parts if p not in PARTS]
    if unknown:
        parser.error(f"--parts must be drawn from {PARTS}, got {unknown}")
    commit = git_commit()
    if "ratings" in parts:
        meta = run_ratings(
            processed_dir=args.processed_dir,
            first=RAPM_FIRST,
            train_last=args.train_last,
            lam=_saved_lam(args.phase3_models_dir / "rapm_pooled.json"),
            B=args.B,
            seed=args.seed,
            saved_pooled=args.phase3_outputs_dir / "rapm_pooled.parquet",
            outputs_dir=args.outputs_dir,
            models_dir=args.models_dir,
            check=args.check,
            commit=commit,
        )
        print(
            f"ratings: {meta['n_players']} players, {meta['n_games']} games, check={meta['check']}"
        )
    if "factors" in parts:
        roles, systems, coef = _load_phase2(args.phase2_dir)
        con = duckdb.connect(str(args.db), read_only=True)
        try:
            inputs = load_factor_data(con, coef, first=EXPOSURE_FIRST, last=EXPOSURE_LAST)
        finally:
            con.close()
        meta = run_factors(
            inputs,
            roles,
            systems,
            stats=COUNT_STATS,
            B=args.B_factors,
            seed=args.seed,
            phase3_models_dir=args.phase3_models_dir,
            phase3_outputs_dir=args.phase3_outputs_dir,
            outputs_dir=args.outputs_dir,
            models_dir=args.models_dir,
            commit=commit,
        )
        print(f"factors: {len(meta['stats'])} stats, check={meta['check']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
