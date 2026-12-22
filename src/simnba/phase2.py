"""Phase 2 runner and report: fit roles and systems, then render ``reports/generated/phase2.md``.

``python -m simnba.phase2`` loads the data, fits the role models (all three tiers) and the system
models (the tiers named by ``--system-tiers``), writes every output under ``outputs/phase2/`` and
renders the report from those files alone. ``--report-only`` skips the fit and re-renders
byte-identically: nothing in the report depends on the clock, the git state or the database
(``created_at`` and the commit are read from ``phase2_summary.json``). The identity assumes
the ``simnba.coaches`` module docstring is unchanged (the report quotes it).
Optional files (position cross-tab, early coverage, PBP unknown share, system changes) render only
if ``phase2_summary.json`` lists them as written by that run, so leftovers of an earlier run
cannot leak into the report.
``--refresh-pbp-unknown`` recomputes only the PBP unknown-share file (read-only) and re-renders.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import pandas as pd

from simnba import coaches as coaches_module
from simnba.coaches import (
    bref_segments,
    load_bref_coaches,
    load_coach_changes,
    reconcile_coaches,
)
from simnba.config import (
    DUCKDB_PATH,
    FIRST_SEASON,
    REFERENCE_DIR,
    REPORTS_GENERATED_DIR,
    ROOT,
    season_start_year,
    season_str,
)
from simnba.games import played_team_games
from simnba.pbp_features import ZONES, pbp_zone_counts
from simnba.player_features import Tier, player_features
from simnba.roles import FitConfig as RoleConfig
from simnba.roles import fit_roles
from simnba.roles import write_outputs as write_role_outputs
from simnba.systems import FitConfig as SystemConfig
from simnba.systems import fit_systems
from simnba.systems import write_outputs as write_system_outputs
from simnba.team_features import SYSTEM_TIER_FIRST_SEASON, Side, SystemTier, team_features

# Seasons are fixed by the plan before any fitting; held-out seasons never touch training.
TRAIN_SEASONS: tuple[str, ...] = tuple(season_str(y) for y in range(1979, 2024))
HELDOUT_SEASONS: tuple[str, ...] = ("2024-25", "2025-26")
ROLE_TIERS: tuple[Tier, ...] = ("box", "shots", "full")
ALL_SYSTEM_TIERS: tuple[SystemTier, ...] = ("box", "pbp", "full")
SIDES: tuple[Side, ...] = ("O", "D")
EARLY_SEASONS: tuple[str, ...] = tuple(season_str(y) for y in range(1979, 1987))
DEFAULT_DB = DUCKDB_PATH
DEFAULT_MODELS_DIR = ROOT / "models/phase2"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs/phase2"
DEFAULT_REPORT = REPORTS_GENERATED_DIR / "phase2.md"
DEFAULT_NAMES = REFERENCE_DIR / "cluster_names.csv"

SUMMARY_FILE = "phase2_summary.json"
PROBLEMS_FILE = "coach_problems.json"
XTAB_FILE = "roles_position_xtab.parquet"
COVERAGE_FILE = "early_coverage.parquet"
PBP_UNKNOWN_FILE = "pbp_unknown.parquet"
CHANGES_FILE = "system_changes.parquet"
TOP_CHANGES = 20  # rows of the system-change table shown per side and tier; the file has all

_ROSTER_VIEW = "raw_commonteamroster__commonteamroster"
_PBP_VIEW = "raw_playbyplayv3__playbyplay"
_GAMELOG_VIEW = "raw_leaguegamelog__t"
_UNKNOWN_POSITION = "(unknown)"
_NAMES_COLUMNS = ["model", "cluster", "name", "confidence", "evidence"]

# Substrings that identify each problem kind in ``coaches.reconcile_coaches`` messages.
_PROBLEM_KINDS: tuple[str, ...] = (
    "BR-only change",
    "CSV change not in BR",
    "orphan CSV row",
    "non-contiguous stint",
    "count mismatch",
    "W-L mismatch",
    "no game-log games",
    "lack game-log W/L",
)
_BR_ONLY = _PROBLEM_KINDS[0]

Names = Mapping[tuple[str, int], tuple[str, str]]


# ------------------------------------------------------------------ data helpers (fit time)


def git_commit() -> str:
    """HEAD commit of the repository this module lives in, or ``unknown``."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


def roster_positions(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Roster rows (season, player_id, position) of ``seasons``; a traded player has several."""
    return con.execute(
        f"SELECT season, player_id, position FROM {_ROSTER_VIEW} "
        "WHERE season = any(?) ORDER BY season, player_id",
        [list(seasons)],
    ).df()


def position_xtab(positions: pd.DataFrame, assignments: pd.DataFrame) -> pd.DataFrame:
    """Minutes by (full-tier role, roster position), with the share within the role.

    A player-season's position is its most common non-empty roster value (ties go to the
    alphabetically first); a player-season with none is ``(unknown)``. Roles are the hard
    clusters of the full tier's assignments.
    """
    pos = positions[["season", "player_id", "position"]].copy()
    pos["position"] = pos["position"].fillna("").astype(str).str.strip()
    counts = (
        pos[pos["position"] != ""]
        .groupby(["season", "player_id", "position"])
        .size()
        .reset_index(name="n")
        .sort_values(["season", "player_id", "n", "position"], ascending=[True, True, False, True])
    )
    mode = counts.drop_duplicates(["season", "player_id"])[["season", "player_id", "position"]]
    full = assignments[assignments["tier"] == "full"][["season", "player_id", "minutes", "cluster"]]
    merged = full.merge(mode, on=["season", "player_id"], how="left")
    merged["position"] = merged["position"].fillna(_UNKNOWN_POSITION)
    out = merged.groupby(["cluster", "position"])[["minutes"]].sum().reset_index()
    out["share"] = out["minutes"] / out.groupby("cluster")["minutes"].transform("sum")
    return out.sort_values(["cluster", "position"]).reset_index(drop=True)


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Smallest value whose cumulative weight reaches half the total; NaN if empty."""
    if len(values) == 0:
        return float("nan")
    order = np.argsort(values, kind="stable")
    cum = np.cumsum(weights[order])
    return float(values[order][np.searchsorted(cum, 0.5 * cum[-1])])


def early_coverage(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], coef: float
) -> pd.DataFrame:
    """Per season: box team-seasons left undefined by incomplete game logs, and player coverage.

    ``n_incomplete`` counts team-seasons with ``n_games_incomplete > 0``; coverage is the
    minutes-weighted median and the minimum of ``box_coverage`` over player-seasons that have one.
    """
    teams = team_features(con, seasons, "box", "O", coef)
    players = player_features(con, seasons, "box")
    rows = []
    for season in seasons:
        t = teams[teams["season"] == season]
        p = players[players["season"] == season]
        p = p[p["box_coverage"].notna() & (p["minutes"] > 0)]
        cov = p["box_coverage"].to_numpy(dtype=float)
        rows.append(
            {
                "season": season,
                "n_team_seasons": len(t),
                "n_incomplete": int((t["n_games_incomplete"] > 0).sum()),
                "n_player_seasons": len(p),
                "median_box_coverage": weighted_median(cov, p["minutes"].to_numpy(dtype=float)),
                "min_box_coverage": float(cov.min()) if len(cov) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def pbp_unknown_share(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Per season: FGA without usable shot coordinates, FGA at exactly (0, 0), and their shares.

    Shots at the origin have coordinates, so ``pbp_zone_counts`` classes them ``rim``; they are
    counted here (same view, same ``is_field_goal`` definition, same games as the zone counts)
    because a recording default would look like a rim shot.
    """
    counts = pbp_zone_counts(con, seasons)
    zone_cols = [f"{z}_fga" for z in ZONES]
    counts = counts.assign(total=counts[[*zone_cols, "unknown_fga"]].sum(axis=1))
    out = counts.groupby("season", as_index=False).agg(
        unknown_fga=("unknown_fga", "sum"), total_fga=("total", "sum")
    )
    origin = con.execute(
        f"SELECT season, count(*)::bigint AS origin_fga FROM {_PBP_VIEW} "
        f"WHERE season = any(?) AND is_field_goal = 1 AND x_legacy = 0 AND y_legacy = 0 "
        f"AND game_id IN (SELECT game_id FROM {_GAMELOG_VIEW} WHERE season = any(?)) "
        "GROUP BY season",
        [list(seasons), list(seasons)],
    ).df()
    out = out.merge(origin, on="season", how="left")
    out["origin_fga"] = out["origin_fga"].fillna(0).astype("int64")
    out["share"] = out["unknown_fga"] / out["total_fga"]
    out["origin_share"] = out["origin_fga"] / out["total_fga"]
    return out


def system_changes(
    assignments: pd.DataFrame, axes: Mapping[tuple[SystemTier, Side], int]
) -> pd.DataFrame:
    """Every coach change as the shift in style-axis scores between consecutive segments.

    ``axes`` maps (tier, side) to ``pa_axes``. A pair of segments counts only if their segment
    numbers are consecutive (so an undefined segment in between hides the change). Columns
    ``delta_1..delta_N`` are NaN beyond a model's own ``pa_axes``.

    ``from_n_games`` / ``to_n_games`` are the two segments' game counts. ``shift_z`` is
    ``distance / sqrt(1/from_n_games + 1/to_n_games)``: a segment's mean axis score has a sampling
    variance roughly proportional to 1/n_games, so this is the shift scaled by its sampling SD up
    to a common factor (a standard scaling, not a hand-set weight). Short segments produce large
    raw distances by noise; ``shift_z`` ranks them down.
    """
    n_max = max(axes.values(), default=0)
    rows: list[dict[str, Any]] = []
    for (tier, side), n_axes in axes.items():
        if tier == "full" or n_axes == 0:
            continue
        seg = assignments[
            (assignments["side"] == side)
            & (assignments["tier"] == tier)
            & (assignments["unit"] == "segment")
        ]
        cols = [f"axis_{j + 1}" for j in range(n_axes)]
        for _, grp in seg.groupby(["season", "team_id"], sort=True):
            ordered = grp.sort_values("segment").to_dict("records")
            for a, b in zip(ordered, ordered[1:], strict=False):
                if int(b["segment"]) - int(a["segment"]) != 1:
                    continue
                delta = np.array([b[c] - a[c] for c in cols], dtype=float)
                n_from, n_to = int(a["n_games"]), int(b["n_games"])
                distance = float(np.sqrt(np.sum(delta**2)))
                row: dict[str, Any] = {
                    "side": side,
                    "tier": tier,
                    "season": a["season"],
                    "team": a["team_abbreviation"],
                    "team_id": int(a["team_id"]),
                    "from_coach": a["coach"],
                    "to_coach": b["coach"],
                    "from_cluster": int(a["cluster"]),
                    "to_cluster": int(b["cluster"]),
                    "system_change": bool(b["system_change"]),
                    "from_n_games": n_from,
                    "to_n_games": n_to,
                    "distance": distance,
                    "shift_z": distance / float(np.sqrt(1.0 / n_from + 1.0 / n_to)),
                }
                row.update({f"delta_{j + 1}": float(d) for j, d in enumerate(delta)})
                rows.append(row)
    columns = [
        "side",
        "tier",
        "season",
        "team",
        "team_id",
        "from_coach",
        "to_coach",
        "from_cluster",
        "to_cluster",
        "system_change",
        "from_n_games",
        "to_n_games",
        "distance",
        "shift_z",
        *(f"delta_{j + 1}" for j in range(n_max)),
    ]
    return pd.DataFrame(rows, columns=columns)


def hidden_changes(
    segments: pd.DataFrame, changes: pd.DataFrame, keys: Sequence[tuple[SystemTier, Side]]
) -> dict[str, int]:
    """Per ``side/tier``: coach changes in ``segments`` that ``changes`` does not show.

    A team-season with n segments has n - 1 changes; one is hidden when an adjacent segment is
    undefined or was not assigned. Only seasons the tier covers count.
    """
    out: dict[str, int] = {}
    for tier, side in keys:
        if tier == "full":
            continue
        first = season_start_year(SYSTEM_TIER_FIRST_SEASON[tier])
        seg = segments[segments["season"].map(season_start_year) >= first]
        expected = int((seg.groupby(["season", "team_id"]).size() - 1).sum())
        shown = int(((changes["side"] == side) & (changes["tier"] == tier)).sum())
        out[f"{side}/{tier}"] = expected - shown
    return out


# ------------------------------------------------------------------ fit run


@contextmanager
def _timed(timings: dict[str, float], step: str) -> Iterator[None]:
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[step] = round(time.perf_counter() - start, 2)


def _configs(seed: int, fast: bool) -> tuple[RoleConfig, SystemConfig]:
    if not fast:
        return RoleConfig(seed=seed), SystemConfig(seed=seed)
    return (
        RoleConfig(ks=(1, 2), cov_types=("diag",), n_init=1, seed=seed),
        SystemConfig(ks=(1, 2), cov_types=("diag",), n_init=1, n_permutations=20, seed=seed),
    )


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2))


def run_fit(
    *,
    db: Path,
    models_dir: Path,
    outputs_dir: Path,
    seed: int,
    system_tiers: Sequence[SystemTier],
    fast: bool,
    bref_cache: Path | None = None,
) -> None:
    """Fit roles and systems on the training seasons and write every file the report reads."""
    seasons = [*TRAIN_SEASONS, *HELDOUT_SEASONS]
    role_config, system_config = _configs(seed, fast)
    timings: dict[str, float] = {}
    optional: list[str] = []  # optional files this run wrote; the report renders only these
    outputs_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db), read_only=True)
    try:
        with _timed(timings, "segments"):
            team_games = played_team_games(con, seasons)
            bref = load_bref_coaches(seasons, cache_root=bref_cache)
            plain = team_games.drop(columns="wl")
            segments = bref_segments(bref, plain)
            problems = reconcile_coaches(
                bref,
                load_coach_changes(REFERENCE_DIR / "coach_changes.csv"),
                plain,
                team_games[["season", "team_id", "game_id", "wl"]],
            )
        with _timed(timings, "roles"):
            roles = fit_roles(
                con,
                train=TRAIN_SEASONS,
                heldout=HELDOUT_SEASONS,
                tiers=ROLE_TIERS,
                config=role_config,
            )
            write_role_outputs(roles, models_dir, outputs_dir)
        with _timed(timings, "systems"):
            systems = fit_systems(
                con,
                train=TRAIN_SEASONS,
                heldout=HELDOUT_SEASONS,
                tiers=system_tiers,
                segments=segments,
                config=system_config,
            )
            write_system_outputs(systems, models_dir, outputs_dir)
        with _timed(timings, "extras"):
            _write_problems(outputs_dir, problems)
            if "full" in roles.tiers:
                xtab = position_xtab(roster_positions(con, seasons), roles.assignments)
                xtab.to_parquet(outputs_dir / XTAB_FILE, index=False)
                optional.append(XTAB_FILE)
            # the player half of the coverage needs no system tier; the team half uses the
            # possession coefficient, which every systems fit records
            coverage = early_coverage(con, EARLY_SEASONS, systems.possession_coef)
            coverage.to_parquet(outputs_dir / COVERAGE_FILE, index=False)
            optional.append(COVERAGE_FILE)
            if "pbp" in system_tiers:
                first = SYSTEM_TIER_FIRST_SEASON["pbp"]
                pbp_seasons = [s for s in seasons if s >= first]
                pbp_unknown_share(con, pbp_seasons).to_parquet(
                    outputs_dir / PBP_UNKNOWN_FILE, index=False
                )
                optional.append(PBP_UNKNOWN_FILE)
            axes = {key: m.pa_axes for key, m in systems.models.items()}
            changes = system_changes(systems.assignments, axes)
            changes.to_parquet(outputs_dir / CHANGES_FILE, index=False)
            optional.append(CHANGES_FILE)
            hidden = hidden_changes(segments, changes, list(axes))
    finally:
        con.close()
    _write_json(
        outputs_dir / SUMMARY_FILE,
        {
            "seed": seed,
            "role_tiers": list(ROLE_TIERS),
            "system_tiers": list(system_tiers),
            "train_seasons": list(TRAIN_SEASONS),
            "heldout_seasons": list(HELDOUT_SEASONS),
            "git_commit": git_commit(),
            "created_at": datetime.now(UTC).isoformat(),
            "wall_seconds": timings,
            "optional_files": optional,
            "hidden_coach_changes": hidden,
            "roles": json.loads((outputs_dir / "roles_summary.json").read_text()),
            "systems": json.loads((outputs_dir / "systems_summary.json").read_text()),
        },
    )


def refresh_pbp_unknown(db: Path, outputs_dir: Path) -> None:
    """Recompute only ``pbp_unknown.parquet`` from the database, leaving every fit file alone.

    Seasons are the fit's own (train and held-out, from the PBP tier's first season). The file is
    listed in ``optional_files`` so the report renders it. Raises ValueError if the run did not
    fit the PBP tier, since the report would then show a section the fit never used.
    """
    summary_path = outputs_dir / SUMMARY_FILE
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} not found; run the fit first")
    summary: dict[str, Any] = json.loads(summary_path.read_text())
    if "pbp" not in summary["system_tiers"]:
        raise ValueError("the fit did not include the pbp tier; there is no PBP section to refresh")
    first = SYSTEM_TIER_FIRST_SEASON["pbp"]
    seasons = [s for s in (*summary["train_seasons"], *summary["heldout_seasons"]) if s >= first]
    con = duckdb.connect(str(db), read_only=True)
    try:
        frame = pbp_unknown_share(con, seasons)
    finally:
        con.close()
    frame.to_parquet(outputs_dir / PBP_UNKNOWN_FILE, index=False)
    if PBP_UNKNOWN_FILE not in summary["optional_files"]:
        summary["optional_files"].append(PBP_UNKNOWN_FILE)
        _write_json(summary_path, summary)


def _write_problems(outputs_dir: Path, problems: Sequence[str]) -> None:
    _write_json(outputs_dir / PROBLEMS_FILE, list(problems))


# ------------------------------------------------------------------ report helpers


def _fmt(value: object, spec: str = ".3f") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return format(value, spec)


def _fmt_small(value: float) -> str:
    """3 decimals, but 3 significant figures for a nonzero value below 0.001 (not '0.000')."""
    if value != 0 and abs(value) < 0.001:
        return format(value, ".3g")
    return format(value, ".3f")


def _fmt_diff(value: object) -> str:
    """``_fmt`` for held-out differences and SEs, keeping tiny nonzero values readable."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return _fmt_small(float(cast(float, value)))


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(out)


def verdict(diff: float, baseline: str, se: float | None = None) -> str:
    """Plain sentence fragment for a held-out difference (model minus baseline, nats/unit).

    With a usable standard error (finite and positive) it adds the SE and the difference in SEs.
    """
    noise = (
        f" (SE {_fmt_small(se)}, {abs(diff) / se:.1f} SE)"
        if se is not None and np.isfinite(se) and se > 0
        else ""
    )
    if diff > 0:
        return f"beats {baseline} by {_fmt_small(diff)} nats/unit{noise}"
    if diff < 0:
        return f"**loses to {baseline}** by {_fmt_small(-diff)} nats/unit{noise}"
    return f"equals {baseline} ({_fmt_small(diff)} nats/unit)"


def load_names(path: Path) -> dict[tuple[str, int], tuple[str, str]]:
    """Read ``cluster_names.csv`` into ``{(model, cluster): (name, confidence)}``; {} if absent."""
    if not path.exists():
        return {}
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(frame.columns) != _NAMES_COLUMNS:
        raise ValueError(
            f"{path.name} must have columns {_NAMES_COLUMNS}, got {list(frame.columns)}"
        )
    return {
        (str(r["model"]), int(r["cluster"])): (str(r["name"]), str(r["confidence"]))
        for r in frame.to_dict("records")
    }


def _label(names: Names, model: str, cluster: int) -> str:
    found = names.get((model, cluster))
    return f"{found[0]} ({found[1]})" if found else "unnamed"


def _read_optional(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def _bullets(items: Sequence[str]) -> str:
    return "\n".join(f"- {i}" for i in items)


# ------------------------------------------------------------------ report: model sections


def _bic_sections(grid: pd.DataFrame, top3: Sequence[Mapping[str, Any]]) -> str:
    ordered = grid.sort_values("bic", kind="stable").head(10)
    best = float(ordered["bic"].iloc[0])
    rows = [
        (
            int(r["k"]),
            r["cov_type"],
            _fmt(r["bic"], ".1f"),
            _fmt(r["bic"] - best, ".1f"),
            _fmt(r["icl"], ".1f"),
            bool(r["converged"]),
            bool(r["degenerate"]),
        )
        for r in ordered.to_dict("records")
    ]
    top = [
        (
            t["k"],
            t["cov_type"],
            _fmt(t["delta_bic"], ".1f"),
            _fmt(t["icl"], ".1f"),
            _fmt(t["split_half_ari"]),
        )
        for t in top3
    ]
    # clustering.bic_grid sets bic = inf for p >= n_eff ("skipped") and for degenerate fits
    inf = ordered[~np.isfinite(ordered["bic"])]
    notes = []
    if (~inf["degenerate"].astype(bool)).any():
        notes.append("bic = inf: skipped, the number of parameters is not below n_eff.")
    if inf["degenerate"].astype(bool).any():
        notes.append("bic = inf with degenerate True: degenerate fit, not selectable.")
    note = ("\n\n" + " ".join(notes)) if notes else ""
    return "\n\n".join(
        [
            "### Top 10 BIC configurations\n\n"
            + _md_table(["k", "cov_type", "bic", "Δbic", "icl", "converged", "degenerate"], rows)
            + note,
            "### Top 3 configurations\n\n"
            + _md_table(["k", "cov_type", "ΔBIC", "icl", "split-half ARI"], top),
        ]
    )


def _centroid_sections(
    cent: pd.DataFrame, share_col: str, share_label: str, model: str, names: Names
) -> str:
    clusters = sorted(cent["cluster"].unique())
    sizes = cent.drop_duplicates("cluster").set_index("cluster")
    size_rows = [
        (
            c,
            _label(names, model, int(c)),
            f"{sizes.loc[c, share_col]:.1%}",
            int(sizes.loc[c, "n_units"]),
        )
        for c in clusters
    ]
    features = list(cent[cent["cluster"] == clusters[0]]["feature"])
    raw = cent.pivot(index="feature", columns="cluster", values="raw_mean").loc[features]
    raw_rows = [(f, *(_fmt(raw.loc[f, c], ".3g") for c in clusters)) for f in features]
    lines = []
    for c in clusters:
        sub = cent[cent["cluster"] == c]
        top = sub.reindex(sub["z_mean"].abs().sort_values(ascending=False, kind="stable").index)
        picks = ", ".join(f"{r.feature} ({r.z_mean:+.2f})" for r in top.head(3).itertuples())
        lines.append(f"cluster {c} ({_label(names, model, int(c))}): {picks}")
    distinctive = _bullets(lines) if len(clusters) > 1 else "K=1: no contrast."
    return "\n\n".join(
        [
            "### Cluster sizes\n\n"
            + _md_table(["cluster", "name", share_label, "n_units (hard)"], size_rows),
            "### Centroids (raw units, posterior-weighted)\n\n"
            + _md_table(["feature", *(f"cluster {c}" for c in clusters)], raw_rows),
            "### Most distinctive transformed features (largest |z_mean|)\n\n" + distinctive,
        ]
    )


def _vs(diff: float) -> str:
    return "beats" if diff > 0 else "**loses**" if diff < 0 else "ties"


def _heldout_rows(records: Sequence[Mapping[str, Any]], with_pca: bool) -> str:
    headers = ["season", "n_units", "model", "baseline", "diff"]
    if with_pca:
        headers.append("se_diff")
    headers.append("vs baseline")
    if with_pca:
        headers += ["pca_baseline", "diff_pca", "se_diff_pca", "vs PCA-Gaussian"]
    rows = []
    for r in records:
        row: list[object] = [
            r["season"],
            r["n_units"],
            _fmt(r["model"]),
            _fmt(r["baseline"]),
            _fmt_diff(r["diff"]),
        ]
        if with_pca:
            row.append(_fmt_diff(r.get("se_diff")))
        row.append(_vs(r["diff"]))
        if with_pca:
            row += [
                _fmt(r["pca_baseline"]),
                _fmt_diff(r["diff_pca"]),
                _fmt_diff(r.get("se_diff_pca")),
                _vs(r["diff_pca"]),
            ]
        rows.append(row)
    return _md_table(headers, rows)


def _heldout_section(
    records: Sequence[Mapping[str, Any]], k: int, with_pca: bool, pooled_label: str = "Pooled"
) -> str:
    out = "### Held-out mean log-likelihood (nats/unit, original space)\n\n"
    pooled = next((r for r in records if r["season"] == "pooled"), None)
    if pooled is None:
        return out + "No held-out units."
    # the verdict comes first (CLAUDE.md section 12), the table backs it up
    out += (
        f"{pooled_label} over {pooled['n_units']} held-out units, the chosen model "
        f"{verdict(pooled['diff'], 'baseline', pooled.get('se_diff'))} "
        "(the baseline is the K=1 Gaussian)."
    )
    if with_pca:
        se_pca = pooled.get("se_diff_pca")
        if k == 1:
            out += (
                " With K=1 the model is the PCA-Gaussian by construction, so its difference "
                "to the PCA-Gaussian baseline is 0."
            )
        else:
            out += (
                f" It {verdict(pooled['diff_pca'], 'PCA-Gaussian baseline', se_pca)} "
                "(K=1 Gaussian on the PCA scores plus the residual term)."
            )
    return out + "\n\n" + _heldout_rows(records, with_pca)


def _mapping_section(mapping: pd.DataFrame, target: str, model: str, names: Names) -> str:
    sources = sorted(mapping["src_cluster"].unique())
    targets = sorted(mapping["tgt_cluster"].unique())
    rows = []
    for c in sources:
        sub = mapping[mapping["src_cluster"] == c].set_index("tgt_cluster")
        rows.append(
            (
                c,
                _label(names, model, int(c)),
                _fmt(sub["source_mass"].iloc[0], ".1f"),
                # entropy is >= 0; clip floating-point round-off such as -1e-17
                _fmt(max(0.0, float(sub["row_entropy_bits"].iloc[0])), ".2f"),
                *(_fmt(sub.loc[t, "prob"], ".2f") for t in targets),
            )
        )
    headers = [
        "src cluster",
        "name",
        "source mass",
        "Row entropy (bits)",
        *(f"→ {t}" for t in targets),
    ]
    return f"### Mapping to the full-tier {target}\n\n" + _md_table(headers, rows)


def _model_header(lines: Sequence[str], warnings: Sequence[str]) -> str:
    if not warnings:
        return _bullets([*lines, "Warnings: none"])
    return _bullets(lines) + "\n- Warnings:\n" + "\n".join(f"  - {w}" for w in warnings)


def _full_undefined_note(assign: pd.DataFrame) -> str:
    """Why full-tier units are undefined, with the minutes share that takes the mapping route.

    The share is over player-seasons from the full tier's first season on: minutes of those whose
    best tier is not ``full``, as a share of all their minutes.
    """
    first = assign.loc[assign["tier"] == "full", "season"].min()
    units = (
        assign[assign["season"] >= first]
        .groupby(["season", "player_id"], as_index=False)
        .agg(minutes=("minutes", "max"), best_tier=("best_tier", "first"))
    )
    share = units.loc[units["best_tier"] != "full", "minutes"].sum() / units["minutes"].sum()
    return (
        "Undefined in the full tier = no offensive Synergy rows (all play types under 10 "
        f"possessions); these players (about {share:.1%} of minutes) take their modern role "
        "from the shots tier through the mapping."
    )


def _roles_section(tier: str, t: Mapping[str, Any], out: Path, names: Names) -> str:
    model = f"roles_{tier}"
    assign = pd.read_parquet(out / "roles_assign.parquet")
    rows = assign[assign["tier"] == tier]
    cent = pd.read_parquet(out / "roles_centroids.parquet")
    cent = cent[cent["tier"] == tier]
    grid = pd.read_parquet(out / "roles_bic.parquet")
    grid = grid[grid["tier"] == tier]
    seasons = sorted(rows["season"].unique())
    held = sorted(r["season"] for r in t["heldout_loglik"] if r["season"] != "pooled")
    train = [x for x in seasons if x not in held]
    info = [
        f"Tier: {tier}",
        f"Seasons: train {train[0]} to {train[-1]} ({len(train)}), "
        f"held-out {', '.join(held) if held else 'none'}",
        f"Units: {t['n_units']} (undefined: {t['n_undefined']}, excluded)",
        f"Chosen: K={t['k']}, {t['cov_type']}",
        f"Mean max-posterior: {rows['max_post'].mean():.3f}",
        f"Split-half ARI: {_fmt(t['split_half_ari'])}",
    ]
    parts = [
        f"## Roles: {tier} tier",
        _model_header(info, t["warnings"]),
        *([_full_undefined_note(assign)] if tier == "full" else []),
        _bic_sections(grid, t["top3"]),
        _centroid_sections(cent, "minutes_share", "minutes share", model, names),
        _heldout_section(
            t["heldout_loglik"], t["k"], with_pca=False, pooled_label="Pooled (minutes-weighted)"
        ),
    ]
    mapping = _read_optional(out / "roles_mapping.parquet")
    if mapping is not None and (mapping["tier"] == tier).any():
        parts.append(_mapping_section(mapping[mapping["tier"] == tier], "roles", model, names))
    return "\n\n".join(parts)


_K1_NOTE = (
    "At K=1, split-half ARI and mean max-posterior are 1 by construction; the top-3 table "
    "lists K=1 covariance variants."
)


def _systems_section(m: Mapping[str, Any], out: Path, names: Names) -> str:
    side, tier = m["side"], m["tier"]
    model = f"systems_{side}_{tier}"
    assign = pd.read_parquet(out / "systems_assign.parquet")
    rows = assign[
        (assign["side"] == side) & (assign["tier"] == tier) & (assign["unit"] == "team_season")
    ]
    cent = pd.read_parquet(out / "systems_centroids.parquet")
    cent = cent[(cent["side"] == side) & (cent["tier"] == tier)]
    grid = pd.read_parquet(out / "systems_bic.parquet")
    grid = grid[(grid["side"] == side) & (grid["tier"] == tier)]
    train, held = m["train_seasons"], m["heldout_seasons"]
    info = [
        f"Tier: {tier}, side: {side}",
        f"Seasons: train {train[0]} to {train[-1]} ({len(train)} seasons with defined units), "
        f"held-out {', '.join(held) if held else 'none'}",
        f"Units: {m['n_units']} (undefined: {m['n_undefined']}, excluded)",
        f"Chosen: K={m['k']}, {m['cov_type']}",
        f"Mean max-posterior: {rows['max_post'].mean():.3f}",
        f"Split-half ARI: {_fmt(m['split_half_ari'])}",
        f"PCA: q={m['pca_q']} of {len(m['axis_loadings'])} features kept, "
        f"explained variance {m['pca_explained_variance_ratio_sum']:.1%}, "
        f"residual variance {m['pca_noise_variance']:.3g}",
    ]
    parts = [
        f"## Systems: {side} side, {tier} tier",
        _model_header(info, m["warnings"]),
        *([_K1_NOTE] if m["k"] == 1 else []),
        _bic_sections(grid, m["top3"]),
        _centroid_sections(cent, "share", "team share", model, names),
        _heldout_section(m["heldout_loglik"], m["k"], with_pca=True),
    ]
    mapping = _read_optional(out / "systems_mapping.parquet")
    if mapping is not None:
        mine = mapping[(mapping["side"] == side) & (mapping["tier"] == tier)]
        if len(mine):
            parts.append(_mapping_section(mine, "systems", model, names))
    return "\n\n".join(parts)


# ------------------------------------------------------------------ report: further sections


def partial_box_seasons(coverage: pd.DataFrame | None) -> pd.DataFrame:
    """Seasons whose box system tier has fewer defined team-seasons than the league has teams.

    Read from ``early_coverage``: a team-season with any incomplete game is undefined, so
    ``defined = n_team_seasons - n_incomplete``. This equals the per-season count of
    ``systems_assign`` box team-season rows on the T9 outputs. No threshold: every such season
    is listed.
    """
    columns = ["season", "defined", "total"]
    if coverage is None:
        return pd.DataFrame(columns=columns)
    out = pd.DataFrame(
        {
            "season": coverage["season"],
            "defined": coverage["n_team_seasons"] - coverage["n_incomplete"],
            "total": coverage["n_team_seasons"],
        }
    )
    return out[out["defined"] < out["total"]].reset_index(drop=True)


def _partial_seasons_block(partial: pd.DataFrame) -> str:
    rows = [(r["season"], int(r["defined"]), int(r["total"])) for r in partial.to_dict("records")]
    return (
        "### Box-tier seasons with undefined team-seasons\n\n"
        "In these seasons some box team-seasons are undefined (incomplete game logs), and the "
        "season's axis scores are rank-normalised among the defined ones only. Axis scores of "
        "these seasons are ranked within the few defined teams and are not comparable with "
        "other seasons.\n\n" + _md_table(["season", "defined", "total"], rows)
    )


def _style_axes_section(
    models: Sequence[Mapping[str, Any]], names: Names, partial: pd.DataFrame
) -> str:
    parts = ["## Style axes"]
    if any(m["tier"] == "box" for m in models) and len(partial):
        parts.append(_partial_seasons_block(partial))
    for m in models:
        side, tier, n_axes = m["side"], m["tier"], m["pa_axes"]
        key = f"axes_{side}_{tier}"
        block = [
            f"### Style axes: {side} side, {tier} tier",
            f"Interpretable axes (parallel analysis): {n_axes}",
        ]
        if m["k"] == 1:
            block.append(
                f"BIC finds no discrete systems for {side}/{tier}; the system is described by "
                "its position on the style axes."
            )
        if n_axes == 0:
            block.append("No axis exceeds the permutation null, so no loadings are shown.")
            parts.append("\n\n".join(block))
            continue
        shares = m["axis_variance_share"]
        block.append(
            _md_table(
                ["axis", "name", "explained variance"],
                [(j + 1, _label(names, key, j + 1), f"{shares[j]:.1%}") for j in range(n_axes)],
            )
        )
        loadings = pd.DataFrame(m["axis_loadings"]).T  # features x axes
        top = {j: set(loadings[j].abs().nlargest(3).index) for j in range(n_axes)}
        rows = [
            (
                feat,
                *(
                    f"**{loadings.loc[feat, j]:.2f}**"
                    if feat in top[j]
                    else f"{loadings.loc[feat, j]:.2f}"
                    for j in range(n_axes)
                ),
            )
            for feat in loadings.index
        ]
        block.append(
            "Loadings (the 3 largest |loading| per axis in bold):\n\n"
            + _md_table(["feature", *(f"axis_{j + 1}" for j in range(n_axes))], rows)
        )
        parts.append("\n\n".join(block))
    return "\n\n".join(parts)


def _system_changes_section(
    models: Sequence[Mapping[str, Any]],
    changes: pd.DataFrame,
    hidden: Mapping[str, int],
    partial_seasons: frozenset[str],
) -> str:
    parts = [
        "## System changes",
        "Each row is a coach change: two consecutive coach segments of one team-season. The "
        "shift is the difference in style-axis scores (later minus earlier segment) and the "
        "distance is its Euclidean length over the interpretable axes. The "
        f"{TOP_CHANGES} largest per side and tier by `shift_z` are shown, largest first.",
    ]
    for m in models:
        side, tier, n_axes = m["side"], m["tier"], m["pa_axes"]
        head = f"### System changes: {side} side, {tier} tier"
        if tier == "full":
            parts.append(head + "\n\nCoach segments are not available for the full tier.")
            continue
        n_hidden = hidden.get(f"{side}/{tier}", 0)
        hidden_line = (
            f"{n_hidden} coach {'change' if n_hidden == 1 else 'changes'} hidden: an adjacent "
            "segment is undefined or unassigned."
        )
        mine = changes[(changes["side"] == side) & (changes["tier"] == tier)]
        if n_axes == 0 or mine.empty:
            parts.append(f"{head}\n\nNo coach changes with style-axis scores. {hidden_line}")
            continue
        top = mine.sort_values(
            ["shift_z", "season", "team"], ascending=[False, True, True], kind="stable"
        ).head(TOP_CHANGES)
        constant = m["k"] == 1  # one cluster: the label columns carry no information
        marked = tier == "box" and bool(top["season"].isin(partial_seasons).any())
        rows = [
            (
                f"{r['season']}†"
                if tier == "box" and r["season"] in partial_seasons
                else r["season"],
                r["team"],
                f"{r['from_coach']} → {r['to_coach']}",
                *(
                    []
                    if constant
                    else [f"{r['from_cluster']} → {r['to_cluster']}", r["system_change"]]
                ),
                *(f"{r[f'delta_{j + 1}']:+.2f}" for j in range(n_axes)),
                int(r["from_n_games"]),
                int(r["to_n_games"]),
                f"{r['distance']:.3f}",
                f"{r['shift_z']:.3f}",
            )
            for r in top.to_dict("records")
        ]
        headers = [
            "season",
            "team",
            "coach change",
            *([] if constant else ["cluster", "system_change"]),
            *(f"Δaxis_{j + 1}" for j in range(n_axes)),
            "from_n_games",
            "to_n_games",
            "distance",
            "shift_z",
        ]
        footnote = (
            "\n\n† Season with fewer defined box team-seasons than teams: its axis scores are "
            "ranked within the few defined teams and are not comparable with other seasons."
            if marked
            else ""
        )
        parts.append(
            f"{head}\n\n{len(mine)} changes in total; full list in outputs/phase2/{CHANGES_FILE}. "
            f"{hidden_line} Shifts between short segments are noisy; the list is ranked by the "
            "shift scaled by its sampling error (distance / √(1/n₁ + 1/n₂)).\n\n"
            + _md_table(headers, rows)
            + footnote
        )
    return "\n\n".join(parts)


def _coach_section(problems: Sequence[str]) -> str:
    doc = (coaches_module.__doc__ or "").strip()
    quote = "\n".join(f"> {ln}".rstrip() for ln in doc.splitlines())
    parts = [
        "## Coach source",
        "Head-coach segments come from Basketball-Reference (BR). The caveats below are quoted "
        "from the `simnba.coaches` module docstring.",
        quote,
    ]
    if not problems:
        parts.append("No coach reconciliation problems.")
        return "\n\n".join(parts)
    kinds: dict[str, list[str]] = {k: [] for k in (*_PROBLEM_KINDS, "other")}
    for p in problems:
        kinds[next((k for k in _PROBLEM_KINDS if k in p), "other")].append(p)
    counts = [f"{k}: {len(v)}" for k, v in kinds.items() if v]
    parts.append(f"{len(problems)} reconciliation problems by kind:\n\n" + _bullets(counts))
    listed = [p for k, v in kinds.items() if k != _BR_ONLY for p in v]
    parts.append(
        f"The {len(kinds[_BR_ONLY])} BR-only changes are counted, not listed. "
        "Every other problem, in full:\n\n" + (_bullets(listed) if listed else "none")
    )
    return "\n\n".join(parts)


def _xtab_section(
    xtab: pd.DataFrame, names: Names, seasons: Sequence[str], held: Sequence[str]
) -> str:
    positions = sorted(p for p in xtab["position"].unique() if p != _UNKNOWN_POSITION)
    if (xtab["position"] == _UNKNOWN_POSITION).any():
        positions.append(_UNKNOWN_POSITION)
    held_in = [h for h in held if h in seasons]
    grid = xtab.pivot(index="cluster", columns="position", values="share").fillna(0.0)
    rows = [
        (
            c,
            _label(names, "roles_full", int(c)),
            *(f"{grid.loc[c, p]:.1%}" if p in grid else "0.0%" for p in positions),
        )
        for c in grid.index
    ]
    return (
        "## Role by roster position (full tier)\n\n"
        "Minutes-weighted share of each full-tier role by roster position "
        "(`CommonTeamRoster.position`, a player-season's most common non-empty value).\n\n"
        f"Seasons: {seasons[0]} to {seasons[-1]} ({len(seasons)} seasons), the full tier's "
        f"seasons; this includes the held-out seasons {', '.join(held_in) or 'none'}.\n\n"
        + _md_table(["cluster", "name", *positions], rows)
    )


def _coverage_section(cov: pd.DataFrame) -> str:
    rows = [
        (
            r["season"],
            int(r["n_team_seasons"]),
            int(r["n_incomplete"]),
            int(r["n_player_seasons"]),
            _fmt(r["median_box_coverage"], ".2f"),
            _fmt(r["min_box_coverage"], ".2f"),
        )
        for r in cov.to_dict("records")
    ]
    return (
        "## Early-era data coverage (box tier)\n\n"
        "Early game logs have missing statistics. Early-era player features use available-case "
        "rates (each statistic over the games where it is recorded) and no value is imputed. "
        "A team-season with any incomplete game is undefined and excluded from the system fit.\n\n"
        + _md_table(
            [
                "season",
                "team-seasons",
                "undefined (incomplete game logs)",
                "player-seasons",
                "median box_coverage (minutes-weighted)",
                "min box_coverage",
            ],
            rows,
        )
    )


def _origin_note(pbp: pd.DataFrame) -> str:
    """The (0,0) note; it quotes the season with the highest (0,0) share, read from the table."""
    # Seasons are sorted first so that a tie resolves to the earliest one, not the table order.
    known = pbp.dropna(subset=["origin_share"]).sort_values("season", kind="stable")
    clause = ""
    if not known.empty:
        best = known.iloc[int(np.argmax(known["origin_share"].to_numpy()))]
        clause = f"; their share of FGA is highest in {best['season']} ({best['origin_share']:.2%})"
    return (
        f"Shots recorded at exactly (0,0) are classed rim{clause}. The within-season rank "
        "transform removes the level shift, but not misclassification within a season.\n\n"
    )


def _pbp_section(pbp: pd.DataFrame) -> str:
    # files written before the (0,0) count lack these columns: show only what they hold
    has_origin = {"origin_fga", "origin_share"} <= set(pbp.columns)
    headers = ["season", "unknown FGA", "total FGA", "share"]
    if has_origin:
        headers += ["(0,0) FGA", "(0,0) share"]
    rows = [
        (
            r["season"],
            int(r["unknown_fga"]),
            int(r["total_fga"]),
            _fmt(r["share"], ".2%"),
            *((int(r["origin_fga"]), _fmt(r["origin_share"], ".2%")) if has_origin else ()),
        )
        for r in pbp.to_dict("records")
    ]
    origin_note = _origin_note(pbp) if has_origin else ""

    return (
        "## PBP unknown-coordinate share\n\n"
        "Field-goal attempts whose shot coordinates are missing or unusable; they are counted "
        "as unknown, never assigned to a zone.\n\n" + origin_note + _md_table(headers, rows)
    )


def _coef_notes(coef: float | None, train: Sequence[str]) -> list[str]:
    if coef is None:  # outputs of a fit that predates the recorded coefficient
        return []
    # the same filter as systems.fit_systems: only training seasons with box data
    box_first = season_start_year(FIRST_SEASON["box"])
    coef_seasons = [s for s in train if season_start_year(s) >= box_first]
    return [
        "**Possession coefficient.** Possessions are estimated as `fga + c * fta - oreb + tov` "
        f"with c = {coef:.3f}. c is fitted on {coef_seasons[0]}…{coef_seasons[-1]} team-seasons "
        "by least squares; it partly tracks each era's FTA rate, and box-tier `pace` depends on it."
    ]


def _method_notes(
    train: Sequence[str], heldout: Sequence[str], possession_coef: float | None
) -> str:
    return "## Method notes\n\n" + _bullets(
        [
            "**Transform (M1).** Features are rank-normal within each season. This keeps only "
            "the dependence between features: a cluster separated on a single feature, or on "
            "features independent of each other, is erased by it. Basketball roles are mostly "
            "joint across features, but the centroid tables in raw units show any "
            "one-feature structure.",
            "**BIC and K (M2).** The BIC-selected K is the density-optimal number of "
            "components. It can exceed the number of interpretable roles; grouping components "
            "needs the ICL, stability and centroid evidence.",
            "**Synergy censoring.** A player missing from a Synergy play-type table has fewer "
            "than 10 possessions of that type, so the row counts as 0 possessions. This is a "
            "censored value, not a missing tier. Censoring is per player, team and play type, "
            "so it biases shares by at most 10 possessions per team and play type, relative to "
            "the player's total possessions (more for traded players).",
            "**Synergy shares of exactly 1.0.** Some defined player-seasons have a play-type "
            "share of exactly 1.0. They are a censoring artefact: only one play type reached "
            "10 possessions.",
            *_coef_notes(possession_coef, train),
            f"**Held-out seasons.** {', '.join(heldout)}. Nothing from them enters selection, "
            "fitting, the mapping or the PCA; they are transformed, scored and assigned.",
            "**Baselines.** Roles are scored against the K=1 Gaussian. System models are "
            "scored against the K=1 Gaussian on the transformed features and against the "
            "K=1 Gaussian on the PCA scores plus the residual term.",
        ]
    )


# ------------------------------------------------------------------ report


def render_report(outputs_dir: Path, names_path: Path | None = None) -> str:
    """Render the Phase 2 report from the files in ``outputs_dir`` (and the names CSV, if any)."""
    summary_path = outputs_dir / SUMMARY_FILE
    if not summary_path.exists():
        raise FileNotFoundError(
            f"{summary_path} not found; run the fit first (without --report-only)"
        )
    s: dict[str, Any] = json.loads(summary_path.read_text())
    names = load_names(names_path) if names_path is not None else {}
    train, held = s["train_seasons"], s["heldout_seasons"]
    fitted = s["system_tiers"]
    header = [
        "# Phase 2 report: roles and systems",
        _bullets(
            [
                f"Seed: {s['seed']}",
                f"Git commit: {s['git_commit']}",
                f"Created at: {s['created_at']}",
                f"Train seasons: {train[0]} to {train[-1]} ({len(train)} seasons)",
                f"Held-out seasons: {', '.join(held)}",
                f"Role tiers fitted: {', '.join(s['roles']['tiers'])}",
                f"System tiers fitted: {', '.join(fitted)}",
                *(
                    f"System tier {t}: **pending data**"
                    for t in ALL_SYSTEM_TIERS
                    if t not in fitted
                ),
            ]
        ),
    ]
    parts = [*header, _method_notes(train, held, s["systems"].get("possession_coef"))]
    parts += [_roles_section(t, v, outputs_dir, names) for t, v in s["roles"]["tiers"].items()]
    models = sorted(
        s["systems"]["models"],
        key=lambda m: (ALL_SYSTEM_TIERS.index(m["tier"]), SIDES.index(m["side"])),
    )
    parts += [_systems_section(m, outputs_dir, names) for m in models]
    written = set(s.get("optional_files", []))  # leftovers of earlier runs are not rendered

    def optional(name: str) -> pd.DataFrame | None:
        return _read_optional(outputs_dir / name) if name in written else None

    xtab = optional(XTAB_FILE)
    if xtab is not None:
        full_seasons = sorted(
            pd.read_parquet(outputs_dir / "roles_assign.parquet", columns=["tier", "season"])
            .query("tier == 'full'")["season"]
            .unique()
        )
        full_held = [
            r["season"]
            for r in s["roles"]["tiers"]["full"]["heldout_loglik"]
            if r["season"] != "pooled"
        ]
        parts.append(_xtab_section(xtab, names, full_seasons, full_held))
    coverage = optional(COVERAGE_FILE)
    partial = partial_box_seasons(coverage)
    parts.append(_style_axes_section(models, names, partial))
    changes = optional(CHANGES_FILE)
    if changes is not None:
        if not {"from_n_games", "to_n_games", "shift_z"} <= set(changes.columns):
            # a file written before these columns existed: recompute from the segment scores
            axes = {(m["tier"], m["side"]): m["pa_axes"] for m in models}
            changes = system_changes(pd.read_parquet(outputs_dir / "systems_assign.parquet"), axes)
        parts.append(
            _system_changes_section(
                models,
                changes,
                s.get("hidden_coach_changes", {}),
                frozenset(partial["season"]),
            )
        )
    problems = json.loads((outputs_dir / PROBLEMS_FILE).read_text())
    parts.append(_coach_section(problems))
    pbp = optional(PBP_UNKNOWN_FILE)
    if pbp is not None:
        parts.append(_pbp_section(pbp))
    if coverage is not None:
        parts.append(_coverage_section(coverage))
    return "\n\n".join(parts) + "\n"


# ------------------------------------------------------------------ CLI


def _parse_tiers(raw: str, parser: argparse.ArgumentParser) -> tuple[SystemTier, ...]:
    tiers = [t.strip() for t in raw.split(",") if t.strip()]
    bad = [t for t in tiers if t not in ALL_SYSTEM_TIERS]
    if bad or not tiers:
        parser.error(f"--system-tiers must be a non-empty subset of {list(ALL_SYSTEM_TIERS)}")
    return tuple(t for t in ALL_SYSTEM_TIERS if t in tiers)


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: fit (unless ``--report-only``), then write the report and print its path."""
    parser = argparse.ArgumentParser(prog="python -m simnba.phase2", description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--system-tiers", default=",".join(ALL_SYSTEM_TIERS))
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument(
        "--refresh-pbp-unknown",
        action="store_true",
        help="recompute only pbp_unknown.parquet from the database (read-only), then re-render",
    )
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument(
        "--bref-cache", type=Path, default=None, help="Basketball-Reference cache root"
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--names", type=Path, default=DEFAULT_NAMES)
    parser.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    tiers = _parse_tiers(args.system_tiers, parser)
    if args.refresh_pbp_unknown:
        try:
            refresh_pbp_unknown(args.db, args.outputs_dir)
        except (FileNotFoundError, ValueError) as err:
            parser.error(str(err))
    elif not args.report_only:
        run_fit(
            db=args.db,
            models_dir=args.models_dir,
            outputs_dir=args.outputs_dir,
            seed=args.seed,
            system_tiers=tiers,
            fast=args.fast,
            bref_cache=args.bref_cache,
        )
    text = render_report(args.outputs_dir, args.names)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text)
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
