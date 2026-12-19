"""Phase 2 runner and report: fit roles and systems, then render ``reports/generated/phase2.md``.

``python -m simnba.phase2`` loads the data, fits the role models (all three tiers) and the system
models (the tiers named by ``--system-tiers``), writes every output under ``outputs/phase2/`` and
renders the report from those files alone. ``--report-only`` skips the fit and re-renders
byte-identically: nothing in the report depends on the clock, the git state or the database
(``created_at`` and the commit are read from ``phase2_summary.json``).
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
from typing import Any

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
from simnba.config import REFERENCE_DIR, REPORTS_GENERATED_DIR, ROOT, season_str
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
DEFAULT_MODELS_DIR = ROOT / "models/phase2"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs/phase2"
DEFAULT_REPORT = REPORTS_GENERATED_DIR / "phase2.md"
DEFAULT_NAMES = REFERENCE_DIR / "cluster_names.csv"

SUMMARY_FILE = "phase2_summary.json"
PROBLEMS_FILE = "coach_problems.json"
XTAB_FILE = "roles_position_xtab.parquet"
COVERAGE_FILE = "early_coverage.parquet"
PBP_UNKNOWN_FILE = "pbp_unknown.parquet"

_ROSTER_VIEW = "raw_commonteamroster__commonteamroster"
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
    """Per season: field-goal attempts without usable shot coordinates, and their share."""
    counts = pbp_zone_counts(con, seasons)
    zone_cols = [f"{z}_fga" for z in ZONES]
    counts = counts.assign(total=counts[[*zone_cols, "unknown_fga"]].sum(axis=1))
    out = counts.groupby("season", as_index=False).agg(
        unknown_fga=("unknown_fga", "sum"), total_fga=("total", "sum")
    )
    out["share"] = out["unknown_fga"] / out["total_fga"]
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
) -> None:
    """Fit roles and systems on the training seasons and write every file the report reads."""
    seasons = [*TRAIN_SEASONS, *HELDOUT_SEASONS]
    role_config, system_config = _configs(seed, fast)
    timings: dict[str, float] = {}
    outputs_dir.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db), read_only=True)
    try:
        with _timed(timings, "segments"):
            team_games = played_team_games(con, seasons)
            bref = load_bref_coaches(seasons)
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
            if "box" in system_tiers:
                coverage = early_coverage(con, EARLY_SEASONS, systems.possession_coef)
                coverage.to_parquet(outputs_dir / COVERAGE_FILE, index=False)
            if "pbp" in system_tiers:
                first = SYSTEM_TIER_FIRST_SEASON["pbp"]
                pbp_seasons = [s for s in seasons if s >= first]
                pbp_unknown_share(con, pbp_seasons).to_parquet(
                    outputs_dir / PBP_UNKNOWN_FILE, index=False
                )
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
            "roles": json.loads((outputs_dir / "roles_summary.json").read_text()),
            "systems": json.loads((outputs_dir / "systems_summary.json").read_text()),
        },
    )


def _write_problems(outputs_dir: Path, problems: Sequence[str]) -> None:
    _write_json(outputs_dir / PROBLEMS_FILE, list(problems))


# ------------------------------------------------------------------ report helpers


def _fmt(value: object, spec: str = ".3f") -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return format(value, spec)


def _md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(out)


def verdict(diff: float, baseline: str) -> str:
    """Plain sentence fragment for a held-out difference (model minus baseline, nats/unit)."""
    if diff > 0:
        return f"beats {baseline} by {diff:.3f} nats/unit"
    if diff < 0:
        return f"**loses to {baseline}** by {-diff:.3f} nats/unit"
    return f"equals {baseline} ({diff:.3f} nats/unit)"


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
    return "\n\n".join(
        [
            "### Top 10 BIC configurations\n\n"
            + _md_table(["k", "cov_type", "bic", "Δbic", "icl", "converged", "degenerate"], rows),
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
    return "\n\n".join(
        [
            "### Cluster sizes\n\n"
            + _md_table(["cluster", "name", share_label, "n_units (hard)"], size_rows),
            "### Centroids (raw units, posterior-weighted)\n\n"
            + _md_table(["feature", *(f"cluster {c}" for c in clusters)], raw_rows),
            "### Most distinctive transformed features (largest |z_mean|)\n\n" + _bullets(lines),
        ]
    )


def _heldout_rows(records: Sequence[Mapping[str, Any]], with_pca: bool) -> str:
    headers = ["season", "n_units", "model", "baseline", "diff", "vs baseline"]
    if with_pca:
        headers += ["se_diff", "pca_baseline", "diff_pca", "se_diff_pca", "vs PCA-Gaussian"]
    rows = []
    for r in records:
        row: list[object] = [
            r["season"],
            r["n_units"],
            _fmt(r["model"]),
            _fmt(r["baseline"]),
            _fmt(r["diff"]),
            "beats" if r["diff"] > 0 else "**loses**" if r["diff"] < 0 else "ties",
        ]
        if with_pca:
            d = r["diff_pca"]
            row += [
                _fmt(r.get("se_diff")),
                _fmt(r["pca_baseline"]),
                _fmt(d),
                _fmt(r.get("se_diff_pca")),
                "beats" if d > 0 else "**loses**" if d < 0 else "ties",
            ]
        rows.append(row)
    return _md_table(headers, rows)


def _heldout_section(records: Sequence[Mapping[str, Any]], k: int, with_pca: bool) -> str:
    out = "### Held-out mean log-likelihood (nats/unit, original space)\n\n"
    pooled = next((r for r in records if r["season"] == "pooled"), None)
    if pooled is None:
        return out + "No held-out units."
    out += _heldout_rows(records, with_pca) + "\n\n"
    out += (
        f"Pooled over {pooled['n_units']} held-out units, the chosen model "
        f"{verdict(pooled['diff'], 'baseline')} (the K=1 Gaussian baseline)."
    )
    if with_pca:
        if k == 1:
            out += (
                " With K=1 the model is the PCA-Gaussian by construction, so its difference "
                "to the PCA-Gaussian baseline is 0."
            )
        else:
            out += (
                f" It {verdict(pooled['diff_pca'], 'PCA-Gaussian baseline')} "
                "(K=1 Gaussian on the PCA scores plus the residual term)."
            )
    return out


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


def _roles_section(tier: str, t: Mapping[str, Any], out: Path, names: Names) -> str:
    model = f"roles_{tier}"
    assign = pd.read_parquet(out / "roles_assign.parquet")
    rows = assign[assign["tier"] == tier]
    cent = pd.read_parquet(out / "roles_centroids.parquet")
    cent = cent[cent["tier"] == tier]
    grid = pd.read_parquet(out / "roles_bic.parquet")
    grid = grid[grid["tier"] == tier]
    first, last, n_seasons = rows["season"].min(), rows["season"].max(), rows["season"].nunique()
    info = [
        f"Tier: {tier}",
        f"Seasons: {first} to {last} ({n_seasons} seasons with defined units)",
        f"Units: {t['n_units']} (undefined: {t['n_undefined']}, excluded)",
        f"Chosen: K={t['k']}, {t['cov_type']}",
        f"Mean max-posterior: {rows['max_post'].mean():.3f}",
        f"Split-half ARI: {_fmt(t['split_half_ari'])}",
    ]
    parts = [
        f"## Roles: {tier} tier",
        _model_header(info, t["warnings"]),
        _bic_sections(grid, t["top3"]),
        _centroid_sections(cent, "minutes_share", "minutes share", model, names),
        _heldout_section(t["heldout_loglik"], t["k"], with_pca=False),
    ]
    mapping = _read_optional(out / "roles_mapping.parquet")
    if mapping is not None and (mapping["tier"] == tier).any():
        parts.append(_mapping_section(mapping[mapping["tier"] == tier], "roles", model, names))
    return "\n\n".join(parts)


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
        f"Seasons: train {train[0]} to {train[-1]} ({len(train)}), "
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


def _style_axes_section(models: Sequence[Mapping[str, Any]], names: Names) -> str:
    parts = ["## Style axes"]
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


def _system_change_rows(assign: pd.DataFrame, side: str, tier: str, n_axes: int) -> pd.DataFrame:
    seg = assign[
        (assign["side"] == side) & (assign["tier"] == tier) & (assign["unit"] == "segment")
    ]
    axes = [f"axis_{j + 1}" for j in range(n_axes)]
    rows: list[dict[str, Any]] = []
    for _, grp in seg.groupby(["season", "team_id"], sort=True):
        ordered = grp.sort_values("segment")
        for (_, a), (_, b) in zip(ordered.iterrows(), ordered.iloc[1:].iterrows(), strict=False):
            if int(b["segment"]) - int(a["segment"]) != 1:
                continue
            delta = b[axes].to_numpy(dtype=float) - a[axes].to_numpy(dtype=float)
            rows.append(
                {
                    "season": a["season"],
                    "team": a["team_abbreviation"],
                    "from_coach": a["coach"],
                    "to_coach": b["coach"],
                    "from_cluster": int(a["cluster"]),
                    "to_cluster": int(b["cluster"]),
                    "system_change": bool(b["system_change"]),
                    "deltas": delta,
                    "distance": float(np.sqrt(np.sum(delta**2))),
                }
            )
    return pd.DataFrame(rows)


def _system_changes_section(models: Sequence[Mapping[str, Any]], out: Path) -> str:
    assign = pd.read_parquet(out / "systems_assign.parquet")
    parts = [
        "## System changes",
        "Each row is a coach change: two consecutive coach segments of one team-season. The "
        "shift is the difference in style-axis scores (later minus earlier segment) and the "
        "distance is its Euclidean length over the interpretable axes. Sorted by distance, "
        "largest first.",
    ]
    for m in models:
        side, tier, n_axes = m["side"], m["tier"], m["pa_axes"]
        head = f"### System changes: {side} side, {tier} tier"
        if tier == "full":
            parts.append(head + "\n\nCoach segments are not available for the full tier.")
            continue
        changes = _system_change_rows(assign, side, tier, n_axes)
        if n_axes == 0 or changes.empty:
            parts.append(head + "\n\nNo coach changes with style-axis scores.")
            continue
        changes = changes.sort_values(
            ["distance", "season", "team"], ascending=[False, True, True], kind="stable"
        )
        rows = [
            (
                r["season"],
                r["team"],
                f"{r['from_coach']} → {r['to_coach']}",
                f"{r['from_cluster']} → {r['to_cluster']}",
                r["system_change"],
                *(f"{d:+.2f}" for d in r["deltas"]),
                f"{r['distance']:.3f}",
            )
            for r in changes.to_dict("records")
        ]
        headers = [
            "season",
            "team",
            "coach change",
            "cluster",
            "system_change",
            *(f"Δaxis_{j + 1}" for j in range(n_axes)),
            "distance",
        ]
        parts.append(f"{head}\n\n{len(rows)} coach changes.\n\n" + _md_table(headers, rows))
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


def _xtab_section(xtab: pd.DataFrame, names: Names) -> str:
    positions = sorted(p for p in xtab["position"].unique() if p != _UNKNOWN_POSITION)
    if (xtab["position"] == _UNKNOWN_POSITION).any():
        positions.append(_UNKNOWN_POSITION)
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


def _pbp_section(pbp: pd.DataFrame) -> str:
    rows = [
        (r["season"], int(r["unknown_fga"]), int(r["total_fga"]), f"{r['share']:.2%}")
        for r in pbp.to_dict("records")
    ]
    return (
        "## PBP unknown-coordinate share\n\n"
        "Field-goal attempts whose shot coordinates are missing or unusable; they are counted "
        "as unknown, never assigned to a zone.\n\n"
        + _md_table(["season", "unknown FGA", "total FGA", "share"], rows)
    )


def _method_notes(heldout: Sequence[str]) -> str:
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
            "censored value, not a missing tier, and biases shares downward by at most "
            "10 / total possessions.",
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
    parts = [*header, _method_notes(held)]
    parts += [_roles_section(t, v, outputs_dir, names) for t, v in s["roles"]["tiers"].items()]
    models = sorted(
        s["systems"]["models"],
        key=lambda m: (ALL_SYSTEM_TIERS.index(m["tier"]), SIDES.index(m["side"])),
    )
    parts += [_systems_section(m, outputs_dir, names) for m in models]
    xtab = _read_optional(outputs_dir / XTAB_FILE)
    if xtab is not None:
        parts.append(_xtab_section(xtab, names))
    parts.append(_style_axes_section(models, names))
    parts.append(_system_changes_section(models, outputs_dir))
    problems = json.loads((outputs_dir / PROBLEMS_FILE).read_text())
    parts.append(_coach_section(problems))
    pbp = _read_optional(outputs_dir / PBP_UNKNOWN_FILE)
    if pbp is not None:
        parts.append(_pbp_section(pbp))
    coverage = _read_optional(outputs_dir / COVERAGE_FILE)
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
    parser.add_argument("--db", type=Path, default=ROOT / "data/simnba.duckdb")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--names", type=Path, default=DEFAULT_NAMES)
    parser.add_argument("--fast", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    tiers = _parse_tiers(args.system_tiers, parser)
    if not args.report_only:
        run_fit(
            db=args.db,
            models_dir=args.models_dir,
            outputs_dir=args.outputs_dir,
            seed=args.seed,
            system_tiers=tiers,
            fast=args.fast,
        )
    text = render_report(args.outputs_dir, args.names)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text)
    print(args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
