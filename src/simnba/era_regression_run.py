"""Era regression runner and report: fit, held-out check, worked examples and the written report.

``python -m simnba.era_regression_run --stage train`` fits the 11 box stats on training players,
chooses the suggested method from training cross-validation, translates the worked example and
Jordan's what-if, writes the model JSON and Parquet tables, and renders the report.
``--stage heldout`` loads the model, refuses it when its inputs changed, back-tests the held-out
players against rank matching, pace-only and raw carry-over, checks those three baselines against
Phase 5's translation summary, writes the held-out tables and appends one line to
``heldout_runs.jsonl``. ``--report-only`` renders the report from files alone, so it is
byte-identical on every re-run.

Tier: box (game logs) only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from simnba import era_data
from simnba import era_regression as er
from simnba import era_translate as et
from simnba.config import DUCKDB_PATH, REPORTS_GENERATED_DIR, ROOT, SEED, season_range
from simnba.exposure import COUNT_STATS
from simnba.phase2 import DEFAULT_OUTPUTS_DIR as PHASE2_OUTPUTS_DIR
from simnba.report_util import (
    bullets,
    fmt,
    fmt_diff,
    git_commit,
    interval,
    md_table,
    write_json,
    write_parquet,
)
from simnba.stats_util import usable, verdict, wilson

DEFAULT_PHASE5_DIR = ROOT / "outputs/phase5"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs/era_regression"
DEFAULT_MODELS_DIR = ROOT / "models/era_regression"
DEFAULT_REPORT = REPORTS_GENERATED_DIR / "era_regression.md"
MODEL_FILE = "era_regression.json"
HELDOUT_LOG = "heldout_runs.jsonl"
TIERS = ["box"]
# Keys hashed into fit_sha256: the per-stat models and every league input they were fitted on.
HASH_KEYS = ("models", "league_means", "league_env", "eras", "heldout_players")

# Season labels of the worked example and the what-if; the real values are the plan's.
SOURCE_SEASON = "1995-96"
TARGET_SEASON = "2023-24"
EXAMPLE_TEAM = 1610612741
EXAMPLE_TOP = 8
JORDAN_ID = 893
WHATIF_SEASONS: tuple[str, ...] = ("1985-86", "2003-04", "2015-16", "2023-24")
THIN_SEASONS: tuple[str, ...] = ("1983-84", "1984-85")
# The top decile of source rates is a reporting split, not a fit input.
TOP_RATE_SHARE = 0.9
NOMINAL_TEXT = "95%"

PHASE5_COLUMNS = {"pred_rank": "rmse_model", "pred_pace": "rmse_b2", "pred_raw": "rmse_b1"}
BASELINE_PRED = {"rank": "pred_rank", "pace": "pred_pace", "raw": "pred_raw"}
BASELINES = (("rank", "rank matching"), ("pace", "pace-only"), ("raw", "raw carry-over"))
VERDICT_METHOD = {"beats": "regression", "loses to": "rank", "ties": "either"}
STAT_LABELS = {
    "fga": "FGA",
    "fg3a": "3PA",
    "fta": "FTA",
    "ast": "AST",
    "oreb": "OREB",
    "dreb": "DREB",
    "tov": "TOV",
    "stl": "STL",
    "blk": "BLK",
    "pf": "PF",
    "pts": "PTS",
}
ENV_LABELS = {"pace": "pace", "ortg": "ORtg", "fg3_pct": "3P%", "fg3a_share": "3PA share"}
PRECISION = 1e-9


# ------------------------------------------------------------------ fit hash and model file


def fit_sha256(inputs: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of the hashed keys (models, league averages, eras, ids)."""
    text = json.dumps(
        {key: inputs[key] for key in HASH_KEYS},
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_model(models_dir: Path) -> dict[str, Any]:
    """Read the model JSON; a missing file means the train stage has not run."""
    path = models_dir / MODEL_FILE
    if not path.is_file():
        raise FileNotFoundError(f"no model at {path}: run --stage train first")
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return payload


def _f(value: Any) -> float:
    """Float of a pandas cell; the stubs type ``.loc`` cells too loosely for ``float`` alone."""
    return float(value)


def _finite_or_none(value: Any) -> float | None:
    return None if pd.isna(value) else float(value)


def _means_json(means: Mapping[str, pd.Series], seasons: Sequence[str]) -> dict[str, Any]:
    return {stat: {s: float(means[stat][s]) for s in seasons} for stat in COUNT_STATS}


def _env_json(env: pd.DataFrame, seasons: Sequence[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in seasons:
        row = {str(k): v for k, v in env.loc[s].to_dict().items()}
        values: dict[str, Any] = {k: _finite_or_none(row[k]) for k in er.ENV}
        values["n_used"] = int(row["n_used"])
        out[s] = values
    return out


# ------------------------------------------------------------------ data


def _seasons() -> list[str]:
    return era_data.check_era_seasons(season_range(era_data.ERA_FIRST, era_data.ERA_LAST))


@dataclass(frozen=True)
class _Data:
    box: pd.DataFrame
    env: pd.DataFrame
    means: dict[str, pd.Series]
    team: list[int]


def _team_players(con: duckdb.DuckDBPyConnection) -> list[int]:
    found = con.execute(
        "SELECT DISTINCT player_id FROM raw_leaguegamelog__p WHERE season = ? AND team_id = ? "
        'AND "min" > 0',
        [era_data.check_era_seasons([SOURCE_SEASON])[0], EXAMPLE_TEAM],
    ).fetchall()
    return [int(row[0]) for row in found]


def _read_data(db: Path, phase2_dir: Path, seasons: list[str]) -> _Data:
    coef = era_data.load_possession_coef(phase2_dir)
    con = duckdb.connect(str(db), read_only=True)
    try:
        box = era_data.player_season_box(con, seasons)
        env = er.league_env(con, seasons, coef)
        team = _team_players(con)
    finally:
        con.close()
    means = {stat: er.league_means(box, stat) for stat in COUNT_STATS}
    return _Data(box=box, env=env, means=means, team=team)


@dataclass(frozen=True)
class _Split:
    heldout: frozenset[int]
    train: frozenset[int]


def _split(box: pd.DataFrame, seed: int) -> _Split:
    ids = sorted({int(p) for p in box.loc[box["minutes"] > 0, "player_id"]})
    heldout = era_data.heldout_players(ids, seed=seed)
    return _Split(heldout=heldout, train=frozenset(ids) - heldout)


def _read_phase5(phase5_dir: Path, heldout: frozenset[int], seasons: list[str]) -> dict[str, int]:
    """Phase 5's era of each season; its held-out list must equal ``era_data.heldout_players``."""
    table = pd.read_parquet(phase5_dir / "eras.parquet")
    eras = {str(s): int(e) for s, e in zip(table["season"], table["era_id"], strict=True)}
    listed = frozenset(
        int(p) for p in pd.read_parquet(phase5_dir / "heldout_players.parquet")["player_id"]
    )
    if listed != heldout:
        raise ValueError(
            f"held-out list in {phase5_dir} differs from era_data.heldout_players "
            f"({len(listed ^ heldout)} ids differ)"
        )
    missing = [s for s in seasons if s not in eras]
    if missing:
        raise ValueError(f"Phase 5 eras lack seasons {missing}")
    return {s: eras[s] for s in seasons}


def _inputs_json(
    data: _Data, split: _Split, eras: Mapping[str, int], seasons: list[str]
) -> dict[str, Any]:
    return {
        "league_means": _means_json(data.means, seasons),
        "league_env": _env_json(data.env, seasons),
        "eras": dict(eras),
        "heldout_players": sorted(split.heldout),
    }


# ------------------------------------------------------------------ fitting and suggestion


def suggest_method(gain: float, se: float) -> str:
    """Method fixed from training CV: regression or rank outside the tie band, else either.

    ``gain`` is the regression's MSE advantage over rank (positive favours the regression).
    A missing SE gives ``either``.
    """
    if not usable(se):
        return "either"
    return VERDICT_METHOD[verdict(gain, se)]


def _rmse(frame: pd.DataFrame, col: str) -> float:
    err = (frame[col].to_numpy(dtype=np.float64) - frame["y"].to_numpy(dtype=np.float64)) ** 2
    return math.sqrt(float(np.average(err, weights=frame["weight"].to_numpy(dtype=np.float64))))


def _fit_all(
    data: _Data, split: _Split, eras: Mapping[str, int], seed: int
) -> tuple[dict[str, er.EraRegression], pd.DataFrame, dict[str, pd.DataFrame]]:
    models: dict[str, er.EraRegression] = {}
    cvs: list[pd.DataFrame] = []
    units: dict[str, pd.DataFrame] = {}
    for stat in COUNT_STATS:
        model, cv, unit = er.fit_regression(
            data.box, stat, split.train, data.env, data.means[stat], eras, seed=seed
        )
        models[stat] = model
        cvs.append(cv.assign(stat=stat))
        units[stat] = unit
    cv_all = pd.concat(cvs, ignore_index=True)[["stat", "lam", "mse", "rmse", "n"]]
    return models, cv_all, units


def _suggested_frame(units: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for stat in COUNT_STATS:
        u = units[stat]
        mse_reg, mse_rank, gain, se, z = et.weighted_comparison(
            u["y"], u["weight"], u["pred_regression"], u["pred_rank"], u["player_id"]
        )
        rows.append(
            {
                "stat": stat,
                "rmse_regression": math.sqrt(mse_reg),
                "rmse_rank": math.sqrt(mse_rank),
                "rmse_pace": _rmse(u, "pred_pace"),
                "gain": gain,
                "se": se,
                "z": z,
                "suggested": suggest_method(gain, se),
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ worked example and what-if


def _rank_point(
    refs: Mapping[str, et.Reference], rate: float, minutes: float, member: bool
) -> float:
    """Rank matching from the source season to the target season (member or outsider mid-rank)."""
    source = refs[SOURCE_SEASON]
    u = source.member_midrank([rate]) if member else source.outsider_midrank([rate], [minutes])
    return float(refs[TARGET_SEASON].quantile(u)[0])


def _example(data: _Data, split: _Split, models: Mapping[str, er.EraRegression]) -> pd.DataFrame:
    season = data.box.loc[data.box["season"] == SOURCE_SEASON]
    top = (
        season.loc[season["player_id"].isin(data.team)]
        .sort_values(["minutes", "player_id"], ascending=[False, True])
        .head(EXAMPLE_TOP)
    )
    if top.empty:
        raise ValueError(f"no team {EXAMPLE_TEAM} players in {SOURCE_SEASON}")
    rows: list[dict[str, Any]] = []
    nan = math.nan
    for stat in COUNT_STATS:
        r = et.rates(data.box, stat)
        refs = et.build_refs(r, split.train)
        src_rows = r.loc[r["season"] == SOURCE_SEASON].set_index("player_id")
        src = er.league_state(data.env, data.means[stat], SOURCE_SEASON)
        tgt = er.league_state(data.env, data.means[stat], TARGET_SEASON)
        for player in top.to_dict("records"):
            pid = int(player["player_id"])
            member = pid not in split.heldout
            base = {
                "player_id": pid,
                "player_name": str(player["player_name"]),
                "minutes": float(player["minutes"]),
                "member": member,
                "stat": stat,
            }
            if pid not in src_rows.index:
                rows.append(
                    {
                        **base,
                        "source_rate": nan,
                        "reg_point": nan,
                        "reg_lo": nan,
                        "reg_hi": nan,
                        "rank_point": nan,
                    }
                )
                continue
            rate = _f(src_rows.loc[pid, "rate"])
            minutes = _f(src_rows.loc[pid, "weight"])
            point, lo, hi = models[stat].predict(rate, minutes, src, tgt)
            rank = _rank_point(refs, rate, minutes, member)
            rows.append(
                {
                    **base,
                    "source_rate": rate,
                    "reg_point": point,
                    "reg_lo": lo,
                    "reg_hi": hi,
                    "rank_point": rank,
                }
            )
    return pd.DataFrame(rows)


def _whatif(data: _Data, models: Mapping[str, er.EraRegression]) -> pd.DataFrame:
    """Jordan's source-season rates into the listed seasons and into made-up 2023-24 leagues."""
    env_src = {k: _f(data.env.loc[SOURCE_SEASON, k]) for k in er.ENV}
    env_tgt = {k: _f(data.env.loc[TARGET_SEASON, k]) for k in er.ENV}
    rows: list[dict[str, Any]] = []
    for stat in COUNT_STATS:
        r = et.rates(data.box, stat)
        jordan = r.loc[(r["season"] == SOURCE_SEASON) & (r["player_id"] == JORDAN_ID)]
        src = er.league_state(data.env, data.means[stat], SOURCE_SEASON)
        tgt_mean = float(data.means[stat][TARGET_SEASON])
        scenarios: list[tuple[str, str, str, er.LeagueState]] = [
            (season, "season", "", er.league_state(data.env, data.means[stat], season))
            for season in WHATIF_SEASONS
        ]
        for key in er.ENV:
            made = er.LeagueState(mean=tgt_mean, env={**env_tgt, key: env_src[key]})
            label = f"made-up: {ENV_LABELS[key]} at {SOURCE_SEASON}"
            scenarios.append((label, "made-up league", key, made))
        for label, kind, changed, tgt in scenarios:
            if jordan.empty:
                rate = minutes = point = lo = hi = math.nan
            else:
                rate = float(jordan["rate"].iloc[0])
                minutes = float(jordan["weight"].iloc[0])
                point, lo, hi = models[stat].predict(rate, minutes, src, tgt)
            rows.append(
                {
                    "scenario": label,
                    "kind": kind,
                    "env_changed": changed,
                    "stat": stat,
                    "source_rate": rate,
                    "minutes": minutes,
                    "target_mean": tgt.mean,
                    "point": point,
                    "lo": lo,
                    "hi": hi,
                }
            )
    return pd.DataFrame(rows)


def _totals(data: _Data, models: Mapping[str, er.EraRegression]) -> pd.DataFrame:
    """Total effect 1995-96 to 2023-24 for a player at the league average and at twice it."""
    rows = []
    for stat in COUNT_STATS:
        r = et.rates(data.box, stat)
        minutes = float(np.median(r.loc[r["season"] == SOURCE_SEASON, "weight"]))
        src = er.league_state(data.env, data.means[stat], SOURCE_SEASON)
        tgt = er.league_state(data.env, data.means[stat], TARGET_SEASON)
        point_avg, _, _ = models[stat].predict(src.mean, minutes, src, tgt)
        point_double, _, _ = models[stat].predict(2.0 * src.mean, minutes, src, tgt)
        rows.append(
            {
                "stat": stat,
                "source_mean": src.mean,
                "target_mean": tgt.mean,
                "minutes": minutes,
                "point_average": point_avg,
                "point_double": point_double,
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ held-out


def _check_phase5(units: pd.DataFrame, phase5: pd.DataFrame) -> None:
    """Rank, pace-only and raw RMSEs and pair counts must equal Phase 5's to 1e-9."""
    for stat in COUNT_STATS:
        rows = phase5.loc[phase5["stat"] == stat]
        if len(rows) != 1:
            raise ValueError(f"Phase 5 translation summary has {len(rows)} rows for {stat}")
        u = units.loc[units["stat"] == stat]
        if len(u) != int(rows["n_pairs"].iloc[0]):
            raise ValueError(
                f"{stat}: {len(u)} held-out pairs, Phase 5 has {int(rows['n_pairs'].iloc[0])}"
            )
        for pred, col in PHASE5_COLUMNS.items():
            ours = _rmse(u, pred)
            theirs = float(rows[col].iloc[0])
            if abs(ours - theirs) > PRECISION:
                raise ValueError(
                    f"{stat}: {pred} RMSE {ours!r} differs from Phase 5 {col} {theirs!r}"
                )


def _summary_row(stat: str, u: pd.DataFrame) -> dict[str, Any]:
    n = len(u)
    covered = (u["y"] >= u["lo"]) & (u["y"] <= u["hi"])
    k = int(covered.sum())
    cov_lo, cov_hi = wilson(k, n)
    row: dict[str, Any] = {
        "stat": stat,
        "n": n,
        "n_players": int(u["player_id"].nunique()),
        "rmse_regression": _rmse(u, "pred_regression"),
        "rmse_rank": _rmse(u, "pred_rank"),
        "rmse_pace": _rmse(u, "pred_pace"),
        "rmse_raw": _rmse(u, "pred_raw"),
        "n_covered": k,
        "coverage": k / n,
        "coverage_lo": cov_lo,
        "coverage_hi": cov_hi,
    }
    for key, col in BASELINE_PRED.items():
        _, _, gain, se, z = et.weighted_comparison(
            u["y"], u["weight"], u["pred_regression"], u[col], u["player_id"]
        )
        row |= {
            f"gain_{key}": gain,
            f"se_{key}": se,
            f"z_{key}": z,
            f"verdict_{key}": verdict(gain, se),
        }
    return row


def _summary_frame(units: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [_summary_row(stat, units.loc[units["stat"] == stat]) for stat in COUNT_STATS]
    )


GROUP_LABELS = {"top": "top 10% of source rates", "rest": "other source rates"}


def coverage_by_rank(units: pd.DataFrame) -> pd.DataFrame:
    """Coverage of the top decile of source rates and of the rest, split within stat, pooled."""
    parts = []
    for _, u in units.groupby("stat", sort=False):
        cut = float(np.quantile(u["pred_raw"], TOP_RATE_SHARE))
        parts.append(u.assign(group=np.where(u["pred_raw"] >= cut, "top", "rest")))
    both = pd.concat(parts, ignore_index=True)
    rows = []
    for group in ("top", "rest"):
        g = both.loc[both["group"] == group]
        n = len(g)
        k = int(((g["y"] >= g["lo"]) & (g["y"] <= g["hi"])).sum())
        lo, hi = wilson(k, n) if n else (math.nan, math.nan)
        rows.append(
            {
                "group": group,
                "label": GROUP_LABELS[group],
                "n": n,
                "n_players": int(g["player_id"].nunique()),
                "n_covered": k,
                "coverage": k / n if n else math.nan,
                "coverage_lo": lo,
                "coverage_hi": hi,
            }
        )
    return pd.DataFrame(rows)


def loss_sentence(summary: pd.DataFrame) -> str:
    """The first sentence of the summary: every stat the regression loses to, per baseline."""
    parts = []
    any_loss = False
    for key, label in BASELINES:
        losing = [
            STAT_LABELS[s] for s in summary.loc[summary[f"verdict_{key}"] == "loses to", "stat"]
        ]
        any_loss = any_loss or bool(losing)
        parts.append(f"{label} ({', '.join(losing) if losing else 'none'})")
    if not any_loss:
        return "The regression loses to none of the three baselines on held-out players."
    return "On held-out players the regression loses to " + "; ".join(parts) + "."


def _counts_sentence(summary: pd.DataFrame) -> str:
    bits = []
    for key, label in BASELINES:
        v = summary[f"verdict_{key}"]
        bits.append(
            f"against {label} it beats {int((v == 'beats').sum())}, "
            f"ties {int((v == 'ties').sum())} and loses to {int((v == 'loses to').sum())}"
        )
    return f"Counts over {len(summary)} stats: " + "; ".join(bits) + "."


def _write_heldout(
    args: argparse.Namespace,
    data: _Data,
    split: _Split,
    eras: Mapping[str, int],
    payload: Mapping[str, Any],
    models: Mapping[str, er.EraRegression],
) -> None:
    units = pd.concat(
        [
            er.backtest_units(
                data.box,
                stat,
                models[stat],
                split.train,
                split.heldout,
                data.env,
                data.means[stat],
                eras,
            )
            for stat in COUNT_STATS
        ],
        ignore_index=True,
    )
    phase5 = pd.read_parquet(args.phase5_dir / "translation_summary.parquet")
    _check_phase5(units, phase5)
    out = args.outputs_dir
    write_parquet(units, out / "units.parquet")
    write_parquet(_summary_frame(units), out / "summary.parquet")
    write_parquet(coverage_by_rank(units), out / "coverage_rank.parquet")
    record = {
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "fit_sha256": payload["fit_sha256"],
        "n_pairs": len(units),
        "n_heldout_players": len(split.heldout),
        "phase5_check": f"rank, pace-only and raw RMSEs equal Phase 5 to {PRECISION:g}",
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / HELDOUT_LOG).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


# ------------------------------------------------------------------ stages


def run_train(args: argparse.Namespace) -> None:
    """Fit all stats on training players, write the model, tables and the report."""
    started = time.perf_counter()
    seasons = _seasons()
    data = _read_data(args.db, args.phase2_dir, seasons)
    split = _split(data.box, args.seed)
    eras = _read_phase5(args.phase5_dir, split.heldout, seasons)
    models, cv, units = _fit_all(data, split, eras, args.seed)
    suggested = _suggested_frame(units)
    example = _example(data, split, models)
    whatif = _whatif(data, models)
    totals = _totals(data, models)

    models_json = {stat: m.to_dict() for stat, m in models.items()}
    inputs = _inputs_json(data, split, eras, seasons)
    payload: dict[str, Any] = {
        "seed": args.seed,
        "tiers": TIERS,
        "train_seasons": seasons,
        "git_commit": git_commit(),
        "wall_seconds": round(time.perf_counter() - started, 2),
        "n_train_players": len(split.train),
        "n_heldout_players": len(split.heldout),
        "models": models_json,
        **inputs,
    }
    payload["fit_sha256"] = fit_sha256(payload)
    write_json(args.models_dir / MODEL_FILE, payload)

    out = args.outputs_dir
    write_parquet(cv, out / "cv.parquet")
    write_parquet(suggested, out / "suggested.parquet")
    write_parquet(example, out / "example.parquet")
    write_parquet(whatif, out / "whatif.parquet")
    write_parquet(totals, out / "totals.parquet")
    _write_report(args)


def run_heldout(args: argparse.Namespace) -> None:
    """Score the held-out players once, after checking the model against the current inputs."""
    payload = _load_model(args.models_dir)
    seasons = _seasons()
    data = _read_data(args.db, args.phase2_dir, seasons)
    split = _split(data.box, args.seed)
    eras = _read_phase5(args.phase5_dir, split.heldout, seasons)
    current = {"models": payload["models"], **_inputs_json(data, split, eras, seasons)}
    if fit_sha256(current) != payload["fit_sha256"]:
        raise ValueError(
            "model inputs changed or the model file was edited: fit_sha256 does not match; "
            "rerun --stage train"
        )
    models = {stat: er.EraRegression.from_dict(payload["models"][stat]) for stat in COUNT_STATS}
    _write_heldout(args, data, split, eras, payload, models)
    _write_report(args)


def _write_report(args: argparse.Namespace) -> None:
    text = render_report(args.outputs_dir, args.models_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    print(args.report)


# ------------------------------------------------------------------ report


@dataclass(frozen=True)
class _HeldOut:
    summary: pd.DataFrame
    coverage: pd.DataFrame
    record: dict[str, Any]


def _read_log(outputs_dir: Path) -> list[dict[str, Any]]:
    path = outputs_dir / HELDOUT_LOG
    if not path.is_file():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines]


def _heldout_result(
    outputs_dir: Path, payload: Mapping[str, Any], records: list[dict[str, Any]]
) -> _HeldOut | None:
    """Held-out tables, but only when the latest run was for this model."""
    if not records or records[-1]["fit_sha256"] != payload["fit_sha256"]:
        return None
    return _HeldOut(
        summary=pd.read_parquet(outputs_dir / "summary.parquet"),
        coverage=pd.read_parquet(outputs_dir / "coverage_rank.parquet"),
        record=records[-1],
    )


def _lam_text(value: Any) -> str:
    """Lambda as text; the model stores an infinite lambda as the string ``"inf"``."""
    return "none (environment block dropped)" if value == "inf" else format(float(value), "g")


def _coverage_text(row: Mapping[Any, Any]) -> str:
    return (
        f"{fmt(row['coverage'], '.1%')} "
        f"(Wilson {interval(row['coverage_lo'], row['coverage_hi'], '.1%')})"
    )


def _summary_section(held: _HeldOut | None) -> str:
    head = "## 1. Summary"
    if held is None:
        return (
            f"{head}\n\nThe held-out stage has not run for this model, "
            "so no comparison is reported."
        )
    s = held.summary
    lo_row = s.iloc[int(s["coverage"].to_numpy().argmin())].to_dict()
    hi_row = s.iloc[int(s["coverage"].to_numpy().argmax())].to_dict()
    coverage = (
        f"Interval coverage of the nominal {NOMINAL_TEXT} interval runs from "
        f"{_coverage_text(lo_row)} ({STAT_LABELS[lo_row['stat']]}) to "
        f"{_coverage_text(hi_row)} ({STAT_LABELS[hi_row['stat']]})."
    )
    return "\n\n".join([head, loss_sentence(s), _counts_sentence(s), coverage])


def _how_section() -> str:
    items = [
        "League average: each stat's average per 36 minutes in a season, over every player, "
        "held-out players included.",
        "Shift: how far a player's rate moves with the change in the league's average.",
        "Stretch: how far that move is scaled by the player's own rate relative to the average.",
        "Extra averages: pace, ORtg, 3P% and the 3PA share, each standardised, with a ridge "
        "penalty (lambda) chosen by hiding whole eras.",
        "Ageing left out: age and regression to the mean are fitted in their own block and are "
        "not used when translating.",
    ]
    note = (
        "The stretch is fitted on observed rates. That is right for translating an observed rate, "
        "not a player's true talent."
    )
    return "\n\n".join(["## 2. How it works", bullets(items), note])


def _heldout_section(held: _HeldOut | None) -> str:
    head = "## 3. Held-out"
    if held is None:
        return f"{head}\n\nHeld-out: not run yet for this model."
    s = held.summary
    rmse_rows = [
        [
            STAT_LABELS[r["stat"]],
            r["n"],
            r["n_players"],
            fmt(r["rmse_regression"]),
            fmt(r["rmse_rank"]),
            fmt(r["rmse_pace"]),
            fmt(r["rmse_raw"]),
        ]
        for r in s.to_dict("records")
    ]
    rmse = md_table(
        [
            "Stat",
            "Pairs",
            "Players",
            "RMSE regression",
            "RMSE rank",
            "RMSE pace-only",
            "RMSE raw carry-over",
        ],
        rmse_rows,
    )
    cmp_rows = []
    for r in s.to_dict("records"):
        cells = [
            f"{fmt_diff(r[f'gain_{k}'])} (SE {fmt_diff(r[f'se_{k}'])}, "
            f"z {fmt(r[f'z_{k}'], '.2f')}) {r[f'verdict_{k}']}"
            for k, _ in BASELINES
        ]
        cmp_rows.append([STAT_LABELS[r["stat"]], *cells])
    comparisons = md_table(["Stat", "vs rank", "vs pace-only", "vs raw carry-over"], cmp_rows)
    cov_rows = [
        [STAT_LABELS[r["stat"]], r["n"], r["n_covered"], _coverage_text(r)]
        for r in s.to_dict("records")
    ]
    coverage = md_table(["Stat", "Pairs", "Covered", "Coverage (Wilson)"], cov_rows)
    rank_rows = [
        [GROUP_LABELS[g["group"]], g["n"], g["n_players"], _coverage_text(g)]
        for g in held.coverage.to_dict("records")
    ]
    rank_cov = md_table(["Source rates", "Pairs", "Players", "Coverage (Wilson)"], rank_rows)
    return "\n\n".join(
        [
            head,
            "Gain is the regression's MSE advantage over the baseline, so positive favours the "
            "regression. Verdicts use a 1.96 SE band.",
            rmse,
            comparisons,
            'The point answers "same season, other league". The interval covers an actual later '
            "season, with ageing and regression to the mean included, so it is lopsided for stars.",
            coverage,
            "Coverage for the top decile of source rates and for the rest, split within each stat "
            "and pooled over stats. Pairs share players, so the Wilson ends are too narrow.",
            rank_cov,
        ]
    )


def _coefficients_section(payload: Mapping[str, Any], totals: pd.DataFrame) -> str:
    models = payload["models"]
    head = "## 4. Coefficients"
    main_rows = [
        [
            STAT_LABELS[s],
            fmt(m["shift"]),
            fmt(m["stretch"]),
            _lam_text(m["lam"]),
            fmt(m["var_coef"]["distance"], ".4g"),
        ]
        for s, m in models.items()
    ]
    main = md_table(["Stat", "Shift", "Stretch", "Lambda", "Interval distance term"], main_rows)
    env_cols = list(er.ENV)
    env_rows = [
        [
            STAT_LABELS[s],
            *(fmt(m["env_coef"][k]) for k in env_cols),
            *(fmt(m["env_rel_coef"][k]) for k in env_cols),
        ]
        for s, m in models.items()
    ]
    env_head = [
        "Stat",
        *(ENV_LABELS[k] for k in env_cols),
        *(f"rel x {ENV_LABELS[k]}" for k in env_cols),
    ]
    env = md_table(env_head, env_rows)
    first = next(iter(models.values()))
    sd = ", ".join(f"{ENV_LABELS[k]} {fmt(first['env_sd'][k], '.3f')}" for k in env_cols)
    total_rows = [
        [
            STAT_LABELS[r["stat"]],
            fmt(r["source_mean"]),
            fmt(r["target_mean"]),
            fmt(r["point_average"]),
            fmt(r["point_double"]),
        ]
        for r in totals.to_dict("records")
    ]
    total = md_table(
        [
            "Stat",
            f"{SOURCE_SEASON} average",
            f"{TARGET_SEASON} average",
            f"{SOURCE_SEASON} average player in {TARGET_SEASON}",
            f"{SOURCE_SEASON} double-average player in {TARGET_SEASON}",
        ],
        total_rows,
    )
    distance_zero = [STAT_LABELS[s] for s, m in models.items() if m["var_coef"]["distance"] == 0]
    distance_text = (
        "The interval does not widen with league distance for: " + ", ".join(distance_zero) + "."
        if distance_zero
        else "The interval widens with league distance for every stat."
    )
    notes = [
        f"One unit of an environment coefficient is one standard deviation of that average across "
        f"seasons ({sd}). The rel x terms scale with how far the player sits above or below his "
        "league's average.",
        "With a finite lambda, shift and stretch are partial effects and must not be read alone. "
        "The total effect table gives the translation as a whole.",
        "A made-up league that changes only one average, relative to 2023-24, uses only that "
        "average's partial effect.",
        distance_text,
    ]
    return "\n\n".join(
        [
            head,
            main,
            env,
            "Total effect, " + SOURCE_SEASON + " to " + TARGET_SEASON + ":",
            total,
            bullets(notes),
        ]
    )


def _disagreements(suggested: pd.DataFrame, summary: pd.DataFrame) -> list[str]:
    verdicts = dict(zip(summary["stat"], summary["verdict_rank"], strict=True))
    out = []
    for r in suggested.to_dict("records"):
        if r["suggested"] == "either":
            continue
        implied = VERDICT_METHOD[verdicts[r["stat"]]]
        if implied != r["suggested"]:
            out.append(
                f"{STAT_LABELS[r['stat']]}: suggested {r['suggested']}, "
                f"but the held-out verdict against rank is '{verdicts[r['stat']]}'"
            )
    return out


def _suggested_section(
    payload: Mapping[str, Any],
    suggested: pd.DataFrame,
    cv: pd.DataFrame,
    held: _HeldOut | None,
) -> str:
    models = payload["models"]
    rows = [
        [
            STAT_LABELS[r["stat"]],
            _lam_text(models[r["stat"]]["lam"]),
            fmt(r["rmse_regression"]),
            fmt(r["rmse_rank"]),
            fmt(r["rmse_pace"]),
            f"{fmt_diff(r['gain'])} (SE {fmt_diff(r['se'])}, z {fmt(r['z'], '.2f')})",
            r["suggested"],
        ]
        for r in suggested.to_dict("records")
    ]
    table = md_table(
        [
            "Stat",
            "Lambda",
            "RMSE regression",
            "RMSE rank",
            "RMSE pace-only",
            "Gain vs rank",
            "Suggested",
        ],
        rows,
    )
    grid_rows = []
    for stat in COUNT_STATS:
        sub = cv.loc[cv["stat"] == stat]
        grid_rows.append([STAT_LABELS[stat], *(fmt(v) for v in sub["rmse"])])
    grid = md_table(["Stat", *(_lam_text(v) for v in cv["lam"].unique())], grid_rows)
    fixed = (
        "The suggested method was fixed from training cross-validation before the held-out run; "
        'held-out scores did not change it. "Either" means the gain is inside the 1.96 SE band.'
    )
    if held is None:
        check = "The held-out stage has not run, so there is no held-out verdict to compare."
    else:
        bad = _disagreements(suggested, held.summary)
        check = (
            "Suggestion and held-out verdict disagree for: " + "; ".join(bad) + "."
            if bad
            else "Every definite suggestion agrees with the held-out verdict against rank."
        )
    return "\n\n".join(
        [
            "## 5. Training CV and suggested method",
            fixed,
            table,
            "Training CV RMSE by lambda (the chosen lambda is the model's):",
            grid,
            check,
        ]
    )


def _example_section(example: pd.DataFrame) -> str:
    rows = [
        [
            r["player_name"],
            "member" if r["member"] else "held-out",
            STAT_LABELS[r["stat"]],
            fmt(r["source_rate"]),
            f"{fmt(r['reg_point'])} {interval(r['reg_lo'], r['reg_hi'], '.3f')}",
            fmt(r["rank_point"]),
        ]
        for r in example.to_dict("records")
    ]
    table = md_table(
        [
            "Player",
            "Status",
            "Stat",
            f"{SOURCE_SEASON} rate",
            f"Regression {TARGET_SEASON} [lo, hi]",
            f"Rank {TARGET_SEASON}",
        ],
        rows,
    )
    text = (
        f"The top {EXAMPLE_TOP} players by {SOURCE_SEASON} minutes on team {EXAMPLE_TEAM}, "
        f"translated into {TARGET_SEASON}. Regression and rank sit side by side. Only the "
        "regression has an interval, and that interval is for a season's observed rate."
    )
    return "\n\n".join(["## 6. Worked example", text, table])


def _whatif_section(whatif: pd.DataFrame) -> str:
    stats = list(COUNT_STATS)
    first = whatif.loc[whatif["stat"] == stats[0]]
    rows: list[list[object]] = []
    observed = [STAT_LABELS[s] for s in stats]
    rates = [
        fmt(
            whatif.loc[
                (whatif["stat"] == s) & (whatif["scenario"] == first["scenario"].iloc[0]),
                "source_rate",
            ].iloc[0]
        )
        for s in stats
    ]
    rows.append([f"observed {SOURCE_SEASON}", *rates])
    for scenario in first["scenario"]:
        cells = []
        for s in stats:
            r = whatif.loc[(whatif["stat"] == s) & (whatif["scenario"] == scenario)].iloc[0]
            cells.append(f"{fmt(r['point'], '.2f')} {interval(r['lo'], r['hi'], '.2f')}")
        rows.append([scenario, *cells])
    table = md_table(["Scenario", *observed], rows)
    text = (
        "Michael Jordan (player 893). Cells are the point with its interval. The made-up leagues "
        f"keep each stat's own {TARGET_SEASON} average and put one environment average back to "
        f"its {SOURCE_SEASON} value. Relative to {TARGET_SEASON} each changes only one average, so "
        "each uses only that average's partial effect."
    )
    return "\n\n".join(["## 7. What-if", text, table])


def _limits_section(
    payload: Mapping[str, Any], records: list[dict[str, Any]], held: _HeldOut | None
) -> str:
    env = payload["league_env"]
    thin = [
        f"{s} has {env[s]['n_used']} team-games with pace inputs" for s in THIN_SEASONS if s in env
    ]
    no_pace = [s for s, v in env.items() if v["pace"] is None]
    n_with_pace = len(env) - len(no_pace)
    n_stats = len(payload["models"])
    items = [
        "Disclosure: these held-out players were already scored for the Phase 5 method, and the "
        "idea for this model came after seeing that rank lost to pace-only there. This is not a "
        "fresh test.",
        "Risks: ageing and league trends both move with time. The nuisance block separates them "
        "only as far as players of different ages lived through the same league change.",
        f"Only {n_with_pace} seasons carry the extra league averages, so they are weakly "
        "pinned down. A made-up league far from any real season is extrapolation, and the "
        "distance term widens its interval.",
        "Multiplying rare stats (blocks, 3PA) by a league ratio overshoots. The stretch term is "
        "there for that, and it is fitted on observed rates.",
        *(f"Thin season: {t}." for t in thin),
        f"Seasons without pace, excluded (no pair uses them): {', '.join(no_pace) or 'none'}.",
        "Each stat is fitted alone. Translated points are not forced to agree with FGA, FTA "
        "or 3P%.",
        "Rates are per 36 minutes, not per game.",
        "The interval is for a season's observed rate, not for a player's true talent. The point "
        'answers "same season, other league"; the interval covers an actual later season with '
        "ageing and regression to the mean included, so it is lopsided for stars.",
        f"{n_stats * len(BASELINES)} comparisons ({n_stats} stats x {len(BASELINES)} baselines) "
        "are reported with no correction for multiplicity.",
        f"Held-out runs recorded in {HELDOUT_LOG}: {len(records)}.",
        "Data tier: box (game logs) only.",
    ]
    return "\n\n".join(["## 8. Limits", bullets(items)])


def _provenance_section(
    payload: Mapping[str, Any], records: list[dict[str, Any]], held: _HeldOut | None
) -> str:
    seasons = payload["train_seasons"]
    items = [
        f"Seed: {payload['seed']}. Tiers: {', '.join(payload['tiers'])}.",
        f"Training seasons: {seasons[0]} to {seasons[-1]}. Training players: "
        f"{payload['n_train_players']}. Held-out players: {payload['n_heldout_players']}.",
        f"Train stage: commit {payload['git_commit']}, {fmt(payload['wall_seconds'], '.1f')} s.",
    ]
    if held is None:
        items.append("Held-out stage: not run for this model.")
    else:
        rec = held.record
        items.append(
            f"Held-out stage: commit {rec['git_commit']}, {rec['n_pairs']} pairs, "
            f"{rec['phase5_check']}."
        )
    items.append(f"Model fit_sha256: {payload['fit_sha256']}.")
    items.append(
        f"Held-out runs recorded: {len(records)}. Numbers come from the Parquet files and the "
        "model JSON; rounding is for display only."
    )
    return "\n\n".join(["## 9. Provenance", bullets(items)])


def render_report(outputs_dir: Path, models_dir: Path) -> str:
    """Render the report from the model JSON and the Parquet tables alone (no clock, no git)."""
    payload = _load_model(models_dir)
    records = _read_log(outputs_dir)
    held = _heldout_result(outputs_dir, payload, records)
    out = outputs_dir
    parts = [
        "# Era regression: translate a player by the league's averages",
        _summary_section(held),
        _how_section(),
        _heldout_section(held),
        _coefficients_section(payload, pd.read_parquet(out / "totals.parquet")),
        _suggested_section(
            payload,
            pd.read_parquet(out / "suggested.parquet"),
            pd.read_parquet(out / "cv.parquet"),
            held,
        ),
        _example_section(pd.read_parquet(out / "example.parquet")),
        _whatif_section(pd.read_parquet(out / "whatif.parquet")),
        _limits_section(payload, records, held),
        _provenance_section(payload, records, held),
    ]
    return "\n\n".join(parts) + "\n"


# ------------------------------------------------------------------ CLI


def main(argv: list[str] | None = None) -> int:
    """CLI entry point: ``--stage train|heldout`` or ``--report-only``."""
    parser = argparse.ArgumentParser(
        prog="python -m simnba.era_regression_run", description=__doc__
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--stage", choices=("train", "heldout"))
    mode.add_argument("--report-only", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--db", type=Path, default=DUCKDB_PATH)
    parser.add_argument("--phase2-dir", type=Path, default=PHASE2_OUTPUTS_DIR)
    parser.add_argument("--phase5-dir", type=Path, default=DEFAULT_PHASE5_DIR)
    parser.add_argument("--outputs-dir", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    args = parser.parse_args(argv)
    if args.report_only:
        _write_report(args)
    elif args.stage == "train":
        run_train(args)
    else:
        run_heldout(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
