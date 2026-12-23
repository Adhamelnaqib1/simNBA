"""Era regression runner and report: fit, held-out check, worked examples and the written report.

``python -m simnba.era_regression_run --stage train`` fits the 11 box stats on training players,
chooses the suggested method from training cross-validation, translates the worked example and
Jordan's what-if, writes the model JSON and Parquet tables, and renders the report.
``--stage heldout`` loads the model, refuses it when its inputs changed, back-tests the held-out
players against rank matching, pace-only and raw carry-over, checks those three baselines against
Phase 5's translation summary, appends one line to ``heldout_runs.jsonl`` and writes the held-out
tables. ``--report-only`` renders the report from files alone, so it is byte-identical on every
re-run.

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
import numpy.typing as npt
import pandas as pd

from simnba import era_data
from simnba import era_regression as er
from simnba import era_translate as et
from simnba.config import DUCKDB_PATH, REPORTS_GENERATED_DIR, ROOT, SEED, TIE_Z, season_range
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
from simnba.stats_util import clustered_se, usable, verdict, wilson

DEFAULT_PHASE5_DIR = ROOT / "outputs/phase5"
DEFAULT_OUTPUTS_DIR = ROOT / "outputs/era_regression"
DEFAULT_MODELS_DIR = ROOT / "models/era_regression"
DEFAULT_REPORT = REPORTS_GENERATED_DIR / "era_regression.md"
MODEL_FILE = "era_regression.json"
HELDOUT_LOG = "heldout_runs.jsonl"
TRAIN_TABLES = ("cv", "suggested", "example", "whatif", "totals")
TIERS = ["box"]
FloatArray = npt.NDArray[np.float64]
# Keys hashed into fit_sha256: the per-stat models and every league input they were fitted on.
HASH_KEYS = ("models", "league_means", "league_env", "eras", "heldout_players")

# Season labels of the worked example, the what-if and the totals (plan values).
SOURCE_SEASON = "1995-96"
TARGET_SEASON = "2023-24"
EXAMPLE_TEAM = 1610612741
EXAMPLE_TEAM_NAME = "Chicago Bulls"
EXAMPLE_TOP = 8
JORDAN_ID = 893
WHATIF_SEASONS: tuple[str, ...] = ("1985-86", "2003-04", "2015-16", "2023-24")
THIN_SEASONS: tuple[str, ...] = ("1983-84", "1984-85")
# The top decile of source rates is a reporting split, not a fit input.
TOP_RATE_SHARE = 0.9
NOMINAL_TEXT = "95%"
# Made-up leagues: each entry is a label and the inputs set back to their source-season values.
MADE_UP: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("pace", ("pace",)),
    ("ORtg", ("ortg",)),
    ("3PA share", ("fg3a_share",)),
    ("3P%", ("fg3_pct",)),
    ("all four", tuple(er.ENV)),
)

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
GROUP_LABELS = {"top": "top 10% of source rates", "rest": "other source rates"}
# Stats shown with two decimals in the worked example and the what-if (small rates).
SMALL_RATE_STATS = ("stl", "blk")
PRECISION = 1e-9
# A widening below half a percent prints as 0% at whole-number precision in the coefficients table.
PRINTS_ZERO = 0.5
# Sensitivity checks (R6): files, the three checks, and the Holm family.
SENSITIVITY_TABLE = "sensitivity.parquet"
SENSITIVITY_JSON = "sensitivity.json"
CHECKS = ("own_player_out", "training_averages", "two_way_se")
CHECK_SHORT = {"own_player_out": "Own player out", "training_averages": "Training averages",
               "two_way_se": "Two-way SE"}  # fmt: skip
CHECK_TEXT = {
    "own_player_out": "Own player out: the scored player is taken out of both seasons' league "
    "averages (own stat, 3P% and 3PA share), with the shipped model.",
    "training_averages": "Training averages: the averages come from training players only, and the "
    "models are refitted on them; the baselines stay as they were.",
    "two_way_se": "Two-way SE: standard errors clustered by player and by target season, not by "
    "player alone; the predictions are the shipped ones.",
}  # fmt: skip
# Environment features rebuilt from player-game sums: (numerator, denominator) columns.
PLAYER_FEATURE_SUMS = {"fg3_pct": ("fg3m", "fg3a_pct"), "fg3a_share": ("fg3a", "fga")}
# Holm's family-wise level: the two-sided level of the tie band (TIE_Z), so no new number enters.
HOLM_ALPHA = math.erfc(TIE_Z / math.sqrt(2.0))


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


def _require_train_tables(outputs_dir: Path) -> None:
    """The held-out stage needs every table the train stage writes; checked before any scoring."""
    for name in TRAIN_TABLES:
        path = outputs_dir / f"{name}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"missing {path}: run --stage train first")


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


def _phase5_rank_lost_to_pace(phase5_dir: Path) -> list[str]:
    """Stats where Phase 5's rank matching loses to pace-only, by the same verdict as the report.

    Phase 5 stores the pace-only gain with its SE, positive when rank is better, so a loss is the
    "loses to" verdict. Stored in the model file for the disclosure; not part of ``fit_sha256``.
    """
    table = pd.read_parquet(phase5_dir / "translation_summary.parquet")
    lost = {
        str(r["stat"])
        for r in table.to_dict("records")
        if verdict(float(r["gain_b2"]), float(r["se_b2"])) == "loses to"
    }
    return [stat for stat in COUNT_STATS if stat in lost]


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
    ``either`` means regression and rank both fit within the tie band. A missing SE gives it too.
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
    """Training CV comparison of the regression with rank (gain positive favours regression)."""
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


def made_up_state(
    stat: str, keys: Sequence[str], source: er.LeagueState, target: er.LeagueState
) -> er.LeagueState:
    """The target league with the inputs in ``keys`` set to their source-season values.

    Every league average that follows from a changed input moves by definition, and nothing else
    is assumed: a pace change scales every stat's average by the pace ratio, an ORtg change scales
    points by the ORtg ratio, and a 3PA share change scales 3PA by the share ratio. Each ratio is
    source over target, so the made-up league starts from the target season.
    """
    mean = target.mean
    env = {k: target.env[k] for k in er.ENV}
    for key in keys:
        ratio = source.env[key] / target.env[key]
        env[key] = source.env[key]
        follows = (
            key == "pace"
            or (key == "ortg" and stat == "pts")
            or (key == "fg3a_share" and stat == "fg3a")
        )
        if follows:
            mean *= ratio
    return er.LeagueState(mean=mean, env=env)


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
        source = er.league_state(data.env, data.means[stat], SOURCE_SEASON)
        target = er.league_state(data.env, data.means[stat], TARGET_SEASON)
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
            point, lo, hi = models[stat].predict(rate, minutes, source, target)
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
    """Jordan's source-season rates, moved from the source league into each scenario league."""
    rows: list[dict[str, Any]] = []
    for stat in COUNT_STATS:
        r = et.rates(data.box, stat)
        jordan = r.loc[(r["season"] == SOURCE_SEASON) & (r["player_id"] == JORDAN_ID)]
        names = data.box.loc[
            (data.box["season"] == SOURCE_SEASON) & (data.box["player_id"] == JORDAN_ID),
            "player_name",
        ]
        source = er.league_state(data.env, data.means[stat], SOURCE_SEASON)
        target = er.league_state(data.env, data.means[stat], TARGET_SEASON)
        cases: list[tuple[str, str, tuple[str, ...], er.LeagueState]] = [
            (season, "season", (), er.league_state(data.env, data.means[stat], season))
            for season in WHATIF_SEASONS
        ]
        cases += [
            (
                f"{label} at {SOURCE_SEASON}",
                "made-up league",
                keys,
                made_up_state(stat, keys, source, target),
            )
            for label, keys in MADE_UP
        ]
        for scenario, kind, keys, state in cases:
            if jordan.empty:
                rate = minutes = point = lo = hi = math.nan
            else:
                rate = _f(jordan["rate"].iloc[0])
                minutes = _f(jordan["weight"].iloc[0])
                point, lo, hi = models[stat].predict(rate, minutes, source, state)
            rows.append(
                {
                    "scenario": scenario,
                    "kind": kind,
                    "changed": ",".join(keys),
                    "stat": stat,
                    "player_name": str(names.iloc[0]) if len(names) else "",
                    "source_rate": rate,
                    "minutes": minutes,
                    "league_average": state.mean,
                    **{f"env_{k}": state.env[k] for k in er.ENV},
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
        source = er.league_state(data.env, data.means[stat], SOURCE_SEASON)
        target = er.league_state(data.env, data.means[stat], TARGET_SEASON)
        point_avg, _, _ = models[stat].predict(source.mean, minutes, source, target)
        point_double, _, _ = models[stat].predict(2.0 * source.mean, minutes, source, target)
        rows.append(
            {
                "stat": stat,
                "source_mean": source.mean,
                "target_mean": target.mean,
                "minutes": minutes,
                "point_average": point_avg,
                "point_double": point_double,
            }
        )
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ held-out


def _check_phase5(units: pd.DataFrame, phase5: pd.DataFrame) -> None:
    """Rank, pace-only and raw RMSEs and the pair counts must equal Phase 5's to 1e-9."""
    for stat in COUNT_STATS:
        rows = phase5.loc[phase5["stat"] == stat]
        if len(rows) != 1:
            raise ValueError(f"Phase 5 translation summary has {len(rows)} rows for {stat}")
        u = units.loc[units["stat"] == stat]
        pairs = int(rows["n_pairs"].iloc[0])
        if len(u) != pairs:
            raise ValueError(f"{stat}: {len(u)} held-out pairs, Phase 5 has {pairs}")
        for pred, col in PHASE5_COLUMNS.items():
            ours = _rmse(u, pred)
            theirs = _f(rows[col].iloc[0])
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
                "n": n,
                "n_players": int(g["player_id"].nunique()),
                "n_covered": k,
                "coverage": k / n if n else math.nan,
                "coverage_lo": lo,
                "coverage_hi": hi,
            }
        )
    return pd.DataFrame(rows)


def _join(items: Sequence[str]) -> str:
    """'a', 'a and b', 'a, b and c'."""
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def loss_sentence(summary: pd.DataFrame) -> str:
    """The summary's first sentence: each baseline the regression loses to, and the rest."""
    lost: list[str] = []
    silent = False
    for key, label in BASELINES:
        losing = [
            STAT_LABELS[s] for s in summary.loc[summary[f"verdict_{key}"] == "loses to", "stat"]
        ]
        if losing:
            lost.append(f"{label} ({', '.join(losing)})")
        else:
            silent = True
    if not lost:
        return "The regression loses to none of the three baselines on held-out players."
    text = f"On held-out players the regression loses to {_join(lost)}."
    if silent:
        text += " It loses to no other baseline."
    return text


def _counts_sentence(summary: pd.DataFrame) -> str:
    bits = []
    for key, label in BASELINES:
        v = summary[f"verdict_{key}"]
        bits.append(
            f"against {label} it beats {int((v == 'beats').sum())}, "
            f"ties {int((v == 'ties').sum())} and loses to {int((v == 'loses to').sum())}"
        )
    return f"Counts over {len(summary)} stats: " + "; ".join(bits) + "."


def _append_log(outputs_dir: Path, record: Mapping[str, Any]) -> None:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    with (outputs_dir / HELDOUT_LOG).open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


# ------------------------------------------------------------------ sensitivity checks (R6)


def _safe_ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """num / den as float64, NaN where the denominator is zero."""
    return num.astype("float64") / den.astype("float64").where(den != 0.0)


def _player_sums(con: duckdb.DuckDBPyConnection, seasons: list[str]) -> pd.DataFrame:
    """Per season and player, the sums behind the 3P% and 3PA share, with league_features' filters.

    ``fg3a_pct`` and ``fg3m`` use the 3P% rows; ``fg3a`` and ``fga`` use the 3PA-share rows.
    """
    sql = """
        SELECT season, player_id,
               coalesce(sum(fg3m) FILTER (WHERE fg3m IS NOT NULL AND fg3a IS NOT NULL), 0)
                   AS fg3m,
               coalesce(sum(fg3a) FILTER (WHERE fg3m IS NOT NULL AND fg3a IS NOT NULL), 0)
                   AS fg3a_pct,
               coalesce(sum(fg3a) FILTER (WHERE fg3a IS NOT NULL AND fga IS NOT NULL), 0)
                   AS fg3a,
               coalesce(sum(fga) FILTER (WHERE fg3a IS NOT NULL AND fga IS NOT NULL), 0) AS fga
        FROM raw_leaguegamelog__p
        WHERE season = any(?) AND "min" > 0
        GROUP BY season, player_id
    """
    return con.execute(sql, [seasons]).df()


def _feature_table(sums: pd.DataFrame) -> pd.DataFrame:
    """3P% and 3PA share per season from the per-player sums (the league_features definitions)."""
    tot = sums.groupby("season")[["fg3m", "fg3a_pct", "fg3a", "fga"]].sum()
    out = pd.DataFrame(index=tot.index)
    out["fg3_pct"] = _safe_ratio(tot["fg3m"], tot["fg3a_pct"])
    out["fg3a_share"] = _safe_ratio(tot["fg3a"], tot["fga"])
    return out


def _own_feature(
    sums: pd.DataFrame, seasons: np.ndarray, players: np.ndarray, feature: str
) -> FloatArray:
    """The environment feature of each pair's season with that pair's player taken out."""
    num_col, den_col = PLAYER_FEATURE_SUMS[feature]
    tot = sums.groupby("season")[[num_col, den_col]].sum()
    keyed = sums.set_index(["season", "player_id"])[[num_col, den_col]]
    mine = keyed.reindex(pd.MultiIndex.from_arrays([seasons, players])).fillna(0.0)
    num = tot[num_col].reindex(seasons).to_numpy(np.float64) - mine[num_col].to_numpy(np.float64)
    den = tot[den_col].reindex(seasons).to_numpy(np.float64) - mine[den_col].to_numpy(np.float64)
    return np.where(den != 0.0, num / np.where(den != 0.0, den, 1.0), math.nan)


def _own_mean(box: pd.DataFrame, stat: str, seasons: np.ndarray, players: np.ndarray) -> FloatArray:
    """The league average of ``stat`` per 36 with each pair's player taken out (league_means)."""
    minutes = box[f"min_{stat}"]
    counted = minutes > 0.0
    frame = pd.DataFrame(
        {
            "season": box["season"],
            "player_id": box["player_id"],
            "a": box[stat].where(counted, 0.0),
            "b": minutes.where(counted, 0.0),
        }
    )
    tot = frame.groupby("season")[["a", "b"]].sum()
    mine = frame.set_index(["season", "player_id"])[["a", "b"]].reindex(
        pd.MultiIndex.from_arrays([seasons, players])
    )
    mine = mine.fillna(0.0)
    a = tot["a"].reindex(seasons).to_numpy(np.float64) - mine["a"].to_numpy(np.float64)
    b = tot["b"].reindex(seasons).to_numpy(np.float64) - mine["b"].to_numpy(np.float64)
    per36: FloatArray = 36.0 * a / b
    return per36


def _env_matrix(
    env: pd.DataFrame, seasons: np.ndarray, override: Mapping[str, FloatArray]
) -> FloatArray:
    """Environment rows in :data:`er.ENV` order; ``override`` replaces features per pair."""
    cols = [
        override[key] if key in override else env[key].reindex(seasons).to_numpy(np.float64)
        for key in er.ENV
    ]
    return np.column_stack(cols)


def _predict(
    model: er.EraRegression,
    rate: FloatArray,
    min_s: FloatArray,
    min_t: FloatArray,
    m_s: FloatArray,
    m_t: FloatArray,
    env_s: FloatArray,
    env_t: FloatArray,
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Regression point and interval for pairs, from the model's own functions (vectorised)."""
    sd = er._sd_array(model.env_sd)
    dz, distance = er._league_change(m_s, m_t, env_s, env_t, sd, model.mean_sd)
    point = er._point(model, rate, m_s, m_t, dz)
    lo, hi = er._interval(model, point, distance, min_s, min_t)
    return point, lo, hi


def _own_predictions(
    model: er.EraRegression,
    stat: str,
    units: pd.DataFrame,
    data: _Data,
    sums: pd.DataFrame,
) -> FloatArray:
    """Check 1: the shipped model with each pair's player taken out of both seasons' averages."""
    s = units["season_s"].to_numpy(dtype=object)
    t = units["season_t"].to_numpy(dtype=object)
    players = units["player_id"].to_numpy(dtype=np.int64)
    m_s = _own_mean(data.box, stat, s, players)
    m_t = _own_mean(data.box, stat, t, players)
    own_s = {k: _own_feature(sums, s, players, k) for k in PLAYER_FEATURE_SUMS}
    own_t = {k: _own_feature(sums, t, players, k) for k in PLAYER_FEATURE_SUMS}
    point, _, _ = _predict(
        model,
        units["pred_raw"].to_numpy(dtype=np.float64),
        units["min_s"].to_numpy(dtype=np.float64),
        units["min_t"].to_numpy(dtype=np.float64),
        m_s,
        m_t,
        _env_matrix(data.env, s, own_s),
        _env_matrix(data.env, t, own_t),
    )
    return point


def _training_units(
    stat: str, data: _Data, split: _Split, eras: Mapping[str, int], sums: pd.DataFrame, seed: int
) -> pd.DataFrame:
    """Check 2: averages from training players only; the models refitted in memory on them."""
    train = split.train
    env = data.env.copy()
    feat = _feature_table(sums.loc[sums["player_id"].isin(train)]).reindex(env.index)
    env["fg3_pct"] = feat["fg3_pct"]
    env["fg3a_share"] = feat["fg3a_share"]
    means = er.league_means(data.box.loc[data.box["player_id"].isin(train)], stat)
    means = means.reindex(data.means[stat].index)
    model, _, _ = er.fit_regression(data.box, stat, train, env, means, eras, seed=seed)
    return er.backtest_units(data.box, stat, model, train, split.heldout, env, means, eras)


def _two_way_se(values: FloatArray, players: np.ndarray, seasons: np.ndarray) -> float:
    """SE of the mean of ``values`` clustered by player and by season (player + season - both).

    Each term keeps its own CR1 factor. A non-positive variance gives NaN, which is reported.
    """
    both = pd.factorize(pd.Series(list(zip(players.tolist(), seasons.tolist(), strict=True))))[0]
    var = (
        clustered_se(values, players) ** 2
        + clustered_se(values, seasons) ** 2
        - clustered_se(values, both) ** 2
    )
    return math.sqrt(var) if var > 0.0 else math.nan


def _comparison(
    frame: pd.DataFrame, pred_reg: FloatArray, base: FloatArray, *, two_way: bool
) -> tuple[float, float, float, float]:
    """Return ``(rmse_regression, rmse_baseline, gain, se)``; positive gain favours regression."""
    y = frame["y"].to_numpy(dtype=np.float64)
    w = frame["weight"].to_numpy(dtype=np.float64)
    players = frame["player_id"].to_numpy(dtype=np.int64)
    seasons = frame["season_t"].to_numpy(dtype=object)
    sq_r = (pred_reg - y) ** 2
    sq_b = (base - y) ** 2
    w_sum = float(w.sum())
    mse_r = float(np.sum(w * sq_r) / w_sum)
    mse_b = float(np.sum(w * sq_b) / w_sum)
    values = len(y) * w * (sq_b - sq_r) / w_sum
    se = _two_way_se(values, players, seasons) if two_way else clustered_se(values, players)
    return math.sqrt(mse_r), math.sqrt(mse_b), mse_b - mse_r, se


def _stat_rows(
    stat: str,
    model: er.EraRegression,
    units: pd.DataFrame,
    data: _Data,
    split: _Split,
    eras: Mapping[str, int],
    sums: pd.DataFrame,
    seed: int,
    summary: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Rows of the three checks for one stat, against each baseline, with the main verdict."""
    train_units = _training_units(stat, data, split, eras, sums, seed)
    keys = ["player_id", "season_s", "season_t"]
    aligned = units.set_index(keys)
    refit = train_units.set_index(keys)["pred_regression"].reindex(aligned.index)
    if refit.isna().any():
        raise ValueError(f"{stat}: the refitted check scores different pairs than the shipped run")
    checks = {
        "own_player_out": (
            aligned.reset_index(),
            _own_predictions(model, stat, units, data, sums),
            False,
        ),
        "training_averages": (aligned.reset_index(), refit.to_numpy(dtype=np.float64), False),
        "two_way_se": (
            aligned.reset_index(),
            units["pred_regression"].to_numpy(dtype=np.float64),
            True,
        ),
    }
    main = summary.set_index("stat").loc[stat]
    rows: list[dict[str, Any]] = []
    for check in CHECKS:
        frame, pred, two_way = checks[check]
        for key, _ in BASELINES:
            rmse_r, rmse_b, gain, se = _comparison(
                frame, pred, frame[BASELINE_PRED[key]].to_numpy(dtype=np.float64), two_way=two_way
            )
            found = verdict(gain, se)
            rows.append(
                {
                    "check": check,
                    "stat": stat,
                    "baseline": key,
                    "n": len(frame),
                    "rmse_regression": rmse_r,
                    "rmse_baseline": rmse_b,
                    "gain": gain,
                    "se": se,
                    "z": gain / se if usable(se) else math.nan,
                    "verdict": found,
                    "main_verdict": str(main[f"verdict_{key}"]),
                    "changed": found != str(main[f"verdict_{key}"]),
                }
            )
    return rows


def _two_way_nonpositive(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    """Labels of the stats whose two-way SE is not a finite positive number, in stat order."""
    stats = sorted({r["stat"] for r in rows if r["check"] == "two_way_se" and not usable(r["se"])})
    return [STAT_LABELS[s] for s in stats]


def _minute_share(box: pd.DataFrame, heldout: frozenset[int]) -> dict[str, Any]:
    """Held-out players' share of each season's minutes."""
    total = box.groupby("season")["minutes"].sum()
    held = box.loc[box["player_id"].isin(heldout)].groupby("season")["minutes"].sum()
    share = (held.reindex(total.index).fillna(0.0) / total).astype("float64")
    return {
        "share_min": float(share.min()),
        "share_median": float(share.median()),
        "share_max": float(share.max()),
        "seasons": {str(k): float(v) for k, v in share.items()},
    }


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

    payload: dict[str, Any] = {
        "seed": args.seed,
        "tiers": TIERS,
        "train_seasons": seasons,
        "git_commit": git_commit(),
        "wall_seconds": round(time.perf_counter() - started, 2),
        "n_train_players": len(split.train),
        "n_heldout_players": len(split.heldout),
        "models": {stat: m.to_dict() for stat, m in models.items()},
        "phase5_rank_lost_to_pace": _phase5_rank_lost_to_pace(args.phase5_dir),
        **_inputs_json(data, split, eras, seasons),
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


def _verify_model(
    payload: Mapping[str, Any],
    data: _Data,
    split: _Split,
    eras: Mapping[str, int],
    seasons: list[str],
) -> None:
    """Refuse a model whose inputs changed or whose file was edited (fit_sha256 must match)."""
    current = {"models": payload["models"], **_inputs_json(data, split, eras, seasons)}
    if fit_sha256(current) != payload["fit_sha256"]:
        raise ValueError(
            "model inputs changed or the model file was edited: fit_sha256 does not match; "
            "rerun --stage train"
        )


def run_heldout(args: argparse.Namespace) -> None:
    """Score the held-out players once, after checking the model against the current inputs."""
    _require_train_tables(args.outputs_dir)
    payload = _load_model(args.models_dir)
    seasons = _seasons()
    data = _read_data(args.db, args.phase2_dir, seasons)
    split = _split(data.box, args.seed)
    eras = _read_phase5(args.phase5_dir, split.heldout, seasons)
    _verify_model(payload, data, split, eras, seasons)
    models = {stat: er.EraRegression.from_dict(payload["models"][stat]) for stat in COUNT_STATS}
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
    _check_phase5(units, pd.read_parquet(args.phase5_dir / "translation_summary.parquet"))
    _append_log(
        args.outputs_dir,
        {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_commit(),
            "fit_sha256": payload["fit_sha256"],
            "n_pairs": len(units),
            "n_heldout_players": len(split.heldout),
            "phase5_check": f"rank, pace-only and raw RMSEs equal Phase 5 to {PRECISION:g}",
        },
    )
    out = args.outputs_dir
    write_parquet(units, out / "units.parquet")
    write_parquet(_summary_frame(units), out / "summary.parquet")
    write_parquet(coverage_by_rank(units), out / "coverage_rank.parquet")
    _write_report(args)


def run_sensitivity(args: argparse.Namespace) -> None:
    """After-the-fact checks of the held-out result; writes its own files and changes no choice."""
    started = time.perf_counter()
    out = args.outputs_dir
    _require_train_tables(out)
    for name in ("units.parquet", "summary.parquet"):
        if not (out / name).is_file():
            raise FileNotFoundError(f"missing {out / name}: run --stage heldout first")
    payload = _load_model(args.models_dir)
    seasons = _seasons()
    data = _read_data(args.db, args.phase2_dir, seasons)
    split = _split(data.box, args.seed)
    eras = _read_phase5(args.phase5_dir, split.heldout, seasons)
    _verify_model(payload, data, split, eras, seasons)
    records = _read_log(out)
    if not records or records[-1]["fit_sha256"] != payload["fit_sha256"]:
        raise ValueError("no held-out run for this model: run --stage heldout first")
    units = pd.read_parquet(out / "units.parquet")
    summary = pd.read_parquet(out / "summary.parquet")
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        sums = _player_sums(con, seasons)
    finally:
        con.close()
    rows: list[dict[str, Any]] = []
    for stat in COUNT_STATS:
        model = er.EraRegression.from_dict(payload["models"][stat])
        rows.extend(
            _stat_rows(
                stat,
                model,
                units.loc[units["stat"] == stat].reset_index(drop=True),
                data,
                split,
                eras,
                sums,
                args.seed,
                summary,
            )
        )
    share = _minute_share(data.box, split.heldout)
    nonpositive = _two_way_nonpositive(rows)
    write_parquet(pd.DataFrame(rows), out / SENSITIVITY_TABLE)
    write_json(
        out / SENSITIVITY_JSON,
        {
            **share,
            "fit_sha256": payload["fit_sha256"],
            "two_way_nonpositive": nonpositive,
            "git_commit": git_commit(),
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "wall_seconds": round(time.perf_counter() - started, 2),
        },
    )
    _write_report(args)


def _write_report(args: argparse.Namespace) -> None:
    text = render_report(args.outputs_dir, args.models_dir)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(text, encoding="utf-8")
    print(args.report)


# ------------------------------------------------------------------ report helpers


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
    """Held-out tables, shown only when the latest logged run was for this model."""
    if not records or records[-1]["fit_sha256"] != payload["fit_sha256"]:
        return None
    return _HeldOut(
        summary=pd.read_parquet(outputs_dir / "summary.parquet"),
        coverage=pd.read_parquet(outputs_dir / "coverage_rank.parquet"),
        record=records[-1],
    )


def _ordered(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows of ``frame`` in ``COUNT_STATS`` order (the model JSON is key-sorted on disk)."""
    order = {stat: i for i, stat in enumerate(COUNT_STATS)}
    return (
        frame.assign(_order=frame["stat"].map(order)).sort_values("_order").drop(columns="_order")
    )


def _dec(stat: str) -> str:
    return ".2f" if stat in SMALL_RATE_STATS else ".1f"


def _lam_text(value: Any) -> str:
    """Lambda as text; the model stores an infinite lambda as the string ``"inf"``."""
    return "none (extra averages dropped)" if value == "inf" else format(float(value), "g")


def _coverage_text(row: Mapping[Any, Any]) -> str:
    return (
        f"{fmt(row['coverage'], '.1%')} "
        f"(Wilson {interval(row['coverage_lo'], row['coverage_hi'], '.1%')})"
    )


def _league_distance(payload: Mapping[str, Any], stat: str) -> float:
    """Standardised distance from the source to the target league, as ``_league_change`` defines."""
    model = payload["models"][stat]
    env = payload["league_env"]
    src, tgt = env[SOURCE_SEASON], env[TARGET_SEASON]
    means = payload["league_means"][stat]
    terms = [((tgt[k] - src[k]) / model["env_sd"][k]) ** 2 for k in er.ENV]
    terms.append(((means[TARGET_SEASON] - means[SOURCE_SEASON]) / model["mean_sd"]) ** 2)
    return math.sqrt(sum(terms) / (len(er.ENV) + 1))


def _widening_percent(payload: Mapping[str, Any], stat: str, totals: Mapping[Any, Any]) -> float:
    """How much wider the interval's sigma is at the league distance than at distance zero.

    Evaluated for an average player (the total-effect point) at the median minutes.
    """
    vc = payload["models"][stat]["var_coef"]
    point = _f(totals["point_average"])
    h = 2.0 * et.MINUTES_UNIT / _f(totals["minutes"])
    base = vc["const"] + vc["inv_minutes"] * h + vc["rank_sq"] * point**2
    wide = base + vc["distance"] * _league_distance(payload, stat)
    return 100.0 * (math.sqrt(wide / base) - 1.0)


def _two_sided_p(z: float) -> float:
    """Two-sided normal p-value of ``z``; a missing z (no usable SE) counts as no evidence."""
    return math.erfc(abs(z) / math.sqrt(2.0)) if math.isfinite(z) else 1.0


def holm_reject(p: Sequence[float], alpha: float) -> list[bool]:
    """Holm step-down: reject the smallest p while it is below alpha / (m - rank), then stop."""
    m = len(p)
    reject = [False] * m
    for rank, i in enumerate(sorted(range(m), key=lambda j: p[j])):
        if p[i] > alpha / (m - rank):
            break
        reject[i] = True
    return reject


@dataclass(frozen=True)
class _Sens:
    table: pd.DataFrame
    share: Mapping[str, Any]


def _sens_result(
    outputs_dir: Path, held: _HeldOut | None, payload: Mapping[str, Any]
) -> _Sens | None:
    """Sensitivity files, shown only for the model they were computed on, with a held-out run."""
    table_path = outputs_dir / SENSITIVITY_TABLE
    json_path = outputs_dir / SENSITIVITY_JSON
    if held is None or not (table_path.is_file() and json_path.is_file()):
        return None
    share: dict[str, Any] = json.loads(json_path.read_text(encoding="utf-8"))
    if share.get("fit_sha256") != payload["fit_sha256"]:
        return None
    return _Sens(table=pd.read_parquet(table_path), share=share)


def _firm_rows(summary: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """Each comparison: main verdict, Holm survival of its p-value, and agreement of the checks."""
    by_stat = summary.set_index("stat")
    keys = [(key, stat) for key, _ in BASELINES for stat in COUNT_STATS]
    p = [_two_sided_p(_f(by_stat.loc[stat, f"z_{key}"])) for key, stat in keys]
    rejects = holm_reject(p, HOLM_ALPHA)
    rows = []
    for (key, stat), rej in zip(keys, rejects, strict=True):
        verdict_main = str(by_stat.loc[stat, f"verdict_{key}"])
        seen = table.loc[(table["baseline"] == key) & (table["stat"] == stat), "verdict"]
        agree = len(seen) == len(CHECKS) and bool((seen == verdict_main).all())
        se_ok = bool(
            all(
                usable(_f(x))
                for x in table.loc[(table["baseline"] == key) & (table["stat"] == stat), "se"]
            )
        )
        firm = verdict_main != "ties" and rej and agree and se_ok
        rows.append(
            {"baseline": key, "stat": stat, "verdict": verdict_main, "holm": rej,
             "agree": agree, "se_ok": se_ok, "firm": firm}
        )  # fmt: skip
    return pd.DataFrame(rows)


def _undecided_sentence(rows: pd.DataFrame) -> str:
    """Non-firm beats and losses, grouped by baseline then verdict; empty groups are left out."""
    near = rows.loc[(rows["verdict"] != "ties") & ~rows["firm"]]
    parts = []
    for key, label in BASELINES:
        mine = near.loc[near["baseline"] == key]
        clauses = []
        for verdict_word, phrase in (("beats", "beats"), ("loses to", "loses")):
            stats = [STAT_LABELS[s] for s in mine.loc[mine["verdict"] == verdict_word, "stat"]]
            if stats:
                clauses.append(f"{phrase} on {_join(stats)}")
        if clauses:
            parts.append(f"against {label}: {', '.join(clauses)}")
    if not parts:
        return "Not firm, near the line: none."
    return "Not firm, near the line: read these as undecided: " + "; ".join(parts) + "."


def _lower_first(text: str) -> str:
    """Lower-case only the first letter, so "Two-way SE" reads "two-way SE"."""
    return text[:1].lower() + text[1:]


def _loss_in_check_sentence(table: pd.DataFrame) -> str | None:
    """A main-run tie or win that becomes a loss in some check, named per baseline and stat."""
    items = []
    for key, label in BASELINES:
        for stat in COUNT_STATS:
            mine = table.loc[(table["baseline"] == key) & (table["stat"] == stat)]
            if mine.empty or str(mine["main_verdict"].iloc[0]) == "loses to":
                continue
            losing = set(mine.loc[mine["verdict"] == "loses to", "check"])
            names = [_lower_first(CHECK_SHORT[c]) for c in CHECKS if c in losing]
            if names:
                items.append(f"to {label} on {STAT_LABELS[stat]} ({', '.join(names)})")
    if not items:
        return None
    return "In at least one check it also loses " + _join(items) + "."


def _loss_in_check_paragraphs(sens: _Sens | None) -> list[str]:
    """Section 1 sentence for losses in a check; nothing when there is none or no sensitivity."""
    if sens is None:
        return []
    text = _loss_in_check_sentence(sens.table)
    return [] if text is None else [text]


def _holm_only_sentence(rows: pd.DataFrame) -> str | None:
    """Results that keep their verdict in all three checks and miss only Holm, vs rank and pace."""
    miss = rows.loc[(rows["verdict"] != "ties") & rows["agree"] & rows["se_ok"] & ~rows["holm"]]
    parts = []
    for key, label in BASELINES:
        if key not in ("rank", "pace"):
            continue
        mine = miss.loc[miss["baseline"] == key]
        items = [
            f"{STAT_LABELS[r['stat']]} ({'beats' if r['verdict'] == 'beats' else 'loses'})"
            for r in mine.to_dict("records")
        ]
        if items:
            parts.append(f"{_join(items)} against {label}")
    if not parts:
        return None
    return _join(parts) + " hold in all three checks and miss only Holm."


def _firm_paragraphs(summary: pd.DataFrame, sens: _Sens | None) -> list[str]:
    """Section 1: the firm results, the results near the line, changed verdicts and points."""
    if sens is None:
        return ["Sensitivity checks: not run yet, so no result is called firm."]
    rows = _firm_rows(summary, sens.table)
    firm_parts = []
    for key, label in BASELINES:
        mine = rows.loc[(rows["baseline"] == key) & rows["firm"], "stat"]
        firm_parts.append(f"against {label}: {_join([STAT_LABELS[s] for s in mine]) or 'none'}")
    comparisons = len(COUNT_STATS) * len(BASELINES)
    firm = (
        f"Firm results (they survive Holm over all {comparisons} comparisons and keep their "
        "verdict in all three checks): " + "; ".join(firm_parts) + "."
    )
    undecided = _undecided_sentence(rows)
    holm_only = _holm_only_sentence(rows)
    sens_table = sens.table
    changed_parts = []
    for check in CHECKS:
        counts = []
        for key, label in BASELINES:
            pick = sens_table.loc[(sens_table["check"] == check) & (sens_table["baseline"] == key)]
            counts.append(f"{label} {int(pick['changed'].sum())}")
        changed_parts.append(f"{CHECK_SHORT[check]}: " + ", ".join(counts))
    changed = (
        f"Verdicts that change in each check, out of {len(COUNT_STATS)} stats: "
        + "; ".join(changed_parts)
        + "."
    )
    points = {
        "beats": "On points the regression beats pace-only.",
        "loses to": "On points the regression loses to pace-only.",
        "ties": "On points the regression only ties pace-only.",
    }[str(summary.set_index("stat").loc["pts", "verdict_pace"])]
    return [
        firm,
        undecided,
        *([holm_only] if holm_only else []),
        changed,
        points,
        "These held-out players were scored before for the Phase 5 method, so this is not a "
        "fresh test.",
    ]


def _lowest_rmse_sentence(summary: pd.DataFrame) -> str:
    """Per baseline, the stats where it has the lowest held-out RMSE of the four predictors."""
    cols = ["rmse_regression", "rmse_rank", "rmse_pace", "rmse_raw"]
    parts = []
    for key, label in BASELINES:
        won = [
            STAT_LABELS[r["stat"]]
            for r in _ordered(summary).to_dict("records")
            if r[f"rmse_{key}"] == min(r[c] for c in cols)
        ]
        parts.append(f"{label}: {_join(won) or 'none'}")
    return "Lowest held-out RMSE of the four predictors: " + "; ".join(parts) + "."


def _sensitivity_section(sens: _Sens | None) -> str:
    head = "## 4. Sensitivity checks (after the fact; they change no choice)"
    if sens is None:
        return f"{head}\n\nSensitivity checks: not run yet."
    table = sens.table
    tables = []
    for key, label in BASELINES:
        rows = []
        for stat in COUNT_STATS:
            mine = table.loc[(table["baseline"] == key) & (table["stat"] == stat)]
            cells = [str(mine["main_verdict"].iloc[0])]
            for check in CHECKS:
                row = mine.loc[mine["check"] == check].iloc[0]
                cells.append(
                    f"{row['verdict']} (changed)" if row["changed"] else str(row["verdict"])
                )
            rows.append([STAT_LABELS[stat], *cells])
        headers = ["Stat", "Main run", *(CHECK_SHORT[c] for c in CHECKS)]
        tables.append(f"Against {label}:\n\n" + md_table(headers, rows))
    share = sens.share
    share_text = (
        "Held-out players' share of each season's minutes: "
        f"{share['share_min']:.0%} to {share['share_max']:.0%}, median {share['share_median']:.0%}."
    )
    nonpositive = list(share.get("two_way_nonpositive", []))
    tail = (
        "Two-way SE was not positive, so it is shown as n/a and the verdict is by sign alone, for: "
        + ", ".join(nonpositive) + "."
    ) if nonpositive else "Two-way SE was positive for every stat."  # fmt: skip
    return "\n\n".join([head, bullets([CHECK_TEXT[c] for c in CHECKS]), share_text, *tables, tail])


def _multiplicity_sentence(comparisons: int, sens: _Sens | None) -> str:
    """Say what carries no correction; the firm list is the only Holm-corrected claim."""
    scope = f"{comparisons} comparisons ({len(COUNT_STATS)} stats x {len(BASELINES)} baselines)"
    if sens is None:
        return f"{scope} are reported with no correction for multiplicity."
    return (
        f"The single verdicts of the {scope} carry no correction for multiplicity; the firm list "
        f"in section 1 uses Holm over all {comparisons}."
    )


def _held_out_share_items(sens: _Sens | None) -> list[str]:
    """Limits on the averages: the held-out share, rank's lack of it, season clustering."""
    if sens is None:
        share = (
            "Held-out players are part of the league averages; their share of minutes is in "
            "section 4 once the sensitivity checks have run."
        )
    else:
        s = sens.share
        share = (
            "Held-out players are part of the league averages: they play "
            f"{s['share_min']:.0%} to {s['share_max']:.0%} of each season's minutes (median "
            f"{s['share_median']:.0%}), so the averages carry a little of the answer."
        )
    return [
        share,
        "Rank matching gets no such help: its references come from training players only. "
        "The sensitivity checks show what changes when the held-out players leave the averages.",
        "Standard errors clustered by player alone leave out error shared by a season; the "
        "two-way check adds it back.",
    ]


# ------------------------------------------------------------------ report sections


def _summary_section(held: _HeldOut | None, sens: _Sens | None) -> str:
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
    coverage += " Pairs share players, so the Wilson ends are too narrow."
    return "\n\n".join(
        [
            head,
            loss_sentence(s),
            *_loss_in_check_paragraphs(sens),
            _counts_sentence(s),
            *_firm_paragraphs(s, sens),
            coverage,
        ]
    )


def _how_section() -> str:
    items = [
        "League average: each stat's average per 36 minutes in a season, over every player, "
        "held-out players included.",
        "Shift: how far a player's rate moves with the change in the league's average.",
        "Stretch: how far that move is scaled by the player's own rate relative to the average.",
        "Extra averages: pace, ORtg, 3P% and the 3PA share, each standardised, with a ridge "
        "penalty (lambda) chosen by hiding whole eras.",
        "Age and regression to the mean are fitted as extra terms of their own and are not used "
        "when translating.",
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
    s = _ordered(held.summary)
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
        [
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
        ],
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
    coverage = md_table(
        ["Stat", "Pairs", "Covered", "Coverage (Wilson)"],
        [
            [STAT_LABELS[r["stat"]], r["n"], r["n_covered"], _coverage_text(r)]
            for r in s.to_dict("records")
        ],
    )
    rank_cov = md_table(
        ["Source rates", "Pairs", "Players", "Coverage (Wilson)"],
        [
            [GROUP_LABELS[g["group"]], g["n"], g["n_players"], _coverage_text(g)]
            for g in held.coverage.to_dict("records")
        ],
    )
    return "\n\n".join(
        [
            head,
            "Gain is the regression's MSE advantage over the baseline, so positive favours the "
            f"regression. Verdicts use a {TIE_Z} SE band.",
            rmse,
            _lowest_rmse_sentence(s),
            comparisons,
            'The point answers "same season, other league". The interval covers an actual later '
            "season, with ageing and regression to the mean included, so it is lopsided for stars.",
            "Pairs share players, so the Wilson ends are too narrow.",
            coverage,
            "Coverage for the top decile of source rates and for the rest, split within each stat "
            "and pooled over stats. Pairs share players, so the Wilson ends are too narrow.",
            rank_cov,
        ]
    )


def _coefficients_section(payload: Mapping[str, Any], totals: pd.DataFrame) -> str:
    models = payload["models"]
    totals_rows = {r["stat"]: r for r in totals.to_dict("records")}
    widen = {s: _widening_percent(payload, s, totals_rows[s]) for s in COUNT_STATS}
    head = "## 5. Coefficients"
    main = md_table(
        [
            "Stat",
            "Shift",
            "Stretch",
            "Lambda",
            f"Interval wider, {SOURCE_SEASON} to {TARGET_SEASON}",
        ],
        [
            [
                STAT_LABELS[s],
                fmt(models[s]["shift"]),
                fmt(models[s]["stretch"]),
                _lam_text(models[s]["lam"]),
                f"{widen[s]:.0f}%",
            ]
            for s in COUNT_STATS
        ],
    )
    env_cols = list(er.ENV)
    env = md_table(
        ["Stat", *(ENV_LABELS[k] for k in env_cols), *(f"rel x {ENV_LABELS[k]}" for k in env_cols)],
        [
            [
                STAT_LABELS[s],
                *(fmt(models[s]["env_coef"][k]) for k in env_cols),
                *(fmt(models[s]["env_rel_coef"][k]) for k in env_cols),
            ]
            for s in COUNT_STATS
        ],
    )
    first = models[COUNT_STATS[0]]
    sd = ", ".join(f"{ENV_LABELS[k]} {fmt(first['env_sd'][k], '.3f')}" for k in env_cols)
    total = md_table(
        [
            "Stat",
            f"{SOURCE_SEASON} average",
            f"{TARGET_SEASON} average",
            f"{SOURCE_SEASON} average player in {TARGET_SEASON}",
            f"{SOURCE_SEASON} double-average player in {TARGET_SEASON}",
        ],
        [
            [
                STAT_LABELS[s],
                fmt(totals_rows[s]["source_mean"]),
                fmt(totals_rows[s]["target_mean"]),
                fmt(totals_rows[s]["point_average"]),
                fmt(totals_rows[s]["point_double"]),
            ]
            for s in COUNT_STATS
        ],
    )
    flat = [STAT_LABELS[s] for s in COUNT_STATS if abs(widen[s]) < 0.5]
    fl = models["fg3a"]
    worked = (
        f"For 3PA the shift is {fmt(fl['shift'])} and the stretch {fmt(fl['stretch'])}. A 3PA "
        f"player at the {SOURCE_SEASON} average moves by {fmt(fl['shift'])} times the league "
        "change; a player 50% above it moves by "
        f"{fmt(fl['shift'] + 0.5 * fl['stretch'])} times the change, before the extra averages."
    )
    notes = [
        "Shift 1 and stretch 0 mean everyone moves by the league's change. Shift 1 and stretch 1 "
        "mean a rate is scaled by the league ratio.",
        worked,
        f"Extra averages: pace, ORtg, 3P% and the 3PA share. Each coefficient is for one standard "
        f"deviation of that average across seasons ({sd}).",
        "The rel x columns multiply the same effect by rel, the player's rate relative to the "
        "league average of the source season (0 at the average, 0.5 at 50% above).",
        "Lambda is the ridge penalty on the extra averages, chosen by hiding whole eras. None "
        "means they are dropped.",
        "A partial effect is the effect of one input with the others held. With a finite lambda, "
        "shift and stretch are partial effects and must not be read alone; the total effect table "
        "gives the translation as a whole.",
        "The interval column is how much wider the interval is at the league distance from "
        f"{SOURCE_SEASON} to {TARGET_SEASON} than at distance zero, for an average player at the "
        "median minutes.",
        f"The interval widens by less than {PRINTS_ZERO}% with league distance for: "
        + ", ".join(flat)
        + "."
        if flat
        else "The interval widens with league distance for every stat.",
    ]
    return "\n\n".join(
        [
            head,
            main,
            env,
            f"Total effect, {SOURCE_SEASON} to {TARGET_SEASON}:",
            total,
            bullets(notes),
        ]
    )


def _held_out_checks(suggested: pd.DataFrame, summary: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Each suggestion against the held-out verdict against rank: ``(disagree, tied)``.

    ``disagree`` lists a held-out beat or loss that points the other way, including an ``either``
    suggestion against a beat or a loss. ``tied`` lists a regression or rank suggestion that a
    held-out tie does not confirm; an ``either`` suggestion agrees with a tie.
    """
    verdicts = dict(zip(summary["stat"], summary["verdict_rank"], strict=True))
    disagree: list[str] = []
    tied: list[str] = []
    for r in _ordered(suggested).to_dict("records"):
        verdict_rank = verdicts[r["stat"]]
        label = STAT_LABELS[r["stat"]]
        if verdict_rank == "ties":
            if r["suggested"] != "either":
                tied.append(f"{label} (suggested {r['suggested']})")
        elif VERDICT_METHOD[verdict_rank] != r["suggested"]:
            disagree.append(
                f"{label} (suggested {r['suggested']}, held-out verdict against rank "
                f"'{verdict_rank}')"
            )
    return disagree, tied


def _suggested_section(
    payload: Mapping[str, Any], suggested: pd.DataFrame, cv: pd.DataFrame, held: _HeldOut | None
) -> str:
    models = payload["models"]
    s = _ordered(suggested)
    pace_best = [
        STAT_LABELS[r["stat"]]
        for r in s.to_dict("records")
        if r["rmse_pace"] < min(r["rmse_regression"], r["rmse_rank"])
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
        [
            [
                STAT_LABELS[r["stat"]],
                _lam_text(models[r["stat"]]["lam"]),
                fmt(r["rmse_regression"]),
                fmt(r["rmse_rank"]),
                fmt(r["rmse_pace"]),
                f"{fmt_diff(r['gain'])} (SE {fmt_diff(r['se'])}, z {fmt(r['z'], '.2f')})",
                r["suggested"],
            ]
            for r in s.to_dict("records")
        ],
    )
    grid = md_table(
        ["Stat", *(_lam_text(v) for v in cv["lam"].unique())],
        [
            [STAT_LABELS[stat], *(fmt(v) for v in cv.loc[cv["stat"] == stat, "rmse"])]
            for stat in COUNT_STATS
        ],
    )
    fixed = (
        "The suggestion compares the regression with rank only. "
        '"Either" means the gap between regression and rank is too small to call '
        f"(within {TIE_Z} SE), so use either one. The suggested method was fixed from training "
        "cross-validation before the held-out run; held-out scores did not change it."
    )
    lowest = (
        f"Pace-only has the lowest training CV RMSE for: {', '.join(pace_best)}."
        if pace_best
        else "Pace-only has the lowest training CV RMSE for no stat."
    )
    if held is None:
        check = "The held-out stage has not run, so there is no held-out verdict to compare."
    else:
        disagree, tied = _held_out_checks(suggested, held.summary)
        checks: list[str] = []
        if disagree:
            checks.append(
                "Suggestion and held-out verdict against rank disagree for: "
                + "; ".join(disagree)
                + "."
            )
        if tied:
            checks.append(
                "Suggested but not confirmed on held-out players (tie): " + "; ".join(tied) + "."
            )
        if not checks:
            checks.append("Every suggestion agrees with the held-out verdict against rank.")
        check = " ".join(checks)
    return "\n\n".join(
        [
            "## 6. Training CV and suggested method",
            fixed,
            table,
            lowest,
            "Training CV RMSE by lambda:",
            grid,
            check,
        ]
    )


def _example_section(example: pd.DataFrame) -> str:
    rows = []
    for r in example.to_dict("records"):
        dec = _dec(r["stat"])
        rows.append(
            [
                r["player_name"],
                "in training data" if r["member"] else "held out",
                STAT_LABELS[r["stat"]],
                fmt(r["source_rate"], dec),
                f"{fmt(r['reg_point'], dec)} {interval(r['reg_lo'], r['reg_hi'], dec)}",
                fmt(r["rank_point"], dec),
            ]
        )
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
        f"The top {EXAMPLE_TOP} players by {SOURCE_SEASON} minutes on the {SOURCE_SEASON} "
        f"{EXAMPLE_TEAM_NAME}, translated into {TARGET_SEASON}. Regression "
        "and rank sit side by side. Only the regression has an interval, and that interval is "
        'for a season\'s observed rate. The point answers "same season, other league"; the '
        "interval covers an actual later season with ageing and regression to the mean included, "
        "so it is lopsided for stars."
    )
    return "\n\n".join(["## 7. Worked example", text, table])


def _same_reason(made: Mapping[Any, Any], ref: Mapping[Any, Any], model: Mapping[str, Any]) -> str:
    """Why a made-up cell has the target season's point, in plain words.

    The stat uses a changed input when its league average moved or when the model gives the
    changed extra average a non-zero coefficient (plain or relative).
    """
    moved = abs(made["league_average"] - ref["league_average"]) >= PRECISION
    changed = [k for k in made["changed"].split(",") if k]
    weighted = any(model["env_coef"][k] != 0 or model["env_rel_coef"][k] != 0 for k in changed)
    if moved or weighted:
        return (
            "their league average or model uses the changed input, yet the rate is the same to 1e-9"
        )
    return "their own league average did not move and their model does not use the changed input"


def _same_point_lines(
    cells: Mapping[tuple[str, str], Mapping[Any, Any]],
    scenarios: Sequence[str],
    payload: Mapping[str, Any],
) -> list[str]:
    """One line per scenario: the stats whose point equals the target season's, and why."""
    lines = []
    for scenario in scenarios:
        if scenario == TARGET_SEASON:
            continue
        groups: dict[str, list[str]] = {}
        for stat in COUNT_STATS:
            r, ref = cells[(scenario, stat)], cells[(TARGET_SEASON, stat)]
            if abs(r["point"] - ref["point"]) < PRECISION:
                reason = _same_reason(r, ref, payload["models"][stat])
                groups.setdefault(reason, []).append(STAT_LABELS[stat])
        for reason, labels in groups.items():
            lines.append(f"{scenario}: {_join(labels)} keep the {TARGET_SEASON} point ({reason}).")
    return lines


def _whatif_section(payload: Mapping[str, Any], whatif: pd.DataFrame) -> str:
    stats = list(COUNT_STATS)
    cells = {(r["scenario"], r["stat"]): r for r in whatif.to_dict("records")}
    scenarios = list(dict.fromkeys(whatif["scenario"]))
    first = cells[(scenarios[0], stats[0])]
    rows: list[list[object]] = [
        [
            f"observed {SOURCE_SEASON}",
            *(fmt(cells[(scenarios[0], s)]["source_rate"], _dec(s)) for s in stats),
        ]
    ]
    has_same_interval = False
    for scenario in scenarios:
        row: list[object] = [scenario]
        for s in stats:
            r = cells[(scenario, s)]
            ref = cells[(TARGET_SEASON, s)]
            dec = _dec(s)
            text = f"{fmt(r['point'], dec)} {interval(r['lo'], r['hi'], dec)}"
            if scenario != TARGET_SEASON and abs(r["point"] - ref["point"]) < PRECISION:
                same_interval = (
                    abs(r["lo"] - ref["lo"]) < PRECISION and abs(r["hi"] - ref["hi"]) < PRECISION
                )
                has_same_interval = has_same_interval or same_interval
                marker = "same interval" if same_interval else ""
                text += f" (= {TARGET_SEASON}{', ' + marker if marker else ''})"
            row.append(text)
        rows.append(row)
    table = md_table(["Scenario", *(STAT_LABELS[s] for s in stats)], rows)
    league = payload["league_env"]
    sentences = [
        f"{first['player_name']} (player {JORDAN_ID}), {SOURCE_SEASON}. Cells are the point with "
        "its interval.",
        f"Made-up leagues start from the {TARGET_SEASON} league and set inputs back to their "
        f"{SOURCE_SEASON} values. Each league average that follows from a changed input moves by "
        "definition, and nothing else is assumed.",
        f"Pace at {SOURCE_SEASON}: every league average per 36 moves by the pace ratio, so the "
        "per-possession output of the target season is kept and only the possession count changes.",
        f"ORtg at {SOURCE_SEASON}: points per 36 move by the ORtg ratio; the other averages and "
        "the pace stay as in the target season.",
        f"3PA share at {SOURCE_SEASON}: 3PA per 36 moves by the share ratio; FGA, pace and ORtg "
        "are held.",
        f"3P% at {SOURCE_SEASON}: no league average moves (ORtg is held, so scoring is held); only "
        "the 3P% input changes.",
        f"League 3P% was {league[SOURCE_SEASON]['fg3_pct']:.1%} in {SOURCE_SEASON} and "
        f"{league[TARGET_SEASON]['fg3_pct']:.1%} in {TARGET_SEASON}, so the 3P% row barely differs "
        f"from {TARGET_SEASON}.",
        f"All four at {SOURCE_SEASON}: the pace ratio on every stat, the ORtg ratio on points and "
        "the share ratio on 3PA. The move comes from the changed league average, plus the partial "
        "effect of the changed input where the model keeps the extra averages.",
    ]
    same_lines = _same_point_lines(cells, scenarios, payload)
    parts = ["## 8. What-if", bullets(sentences), table]
    if same_lines:
        parts.append(
            f"Cells marked (= {TARGET_SEASON}) have the same point. Their interval differs because "
            "the league distance changed."
        )
        if has_same_interval:
            parts.append(
                "Cells marked same interval also have the same interval: there the stat's "
                "interval does not depend on the league distance."
            )
        parts.append(bullets(same_lines))
    return "\n\n".join(parts)


def _limits_section(
    payload: Mapping[str, Any], records: list[dict[str, Any]], sens: _Sens | None
) -> str:
    env = payload["league_env"]
    thin = [
        f"{s} has {env[s]['n_used']} team-games with pace inputs" for s in THIN_SEASONS if s in env
    ]
    no_pace = [s for s, v in env.items() if v["pace"] is None]
    n_with_pace = len(env) - len(no_pace)
    comparisons = len(COUNT_STATS) * len(BASELINES)
    lost = payload["phase5_rank_lost_to_pace"]
    clause = (
        f"rank lost to pace-only on some stats there ({_join([STAT_LABELS[s] for s in lost])})"
        if lost
        else "rank lost to pace-only on no stat there"
    )
    items = [
        "Disclosure: these held-out players were already scored for the Phase 5 method, and the "
        f"idea for this model came after seeing that {clause}. This is not a fresh test.",
        "Risks: ageing and league trends both move with time. The age terms separate them only "
        "as far as players of different ages lived through the same league change.",
        f"Only {n_with_pace} seasons carry the extra league averages, few for {len(er.ENV)} extra "
        "effects, so those effects are weakly pinned down.",
        "Scaling 3PA by the league ratio would overshoot: its fitted stretch is "
        f"{payload['models']['fg3a']['stretch']:.2f}, well below 1. That is why the stretch is "
        "fitted and not set to 1.",
        "A made-up league far from any real season is extrapolation; the interval widening for "
        "each stat is in section 5, and the stats that print 0% there widen by less than "
        f"{PRINTS_ZERO}%.",
        *(f"Thin season: {t}." for t in thin),
        f"Seasons without pace, excluded (no pair uses them): {', '.join(no_pace) or 'none'}.",
        "Each stat is fitted alone. Translated points are not forced to agree with FGA, "
        "FTA or 3P%.",
        "Rates are per 36 minutes, not per game.",
        "The interval is for a season's observed rate, not for a player's true talent.",
        *_held_out_share_items(sens),
        _multiplicity_sentence(comparisons, sens),
        f"Held-out runs recorded in {HELDOUT_LOG}: {len(records)}.",
        "Data tier: box (game logs) only.",
    ]
    return "\n\n".join(["## 9. Limits", bullets(items)])


def _provenance_section(
    payload: Mapping[str, Any], records: list[dict[str, Any]], held: _HeldOut | None
) -> str:
    seasons = payload["train_seasons"]
    env = payload["league_env"]
    no_pace = [s for s, v in env.items() if v["pace"] is None]
    no_pace_text = (
        f"No pair uses {', '.join(no_pace)}, which has no pace."
        if no_pace
        else "Every season has pace, so every season is used."
    )
    items = [
        f"Seed: {payload['seed']}. Tiers: {', '.join(payload['tiers'])}.",
        f"Training seasons: {seasons[0]} to {seasons[-1]}. {no_pace_text}",
        f"Training players: {payload['n_train_players']}. Held-out players: "
        f"{payload['n_heldout_players']}.",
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
    return "\n\n".join(["## 10. Provenance", bullets(items)])


def render_report(outputs_dir: Path, models_dir: Path) -> str:
    """Render the report from the model JSON and the Parquet tables alone (no clock, no git)."""
    payload = _load_model(models_dir)
    records = _read_log(outputs_dir)
    held = _heldout_result(outputs_dir, payload, records)
    sens = _sens_result(outputs_dir, held, payload)
    out = outputs_dir
    parts = [
        "# Era regression: translate a player by the league's averages",
        _summary_section(held, sens),
        _how_section(),
        _heldout_section(held),
        _sensitivity_section(sens),
        _coefficients_section(payload, pd.read_parquet(out / "totals.parquet")),
        _suggested_section(
            payload,
            pd.read_parquet(out / "suggested.parquet"),
            pd.read_parquet(out / "cv.parquet"),
            held,
        ),
        _example_section(pd.read_parquet(out / "example.parquet")),
        _whatif_section(payload, pd.read_parquet(out / "whatif.parquet")),
        _limits_section(payload, records, sens),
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
    mode.add_argument("--stage", choices=("train", "heldout", "sensitivity"))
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
    elif args.stage == "sensitivity":
        run_sensitivity(args)
    else:
        run_heldout(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
