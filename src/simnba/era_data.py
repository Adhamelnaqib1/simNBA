"""Era data access: player-season box logs, league style features, pace and held-out split.

All inputs come from game logs (data tier ``["box"]``): ``raw_leaguegamelog__p`` for player
totals and league style features, and ``raw_leaguegamelog__t`` only for league pace (baseline
B2). Under the available-case rule, each stat or feature sums only over rows where all of its
inputs are non-null, with its own minutes denominator; nothing is imputed.
"""

import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from simnba.config import SEED, season_start_year, season_str
from simnba.exposure import COUNT_STATS
from simnba.games import PLAYED_PREDICATE

ERA_FIRST = "1979-80"
ERA_LAST = "2023-24"
HELDOUT_SHARE = 0.2  # user decision 2026-12-21, not a model weight

RATE_STATS: tuple[str, ...] = COUNT_STATS

FEATURES: tuple[str, ...] = (
    "pts_per240",
    "fga_per240",
    "fg3a_share",
    "fta_per_fga",
    "efg",
    "fg3_pct",
    "ft_pct",
    "oreb_share",
    "tov_per240",
    "ast_per_fgm",
    "stl_per240",
    "blk_per240",
    "pf_per240",
)

FEATURE_INPUTS: dict[str, tuple[str, ...]] = {
    "pts_per240": ("pts",),
    "fga_per240": ("fga",),
    "fg3a_share": ("fg3a", "fga"),
    "fta_per_fga": ("fta", "fga"),
    "efg": ("fgm", "fg3m", "fga"),
    "fg3_pct": ("fg3m", "fg3a"),
    "ft_pct": ("ftm", "fta"),
    "oreb_share": ("oreb", "dreb"),
    "tov_per240": ("tov",),
    "ast_per_fgm": ("ast", "fgm"),
    "stl_per240": ("stl",),
    "blk_per240": ("blk",),
    "pf_per240": ("pf",),
}

_PLAYER_LOG = "raw_leaguegamelog__p"
_TEAM_LOG = "raw_leaguegamelog__t"
_TEAM_PACE_INPUTS = ("fga", "fta", "oreb", "tov")
_TEAM_PACE_NOT_NULL = " AND ".join(f"{col} IS NOT NULL" for col in _TEAM_PACE_INPUTS)
_SYSTEMS_SUMMARY = "systems_summary.json"
_POSSESSION_COEF_KEY = "possession_coef"


def era_seasons() -> list[str]:
    """Return the 45 era seasons in ascending order (``1979-80`` through ``2023-24``)."""
    first = season_start_year(ERA_FIRST)
    last = season_start_year(ERA_LAST)
    return [season_str(year) for year in range(first, last + 1)]


def check_era_seasons(seasons: Sequence[str]) -> list[str]:
    """Validate that ``seasons`` is non-empty, well formed and within ``ERA_FIRST..ERA_LAST``."""
    if not seasons:
        raise ValueError("seasons must not be empty")
    first = season_start_year(ERA_FIRST)
    last = season_start_year(ERA_LAST)
    out: list[str] = []
    for season in seasons:
        year = season_start_year(season)
        if not (first <= year <= last):
            raise ValueError(
                f"season {season!r} is outside allowed era range {ERA_FIRST}..{ERA_LAST}"
            )
        out.append(season)
    return out


def _require_seasons(frame: pd.DataFrame, wanted: list[str], what: str) -> None:
    """Raise ValueError if any requested season is absent from ``frame``."""
    present = set(frame["season"])
    absent = [season for season in wanted if season not in present]
    if absent:
        raise ValueError(f"no {what} for seasons {absent}")


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """Return float64 ``num / den`` with NaN where ``den`` is zero or missing."""
    num_f = num.astype("float64")
    den_f = den.astype("float64")
    return num_f / den_f.where(den_f != 0.0)


def player_season_box(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Return available-case player-season box totals summed across all teams.

    One row per ``(season, player_id)`` over player-game rows with ``"min" > 0``. Each stat in
    :data:`RATE_STATS` is summed only over rows where it is non-null, with its own
    ``min_<stat>`` denominator. Shooting pairs (``fg3m_p, fg3a_p, min_fg3_p`` and
    ``ftm_p, fta_p, min_ft_p``) require both makes and attempts to be non-null. Empty sums are
    ``0.0``, never NULL. Numeric columns are ``float64``; ``player_id`` is ``int64``.

    Raises ValueError for invalid or missing seasons.
    """
    wanted = check_era_seasons(seasons)
    stat_exprs: list[str] = []
    for stat in RATE_STATS:
        stat_exprs.append(f"coalesce(sum({stat}) FILTER (WHERE {stat} IS NOT NULL), 0) AS {stat}")
        stat_exprs.append(
            f'coalesce(sum("min") FILTER (WHERE {stat} IS NOT NULL), 0) AS min_{stat}'
        )
    stat_sql = ",\n               ".join(stat_exprs)
    sql = f"""
        SELECT season,
               player_id,
               max(player_name) AS player_name,
               coalesce(sum("min"), 0) AS minutes,
               {stat_sql},
               coalesce(sum(fg3m) FILTER (WHERE fg3m IS NOT NULL AND fg3a IS NOT NULL), 0)
                   AS fg3m_p,
               coalesce(sum(fg3a) FILTER (WHERE fg3m IS NOT NULL AND fg3a IS NOT NULL), 0)
                   AS fg3a_p,
               coalesce(sum("min") FILTER (WHERE fg3m IS NOT NULL AND fg3a IS NOT NULL), 0)
                   AS min_fg3_p,
               coalesce(sum(ftm) FILTER (WHERE ftm IS NOT NULL AND fta IS NOT NULL), 0)
                   AS ftm_p,
               coalesce(sum(fta) FILTER (WHERE ftm IS NOT NULL AND fta IS NOT NULL), 0)
                   AS fta_p,
               coalesce(sum("min") FILTER (WHERE ftm IS NOT NULL AND fta IS NOT NULL), 0)
                   AS min_ft_p
        FROM {_PLAYER_LOG}
        WHERE season = any(?) AND "min" > 0
        GROUP BY season, player_id
        ORDER BY season, player_id
    """
    out = con.execute(sql, [wanted]).df()
    _require_seasons(out, wanted, "player-game rows")

    pair_cols = ["fg3m_p", "fg3a_p", "min_fg3_p", "ftm_p", "fta_p", "min_ft_p"]
    stat_cols = [col for stat in RATE_STATS for col in (stat, f"min_{stat}")]
    ordered = ["season", "player_id", "player_name", "minutes", *stat_cols, *pair_cols]
    out = out[ordered].copy()
    out["player_id"] = out["player_id"].astype("int64")
    for col in ordered[3:]:
        out[col] = out[col].astype("float64")
    return out.reset_index(drop=True)


def league_features(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Return one row per season of league style features and minute coverage fractions.

    Sums are computed over ``raw_leaguegamelog__p`` rows with ``"min" > 0``. Each feature uses
    only rows where every column in ``FEATURE_INPUTS[feature]`` is non-null; ``cov_<feature>``
    is the share of total season minutes coming from those rows. No value is imputed.

    Raises ValueError for invalid or missing seasons.
    """
    wanted = check_era_seasons(seasons)
    exprs: list[str] = ['sum("min") AS total_min']
    for feat in FEATURES:
        cond = " AND ".join(f"{col} IS NOT NULL" for col in FEATURE_INPUTS[feat])
        exprs.append(f'coalesce(sum("min") FILTER (WHERE {cond}), 0) AS min__{feat}')
        for col in FEATURE_INPUTS[feat]:
            exprs.append(f"sum({col}) FILTER (WHERE {cond}) AS {feat}__{col}")
    select_sql = ",\n               ".join(exprs)
    sql = f"""
        SELECT season,
               {select_sql}
        FROM {_PLAYER_LOG}
        WHERE season = any(?) AND "min" > 0
        GROUP BY season
        ORDER BY season
    """
    raw = con.execute(sql, [wanted]).df()
    _require_seasons(raw, wanted, "player-game rows")

    out = pd.DataFrame({"season": raw["season"]})
    out["pts_per240"] = 240.0 * _ratio(raw["pts_per240__pts"], raw["min__pts_per240"])
    out["fga_per240"] = 240.0 * _ratio(raw["fga_per240__fga"], raw["min__fga_per240"])
    out["fg3a_share"] = _ratio(raw["fg3a_share__fg3a"], raw["fg3a_share__fga"])
    out["fta_per_fga"] = _ratio(raw["fta_per_fga__fta"], raw["fta_per_fga__fga"])
    # 0.5 is the definition of eFG (a made 3-pointer is worth 1.5 two-pointers), not a weight.
    efg_num = raw["efg__fgm"].astype("float64") + 0.5 * raw["efg__fg3m"].astype("float64")
    out["efg"] = _ratio(efg_num, raw["efg__fga"])
    out["fg3_pct"] = _ratio(raw["fg3_pct__fg3m"], raw["fg3_pct__fg3a"])
    out["ft_pct"] = _ratio(raw["ft_pct__ftm"], raw["ft_pct__fta"])
    oreb_num = raw["oreb_share__oreb"].astype("float64")
    oreb_den = oreb_num + raw["oreb_share__dreb"].astype("float64")
    out["oreb_share"] = _ratio(oreb_num, oreb_den)
    out["tov_per240"] = 240.0 * _ratio(raw["tov_per240__tov"], raw["min__tov_per240"])
    out["ast_per_fgm"] = _ratio(raw["ast_per_fgm__ast"], raw["ast_per_fgm__fgm"])
    out["stl_per240"] = 240.0 * _ratio(raw["stl_per240__stl"], raw["min__stl_per240"])
    out["blk_per240"] = 240.0 * _ratio(raw["blk_per240__blk"], raw["min__blk_per240"])
    out["pf_per240"] = 240.0 * _ratio(raw["pf_per240__pf"], raw["min__pf_per240"])

    for feat in FEATURES:
        out[f"cov_{feat}"] = _ratio(raw[f"min__{feat}"], raw["total_min"])

    ordered = ["season", *FEATURES, *(f"cov_{feat}" for feat in FEATURES)]
    return out[ordered].reset_index(drop=True)


def league_pace(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], coef: float
) -> pd.DataFrame:
    """Return league pace (possessions per team per 48 minutes) from played team-games.

    Uses ``raw_leaguegamelog__t`` rows satisfying :data:`simnba.games.PLAYED_PREDICATE` with
    ``fga``, ``fta``, ``oreb`` and ``tov`` all non-null. Seasons with no usable rows remain in
    the output with ``pace = NaN`` and ``n_used = 0``.
    """
    wanted = check_era_seasons(seasons)
    sql = f"""
        SELECT season,
               count(*) AS n_played,
               count(*) FILTER (WHERE {_TEAM_PACE_NOT_NULL}) AS n_used,
               sum(fga + ? * fta - oreb + tov) FILTER (WHERE {_TEAM_PACE_NOT_NULL}) AS total_poss,
               sum("min") FILTER (WHERE {_TEAM_PACE_NOT_NULL}) AS total_min
        FROM {_TEAM_LOG}
        WHERE season = any(?) AND {PLAYED_PREDICATE}
        GROUP BY season
        ORDER BY season
    """
    raw = con.execute(sql, [coef, wanted]).df()
    all_seasons = sorted(set(wanted))
    out = pd.DataFrame({"season": all_seasons}).merge(raw, on="season", how="left")
    out["n_played"] = out["n_played"].fillna(0).astype("int64")
    out["n_used"] = out["n_used"].fillna(0).astype("int64")
    out["pace"] = 48.0 * _ratio(out["total_poss"], out["total_min"].astype("float64") / 5.0)
    return out[["season", "pace", "n_used", "n_played"]].reset_index(drop=True)


def load_possession_coef(phase2_dir: Path) -> float:
    """Read ``possession_coef`` from ``<phase2_dir>/systems_summary.json``.

    Raises FileNotFoundError if the file is absent and ValueError if it cannot be parsed or
    lacks a finite numeric ``possession_coef``.
    """
    path = Path(phase2_dir) / _SYSTEMS_SUMMARY
    if not path.is_file():
        raise FileNotFoundError(f"missing Phase 2 summary file: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict) or _POSSESSION_COEF_KEY not in payload:
        raise ValueError(f"missing {_POSSESSION_COEF_KEY!r} key in {path}")
    value = payload[_POSSESSION_COEF_KEY]
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{_POSSESSION_COEF_KEY!r} in {path} must be numeric, got {value!r}")
    coef = float(value)
    if not math.isfinite(coef):
        raise ValueError(f"{_POSSESSION_COEF_KEY!r} in {path} must be finite, got {value!r}")
    return coef


def heldout_players(
    player_ids: Iterable[int],
    *,
    share: float = HELDOUT_SHARE,
    seed: int = SEED,
) -> frozenset[int]:
    """Return a deterministic held-out player set chosen without replacement (plan M0.4)."""
    if not (0.0 < share < 1.0):
        raise ValueError(f"share must be strictly between 0 and 1, got {share!r}")
    ids = sorted({int(pid) for pid in player_ids})
    if not ids:
        raise ValueError("player_ids must not be empty")
    n_hold = round(share * len(ids))
    rng = np.random.default_rng(seed)
    chosen = rng.choice(ids, size=n_hold, replace=False)
    return frozenset(int(pid) for pid in chosen)
