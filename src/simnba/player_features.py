"""Player-season role features for each data tier.

Unit: one player-season, a traded player combined across teams. Minutes and box totals come
from the player game logs; every feature is a plain ratio of season sums (all LeagueDash
tables in the database hold ``Totals``, so no per-game rescaling is needed). A zero or missing
denominator gives NaN; nothing is imputed and no minimum-minutes cut is applied (minutes are a
weight for later tasks).

Tiers nest: ``box`` (game logs), ``shots`` (+ shot locations and usage), ``full`` (+ tracking
and Synergy play types).

``sec_per_touch`` is ``possessions.avg_sec_per_touch`` as given. ``time_of_poss * 60 /
touches`` agrees with it to its rounding (2 decimals), so the given column is used.

Synergy censoring: a (player, play type) row is only published at 10+ possessions, so a
missing row counts as 0 possessions. A player with no offensive Synergy rows has NaN shares.
"""

from collections.abc import Sequence
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from simnba.config import FIRST_SEASON, season_start_year

Tier = Literal["box", "shots", "full"]

_BOX_FEATURES = (
    "fga_pm",
    "fg3a_share",
    "fta_per_fga",
    "ast_pm",
    "oreb_pm",
    "dreb_pm",
    "stl_pm",
    "blk_pm",
    "tov_pm",
    "pf_pm",
)
_SHOT_FEATURES = ("rim_share", "paint_share", "mid_share", "corner3_share", "usg_pct")
_TRACKING_FEATURES = (
    "touches_pm",
    "sec_per_touch",
    "drives_pm",
    "cs_share",
    "pullup_share",
    "post_touch_share",
    "paint_touch_share",
    "elbow_touch_share",
    "passes_per_touch",
    "rim_dfga_pm",
)
_PLAYTYPE_FEATURES = (
    "pt_isolation",
    "pt_prballhandler",
    "pt_prrollman",
    "pt_postup",
    "pt_spotup",
    "pt_cut",
    "pt_transition",
    "pt_offrebound",
    "pt_offball_screen",
)

ROLE_FEATURES: dict[Tier, tuple[str, ...]] = {
    "box": _BOX_FEATURES,
    "shots": _BOX_FEATURES + _SHOT_FEATURES,
    "full": _BOX_FEATURES + _SHOT_FEATURES + _TRACKING_FEATURES + _PLAYTYPE_FEATURES,
}
TIER_FIRST_SEASON: dict[Tier, str] = {
    "box": FIRST_SEASON["gamelogs"],
    "shots": FIRST_SEASON["shots"],
    "full": FIRST_SEASON["tracking"],
}

_KEY = ["season", "player_id"]
_GAMELOG = "raw_leaguegamelog__p"
_SHOTLOC = "raw_leaguedashplayershotlocations__base"
_ADVANCED = "raw_leaguedashplayerstats__advanced"
_SYNERGY = "raw_synergyplaytypes__p"
_TRACKING_MEASURES = ("possessions", "drives", "catchshoot", "pullupshot", "passing", "defense")

# Synergy play type -> feature. Handoff and OffScreen merge; Misc is deliberately absent.
_PLAYTYPE_TO_FEATURE = {
    "Isolation": "pt_isolation",
    "PRBallHandler": "pt_prballhandler",
    "PRRollMan": "pt_prrollman",
    "Postup": "pt_postup",
    "Spotup": "pt_spotup",
    "Cut": "pt_cut",
    "Transition": "pt_transition",
    "OffRebound": "pt_offrebound",
    "Handoff": "pt_offball_screen",
    "OffScreen": "pt_offball_screen",
}
_SYNERGY_OFFENSIVE = "Offensive"


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """Return num / den as float, with NaN wherever the denominator is zero or missing."""
    return num.astype("float64") / den.astype("float64").where(den != 0)


def _validate(seasons: Sequence[str], tier: Tier) -> None:
    if not seasons:
        raise ValueError("seasons must not be empty")
    first = season_start_year(TIER_FIRST_SEASON[tier])
    for season in seasons:
        if season_start_year(season) < first:
            raise ValueError(
                f"season {season} is before the first {tier!r}-tier season "
                f"{TIER_FIRST_SEASON[tier]}"
            )


def _query(con: duckdb.DuckDBPyConnection, sql: str, seasons: Sequence[str]) -> pd.DataFrame:
    """Run ``sql`` (which contains one ``{marks}`` slot) with seasons as bound parameters."""
    marks = ", ".join("?" for _ in seasons)
    return con.execute(sql.format(marks=marks), list(seasons)).df()


def _leaguedash(
    con: duckdb.DuckDBPyConnection, view: str, columns: Sequence[str], seasons: Sequence[str]
) -> pd.DataFrame:
    """Load ``columns`` of a LeagueDash view; at most one row per (season, player_id)."""
    # view and columns come only from fixed internal names, never from callers.
    sql = f"SELECT season, player_id, {', '.join(columns)} FROM {view} WHERE season IN ({{marks}})"
    df = _query(con, sql, seasons)
    if df.duplicated(_KEY).any():
        raise ValueError(f"{view} has more than one row per (season, player_id)")
    return df


# Box feature -> (numerator stat, denominator stat). A feature uses only the games where every
# stat it involves is recorded (available case); minutes ("min") are always recorded.
_BOX_RATIOS: dict[str, tuple[str, str]] = {
    "fga_pm": ("fga", "min"),
    "fg3a_share": ("fg3a", "fga"),
    "fta_per_fga": ("fta", "fga"),
    **{f"{stat}_pm": (stat, "min") for stat in ("ast", "oreb", "dreb", "stl", "blk", "tov", "pf")},
}


def _gamelog_totals(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Season sums per player; per box feature, numerator and denominator over its recorded games.

    Early game logs have NULL stats in some rows. ``sum(x)`` skips NULL but the matching minutes
    would still be counted, which silently treats missing as zero; so each feature's sums are
    restricted (FILTER) to the games where all its stats are recorded. ``<f>_den_all`` is the
    same denominator over every game, for ``box_coverage``.
    """
    parts: list[str] = []
    for feat, (num, den) in _BOX_RATIOS.items():
        recorded = " AND ".join(f'"{c}" IS NOT NULL' for c in dict.fromkeys((num, den)))
        parts += [
            f'sum("{num}") FILTER (WHERE {recorded}) AS {feat}_num',
            f'sum("{den}") FILTER (WHERE {recorded}) AS {feat}_den',
            f'sum("{den}") AS {feat}_den_all',
        ]
    # Feature names and stats come only from the fixed _BOX_RATIOS table.
    sql = f"""
        SELECT season, player_id, max(player_name) AS player_name,
               sum("min") AS minutes, sum(fga) AS fga, {", ".join(parts)}
        FROM {_GAMELOG}
        WHERE season IN ({{marks}})
        GROUP BY season, player_id
        HAVING sum("min") > 0
    """
    return _query(con, sql, seasons)


def _box_features(base: pd.DataFrame) -> pd.DataFrame:
    out = base[[*_KEY, "player_name", "minutes"]].copy()
    coverage: list[pd.Series] = []
    for feat in _BOX_RATIOS:
        out[feat] = _ratio(base[f"{feat}_num"], base[f"{feat}_den"])
        total = base[f"{feat}_den_all"].astype("float64")
        # A feature whose total denominator is 0 has nothing to cover: ignore it in the min.
        coverage.append(base[f"{feat}_den"].fillna(0).astype("float64") / total.where(total > 0))
    out.insert(4, "box_coverage", pd.concat(coverage, axis=1).min(axis=1, skipna=True))
    return out


def _shot_features(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], base: pd.DataFrame
) -> pd.DataFrame:
    loc = _leaguedash(
        con,
        _SHOTLOC,
        [
            "restricted_area__fga",
            "in_the_paint_non_ra__fga",
            "mid_range__fga",
            "left_corner_3__fga",
            "right_corner_3__fga",
            "above_the_break_3__fga",
            "backcourt__fga",
        ],
        seasons,
    )
    # corner_3 is left + right, so it is not in the total.
    total = loc.drop(columns=_KEY).sum(axis=1, skipna=False)
    shares = loc[_KEY].copy()
    shares["rim_share"] = _ratio(loc["restricted_area__fga"], total)
    shares["paint_share"] = _ratio(loc["in_the_paint_non_ra__fga"], total)
    shares["mid_share"] = _ratio(loc["mid_range__fga"], total)
    shares["corner3_share"] = _ratio(loc["left_corner_3__fga"] + loc["right_corner_3__fga"], total)
    usage = _leaguedash(con, _ADVANCED, ["usg_pct"], seasons)
    return base[_KEY].merge(shares, on=_KEY, how="left").merge(usage, on=_KEY, how="left")


def _tracking_features(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], base: pd.DataFrame
) -> pd.DataFrame:
    needed = {
        "possessions": ["touches", "avg_sec_per_touch", "post_touches", "paint_touches"]
        + ["elbow_touches"],
        "drives": ["drives"],
        "catchshoot": ["catch_shoot_fga"],
        "pullupshot": ["pull_up_fga"],
        "passing": ["passes_made"],
        "defense": ["def_rim_fga"],
    }
    merged = base[[*_KEY, "minutes", "fga"]]
    for measure in _TRACKING_MEASURES:
        view = f"raw_leaguedashptstats__player__{measure}"
        merged = merged.merge(_leaguedash(con, view, needed[measure], seasons), on=_KEY, how="left")
    out = merged[_KEY].copy()
    out["touches_pm"] = _ratio(merged["touches"], merged["minutes"])
    out["sec_per_touch"] = merged["avg_sec_per_touch"].astype("float64")
    out["drives_pm"] = _ratio(merged["drives"], merged["minutes"])
    out["cs_share"] = _ratio(merged["catch_shoot_fga"], merged["fga"])
    out["pullup_share"] = _ratio(merged["pull_up_fga"], merged["fga"])
    out["post_touch_share"] = _ratio(merged["post_touches"], merged["touches"])
    out["paint_touch_share"] = _ratio(merged["paint_touches"], merged["touches"])
    out["elbow_touch_share"] = _ratio(merged["elbow_touches"], merged["touches"])
    out["passes_per_touch"] = _ratio(merged["passes_made"], merged["touches"])
    out["rim_dfga_pm"] = _ratio(merged["def_rim_fga"], merged["minutes"])
    return out


def _playtype_features(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    sql = f"""
        SELECT season, player_id, play_type, sum(poss) AS poss
        FROM {_SYNERGY}
        WHERE season IN ({{marks}}) AND type_grouping = '{_SYNERGY_OFFENSIVE}'
        GROUP BY season, player_id, play_type
    """
    rows = _query(con, sql, seasons)
    rows = rows[rows["play_type"].isin(_PLAYTYPE_TO_FEATURE)].copy()
    rows["feature"] = rows["play_type"].map(_PLAYTYPE_TO_FEATURE)
    # Missing (player, play type) cells are censored (<10 possessions) and count as 0.
    poss = rows.pivot_table(
        index=_KEY, columns="feature", values="poss", aggfunc="sum", fill_value=0
    ).reindex(columns=list(_PLAYTYPE_FEATURES), fill_value=0)
    total = poss.sum(axis=1).replace(0, np.nan)
    return poss.div(total, axis=0).astype("float64").reset_index()


def player_features(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], tier: Tier
) -> pd.DataFrame:
    """Return one row per (season, player_id) with the tier's role features.

    Columns: ``season, player_id, player_name, minutes, box_coverage, defined`` then
    ``ROLE_FEATURES[tier]``. ``defined`` is True only if every feature is finite. Box features
    are available-case: each uses only the games where its stats are recorded (early seasons have
    NULL stats), and ``box_coverage`` in [0, 1] is the smallest share of a feature's denominator
    that was recorded (1.0 for complete data; NaN if no feature has a denominator). Players
    absent from a LeagueDash or Synergy table get NaN for that table's features.

    Raises ValueError for a malformed season, a season before the tier's first season, or a
    LeagueDash table with duplicate (season, player_id) rows.
    """
    _validate(seasons, tier)
    base = _gamelog_totals(con, seasons)
    frame = _box_features(base)
    if tier in ("shots", "full"):
        frame = frame.merge(_shot_features(con, seasons, base), on=_KEY, how="left")
    if tier == "full":
        frame = frame.merge(_tracking_features(con, seasons, base), on=_KEY, how="left")
        frame = frame.merge(_playtype_features(con, seasons), on=_KEY, how="left")
    features = list(ROLE_FEATURES[tier])
    frame["defined"] = np.isfinite(frame[features].to_numpy(dtype="float64")).all(axis=1)
    cols = [*_KEY, "player_name", "minutes", "box_coverage", "defined", *features]
    return frame[cols].sort_values(_KEY).reset_index(drop=True)
