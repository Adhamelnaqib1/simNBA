"""Team system features per tier, for team-seasons and for coach segments.

Every feature is a ratio of sums over the unit's games (never a mean of per-game ratios). A
zero denominator gives NaN and nothing is imputed. Possessions are estimated per team-game as
``fga + c * fta - oreb + tov`` with ``c`` fitted by :func:`fit_possession_coef` on seasons the
caller chooses (training seasons only).

Tiers nest: ``box`` (game logs), ``pbp`` (+ shot-zone shares from play-by-play), ``full``
(+ tracking, Synergy play types and rim/three-point contest shares; team-season only because
those tables exist per season, not per coach segment).

All LeagueDash, tracking and Synergy tables used here hold season totals (``Totals`` in
``param_per_mode_*``), so shares and per-possession rates are plain ratios.
"""

from collections.abc import Sequence
from typing import Literal

import duckdb
import numpy as np
import pandas as pd

from simnba.config import FIRST_SEASON, PBP_BACKFILL_FIRST_SEASON, season_start_year
from simnba.games import PLAYED_PREDICATE
from simnba.pbp_features import pbp_zone_counts

SystemTier = Literal["box", "pbp", "full"]
Side = Literal["O", "D"]

_BOX_O = ("pace", "fg3a_share", "fta_per_fga", "ast_per_fgm", "oreb_rate", "tov_per_poss")
_BOX_D = (
    "opp_fg3a_share",
    "opp_fta_per_fga",
    "opp_ast_per_fgm",
    "dreb_rate",
    "forced_tov_per_poss",
    "stl_per_poss",
    "blk_per_opp_fga",
)
_ZONE_O = ("rim_share", "paint_share", "mid_share", "corner3_share")
_ZONE_D = tuple(f"opp_{name}" for name in _ZONE_O)
_TRACKING_O = (
    "touches_per_poss",
    "sec_per_touch",
    "drives_per_poss",
    "passes_per_poss",
    "cs_share",
    "pullup_share",
    "post_touch_share",
    "paint_touch_share",
)
_PLAYTYPE = (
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
_CONTEST_D = ("rim_contest_share", "three_contest_share")

SYSTEM_FEATURES: dict[tuple[SystemTier, Side], tuple[str, ...]] = {
    ("box", "O"): _BOX_O,
    ("box", "D"): _BOX_D,
    ("pbp", "O"): _BOX_O + _ZONE_O,
    ("pbp", "D"): _BOX_D + _ZONE_D,
    ("full", "O"): _BOX_O + _ZONE_O + _TRACKING_O + _PLAYTYPE,
    ("full", "D"): _BOX_D + _ZONE_D + _PLAYTYPE + _CONTEST_D,
}
SYSTEM_TIER_FIRST_SEASON: dict[SystemTier, str] = {
    "box": FIRST_SEASON["gamelogs"],
    "pbp": PBP_BACKFILL_FIRST_SEASON,
    "full": FIRST_SEASON["tracking"],
}

_KEY = ["season", "team_id"]
_UNIT = [*_KEY, "segment"]
_GAMELOG = "raw_leaguegamelog__t"
_BASE = "raw_leaguedashteamstats__base"
_ADVANCED = "raw_leaguedashteamstats__advanced"
_SYNERGY = "raw_synergyplaytypes__t"
_TRACKING_VIEW = "raw_leaguedashptstats__team__{}"
_DEFEND_VIEW = "raw_leaguedashptteamdefend__{}"
_GL_STATS = ("fgm", "fga", "fg3a", "fta", "ast", "oreb", "dreb", "stl", "blk", "tov")
# Stats of the opponent's row that the features need (poss is added once it is computed).
_OPP_STATS = ("fgm", "fga", "fg3a", "fta", "ast", "oreb", "dreb", "tov", "poss")
_SUM_COLS = ("min5", "poss", *_GL_STATS, *(f"opp_{s}" for s in _OPP_STATS))
_ZONE_COLS = tuple(f"{z}_fga" for z in ("rim", "paint", "mid", "corner3", "ab3"))
_ZONE_SUM_COLS = (*_ZONE_COLS, *(f"opp_{c}" for c in _ZONE_COLS))
# Synergy play types: the 10 used (Misc is excluded); Handoff + OffScreen merge.
_SYNERGY_TYPES = (
    "Isolation",
    "PRBallHandler",
    "PRRollMan",
    "Postup",
    "Spotup",
    "Cut",
    "Transition",
    "OffRebound",
    "Handoff",
    "OffScreen",
)
_PLAYTYPE_SOURCES: dict[str, tuple[str, ...]] = {
    "pt_isolation": ("Isolation",),
    "pt_prballhandler": ("PRBallHandler",),
    "pt_prrollman": ("PRRollMan",),
    "pt_postup": ("Postup",),
    "pt_spotup": ("Spotup",),
    "pt_cut": ("Cut",),
    "pt_transition": ("Transition",),
    "pt_offrebound": ("OffRebound",),
    "pt_offball_screen": ("Handoff", "OffScreen"),
}
_SYNERGY_GROUPING: dict[Side, str] = {"O": "Offensive", "D": "Defensive"}


def _ratio(num: pd.Series, den: pd.Series) -> pd.Series:
    """Return num / den as float, with NaN wherever the denominator is zero or missing."""
    return num.astype("float64") / den.astype("float64").where(den != 0)


def _validate(seasons: Sequence[str], tier: SystemTier) -> None:
    if not seasons:
        raise ValueError("seasons must not be empty")
    first = season_start_year(SYSTEM_TIER_FIRST_SEASON[tier])
    for season in seasons:
        if season_start_year(season) < first:
            raise ValueError(
                f"season {season} is before the first {tier!r}-tier season "
                f"{SYSTEM_TIER_FIRST_SEASON[tier]}"
            )


def _query(con: duckdb.DuckDBPyConnection, sql: str, seasons: Sequence[str]) -> pd.DataFrame:
    """Run ``sql`` (which contains one ``{marks}`` slot) with seasons as bound parameters."""
    marks = ", ".join("?" for _ in seasons)
    return con.execute(sql.format(marks=marks), list(seasons)).df()


def fit_possession_coef(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> float:
    """Fit ``c`` in ``poss = fga + c * fta - oreb + tov`` by least squares without intercept.

    Uses team-season totals from the LeagueDash base and advanced tables, joined on
    (season, team_id): ``c = sum(fta * r) / sum(fta ** 2)`` with ``r = poss - fga + oreb - tov``.
    The caller chooses ``seasons`` (training seasons only).

    Raises ValueError for malformed or empty seasons or when no rows are found.
    """
    if not seasons:
        raise ValueError("seasons must not be empty")
    for season in seasons:
        season_start_year(season)
    for view in (_BASE, _ADVANCED):
        dupes = _query(
            con,
            f"SELECT season, team_id FROM {view} WHERE season IN ({{marks}}) "
            "GROUP BY season, team_id HAVING count(*) > 1",
            seasons,
        )
        if not dupes.empty:
            raise ValueError(f"{view} has more than one row per (season, team_id)")
    sql = f"""
        SELECT b.fga, b.fta, b.oreb, b.tov, a.poss
        FROM {_BASE} b JOIN {_ADVANCED} a ON a.season = b.season AND a.team_id = b.team_id
        WHERE b.season IN ({{marks}})
    """
    df = _query(con, sql, seasons)
    if df.empty:
        raise ValueError(f"no rows to fit the possession coefficient for seasons {list(seasons)}")
    fta = df["fta"].to_numpy(dtype="float64")
    resid = (df["poss"] - df["fga"] + df["oreb"] - df["tov"]).to_numpy(dtype="float64")
    return float(np.sum(fta * resid) / np.sum(fta * fta))


def _game_rows(con: duckdb.DuckDBPyConnection, seasons: Sequence[str], coef: float) -> pd.DataFrame:
    """One row per team-game with own and opponent stats; raises unless each game has 2 teams.

    ``complete`` is True iff both rows of the game have ``min`` and every game-log stat recorded
    (early seasons have NULL stats). Incomplete games keep their NaN stats; the callers make any
    unit containing one undefined, so a NaN never feeds a defined feature.
    """
    cols = ", ".join(f'"{c}"' for c in ("min", *_GL_STATS))
    sql = f"""
        SELECT season, team_id, team_abbreviation, game_id, game_date, {cols}
        FROM {_GAMELOG} WHERE season IN ({{marks}}) AND {PLAYED_PREDICATE}
    """
    df = _query(con, sql, seasons)
    absent = [s for s in seasons if s not in set(df["season"])]
    if absent:
        raise ValueError(f"no rows in {_GAMELOG} for seasons {absent}")
    stat_cols = ["min", *_GL_STATS]
    shape = df.groupby("game_id").agg(rows=("team_id", "size"), teams=("team_id", "nunique"))
    bad = shape[(shape["rows"] != 2) | (shape["teams"] != 2)]
    if not bad.empty:
        listed = ", ".join(f"{g} ({r} rows)" for g, r in bad["rows"].head(10).items())
        raise ValueError(f"games without exactly 2 distinct team rows in {_GAMELOG}: {listed}")
    df["row_complete"] = df[stat_cols].notna().all(axis=1)
    df["min5"] = df["min"].astype("float64") / 5
    df["poss"] = df["fga"] + coef * df["fta"] - df["oreb"] + df["tov"]
    opp_cols = [*_OPP_STATS, "row_complete"]
    opp = df[["game_id", "team_id", *opp_cols]].rename(
        columns={"team_id": "opp_team_id", **{c: f"opp_{c}" for c in opp_cols}}
    )
    out = df.merge(opp, on="game_id")
    out = out[out["team_id"] != out["opp_team_id"]].drop(columns="opp_team_id")
    out["complete"] = out["row_complete"] & out["opp_row_complete"]
    out = out.drop(columns=["row_complete", "opp_row_complete"])
    out["game_date"] = pd.to_datetime(out["game_date"])
    return out.reset_index(drop=True)


def _check_segment_coverage(games: pd.DataFrame, joined: pd.DataFrame) -> None:
    """Raise unless every game is in exactly one segment."""
    keys = [*_KEY, "game_id"]
    hits = joined.groupby(keys).size().rename("n_segments").reset_index()
    both = games[keys].merge(hits, on=keys, how="left").fillna({"n_segments": 0})
    multi = both[both["n_segments"] > 1]
    if not multi.empty:
        listed = ", ".join(f"{r.game_id} (team {r.team_id})" for r in multi.head(10).itertuples())
        raise ValueError(f"games in more than one segment: {listed}")
    none = both[both["n_segments"] == 0]
    if not none.empty:
        listed = ", ".join(f"{r.game_id} (team {r.team_id})" for r in none.head(10).itertuples())
        raise ValueError(f"games in no segment: {listed}")


def _assign_units(
    games: pd.DataFrame,
    units: Literal["team_season", "segment"],
    segments: pd.DataFrame | None,
    seasons: Sequence[str],
) -> pd.DataFrame:
    """Add ``segment`` and ``coach`` to each game; a segment match drops other games."""
    if units == "team_season":
        return games.assign(segment=0, coach=None)
    if segments is None:
        raise ValueError("units='segment' requires a segments frame")
    seg = segments[segments["season"].isin(list(seasons))][
        [*_KEY, "segment", "coach", "first_game_date", "last_game_date", "n_games"]
    ]
    joined = games.merge(seg, on=_KEY)
    first = pd.to_datetime(joined["first_game_date"])
    last = pd.to_datetime(joined["last_game_date"])
    joined = joined[(joined["game_date"] >= first) & (joined["game_date"] <= last)]
    found = joined.groupby(_UNIT).size().rename("found").reset_index()
    check = seg.merge(found, on=_UNIT, how="left").fillna({"found": 0})
    off = check[check["found"] != check["n_games"]]
    if not off.empty:
        listed = ", ".join(
            f"{r['season']}/{r['team_id']}/seg{r['segment']}: "
            f"n_games={r['n_games']}, found {int(r['found'])}"
            for r in off.head(10).to_dict("records")
        )
        raise ValueError(f"segment game counts differ from n_games: {listed}")
    _check_segment_coverage(games, joined)
    return joined.drop(columns=["first_game_date", "last_game_date", "n_games"])


def _team_abbreviations(games: pd.DataFrame) -> pd.DataFrame:
    """Most frequent game-log abbreviation per (season, team_id)."""
    counts = games.groupby([*_KEY, "team_abbreviation"]).size().rename("n").reset_index()
    counts = counts.sort_values(
        [*_KEY, "n", "team_abbreviation"], ascending=[True, True, False, True]
    )
    return counts.drop_duplicates(_KEY)[[*_KEY, "team_abbreviation"]]


def _unit_sums(games: pd.DataFrame, with_zones: bool) -> pd.DataFrame:
    """Sum the stats per unit; zone sums only count games that have PBP rows."""
    sums = games.groupby(_UNIT)[list(_SUM_COLS)].sum()
    sums["n_games"] = games.groupby(_UNIT).size()
    sums["n_games_incomplete"] = (~games["complete"]).groupby([games[c] for c in _UNIT]).sum()
    if with_zones:
        zones = games.groupby(_UNIT)[list(_ZONE_SUM_COLS)].sum()  # NaN (no PBP) sums to 0
        sums = sums.join(zones)
        sums["n_games_no_pbp"] = (~games["has_pbp"]).groupby([games[c] for c in _UNIT]).sum()
    return sums.reset_index()


def _box_features(g: pd.DataFrame, side: Side) -> pd.DataFrame:
    out = pd.DataFrame(index=g.index)
    if side == "O":
        out["pace"] = 48 * _ratio((g["poss"] + g["opp_poss"]) / 2, g["min5"])
        out["fg3a_share"] = _ratio(g["fg3a"], g["fga"])
        out["fta_per_fga"] = _ratio(g["fta"], g["fga"])
        out["ast_per_fgm"] = _ratio(g["ast"], g["fgm"])
        out["oreb_rate"] = _ratio(g["oreb"], g["oreb"] + g["opp_dreb"])
        out["tov_per_poss"] = _ratio(g["tov"], g["poss"])
    else:
        out["opp_fg3a_share"] = _ratio(g["opp_fg3a"], g["opp_fga"])
        out["opp_fta_per_fga"] = _ratio(g["opp_fta"], g["opp_fga"])
        out["opp_ast_per_fgm"] = _ratio(g["opp_ast"], g["opp_fgm"])
        out["dreb_rate"] = _ratio(g["dreb"], g["dreb"] + g["opp_oreb"])
        out["forced_tov_per_poss"] = _ratio(g["opp_tov"], g["opp_poss"])
        out["stl_per_poss"] = _ratio(g["stl"], g["opp_poss"])
        out["blk_per_opp_fga"] = _ratio(g["blk"], g["opp_fga"])
    return out


def _zone_features(g: pd.DataFrame, side: Side) -> pd.DataFrame:
    prefix = "" if side == "O" else "opp_"
    cols = {z: g[f"{prefix}{z}_fga"] for z in ("rim", "paint", "mid", "corner3", "ab3")}
    total = (
        cols["rim"] + cols["paint"] + cols["mid"] + cols["corner3"] + cols["ab3"]
    )  # unknown_fga is deliberately not part of the denominator
    out = pd.DataFrame(index=g.index)
    for zone in ("rim", "paint", "mid", "corner3"):
        out[f"{prefix}{zone}_share"] = _ratio(cols[zone], total)
    return out


def _team_table(
    con: duckdb.DuckDBPyConnection, view: str, columns: Sequence[str], seasons: Sequence[str]
) -> pd.DataFrame:
    """Load ``columns`` of a team-level view; at most one row per (season, team_id)."""
    # view and columns come only from fixed internal names, never from callers.
    sql = f"SELECT season, team_id, {', '.join(columns)} FROM {view} WHERE season IN ({{marks}})"
    df = _query(con, sql, seasons)
    if df.duplicated(_KEY).any():
        raise ValueError(f"{view} has more than one row per (season, team_id)")
    return df


def _synergy_shares(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], side: Side
) -> pd.DataFrame:
    """Share of the 10 used play types per team-season; NaN if any of the 10 rows is missing."""
    sql = f"""
        SELECT season, team_id, play_type, poss FROM {_SYNERGY}
        WHERE season IN ({{marks}}) AND type_grouping = '{_SYNERGY_GROUPING[side]}'
    """
    rows = _query(con, sql, seasons)
    if rows.duplicated([*_KEY, "play_type"]).any():
        raise ValueError(f"{_SYNERGY} has more than one row per (season, team_id, play_type)")
    rows = rows[rows["play_type"].isin(_SYNERGY_TYPES)]
    # Team rows are not censored, so a missing play type is a data error: leave NaN.
    poss = rows.pivot(index=_KEY, columns="play_type", values="poss").reindex(
        columns=list(_SYNERGY_TYPES)
    )
    total = poss.sum(axis=1, skipna=False)
    out = pd.DataFrame(index=poss.index)
    for name in _PLAYTYPE:
        out[name] = _ratio(poss[list(_PLAYTYPE_SOURCES[name])].sum(axis=1, skipna=False), total)
    return out.reset_index()


def _full_features(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], sums: pd.DataFrame, side: Side
) -> pd.DataFrame:
    """Tracking, Synergy and contest features, aligned to the rows of ``sums``."""
    base = sums[_KEY]
    shares = _synergy_shares(con, seasons, side)
    if side == "D":
        overall = _team_table(con, _DEFEND_VIEW.format("overall"), ["d_fga"], seasons)
        rim = _team_table(con, _DEFEND_VIEW.format("less_than_6ft"), ["fga_lt_06"], seasons)
        three = _team_table(con, _DEFEND_VIEW.format("3_pointers"), ["fg3a"], seasons)
        merged = (
            base.merge(overall, on=_KEY, how="left")
            .merge(rim, on=_KEY, how="left")
            .merge(three, on=_KEY, how="left")
        )
        out = base.copy()
        out["rim_contest_share"] = _ratio(merged["fga_lt_06"], merged["d_fga"])
        out["three_contest_share"] = _ratio(merged["fg3a"], merged["d_fga"])
        return out.merge(shares, on=_KEY, how="left")
    needed = {
        "possessions": ["touches", "avg_sec_per_touch", "post_touches", "paint_touches"],
        "drives": ["drives"],
        "passing": ["passes_made"],
        "catchshoot": ["catch_shoot_fga"],
        "pullupshot": ["pull_up_fga"],
    }
    merged = sums[[*_KEY, "poss", "fga"]]
    for measure, columns in needed.items():
        table = _team_table(con, _TRACKING_VIEW.format(measure), columns, seasons)
        merged = merged.merge(table, on=_KEY, how="left")
    out = merged[_KEY].copy()
    out["touches_per_poss"] = _ratio(merged["touches"], merged["poss"])
    out["sec_per_touch"] = merged["avg_sec_per_touch"].astype("float64")
    out["drives_per_poss"] = _ratio(merged["drives"], merged["poss"])
    out["passes_per_poss"] = _ratio(merged["passes_made"], merged["poss"])
    out["cs_share"] = _ratio(merged["catch_shoot_fga"], merged["fga"])
    out["pullup_share"] = _ratio(merged["pull_up_fga"], merged["fga"])
    out["post_touch_share"] = _ratio(merged["post_touches"], merged["touches"])
    out["paint_touch_share"] = _ratio(merged["paint_touches"], merged["touches"])
    return out.merge(shares, on=_KEY, how="left")


def team_features(
    con: duckdb.DuckDBPyConnection,
    seasons: Sequence[str],
    tier: SystemTier,
    side: Side,
    coef: float,
    units: Literal["team_season", "segment"] = "team_season",
    segments: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return one row per unit with the tier's system features for one side of the ball.

    Columns: ``season, team_id, team_abbreviation, segment, coach, n_games,
    n_games_incomplete`` (plus ``n_games_no_pbp`` for the ``pbp`` tier), ``defined``, then
    ``SYSTEM_FEATURES[(tier, side)]``. A game is incomplete if either team's row lacks ``min`` or
    a game-log stat (NULL in early seasons); a unit with any incomplete game is undefined
    (``defined`` False, features NaN), never filled in. ``defined`` is True only if every
    feature is finite. Team-season units have ``segment = 0``
    and ``coach = None``. Segment units take their games from ``segments`` (the
    ``coach_segments`` layout; the caller chooses the coach source) by date range and must match
    each segment's ``n_games``. Games without PBP rows count in box sums but not in zone sums.
    ``coef`` is the possession coefficient from :func:`fit_possession_coef`.

    Raises ValueError for a bad or too-early season, a game without exactly 2 team rows,
    ``units='segment'`` with the ``full`` tier or without ``segments``, a segment count
    mismatch, or a LeagueDash/tracking/Synergy table with duplicate team rows.
    """
    if tier not in SYSTEM_TIER_FIRST_SEASON:
        raise ValueError(f"unknown tier {tier!r}; expected one of {list(SYSTEM_TIER_FIRST_SEASON)}")
    if side not in ("O", "D"):
        raise ValueError(f"unknown side {side!r}; expected 'O' or 'D'")
    if units not in ("team_season", "segment"):
        raise ValueError(f"unknown units {units!r}; expected 'team_season' or 'segment'")
    _validate(seasons, tier)
    if units == "segment" and tier == "full":
        raise ValueError("segment units are not available for the 'full' tier")
    games = _game_rows(con, seasons, coef)
    with_zones = tier in ("pbp", "full")
    if with_zones:
        zones = pbp_zone_counts(con, seasons).drop(columns=["season", "unknown_fga"])
        zones = zones.drop(columns="opp_unknown_fga").assign(has_pbp=True)
        games = games.merge(zones, on=["game_id", "team_id"], how="left")
        games["has_pbp"] = games["has_pbp"].fillna(False).astype(bool)
    games = _assign_units(games, units, segments, seasons)
    sums = _unit_sums(games, with_zones)
    features = [_box_features(sums, side)]
    if with_zones:
        features.append(_zone_features(sums, side))
    carried = [
        *_UNIT,
        "n_games",
        "n_games_incomplete",
        *(["n_games_no_pbp"] if tier == "pbp" else []),
    ]
    frame = pd.concat([sums[carried], *features], axis=1)
    if tier == "full":
        frame = frame.merge(_full_features(con, seasons, sums, side), on=_KEY, how="left")

    coaches = games[[*_UNIT, "coach"]].drop_duplicates(_UNIT)
    frame = frame.merge(coaches, on=_UNIT, how="left").merge(
        _team_abbreviations(games), on=_KEY, how="left"
    )
    lead = ["season", "team_id", "team_abbreviation", "segment", "coach", "n_games"]
    frame["n_games_incomplete"] = frame["n_games_incomplete"].astype("int64")
    lead.append("n_games_incomplete")
    if tier == "pbp":
        frame["n_games_no_pbp"] = frame["n_games_no_pbp"].astype("int64")
        lead.append("n_games_no_pbp")
    wanted = list(SYSTEM_FEATURES[(tier, side)])
    # A unit with any incomplete game has no trustworthy sums: all its features are undefined.
    frame.loc[frame["n_games_incomplete"] > 0, wanted] = np.nan
    frame["defined"] = np.isfinite(frame[wanted].to_numpy(dtype="float64")).all(axis=1)
    return frame[[*lead, "defined", *wanted]].sort_values(_UNIT).reset_index(drop=True)
