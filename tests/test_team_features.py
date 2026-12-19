"""Tests for simnba.team_features: hand-computed values on tiny synthetic DuckDB views."""

import math
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba.config import DUCKDB_PATH, REFERENCE_DIR
from simnba.team_features import (
    SYSTEM_FEATURES,
    SYSTEM_TIER_FIRST_SEASON,
    Side,
    SystemTier,
    fit_possession_coef,
    team_features,
)

S = "2023-24"
C = 0.5  # easy coefficient for hand-computed values
GL_COLS = [
    "min", "fgm", "fga", "fg3m", "fg3a", "ftm", "fta", "oreb", "dreb",
    "ast", "stl", "blk", "tov", "pf", "pts",
]  # fmt: skip

# (game_id, date, team_id, abbr, GL_COLS values). Games 1-2: team 1 (A) vs team 2 (B).
# Games 3-4 are clones of 1-2 for teams 3 (C) and 4 (D), so C's stats equal A's.
_A1 = [240, 40, 90, 10, 30, 15, 20, 10, 30, 20, 6, 4, 10, 18, 105]
_B1 = [240, 38, 80, 8, 20, 10, 10, 8, 35, 24, 8, 5, 12, 20, 94]
_A2 = [265, 30, 70, 6, 14, 10, 10, 6, 34, 15, 4, 3, 8, 15, 76]
_B2 = [265, 35, 84, 9, 28, 8, 16, 12, 28, 20, 5, 2, 6, 17, 87]
_GAMES = [
    ("g1", "2024-01-01", 1, "AAA", _A1),
    ("g1", "2024-01-01", 2, "BBB", _B1),
    ("g2", "2024-01-03", 1, "AAA", _A2),
    ("g2", "2024-01-03", 2, "BBB", _B2),
    ("g3", "2024-01-02", 3, "CCC", _A1),
    ("g3", "2024-01-02", 4, "DDD", _B1),
    ("g4", "2024-01-04", 3, "CCC", _A2),
    ("g4", "2024-01-04", 4, "DDD", _B2),
]
TEAM_IDS = [1, 2, 3, 4]


def _gamelog(rows: list[tuple[str, str, int, str, list[int]]] | None = None) -> pd.DataFrame:
    rows = _GAMES if rows is None else rows
    recs = [
        {"season": S, "game_id": g, "game_date": d, "team_id": t, "team_abbreviation": a}
        | dict(zip(GL_COLS, vals, strict=True))
        | {"wl": "W"}
        for g, d, t, a, vals in rows
    ]
    return pd.DataFrame(recs)


_ZONE_POINTS = {
    "rim": (2, 0, 10),
    "paint": (2, 50, 100),
    "mid": (2, 150, 100),
    "corner3": (3, 230, 50),
    "ab3": (3, 0, 250),
}
# (game, team) -> counts per zone in the order rim, paint, mid, corner3, ab3, unknown
_ZONES = {
    ("g1", 1): (3, 1, 2, 1, 2, 1),
    ("g1", 2): (2, 2, 1, 2, 1, 0),
    ("g2", 1): (2, 0, 2, 1, 3, 0),
    ("g2", 2): (1, 1, 1, 1, 1, 0),
}


def _pbp(games: tuple[str, ...] = ("g1", "g2")) -> pd.DataFrame:
    rows = []
    for (game, team), counts in _ZONES.items():
        if game not in games:
            continue
        for zone, n in zip([*_ZONE_POINTS, "unknown"], counts, strict=True):
            value, x, y = _ZONE_POINTS.get(zone, (2, None, None))
            rows += [
                {
                    "season": S,
                    "game_id": game,
                    "team_id": team,
                    "is_field_goal": 1,
                    "shot_value": value,
                    "x_legacy": x,
                    "y_legacy": y,
                }
            ] * n
    return pd.DataFrame(rows).astype({"x_legacy": "float64", "y_legacy": "float64"})


def test_unplayed_game_excluded_from_n_games() -> None:
    zeros = [0] * len(GL_COLS)
    unplayed = [("g9", "2024-01-05", 1, "AAA", zeros), ("g9", "2024-01-05", 2, "BBB", zeros)]
    gl = _gamelog([*_GAMES, *unplayed])
    gl.loc[gl["game_id"] == "g9", "wl"] = None
    out = team_features(_make_con(gamelog=gl), [S], "pbp", "O", C)
    assert out["n_games"].tolist() == [2, 2, 2, 2]
    assert out["n_games_no_pbp"].tolist() == [0, 0, 2, 2]


def _frame(**cols: list[float]) -> pd.DataFrame:
    return pd.DataFrame({"season": S, "team_id": TEAM_IDS, **cols})


def _tracking() -> dict[str, pd.DataFrame]:
    return {
        "possessions": _frame(
            touches=[1000, 2000, 1000, 2000],
            avg_sec_per_touch=[2.5, 2.0, 2.5, 2.0],
            post_touches=[100, 50, 100, 50],
            paint_touches=[200, 100, 200, 100],
        ),
        "drives": _frame(drives=[50, 40, 50, 40]),
        "passing": _frame(passes_made=[400, 300, 400, 300]),
        "catchshoot": _frame(catch_shoot_fga=[40, 30, 40, 30]),
        "pullupshot": _frame(pull_up_fga=[20, 10, 20, 10]),
    }


def _defend() -> dict[str, pd.DataFrame]:
    return {
        "overall": _frame(d_fga=[1000, 1000, 1000, 1000]),
        "less_than_6ft": _frame(fga_lt_06=[300, 250, 300, 250]),
        "3_pointers": _frame(fg3a=[400, 350, 400, 350]),
    }


_OFF_POSS = {
    "Isolation": 10, "PRBallHandler": 20, "PRRollMan": 10, "Postup": 5, "Spotup": 30,
    "Cut": 5, "Transition": 10, "OffRebound": 5, "Handoff": 3, "OffScreen": 2, "Misc": 100,
}  # fmt: skip


def _synergy(drop_team: int | None = None) -> pd.DataFrame:
    rows = []
    for team in TEAM_IDS:
        if team == drop_team:
            continue
        for kind in ("Offensive", "Defensive"):
            for play_type, poss in _OFF_POSS.items():
                value = poss if kind == "Offensive" else (50 if play_type == "Misc" else 10)
                rows.append(
                    {
                        "season": S,
                        "team_id": team,
                        "type_grouping": kind,
                        "play_type": play_type,
                        "poss": value,
                    }
                )
    return pd.DataFrame(rows)


def _make_con(
    gamelog: pd.DataFrame | None = None,
    pbp: pd.DataFrame | None = None,
    synergy: pd.DataFrame | None = None,
    **overrides: pd.DataFrame,
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    tables = {
        "raw_leaguegamelog__t": _gamelog() if gamelog is None else gamelog,
        "raw_playbyplayv3__playbyplay": _pbp() if pbp is None else pbp,
        "raw_synergyplaytypes__t": _synergy() if synergy is None else synergy,
    }
    for measure, df in _tracking().items():
        tables[f"raw_leaguedashptstats__team__{measure}"] = df
    for cat, df in _defend().items():
        tables[f"raw_leaguedashptteamdefend__{cat}"] = df
    tables.update(overrides)
    for name, df in tables.items():
        con.register(f"_df_{name}", df)
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM _df_{name}")
    return con


def _segments(rows: list[tuple[int, str, int, str, str, str, int]]) -> pd.DataFrame:
    """(team_id, abbr, segment, coach, first_date, last_date, n_games) -> coach_segments layout."""
    return pd.DataFrame(
        [
            {
                "season": S,
                "team_id": t,
                "team_abbreviation": a,
                "segment": s,
                "coach": c,
                "first_game_id": "x",
                "last_game_id": "y",
                "first_game_date": pd.Timestamp(f),
                "last_game_date": pd.Timestamp(la),
                "n_games": n,
                "source": "test",
            }
            for t, a, s, c, f, la, n in rows
        ]
    )


def _row(df: pd.DataFrame, team_id: int, segment: int = 0) -> pd.Series:
    out = df[(df["team_id"] == team_id) & (df["segment"] == segment)]
    assert len(out) == 1
    return out.iloc[0]


# Hand-computed for team A over g1+g2 (coefficient 0.5):
#   poss g1 = 90 + 0.5*20 - 10 + 10 = 100, g2 = 70 + 5 - 6 + 8 = 77 (sum 177)
#   opp poss g1 = 80 + 5 - 8 + 12 = 89, g2 = 84 + 8 - 12 + 6 = 86 (sum 175)
#   pace = 48 * ((100+89)/2 + (77+86)/2) / (48 + 53) = 48 * 176 / 101
BOX_O_A = {
    "pace": 48 * 176 / 101,
    "fg3a_share": 44 / 160,
    "fta_per_fga": 30 / 160,
    "ast_per_fgm": 35 / 70,
    "oreb_rate": 16 / (16 + 35 + 28),
    "tov_per_poss": 18 / 177,
}
BOX_D_A = {
    "opp_fg3a_share": 48 / 164,
    "opp_fta_per_fga": 26 / 164,
    "opp_ast_per_fgm": 44 / 73,
    "dreb_rate": 64 / (64 + 8 + 12),
    "forced_tov_per_poss": 18 / 175,
    "stl_per_poss": 10 / 175,
    "blk_per_opp_fga": 7 / 164,
}
# Zones summed over g1+g2 (unknown excluded): A rim 5 paint 1 mid 4 corner3 2 ab3 5 = 17;
# B rim 3 paint 3 mid 2 corner3 3 ab3 2 = 13.
ZONE_O_A = {
    "rim_share": 5 / 17,
    "paint_share": 1 / 17,
    "mid_share": 4 / 17,
    "corner3_share": 2 / 17,
}
ZONE_D_A = {
    "opp_rim_share": 3 / 13,
    "opp_paint_share": 3 / 13,
    "opp_mid_share": 2 / 13,
    "opp_corner3_share": 3 / 13,
}


def _check(row: pd.Series, expected: dict[str, float]) -> None:
    for name, value in expected.items():
        assert row[name] == pytest.approx(value), name


def test_fit_possession_coef_recovers_planted_value() -> None:
    rng = np.random.default_rng(0)
    n = 30
    fga, fta = rng.integers(6000, 7500, n), rng.integers(1500, 2300, n)
    oreb, tov = rng.integers(700, 1100, n), rng.integers(900, 1300, n)
    poss = fga + 0.44 * fta - oreb + tov
    ids = np.arange(n)
    base = pd.DataFrame(
        {"season": S, "team_id": ids, "fga": fga, "fta": fta, "oreb": oreb, "tov": tov}
    )
    adv = pd.DataFrame({"season": S, "team_id": ids, "poss": poss})
    con = duckdb.connect()
    con.register("_b", base)
    con.register("_a", adv)
    con.execute("CREATE VIEW raw_leaguedashteamstats__base AS SELECT * FROM _b")
    con.execute("CREATE VIEW raw_leaguedashteamstats__advanced AS SELECT * FROM _a")
    assert fit_possession_coef(con, [S]) == pytest.approx(0.44, abs=1e-6)
    with pytest.raises(ValueError, match="no rows"):
        fit_possession_coef(con, ["2022-23"])


def test_system_features_interface() -> None:
    assert len(SYSTEM_FEATURES[("box", "O")]) == 6
    assert len(SYSTEM_FEATURES[("box", "D")]) == 7
    assert SYSTEM_FEATURES[("pbp", "O")][:6] == SYSTEM_FEATURES[("box", "O")]
    assert SYSTEM_FEATURES[("pbp", "D")][:7] == SYSTEM_FEATURES[("box", "D")]
    assert len(SYSTEM_FEATURES[("pbp", "O")]) == 10
    assert len(SYSTEM_FEATURES[("full", "O")]) == 10 + 8 + 9
    assert len(SYSTEM_FEATURES[("full", "D")]) == 11 + 9 + 2
    assert SYSTEM_TIER_FIRST_SEASON == {"box": "1979-80", "pbp": "2007-08", "full": "2013-14"}


def test_box_values_both_sides() -> None:
    con = _make_con()
    _check(_row(team_features(con, [S], "box", "O", C), 1), BOX_O_A)
    _check(_row(team_features(con, [S], "box", "D", C), 1), BOX_D_A)


def test_pbp_values_both_sides() -> None:
    con = _make_con()
    o = _row(team_features(con, [S], "pbp", "O", C), 1)
    d = _row(team_features(con, [S], "pbp", "D", C), 1)
    _check(o, BOX_O_A | ZONE_O_A)
    _check(d, BOX_D_A | ZONE_D_A)
    assert o["n_games_no_pbp"] == 0


@pytest.mark.parametrize("tier", ["box", "pbp", "full"])
@pytest.mark.parametrize("side", ["O", "D"])
def test_column_order_and_team_season_unit(tier: SystemTier, side: Side) -> None:
    df = team_features(_make_con(), [S], tier, side, C)
    lead = ["season", "team_id", "team_abbreviation", "segment", "coach", "n_games"]
    lead.append("n_games_incomplete")
    if tier == "pbp":
        lead.append("n_games_no_pbp")
    assert list(df.columns) == [*lead, "defined", *SYSTEM_FEATURES[(tier, side)]]
    assert sorted(df["team_id"]) == TEAM_IDS
    assert (df["segment"] == 0).all() and df["coach"].isna().all()
    assert (df["n_games"] == 2).all()
    assert _row(df, 1)["team_abbreviation"] == "AAA"


def test_two_game_segment_and_single_game_segments() -> None:
    segs = _segments(
        [
            (3, "CCC", 0, "Coach X", "2024-01-02", "2024-01-04", 2),
            (1, "AAA", 0, "Coach Y", "2024-01-01", "2024-01-01", 1),
            (1, "AAA", 1, "Coach Z", "2024-01-02", "2024-01-03", 1),
            (2, "BBB", 0, "Coach W", "2024-01-01", "2024-01-03", 2),
            (4, "DDD", 0, "Coach V", "2024-01-02", "2024-01-04", 2),
        ]
    )
    df = team_features(_make_con(), [S], "box", "O", C, units="segment", segments=segs)
    assert len(df) == 5
    c0 = _row(df, 3)
    assert c0["coach"] == "Coach X" and c0["n_games"] == 2
    _check(c0, BOX_O_A)  # team C's games are clones of team A's
    a0 = _row(df, 1, 0)
    assert a0["coach"] == "Coach Y" and a0["n_games"] == 1
    # g1 only: pace = 48 * (100 + 89)/2 / 48, tov/poss = 10/100
    assert a0["pace"] == pytest.approx(94.5)
    assert a0["tov_per_poss"] == pytest.approx(0.1)
    assert _row(df, 1, 1)["pace"] == pytest.approx(48 * 81.5 / 53)


def test_segment_game_count_mismatch_raises() -> None:
    segs = _segments([(1, "AAA", 0, "Coach Y", "2024-01-01", "2024-01-03", 3)])
    with pytest.raises(ValueError, match="n_games"):
        team_features(_make_con(), [S], "box", "O", C, units="segment", segments=segs)


def test_segment_requires_segments_frame() -> None:
    with pytest.raises(ValueError, match="segments"):
        team_features(_make_con(), [S], "box", "O", C, units="segment")


def test_full_tier_rejects_segments() -> None:
    segs = _segments([(1, "AAA", 0, "Coach Y", "2024-01-01", "2024-01-03", 2)])
    with pytest.raises(ValueError, match="full"):
        team_features(_make_con(), [S], "full", "O", C, units="segment", segments=segs)


def test_three_row_game_raises() -> None:
    rows = [*_GAMES, ("g1", "2024-01-01", 9, "ZZZ", _A1)]
    with pytest.raises(ValueError, match="g1"):
        team_features(_make_con(gamelog=_gamelog(rows)), [S], "box", "O", C)


def test_duplicate_team_row_in_gamelog_raises() -> None:
    rows = [*_GAMES, ("g1", "2024-01-01", 1, "AAA", _A1)]
    with pytest.raises(ValueError, match="g1"):
        team_features(_make_con(gamelog=_gamelog(rows)), [S], "box", "O", C)


def test_zero_denominator_gives_nan_and_undefined() -> None:
    rows = [(g, d, t, a, [*v[:2], 0, *v[3:]] if t == 1 else v) for g, d, t, a, v in _GAMES]
    df = team_features(_make_con(gamelog=_gamelog(rows)), [S], "box", "O", C)
    a = _row(df, 1)
    assert math.isnan(a["fg3a_share"]) and math.isnan(a["fta_per_fga"])
    assert bool(a["defined"]) is False
    assert bool(_row(df, 2)["defined"]) is True


def test_game_without_pbp_excluded_from_zones_only() -> None:
    df = team_features(_make_con(pbp=_pbp(("g1",))), [S], "pbp", "O", C)
    a = _row(df, 1)
    assert a["n_games_no_pbp"] == 1 and a["n_games"] == 2
    _check(a, BOX_O_A)  # box sums still use both games
    # g1 only: rim 3, paint 1, mid 2, corner3 1, ab3 2 -> 9 attempts
    assert a["rim_share"] == pytest.approx(3 / 9)
    assert a["mid_share"] == pytest.approx(2 / 9)
    assert _row(df, 3)["n_games_no_pbp"] == 2  # no PBP at all -> NaN zones
    assert math.isnan(_row(df, 3)["rim_share"])


def test_full_tier_values() -> None:
    con = _make_con()
    o = _row(team_features(con, [S], "full", "O", C), 1)
    d = _row(team_features(con, [S], "full", "D", C), 1)
    _check(o, BOX_O_A | ZONE_O_A)
    _check(
        o,
        {
            "touches_per_poss": 1000 / 177,
            "sec_per_touch": 2.5,
            "drives_per_poss": 50 / 177,
            "passes_per_poss": 400 / 177,
            "cs_share": 40 / 160,
            "pullup_share": 20 / 160,
            "post_touch_share": 0.1,
            "paint_touch_share": 0.2,
            "pt_isolation": 0.10,
            "pt_spotup": 0.30,
            "pt_offball_screen": 0.05,
        },
    )
    _check(d, BOX_D_A | ZONE_D_A)
    _check(
        d,
        {
            "pt_isolation": 0.1,
            "pt_offball_screen": 0.2,
            "rim_contest_share": 0.3,
            "three_contest_share": 0.4,
        },
    )
    assert bool(o["defined"]) and bool(d["defined"])


@pytest.mark.parametrize("side", ["O", "D"])
def test_full_tier_synergy_shares_sum_to_one(side: Side) -> None:
    df = team_features(_make_con(), [S], "full", side, C)
    pt = [f for f in SYSTEM_FEATURES[("full", side)] if f.startswith("pt_")]
    assert len(pt) == 9
    assert df[pt].sum(axis=1).to_numpy() == pytest.approx(1.0)


def test_missing_synergy_team_is_nan_and_undefined() -> None:
    df = team_features(_make_con(synergy=_synergy(drop_team=4)), [S], "full", "O", C)
    d = _row(df, 4)
    assert math.isnan(d["pt_isolation"]) and bool(d["defined"]) is False
    assert bool(_row(df, 1)["defined"]) is True


def test_duplicate_tracking_row_raises() -> None:
    dup = _tracking()["drives"]
    dup = pd.concat([dup, dup.iloc[[0]]], ignore_index=True)
    con = _make_con(raw_leaguedashptstats__team__drives=dup)
    with pytest.raises(ValueError, match="raw_leaguedashptstats__team__drives"):
        team_features(con, [S], "full", "O", C)


def test_early_or_bad_seasons_raise() -> None:
    con = _make_con()
    with pytest.raises(ValueError, match="before"):
        team_features(con, ["2006-07"], "pbp", "O", C)
    with pytest.raises(ValueError, match="before"):
        team_features(con, ["2012-13"], "full", "O", C)
    with pytest.raises(ValueError, match="empty"):
        team_features(con, [], "box", "O", C)
    with pytest.raises(ValueError):
        team_features(con, ["2023"], "box", "O", C)


def test_missing_season_raises() -> None:
    with pytest.raises(ValueError, match="2022-23"):
        team_features(_make_con(), [S, "2022-23"], "box", "O", C)


def _null_tov_on_team2_g2() -> pd.DataFrame:
    gl = _gamelog()
    gl["tov"] = gl["tov"].astype("float64")
    gl.loc[(gl["game_id"] == "g2") & (gl["team_id"] == 2), "tov"] = np.nan
    return gl


@pytest.mark.parametrize("tier", ["box", "pbp"])
def test_incomplete_game_makes_both_teams_undefined_and_leaves_others_unchanged(
    tier: SystemTier,
) -> None:
    clean = team_features(_make_con(), [S], tier, "O", C)
    out = team_features(_make_con(gamelog=_null_tov_on_team2_g2()), [S], tier, "O", C)
    for team in (1, 2):  # the null is on team 2's row, so team 1's unit is also incomplete
        row = _row(out, team)
        assert not row["defined"] and row["n_games_incomplete"] == 1 and row["n_games"] == 2
        assert row[list(SYSTEM_FEATURES[(tier, "O")])].isna().all()
    for team in (3, 4):
        assert _row(out, team)["n_games_incomplete"] == 0
        pd.testing.assert_series_equal(_row(out, team), _row(clean, team))
    _check(_row(out, 3), BOX_O_A)  # hand-computed values, unchanged
    assert out["n_games_incomplete"].dtype == "int64"


def test_incomplete_game_undefined_on_defence_side_too() -> None:
    out = team_features(_make_con(gamelog=_null_tov_on_team2_g2()), [S], "box", "D", C)
    assert (
        not _row(out, 1)["defined"]
        and _row(out, 1)[list(SYSTEM_FEATURES[("box", "D")])].isna().all()
    )
    _check(_row(out, 3), BOX_D_A)


def test_incomplete_game_only_undefines_its_own_segment() -> None:
    segs = _segments(
        [
            (1, "AAA", 0, "Coach Y", "2024-01-01", "2024-01-01", 1),
            (1, "AAA", 1, "Coach Z", "2024-01-02", "2024-01-03", 1),
            (2, "BBB", 0, "Coach W", "2024-01-01", "2024-01-03", 2),
        ]
    )
    gl = _null_tov_on_team2_g2()
    gl = gl[gl["team_id"].isin([1, 2])]
    out = team_features(_make_con(gamelog=gl), [S], "box", "O", C, units="segment", segments=segs)
    assert _row(out, 1, 0)["defined"] and _row(out, 1, 0)["n_games_incomplete"] == 0
    assert _row(out, 1, 0)["pace"] == pytest.approx(94.5)
    assert not _row(out, 1, 1)["defined"] and _row(out, 1, 1)["n_games_incomplete"] == 1
    assert not _row(out, 2, 0)["defined"] and _row(out, 2, 0)["n_games_incomplete"] == 1


def test_partial_synergy_team_gets_all_nan() -> None:
    syn = _synergy()
    missing = (
        (syn["team_id"] == 4) & (syn["type_grouping"] == "Offensive") & (syn["play_type"] == "Cut")
    )
    df = team_features(_make_con(synergy=syn[~missing]), [S], "full", "O", C)
    pt = [f for f in SYSTEM_FEATURES[("full", "O")] if f.startswith("pt_")]
    d = _row(df, 4)
    assert d[pt].isna().all() and bool(d["defined"]) is False
    assert df[df["team_id"] != 4][pt].notna().all().all()


def test_segment_coverage_gaps_and_overlaps_raise() -> None:
    # g2 (Jan 3) is in no segment of team 1
    gap = _segments([(1, "AAA", 0, "Y", "2024-01-01", "2024-01-01", 1)])
    with pytest.raises(ValueError, match="no segment"):
        team_features(_make_con(), [S], "box", "O", C, units="segment", segments=gap)
    # team 1 has no segments at all
    none = _segments([(3, "CCC", 0, "X", "2024-01-02", "2024-01-04", 2)])
    with pytest.raises(ValueError, match="no segment"):
        team_features(_make_con(), [S], "box", "O", C, units="segment", segments=none)
    overlap = _segments(
        [
            (1, "AAA", 0, "Y", "2024-01-01", "2024-01-03", 2),
            (1, "AAA", 1, "Z", "2024-01-03", "2024-01-03", 1),
        ]
    )
    with pytest.raises(ValueError, match="more than one"):
        team_features(_make_con(), [S], "box", "O", C, units="segment", segments=overlap)


def test_invalid_literals_raise() -> None:
    con = _make_con()
    with pytest.raises(ValueError, match="tier"):
        team_features(con, [S], "bogus", "O", C)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="side"):
        team_features(con, [S], "box", "X", C)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="units"):
        team_features(con, [S], "box", "O", C, units="bogus")  # type: ignore[arg-type]


def _coef_con(planted: dict[str, float], dup_base: bool = False) -> duckdb.DuckDBPyConnection:
    rng = np.random.default_rng(1)
    base_rows, adv_rows = [], []
    for season, c in planted.items():
        n = 30
        fga, fta = rng.integers(6000, 7500, n), rng.integers(1500, 2300, n)
        oreb, tov = rng.integers(700, 1100, n), rng.integers(900, 1300, n)
        ids = np.arange(n)
        base_rows.append(
            pd.DataFrame(
                {"season": season, "team_id": ids, "fga": fga, "fta": fta, "oreb": oreb, "tov": tov}
            )
        )
        adv_rows.append(
            pd.DataFrame({"season": season, "team_id": ids, "poss": fga + c * fta - oreb + tov})
        )
    base, adv = pd.concat(base_rows), pd.concat(adv_rows)
    if dup_base:
        base = pd.concat([base, base.iloc[[0]]])
    con = duckdb.connect()
    con.register("_b", base)
    con.register("_a", adv)
    con.execute("CREATE VIEW raw_leaguedashteamstats__base AS SELECT * FROM _b")
    con.execute("CREATE VIEW raw_leaguedashteamstats__advanced AS SELECT * FROM _a")
    return con


def test_fit_possession_coef_uses_only_requested_seasons() -> None:
    con = _coef_con({"2021-22": 0.40, "2022-23": 0.48})
    assert fit_possession_coef(con, ["2021-22"]) == pytest.approx(0.40, abs=1e-6)
    assert fit_possession_coef(con, ["2022-23"]) == pytest.approx(0.48, abs=1e-6)


def test_fit_possession_coef_duplicate_team_rows_raise() -> None:
    with pytest.raises(ValueError, match="raw_leaguedashteamstats__base"):
        fit_possession_coef(_coef_con({S: 0.44}, dup_base=True), [S])


def test_real_data_2023_24() -> None:
    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    if not path.exists():
        pytest.skip(f"no DuckDB at {path}")
    from simnba.coaches import coach_segments, head_coaches, load_coach_changes
    from simnba.report_phase1 import read_view

    con = duckdb.connect(str(path), read_only=True)
    coef = fit_possession_coef(con, [S])
    print(f"\nfitted possession coefficient c ({S}) = {coef:.6f}")
    assert 0.3 < coef < 0.6
    tiers: list[SystemTier] = ["box", "pbp", "full"]
    sides: list[Side] = ["O", "D"]
    for tier in tiers:
        for side in sides:
            df = team_features(con, [S], tier, side, coef)
            print(f"{tier} {side}: {len(df)} rows, {int(df['defined'].sum())} defined")
            assert len(df) == 30 and df["defined"].all(), (tier, side)
    box = team_features(con, [S], "box", "O", coef)
    adv = con.execute(
        "select team_id, pace from raw_leaguedashteamstats__advanced where season = ?", [S]
    ).df()
    merged = box.merge(adv, on="team_id", suffixes=("", "_api"))
    r = float(np.corrcoef(merged["pace"], merged["pace_api"])[0, 1])
    print(f"box pace vs advanced.pace: r = {r:.4f}")
    assert r > 0.95

    gl = read_view(con, "leaguegamelog__t", S)
    coaches = read_view(con, "commonteamroster__coaches", S)
    assert gl is not None and coaches is not None
    team_games = gl[["team_id", "team_abbreviation", "game_id", "game_date"]].assign(season=S)
    changes = load_coach_changes(REFERENCE_DIR / "coach_changes.csv")
    segs = coach_segments(changes[changes["season"] == S], team_games, head_coaches(coaches, S))
    counts = segs.groupby("team_abbreviation").size()
    assert (counts["MIL"], counts["WAS"], counts["BKN"]) == (3, 2, 2)
    out = team_features(con, [S], "pbp", "O", coef, units="segment", segments=segs)
    assert len(out) == len(segs)
    assert (out["n_games"].to_numpy() == segs["n_games"].to_numpy()).all()


def _real_con() -> duckdb.DuckDBPyConnection:
    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    if not path.exists():
        pytest.skip(f"no DuckDB at {path}")
    return duckdb.connect(str(path), read_only=True)


def test_real_1979_80_all_teams_undefined_without_raising() -> None:
    con = _real_con()
    coef = fit_possession_coef(con, ["2022-23"])
    out = team_features(con, ["1979-80"], "box", "O", coef)
    assert len(out) == 22
    assert not out["defined"].any()
    assert (out["n_games_incomplete"] == out["n_games"]).all()


def test_real_1985_86_has_no_undefined_teams() -> None:
    con = _real_con()
    coef = fit_possession_coef(con, ["2022-23"])
    out = team_features(con, ["1985-86"], "box", "D", coef)
    assert len(out) == 23
    assert out["defined"].all() and (out["n_games_incomplete"] == 0).all()
