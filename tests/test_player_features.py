"""Tests for simnba.player_features: hand-computed values on tiny synthetic DuckDB views."""

import math
import os
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from simnba.config import DUCKDB_PATH
from simnba.player_features import ROLE_FEATURES, TIER_FIRST_SEASON, Tier, player_features

S = "2023-24"
GL_COLS = ["min", "fga", "fg3a", "fta", "ast", "oreb", "dreb", "stl", "blk", "tov", "pf"]


def _gamelog() -> pd.DataFrame:
    rows = [
        # player 1 is traded: two teams, totals min 50, fga 20, fg3a 10, fta 5, ast 8, ...
        (1, "Ann", 10, 20, 10, 4, 2, 3, 1, 4, 1, 0, 2, 3),
        (1, "Ann", 20, 30, 10, 6, 3, 5, 1, 6, 1, 1, 3, 2),
        # player 2 never shoots
        (2, "Bob", 10, 40, 0, 0, 0, 4, 4, 8, 0, 4, 2, 4),
        # player 3 has zero minutes and must be dropped
        (3, "Cy", 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
        # player 4
        (4, "Di", 10, 10, 5, 1, 1, 1, 0, 1, 0, 0, 1, 1),
    ]
    df = pd.DataFrame(rows, columns=["player_id", "player_name", "team_id", *GL_COLS])
    df["season"] = S
    return df


def _shots() -> pd.DataFrame:
    cols = [
        "restricted_area__fga",
        "in_the_paint_non_ra__fga",
        "mid_range__fga",
        "left_corner_3__fga",
        "right_corner_3__fga",
        "above_the_break_3__fga",
        "backcourt__fga",
        "corner_3__fga",
    ]
    rows = [
        (1, 8, 2, 4, 1, 1, 3, 1, 2),  # total 20 (corner_3 is left+right, not added)
        (2, 0, 0, 0, 0, 0, 0, 0, 0),  # total 0 -> NaN shares
        (4, 1, 1, 1, 0, 1, 1, 0, 1),  # total 5
    ]
    df = pd.DataFrame(rows, columns=["player_id", *cols])
    df["season"] = S
    return df


def _advanced() -> pd.DataFrame:
    return pd.DataFrame({"player_id": [1, 2, 4], "usg_pct": [0.25, 0.1, 0.1], "season": S})


def _tracking() -> dict[str, pd.DataFrame]:
    ids = [1, 4]
    return {
        "possessions": pd.DataFrame(
            {
                "player_id": ids,
                "touches": [100, 20],
                "avg_sec_per_touch": [3.0, 2.5],
                "post_touches": [10, 2],
                "paint_touches": [20, 4],
                "elbow_touches": [5, 1],
                "season": S,
            }
        ),
        "drives": pd.DataFrame({"player_id": ids, "drives": [10, 5], "season": S}),
        "catchshoot": pd.DataFrame({"player_id": ids, "catch_shoot_fga": [4, 2], "season": S}),
        "pullupshot": pd.DataFrame({"player_id": ids, "pull_up_fga": [2, 1], "season": S}),
        "passing": pd.DataFrame({"player_id": ids, "passes_made": [50, 10], "season": S}),
        "defense": pd.DataFrame({"player_id": ids, "def_rim_fga": [5, 3], "season": S}),
    }


def _synergy() -> pd.DataFrame:
    rows = [
        # (player, team, type_grouping, play_type, poss)
        (1, 10, "Offensive", "Isolation", 10),
        (1, 20, "Offensive", "Isolation", 10),
        (1, 20, "Offensive", "Transition", 20),
        (4, 10, "Offensive", "Isolation", 5),
        (4, 10, "Offensive", "Spotup", 10),
        (4, 10, "Offensive", "Handoff", 2),
        (4, 10, "Offensive", "OffScreen", 3),
        (4, 10, "Offensive", "Cut", 5),
        (4, 10, "Offensive", "Misc", 100),  # excluded from numerator and denominator
        (4, 10, "Defensive", "Spotup", 50),  # defensive rows ignored
    ]
    df = pd.DataFrame(rows, columns=["player_id", "team_id", "type_grouping", "play_type", "poss"])
    df["season"] = S
    return df


def _make_con(**overrides: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    tables = {
        "raw_leaguegamelog__p": _gamelog(),
        "raw_leaguedashplayershotlocations__base": _shots(),
        "raw_leaguedashplayerstats__advanced": _advanced(),
        "raw_synergyplaytypes__p": _synergy(),
    }
    for measure, df in _tracking().items():
        tables[f"raw_leaguedashptstats__player__{measure}"] = df
    tables.update(overrides)
    for name, df in tables.items():
        con.register(f"_df_{name}", df)
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM _df_{name}")
    return con


def _row(df: pd.DataFrame, pid: int) -> pd.Series:
    out = df[df["player_id"] == pid]
    assert len(out) == 1
    return out.iloc[0]


def test_role_feature_counts_and_nesting() -> None:
    assert len(ROLE_FEATURES["box"]) == 10
    assert len(ROLE_FEATURES["shots"]) == 15
    assert len(ROLE_FEATURES["full"]) == 34
    assert ROLE_FEATURES["shots"][:10] == ROLE_FEATURES["box"]
    assert ROLE_FEATURES["full"][:15] == ROLE_FEATURES["shots"]
    assert TIER_FIRST_SEASON == {"box": "1979-80", "shots": "1996-97", "full": "2013-14"}


@pytest.mark.parametrize("tier", ["box", "shots", "full"])
def test_columns_order_and_one_row_per_player_season(tier: Tier) -> None:
    df = player_features(_make_con(), [S], tier)
    assert list(df.columns) == [
        "season",
        "player_id",
        "player_name",
        "minutes",
        "box_coverage",
        "defined",
        *ROLE_FEATURES[tier],
    ]
    assert sorted(df["player_id"]) == [1, 2, 4]  # zero-minute player 3 dropped
    assert not df.duplicated(["season", "player_id"]).any()
    assert df["defined"].dtype == bool


def test_box_values_traded_player_summed() -> None:
    df = player_features(_make_con(), [S], "box")
    ann = _row(df, 1)
    assert ann["minutes"] == 50
    expected = {
        "fga_pm": 0.4,
        "fg3a_share": 0.5,
        "fta_per_fga": 0.25,
        "ast_pm": 0.16,
        "oreb_pm": 0.04,
        "dreb_pm": 0.2,
        "stl_pm": 0.04,
        "blk_pm": 0.02,
        "tov_pm": 0.1,
        "pf_pm": 0.1,
    }
    for k, v in expected.items():
        assert ann[k] == pytest.approx(v), k
    assert bool(ann["defined"]) is True


def test_complete_data_has_full_box_coverage() -> None:
    df = player_features(_make_con(), [S], "box")
    assert (df["box_coverage"] == 1.0).all()


def _partial_gamelog() -> pd.DataFrame:
    # player 7: oreb NULL in game 1 (30 min), recorded in game 2 (10 min); ast recorded in both.
    # player 8: fg3a NULL in game 1 only; fga recorded in both.
    rows = [
        (7, "Eve", 10, 30, 10, 2, 2, 6, None, 5, 1, 1, 1, 2),
        (7, "Eve", 10, 10, 4, 2, 2, 2, 3, 1, 0, 0, 1, 1),
        (8, "Fay", 10, 20, 8, None, 4, 2, 2, 2, 0, 0, 0, 0),
        (8, "Fay", 10, 20, 12, 6, 4, 2, 2, 2, 0, 0, 0, 0),
    ]
    df = pd.DataFrame(rows, columns=["player_id", "player_name", "team_id", *GL_COLS])
    df["season"] = S
    return df


def test_null_stat_games_leave_that_stats_ratios_only() -> None:
    con = _make_con(raw_leaguegamelog__p=_partial_gamelog())
    df = player_features(con, [S], "box")
    eve = _row(df, 7)
    assert eve["minutes"] == 40
    assert eve["oreb_pm"] == pytest.approx(3 / 10)  # game 2 only, not 3 / 40
    assert eve["ast_pm"] == pytest.approx(8 / 40)  # recorded in both games
    # oreb is the least covered feature: 10 of 40 minutes.
    assert eve["box_coverage"] == pytest.approx(10 / 40)
    fay = _row(df, 8)
    assert fay["fg3a_share"] == pytest.approx(6 / 12)  # fga only from the game with fg3a
    assert fay["fga_pm"] == pytest.approx(20 / 40)
    assert fay["box_coverage"] == pytest.approx(12 / 20)  # fga recorded alongside fg3a


def test_zero_fga_gives_nan_and_undefined() -> None:
    df = player_features(_make_con(), [S], "box")
    bob = _row(df, 2)
    assert math.isnan(bob["fg3a_share"]) and math.isnan(bob["fta_per_fga"])
    assert bob["fga_pm"] == 0
    assert bool(bob["defined"]) is False


def test_shots_values_and_corner_not_double_counted() -> None:
    df = player_features(_make_con(), [S], "shots")
    ann = _row(df, 1)
    assert ann["rim_share"] == pytest.approx(0.4)
    assert ann["paint_share"] == pytest.approx(0.1)
    assert ann["mid_share"] == pytest.approx(0.2)
    assert ann["corner3_share"] == pytest.approx(0.1)
    assert ann["usg_pct"] == pytest.approx(0.25)
    di = _row(df, 4)
    assert di["rim_share"] == pytest.approx(0.2)
    assert di["corner3_share"] == pytest.approx(0.2)
    assert bool(di["defined"]) is True
    assert math.isnan(_row(df, 2)["rim_share"])


def test_full_values_and_synergy_censoring() -> None:
    df = player_features(_make_con(), [S], "full")
    di = _row(df, 4)
    expected = {
        "touches_pm": 2.0,
        "sec_per_touch": 2.5,
        "drives_pm": 0.5,
        "cs_share": 0.4,
        "pullup_share": 0.2,
        "post_touch_share": 0.1,
        "paint_touch_share": 0.2,
        "elbow_touch_share": 0.05,
        "passes_per_touch": 0.5,
        "rim_dfga_pm": 0.3,
        # synergy denominator 25 (Misc and Defensive excluded); missing types count as 0
        "pt_isolation": 0.2,
        "pt_spotup": 0.4,
        "pt_cut": 0.2,
        "pt_offball_screen": 0.2,
        "pt_prballhandler": 0.0,
        "pt_prrollman": 0.0,
        "pt_postup": 0.0,
        "pt_transition": 0.0,
        "pt_offrebound": 0.0,
    }
    for k, v in expected.items():
        assert di[k] == pytest.approx(v), k
    assert bool(di["defined"]) is True
    ann = _row(df, 1)  # traded: synergy summed over both teams, 20 iso + 20 transition of 40
    assert ann["pt_isolation"] == pytest.approx(0.5)
    assert ann["pt_transition"] == pytest.approx(0.5)
    assert ann["touches_pm"] == pytest.approx(2.0)
    assert bool(ann["defined"]) is True


def test_player_missing_from_tracking_and_synergy_is_nan_undefined() -> None:
    bob = _row(player_features(_make_con(), [S], "full"), 2)
    assert math.isnan(bob["touches_pm"]) and math.isnan(bob["pt_isolation"])
    assert bool(bob["defined"]) is False


def test_duplicate_leaguedash_row_raises_naming_table() -> None:
    dup = pd.concat([_shots(), _shots().iloc[[0]]])
    con = _make_con(raw_leaguedashplayershotlocations__base=dup)
    with pytest.raises(ValueError, match="raw_leaguedashplayershotlocations__base"):
        player_features(con, [S], "shots")


@pytest.mark.parametrize(
    ("tier", "season"),
    [("shots", "1995-96"), ("full", "2012-13"), ("box", "1978-79"), ("box", "2023-2024")],
)
def test_season_validation(tier: Tier, season: str) -> None:
    with pytest.raises(ValueError):
        player_features(_make_con(), [season], tier)


def test_real_data_2023_24() -> None:
    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    if not path.exists():
        pytest.skip(f"no DuckDB at {path}")
    con = duckdb.connect(str(path), read_only=True)
    shots = player_features(con, [S], "shots")
    # 572 players in the game log; one (0 total minutes) is dropped by design.
    assert len(shots) == 571
    assert shots["defined"].mean() > 0.5
    share_cols = ["rim_share", "paint_share", "mid_share", "corner3_share"]
    shares = shots.loc[shots["defined"], share_cols]
    assert ((shares >= 0) & (shares <= 1)).all().all()
    full = player_features(con, [S], "full")
    assert len(full.columns) == 6 + 34


def _real_con() -> duckdb.DuckDBPyConnection:
    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    if not path.exists():
        pytest.skip(f"no DuckDB at {path}")
    return duckdb.connect(str(path), read_only=True)


def test_real_data_complete_season_matches_ratio_of_sums() -> None:
    con = _real_con()
    df = player_features(con, [S], "box").set_index("player_id")
    ref = (
        con.execute(
            """SELECT player_id, sum(fga) / sum("min") AS fga_pm,
                  sum(fg3a) / sum(fga) AS fg3a_share,
                  sum(oreb) / sum("min") AS oreb_pm, sum(pf) / sum("min") AS pf_pm
           FROM raw_leaguegamelog__p WHERE season = ? GROUP BY player_id
           HAVING sum("min") > 0 AND sum(fga) > 0""",
            [S],
        )
        .df()
        .set_index("player_id")
    )
    both = df.join(ref.add_suffix("_ref"), how="inner")
    assert len(both) > 400
    for col in ("fga_pm", "fg3a_share", "oreb_pm", "pf_pm"):
        assert (both[col] - both[f"{col}_ref"]).abs().max() < 1e-12, col
    assert (df["box_coverage"] == 1.0).all()


def test_real_data_1980_81_partial_oreb_is_not_zero_imputed() -> None:
    con = _real_con()
    season = "1980-81"
    df = player_features(con, [season], "box")
    assert (df["box_coverage"] < 1).any()
    pick = con.execute(
        """SELECT player_id, sum(oreb) / sum("min") AS zero_filled
           FROM raw_leaguegamelog__p WHERE season = ? GROUP BY player_id
           HAVING sum("min") > 0 AND count(*) FILTER (WHERE oreb IS NULL) > 0
              AND count(oreb) > 0 AND sum(oreb) > 0
           ORDER BY player_id LIMIT 1""",
        [season],
    ).df()
    assert len(pick) == 1
    row = _row(df, int(pick.loc[0, "player_id"]))
    assert row["oreb_pm"] != pytest.approx(float(pick.loc[0, "zero_filled"]))
    assert row["box_coverage"] < 1
