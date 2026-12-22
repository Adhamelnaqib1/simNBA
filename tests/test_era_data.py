"""Tests for simnba.era_data: player-season box, league features, pace and held-out split."""

import json
import os
from collections.abc import Iterator
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba.config import SEED, season_range
from simnba.era_data import (
    ERA_FIRST,
    ERA_LAST,
    FEATURE_INPUTS,
    FEATURES,
    HELDOUT_SHARE,
    RATE_STATS,
    check_era_seasons,
    heldout_players,
    league_features,
    league_pace,
    load_possession_coef,
    player_season_box,
)
from simnba.exposure import COUNT_STATS

REAL_DB = os.environ.get("SIMNBA_DUCKDB")
real = pytest.mark.skipif(REAL_DB is None, reason="SIMNBA_DUCKDB not set")

COEF = 0.44
REF_COEF = 0.3790851139153653
SEASON = "2023-24"
ALL_PLAYER_COLS = [
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "ast",
    "oreb",
    "dreb",
    "tov",
    "stl",
    "blk",
    "pf",
    "pts",
]


def _p_row(
    season: str,
    game_id: str,
    team_id: int,
    player_id: int,
    player_name: str,
    minutes: float,
    **stats: float | None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "season": season,
        "game_id": game_id,
        "team_id": team_id,
        "player_id": player_id,
        "player_name": player_name,
        "min": minutes,
    }
    for col in ALL_PLAYER_COLS:
        row[col] = 0.0
    row.update(stats)
    return row


def _t_row(
    season: str,
    game_id: str,
    team_id: int,
    minutes: float = 240.0,
    wl: str | None = "W",
    **stats: float | None,
) -> dict[str, object]:
    row: dict[str, object] = {
        "season": season,
        "game_id": game_id,
        "team_id": team_id,
        "min": minutes,
        "wl": wl,
        "fga": 85.0,
        "fta": 20.0,
        "oreb": 10.0,
        "tov": 14.0,
    }
    row.update(stats)
    return row


def _con(
    player_rows: list[dict[str, object]],
    team_rows: list[dict[str, object]] | None = None,
) -> duckdb.DuckDBPyConnection:
    """In-memory DB with raw_leaguegamelog__p and raw_leaguegamelog__t tables."""
    con = duckdb.connect(":memory:")
    players = pd.DataFrame(player_rows)
    if team_rows is None:
        team_rows = [_t_row(SEASON, "g1", 1)]
    teams = pd.DataFrame(team_rows)
    con.register("p_df", players)
    con.register("t_df", teams)
    con.execute("CREATE TABLE raw_leaguegamelog__p AS SELECT * FROM p_df")
    con.execute("CREATE TABLE raw_leaguegamelog__t AS SELECT * FROM t_df")
    return con


def test_constants_match_spec() -> None:
    assert ERA_FIRST == "1979-80"
    assert ERA_LAST == "2023-24"
    assert HELDOUT_SHARE == 0.2
    assert RATE_STATS == COUNT_STATS
    assert FEATURES == (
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
    assert tuple(FEATURE_INPUTS) == FEATURES
    assert FEATURE_INPUTS["efg"] == ("fgm", "fg3m", "fga")
    assert FEATURE_INPUTS["oreb_share"] == ("oreb", "dreb")
    assert FEATURE_INPUTS["ast_per_fgm"] == ("ast", "fgm")


def test_era_season_range_and_validation() -> None:
    seasons = season_range(ERA_FIRST, ERA_LAST)
    assert len(seasons) == 45
    assert seasons[0] == "1979-80"
    assert seasons[-1] == "2023-24"
    assert check_era_seasons(["1979-80", "2023-24"]) == ["1979-80", "2023-24"]

    for bad in ([], ["1978-79"], ["2024-25"], ["2025-26"], ["2023-25"], ["bad"]):
        with pytest.raises(ValueError):
            check_era_seasons(bad)


def test_player_season_box_traded_nulls_and_zero_minutes() -> None:
    rows = [
        # Player 10 traded from team 1 (g1) to team 2 (g2); g1 has NULL oreb
        _p_row(
            SEASON,
            "g1",
            1,
            10,
            "Alice",
            30,
            fgm=5,
            fga=10,
            fg3m=2,
            fg3a=4,
            ftm=3,
            fta=4,
            ast=5,
            oreb=None,
            dreb=6,
            tov=2,
            stl=1,
            blk=0,
            pf=2,
            pts=15,
        ),
        # g2 has NULL fg3m (must drop from fg3*_p, NOT from fg3a) and NULL ftm
        _p_row(
            SEASON,
            "g2",
            2,
            10,
            "Alice",
            20,
            fgm=4,
            fga=8,
            fg3m=None,
            fg3a=3,
            ftm=None,
            fta=2,
            ast=1,
            oreb=2,
            dreb=3,
            tov=1,
            stl=0,
            blk=1,
            pf=3,
            pts=10,
        ),
        # Zero-minute row must be ignored completely
        _p_row(SEASON, "g3", 2, 10, "Alice", 0, pts=99, fga=99, fg3a=99, oreb=99),
        # Player 20 has all oreb NULL -> sum must be 0.0, not NULL
        _p_row(SEASON, "g1", 1, 20, "Bob", 15, oreb=None, pts=6, fga=4, fg3m=1, fg3a=2),
    ]
    box = player_season_box(_con(rows), [SEASON])

    expected_cols = (
        ["season", "player_id", "player_name", "minutes"]
        + [c for s in RATE_STATS for c in (s, f"min_{s}")]
        + ["fg3m_p", "fg3a_p", "min_fg3_p", "ftm_p", "fta_p", "min_ft_p"]
    )
    assert list(box.columns) == expected_cols
    assert box["player_id"].dtype == np.int64
    for col in expected_cols[3:]:
        assert box[col].dtype == np.float64

    assert len(box) == 2
    assert box["player_id"].tolist() == [10, 20]

    alice = box.iloc[0]
    assert alice["minutes"] == 50.0
    assert alice["pts"] == 25.0
    assert alice["min_pts"] == 50.0
    # oreb dropped g1 only
    assert alice["oreb"] == 2.0
    assert alice["min_oreb"] == 20.0
    assert alice["dreb"] == 9.0
    assert alice["min_dreb"] == 50.0
    # fg3a keeps g2, fg3*_p drops g2
    assert alice["fg3a"] == 7.0
    assert alice["min_fg3a"] == 50.0
    assert alice["fg3m_p"] == 2.0
    assert alice["fg3a_p"] == 4.0
    assert alice["min_fg3_p"] == 30.0
    # fta keeps g2, ft*_p drops g2
    assert alice["fta"] == 6.0
    assert alice["min_fta"] == 50.0
    assert alice["ftm_p"] == 3.0
    assert alice["fta_p"] == 4.0
    assert alice["min_ft_p"] == 30.0

    bob = box.iloc[1]
    assert bob["oreb"] == 0.0
    assert bob["min_oreb"] == 0.0
    assert not pd.isna(bob["oreb"])


def test_player_season_box_pairs_need_both_makes_and_attempts() -> None:
    rows = [
        # fg3a NULL but fg3m present, and fta NULL but ftm present: both pairs drop the game
        _p_row(SEASON, "g1", 1, 10, "Alice", 30, fg3m=2, fg3a=None, ftm=3, fta=None),
        _p_row(SEASON, "g2", 1, 10, "Alice", 20, fg3m=1, fg3a=4, ftm=2, fta=3),
    ]
    alice = player_season_box(_con(rows), [SEASON]).iloc[0]
    assert (alice["fg3m_p"], alice["fg3a_p"], alice["min_fg3_p"]) == (1.0, 4.0, 20.0)
    assert (alice["ftm_p"], alice["fta_p"], alice["min_ft_p"]) == (2.0, 3.0, 20.0)


def test_player_season_box_missing_season_raises() -> None:
    con = _con([_p_row(SEASON, "g1", 1, 10, "Alice", 20)])
    with pytest.raises(ValueError, match="2022-23"):
        player_season_box(con, ["2022-23", SEASON])


def test_league_features_hand_example_and_coverage() -> None:
    # Three played rows plus one 0-minute row (ignored).
    # Inputs are NULL on different rows so pair/triple filtering is genuinely exercised.
    rows = [
        _p_row(
            SEASON,
            "g1",
            1,
            1,
            "A",
            40,
            fgm=10,
            fga=20,
            fg3m=2,
            fg3a=5,
            ftm=4,
            fta=5,
            ast=6,
            oreb=3,
            dreb=7,
            tov=2,
            stl=1,
            blk=2,
            pf=3,
            pts=26,
        ),
        _p_row(
            SEASON,
            "g1",
            1,
            2,
            "B",
            30,
            fgm=None,
            fga=15,
            fg3m=1,
            fg3a=None,
            ftm=None,
            fta=4,
            ast=5,
            oreb=None,
            dreb=8,
            tov=None,
            stl=2,
            blk=None,
            pf=2,
            pts=12,
        ),
        _p_row(
            SEASON,
            "g1",
            1,
            3,
            "C",
            30,
            fgm=6,
            fga=None,
            fg3m=None,
            fg3a=4,
            ftm=2,
            fta=2,
            ast=None,
            oreb=2,
            dreb=5,
            tov=3,
            stl=None,
            blk=1,
            pf=1,
            pts=None,
        ),
        _p_row(SEASON, "g1", 1, 4, "D", 0, pts=100, fga=100, fg3a=100),
    ]
    out = league_features(_con(rows), [SEASON])
    expected_cols = ["season", *FEATURES, *(f"cov_{f}" for f in FEATURES)]
    assert list(out.columns) == expected_cols
    assert len(out) == 1
    row = out.iloc[0]
    total_min = 100.0

    # Hand-computed from rows with all inputs of each feature non-null
    expected: dict[str, tuple[float, float]] = {
        "pts_per240": (240.0 * (26 + 12) / 70.0, 70.0 / total_min),
        "fga_per240": (240.0 * (20 + 15) / 70.0, 70.0 / total_min),
        "fg3a_share": (5.0 / 20.0, 40.0 / total_min),  # only row 1 has fg3a & fga
        "fta_per_fga": ((5 + 4) / (20 + 15), 70.0 / total_min),  # rows 1 & 2
        "efg": ((10 + 0.5 * 2) / 20.0, 40.0 / total_min),  # only row 1 has fgm, fg3m, fga
        "fg3_pct": (2.0 / 5.0, 40.0 / total_min),  # only row 1 has fg3m & fg3a
        "ft_pct": ((4 + 2) / (5 + 2), 70.0 / total_min),  # rows 1 & 3
        "oreb_share": ((3 + 2) / (3 + 2 + 7 + 5), 70.0 / total_min),  # rows 1 & 3
        "tov_per240": (240.0 * (2 + 3) / 70.0, 70.0 / total_min),  # rows 1 & 3
        "ast_per_fgm": (6.0 / 10.0, 40.0 / total_min),  # only row 1 has ast & fgm
        "stl_per240": (240.0 * (1 + 2) / 70.0, 70.0 / total_min),  # rows 1 & 2
        "blk_per240": (240.0 * (2 + 1) / 70.0, 70.0 / total_min),  # rows 1 & 3
        "pf_per240": (240.0 * (3 + 2 + 1) / 100.0, 100.0 / total_min),  # all 3 rows
    }
    for feat, (val, cov) in expected.items():
        assert row[feat] == pytest.approx(val, abs=1e-12), feat
        assert row[f"cov_{feat}"] == pytest.approx(cov, abs=1e-12), f"cov_{feat}"
        assert out[feat].dtype == np.float64
        assert out[f"cov_{feat}"].dtype == np.float64


def test_league_features_all_null_feature_is_nan() -> None:
    rows = [_p_row(SEASON, "g1", 1, 1, "A", 40, oreb=None, dreb=10, pts=20)]
    out = league_features(_con(rows), [SEASON])
    assert pd.isna(out.loc[0, "oreb_share"])
    assert out.loc[0, "cov_oreb_share"] == 0.0


def test_league_features_missing_season_raises() -> None:
    con = _con([_p_row(SEASON, "g1", 1, 1, "A", 40)])
    with pytest.raises(ValueError, match="1980-81"):
        league_features(con, ["1980-81", SEASON])


def test_league_pace_hand_example_and_missing_games() -> None:
    team_rows = [
        # 1980-81: g1 regulation (240), g2 OT (265), g3 unplayed (ignored), g4 null oreb
        _t_row("1980-81", "g1", 1, minutes=240, wl="W", fga=90, fta=20, oreb=10, tov=15),
        _t_row("1980-81", "g2", 1, minutes=265, wl="L", fga=100, fta=25, oreb=12, tov=18),
        _t_row("1980-81", "g3", 1, minutes=0, wl=None, fga=90, fta=20, oreb=10, tov=15),
        _t_row("1980-81", "g4", 1, minutes=240, wl="W", fga=90, fta=20, oreb=None, tov=15),
        # 1979-80: played game, but every oreb is NULL -> pace NaN, n_used 0, n_played 1
        _t_row("1979-80", "g0", 1, minutes=240, wl="W", fga=95, fta=18, oreb=None, tov=16),
    ]
    con = _con([_p_row("1980-81", "g1", 1, 1, "A", 40)], team_rows)
    out = league_pace(con, ["1980-81", "1979-80", "1981-82"], COEF)

    assert list(out.columns) == ["season", "pace", "n_used", "n_played"]
    assert out["season"].tolist() == ["1979-80", "1980-81", "1981-82"]
    assert out["pace"].dtype == np.float64
    assert out["n_used"].dtype == np.int64
    assert out["n_played"].dtype == np.int64

    s79 = out.iloc[0]
    assert pd.isna(s79["pace"])
    assert s79["n_used"] == 0
    assert s79["n_played"] == 1

    poss1 = 90 + COEF * 20 - 10 + 15
    poss2 = 100 + COEF * 25 - 12 + 18
    expected_pace = 48.0 * (poss1 + poss2) / ((240 + 265) / 5.0)
    s80 = out.iloc[1]
    assert s80["pace"] == pytest.approx(expected_pace, abs=1e-12)
    assert s80["n_used"] == 2
    assert s80["n_played"] == 3

    s81 = out.iloc[2]
    assert pd.isna(s81["pace"])
    assert s81["n_used"] == 0
    assert s81["n_played"] == 0


def test_load_possession_coef(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_possession_coef(tmp_path)

    path = tmp_path / "systems_summary.json"
    path.write_text(json.dumps({"possession_coef": REF_COEF}))
    assert load_possession_coef(tmp_path) == pytest.approx(REF_COEF, abs=1e-15)

    for bad in (
        "{not json",
        json.dumps([1, 2, 3]),
        json.dumps({"other": 0.4}),
        json.dumps({"possession_coef": True}),
        json.dumps({"possession_coef": "0.4"}),
        json.dumps({"possession_coef": float("nan")}),
    ):
        path.write_text(bad)
        with pytest.raises(ValueError):
            load_possession_coef(tmp_path)


def test_heldout_players_determinism_order_and_validation() -> None:
    ids = list(range(100, 125))
    h1 = heldout_players(ids, share=0.2, seed=SEED)
    h2 = heldout_players(reversed(ids), share=0.2, seed=SEED)
    h3 = heldout_players(ids + ids[:5], share=0.2, seed=SEED)

    assert isinstance(h1, frozenset)
    assert len(h1) == round(0.2 * len(ids))
    assert h1 == h2
    assert h1 == h3

    # Exact algorithm check against M0.4
    rng = np.random.default_rng(SEED)
    chosen = rng.choice(sorted(ids), size=round(0.2 * len(ids)), replace=False)
    expected = frozenset(int(x) for x in chosen)
    assert h1 == expected

    for bad_share in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError):
            heldout_players(ids, share=bad_share)

    with pytest.raises(ValueError):
        heldout_players([])


@pytest.fixture(scope="module")
def real_con() -> Iterator[duckdb.DuckDBPyConnection]:
    assert REAL_DB is not None
    con = duckdb.connect(REAL_DB, read_only=True)
    yield con
    con.close()


@real
def test_real_era_data_reference_values(real_con: duckdb.DuckDBPyConnection) -> None:
    seasons = season_range(ERA_FIRST, ERA_LAST)
    feats = league_features(real_con, seasons).set_index("season")
    assert len(feats) == 45
    assert feats.loc["2023-24", "fg3a_share"] == pytest.approx(0.3948, abs=0.0005)
    assert feats.loc["2023-24", "pts_per240"] == pytest.approx(113.54, abs=0.01)
    assert feats.loc["1979-80", "fg3a_share"] == pytest.approx(0.0306, abs=0.0005)
    assert feats.loc["1995-96", "fg3a_share"] == pytest.approx(0.2001, abs=0.0005)
    assert feats.loc["1979-80", "pts_per240"] == pytest.approx(108.49, abs=0.01)
    assert feats.loc["2023-24", "oreb_share"] == pytest.approx(0.2424, abs=0.0005)
    assert feats["cov_oreb_share"].min() == pytest.approx(0.616, abs=0.002)
    assert feats["cov_stl_per240"].min() == pytest.approx(0.781, abs=0.002)
    assert feats["cov_tov_per240"].min() == pytest.approx(0.809, abs=0.002)

    pace = league_pace(real_con, seasons, REF_COEF).set_index("season")
    assert len(pace) == 45
    assert pace.loc["2023-24", "pace"] == pytest.approx(99.62, abs=0.02)
    assert pace.loc["2023-24", "n_used"] == 2460
    assert pd.isna(pace.loc["1979-80", "pace"])
    assert pace.loc["1979-80", "n_used"] == 0
    assert pace.loc["1983-84", "n_used"] == 46
    assert pace.loc["1983-84", "pace"] == pytest.approx(100.90, abs=0.02)
    assert pace.loc["1984-85", "n_used"] == 18
    assert pace.loc["1984-85", "pace"] == pytest.approx(99.12, abs=0.02)
    assert pace.loc["1980-81", "n_used"] == 1249
    assert pace.loc["1980-81", "pace"] == pytest.approx(103.34, abs=0.02)
    assert pace.loc["1985-86", "n_used"] == 1886
    assert pace.loc["1985-86", "pace"] == pytest.approx(102.79, abs=0.02)

    box = player_season_box(real_con, seasons)
    player_ids = sorted(box.loc[box["minutes"] > 0, "player_id"].unique().tolist())
    assert 3500 <= len(player_ids) <= 3700
    assert len(player_ids) == 3611
    hold = heldout_players(player_ids)
    assert len(hold) == round(0.2 * len(player_ids))
    assert len(hold) == 722
