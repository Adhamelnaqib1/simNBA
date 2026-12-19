"""Tests for simnba.exposure: possession exposure per player-team-season and player age."""

import os
from collections.abc import Iterator

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba.exposure import excluded_team_games, player_age, player_exposure, team_game_poss
from simnba.team_features import fit_possession_coef

REAL_DB = os.environ.get("SIMNBA_DUCKDB")
real = pytest.mark.skipif(REAL_DB is None, reason="SIMNBA_DUCKDB not set")

COEF = 0.44
STATS = ["fga", "fg3a", "fta", "ast", "oreb", "dreb", "tov", "stl", "blk", "pf", "pts"]
SEASON = "2023-24"


def _team_row(game_id: str, team_id: int, minutes: int = 240, wl: str | None = "W", **over):
    row = {
        "season": SEASON,
        "team_id": team_id,
        "game_id": game_id,
        "min": minutes,
        "wl": wl,
        "fga": 90.0,
        "fta": 20.0,
        "oreb": 10.0,
        "tov": 12.0,
    }
    row.update(over)
    return row


def _player_row(game_id: str, team_id: int, player_id: int, minutes: int, **over):
    row = {"season": SEASON, "game_id": game_id, "team_id": team_id, "player_id": player_id}
    row["min"] = minutes
    row.update({s: 2.0 for s in STATS})
    row.update(over)
    return row


def _con(team_rows, player_rows, dash=None, roster=None) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    t = pd.DataFrame(team_rows)
    p = pd.DataFrame(player_rows)
    d = pd.DataFrame(
        dash or {"season": [], "player_id": [], "age": []},
    ).astype({"season": "object", "player_id": "int64", "age": "float64"})
    r = pd.DataFrame(roster or {"season": [], "player_id": [], "birth_date": []}).astype(
        {"season": "object", "player_id": "int64", "birth_date": "object"}
    )
    for name, frame in (("t", t), ("p", p), ("d", d), ("r", r)):
        con.register(f"{name}_df", frame)
    con.execute("CREATE TABLE raw_leaguegamelog__t AS SELECT * FROM t_df")
    con.execute("CREATE TABLE raw_leaguegamelog__p AS SELECT * FROM p_df")
    con.execute("CREATE TABLE raw_leaguedashplayerstats__base AS SELECT * FROM d_df")
    con.execute("CREATE TABLE raw_commonteamroster__commonteamroster AS SELECT * FROM r_df")
    return con


def _poss(fga=90.0, fta=20.0, oreb=10.0, tov=12.0, coef=COEF) -> float:
    return fga + coef * fta - oreb + tov


def _basic() -> duckdb.DuckDBPyConnection:
    # G1: regulation, 6 players, minutes sum 241. G2: overtime, 5 x 53 = 265.
    # G3: unplayed (min 0, wl NULL). G4: NULL team stat. Player 7: team 2 in G5, team 1 in G6.
    teams = [
        _team_row("G1", 1),
        _team_row("G2", 1, minutes=265),
        _team_row("G3", 1, minutes=0, wl=None),
        _team_row("G4", 1, fga=None),
        _team_row("G5", 2),
        _team_row("G6", 1),
    ]
    mins = [(1, 40), (2, 40), (3, 40), (4, 40), (5, 40), (6, 41)]
    players = [_player_row("G1", 1, pid, m) for pid, m in mins]
    players += [_player_row("G2", 1, pid, 53) for pid in range(1, 6)]
    players += [_player_row("G4", 1, pid, 48) for pid in range(1, 6)]
    players += [_player_row("G5", 2, 7, 48), _player_row("G5", 2, 8, 192)]
    players += [_player_row("G2", 1, 9, 0), _player_row("G1", 1, 7, 0)]  # 0-minute rows
    players += [_player_row("G6", 1, 7, 240)]
    return _con(teams, players)


def test_team_game_poss_and_dropped_games():
    tg = team_game_poss(_basic(), [SEASON], COEF)
    g1 = tg[(tg.game_id == "G1") & (tg.team_id == 1)].iloc[0]
    assert g1.team_min == 241
    assert g1.poss == pytest.approx(_poss())
    assert set(tg.game_id) == {"G1", "G2", "G5", "G6"}  # G3 unplayed, G4 NULL stat dropped


def test_player_exposure_values_and_overtime():
    ex = player_exposure(_basic(), [SEASON], COEF).set_index(["player_id", "team_id"])
    expected = 5 * _poss() * (40 / 241 + 53 / 265)
    assert ex.loc[(1, 1), "poss"] == pytest.approx(expected)
    assert ex.loc[(1, 1), "games"] == 2
    assert ex.loc[(1, 1), "minutes"] == 93
    assert ex.loc[(1, 1), "fga"] == 4.0
    assert ex.loc[(1, 1), "n_games_null_stat"] == 0


def test_shares_sum_exactly_per_team():
    ex = player_exposure(_basic(), [SEASON], COEF)
    # team 1 played G1, G2, G6 with player rows
    assert ex[ex.team_id == 1].poss.sum() / 5 == pytest.approx(3 * _poss())


def test_traded_player_gets_two_rows():
    ex = player_exposure(_basic(), [SEASON], COEF)
    assert sorted(ex[ex.player_id == 7].team_id) == [1, 2]
    assert not ex.duplicated(["season", "player_id", "team_id"]).any()


def test_zero_minute_rows_excluded_from_games():
    ex = player_exposure(_basic(), [SEASON], COEF)
    assert 9 not in set(ex.player_id)
    assert ex[(ex.player_id == 7) & (ex.team_id == 1)].games.iloc[0] == 1


def test_null_team_stat_game_excluded_and_counted():
    ex = player_exposure(_basic(), [SEASON], COEF)
    assert ex[(ex.player_id == 1) & (ex.team_id == 1)].games.iloc[0] == 2
    assert (ex[ex.team_id == 1].n_games_excluded == 1).all()
    assert (ex[ex.team_id == 2].n_games_excluded == 0).all()


def test_null_player_stat_excludes_game_everywhere():
    teams = [_team_row("A", 1), _team_row("B", 1)]
    players = [_player_row("A", 1, pid, 48) for pid in range(1, 6)]
    players += [_player_row("B", 1, pid, 48) for pid in range(1, 6)]
    players[0]["ast"] = np.nan  # player 1, game A
    ex = player_exposure(_con(teams, players), [SEASON], COEF).set_index("player_id")
    assert ex.loc[1, "games"] == 1
    assert ex.loc[1, "n_games_null_stat"] == 1
    assert ex.loc[1, "minutes"] == 48
    assert ex.loc[1, "ast"] == 2.0
    assert ex.loc[1, "poss"] == pytest.approx(5 * _poss() * 48 / 240)
    assert ex.loc[2, "n_games_null_stat"] == 0
    assert ex.loc[2, "games"] == 2


def test_season_validation():
    con = _basic()
    for fn in (player_exposure, team_game_poss):
        with pytest.raises(ValueError):
            fn(con, [], COEF)
        with pytest.raises(ValueError):
            fn(con, ["2023"], COEF)
        with pytest.raises(ValueError):
            fn(con, ["1999-00"], COEF)  # well-formed but no data
    with pytest.raises(ValueError):
        player_age(con, [])
    with pytest.raises(ValueError):
        player_age(con, ["bad"])


def test_player_age_dash_then_roster():
    dash = {"season": [SEASON], "player_id": [1], "age": [27.0]}
    roster = {
        "season": [SEASON] * 3,
        "player_id": [1, 2, 3],
        "birth_date": ["JUL 23, 1998", "MAR 28, 1996", None],
    }
    con = _con([_team_row("A", 1)], [_player_row("A", 1, 1, 48)], dash, roster)
    age = player_age(con, [SEASON]).set_index("player_id")["age"]
    assert age[1] == 27.0  # dash wins over roster (2023 - 1998 = 25)
    assert age[2] == 2023 - 1996
    assert 3 not in age.index  # neither source: absent


def test_player_age_conflicting_birth_years_raise():
    roster = {
        "season": [SEASON, SEASON],
        "player_id": [1, 1],
        "birth_date": ["JUL 23, 1998", "JUL 23, 1999"],
    }
    con = _con([_team_row("A", 1)], [_player_row("A", 1, 1, 48)], None, roster)
    with pytest.raises(ValueError, match="birth"):
        player_age(con, [SEASON])


def test_player_age_same_birth_year_on_two_teams_ok():
    roster = {
        "season": [SEASON, SEASON],
        "player_id": [1, 1],
        "birth_date": ["JUL 23, 1998", "JUL 23, 1998"],
    }
    con = _con([_team_row("A", 1)], [_player_row("A", 1, 1, 48)], None, roster)
    assert len(player_age(con, [SEASON])) == 1


@pytest.fixture(scope="module")
def real_con() -> Iterator[duckdb.DuckDBPyConnection]:
    assert REAL_DB is not None
    con = duckdb.connect(REAL_DB, read_only=True)
    yield con
    con.close()


@real
def test_real_2023_24_shares_and_uniqueness(real_con):
    coef = fit_possession_coef(real_con, ["2022-23"])
    tg = team_game_poss(real_con, [SEASON], coef)
    ex = player_exposure(real_con, [SEASON], coef)
    assert not ex.duplicated(["season", "player_id", "team_id"]).any()
    assert ex.poss.sum() / 5 == pytest.approx(tg.poss.sum(), abs=1e-6)
    per_team = ex.groupby("team_id").poss.sum() / 5
    assert per_team.sum() == pytest.approx(tg.groupby("team_id").poss.sum().sum(), abs=1e-6)
    assert ex.n_games_no_player_rows.sum() == 0
    assert excluded_team_games(real_con, [SEASON]).empty


@real
def test_real_2023_24_age_coverage(real_con):
    ex = player_exposure(real_con, [SEASON], COEF)
    age = player_age(real_con, [SEASON])
    assert not age.duplicated(["season", "player_id"]).any()
    played = set(ex.player_id)
    assert len(played & set(age.player_id)) / len(played) >= 0.99


@real
def test_real_1990_91_age_from_roster(real_con):
    age = player_age(real_con, ["1990-91"])
    assert len(age) > 200
    assert age.age.between(18, 45).all()


def test_played_game_without_player_rows_is_counted():
    teams = [_team_row("A", 1), _team_row("B", 1), _team_row("C", 1, fga=None)]
    players = [_player_row("A", 1, pid, 48) for pid in range(1, 6)]
    players += [_player_row("B", 1, 1, 0)]  # only a 0-minute row: no usable player rows
    con = _con(teams, players)
    ex = player_exposure(con, [SEASON], COEF)
    assert (ex.n_games_no_player_rows == 1).all()
    assert (ex.n_games_excluded == 1).all()
    counts = excluded_team_games(con, [SEASON])
    assert counts.n_games_no_player_rows.tolist() == [1]
    assert counts.n_games_excluded.tolist() == [1]


def test_team_with_only_no_player_row_games_still_listed():
    con = _con([_team_row("A", 1)], [_player_row("Z", 9, 1, 48)])
    counts = excluded_team_games(con, [SEASON])
    assert counts.n_games_no_player_rows.tolist() == [1]
    assert counts.n_games_excluded.tolist() == [0]


def test_null_stat_player_share_is_lost_from_team_total():
    teams = [_team_row("A", 1)]
    players = [_player_row("A", 1, pid, 48) for pid in range(1, 6)]
    players[0]["ast"] = np.nan  # player 1 dropped, but his minutes stay in team_min
    con = _con(teams, players)
    ex = player_exposure(con, [SEASON], COEF)
    assert team_game_poss(con, [SEASON], COEF).team_min.iloc[0] == 240
    assert ex.poss.sum() == pytest.approx(5 * _poss() - 5 * _poss() * 48 / 240)
    assert ex.poss.sum() < 5 * _poss()
