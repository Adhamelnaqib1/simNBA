"""Tests for simnba.benchmarks: team-season stats, benchmark rule, percentile tables, coverage."""

import itertools
import json
import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba.benchmarks import (
    add_axes,
    benchmark_table,
    heldout_coverage,
    is_benchmark,
    team_season_stats,
)
from simnba.config import TIE_Z

REAL_DB = os.environ.get("SIMNBA_DUCKDB")
real = pytest.mark.skipif(REAL_DB is None, reason="SIMNBA_DUCKDB not set")

COEF = 0.44
SEASON = "2023-24"
BOX = ["fgm", "fga", "fg3m", "fg3a", "fta", "oreb", "dreb", "tov", "pts"]


def _row(season: str, game_id: str, team_id: int, stats: dict[str, float]) -> dict[str, object]:
    row: dict[str, object] = {
        "season": season,
        "team_id": team_id,
        "game_id": game_id,
        "min": 240,
        "wl": "W",
    }
    row.update(stats)
    return row


def _con(rows: list[dict[str, object]]) -> duckdb.DuckDBPyConnection:
    """In-memory DB with a team log and one 240-minute player row per team-game."""
    con = duckdb.connect(":memory:")
    team = pd.DataFrame(rows)
    players = team[["season", "team_id", "game_id", "min"]].assign(player_id=1)
    con.register("t_df", team)
    con.register("p_df", players)
    con.execute("CREATE TABLE raw_leaguegamelog__t AS SELECT * FROM t_df")
    con.execute("CREATE TABLE raw_leaguegamelog__p AS SELECT * FROM p_df")
    return con


def _hand_example() -> duckdb.DuckDBPyConnection:
    def s(fgm, fga, fg3m, fg3a, fta, oreb, dreb, tov, pts):
        return dict(zip(BOX, [fgm, fga, fg3m, fg3a, fta, oreb, dreb, tov, pts], strict=True))

    return _con(
        [
            _row(SEASON, "g1", 1, s(40, 80, 10, 25, 20, 10, 30, 12, 100)),
            _row(SEASON, "g1", 2, s(38, 85, 8, 30, 10, 12, 28, 15, 90)),
            _row(SEASON, "g2", 1, s(35, 90, 5, 20, 30, 8, 32, 10, 95)),
            _row(SEASON, "g2", 2, s(42, 82, 12, 28, 16, 9, 25, 11, 105)),
        ]
    )


def test_formulas_match_hand_calculation() -> None:
    out = team_season_stats(_hand_example(), [SEASON], COEF).set_index("team_id")
    a = out.loc[1]
    pa = [80 + 0.44 * 20 - 10 + 12, 90 + 0.44 * 30 - 8 + 10]
    pb = [85 + 0.44 * 10 - 12 + 15, 82 + 0.44 * 16 - 9 + 11]
    assert a["games"] == 2
    assert a["poss"] == pytest.approx(sum(pa))
    assert a["ortg"] == pytest.approx(100 * 195 / sum(pa))
    assert a["drtg"] == pytest.approx(100 * 195 / sum(pb))
    assert a["net"] == pytest.approx(a["ortg"] - a["drtg"])
    assert a["pace"] == pytest.approx(sum(pa) / 2)
    assert a["efg_o"] == pytest.approx((75 + 0.5 * 15) / 170)
    assert a["tov_o"] == pytest.approx(22 / sum(pa))
    assert a["orb_o"] == pytest.approx(18 / (18 + 28 + 25))
    assert a["ftr_o"] == pytest.approx(50 / 170)
    assert a["fg3ar_o"] == pytest.approx(45 / 170)
    assert a["efg_d"] == pytest.approx((80 + 0.5 * 20) / 167)
    assert a["tov_d"] == pytest.approx(26 / sum(pb))
    assert a["orb_d"] == pytest.approx(21 / (21 + 30 + 32))
    assert a["ftr_d"] == pytest.approx(26 / 167)
    assert a["fg3ar_d"] == pytest.approx(58 / 167)
    per_game = [
        100 * (100 / pa[0] - 90 / pb[0]),
        100 * (95 / pa[1] - 105 / pb[1]),
    ]
    assert a["net_se"] == pytest.approx(np.std(per_game, ddof=1) / np.sqrt(2))
    b = out.loc[2]
    assert a["net_c"] == pytest.approx(-b["net_c"])
    assert a["net_z"] == pytest.approx(a["net_c"] / a["net_se"])


def test_games_missing_possessions_are_excluded_and_counted() -> None:
    con = _hand_example()
    con.execute("UPDATE raw_leaguegamelog__t SET tov = NULL WHERE game_id = 'g2' AND team_id = 2")
    out = team_season_stats(con, [SEASON], COEF)
    assert (out["games"] == 1).all()
    assert out.attrs["games_excluded"] == 1


def _planted() -> pd.DataFrame:
    """8 teams, round robin x4. Team 1 (steady) and 2 (volatile) have the same mean margin."""
    strength = {1: 6.0, 2: 6.0} | {t: 0.0 for t in range(3, 9)}
    swing = {1: 1.0, 2: 20.0} | {t: 1.0 for t in range(3, 9)}
    rows: list[dict[str, object]] = []
    for k, (a, b) in enumerate(itertools.product(range(1, 9), repeat=2)):
        if a >= b:
            continue
        for rep in range(4):
            sign = 1.0 if (k + rep) % 2 == 0 else -1.0
            margin = (strength[a] + sign * swing[a]) - (strength[b] - sign * swing[b])
            for team, pts in ((a, 100 + margin / 2), (b, 100 - margin / 2)):
                stats = dict(fgm=40, fga=80, fg3m=10, fg3a=25, fta=0, oreb=0, dreb=30, tov=10)
                rows.append(_row(SEASON, f"g{k}_{rep}", team, stats | {"pts": pts}))
    return team_season_stats(_con(rows), [SEASON], COEF)


def test_benchmark_rule_passes_steady_elite_but_not_equal_mean_volatile_team() -> None:
    stats = _planted().set_index("team_id")
    assert abs(stats.loc[1, "net_c"] - stats.loc[2, "net_c"]) < 1.0
    assert stats.loc[2, "net_se"] > 2 * stats.loc[1, "net_se"]
    flags = is_benchmark(stats)
    assert bool(flags.loc[1])
    assert not bool(flags.loc[2])
    assert not flags.loc[3:].any()
    assert (stats.loc[flags, "net_z"] >= TIE_Z).all()


def test_centred_columns_sum_to_zero_per_season() -> None:
    stats = _planted()
    centred = [c for c in stats.columns if c.endswith("_c")]
    assert {"net_c", "ortg_c", "drtg_c", "pace_c", "efg_o_c", "fg3ar_d_c"} <= set(centred)
    sums = stats.groupby("season")[centred].sum()
    assert np.allclose(sums.to_numpy(), 0.0, atol=1e-9)


def _systems_assign() -> pd.DataFrame:
    base = {"season": SEASON, "unit": "team_season", "tier": "box"}
    rows = [
        {**base, "team_id": 1, "side": "O", "axis_1": 0.5, "axis_2": 1.5, "axis_3": np.nan},
        {**base, "team_id": 2, "side": "O", "axis_1": -0.5, "axis_2": 2.5, "axis_3": np.nan},
        {**base, "team_id": 1, "side": "D", "axis_1": 3.0, "axis_2": np.nan, "axis_3": np.nan},
        {**base, "team_id": 2, "side": "D", "axis_1": 4.0, "axis_2": np.nan, "axis_3": np.nan},
        {**base, "team_id": 1, "side": "O", "unit": "segment", "axis_1": 99.0},
        {**base, "team_id": 1, "side": "O", "tier": "pbp", "axis_1": 98.0},
    ]
    return pd.DataFrame(rows)


def test_add_axes_merges_box_team_season_axes_and_keeps_missing_nan() -> None:
    stats = team_season_stats(_hand_example(), [SEASON], COEF)
    extra = stats.iloc[:1].assign(team_id=3, season=SEASON)
    out = add_axes(pd.concat([stats, extra], ignore_index=True), _systems_assign())
    axes = sorted(c for c in out.columns if c.startswith("axis_"))
    assert axes == ["axis_d_1", "axis_o_1", "axis_o_2"]
    by = out.set_index("team_id")
    assert by.loc[1, "axis_o_1"] == 0.5 and by.loc[2, "axis_d_1"] == 4.0
    assert by.loc[1, "axis_o_2"] == 1.5
    assert by.loc[3, axes].isna().all()


def test_percentiles_equal_numpy_quantile_and_counts() -> None:
    rng = np.random.default_rng(42)
    frame = pd.DataFrame({"net_c": rng.normal(0, 3, 500), "axis_o_1": rng.normal(0, 1, 500)})
    frame.loc[:9, "axis_o_1"] = np.nan
    mask = pd.Series(np.arange(500) % 5 == 0, index=frame.index)
    table = benchmark_table(frame, mask)
    assert set(table.columns) == {"stat", "group", "q", "value", "n"}
    for stat in ("net_c", "axis_o_1"):
        for group, sel in (("benchmark", mask), ("all", pd.Series(True, index=frame.index))):
            values = frame.loc[sel, stat].dropna().to_numpy()
            rows = table[(table["stat"] == stat) & (table["group"] == group)]
            assert rows["q"].tolist() == [0.1, 0.25, 0.5, 0.75, 0.9]
            assert rows["value"].to_numpy() == pytest.approx(
                np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])
            )
            assert (rows["n"] == len(values)).all()


def test_heldout_coverage_is_eighty_percent_for_same_distribution() -> None:
    rng = np.random.default_rng(42)
    train = pd.DataFrame(
        {"net_z": 3.0, "net_c": 0.0, "efg_o_c": rng.normal(0, 1, 20_000)}, index=range(20_000)
    )
    held = pd.DataFrame(
        {"net_z": 3.0, "net_c": 0.0, "efg_o_c": rng.normal(0, 1, 2_000)}, index=range(2_000)
    )
    held = pd.concat([held, held.iloc[:50].assign(net_z=0.0, efg_o_c=99.0)], ignore_index=True)
    table = benchmark_table(train, is_benchmark(train))
    cov = heldout_coverage(table, held).set_index("stat")
    row = cov.loc["efg_o_c"]
    assert row["n"] == 2_000  # non-benchmark rows are ignored
    assert row["inside"] == pytest.approx(0.80, abs=0.03)
    assert row["lo"] < row["inside"] < row["hi"]
    assert row["expected"] == 0.80


def test_heldout_coverage_without_benchmark_rows_is_nan() -> None:
    train = pd.DataFrame({"net_z": [3.0] * 50, "efg_o_c": np.linspace(-1, 1, 50)})
    table = benchmark_table(train, is_benchmark(train))
    held = pd.DataFrame({"net_z": [0.0], "efg_o_c": [0.0]})
    cov = heldout_coverage(table, held).set_index("stat")
    assert cov.loc["efg_o_c", "n"] == 0
    assert np.isnan(cov.loc["efg_o_c", "inside"])


@real
def test_real_2023_24_team_season_stats() -> None:
    assert REAL_DB is not None
    coef = json.loads(
        (Path(REAL_DB).resolve().parents[1] / "outputs/phase2/systems_summary.json").read_text()
    )["possession_coef"]
    con = duckdb.connect(REAL_DB, read_only=True)
    out = team_season_stats(con, [SEASON], coef)
    assert len(out) == 30
    assert (out["games"] == 82).all()
    assert abs((out["net"] * out["poss"]).sum()) / out["poss"].sum() < 0.5
    assert 110 < out["ortg"].mean() < 120
