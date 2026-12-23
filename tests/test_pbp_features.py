"""Tests for PBP shot-zone counts: zone boundaries, pairing, errors and a real-data check."""

import os
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from simnba import pbp_features
from simnba.config import DUCKDB_PATH
from simnba.games import check_seasons
from simnba.pbp_features import ZONES, games_without_pbp, pbp_zone_counts

COLUMNS = [
    "season",
    "game_id",
    "team_id",
    *[f"{z}_fga" for z in ZONES],
    "unknown_fga",
    *[f"opp_{z}_fga" for z in ZONES],
    "opp_unknown_fga",
]


def shot(
    team: int,
    x: float | None,
    y: float | None,
    value: int | None = 2,
    *,
    game: str = "G1",
    season: str = "2023-24",
    fg: int = 1,
) -> dict[str, object]:
    return {
        "season": season,
        "game_id": game,
        "team_id": team,
        "is_field_goal": fg,
        "shot_value": value,
        "x_legacy": x,
        "y_legacy": y,
        "action_type": "Jump Shot",
    }


def make_con(
    shots: list[dict[str, object]],
    log: list[tuple[str, str, int]],
    unplayed: list[tuple[str, str, int]] | None = None,
) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    pbp = pd.DataFrame(shots).astype({"x_legacy": "float64", "y_legacy": "float64"})
    cols = ["season", "game_id", "team_id"]
    gl = pd.DataFrame(log, columns=cols).assign(min=240, wl="W")
    if unplayed:
        gl = pd.concat([gl, pd.DataFrame(unplayed, columns=cols).assign(min=0, wl=None)])
    con.register("pbp_df", pbp)
    con.register("gl_df", gl)
    con.execute("create view raw_playbyplayv3__playbyplay as select * from pbp_df")
    con.execute("create view raw_leaguegamelog__t as select * from gl_df")
    return con


LOG = [("2023-24", "G1", 1), ("2023-24", "G1", 2)]


def one(shots: list[dict[str, object]]) -> pd.Series:
    """Counts for team 1 in G1 given only these shots."""
    out = pbp_zone_counts(make_con(shots, LOG), ["2023-24"])
    return out[out.team_id == 1].iloc[0]


@pytest.mark.parametrize(
    ("x", "y", "value", "zone"),
    [
        (0, 40, 2, "rim"),
        (0, 41, 2, "paint"),
        (80, 137.5, 2, "paint"),
        (81, 100, 2, "mid"),
        (80, 138, 2, "mid"),
        (230, 87.5, 3, "corner3"),
        (230, 88, 3, "ab3"),
    ],
)
def test_zone_boundaries(x: float, y: float, value: int, zone: str) -> None:
    row = one([shot(1, x, y, value)])
    for z in ZONES:
        assert row[f"{z}_fga"] == (1 if z == zone else 0), z
    assert row["unknown_fga"] == 0


def test_free_throws_and_non_fg_ignored() -> None:
    row = one([shot(1, 0, 0, 2, fg=0), shot(1, 0, 0, 1, fg=0)])
    assert row[[f"{z}_fga" for z in ZONES]].sum() == 0
    assert row["unknown_fga"] == 0


def test_unknown_for_null_coords_or_odd_value() -> None:
    row = one([shot(1, None, 10), shot(1, 10, None, 3), shot(1, 0, 0, 1), shot(1, 0, 0, None)])
    assert row["unknown_fga"] == 4
    assert row[[f"{z}_fga" for z in ZONES]].sum() == 0


def test_opponent_mirroring_and_zero_team() -> None:
    out = pbp_zone_counts(make_con([shot(1, 0, 0), shot(1, 0, 0)], LOG), ["2023-24"])
    t1 = out[out.team_id == 1].iloc[0]
    t2 = out[out.team_id == 2].iloc[0]
    assert t1["rim_fga"] == 2 and t1["opp_rim_fga"] == 0
    assert t2["rim_fga"] == 0 and t2["opp_rim_fga"] == 2


def test_column_order_dtypes_and_rows() -> None:
    out = pbp_zone_counts(make_con([shot(1, 0, 0)], LOG), ["2023-24"])
    assert list(out.columns) == COLUMNS
    assert len(out) == 2
    assert all(out[c].dtype == "int64" for c in COLUMNS[3:])


def test_season_filtering() -> None:
    log = [*LOG, ("2022-23", "G0", 1), ("2022-23", "G0", 2)]
    shots = [shot(1, 0, 0), shot(1, 0, 0, game="G0", season="2022-23")]
    con = make_con(shots, log)
    out = pbp_zone_counts(con, ["2022-23"])
    assert set(out.game_id) == {"G0"}
    assert set(out.season) == {"2022-23"}


def test_game_without_pbp_omitted_and_listed() -> None:
    log = [*LOG, ("2023-24", "G2", 1), ("2023-24", "G2", 2)]
    con = make_con([shot(1, 0, 0)], log)
    assert set(pbp_zone_counts(con, ["2023-24"]).game_id) == {"G1"}
    assert games_without_pbp(con, ["2023-24"]) == ["G2"]


def test_unplayed_game_not_listed_without_pbp() -> None:
    unplayed = [("2023-24", "G9", 1), ("2023-24", "G9", 2)]
    con = make_con([shot(1, 0, 0)], LOG, unplayed)
    assert games_without_pbp(con, ["2023-24"]) == []


def test_three_team_rows_raises() -> None:
    con = make_con([shot(1, 0, 0)], [*LOG, ("2023-24", "G1", 3)])
    with pytest.raises(ValueError, match="G1"):
        pbp_zone_counts(con, ["2023-24"])


def test_invalid_season_raises() -> None:
    with pytest.raises(ValueError, match="invalid season"):
        pbp_zone_counts(make_con([shot(1, 0, 0)], LOG), ["2023-25"])


def test_empty_seasons_raises_for_zone_counts() -> None:
    with pytest.raises(ValueError, match="empty"):
        pbp_zone_counts(make_con([shot(1, 0, 0)], LOG), [])


def test_empty_seasons_raises_for_games_without_pbp() -> None:
    with pytest.raises(ValueError, match="empty"):
        games_without_pbp(make_con([shot(1, 0, 0)], LOG), [])


def test_pbp_features_shares_check_seasons() -> None:
    assert pbp_features.check_seasons is check_seasons


def _real_db() -> Path | None:
    path = Path(os.environ.get("SIMNBA_DUCKDB", DUCKDB_PATH))
    return path if path.exists() else None


@pytest.mark.skipif(_real_db() is None, reason="simnba.duckdb not available")
def test_real_2023_24_zones_match_shot_location_api() -> None:
    db = _real_db()
    assert db is not None
    con = duckdb.connect(str(db), read_only=True)
    try:
        out = pbp_zone_counts(con, ["2023-24"])
        api = con.execute(
            "select sum(restricted_area__fga), sum(in_the_paint_non_ra__fga),"
            " sum(mid_range__fga), sum(corner_3__fga),"
            " sum(above_the_break_3__fga + backcourt__fga)"
            " from raw_leaguedashteamshotlocations__base where season = '2023-24'"
        ).fetchone()
    finally:
        con.close()
    assert api is not None
    assert len(out) == 2460
    print(f"\nunknown_fga total: {int(out['unknown_fga'].sum())}")
    for zone, expected in zip(ZONES, api, strict=True):
        got = int(out[f"{zone}_fga"].sum())
        diff = (got - float(expected)) / float(expected) * 100
        print(f"{zone:8s} pbp={got:7d} api={int(expected):7d} diff={diff:+.2f}%")
        assert abs(diff) <= 3, f"{zone} off by {diff:.2f}%"


@pytest.mark.skipif(_real_db() is None, reason="simnba.duckdb not available")
def test_real_2012_13_cancelled_game_not_listed_without_pbp() -> None:
    db = _real_db()
    assert db is not None
    con = duckdb.connect(str(db), read_only=True)
    try:
        missing = games_without_pbp(con, ["2012-13"])
    finally:
        con.close()
    assert "0021201214" not in missing
