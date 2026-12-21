"""Benchmarks (F): league-relative team stats summarised over benchmark teams.

Data tier: box (game logs, Phase 2 box-tier team-season axes). A benchmark team-season is one
whose season-centred net rating is significantly above the season mean (z >= TIE_Z); the
thresholds the app shows are percentiles of the centred stats over those teams, never chosen
numbers. Possessions are the M1 count from :func:`simnba.exposure.team_game_poss`.
"""

from collections.abc import Sequence

import duckdb
import numpy as np
import pandas as pd

from simnba.exposure import team_game_poss
from simnba.games import PLAYED_PREDICATE
from simnba.phase3 import TIE_Z
from simnba.system_factors import _axis_table

QS = (0.1, 0.25, 0.5, 0.75, 0.9)
EXPECTED_COVERAGE = 0.80  # the benchmark p10-p90 band holds 80% of benchmark teams by design
_BOX_TIER = "box"
_RAW = ("fgm", "fga", "fg3m", "fg3a", "fta", "oreb", "dreb", "tov", "pts")
STATS = (
    "ortg",
    "drtg",
    "net",
    "pace",
    *(f"{f}_{side}" for side in "od" for f in ("efg", "tov", "orb", "ftr", "fg3ar")),
)


def _game_rows(con: duckdb.DuckDBPyConnection, seasons: list[str]) -> pd.DataFrame:
    """Played team-games with the opponent's box line alongside (``opp_`` columns)."""
    own = ", ".join(f"a.{c}" for c in _RAW)
    opp = ", ".join(f"b.{c} AS opp_{c}" for c in _RAW)
    return con.execute(
        f"""
        WITH g AS (
            SELECT * FROM raw_leaguegamelog__t WHERE season = any(?) AND {PLAYED_PREDICATE}
        )
        SELECT a.season, a.game_id, a.team_id, b.team_id AS opp_id, {own}, {opp}
        FROM g a JOIN g b
          ON a.season = b.season AND a.game_id = b.game_id AND a.team_id <> b.team_id
        """,
        [seasons],
    ).df()


def _aggregate(sums: pd.DataFrame, per_game_net: pd.Series) -> pd.DataFrame:
    s = sums
    out = pd.DataFrame(index=s.index)
    out["games"] = per_game_net.groupby(level=[0, 1]).size()
    out["poss"] = s["poss"]
    out["ortg"] = 100 * s["pts"] / s["poss"]
    out["drtg"] = 100 * s["opp_pts"] / s["opp_poss"]
    out["net"] = out["ortg"] - out["drtg"]
    out["pace"] = s["poss"] / out["games"]
    for side, p, q in (("o", "", "opp_"), ("d", "opp_", "")):
        out[f"efg_{side}"] = (s[f"{p}fgm"] + 0.5 * s[f"{p}fg3m"]) / s[f"{p}fga"]
        out[f"tov_{side}"] = s[f"{p}tov"] / s[f"{p}poss"]
        out[f"orb_{side}"] = s[f"{p}oreb"] / (s[f"{p}oreb"] + s[f"{q}dreb"])
        out[f"ftr_{side}"] = s[f"{p}fta"] / s[f"{p}fga"]
        out[f"fg3ar_{side}"] = s[f"{p}fg3a"] / s[f"{p}fga"]
    return out


def team_season_stats(
    con: duckdb.DuckDBPyConnection, seasons: Sequence[str], coef: float
) -> pd.DataFrame:
    """Return one row per (season, team_id) of rating, pace and four-factor stats.

    Offence stats use the team's rows, defence stats the opponent's rows of the same games
    (ortg = 100 * sum pts / sum poss, etc.). ``net_se`` is the standard error of the mean
    per-game net rating, ``<stat>_c`` is the stat minus the season's mean over teams (the
    level drift between eras is removed), and ``net_z = net_c / net_se``. Played games whose
    possessions or box stats are undefined for either side are excluded; their number is in
    ``.attrs["games_excluded"]``. Seasons are bound as parameters.
    """
    wanted = list(seasons)
    games = _game_rows(con, wanted)
    poss = team_game_poss(con, wanted, coef)[["season", "game_id", "team_id", "poss"]]
    games = games.merge(poss, on=["season", "game_id", "team_id"], how="left")
    games = games.merge(
        poss.rename(columns={"team_id": "opp_id", "poss": "opp_poss"}),
        on=["season", "game_id", "opp_id"],
        how="left",
    )
    needed = [*_RAW, *(f"opp_{c}" for c in _RAW), "poss", "opp_poss"]
    usable = games.dropna(subset=needed)
    # a game is excluded for both teams, so count games rather than team rows
    games_excluded = games.loc[~games.index.isin(usable.index), "game_id"].nunique()
    keys = ["season", "team_id"]
    per_game_net = 100 * (usable["pts"] / usable["poss"] - usable["opp_pts"] / usable["opp_poss"])
    per_game_net.index = pd.MultiIndex.from_frame(usable[keys])
    sums = usable.groupby(keys)[needed].sum()
    out = _aggregate(sums, per_game_net)
    sd = per_game_net.groupby(level=[0, 1]).std(ddof=1)
    out["net_se"] = sd / np.sqrt(out["games"])
    out = out.reset_index()
    for stat in STATS:
        out[f"{stat}_c"] = out[stat] - out.groupby("season")[stat].transform("mean")
    out["net_z"] = out["net_c"] / out["net_se"]
    out.attrs["games_excluded"] = int(games_excluded)
    return out


def add_axes(stats: pd.DataFrame, systems_assign: pd.DataFrame) -> pd.DataFrame:
    """Left-merge box-tier team-season style axes as ``axis_o_<j>`` and ``axis_d_<j>``.

    Only axis columns with data on that side are added; teams without a row stay NaN
    (a missing tier is never filled).
    """
    out = stats
    for side in "OD":
        axes = _axis_table(systems_assign, side, _BOX_TIER)
        axes.columns = [str(c).replace("axis_", f"axis_{side.lower()}_") for c in axes.columns]
        out = out.merge(axes.reset_index(), on=["season", "team_id"], how="left")
    return out


def is_benchmark(stats: pd.DataFrame) -> pd.Series:
    """True for team-seasons whose centred net rating is significantly above the season mean."""
    return stats["net_z"] >= TIE_Z


def _table_stats(stats: pd.DataFrame) -> list[str]:
    centred = [c for c in stats.columns if c.endswith("_c")]
    axes = [c for c in stats.columns if c.startswith(("axis_o_", "axis_d_"))]
    return centred + axes


def benchmark_table(stats: pd.DataFrame, mask: pd.Series, qs: Sequence[float] = QS) -> pd.DataFrame:
    """Return percentiles of every centred stat and axis for benchmark teams and all teams.

    Long format: ``stat, group ("benchmark" | "all"), q, value, n`` with ``n`` the non-NaN
    count behind the percentiles (NaN values where it is zero).
    """
    rows = []
    for stat in _table_stats(stats):
        for group, sel in (("benchmark", mask), ("all", pd.Series(True, index=stats.index))):
            values = stats.loc[sel, stat].dropna().to_numpy()
            for q in qs:
                value = float(np.quantile(values, q)) if len(values) else float("nan")
                rows.append((stat, group, q, value, len(values)))
    return pd.DataFrame(rows, columns=["stat", "group", "q", "value", "n"])


def _wilson(k: float, n: int, z: float = TIE_Z) -> tuple[float, float]:
    """Wilson score interval for a binomial share (z is the two-sided 95% normal quantile)."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def heldout_coverage(table: pd.DataFrame, heldout: pd.DataFrame) -> pd.DataFrame:
    """Share of held-out benchmark teams inside the benchmark p10-p90 band, per stat.

    Columns: ``stat, n, inside, lo, hi, expected`` (``lo, hi`` a Wilson 95% interval; the
    expected share is 0.80). A stat with no held-out values has n = 0 and NaN shares.
    """
    bench = table[table["group"] == "benchmark"]
    held = heldout[is_benchmark(heldout)]
    rows = []
    for stat, band in bench.groupby("stat", sort=False):
        lo_q = band.loc[np.isclose(band["q"], 0.1), "value"].iloc[0]
        hi_q = band.loc[np.isclose(band["q"], 0.9), "value"].iloc[0]
        values = held[stat].dropna() if stat in held else pd.Series(dtype=float)
        n = len(values)
        if n == 0:
            rows.append((stat, 0, np.nan, np.nan, np.nan, EXPECTED_COVERAGE))
            continue
        k = int(((values >= lo_q) & (values <= hi_q)).sum())
        lo, hi = _wilson(k, n)
        rows.append((stat, n, k / n, lo, hi, EXPECTED_COVERAGE))
    return pd.DataFrame(rows, columns=["stat", "n", "inside", "lo", "hi", "expected"])
