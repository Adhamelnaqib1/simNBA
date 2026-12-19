"""Shot-zone counts per team-game from play-by-play (team and opponent).

Zones use the NBA's court geometry (coordinates in tenths of a foot, hoop at the origin); the
cut-offs are court definitions, not fitted values. All aggregation runs in DuckDB.
"""

from collections.abc import Sequence

import duckdb
import pandas as pd

from simnba.config import season_start_year
from simnba.games import PLAYED_PREDICATE

__all__ = ["ZONES", "games_without_pbp", "pbp_zone_counts"]

ZONES = ("rim", "paint", "mid", "corner3", "ab3")

_PBP = "raw_playbyplayv3__playbyplay"
_GAMELOG = "raw_leaguegamelog__t"

# Restricted area radius 4 ft, lane half-width 8 ft, free-throw line 19 ft from the baseline
# (y = 137.5 with the hoop at 0), corner-three straight segment ends 14 ft from the baseline.
_ZONE_SQL = """
case
    when x_legacy is null or y_legacy is null or shot_value not in (2, 3) or shot_value is null
        then 'unknown'
    when shot_value = 2 and sqrt(x_legacy * x_legacy + y_legacy * y_legacy) <= 40 then 'rim'
    when shot_value = 2 and abs(x_legacy) <= 80 and y_legacy <= 137.5 then 'paint'
    when shot_value = 2 then 'mid'
    when y_legacy <= 87.5 then 'corner3'
    else 'ab3'
end
"""

_COUNT_COLS = [f"{z}_fga" for z in ZONES] + ["unknown_fga"]


def _validate(seasons: Sequence[str]) -> list[str]:
    """Return ``seasons`` as a list after checking every entry's format."""
    for season in seasons:
        season_start_year(season)
    return list(seasons)


def _check_pairs(con: duckdb.DuckDBPyConnection, seasons: list[str]) -> None:
    """Raise ValueError if any game in the game log has other than two team rows."""
    bad = con.execute(
        f"select game_id, count(*) from {_GAMELOG} where season = any(?) "
        "group by game_id having count(*) <> 2 order by game_id",
        [seasons],
    ).fetchall()
    if bad:
        listed = ", ".join(f"{g} ({n} rows)" for g, n in bad[:10])
        raise ValueError(f"games without exactly 2 team rows in {_GAMELOG}: {listed}")


def games_without_pbp(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> list[str]:
    """Return sorted game_ids in the game log for ``seasons`` that have no PBP rows at all."""
    wanted = _validate(seasons)
    rows = con.execute(
        f"select distinct g.game_id from {_GAMELOG} g "
        f"where g.season = any(?) and {PLAYED_PREDICATE} and not exists "
        f"(select 1 from {_PBP} p where p.game_id = g.game_id and p.season = any(?)) "
        "order by g.game_id",
        [wanted, wanted],
    ).fetchall()
    return [r[0] for r in rows]


def pbp_zone_counts(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Field-goal attempts per zone for every team-game in ``seasons``, plus opponent counts.

    One row per (game_id, team_id) for both teams (taken from the game log). Games with no PBP
    rows are omitted (see :func:`games_without_pbp`); a team with no shots gets zeros. Shots
    with missing coordinates or a value other than 2 or 3 go to ``unknown_fga``, never a zone.
    """
    wanted = _validate(seasons)
    _check_pairs(con, wanted)
    sums = ", ".join(
        f"count(*) filter (where zone = '{name}')::bigint as {name}_fga"
        for name in [*ZONES, "unknown"]
    )
    opp = ", ".join(f"o.{c} as opp_{c}" for c in _COUNT_COLS)
    own = ", ".join(f"t.{c}" for c in _COUNT_COLS)
    query = f"""
    with shots as (
        select game_id, team_id, {_ZONE_SQL} as zone
        from {_PBP}
        where season = any(?) and is_field_goal = 1
    ),
    agg as (
        select game_id, team_id, {sums} from shots group by game_id, team_id
    ),
    teams as (
        select g.season, g.game_id, g.team_id,
               {", ".join(f"coalesce(a.{c}, 0)::bigint as {c}" for c in _COUNT_COLS)}
        from {_GAMELOG} g
        left join agg a on a.game_id = g.game_id and a.team_id = g.team_id
        where g.season = any(?)
          and g.game_id in (select distinct game_id from {_PBP} where season = any(?))
    )
    select t.season, t.game_id, t.team_id, {own}, {opp}
    from teams t
    join teams o on o.game_id = t.game_id and o.team_id <> t.team_id
    order by t.season, t.game_id, t.team_id
    """
    out = con.execute(query, [wanted, wanted, wanted]).df()
    return out.astype({c: "int64" for c in out.columns[3:]})
