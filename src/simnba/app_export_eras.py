"""Export the era files and fit.json the site reads (contract version 5, web/lib/data/types.ts).

Reads saved outputs (read only) and the season box totals from DuckDB, then writes
``eras/index.json``, ``eras/players.json``, ``eras/<season>.json`` and ``fit.json`` under ``--out``.
A missing value is ``null`` or an absent key, never 0 and never a league average.

Run: ``python -m simnba.app_export_eras --db <duckdb> --main <folder> --app <folder> --out <dir>``
where ``--main`` holds ``models/``, ``outputs/`` and ``data/`` and ``--app`` holds
``outputs/app/factor_draws.npz``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from simnba import era_data, era_translate, system_factors
from simnba.era_regression import ENV, EraRegression
from simnba.phase5 import LARGE_MINUTES

# Same order as ERA_STATS in web/lib/data/types.ts; the loader requires all eleven.
ERA_STATS: tuple[str, ...] = (
    "pts",
    "fga",
    "fg3a",
    "fta",
    "oreb",
    "dreb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
)
FIT_SEASON = "2025-26"
FIT_TIER = "box"
# The site's game-log table; era_data reads the same table for the box totals.
PLAYER_LOG_TABLE = "raw_leaguegamelog__p"
ROLE_MODEL = "roles_full"
OFFENCE_AXES_MODEL = "axes_O_box"
DEFENCE_AXES_MODEL = "axes_D_box"
ROLE_DECIMALS = 5
THREE_DECIMALS = 5
# Bootstrap draws only ever draw intervals, so eight decimals keep every shown range within
# 0.0000025 percentage points of the full draw while the gzipped fit.json falls from about
# 175 KB to about 83 KB. Betas and the other model numbers keep full precision.
DRAW_DECIMALS = 8

# Plain names for the page, keyed by the csv names in data/reference/cluster_names.csv.
ROLE_NAMES: dict[str, str] = {
    "Interior big (roll / cut / putback)": "Interior big",
    "Off-ball wing / spot-up shooter": "Off-ball shooter",
    "Frontcourt forward (post-up / hybrid)": "Frontcourt forward",
    "Primary ball handler (on-ball creator)": "Ball handler",
}
AXIS_NAMES: dict[str, str] = {
    "Interior & physical (vs perimeter spacing)": "Inside and physical play",
    "Tempo & ball movement": "Tempo and ball movement",
    "Pressure / turnover-forcing defence": "Pressure and turnovers",
    "Rim protection & three-point denial": "Rim protection",
}

INDEX_PATH = "eras/index.json"
PLAYERS_PATH = "eras/players.json"
FIT_PATH = "fit.json"


@dataclass(frozen=True)
class Output:
    """One file to write: its path under the output folder, its payload and its row count."""

    relpath: str
    payload: Any
    rows: int


@dataclass(frozen=True)
class FileRow:
    """What the printed table shows for one written file."""

    file: str
    rows: int
    size: int
    gzip_size: int


def require_input(path: Path) -> Path:
    """Return ``path`` if it is a file; otherwise say which input is missing."""
    if not path.is_file():
        raise FileNotFoundError(f"missing input file {path}: run the phase that writes it first")
    return path


def finite(value: Any, what: str) -> float:
    """Return ``value`` as a float, refusing NaN and infinity (the site cannot read them)."""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} is not a finite number: {value!r}")
    return number


def whole(value: Any, what: str) -> int | float:
    """Write a whole number without a decimal point; any other value keeps full precision."""
    number = finite(value, what)
    return int(number) if number.is_integer() else number


def _index_by(frame: pd.DataFrame, keys: list[str], what: str) -> pd.DataFrame:
    """Index ``frame`` by ``keys``; a duplicate key is an error, never a silent pick."""
    if frame.duplicated(keys).any():
        raise ValueError(f"duplicate {what} rows for key {keys}")
    return frame.set_index(keys)


def exported_seasons(league_env: Mapping[str, Mapping[str, float | None]]) -> list[str]:
    """The seasons from the first complete one on; leading seasons without pace (1979-80) go.

    A season with a missing environment value after the first complete season is an error:
    the site cannot draw an era through a hole, and dropping it silently would hide the gap.
    """
    seasons = sorted(league_env)
    complete = [all(league_env[s].get(k) is not None for k in ENV) for s in seasons]
    if not any(complete):
        return []
    first = complete.index(True)
    gaps = [s for s, ok in zip(seasons[first:], complete[first:], strict=True) if not ok]
    if gaps:
        raise ValueError(f"league environment has no values for seasons {gaps} inside the range")
    return seasons[first:]


def games_played(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame:
    """Games with minutes per (season, player), summed over the teams of a traded player.

    One row per (season, player_id) with ``games`` the count of game-log rows with ``"min" > 0``.
    Raises ValueError for invalid seasons, as era_data does.
    """
    wanted = era_data.check_era_seasons(seasons)
    rows = con.execute(
        f"""
        SELECT season, player_id, count(*) AS games
        FROM {PLAYER_LOG_TABLE}
        WHERE season = any(?) AND "min" > 0
        GROUP BY season, player_id
        ORDER BY season, player_id
        """,
        [wanted],
    ).df()
    rows["player_id"] = rows["player_id"].astype("int64")
    rows["games"] = rows["games"].astype("int64")
    return rows


def season_file(
    season: str, box: pd.DataFrame, three: pd.DataFrame, games: pd.DataFrame
) -> dict[str, Any]:
    """One ``eras/<season>.json``: players with minutes, games, their totals and 3-point posterior.

    ``box`` is the output of ``era_data.player_season_box``: one row per (season, player), with
    ``min_<stat>`` the minutes in which that stat was recorded. A stat with no recorded minutes
    for a player is null in both arrays; a stat nobody recorded is an absent key. ``games`` is
    the output of ``games_played``; ``games`` and ``gameMinutes`` follow ``ids``. Minutes per game
    is ``gameMinutes / games``, so a player with no games is an error, never a guess.
    """
    rows = _index_by(
        box.loc[(box["season"] == season) & (box["minutes"] > 0)],
        ["player_id"],
        f"{season} box",
    ).sort_index()
    posterior = _index_by(three.loc[three["season"] == season], ["player_id"], f"{season} three")
    game_counts = _index_by(games.loc[games["season"] == season], ["player_id"], f"{season} games")
    ids = [int(pid) for pid in rows.index]
    played = [_games_of(game_counts, season, pid) for pid in ids]
    game_minutes = [
        whole(rows.loc[pid, "minutes"], f"{season} {pid} season minutes") for pid in ids
    ]
    total: dict[str, list[int | float | None]] = {}
    minutes: dict[str, list[int | float | None]] = {}
    for stat in ERA_STATS:
        mins = rows[f"min_{stat}"].to_numpy(dtype=np.float64)
        recorded = mins > 0
        if not recorded.any():
            continue
        values = rows[stat].to_numpy(dtype=np.float64)
        total[stat] = [
            whole(v, f"{season} {stat} total") if r else None
            for v, r in zip(values, recorded, strict=True)
        ]
        minutes[stat] = [
            whole(m, f"{season} {stat} minutes") if r else None
            for m, r in zip(mins, recorded, strict=True)
        ]
    names = [_player_name(rows.loc[pid, "player_name"], season, pid) for pid in ids]
    return {
        "season": season,
        "ids": ids,
        "names": names,
        "games": played,
        "gameMinutes": game_minutes,
        "total": total,
        "minutes": minutes,
        "three": [_three_entry(posterior, pid, season) for pid in ids],
    }


def _games_of(game_counts: pd.DataFrame, season: str, pid: int) -> int:
    """A player's games with minutes in a season: a whole number of at least 1, else an error."""
    if pid not in game_counts.index:
        raise ValueError(f"{season} player {pid} has no games with minutes in the game log")
    number = finite(game_counts.loc[pid, "games"], f"{season} player {pid} games")
    if not number.is_integer() or number < 1:
        raise ValueError(
            f"{season} player {pid} has {number!r} games, need a whole number of 1 or more"
        )
    return int(number)


def _player_name(value: Any, season: str, pid: int) -> str:
    """The box's name for a player; a missing name is an error, never a blank."""
    if not isinstance(value, str) or not value:
        raise ValueError(f"{season} player {pid} has no name in the box")
    return value


def _three_entry(posterior: pd.DataFrame, pid: int, season: str) -> dict[str, float] | None:
    """Shrunk 3-point skill with its 95% ends and attempts; null without a posterior row."""
    if pid not in posterior.index:
        return None
    row = posterior.loc[pid]
    return {
        "median": round(finite(row["median"], f"{season} {pid} median"), THREE_DECIMALS),
        "lo": round(finite(row["lo"], f"{season} {pid} lo"), THREE_DECIMALS),
        "hi": round(finite(row["hi"], f"{season} {pid} hi"), THREE_DECIMALS),
        "attempts": round(finite(row["fg3a_p"], f"{season} {pid} attempts"), THREE_DECIMALS),
    }


def players_file(files: Sequence[Mapping[str, Any]], seasons: Sequence[str]) -> dict[str, Any]:
    """``eras/players.json``: every player of the season files, with the season positions he has.

    ``files`` must be the season files in the order of ``seasons``. Each player's name is the
    one of his latest season.
    """
    if [f["season"] for f in files] != list(seasons):
        raise ValueError("season files must be given in the order of the exported seasons")
    appearances: dict[int, list[int]] = {}
    latest_name: dict[int, str] = {}
    for position, file in enumerate(files):
        for pid, name in zip(file["ids"], file["names"], strict=True):
            appearances.setdefault(pid, []).append(position)
            latest_name[pid] = name
    players = [
        {"id": pid, "name": latest_name[pid], "seasons": appearances[pid]}
        for pid in sorted(appearances)
    ]
    return {"players": players}


def three_distance(z: pd.DataFrame, seasons: Sequence[str]) -> list[list[float]]:
    """Season-to-season era distance, computed as Phase 5 computes it for the 3-point drift.

    ``z`` is the standardised era feature table (index: season). The distance is the one
    ``era_translate.era_distance`` returns, so it is symmetric with a zero diagonal.
    """
    return [[era_translate.era_distance(z, s, [t]) for t in seasons] for s in seasons]


def role_shares(values: Sequence[float]) -> list[float]:
    """Round role membership to 5 decimals so the shares add to exactly 1.

    Plain rounding can miss 1 by a few 1e-5, and the site loader accepts only 1e-6. Largest
    remainder rounding gives back whole units of 1e-5 that sum to 1, so no share moves by more
    than one unit.
    """
    if any(v < 0 for v in values):
        raise ValueError(f"role shares cannot be negative: {list(values)}")
    if abs(sum(values) - 1.0) > 1e-9:
        raise ValueError(f"role shares must add to 1, got {sum(values)!r}")
    scale = 10**ROLE_DECIMALS
    raw = [finite(v, "role share") * scale for v in values]
    units = [math.floor(v) for v in raw]
    spare = scale - sum(units)
    by_remainder = sorted(range(len(raw)), key=lambda i: (-(raw[i] - units[i]), i))
    for i in by_remainder[:spare]:
        units[i] += 1
    return [u / scale for u in units]


def fit_stat_payload(
    stat: str,
    terms: np.ndarray,
    beta: np.ndarray,
    draws: np.ndarray,
    axis_counts: Mapping[str, int],
) -> tuple[dict[str, Any], int]:
    """One ``fit.json`` stat: its terms, betas and draws, and how many draws failed.

    The factor file numbers axes from 1 (``<stat>__terms``); the contract counts them from 0.
    A draw with a NaN is a failed replicate and is dropped, and the count is returned.
    """
    # side_for answers "O" or "D"; the contract spells the sides in lower case.
    side = system_factors.side_for(stat).lower()
    axes = axis_counts[side]
    if terms.ndim != 2 or terms.shape[1] != 2:
        raise ValueError(f"{stat}: terms must have a role and an axis per row")
    term_out: list[dict[str, int]] = []
    for role, axis in terms.tolist():
        if not 1 <= axis <= axes:
            raise ValueError(
                f"{stat}: axis {axis} is outside 1..{axes}; the factor file counts from 1"
            )
        term_out.append({"role": int(role), "axis": int(axis) - 1})
    ok = np.isfinite(draws).all(axis=1)
    if not ok.any():
        raise ValueError(f"{stat}: every draw failed")
    payload = {
        "stat": stat,
        "side": side,
        "terms": term_out,
        "beta": [finite(b, f"{stat} beta") for b in beta],
        "draws": np.round(draws[ok], DRAW_DECIMALS).tolist(),
    }
    return payload, int((~ok).sum())


def short_names(names: Sequence[str], table: Mapping[str, str]) -> list[str]:
    """The plain name for each csv name; a csv name with no entry is an error."""
    out: list[str] = []
    for name in names:
        if name not in table:
            raise ValueError(f"no short name for {name!r}; add it to ROLE_NAMES or AXIS_NAMES")
        out.append(table[name])
    return out


def read_cluster_names(path: Path, model: str) -> dict[int, str]:
    """The csv names of one model, keyed by cluster number."""
    frame = pd.read_csv(require_input(path))
    rows = frame[frame["model"] == model]
    names = {int(c): str(n) for c, n in zip(rows["cluster"], rows["name"], strict=True)}
    if len(names) != len(rows):
        raise ValueError(f"{path}: duplicate cluster numbers for {model}")
    return names


def in_order(names: Mapping[int, str], first: int) -> list[str]:
    """The names of clusters ``first``, ``first + 1``, ...; a gap in the numbers is an error."""
    expected = list(range(first, first + len(names)))
    if sorted(names) != expected:
        raise ValueError(f"cluster numbers must run {first}..{expected[-1]}, got {sorted(names)}")
    return [names[c] for c in expected]


def model_payload(model: EraRegression) -> dict[str, Any]:
    """The contract's ``EraModel`` for one stat, from the fitted regression (full precision)."""
    return {
        "shift": model.shift,
        "stretch": model.stretch,
        "env": _in_env_order(model.env_coef),
        "envRel": _in_env_order(model.env_rel_coef),
        "envSd": _in_env_order(model.env_sd),
        "meanSd": model.mean_sd,
        "intercept": model.intercept,
        "slope": model.slope,
        "variance": {
            "const": model.var_coef["const"],
            "distance": model.var_coef["distance"],
            "invMinutes": model.var_coef["inv_minutes"],
            "pointSq": model.var_coef["rank_sq"],
        },
        "qLo": model.q_lo,
        "qHi": model.q_hi,
    }


def _in_env_order(values: Mapping[str, float]) -> list[float]:
    """A per-environment dict as a list in ERA_ENV order (pace, ortg, fg3_pct, fg3a_share)."""
    return [finite(values[k], f"environment {k}") for k in ENV]


def actual_max(box: pd.DataFrame, stat: str, seasons: Sequence[str]) -> list[float | None]:
    """Largest per-36 rate of a stat among players above LARGE_MINUTES, per season; null if none."""
    rates = era_translate.rates(box, stat)
    large = rates[rates["weight"] > LARGE_MINUTES]
    best = large.groupby("season")["rate"].max()
    return [finite(best[s], f"{stat} {s} actualMax") if s in best.index else None for s in seasons]


def era_runs(eras: pd.DataFrame, seasons: Sequence[str]) -> list[dict[str, Any]]:
    """The eras cut to the exported seasons, each a run of consecutive seasons with its label."""
    era_of = dict(zip(eras["season"], eras["era_id"], strict=True))
    missing = [s for s in seasons if s not in era_of]
    if missing:
        raise ValueError(f"no era for seasons {missing}")
    runs: list[dict[str, Any]] = []
    for season in seasons:
        era_id = int(era_of[season])
        if runs and runs[-1]["id"] == era_id:
            runs[-1]["last"] = season
        else:
            runs.append({"id": era_id, "first": season, "last": season})
    for run in runs:
        run["label"] = f"{run['first']} to {run['last']}"
    return runs


def _season_value(mapping: Mapping[str, Any], season: str, what: str) -> float:
    """A saved value for one season; a season with no saved value is an error."""
    if season not in mapping:
        raise ValueError(f"no {what} for season {season}")
    return finite(mapping[season], f"{what} {season}")


def build_index(
    seasons: Sequence[str],
    regression: Mapping[str, Any],
    three_point: Mapping[str, Any],
    eras: pd.DataFrame,
    z: pd.DataFrame,
    box: pd.DataFrame,
) -> dict[str, Any]:
    """``eras/index.json``: seasons, eras, the regression per stat, means, environment and 3P."""
    drift = finite(three_point["drift"]["c"], "three-point drift")
    if drift < 0:
        raise ValueError(f"three-point drift must be zero or more, got {drift!r}")
    models = {s: model_payload(EraRegression.from_dict(regression["models"][s])) for s in ERA_STATS}
    means = {
        s: [
            _season_value(regression["league_means"][s], season, f"{s} league mean")
            for season in seasons
        ]
        for s in ERA_STATS
    }
    env = [
        [finite(regression["league_env"][season][k], f"{k} {season}") for k in ENV]
        for season in seasons
    ]
    actual = {s: actual_max(box, s, seasons) for s in ERA_STATS}
    return {
        "seasons": list(seasons),
        "eras": era_runs(eras, seasons),
        "models": models,
        "means": means,
        "env": env,
        "actualMax": actual,
        "three": {
            "intercept": [
                _season_value(three_point["a"], s, "three-point intercept") for s in seasons
            ],
            "drift": drift,
            "distance": three_distance(z, seasons),
        },
    }


def build_fit(
    roles: pd.DataFrame,
    systems: pd.DataFrame,
    draws: Mapping[str, np.ndarray],
    team_of: Mapping[int, int | None],
    role_names: Sequence[str],
    offence_axes: Sequence[str],
    defence_axes: Sequence[str],
) -> tuple[dict[str, Any], dict[str, int]]:
    """``fit.json`` for the latest season, and the count of dropped (NaN) draws per stat."""
    shares = system_factors._role_table(roles).xs(FIT_SEASON, level="season")
    role_columns = [f"p_{k}" for k in range(len(role_names))]
    if list(shares.columns) != role_columns:
        raise ValueError(f"role table has columns {list(shares.columns)}, expected {role_columns}")
    no_log = [int(pid) for pid in shares.index if int(pid) not in team_of]
    if no_log:
        raise ValueError(
            f"fit players {no_log} have no {FIT_SEASON} game log to place them on a team"
        )
    players = [
        {
            "playerId": int(pid),
            "season": FIT_SEASON,
            "teamId": team_of[int(pid)],
            "roles": role_shares([float(v) for v in row]),
        }
        for pid, row in zip(shares.index, shares.to_numpy(), strict=True)
    ]
    axis_counts = {"o": len(offence_axes), "d": len(defence_axes)}
    stats: list[dict[str, Any]] = []
    dropped: dict[str, int] = {}
    for stat in ERA_STATS:
        if f"{stat}__terms" not in draws:
            raise ValueError(f"factor draws have no {stat}")
        payload, n_dropped = fit_stat_payload(
            stat,
            draws[f"{stat}__terms"],
            draws[f"{stat}__beta"],
            draws[f"{stat}__draws"],
            axis_counts,
        )
        stats.append(payload)
        dropped[stat] = n_dropped
    fit = {
        "season": FIT_SEASON,
        "roles": list(role_names),
        "axes": {"o": list(offence_axes), "d": list(defence_axes)},
        "stats": stats,
        "teams": _fit_teams(systems, len(offence_axes), len(defence_axes)),
        "players": players,
    }
    return fit, dropped


def _fit_teams(systems: pd.DataFrame, n_offence: int, n_defence: int) -> list[dict[str, Any]]:
    """Each team's style axes in the latest season, box tier: one value per named axis."""
    rows = systems[
        (systems["season"] == FIT_SEASON)
        & (systems["tier"] == FIT_TIER)
        & (systems["unit"] == "team_season")
    ]
    offence_rows = _rows_by_team(rows[rows["side"] == "O"], "offence")
    defence_rows = _rows_by_team(rows[rows["side"] == "D"], "defence")
    if set(offence_rows) != set(defence_rows):
        raise ValueError("offence and defence team-seasons do not cover the same teams")
    teams = []
    for team_id in sorted(offence_rows):
        teams.append(
            {
                "teamId": team_id,
                "o": _axis_values(offence_rows[team_id], n_offence, "offence"),
                "d": _axis_values(defence_rows[team_id], n_defence, "defence"),
            }
        )
    return teams


def _rows_by_team(rows: pd.DataFrame, side: str) -> dict[int, pd.Series]:
    """One team-season row per team for one side; a team listed twice is an error."""
    if rows.duplicated(["team_id"]).any():
        raise ValueError(f"duplicate {side} team-season rows for a team")
    by_team: dict[int, pd.Series] = {}
    for _, row in rows.iterrows():
        by_team[int(row["team_id"])] = row
    return by_team


def _axis_values(row: pd.Series, count: int, side: str) -> list[float]:
    """axis_1..axis_<count> of one team-season row; a missing axis is an error, never a 0."""
    return [finite(row[f"axis_{j}"], f"{side} axis_{j}") for j in range(1, count + 1)]


def teams_by_player(con: duckdb.DuckDBPyConnection, season: str) -> dict[int, int | None]:
    """The team each player played the most minutes for in a season; null on an exact tie."""
    rows = con.execute(
        f"""
        SELECT player_id, team_id, sum("min") AS minutes
        FROM {PLAYER_LOG_TABLE}
        WHERE season = ? AND "min" IS NOT NULL
        GROUP BY player_id, team_id
        """,
        [season],
    ).fetchall()
    per_player: dict[int, list[tuple[float, int]]] = {}
    for player_id, team_id, minutes in rows:
        per_player.setdefault(int(player_id), []).append((float(minutes), int(team_id)))
    out: dict[int, int | None] = {}
    for player_id, options in per_player.items():
        options.sort(reverse=True)
        tied = len(options) > 1 and options[1][0] == options[0][0]
        out[player_id] = None if tied else options[0][1]
    return out


def dumps(payload: Any) -> bytes:
    """Compact UTF-8 JSON in contract order; NaN and infinity are refused."""
    text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return text.encode("utf-8")


def write_outputs(out: Path, outputs: Sequence[Output]) -> list[FileRow]:
    """Write each file through a temporary name, then move it into place."""
    rows: list[FileRow] = []
    for item in outputs:
        data = dumps(item.payload)
        target = out / item.relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(target.name + ".tmp")
        temporary.write_bytes(data)
        os.replace(temporary, target)
        # mtime 0 keeps the compressed size, and so the printed table, the same on every run.
        gzip_size = len(gzip.compress(data, compresslevel=9, mtime=0))
        rows.append(FileRow(item.relpath, item.rows, len(data), gzip_size))
    return rows


def _load_json(path: Path) -> dict[str, Any]:
    """Read a JSON object from a saved output."""
    loaded = json.loads(require_input(path).read_text(encoding="utf-8"))
    if not isinstance(loaded, dict):
        raise ValueError(f"{path} should hold a JSON object")
    return loaded


def _load_z(features: pd.DataFrame) -> pd.DataFrame:
    """The standardised era features (``z_<feature>`` columns), indexed by season."""
    columns = [c for c in features.columns if str(c).startswith("z_")]
    z = features.set_index("season")[columns]
    return z.rename(columns=lambda c: str(c)[2:]).astype(float)


def run(args: argparse.Namespace) -> list[FileRow]:
    """Build every output from the saved inputs and write it under ``args.out``."""
    main: Path = args.main
    app: Path = args.app
    require_input(Path(args.db))
    regression = _load_json(main / "models" / "era_regression" / "era_regression.json")
    three_point = _load_json(main / "models" / "phase5" / "three_point.json")
    seasons = exported_seasons(regression["league_env"])
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        box = era_data.player_season_box(con, seasons)
        games = games_played(con, seasons)
        team_of = teams_by_player(con, FIT_SEASON)
    finally:
        con.close()
    posterior = pd.read_parquet(
        require_input(main / "outputs" / "phase5" / "three_posterior.parquet")
    )
    features = pd.read_parquet(require_input(main / "outputs" / "phase5" / "era_features.parquet"))
    eras = pd.read_parquet(require_input(main / "outputs" / "phase5" / "eras.parquet"))
    roles = pd.read_parquet(require_input(main / "outputs" / "phase2" / "roles_assign.parquet"))
    systems = pd.read_parquet(require_input(main / "outputs" / "phase2" / "systems_assign.parquet"))
    names_csv = main / "data" / "reference" / "cluster_names.csv"
    with np.load(require_input(app / "outputs" / "app" / "factor_draws.npz")) as archive:
        draws = {k: archive[k] for k in archive.files}

    role_names = short_names(in_order(read_cluster_names(names_csv, ROLE_MODEL), 0), ROLE_NAMES)
    offence_axes = short_names(
        in_order(read_cluster_names(names_csv, OFFENCE_AXES_MODEL), 1), AXIS_NAMES
    )
    defence_axes = short_names(
        in_order(read_cluster_names(names_csv, DEFENCE_AXES_MODEL), 1), AXIS_NAMES
    )

    z = _load_z(features)
    index = build_index(seasons, regression, three_point, eras, z, box)
    season_files = [season_file(season, box, posterior, games) for season in seasons]
    players = players_file(season_files, seasons)
    fit, dropped = build_fit(roles, systems, draws, team_of, role_names, offence_axes, defence_axes)
    outputs = [
        Output(INDEX_PATH, index, len(seasons)),
        Output(PLAYERS_PATH, players, len(players["players"])),
        *[Output(f"eras/{file['season']}.json", file, len(file["ids"])) for file in season_files],
        Output(FIT_PATH, fit, len(fit["players"])),
    ]
    rows = write_outputs(Path(args.out), outputs)
    _print_table(rows, dropped)
    return rows


def _print_table(rows: Sequence[FileRow], dropped: Mapping[str, int]) -> None:
    """Print one line per written file, then the failed (NaN) draws per fit stat."""
    print(f"{'file':<28}{'rows':>8}{'bytes':>12}{'gzip bytes':>12}")
    for row in rows:
        print(f"{row.file:<28}{row.rows:>8}{row.size:>12}{row.gzip_size:>12}")
    failed = {stat: n for stat, n in dropped.items() if n}
    if failed:
        print("fit draws dropped (NaN): " + ", ".join(f"{s} {n}" for s, n in failed.items()))
    else:
        print("fit draws dropped (NaN): none")


def main(argv: list[str] | None = None) -> int:
    """Command line entry point; returns 0 when every file was written."""
    parser = argparse.ArgumentParser(description="Export the era files and fit.json.")
    parser.add_argument("--db", type=Path, required=True, help="DuckDB file, opened read only")
    parser.add_argument(
        "--main", type=Path, required=True, help="folder with models/, outputs/, data/"
    )
    parser.add_argument("--app", type=Path, required=True, help="folder with outputs/app/")
    parser.add_argument(
        "--out", type=Path, required=True, help="output folder, e.g. web/public/data"
    )
    run(parser.parse_args(argv))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
