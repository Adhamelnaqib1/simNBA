"""Writes the fictional fixture data set in the contract format (web/tests/fixtures/data).

Deterministic: the same code always writes the same bytes. Run from the repository root:

    uv run python web/tests/fixtures/make_fixtures.py

The output is committed. tests/test_app_golden.py runs this module into a temporary folder and
checks that every file equals the committed one, so the fixture cannot drift from its writer.

The shrink factor is already inside every exported rating: the site reads it for display only and
never multiplies a rating by it again.
"""

from __future__ import annotations

import json
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

SEASON = "2025-26"
DRAWS = 20
SCALE = 0.01
ERA_SEASONS: tuple[str, ...] = ("1995-96", "2010-11", "2023-24")
ERA_STATS: tuple[str, ...] = (
    "pts", "fga", "fg3a", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf",
)  # fmt: skip
ERA_IDS: tuple[int, ...] = tuple(range(1001, 1041))
ERA_SEED = 42  # the era part's own generator for its new league numbers
# Plausible per-36 league means and environment ranges for the invented era numbers.
ERA_MEAN_RANGES: dict[str, tuple[float, float]] = {
    "pts": (16.0, 20.0), "fga": (13.0, 16.0), "fg3a": (3.0, 6.0), "fta": (3.0, 5.0),
    "oreb": (1.5, 3.0), "dreb": (4.0, 6.5), "ast": (3.0, 5.0), "stl": (1.0, 1.6),
    "blk": (0.4, 0.9), "tov": (1.8, 3.0), "pf": (3.5, 4.5),
}  # fmt: skip
# pace, points per 100 possessions, 3-point percentage, 3-point attempt share.
ERA_ENV_RANGES: tuple[tuple[float, float], ...] = (
    (94.0, 101.0), (106.0, 116.0), (0.30, 0.38), (0.20, 0.42),
)  # fmt: skip
# Standard deviations of the environment, in the same order as ERA_ENV_RANGES.
ERA_ENV_SD: tuple[float, ...] = (4.0, 3.0, 0.03, 0.10)
ROLES: tuple[str, ...] = ("Perimeter", "Interior", "Creator")
MINUTE_WEIGHTS: tuple[float, ...] = (36, 34, 32, 30, 28, 26, 22, 20, 14, 10, 8)
UNEVEN_TEAM = 4
# The date the fixture rosters were read (teams.json asOf), and the season files' own team split.
AS_OF = "2025-10-20"
PREVIOUS_SEASON = "2012-13"
PREVIOUS_RECORD_WINS: dict[str, tuple[int, ...]] = {
    SEASON: (4, 2, 4, 2),
    PREVIOUS_SEASON: (3, 3, 3, 3),
}
CONFERENCE: dict[int, str] = {1: "East", 2: "East", 3: "West", 4: "West"}
UNEVEN_MINUTES: tuple[float, ...] = (
    41.45, 36.85, 33.25, 28.65, 24.15, 19.85, 18.25, 15.65, 11.05, 7.55, 3.30,
)  # fmt: skip
EXAMPLE_NAMES = {
    "first": (
        "Marlo", "Dane", "Ines", "Ruben", "Tessa", "Oskar", "Lena", "Caspian", "Ada", "Felix",
    ),
    "last": (
        "Quill", "Rasmussen", "Ostrowski", "Delacroix", "Penhale", "Adebayo", "Vinter", "Kaur",
    ),
}  # fmt: skip

# (id, abbr, city, name)
TEAMS: tuple[tuple[int, str, str, str], ...] = (
    (1, "NFK", "Northfield", "Kestrels"),
    (2, "BAY", "Bayport", "Lanterns"),
    (3, "CRF", "Cold River", "Foxes"),
    (4, "HAL", "Halvard", "Tides"),
)

# (name, position or None, rated, has usage row, team ids by last game). Ilse Brannock is traded:
# 1 then 3.
PLAYERS: tuple[tuple[str, str | None, bool, bool, tuple[int, ...]], ...] = (
    ("Dario Velasquez", "G", True, True, (1,)),
    ("Pell Ostrander", "F", True, True, (1,)),
    ("Mateo Ñúñez-Ruiz", "C-F", True, True, (1,)),
    ("Ben Harlow", "G-F", True, True, (1,)),
    ("Ty Harlow", "C", True, True, (1,)),
    ("Thaddeus Montgomery-Okonkwo-Lindqvist III", "F", True, True, (1,)),
    ("Ilse Brannock", None, True, True, (1, 3)),
    ("Marek Solheim", "F", False, True, (1,)),
    ("Ravi Chandrasekar-Holt", "G", True, False, (1,)),
    ("Owen Pike", "C", True, True, (1,)),
    ("Joaquín Ferreira-Díaz", "F", True, True, (1,)),
    ("Keanu Abara", "G", True, True, (2,)),
    ("Lou Gittens", "F", True, True, (2,)),
    ("Hollis Rennick", "C", True, True, (2,)),
    ("Sami Kowal", "G-F", True, True, (2,)),
    ("Noor Vashti", "F", True, True, (2,)),
    ("Piet Aalders", "C-F", True, True, (2,)),
    ("Gus Mellor", "G", True, True, (2,)),
    ("Tomas Lindahl", "F", False, True, (2,)),
    ("Eli Sorrow", "C", True, True, (2,)),
    ("Arlo Brisbane", "G", True, True, (2,)),
    ("Vic Oyelaran", "G-F", True, True, (2,)),
    ("Rosa Ibarra", "F", True, True, (3,)),
    ("Dev Tanaka-Osei", "G", True, True, (3,)),
    ("Cal Winterbourne", "C", True, True, (3,)),
    ("Jonah Prell", "G-F", True, True, (3,)),
    ("Adrian Falk", "F", True, True, (3,)),
    ("Yusuf Okafor", "C-F", True, True, (3,)),
    ("Bea Castellanos", "G", True, True, (3,)),
    ("Ferris Lund", "F", True, True, (3,)),
    ("Nico Brandt", "C", True, True, (3,)),
    ("Sol Marr", "G-F", False, True, (3,)),
    ("Quincy Aldous", "G", True, True, (4,)),
    ("Hugo Teague", "F", True, True, (4,)),
    ("Ines Varga", "C", True, True, (4,)),
    ("Milo Stanhope", "G-F", True, True, (4,)),
    ("Frankie Doyle", "F", True, True, (4,)),
    ("Kenji Adeyemi", "C-F", True, False, (4,)),
    ("Pia Lindqvist", "G", True, True, (4,)),
    ("Remy Okoye", "F", True, True, (4,)),
    ("Wren Haskell", "C", True, True, (4,)),
    ("Tobin Greaves", "G", False, True, (4,)),
    ("Yara Moreau", "F", True, True, (4,)),
)

Obj = dict[str, Any]


def _dump(path: Path, obj: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def _players(rng: np.random.Generator) -> tuple[list[Obj], list[int]]:
    """Rated players first in draw order, then the unrated; returns them and the rated indices."""
    ids = [101 + i for i in range(len(PLAYERS))]
    rated = [i for i, p in enumerate(PLAYERS) if p[2]]
    unrated = [i for i, p in enumerate(PLAYERS) if not p[2]]
    rows: list[Obj] = []
    for draw, i in enumerate(rated):
        name, pos, _, usage, teams = PLAYERS[i]
        rows.append(_player_row(rng, ids[i], name, pos, teams, draw, usage))
    for i in unrated:
        name, pos, _, usage, teams = PLAYERS[i]
        rows.append(_player_row(rng, ids[i], name, pos, teams, None, usage))
    return rows, rated


def _player_row(
    rng: np.random.Generator,
    pid: int,
    name: str,
    pos: str | None,
    teams: tuple[int, ...],
    draw: int | None,
    usage: bool,
) -> Obj:
    row: Obj = {
        "id": pid, "name": name, "pos": pos, "lastSeason": SEASON,
        "teams": list(teams), "draw": draw,
        "o": None, "d": None, "poss": None, "usg": None, "shot": None,
    }  # fmt: skip
    if draw is not None:
        row["o"] = round(float(rng.normal(0.8, 1.6)), 3)
        row["d"] = round(float(rng.normal(0.4, 1.3)), 3)
        row["poss"] = int(rng.integers(900, 2600))
    if usage:
        row["usg"] = round(float(rng.uniform(0.10, 0.30)), 4)
        row["shot"] = round(float(rng.uniform(0.05, 0.25)), 4)
    return row


def _draws_bytes(rng: np.random.Generator, players: list[Obj], n_rated: int) -> bytes:
    """Per player column: DRAWS offence then DRAWS defence values, little-endian Int16."""
    by_draw = {p["draw"]: p for p in players if p["draw"] is not None}
    o_point = np.array([by_draw[k]["o"] for k in range(n_rated)], dtype=np.float64)
    d_point = np.array([by_draw[k]["d"] for k in range(n_rated)], dtype=np.float64)
    raw_o = np.rint((o_point[:, None] + rng.normal(0, 0.6, (n_rated, DRAWS))) / SCALE)
    raw_d = np.rint((d_point[:, None] + rng.normal(0, 0.5, (n_rated, DRAWS))) / SCALE)
    raw_o = raw_o.astype(np.int64)
    raw_d = raw_d.astype(np.int64)
    raw_o[0, 0] = -250  # known negative values the loader test checks
    raw_d[n_rated - 1, 19] = 318
    raw_o[5, 3] = -17
    out = bytearray()
    for k in range(n_rated):
        for v in raw_o[k]:
            out += struct.pack("<h", int(v))
        for v in raw_d[k]:
            out += struct.pack("<h", int(v))
    return bytes(out)


def _teams(rng: np.random.Generator) -> list[Obj]:
    teams: list[Obj] = []
    for tid, abbr, city, name in TEAMS:
        members = [i for i, p in enumerate(PLAYERS) if tid in p[4]]
        assert len(members) == 11, (tid, len(members))
        if tid == UNEVEN_TEAM:
            # Hundredths that one-decimal rounding would not add back to 240: the URL test uses it.
            mins = np.array(UNEVEN_MINUTES, dtype=np.float64)
            assert abs(float(mins.sum()) - 240.0) < 1e-9
        else:
            w = np.array(MINUTE_WEIGHTS, dtype=np.float64)
            mins = np.round(w / w.sum() * 240.0, 2)
            mins[-1] = round(240.0 - float(mins[:-1].sum()), 2)
        roster = [
            {"playerId": 101 + i, "minutes": float(m)} for i, m in zip(members, mins, strict=True)
        ]
        roster.sort(key=lambda s: -s["minutes"])
        pace = round(float(rng.uniform(95, 101)), 2)
        teams.append({"id": tid, "abbr": abbr, "city": city, "name": name, "pace": pace,
                      "roster": roster})  # fmt: skip
    return teams


def _field(rng: np.random.Generator) -> list[Obj]:
    rows: list[Obj] = []
    for y in range(1996, 2026):
        season = f"{y}-{str(y + 1)[-2:]}"
        for tid, abbr, city, name in TEAMS:
            ortg = round(float(rng.normal(111.0, 4.0)), 2)
            drtg = round(float(rng.normal(111.0, 4.0)), 2)
            rows.append({"season": season, "teamId": tid, "abbr": abbr,
                         "name": f"{city} {name}", "net": round(ortg - drtg, 2),
                         "ortg": ortg, "drtg": drtg})  # fmt: skip
    return rows


def _units(rng: np.random.Generator, teams: list[Obj]) -> list[Obj]:
    def table(size: int, n: int) -> Obj:
        fives = [sorted(int(x) for x in rng.choice(size, 5, replace=False)) for _ in range(n)]
        weights = [float(rng.integers(40, 400)) for _ in range(n)]
        return {"fives": fives, "weights": weights}

    rows: list[Obj] = []
    for team in teams:
        pl = [s["playerId"] for s in team["roster"]]
        rows.append({"teamId": team["id"], "players": pl, "o": table(len(pl), 6),
                     "d": table(len(pl), 6)})  # fmt: skip
    return rows


def _eras(rng: np.random.Generator) -> tuple[Obj, dict[str, Obj], Obj]:
    """Index, one file per season, and eras/players.json (era players are not in players.json).

    Actual maxima and the season files draw from ``rng`` exactly as they always did, so the other
    fixture files keep their numbers. The new league numbers (means, environment, fits) draw from
    their own generator for the same reason.
    """
    own = np.random.default_rng(ERA_SEED)
    names = [
        f"{EXAMPLE_NAMES['first'][i % 10]} {EXAMPLE_NAMES['last'][(i * 3) % 8]}"
        for i in range(len(ERA_IDS))
    ]
    actual_max: dict[str, list[float | None]] = {}
    for stat in ERA_STATS:
        actual_max[stat] = [round(float(x), 3) for x in rng.uniform(1.0, 9.0, 3)]
    actual_max["stl"][0] = None  # 1995-96 did not record steals
    index: Obj = {
        "seasons": list(ERA_SEASONS),
        "eras": [
            {"id": 0, "first": "1995-96", "last": "1995-96", "label": "Fixture early"},
            {"id": 1, "first": "2010-11", "last": "2010-11", "label": "Fixture middle"},
            {"id": 2, "first": "2023-24", "last": "2023-24", "label": "Fixture late"},
        ],
        "means": _era_means(own),
        "env": _era_env(own),
        "models": {stat: _era_model(own) for stat in ERA_STATS},
        "actualMax": actual_max,
        "three": {
            "intercept": [None, -0.4, 0.2],
            "drift": 0.02,
            "distance": [[0.0, 0.31, 0.72], [0.31, 0.0, 0.44], [0.72, 0.44, 0.0]],
        },
    }
    seasons: dict[str, Obj] = {}
    for season in ERA_SEASONS:
        seasons[season] = _era_season(rng, season, names)
    players: Obj = {
        "players": [
            {
                "id": pid,
                "name": names[j],
                "seasons": [k for k, s in enumerate(ERA_SEASONS) if pid in seasons[s]["ids"]],
            }  # fmt: skip
            for j, pid in enumerate(ERA_IDS)
        ]
    }
    return index, seasons, players


def _era_means(own: np.random.Generator) -> dict[str, list[float]]:
    """Per-36 league means per season, invented within a plausible range for each stat."""
    return {
        stat: [round(float(x), 3) for x in own.uniform(low, high, len(ERA_SEASONS))]
        for stat, (low, high) in ERA_MEAN_RANGES.items()
    }


def _era_env(own: np.random.Generator) -> list[list[float]]:
    """Per season: pace, points per 100 possessions, 3-point percentage, 3-point attempt share."""
    return [
        [round(float(own.uniform(low, high)), 4) for low, high in ERA_ENV_RANGES]
        for _ in ERA_SEASONS
    ]


def _era_model(own: np.random.Generator) -> Obj:
    """One EraModel in the contract's shape, every value invented within a plausible range."""

    def draw(low: float, high: float) -> float:
        return round(float(own.uniform(low, high)), 4)

    return {
        "shift": draw(0.9, 1.1),
        "stretch": draw(0.6, 1.0),
        "env": [round(float(x), 4) for x in own.normal(0.0, 0.1, 4)],
        "envRel": [round(float(x), 4) for x in own.normal(0.0, 0.05, 4)],
        "envSd": list(ERA_ENV_SD),
        "meanSd": draw(0.1, 1.5),
        "intercept": draw(-0.5, 0.5),
        "slope": draw(0.8, 0.9),
        "variance": {
            "const": draw(0.05, 0.3),
            "distance": draw(0.1, 0.6),
            "invMinutes": draw(0.01, 0.2),
            "pointSq": draw(0.001, 0.05),
        },
        "qLo": -1.7,
        "qHi": 1.9,
    }


def _era_season(rng: np.random.Generator, season: str, names: list[str]) -> Obj:
    mins = rng.uniform(300, 2400, len(ERA_IDS))
    if season == "2023-24":
        mins[0] = 30.0  # one player with 30 minutes
    total: dict[str, list[float | None]] = {}
    minutes: dict[str, list[float | None]] = {}
    for stat in ERA_STATS:
        if season == "1995-96" and stat == "stl":
            continue  # not recorded that season: absent, not zero
        per36 = rng.uniform(0.5, 12.0, len(ERA_IDS))
        minutes[stat] = [round(float(m), 1) for m in mins]
        total[stat] = [round(float(r * m / 36.0), 2) for r, m in zip(per36, mins, strict=True)]
    three: list[Obj | None] = []
    for j in range(len(ERA_IDS)):
        if season == "1995-96" or j % 7 == 3:
            three.append(None)
            continue
        median = round(float(rng.uniform(0.2, 0.45)), 4)
        attempts = int(rng.integers(20, 600))
        three.append({"median": median, "lo": round(median - 0.05, 4),
                      "hi": round(median + 0.05, 4), "attempts": attempts})  # fmt: skip
    # Games come from the minutes, not from rng, so the numbers drawn after them do not move.
    # Each player plays about 30 minutes a game; a player with few minutes still has one game.
    games = [max(1, round(float(m) / 30.0)) for m in mins]
    game_minutes = [round(float(m), 1) for m in mins]
    return {
        "season": season,
        "ids": list(ERA_IDS),
        "names": names,
        "games": games,
        "gameMinutes": game_minutes,
        "total": total,
        "minutes": minutes,
        "three": three,
    }


def _sim(rng: np.random.Generator) -> Obj:
    del rng  # the simulator file is fixed
    return {
        "pi": [0.25, 0.45, 0.25, 0.04, 0.01],
        "sims": 2000,
        "seed": 42,
        "regulationMinutes": 48,
        "overtimeMinutes": 5,
        "maxOvertimes": 20,
        "lineupCheck": {
            "verdict": "sampled_ok",
            "difference": 0.0004,
            "z": 0.8,
            "n": 2454,
            "note": "Fixture values: the gap is the size of simulation noise.",
        },
    }


def _fit(rng: np.random.Generator, players: list[Obj]) -> Obj:
    fit_players: list[Obj] = []
    for p in players:
        probs = rng.dirichlet([2.0, 2.0, 2.0])
        rounded = [round(float(x), 6) for x in probs]
        rounded[-1] = round(1 - sum(rounded[:-1]), 6)  # rounding goes to the last role
        fit_players.append({"playerId": p["id"], "season": SEASON, "teamId": None,
                            "roles": rounded})  # fmt: skip
    stats: list[Obj] = []
    for stat, side in (("pts", "o"), ("fga", "o"), ("dreb", "d"), ("tov", "o")):
        terms = [{"role": 0, "axis": 0}, {"role": 1, "axis": 1}, {"role": 2, "axis": 0}]
        stats.append({
            "stat": stat, "side": side, "terms": terms,
            "beta": [round(float(x), 4) for x in rng.normal(0, 0.05, 3)],
            "draws": [[round(float(x), 4) for x in rng.normal(0, 0.05, 3)] for _ in range(20)],
        })  # fmt: skip
    teams = [
        {
            "teamId": tid,
            "o": [round(float(x), 4) for x in rng.normal(0, 0.1, 2)],
            "d": [round(float(x), 4) for x in rng.normal(0, 0.1, 2)],
        }  # fmt: skip
        for tid, _, _, _ in TEAMS
    ]
    return {
        "season": SEASON,
        "roles": list(ROLES),
        "axes": {"o": ["Shot creation", "Spacing"], "d": ["Switching", "Drop coverage"]},
        "stats": stats,
        "teams": teams,
        "players": fit_players,
    }


def _meta() -> Obj:
    prov: Obj = {"tiers": ["pbp", "rotation"], "trainSeasons": ["2007-08", "2025-26"],
                 "seed": 42, "gitCommit": "fixture0000"}  # fmt: skip
    tests: list[Obj] = [
        {"key": "team-range", "pages": ["team", "swap", "trade"], "stat": None,
         "model": "Team range", "target": "Held-out team seasons",
         "baseline": "Last season's rating", "metric": "Interval hit rate",
         "modelScore": 0.62, "baselineScore": 0.0, "z": 2.4, "verdict": "beats",
         "n": 60, "heldout": "2024-25 to 2025-26"},
        {"key": "simulator-brier", "pages": ["simulator"], "stat": None,
         "model": "Simulator", "target": "Win probability", "baseline": "Rating-only",
         "metric": "Brier score", "modelScore": 0.224, "baselineScore": 0.234, "z": 1.1,
         "verdict": "ties", "n": 2454, "heldout": "2024-25 to 2025-26"},
        {"key": "era-fg3a-rank", "pages": ["eras"], "stat": "fg3a",
         "model": "Era translation", "target": "3-point attempts", "baseline": "Rank matching",
         "metric": "Mean squared error", "modelScore": 4.1, "baselineScore": 3.6, "z": -2.5,
         "verdict": "loses", "n": 300, "heldout": "1995-96 to 2023-24"},
        {"key": "era-pts-pace", "pages": ["eras"], "stat": "pts",
         "model": "Era translation", "target": "Points", "baseline": "Pace adjustment",
         "metric": "Mean squared error", "modelScore": 2.05, "baselineScore": 2.06, "z": 0.4,
         "verdict": "ties", "n": 300, "heldout": "1995-96 to 2023-24"},
        {"key": "system-fit-style", "pages": ["fit"], "stat": None,
         "model": "System fit", "target": "Per-100 stats of players in another team's style",
         "baseline": "Same model without team style", "metric": "Mean deviation",
         "modelScore": 7.538, "baselineScore": 7.432, "z": -2.7, "verdict": "loses",
         "n": 2454, "heldout": "2024-25 to 2025-26"},
    ]  # fmt: skip
    cov: Obj = {"what": "Team range", "held": 37, "n": 60, "coverage": 0.62, "nominal": 0.95}
    return {
        "version": 5,
        "latestSeason": SEASON,
        "ratings": {
            **prov,
            "lambda": 2154.4346900318824,
            "draws": DRAWS,
            "includesHeldout": True,
            "testedThrough": "2023-24",
        },  # fmt: skip
        "drawsFile": {"file": "draws.bin", "players": 0, "draws": DRAWS, "scale": SCALE},
        "coverage": {
            "net": cov,
            "ortg": {**cov, "what": "Offence"},
            "drtg": {**cov, "what": "Defence"},
            "netBefore": {**cov, "what": "Net before the change", "held": 52, "coverage": 0.87},
            "change": {**cov, "what": "Change in net", "held": 55, "coverage": 0.92},
            "changeWithSeason": {
                **cov,
                "what": "Change in net with a season's drift",
                "held": 53,
                "coverage": 0.88,
            },
            "margin": {**cov, "what": "Margin"},
        },
        "tests": tests,
        "shrink": {
            "factor": 0.8,
            "lo": 0.6,
            "hi": 0.95,
            "n": 480,
            "heldout": {"before": 4.1, "after": 3.9, "n": 60},
        },
        "simulatorUsageMissing": 0.03,
        "styleTest": {"difference": -0.107, "z": -2.7, "used": False},
        "provenance": {"projection": prov, "simulator": prov, "era": prov, "fit": prov},
    }


def write_fixtures(out: Path) -> None:
    """Write every fixture file under ``out`` (the ``data`` folder itself)."""
    rng = np.random.default_rng(7)
    players, rated = _players(rng)
    n_rated = len(rated)
    teams = _teams(rng)
    index, seasons, era_players = _eras(rng)
    meta = _meta()
    meta["drawsFile"]["players"] = n_rated
    _dump(out / "meta.json", meta)
    _dump(out / "players.json", {"players": players})
    (out / "draws.bin").write_bytes(_draws_bytes(rng, players, n_rated))
    _dump(out / "teams.json", {"season": SEASON, "asOf": AS_OF, "teams": teams})
    _dump(out / "seasons" / "index.json", _season_index())
    for season, body in _season_files(teams).items():
        _dump(out / "seasons" / f"{season}.json", body)
    _dump(out / "field.json", {"seasons": _field(rng)})
    _dump(out / "units.json", {"season": SEASON, "teams": _units(rng, teams)})
    _dump(out / "league.json", _league(rng))
    _dump(out / "sim.json", _sim(rng))
    _dump(out / "eras" / "index.json", index)
    _dump(out / "eras" / "players.json", era_players)
    for season, body in seasons.items():
        _dump(out / "eras" / f"{season}.json", body)
    _dump(out / "fit.json", _fit(rng, players))


def _season_roster(members: list[int]) -> list[Obj]:
    """A roster of any size: minutes fall from the first man to the last and total 240."""
    w = np.linspace(36.0, 8.0, len(members))
    mins = np.round(w / w.sum() * 240.0, 2)
    mins[-1] = round(240.0 - float(mins[:-1].sum()), 2)
    roster = [
        {"playerId": 101 + i, "minutes": float(m)} for i, m in zip(members, mins, strict=True)
    ]
    roster.sort(key=lambda s: -s["minutes"])
    return roster


def _season_files(teams: list[Obj]) -> dict[str, Obj]:
    """
    The season files. 2025-26 is the same as teams.json. In 2012-13 Ilse Brannock (107) was on
    team 2 only, so he is on a team in both seasons. Games are a double round robin of the four
    teams: every team plays six games, so the records add to six.
    """
    brannock = next(i for i, p in enumerate(PLAYERS) if p[0] == "Ilse Brannock")
    games = [
        [home, away] for home in range(len(TEAMS)) for away in range(len(TEAMS)) if home != away
    ]
    files: dict[str, Obj] = {}
    for season in (SEASON, PREVIOUS_SEASON):
        rows: list[Obj] = []
        for index, (tid, abbr, city, name) in enumerate(TEAMS):
            members = [i for i, p in enumerate(PLAYERS) if tid in p[4]]
            if season == PREVIOUS_SEASON:
                members = [i for i in members if i != brannock]
                if tid == 2:
                    members.append(brannock)
            wins = PREVIOUS_RECORD_WINS[season][index]
            rows.append({
                "id": tid, "abbr": abbr, "city": city, "name": name,
                "pace": teams[index]["pace"], "roster": _season_roster(members),
                "conf": CONFERENCE[tid], "record": {"w": wins, "l": 6 - wins},
            })  # fmt: skip
        files[season] = {"season": season, "teams": rows, "games": games}
    return files


def _season_index() -> Obj:
    """seasons/index.json. The model values are fixture values, not the fitted ones."""
    return {
        "seasons": [SEASON, PREVIOUS_SEASON],
        "model": {"hca": 2.6, "sigma": 12.0, "missSd": 2.2, "sims": 2000, "seed": 42},
        "test": {
            "rmse": 3.1,
            "baselineRmse": 3.4,
            "z": 1.2,
            "verdict": "ties",
            "n": 60,
            "held": 37,
            "heldout": "Test seasons 2024-25 and 2025-26",
        },  # fmt: skip
    }


def _league(rng: np.random.Generator) -> Obj:
    return {
        "season": SEASON,
        "level": 113.5,
        "home": 2.6,
        "pace": 98.1,
        "oBar": 1.12,
        "dBar": 1.09,
        "oBarDraws": [round(float(x), 4) for x in rng.normal(1.12, 0.01, DRAWS)],
        "dBarDraws": [round(float(x), 4) for x in rng.normal(1.09, 0.01, DRAWS)],
        "noiseSd": {"ortg": 1.9, "drtg": 1.8, "net": 3.4},
        "missSd": {"ortg": 1.1, "drtg": 0.9, "net": 2.2},
        "changeMissSd": {"ortg": 0.7, "drtg": 0.6, "net": 1.3},
        "usage": {
            "basis": "spline",
            "center": 0.2,
            "scale": 0.05,
            "knots": [-1.8, -0.6, 0.1, 0.8, 2.0],
            "coef": [0.012, -0.004, 0.009, -0.011],
        },
    }


def main(argv: list[str] | None = None) -> int:
    """Command line: optional output folder, default ``data`` next to this script."""
    args = sys.argv[1:] if argv is None else argv
    out = Path(args[0]) if args else Path(__file__).resolve().parent / "data"
    write_fixtures(out)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
