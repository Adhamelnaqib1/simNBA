"""Python reference values for the real-data checks of the site (reads only the exported files).

Run from the checkout root: ``uv run python web/tests/e2e/real/reference.py``. It writes
``reference.json`` beside this file, which ``years.spec.ts`` reads: the game pair, the season, the
numbers, and a sha256 fingerprint of every file in the export they were computed from.

Game: a home side and an away side, ``simulate_games`` with 40,000 simulations and seed 42. A side
in the units season (2025-26) with units in units.json uses its real five-man units, as the page
does for an unedited team; any other side samples its fives from its minutes (``sample_fives``,
seed 42). Season: one team in its own season, ``simulate_seasons`` with 20,000 seasons, seed 42.
The pages play 2,000 games and 2,000 seasons, so their own noise is larger than these.

Diagnostic tables go to stderr: each neighbouring season of each side, against the tolerance the
spec allows. A wrong season is "caught" when it moves the number by more than that tolerance.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from simnba.app_lineups import sample_fives
from simnba.season_sim import simulate_seasons
from simnba.simulator import simulate_games, usage_adjustment
from simnba.usage_curve import _basis_columns

DATA = Path(__file__).resolve().parents[3] / "public" / "data"
OUT = Path(__file__).resolve().with_name("reference.json")
SEED = 42
GAME_SIMS = 40_000
SEASON_SIMS = 20_000
PAGE_SIMS = 2_000
SIGMAS = 4
MIAMI = 1610612748
OKC = 1610612760
# The game pair, home side first. Each side's neighbouring seasons must move the share by more than
# the tolerance, or a wrong season would pass unnoticed. Miami 2010-11 does not pass: its 2011-12
# neighbour moves the share by less than the tolerance, so the home side is Golden State 2011-12.
GOLDEN_STATE = 1610612744
GAME_HOME = (GOLDEN_STATE, "2011-12")
GAME_AWAY = (OKC, "2016-17")
CHICAGO = 1610612741
UTAH = 1610612762
# One team in one season each: a recent season, a 1996-97 season (29 teams, 82 games), and a
# 1998-99 season (50 games). The spec checks every one of them with the same rule.
SEASON_TEAMS = [(MIAMI, "2012-13"), (CHICAGO, "1996-97"), (UTAH, "1998-99")]


def _load(name: str) -> Any:
    with (DATA / name).open() as handle:
        return json.load(handle)


class _Curve:
    """The saved usage curve (league.json), evaluated the way usage_adjustment expects."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.spec = spec

    def predict(self, usg: Any) -> np.ndarray:
        c = self.spec
        z = (np.asarray(usg, float) - c["center"]) / c["scale"]
        base = _basis_columns(c["basis"], np.zeros(1), c["knots"])
        return (_basis_columns(c["basis"], z, c["knots"]) - base) @ np.asarray(c["coef"])


def _draws(meta: dict[str, Any]) -> np.ndarray:
    """draws.bin as (player, offence or defence, draw) in rating points."""
    spec = meta["drawsFile"]
    raw = np.frombuffer((DATA / "draws.bin").read_bytes(), "<i2")
    return raw.reshape(spec["players"], 2, spec["draws"]) * spec["scale"]


def _team(season: str, team_id: int) -> dict[str, Any]:
    teams = _load(f"seasons/{season}.json")["teams"]
    return next(t for t in teams if t["id"] == team_id)


def _counts(fives: np.ndarray, weights: np.ndarray) -> pd.DataFrame:
    """Lineup rows (p1..p5, weight), one row per distinct five."""
    frame = pd.DataFrame(fives, columns=["p1", "p2", "p3", "p4", "p5"])
    frame["weight"] = weights
    return frame.groupby(["p1", "p2", "p3", "p4", "p5"], as_index=False)["weight"].sum()


def _lineups(season: str, team_id: int, k: int, rng: np.random.Generator) -> pd.DataFrame:
    """The offence and defence lineups of one side, with the team and season the simulator needs."""
    units = _load("units.json")
    unit = next((u for u in units["teams"] if u["teamId"] == team_id), None)
    rows: list[pd.DataFrame] = []
    if season == units["season"] and unit is not None:
        # The page's rule for an unedited team in the units season: its real units, one weight each.
        for side in ("o", "d"):
            fives = np.sort(np.array(unit["players"])[np.array(unit[side]["fives"])], 1)
            part = _counts(fives, np.array(unit[side]["weights"], dtype=float))
            rows.append(part.assign(side=side, team_id=k, season="x"))
    else:
        roster = _team(season, team_id)["roster"]
        shares = np.array([s["minutes"] / 48 for s in roster])
        shares *= 5 / shares.sum()
        ids = np.array([s["playerId"] for s in roster])
        fives = np.sort(ids[sample_fives(shares, 20_000, rng)], 1)
        part = _counts(fives, np.ones(len(fives)))
        for side in ("o", "d"):
            rows.append(part.assign(side=side, team_id=k, season="x"))
    return pd.concat(rows, ignore_index=True)


def game_share(home: tuple[int, str], away: tuple[int, str]) -> float:
    """The home side's win share in simulate_games, for the two sides given as (team id, season)."""
    meta, players, league, sim = (
        _load("meta.json"),
        _load("players.json")["players"],
        _load("league.json"),
        _load("sim.json"),
    )
    raw = _draws(meta)
    rated = [p for p in players if p["draw"] is not None]
    offence = np.stack([raw[p["draw"], 0] for p in rated], 1)
    defence = np.stack([raw[p["draw"], 1] for p in rated], 1)
    usage = pd.DataFrame(
        [
            {"player_id": p["id"], "usg": p["usg"], "a": p["shot"]}
            for p in players
            if p["usg"] is not None and p["shot"] is not None
        ]
    )
    rng = np.random.default_rng(SEED)
    pace: dict[tuple[str, int], float] = {}
    rows: list[pd.DataFrame] = []
    for k, (team_id, season) in enumerate((home, away), 1):
        pace[("x", k)] = _team(season, team_id)["pace"]
        rows.append(_lineups(season, team_id, k, rng))
    lineups = pd.concat(rows, ignore_index=True)
    lineups["u_adj"], _ = usage_adjustment(lineups, usage, _Curve(league["usage"]))
    games = pd.DataFrame([{"game_id": "1", "season": "x", "home_team_id": 1, "away_team_id": 2}])
    out = simulate_games(
        games,
        lineups,
        offence,
        defence,
        [p["id"] for p in rated],
        league["level"],
        league["home"],
        np.array(sim["pi"]),
        pace,
        n_sims=GAME_SIMS,
        seed=SEED,
    )
    return float(out.iloc[0]["p_home"])


def season_wins(team_id: int, season: str) -> np.ndarray:
    """One team's wins in its season, one per simulated season."""
    meta, players = _load("meta.json"), _load("players.json")["players"]
    index, file = _load("seasons/index.json"), _load(f"seasons/{season}.json")
    raw = _draws(meta)
    draw_of = {p["id"]: p["draw"] for p in players}
    teams = file["teams"]
    net = np.zeros((meta["drawsFile"]["draws"], len(teams)))
    for i, team in enumerate(teams):
        for slot in team["roster"]:
            column = draw_of.get(slot["playerId"])
            if column is not None:
                net[:, i] += slot["minutes"] / 48 * (raw[column, 0] + raw[column, 1])
    wins = simulate_seasons(
        net,
        index["model"]["missSd"],
        np.array([t["pace"] for t in teams]),
        np.array(file["games"], dtype=np.int64),
        index["model"]["hca"],
        index["model"]["sigma"],
        SEASON_SIMS,
        SEED,
    )
    return wins[:, next(i for i, t in enumerate(teams) if t["id"] == team_id)].astype(float)


def game_tolerance(share: float) -> float:
    """The spec's allowance for a game share: 4 standard errors of both runs, plus half a point."""
    se = np.sqrt(share * (1 - share) * (1 / PAGE_SIMS + 1 / GAME_SIMS))
    return SIGMAS * float(se) + 0.005


def season_tolerance(sd: float) -> float:
    """The spec's allowance for the average wins: 4 standard errors of both runs, plus 0.05."""
    return SIGMAS * sd * float(np.sqrt(1 / PAGE_SIMS + 1 / SEASON_SIMS)) + 0.05


def tail_band(wins: np.ndarray, q: float) -> list[float]:
    """Wins at quantile q, moved by 4 standard errors of the tail share (both runs' counts)."""
    se = np.sqrt(q * (1 - q) * (1 / SEASON_SIMS + 1 / PAGE_SIMS))
    return [
        float(np.percentile(wins, 100 * (q - 4 * se))),
        float(np.percentile(wins, 100 * (q + 4 * se))),
    ]


def neighbours(team_id: int, season: str) -> list[str]:
    """The seasons just before and after `season` in which the team is in the export."""
    order = _load("seasons/index.json")["seasons"]
    at = order.index(season)
    found = []
    for near in (at - 1, at + 1):
        if 0 <= near < len(order):
            if any(t["id"] == team_id for t in _load(f"seasons/{order[near]}.json")["teams"]):
                found.append(order[near])
    return found


def print_tables(game_ref: float, seasons: list[dict[str, Any]]) -> None:
    """The wrong-season tables, against the tolerance the spec allows, on stderr."""
    tolerance = game_tolerance(game_ref)
    lines = [
        f"Game, reference share {game_ref:.4f}, tolerance {tolerance:.4f}",
        f"{'side':<8}{'season':<9}{'share':>8}{'diff':>8}  caught",
    ]
    for side, (team_id, season) in (("home", GAME_HOME), ("away", GAME_AWAY)):
        for other in neighbours(team_id, season):
            home = (team_id, other) if side == "home" else GAME_HOME
            away = (team_id, other) if side == "away" else GAME_AWAY
            share = game_share(home, away)
            diff = abs(share - game_ref)
            caught = "yes" if diff > tolerance else "no"
            lines.append(f"{side:<8}{other:<9}{share:>8.4f}{diff:>8.4f}  {caught}")
    for entry in seasons:
        team_id, season, mean = entry["teamId"], entry["season"], entry["mean"]
        tol = season_tolerance(entry["sd"])
        lines += [
            f"Season {team_id} {season}, reference mean {mean:.3f}, tolerance {tol:.3f}",
            f"{'season':<9}{'mean':>8}{'diff':>8}  caught",
        ]
        for other in neighbours(team_id, season):
            other_mean = float(season_wins(team_id, other).mean())
            diff = abs(other_mean - mean)
            caught = "yes" if diff > tol else "no"
            lines.append(f"{other:<9}{other_mean:>8.3f}{diff:>8.3f}  {caught}")
    print("\n".join(lines), file=sys.stderr)


def fingerprint() -> dict[str, Any]:
    """sha256 of every file under the export, keyed by its path relative to the export.

    Dotfiles (such as .DS_Store, which the Finder writes) are left out, here and in years.spec.ts.
    """
    files = sorted(p for p in DATA.rglob("*") if p.is_file())
    digests = {}
    for path in files:
        relative = path.relative_to(DATA)
        if any(part.startswith(".") for part in relative.parts):
            continue
        digests[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"algorithm": "sha256", "files": digests}


def season_entry(team_id: int, season: str) -> dict[str, Any]:
    """One team's season as the reference records it: mean, spread and the 95% band of its wins."""
    wins = season_wins(team_id, season)
    return {
        "teamId": team_id,
        "season": season,
        "mean": float(wins.mean()),
        "sd": float(wins.std(ddof=1)),
        "low": float(np.percentile(wins, 2.5)),
        "high": float(np.percentile(wins, 97.5)),
        "lowBand": tail_band(wins, 0.025),
        "highBand": tail_band(wins, 0.975),
        "sims": SEASON_SIMS,
        "seed": SEED,
    }


def main() -> None:
    game_ref = game_share(GAME_HOME, GAME_AWAY)
    seasons = [season_entry(team_id, season) for team_id, season in SEASON_TEAMS]
    print_tables(game_ref, seasons)
    result = {
        "command": "uv run python web/tests/e2e/real/reference.py",
        "game": {
            "home": {"teamId": GAME_HOME[0], "season": GAME_HOME[1]},
            "away": {"teamId": GAME_AWAY[0], "season": GAME_AWAY[1]},
            "homeWinShare": game_ref,
            "sims": GAME_SIMS,
            "seed": SEED,
        },
        "seasons": seasons,
        "fingerprint": fingerprint(),
    }
    OUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {OUT}", file=sys.stderr)


if __name__ == "__main__":
    main()
