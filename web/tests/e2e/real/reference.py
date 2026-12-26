"""Python reference values for the real-data checks of the site (reads only the exported files).

Run from the checkout root: ``uv run python web/tests/e2e/real/reference.py``. It prints the values
the real specs compare with (``years.spec.ts``, REFERENCE): one game and one season.

Game: Miami 2012-13 at home against Oklahoma City 2025-26, ``simulate_games`` with ``sample_fives``
for both sides (the minutes of each roster), 40,000 simulations, seed 42 (the sampling of the fives
also uses seed 42). Season: Miami 2012-13 in 2012-13, ``simulate_seasons`` with 20,000 seasons, seed
42. The page plays 2,000 games and 2,000 seasons, so its own noise is larger than these.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from simnba.app_lineups import sample_fives
from simnba.season_sim import simulate_seasons
from simnba.simulator import simulate_games, usage_adjustment
from simnba.usage_curve import _basis_columns

DATA = Path(__file__).resolve().parents[3] / "public" / "data"
SEED = 42
GAME_SIMS = 40_000
SEASON_SIMS = 20_000
PAGE_SIMS = 2_000
MIAMI = 1610612748
OKC = 1610612760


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


def _team(season: str, team_id: int) -> dict[str, Any]:
    teams = _load(f"seasons/{season}.json")["teams"]
    return next(t for t in teams if t["id"] == team_id)


def game_win_share() -> float:
    """Miami 2012-13's win share at home against Oklahoma City 2025-26 (the page's home side)."""
    meta, players, league, sim = (
        _load("meta.json"),
        _load("players.json")["players"],
        _load("league.json"),
        _load("sim.json"),
    )
    spec = meta["drawsFile"]
    raw = (
        np.frombuffer((DATA / "draws.bin").read_bytes(), "<i2").reshape(
            spec["players"], 2, spec["draws"]
        )
        * spec["scale"]
    )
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
    rows: list[pd.DataFrame] = []
    pace: dict[tuple[str, int], float] = {}
    for k, (season, team_id) in enumerate((("2012-13", MIAMI), ("2025-26", OKC)), 1):
        team = _team(season, team_id)
        pace[("x", k)] = team["pace"]
        roster = team["roster"]
        shares = np.array([s["minutes"] / 48 for s in roster])
        shares *= 5 / shares.sum()
        ids = np.array([s["playerId"] for s in roster])
        fives = np.sort(ids[sample_fives(shares, 20_000, rng)], 1)
        counts = (
            pd.DataFrame(fives, columns=["p1", "p2", "p3", "p4", "p5"])
            .value_counts()
            .rename("weight")
            .reset_index()
        )
        for side in ("o", "d"):
            part = counts.copy()
            part["side"], part["team_id"], part["season"] = side, k, "x"
            rows.append(part)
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


def season_wins() -> np.ndarray:
    """Miami 2012-13's wins in 2012-13, one per simulated season."""
    meta, players = _load("meta.json"), _load("players.json")["players"]
    index, file = _load("seasons/index.json"), _load("seasons/2012-13.json")
    spec = meta["drawsFile"]
    raw = (
        np.frombuffer((DATA / "draws.bin").read_bytes(), "<i2").reshape(
            spec["players"], 2, spec["draws"]
        )
        * spec["scale"]
    )
    draw_of = {p["id"]: p["draw"] for p in players}
    teams = file["teams"]
    net = np.zeros((spec["draws"], len(teams)))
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
    return wins[:, next(i for i, t in enumerate(teams) if t["id"] == MIAMI)].astype(float)


def tail_band(wins: np.ndarray, q: float) -> list[float]:
    """Wins at quantile q, moved by 4 standard errors of the tail share (both runs' counts)."""
    se = np.sqrt(q * (1 - q) * (1 / SEASON_SIMS + 1 / PAGE_SIMS))
    return [
        float(np.percentile(wins, 100 * (q - 4 * se))),
        float(np.percentile(wins, 100 * (q + 4 * se))),
    ]


def main() -> None:
    wins = season_wins()
    result = {
        "game": {"homeWinShare": game_win_share(), "sims": GAME_SIMS, "seed": SEED},
        "season": {
            "mean": float(wins.mean()),
            "sd": float(wins.std(ddof=1)),
            "low": float(np.percentile(wins, 2.5)),
            "high": float(np.percentile(wins, 97.5)),
            "lowBand": tail_band(wins, 0.025),
            "highBand": tail_band(wins, 0.975),
            "seasons": SEASON_SIMS,
            "seed": SEED,
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
