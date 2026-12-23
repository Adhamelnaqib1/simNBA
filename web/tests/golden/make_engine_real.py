"""Writes web/tests/golden/engine_real.json from the Python outputs.

The engine's real-export tests compare against these numbers. They are written here from the
Python model, never typed by hand and never taken from the TypeScript side.

Run from the repository root:

    uv run python web/tests/golden/make_engine_real.py --main DIR --app DIR --export DIR --out FILE

--main    the repository with data/processed/ and outputs/era_regression/
--app     the app folder with models/app/ and outputs/app/
--export  a site export folder; its league.json gives the league level, home and means
--out     where to write the JSON
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from simnba.app_model import read_stints
from simnba.projection import oncourt_shares, project_teams

OKC_ID = 1610612760
JORDAN_ID = 893
FROM_SEASON = "1995-96"
TO_SEASON = "2023-24"
PROJECTION_SEASON = "2025-26"
ERA_STATS = ["pts", "fga", "fg3a", "fta", "oreb", "dreb", "ast", "stl", "blk", "tov", "pf"]
SOURCE = (
    "Python outputs, not the TypeScript engine. Oklahoma City: simnba.projection.project_teams "
    "on the 2025-26 on-court shares of the main folder and the app's ratings (RAPM times the "
    "shrink factor, draws), with the league of the export. Michael Jordan (893): "
    "outputs/era_regression/example.parquet, reg_point, reg_lo and reg_hi, all eleven ERA_STATS."
)
COMMAND = (
    "uv run python web/tests/golden/make_engine_real.py --main <main> --app <app> "
    "--export <export> --out web/tests/golden/engine_real.json"
)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    """The four folders and the output file, all as arguments."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--app", type=Path, required=True)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def okc_projection(main: Path, app: Path, export: Path) -> dict[str, float]:
    """Oklahoma City's projected ortg, drtg and net, from the Python projection."""
    shrink = float(json.loads((app / "models/app/range.json").read_text())["shrink"]["factor"])
    ratings = pd.read_parquet(app / "outputs/app/ratings.parquet")
    saved = np.load(app / "outputs/app/draws.npz")
    shares = oncourt_shares(read_stints(main / "data/processed", PROJECTION_SEASON))
    table = ratings[["player_id", "o_rapm", "d_rapm"]].copy()
    table[["o_rapm", "d_rapm"]] = table[["o_rapm", "d_rapm"]] * shrink
    league = json.loads((export / "league.json").read_text())
    projected = project_teams(
        shares,
        table,
        float(league["level"]),
        float(league["home"]),
        saved["draws_o"] * shrink,
        saved["draws_d"] * shrink,
        [int(x) for x in saved["players"]],
        {"ortg": 0.0, "drtg": 0.0, "net": 0.0},
    ).set_index("team_id")
    row = projected.loc[OKC_ID]
    return {
        "teamId": OKC_ID,
        "net": float(row["net_hat"]),
        "ortg": float(row["ortg_hat"]),
        "drtg": float(row["drtg_hat"]),
    }


def jordan_rows(main: Path) -> list[dict[str, Any]]:
    """Michael Jordan's translated point and range for each era stat, from the era regression."""
    example = pd.read_parquet(main / "outputs/era_regression/example.parquet")
    player = example[example["player_id"] == JORDAN_ID].set_index("stat")
    return [
        {
            "stat": stat,
            "point": float(player.loc[stat, "reg_point"]),
            "lo": float(player.loc[stat, "reg_lo"]),
            "hi": float(player.loc[stat, "reg_hi"]),
        }
        for stat in ERA_STATS
    ]


def main(argv: list[str] | None = None) -> int:
    """Writes the golden file and returns 0."""
    args = parse_args(argv)
    doc = {
        "source": SOURCE,
        "command": COMMAND,
        "oklahomaCity": okc_projection(args.main, args.app, args.export),
        "jordan": {
            "playerId": JORDAN_ID,
            "from": FROM_SEASON,
            "to": TO_SEASON,
            "rows": jordan_rows(args.main),
        },
    }
    args.out.write_text(json.dumps(doc, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
