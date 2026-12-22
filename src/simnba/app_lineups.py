"""Five-man lineups drawn from minutes for the app, and what that costs the simulator (M4).

The Phase 4 simulator draws each possession's five from the lineups a team really used. The app
builds teams that never played together, so it has no real lineups to draw from. ``sample_fives``
draws each possession's five from the players' on-court shares instead, and ``sampled_lineup_table``
turns those draws into a lineup table in the ``lineup_table`` format.

``python -m simnba.app_lineups`` runs the comparison on the held-out seasons: the same RAPM fit,
draws, level, home term, points distribution, usage adjustment, pace and seed as Phase 4, with only
the lineup table changed. The actual-lineup probabilities must reproduce Phase 4's saved ``sim``
column, or the comparison is not against the tested simulator and the run raises.

Data tiers used: play-by-play (stints, 2007-08+) for lineups and possessions; RAPM draws and the
usage curve come from the box and play-by-play tiers.
"""

import argparse
import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.config import DUCKDB_PATH, PROCESSED_DIR, ROOT, season_start_year, season_str
from simnba.phase2 import git_commit
from simnba.phase3 import TARGETS, TRAIN_LAST
from simnba.phase4 import fill_draws, games_from_stints, pace_map, usage_inputs
from simnba.projection import oncourt_shares, team_ratings
from simnba.rapm import RapmFit, bootstrap_rapm_draws, fit_rapm
from simnba.simulator import (
    lineup_table,
    points_distribution,
    score_probs,
    simulate_games,
    usage_adjustment,
)
from simnba.usage_curve import UsageCurve, usage_frame

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

N_LINEUPS = 20_000  # five-man draws per team-season-side
N_SIMS = 2_000  # the Phase 4 simulation count
B_DRAWS = 100  # the Phase 4 RAPM bootstrap count
SEED = 42  # the Phase 4 seed
STINT_FIRST = "2007-08"  # lineups exist from the play-by-play tier (Phase 4 uses the same start)
USAGE_FIRST = "1996-97"
TIERS = ["pbp", "rotation", "box"]
Z_CUTOFF = 1.96
PROOF_TOL = 1e-12
VERDICT_WORSE = "sampled_worse"
VERDICT_OK = "sampled_ok"
RULE = (
    "difference = Brier(sampled) - Brier(actual) on the held-out games (positive = sampled is "
    "worse); SE clustered by home team; verdict sampled_worse if z = difference / SE >= 1.96, "
    "else sampled_ok"
)
_SUM_TOL = 1e-6  # shares are on-court possessions over team possessions; float noise only
_U_MAX = 1.0 - 2.0**-40  # keeps u + 4 below 5 in floating point, so every point lands in the roster
_TOTAL = 5.0
_PLAYER_COLS = ("p1", "p2", "p3", "p4", "p5")
_MARGIN_SD_Z = 3.92  # a 95% interval spans 2 * 1.96 SDs
_SOURCES = ("actual", "sampled")


# ---------------------------------------------------------------- sampler


def _check_shares(shares: FloatArray) -> FloatArray:
    """Validate one team-season-side's shares; raise ValueError on any violation."""
    s = np.asarray(shares, dtype=np.float64)
    if s.ndim != 1:
        raise ValueError(f"shares must be one-dimensional, got shape {s.shape}")
    if not np.isfinite(s).all():
        raise ValueError("shares must be finite")
    if (s < 0).any() or (s > 1).any():
        raise ValueError("every share must lie in [0, 1]")
    positive = int((s > 0).sum())
    if positive < 5:
        raise ValueError(f"need at least 5 players with a positive share, got {positive}")
    if abs(float(s.sum()) - _TOTAL) > _SUM_TOL:
        raise ValueError(f"shares must sum to 5, got {float(s.sum())!r}")
    return s


def sample_fives(shares: FloatArray, n: int, rng: np.random.Generator) -> IntArray:
    """Draw ``n`` five-man units from on-court shares by systematic sampling.

    Each row shuffles the roster afresh, lays the players end to end on [0, 5) with lengths equal
    to their shares, and picks the player under each of the points u, u+1, ..., u+4 for one
    uniform u. Player i is in a row with probability exactly s_i, and a share of 1 is always in.
    Returns positions into ``shares`` (not player ids), sorted ascending within each row.
    """
    s = _check_shares(shares)
    if n < 1:
        raise ValueError(f"n must be positive, got {n}")
    m = len(s)
    order = np.argsort(rng.random((n, m)), axis=1)  # a fresh shuffle of the roster in every row
    ps = s[order]
    cum = np.cumsum(ps, axis=1)
    last_positive = m - 1 - np.argmax((ps > 0)[:, ::-1], axis=1)
    # Float noise can leave the total a hair under 5. The last player with a positive share
    # absorbs that gap, so no point can fall past the roster and zero-share players stay out.
    bounds = np.where(np.arange(m) >= last_positive[:, None], np.maximum(cum, _TOTAL), cum)
    u = np.minimum(rng.random(n), _U_MAX)
    points = u[:, None] + np.arange(5, dtype=np.float64)[None, :]
    slot = (bounds[:, None, :] <= points[:, :, None]).sum(axis=2)
    fives = np.sort(np.take_along_axis(order, slot, axis=1), axis=1)
    if (np.diff(fives, axis=1) == 0).any():
        # Two points can share a player only when float noise in the shares is near the
        # tolerance and a share of 1 spans a point boundary. Refuse rather than repeat a player.
        raise RuntimeError("sample_fives produced a repeated player; the shares are too noisy")
    return fives


def _season_key(season: str) -> int:
    """A stable integer for a season label: "2024-25" -> 202425 (SeedSequence needs ints)."""
    return int(season.replace("-", ""))


def sampled_lineup_table(
    shares_table: pd.DataFrame, n: int = N_LINEUPS, seed: int = SEED
) -> pd.DataFrame:
    """Five-man units drawn from minutes, in the ``lineup_table`` format.

    ``shares_table`` is ``oncourt_shares`` output (season, team_id, player_id, share_o, share_d).
    One block per team-season-side; ``weight`` is how many of the ``n`` draws gave that five. Each
    (season, team, side) has its own random stream, so a team's table does not depend on which
    other teams are in the call. The ``u_adj`` column is not added here.
    """
    required = ("season", "team_id", "player_id", "share_o", "share_d")
    missing = [c for c in required if c not in shares_table.columns]
    if missing:
        raise ValueError(f"shares_table is missing columns {missing}")
    if shares_table.empty:
        raise ValueError("shares_table has no rows")
    blocks = []
    for key, block in shares_table.groupby(["season", "team_id"], sort=True):
        season, team = str(key[0]), int(cast(Any, key[1]))  # pandas types group keys loosely
        for side, col, side_key in (("o", "share_o", 0), ("d", "share_d", 1)):
            rng = np.random.default_rng(
                np.random.SeedSequence(seed, spawn_key=(_season_key(season), team, side_key))
            )
            players = block["player_id"].to_numpy(dtype=np.int64)
            positions = sample_fives(block[col].to_numpy(dtype=np.float64), n, rng)
            fives = np.sort(players[positions], axis=1)
            unique, counts = np.unique(fives, axis=0, return_counts=True)
            part = pd.DataFrame(unique, columns=list(_PLAYER_COLS))
            part.insert(0, "side", side)
            part.insert(0, "team_id", team)
            part.insert(0, "season", season)
            part["weight"] = counts.astype(np.int64)
            blocks.append(part)
    return pd.concat(blocks, ignore_index=True)


# ---------------------------------------------------------------- verdict and proof


def verdict(z: float) -> str:
    """The fixed M4 rule: sampled lineups are worse only if the clustered z reaches 1.96."""
    if not np.isfinite(z):
        raise ValueError(f"z must be finite, got {z!r}")
    return VERDICT_WORSE if z >= Z_CUTOFF else VERDICT_OK


def check_against_saved_sim(actual: FloatArray, saved: FloatArray) -> float:
    """Largest absolute gap between the actual-lineup probabilities and Phase 4's saved ``sim``.

    Raises ValueError if the lengths differ or the gap reaches PROOF_TOL: the comparison would not
    be against the simulator that was tested.
    """
    a = np.asarray(actual, dtype=np.float64)
    b = np.asarray(saved, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs saved {b.shape}")
    gap = float(np.max(np.abs(a - b)))
    if gap >= PROOF_TOL:
        raise ValueError(
            f"actual-lineup probabilities differ from the saved Phase 4 sim by {gap:.3g} "
            f"(must be below 1e-12); the comparison is not against the tested simulator"
        )
    return gap


# ---------------------------------------------------------------- runner: inputs


def _season_range(first: str, last: str) -> list[str]:
    return [season_str(y) for y in range(season_start_year(first), season_start_year(last) + 1)]


def _read_stints(processed_dir: Path, season: str) -> pd.DataFrame:
    path = processed_dir / "derived" / "stints" / f"season={season}" / "data.parquet"
    if not path.exists():
        raise FileNotFoundError(f"stints for {season} not found at {path}")
    frame = pd.read_parquet(path)
    frame["season"] = season
    return frame


def _check_pooled(fit: RapmFit, path: Path) -> None:
    """The refit must reproduce the saved Phase 3 pooled RAPM (same players, within 1e-8)."""
    saved = pd.read_parquet(path)
    if [int(p) for p in saved["player_id"]] != [int(p) for p in fit.table["player_id"]]:
        raise ValueError(f"refit differs from {path.name}: player sets or order differ")
    for col in ("o_rapm", "d_rapm"):
        worst = float(np.abs(saved[col].to_numpy() - fit.table[col].to_numpy()).max())
        if worst > 1e-8:
            raise ValueError(f"refit differs from rapm_pooled ({col}): max abs diff {worst:.3g}")


class _Inputs:
    """Stints, the refitted pooled RAPM with its draws, and the rating-derived inputs."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.train_seasons = _season_range(STINT_FIRST, TRAIN_LAST)
        self.heldout = list(TARGETS)
        stints = {
            s: _read_stints(args.processed_dir, s) for s in [*self.train_seasons, *self.heldout]
        }
        self.train = pd.concat([stints[s] for s in self.train_seasons], ignore_index=True)
        self.held = pd.concat([stints[s] for s in self.heldout], ignore_index=True)
        ratings = team_ratings(pd.concat([self.train, self.held], ignore_index=True))
        self.ratings = {str(s): g.reset_index(drop=True) for s, g in ratings.groupby("season")}
        saved = json.loads((args.phase3_models_dir / "rapm_pooled.json").read_text())
        self.lam = float(saved["lam"])
        self.fit = fit_rapm(self.train, lams=[self.lam], seed=args.seed)
        _check_pooled(self.fit, args.phase3_outputs_dir / "rapm_pooled.parquet")
        self.draws_o, self.draws_d = bootstrap_rapm_draws(
            self.train, self.fit, B=args.B, seed=args.seed
        )
        self.level = float(self.fit.level[TRAIN_LAST])
        self.home = float(self.fit.home[TRAIN_LAST])
        self.players = [int(p) for p in self.fit.table["player_id"]]
        self.pi, _, _ = points_distribution(self.train)


def _usage(con: duckdb.DuckDBPyConnection, curve: UsageCurve) -> pd.DataFrame:
    seasons = _season_range(USAGE_FIRST, TRAIN_LAST)
    frame = usage_frame(con, seasons, curve.k)
    tov = con.execute(
        "SELECT season, player_id, tov FROM raw_leaguedashplayerstats__base WHERE season = any(?)",
        [seasons],
    ).df()
    return usage_inputs(frame, tov, curve.k)


def _with_usage(
    lineups: pd.DataFrame, usage: pd.DataFrame, curve: UsageCurve
) -> tuple[pd.DataFrame, int]:
    """``lineups`` plus the offence usage adjustment (0 on defence rows); also the count of
    offence lineups with a player missing from the usage table (their adjustment is 0)."""
    offence = lineups["side"] == "o"
    u_adj, n_missing = usage_adjustment(lineups[offence], usage[["player_id", "usg", "a"]], curve)
    out = lineups.copy()
    out["u_adj"] = 0.0
    out.loc[offence, "u_adj"] = u_adj
    return out, n_missing


def _check_settings(args: argparse.Namespace, sim_meta: dict[str, Any]) -> None:
    """The Phase 4 saved sim must come from the same B, seed and simulation count."""
    for key, value in (("B", args.B), ("seed", args.seed), ("n_sims", args.n_sims)):
        if sim_meta.get(key) != value:
            raise ValueError(
                f"Phase 4 sim.json has {key}={sim_meta.get(key)!r} but this run uses {value!r}"
            )


# ---------------------------------------------------------------- runner: comparison


def _simulate(
    inp: _Inputs, lineups: pd.DataFrame, games: pd.DataFrame, args: argparse.Namespace
) -> pd.DataFrame:
    point_o = inp.fit.table["o_rapm"].to_numpy(dtype="float64")
    point_d = inp.fit.table["d_rapm"].to_numpy(dtype="float64")
    o_draws = fill_draws(inp.draws_o, point_o)
    d_draws = fill_draws(inp.draws_d, point_d)
    pace = pace_map({s: inp.ratings[s] for s in inp.heldout})
    return simulate_games(
        games,
        lineups,
        o_draws,
        d_draws,
        inp.players,
        inp.level,
        inp.home,
        inp.pi,
        pace,
        n_sims=args.n_sims,
        seed=args.seed,
        use_usage=True,
    )


def _margin_stats(sims: pd.DataFrame) -> dict[str, float]:
    """Mean simulated margin, and the margin SD implied by each game's 95% interval."""
    return {
        "margin_mean": float(sims["margin_mean"].mean()),
        "margin_sd_implied": float(((sims["margin_hi"] - sims["margin_lo"]) / _MARGIN_SD_Z).mean()),
    }


def _season_stats(frame: pd.DataFrame, sims: dict[str, pd.DataFrame]) -> dict[str, Any]:
    """Per season: |sampled - actual| probability gap and margin stats under each source."""
    out: dict[str, Any] = {}
    for season, rows in frame.groupby("season", sort=True):
        idx = rows.index.to_numpy()
        gap = np.abs(rows["sampled"].to_numpy() - rows["actual"].to_numpy())
        out[str(season)] = {
            "n_games": len(rows),
            "mean_abs_prob_diff": float(gap.mean()),
            "p97_5_abs_prob_diff": float(np.percentile(gap, 97.5)),
            "realised_margin_mean": float(rows["margin"].mean()),
            "realised_margin_sd": float(rows["margin"].std(ddof=1)),
            "actual": _margin_stats(sims["actual"].iloc[idx]),
            "sampled": _margin_stats(sims["sampled"].iloc[idx]),
        }
    return out


def run_comparison(
    inp: _Inputs, con: duckdb.DuckDBPyConnection, args: argparse.Namespace
) -> dict[str, Any]:
    """Score the actual and sampled lineup tables on the held-out games and write the outputs."""
    start = datetime.now(UTC)
    curve = UsageCurve.load(args.phase3_models_dir / "usage_curve.json")
    usage = _usage(con, curve)
    actual, n_missing_actual = _with_usage(lineup_table(inp.held), usage, curve)
    sampled_raw = sampled_lineup_table(oncourt_shares(inp.held), n=args.n_lineups, seed=args.seed)
    sampled, n_missing_sampled = _with_usage(sampled_raw, usage, curve)

    games = games_from_stints(inp.held)
    sim_actual = _simulate(inp, actual, games, args)
    sim_sampled = _simulate(inp, sampled, games, args)

    saved = pd.read_parquet(args.phase4_outputs_dir / "sim_games.parquet")
    matched = games[["game_id"]].merge(
        saved[["game_id", "sim"]], on="game_id", how="left", validate="one_to_one"
    )
    if matched["sim"].isna().any():
        raise ValueError("a held-out game has no row in Phase 4's sim_games.parquet")
    proof = check_against_saved_sim(sim_actual["p_home"].to_numpy(), matched["sim"].to_numpy())

    frame = games[
        ["game_id", "season", "home_team_id", "away_team_id", "home_win", "margin"]
    ].reset_index(drop=True)
    frame["actual"] = sim_actual["p_home"].to_numpy()
    frame["sampled"] = sim_sampled["p_home"].to_numpy()
    scores = score_probs(frame, list(_SOURCES), reference="actual")
    pooled = scores[(scores["season"] == "both") & (scores["predictor"] == "sampled")].iloc[0]
    pooled_actual = scores[(scores["season"] == "both") & (scores["predictor"] == "actual")].iloc[0]
    z_clustered = float(pooled["brier_diff"] / pooled["se_team"])
    sims = {
        "actual": sim_actual.assign(season=frame["season"].to_numpy()),
        "sampled": sim_sampled.assign(season=frame["season"].to_numpy()),
    }
    summary: dict[str, Any] = {
        "difference": float(pooled["brier_diff"]),
        "se_clustered": float(pooled["se_team"]),
        "se_iid": float(pooled["se_game"]),
        "z_clustered": z_clustered,
        "z_iid": float(pooled["z"]),
        "verdict": verdict(z_clustered),
        "rule": RULE,
        "brier_actual": float(pooled_actual["brier"]),
        "brier_sampled": float(pooled["brier"]),
        "n_games": len(frame),
        "seed": args.seed,
        "n_lineups": args.n_lineups,
        "n_sims": args.n_sims,
        "B": args.B,
        "tiers": TIERS,
        "train_seasons": inp.train_seasons,
        "heldout_seasons": inp.heldout,
        "lineups_missing_usage": {"actual": n_missing_actual, "sampled": n_missing_sampled},
        "proof_difference": proof,
        "per_season": _season_stats(frame, sims),
        "git_commit": git_commit(),
        "wall_seconds": (datetime.now(UTC) - start).total_seconds(),
    }
    out = args.outputs_dir
    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "games.parquet", index=False)
    scores.to_parquet(out / "scores.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


# ---------------------------------------------------------------- CLI


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    p.add_argument("--db", type=Path, default=DUCKDB_PATH)
    p.add_argument("--phase3-models-dir", type=Path, default=ROOT / "models/phase3")
    p.add_argument("--phase3-outputs-dir", type=Path, default=ROOT / "outputs/phase3")
    p.add_argument("--phase4-models-dir", type=Path, default=ROOT / "models/phase4")
    p.add_argument("--phase4-outputs-dir", type=Path, default=ROOT / "outputs/phase4")
    p.add_argument("--outputs-dir", type=Path, default=Path("outputs/app_lineups"))
    p.add_argument("--n-lineups", type=int, default=N_LINEUPS)
    p.add_argument("--n-sims", type=int, default=N_SIMS)
    p.add_argument("--B", type=int, default=B_DRAWS)
    p.add_argument("--seed", type=int, default=SEED)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison; returns 0 on success. Raises if any input does not match Phase 4."""
    args = _parser().parse_args(argv)
    sim_meta = json.loads((args.phase4_models_dir / "sim.json").read_text())
    _check_settings(args, sim_meta)
    inp = _Inputs(args)
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        summary = run_comparison(inp, con, args)
    finally:
        con.close()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
