"""Five-man lineups drawn from minutes for the app, and what that costs the simulator (M4).

The Phase 4 simulator draws each possession's five from the lineups a team really used. The app
builds teams that never played together, so it has no real lineups to draw from. ``sample_fives``
draws each possession's five from the players' on-court shares instead, and ``sampled_lineup_table``
turns those draws into a lineup table in the ``lineup_table`` format.

``python -m simnba.app_lineups`` runs the comparison on the held-out seasons: the same RAPM fit,
draws, level, home term, points distribution, usage adjustment, pace and seed as Phase 4, with only
the lineup table changed. The actual-lineup probabilities must reproduce Phase 4's saved ``sim``
column, or the comparison is not against the tested simulator and the run raises.

Data tiers used: play-by-play (stints, 1996-97+) for lineups and possessions; RAPM draws and the
usage curve come from the box and play-by-play tiers.
"""

import argparse
import json
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import duckdb
import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.app_model import AppRatings
from simnba.app_range import (
    Coverage,
    _tree_state,
    append_heldout_log,
    coverage,
    require_learning_seasons,
    scale_ratings,
)
from simnba.config import (
    DUCKDB_PATH,
    PBP_BACKFILL_FIRST_SEASON,
    PROCESSED_DIR,
    ROOT,
    TRAIN_LAST,
    season_start_year,
    season_str,
)
from simnba.phase3 import TARGETS
from simnba.phase4 import fill_draws, games_from_stints, pace_map, usage_inputs
from simnba.projection import oncourt_shares, team_ratings
from simnba.rapm import RapmFit, bootstrap_rapm_draws, fit_rapm
from simnba.report_util import git_commit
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


@dataclass(frozen=True)
class SeasonRatings:
    """One held-out season's simulator inputs after the shrink: draws, level and home term."""

    o_draws: FloatArray
    d_draws: FloatArray
    level: float
    home: float


N_LINEUPS = 20_000  # five-man draws per team-season-side
N_SIMS = 2_000  # the Phase 4 simulation count
B_DRAWS = 100  # the Phase 4 RAPM bootstrap count
SEED = 42  # the Phase 4 seed
STINT_FIRST = PBP_BACKFILL_FIRST_SEASON  # lineups exist from the play-by-play tier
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
_SUM_TOL = 1e-9  # shares are on-court possessions over team possessions; float noise only
_LENGTH_TOL = 1e-12  # float slack when checking that one interval fits one point spacing
_U_MAX = 1.0 - 2.0**-40  # keeps u + 4 below 5 in floating point, so every point lands in the roster
_TOTAL = 5.0
_PLAYER_COLS = ("p1", "p2", "p3", "p4", "p5")
_MARGIN_SD_Z = 3.92  # a 95% interval spans 2 * 1.96 SDs
_SOURCES = ("actual", "sampled")
SIMULATION_NOISE_NOTE = (
    "Each game draws from its own stream seeded by the run seed, so a run repeats exactly for "
    "its seed. This run does not measure how far the Brier score moves with the seed alone."
)
SCALED_DIR = "scaled"  # the scaled run writes here, under the outputs directory
HELDOUT_RUNS = "heldout_runs.jsonl"  # one line per scaled run, appended before its simulations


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
    # Float noise leaves the total a hair off 5. The gap goes to the smallest positive share, from
    # that player's position onward, so the intervals still cover [0, 5) exactly and that player's
    # interval stays no longer than one point spacing (checked below).
    gap = _TOTAL - float(s.sum())
    star = int(np.where(s > 0, s, np.inf).argmin())
    if s[star] + gap > 1.0 + _LENGTH_TOL:
        raise ValueError("the rounding gap cannot be absorbed: every positive share is near 1")
    pos_star = np.argmax(order == star, axis=1)
    cum = np.cumsum(ps, axis=1) + gap * (np.arange(m)[None, :] >= pos_star[:, None])
    cum = np.maximum.accumulate(cum, axis=1)  # guards monotone bounds against float ties
    # The last player with a positive share: a point past the final bound (float rounding at the
    # top of [0, 5)) goes there, never to a zero-share player.
    last_positive = np.where(ps > 0, np.arange(m), 0).max(axis=1)
    u = np.minimum(rng.random(n), _U_MAX)
    points = u[:, None] + np.arange(5, dtype=np.float64)[None, :]
    slot = np.minimum((cum[:, None, :] <= points[:, :, None]).sum(axis=2), last_positive[:, None])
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


def _margin_stats(mean: pd.Series, lo: pd.Series, hi: pd.Series) -> dict[str, float]:
    """Mean simulated margin, and the margin SD implied by each game's 95% interval."""
    return {
        "margin_mean": float(mean.mean()),
        "margin_sd_implied": float(((hi - lo) / _MARGIN_SD_Z).mean()),
    }


def _row(scores: pd.DataFrame, season: str, predictor: str) -> pd.Series:
    return scores[(scores["season"] == season) & (scores["predictor"] == predictor)].iloc[0]


def score_comparison(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Score sampled against actual on the held-out games (M4), as a pure function.

    ``frame`` has one row per game: season, game_id, home_team_id, home_win (0/1), margin (the
    realised home margin), the two probabilities ``actual`` and ``sampled``, and each source's
    simulated margin in its own columns (``<source>_margin_mean``, ``_margin_lo``, ``_margin_hi``).
    Returns the score table (per season and pooled) and the summary statistics. The difference is
    sampled minus actual, so positive means sampled is worse; z uses the home-team-clustered SE,
    and the two-team fields use the two-way (dyadic) SE of ``two_way_se``.
    """
    scores = score_probs(frame, list(_SOURCES), reference="actual")
    pooled = _row(scores, "both", "sampled")
    pooled_actual = _row(scores, "both", "actual")
    z_clustered = float(pooled["brier_diff"] / pooled["se_team"])
    two = two_way_table(frame, "sampled", "actual").set_index("season")
    per_season: dict[str, Any] = {}
    for season, rows in frame.groupby("season", sort=True):
        gap = np.abs(rows["sampled"].to_numpy() - rows["actual"].to_numpy())
        per_season[str(season)] = {
            **_two_way_fields(two.loc[str(season)]),
            "n_games": len(rows),
            "mean_abs_prob_diff": float(gap.mean()),
            "p97_5_abs_prob_diff": float(np.percentile(gap, 97.5)),
            "realised_margin_mean": float(rows["margin"].mean()),
            "realised_margin_sd": float(rows["margin"].std(ddof=1)),
            **{
                source: _margin_stats(
                    rows[f"{source}_margin_mean"],
                    rows[f"{source}_margin_lo"],
                    rows[f"{source}_margin_hi"],
                )
                for source in _SOURCES
            },
        }
    stats: dict[str, Any] = {
        "difference": float(pooled["brier_diff"]),
        "se_clustered": float(pooled["se_team"]),
        "se_iid": float(pooled["se_game"]),
        "z_clustered": z_clustered,
        "z_iid": float(pooled["z"]),
        "verdict": verdict(z_clustered),
        **_two_way_fields(two.loc["both"]),
        "brier_actual": float(pooled_actual["brier"]),
        "brier_sampled": float(pooled["brier"]),
        "per_season": per_season,
    }
    return scores, stats


def missing_usage_share(lineups: pd.DataFrame, usage: pd.DataFrame) -> float:
    """Possession-weighted share of offence lineups with a player missing from ``usage``.

    Weighted by possessions, not counted in rows: a sampled table has far more distinct rows
    than the real one, so row counts are not comparable between the two.
    """
    offence = lineups[lineups["side"] == "o"]
    total = float(offence["weight"].sum())
    if total <= 0:
        raise ValueError("offence lineups carry no weight")
    known = offence[list(_PLAYER_COLS)].isin(set(usage["player_id"])).all(axis=1)
    return float(offence.loc[~known, "weight"].sum()) / total


@dataclass(frozen=True)
class _Tables:
    """Everything the comparison needs before any simulation: games, shares, and both tables."""

    games: pd.DataFrame
    shares: pd.DataFrame
    actual: pd.DataFrame
    sampled: pd.DataFrame
    usage: pd.DataFrame
    n_missing_actual: int
    n_missing_sampled: int


def _tables(
    con: duckdb.DuckDBPyConnection, held: pd.DataFrame, args: argparse.Namespace
) -> _Tables:
    curve = UsageCurve.load(args.phase3_models_dir / "usage_curve.json")
    usage = _usage(con, curve)
    actual, n_missing_actual = _with_usage(lineup_table(held), usage, curve)
    shares = oncourt_shares(held)
    sampled_raw = sampled_lineup_table(shares, n=args.n_lineups, seed=args.seed)
    sampled, n_missing_sampled = _with_usage(sampled_raw, usage, curve)
    return _Tables(
        games=games_from_stints(held),
        shares=shares,
        actual=actual,
        sampled=sampled,
        usage=usage,
        n_missing_actual=n_missing_actual,
        n_missing_sampled=n_missing_sampled,
    )


def _saved_matched(
    args: argparse.Namespace, games: pd.DataFrame, cols: Sequence[str]
) -> pd.DataFrame:
    """Phase 4's saved columns for each held-out game, in ``games`` order; a missing game raises."""
    saved = pd.read_parquet(args.phase4_outputs_dir / "sim_games.parquet")
    matched = games[["game_id"]].merge(
        saved[["game_id", *cols]], on="game_id", how="left", validate="one_to_one"
    )
    if matched[list(cols)].isna().any().any():
        raise ValueError("a held-out game has no row in Phase 4's sim_games.parquet")
    return matched


def _sim_frame(
    games: pd.DataFrame, sim_actual: pd.DataFrame, sim_sampled: pd.DataFrame
) -> pd.DataFrame:
    """One row per held-out game with both lineup sources' probabilities and margins."""
    frame = games[
        ["game_id", "season", "home_team_id", "away_team_id", "home_win", "margin"]
    ].reset_index(drop=True)
    frame["actual"] = sim_actual["p_home"].to_numpy()
    frame["sampled"] = sim_sampled["p_home"].to_numpy()
    for source, sims in (("actual", sim_actual), ("sampled", sim_sampled)):
        frame[f"{source}_margin_mean"] = sims["margin_mean"].to_numpy()
        frame[f"{source}_margin_lo"] = sims["margin_lo"].to_numpy()
        frame[f"{source}_margin_hi"] = sims["margin_hi"].to_numpy()
    return frame


def _unscaled_frame(
    inp: _Inputs, tables: _Tables, args: argparse.Namespace
) -> tuple[pd.DataFrame, float]:
    """The Phase 4 ratings: the frame of both lineup sources, and the proof gap against Phase 4."""
    sim_actual = _simulate(inp, tables.actual, tables.games, args)
    sim_sampled = _simulate(inp, tables.sampled, tables.games, args)
    saved = _saved_matched(args, tables.games, ["sim"])
    proof = check_against_saved_sim(sim_actual["p_home"].to_numpy(), saved["sim"].to_numpy())
    return _sim_frame(tables.games, sim_actual, sim_sampled), proof


def _missing_usage_summary(tables: _Tables) -> dict[str, Any]:
    by_season = {}
    for season in sorted(tables.games["season"].astype(str).unique()):
        act = tables.actual[tables.actual["season"].astype(str) == season]
        smp = tables.sampled[tables.sampled["season"].astype(str) == season]
        by_season[season] = {
            "actual": missing_usage_share(act, tables.usage),
            "sampled": missing_usage_share(smp, tables.usage),
        }
    return {
        "lineups_missing_usage": {
            "actual": tables.n_missing_actual,
            "sampled": tables.n_missing_sampled,
        },
        "missing_usage_possession_share": {
            "actual": missing_usage_share(tables.actual, tables.usage),
            "sampled": missing_usage_share(tables.sampled, tables.usage),
        },
        "missing_usage_possession_share_by_season": by_season,
    }


def _common_summary(inp: _Inputs, args: argparse.Namespace, n_games: int) -> dict[str, Any]:
    return {
        "rule": RULE,
        "n_games": n_games,
        "seed": args.seed,
        "n_lineups": args.n_lineups,
        "n_sims": args.n_sims,
        "B": args.B,
        "tiers": TIERS,
        "train_seasons": inp.train_seasons,
        "heldout_seasons": inp.heldout,
        "simulation_noise_note": SIMULATION_NOISE_NOTE,
        "git_commit": git_commit(),
    }


def run_comparison(
    inp: _Inputs, con: duckdb.DuckDBPyConnection, args: argparse.Namespace
) -> dict[str, Any]:
    """Score the actual and sampled lineup tables on the held-out games and write the outputs."""
    start = datetime.now(UTC)
    tables = _tables(con, inp.held, args)
    frame, proof = _unscaled_frame(inp, tables, args)
    scores, stats = score_comparison(frame)
    summary: dict[str, Any] = {
        **stats,
        **_common_summary(inp, args, len(frame)),
        **_missing_usage_summary(tables),
        "proof_difference": proof,
        "wall_seconds": (datetime.now(UTC) - start).total_seconds(),
    }
    out = args.outputs_dir
    out.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out / "games.parquet", index=False)
    scores.to_parquet(out / "scores.parquet", index=False)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return summary


# ---------------------------------------------------------------- runner: scaled ratings (--range)


def load_factor(path: Path) -> float:
    """The learned shrink factor (M8) from range.json, refused unless it was learned on training.

    The factor is only valid if range.json says the criterion was met and names the seasons it
    learned from; a held-out season among them would mean the factor had seen the test.
    """
    doc = json.loads(path.read_text())
    shrink = doc.get("shrink")
    if doc.get("criterion_met") is not True or not isinstance(shrink, dict):
        raise ValueError(f"{path} has no learned shrink (criterion not met, or not yet written)")
    learning = doc.get("seasons", {}).get("learning")
    if not learning:
        raise ValueError(f"{path} does not name the seasons the shrink was learned on")
    require_learning_seasons(learning)
    factor = float(shrink["factor"])
    if not (np.isfinite(factor) and factor > 0):
        raise ValueError(f"shrink factor in {path} must be positive and finite, got {factor}")
    return factor


def scaled_season_ratings(
    inp: _Inputs, shares: pd.DataFrame, factor: float, seed: int
) -> dict[str, SeasonRatings]:
    """Each held-out season's draws, level and home after ``scale_ratings`` (M8), applied once.

    The ratings are the Phase 4 pooled fit. NaN draws take the point estimate first, as the
    unscaled simulation does, so factor 1 gives exactly the unscaled inputs. The league means
    are possession weighted within a season, so scale_ratings runs once per season on its shares.
    """
    table = inp.fit.table
    app = AppRatings(
        table=table,
        level={s: inp.level for s in inp.heldout},
        home={s: inp.home for s in inp.heldout},
        draws_o=fill_draws(inp.draws_o, table["o_rapm"].to_numpy(dtype="float64")),
        draws_d=fill_draws(inp.draws_d, table["d_rapm"].to_numpy(dtype="float64")),
        seasons=tuple(inp.heldout),
        lam=inp.lam,
        seed=seed,
        n_games=int(inp.train["game_id"].nunique()),
    )
    out: dict[str, SeasonRatings] = {}
    for season in inp.heldout:
        scaled = scale_ratings(app, season, shares[shares["season"] == season], factor)
        out[season] = SeasonRatings(scaled.draws_o, scaled.draws_d, scaled.level, scaled.home)
    return out


def simulate_scaled(
    inp: _Inputs,
    lineups: pd.DataFrame,
    games: pd.DataFrame,
    args: argparse.Namespace,
    ratings: Mapping[str, SeasonRatings],
) -> pd.DataFrame:
    """Simulate each held-out season with its own scaled ratings, rows in the order of ``games``.

    Each game has its own seeded stream, so a season-by-season call gives every game the result
    the pooled call gives it with the same ratings.
    """
    pace = pace_map({s: inp.ratings[s] for s in inp.heldout})
    parts = []
    for season in inp.heldout:
        r = ratings[season]
        g = games[games["season"].astype(str) == season]
        lu = lineups[lineups["season"].astype(str) == season]
        if g.empty:
            continue
        parts.append(
            simulate_games(
                g, lu, r.o_draws, r.d_draws, inp.players, r.level, r.home, inp.pi, pace,
                n_sims=args.n_sims, seed=args.seed, use_usage=True,
            )
        )  # fmt: skip
    if not parts:
        raise ValueError("no held-out games to simulate")
    out = pd.concat(parts, ignore_index=True).set_index("game_id")
    return out.reindex(games["game_id"].to_numpy()).reset_index()


def margin_coverage(frame: pd.DataFrame, source: str) -> Coverage:
    """Share of realised margins inside the source's 95% simulated margin interval (inclusive)."""
    return coverage(
        frame["margin"].to_numpy(dtype="float64"),
        frame[f"{source}_margin_lo"].to_numpy(dtype="float64"),
        frame[f"{source}_margin_hi"].to_numpy(dtype="float64"),
    )


def comparison_verdict(z: float) -> str:
    """Candidate against reference on the clustered z: worse or better at |z| >= 1.96, else tie."""
    if not np.isfinite(z):
        raise ValueError(f"z must be finite, got {z!r}")
    if z >= Z_CUTOFF:
        return "worse"
    if z <= -Z_CUTOFF:
        return "better"
    return "tie"


def with_clustered_z(scores: pd.DataFrame) -> pd.DataFrame:
    """Add z_clustered (brier_diff over the home-team clustered SE) and the verdict to each row.

    The reference row of each group has no difference, so its z and verdict stay empty.
    """
    out = scores.copy()
    has_test = out["se_team"].notna()
    out["z_clustered"] = np.where(has_test, out["brier_diff"] / out["se_team"], np.nan)
    out["verdict"] = [comparison_verdict(z) if ok else None for z, ok in zip(
        out["z_clustered"], has_test, strict=True)]  # fmt: skip
    return out


def two_way_se(d: FloatArray, home: npt.NDArray[Any], away: npt.NDArray[Any]) -> float:
    """SE of the mean of ``d`` when each game is a pair of teams and each team's error is shared.

    Dyadic-robust variance. With e = d - mean(d) and S[i, j] = 1 when games i and j have a team in
    common (S[i, i] = 1), the variance of the sum of e is e' S e. That is the diagonal once per game
    plus every pair of games that share a team, counted in both orders: each unordered pair once,
    doubled by symmetry. G is the number of distinct teams (30 across the held-out seasons), and
    G / (G - 1) is the small-sample factor of clustered_se. SE = sqrt(G / (G - 1) * e'Se) / n.
    Raises ValueError when the variance is not positive, rather than returning a zero SE. A sum that
    is zero in exact maths can come out as a tiny positive number, so anything no larger than the
    rounding error of the sum counts as zero.
    """
    n = len(d)
    if len(home) != n or len(away) != n:
        raise ValueError("d, home and away need one entry per game")
    teams, inv = np.unique(np.concatenate([home, away]), return_inverse=True)
    g = len(teams)
    if g < 2:
        raise ValueError("a two-way SE needs at least two teams")
    incidence = np.zeros((n, g))
    rows = np.arange(n)
    incidence[rows, inv[:n]] = 1.0  # the home team of each game
    incidence[rows, inv[n:]] = 1.0  # and its away team
    shared = (incidence @ incidence.T > 0).astype(np.float64)
    e = d - d.mean()
    variance = g / (g - 1) * float(e @ shared @ e)
    size = float(np.abs(e) @ shared @ np.abs(e))  # the same sum with nothing cancelling
    rounding = 2 * n * float(np.finfo(np.float64).eps) * size
    if not variance > rounding:
        raise ValueError(f"two-way variance is not positive ({variance!r}); SE is undefined")
    return float(np.sqrt(variance) / n)


def two_way_table(frame: pd.DataFrame, candidate: str, reference: str) -> pd.DataFrame:
    """Per season and pooled: the Brier difference candidate minus reference, with its two-way SE.

    Columns: season, predictor, reference, se_two_team, z_two_team, verdict_two_team. The z is
    the mean difference over the two-way SE; the verdict follows comparison_verdict.
    """
    y = frame["home_win"].to_numpy(dtype="float64")
    d = (frame[candidate].to_numpy(dtype="float64") - y) ** 2 - (
        frame[reference].to_numpy(dtype="float64") - y
    ) ** 2
    home = frame["home_team_id"].to_numpy()
    away = frame["away_team_id"].to_numpy()
    seasons = frame["season"].astype(str).to_numpy()
    groups = [(str(s), np.flatnonzero(seasons == s)) for s in sorted(set(seasons))]
    groups.append(("both", np.arange(len(frame))))
    rows = []
    for season, idx in groups:
        se = two_way_se(d[idx], home[idx], away[idx])
        z = float(d[idx].mean() / se)
        rows.append(
            {
                "season": season,
                "predictor": candidate,
                "reference": reference,
                "se_two_team": se,
                "z_two_team": z,
                "verdict_two_team": comparison_verdict(z),
            }
        )
    return pd.DataFrame(rows)


def _two_way_fields(row: Any) -> dict[str, Any]:
    return {
        "se_two_team": float(row["se_two_team"]),
        "z_two_team": float(row["z_two_team"]),
        "verdict_two_team": str(row["verdict_two_team"]),
    }


def pair_scores(frame: pd.DataFrame, pairs: Sequence[tuple[str, str]]) -> pd.DataFrame:
    """Score table for each (candidate, reference) pair, per season and pooled.

    Each pair is score_probs with that reference, so brier_diff is candidate minus reference:
    positive means the reference is better. Both rows of a pair are kept (the reference's own
    Brier is needed), and a row shared by two pairs is kept once. Each non-reference row carries
    the home-team SE and z (z_clustered) and the two-way SE and z (se_two_team, z_two_team).
    """
    blocks = [score_probs(frame, [c, r], reference=r).assign(reference=r) for c, r in pairs]
    table = pd.concat(blocks, ignore_index=True).drop_duplicates(
        ["reference", "predictor", "season"], keep="first", ignore_index=True
    )
    table = with_clustered_z(table)
    two = pd.concat([two_way_table(frame, c, r) for c, r in pairs], ignore_index=True)
    return table.merge(
        two, on=["season", "predictor", "reference"], how="left", validate="many_to_one"
    )


def baseline_scores(frame: pd.DataFrame, references: Sequence[str]) -> pd.DataFrame:
    """The scaled model (``actual`` column) against each reference, per season and pooled."""
    return pair_scores(frame, [("actual", ref) for ref in references])


# The pairs the scaled run scores (candidate, reference). Phase 4 published unscaled against the
# two baselines, so those pairs are here too, next to the scaled model's own comparisons.
REFERENCES = ("r1", "r2", "unscaled")
SCALED_PAIRS = (
    ("actual", "r1"),
    ("actual", "r2"),
    ("actual", "unscaled"),
    ("unscaled", "r1"),
    ("unscaled", "r2"),
    ("sampled", "actual"),
    ("unscaled_sampled", "unscaled"),
)


def _season_rows(
    scores: pd.DataFrame, candidate: str, reference: str, prefix: str
) -> dict[str, Any]:
    """Per season and pooled: one candidate against one reference, as plain numbers.

    ``prefix`` names the candidate's Brier and log loss keys (``scaled`` or ``unscaled``).
    """
    block = scores[scores["reference"] == reference]
    cand = block[block["predictor"] == candidate].set_index("season")
    ref = block[block["predictor"] == reference].set_index("season")
    out: dict[str, Any] = {}
    for season in cand.index:
        c, r = cand.loc[season], ref.loc[season]
        out[str(season)] = {
            f"{prefix}_brier": float(c["brier"]),
            "reference_brier": float(r["brier"]),
            f"{prefix}_log_loss": float(c["log_loss"]),
            "reference_log_loss": float(r["log_loss"]),
            "difference": float(c["brier_diff"]),
            "se_clustered": float(c["se_team"]),
            "z_clustered": float(c["z_clustered"]),
            "verdict": str(c["verdict"]),
            "n": int(c["n"]),
            **_two_way_fields(c),
        }
    return out


def _coverage_by_season(frame: pd.DataFrame, source: str) -> dict[str, Any]:
    out = {"both": margin_coverage(frame, source).to_dict()}
    for season, rows in frame.groupby("season", sort=True):
        out[str(season)] = margin_coverage(rows, source).to_dict()
    return out


def _record_run(out: Path, args: argparse.Namespace, factor: float, kind: str) -> None:
    """Append one line to the held-out log: a held-out run, or a rescore of a finished run.

    Written before the simulations of a run, as app_range does. The tree state is recorded
    because a run's numbers depend on the code that produced them.
    """
    arguments = {k: str(v) if isinstance(v, Path) else v for k, v in sorted(vars(args).items())}
    record = {
        "kind": kind,
        "time": datetime.now(UTC).isoformat(timespec="seconds"),
        "commit": git_commit(),
        "tree": _tree_state(),
        "factor": factor,
        "arguments": arguments,
    }
    append_heldout_log(out / HELDOUT_RUNS, record)


def _write_atomic(path: Path, write: Callable[[Path], object]) -> None:
    """Write through a temporary name, then move into place, so no part file is left behind."""
    tmp = path.with_name(path.name + ".tmp")
    write(tmp)
    os.replace(tmp, path)


def scaled_summary_parts(
    frame: pd.DataFrame, unscaled: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The scores table and the summary parts of a scaled run, from its games and the unscaled
    run's games (same games, same order). Used by the run and by ``--rescore``."""
    scores = pair_scores(frame, SCALED_PAIRS)
    _, sampled_stats = score_comparison(frame)
    _, unscaled_stats = score_comparison(unscaled)
    parts: dict[str, Any] = {
        "sampled_check": sampled_stats,
        "unscaled_sampled_check": unscaled_stats,
        "baselines": {r: _season_rows(scores, "actual", r, "scaled") for r in REFERENCES},
        "unscaled_baselines": {
            r: _season_rows(scores, "unscaled", r, "unscaled") for r in ("r1", "r2")
        },
        "coverage": {
            "scaled_actual": _coverage_by_season(frame, "actual"),
            "scaled_sampled": _coverage_by_season(frame, "sampled"),
            "unscaled_actual": _coverage_by_season(frame, "unscaled"),
        },
    }
    return scores, parts


def run_scaled_comparison(
    inp: _Inputs,
    con: duckdb.DuckDBPyConnection,
    args: argparse.Namespace,
    factor: float,
    range_path: Path,
) -> dict[str, Any]:
    """Score the lineup sources with the scaled ratings, against Phase 4's baselines and the
    unscaled run, and write them to ``<outputs-dir>/scaled``. The unscaled files are untouched."""
    start = datetime.now(UTC)
    out = args.outputs_dir / SCALED_DIR
    out.mkdir(parents=True, exist_ok=True)
    _record_run(out, args, factor, kind="heldout")
    tables = _tables(con, inp.held, args)
    unscaled, proof = _unscaled_frame(inp, tables, args)
    ratings = scaled_season_ratings(inp, tables.shares, factor, args.seed)
    sim_actual = simulate_scaled(inp, tables.actual, tables.games, args, ratings)
    sim_sampled = simulate_scaled(inp, tables.sampled, tables.games, args, ratings)
    frame = _sim_frame(tables.games, sim_actual, sim_sampled)
    frame["unscaled"] = unscaled["actual"].to_numpy()
    frame["unscaled_sampled"] = unscaled["sampled"].to_numpy()
    for stat in ("mean", "lo", "hi"):
        frame[f"unscaled_margin_{stat}"] = unscaled[f"actual_margin_{stat}"].to_numpy()
    saved = _saved_matched(args, tables.games, ["r1", "r2"])
    frame["r1"] = saved["r1"].to_numpy()
    frame["r2"] = saved["r2"].to_numpy()

    scores, parts = scaled_summary_parts(frame, unscaled)
    summary: dict[str, Any] = {
        "factor": factor,
        "range": str(range_path),
        **parts,
        "proof_difference_unscaled": proof,
        **_common_summary(inp, args, len(frame)),
        **_missing_usage_summary(tables),
        "wall_seconds": (datetime.now(UTC) - start).total_seconds(),
    }
    _write_scaled(out, frame, scores, summary)
    return summary


def _write_scaled(
    out: Path, frame: pd.DataFrame, scores: pd.DataFrame, summary: dict[str, Any]
) -> None:
    _write_atomic(out / "games.parquet", lambda p: frame.to_parquet(p, index=False))
    _write_atomic(out / "scores.parquet", lambda p: scores.to_parquet(p, index=False))
    _write_atomic(
        out / "summary.json",
        lambda p: p.write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ),
    )


def _unscaled_games(args: argparse.Namespace, scaled_frame: pd.DataFrame) -> pd.DataFrame:
    """The unscaled run's games, in the scaled games' order.

    Its probabilities must equal the scaled run's ``unscaled`` column exactly: the same ratings.
    """
    base = pd.read_parquet(args.outputs_dir / "games.parquet")
    joined = scaled_frame[["game_id"]].merge(base, on="game_id", how="left", validate="one_to_one")
    if joined["actual"].isna().any():
        raise ValueError("a scaled game is missing from the unscaled run's games.parquet")
    if not np.array_equal(joined["actual"].to_numpy(), scaled_frame["unscaled"].to_numpy()):
        raise ValueError("unscaled probabilities differ between the scaled and unscaled runs")
    return joined


def _assert_unchanged(old: Mapping[str, Any], new: Mapping[str, Any], path: str = "") -> None:
    """Every value the old summary holds, and the rescore recomputes, must be the same exactly."""
    for key, value in old.items():
        if key not in new:
            continue
        here = f"{path}{key}"
        if isinstance(value, dict):
            _assert_unchanged(value, new[key], here + ".")
        elif value != new[key]:
            raise ValueError(f"rescore changed {here}: {value!r} -> {new[key]!r}")


def _assert_scores_unchanged(old: pd.DataFrame, new: pd.DataFrame) -> None:
    """Every old score row and column comes back identical (NaN matches NaN)."""
    keys = ["reference", "predictor", "season"]
    old_i = old.set_index(keys)
    new_i = new.set_index(keys).reindex(old_i.index)
    for col in old_i.columns:
        a, b = old_i[col].to_numpy(), new_i[col].to_numpy()
        same = (a == b) | (pd.isna(a) & pd.isna(b))
        if not np.all(same):
            raise ValueError(f"rescore changed scores column {col!r}")


def rescore_scaled(con: duckdb.DuckDBPyConnection, args: argparse.Namespace) -> dict[str, Any]:
    """Recompute the scaled run's scores and summary from its saved games, without simulating.

    Every number the run wrote must come back bit for bit; the new fields are added. The unscaled
    run's games file supplies the unscaled sampled probabilities and margins that the scaled games
    file does not hold. The missing usage shares come from the lineup tables, which are built
    without simulation. The log line is kind ``rescore``, not a held-out run.
    """
    out = args.outputs_dir / SCALED_DIR
    old = json.loads((out / "summary.json").read_text())
    old_scores = pd.read_parquet(out / "scores.parquet")
    frame = pd.read_parquet(out / "games.parquet")
    for key, value in (("seed", args.seed), ("n_lineups", args.n_lineups), ("n_sims", args.n_sims),
                       ("B", args.B)):  # fmt: skip
        if old[key] != value:
            raise ValueError(f"the saved run has {key}={old[key]!r}, not {value!r}")
    unscaled = _unscaled_games(args, frame)
    frame = frame.assign(unscaled_sampled=unscaled["sampled"].to_numpy())
    held = pd.concat([_read_stints(args.processed_dir, s) for s in TARGETS], ignore_index=True)
    tables = _tables(con, held, args)
    scores, parts = scaled_summary_parts(frame, unscaled)
    new = {**parts, **_missing_usage_summary(tables)}
    _assert_unchanged(old, new)
    _assert_scores_unchanged(old_scores, scores)
    _record_run(out, args, float(old["factor"]), kind="rescore")
    summary = {**old, **new}
    _write_scaled(out, frame, scores, summary)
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
    p.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs/app_lineups")
    p.add_argument("--n-lineups", type=int, default=N_LINEUPS)
    p.add_argument("--n-sims", type=int, default=N_SIMS)
    p.add_argument("--B", type=int, default=B_DRAWS)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument(
        "--rescore",
        action="store_true",
        help="rescore the saved scaled run from its games files; simulates nothing",
    )
    p.add_argument(
        "--range",
        type=Path,
        default=None,
        help="range.json with the learned shrink; scores the scaled ratings into outputs/scaled",
    )
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison; returns 0 on success. Raises if any input does not match Phase 4."""
    parser = _parser()
    args = parser.parse_args(argv)
    if args.rescore:
        if args.range is not None:
            parser.error("--rescore reads a saved run; it takes no --range")
        con = duckdb.connect(str(args.db), read_only=True)
        try:
            summary = rescore_scaled(con, args)
        finally:
            con.close()
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0
    sim_meta = json.loads((args.phase4_models_dir / "sim.json").read_text())
    _check_settings(args, sim_meta)
    inp = _Inputs(args)
    con = duckdb.connect(str(args.db), read_only=True)
    try:
        if args.range is None:
            summary = run_comparison(inp, con, args)
        else:
            summary = run_scaled_comparison(inp, con, args, load_factor(args.range), args.range)
    finally:
        con.close()
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
