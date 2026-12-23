"""Tests for the Phase 3 runner and report (phase3.py).

Everything is synthetic with planted effects and fast settings (B = 3, two stats, tiny worlds):
no real outputs and no network. The heavy fits run once in a module-scoped CLI run whose entry
points are wrapped by recording spies (the leakage check).
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest
from test_rapm import make_stints, make_truth
from test_stints import _store_with_fixture
from test_usage_curve import make_pbp

from simnba import phase3, report_util
from simnba import system_factors as sf
from simnba.stints import write_stints

# A module-scoped fixture below patches these names for the rest of this file, so they are read
# here, at import, before any test runs.
START_AT_IMPORT = {
    name: getattr(phase3, name) for name in ("K_FIRST", "RAPM_FIRST", "USAGE_SENS_FIRST")
}

HELD = ("2024-25", "2025-26")
F_TRAIN = ["2020-21", "2021-22", "2022-23", "2023-24"]
F_SEASONS = [*F_TRAIN, *HELD]
TEAMS = list(range(100, 108))
N_ROLES, N_AXES = 3, 2
STATS = ("pts", "dreb")


# ---------------------------------------------------------------- synthetic worlds


def make_factor_world(seed: int = 11, n_per_role: int = 25) -> dict[str, Any]:
    """Players of three roles move team every season; a team's axes are its coach's axes."""
    rng = np.random.default_rng(seed)
    coach_axes = {s: rng.normal(size=(len(TEAMS), N_AXES)) for s in ("O", "D")}
    beta = rng.normal(0, 0.2, size=(N_ROLES, N_AXES))
    coach_of = {
        (s, TEAMS[t]): int(c) for s in F_SEASONS for t, c in enumerate(rng.permutation(len(TEAMS)))
    }
    systems = []
    for season in F_SEASONS:
        for team in TEAMS:
            k = coach_of[(season, team)]
            for side in ("O", "D"):
                axes = {f"axis_{j + 1}": coach_axes[side][k, j] for j in range(N_AXES)}
                for tier, unit, seg in (("box", "team_season", 1), ("box", "segment", 0)):
                    systems.append(
                        dict(
                            season=season,
                            team_id=team,
                            side=side,
                            tier=tier,
                            unit=unit,
                            segment=seg,
                            coach=f"c{k}",
                            **axes,
                        )  # fmt: skip
                    )
                systems.append(
                    dict(
                        season=season,
                        team_id=team,
                        side=side,
                        tier="full",
                        unit="team_season",
                        segment=1,
                        coach=f"c{k}",
                        **axes,
                    )  # fmt: skip
                )
    exposure, ages, roles = [], [], []
    pid = 0
    for r in range(N_ROLES):
        for _ in range(n_per_role):
            pid += 1
            alpha = rng.normal(1.5, 0.3)
            age0 = int(rng.integers(21, 30))
            for si, season in enumerate(F_SEASONS):
                team = TEAMS[int(rng.integers(len(TEAMS)))]
                k = coach_of[(season, team)]
                poss = float(rng.uniform(1000, 3000))
                row: dict[str, Any] = dict(season=season, player_id=pid, team_id=team, poss=poss)
                for stat, side in (("pts", "O"), ("dreb", "D")):
                    mu = poss / 100 * math.exp(alpha + float(beta[r] @ coach_axes[side][k]))
                    row[stat] = float(rng.poisson(mu))
                exposure.append(row)
                ages.append(dict(season=season, player_id=pid, age=float(age0 + si)))
                roles.append(
                    dict(
                        season=season,
                        player_id=pid,
                        tier="full",
                        best_tier="full",
                        **{f"modern_p_{q}": float(q == r) for q in range(N_ROLES)},
                    )  # fmt: skip
                )
    return dict(
        exposure=pd.DataFrame(exposure),
        ages=pd.DataFrame(ages),
        roles=pd.DataFrame(roles),
        systems=pd.DataFrame(systems),
        pace=pd.Series(100.0, index=pd.Index(TEAMS, name="team_id")),
    )


def usage_tables(seed: int = 5, n_players: int = 120) -> tuple[pd.DataFrame, pd.DataFrame]:
    """LeagueDash base/advanced rows with a planted within-player usage-efficiency slope."""
    rng = np.random.default_rng(seed)
    base, adv = [], []
    for pid in range(1, n_players + 1):
        mu = rng.normal(0.2, 0.04)
        alpha = rng.normal(0, 0.03)
        age0 = int(rng.integers(21, 28))
        for t, season in enumerate(F_SEASONS):
            usg = float(np.clip(mu + rng.normal(0, 0.03), 0.06, 0.4))
            fga = float(rng.uniform(400, 1400))
            eff = 0.55 + alpha - 0.8 * (usg - 0.2) + rng.normal(0, 0.02)
            base.append((season, pid, float(age0 + t), 2 * eff * fga, fga, 0.0))
            adv.append((season, pid, usg))
    return (
        pd.DataFrame(base, columns=["season", "player_id", "age", "pts", "fga", "fta"]),
        pd.DataFrame(adv, columns=["season", "player_id", "usg_pct"]),
    )


def rapm_stints(truth: Any, seed: int, season: str, prefix: str) -> pd.DataFrame:
    out = make_stints(truth, seed=seed, n_games=120, season=season, game_prefix=prefix)
    for col in ("excluded_home_poss", "excluded_away_poss", "excluded_home_pts"):
        out[col] = 0
    out["excluded_away_pts"] = 0
    out["n_excluded_stints"] = 0
    out["n_ft_undetermined"] = 0
    return out


def gamelog_frames(stints: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Team and player game-log rows whose final scores are the stints' point sums."""
    g = stints.groupby("game_id").agg(
        season=("season", "first"),
        h=("home_team_id", "first"),
        a=("away_team_id", "first"),
        hp=("home_pts", "sum"),
        ap=("away_pts", "sum"),
        hq=("home_poss", "sum"),
        aq=("away_poss", "sum"),
    )
    rows = []
    for game_id, x in g.iterrows():
        for team, pts, opp, poss in ((x.h, x.hp, x.ap, x.hq), (x.a, x.ap, x.hp, x.aq)):
            rows.append(
                dict(
                    season=x.season,
                    game_id=game_id,
                    team_id=int(team),
                    pts=float(pts),
                    fga=float(poss),
                    fta=0.0,
                    oreb=0.0,
                    tov=0.0,
                    min=240.0,
                    wl="W" if pts > opp else "L",
                )  # fmt: skip
            )
    team = pd.DataFrame(rows)
    player = team[["season", "game_id", "team_id", "min"]].assign(player_id=1)
    return team, player


def put(con: duckdb.DuckDBPyConnection, name: str, frame: pd.DataFrame) -> None:
    con.register("_tmp", frame)
    con.execute(f"CREATE TABLE {name} AS SELECT * FROM _tmp")
    con.unregister("_tmp")


class Spy:
    """Records the seasons each wrapped entry point is handed, then calls through."""

    def __init__(self) -> None:
        self.seen: dict[str, set[str]] = {}
        self.calls: dict[str, int] = {}
        self.first_run: dict[str, int] = {}

    def wrap(self, name: str, fn: Callable[..., Any], seasons_of: Callable[..., Any]) -> Any:
        def inner(*args: Any, **kwargs: Any) -> Any:
            self.calls[name] = self.calls.get(name, 0) + 1
            self.seen.setdefault(name, set()).update(str(s) for s in seasons_of(*args, **kwargs))
            return fn(*args, **kwargs)

        return inner


FIT_ENTRY_POINTS = {
    "build_design": lambda exposure, *a, **k: exposure["season"].unique(),
    "fit_system_factors": lambda design, **k: design.seasons,
    "fit_ablation": lambda design: design.seasons,
    "fit_usage_curve": lambda frame, **k: frame["season"].unique(),
    "fit_rapm": lambda stints, **k: stints["season"].unique(),
    "bootstrap_rapm": lambda stints, *a, **k: stints["season"].unique(),
}


class World:
    """A complete synthetic Phase 3 input tree under ``root``."""

    def __init__(self, root: Path, mp: pytest.MonkeyPatch) -> None:
        self.root = root
        self.factor = make_factor_world()
        self.phase2 = root / "phase2"
        self.phase2.mkdir()
        self.factor["roles"].to_parquet(self.phase2 / "roles_assign.parquet")
        self.factor["systems"].to_parquet(self.phase2 / "systems_assign.parquet")
        (self.phase2 / "systems_summary.json").write_text(json.dumps({"possession_coef": 0.44}))
        truth = make_truth()
        self.processed = root / "processed"
        self.stints = {
            s: rapm_stints(truth, i, s, p)
            for i, (s, p) in enumerate([("2022-23", "a"), ("2023-24", "b"), ("2024-25", "c")])
        }
        for season, frame in self.stints.items():
            write_stints(frame, self.processed, season)
        self.db = root / "world.duckdb"
        con = duckdb.connect(str(self.db))
        base, adv = usage_tables()
        put(con, "raw_leaguedashplayerstats__base", base)
        put(con, "raw_leaguedashplayerstats__advanced", adv)
        pbp = pd.concat(
            [make_pbp({1: 50, 2: 200, 3: 405, 4: 1000}, season=s) for s in F_TRAIN],
            ignore_index=True,
        )
        put(con, "raw_playbyplayv3__playbyplay", pbp)
        team, player = gamelog_frames(pd.concat(self.stints.values(), ignore_index=True))
        put(con, "raw_leaguegamelog__t", team)
        put(con, "raw_leaguegamelog__p", player)
        con.close()
        mp.setattr(phase3, "EXPOSURE_FIRST", "2020-21")
        mp.setattr(phase3, "SENSITIVITY_FIRST", "2021-22")
        mp.setattr(phase3, "K_FIRST", "2021-22")
        mp.setattr(phase3, "USAGE_FIRST", "2020-21")
        mp.setattr(phase3, "USAGE_SENS_FIRST", "2021-22")
        mp.setattr(phase3, "RAPM_FIRST", "2022-23")
        inputs = phase3.FactorInputs(
            self.factor["exposure"], self.factor["ages"], self.factor["pace"]
        )
        mp.setattr(phase3, "load_factor_data", lambda con, c, **kw: inputs)

    def argv(self, name: str = "run", *extra: str) -> list[str]:
        out = self.root / name
        return [
            "--parts", "factors,usage,rapm", "--stats", ",".join(STATS),
            "--B-factors", "3", "--B-rapm", "3", "--B-usage", "3",
            "--db", str(self.db), "--phase2-dir", str(self.phase2),
            "--processed-dir", str(self.processed),
            "--outputs-dir", str(out / "outputs"), "--models-dir", str(out / "models"),
            "--report", str(out / "phase3.md"),
            "--rotation-unavailable", str(self.root / "no_rotation_unavailable.csv"), *extra,
        ]  # fmt: skip


@pytest.fixture(scope="module")
def run(tmp_path_factory: pytest.TempPathFactory) -> Any:
    mp = pytest.MonkeyPatch()
    root = tmp_path_factory.mktemp("p3")
    world = World(root, mp)
    spy = Spy()
    for name, seasons_of in FIT_ENTRY_POINTS.items():
        mp.setattr(phase3, name, spy.wrap(name, getattr(phase3, name), seasons_of))
    assert phase3.main(world.argv("run")) == 0
    spy.first_run = dict(spy.calls)
    yield world, spy
    mp.undo()


def out_dir(world: World, name: str = "run") -> Path:
    return world.root / name / "outputs"


def models_dir(world: World, name: str = "run") -> Path:
    return world.root / name / "models"


# ---------------------------------------------------------------- verdict lines (hand-built)


def pooled(diffs: dict[str, float], se: float = 0.001, beats: int = 5, n_stats: int = 8) -> Any:
    rows = [
        dict(
            stat="pooled",
            target_season="both",
            predictor="model",
            dev_diff_vs_model=np.nan,
            se_dev_diff=np.nan,
        )  # fmt: skip
    ]
    for name, diff in diffs.items():
        rows.append(
            dict(
                stat="pooled",
                target_season="both",
                predictor=name,
                dev_diff_vs_model=diff,
                se_dev_diff=se,
            )  # fmt: skip
        )
        for k in range(n_stats):  # per-stat rows: the model wins on the first `beats` stats
            rows.append(
                dict(
                    stat=f"s{k}",
                    target_season="both",
                    predictor=name,
                    dev_diff_vs_model=1.0 if k < beats else -1.0,
                    se_dev_diff=0.5,
                )  # fmt: skip
            )
    return pd.DataFrame(rows)


def test_factor_verdict_says_loses_plainly_and_flags_ablation() -> None:
    line = phase3.factor_verdict(pooled({"B1": 0.02, "B2": -0.01, "ablation": -0.005}))
    assert "\n" not in line
    assert "beats B1" in line and "loses to B2" in line
    assert "5 of 8 stats" in line
    assert "ablation" in line and "ties or beats the model" in line


def test_factor_verdict_has_no_ablation_warning_when_the_model_wins_everywhere() -> None:
    line = phase3.factor_verdict(pooled({"B1": 0.02, "B2": 0.01, "ablation": 0.004}))
    assert "loses" not in line and "ties or beats the model" not in line
    assert "beats the no-system ablation" in line or "beats ablation" in line


def test_rapm_verdict_and_pending() -> None:
    val = pd.DataFrame(
        {
            "predictor": ["model", "B1", "B2"],
            "rmse": [10.0, 9.0, 9.5],
            "rmse_diff": [np.nan, -1.0, -0.5],
            "se_diff": [np.nan, 0.1, 0.1],
        }
    )
    line = phase3.rapm_verdict(val)
    assert "loses to B1" in line and "loses to B2" in line
    val.loc[2, ["rmse_diff"]] = 0.3
    assert "beats B2" in phase3.rapm_verdict(val)
    assert "pending data" in phase3.rapm_verdict(None)


def test_usage_range_sentence_comes_from_the_per_basis_slopes() -> None:
    s = phase3.usage_range_sentence({"linear": -0.5, "quadratic": -0.8, "spline": -0.2})
    assert s.startswith("Across bases the slope at the median usage ranges from")
    assert "-0.0080" in s and "-0.0020" in s and "-0.0050" not in s


def test_lam_edge_sentence_is_computed() -> None:
    per_stat = {
        "a": {"lam_edge": "lower"},
        "b": {"lam_edge": None},
        "c": {"lam_edge": "lower"},
        "d": {"lam_edge": "upper"},
    }
    s = phase3.lam_edge_sentence(per_stat)
    assert s is not None
    assert "lower grid edge for 2 of 4 stats" in s and "effectively unpenalized" in s
    assert "Compare with the ablation result above" in s
    assert "unit-grouped CV favours" not in s
    assert phase3.lam_edge_sentence({"a": {"lam_edge": None}}) is None


# ---------------------------------------------------------------- paired CV reporting


def cv_table(
    stat: str, diff: list[float], se: list[float], excluded: int = 0, tier: str = "box"
) -> pd.DataFrame:
    """A hand-built CV table: lambda = 1, 10, 100, ...; mean_dev = 1 + diff (best has diff 0)."""
    n = len(diff)
    return pd.DataFrame(
        {
            "stat": stat,
            "system_tier": tier,
            "lam": [10.0**i for i in range(n)],
            "mean_dev": [1.0 + d for d in diff],
            "se_dev": 0.3,
            "diff_vs_best": diff,
            "se_diff_vs_best": se,
            "n_nonconverged": 0,
            "n_excluded_unseen": 0,
            "n_excluded_zero": excluded,
        }
    )


FROM_ABOVE = cv_table("a", [0.01, 0.0, 0.02, 0.5, 2.0], [0.05, 0.0, 0.05, 0.1, 0.1], excluded=7)


def test_cv_diagnostics_columns_on_a_hand_built_table() -> None:
    row = phase3.cv_diagnostics(FROM_ABOVE).iloc[0]
    assert (row["k"], row["n_grid"]) == (2, 5)
    assert row["upper_rejected_from"] == 1000.0  # z = 0.5/0.1 = 5 is the first z >= 2 above best
    assert row["lower_flat"] and row["top_rejected"]
    assert row["n_excluded_zero"] == 7  # the per-fold sum, identical on every row of the table


def test_cv_diagnostics_best_at_the_smallest_lambda_is_lower_flat_and_none_rejected() -> None:
    flat = cv_table("b", [0.0, 0.01, 0.02], [0.0, 0.05, 0.05])
    row = phase3.cv_diagnostics(flat).iloc[0]
    assert row["lower_flat"] and np.isnan(row["upper_rejected_from"]) and not row["top_rejected"]
    assert (row["k"], row["n_grid"]) == (1, 3)


def test_cv_diagnostics_lower_side_rejected_is_not_flat() -> None:
    low = cv_table("c", [0.5, 0.0, 0.02], [0.1, 0.0, 0.05])
    assert not phase3.cv_diagnostics(low).iloc[0]["lower_flat"]


def test_cv_diagnostics_zero_se_rows_are_inf_when_worse_and_zero_when_tied() -> None:
    zero_se = cv_table("d", [0.0, 0.0, 0.3], [0.0, 0.0, 0.0])  # the tie at index 1 is not rejected
    row = phase3.cv_diagnostics(zero_se).iloc[0]
    assert row["upper_rejected_from"] == 100.0 and row["top_rejected"]
    tied_low = cv_table("e", [0.2, 0.0, 0.3], [0.0, 0.0, 0.1])
    assert not phase3.cv_diagnostics(tied_low).iloc[0]["lower_flat"]  # diff > 0, se = 0: z = inf


def test_cv_sentence_identified_from_above() -> None:
    cv = pd.concat([FROM_ABOVE, cv_table("b", [0.0, 0.1, 0.3, 1.0], [0.0, 0.2, 0.2, 0.1])])
    s = phase3.cv_sentence(phase3.cv_diagnostics(cv))
    assert s == (
        "For 2 of 2 stats CV cannot distinguish the chosen λ from the smallest grid value "
        "(paired z < 2 below the best); the largest grid value is rejected (paired z ≥ 2) for "
        "2 of 2. λ is identified from above: strong shrinkage is rejected, near-unpenalized "
        "fits are not."
    )


def test_cv_sentence_claims_nothing_false_when_only_the_top_is_rejected() -> None:
    # N = 0 (the lower side is rejected everywhere), K = M: one clear pattern, but not the one
    # the 'identified from above' wording asserts, so the sentence must not say anything false.
    cv = pd.concat([cv_table(x, [0.5, 0.0, 0.5], [0.1, 0.0, 0.1]) for x in "abc"])
    s = phase3.cv_sentence(phase3.cv_diagnostics(cv))
    assert s.startswith("For 0 of 3 stats CV cannot distinguish")
    assert "rejected (paired z ≥ 2) for 3 of 3." in s
    assert "identified from above" not in s.replace("'identified from above'", "")
    assert "needs both counts to be at least 2" in s
    assert "Counts only" not in s


def test_cv_sentence_neutral_when_the_pattern_is_not_common() -> None:
    other = cv_table("c", [0.5, 0.0, 0.02], [0.1, 0.0, 0.05])  # lower rejected, top not rejected
    cv = pd.concat([FROM_ABOVE, other, cv_table("x", [0.5, 0.0, 0.02], [0.1, 0.0, 0.05])])
    s = phase3.cv_sentence(phase3.cv_diagnostics(cv))
    assert s.startswith("For 1 of 3 stats CV cannot distinguish")
    assert "rejected (paired z ≥ 2) for 1 of 3." in s
    assert "identified from above" not in s.replace("'identified from above'", "")
    assert "needs both counts to be at least 2" in s


# ---------------------------------------------------------------- stints and game-log helpers


def log_con(stints: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    team, player = gamelog_frames(stints)
    put(con, "raw_leaguegamelog__t", team)
    put(con, "raw_leaguegamelog__p", player)
    return con


def test_points_mismatch_counts_a_planted_error() -> None:
    stints = rapm_stints(make_truth(), 3, "2023-24", "z")
    con = log_con(stints)
    assert phase3.points_mismatches(con, stints) == (0, 0)
    game = stints["game_id"].iloc[0]
    con.execute("UPDATE raw_leaguegamelog__t SET pts = pts + 1 WHERE game_id = ?", [game])
    mismatched, unmatched = phase3.points_mismatches(con, stints)
    assert (mismatched, unmatched) == (1, 0)
    con.execute("DELETE FROM raw_leaguegamelog__t WHERE game_id = ?", [game])
    assert phase3.points_mismatches(con, stints) == (0, 1)


def test_team_pace_and_prev_net_from_game_logs() -> None:
    stints = rapm_stints(make_truth(), 3, "2023-24", "z")
    con = log_con(stints)
    pace = phase3.team_pace(con, "2023-24", 0.44)
    net = phase3.team_prev_net(con, "2023-24", 0.44).set_index("team_id")["net"]
    assert set(pace.index) == set(net.index) == set(range(1, 11))
    # every point scored is allowed by someone: net rating sums to zero in points, and the
    # possession weights are close to equal, so the possession-weighted mean is near zero
    assert abs(float(net.mean())) < 1.0
    one = stints[stints["home_team_id"] == 1]
    assert pace.loc[1] > 0
    assert len(one) > 0


def test_missing_rotation_data_is_pending_not_an_error(tmp_path: Path) -> None:
    con = log_con(rapm_stints(make_truth(), 3, "2023-24", "z"))  # a game log, no rotations
    got = phase3.load_season_stints(con, tmp_path, "2023-24")
    assert got.status == "pending data" and got.stints is None
    assert got.n_log_games > 0 and got.coverage == 0.0


def test_season_stints_are_built_written_then_read_back(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    built = phase3.load_season_stints(con, tmp_path / "proc", "2023-24")
    assert built.status == "built" and built.stints is not None and len(built.stints) > 0
    assert built.skipped is not None and list(built.skipped["game_id"]) == ["0022300000"]
    again = phase3.load_season_stints(con, tmp_path / "proc", "2023-24")
    assert again.status == "cached" and again.skipped is None
    assert len(again.stints) == len(built.stints)  # type: ignore[arg-type]
    assert phase3.points_mismatches(con, again.stints) == (0, 0)  # type: ignore[arg-type]


# ---------------------------------------------------------------- the CLI run


def test_every_output_and_model_file_exists(run: Any) -> None:
    world, _ = run
    out, mod = out_dir(world), models_dir(world)
    for name in (
        "factor_table", "identification", "factor_validation", "movers", "usage_validation",
        "factor_validation_units", "factor_tier_agreement",
        "rapm_pooled", "rapm_validation", "stint_checks", "rapm_2022-23", "rapm_2023-24",
    ):  # fmt: skip
        assert (out / f"{name}.parquet").exists(), name
    assert not (out / "rapm_2024-25.parquet").exists()  # held-out seasons are never fitted
    for tier in ("box", "full"):
        for stat in STATS:
            assert (mod / f"factors_{tier}_{stat}.json").exists()
    for name in ("usage_curve", "usage_curve_2007", "rapm_pooled", "rapm_2022-23"):
        assert (mod / f"{name}.json").exists(), name
    table = pd.read_parquet(out / "factor_table.parquet")
    assert set(table["system_tier"]) == {"box", "full"} and set(table["stat"]) == set(STATS)
    rapm = pd.read_parquet(out / "rapm_pooled.parquet")
    assert {"net_rapm", "net_lo", "net_hi", "poss_o", "low_info"} <= set(rapm.columns)


def test_per_season_rapm_tables_carry_bootstrap_intervals(run: Any) -> None:
    world, spy = run
    summary = json.loads((out_dir(world) / "phase3_summary.json").read_text())
    for season in ("2022-23", "2023-24"):
        table = pd.read_parquet(out_dir(world) / f"rapm_{season}.parquet")
        want = {"o_lo", "o_hi", "d_lo", "d_hi", "net_lo", "net_hi", "n_draws_present"}
        assert want <= set(table.columns), season
        assert table["net_lo"].notna().any()
        meta = json.loads((models_dir(world) / f"rapm_{season}.json").read_text())
        assert meta["B"] == 3  # the passed --B-rapm, not 0
        counts = summary["parts"]["rapm"]["draw_failures"][season]
        assert counts["n_players"] == len(table)
        assert counts["n_below_B"] == int((table["n_draws_present"] < 3).sum())
        assert counts["n_zero"] == int((table["n_draws_present"] == 0).sum())
    assert "pooled" in summary["parts"]["rapm"]["draw_failures"]
    # one bootstrap per training season plus the pooled fit
    assert spy.first_run["bootstrap_rapm"] == 3


def test_report_renders_per_season_intervals_and_draw_failures(run: Any) -> None:
    world, _ = run
    text = (world.root / "run" / "phase3.md").read_text()
    section = text[text.index("### 2022-23") : text.index("### 2023-24")]
    assert "net 95%" in section  # intervals in the per-season top/bottom tables
    assert "have fewer than B = 3 bootstrap draws" in section
    assert section.count("B = 3") == 1  # B is stated once
    assert "have none" in section or "has none" in section


def test_draw_failure_counts() -> None:
    table = pd.DataFrame({"n_draws_present": [3, 3, 2, 0, 1]})
    assert phase3.draw_failures(table, B=3) == {"n_players": 5, "n_below_B": 3, "n_zero": 1}


def _pooled_table(rows: list[tuple[float, float, float, float, int]]) -> pd.DataFrame:
    """(poss_o, poss_d, net_lo, net_hi, n_draws_present) per player."""
    return pd.DataFrame(
        [
            dict(player_id=i, poss_o=po, poss_d=pd_, net_lo=lo, net_hi=hi, n_draws_present=n)
            for i, (po, pd_, lo, hi, n) in enumerate(rows)
        ]
    )


def test_interval_width_sentence_gives_median_width_by_exposure_band() -> None:
    table = _pooled_table(
        [
            (100, 100, 0.0, 1.0, 100),  # < 500, width 1
            (300, 300, 0.0, 3.0, 100),  # < 500, width 3
            (1000, 1000, 0.0, 3.0, 100),  # 500-2k, width 3
            (1000, 1000, 0.0, 5.0, 100),  # 500-2k, width 5
            (5000, 5000, 0.0, 6.0, 90),  # 2k-10k, width 6, 10 draws missing
            (20000, 20000, 0.0, 2.0, 100),  # >= 10k, width 2
            (50, 50, np.nan, np.nan, 0),  # < 500, no draw at all
        ]
    )
    text = phase3.interval_width_sentence(table, B=100)
    assert "< 500: 2.00 (n 3)" in text  # NaN width is not in the median but is counted
    assert "500–2k: 4.00 (n 2)" in text
    assert "2k–10k: 6.00 (n 1)" in text
    assert "≥ 10k: 2.00" in text
    assert "2 players have fewer than B = 100 draws" in text and "1 has none" in text
    assert "spread of the shrunken estimate" in text
    assert "not uncertainty about the player's true effect" in text


def test_interval_width_sentence_handles_an_empty_band_and_no_failures() -> None:
    table = _pooled_table([(1000, 1000, 0.0, 2.0, 5), (20000, 20000, 0.0, 1.0, 5)])
    text = phase3.interval_width_sentence(table, B=5)
    assert "< 500: n/a (n 0)" in text
    assert "0 players have fewer than B = 5 draws" in text and "0 have none" in text


def test_rapm_verdict_names_the_clustered_se() -> None:
    val = pd.DataFrame(
        {
            "predictor": ["model", "B1", "B2"],
            "rmse": [10.0, 9.0, 9.5],
            "rmse_diff": [np.nan, 1.0, 0.5],
            "se_diff": [np.nan, 0.1, 0.1],
        }
    )
    assert "SE clustered by game" in phase3.rapm_verdict(val)
    assert "SE clustered by game" not in phase3.rapm_verdict(None)


def test_home_term_sentence_is_computed_from_the_season_terms() -> None:
    text = phase3.home_term_sentence({"2021-22": 1.0, "2022-23": 3.0, "2023-24": 2.0})
    assert "1.000 to 3.000" in text and "noisy" in text
    assert "no SE is computed" in text
    assert "2023-24 level and home terms" in text and "2.000" in text
    assert "SD" not in phase3.home_term_sentence({"2023-24": 2.0})  # one season: no spread


def test_skip_reason_note_flags_team_zero_games_as_complete_rotations() -> None:
    skipped = pd.DataFrame(
        {
            "season": ["2020-21", "2020-21", "2021-22", "2021-22"],
            "reason": [
                "event from team 0, expected 1 or 2",
                "event from team 0, expected 3 or 4",
                "no stint with 5 + 5 players",
                "rotation unavailable at source",
            ],
            "n_games": [1, 1, 4, 1],
        }
    )
    note = phase3.skip_reason_note(skipped)
    assert note is not None and "2 games" in note and "event from team 0" in note
    assert "complete rotations" in note and "Excess Timeout Turnover" in note
    assert phase3.skip_reason_note(skipped.iloc[2:]) is None


def test_undetermined_fts_total_counts_each_game_once() -> None:
    stints = pd.DataFrame(
        {
            "game_id": ["a", "a", "a", "b", "b"],
            "n_ft_undetermined": [2, 2, 2, 3, 3],
        }
    )
    assert phase3.undetermined_fts(stints) == 5


def test_report_has_stint_coverage_undetermined_fts_and_level_caption(run: Any) -> None:
    world, _ = run
    text = (world.root / "run" / "phase3.md").read_text()
    assert "games with stints / played games" in text
    assert "undetermined free throws" in text
    assert "games without stints" in text
    assert "prediction for a lineup whose player effects are all 0" in text
    assert "not the league offensive rating" in text
    assert "home terms are noisy" in text
    checks = pd.read_parquet(out_dir(world) / "stint_checks.parquet")
    assert (checks["n_ft_undetermined"].dropna() == 0).all()
    assert "spread of the shrunken estimate" in text
    assert "bootstrap draws" in text


CV_COLUMNS = [
    "stat", "system_tier", "lam", "mean_dev", "se_dev", "diff_vs_best", "se_diff_vs_best",
    "n_nonconverged", "n_excluded_unseen", "n_excluded_zero",
]  # fmt: skip


def test_factor_cv_parquet_holds_every_tier_and_stat_with_the_paired_columns(run: Any) -> None:
    world, _ = run
    cv = pd.read_parquet(out_dir(world) / "factor_cv.parquet")
    assert list(cv.columns) == CV_COLUMNS
    assert set(cv["stat"]) == set(STATS) and set(cv["system_tier"]) == {"box", "full"}
    for _, g in cv.groupby(["system_tier", "stat"]):
        assert len(g) == 11 and (g["lam"].diff().dropna() > 0).all()
        best = g.loc[g["mean_dev"].idxmin()]
        assert best["diff_vs_best"] == 0.0 and best["se_diff_vs_best"] == 0.0


def test_report_only_renders_the_cv_diagnostics_from_factor_cv_parquet(
    run: Any, tmp_path: Path
) -> None:
    world, _ = run
    out = tmp_path / "outputs"
    shutil.copytree(out_dir(world), out)
    hand = pd.concat(
        [
            cv_table(stat, [0.01, 0.0, 0.02, 0.5, 2.0], [0.05, 0.0, 0.05, 0.1, 0.1], tier=tier)
            for tier in ("box", "full")
            for stat in STATS
        ],
        ignore_index=True,
    )
    hand.to_parquet(out / "factor_cv.parquet", index=False)
    argv = world.argv("run", "--report-only")
    argv[argv.index("--outputs-dir") + 1] = str(out)
    report = tmp_path / "r.md"
    argv[argv.index("--report") + 1] = str(report)
    assert phase3.main(argv) == 0
    text = report.read_text()
    sentence = phase3.cv_sentence(phase3.cv_diagnostics(hand[hand["system_tier"] == "box"]))
    assert text.count(sentence) == 2  # once per tier, from the file alone
    assert "2 of 5" in text and "1000" in text
    assert "(median_j I_j / 2) × 10^k for k = −3, −2.5, …, 2" in text
    assert "0.999 to 0.0099" in text
    assert "λ grid.** λ grid" not in text
    assert "n_excluded_zero" in text and "infinite-negative effect" in text


def test_every_model_json_records_seed_tiers_commit_and_time(run: Any) -> None:
    world, _ = run
    files = sorted(models_dir(world).glob("*.json"))
    assert len(files) == 9  # 4 factor + 2 usage + 2 season + 1 pooled RAPM
    for path in files:
        meta = json.loads(path.read_text())
        assert meta["seed"] == 42, path.name
        assert meta["git_commit"] and isinstance(meta["git_commit"], str), path.name
        assert meta["tiers"], path.name
        assert meta["wall_seconds"] >= 0, path.name
        assert meta["train_seasons"], path.name


def test_factor_model_json_holds_the_fitted_terms(run: Any) -> None:
    world, _ = run
    meta = json.loads((models_dir(world) / "factors_box_pts.json").read_text())
    for key in ("alpha", "delta", "age2", "age_center", "age_scale", "beta", "lam", "lam_at_edge",
                "cv_nonconverged_at_best", "n_boot_failed", "pearson_phi", "n_excluded",
                "all_zero_players", "axis_columns", "B"):  # fmt: skip
        assert key in meta, key
    assert meta["B"] == 3 and meta["system_tier"] == "box"
    assert meta["train_seasons"][-1] == "2023-24"
    full = json.loads((models_dir(world) / "factors_full_pts.json").read_text())
    assert full["train_seasons"][0] == "2021-22" and "full" in " ".join(full["tiers"])


def test_no_heldout_row_reaches_any_fit(run: Any) -> None:
    _, spy = run
    assert set(spy.calls) == set(FIT_ENTRY_POINTS)
    for name, seasons in spy.seen.items():
        assert seasons and not (seasons & set(HELD)), (name, seasons)


def test_report_has_every_section_verdicts_and_fixed_text(run: Any) -> None:
    world, _ = run
    text = (world.root / "run" / "phase3.md").read_text()
    lines = text.splitlines()
    assert lines[0].startswith("# Phase 3 report")
    for part in ("factors", "usage", "rapm"):
        header = next(ln for ln in lines if ln.startswith(f"- Part {part}:"))
        assert "seed 42" in header and "git commit" in header and "wall time" in header
    for heading in ("## 1. System factors", "## 2. System factors (full-tier",
                    "## 3. Usage curve", "## 4. RAPM", "## 5. Method notes"):  # fmt: skip
        assert heading in text, heading
    verdict = next(ln for ln in lines if ln.startswith("The model "))
    assert "B1" in verdict and "B2" in verdict and "ablation" in verdict
    assert "SEs are clustered by player: a player's stats and seasons are correlated." in text
    assert "optimistic" not in text
    assert "Across bases the slope at the median usage ranges from" in text
    assert "endogen" in text and "k is fitted once over" in text
    assert "Bootstrap intervals are percentile intervals of the shrunken estimator" in text
    assert "three_contest_share" in text and "covariance drift" in text.lower()
    assert "2025-26" in text and "pending data" in text  # no stints for 2025-26
    assert "Tiers:" in text
    assert "stints use the latest training season's level and home terms" in text
    assert "A verdict says 'ties' when the mean paired difference is within 1.96 SE" in text
    assert "age–period–cohort" in text and "a₂" in text
    assert "nats" not in text
    assert "mean Poisson deviance per unit" in verdict
    assert any(ln.startswith("The usage curve ") for ln in lines)


def test_report_only_is_byte_identical_and_fits_nothing(
    run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = run
    first = (world.root / "run" / "phase3.md").read_bytes()

    def boom(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("a fit ran during --report-only")

    for name in FIT_ENTRY_POINTS:
        monkeypatch.setattr(phase3, name, boom)
    argv = world.argv("run", "--report-only")
    again = world.root / "again.md"
    argv[argv.index("--report") + 1] = str(again)
    assert phase3.main(argv) == 0
    assert again.read_bytes() == first
    assert phase3.main(argv) == 0
    assert again.read_bytes() == first


def test_rapm_validation_is_pending_without_2024_25_stints(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = run
    proc = tmp_path / "proc"
    for season in ("2022-23", "2023-24"):
        write_stints(world.stints[season], proc, season)
    argv = world.argv("pending", "--parts", "rapm")
    argv[argv.index("--processed-dir") + 1] = str(proc)
    assert phase3.main(argv) == 0
    out = out_dir(world, "pending")
    assert not (out / "rapm_validation.parquet").exists()
    text = (world.root / "pending" / "phase3.md").read_text()
    section = text.split("## 4. RAPM")[1]
    assert "pending data" in section.split("\n\n")[1] or "pending data" in section[:600]
    assert "2024-25" in section
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    assert checks.loc["2024-25", "status"] == "pending data"
    assert checks.loc["2023-24", "n_points_mismatch"] == 0


def test_stint_checks_record_mismatches_and_possession_distribution(run: Any) -> None:
    world, _ = run
    checks = pd.read_parquet(out_dir(world) / "stint_checks.parquet").set_index("season")
    assert checks.loc["2023-24", "n_points_mismatch"] == 0
    assert checks.loc["2025-26", "status"] == "pending data"
    for col in ("poss_diff_mean", "poss_abs_diff_median", "poss_abs_diff_p95"):
        assert col in checks.columns
    assert checks.loc["2023-24", "poss_abs_diff_median"] == pytest.approx(0.0, abs=1e-9)


def test_cli_rejects_unknown_parts_and_stats() -> None:
    with pytest.raises(SystemExit):
        phase3.main(["--parts", "factors,nonsense"])
    with pytest.raises(SystemExit):
        phase3.main(["--stats", "fga,bogus"])


def test_cli_bad_subset_error_names_the_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        phase3.main(["--parts", "factors,nonsense"])
    assert "--parts must be a non-empty subset" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        phase3.main(["--stats", "fga,bogus"])
    assert "--stats must be a non-empty subset" in capsys.readouterr().err


def test_report_only_without_outputs_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        phase3.main(["--report-only", "--outputs-dir", str(tmp_path), "--models-dir", str(tmp_path),
                     "--report", str(tmp_path / "r.md")])  # fmt: skip


# ---------------------------------------------------------------- fix round 1


@pytest.mark.parametrize(
    ("diff", "se", "word"),
    [(0.01, 0.2, "ties"), (0.5, 0.1, "beats"), (-0.5, 0.1, "**loses to")],
)
def test_verdict_clause_applies_the_tie_rule(diff: float, se: float, word: str) -> None:
    assert phase3.verdict_clause(diff, se, "B1", "units").startswith(word)


def test_factor_verdict_uses_the_deviance_label_not_nats() -> None:
    line = phase3.factor_verdict(pooled({"B1": 0.02, "B2": 0.01, "ablation": 0.004}))
    assert "mean Poisson deviance per unit" in line and "nats" not in line


def test_factor_verdict_says_ties_and_the_ablation_sentence_fires_on_a_tie() -> None:
    line = phase3.factor_verdict(pooled({"B1": 0.02, "B2": 0.0001, "ablation": 0.0001}))
    assert "ties B2" in line and "ties the no-system ablation" in line
    assert "ties or beats the model" in line


def test_factor_verdict_without_a_pooled_row_raises_a_clear_error() -> None:
    frame = pooled({"B1": 0.02, "B2": 0.01, "ablation": 0.004})
    with pytest.raises(ValueError, match="pooled"):
        phase3.factor_verdict(frame[frame["stat"] != "pooled"])


def test_usage_verdict_is_a_plain_first_line_with_the_tie_rule() -> None:
    def val(diff: float, se: float) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "model": ["usage_curve", "carry_over", "difference"],
                "rmse": [0.02, 0.03, diff],
                "n": [9, 9, 9],
                "se": [np.nan, np.nan, se],
            }  # fmt: skip
        )

    assert "beats carry-over" in phase3.usage_verdict(val(0.01, 0.002))
    assert "ties carry-over" in phase3.usage_verdict(val(0.001, 0.002))
    assert "loses to carry-over" in phase3.usage_verdict(val(-0.01, 0.002))


def test_rapm_verdict_ties_and_pending_wording() -> None:
    val = pd.DataFrame(
        {
            "predictor": ["model", "B1", "B2"],
            "rmse": [10.0, 10.0, 9.0],
            "rmse_diff": [np.nan, 0.01, 0.5],
            "se_diff": [np.nan, 0.2, 0.1],
        }  # fmt: skip
    )
    line = phase3.rapm_verdict(val)
    assert "ties B1" in line and "beats B2" in line
    assert phase3.TARGETS[0] in phase3.rapm_verdict(None)
    assert "pending data (partial: 60/120 games)" in phase3.rapm_verdict(
        None, "partial: 60/120 games"
    )


def test_partial_rotation_season_is_neither_built_nor_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    con = _store_with_fixture(tmp_path)
    con.execute(
        "INSERT INTO raw_leaguegamelog__t SELECT * REPLACE ('0022300001' AS game_id) "
        "FROM raw_leaguegamelog__t"
    )
    writes: list[str] = []
    monkeypatch.setattr(phase3, "write_stints", lambda *a, **k: writes.append("w"))
    got = phase3.load_season_stints(con, tmp_path / "proc", "2023-24")
    assert got.status == "partial" and got.stints is None
    assert (got.n_games, got.n_log_games) == (1, 2)
    assert writes == [] and not (tmp_path / "proc").exists()


def test_cached_file_with_fewer_games_than_the_log_is_partial(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    proc = tmp_path / "proc"
    phase3.load_season_stints(con, proc, "2023-24")
    con.execute(
        "INSERT INTO raw_leaguegamelog__t SELECT * REPLACE ('0022300001' AS game_id) "
        "FROM raw_leaguegamelog__t"
    )
    got = phase3.load_season_stints(con, proc, "2023-24")
    assert got.status == "partial" and got.stints is None
    carried = phase3.load_season_stints(con, proc, "2023-24", recorded_skipped=1)
    assert carried.status == "cached" and carried.stints is not None


def test_rebuild_stints_overwrites_the_cached_file(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    proc = tmp_path / "proc"
    built = phase3.load_season_stints(con, proc, "2023-24")
    path = proc / "derived" / "stints" / "season=2023-24" / "data.parquet"
    assert built.stints is not None
    built.stints.head(2).to_parquet(path, index=False)
    assert len(pd.read_parquet(path)) == 2
    again = phase3.load_season_stints(con, proc, "2023-24", rebuild=True)
    assert again.status == "built"
    assert len(pd.read_parquet(path)) == len(built.stints)


def rapm_cli(world: Any, name: str, processed: Path, *extra: str) -> tuple[Path, Path]:
    argv = world.argv(name, "--parts", "rapm", *extra)
    argv[argv.index("--processed-dir") + 1] = str(processed)
    assert phase3.main(argv) == 0
    return out_dir(world, name), world.root / name / "phase3.md"


PARTIAL_SEASONS = ("2023-24", "2024-25")


def _write_partial_cache(world: Any, proc: Path) -> None:
    """2022-23 cached complete; 2023-24 and 2024-25 cached with 60 of their 120 games."""
    write_stints(world.stints["2022-23"], proc, "2022-23")
    for season in PARTIAL_SEASONS:
        frame = world.stints[season]
        ids = sorted(frame["game_id"].unique())[:60]
        write_stints(frame[frame["game_id"].isin(ids)], proc, season)


def _with_processed(world: Any, name: str, processed: Path, *extra: str) -> list[str]:
    argv = world.argv(name, "--parts", "rapm", *extra)
    argv[argv.index("--processed-dir") + 1] = str(processed)
    return argv


def _write_skip_record(outputs: Path) -> None:
    """An existing stint_skipped.parquet with no rows, as a run with no skipped games writes."""
    outputs.mkdir(parents=True)
    pd.DataFrame({"season": [], "reason": [], "n_games": []}).to_parquet(
        outputs / "stint_skipped.parquet", index=False
    )


def test_partial_cache_without_skip_record_raises_naming_seasons_before_any_write(
    run: Any, tmp_path: Path
) -> None:
    world, _ = run
    proc = tmp_path / "proc"
    _write_partial_cache(world, proc)
    argv = _with_processed(world, "norecord", proc)
    with pytest.raises(ValueError) as err:
        phase3.main(argv)
    msg = str(err.value)
    for season in PARTIAL_SEASONS:
        assert season in msg
    assert "2022-23" not in msg
    assert str(out_dir(world, "norecord") / "stint_skipped.parquet") in msg
    assert "--rebuild-stints" in msg
    # the error comes after the loop but before any file is written to the outputs or models
    assert not out_dir(world, "norecord").exists() or not any(out_dir(world, "norecord").iterdir())
    models = models_dir(world, "norecord")
    assert not models.exists() or not any(models.iterdir())


def test_partial_cache_with_skip_record_runs_and_reports_partial(run: Any, tmp_path: Path) -> None:
    world, _ = run
    proc = tmp_path / "proc"
    _write_partial_cache(world, proc)
    _write_skip_record(out_dir(world, "withrecord"))
    out, _ = rapm_cli(world, "withrecord", proc)
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    assert list(checks.loc[list(PARTIAL_SEASONS), "status"]) == ["partial", "partial"]


def test_rebuild_stints_into_a_new_outputs_folder_runs_on_a_partial_cache(
    run: Any, tmp_path: Path
) -> None:
    world, _ = run
    proc = tmp_path / "proc"
    _write_partial_cache(world, proc)
    out, _ = rapm_cli(world, "rebuild_new", proc, "--rebuild-stints")
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    # the world's database has no rotation rows, so the rebuild finds the seasons pending
    assert list(checks.loc[list(PARTIAL_SEASONS), "status"]) == ["pending data", "pending data"]


def test_partial_season_from_missing_rotation_is_reported_partial_not_an_error(
    tmp_path: Path,
) -> None:
    con = _store_with_fixture(tmp_path)
    con.execute(
        "INSERT INTO raw_leaguegamelog__t SELECT * REPLACE ('0022300001' AS game_id) "
        "FROM raw_leaguegamelog__t"
    )  # the log has two played games, rotation rows exist for one: no cache file, no record
    out, models = tmp_path / "out", tmp_path / "models"
    out.mkdir()
    models.mkdir()
    summary = phase3.run_rapm(
        con,
        coef=0.44,
        processed_dir=tmp_path / "proc",
        seed=42,
        B=3,
        outputs_dir=out,
        models_dir=models,
        commit="test",
    )
    assert summary["partial_seasons"] == {"2023-24": [1, 2]}
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    assert checks.loc["2023-24", "status"] == "partial"


def test_rebuild_over_a_cache_file_with_missing_rotation_is_partial_not_an_error(
    tmp_path: Path,
) -> None:
    con = _store_with_fixture(tmp_path)
    proc = tmp_path / "proc"
    phase3.load_season_stints(con, proc, "2023-24")  # a complete cache file, no skip record
    con.execute(
        "INSERT INTO raw_leaguegamelog__t SELECT * REPLACE ('0022300001' AS game_id) "
        "FROM raw_leaguegamelog__t"
    )  # rotation now covers one of two played games while the cache file still exists
    out, models = tmp_path / "out", tmp_path / "models"
    out.mkdir()
    models.mkdir()
    summary = phase3.run_rapm(
        con,
        coef=0.44,
        processed_dir=proc,
        seed=42,
        B=3,
        outputs_dir=out,
        models_dir=models,
        commit="test",
        rebuild=True,
    )
    assert summary["partial_seasons"] == {"2023-24": [1, 2]}


def test_partial_cached_seasons_are_not_fitted_and_validation_is_pending(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = run
    proc = tmp_path / "proc"
    _write_partial_cache(world, proc)
    _write_skip_record(out_dir(world, "partial"))
    fitted: list[set[str]] = []
    real_fit = phase3.fit_rapm
    monkeypatch.setattr(
        phase3, "fit_rapm", lambda st, **k: (fitted.append(set(st["season"])), real_fit(st, **k))[1]
    )
    writes: list[str] = []
    monkeypatch.setattr(phase3, "write_stints", lambda *a, **k: writes.append("w"))
    out, report = rapm_cli(world, "partial", proc)
    assert fitted and all(s == {"2022-23"} for s in fitted)
    assert writes == [] and not (out / "rapm_validation.parquet").exists()
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    assert checks.loc["2023-24", "status"] == "partial"
    assert checks.loc["2024-25", "n_covered_games"] == 60
    assert checks.loc["2024-25", "n_log_games"] == 120
    text = report.read_text()
    assert "pending data (partial: 60/120 games)" in text
    assert "60/120" in text.split("### Stint checks")[1]


def test_skipped_rows_are_carried_forward_for_cached_seasons(run: Any, tmp_path: Path) -> None:
    world, _ = run
    proc = tmp_path / "proc"
    for season in ("2022-23", "2024-25"):
        write_stints(world.stints[season], proc, season)
    ids = sorted(world.stints["2023-24"]["game_id"].unique())[3:]
    write_stints(world.stints["2023-24"][lambda f: f["game_id"].isin(ids)], proc, "2023-24")
    out = out_dir(world, "carry")
    out.mkdir(parents=True)
    pd.DataFrame({"season": ["2023-24"], "reason": ["no valid stint"], "n_games": [3]}).to_parquet(
        out / "stint_skipped.parquet"
    )
    rapm_cli(world, "carry", proc)
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    assert checks.loc["2023-24", "status"] == "cached"
    assert checks.loc["2023-24", "n_skipped_games"] == 3
    # a cached season with no record in an existing skip file had none skipped: 0, not n/a
    assert checks.loc["2022-23", "n_skipped_games"] == 0
    kept = pd.read_parquet(out / "stint_skipped.parquet")
    assert kept.to_dict("records") == [
        {"season": "2023-24", "reason": "no valid stint", "n_games": 3}
    ]


def test_rebuild_stints_flag_ignores_the_cache(run: Any) -> None:
    world, _ = run
    out, _ = rapm_cli(world, "rebuild", world.processed, "--rebuild-stints")
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    # the world's DB has no rotation tables, so a rebuild finds nothing despite cached files
    assert (checks["status"] == "pending data").all()


def test_a_later_part_run_keeps_the_other_parts_provenance(
    run: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = run
    monkeypatch.setattr(phase3, "git_commit", lambda: "aaa111")
    assert phase3.main(world.argv("prov", "--parts", "factors")) == 0
    monkeypatch.setattr(phase3, "git_commit", lambda: "bbb222")
    argv = world.argv("prov", "--parts", "usage", "--seed", "7")
    assert phase3.main(argv) == 0
    summary = json.loads((out_dir(world, "prov") / "phase3_summary.json").read_text())
    assert (summary["parts"]["factors"]["seed"], summary["parts"]["factors"]["git_commit"]) == (
        42,
        "aaa111",
    )
    assert (summary["parts"]["usage"]["seed"], summary["parts"]["usage"]["git_commit"]) == (
        7,
        "bbb222",
    )
    text = (world.root / "prov" / "phase3.md").read_text()
    assert "aaa111" in text and "bbb222" in text


def test_the_sensitivity_tier_skips_the_ablation_fit(run: Any) -> None:
    _, spy = run
    assert spy.first_run["fit_ablation"] == len(STATS)  # main tier only


# ---------------------------------------------------------------- rotation unavailable at source


def _add_log_game(con: duckdb.DuckDBPyConnection, game_id: str) -> None:
    con.execute(
        "INSERT INTO raw_leaguegamelog__t SELECT * REPLACE (? AS game_id) "
        "FROM raw_leaguegamelog__t WHERE game_id = '0022300623'",
        [game_id],
    )


def test_a_listed_missing_rotation_game_leaves_the_season_complete(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    _add_log_game(con, "0022300001")  # a played game with no rotation rows
    got = phase3.load_season_stints(con, tmp_path / "proc", "2023-24", unavailable={"0022300001"})
    assert got.status == "built" and got.stints is not None
    assert (got.n_games, got.n_log_games, got.coverage) == (1, 1, 1.0)
    assert (got.n_unavailable, got.n_unavailable_ignored) == (1, 0)


def test_the_same_season_without_the_listing_is_partial(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    _add_log_game(con, "0022300001")
    got = phase3.load_season_stints(con, tmp_path / "proc", "2023-24")
    assert got.status == "partial" and (got.n_games, got.n_log_games) == (1, 2)
    assert got.n_unavailable == 0


def test_a_listed_game_outside_the_played_log_is_ignored_and_counted(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    got = phase3.load_season_stints(con, tmp_path / "proc", "2023-24", unavailable={"0029999999"})
    assert got.status == "built" and (got.n_games, got.n_log_games) == (1, 1)
    assert (got.n_unavailable, got.n_unavailable_ignored) == (0, 1)


def test_cached_season_with_a_listed_game_is_complete(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    proc = tmp_path / "proc"
    phase3.load_season_stints(con, proc, "2023-24")
    _add_log_game(con, "0022300001")
    got = phase3.load_season_stints(con, proc, "2023-24", unavailable={"0022300001"})
    assert got.status == "cached" and (got.n_games, got.n_log_games) == (1, 1)


def _write_unavailable(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


def test_rotation_unavailable_csv_loads_and_a_missing_file_is_empty(tmp_path: Path) -> None:
    path = _write_unavailable(
        tmp_path / "u.csv",
        "season,game_id,evidence\n2010-11,0021000384,empty GameRotation\n",
    )
    frame = phase3.load_rotation_unavailable(path)
    assert frame.to_dict("records") == [
        {"season": "2010-11", "game_id": "0021000384", "evidence": "empty GameRotation"}
    ]
    assert phase3.load_rotation_unavailable(tmp_path / "absent.csv").empty


@pytest.mark.parametrize(
    "text, match",
    [
        ("season,game_id\n2010-11,0021000384\n", "columns"),
        ("season,game_id,evidence\n2010,0021000384,x\n", "season"),
        ("season,game_id,evidence\n2010-12,0021000384,x\n", "season"),
        ("season,game_id,evidence\n2023-99,0021000384,x\n", "season"),
        ('season,game_id,evidence\n"2023-24\n",0021000384,x\n', "season"),
        ("season,game_id,evidence\n2010-11,21000384,x\n", "game_id"),
        ("season,game_id,evidence\n2010-11,00210003x4,x\n", "game_id"),
        ("season,game_id,evidence\n2010-11,0021000384,  \n", "evidence"),
    ],
)
def test_malformed_rotation_unavailable_csv_raises(tmp_path: Path, text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        phase3.load_rotation_unavailable(_write_unavailable(tmp_path / "u.csv", text))


def test_cli_reports_the_exclusion_and_the_skipped_reason(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = run
    proc = tmp_path / "proc"
    for season in ("2022-23", "2024-25"):
        write_stints(world.stints[season], proc, season)
    ids = sorted(world.stints["2023-24"]["game_id"].unique())
    write_stints(world.stints["2023-24"][lambda f: f["game_id"] != ids[0]], proc, "2023-24")
    # the synthetic ids are not 10 characters, so bypass the file validation (tested above)
    listing = pd.DataFrame(
        {
            "season": ["2023-24", "2024-25"],
            "game_id": [ids[0], ids[0]],  # the second is not a played game of 2024-25
            "evidence": ["empty at source", "typo"],
        }
    )
    monkeypatch.setattr(phase3, "load_rotation_unavailable", lambda path: listing)
    out, report = rapm_cli(world, "unavail", proc, "--rotation-unavailable", "unused.csv")
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    assert checks.loc["2023-24", "status"] == "cached"
    assert checks.loc["2023-24", "n_unavailable"] == 1
    skipped = pd.read_parquet(out / "stint_skipped.parquet")
    assert (skipped["reason"] == "rotation unavailable at source").sum() == 1
    text = report.read_text()
    n = len(ids) - 1
    assert f"{n}/{n} (100.0%; 1 unavailable at source)" in text
    assert "rotation unavailable at source" in text.split("Skipped games by reason")[1]
    assert f"2023-24 {ids[0]}: empty at source" in text  # m2: the evidence text is shown
    assert f"1 listing ignored (not a played game this season): {ids[0]}" in text  # m1


def _unavailable_setup(world: Any, proc: Path) -> list[str]:
    for season in ("2022-23", "2024-25"):
        write_stints(world.stints[season], proc, season)
    ids = sorted(world.stints["2023-24"]["game_id"].unique())
    write_stints(world.stints["2023-24"][lambda f: f["game_id"] != ids[0]], proc, "2023-24")
    return list(ids)


def test_a_rerun_into_the_same_outputs_dir_does_not_double_count_unavailable_games(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = run
    proc = tmp_path / "proc"
    ids = _unavailable_setup(world, proc)
    listing = pd.DataFrame({"season": ["2023-24"], "game_id": [ids[0]], "evidence": ["x"]})
    monkeypatch.setattr(phase3, "load_rotation_unavailable", lambda path: listing)
    for _ in range(2):
        out, _ = rapm_cli(world, "rerun", proc)
        skipped = pd.read_parquet(out / "stint_skipped.parquet")
        row = skipped[skipped["reason"] == phase3.UNAVAILABLE_REASON]
        assert list(row["n_games"]) == [1]
        checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
        assert checks.loc["2023-24", "status"] == "cached"
    empty = phase3._empty_unavailable()
    monkeypatch.setattr(phase3, "load_rotation_unavailable", lambda path: empty)
    out, _ = rapm_cli(world, "rerun", proc)
    checks = pd.read_parquet(out / "stint_checks.parquet").set_index("season")
    assert checks.loc["2023-24", "status"] == "partial"
    skipped = pd.read_parquet(out / "stint_skipped.parquet")
    assert (skipped["reason"] != phase3.UNAVAILABLE_REASON).all()


def test_a_malformed_listing_fails_before_any_fit(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = run
    bad = _write_unavailable(tmp_path / "bad.csv", "season,game_id\n2010-11,0021000384\n")
    fitted: list[str] = []
    for name in FIT_ENTRY_POINTS:
        monkeypatch.setattr(phase3, name, lambda *a, _n=name, **k: fitted.append(_n))
    with pytest.raises(ValueError, match="columns"):
        phase3.main(world.argv("badlist", "--rotation-unavailable", str(bad)))
    assert fitted == []


def test_the_cli_hands_its_rotation_unavailable_path_to_the_loader(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    world, _ = run
    seen: list[Path] = []

    def loader(path: Path) -> pd.DataFrame:
        seen.append(path)
        return phase3._empty_unavailable()

    monkeypatch.setattr(phase3, "load_rotation_unavailable", loader)
    target = tmp_path / "chosen.csv"
    rapm_cli(world, "pathflag", world.processed, "--rotation-unavailable", str(target))
    assert seen == [target]


def test_a_listed_game_that_has_rotation_rows_raises(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)  # game 0022300623 is played and has rotation rows
    with pytest.raises(ValueError, match="0022300623"):
        phase3.load_season_stints(con, tmp_path / "proc", "2023-24", unavailable={"0022300623"})


# ---------------------------------------------------------------- T15: clustered SEs, honesty


def val_rows(
    stat: str, label: str, diffs: dict[str, tuple[float, float]], rmse: dict[str, float]
) -> list[dict[str, Any]]:
    """Validation rows for one stat and target: diffs[name] = (diff, SE), rmse by predictor."""
    rows = [
        dict(
            stat=stat,
            target_season=label,
            predictor="model",
            dev_diff_vs_model=np.nan,
            se_dev_diff=np.nan,
            rmse=rmse["model"],
        )  # fmt: skip
    ]
    for name, (diff, se) in diffs.items():
        rows.append(
            dict(
                stat=stat,
                target_season=label,
                predictor=name,
                dev_diff_vs_model=diff,
                se_dev_diff=se,
                rmse=rmse[name],
            )  # fmt: skip
        )
    return rows


FLAT = {"model": 1.0, "B1": 1.0, "B2": 1.0, "ablation": 1.0}


def test_factor_verdict_counts_stats_that_win_on_their_own_and_same_sign() -> None:
    rows = []
    # B1 z = 3, 1, -0.5: one stat beats it alone, two share the model's sign.
    # The ablation z is the mirror image, so the pooled ablation row loses.
    for k, (d1, da) in enumerate([(3.0, -3.0), (1.0, -1.0), (-0.5, 0.5)]):
        diffs = {"B1": (d1, 1.0), "B2": (1.0, 1.0), "ablation": (da, 1.0)}
        rows += val_rows(f"s{k}", "both", diffs, FLAT)
    pooled_diffs = {"B1": (1.0, 0.1), "B2": (1.0, 0.1), "ablation": (-1.0, 0.1)}
    rows += val_rows("pooled", "both", pooled_diffs, FLAT)
    line = phase3.factor_verdict(pd.DataFrame(rows))
    beat = "(beats it on its own, clustered |z| ≥ 1.96, for 1 of 3 stats; same sign for 2 of 3)"
    lose = "(loses to it on its own, clustered |z| ≥ 1.96, for 1 of 3 stats; same sign for 2 of 3)"
    assert beat in line
    assert lose in line


def test_tie_rule_uses_the_stored_clustered_se() -> None:
    frame = pooled({"B1": 0.05, "B2": 0.05, "ablation": -0.05}, se=0.05)
    line = phase3.factor_verdict(frame)
    assert "ties B1" in line and "ties the no-system ablation" in line


def _rmse_frame(
    model: dict[str, float],
    b1: dict[str, float],
    b2: dict[str, float],
    ablation: dict[str, float] | None = None,
) -> Any:
    rows = []
    for stat in model:
        diffs = {"B1": (1.0, 1.0), "B2": (1.0, 1.0), "ablation": (1.0, 1.0)}
        abl = model[stat] if ablation is None else ablation[stat]  # default: equal, not lower
        rmse = {"model": model[stat], "B1": b1[stat], "B2": b2[stat], "ablation": abl}
        rows += val_rows(stat, "both", diffs, rmse)
    return pd.DataFrame(rows)


def test_rmse_sentence_names_every_stat_worse_than_a_baseline() -> None:
    frame = _rmse_frame(
        {"a": 1.0, "b": 2.0, "c": 3.0},
        {"a": 0.9, "b": 3.0, "c": 4.0},
        {"a": 2.0, "b": 1.0, "c": 4.0},
    )
    assert phase3.rmse_sentence(frame) == (
        "On RMSE the model is worse than B1 for a and worse than B2 for b. "
        "The no-system ablation has a lower RMSE than the model for no stat."
    )


def test_rmse_sentence_names_the_stats_where_the_ablation_has_lower_rmse() -> None:
    frame = _rmse_frame(
        {"a": 1.0, "b": 2.0, "c": 3.0},
        {"a": 2.0, "b": 3.0, "c": 4.0},
        {"a": 2.0, "b": 3.0, "c": 4.0},
        ablation={"a": 0.9, "b": 2.0, "c": 2.5},
    )
    assert phase3.rmse_sentence(frame) == (
        "On RMSE the model is not worse than B1 or B2 for any stat. "
        "The no-system ablation has a lower RMSE than the model for a, c."
    )


def test_rmse_sentence_when_nothing_is_worse() -> None:
    frame = _rmse_frame({"a": 1.0}, {"a": 2.0}, {"a": 1.0})
    assert phase3.rmse_sentence(frame) == (
        "On RMSE the model is not worse than B1 or B2 for any stat. "
        "The no-system ablation has a lower RMSE than the model for no stat."
    )


def test_target_line_gives_a_verdict_and_signed_z_per_target() -> None:
    rows = []
    rows += val_rows(
        "pooled", "2024-25", {"B1": (0.112, 0.1), "B2": (1.0, 0.1), "ablation": (-0.134, 0.1)}, FLAT
    )
    rows += val_rows(
        "pooled", "2025-26", {"B1": (0.5, 0.1), "B2": (0.1, 0.1), "ablation": (-0.5, 0.1)}, FLAT
    )
    rows += val_rows("pooled", "both", {"B1": (0.3, 0.1)}, FLAT)
    line = phase3.target_verdict_line(pd.DataFrame(rows))
    assert line == (
        "2024-25 alone: ties B1 (z 1.12), beats B2 (z 10.00), ties the no-system ablation "
        "(z -1.34); 2025-26 alone: beats B1 (z 5.00), ties B2 (z 1.00), loses to the "
        "no-system ablation (z -5.00)."
    )


def test_target_line_ties_a_zero_difference_without_a_usable_se() -> None:
    nan = float("nan")
    diffs = {"B1": (0.0, nan), "B2": (0.0, nan), "ablation": (0.0, nan)}
    line = phase3.target_verdict_line(pd.DataFrame(val_rows("pooled", "2024-25", diffs, FLAT)))
    assert line == (
        "2024-25 alone: ties B1 (z n/a), ties B2 (z n/a), ties the no-system ablation (z n/a)."
    )


def _gain_units(
    shift_b1: float, shift_b2: float, n: int = 400, seed: int = 0, model_gain: float = 0.0
) -> pd.DataFrame:
    """One unit per player; B1 - ablation = shift_b1 + noise, B2 - ablation = shift_b2 + noise."""
    rng = np.random.default_rng(seed)
    ablation = rng.gamma(2.0, 2.0, size=n) + 1.0
    dev_b1 = ablation + shift_b1 + rng.normal(0, 0.2, n)
    dev_b2 = ablation + shift_b2 + rng.normal(0, 0.2, n)
    return pd.DataFrame(
        {
            "stat": "pts",
            "target_season": "2024-25",
            "player_id": np.arange(n),
            "team_id": 1,
            "dev_model": ablation - model_gain + 0.2 * (-1.0) ** np.arange(n),  # mean-zero noise
            "dev_b1": dev_b1,
            "dev_b2": dev_b2,
            "dev_ablation": ablation,
        }
    )


def test_gain_source_sentence_when_the_ablation_beats_both_baselines() -> None:
    text = phase3.gain_source_sentence(_gain_units(1.0, 1.0))
    assert text.startswith("The no-system ablation alone beats B1 by ")
    assert "and beats B2 by" in text and "clustered z" in text
    assert "player, season and age structure, not the style terms" in text
    assert "ties the ablation" in text  # the model does not beat the ablation


def test_gain_source_sentence_when_the_model_beats_the_ablation() -> None:
    text = phase3.gain_source_sentence(_gain_units(1.0, 1.0, model_gain=1.0))
    assert "not the style terms" not in text
    assert "the style terms add " in text and "over the ablation." in text
    assert "beats the ablation by" in text and "clustered z" in text


def test_gain_source_sentence_when_the_model_loses_to_the_ablation() -> None:
    text = phase3.gain_source_sentence(_gain_units(1.0, 1.0, model_gain=-1.0))
    assert "loses to the ablation" in text and "not the style terms" in text


def test_gain_source_sentence_zero_difference_without_se_ties() -> None:
    same = pd.DataFrame(
        {"player_id": [1, 2], "dev_model": 1.0, "dev_b1": 1.0, "dev_b2": 1.0, "dev_ablation": 1.0}
    )
    text = phase3.gain_source_sentence(same)
    assert "ties B1" in text and "ties B2" in text and "loses" not in text


def test_gain_source_sentence_when_the_ablation_only_ties() -> None:
    text = phase3.gain_source_sentence(_gain_units(0.0, 0.0))
    assert "ties B1" in text and "ties B2" in text
    assert "not the style terms" not in text
    assert "does not beat both baselines" in text


def test_gain_source_sentence_when_the_ablation_loses() -> None:
    text = phase3.gain_source_sentence(_gain_units(-1.0, -1.0))
    assert "loses to B1" in text and "loses to B2" in text
    assert "does not beat both baselines" in text


def test_ablation_gain_is_the_player_clustered_paired_difference() -> None:
    rng = np.random.default_rng(1)
    n_players, per = 40, 10
    player = np.repeat(np.arange(n_players), per)
    offset = rng.normal(0, 1.0, n_players)[player]  # shared within a player: correlated units
    ablation = rng.gamma(2.0, 2.0, n_players * per)
    units = pd.DataFrame(
        {
            "stat": "pts",
            "player_id": player,
            "dev_b1": ablation + 0.3 + offset,
            "dev_b2": ablation,
            "dev_ablation": ablation,
        }
    )
    diff, se, z = phase3.ablation_gain(units, "dev_b1")
    assert diff == pytest.approx(float((units["dev_b1"] - units["dev_ablation"]).mean()))
    d = (units["dev_b1"] - units["dev_ablation"]).to_numpy()
    per_player = pd.Series(d - d.mean()).groupby(player).sum().to_numpy()
    g = n_players
    assert se == pytest.approx(np.sqrt(g / (g - 1) * np.sum(per_player**2)) / len(d))
    assert z == pytest.approx(diff / se)
    iid = phase3.ablation_gain(units.assign(player_id=np.arange(len(units))), "dev_b1")[2]
    assert abs(z) < abs(iid)  # clustering widens the SE when a player's units move together


def test_usage_basis_sentence_ties_each_basis_to_the_chosen_one() -> None:
    cv = {"linear": 1.0010e-3, "quadratic": 1.0004e-3, "spline": 1.0000e-3}
    se = {"linear": 1.0e-7, "quadratic": 4.0e-7, "spline": 0.0}
    text = phase3.usage_basis_sentence(cv, se, "spline")
    assert "linear" in text and "z 10.0" in text and "not tied" in text
    assert "quadratic" in text and "z 1.0" in text and "tied" in text
    assert "spline" in text and "chosen" in text
    tied = phase3.usage_basis_sentence({**cv, "linear": 1.0000008e-3}, se, "spline")
    assert "not tied" not in tied and "the three bases are tied" in tied


def test_usage_basis_sentence_without_a_usable_se() -> None:
    text = phase3.usage_basis_sentence(
        {"linear": 2.0, "quadratic": 1.0, "spline": 1.0},
        {"linear": 0.0, "quadratic": float("nan"), "spline": 0.0},
        "spline",
    )
    assert "z n/a" in text


def test_usage_band_zero_sentence_lists_the_deciles_whose_band_includes_zero() -> None:
    grid = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    quantiles = [0.1, 0.3, 0.5, 0.7, 0.9]
    g_lo = np.array([-0.02, 0.0, -0.02, -0.01, -0.03])
    g_hi = np.array([-0.01, 0.0, -0.01, 0.02, 0.01])
    text = phase3.usage_band_zero_sentence(quantiles, grid, g_lo, g_hi, anchor=0.2)
    # 30% is the anchor (g = 0 by construction); 10% and 50% exclude 0; 70% and 90% include it.
    assert "70%, 90%" in text and "50%, 70%" not in text
    assert "10%" not in text and "30%" not in text and "50%" not in text
    none = phase3.usage_band_zero_sentence(quantiles, grid, g_lo - 1, g_hi - 1, anchor=0.3)
    assert "at no decile" in none


def _agree(o: list[float], d: list[float]) -> Any:
    rows = [
        dict(stat=f"o{i}", side="O", n_units=10, r=r, sd_box=1.0, sd_full=1.0)
        for i, r in enumerate(o)
    ]
    rows += [
        dict(stat=f"d{i}", side="D", n_units=10, r=r, sd_box=1.0, sd_full=1.0)
        for i, r in enumerate(d)
    ]
    return pd.DataFrame(rows)


def test_tier_agreement_sentence_claims_only_what_the_thresholds_support() -> None:
    both = phase3.tier_agreement_sentence(_agree([0.03, 0.46], [0.62, 0.92]))
    assert both.startswith(
        "Box and full-tier style multipliers agree for D stats (r 0.62–0.92) but not for O "
        "stats (r 0.03–0.46); "
    )
    assert "stable system effects" not in both
    assert "stl, blk and dreb rates" in both and "not independent evidence" in both
    assert "depend on the axis basis" in both
    weak_d = phase3.tier_agreement_sentence(_agree([0.03, 0.46], [0.42, 0.92]))
    assert "agree for D" not in weak_d and "r 0.42–0.92" in weak_d and "r 0.03–0.46" in weak_d
    assert "do not agree for O stats" in weak_d
    strong_o = phase3.tier_agreement_sentence(_agree([0.03, 0.66], [0.62, 0.92]))
    assert "not for O" not in strong_o and "do not agree" not in strong_o
    assert "agree for D stats (r 0.62–0.92)" in strong_o and "r 0.03–0.66" in strong_o


def test_tier_agreement_matches_an_independent_correlation() -> None:
    world = make_factor_world()
    train = world["exposure"][world["exposure"]["season"].isin(F_TRAIN)]
    box: dict[str, sf.FactorFit] = {}
    full: dict[str, sf.FactorFit] = {}
    for stat in STATS:
        for tier, store, first in (("box", box, F_TRAIN[0]), ("full", full, "2021-22")):
            exp = train[train["season"] >= first]
            design = sf.build_design(
                exp, world["ages"], world["roles"], world["systems"], stat, system_tier=tier
            )
            store[stat] = sf.fit_system_factors(design, seed=42, B=2)
    table = phase3.tier_agreement(box, full, first="2021-22")
    assert list(table.columns) == ["stat", "side", "n_units", "r", "sd_box", "sd_full"]
    for stat in STATS:
        parts = []
        for fit in (box[stat], full[stat]):
            d = fit.design
            pen = np.flatnonzero(d.penalized)
            m = d.x.toarray()[:, pen] @ fit.fit.coef[pen]
            parts.append(d.units[["season", "player_id", "team_id"]].assign(m=m))
        both = parts[0][parts[0]["season"] >= "2021-22"].merge(
            parts[1], on=["season", "player_id", "team_id"], suffixes=("_b", "_f")
        )
        row = table[table["stat"] == stat].iloc[0]
        assert row["n_units"] == len(both)
        assert row["r"] == pytest.approx(np.corrcoef(both["m_b"], both["m_f"])[0, 1])
        assert row["sd_box"] == pytest.approx(both["m_b"].std(ddof=1))
        assert row["sd_full"] == pytest.approx(both["m_f"].std(ddof=1))
        assert row["side"] == sf.side_for(stat)


def test_run_writes_unit_scores_and_tier_agreement(run: Any) -> None:
    world, _ = run
    out = out_dir(world)
    units = pd.read_parquet(out / "factor_validation_units.parquet")
    assert list(units.columns) == [
        "stat", "target_season", "player_id", "team_id",
        "dev_model", "dev_b1", "dev_b2", "dev_ablation",
    ]  # fmt: skip
    val = pd.read_parquet(out / "factor_validation.parquet")
    assert {"se_dev_diff_iid", "n_players"} <= set(val.columns)
    pooled_row = val[(val["stat"] == "pooled") & (val["target_season"] == "both")].iloc[0]
    assert pooled_row["n"] == len(units)
    agree = pd.read_parquet(out / "factor_tier_agreement.parquet")
    assert list(agree.columns) == ["stat", "side", "n_units", "r", "sd_box", "sd_full"]
    assert set(agree["stat"]) == set(STATS) and (agree["n_units"] > 0).all()
    assert agree["r"].between(-1, 1).all() and (agree[["sd_box", "sd_full"]] > 0).all().all()


def test_report_carries_the_new_factor_sentences_and_columns(run: Any) -> None:
    world, _ = run
    text = (world.root / "run" / "phase3.md").read_text()
    assert "On RMSE the model is " in text
    assert " alone: " in text and "(z " in text
    assert "on its own, clustered |z| ≥ 1.96, for " in text
    assert "Box and full-tier style multipliers" in text
    assert "| n players |" in text and "(clustered SE)" in text
    assert "reporting threshold" in text and "0.5" in text


def _main_row(stat: str, lo: float, hi: float, sd: float = 1.0) -> dict[str, Any]:
    return dict(
        system_tier="box", main_term=True, stat=stat, r=0, j=1, axis_sd=sd,
        w_at_minus1=1.0, w_at_minus1_lo=1 / hi**sd, w_at_minus1_hi=1 / lo**sd,
        w_at_plus1=1.0004**sd, w_at_plus1_lo=lo**sd, w_at_plus1_hi=hi**sd,
        w_lo=lo, w_hi=hi, n_movers=50, flagged=False,
    )  # fmt: skip


def test_main_term_table_uses_three_decimals_and_marks_intervals_excluding_one() -> None:
    table = pd.DataFrame(
        [_main_row("straddles", 0.9996, 1.0004), _main_row("excludes", 1.0004, 1.0123)]
    )
    text = phase3._main_term_table(table, "box")
    lines = {ln.split("|")[1].strip(): ln for ln in text.splitlines()[2:]}
    assert "[1.000, 1.012]" in lines["excludes"] and "excl. 1" in lines["excludes"]
    assert "[1.000, 1.000]" in lines["straddles"] and "excl. 1" not in lines["straddles"]


def test_main_term_table_shows_per_sd_intervals_and_the_axis_sd() -> None:
    table = pd.DataFrame([_main_row("pts", 1.01, 1.05, sd=2.0)])
    text = phase3._main_term_table(table, "box")
    header, _, row = text.splitlines()[:3]
    assert "axis SD" in header and "w at -1 SD" in header and "w at +1 SD" in header
    cells = [c.strip() for c in row.split("|")[1:-1]]
    assert "2.000" in cells  # the axis SD
    assert "[1.020, 1.103]" in row  # (1.01**2, 1.05**2) at +1 SD
    assert f"[{1 / 1.05**2:.3f}, {1 / 1.01**2:.3f}]" in row  # mapped, not 1/hi, 1/lo per unit


def test_excl_one_flag_is_computed_from_the_per_sd_interval() -> None:
    # Per-unit interval straddles 1 by construction; the per-SD interval (the table's) is
    # what the flag follows, and the two agree when sd > 0 (monotone map).
    row = _main_row("pts", 0.99, 1.01, sd=3.0)
    assert "excl. 1" not in phase3._main_term_table(pd.DataFrame([row]), "box")
    row = _main_row("pts", 1.0001, 1.01, sd=3.0)
    assert "excl. 1" in phase3._main_term_table(pd.DataFrame([row]), "box")


def test_axis_sd_sentence_prints_every_axis_sd_by_side() -> None:
    ident = pd.DataFrame(
        {
            "system_tier": ["box"] * 4 + ["full"],
            "side": ["O", "O", "D", "D", "O"],
            "r": [0] * 5,
            "j": [1, 2, 1, 2, 1],
            "axis_sd": [1.2345, 1.0712, 1.5, 1.16, 9.0],
        }
    )
    text = phase3.axis_sd_sentence(ident, "box")
    assert "per SD of the axis (training SD over system units)" in text
    assert "O: axis 1 1.234, axis 2 1.071" in text
    assert "D: axis 1 1.500, axis 2 1.160" in text
    assert "9.000" not in text


def test_ident_table_labels_shift_in_sd_units_and_prints_axis_sd() -> None:
    ident = pd.DataFrame(
        [
            dict(system_tier="box", side="O", r=0, j=1, n_movers=30, axis_shift_raw=1.0,
                 axis_sd=2.0, axis_shift_sd=0.5, exposure_mass=0.5, flagged=False)
        ]
    )  # fmt: skip
    text = phase3._ident_table(ident, "box")
    header = text.splitlines()[0]
    assert "axis SD" in header and "axis shift (SD units)" in header
    assert "axis shift (axis units)" in header
    row = text.splitlines()[2]
    assert "0.500" in row and "2.000" in row


def test_report_labels_factors_per_sd_of_the_axis(run: Any) -> None:
    world, _ = run
    text = (world.root / "run" / "phase3.md").read_text()
    assert "per SD of the axis (training SD over system units)" in text
    assert "interval excludes 1 at full precision (rounded endpoints may show 1.000)" in text
    table = pd.read_parquet(out_dir(world) / "factor_table.parquet")
    assert {"axis_sd", "w_per_unit", "w_at_plus1_lo", "w_at_minus1_hi"} <= set(table.columns)
    assert (table["w_at_plus1"] == np.exp(table["beta"] * table["axis_sd"])).all()
    ident = pd.read_parquet(out_dir(world) / "identification.parquet")
    assert {"axis_sd", "axis_shift_raw", "axis_shift_sd"} <= set(ident.columns)
    assert (ident["axis_sd"] > 0).all()


def test_usage_table_uses_scientific_notation_for_mse_columns(run: Any) -> None:
    world, _ = run
    lines = (world.root / "run" / "phase3.md").read_text().splitlines()
    first = lines[next(i for i, ln in enumerate(lines) if ln.startswith("| basis |")) + 2]
    cells = [c.strip() for c in first.split("|")[1:-1]]
    for cell in cells[2:]:
        assert "e" in cell, cells


def test_usage_model_json_tiers_equal_the_report_tiers(run: Any) -> None:
    world, _ = run
    summary = json.loads((out_dir(world) / "phase3_summary.json").read_text())
    for name in ("usage_curve", "usage_curve_2007"):
        saved = json.loads((models_dir(world) / f"{name}.json").read_text())
        assert saved["tiers"] == summary["parts"]["usage"]["tiers"] == ["box", "pbp"]


def test_units_plus_exclusions_equal_the_training_unit_count(run: Any) -> None:
    world, _ = run
    summary = json.loads((out_dir(world) / "phase3_summary.json").read_text())
    exposure = world.factor["exposure"]
    for key, first in (
        ("per_stat", phase3.EXPOSURE_FIRST),
        ("sensitivity_per_stat", phase3.SENSITIVITY_FIRST),
    ):
        train = exposure[exposure["season"].isin(phase3._train_range(first))]
        for stat, v in summary["parts"]["factors"][key].items():
            assert v["n_units"] + sum(v["n_excluded"].values()) == len(train), (key, stat)


def test_fit_table_lists_all_zero_player_units_among_the_exclusions(run: Any) -> None:
    world, _ = run
    summary = json.loads((out_dir(world) / "phase3_summary.json").read_text())
    per_stat = json.loads(json.dumps(summary["parts"]["factors"]["per_stat"]))
    per_stat["pts"]["n_excluded"]["all_zero_player"] = 7
    cv = pd.read_parquet(out_dir(world) / "factor_cv.parquet").query("system_tier == 'box'")
    text = phase3._fit_table(per_stat, phase3.cv_diagnostics(cv))
    pts = next(ln for ln in text.splitlines() if ln.startswith("| pts |"))
    assert "all_zero_player 7" in pts


def test_report_carries_the_factor_and_usage_disclosures(run: Any) -> None:
    world, _ = run
    text = (world.root / "run" / "phase3.md").read_text()
    assert "The no-system ablation alone " in text
    assert "The no-system ablation has a lower RMSE than the model for " in text
    assert "Against the chosen basis" in text
    assert "The 95% band of g includes 0" in text
    assert "**Own-contribution feedback.**" in text and "Phase 4 follow-up" in text
    assert "never contain the player's target-season stats" in text
    assert "do not contain the player" not in text
    assert "LeagueDash in-season age from 1996-97" in text
    assert "D features overlap across the tiers" in text
    assert "stable system effects" not in text


def test_usage_band_zero_sentence_is_singular_for_one_decile() -> None:
    text = phase3.usage_band_zero_sentence(
        [0.1, 0.9], np.array([0.1, 0.9]), np.array([-2.0, -1.0]), np.array([-1.0, 1.0]), anchor=0.5
    )
    assert "at the 90% usage decile:" in text


# ---------------------------------------------------------------- --axis-source and --B-factors 0


def _factors_cli(world: Any, name: str, *extra: str) -> tuple[Path, Path, Path]:
    assert phase3.main(world.argv(name, "--parts", "factors", *extra)) == 0
    return out_dir(world, name), models_dir(world, name), world.root / name / "phase3.md"


def test_own_axis_source_is_the_default_and_is_recorded(run: Any) -> None:
    world, _ = run
    summary = json.loads((out_dir(world) / "phase3_summary.json").read_text())
    assert summary["parts"]["factors"]["axis_source"] == "own"
    assert summary["parts"]["factors"]["prior_source_counts"] is None
    for tier in ("box", "full"):
        meta = json.loads((models_dir(world) / f"factors_{tier}_pts.json").read_text())
        assert meta["axis_source"] == "own"
    text = (world.root / "run" / "phase3.md").read_text()
    assert "each team-season's own axes" in text


def test_prior_axis_source_fits_on_prior_axes_and_reports_the_counts(run: Any) -> None:
    world, _ = run
    out, models, report = _factors_cli(world, "prior", "--axis-source", "prior")
    f = json.loads((out / "phase3_summary.json").read_text())["parts"]["factors"]
    assert f["axis_source"] == "prior"
    counts = f["prior_source_counts"]
    assert set(counts) == {"box", "full"} and set(counts["box"]) == {"O", "D"}
    assert counts["box"]["O"]["none"] > 0  # the first training season has no earlier axes
    assert counts["box"]["O"]["coach_segment"] > 0
    assert set(counts["full"]["O"]) <= {"team_fallback", "none"}  # never box segments
    for tier in ("box", "full"):
        meta = json.loads((models / f"factors_{tier}_pts.json").read_text())
        assert meta["axis_source"] == "prior"
    own = json.loads((models_dir(world) / "factors_box_pts.json").read_text())
    prior = json.loads((models / "factors_box_pts.json").read_text())
    assert prior["n_units"] < own["n_units"]  # the first season's units are missing_axes
    assert prior["n_excluded"]["missing_axes"] > 0 == own["n_excluded"]["missing_axes"]
    assert "prior-season axes" in report.read_text() and "coach_segment" in report.read_text()
    assert "the full and pbp tiers use only the team's previous season" in report.read_text()


def test_zero_factor_bootstrap_runs_and_renders_without_intervals(run: Any) -> None:
    world, _ = run
    out, models, report = _factors_cli(world, "b0", "--B-factors", "0")
    table = pd.read_parquet(out / "factor_table.parquet")
    assert table["w_lo"].isna().all() and table["beta"].notna().all()
    assert json.loads((models / "factors_box_pts.json").read_text())["B"] == 0
    assert "System factors (box)" in report.read_text()
    assert "B = 0: no intervals" in report.read_text()
    assert "95% player-cluster bootstrap" not in report.read_text()


def test_axis_source_rejects_unknown_values() -> None:
    with pytest.raises(SystemExit):
        phase3.main(["--axis-source", "future"])


def _raise(*args: Any, **kwargs: Any) -> Any:
    raise RuntimeError("part failed")


def _stub_run_parts(monkeypatch: pytest.MonkeyPatch, commit: str) -> None:
    """Replace every heavy step of ``run_parts`` with a stub that returns small counts."""
    monkeypatch.setattr(phase3, "git_commit", lambda: commit)
    monkeypatch.setattr(phase3, "load_rotation_unavailable", lambda path: None)
    monkeypatch.setattr(phase3, "_load_phase2", lambda phase2_dir: (None, None, 1.0))
    monkeypatch.setattr(phase3, "load_factor_data", lambda *a, **k: None)
    monkeypatch.setattr(phase3, "run_factors", lambda *a, **k: {"n_rows": 7})
    monkeypatch.setattr(phase3, "run_usage", lambda *a, **k: {"n_rows": 5})
    monkeypatch.setattr(phase3, "run_rapm", lambda *a, **k: {"n_rows": 3})


def _run_parts_args(tmp_path: Path, seed: int) -> argparse.Namespace:
    db = tmp_path / "simnba.duckdb"
    duckdb.connect(str(db)).close()
    return argparse.Namespace(
        rotation_unavailable=tmp_path / "rotation_unavailable.csv",
        outputs_dir=tmp_path / "outputs",
        seed=seed,
        phase2_dir=tmp_path / "phase2",
        db=db,
        processed_dir=tmp_path / "processed",
        models_dir=tmp_path / "models",
        B_factors=3,
        B_usage=3,
        B_rapm=3,
        axis_source="roles",
        rebuild_stints=False,
    )


def test_run_parts_saves_part_one_before_part_two_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_run_parts(monkeypatch, commit="new-commit")
    monkeypatch.setattr(phase3, "run_usage", _raise)
    args = _run_parts_args(tmp_path, seed=7)
    summary_path = args.outputs_dir / phase3.SUMMARY_FILE
    summary_path.parent.mkdir(parents=True)
    old = {"heldout_seasons": [], "parts": {"factors": {"seed": 42, "git_commit": "old-commit"}}}
    summary_path.write_text(json.dumps(old))

    with pytest.raises(RuntimeError, match="part failed"):
        phase3.run_parts(args, ["factors", "usage"], stats=["pts"])

    saved = json.loads(summary_path.read_text())["parts"]
    assert saved["factors"]["seed"] == 7
    assert saved["factors"]["git_commit"] == "new-commit"
    assert saved["factors"]["n_rows"] == 7
    assert "usage" not in saved


def test_run_parts_keeps_the_old_summary_byte_identical_when_part_one_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_run_parts(monkeypatch, commit="new-commit")
    monkeypatch.setattr(phase3, "run_factors", _raise)
    args = _run_parts_args(tmp_path, seed=7)
    summary_path = args.outputs_dir / phase3.SUMMARY_FILE
    summary_path.parent.mkdir(parents=True)
    summary_path.write_text(json.dumps({"parts": {"usage": {"git_commit": "old-commit"}}}))
    before = summary_path.read_bytes()

    with pytest.raises(RuntimeError, match="part failed"):
        phase3.run_parts(args, ["factors", "usage"], stats=["pts"])

    assert summary_path.read_bytes() == before


def test_run_parts_full_run_records_every_part_with_its_provenance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _stub_run_parts(monkeypatch, commit="new-commit")
    args = _run_parts_args(tmp_path, seed=7)

    phase3.run_parts(args, ["factors", "usage", "rapm"], stats=["pts"])

    saved = json.loads((args.outputs_dir / phase3.SUMMARY_FILE).read_text())
    assert saved["heldout_seasons"] == list(phase3.TARGETS)
    assert set(saved["parts"]) == {"factors", "usage", "rapm"}
    for part in saved["parts"].values():
        assert part["seed"] == 7
        assert part["git_commit"] == "new-commit"


def test_load_phase2_rejects_nan_possession_coef(tmp_path: Path) -> None:
    (tmp_path / "systems_summary.json").write_text('{"possession_coef": NaN}')
    with pytest.raises(ValueError, match="possession_coef"):
        phase3._load_phase2(tmp_path)


def test_load_phase2_missing_summary_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="run Phase 2 first"):
        phase3._load_phase2(tmp_path)


# ---------------------------------------------------------------- run_rapm golden outputs


def test_run_rapm_files_match_direct_fits_and_pin_names_keys_and_seeds(
    run: Any, tmp_path: Path
) -> None:
    """Golden: each written RAPM table equals fit_rapm and bootstrap_rapm run directly (seed 42)."""
    world, _ = run
    con = duckdb.connect(str(world.db))
    out, models = tmp_path / "out", tmp_path / "models"
    out.mkdir()
    models.mkdir()
    try:
        summary = phase3.run_rapm(
            con, coef=0.44, processed_dir=world.processed, seed=42, B=3,
            outputs_dir=out, models_dir=models, commit="golden",
        )  # fmt: skip
        train = ["2022-23", "2023-24"]
        stints = {s: phase3.load_season_stints(con, world.processed, s).stints for s in train}
    finally:
        con.close()
    assert set(p.name for p in out.iterdir()) == {
        "stint_checks.parquet", "stint_skipped.parquet", "stint_unavailable.parquet",
        "rapm_2022-23.parquet", "rapm_2023-24.parquet", "rapm_pooled.parquet",
        "rapm_validation.parquet",
    }  # fmt: skip
    assert set(p.name for p in models.iterdir()) == {
        "rapm_2022-23.json", "rapm_2023-24.json", "rapm_pooled.json",
    }  # fmt: skip
    pooled_stints = pd.concat([stints[s] for s in train], ignore_index=True)
    expected = {s: (stints[s], f"rapm_{s}") for s in train}
    expected["pooled"] = (pooled_stints, "rapm_pooled")
    assert list(summary["draw_failures"]) == [*train, "pooled"]
    assert summary["pooled"] == {"seasons": train}
    for label, (frame, stem) in expected.items():
        fit = phase3.fit_rapm(frame, seed=42)
        bounds = phase3.bootstrap_rapm(frame, fit, B=3, seed=42)
        merged = fit.table.merge(bounds, on="player_id", how="left", validate="one_to_one")
        pd.testing.assert_frame_equal(
            pd.read_parquet(out / f"{stem}.parquet"), merged, check_exact=True
        )
        assert summary["draw_failures"][label] == phase3.draw_failures(merged, 3)
        meta = json.loads((models / f"{stem}.json").read_text())
        assert set(meta) == {
            "seed", "B", "train_seasons", "tiers", "git_commit", "wall_seconds", "lam",
            "lam_at_edge", "lam_edge", "level", "home", "n_rows", "n_players",
            "n_dropped_zero_poss", "pts_dropped_zero_poss", "train_mean_margin",
        }  # fmt: skip
        assert meta["seed"] == 42 and meta["B"] == 3
        assert meta["train_seasons"] == list(fit.seasons)
        assert meta["tiers"] == ["pbp", "rotation"]
        assert meta["git_commit"] == "golden"
        assert meta["lam"] == fit.lam and meta["lam_at_edge"] == fit.lam_at_edge
        assert meta["lam_edge"] == phase3._lam_edge(fit.lam, fit.cv_table, fit.lam_at_edge)
        assert meta["level"] == fit.level and meta["home"] == fit.home
        assert meta["train_mean_margin"] == fit.train_mean_margin
        assert meta["n_players"] == len(fit.table) and meta["n_rows"] == fit.n_rows
        assert meta["n_dropped_zero_poss"] == fit.n_dropped_zero_poss
        assert meta["pts_dropped_zero_poss"] == fit.pts_dropped_zero_poss


def test_run_rapm_with_no_training_season_writes_no_pooled_fit(run: Any, tmp_path: Path) -> None:
    """Only the held-out season has stints: no per-season or pooled fit is written."""
    world, _ = run
    src = phase3._stint_cache_path(world.processed, "2024-25")
    dst = phase3._stint_cache_path(tmp_path / "proc", "2024-25")
    dst.parent.mkdir(parents=True)
    shutil.copy(src, dst)
    con = duckdb.connect(str(world.db))
    out, models = tmp_path / "out", tmp_path / "models"
    out.mkdir()
    models.mkdir()
    try:
        summary = phase3.run_rapm(
            con, coef=0.44, processed_dir=tmp_path / "proc", seed=42, B=3,
            outputs_dir=out, models_dir=models, commit="none",
        )  # fmt: skip
    finally:
        con.close()
    assert summary["fitted_seasons"] == [] and summary["pooled"] is None
    assert summary["draw_failures"] == {}
    assert not any(
        p.name.startswith("rapm_") and p.name != "rapm_validation.parquet" for p in out.iterdir()
    )
    assert list(models.iterdir()) == []


def test_wall_seconds_cover_the_fit_and_the_bootstrap(
    run: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each model's wall_seconds is the fit plus the bootstrap, read from a fake clock."""
    world, _ = run
    clock = {"now": 0.0}
    monkeypatch.setattr(report_util, "time", SimpleNamespace(perf_counter=lambda: clock["now"]))
    real_fit, real_boot = phase3.fit_rapm, phase3.bootstrap_rapm

    def fit(stints: pd.DataFrame, **kwargs: Any) -> Any:
        clock["now"] += 1.0  # the fit takes one unit of fake time
        return real_fit(stints, **kwargs)

    def boot(stints: pd.DataFrame, fitted: Any, **kwargs: Any) -> Any:
        clock["now"] += 2.0  # the bootstrap takes two more
        return real_boot(stints, fitted, **kwargs)

    monkeypatch.setattr(phase3, "fit_rapm", fit)
    monkeypatch.setattr(phase3, "bootstrap_rapm", boot)
    out, models = tmp_path / "out", tmp_path / "models"
    out.mkdir()
    models.mkdir()
    con = duckdb.connect(str(world.db))
    try:
        phase3.run_rapm(
            con, coef=0.44, processed_dir=world.processed, seed=42, B=3,
            outputs_dir=out, models_dir=models, commit="wall",
        )  # fmt: skip
    finally:
        con.close()
    for stem in ("rapm_2022-23", "rapm_2023-24", "rapm_pooled"):
        assert json.loads((models / f"{stem}.json").read_text())["wall_seconds"] == 3.0, stem


def test_pbp_era_starts_are_1996_97() -> None:
    # The PBP backfill starts in 1996-97 (its first season). Each constant is asserted on its own.
    assert START_AT_IMPORT["K_FIRST"] == "1996-97"
    assert START_AT_IMPORT["RAPM_FIRST"] == "1996-97"


def test_usage_sensitivity_window_stays_2007_08() -> None:
    # A comparison window, not the PBP start: it must not follow the backfill constant.
    assert START_AT_IMPORT["USAGE_SENS_FIRST"] == "2007-08"
