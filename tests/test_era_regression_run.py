"""Tests for the era regression runner: the two stages, the Phase 5 check, the report and guards.

The planted league has 14 seasons and 30 players, so the module runs in seconds. The season
range, the example season and the what-if seasons are monkeypatched to planted seasons; the
defaults are the real ones. Expected values are computed here from the public model and
translation functions, not from the runner's private helpers.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba import era_data
from simnba import era_regression as er
from simnba import era_regression_run as run
from simnba import era_translate as et
from simnba.exposure import COUNT_STATS

SEASONS = [f"{year}-{(year + 1) % 100:02d}" for year in range(1990, 2004)]
ERA_OF = {season: 0 if i < 7 else 1 for i, season in enumerate(SEASONS)}
SOURCE = SEASONS[2]
TARGET = SEASONS[-1]
WHATIF = (SEASONS[0], SEASONS[5], SEASONS[9], SEASONS[-1])
JORDAN = 0
N_PLAYERS = 30
COEF = 0.44
SEED = 42
HASH_KEYS = ("models", "league_means", "league_env", "eras", "heldout_players")

RATE_36 = {
    "pts": 20.0,
    "fga": 14.0,
    "fgm": 6.5,
    "fg3a": 3.5,
    "fg3m": 1.2,
    "fta": 4.0,
    "ftm": 3.0,
    "oreb": 2.0,
    "dreb": 5.0,
    "ast": 4.0,
    "tov": 2.0,
    "stl": 1.0,
    "blk": 0.6,
    "pf": 3.0,
}
PLAYER_COLUMNS = [
    "season",
    "player_id",
    "player_name",
    "team_id",
    "min",
    "pts",
    "fga",
    "fgm",
    "fg3m",
    "fg3a",
    "fta",
    "ftm",
    "oreb",
    "dreb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
]
TEAM_COLUMNS = ["season", "min", "wl", "fga", "fta", "oreb", "tov", "pts"]


def _planted(seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the player and team game-log rows of the planted league.

    Players 0 to 9 play for the example team in every season. Rates drift with the season and
    with a planted ability, so league averages move and players differ.
    """
    rng = np.random.default_rng(seed)
    ability = rng.normal(0.0, 0.25, size=N_PLAYERS)
    players: list[dict[str, Any]] = []
    for j, season in enumerate(SEASONS):
        drift = 1.0 + 0.04 * math.sin(j)
        for pid in range(N_PLAYERS):
            if pid >= 10 and rng.random() < 0.3:
                continue
            minutes = float(rng.integers(600, 2400))
            factor = drift * math.exp(ability[pid])
            row: dict[str, Any] = {
                "season": season,
                "player_id": pid,
                "player_name": f"player {pid}",
                "team_id": run.EXAMPLE_TEAM if pid < 10 else 1,
                "min": minutes,
            }
            for stat, rate in RATE_36.items():
                noise = math.exp(rng.normal(0.0, 0.1))
                row[stat] = max(0.0, rate * factor * minutes / 36.0 * noise)
            players.append(row)
    teams: list[dict[str, Any]] = []
    for season in SEASONS:
        for game in range(10):
            teams.append(
                {
                    "season": season,
                    "min": 240.0,
                    "wl": "W" if game % 2 else "L",
                    "fga": float(rng.normal(85, 4)),
                    "fta": float(rng.normal(20, 3)),
                    "oreb": float(rng.normal(10, 2)),
                    "tov": float(rng.normal(14, 2)),
                    "pts": float(rng.normal(105, 6)),
                }
            )
    return pd.DataFrame(players)[PLAYER_COLUMNS], pd.DataFrame(teams)[TEAM_COLUMNS]


def _write_db(path: Path, players: pd.DataFrame, teams: pd.DataFrame) -> None:
    con = duckdb.connect(str(path))
    try:
        con.execute(
            "CREATE TABLE raw_leaguegamelog__p (season VARCHAR, player_id INTEGER, "
            'player_name VARCHAR, team_id INTEGER, "min" DOUBLE, pts DOUBLE, fga DOUBLE, '
            "fgm DOUBLE, fg3m DOUBLE, fg3a DOUBLE, fta DOUBLE, ftm DOUBLE, oreb DOUBLE, "
            "dreb DOUBLE, ast DOUBLE, stl DOUBLE, blk DOUBLE, tov DOUBLE, pf DOUBLE)"
        )
        con.execute(
            'CREATE TABLE raw_leaguegamelog__t (season VARCHAR, "min" DOUBLE, wl VARCHAR, '
            "fga DOUBLE, fta DOUBLE, oreb DOUBLE, tov DOUBLE, pts DOUBLE)"
        )
        con.register("players_df", players)
        con.register("teams_df", teams)
        con.execute("INSERT INTO raw_leaguegamelog__p SELECT * FROM players_df")
        con.execute("INSERT INTO raw_leaguegamelog__t SELECT * FROM teams_df")
    finally:
        con.close()


def _phase5_summary(db: Path, train: set[int], heldout: set[int]) -> pd.DataFrame:
    """Phase 5's translation summary, recomputed from its definitions (forward cross-era pairs).

    rmse_model is rank matching, rmse_b1 raw carry-over and rmse_b2 pace-only; each RMSE is the
    weighted root mean square with the pair weight ``min_s * min_t / (min_s + min_t)``.
    """
    con = duckdb.connect(str(db), read_only=True)
    try:
        box = era_data.player_season_box(con, SEASONS)
        pace = era_data.league_pace(con, SEASONS, COEF).set_index("season")["pace"]
    finally:
        con.close()
    rows = []
    for stat in COUNT_STATS:
        r = et.rates(box, stat)
        refs = et.build_refs(r, train)
        y, w, rank, raw, pacep = [], [], [], [], []
        for pid in sorted(heldout):
            recs = list(r.loc[r["player_id"] == pid].sort_values("season").itertuples())
            for a, s in enumerate(recs):
                for t in recs[a + 1 :]:
                    if ERA_OF[s.season] == ERA_OF[t.season]:
                        continue
                    u = refs[s.season].outsider_midrank([s.rate], [s.weight])
                    y.append(t.rate)
                    w.append(s.weight * t.weight / (s.weight + t.weight))
                    rank.append(float(refs[t.season].quantile(u)[0]))
                    raw.append(s.rate)
                    pacep.append(s.rate * pace[t.season] / pace[s.season])
        y_arr, w_arr = np.array(y), np.array(w)
        rows.append(
            {
                "stat": stat,
                "n_pairs": len(y),
                "rmse_model": math.sqrt(np.average((np.array(rank) - y_arr) ** 2, weights=w_arr)),
                "rmse_b1": math.sqrt(np.average((np.array(raw) - y_arr) ** 2, weights=w_arr)),
                "rmse_b2": math.sqrt(np.average((np.array(pacep) - y_arr) ** 2, weights=w_arr)),
            }
        )
    return pd.DataFrame(rows)


@dataclass
class World:
    db: Path
    phase2: Path
    phase5: Path
    players: pd.DataFrame
    heldout: frozenset[int]
    out: Path
    models: Path
    report: Path
    report_train: str = ""
    report_heldout: str = ""


def _argv(world: World, *flags: str, **paths: Path) -> list[str]:
    """Runner arguments for ``world``; keyword paths override the output and input folders."""
    return [
        *flags,
        "--db",
        str(paths.get("db", world.db)),
        "--phase2-dir",
        str(world.phase2),
        "--phase5-dir",
        str(paths.get("phase5", world.phase5)),
        "--outputs-dir",
        str(paths.get("out", world.out)),
        "--models-dir",
        str(paths.get("models", world.models)),
        "--report",
        str(paths.get("report", world.report)),
    ]


def _sha(payload: dict[str, Any]) -> str:
    """The fit hash as the spec defines it: canonical JSON of the five hashed keys."""
    text = json.dumps(
        {k: payload[k] for k in HASH_KEYS}, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture(scope="module")
def planted(tmp_path_factory: pytest.TempPathFactory) -> Iterator[World]:
    """Run the planted league through train, held-out and both reports, once per module."""
    base = tmp_path_factory.mktemp("era_run")
    players, teams = _planted(seed=7)
    db = base / "planted.duckdb"
    _write_db(db, players, teams)
    phase2 = base / "phase2"
    phase2.mkdir()
    (phase2 / "systems_summary.json").write_text(json.dumps({"possession_coef": COEF}))
    ids = sorted({int(p) for p in players.loc[players["min"] > 0, "player_id"]})
    heldout = era_data.heldout_players(ids, seed=SEED)
    phase5 = base / "phase5"
    phase5.mkdir()
    pd.DataFrame({"season": SEASONS, "era_id": [ERA_OF[s] + 1 for s in SEASONS]}).to_parquet(
        phase5 / "eras.parquet", index=False
    )
    pd.DataFrame({"player_id": sorted(heldout)}).to_parquet(
        phase5 / "heldout_players.parquet", index=False
    )
    summary = _phase5_summary(db, set(ids) - heldout, set(heldout))
    summary.to_parquet(phase5 / "translation_summary.parquet", index=False)
    world = World(
        db=db,
        phase2=phase2,
        phase5=phase5,
        players=players,
        heldout=frozenset(heldout),
        out=base / "out",
        models=base / "models",
        report=base / "report.md",
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(era_data, "ERA_FIRST", SEASONS[0])
        mp.setattr(era_data, "ERA_LAST", SEASONS[-1])
        mp.setattr(run, "SOURCE_SEASON", SOURCE)
        mp.setattr(run, "TARGET_SEASON", TARGET)
        mp.setattr(run, "JORDAN_ID", JORDAN)
        mp.setattr(run, "WHATIF_SEASONS", WHATIF)
        assert run.main(_argv(world, "--stage", "train")) == 0
        world.report_train = world.report.read_text(encoding="utf-8")
        assert run.main(_argv(world, "--stage", "heldout")) == 0
        world.report_heldout = world.report.read_text(encoding="utf-8")
        yield world


def test_train_writes_the_model_with_its_tier_seed_and_hash(planted: World) -> None:
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    assert payload["tiers"] == ["box"]
    assert payload["seed"] == SEED
    assert payload["train_seasons"] == SEASONS
    assert sorted(payload["models"]) == sorted(COUNT_STATS)
    assert payload["fit_sha256"] == _sha(payload)
    assert all(v["pace"] is not None for v in payload["league_env"].values())


def test_train_writes_the_tables(planted: World) -> None:
    for name in ("cv", "suggested", "example", "whatif", "totals"):
        assert (planted.out / f"{name}.parquet").is_file(), name
    cv = pd.read_parquet(planted.out / "cv.parquet")
    assert len(cv) == len(COUNT_STATS) * len(er.LAMBDAS)
    suggested = pd.read_parquet(planted.out / "suggested.parquet")
    assert set(suggested["suggested"]) <= {"regression", "rank", "either"}


def test_report_after_train_says_not_run_yet_and_after_heldout_does_not(planted: World) -> None:
    assert "not run yet" in planted.report_train
    assert "not run yet" not in planted.report_heldout


def test_heldout_matches_phase5_baselines_and_logs_one_run(planted: World) -> None:
    summary = pd.read_parquet(planted.out / "summary.parquet").set_index("stat")
    phase5 = pd.read_parquet(planted.phase5 / "translation_summary.parquet").set_index("stat")
    for stat in COUNT_STATS:
        assert summary.loc[stat, "n"] == phase5.loc[stat, "n_pairs"]
        assert summary.loc[stat, "rmse_rank"] == pytest.approx(
            phase5.loc[stat, "rmse_model"], abs=1e-9
        )
        assert summary.loc[stat, "rmse_pace"] == pytest.approx(
            phase5.loc[stat, "rmse_b2"], abs=1e-9
        )
        assert summary.loc[stat, "rmse_raw"] == pytest.approx(phase5.loc[stat, "rmse_b1"], abs=1e-9)
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    lines = (planted.out / "heldout_runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["fit_sha256"] == payload["fit_sha256"]


def test_gain_sign_and_verdict_words_follow_the_comparison(planted: World) -> None:
    summary = pd.read_parquet(planted.out / "summary.parquet").set_index("stat")
    units = pd.read_parquet(planted.out / "units.parquet")
    for stat in COUNT_STATS:
        u = units.loc[units["stat"] == stat]
        w = u["weight"].to_numpy()
        mse_reg = np.average((u["pred_regression"] - u["y"]) ** 2, weights=w)
        mse_raw = np.average((u["pred_raw"] - u["y"]) ** 2, weights=w)
        gain = summary.loc[stat, "gain_raw"]
        se = summary.loc[stat, "se_raw"]
        assert gain == pytest.approx(mse_raw - mse_reg, rel=1e-9, abs=1e-12)
        if gain >= 1.96 * se:
            expected = "beats"
        elif gain <= -1.96 * se:
            expected = "loses to"
        else:
            expected = "ties"
        assert summary.loc[stat, "verdict_raw"] == expected


def test_summary_first_sentence_names_the_losses(planted: World) -> None:
    summary = pd.read_parquet(planted.out / "summary.parquet")
    first = planted.report_heldout.split("## 1. Summary\n\n", 1)[1].split("\n\n", 1)[0]
    assert first == run.loss_sentence(summary)


def test_loss_sentence_names_each_losing_stat_and_none_when_there_are_none() -> None:
    summary = pd.DataFrame(
        {
            "stat": ["fga", "fg3a", "fta"],
            "verdict_rank": ["loses to", "beats", "ties"],
            "verdict_pace": ["loses to", "beats", "loses to"],
            "verdict_raw": ["ties", "ties", "ties"],
        }
    )
    text = run.loss_sentence(summary)
    assert text.startswith("On held-out players the regression loses to")
    assert "FGA" in text
    assert "FTA" in text
    assert "3PA" not in text
    none = summary.assign(verdict_rank="beats", verdict_pace="ties", verdict_raw="beats")
    assert run.loss_sentence(none) == (
        "The regression loses to none of the three baselines on held-out players."
    )


def test_report_only_is_byte_identical(planted: World) -> None:
    before = planted.report.read_bytes()
    assert run.main(_argv(planted, "--report-only")) == 0
    assert planted.report.read_bytes() == before


def test_suggest_method_follows_the_tie_band() -> None:
    assert run.suggest_method(2.0, 1.0) == "regression"
    assert run.suggest_method(1.96, 1.0) == "regression"
    assert run.suggest_method(-2.0, 1.0) == "rank"
    assert run.suggest_method(-1.96, 1.0) == "rank"
    assert run.suggest_method(1.0, 1.0) == "either"
    assert run.suggest_method(5.0, float("nan")) == "either"


def test_suggested_methods_ignore_held_out_rows(
    planted: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Changing held-out rows, with the league averages held fixed, leaves the suggestion alone."""
    con = duckdb.connect(str(planted.db), read_only=True)
    try:
        box = era_data.player_season_box(con, SEASONS)
        env = er.league_env(con, SEASONS, COEF)
    finally:
        con.close()
    means = {stat: er.league_means(box, stat) for stat in COUNT_STATS}
    monkeypatch.setattr(er, "league_env", lambda con, seasons, coef: env)
    monkeypatch.setattr(er, "league_means", lambda box, stat: means[stat])
    players = planted.players.copy()
    held = players["player_id"].isin(planted.heldout)
    players.loc[held, "pts"] = players.loc[held, "pts"] + 7.0
    db2 = tmp_path / "changed.duckdb"
    _write_db(db2, players, _teams_of(planted.db))
    out2 = tmp_path / "out2"
    argv = _argv(planted, "--stage", "train", db=db2, out=out2, models=tmp_path / "m2")
    assert run.main(argv) == 0
    original = pd.read_parquet(planted.out / "suggested.parquet")
    changed = pd.read_parquet(out2 / "suggested.parquet")
    pd.testing.assert_frame_equal(original, changed)


def _teams_of(db: Path) -> pd.DataFrame:
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute("SELECT * FROM raw_leaguegamelog__t").df()[TEAM_COLUMNS]
    finally:
        con.close()


def test_heldout_refuses_a_tampered_model_file(planted: World, tmp_path: Path) -> None:
    models = tmp_path / "models"
    shutil.copytree(planted.models, models)
    path = models / "era_regression.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["models"]["pts"]["shift"] += 0.01
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="fit_sha256"):
        run.main(_argv(planted, "--stage", "heldout", models=models, out=tmp_path / "out"))


def test_heldout_refuses_when_league_averages_changed(
    planted: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = er.league_means

    def scaled(box: pd.DataFrame, stat: str) -> pd.Series:
        return original(box, stat) * 1.01

    monkeypatch.setattr(er, "league_means", scaled)
    with pytest.raises(ValueError, match="fit_sha256"):
        run.main(_argv(planted, "--stage", "heldout", out=tmp_path / "out"))


def test_heldout_refuses_a_phase5_summary_with_swapped_baselines(
    planted: World, tmp_path: Path
) -> None:
    phase5 = tmp_path / "phase5"
    shutil.copytree(planted.phase5, phase5)
    table = pd.read_parquet(phase5 / "translation_summary.parquet")
    table[["rmse_b1", "rmse_b2"]] = table[["rmse_b2", "rmse_b1"]].to_numpy()
    table.to_parquet(phase5 / "translation_summary.parquet", index=False)
    with pytest.raises(ValueError, match="Phase 5"):
        run.main(_argv(planted, "--stage", "heldout", phase5=phase5, out=tmp_path / "out"))


def test_train_refuses_a_phase5_held_out_list_that_differs(planted: World, tmp_path: Path) -> None:
    phase5 = tmp_path / "phase5"
    shutil.copytree(planted.phase5, phase5)
    listed = pd.read_parquet(phase5 / "heldout_players.parquet")
    listed.iloc[1:].to_parquet(phase5 / "heldout_players.parquet", index=False)
    with pytest.raises(ValueError, match="held-out"):
        run.main(_argv(planted, "--stage", "train", phase5=phase5, out=tmp_path / "out"))


def test_heldout_before_train_raises_a_clear_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="--stage train"):
        run.main(
            [
                "--stage",
                "heldout",
                "--models-dir",
                str(tmp_path / "missing"),
                "--outputs-dir",
                str(tmp_path / "out"),
            ]
        )


def test_stage_and_report_only_are_exclusive_and_one_is_required() -> None:
    with pytest.raises(SystemExit):
        run.main([])
    with pytest.raises(SystemExit):
        run.main(["--stage", "train", "--report-only"])


def test_coverage_by_rank_splits_each_stat_at_its_own_top_decile() -> None:
    rows = []
    for stat in ("fga", "pts"):
        for k in range(20):
            rows.append(
                {
                    "stat": stat,
                    "player_id": k,
                    "y": float(k),
                    "pred_raw": float(k),
                    "lo": float(k) - 1.0,
                    "hi": float(k) + 1.0,
                    "weight": 1.0,
                }
            )
    units = pd.DataFrame(rows)
    table = run.coverage_by_rank(units).set_index("group")
    assert table.loc["top", "n"] == 4
    assert table.loc["rest", "n"] == 36
    assert table.loc["top", "coverage"] == pytest.approx(1.0)
    assert table.loc["rest", "coverage"] == pytest.approx(1.0)
