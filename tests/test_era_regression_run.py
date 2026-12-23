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
from simnba.config import TIE_Z
from simnba.exposure import COUNT_STATS
from simnba.report_util import fmt, fmt_diff, interval
from simnba.stats_util import verdict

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
            if pid == 4 and j % 2 == 0:
                row["fg3m"] = None  # no makes recorded: the 3P% rows drop it
            if pid == 5 and j == 3:
                row["fg3a"] = None  # no attempts recorded: the 3P% and 3PA share rows drop it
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
        y, w, rank, raw, pacep, players = [], [], [], [], [], []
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
                    players.append(pid)
        y_arr, w_arr = np.array(y), np.array(w)
        # Phase 5's pace-only gain and its player-clustered SE, as the report reads them.
        _, _, gain_b2, se_b2, _ = et.weighted_comparison(
            y_arr, w_arr, np.array(rank), np.array(pacep), players
        )
        rows.append(
            {
                "stat": stat,
                "n_pairs": len(y),
                "rmse_model": math.sqrt(np.average((np.array(rank) - y_arr) ** 2, weights=w_arr)),
                "rmse_b1": math.sqrt(np.average((np.array(raw) - y_arr) ** 2, weights=w_arr)),
                "rmse_b2": math.sqrt(np.average((np.array(pacep) - y_arr) ** 2, weights=w_arr)),
                "gain_b2": gain_b2,
                "se_b2": se_b2,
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
    assert "Held-out: not run yet" not in planted.report_heldout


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


def test_report_only_is_byte_identical(planted: World) -> None:
    before = planted.report.read_bytes()
    assert run.main(_argv(planted, "--report-only")) == 0
    assert planted.report.read_bytes() == before


def test_suggest_method_follows_the_tie_band() -> None:
    assert run.suggest_method(2.0, 1.0) == "regression"
    assert run.suggest_method(TIE_Z, 1.0) == "regression"
    assert run.suggest_method(-2.0, 1.0) == "rank"
    assert run.suggest_method(-TIE_Z, 1.0) == "rank"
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


def _trained_copy(world: World, tmp_path: Path) -> Path:
    """A private copy of the trained tables, so a refusal test cannot touch the fixture's log."""
    out = tmp_path / "out"
    shutil.copytree(world.out, out)
    return out


def test_heldout_refuses_a_tampered_model_file(planted: World, tmp_path: Path) -> None:
    models = tmp_path / "models"
    shutil.copytree(planted.models, models)
    path = models / "era_regression.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["models"]["pts"]["shift"] += 0.01
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="fit_sha256"):
        run.main(
            _argv(
                planted, "--stage", "heldout", models=models, out=_trained_copy(planted, tmp_path)
            )
        )


def test_heldout_refuses_when_league_averages_changed(
    planted: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = er.league_means

    def scaled(box: pd.DataFrame, stat: str) -> pd.Series:
        return original(box, stat) * 1.01

    monkeypatch.setattr(er, "league_means", scaled)
    with pytest.raises(ValueError, match="fit_sha256"):
        run.main(_argv(planted, "--stage", "heldout", out=_trained_copy(planted, tmp_path)))


def test_heldout_refuses_a_phase5_summary_with_swapped_baselines(
    planted: World, tmp_path: Path
) -> None:
    phase5 = tmp_path / "phase5"
    shutil.copytree(planted.phase5, phase5)
    table = pd.read_parquet(phase5 / "translation_summary.parquet")
    table[["rmse_b1", "rmse_b2"]] = table[["rmse_b2", "rmse_b1"]].to_numpy()
    table.to_parquet(phase5 / "translation_summary.parquet", index=False)
    out = _trained_copy(planted, tmp_path)
    with pytest.raises(ValueError, match="Phase 5"):
        run.main(_argv(planted, "--stage", "heldout", phase5=phase5, out=out))
    assert len((out / run.HELDOUT_LOG).read_text(encoding="utf-8").splitlines()) == 1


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


# ------------------------------------------------------------------ hand-built inputs


MADE_UP_LABELS = ("pace", "ORtg", "3PA share", "3P%", "all four")


def _env(pace: float, ortg: float, fg3_pct: float, share: float) -> dict[str, float]:
    return {"pace": pace, "ortg": ortg, "fg3_pct": fg3_pct, "fg3a_share": share}


def _pairs(
    stat: str,
    y: list[float],
    reg: list[float],
    rank: list[float],
    pace: list[float],
    raw: list[float],
    lo: list[float] | None = None,
    hi: list[float] | None = None,
) -> pd.DataFrame:
    """Held-out pairs with the unit columns the runner reads; one row per player."""
    n = len(y)
    return pd.DataFrame(
        {
            "stat": stat,
            "player_id": list(range(n)),
            "weight": [1.0] * n,
            "y": y,
            "pred_regression": reg,
            "pred_rank": rank,
            "pred_pace": pace,
            "pred_raw": raw,
            "lo": lo if lo is not None else [-1e9] * n,
            "hi": hi if hi is not None else [1e9] * n,
        }
    )


def _mse(pred: list[float], y: list[float]) -> float:
    return float(np.mean((np.array(pred) - np.array(y)) ** 2))


def _wilson_by_hand(k: int, n: int) -> tuple[float, float]:
    """Wilson score interval written out here, not imported from the runner's library."""
    z2 = TIE_Z * TIE_Z
    p = k / n
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = TIE_Z * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return centre - half, centre + half


# ------------------------------------------------------------------ what-if states (hand-built)


def test_made_up_pace_scales_every_stat_and_sets_pace_back() -> None:
    src = er.LeagueState(mean=18.0, env=_env(100.0, 110.0, 0.35, 0.30))
    tgt = er.LeagueState(mean=20.0, env=_env(110.0, 110.0, 0.36, 0.40))
    made = run.made_up_state("fga", ["pace"], src, tgt)
    assert made.mean == pytest.approx(20.0 * 100.0 / 110.0, rel=1e-12)
    assert made.env == {**tgt.env, "pace": 100.0}


def test_made_up_pace_moves_the_average_of_every_stat_by_the_same_ratio() -> None:
    src = er.LeagueState(mean=18.0, env=_env(100.0, 110.0, 0.35, 0.30))
    tgt = er.LeagueState(mean=20.0, env=_env(110.0, 110.0, 0.36, 0.40))
    for stat in COUNT_STATS:
        made = run.made_up_state(stat, ["pace"], src, tgt)
        assert made.mean == pytest.approx(tgt.mean * 100.0 / 110.0, rel=1e-12), stat


def test_made_up_ortg_scales_points_only() -> None:
    src = er.LeagueState(mean=18.0, env=_env(100.0, 110.0, 0.35, 0.30))
    tgt = er.LeagueState(mean=20.0, env=_env(100.0, 115.0, 0.36, 0.40))
    pts = run.made_up_state("pts", ["ortg"], src, tgt)
    assert pts.mean == pytest.approx(20.0 * 110.0 / 115.0, rel=1e-12)
    assert pts.env == {**tgt.env, "ortg": 110.0}
    fga = run.made_up_state("fga", ["ortg"], src, tgt)
    assert fga.mean == pytest.approx(20.0, rel=1e-12)


def test_made_up_share_scales_3pa_only_and_fg3_pct_keeps_every_mean() -> None:
    src = er.LeagueState(mean=18.0, env=_env(100.0, 110.0, 0.35, 0.30))
    tgt = er.LeagueState(mean=20.0, env=_env(100.0, 110.0, 0.36, 0.40))
    fg3a = run.made_up_state("fg3a", ["fg3a_share"], src, tgt)
    assert fg3a.mean == pytest.approx(20.0 * 0.30 / 0.40, rel=1e-12)
    assert run.made_up_state("fga", ["fg3a_share"], src, tgt).mean == pytest.approx(20.0)
    assert run.made_up_state("pts", ["fg3_pct"], src, tgt).mean == pytest.approx(20.0)
    assert run.made_up_state("fg3a", ["fg3_pct"], src, tgt).env["fg3_pct"] == 0.35


def test_made_up_all_four_gives_the_source_points_on_a_league_with_that_identity() -> None:
    """pts per 36 = pace x ORtg x 36 / (100 x 240) in both leagues, so undoing the inputs of
    1995-96 must return exactly the 1995-96 average."""

    def pts_avg(pace: float, ortg: float) -> float:
        return pace * ortg * 36.0 / (100.0 * 240.0)

    src = er.LeagueState(mean=pts_avg(100.0, 110.0), env=_env(100.0, 110.0, 0.35, 0.30))
    tgt = er.LeagueState(mean=pts_avg(96.0, 115.0), env=_env(96.0, 115.0, 0.36, 0.40))
    made = run.made_up_state("pts", list(er.ENV), src, tgt)
    assert made.mean == pytest.approx(src.mean, rel=1e-12)
    assert made.env == src.env


# ------------------------------------------------------------------ summary gains and verdicts


def test_summary_row_gains_and_verdicts_for_all_three_baselines_use_their_own_columns() -> None:
    y = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    noise = [0.5, -0.2, 0.3, -0.6, 0.1, 0.4]
    reg = [a + b for a, b in zip(y, noise, strict=True)]
    rank = [a + 10.0 * (-1.0) ** i for i, a in enumerate(y)]
    pace = list(y)
    raw = list(reg)
    row = run._summary_row("fga", _pairs("fga", y, reg, rank, pace, raw))
    assert row["rmse_regression"] == pytest.approx(math.sqrt(_mse(reg, y)), rel=1e-12)
    assert row["rmse_rank"] == pytest.approx(math.sqrt(_mse(rank, y)), rel=1e-12)
    assert row["rmse_pace"] == pytest.approx(0.0, abs=1e-12)
    assert row["gain_rank"] == pytest.approx(_mse(rank, y) - _mse(reg, y), rel=1e-9)
    assert row["gain_pace"] == pytest.approx(_mse(pace, y) - _mse(reg, y), rel=1e-9)
    assert row["gain_raw"] == pytest.approx(0.0, abs=1e-12)
    assert row["verdict_rank"] == "beats"
    assert row["verdict_pace"] == "loses to"
    assert row["verdict_raw"] == "ties"
    assert row["se_rank"] > 0 and row["se_pace"] > 0


def test_loss_sentence_names_different_losing_stats_per_baseline_exactly() -> None:
    summary = pd.DataFrame(
        {
            "stat": ["fga", "fg3a", "pts"],
            "verdict_rank": ["loses to", "beats", "beats"],
            "verdict_pace": ["beats", "loses to", "ties"],
            "verdict_raw": ["ties", "loses to", "beats"],
        }
    )
    assert run.loss_sentence(summary) == (
        "On held-out players the regression loses to rank matching (FGA), pace-only (3PA) "
        "and raw carry-over (3PA)."
    )
    assert run._counts_sentence(summary) == (
        "Counts over 3 stats: against rank matching it beats 2, ties 0 and loses to 1; "
        "against pace-only it beats 1, ties 1 and loses to 1; "
        "against raw carry-over it beats 1, ties 1 and loses to 1."
    )


def test_loss_sentence_leaves_out_baselines_without_a_loss_and_says_so() -> None:
    summary = pd.DataFrame(
        {
            "stat": ["fga", "fg3a"],
            "verdict_rank": ["loses to", "beats"],
            "verdict_pace": ["beats", "ties"],
            "verdict_raw": ["beats", "ties"],
        }
    )
    assert run.loss_sentence(summary) == (
        "On held-out players the regression loses to rank matching (FGA). "
        "It loses to no other baseline."
    )


def test_loss_sentence_when_no_baseline_is_lost_to() -> None:
    summary = pd.DataFrame(
        {
            "stat": ["fga"],
            "verdict_rank": ["beats"],
            "verdict_pace": ["ties"],
            "verdict_raw": ["beats"],
        }
    )
    assert run.loss_sentence(summary) == (
        "The regression loses to none of the three baselines on held-out players."
    )


def test_coverage_uses_each_stats_own_scale_and_counts_both_uncovered_sides() -> None:
    k = np.arange(10, dtype=float)
    fga_lo, fga_hi = k - 1.0, k + 1.0
    fga_lo[0] = 0.5  # y = 0 falls below its interval
    fga_hi[9] = 8.5  # y = 9 falls above its interval
    pts_y = 100.0 * k
    pts_lo, pts_hi = pts_y - 150.0, pts_y + 150.0
    pts_hi[0] = -50.0  # y = 0 falls above its interval
    fga = _pairs("fga", list(k), list(k), list(k), list(k), list(k), list(fga_lo), list(fga_hi))
    pts = _pairs(
        "pts", list(pts_y), list(pts_y), list(pts_y), list(pts_y), list(pts_y),
        list(pts_lo), list(pts_hi),
    )  # fmt: skip
    units = pd.concat([fga, pts], ignore_index=True)

    row = run._summary_row("fga", units.loc[units["stat"] == "fga"])
    assert (row["n"], row["n_covered"]) == (10, 8)
    assert row["coverage_lo"] == pytest.approx(_wilson_by_hand(8, 10)[0], rel=1e-12)
    assert row["coverage_hi"] == pytest.approx(_wilson_by_hand(8, 10)[1], rel=1e-12)
    assert run._summary_row("pts", units.loc[units["stat"] == "pts"])["n_covered"] == 9

    table = run.coverage_by_rank(units).set_index("group")
    assert (table.loc["top", "n"], table.loc["top", "n_covered"]) == (2, 1)
    assert (table.loc["rest", "n"], table.loc["rest", "n_covered"]) == (18, 16)
    assert table.loc["top", "coverage_lo"] == pytest.approx(_wilson_by_hand(1, 2)[0], rel=1e-12)
    assert table.loc["rest", "coverage_hi"] == pytest.approx(_wilson_by_hand(16, 18)[1], rel=1e-12)


# ------------------------------------------------------------------ suggestion and disagreement


def test_held_out_checks_split_disagreements_from_unconfirmed_ties() -> None:
    suggested = pd.DataFrame(
        {
            "stat": ["fga", "fg3a", "ast", "pts", "dreb"],
            "suggested": ["either", "regression", "regression", "rank", "either"],
        }
    )
    summary = pd.DataFrame(
        {
            "stat": ["fga", "fg3a", "ast", "pts", "dreb"],
            "verdict_rank": ["beats", "ties", "loses to", "ties", "ties"],
        }
    )
    disagree, tied = run._held_out_checks(suggested, summary)
    assert disagree == [
        "FGA (suggested either, held-out verdict against rank 'beats')",
        "AST (suggested regression, held-out verdict against rank 'loses to')",
    ]
    # A tie confirms "either" but not a definite suggestion: 3PA and PTS are listed, DREB is not.
    assert tied == ["3PA (suggested regression)", "PTS (suggested rank)"]


def _checks_text(world: World, verdicts: dict[str, str], suggestions: dict[str, str]) -> str:
    """Suggested section for given held-out verdicts and suggestions (default tie, either)."""
    summary = pd.read_parquet(world.out / "summary.parquet")
    summary["verdict_rank"] = [verdicts.get(s, "ties") for s in summary["stat"]]
    suggested = pd.read_parquet(world.out / "suggested.parquet")
    suggested["suggested"] = [suggestions.get(s, "either") for s in suggested["stat"]]
    payload = json.loads((world.models / "era_regression.json").read_text(encoding="utf-8"))
    cv = pd.read_parquet(world.out / "cv.parquet")
    held = run._HeldOut(summary=summary, coverage=pd.DataFrame(), record={})
    return run._suggested_section(payload, suggested, cv, held)


def test_suggested_section_prints_each_held_out_list_or_the_agreement(planted: World) -> None:
    agree = "Every suggestion agrees with the held-out verdict against rank."
    disagree = (
        "Suggestion and held-out verdict against rank disagree for: "
        "FGA (suggested regression, held-out verdict against rank 'loses to')."
    )
    tie = "Suggested but not confirmed on held-out players (tie): PTS (suggested regression)."
    both_verdicts = {"fga": "loses to", "pts": "ties"}
    both_suggestions = {"fga": "regression", "pts": "regression"}
    cases = {
        "both empty": ({}, {}, [agree], []),
        "disagreement alone": ({"fga": "loses to"}, {"fga": "regression"}, [disagree], [agree]),
        "tie alone": ({"pts": "ties"}, {"pts": "regression"}, [tie], [agree]),
        "both": (both_verdicts, both_suggestions, [disagree, tie], [agree]),
    }
    for name, (verdicts, suggestions, shown, hidden) in cases.items():
        text = _checks_text(planted, verdicts, suggestions)
        for sentence in shown:
            assert sentence in text, name
        for sentence in hidden:
            assert sentence not in text, name
    empty_text = _checks_text(planted, {}, {})
    assert disagree not in empty_text and tie not in empty_text


def test_suggested_gains_match_fit_regression_units_and_sign_matches_the_suggestion(
    planted: World,
) -> None:
    data = run._read_data(planted.db, planted.phase2, run._seasons())
    heldout = planted.heldout
    train = frozenset(int(p) for p in data.box["player_id"].unique()) - heldout
    eras = {s: ERA_OF[s] + 1 for s in SEASONS}
    suggested = pd.read_parquet(planted.out / "suggested.parquet").set_index("stat")
    for stat in COUNT_STATS:
        _, _, unit = er.fit_regression(
            data.box, stat, train, data.env, data.means[stat], eras, seed=SEED
        )
        weights = unit["weight"].to_numpy(dtype=np.float64)
        err_rank = (unit["pred_rank"] - unit["y"]).to_numpy(dtype=np.float64) ** 2
        err_reg = (unit["pred_regression"] - unit["y"]).to_numpy(dtype=np.float64) ** 2
        gain = float(np.average(err_rank, weights=weights) - np.average(err_reg, weights=weights))
        row = suggested.loc[stat]
        assert row["gain"] == pytest.approx(gain, rel=1e-9, abs=1e-12), stat
        assert row["suggested"] == run.suggest_method(gain, float(row["se"])), stat
        if row["suggested"] == "regression":
            assert gain > 0, stat
        if row["suggested"] == "rank":
            assert gain < 0, stat


@pytest.fixture(scope="module")
def train_units(planted: World) -> dict[str, pd.DataFrame]:
    """Training-CV units of every stat, refitted here with the public fitting function."""
    data = run._read_data(planted.db, planted.phase2, run._seasons())
    train = frozenset(int(p) for p in data.box["player_id"].unique()) - planted.heldout
    eras = {s: ERA_OF[s] + 1 for s in SEASONS}
    return {
        stat: er.fit_regression(data.box, stat, train, data.env, data.means[stat], eras, seed=SEED)[
            2
        ]
        for stat in COUNT_STATS
    }


def _rmse_of(unit: pd.DataFrame, col: str) -> float:
    err = (unit[col] - unit["y"]).to_numpy(dtype=np.float64) ** 2
    return math.sqrt(float(np.average(err, weights=unit["weight"].to_numpy(dtype=np.float64))))


def test_pace_only_sentence_names_the_stats_where_pace_has_the_lowest_cv_rmse(
    planted: World, train_units: dict[str, pd.DataFrame]
) -> None:
    best = []
    suggested = pd.read_parquet(planted.out / "suggested.parquet").set_index("stat")
    for stat in COUNT_STATS:
        unit = train_units[stat]
        pace, reg, rank = (_rmse_of(unit, c) for c in ("pred_pace", "pred_regression", "pred_rank"))
        assert suggested.loc[stat, "rmse_pace"] == pytest.approx(pace, rel=1e-9), stat
        assert suggested.loc[stat, "rmse_regression"] == pytest.approx(reg, rel=1e-9), stat
        if pace < min(reg, rank):
            best.append(run.STAT_LABELS[stat])
    expected = (
        f"Pace-only has the lowest training CV RMSE for: {', '.join(best)}."
        if best
        else "Pace-only has the lowest training CV RMSE for no stat."
    )
    assert expected in planted.report_train


def _states(data: run._Data, stat: str) -> tuple[er.LeagueState, er.LeagueState]:
    return (
        er.league_state(data.env, data.means[stat], SOURCE),
        er.league_state(data.env, data.means[stat], TARGET),
    )


def _expected_made_up(
    stat: str, scenario: str, src: er.LeagueState, tgt: er.LeagueState
) -> er.LeagueState:
    """The scenario table written out directly: which inputs go back, and which averages move."""
    keys = {
        "pace": ("pace",),
        "ORtg": ("ortg",),
        "3PA share": ("fg3a_share",),
        "3P%": ("fg3_pct",),
        "all four": ("pace", "ortg", "fg3a_share", "fg3_pct"),
    }[scenario]
    factor = 1.0
    if "pace" in keys:
        factor *= src.env["pace"] / tgt.env["pace"]
    if "ortg" in keys and stat == "pts":
        factor *= src.env["ortg"] / tgt.env["ortg"]
    if "fg3a_share" in keys and stat == "fg3a":
        factor *= src.env["fg3a_share"] / tgt.env["fg3a_share"]
    env = {k: (src.env[k] if k in keys else tgt.env[k]) for k in er.ENV}
    return er.LeagueState(mean=tgt.mean * factor, env=env)


def _models(world: World) -> dict[str, er.EraRegression]:
    payload = json.loads((world.models / "era_regression.json").read_text(encoding="utf-8"))
    return {s: er.EraRegression.from_dict(payload["models"][s]) for s in COUNT_STATS}


def test_whatif_rows_equal_predict_on_states_built_here(planted: World) -> None:
    data = run._read_data(planted.db, planted.phase2, run._seasons())
    models = _models(planted)
    whatif = pd.read_parquet(planted.out / "whatif.parquet")
    made_up = [f"{label} at {SOURCE}" for label in MADE_UP_LABELS]
    assert set(whatif["scenario"]) == {*(str(s) for s in WHATIF), *made_up}
    rates = {stat: et.rates(data.box, stat) for stat in COUNT_STATS}
    for r in whatif.to_dict("records"):
        stat = r["stat"]
        src, tgt = _states(data, stat)
        if r["kind"] == "season":
            state = er.league_state(data.env, data.means[stat], r["scenario"])
        else:
            label = r["scenario"].removesuffix(f" at {SOURCE}")
            state = _expected_made_up(stat, label, src, tgt)
        row = rates[stat].loc[
            (rates[stat]["season"] == SOURCE) & (rates[stat]["player_id"] == JORDAN)
        ]
        point, lo, hi = models[stat].predict(
            float(row["rate"].iloc[0]), float(row["weight"].iloc[0]), src, state
        )
        assert r["league_average"] == pytest.approx(state.mean, rel=1e-12), (r["scenario"], stat)
        assert r["point"] == pytest.approx(point, rel=1e-9), (r["scenario"], stat)
        assert r["lo"] == pytest.approx(lo, rel=1e-9), (r["scenario"], stat)
        assert r["hi"] == pytest.approx(hi, rel=1e-9), (r["scenario"], stat)
        assert r["lo"] <= r["point"] <= r["hi"]
        assert r["env_pace"] == pytest.approx(state.env["pace"], rel=1e-12)


def test_totals_equal_predict_at_the_average_and_at_twice_it(planted: World) -> None:
    data = run._read_data(planted.db, planted.phase2, run._seasons())
    models = _models(planted)
    totals = pd.read_parquet(planted.out / "totals.parquet").set_index("stat")
    for stat in COUNT_STATS:
        src, tgt = _states(data, stat)
        r = et.rates(data.box, stat)
        minutes = float(np.median(r.loc[r["season"] == SOURCE, "weight"]))
        avg, _, _ = models[stat].predict(src.mean, minutes, src, tgt)
        double, _, _ = models[stat].predict(2.0 * src.mean, minutes, src, tgt)
        assert totals.loc[stat, "point_average"] == pytest.approx(avg, rel=1e-9), stat
        assert totals.loc[stat, "point_double"] == pytest.approx(double, rel=1e-9), stat
        assert totals.loc[stat, "source_mean"] == pytest.approx(src.mean, rel=1e-12), stat
        assert totals.loc[stat, "target_mean"] == pytest.approx(tgt.mean, rel=1e-12), stat
        assert totals.loc[stat, "minutes"] == pytest.approx(minutes, rel=1e-12), stat


def test_example_is_the_top_eight_team_players_with_rank_refs_from_training_only(
    planted: World,
) -> None:
    data = run._read_data(planted.db, planted.phase2, run._seasons())
    models = _models(planted)
    players = planted.players
    team = players.loc[
        (players["season"] == SOURCE)
        & (players["team_id"] == run.EXAMPLE_TEAM)
        & (players["min"] > 0)
    ].sort_values(["min", "player_id"], ascending=[False, True])
    expected_ids = list(team["player_id"].astype(int).head(run.EXAMPLE_TOP))
    example = pd.read_parquet(planted.out / "example.parquet")
    assert sorted(set(example["player_id"])) == sorted(expected_ids)
    train = set(int(p) for p in players["player_id"]) - planted.heldout
    for stat in COUNT_STATS:
        src, tgt = _states(data, stat)
        r = et.rates(data.box, stat)
        refs = et.build_refs(r, train)
        for row in example.loc[example["stat"] == stat].to_dict("records"):
            pid = int(row["player_id"])
            src_row = r.loc[(r["season"] == SOURCE) & (r["player_id"] == pid)].iloc[0]
            rate, minutes = float(src_row["rate"]), float(src_row["weight"])
            point, lo, hi = models[stat].predict(rate, minutes, src, tgt)
            assert row["reg_point"] == pytest.approx(point, rel=1e-9), (stat, pid)
            assert row["reg_lo"] == pytest.approx(lo, rel=1e-9), (stat, pid)
            assert row["reg_hi"] == pytest.approx(hi, rel=1e-9), (stat, pid)
            assert row["reg_lo"] <= row["reg_point"] <= row["reg_hi"]
            if pid in planted.heldout:
                u = refs[SOURCE].outsider_midrank([rate], [minutes])
            else:
                u = refs[SOURCE].member_midrank([rate])
            rank = float(refs[TARGET].quantile(u)[0])
            assert row["rank_point"] == pytest.approx(rank, rel=1e-9), (stat, pid)
            assert row["member"] == (pid not in planted.heldout)


def test_worked_example_rates_show_one_decimal_and_stl_blk_two(planted: World) -> None:
    section = planted.report_train.split("## 7. Worked example")[1].split("## 8.")[0]
    assert "(team " not in section
    assert f"{run.EXAMPLE_TEAM_NAME}," in section
    decimals = {}
    for line in section.splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) == 6 and cells[2] in run.STAT_LABELS.values():
            decimals[cells[2]] = len(cells[3].split(".")[1])
    assert decimals["FGA"] == 1 and decimals["PTS"] == 1
    assert decimals["STL"] == 2 and decimals["BLK"] == 2


def test_report_tables_follow_count_stats_order(planted: World) -> None:
    positions = [planted.report_train.index(f"| {run.STAT_LABELS[s]} |") for s in COUNT_STATS]
    assert positions == sorted(positions)


# ------------------------------------------------------------------ report text and guards


def test_widening_percent_prints_zero_and_is_named_when_distance_term_is_almost_zero(
    planted: World,
) -> None:
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    payload["models"]["fta"]["var_coef"]["distance"] = 1e-12
    totals = pd.read_parquet(planted.out / "totals.parquet")
    text = run._coefficients_section(payload, totals)
    flat_line = [line for line in text.splitlines() if "widens by less than 0.5%" in line]
    assert len(flat_line) == 1 and "FTA" in flat_line[0].split("for: ")[1]
    assert "FGA" not in flat_line[0].split("for: ")[1]
    fta_line = [line for line in text.splitlines() if line.startswith("| FTA |")][0]
    fga_line = [line for line in text.splitlines() if line.startswith("| FGA |")][0]
    assert fta_line.endswith("| 0% |")
    assert not fga_line.endswith("| 0% |")


def test_disclosure_risks_and_limits_are_in_the_report(planted: World) -> None:
    assert "Disclosure: these held-out players were already scored" in planted.report_heldout
    assert "Risks:" in planted.report_heldout
    assert "## 9. Limits" in planted.report_heldout
    assert "Held-out runs recorded in heldout_runs.jsonl: 1." in planted.report_heldout


def test_log_whose_last_line_has_another_sha_is_not_shown(planted: World, tmp_path: Path) -> None:
    out = tmp_path / "out"
    shutil.copytree(planted.out, out)
    record = json.loads((out / run.HELDOUT_LOG).read_text(encoding="utf-8").splitlines()[-1])
    record["fit_sha256"] = "0" * 64
    (out / run.HELDOUT_LOG).write_text(json.dumps(record) + "\n", encoding="utf-8")
    text = run.render_report(out, planted.models)
    assert "Held-out: not run yet for this model." in text
    assert "## 3. Held-out\n\nHeld-out: not run yet" in text
    assert "Held-out stage: not run for this model." in text


def test_second_heldout_run_appends_a_line_and_both_lines_are_kept(
    planted: World, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    shutil.copytree(planted.out, out)
    report = tmp_path / "report.md"
    assert run.main(_argv(planted, "--stage", "heldout", out=out, report=report)) == 0
    lines = (out / run.HELDOUT_LOG).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    shas = {json.loads(line)["fit_sha256"] for line in lines}
    assert shas == {json.loads(lines[0])["fit_sha256"]}
    assert "Held-out runs recorded in heldout_runs.jsonl: 2." in report.read_text(encoding="utf-8")


def _phase5_frames(rmse: float, pairs: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    units = pd.concat(
        [_pairs(stat, [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], [0.0, 1.0])
         .assign(stat=stat) for stat in COUNT_STATS],
        ignore_index=True,
    )  # fmt: skip
    summary = pd.DataFrame(
        [
            {
                "stat": stat,
                "n_pairs": pairs,
                "rmse_model": rmse,
                "rmse_b1": 0.0,
                "rmse_b2": 0.0,
            }
            for stat in COUNT_STATS
        ]
    )
    return units, summary


def test_phase5_check_passes_on_equal_numbers_and_refuses_a_pair_count_or_rmse_gap() -> None:
    units, summary = _phase5_frames(rmse=0.0, pairs=2)
    run._check_phase5(units, summary)
    _, short = _phase5_frames(rmse=0.0, pairs=3)
    with pytest.raises(ValueError, match="held-out pairs, Phase 5 has 3"):
        run._check_phase5(units, short)
    _, off = _phase5_frames(rmse=0.5, pairs=2)
    with pytest.raises(ValueError, match="differs from Phase 5"):
        run._check_phase5(units, off)


def test_heldout_writes_nothing_when_a_train_table_is_missing(
    planted: World, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    shutil.copytree(planted.out, out)
    (out / "suggested.parquet").unlink()
    (out / "summary.parquet").unlink()
    (out / run.HELDOUT_LOG).unlink()
    report = tmp_path / "report.md"
    with pytest.raises(FileNotFoundError, match="suggested.parquet"):
        run.main(_argv(planted, "--stage", "heldout", out=out, report=report))
    assert not (out / "summary.parquet").exists()
    assert not (out / run.HELDOUT_LOG).exists()
    assert not report.exists()


def test_report_summary_opens_with_the_loss_sentence_then_the_counts(planted: World) -> None:
    paragraphs = planted.report_heldout.split("## 1. Summary\n\n")[1].split("\n\n")
    assert paragraphs[0].startswith("On held-out players the regression loses to") or (
        paragraphs[0] == "The regression loses to none of the three baselines on held-out players."
    )
    assert paragraphs[1].startswith(f"Counts over {len(COUNT_STATS)} stats: against rank matching")


def test_widening_matches_the_stated_formula_for_fga(planted: World) -> None:
    """Sigma at the 1992-93 to 2003-04 distance over sigma at distance zero, written out here."""
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    model = payload["models"]["fga"]
    vc = model["var_coef"]
    vc["inv_minutes"] = 3.0  # a non-zero minutes term, so the test sees how it enters sigma
    totals = pd.read_parquet(planted.out / "totals.parquet").set_index("stat").loc["fga"]
    h = 2.0 * et.MINUTES_UNIT / float(totals["minutes"])
    point = float(totals["point_average"])
    base = vc["const"] + vc["inv_minutes"] * h + vc["rank_sq"] * point**2
    src, tgt = payload["league_env"][SOURCE], payload["league_env"][TARGET]
    terms = [((tgt[k] - src[k]) / model["env_sd"][k]) ** 2 for k in er.ENV]
    means = payload["league_means"]["fga"]
    terms.append(((means[TARGET] - means[SOURCE]) / model["mean_sd"]) ** 2)
    distance = math.sqrt(sum(terms) / (len(er.ENV) + 1))
    expected = 100.0 * (math.sqrt((base + vc["distance"] * distance) / base) - 1.0)
    assert run._widening_percent(payload, "fga", totals) == pytest.approx(expected, rel=1e-12)


def test_coefficients_table_prints_the_widening_percent_rounded(planted: World) -> None:
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    totals = pd.read_parquet(planted.out / "totals.parquet").set_index("stat").loc["fga"]
    shown = run._widening_percent(payload, "fga", totals)
    fga_line = [line for line in planted.report_train.splitlines() if line.startswith("| FGA |")]
    assert fga_line[0].endswith(f"| {shown:.0f}% |")


def test_same_reason_names_the_inputs_when_the_stat_uses_them() -> None:
    zero = {k: 0.0 for k in er.ENV}
    weighted = {**zero, "pace": 0.5}
    ref = {"league_average": 20.0}
    unused = run._same_reason(
        {"league_average": 20.0, "changed": "ortg"}, ref, {"env_coef": zero, "env_rel_coef": zero}
    )
    assert unused == (
        "their own league average did not move and their model does not use the changed input"
    )
    used = run._same_reason(
        {"league_average": 20.0, "changed": "pace"},
        ref,
        {"env_coef": weighted, "env_rel_coef": zero},
    )
    assert (
        used
        == "their league average or model uses the changed input, yet the rate is the same to 1e-9"
    )
    moved = run._same_reason(
        {"league_average": 19.0, "changed": "pace"}, ref, {"env_coef": zero, "env_rel_coef": zero}
    )
    assert moved == used


def test_heldout_rmse_table_shows_each_columns_own_value(planted: World) -> None:
    summary = pd.read_parquet(planted.out / "summary.parquet").set_index("stat")
    phase5 = pd.read_parquet(planted.phase5 / "translation_summary.parquet").set_index("stat")
    section = planted.report_heldout.split("## 3. Held-out")[1].split("## 4. Sensitivity")[0]
    row = next(line for line in section.splitlines() if line.startswith("| FGA |"))
    cells = [c.strip() for c in row.split("|")[1:-1]]
    assert cells[3:] == [
        fmt(summary.loc["fga", "rmse_regression"]),
        fmt(summary.loc["fga", "rmse_rank"]),
        fmt(summary.loc["fga", "rmse_pace"]),
        fmt(summary.loc["fga", "rmse_raw"]),
    ]
    assert summary.loc["fga", "rmse_rank"] == pytest.approx(phase5.loc["fga", "rmse_model"])
    assert summary.loc["fga", "rmse_pace"] == pytest.approx(phase5.loc["fga", "rmse_b2"])
    assert summary.loc["fga", "rmse_raw"] == pytest.approx(phase5.loc["fga", "rmse_b1"])


# ------------------------------------------------------------------ rendered tables and limits


def _table(text: str, header_prefix: str) -> list[list[str]]:
    """Cells of each row of the markdown table whose header line starts with ``header_prefix``."""
    lines = text.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(header_prefix))
    rows = []
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        rows.append([c.strip() for c in line.split("|")[1:-1]])
    return rows


def _english(items: list[str]) -> str:
    """'A', 'A and B', 'A, B and C' written out in the test, not taken from the runner."""
    if len(items) < 2:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _section(text: str, heading: str, next_heading: str) -> str:
    return text.split(heading)[1].split(next_heading)[0]


def test_comparison_rows_show_each_baselines_own_gain(planted: World) -> None:
    summary = pd.read_parquet(planted.out / "summary.parquet").set_index("stat")
    section = _section(planted.report_heldout, "## 3. Held-out", "## 4. Sensitivity")
    rows = {r[0]: r for r in _table(section, "| Stat | vs rank |")}
    for stat in ("fga", "dreb"):
        row = summary.loc[stat]
        expected = [run.STAT_LABELS[stat]]
        for key in ("rank", "pace", "raw"):
            expected.append(
                f"{fmt_diff(row[f'gain_{key}'])} (SE {fmt_diff(row[f'se_{key}'])}, "
                f"z {fmt(row[f'z_{key}'], '.2f')}) {row[f'verdict_{key}']}"
            )
        assert rows[run.STAT_LABELS[stat]] == expected, stat


def test_suggested_rows_show_each_stats_gain_and_its_own_suggestion(planted: World) -> None:
    suggested = pd.read_parquet(planted.out / "suggested.parquet").set_index("stat")
    section = _section(planted.report_train, "## 6. Training CV", "## 7.")
    rows = {r[0]: r for r in _table(section, "| Stat | Lambda |")}
    assert len(rows) == len(COUNT_STATS)
    for stat in COUNT_STATS:
        row = suggested.loc[stat]
        cells = rows[run.STAT_LABELS[stat]]
        assert cells[5] == (
            f"{fmt_diff(row['gain'])} (SE {fmt_diff(row['se'])}, z {fmt(row['z'], '.2f')})"
        ), stat
        assert cells[6] == row["suggested"], stat


def test_example_rows_show_the_source_rate_regression_interval_and_rank(planted: World) -> None:
    example = pd.read_parquet(planted.out / "example.parquet")
    section = _section(planted.report_train, "## 7. Worked example", "## 8.")
    expected = []
    for r in example.to_dict("records"):
        dec = ".2f" if r["stat"] in ("stl", "blk") else ".1f"
        expected.append(
            [
                r["player_name"],
                "in training data" if r["member"] else "held out",
                run.STAT_LABELS[r["stat"]],
                fmt(r["source_rate"], dec),
                f"{fmt(r['reg_point'], dec)} {interval(r['reg_lo'], r['reg_hi'], dec)}",
                fmt(r["rank_point"], dec),
            ]
        )
    assert _table(section, "| Player | Status |") == expected


def test_whatif_rows_show_each_point_with_its_own_interval(planted: World) -> None:
    whatif = pd.read_parquet(planted.out / "whatif.parquet")
    section = _section(planted.report_train, "## 8. What-if", "## 9.")
    stats = list(COUNT_STATS)
    by_cell = {(r["scenario"], r["stat"]): r for r in whatif.to_dict("records")}
    scenarios = list(dict.fromkeys(whatif["scenario"]))
    dec = {s: ".2f" if s in ("stl", "blk") else ".1f" for s in stats}
    expected = [
        [
            f"observed {SOURCE}",
            *(fmt(by_cell[(scenarios[0], s)]["source_rate"], dec[s]) for s in stats),
        ]
    ]
    for scenario in scenarios:
        row = [scenario]
        for s in stats:
            r = by_cell[(scenario, s)]
            target = by_cell[(TARGET, s)]
            text = f"{fmt(r['point'], dec[s])} {interval(r['lo'], r['hi'], dec[s])}"
            if scenario != TARGET and abs(r["point"] - target["point"]) < 1e-9:
                same_interval = (
                    abs(r["lo"] - target["lo"]) < 1e-9 and abs(r["hi"] - target["hi"]) < 1e-9
                )
                text += f" (= {TARGET}, same interval)" if same_interval else f" (= {TARGET})"
            row.append(text)
        expected.append(row)
    assert _table(section, "| Scenario |") == expected


def test_same_point_cells_keep_their_interval_and_each_scenario_lists_its_stats_once(
    planted: World,
) -> None:
    whatif = pd.read_parquet(planted.out / "whatif.parquet")
    by_cell = {(r["scenario"], r["stat"]): r for r in whatif.to_dict("records")}
    section = _section(planted.report_train, "## 8. What-if", "## 9.")
    checked = 0
    for scenario in dict.fromkeys(whatif.loc[whatif["kind"] == "made-up league", "scenario"]):
        same = [
            s
            for s in COUNT_STATS
            if abs(by_cell[(scenario, s)]["point"] - by_cell[(TARGET, s)]["point"]) < 1e-9
        ]
        if not same:
            continue
        checked += len(same)
        lines = [
            line
            for line in section.splitlines()
            if line.startswith(f"- {scenario}: ") and " keep the " in line
        ]
        assert len(lines) == 1, scenario
        labels = _english([run.STAT_LABELS[s] for s in same])
        assert lines[0].startswith(f"- {scenario}: {labels} keep the {TARGET} point (")
    assert checked > 0
    assert f"Cells marked (= {TARGET}) have the same point. Their interval differs" in section


def test_whatif_intro_gives_both_leagues_3p_pct_from_the_model_file(planted: World) -> None:
    env = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))[
        "league_env"
    ]
    sentence = (
        f"League 3P% was {env[SOURCE]['fg3_pct']:.1%} in {SOURCE} and "
        f"{env[TARGET]['fg3_pct']:.1%} in {TARGET}, so the 3P% row barely differs from {TARGET}."
    )
    assert sentence in planted.report_train


def test_made_up_all_four_sentence_names_the_move_and_the_either_band(planted: World) -> None:
    assert (
        "The move comes from the changed league average, plus the partial effect of the changed "
        "input where the model keeps the extra averages."
    ) in planted.report_train
    assert "use only that input's partial effect" not in planted.report_train
    either = (
        '"Either" means the gap between regression and rank is too small to call '
        f"(within {TIE_Z} SE), so use either one."
    )
    assert either in planted.report_train


def test_age_line_is_written_once_in_the_report(planted: World) -> None:
    assert planted.report_train.count("fitted as extra terms of their own") == 1


def test_limits_items_are_stated_by_their_text(planted: World) -> None:
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    env = payload["league_env"]
    with_pace = sum(1 for v in env.values() if v["pace"] is not None)
    no_pace = [s for s, v in env.items() if v["pace"] is None]
    limits = _section(planted.report_heldout, "## 9. Limits", "## 10.")
    expected = [
        f"Only {with_pace} seasons carry the extra league averages, few for {len(er.ENV)} extra "
        "effects, so those effects are weakly pinned down.",
        f"Seasons without pace, excluded (no pair uses them): {', '.join(no_pace) or 'none'}.",
        f"Scaling 3PA by the league ratio would overshoot: its fitted stretch is "
        f"{payload['models']['fg3a']['stretch']:.2f}, well below 1. That is why the stretch is "
        "fitted and not set to 1.",
        "Each stat is fitted alone. Translated points are not forced to agree with FGA, FTA or "
        "3P%.",
        "Rates are per 36 minutes, not per game.",
        "The interval is for a season's observed rate, not for a player's true talent.",
        "33 comparisons (11 stats x 3 baselines) are reported with no correction for multiplicity.",
        "Risks: ageing and league trends both move with time.",
        "Data tier: box (game logs) only.",
        "Held-out runs recorded in heldout_runs.jsonl: 1.",
        "A made-up league far from any real season is extrapolation",
        "the stats that print 0% there widen by less than 0.5%.",
    ]
    for item in expected:
        assert item in limits, item


def test_thin_season_limit_names_the_team_games_from_the_model(
    planted: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(run, "THIN_SEASONS", (SEASONS[1],))
    env = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))[
        "league_env"
    ]
    text = run.render_report(planted.out, planted.models)
    assert f"Thin season: {SEASONS[1]} has {env[SEASONS[1]]['n_used']} team-games" in text


def test_phase5_rank_loss_to_pace_is_read_from_its_gain_and_se(tmp_path: Path) -> None:
    rows = []
    for stat in COUNT_STATS:
        gain, se = {"fga": (-0.5, 0.1), "dreb": (0.5, 0.1), "pts": (-0.01, 0.1)}.get(
            stat, (0.0, 1.0)
        )
        rows.append({"stat": stat, "gain_b2": gain, "se_b2": se})
    pd.DataFrame(rows).to_parquet(tmp_path / "translation_summary.parquet", index=False)
    assert run._phase5_rank_lost_to_pace(tmp_path) == ["fga"]


def test_disclosure_names_the_phase5_stats_where_rank_lost_to_pace(planted: World) -> None:
    phase5 = pd.read_parquet(planted.phase5 / "translation_summary.parquet").set_index("stat")
    lost = [
        s
        for s in COUNT_STATS
        if verdict(phase5.loc[s, "gain_b2"], phase5.loc[s, "se_b2"]) == "loses to"
    ]
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    assert payload["phase5_rank_lost_to_pace"] == lost
    labels = _english([run.STAT_LABELS[s] for s in lost])
    clause = (
        f"rank lost to pace-only on some stats there ({labels})"
        if lost
        else "rank lost to pace-only on no stat there"
    )
    assert clause in planted.report_heldout


def test_log_line_is_written_before_the_tables(
    planted: World, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    out = tmp_path / "out"
    shutil.copytree(planted.out, out)
    (out / run.HELDOUT_LOG).unlink()

    def fail(*_: object, **__: object) -> None:
        raise RuntimeError("disk full")

    monkeypatch.setattr(run, "write_parquet", fail)
    with pytest.raises(RuntimeError, match="disk full"):
        run.main(_argv(planted, "--stage", "heldout", out=out, report=tmp_path / "r.md"))
    lines = (out / run.HELDOUT_LOG).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["fit_sha256"] == _sha(
        json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    )


def _model_copy(world: World, tmp_path: Path, edit: Any) -> Path:
    """A models folder with the world's model file after ``edit`` changed its payload."""
    payload = json.loads((world.models / "era_regression.json").read_text(encoding="utf-8"))
    edit(payload)
    models = tmp_path / "models"
    models.mkdir()
    (models / "era_regression.json").write_text(json.dumps(payload), encoding="utf-8")
    return models


def test_limits_count_only_the_seasons_that_carry_pace(planted: World, tmp_path: Path) -> None:
    def drop_first_pace(payload: dict[str, Any]) -> None:
        payload["league_env"][SEASONS[0]]["pace"] = None

    models = _model_copy(planted, tmp_path, drop_first_pace)
    text = run.render_report(planted.out, models)
    n = len(SEASONS)
    assert (
        f"Only {n - 1} seasons carry the extra league averages, few for {len(er.ENV)} extra" in text
    )
    assert f"Seasons without pace, excluded (no pair uses them): {SEASONS[0]}." in text


def test_disclosure_lists_the_phase5_stats_when_rank_lost_to_pace(
    planted: World, tmp_path: Path
) -> None:
    def rank_lost_twice(payload: dict[str, Any]) -> None:
        payload["phase5_rank_lost_to_pace"] = ["fga", "dreb"]

    models = _model_copy(planted, tmp_path, rank_lost_twice)
    text = run.render_report(planted.out, models)
    assert "rank lost to pace-only on some stats there (FGA and DREB)" in text


def test_same_interval_explanation_is_printed_only_when_a_cell_has_it(planted: World) -> None:
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    whatif = pd.read_parquet(planted.out / "whatif.parquet")
    lead = f"Cells marked (= {TARGET}) have the same point. Their interval differs"
    explanation = "stat's interval does not depend on the league distance"
    with_cells = run._whatif_section(payload, whatif)
    assert f"(= {TARGET}, same interval)" in with_cells
    assert lead in with_cells and explanation in with_cells
    # Move every made-up cell's interval off the target's, so no cell says same interval.
    apart = whatif.copy()
    made_up = apart["kind"] == "made-up league"
    apart.loc[made_up, "lo"] = apart.loc[made_up, "lo"] + 1.0
    without = run._whatif_section(payload, apart)
    assert "same interval" not in without
    assert explanation not in without
    assert lead in without


# ------------------------------------------------------------------ sensitivity checks (R6)


def _hashes(folder: Path) -> dict[str, str]:
    """SHA-256 of every file in ``folder``, by name."""
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.iterdir())
        if p.is_file()
    }


@pytest.fixture(scope="module")
def sensitive(planted: World, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The planted run with the sensitivity stage, in a copy of its output folder."""
    base = tmp_path_factory.mktemp("sensitivity")
    out = base / "out"
    shutil.copytree(planted.out, out)
    report = base / "report.md"
    assert run.main(_argv(planted, "--stage", "sensitivity", out=out, report=report)) == 0
    return out


def _logs(db: Path) -> pd.DataFrame:
    """Player-game rows of the planted league, read here for the brute-force checks."""
    con = duckdb.connect(str(db), read_only=True)
    try:
        return con.execute(
            "SELECT season, player_id, fg3m, fg3a, fga FROM raw_leaguegamelog__p "
            'WHERE season = any(?) AND "min" > 0',
            [SEASONS],
        ).df()
    finally:
        con.close()


def _mean_without(box: pd.DataFrame, stat: str, season: str, player: int) -> float:
    """The league average per 36 of ``stat`` in ``season`` with ``player`` taken out."""
    rows = box[(box["season"] == season) & (box["player_id"] != player)]
    rows = rows[rows[f"min_{stat}"] > 0]
    return float(36.0 * rows[stat].sum() / rows[f"min_{stat}"].sum())


def _env_without(data: run._Data, logs: pd.DataFrame, season: str, player: int) -> dict[str, float]:
    """The four environment inputs of ``season`` with ``player``'s player-game rows taken out."""
    rest = logs[(logs["season"] == season) & (logs["player_id"] != player)]
    pct = rest.dropna(subset=["fg3m", "fg3a"])
    share = rest.dropna(subset=["fg3a", "fga"])
    values = {
        "pace": float(data.env.loc[season, "pace"]),
        "ortg": float(data.env.loc[season, "ortg"]),
        "fg3_pct": float(pct["fg3m"].sum() / pct["fg3a"].sum()),
        "fg3a_share": float(share["fg3a"].sum() / share["fga"].sum()),
    }
    return {k: values[k] for k in er.ENV}


def _gain(y: np.ndarray, w: np.ndarray, reg: np.ndarray, base: np.ndarray) -> float:
    """Mean squared-error advantage of the regression over the baseline, weighted."""
    return float(np.sum(w * (base - y) ** 2 - w * (reg - y) ** 2) / w.sum())


def _cr1(values: np.ndarray, groups: np.ndarray) -> float:
    """Variance of the mean of ``values`` clustered by ``groups``, with the CR1 factor."""
    n = len(values)
    g = len(np.unique(groups))
    sums = pd.Series(values - values.mean()).groupby(groups).sum().to_numpy()
    return g / (g - 1) * float(np.sum(sums**2)) / n**2


def _sens_gain(table: pd.DataFrame, check: str, stat: str, key: str) -> pd.Series:
    row = table.loc[
        (table["check"] == check) & (table["stat"] == stat) & (table["baseline"] == key)
    ]
    assert len(row) == 1
    return row.iloc[0]


def test_sensitivity_writes_its_own_files_and_changes_no_existing_one(
    planted: World, sensitive: Path
) -> None:
    before = _hashes(planted.out)
    after = _hashes(sensitive)
    assert "sensitivity.parquet" in after and "sensitivity.json" in after
    for name, digest in before.items():
        assert after[name] == digest, name
    assert _hashes(planted.out) == before


def test_own_player_out_matches_a_brute_force_recount(planted: World, sensitive: Path) -> None:
    data = run._read_data(planted.db, planted.phase2, run._seasons())
    models = _models(planted)
    assert math.isfinite(models["pts"].lam)  # a finite lambda lets the league averages matter
    logs = _logs(planted.db)
    units = pd.read_parquet(planted.out / "units.parquet")
    table = pd.read_parquet(sensitive / "sensitivity.parquet")
    for stat in ("fga", "dreb", "pts"):
        u = units.loc[units["stat"] == stat]
        pred = []
        for row in u.itertuples():
            src = er.LeagueState(
                mean=_mean_without(data.box, stat, row.season_s, row.player_id),
                env=_env_without(data, logs, row.season_s, row.player_id),
            )
            tgt = er.LeagueState(
                mean=_mean_without(data.box, stat, row.season_t, row.player_id),
                env=_env_without(data, logs, row.season_t, row.player_id),
            )
            point, _, _ = models[stat].predict(float(row.pred_raw), 10.0, src, tgt)
            pred.append(point)
        y = u["y"].to_numpy(dtype=np.float64)
        w = u["weight"].to_numpy(dtype=np.float64)
        expected = _gain(y, w, np.array(pred), u["pred_rank"].to_numpy(dtype=np.float64))
        row = _sens_gain(table, "own_player_out", stat, "rank")
        assert row["gain"] == pytest.approx(expected, rel=1e-9), stat


def test_training_averages_match_a_direct_refit(planted: World, sensitive: Path) -> None:
    data = run._read_data(planted.db, planted.phase2, run._seasons())
    split = run._split(data.box, SEED)
    eras = {s: ERA_OF[s] + 1 for s in SEASONS}
    logs = _logs(planted.db)
    train_logs = logs[logs["player_id"].isin(split.train)]
    train_box = data.box[data.box["player_id"].isin(split.train)]
    table = pd.read_parquet(sensitive / "sensitivity.parquet")
    units = pd.read_parquet(planted.out / "units.parquet")
    for stat in ("fga", "dreb", "pts"):
        rows = train_box[train_box[f"min_{stat}"] > 0].groupby("season")
        means = 36.0 * rows[stat].sum() / rows[f"min_{stat}"].sum()
        pct = train_logs.dropna(subset=["fg3m", "fg3a"]).groupby("season")
        share = train_logs.dropna(subset=["fg3a", "fga"]).groupby("season")
        env = data.env.copy()
        env["fg3_pct"] = (pct["fg3m"].sum() / pct["fg3a"].sum()).reindex(env.index)
        env["fg3a_share"] = (share["fg3a"].sum() / share["fga"].sum()).reindex(env.index)
        model, _, _ = er.fit_regression(
            data.box, stat, split.train, env, means.reindex(data.means[stat].index), eras, seed=SEED
        )
        direct = er.backtest_units(
            data.box, stat, model, split.train, split.heldout, env,
            means.reindex(data.means[stat].index), eras,
        )  # fmt: skip
        u = (
            units.loc[units["stat"] == stat]
            .drop(columns="pred_regression")
            .merge(
                direct[["player_id", "season_s", "season_t", "pred_regression"]],
                on=["player_id", "season_s", "season_t"],
                how="left",
                validate="one_to_one",
            )
        )
        assert len(u) == len(units.loc[units["stat"] == stat]), stat
        expected = _gain(
            u["y"].to_numpy(dtype=np.float64),
            u["weight"].to_numpy(dtype=np.float64),
            u["pred_regression"].to_numpy(dtype=np.float64),
            u["pred_rank"].to_numpy(dtype=np.float64),
        )
        row = _sens_gain(table, "training_averages", stat, "rank")
        assert row["gain"] == pytest.approx(expected, rel=1e-9), stat


def test_two_way_se_matches_the_cr1_formula_on_player_season_and_pair_clusters(
    planted: World, sensitive: Path
) -> None:
    units = pd.read_parquet(planted.out / "units.parquet")
    table = pd.read_parquet(sensitive / "sensitivity.parquet")
    summary = pd.read_parquet(planted.out / "summary.parquet").set_index("stat")
    for stat in ("fga", "dreb", "pts"):
        u = units.loc[units["stat"] == stat]
        y = u["y"].to_numpy(dtype=np.float64)
        w = u["weight"].to_numpy(dtype=np.float64)
        sq_rank = (u["pred_rank"].to_numpy(dtype=np.float64) - y) ** 2
        sq_reg = (u["pred_regression"].to_numpy(dtype=np.float64) - y) ** 2
        values = len(y) * w * (sq_rank - sq_reg) / w.sum()
        players = u["player_id"].to_numpy()
        seasons = u["season_t"].to_numpy()
        pairs = pd.MultiIndex.from_arrays([players, seasons]).factorize()[0]
        var = _cr1(values, players) + _cr1(values, seasons) - _cr1(values, pairs)
        row = _sens_gain(table, "two_way_se", stat, "rank")
        assert row["se"] == pytest.approx(math.sqrt(var), rel=1e-9), stat
        one_way = _cr1(values, players)
        assert math.sqrt(one_way) == pytest.approx(summary.loc[stat, "se_rank"], rel=1e-9), stat


def test_two_sided_p_and_the_holm_level_are_the_tie_band(planted: World) -> None:
    assert run._two_sided_p(TIE_Z) == pytest.approx(0.05, abs=1e-4)
    assert run._two_sided_p(float("nan")) == 1.0
    assert run.HOLM_ALPHA == pytest.approx(0.05, abs=1e-4)


def test_holm_matches_hand_worked_examples() -> None:
    # Bonferroni would keep only the first of these; Holm also keeps the second and third.
    assert run.holm_reject([0.001, 0.02, 0.03], 0.05) == [True, True, True]
    # Step-down stops at the first failure, so 0.04 is not kept although it is below 0.05.
    assert run.holm_reject([0.03, 0.001, 0.04], 0.05) == [False, True, False]


def _verdict_frames(
    overrides: dict[tuple[str, str], dict[str, Any]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summary and check table for all stats: ties at z 0, changed by ``overrides``.

    ``overrides[(stat, baseline)]`` sets ``z`` and ``verdict`` (the main run) and, per check,
    the verdict of that check.
    """
    rows = []
    for stat in COUNT_STATS:
        row: dict[str, Any] = {"stat": stat}
        for key, _ in run.BASELINES:
            spec = overrides.get((stat, key), {})
            row[f"z_{key}"] = spec.get("z", 0.0)
            row[f"verdict_{key}"] = spec.get("verdict", "ties")
        rows.append(row)
    summary = pd.DataFrame(rows)
    checks = []
    for check in run.CHECKS:
        for stat in COUNT_STATS:
            for key, _ in run.BASELINES:
                main = summary.loc[summary["stat"] == stat, f"verdict_{key}"].iloc[0]
                spec = overrides.get((stat, key), {}).get("checks", {})
                found = spec.get(check, main)
                nan_se = check in overrides.get((stat, key), {}).get("nan_se", ())
                checks.append(
                    {
                        "check": check,
                        "stat": stat,
                        "baseline": key,
                        "verdict": found,
                        "main_verdict": main,
                        "changed": found != main,
                        "se": math.nan if nan_se else 1.0,
                    }
                )
    return summary, pd.DataFrame(checks)


def test_firm_needs_holm_and_the_same_verdict_in_all_three_checks() -> None:
    overrides = {
        # Strong and agreeing: firm.
        ("fga", "rank"): {"verdict": "beats", "z": 8.0},
        ("pts", "rank"): {"verdict": "loses to", "z": -8.0},
        # Strong, but one check ties: not firm, named as near the line.
        ("dreb", "rank"): {
            "verdict": "beats",
            "z": 8.0,
            "checks": {"training_averages": "ties"},
        },
        # Beats with z 2.2: Holm keeps the three strong results first, so this one is not kept.
        ("tov", "pace"): {"verdict": "beats", "z": 2.2},
        # Strong, but only the last check (two-way SE) disagrees: not firm.
        ("oreb", "raw"): {"verdict": "beats", "z": 8.0, "checks": {"two_way_se": "loses to"}},
    }
    summary, table = _verdict_frames(overrides)
    rows = run._firm_rows(summary, table)
    firm = rows.loc[rows["firm"], ["baseline", "stat"]].to_dict("records")
    assert firm == [{"baseline": "rank", "stat": "fga"}, {"baseline": "rank", "stat": "pts"}]
    paragraphs = run._firm_paragraphs(summary, run._Sens(table=table, share={}))
    assert paragraphs[0] == (
        "Firm results (they survive Holm over all 33 comparisons and keep their verdict in all "
        "three checks): against rank matching: FGA and PTS; against pace-only: none; "
        "against raw carry-over: none."
    )
    assert paragraphs[1] == (
        "Not firm, near the line: read these as undecided: against rank matching: beats on DREB; "
        "against pace-only: beats on TOV; against raw carry-over: beats on OREB."
    )
    assert _para(paragraphs, "Verdicts that change") == (
        "Verdicts that change in each check, out of 11 stats: Own player out: rank matching 0, "
        "pace-only 0, raw carry-over 0; Training averages: rank matching 1, pace-only 0, "
        "raw carry-over 0; Two-way SE: rank matching 0, pace-only 0, raw carry-over 1."
    )


def test_changed_flag_marks_a_check_verdict_that_differs_from_the_main_run() -> None:
    overrides = {("dreb", "rank"): {"verdict": "beats", "z": 8.0, "checks": {"two_way_se": "ties"}}}
    _, table = _verdict_frames(overrides)
    changed = table.loc[table["changed"], ["check", "stat", "baseline"]].to_dict("records")
    assert changed == [{"check": "two_way_se", "stat": "dreb", "baseline": "rank"}]


def test_changed_column_is_set_exactly_where_a_check_differs_from_the_main_run(
    sensitive: Path,
) -> None:
    table = pd.read_parquet(sensitive / "sensitivity.parquet")
    assert len(table) == len(run.CHECKS) * len(COUNT_STATS) * len(run.BASELINES)
    differs = table["verdict"] != table["main_verdict"]
    assert (table["changed"].astype(bool) == differs).all()
    assert (~table["changed"].astype(bool)).any()


def test_sensitivity_refuses_an_edited_model_and_a_missing_held_out_run(
    planted: World, tmp_path: Path
) -> None:
    models = tmp_path / "models"
    models.mkdir()
    payload = json.loads((planted.models / "era_regression.json").read_text(encoding="utf-8"))
    payload["models"]["fga"]["stretch"] += 0.01
    (models / "era_regression.json").write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "out"
    shutil.copytree(planted.out, out)
    edited = _argv(planted, "--stage", "sensitivity", out=out, models=models)
    with pytest.raises(ValueError, match="fit_sha256"):
        run.main(edited)
    out2 = tmp_path / "out2"
    shutil.copytree(planted.out, out2)
    (out2 / run.HELDOUT_LOG).unlink()
    with pytest.raises(ValueError, match="no held-out run"):
        run.main(_argv(planted, "--stage", "sensitivity", out=out2))
    assert not (out2 / "sensitivity.parquet").exists()


def test_report_says_not_run_without_the_files_and_shows_the_section_with_them(
    planted: World, sensitive: Path
) -> None:
    assert "Sensitivity checks: not run yet." in planted.report_heldout
    assert "Firm results" not in planted.report_heldout
    text = run.render_report(sensitive, planted.models)
    assert "Firm results (they survive Holm over all 33 comparisons" in text
    head = "## 4. Sensitivity checks (after the fact; they change no choice)"
    assert text.index("## 3. Held-out") < text.index(head) < text.index("## 5. Coefficients")
    assert "Against rank matching:" in text
    assert "Held-out players' share of each season's minutes:" in text
    assert "Rank matching gets no such help" in text


def test_report_with_sensitivity_is_byte_identical_on_report_only(
    planted: World, sensitive: Path, tmp_path: Path
) -> None:
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    assert run.main(_argv(planted, "--report-only", out=sensitive, report=first)) == 0
    assert run.main(_argv(planted, "--report-only", out=sensitive, report=second)) == 0
    assert first.read_bytes() == second.read_bytes()


def test_lowest_rmse_sentence_names_the_stats_where_each_baseline_is_best(planted: World) -> None:
    summary = pd.read_parquet(planted.out / "summary.parquet")
    parts = []
    for key, label in run.BASELINES:
        won = [
            run.STAT_LABELS[r["stat"]]
            for r in summary.to_dict("records")
            if r[f"rmse_{key}"]
            == min(r[c] for c in ("rmse_regression", "rmse_rank", "rmse_pace", "rmse_raw"))
        ]
        parts.append(f"{label}: {run._join(won) or 'none'}")
    expected = "Lowest held-out RMSE of the four predictors: " + "; ".join(parts) + "."
    assert expected in planted.report_heldout
    note = "Pairs share players, so the Wilson ends are too narrow."
    summary_text = planted.report_heldout.split("## 2. How it works")[0]
    assert note in summary_text
    before_stat_table = planted.report_heldout.split("| Stat | Pairs | Covered |")[0]
    assert before_stat_table.rstrip().endswith(note)


def test_near_the_line_is_grouped_by_baseline_then_verdict() -> None:
    overrides = {
        ("fga", "rank"): {"verdict": "beats", "z": 8.0},
        ("fta", "rank"): {"verdict": "beats", "z": 2.2},
        ("oreb", "rank"): {"verdict": "beats", "z": 2.2},
        ("fg3a", "rank"): {"verdict": "loses to", "z": -2.2},
        ("blk", "pace"): {"verdict": "beats", "z": 2.2},
    }
    summary, table = _verdict_frames(overrides)
    paragraphs = run._firm_paragraphs(summary, run._Sens(table=table, share={}))
    assert paragraphs[0].endswith("against rank matching: FGA; against pace-only: none; "
                                  "against raw carry-over: none.")  # fmt: skip
    assert paragraphs[1] == (
        "Not firm, near the line: read these as undecided: against rank matching: beats on FTA "
        "and OREB, loses on 3PA; against pace-only: beats on BLK."
    )


def test_near_the_line_says_none_when_nothing_is_near() -> None:
    overrides = {
        ("fga", "rank"): {"verdict": "beats", "z": 8.0},
        ("pts", "rank"): {"verdict": "loses to", "z": -8.0},
    }
    summary, table = _verdict_frames(overrides)
    paragraphs = run._firm_paragraphs(summary, run._Sens(table=table, share={}))
    assert paragraphs[1] == "Not firm, near the line: none."


def test_multiplicity_limit_names_the_holm_family_only_with_sensitivity_files(
    planted: World, sensitive: Path
) -> None:
    old = (
        "33 comparisons (11 stats x 3 baselines) are reported with no correction for multiplicity."
    )
    new = (
        "The single verdicts of the 33 comparisons (11 stats x 3 baselines) carry no correction "
        "for multiplicity; the firm list in section 1 uses Holm over all 33."
    )
    assert old in planted.report_heldout
    assert new not in planted.report_heldout
    with_files = run.render_report(sensitive, planted.models)
    assert new in with_files
    assert old not in with_files


def _para(paragraphs: list[str], start: str) -> str:
    """The one paragraph of a section that starts with ``start``."""
    return next(p for p in paragraphs if p.startswith(start))


def test_firm_uses_each_baselines_own_p_value() -> None:
    overrides = {
        ("dreb", "pace"): {"verdict": "beats", "z": 8.0},
        ("fta", "rank"): {"verdict": "beats", "z": 8.0},
    }
    summary, table = _verdict_frames(overrides)
    rows = run._firm_rows(summary, table)
    firm = rows.loc[rows["firm"], ["baseline", "stat"]].to_dict("records")
    assert {"baseline": "pace", "stat": "dreb"} in firm
    assert {"baseline": "rank", "stat": "fta"} in firm


def test_firm_needs_a_usable_se_in_every_check() -> None:
    overrides = {
        ("fga", "rank"): {"verdict": "beats", "z": 8.0, "nan_se": ("two_way_se",)},
        ("pts", "rank"): {"verdict": "beats", "z": 8.0},
    }
    summary, table = _verdict_frames(overrides)
    rows = run._firm_rows(summary, table)
    assert rows.loc[rows["firm"], "stat"].tolist() == ["pts"]


@pytest.mark.parametrize(
    ("verdict", "z", "sentence"),
    [
        ("beats", 8.0, "On points the regression beats pace-only."),
        ("loses to", -8.0, "On points the regression loses to pace-only."),
        ("ties", 0.0, "On points the regression only ties pace-only."),
    ],
)
def test_points_sentence_reads_the_pace_verdict(verdict: str, z: float, sentence: str) -> None:
    summary, table = _verdict_frames({("pts", "pace"): {"verdict": verdict, "z": z}})
    paragraphs = run._firm_paragraphs(summary, run._Sens(table=table, share={}))
    assert _para(paragraphs, "On points") == sentence


def test_changed_counts_name_each_check_and_each_baseline() -> None:
    overrides = {
        ("dreb", "rank"): {"verdict": "beats", "z": 8.0, "checks": {"own_player_out": "ties"}},
        ("fga", "pace"): {"checks": {"training_averages": "beats"}},
        ("oreb", "raw"): {"verdict": "beats", "z": 8.0, "checks": {"training_averages": "ties"}},
    }
    summary, table = _verdict_frames(overrides)
    paragraphs = run._firm_paragraphs(summary, run._Sens(table=table, share={}))
    assert _para(paragraphs, "Verdicts that change") == (
        "Verdicts that change in each check, out of 11 stats: Own player out: rank matching 1, "
        "pace-only 0, raw carry-over 0; Training averages: rank matching 0, pace-only 1, "
        "raw carry-over 1; Two-way SE: rank matching 0, pace-only 0, raw carry-over 0."
    )


def test_holm_only_sentence_names_results_that_hold_in_every_check_against_rank_and_pace() -> None:
    overrides = {
        ("fta", "rank"): {"verdict": "beats", "z": 2.2},
        ("fg3a", "rank"): {"verdict": "loses to", "z": -2.2},
        ("blk", "pace"): {"verdict": "beats", "z": 2.2},
        ("oreb", "raw"): {"verdict": "beats", "z": 2.2},
        # Agrees with the main run in two checks but not the third: not a hold.
        ("oreb", "rank"): {"verdict": "beats", "z": 2.2, "checks": {"two_way_se": "ties"}},
    }
    summary, table = _verdict_frames(overrides)
    paragraphs = run._firm_paragraphs(summary, run._Sens(table=table, share={}))
    assert _para(paragraphs, "3PA (loses)") == (
        "3PA (loses) and FTA (beats) against rank matching and BLK (beats) against pace-only "
        "hold in all three checks and miss only Holm."
    )


def test_loss_in_check_sentence_names_each_check_and_baseline() -> None:
    overrides = {
        ("stl", "rank"): {"checks": {"own_player_out": "loses to"}},
        ("dreb", "pace"): {
            "verdict": "beats",
            "z": 2.2,
            "checks": {"training_averages": "loses to", "two_way_se": "loses to"},
        },
        # Already a loss in the main run: not named.
        ("fga", "raw"): {
            "verdict": "loses to",
            "z": -8.0,
            "checks": {"own_player_out": "loses to"},
        },
    }
    _, table = _verdict_frames(overrides)
    assert run._loss_in_check_sentence(table) == (
        "In at least one check it also loses to rank matching on STL (own player out) and to "
        "pace-only on DREB (training averages, two-way SE)."
    )


def test_loss_in_check_is_printed_only_when_there_is_one() -> None:
    _, table = _verdict_frames({})
    assert run._loss_in_check_paragraphs(run._Sens(table=table, share={})) == []
    assert run._loss_in_check_paragraphs(None) == []


def test_section_one_prints_the_loss_in_check_sentence_after_the_loss_line(
    planted: World, sensitive: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    shutil.copytree(sensitive, out)
    table = pd.read_parquet(out / "sensitivity.parquet")
    mask = (table["check"] == "own_player_out") & (table["baseline"] == "rank")
    mask &= table["stat"] == "pts"
    assert table.loc[mask, "main_verdict"].iloc[0] != "loses to"
    table.loc[mask, "verdict"] = "loses to"
    table.loc[mask, "changed"] = True
    table.to_parquet(out / "sensitivity.parquet", index=False)
    summary_text = run.render_report(out, planted.models).split("## 2. How it works")[0]
    paragraphs = summary_text.split("\n\n")
    loss_line = paragraphs.index(
        next(p for p in paragraphs if p.startswith("The regression loses"))
    )
    assert paragraphs[loss_line + 1].startswith("In at least one check it also loses to ")
    assert "rank matching on PTS (own player out)" in paragraphs[loss_line + 1]


def test_sensitivity_table_cells_match_the_parquet_for_every_baseline(
    planted: World, sensitive: Path
) -> None:
    section = _section(
        run.render_report(sensitive, planted.models), "## 4. Sensitivity", "## 5. Coefficients"
    )
    assert "| Stat | Main run | Own player out | Training averages | Two-way SE |" in section
    table = pd.read_parquet(sensitive / "sensitivity.parquet")
    summary = pd.read_parquet(planted.out / "summary.parquet").set_index("stat")
    stat_of = {label: stat for stat, label in run.STAT_LABELS.items()}
    for key, label in run.BASELINES:
        block = section.split(f"Against {label}:")[1].split("Against ")[0]
        rows = _table(block, "| Stat | Main run |")
        assert len(rows) == len(COUNT_STATS)
        for cells in rows:
            stat = stat_of[cells[0]]
            mine = table.loc[(table["baseline"] == key) & (table["stat"] == stat)]
            main = str(summary.loc[stat, f"verdict_{key}"])
            assert cells[1] == main, (label, stat)
            expected = [
                f"{row['verdict']} (changed)" if row["changed"] else str(row["verdict"])
                for check in run.CHECKS
                for row in [mine.loc[mine["check"] == check].iloc[0]]
            ]
            assert cells[2:] == expected, (label, stat)


def test_held_out_share_is_the_held_out_players_share_of_each_seasons_minutes(
    planted: World, sensitive: Path
) -> None:
    data = run._read_data(planted.db, planted.phase2, run._seasons())
    split = run._split(data.box, SEED)
    box = data.box
    total = box.groupby("season")["minutes"].sum()
    held = box.loc[box["player_id"].isin(split.heldout)].groupby("season")["minutes"].sum()
    share = held.reindex(total.index).fillna(0.0) / total
    got = json.loads((sensitive / "sensitivity.json").read_text(encoding="utf-8"))
    assert got["share_min"] == pytest.approx(float(share.min()), rel=1e-12)
    assert got["share_max"] == pytest.approx(float(share.max()), rel=1e-12)
    assert got["share_median"] == pytest.approx(float(share.median()), rel=1e-12)


def test_two_way_se_is_nan_when_its_variance_is_not_positive() -> None:
    values = np.array([1.0, -1.0, -1.0, 1.0])
    players = np.array([1, 1, 2, 2])
    seasons = np.array([1, 2, 1, 2])
    assert math.isnan(run._two_way_se(values, players, seasons))
    positive = run._two_way_se(
        np.array([1.0, 2.0, 3.0, 4.0]), players * 0 + np.arange(4), np.array([1, 1, 2, 2])
    )
    assert math.isfinite(positive) and positive > 0


def test_two_way_nonpositive_lists_each_stat_without_a_usable_se() -> None:
    rows = [
        {"check": "two_way_se", "stat": "fta", "se": math.nan},
        {"check": "two_way_se", "stat": "fga", "se": 0.5},
        {"check": "own_player_out", "stat": "pf", "se": math.nan},
    ]
    assert run._two_way_nonpositive(rows) == ["FTA"]


def test_nonpositive_two_way_stats_are_named_in_section_4() -> None:
    _, table = _verdict_frames({})
    share = {"share_min": 0.1, "share_max": 0.2, "share_median": 0.15}
    text = run._sensitivity_section(
        run._Sens(table=table, share={**share, "two_way_nonpositive": ["FTA"]})
    )
    assert (
        "Two-way SE was not positive, so it is shown as n/a and the verdict is by sign alone, "
        "for: FTA." in text
    )


def test_z_is_the_gain_over_its_se_in_the_real_table(sensitive: Path) -> None:
    table = pd.read_parquet(sensitive / "sensitivity.parquet")
    ok = table.loc[np.isfinite(table["se"]) & (table["se"] > 0)]
    assert len(ok) > 0
    assert np.allclose(ok["z"], ok["gain"] / ok["se"], rtol=1e-12)


def test_sensitivity_refuses_without_the_held_out_units(planted: World, tmp_path: Path) -> None:
    out = tmp_path / "out"
    shutil.copytree(planted.out, out)
    (out / "units.parquet").unlink()
    with pytest.raises(FileNotFoundError, match="run --stage heldout first"):
        run.main(_argv(planted, "--stage", "sensitivity", out=out))


def test_report_ignores_sensitivity_files_from_an_earlier_model(
    planted: World, sensitive: Path, tmp_path: Path
) -> None:
    models = tmp_path / "models"
    shutil.copytree(planted.models, models)
    path = models / "era_regression.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["models"]["pts"]["shift"] += 0.01
    payload["fit_sha256"] = _sha(payload)
    path.write_text(json.dumps(payload), encoding="utf-8")
    out = tmp_path / "out"
    shutil.copytree(sensitive, out)
    log = out / run.HELDOUT_LOG
    records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines() if line]
    records[-1]["fit_sha256"] = payload["fit_sha256"]
    log.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
    text = run.render_report(out, models)
    assert "## 4. Sensitivity checks (after the fact; they change no choice)\n\n" in text
    assert "Sensitivity checks: not run yet." in text
    assert "Firm results" not in text
    assert "Verdicts that change" not in text


def test_every_baseline_gain_is_scored_against_its_own_prediction(
    planted: World, sensitive: Path
) -> None:
    table = pd.read_parquet(sensitive / "sensitivity.parquet")
    units = pd.read_parquet(planted.out / "units.parquet")
    for stat in ("fga", "dreb"):
        u = units.loc[units["stat"] == stat]
        y = u["y"].to_numpy(dtype=np.float64)
        w = u["weight"].to_numpy(dtype=np.float64)
        reg = u["pred_regression"].to_numpy(dtype=np.float64)
        for key, col in (("rank", "pred_rank"), ("pace", "pred_pace"), ("raw", "pred_raw")):
            expected = _gain(y, w, reg, u[col].to_numpy(dtype=np.float64))
            row = _sens_gain(table, "two_way_se", stat, key)
            assert row["gain"] == pytest.approx(expected, rel=1e-9), (stat, key)


def test_firm_needs_every_check_row_present() -> None:
    overrides = {("fga", "rank"): {"verdict": "beats", "z": 8.0}}
    summary, table = _verdict_frames(overrides)
    missing = (
        (table["stat"] == "fga") & (table["baseline"] == "rank") & (table["check"] == "two_way_se")
    )
    rows = run._firm_rows(summary, table.loc[~missing])
    assert rows.loc[(rows["stat"] == "fga") & (rows["baseline"] == "rank"), "firm"].item() is False


def test_holm_runs_once_over_all_33_comparisons_not_per_baseline() -> None:
    # Two strong results from other baselines take Holm ranks 0 and 1. Within the rank family
    # alone, z 2.9 (p 0.0037) would pass alpha / 11; over all 33 it needs alpha / 31 and fails.
    overrides = {
        ("fta", "rank"): {"verdict": "beats", "z": 2.9},
        ("fga", "pace"): {"verdict": "beats", "z": 8.0},
        ("fga", "raw"): {"verdict": "beats", "z": 8.0},
    }
    summary, table = _verdict_frames(overrides)
    rows = run._firm_rows(summary, table)
    firm = rows.loc[rows["firm"], ["baseline", "stat"]].to_dict("records")
    assert {"baseline": "rank", "stat": "fta"} not in firm
    assert {"baseline": "pace", "stat": "fga"} in firm


def test_sensitivity_json_without_a_fit_hash_reads_as_not_run_yet(
    planted: World, sensitive: Path, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    shutil.copytree(sensitive, out)
    path = out / "sensitivity.json"
    share = json.loads(path.read_text(encoding="utf-8"))
    del share["fit_sha256"]
    path.write_text(json.dumps(share), encoding="utf-8")
    text = run.render_report(out, planted.models)
    assert "## 4. Sensitivity checks (after the fact; they change no choice)\n\n" in text
    assert "Sensitivity checks: not run yet." in text
    assert "Firm results" not in text


def test_holm_only_sentence_does_not_name_a_result_with_a_missing_se() -> None:
    overrides = {
        ("fta", "rank"): {"verdict": "beats", "z": 2.2, "nan_se": ("training_averages",)},
        ("blk", "pace"): {"verdict": "beats", "z": 2.2},
    }
    summary, table = _verdict_frames(overrides)
    paragraphs = run._firm_paragraphs(summary, run._Sens(table=table, share={}))
    assert _para(paragraphs, "BLK (beats)") == (
        "BLK (beats) against pace-only hold in all three checks and miss only Holm."
    )
    assert not any("FTA" in p and "miss only Holm" in p for p in paragraphs)


def test_baseline_rmse_column_is_each_baselines_own_rmse_from_the_units(
    planted: World, sensitive: Path
) -> None:
    table = pd.read_parquet(sensitive / "sensitivity.parquet")
    units = pd.read_parquet(planted.out / "units.parquet")

    def rmse(pred: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
        return math.sqrt(float(np.sum(w * (pred - y) ** 2) / w.sum()))

    for stat in COUNT_STATS:
        u = units.loc[units["stat"] == stat]
        y = u["y"].to_numpy(dtype=np.float64)
        w = u["weight"].to_numpy(dtype=np.float64)
        for key, col in (("rank", "pred_rank"), ("pace", "pred_pace"), ("raw", "pred_raw")):
            expected = rmse(u[col].to_numpy(dtype=np.float64), y, w)
            for check in run.CHECKS:
                row = _sens_gain(table, check, stat, key)
                assert row["rmse_baseline"] == pytest.approx(expected, rel=1e-9), (stat, key)
            reg = rmse(u["pred_regression"].to_numpy(dtype=np.float64), y, w)
            row = _sens_gain(table, "two_way_se", stat, key)
            assert row["rmse_regression"] == pytest.approx(reg, rel=1e-9), (stat, key)
