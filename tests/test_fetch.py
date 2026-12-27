"""Tests for the request planner and the fetch CLI (fakes only, no network)."""

import inspect
import io
import json
from pathlib import Path
from typing import Any

import pytest
from conftest import load_fixture
from nba_api.stats import endpoints

from simnba.config import TIERS, Tier, tier_available
from simnba.fetch import __main__ as cli
from simnba.fetch.requests import (
    Request,
    game_requests,
    season_requests,
    team_requests,
    teams_and_games,
)
from simnba.nba_client import NbaApiError, RawCache, RequestKey

SEASON_TIERS: tuple[Tier, ...] = (
    "gamelogs",
    "box",
    "shots",
    "schedule",
    "tracking",
    "playtypes",
    "hustle",
)
TEAM_TIERS: tuple[Tier, ...] = ("rosters", "lineups")
GAME_TIERS: tuple[Tier, ...] = ("rotation", "pbp")


def _all_requests(season: str) -> list[tuple[Tier, Request]]:
    out: list[tuple[Tier, Request]] = []
    for t in SEASON_TIERS:
        if tier_available(t, season):
            out += [(t, r) for r in season_requests(t, season)]
    for t in TEAM_TIERS:
        if tier_available(t, season):
            out += [(t, r) for r in team_requests(t, season, [1610612737])]
    for t in GAME_TIERS:
        if tier_available(t, season):
            out += [(t, r) for r in game_requests(t, season, ["0022300001"])]
    return out


def test_counts_2023_24() -> None:
    s = "2023-24"
    counts = {t: len(season_requests(t, s)) for t in SEASON_TIERS}
    assert counts == {
        "gamelogs": 2,
        "box": 12,
        "shots": 3,
        "schedule": 1,
        "tracking": 36,
        "playtypes": 44,
        "hustle": 2,
    }
    teams = list(range(30))
    assert len(team_requests("rosters", s, teams)) == 30
    assert len(team_requests("lineups", s, teams)) == 60
    assert len(game_requests("rotation", s, ["a", "b"])) == 2
    assert len(game_requests("pbp", s, ["a", "b"])) == 2


def test_exact_kwargs() -> None:
    gl = season_requests("gamelogs", "2023-24")
    assert gl[0].kwargs() == {
        "season": "2023-24",
        "player_or_team_abbreviation": "T",
        "season_type_all_star": "Regular Season",
    }
    assert gl[1].kwargs()["player_or_team_abbreviation"] == "P"
    assert season_requests("schedule", "2023-24")[0].kwargs() == {"season": "2023-24"}
    roster = team_requests("rosters", "2023-24", [5])[0]
    assert roster.kwargs() == {"team_id": 5, "season": "2023-24"}
    lineup = team_requests("lineups", "2023-24", [5])[0]
    assert lineup.kwargs() == {
        "season": "2023-24",
        "team_id_nullable": 5,
        "group_quantity": "5",
        "per_mode_detailed": "Totals",
        "measure_type_detailed_defense": "Base",
        "season_type_all_star": "Regular Season",
    }
    rot = game_requests("rotation", "2023-24", ["0022300001"])[0]
    assert (rot.endpoint, rot.kwargs(), rot.season) == (
        "GameRotation",
        {"game_id": "0022300001"},
        "2023-24",
    )
    assert game_requests("pbp", "2023-24", ["0022300001"])[0].endpoint == "PlayByPlayV3"


GOLDEN_SEASON_FILE = Path(__file__).parent / "fixtures" / "season_requests_2023-24.json"


def _golden_season_rows() -> dict[str, list[list[Any]]]:
    """Season request lists captured from the planner before its refactor (2023-24)."""
    golden: dict[str, list[list[Any]]] = json.loads(GOLDEN_SEASON_FILE.read_text())
    return golden


def test_season_requests_match_golden_2023_24() -> None:
    """Same tiers, same requests, same request order and same param order as before the refactor."""
    golden = _golden_season_rows()
    assert list(golden) == list(SEASON_TIERS)
    for tier in SEASON_TIERS:
        rows = [[r.endpoint, [list(p) for p in r.params], r.season]
                for r in season_requests(tier, "2023-24")]  # fmt: skip
        assert rows == golden[tier], tier


def test_season_cache_keys_match_golden_2023_24() -> None:
    """Cache keys (and so the raw-cache file names) are unchanged."""
    golden = _golden_season_rows()
    for tier in SEASON_TIERS:
        expected = [
            RequestKey.make(endpoint, dict(params), season)
            for endpoint, params, season in golden[tier]
        ]
        actual = [
            RequestKey.make(r.endpoint, r.kwargs(), r.season)
            for r in season_requests(tier, "2023-24")
        ]
        assert actual == expected, tier
        assert [k.digest() for k in actual] == [k.digest() for k in expected], tier


def test_wrong_kind_or_unavailable_raises() -> None:
    with pytest.raises(ValueError):
        season_requests("pbp", "2023-24")
    with pytest.raises(ValueError):
        team_requests("gamelogs", "2023-24", [1])
    with pytest.raises(ValueError):
        game_requests("rosters", "2023-24", ["x"])
    with pytest.raises(ValueError):
        season_requests("hustle", "2013-14")
    with pytest.raises(ValueError):
        season_requests("gamelogs", "2027-28")


@pytest.mark.parametrize("season", ["2023-24", "1996-97"])
def test_kwargs_bind_to_nba_api_signatures(season: str) -> None:
    reqs = _all_requests(season)
    assert reqs
    for _, r in reqs:
        cls = getattr(endpoints, r.endpoint)
        inspect.signature(cls).bind(**r.kwargs(), headers={}, timeout=1)


def test_requests_are_unique_keys() -> None:
    keys = [RequestKey.make(r.endpoint, r.kwargs(), r.season) for _, r in _all_requests("2023-24")]
    assert len(keys) == len(set(keys))


def _seed_gamelog(cache: RawCache, season: str = "2023-24") -> None:
    env = load_fixture("LeagueGameLog__T_2023-24")
    req = season_requests("gamelogs", season)[0]
    # The fixture predates season_type_all_star, so re-key it under the planner's request.
    env["params"] = req.kwargs()
    cache.save(RequestKey.make(req.endpoint, req.kwargs(), req.season), env)


def test_teams_and_games(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    assert teams_and_games(cache, "2023-24") is None
    _seed_gamelog(cache)
    result = teams_and_games(cache, "2023-24")
    assert result is not None
    teams, games = result
    assert teams == sorted(set(teams))
    assert all(isinstance(t, int) for t in teams)
    assert games == sorted(set(games))
    assert all(g.startswith("00") for g in games)
    assert teams
    assert games


# ---------------------------------------------------------------- CLI


class _Stats:
    live = 0
    cached = 0
    empty = 0
    failed = 0


class FakeClient:
    """Records calls; fails any endpoint listed in ``fail``."""

    def __init__(self, cache: RawCache, fail: frozenset[str] = frozenset()) -> None:
        self.cache = cache
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []
        self.fail = fail
        self.stats = _Stats()

    def get(self, endpoint: str, params: Any, *, season: str | None) -> dict[str, Any]:
        self.calls.append((endpoint, dict(params), season))
        if endpoint in self.fail:
            self.stats.failed += 1
            raise NbaApiError(f"boom {endpoint}")
        self.stats.live += 1
        if endpoint == "LeagueGameLog" and params["player_or_team_abbreviation"] == "T":
            _seed_gamelog(self.cache)
        return {}


def _run(
    argv: list[str],
    tmp_path: Path,
    fail: frozenset[str] = frozenset(),
    seed: bool = False,
    client_cls: type[FakeClient] = FakeClient,
) -> tuple[int, str, FakeClient]:
    cache = RawCache(tmp_path)
    client = client_cls(cache, fail)
    if seed:
        _seed_gamelog(cache)
    out = io.StringIO()
    code = cli.main(argv, client_factory=lambda **_: client, cache=cache, out=out)
    return code, out.getvalue(), client


def test_multi_season_needs_flag(tmp_path: Path) -> None:
    code, out, c = _run(["--season", "2022-23", "--season", "2023-24"], tmp_path)
    assert code == 2
    assert "CLAUDE.md" in out
    assert not c.calls


@pytest.mark.parametrize("spacing", ["0", "0.59", "-1"])
def test_spacing_below_floor_rejected(
    spacing: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exc:
        _run(["--season", "2023-24", "--tier", "hustle", "--spacing", spacing], tmp_path)
    assert exc.value.code == 2
    assert "0.6" in capsys.readouterr().err


def test_spacing_at_floor_accepted(tmp_path: Path) -> None:
    code, _, c = _run(["--season", "2023-24", "--tier", "hustle", "--spacing", "0.6"], tmp_path)
    assert code == 0 and c.calls


@pytest.mark.parametrize("limit", ["0", "-3"])
def test_limit_games_below_one_rejected(limit: str, tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exc:
        _run(["--season", "2023-24", "--limit-games", limit], tmp_path)
    assert exc.value.code == 2


class _UncountedFailClient(FakeClient):
    """Raises like FakeClient but leaves ``stats.failed`` at 0."""

    def get(self, endpoint: str, params: Any, *, season: str | None) -> dict[str, Any]:
        if endpoint in self.fail:
            raise NbaApiError(f"boom {endpoint}")
        return super().get(endpoint, params, season=season)


def test_summary_failed_count_matches_exit_code(tmp_path: Path) -> None:
    code, out, _ = _run(
        ["--season", "2023-24", "--tier", "hustle"],
        tmp_path,
        fail=frozenset({"LeagueHustleStatsPlayer"}),
        client_cls=_UncountedFailClient,
    )
    assert code == 1
    assert out.strip().splitlines()[-1].endswith("failed=1")


def test_invalid_season_exit_2(tmp_path: Path) -> None:
    code, _, _ = _run(["--season", "2023-25"], tmp_path)
    assert code == 2


def test_gamelogs_first_then_ids_resolved(tmp_path: Path) -> None:
    code, _, c = _run(
        ["--season", "2023-24", "--tier", "rosters", "--tier", "gamelogs", "--spacing", "0.6"],
        tmp_path,
    )
    assert code == 0
    assert [x[0] for x in c.calls[:2]] == ["LeagueGameLog", "LeagueGameLog"]
    assert c.calls[2][0] == "CommonTeamRoster"
    assert isinstance(c.calls[2][1]["team_id"], int)


def test_tiers_follow_canonical_order(tmp_path: Path) -> None:
    _, _, c = _run(["--season", "2023-24", "--tier", "hustle", "--tier", "schedule"], tmp_path)
    assert [x[0] for x in c.calls] == [
        "ScheduleLeagueV2",
        "LeagueHustleStatsPlayer",
        "LeagueHustleStatsTeam",
    ]


def test_team_tier_skipped_without_gamelog(tmp_path: Path) -> None:
    code, out, c = _run(["--season", "2023-24", "--tier", "rosters"], tmp_path)
    assert code == 0
    assert not c.calls
    assert "not cached" in out


def test_failure_logged_and_run_continues(tmp_path: Path) -> None:
    code, out, c = _run(
        ["--season", "2023-24", "--tier", "hustle"],
        tmp_path,
        fail=frozenset({"LeagueHustleStatsPlayer"}),
    )
    assert code == 1
    assert len(c.calls) == 2
    assert "boom LeagueHustleStatsPlayer" in out


def test_limit_games_and_interleave(tmp_path: Path) -> None:
    code, _, c = _run(
        ["--season", "2023-24", "--tier", "rotation", "--tier", "pbp", "--limit-games", "2"],
        tmp_path,
        seed=True,
    )
    assert code == 0
    assert [x[0] for x in c.calls] == ["GameRotation", "PlayByPlayV3"] * 2
    assert c.calls[0][1] == c.calls[1][1]


def test_dry_run_makes_no_calls(tmp_path: Path) -> None:
    built: list[object] = []
    cache = RawCache(tmp_path)
    out = io.StringIO()

    def factory(**kw: Any) -> FakeClient:
        built.append(kw)
        return FakeClient(cache)

    code = cli.main(
        ["--season", "2023-24", "--dry-run"], client_factory=factory, cache=cache, out=out
    )
    text = out.getvalue()
    assert code == 0
    assert not built
    assert "unknown until gamelogs are cached" in text
    assert "to-fetch" in text


def test_dry_run_current_season_fetches_only_site_tiers(tmp_path: Path) -> None:
    code, out, c = _run(["--season", "2026-27", "--dry-run"], tmp_path)
    assert code == 0
    assert not c.calls
    assert "2026-27 [gamelogs] total=2 cached=0 to-fetch=2" in out
    assert "2026-27 [schedule] total=1 cached=0 to-fetch=1" in out
    assert "2026-27 [rosters] unknown until gamelogs are cached" in out
    assert "2026-27: skip box (not available for this season)" in out


def test_dry_run_counts_cached(tmp_path: Path) -> None:
    _, out, c = _run(
        ["--season", "2023-24", "--tier", "gamelogs", "--dry-run"], tmp_path, seed=True
    )
    assert not c.calls
    assert "total=2 cached=1 to-fetch=1" in out


def test_unavailable_tier_skipped(tmp_path: Path) -> None:
    code, out, c = _run(["--season", "2013-14", "--tier", "hustle"], tmp_path)
    assert code == 0
    assert not c.calls
    assert "skip hustle" in out


def test_keyboard_interrupt(tmp_path: Path) -> None:
    class Boom(FakeClient):
        def get(self, endpoint: str, params: Any, *, season: str | None) -> dict[str, Any]:
            raise KeyboardInterrupt

    code, out, _ = _run(["--season", "2023-24", "--tier", "hustle"], tmp_path, client_cls=Boom)
    assert code == 130
    assert "interrupted; rerun to resume" in out


def test_tiers_constant_first_is_gamelogs() -> None:
    assert TIERS[0] == "gamelogs"
