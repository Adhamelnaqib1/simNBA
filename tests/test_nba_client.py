"""Tests for the rate-limited cached nba_api client (no network, no real sleeping)."""

import gzip
import json
import os
from pathlib import Path
from typing import Any

import nba_api
import pytest
from conftest import load_fixture

from simnba.nba_client import (
    STATS_HEADERS,
    NbaApiError,
    NbaClient,
    RawCache,
    RequestKey,
    error_message,
    is_empty_response,
)


class FakeClock:
    """Virtual time: sleep() advances the clock, so spacing is observable without waiting."""

    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.t += sec

    def clock(self) -> float:
        return self.t


class CtorError:
    """Outcome marker: the endpoint constructor itself raises (as nba_api does on bad kwargs)."""

    def __init__(self, exc: Exception) -> None:
        self.exc = exc


class FakeFactory:
    """Stands in for nba_api endpoint classes; each outcome is a response dict or an Exception."""

    def __init__(self, outcomes: list[Any], clock: FakeClock, duration: float = 0.0) -> None:
        self.outcomes = list(outcomes)
        self.duration = duration
        self.calls: list[dict[str, Any]] = []
        self.call_times: list[float] = []
        self.names: list[str] = []
        self.fake_clock = clock

    def __call__(self, name: str) -> Any:
        self.names.append(name)
        factory = self

        class Endpoint:
            def __init__(self, **kwargs: Any) -> None:
                factory.calls.append(kwargs)
                factory.call_times.append(factory.fake_clock.t)
                self.outcome = factory.outcomes.pop(0)
                if isinstance(self.outcome, CtorError):
                    raise self.outcome.exc

            def get_dict(self) -> dict[str, Any]:
                factory.fake_clock.t += factory.duration  # the request itself takes time
                if isinstance(self.outcome, Exception):
                    raise self.outcome
                out: dict[str, Any] = self.outcome
                return out

        return Endpoint


NONEMPTY = load_fixture("LeagueDashPlayerStats__Base_1996-97")["response"]
EMPTY = load_fixture("LeagueDashPlayerStats__Base_1995-96")["response"]
PARAMS = {"season": "1996-97", "measure_type_detailed_defense": "Base"}


def make(
    tmp_path: Path, outcomes: list[Any], duration: float = 0.0, **kw: Any
) -> tuple[NbaClient, FakeFactory, FakeClock, RawCache]:
    fc = FakeClock()
    factory = FakeFactory(outcomes, fc, duration)
    cache = RawCache(tmp_path / "raw")
    client = NbaClient(
        cache,
        sleep=fc.sleep,
        clock=fc.clock,
        now=lambda: "2026-12-16T12:00:00+00:00",
        endpoint_factory=factory,
        **kw,
    )
    return client, factory, fc, cache


# ---- RequestKey / RawCache ----


def test_digest_stable_for_reordered_params_and_int_str() -> None:
    a = RequestKey.make("E", {"b": 1, "a": "x"}, "2023-24")
    b = RequestKey.make("E", {"a": "x", "b": "1"}, "2023-24")
    assert a == b and a.digest() == b.digest() and len(a.digest()) == 16
    assert a.params == (("a", "x"), ("b", "1"))


def test_digest_differs_by_params_and_endpoint() -> None:
    base = RequestKey.make("E", {"a": 1}, None).digest()
    assert base != RequestKey.make("E", {"a": 2}, None).digest()
    assert base != RequestKey.make("F", {"a": 1}, None).digest()


def test_path_layout(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    k = RequestKey.make("LeagueDashPlayerStats", {"a": 1}, "2023-24")
    expected = tmp_path / "leaguedashplayerstats" / "2023-24" / f"{k.digest()}.json.gz"
    assert cache.path_for(k) == expected
    k2 = RequestKey.make("PlayByPlayV3", {"game_id": "1"}, None)
    assert cache.path_for(k2).parent.name == "none"


def test_save_load_roundtrip_gzip_and_atomic(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    k = RequestKey.make("E", {"a": 1}, "2023-24")
    assert cache.load(k) is None
    env = {"endpoint": "E", "season": "2023-24", "response": {"x": [1]}}
    path = cache.save(k, env)
    assert json.loads(gzip.decompress(path.read_bytes())) == env
    assert cache.load(k) == env
    assert [p.name for p in path.parent.iterdir()] == [path.name]  # no tmp leftovers


def test_save_failure_leaves_no_partial_file(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    k = RequestKey.make("E", {"a": 1}, "2023-24")
    with pytest.raises(TypeError):
        cache.save(k, {"bad": object()})
    assert not cache.path_for(k).exists()
    assert list(cache.path_for(k).parent.iterdir()) == []


def test_iter_envelopes_filters_sorted_and_ignores_other_files(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    for ep, season, n in [("A", "2023-24", 1), ("A", "2022-23", 2), ("B", "2023-24", 3)]:
        cache.save(
            RequestKey.make(ep, {"n": n}, season), {"endpoint": ep, "season": season, "n": n}
        )
    (tmp_path / "_fetch_log.jsonl").write_text("{}\n")
    assert len(list(cache.iter_envelopes())) == 3
    assert [e["n"] for e in cache.iter_envelopes(endpoint="a")] == [2, 1]  # sorted by path
    assert [e["n"] for e in cache.iter_envelopes(season="2023-24")] == [1, 3]
    assert [e["n"] for e in cache.iter_envelopes("A", "2023-24")] == [1]
    assert list(RawCache(tmp_path / "missing").iter_envelopes()) == []


# ---- is_empty_response ----


def test_is_empty_response_fixtures() -> None:
    assert is_empty_response(EMPTY)
    assert not is_empty_response(NONEMPTY)
    assert is_empty_response(load_fixture("PlayByPlayV3__0029500001")["response"])
    assert not is_empty_response(load_fixture("PlayByPlayV3__0022300062")["response"])
    assert not is_empty_response(load_fixture("ScheduleLeagueV2__2024-25")["response"])


def test_is_empty_response_shapes() -> None:
    assert is_empty_response({"resultSets": [{"rowSet": []}, {"rowSet": []}]})
    assert is_empty_response({"resultSet": {"rowSet": []}})
    assert not is_empty_response({"resultSet": {"rowSet": [[1]]}})
    assert not is_empty_response({"resultSets": [{"rowSet": []}, {"rowSet": [[1]]}]})
    assert is_empty_response({"meta": {"v": 3}, "game": {"actions": []}})
    assert not is_empty_response({"meta": {"v": 3}, "game": {"actions": [{"a": 1}]}})


# ---- NbaClient ----


def test_live_fetch_builds_envelope_caches_and_logs(tmp_path: Path) -> None:
    log = tmp_path / "logs" / "fetch.jsonl"
    client, factory, _, cache = make(tmp_path, [NONEMPTY], log_path=log)
    env = client.get("LeagueDashPlayerStats", PARAMS, season="1996-97")

    assert env == {
        "endpoint": "LeagueDashPlayerStats",
        "params": PARAMS,
        "season": "1996-97",
        "fetched_at": "2026-12-16T12:00:00+00:00",
        "nba_api_version": nba_api.__version__,
        "response": NONEMPTY,
    }
    assert factory.names == ["LeagueDashPlayerStats"]
    assert factory.calls == [{**PARAMS, "headers": STATS_HEADERS, "timeout": 60}]
    assert cache.load(RequestKey.make("LeagueDashPlayerStats", PARAMS, "1996-97")) == env
    s = client.stats
    assert (s.live, s.cached, s.empty, s.failed) == (1, 0, 0, 0)
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert lines == [
        {
            "ts": "2026-12-16T12:00:00+00:00",
            "endpoint": "LeagueDashPlayerStats",
            "season": "1996-97",
            "params": PARAMS,
            "status": "ok",
            "attempts": 1,
            "error": None,
        }
    ]


def test_cache_hit_makes_no_call_and_no_sleep(tmp_path: Path) -> None:
    client, factory, fc, _ = make(tmp_path, [NONEMPTY])
    first = client.get("LeagueDashPlayerStats", PARAMS, season="1996-97")
    again = client.get("LeagueDashPlayerStats", PARAMS, season="1996-97")
    assert again == first
    assert len(factory.calls) == 1
    assert fc.sleeps == []
    assert client.stats.live == 1 and client.stats.cached == 1


def test_refresh_bypasses_and_overwrites(tmp_path: Path) -> None:
    client, factory, _, cache = make(tmp_path, [NONEMPTY, NONEMPTY], refresh=True)
    client.get("LeagueDashPlayerStats", PARAMS, season="1996-97")
    client.get("LeagueDashPlayerStats", PARAMS, season="1996-97")
    assert len(factory.calls) == 2
    assert client.stats.cached == 0 and client.stats.live == 2
    other = {"resultSets": [{"rowSet": [[9]]}]}
    c2, _, _, _ = make(tmp_path, [other], refresh=True)
    c2.get("LeagueDashPlayerStats", PARAMS, season="1996-97")
    loaded = cache.load(RequestKey.make("LeagueDashPlayerStats", PARAMS, "1996-97"))
    assert loaded is not None and loaded["response"] == other


def test_spacing_enforced_between_live_attempts(tmp_path: Path) -> None:
    client, factory, fc, _ = make(tmp_path, [NONEMPTY, NONEMPTY])
    client.get("E", {"a": 1}, season=None)
    fc.t += 0.5  # only 0.5s elapsed since the last attempt
    client.get("E", {"a": 2}, season=None)
    assert factory.call_times[1] - factory.call_times[0] == pytest.approx(1.5)
    assert fc.sleeps == [pytest.approx(1.0)]


def test_no_wait_when_spacing_already_elapsed(tmp_path: Path) -> None:
    client, _, fc, _ = make(tmp_path, [NONEMPTY, NONEMPTY])
    client.get("E", {"a": 1}, season=None)
    fc.t += 10
    client.get("E", {"a": 2}, season=None)
    assert fc.sleeps == []


def test_retries_with_backoff_and_spacing_then_succeeds(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    client, factory, fc, _ = make(
        tmp_path, [OSError("a"), TimeoutError("b"), NONEMPTY], log_path=log
    )
    env = client.get("E", {"a": 1}, season=None)
    assert env["response"] == NONEMPTY
    assert len(factory.calls) == 3
    assert fc.sleeps[0] == 2.0 and fc.sleeps[1] == 4.0  # backoff 2, 4
    gaps = [b - a for a, b in zip(factory.call_times, factory.call_times[1:], strict=False)]
    assert all(g >= 1.5 for g in gaps)
    (line,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert line["status"] == "ok" and line["attempts"] == 3 and line["error"] is None
    assert client.stats.live == 1 and client.stats.failed == 0


def test_all_attempts_fail_raises_chained_and_logs(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    errs = [OSError(f"e{i}") for i in range(4)]
    client, factory, fc, cache = make(tmp_path, list(errs), log_path=log)
    with pytest.raises(NbaApiError) as ei:
        client.get("E", {"a": 1}, season=None)
    assert ei.value.__cause__ is errs[-1]
    assert len(factory.calls) == 4
    assert fc.sleeps[:3] == [2.0, 4.0, 8.0]
    assert client.stats.failed == 1 and client.stats.live == 0
    assert cache.load(RequestKey.make("E", {"a": 1}, None)) is None
    (line,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert line["status"] == "failed" and line["attempts"] == 4 and "e3" in line["error"]


def test_max_retries_zero_means_single_attempt(tmp_path: Path) -> None:
    client, factory, _, _ = make(tmp_path, [OSError("x")], max_retries=0)
    with pytest.raises(NbaApiError):
        client.get("E", {}, season=None)
    assert len(factory.calls) == 1


@pytest.mark.parametrize(
    ("name", "ep", "season"),
    [
        ("LeagueDashPlayerStats__Base_1995-96", "LeagueDashPlayerStats", "1995-96"),
        ("PlayByPlayV3__0029500001", "PlayByPlayV3", None),
    ],
)
def test_empty_response_not_cached(tmp_path: Path, name: str, ep: str, season: str | None) -> None:
    log = tmp_path / "log.jsonl"
    resp = load_fixture(name)["response"]
    client, _, _, cache = make(tmp_path, [resp], log_path=log)
    env = client.get(ep, {"a": 1}, season=season)
    assert env["response"] == resp
    assert cache.load(RequestKey.make(ep, {"a": 1}, season)) is None
    assert client.stats.live == 1 and client.stats.empty == 1
    assert json.loads(log.read_text())["status"] == "empty"


@pytest.mark.parametrize(
    ("name", "ep", "season"),
    [
        ("PlayByPlayV3__0022300062", "PlayByPlayV3", None),
        ("ScheduleLeagueV2__2024-25", "ScheduleLeagueV2", "2024-25"),
    ],
)
def test_nonempty_fixtures_cached(tmp_path: Path, name: str, ep: str, season: str | None) -> None:
    resp = load_fixture(name)["response"]
    client, _, _, cache = make(tmp_path, [resp])
    client.get(ep, {"a": 1}, season=season)
    assert cache.load(RequestKey.make(ep, {"a": 1}, season)) is not None
    assert client.stats.empty == 0


# ---- fix round 1 ----


def test_iter_envelopes_never_opens_other_endpoint_or_season_folders(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    cache.save(RequestKey.make("A", {"n": 1}, "2023-24"), {"endpoint": "A", "season": "2023-24"})
    cache.save(RequestKey.make("A", {"n": 2}, None), {"endpoint": "A", "season": None})
    for folder in ("b/2023-24", "a/2022-23"):
        bad = tmp_path / folder
        bad.mkdir(parents=True)
        (bad / "corrupt.json.gz").write_bytes(b"not gzip")
    assert len(list(cache.iter_envelopes("A", "2023-24"))) == 1
    assert len(list(cache.iter_envelopes("a", "none"))) == 0  # "none" is a folder, not a season


def test_iter_envelopes_season_none_includes_seasonless_folder(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    cache.save(RequestKey.make("A", {"n": 2}, None), {"endpoint": "A", "season": None})
    assert len(list(cache.iter_envelopes("A"))) == 1


def test_spacing_is_gap_from_end_of_previous_attempt(tmp_path: Path) -> None:
    client, factory, fc, _ = make(tmp_path, [NONEMPTY, NONEMPTY], duration=3.0)
    client.get("E", {"a": 1}, season=None)  # starts at 100, response received at 103
    client.get("E", {"a": 2}, season=None)
    assert factory.call_times[1] - 103.0 == pytest.approx(1.5)
    assert fc.sleeps == [pytest.approx(1.5)]


def test_spacing_gap_counts_from_failed_attempt_end(tmp_path: Path) -> None:
    client, factory, fc, _ = make(tmp_path, [OSError("a"), NONEMPTY], duration=0.0)
    client.get("E", {"a": 1}, season=None)
    # backoff of 2s already exceeds the 1.5s gap, so only the backoff sleep happens
    assert fc.sleeps == [2.0]
    assert factory.call_times[1] - factory.call_times[0] == pytest.approx(2.0)


@pytest.mark.parametrize("key", ["message", "Message", "error"])
def test_error_payload_is_failure_not_empty(tmp_path: Path, key: str) -> None:
    log = tmp_path / "log.jsonl"
    payload = {key: "Rate limited"}
    client, factory, fc, cache = make(tmp_path, [payload] * 4, log_path=log)
    with pytest.raises(NbaApiError, match="Rate limited"):
        client.get("E", {"a": 1}, season=None)
    assert len(factory.calls) == 4
    assert fc.sleeps[:3] == [2.0, 4.0, 8.0]
    assert client.stats.failed == 1 and client.stats.empty == 0 and client.stats.live == 0
    assert cache.load(RequestKey.make("E", {"a": 1}, None)) is None
    (line,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert line["status"] == "failed" and "Rate limited" in line["error"]


def test_error_payload_then_success_retries(tmp_path: Path) -> None:
    client, factory, _, _ = make(tmp_path, [{"message": "busy"}, NONEMPTY])
    assert client.get("E", {"a": 1}, season=None)["response"] == NONEMPTY
    assert len(factory.calls) == 2


def test_legit_empties_with_other_keys_stay_empty(tmp_path: Path) -> None:
    client, factory, _, _ = make(tmp_path, [{"resultSets": [{"rowSet": []}], "message": "x"}])
    client.get("E", {"a": 1}, season=None)
    assert client.stats.empty == 1 and len(factory.calls) == 1


def test_bad_kwarg_rejected_by_signature_with_no_attempt(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    created: list[object] = []

    class Strict:
        def __init__(self, season: str, headers: dict[str, str], timeout: float) -> None:
            created.append(self)

    fc = FakeClock()
    client = NbaClient(
        RawCache(tmp_path / "raw"),
        sleep=fc.sleep,
        clock=fc.clock,
        now=lambda: "2026-12-16T12:00:00+00:00",
        endpoint_factory=lambda name: Strict,
        log_path=log,
    )
    with pytest.raises(NbaApiError, match="bogus") as ei:
        client.get("E", {"season": "2023-24", "bogus": 1}, season="2023-24")
    assert isinstance(ei.value.__cause__, TypeError)
    assert created == [] and fc.sleeps == []
    assert client.stats.failed == 1
    (line,) = [json.loads(x) for x in log.read_text().splitlines()]
    assert line["status"] == "failed" and line["attempts"] == 0 and "bogus" in line["error"]


def test_constructor_typeerror_during_call_is_retried(tmp_path: Path) -> None:
    # nba_api parses the HTTP response inside __init__, so e.g. {"resultSets": null} surfaces as
    # a TypeError from the constructor; that is a server problem and must be retried.
    err = TypeError("'NoneType' object is not iterable")
    client, factory, fc, _ = make(tmp_path, [CtorError(err), NONEMPTY])
    env = client.get("E", {"a": 1}, season=None)
    assert env["response"] == NONEMPTY
    assert len(factory.calls) == 2 and fc.sleeps == [2.0]
    assert client.stats.failed == 0 and client.stats.live == 1


@pytest.mark.parametrize("bad", ["headers", "timeout"])
def test_reserved_params_rejected_before_any_attempt(tmp_path: Path, bad: str) -> None:
    client, factory, fc, _ = make(tmp_path, [NONEMPTY])
    with pytest.raises(ValueError, match=bad):
        client.get("E", {bad: "x"}, season=None)
    assert factory.calls == [] and fc.sleeps == []


@pytest.mark.parametrize("content", [b"", b"not gzip", gzip.compress(b"{broken")])
def test_load_corrupt_file_raises_naming_path(tmp_path: Path, content: bytes) -> None:
    cache = RawCache(tmp_path)
    k = RequestKey.make("E", {"a": 1}, "2023-24")
    path = cache.path_for(k)
    path.parent.mkdir(parents=True)
    path.write_bytes(content)
    with pytest.raises(NbaApiError, match=str(path)) as ei:
        cache.load(k)
    assert ei.value.__cause__ is not None


def test_iter_envelopes_corrupt_file_raises_naming_path(tmp_path: Path) -> None:
    cache = RawCache(tmp_path)
    bad = tmp_path / "e" / "2023-24" / "x.json.gz"
    bad.parent.mkdir(parents=True)
    bad.write_bytes(b"")
    with pytest.raises(NbaApiError, match=str(bad)):
        list(cache.iter_envelopes())


def test_save_fsyncs_before_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    order: list[str] = []
    real_fsync, real_replace = os.fsync, os.replace
    monkeypatch.setattr(os, "fsync", lambda fd: (order.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(
        os, "replace", lambda a, b: (order.append("replace"), real_replace(a, b))[1]
    )
    RawCache(tmp_path).save(RequestKey.make("E", {"a": 1}, None), {"endpoint": "E"})
    assert order == ["fsync", "replace"]


def test_save_interrupt_cleans_tmp_and_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cache = RawCache(tmp_path)
    k = RequestKey.make("E", {"a": 1}, None)

    def boom(src: object, dst: object) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(KeyboardInterrupt):
        cache.save(k, {"endpoint": "E"})
    assert list(cache.path_for(k).parent.iterdir()) == []


def test_cache_hit_writes_no_log_line(tmp_path: Path) -> None:
    log = tmp_path / "log.jsonl"
    client, _, _, _ = make(tmp_path, [NONEMPTY], log_path=log)
    client.get("E", {"a": 1}, season=None)
    client.get("E", {"a": 1}, season=None)
    assert len(log.read_text().splitlines()) == 1


def test_refresh_with_empty_live_response_keeps_old_cache(tmp_path: Path) -> None:
    key = RequestKey.make("E", {"a": 1}, None)
    seed, _, _, cache = make(tmp_path, [NONEMPTY])
    old = seed.get("E", {"a": 1}, season=None)
    client, _, _, _ = make(tmp_path, [EMPTY], refresh=True)
    got = client.get("E", {"a": 1}, season=None)
    assert got["response"] == EMPTY
    assert cache.load(key) == old


# ---- every fixture ----

# Fixtures whose response carries no data rows / actions / games (found by inspecting each one).
EMPTY_FIXTURES = {
    "GameRotation__0029500001",
    "LeagueDashLineups__1996-97",
    "LeagueDashLineups__2006-07",
    "LeagueDashLineups__2006-07_1610612741",
    "LeagueDashPlayerShotLocations__1995-96",
    "LeagueDashPlayerStats__Advanced_1995-96",
    "LeagueDashPlayerStats__Base_1995-96",
    "LeagueDashPtStats__Player_Drives_2012-13",
    "LeagueDashTeamStats__1979-80",
    "LeagueDashTeamStats__1995-96",
    "PlayByPlayV3__0029500001",
    "ShotChartDetail__FGA_0_1995-96_1610612741",
    "SynergyPlayTypes__Isolation_T_2011-12_offensive",
    "SynergyPlayTypes__P_2023-24_offensive",
}
ALL_FIXTURES = sorted(p.stem for p in (Path(__file__).parent / "fixtures" / "raw").glob("*.json"))


def test_expected_empty_fixtures_exist() -> None:
    assert EMPTY_FIXTURES <= set(ALL_FIXTURES)


@pytest.mark.parametrize("name", ALL_FIXTURES)
def test_is_empty_response_matches_every_fixture(name: str) -> None:
    response = load_fixture(name)["response"]
    assert is_empty_response(response) is (name in EMPTY_FIXTURES)
    assert error_message(response) is None


def test_result_sets_as_single_dict_is_one_result_set() -> None:
    row = {"name": "ShotLocations", "headers": [{"a": 1}, {"b": 2}], "rowSet": [[1, 2]]}
    assert not is_empty_response({"resultSets": row})
    assert is_empty_response({"resultSets": {**row, "rowSet": []}})


def test_malformed_result_sets_is_empty_not_a_crash() -> None:
    assert is_empty_response({"resultSets": None})
