"""Tests for the Basketball-Reference coaches fetcher/parser. No network: fake opener and clock."""

import gzip
import http.client
import io
import json
import os
import urllib.error
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from simnba import bref_coaches
from simnba.bref_coaches import (
    BrefClient,
    BrefError,
    BrefRateLimited,
    load_team_codes,
    parse_coaches,
    season_url,
    to_nba_teams,
)
from simnba.config import DUCKDB_PATH, REFERENCE_DIR, season_start_year
from simnba.nba_client import RawCache

FIXTURE = Path(__file__).parent / "fixtures" / "bref" / "NBA_2024_coaches.html"
UA = "simNBA-research/0.1 (coach history, low volume)"
CODES_PATH = REFERENCE_DIR / "bref_team_codes.csv"


@pytest.fixture
def html() -> str:
    return FIXTURE.read_text(encoding="utf-8")


def _log_lines(tmp_path: Path) -> list[dict[str, Any]]:
    text = (tmp_path / "external" / "_fetch_log.jsonl").read_text()
    return [json.loads(x) for x in text.splitlines()]


# ----------------------------------------------------------------------------- season_url
def test_season_url() -> None:
    expected = "https://www.basketball-reference.com/leagues/NBA_2024_coaches.html"
    assert season_url("2023-24") == expected
    assert season_url("1999-00").endswith("/NBA_2000_coaches.html")


def test_season_url_rejects_bad_season() -> None:
    with pytest.raises(ValueError):
        season_url("2023-25")


# ----------------------------------------------------------------------------- parser
def test_parse_fixture_rows(html: str) -> None:
    df = parse_coaches(html, "2023-24")
    assert list(df.columns) == ["season", "bref_team", "coach", "order", "games", "wins", "losses"]
    got = list(df.itertuples(index=False, name=None))
    assert got == [
        ("2023-24", "BRK", "Jacque Vaughn", 0, 54, 21, 33),
        ("2023-24", "BRK", "Kevin Ollie", 1, 28, 11, 17),
        ("2023-24", "MIL", "Adrian Griffin", 0, 43, 30, 13),
        ("2023-24", "MIL", "Joe Prunty", 1, 3, 2, 1),
        ("2023-24", "MIL", "Doc Rivers", 2, 36, 17, 19),
        ("2023-24", "BOS", "Joe Mazzulla", 0, 82, 64, 18),
        ("2023-24", "DEN", "Michael Malone", 0, 82, 57, 25),
        ("2023-24", "LAL", "Darvin Ham", 0, 82, 47, 35),
    ]
    assert all(df[c].dtype.kind == "i" for c in ["order", "games", "wins", "losses"])


def _page(rows: str) -> str:
    return (
        '<html><body><table id="NBA_coaches"><thead><tr><th data-stat="coach">Coach</th></tr>'
        f"</thead><tbody>{rows}</tbody></table></body></html>"
    )


def _row(coach: str, team: str, g: str = "10", w: str = "6", loss: str = "4") -> str:
    return (
        f'<tr><th data-stat="coach">{coach}</th><td data-stat="team"><a href="/t">{team}</a></td>'
        f'<td data-stat="cur_g">{g}</td><td data-stat="cur_w">{w}</td>'
        f'<td data-stat="cur_l">{loss}</td></tr>'
    )


def test_parse_skips_header_and_spacer_rows() -> None:
    rows = (
        _row("A One", "AAA")
        + '<tr class="thead"><th data-stat="coach">Foo</th><td data-stat="team">Tm</td></tr>'
        + '<tr><th data-stat="coach"></th><td data-stat="team"></td></tr>'
        + _row("Coach", "ZZZ")
        + _row("B Two", "BBB")
    )
    df = parse_coaches(_page(rows), "2023-24")
    assert list(df["coach"]) == ["A One", "B Two"]


def test_parse_nested_row_is_malformed() -> None:
    rows = '<tr><th data-stat="coach">A</th><tr>' + _row("B", "BBB")
    with pytest.raises(ValueError, match="malformed"):
        parse_coaches(_page(rows), "2023-24")


def test_parse_empty_coach_with_data_raises() -> None:
    with pytest.raises(ValueError, match="empty coach"):
        parse_coaches(_page(_row("", "AAA")), "2023-24")


def test_parse_strips_links_and_unescapes_entities() -> None:
    rows = _row("<a href='/c/x.html'>Mike D&#x27;Antoni</a>", "HOU") + _row(
        "Nate McMillan &amp; Co.", "ATL"
    )
    df = parse_coaches(_page(rows), "2023-24")
    assert list(df["coach"]) == ["Mike D'Antoni", "Nate McMillan & Co."]


def test_parse_missing_table_raises() -> None:
    with pytest.raises(ValueError, match="NBA_coaches"):
        parse_coaches("<html><body><table id='other'></table></body></html>", "2023-24")


def test_parse_missing_column_raises() -> None:
    row = (
        '<tr><th data-stat="coach">A</th><td data-stat="team">AAA</td>'
        '<td data-stat="cur_g">1</td></tr>'
    )
    with pytest.raises(ValueError, match="cur_w"):
        parse_coaches(_page(row), "2023-24")


def test_parse_non_integer_games_raises() -> None:
    with pytest.raises(ValueError):
        parse_coaches(_page(_row("A", "AAA", g="x")), "2023-24")


# ----------------------------------------------------------------------------- client
class FakeTime:
    """Virtual clock: sleep advances it, so gaps are exactly measurable."""

    def __init__(self) -> None:
        self.t = 100.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.t

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.t += seconds


class FakeResponse:
    def __init__(self, body: str, status: int = 200) -> None:
        self.status = status
        self._body = body.encode()

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *exc: object) -> None:
        return None


class FakeOpener:
    """Scripted opener: items are html strings, ints (HTTP error codes) or exceptions."""

    def __init__(self, script: list[Any], time_: FakeTime, duration: float = 0.0) -> None:
        self.script = list(script)
        self.time = time_
        self.duration = duration
        self.calls: list[tuple[Any, float, float]] = []
        self.error_bodies: list[io.BytesIO] = []

    def __call__(self, request: Any, timeout: float) -> FakeResponse:
        self.calls.append((request, timeout, self.time.t))
        self.time.t += self.duration  # the request itself takes time
        item = self.script.pop(0)
        if isinstance(item, int | tuple):
            code, headers = item if isinstance(item, tuple) else (item, {})
            body = io.BytesIO(b"")
            self.error_bodies.append(body)
            raise urllib.error.HTTPError(request.full_url, code, "err", headers, body)  # type: ignore[arg-type]
        if isinstance(item, Exception):
            raise item
        return FakeResponse(item)


def _client(
    tmp_path: Path, script: list[Any], **kwargs: Any
) -> tuple[BrefClient, FakeOpener, FakeTime]:
    ft = FakeTime()
    opener = FakeOpener(script, ft, kwargs.pop("duration", 0.0))
    client = BrefClient(
        RawCache(tmp_path / "external"),
        log_path=tmp_path / "external" / "_fetch_log.jsonl",
        sleep=ft.sleep,
        clock=ft.clock,
        opener=opener,
        **kwargs,
    )
    return client, opener, ft


def _cache_files(tmp_path: Path) -> list[Path]:
    return list((tmp_path / "external").glob("bref_coaches/*/*.json.gz"))


def test_get_fetches_caches_and_logs(tmp_path: Path, html: str) -> None:
    client, opener, _ = _client(tmp_path, [html])
    assert client.get("2023-24") == html
    request, timeout, _ = opener.calls[0]
    assert request.full_url == season_url("2023-24")
    assert request.get_header("User-agent") == UA
    assert timeout == 30.0

    files = _cache_files(tmp_path)
    assert len(files) == 1
    assert files[0].parent.name == "2023-24"
    env = json.loads(gzip.decompress(files[0].read_bytes()))
    assert env["endpoint"] == "bref_coaches"
    assert env["params"] == {"url": season_url("2023-24")}
    assert env["season"] == "2023-24"
    assert env["source"] == "basketball-reference"
    assert env["response"] == {"status": 200, "html": html}
    assert env["fetched_at"].endswith("+00:00")

    lines = _log_lines(tmp_path)
    assert len(lines) == 1
    assert lines[0]["endpoint"] == "bref_coaches"
    assert lines[0]["status"] == "ok"
    assert lines[0]["attempts"] == 1
    assert lines[0]["season"] == "2023-24"


def test_cache_hit_makes_no_request(tmp_path: Path, html: str) -> None:
    client, opener, _ = _client(tmp_path, [html])
    client.get("2023-24")
    assert client.get("2023-24") == html
    assert len(opener.calls) == 1


def test_refresh_refetches(tmp_path: Path, html: str) -> None:
    client, opener, _ = _client(tmp_path, [html, html], refresh=True)
    client.get("2023-24")
    client.get("2023-24")
    assert len(opener.calls) == 2


def test_spacing_measured_from_end_of_previous_attempt(tmp_path: Path, html: str) -> None:
    client, opener, ft = _client(tmp_path, [html, html], spacing=6.0, duration=2.0)
    client.get("2023-24")  # starts at 100, ends at 102
    ft.t += 1.0  # idle time between calls: only the remainder of the gap is slept
    client.get("2022-23")
    assert ft.sleeps == [pytest.approx(5.0)]
    # next start = previous end (102) + 6.0 spacing; a start-to-start gap would give 106
    assert opener.calls[1][2] == pytest.approx(108.0)


def test_5xx_retried_with_backoff_then_succeeds(tmp_path: Path, html: str) -> None:
    client, opener, ft = _client(tmp_path, [502, 503, html], spacing=6.0)
    assert client.get("2023-24") == html
    assert len(opener.calls) == 3
    times = [c[2] for c in opener.calls]
    # Backoff sleeps (2.0, 4.0) count toward the gap; spacing only tops up the remainder.
    assert times[1] - times[0] == pytest.approx(6.0)
    assert times[2] - times[1] == pytest.approx(6.0)
    assert 2.0 in ft.sleeps and 4.0 in ft.sleeps
    log = _log_lines(tmp_path)
    assert log[-1]["status"] == "ok" and log[-1]["attempts"] == 3


def test_429_is_final_and_reports_retry_after(tmp_path: Path) -> None:
    client, opener, _ = _client(tmp_path, [(429, {"Retry-After": "120"})])
    with pytest.raises(BrefRateLimited, match="Retry-After.*120"):
        client.get("2023-24")
    assert len(opener.calls) == 1
    log = _log_lines(tmp_path)
    assert log[0]["status"] == "failed" and log[0]["attempts"] == 1
    assert "120" in log[0]["error"]


def test_http_error_body_is_closed(tmp_path: Path) -> None:
    client, opener, _ = _client(tmp_path, [404])
    with pytest.raises(BrefError):
        client.get("2023-24")
    assert all(b.closed for b in opener.error_bodies) and opener.error_bodies


def test_incomplete_read_and_oserror_retried_and_logged(tmp_path: Path, html: str) -> None:
    script: list[Any] = [http.client.IncompleteRead(b"ab"), OSError("ssl reset"), html]
    client, opener, _ = _client(tmp_path, script)
    assert client.get("2023-24") == html
    assert len(opener.calls) == 3

    client2, _, _ = _client(tmp_path / "b", [http.client.IncompleteRead(b"x")] * 4)
    with pytest.raises(BrefError, match="IncompleteRead"):
        client2.get("2023-24")
    assert _log_lines(tmp_path / "b")[0]["status"] == "failed"


def test_unexpected_exception_is_logged_then_propagates(tmp_path: Path) -> None:
    client, _, _ = _client(tmp_path, [RuntimeError("boom")])
    with pytest.raises(RuntimeError, match="boom"):
        client.get("2023-24")
    log = _log_lines(tmp_path)
    assert log[0]["status"] == "failed" and "boom" in log[0]["error"]


def test_404_fails_at_once(tmp_path: Path) -> None:
    client, opener, _ = _client(tmp_path, [404])
    with pytest.raises(BrefError, match="404"):
        client.get("2023-24")
    assert len(opener.calls) == 1
    log = _log_lines(tmp_path)
    assert log[0]["status"] == "failed" and log[0]["attempts"] == 1


def test_timeout_and_urlerror_retried_until_exhausted(tmp_path: Path) -> None:
    script: list[Any] = [TimeoutError("t"), urllib.error.URLError("dns"), TimeoutError("t"), 500]
    client, opener, _ = _client(tmp_path, script, max_retries=3)
    with pytest.raises(BrefError):
        client.get("2023-24")
    assert len(opener.calls) == 4
    assert _cache_files(tmp_path) == []
    assert _log_lines(tmp_path)[0]["attempts"] == 4


def test_page_without_table_is_not_cached(tmp_path: Path) -> None:
    client, opener, _ = _client(tmp_path, ["<html>Just a moment...</html>"])
    with pytest.raises(BrefError, match="NBA_coaches"):
        client.get("2023-24")
    assert len(opener.calls) == 1
    assert _cache_files(tmp_path) == []
    assert _log_lines(tmp_path)[0]["status"] == "failed"


def test_spacing_below_robots_crawl_delay_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="3"):
        BrefClient(RawCache(tmp_path), log_path=tmp_path / "log.jsonl", spacing=2.9)


# ----------------------------------------------------------------------------- team codes
def _codes(rows: list[tuple[str, str, str, int, str]]) -> pd.DataFrame:
    return pd.DataFrame(
        rows, columns=["bref_team", "first_season", "last_season", "team_id", "nba_abbreviation"]
    )


def test_to_nba_teams_maps_by_season() -> None:
    codes = _codes(
        [
            ("NJN", "1979-80", "2011-12", 1610612751, "NJN"),
            ("BRK", "2012-13", "2025-26", 1610612751, "BKN"),
        ]
    )
    df = pd.DataFrame(
        {"season": ["2011-12", "2012-13"], "bref_team": ["NJN", "BRK"], "coach": ["a", "b"]}
    )
    out = to_nba_teams(df, codes)
    assert list(out["team_id"]) == [1610612751, 1610612751]
    assert list(out["nba_abbreviation"]) == ["NJN", "BKN"]
    assert list(out["coach"]) == ["a", "b"]


def test_to_nba_teams_defaults_to_shipped_codes() -> None:
    df = pd.DataFrame({"season": ["2023-24"], "bref_team": ["BRK"]})
    assert list(to_nba_teams(df)["nba_abbreviation"]) == ["BKN"]


def test_to_nba_teams_unmapped_raises_naming_it() -> None:
    codes = _codes([("BRK", "2012-13", "2025-26", 1610612751, "BKN")])
    df = pd.DataFrame({"season": ["2011-12"], "bref_team": ["BRK"]})
    with pytest.raises(ValueError, match=r"2011-12.*BRK"):
        to_nba_teams(df, codes)


def test_load_team_codes_skips_comments_and_validates(tmp_path: Path) -> None:
    header = "bref_team,first_season,last_season,team_id,nba_abbreviation\n"
    good = tmp_path / "good.csv"
    good.write_text("# note\n" + header + "AAA,2000-01,2005-06,1610612737,AAA\n")
    assert len(load_team_codes(good)) == 1

    overlap = tmp_path / "overlap.csv"
    overlap.write_text(
        header + "AAA,2000-01,2005-06,1610612737,AAA\nAAA,2005-06,2010-11,1610612737,AAA\n"
    )
    with pytest.raises(ValueError, match="AAA"):
        load_team_codes(overlap)

    inverted = tmp_path / "inv.csv"
    inverted.write_text(header + "AAA,2005-06,2000-01,1610612737,AAA\n")
    with pytest.raises(ValueError):
        load_team_codes(inverted)

    shared = tmp_path / "shared.csv"
    shared.write_text(
        header + "AAA,2000-01,2005-06,1610612737,AAA\nBBB,2003-04,2008-09,1610612737,BBB\n"
    )
    with pytest.raises(ValueError, match="1610612737"):
        load_team_codes(shared)

    badseason = tmp_path / "bs.csv"
    badseason.write_text(header + "AAA,2000-02,2005-06,1610612737,AAA\n")
    with pytest.raises(ValueError):
        load_team_codes(badseason)


def test_shipped_team_codes_key_moves() -> None:
    codes = load_team_codes(CODES_PATH)
    probes = [
        ("2011-12", "NJN", 1610612751),
        ("2012-13", "BRK", 1610612751),
        ("2007-08", "SEA", 1610612760),
        ("2008-09", "OKC", 1610612760),
        ("2000-01", "VAN", 1610612763),
        ("2001-02", "MEM", 1610612763),
        ("1984-85", "KCK", 1610612758),
        ("1985-86", "SAC", 1610612758),
        ("1983-84", "SDC", 1610612746),
        ("1984-85", "LAC", 1610612746),
        ("1996-97", "WSB", 1610612764),
        ("1997-98", "WAS", 1610612764),
        ("1988-89", "CHH", 1610612766),
        ("2001-02", "CHH", 1610612766),
        ("2004-05", "CHA", 1610612766),
        ("2014-15", "CHO", 1610612766),
        ("2002-03", "NOH", 1610612740),
        ("2005-06", "NOK", 1610612740),
        ("2006-07", "NOK", 1610612740),
        ("2007-08", "NOH", 1610612740),
        ("2013-14", "NOP", 1610612740),
        ("1988-89", "MIA", 1610612748),
        ("1989-90", "MIN", 1610612750),
        ("1989-90", "ORL", 1610612753),
        ("1995-96", "TOR", 1610612761),
        ("1995-96", "VAN", 1610612763),
    ]
    probe_df = pd.DataFrame(probes, columns=["season", "bref_team", "expect"])
    out = to_nba_teams(probe_df, codes)
    assert list(out["team_id"]) == list(probe_df["expect"])
    with pytest.raises(ValueError):  # MIA did not exist before 1988-89
        to_nba_teams(pd.DataFrame({"season": ["1987-88"], "bref_team": ["MIA"]}), codes)


def test_shipped_team_codes_give_plausible_league_sizes() -> None:
    codes = load_team_codes(CODES_PATH)
    first = codes["first_season"].map(season_start_year)
    last = codes["last_season"].map(season_start_year)
    counts = {}
    for year in range(1979, 2026):
        active = codes[first.le(year) & last.ge(year)]
        assert active["team_id"].is_unique, year
        counts[year] = len(active)
    expected = {1979: 22, 1980: 23, 1988: 25, 1989: 27, 1995: 29, 2002: 29, 2004: 30, 2023: 30}
    assert {y: counts[y] for y in expected} == expected
    assert min(counts) == 1979 and max(counts) == 2025


def test_team_codes_match_real_2023_24_game_logs() -> None:
    import duckdb

    path = Path(os.environ.get("SIMNBA_DUCKDB", str(DUCKDB_PATH)))
    if not path.exists():
        pytest.skip(f"no DuckDB at {path}")
    con = duckdb.connect(str(path), read_only=True)
    try:
        real = dict(
            con.execute(
                "select distinct TEAM_ID, TEAM_ABBREVIATION from raw_leaguegamelog__t "
                "where season = '2023-24'"
            ).fetchall()
        )
    finally:
        con.close()
    codes = load_team_codes(CODES_PATH)
    active = codes[(codes["first_season"] <= "2023-24") & (codes["last_season"] >= "2023-24")]
    assert len(real) == 30
    assert set(active["team_id"]) == set(real)
    assert {r.team_id: r.nba_abbreviation for r in active.itertuples()} == real


# ----------------------------------------------------------------------------- CLI
class FakeClient:
    def __init__(self, html: str) -> None:
        self.html = html
        self.seasons: list[str] = []

    def get(self, season: str) -> str:
        self.seasons.append(season)
        return self.html


def test_cli_multi_season_without_flag_exits_2() -> None:
    with pytest.raises(SystemExit) as exc:
        bref_coaches.main(
            ["--season", "2022-23", "--season", "2023-24"],
            client_factory=lambda refresh, spacing: FakeClient(""),
            out=io.StringIO(),
        )
    assert exc.value.code == 2


def test_cli_spacing_below_minimum_exits_2() -> None:
    with pytest.raises(SystemExit) as exc:
        bref_coaches.main(
            ["--season", "2023-24", "--spacing", "1.0"],
            client_factory=lambda refresh, spacing: FakeClient(""),
            out=io.StringIO(),
        )
    assert exc.value.code == 2


def test_cli_stops_at_first_429_and_exits_1() -> None:
    class Blocked:
        def __init__(self) -> None:
            self.seasons: list[str] = []

        def get(self, season: str) -> str:
            self.seasons.append(season)
            raise BrefRateLimited("HTTP 429 (Retry-After: 120)")

    blocked = Blocked()
    out = io.StringIO()
    rc = bref_coaches.main(
        ["--season", "2022-23", "--season", "2023-24", "--allow-multi-season"],
        client_factory=lambda refresh, spacing: blocked,
        out=out,
    )
    assert rc == 1
    assert blocked.seasons == ["2022-23"]
    assert "429" in out.getvalue() and "Retry-After: 120" in out.getvalue()


def test_cli_reports_counts_and_multi_coach_teams(html: str) -> None:
    fake = FakeClient(html)
    out = io.StringIO()
    rc = bref_coaches.main(
        ["--season", "2023-24"], client_factory=lambda refresh, spacing: fake, out=out
    )
    assert rc == 0
    assert fake.seasons == ["2023-24"]
    text = out.getvalue()
    assert "2023-24" in text and "8 coaches" in text
    assert "BRK" in text and "MIL" in text and "BOS" not in text


def test_cli_dry_run_makes_no_client() -> None:
    def boom(refresh: bool, spacing: float) -> FakeClient:
        raise AssertionError("client must not be built on --dry-run")

    out = io.StringIO()
    rc = bref_coaches.main(["--season", "2023-24", "--dry-run"], client_factory=boom, out=out)
    assert rc == 0
    assert season_url("2023-24") in out.getvalue()


def test_cli_passes_refresh_and_spacing(html: str) -> None:
    seen: dict[str, Any] = {}

    def factory(refresh: bool, spacing: float) -> FakeClient:
        seen.update(refresh=refresh, spacing=spacing)
        return FakeClient(html)

    bref_coaches.main(
        ["--season", "2023-24", "--refresh", "--spacing", "8"],
        client_factory=factory,
        out=io.StringIO(),
    )
    assert seen == {"refresh": True, "spacing": 8.0}


def test_cli_fetch_error_prints_one_line_and_exits_1() -> None:
    class Missing:
        def get(self, season: str) -> str:
            raise BrefError("https://example.test/NBA_2024_coaches.html returned HTTP 404")

    out = io.StringIO()
    rc = bref_coaches.main(
        ["--season", "2023-24"], client_factory=lambda refresh, spacing: Missing(), out=out
    )
    assert rc == 1
    lines = out.getvalue().splitlines()
    assert lines == [
        "2023-24: failed: https://example.test/NBA_2024_coaches.html returned HTTP 404"
    ]


def test_cli_page_without_coach_table_prints_one_line_and_exits_1() -> None:
    out = io.StringIO()
    rc = bref_coaches.main(
        ["--season", "2023-24"],
        client_factory=lambda refresh, spacing: FakeClient("<html><body>no table</body></html>"),
        out=out,
    )
    assert rc == 1
    lines = out.getvalue().splitlines()
    assert len(lines) == 1 and lines[0].startswith("2023-24: failed: ")


def test_cli_multiline_error_is_printed_on_one_line() -> None:
    class Broken:
        def get(self, season: str) -> str:
            raise BrefError("first line\nsecond line")

    out = io.StringIO()
    rc = bref_coaches.main(
        ["--season", "2023-24"], client_factory=lambda refresh, spacing: Broken(), out=out
    )
    assert rc == 1
    assert out.getvalue() == "2023-24: failed: first line second line\n"
