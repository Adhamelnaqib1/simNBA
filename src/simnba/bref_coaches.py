"""Fetch and parse per-season head-coach lists from Basketball-Reference.

The only non-stats.nba.com source in the project (user-approved 2026-12-18, low volume). It reuses
``RawCache``/``RequestKey`` from ``nba_client`` so pages land at
``data/external/bref_coaches/<season>/<digest>.json.gz`` in the same envelope shape, plus a
``source`` key. Standard library only for HTTP and HTML.

robots.txt allows ``/leagues/`` with ``Crawl-delay: 3``, so spacing below 3 s is refused.
"""

import argparse
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Protocol, TextIO

import pandas as pd

from simnba.config import REFERENCE_DIR, ROOT, season_start_year
from simnba.nba_client import BACKOFF_BASE_SEC, MAX_RETRIES, NbaApiError, RawCache, RequestKey

ENDPOINT = "bref_coaches"
SOURCE = "basketball-reference"
USER_AGENT = "simNBA-research/0.1 (coach history, low volume)"
MIN_SPACING_SEC = 3.0  # robots.txt Crawl-delay
DEFAULT_SPACING_SEC = 6.0
REQUEST_TIMEOUT_SEC = 30.0
DEFAULT_CACHE_ROOT = ROOT / "data/external"
DEFAULT_LOG_PATH = DEFAULT_CACHE_ROOT / "_fetch_log.jsonl"
TEAM_CODES_PATH = REFERENCE_DIR / "bref_team_codes.csv"

_TABLE_ID = "NBA_coaches"
_REQUIRED_STATS = ("coach", "team", "cur_g", "cur_w", "cur_l")
_COACH_COLUMNS = ["season", "bref_team", "coach", "order", "games", "wins", "losses"]


# Subclass of NbaApiError so callers can catch every fetch failure with one except clause.
class BrefError(NbaApiError):
    """Raised when a Basketball-Reference page cannot be fetched or is not the expected page."""


class BrefRateLimited(BrefError):
    """HTTP 429: a temporary block, so callers must stop rather than keep requesting."""


class _RetryableError(Exception):
    """Internal: one attempt failed in a way worth retrying."""


def season_url(season: str) -> str:
    """Return the coaches-page URL; BR names seasons by end year ("2023-24" -> NBA_2024)."""
    end_year = season_start_year(season) + 1
    return f"https://www.basketball-reference.com/leagues/NBA_{end_year}_coaches.html"


# --------------------------------------------------------------------------------------- client
class BrefClient:
    """Polite, cached fetcher for BR coaches pages: one request at a time, spaced out."""

    def __init__(
        self,
        cache: RawCache,
        *,
        log_path: Path,
        refresh: bool = False,
        spacing: float = DEFAULT_SPACING_SEC,
        timeout: float = REQUEST_TIMEOUT_SEC,
        max_retries: int = MAX_RETRIES,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        opener: Callable[..., Any] = urllib.request.urlopen,
    ) -> None:
        if spacing < MIN_SPACING_SEC:
            raise ValueError(
                f"spacing {spacing} is below the robots.txt Crawl-delay of {MIN_SPACING_SEC}s"
            )
        self.cache = cache
        self.log_path = log_path
        self.refresh = refresh
        self.spacing = spacing
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._opener = opener
        self._last_attempt: float | None = None

    def get(self, season: str) -> str:
        """Return the coaches page HTML for ``season``, from cache unless ``refresh``."""
        url = season_url(season)
        params = {"url": url}
        key = RequestKey.make(ENDPOINT, params, season)
        if not self.refresh:
            cached = self.cache.load(key)
            if cached is not None:
                return _html_of(cached, self.cache.path_for(key))

        attempts = 0
        try:
            last_error = "no attempt made"
            for attempt in range(self.max_retries + 1):
                attempts = attempt + 1
                try:
                    html = self._attempt(url)
                except _RetryableError as exc:
                    last_error = str(exc)
                    if attempt < self.max_retries:
                        self._sleep(BACKOFF_BASE_SEC * 2**attempt)
                    continue
                self.cache.save(key, _envelope(params, season, html))
                self._log(season, params, "ok", attempts, None)
                return html
            raise BrefError(f"{url} failed after {attempts} attempts: {last_error}")
        except Exception as exc:
            # Every live outcome is logged, including bugs and cache-write errors; then re-raised.
            self._log(season, params, "failed", attempts, f"{type(exc).__name__}: {exc}")
            raise

    def _attempt(self, url: str) -> str:
        """One HTTP request. Retryable failures raise ``_RetryableError``; others ``BrefError``."""
        self._wait_for_spacing()
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with self._opener(request, timeout=self.timeout) as response:
                status = int(response.status)
                body: bytes = response.read()
        except urllib.error.HTTPError as exc:
            retry_after = exc.headers.get("Retry-After") if exc.headers is not None else None
            exc.close()
            raise _status_error(exc.code, retry_after) from exc
        except (urllib.error.URLError, http.client.HTTPException, OSError) as exc:
            raise _RetryableError(f"{type(exc).__name__}: {exc}") from exc
        finally:
            # Stamped after the attempt so backoff sleeps count toward the next gap.
            self._last_attempt = self._clock()
        if status != 200:
            raise _status_error(status)
        try:
            html = body.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise BrefError(f"{url} returned non-UTF-8 content: {exc}") from exc
        if f'id="{_TABLE_ID}"' not in html and f"id='{_TABLE_ID}'" not in html:
            raise BrefError(f"{url} has no {_TABLE_ID} table (blocked or changed page?)")
        return html

    def _wait_for_spacing(self) -> None:
        if self._last_attempt is None:
            return
        remaining = self.spacing - (self._clock() - self._last_attempt)
        if remaining > 0:
            self._sleep(remaining)

    def _log(
        self, season: str, params: dict[str, str], status: str, attempts: int, error: str | None
    ) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = {
            "ts": _utc_now(),
            "endpoint": ENDPOINT,
            "season": season,
            "params": params,
            "status": status,
            "attempts": attempts,
            "error": error,
        }
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(line) + "\n")


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _status_error(code: int, retry_after: str | None = None) -> Exception:
    """5xx is worth retrying. 429 is a temporary block, so it is final; so is any other non-200."""
    if code == 429:
        hint = f" (Retry-After: {retry_after})" if retry_after else ""
        return BrefRateLimited(f"HTTP 429{hint}")
    if 500 <= code < 600:
        return _RetryableError(f"HTTP {code}")
    return BrefError(f"HTTP {code}")


def _envelope(params: dict[str, str], season: str, html: str) -> dict[str, Any]:
    return {
        "endpoint": ENDPOINT,
        "params": params,
        "season": season,
        "fetched_at": _utc_now(),
        "source": SOURCE,
        "response": {"status": 200, "html": html},
    }


def _html_of(envelope: dict[str, Any], path: Path) -> str:
    response = envelope.get("response")
    html = response.get("html") if isinstance(response, dict) else None
    if not isinstance(html, str):
        raise BrefError(f"cache file {path} has no response.html")
    return html


# --------------------------------------------------------------------------------------- parser
class _CoachTableParser(HTMLParser):
    """Collect ``data-stat`` cells of each ``tbody`` row of ``table#NBA_coaches``."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.found = False
        self.rows: list[tuple[str, dict[str, str]]] = []  # (row class, stat -> text)
        self._in_table = False
        self._in_body = False
        self._row_class: str | None = None
        self._cells: dict[str, str] = {}
        self._stat: str | None = None
        self._text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag == "table" and attributes.get("id") == _TABLE_ID:
            self.found = self._in_table = True
        elif not self._in_table:
            return
        elif tag == "tbody":
            self._in_body = True
        elif tag == "tr" and self._in_body:
            if self._row_class is not None:
                raise ValueError(f"malformed {_TABLE_ID} table: <tr> opened inside another row")
            self._row_class = attributes.get("class") or ""
            self._cells = {}
        elif tag in ("td", "th") and self._row_class is not None:
            self._stat = attributes.get("data-stat")
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._stat is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self._in_table:
            self._in_table = self._in_body = False
        elif tag == "tbody":
            self._in_body = False
        elif tag in ("td", "th") and self._stat is not None:
            self._cells[self._stat] = "".join(self._text).strip()
            self._stat = None
        elif tag == "tr" and self._row_class is not None:
            self.rows.append((self._row_class, self._cells))
            self._row_class = None


def parse_coaches(html: str, season: str) -> pd.DataFrame:
    """Parse a BR coaches page into one row per (team, coach) stint for ``season``.

    ``order`` is the 0-based position within the team in page order; games/wins/losses are the
    current-season regular-season record. Raises ValueError for a missing table, a missing
    ``data-stat`` column or a non-integer count.
    """
    parser = _CoachTableParser()
    parser.feed(html)
    parser.close()
    if not parser.found:
        raise ValueError(f"no table with id {_TABLE_ID!r} in page")

    records: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for row_class, cells in parser.rows:
        coach = cells.get("coach", "")
        if "thead" in row_class.split() or coach == "Coach":
            continue
        if coach == "":
            if any(cells.get(stat) for stat in _REQUIRED_STATS[1:]):
                raise ValueError(f"row with empty coach name but data: {cells}")
            continue  # spacer row
        missing = [stat for stat in _REQUIRED_STATS if stat not in cells]
        if missing:
            raise ValueError(f"row for {cells['coach']!r} lacks data-stat column(s) {missing}")
        team = cells["team"]
        order = seen.get(team, 0)
        seen[team] = order + 1
        try:
            counts = [int(cells[stat]) for stat in ("cur_g", "cur_w", "cur_l")]
        except ValueError as exc:
            raise ValueError(f"non-integer G/W/L for {cells['coach']!r} ({team}): {exc}") from exc
        records.append(
            {
                "season": season,
                "bref_team": team,
                "coach": cells["coach"],
                "order": order,
                "games": counts[0],
                "wins": counts[1],
                "losses": counts[2],
            }
        )
    return pd.DataFrame.from_records(records, columns=_COACH_COLUMNS).astype(
        {"order": "int64", "games": "int64", "wins": "int64", "losses": "int64"}
    )


# --------------------------------------------------------------------------------- team codes
def load_team_codes(path: Path = TEAM_CODES_PATH) -> pd.DataFrame:
    """Load and validate the BR-code -> NBA franchise table (``#`` lines are comments)."""
    codes = pd.read_csv(path, comment="#", dtype={"team_id": "int64"})
    expected = ["bref_team", "first_season", "last_season", "team_id", "nba_abbreviation"]
    if list(codes.columns) != expected:
        raise ValueError(f"{path} columns {list(codes.columns)} != {expected}")
    codes["_first"] = codes["first_season"].map(season_start_year)  # ValueError on bad season
    codes["_last"] = codes["last_season"].map(season_start_year)
    bad = codes[codes["_first"] > codes["_last"]]
    if not bad.empty:
        raise ValueError(f"first_season after last_season for {sorted(bad['bref_team'])}")
    for team, group in codes.sort_values("_first").groupby("bref_team"):
        if (group["_first"].to_numpy()[1:] <= group["_last"].to_numpy()[:-1]).any():
            raise ValueError(f"overlapping season ranges for bref_team {team}")
    for year in range(int(codes["_first"].min()), int(codes["_last"].max()) + 1):
        active = codes[(codes["_first"] <= year) & (codes["_last"] >= year)]
        shared = active[active["team_id"].duplicated(keep=False)]
        if not shared.empty:
            raise ValueError(
                f"team_id {sorted(set(shared['team_id']))} maps to several bref codes in {year}"
            )
    return codes.drop(columns=["_first", "_last"]).reset_index(drop=True)


def to_nba_teams(df: pd.DataFrame, codes: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add ``team_id`` and ``nba_abbreviation`` by (season, bref_team); ValueError if unmapped.

    ``codes`` defaults to the shipped ``data/reference/bref_team_codes.csv``.
    """
    if codes is None:
        codes = load_team_codes()
    ranges = codes.assign(
        _first=codes["first_season"].map(season_start_year),
        _last=codes["last_season"].map(season_start_year),
    )
    left = df.assign(_year=df["season"].map(season_start_year), _row=range(len(df)))
    merged = left.merge(ranges, on="bref_team", how="left")
    hit = merged[(merged["_year"] >= merged["_first"]) & (merged["_year"] <= merged["_last"])]
    unmapped = left[~left["_row"].isin(hit["_row"])]
    if not unmapped.empty:
        pairs = sorted(set(zip(unmapped["season"], unmapped["bref_team"], strict=True)))
        raise ValueError(f"no NBA team mapping for (season, bref_team): {pairs}")
    hit = hit.sort_values("_row")
    out = df.copy()
    out["team_id"] = hit["team_id"].to_numpy()
    out["nba_abbreviation"] = hit["nba_abbreviation"].to_numpy()
    return out


# ------------------------------------------------------------------------------------------ CLI
class _Fetcher(Protocol):
    def get(self, season: str) -> str: ...


ClientFactory = Callable[[bool, float], _Fetcher]


def _default_client_factory(refresh: bool, spacing: float) -> _Fetcher:
    return BrefClient(
        RawCache(DEFAULT_CACHE_ROOT), log_path=DEFAULT_LOG_PATH, refresh=refresh, spacing=spacing
    )


def _spacing_arg(value: str) -> float:
    try:
        spacing = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"not a number: {value!r}") from exc
    if spacing < MIN_SPACING_SEC:
        raise argparse.ArgumentTypeError(f"must be >= {MIN_SPACING_SEC} (robots.txt Crawl-delay)")
    return spacing


def _season_arg(value: str) -> str:
    try:
        season_start_year(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return value


def _one_line(text: str) -> str:
    """Collapse whitespace so a multi-line error message still prints on one line."""
    return " ".join(text.split())


def main(
    argv: Sequence[str] | None = None,
    *,
    client_factory: ClientFactory = _default_client_factory,
    out: TextIO = sys.stdout,
) -> int:
    """CLI entry point: fetch (cached) and summarise coaches pages. Returns the exit code."""
    parser = argparse.ArgumentParser(prog="python -m simnba.bref_coaches", description=__doc__)
    parser.add_argument("--season", action="append", type=_season_arg, required=True)
    parser.add_argument("--allow-multi-season", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--spacing", type=_spacing_arg, default=DEFAULT_SPACING_SEC)
    args = parser.parse_args(argv)
    seasons: list[str] = args.season
    if len(seasons) > 1 and not args.allow_multi_season:
        parser.error("more than one --season needs --allow-multi-season")

    if args.dry_run:
        for season in seasons:
            print(f"{season}: would fetch {season_url(season)}", file=out)
        return 0

    client = client_factory(args.refresh, args.spacing)
    for season in seasons:
        try:
            page = client.get(season)
            coaches = parse_coaches(page, season)
        except BrefRateLimited as exc:
            print(f"{season}: stopped, Basketball-Reference is rate limiting us: {exc}", file=out)
            return 1
        except (BrefError, ValueError) as exc:
            # parse_coaches raises ValueError, not BrefError, for a cached page without the table.
            print(_one_line(f"{season}: failed: {exc}"), file=out)
            return 1
        per_team = coaches.groupby("bref_team", sort=False)["coach"].count()
        multi = sorted(per_team[per_team > 1].index)
        print(
            f"{season}: {len(coaches)} coaches; teams with >1 coach: {', '.join(multi)}", file=out
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
