"""Rate-limited, retried, cached access to stats.nba.com via nba_api.

Every cache file is an envelope: ``{"endpoint", "params", "season", "fetched_at",
"nba_api_version", "response"}`` where ``response`` is nba_api's ``get_dict()`` output.

This is the only module in the package allowed to import ``nba_api.stats.endpoints``; the import
is lazy (inside the default endpoint factory) so tests and offline code never load it.
"""

import gzip
import hashlib
import json
import os
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import nba_api

REQUEST_SPACING_SEC = 1.5
REQUEST_TIMEOUT_SEC = 60
MAX_RETRIES = 3
BACKOFF_BASE_SEC = 2.0

# nba_api binds its own headers at import time, so reassigning the library's
# STATS_HEADERS has no effect; every endpoint is given these explicitly.
STATS_HEADERS: dict[str, str] = {
    "Host": "stats.nba.com",
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
    "Referer": "https://www.nba.com/",
    "Origin": "https://www.nba.com",
    "Connection": "keep-alive",
    # stats.nba.com drops requests without these (observed 2026-12-10).
    "Sec-Fetch-Site": "same-site",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Dest": "empty",
}

Params = Mapping[str, str | int]


class NbaApiError(RuntimeError):
    """Raised when a stats.nba.com request still fails after all retries."""


@dataclass(frozen=True)
class RequestKey:
    """Identity of one API request: endpoint class name, normalized params, season."""

    endpoint: str
    params: tuple[tuple[str, str], ...]
    season: str | None

    @classmethod
    def make(cls, endpoint: str, params: Params, season: str | None) -> "RequestKey":
        """Build a key with values stringified and sorted by name, so order/int-vs-str is moot."""
        return cls(endpoint, tuple(sorted((k, str(v)) for k, v in params.items())), season)

    def digest(self) -> str:
        """Return a stable 16-hex-char hash of the endpoint and params (season is in the path)."""
        payload = json.dumps(
            {"endpoint": self.endpoint, "params": dict(self.params)}, sort_keys=True
        )
        return hashlib.sha1(payload.encode()).hexdigest()[:16]  # noqa: S324 - not security


class RawCache:
    """On-disk gzip-JSON cache of envelopes: ``root/<endpoint>/<season|none>/<digest>.json.gz``."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def path_for(self, key: RequestKey) -> Path:
        """Return the cache file path for ``key``."""
        return self.root / key.endpoint.lower() / (key.season or "none") / f"{key.digest()}.json.gz"

    def load(self, key: RequestKey) -> dict[str, Any] | None:
        """Return the cached envelope, or None when nothing is cached."""
        path = self.path_for(key)
        if not path.exists():
            return None
        envelope: dict[str, Any] = json.loads(gzip.decompress(path.read_bytes()))
        return envelope

    def save(self, key: RequestKey, envelope: dict[str, Any]) -> Path:
        """Atomically write ``envelope``; a crash never leaves a partial cache file."""
        path = self.path_for(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        # Serialize before touching disk so an unserializable envelope leaves nothing behind.
        data = gzip.compress(json.dumps(envelope).encode())
        fd, tmp_name = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp_name, path)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
        return path

    def iter_envelopes(
        self, endpoint: str | None = None, season: str | None = None
    ) -> Iterator[dict[str, Any]]:
        """Yield cached envelopes in sorted path order, optionally filtered."""
        if not self.root.is_dir():
            return
        for path in sorted(self.root.glob("*/*/*.json.gz")):
            envelope: dict[str, Any] = json.loads(gzip.decompress(path.read_bytes()))
            if (
                endpoint is not None
                and str(envelope.get("endpoint", "")).lower() != endpoint.lower()
            ):
                continue
            if season is not None and envelope.get("season") != season:
                continue
            yield envelope


def _has_nonempty_list(node: Any) -> bool:
    if isinstance(node, list):
        return len(node) > 0
    if isinstance(node, dict):
        return any(_has_nonempty_list(v) for v in node.values())
    return False


def is_empty_response(response: Mapping[str, Any]) -> bool:
    """True when the response carries no data rows.

    Classic payloads (``resultSets``/``resultSet``) are empty when every ``rowSet`` is. Others
    (V3 play-by-play, schedules) are empty when no non-empty list appears anywhere.
    """
    sets: list[Any] | None = None
    if "resultSets" in response:
        raw = response["resultSets"]
        sets = list(raw.values()) if isinstance(raw, dict) else list(raw)
    elif "resultSet" in response:
        sets = [response["resultSet"]]
    if sets is not None:
        return not any(isinstance(s, Mapping) and s.get("rowSet") for s in sets)
    return not _has_nonempty_list(dict(response))


@dataclass
class FetchStats:
    """Counters for one client's lifetime."""

    live: int = 0
    cached: int = 0
    empty: int = 0
    failed: int = 0


def _utc_now() -> str:
    return datetime.now(UTC).isoformat()


def _default_endpoint_factory(name: str) -> Callable[..., Any]:
    """Resolve an nba_api endpoint class by name (lazy import keeps this module offline-safe)."""
    from nba_api.stats import endpoints

    cls: Callable[..., Any] | None = getattr(endpoints, name, None)
    if cls is None:
        raise NbaApiError(f"unknown nba_api endpoint: {name}")
    return cls


class NbaClient:
    """Fetches endpoints with caching, request spacing, retry/backoff and a fetch log."""

    def __init__(
        self,
        cache: RawCache,
        *,
        refresh: bool = False,
        spacing: float = REQUEST_SPACING_SEC,
        timeout: float = REQUEST_TIMEOUT_SEC,
        max_retries: int = MAX_RETRIES,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
        now: Callable[[], str] = _utc_now,
        endpoint_factory: Callable[[str], Callable[..., Any]] = _default_endpoint_factory,
        log_path: Path | None = None,
    ) -> None:
        self.cache = cache
        self.refresh = refresh
        self.spacing = spacing
        self.timeout = timeout
        self.max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._now = now
        self._factory = endpoint_factory
        self.log_path = log_path
        self.stats = FetchStats()
        self._last_attempt: float | None = None

    def _wait_for_spacing(self) -> None:
        if self._last_attempt is not None:
            remaining = self.spacing - (self._clock() - self._last_attempt)
            if remaining > 0:
                self._sleep(remaining)
        self._last_attempt = self._clock()

    def _log(
        self,
        endpoint: str,
        season: str | None,
        params: Params,
        status: str,
        attempts: int,
        error: str | None,
    ) -> None:
        if self.log_path is None:
            return
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        line = {
            "ts": self._now(),
            "endpoint": endpoint,
            "season": season,
            "params": dict(params),
            "status": status,
            "attempts": attempts,
            "error": error,
        }
        with self.log_path.open("a") as fh:
            fh.write(json.dumps(line) + "\n")

    def get(self, endpoint: str, params: Params, *, season: str | None) -> dict[str, Any]:
        """Return the envelope for a request, from cache or live (see module docs)."""
        key = RequestKey.make(endpoint, params, season)
        if not self.refresh:
            hit = self.cache.load(key)
            if hit is not None:
                self.stats.cached += 1
                return hit

        endpoint_cls = self._factory(endpoint)
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            self._wait_for_spacing()
            try:
                response = endpoint_cls(
                    **params, headers=STATS_HEADERS, timeout=self.timeout
                ).get_dict()
            except Exception as exc:  # noqa: BLE001 - nba_api/requests raise many types; all retryable
                last_error = exc
                if attempt < self.max_retries:
                    self._sleep(BACKOFF_BASE_SEC * 2**attempt)
                continue
            envelope: dict[str, Any] = {
                "endpoint": endpoint,
                "params": dict(params),
                "season": season,
                "fetched_at": self._now(),
                "nba_api_version": nba_api.__version__,
                "response": response,
            }
            self.stats.live += 1
            if is_empty_response(response):
                # Empty is often "not available yet"; caching it would pin the gap.
                self.stats.empty += 1
                self._log(endpoint, season, params, "empty", attempt + 1, None)
            else:
                self.cache.save(key, envelope)
                self._log(endpoint, season, params, "ok", attempt + 1, None)
            return envelope

        self.stats.failed += 1
        self._log(endpoint, season, params, "failed", self.max_retries + 1, str(last_error))
        raise NbaApiError(
            f"{endpoint} failed after {self.max_retries + 1} attempts: {last_error}"
        ) from last_error
