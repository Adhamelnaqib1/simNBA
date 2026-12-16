"""CLI: ``uv run python -m simnba.fetch --season 2023-24 [--tier T] [--dry-run]``."""

import argparse
import sys
from collections.abc import Callable, Sequence
from typing import Any, TextIO

from simnba.config import FETCH_LOG, RAW_DIR, TIERS, Tier, season_start_year, tier_available
from simnba.fetch.requests import (
    Request,
    game_requests,
    season_requests,
    team_requests,
    teams_and_games,
)
from simnba.nba_client import REQUEST_SPACING_SEC, NbaApiError, NbaClient, RawCache, RequestKey

PROGRESS_EVERY = 50
# Hard network-etiquette floor from CLAUDE.md §13 (>= 0.6 s between requests); a user-mandated
# constraint, not a tuned value.
MIN_SPACING_SEC = 0.6
TEAM_TIERS = ("rosters", "lineups")
GAME_TIERS = ("rotation", "pbp")


def _default_client_factory(**kwargs: Any) -> NbaClient:
    cache: RawCache = kwargs.pop("cache")
    return NbaClient(cache, log_path=FETCH_LOG, **kwargs)


def _spacing(value: str) -> float:
    """argparse type for ``--spacing``: seconds, never below ``MIN_SPACING_SEC``."""
    seconds = float(value)
    if seconds < MIN_SPACING_SEC:
        raise argparse.ArgumentTypeError(
            f"{seconds} is below the {MIN_SPACING_SEC} s minimum spacing between requests"
        )
    return seconds


def _positive_int(value: str) -> int:
    """argparse type for ``--limit-games``: an integer of at least 1."""
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"{n} is not at least 1")
    return n


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m simnba.fetch", description=__doc__)
    p.add_argument("--season", action="append", required=True, help="e.g. 2023-24; repeatable")
    p.add_argument("--tier", action="append", choices=TIERS, help="default: all; repeatable")
    p.add_argument("--refresh", action="store_true", help="refetch even when cached")
    p.add_argument("--dry-run", action="store_true", help="count cached vs to-fetch; no calls")
    p.add_argument(
        "--limit-games", type=_positive_int, help="only the first N game ids (smoke tests)"
    )
    p.add_argument(
        "--spacing",
        type=_spacing,
        default=REQUEST_SPACING_SEC,
        help=f"seconds between requests (minimum {MIN_SPACING_SEC})",
    )
    p.add_argument("--allow-multi-season", action="store_true", help="needs user approval")
    return p


class _Run:
    """State of one CLI invocation: counters and progress output."""

    def __init__(self, client: Any, out: TextIO) -> None:
        self.client = client
        self.out = out
        self.done = 0
        self.failed = 0

    def say(self, msg: str) -> None:
        print(msg, file=self.out)

    def progress(self, tier: str, done: int, total: int) -> None:
        s = self.client.stats
        self.say(
            f"[{tier}] {done}/{total} live={s.live} cached={s.cached} "
            f"empty={s.empty} failed={s.failed}"
        )

    def fetch(self, req: Request) -> None:
        """Run one request; an NbaApiError is reported and counted, never swallowed."""
        try:
            self.client.get(req.endpoint, req.kwargs(), season=req.season)
        except NbaApiError as exc:
            self.failed += 1
            self.say(f"FAILED {req.endpoint} {req.kwargs()}: {exc}")
        self.done += 1

    def fetch_all(self, tier: str, reqs: Sequence[Request]) -> None:
        for i, req in enumerate(reqs, 1):
            self.fetch(req)
            if i % PROGRESS_EVERY == 0 and i != len(reqs):
                self.progress(tier, i, len(reqs))
        self.progress(tier, len(reqs), len(reqs))


def _planned(tier: Tier, season: str, ids: tuple[list[int], list[str]] | None) -> list[Request]:
    """Requests for a tier; ids is None for season tiers, required for team/game tiers."""
    if tier in TEAM_TIERS:
        assert ids is not None
        return team_requests(tier, season, ids[0])
    if tier in GAME_TIERS:
        assert ids is not None
        return game_requests(tier, season, ids[1])
    return season_requests(tier, season)


def _dry_run(
    cache: RawCache, season: str, tiers: list[Tier], limit: int | None, out: TextIO
) -> None:
    for tier in tiers:
        if not tier_available(tier, season):
            print(f"{season}: skip {tier} (not available for this season)", file=out)
            continue
        ids = teams_and_games(cache, season)
        if tier in TEAM_TIERS + GAME_TIERS:
            if ids is None:
                print(f"{season} [{tier}] unknown until gamelogs are cached", file=out)
                continue
            if limit is not None:
                ids = (ids[0], ids[1][:limit])
        reqs = _planned(tier, season, ids)
        cached = sum(
            cache.path_for(RequestKey.make(r.endpoint, r.kwargs(), r.season)).exists() for r in reqs
        )
        print(
            f"{season} [{tier}] total={len(reqs)} cached={cached} to-fetch={len(reqs) - cached}",
            file=out,
        )


def _run_season(
    run: _Run, cache: RawCache, season: str, tiers: list[Tier], limit: int | None
) -> None:
    for tier in tiers:
        if not tier_available(tier, season):
            run.say(f"{season}: skip {tier} (not available for this season)")
            continue
        ids = None
        if tier in TEAM_TIERS + GAME_TIERS:
            ids = teams_and_games(cache, season)
            if ids is None:
                run.say(f"{season}: skip {tier} (gamelogs not cached; fetch gamelogs first)")
                continue
        if tier == "rotation":
            assert ids is not None
            games = ids[1][:limit] if limit is not None else ids[1]
            # Interleave rotation then pbp per game so a partial run leaves complete games.
            wanted = [t for t in ("rotation", "pbp") if t in tiers and tier_available(t, season)]
            reqs: list[Request] = []
            for game in games:
                for t in wanted:
                    reqs += game_requests(t, season, [game])
            run.fetch_all("rotation+pbp" if len(wanted) > 1 else "rotation", reqs)
            continue
        if tier == "pbp" and "rotation" in tiers:
            continue  # already fetched interleaved with rotation
        if tier == "pbp":
            assert ids is not None
            ids = (ids[0], ids[1][:limit] if limit is not None else ids[1])
        run.say(f"{season}: {tier}")
        run.fetch_all(tier, _planned(tier, season, ids))


def main(
    argv: list[str] | None = None,
    *,
    client_factory: Callable[..., Any] = _default_client_factory,
    cache: RawCache | None = None,
    out: TextIO = sys.stdout,
) -> int:
    """Run the fetch CLI; returns the process exit code."""
    args = _parser().parse_args(argv)
    seasons: list[str] = args.season
    try:
        for s in seasons:
            season_start_year(s)
    except ValueError as exc:
        print(f"error: {exc}", file=out)
        return 2
    if len(seasons) > 1 and not args.allow_multi_season:
        print(
            "error: multiple seasons need --allow-multi-season; a multi-season backfill needs "
            "user approval (CLAUDE.md §8)",
            file=out,
        )
        return 2
    wanted = set(args.tier or TIERS)
    tiers = [t for t in TIERS if t in wanted]  # canonical order, whatever the flag order
    cache = cache if cache is not None else RawCache(RAW_DIR)

    if args.dry_run:
        for season in seasons:
            _dry_run(cache, season, tiers, args.limit_games, out)
        return 0

    client = client_factory(cache=cache, refresh=args.refresh, spacing=args.spacing)
    run = _Run(client, out)
    try:
        for season in seasons:
            _run_season(run, cache, season, tiers, args.limit_games)
    except KeyboardInterrupt:
        print("interrupted; rerun to resume (cache is consistent)", file=out)
        return 130
    s = client.stats
    run.say(
        f"done: {run.done} requests live={s.live} cached={s.cached} "
        f"empty={s.empty} failed={run.failed}"
    )
    return 1 if run.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
