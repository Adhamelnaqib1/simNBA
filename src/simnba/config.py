"""Project-wide constants, paths, tiers and season helpers."""

import re
from pathlib import Path
from typing import Literal, get_args

Tier = Literal[
    "gamelogs",
    "box",
    "shots",
    "schedule",
    "rosters",
    "lineups",
    "tracking",
    "playtypes",
    "hustle",
    "rotation",
    "pbp",
]
# Fetch order: gamelogs must come first because team and game ids are read from its cache.
TIERS: tuple[Tier, ...] = get_args(Tier)

FIRST_SEASON: dict[Tier, str] = {
    "gamelogs": "1979-80",
    "box": "1996-97",
    "shots": "1996-97",
    "schedule": "1996-97",
    "rosters": "1979-80",
    "lineups": "2007-08",
    "tracking": "2013-14",
    "playtypes": "2012-13",
    "hustle": "2016-17",
    "rotation": "1996-97",
    "pbp": "1996-97",
}
LAST_COMPLETE_SEASON = "2025-26"
# The season being played now. Only these tiers are fetched for it, for the site's rosters and
# schedule; no model is fitted on them.
CURRENT_SEASON = "2026-27"
CURRENT_TIERS: tuple[Tier, ...] = ("gamelogs", "schedule", "rosters")
PBP_BACKFILL_FIRST_SEASON = "1996-97"  # first season of PlayByPlayV3 and GameRotation
SEED = 42

# Seasons are fixed by the plan before any fitting. Held-out seasons never touch training:
# every training-side module reads these names, and the guards derive from HELDOUT_SEASONS.
TRAIN_LAST = "2023-24"
HELDOUT_SEASONS: tuple[str, ...] = ("2024-25", "2025-26")
# Two-sided 95% normal quantile: the tie limit for verdicts and the half-width of 95% intervals.
TIE_Z = 1.96

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data/raw"
PROCESSED_DIR = ROOT / "data/processed"
DUCKDB_PATH = ROOT / "data/simnba.duckdb"
FETCH_LOG = RAW_DIR / "_fetch_log.jsonl"
REFERENCE_DIR = ROOT / "data/reference"
REPORTS_GENERATED_DIR = ROOT / "reports/generated"

_SEASON_RE = re.compile(r"^(\d{4})-(\d{2})$")


def season_str(start_year: int) -> str:
    """Return the season label for a start year: 2023 -> "2023-24", 1999 -> "1999-00"."""
    return f"{start_year}-{(start_year + 1) % 100:02d}"


def season_start_year(season: str) -> int:
    """Return the start year of ``season``; ValueError if malformed or the suffix is wrong."""
    match = _SEASON_RE.fullmatch(season)
    if match is None:
        raise ValueError(f"invalid season {season!r}; expected YYYY-YY, e.g. 2023-24")
    start = int(match.group(1))
    if int(match.group(2)) != (start + 1) % 100:
        raise ValueError(f"invalid season {season!r}; suffix must be {season_str(start)[-2:]}")
    return start


def season_range(first: str, last: str) -> list[str]:
    """Return the season labels from ``first`` to ``last`` inclusive, in order.

    Both ends are validated by ``season_start_year``. When ``first`` is after ``last`` the
    result is empty.
    """
    return [season_str(y) for y in range(season_start_year(first), season_start_year(last) + 1)]


def season_id(season: str) -> str:
    """Return the NBA SEASON_ID for a regular season: "2023-24" -> "22023"."""
    return f"2{season_start_year(season)}"


def tier_available(tier: Tier, season: str) -> bool:
    """True when ``tier`` is fetchable for ``season``.

    That is every tier from its first season through ``LAST_COMPLETE_SEASON``, plus the
    ``CURRENT_TIERS`` for ``CURRENT_SEASON``. The running season has no complete data, so the
    other tiers stay off for it, and no season after it is available.
    """
    if season == CURRENT_SEASON and tier in CURRENT_TIERS:
        return True
    year = season_start_year(season)
    return season_start_year(FIRST_SEASON[tier]) <= year <= season_start_year(LAST_COMPLETE_SEASON)
