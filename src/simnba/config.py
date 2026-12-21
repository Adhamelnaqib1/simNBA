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
PBP_BACKFILL_FIRST_SEASON = "2007-08"
SEED = 42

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


def season_id(season: str) -> str:
    """Return the NBA SEASON_ID for a regular season: "2023-24" -> "22023"."""
    return f"2{season_start_year(season)}"


def tier_available(tier: Tier, season: str) -> bool:
    """True when ``tier`` has data for ``season`` (first season through last complete one)."""
    year = season_start_year(season)
    return season_start_year(FIRST_SEASON[tier]) <= year <= season_start_year(LAST_COMPLETE_SEASON)
