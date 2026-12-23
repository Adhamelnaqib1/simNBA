"""Plan the exact stats.nba.com requests for each fetch tier."""

import itertools
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from simnba.config import Tier, tier_available
from simnba.nba_client import RawCache, RequestKey
from simnba.parse import frames

Value = str | int
REGULAR = "Regular Season"


@dataclass(frozen=True)
class Request:
    """One endpoint call: class name, ordered params and the season it belongs to."""

    endpoint: str
    params: tuple[tuple[str, Value], ...]
    season: str

    def kwargs(self) -> dict[str, Value]:
        """Return the params as keyword arguments for the endpoint class."""
        return dict(self.params)


def _req(endpoint: str, season: str, *params: tuple[str, Value]) -> Request:
    return Request(endpoint, params, season)


def _check(tier: Tier, season: str, allowed: tuple[Tier, ...], kind: str) -> None:
    if tier not in allowed:
        raise ValueError(f"tier {tier!r} is not a {kind} tier")
    if not tier_available(tier, season):
        raise ValueError(f"tier {tier!r} is not available for {season}")


# A row of the season table: tier, endpoint, and params as (name, values). The planner
# makes one request per combination of values, the first param varying slowest. Param names and
# values form the cache key, so changing one triggers a new download; order is kept only so the
# request lists stay stable. The season param is always first and is added by season_requests.
_ParamSpec = tuple[tuple[str, tuple[Value, ...]], ...]
_SeasonRow = tuple[Tier, str, _ParamSpec]

_SEASON_TYPE = ("season_type_all_star", (REGULAR,))
_PER_MODE_DETAILED = ("per_mode_detailed", ("Totals",))
_PER_MODE_SIMPLE = ("per_mode_simple", ("Totals",))
_PT_MEASURES = (
    "SpeedDistance", "Rebounding", "Possessions", "CatchShoot", "PullUpShot", "Defense",
    "Drives", "Passing", "ElbowTouch", "PostTouch", "PaintTouch", "Efficiency",
)  # fmt: skip
_DEFENSE_CATEGORIES = (
    "Overall", "3 Pointers", "2 Pointers", "Less Than 6Ft", "Less Than 10Ft",
    "Greater Than 15Ft",
)  # fmt: skip
_PLAY_TYPES = (
    "Transition", "Isolation", "PRBallHandler", "PRRollman", "Postup", "Spotup",
    "Handoff", "Cut", "OffScreen", "OffRebound", "Misc",
)  # fmt: skip

_SEASON_TABLE: tuple[_SeasonRow, ...] = (
    (
        "gamelogs",
        "LeagueGameLog",
        (("player_or_team_abbreviation", ("T", "P")), _SEASON_TYPE),
    ),
    (
        "box",
        "LeagueDashPlayerStats",
        (
            (
                "measure_type_detailed_defense",
                ("Base", "Advanced", "Usage", "Scoring", "Defense", "Misc"),
            ),
            _PER_MODE_DETAILED,
            _SEASON_TYPE,
        ),
    ),
    (
        "box",
        "LeagueDashTeamStats",
        (
            (
                "measure_type_detailed_defense",
                ("Base", "Advanced", "Four Factors", "Misc", "Scoring", "Opponent"),
            ),
            _PER_MODE_DETAILED,
            _SEASON_TYPE,
        ),
    ),
    (
        "shots",
        "LeagueDashPlayerShotLocations",
        (
            ("distance_range", ("By Zone",)),
            ("measure_type_simple", ("Base",)),
            _PER_MODE_DETAILED,
            _SEASON_TYPE,
        ),
    ),
    (
        "shots",
        "LeagueDashTeamShotLocations",
        (
            ("distance_range", ("By Zone",)),
            ("measure_type_simple", ("Base", "Opponent")),
            _PER_MODE_DETAILED,
            _SEASON_TYPE,
        ),
    ),
    ("schedule", "ScheduleLeagueV2", ()),
    (
        "tracking",
        "LeagueDashPtStats",
        (
            ("player_or_team", ("Player", "Team")),
            ("pt_measure_type", _PT_MEASURES),
            _PER_MODE_SIMPLE,
            _SEASON_TYPE,
        ),
    ),
    (
        "tracking",
        "LeagueDashPtDefend",
        (("defense_category", _DEFENSE_CATEGORIES), _PER_MODE_SIMPLE, _SEASON_TYPE),
    ),
    (
        "tracking",
        "LeagueDashPtTeamDefend",
        (("defense_category", _DEFENSE_CATEGORIES), _PER_MODE_SIMPLE, _SEASON_TYPE),
    ),
    (
        "playtypes",
        "SynergyPlayTypes",
        (
            ("player_or_team_abbreviation", ("P", "T")),
            ("type_grouping_nullable", ("offensive", "defensive")),
            ("play_type_nullable", _PLAY_TYPES),
            _PER_MODE_SIMPLE,
            _SEASON_TYPE,
        ),
    ),
    ("hustle", "LeagueHustleStatsPlayer", (("per_mode_time", ("Totals",)), _SEASON_TYPE)),
    ("hustle", "LeagueHustleStatsTeam", (("per_mode_time", ("Totals",)), _SEASON_TYPE)),
)


def _expand(spec: _ParamSpec) -> Iterator[tuple[tuple[str, Value], ...]]:
    """Yield one param tuple per combination of values, first param varying slowest."""
    names = [name for name, _ in spec]
    for combo in itertools.product(*(values for _, values in spec)):
        yield tuple(zip(names, combo, strict=True))


def season_requests(tier: Tier, season: str) -> list[Request]:
    """Requests for a tier that is fetched once per season."""
    _check(
        tier,
        season,
        ("gamelogs", "box", "shots", "schedule", "tracking", "playtypes", "hustle"),
        "season",
    )
    return [
        _req(endpoint, season, ("season", season), *params)
        for row_tier, endpoint, spec in _SEASON_TABLE
        if row_tier == tier
        for params in _expand(spec)
    ]


def team_requests(tier: Tier, season: str, team_ids: Sequence[int]) -> list[Request]:
    """Requests for a tier that is fetched once per team."""
    _check(tier, season, ("rosters", "lineups"), "team")
    out: list[Request] = []
    for team_id in team_ids:
        if tier == "rosters":
            out.append(_req("CommonTeamRoster", season, ("team_id", team_id), ("season", season)))
        else:
            for m in ("Base", "Advanced"):
                out.append(
                    _req(
                        "LeagueDashLineups",
                        season,
                        ("season", season),
                        ("team_id_nullable", team_id),
                        ("group_quantity", "5"),
                        ("per_mode_detailed", "Totals"),
                        ("measure_type_detailed_defense", m),
                        ("season_type_all_star", REGULAR),
                    )
                )
    return out


def game_requests(tier: Tier, season: str, game_ids: Sequence[str]) -> list[Request]:
    """Requests for a tier that is fetched once per game."""
    _check(tier, season, ("rotation", "pbp"), "game")
    endpoint = "GameRotation" if tier == "rotation" else "PlayByPlayV3"
    return [_req(endpoint, season, ("game_id", g)) for g in game_ids]


def teams_and_games(cache: RawCache, season: str) -> tuple[list[int], list[str]] | None:
    """Return sorted (team ids, game ids) from the cached team game log, or None if absent."""
    req = season_requests("gamelogs", season)[0]
    envelope = cache.load(RequestKey.make(req.endpoint, req.kwargs(), req.season))
    if envelope is None:
        return None
    df = frames(envelope)["LeagueGameLog"]
    teams = sorted({int(t) for t in df["team_id"]})
    games = sorted({str(g) for g in df["game_id"]})
    return teams, games
