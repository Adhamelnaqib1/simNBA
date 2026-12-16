"""Plan the exact stats.nba.com requests for each fetch tier."""

from collections.abc import Sequence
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


def season_requests(tier: Tier, season: str) -> list[Request]:
    """Requests for a tier that is fetched once per season."""
    _check(
        tier,
        season,
        ("gamelogs", "box", "shots", "schedule", "tracking", "playtypes", "hustle"),
        "season",
    )
    st = ("season_type_all_star", REGULAR)
    s = ("season", season)
    out: list[Request] = []
    if tier == "gamelogs":
        for pt in ("T", "P"):
            out.append(_req("LeagueGameLog", season, s, ("player_or_team_abbreviation", pt), st))
    elif tier == "box":
        for m in ("Base", "Advanced", "Usage", "Scoring", "Defense", "Misc"):
            out.append(
                _req(
                    "LeagueDashPlayerStats",
                    season,
                    s,
                    ("measure_type_detailed_defense", m),
                    ("per_mode_detailed", "Totals"),
                    st,
                )
            )
        for m in ("Base", "Advanced", "Four Factors", "Misc", "Scoring", "Opponent"):
            out.append(
                _req(
                    "LeagueDashTeamStats",
                    season,
                    s,
                    ("measure_type_detailed_defense", m),
                    ("per_mode_detailed", "Totals"),
                    st,
                )
            )
    elif tier == "shots":
        out.append(
            _req(
                "LeagueDashPlayerShotLocations",
                season,
                s,
                ("distance_range", "By Zone"),
                ("measure_type_simple", "Base"),
                ("per_mode_detailed", "Totals"),
                st,
            )
        )
        for m in ("Base", "Opponent"):
            out.append(
                _req(
                    "LeagueDashTeamShotLocations",
                    season,
                    s,
                    ("distance_range", "By Zone"),
                    ("measure_type_simple", m),
                    ("per_mode_detailed", "Totals"),
                    st,
                )
            )
    elif tier == "schedule":
        out.append(_req("ScheduleLeagueV2", season, s))
    elif tier == "tracking":
        measures = (
            "SpeedDistance", "Rebounding", "Possessions", "CatchShoot", "PullUpShot", "Defense",
            "Drives", "Passing", "ElbowTouch", "PostTouch", "PaintTouch", "Efficiency",
        )  # fmt: skip
        for pot in ("Player", "Team"):
            for m in measures:
                out.append(
                    _req(
                        "LeagueDashPtStats",
                        season,
                        s,
                        ("player_or_team", pot),
                        ("pt_measure_type", m),
                        ("per_mode_simple", "Totals"),
                        st,
                    )
                )
        categories = (
            "Overall", "3 Pointers", "2 Pointers", "Less Than 6Ft", "Less Than 10Ft",
            "Greater Than 15Ft",
        )  # fmt: skip
        for endpoint in ("LeagueDashPtDefend", "LeagueDashPtTeamDefend"):
            for c in categories:
                out.append(
                    _req(
                        endpoint,
                        season,
                        s,
                        ("defense_category", c),
                        ("per_mode_simple", "Totals"),
                        st,
                    )
                )
    elif tier == "playtypes":
        play_types = (
            "Transition", "Isolation", "PRBallHandler", "PRRollman", "Postup", "Spotup",
            "Handoff", "Cut", "OffScreen", "OffRebound", "Misc",
        )  # fmt: skip
        for pt in ("P", "T"):
            for grouping in ("offensive", "defensive"):
                for p in play_types:
                    out.append(
                        _req(
                            "SynergyPlayTypes",
                            season,
                            s,
                            ("player_or_team_abbreviation", pt),
                            ("type_grouping_nullable", grouping),
                            ("play_type_nullable", p),
                            ("per_mode_simple", "Totals"),
                            st,
                        )
                    )
    else:  # hustle
        for endpoint in ("LeagueHustleStatsPlayer", "LeagueHustleStatsTeam"):
            out.append(_req(endpoint, season, s, ("per_mode_time", "Totals"), st))
    return out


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
