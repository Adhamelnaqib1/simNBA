"""Tests for simnba.stints: elapsed time, possession rules, stint building and storage."""

import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

from simnba.config import season_str
from simnba.stints import (
    ROTATION_MINUTES_DO_NOT_ADD_UP,
    ROTATION_RUNS_BACKWARDS,
    StintError,
    build_season_stints,
    build_stints,
    elapsed_tenths,
    game_events,
    possession_diagnostic,
    write_stints,
)
from simnba.team_features import fit_possession_coef

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "stints"
HOME, AWAY = 100, 200
GAME = "0022300999"
PBP_COLUMNS = [
    "game_id",
    "action_id",
    "action_number",
    "clock",
    "period",
    "team_id",
    "person_id",
    "score_home",
    "score_away",
    "action_type",
    "sub_type",
]


def _clock(seconds_left: float) -> str:
    minutes, seconds = divmod(seconds_left, 60)
    return f"PT{int(minutes):02d}M{seconds:05.2f}S"


class Pbp:
    """Build a synthetic V3 play-by-play table row by row, tracking the running score."""

    def __init__(self) -> None:
        self.rows: list[dict[str, object]] = []
        self.home = 0
        self.away = 0

    def add(
        self,
        left: float,
        team: int,
        action_type: str,
        sub_type: str = "",
        pts: int = 0,
        period: int = 1,
        person: int | None = None,
    ) -> "Pbp":
        """Append an event ``left`` seconds before the end of ``period``; ``pts`` scores."""
        if pts:
            self.home += pts if team == HOME else 0
            self.away += pts if team == AWAY else 0
        scored = pts > 0 or action_type == "period"
        self.rows.append(
            {
                "game_id": GAME,
                "action_id": len(self.rows) + 1,
                "action_number": len(self.rows) + 1,
                "clock": _clock(left),
                "period": period,
                "team_id": 0 if person is not None else team,
                "person_id": team if person is not None else 1,
                "score_home": str(self.home) if scored else "",
                "score_away": str(self.away) if scored else "",
                "action_type": action_type,
                "sub_type": sub_type,
            }
        )
        return self

    def frame(self) -> pd.DataFrame:
        """Return the rows as a DataFrame with the raw V3 column names."""
        return pd.DataFrame(self.rows, columns=PBP_COLUMNS)


def _events(pbp: Pbp) -> pd.DataFrame:
    return game_events(pbp.frame(), HOME, AWAY)


def _poss(events: pd.DataFrame) -> tuple[int, int]:
    return int(events["home_poss"].sum()), int(events["away_poss"].sum())


def _rotation(team: int, first_id: int, intervals: list[tuple[int, int, int]]) -> pd.DataFrame:
    """Rows (player offset, in, out) in tenths for ``team``; ids are ``first_id + offset``."""
    return pd.DataFrame(
        {
            "game_id": GAME,
            "team_id": team,
            "person_id": [first_id + p for p, _, _ in intervals],
            "in_time_real": [float(i) for _, i, _ in intervals],
            "out_time_real": [float(o) for _, _, o in intervals],
        }
    )


def _full_rotation() -> tuple[pd.DataFrame, pd.DataFrame]:
    home = _rotation(HOME, 10, [(p, 0, 1000) for p in range(5)])
    away = _rotation(AWAY, 20, [(p, 0, 1000) for p in range(5)])
    return home, away


# ---------------------------------------------------------------- elapsed time


def test_elapsed_regulation_periods() -> None:
    assert elapsed_tenths(1, "PT12M00.00S") == 0
    assert elapsed_tenths(1, "PT11M41.00S") == 190
    assert elapsed_tenths(2, "PT12M00.00S") == 7200
    assert elapsed_tenths(4, "PT00M00.00S") == 28800


def test_elapsed_overtime_periods_are_five_minutes() -> None:
    assert elapsed_tenths(5, "PT05M00.00S") == 28800
    assert elapsed_tenths(5, "PT00M00.00S") == 31800
    assert elapsed_tenths(6, "PT00M00.00S") == 34800  # double OT: the 58-minute maximum
    assert elapsed_tenths(6, "PT04M59.90S") == 31801


def test_elapsed_rejects_bad_input() -> None:
    with pytest.raises(StintError):
        elapsed_tenths(0, "PT12M00.00S")
    with pytest.raises(StintError):
        elapsed_tenths(5, "PT06M00.00S")  # longer than an overtime period
    with pytest.raises(StintError):
        elapsed_tenths(1, "12:00")


# ---------------------------------------------------------------- possession rules


def test_made_fg_credits_the_scoring_team_and_points() -> None:
    ev = _events(Pbp().add(600, HOME, "Made Shot", pts=2).add(580, AWAY, "Made Shot", pts=3))
    assert _poss(ev) == (1, 1)
    assert (ev["home_pts"].sum(), ev["away_pts"].sum()) == (2, 3)


def test_and_one_counts_one_possession_at_the_free_throw() -> None:
    p = Pbp().add(600, HOME, "Made Shot", pts=2).add(600, AWAY, "Foul", "Shooting")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 1", pts=1)
    ev = _events(p)
    assert _poss(ev) == (1, 0)
    assert ev["home_pts"].sum() == 3


def test_missed_and_one_free_throw_ends_on_defensive_rebound() -> None:
    p = Pbp().add(600, HOME, "Made Shot", pts=2).add(600, AWAY, "Foul", "Shooting")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 1")
    p.add(598, AWAY, "Rebound", "Unknown")
    assert _poss(_events(p)) == (1, 0)


def test_defensive_rebound_credits_the_shooting_team_offensive_does_not() -> None:
    p = Pbp().add(600, HOME, "Missed Shot").add(598, AWAY, "Rebound", "Unknown")
    assert _poss(_events(p)) == (1, 0)
    p = Pbp().add(600, HOME, "Missed Shot").add(598, HOME, "Rebound", "Unknown")
    assert _poss(_events(p)) == (0, 0)
    p.add(590, HOME, "Made Shot", pts=2)
    assert _poss(_events(p)) == (1, 0)


def test_team_rebound_uses_person_id_when_team_id_is_zero() -> None:
    p = Pbp().add(600, HOME, "Missed Shot").add(598, AWAY, "Rebound", "Unknown", person=AWAY)
    assert _poss(_events(p)) == (1, 0)


def test_free_throw_trip_ends_only_at_the_last_made_free_throw() -> None:
    p = Pbp().add(600, AWAY, "Foul", "Shooting")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 2", pts=1)
    p.add(600, HOME, "Free Throw", "Free Throw 2 of 2", pts=1)
    assert _poss(_events(p)) == (1, 0)


def test_dead_ball_rebound_after_missed_first_free_throw_is_ignored() -> None:
    p = Pbp().add(600, AWAY, "Foul", "Shooting")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 2")
    p.add(600, HOME, "Rebound", "Normal Rebound", person=HOME)
    p.add(600, HOME, "Free Throw", "Free Throw 2 of 2", pts=1)
    assert _poss(_events(p)) == (1, 0)


def test_missed_last_free_throw_with_defensive_rebound_ends_the_trip_once() -> None:
    p = Pbp().add(600, AWAY, "Foul", "Shooting")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 2", pts=1)
    p.add(600, HOME, "Free Throw", "Free Throw 2 of 2")
    p.add(597, AWAY, "Rebound", "Unknown")
    assert _poss(_events(p)) == (1, 0)


def test_missed_shot_with_shooting_foul_is_not_a_possession_until_the_trip_ends() -> None:
    p = Pbp().add(600, HOME, "Missed Shot").add(600, AWAY, "Foul", "Shooting")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 2", pts=1)
    p.add(600, HOME, "Free Throw", "Free Throw 2 of 2", pts=1)
    assert _poss(_events(p)) == (1, 0)


def test_technical_free_throw_scores_but_does_not_end_a_possession() -> None:
    p = Pbp().add(600, AWAY, "Foul", "Technical")
    p.add(600, HOME, "Free Throw", "Free Throw Technical", pts=1)
    ev = _events(p)
    assert _poss(ev) == (0, 0)
    assert ev["home_pts"].sum() == 1


def test_turnover_credits_the_turning_over_team() -> None:
    p = Pbp().add(600, HOME, "Turnover", "Bad Pass").add(590, AWAY, "Turnover", "Traveling")
    p.add(590, AWAY, "", "")  # steal / block rows carry no action_type
    assert _poss(_events(p)) == (1, 1)


def test_miss_without_rebound_at_period_end_ends_the_possession() -> None:
    p = Pbp().add(2, HOME, "Missed Shot").add(0, 0, "period", "end")
    assert _poss(_events(p)) == (1, 0)


def test_made_shot_after_unrecorded_defensive_rebound_credits_the_missing_team() -> None:
    p = Pbp().add(600, HOME, "Missed Shot").add(590, AWAY, "Made Shot", pts=2)
    assert _poss(_events(p)) == (1, 1)


def test_team_holding_the_ball_at_the_buzzer_with_no_shot_gets_the_possession() -> None:
    p = Pbp().add(30, HOME, "Made Shot", pts=2).add(0, 0, "period", "end")
    assert _poss(_events(p)) == (1, 1)


def test_buzzer_heave_and_same_team_rebound_at_zero_still_ends_the_possession() -> None:
    p = Pbp().add(1, AWAY, "Missed Shot").add(0, AWAY, "Rebound", "Unknown", person=AWAY)
    p.add(0, 0, "period", "end")
    assert _poss(_events(p)) == (0, 1)


def test_defensive_rebound_before_the_buzzer_gives_that_team_the_last_possession() -> None:
    p = Pbp().add(8, HOME, "Missed Shot").add(6, AWAY, "Rebound", "Unknown")
    p.add(0, 0, "period", "end")
    assert _poss(_events(p)) == (1, 1)


def test_no_extra_possession_when_the_ball_changes_hands_at_zero() -> None:
    p = Pbp().add(0, HOME, "Made Shot", pts=2).add(0, 0, "period", "end")
    assert _poss(_events(p)) == (1, 0)
    p = Pbp().add(1, HOME, "Missed Shot").add(0, AWAY, "Rebound", "Unknown")
    p.add(0, 0, "period", "end")
    assert _poss(_events(p)) == (1, 0)
    p = Pbp().add(0, AWAY, "Foul", "Shooting")
    p.add(0, HOME, "Free Throw", "Free Throw 1 of 1", pts=1).add(0, 0, "period", "end")
    assert _poss(_events(p)) == (1, 0)


def test_a_possession_with_a_tenth_of_a_second_left_still_counts() -> None:
    p = Pbp().add(0.1, HOME, "Made Shot", pts=2).add(0, 0, "period", "end")
    assert _poss(_events(p)) == (1, 1)


def test_each_period_end_credits_the_ball_holder_once_and_periods_do_not_leak() -> None:
    p = Pbp().add(30, HOME, "Made Shot", pts=2).add(0, 0, "period", "end")
    p.add(720, 0, "period", "start", period=2).add(20, AWAY, "Missed Shot", period=2)
    p.add(0, 0, "period", "end", period=2)
    assert _poss(_events(p)) == (1, 2)


@pytest.mark.parametrize(
    "foul", ["Transition Take", "Away From Play", "Flagrant Type 1", "Clear Path"]
)
def test_free_throw_that_keeps_the_ball_ends_no_possession(foul: str) -> None:
    p = Pbp().add(600, AWAY, "Foul", foul)
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 1", pts=1)
    p.add(590, HOME, "Made Shot", pts=2)  # the same possession carries on and ends here
    assert _poss(_events(p)) == (1, 0)


def test_missed_free_throw_that_keeps_the_ball_leaves_no_pending_miss() -> None:
    p = Pbp().add(600, AWAY, "Foul", "Transition Take")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 1")
    p.add(598, AWAY, "Rebound", "Unknown", person=AWAY)  # dead ball
    assert _poss(_events(p)) == (0, 0)


def test_personal_take_foul_free_throws_still_end_the_possession() -> None:
    p = Pbp().add(600, AWAY, "Foul", "Personal Take")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 2", pts=1)
    p.add(600, HOME, "Free Throw", "Free Throw 2 of 2", pts=1)
    assert _poss(_events(p)) == (1, 0)


@pytest.mark.parametrize(
    ("first_made", "second_made"), [(True, True), (True, False), (False, True), (False, False)]
)
def test_flagrant_pair_keeps_the_ball_and_places_its_points_at_the_foul(
    first_made: bool, second_made: bool
) -> None:
    # Old PBP labels the pair "Free Throw Clear Path" then "Free Throw Flagrant 1 of 2", awarded
    # by a "Flagrant Type 1" foul (game 0029600007, period 3, 7:52). No "2 of 2" follows.
    p = Pbp().add(600, AWAY, "Foul", "Flagrant Type 1")
    p.add(598, HOME, "Free Throw", "Free Throw Clear Path", pts=int(first_made))
    p.add(597, HOME, "Free Throw", "Free Throw Flagrant 1 of 2", pts=int(second_made))
    if not second_made:
        p.add(597, AWAY, "Rebound", "Unknown", person=AWAY)  # dead ball: no pending miss
    p.add(0, 0, "period", "end")
    ev = _events(p)
    assert _poss(ev) == (1, 0)  # only the holder's possession at the period end
    assert int(ev["home_pts"].sum()) == int(first_made) + int(second_made)
    if first_made or second_made:
        assert set(ev.loc[ev["home_pts"] > 0, "time"]) == {elapsed_tenths(1, "PT10M00.00S")}


CHARLOTTE, ATLANTA, NEW_ORLEANS = 1610612766, 1610612737, 1610612740
REAL_PBP_COLUMNS = (
    "action_id",
    "period",
    "clock",
    "team_id",
    "person_id",
    "score_home",
    "score_away",
    "action_type",
    "sub_type",
)


def _real_pbp(game_id: str, rows: list[tuple[object, ...]]) -> pd.DataFrame:
    """PBP frame from rows copied out of a captured V3 response (``REAL_PBP_COLUMNS`` order)."""
    frame = pd.DataFrame(rows, columns=list(REAL_PBP_COLUMNS))
    frame.insert(0, "game_id", game_id)
    frame.insert(2, "action_number", frame["action_id"])
    return frame


def test_old_pbp_charlotte_team_rebound_is_charlottes_not_new_orleans() -> None:
    # Game 0029601050, Charlotte (home) v Atlanta, 1996-97. Charlotte's team rebound at 3:00 is
    # filed as team_id 0 with person_id 1610612740 (New Orleans); Charlotte's id is 1610612766.
    # Its offensive rebound keeps the ball; Charlotte's turnover and made shot are its two
    # possessions and Atlanta's turnover is its one.
    rows = [
        (67, 1, "PT03M01.00S", CHARLOTTE, 912, 0, 0, "Missed Shot", "Jump Shot"),
        (68, 1, "PT03M00.00S", 0, NEW_ORLEANS, 0, 0, "Rebound", "Unknown"),
        (69, 1, "PT03M00.00S", CHARLOTTE, 177, 0, 0, "Substitution", ""),
        (70, 1, "PT02M55.00S", CHARLOTTE, 140, 0, 0, "Turnover", "Bad Pass"),
        (71, 1, "PT02M41.00S", ATLANTA, 302, 0, 0, "Turnover", "Bad Pass"),
        (72, 1, "PT02M36.00S", CHARLOTTE, 761, 19, 24, "Made Shot", "Layup Shot"),
    ]
    ev = game_events(_real_pbp("0029601050", rows), CHARLOTTE, ATLANTA)
    assert _poss(ev) == (2, 1)


def test_new_orleans_team_row_stays_new_orleans_when_it_plays() -> None:
    # Both 1610612740 and 1610612766 play: a row filed under 1610612740 must not be remapped.
    # Charlotte misses, New Orleans rebounds: the defensive rebound gives Charlotte the possession.
    rows = [
        (1, 1, "PT10M00.00S", CHARLOTTE, 912, 0, 0, "Missed Shot", "Jump Shot"),
        (2, 1, "PT09M58.00S", 0, NEW_ORLEANS, 0, 0, "Rebound", "Unknown"),
    ]
    ev = game_events(_real_pbp("0029601050", rows), NEW_ORLEANS, CHARLOTTE)
    assert _poss(ev) == (0, 1)


def test_an_event_from_an_unknown_team_is_an_error() -> None:
    with pytest.raises(StintError):
        _events(Pbp().add(600, 999, "Made Shot", pts=2))


def test_period_rows_never_score() -> None:
    # In some games the row that opens a period already shows the score after its first basket.
    frame = Pbp().add(0, 0, "period", "end").add(720, 0, "period", "start", period=2).frame()
    frame.loc[1, ["score_home", "score_away"]] = ["2", "0"]
    shot = {**frame.iloc[1].to_dict(), "action_id": 3, "team_id": HOME, "action_type": "Made Shot"}
    shot["clock"] = _clock(700)
    frame.loc[2] = shot
    ev = game_events(frame, HOME, AWAY)
    scored = ev[ev["home_pts"] > 0]
    assert list(scored["time"]) == [elapsed_tenths(2, _clock(700))]


def test_ejection_between_the_foul_and_the_free_throw_does_not_hide_the_foul() -> None:
    p = Pbp().add(600, AWAY, "Foul", "Shooting").add(600, AWAY, "Ejection", "Other")
    p.add(600, HOME, "Free Throw", "Free Throw 1 of 1", pts=1)
    assert int(_events(p)["ft_undetermined"].sum()) == 0


def test_free_throw_is_placed_at_the_time_of_its_foul() -> None:
    p = Pbp().add(600, AWAY, "Foul", "Shooting")
    p.add(598, HOME, "Free Throw", "Free Throw 1 of 2", pts=1)
    ev = _events(p)
    assert int(ev["time"].iloc[0]) == elapsed_tenths(1, _clock(600))
    assert int(ev["ft_undetermined"].sum()) == 0


def test_free_throw_without_a_foul_is_counted_and_keeps_its_own_time() -> None:
    p = Pbp().add(598, HOME, "Free Throw", "Free Throw 1 of 1", pts=1)
    ev = _events(p)
    assert int(ev["ft_undetermined"].sum()) == 1
    assert int(ev["time"].iloc[0]) == elapsed_tenths(1, _clock(598))


def test_a_team_score_going_down_is_an_error() -> None:
    frame = Pbp().add(600, HOME, "Made Shot", pts=2).add(590, AWAY, "Made Shot", pts=3).frame()
    frame.loc[1, "score_home"] = "1"  # home 1, away 3 after home 2, away 0: home lost a point
    with pytest.raises(StintError):
        game_events(frame, HOME, AWAY)


def test_rows_filed_out_of_order_are_ordered_by_total_points() -> None:
    # A technical free throw (score 2-1) filed after the free throw (2-2) it preceded.
    frame = Pbp().add(600, HOME, "Made Shot", pts=2).frame()
    row = frame.iloc[0].to_dict()
    shared = {**row, "team_id": AWAY, "action_type": "Free Throw", "score_home": "2"}
    frame.loc[1] = {**shared, "action_id": 2, "sub_type": "Free Throw 2 of 2", "score_away": "2"}
    frame.loc[2] = {**shared, "action_id": 3, "sub_type": "Free Throw Technical", "score_away": "1"}
    ev = game_events(frame, HOME, AWAY)
    assert (ev["home_pts"].sum(), ev["away_pts"].sum()) == (2, 2)


# ---------------------------------------------------------------- stint building


def test_stint_points_split_at_substitutions_and_ties_go_to_the_earlier_stint() -> None:
    home = _rotation(HOME, 10, [(p, 0, 1000) for p in range(4)] + [(4, 0, 500), (5, 500, 1000)])
    away = _rotation(AWAY, 20, [(p, 0, 1000) for p in range(5)])
    # 50 s elapsed is exactly the substitution (500 tenths): the score belongs to the earlier stint.
    p = Pbp().add(670, HOME, "Made Shot", pts=2).add(650, AWAY, "Made Shot", pts=3)
    st = build_stints(home, away, p.frame())
    assert list(st["stint"]) == [0, 1]
    assert list(st["home_pts"]) == [2, 0]
    assert list(st["away_pts"]) == [0, 3]
    assert list(st[["start", "end"]].iloc[1]) == [50.0, 100.0]
    assert sorted(st.loc[0, [f"home_p{i}" for i in range(1, 6)]]) == [10, 11, 12, 13, 14]
    assert sorted(st.loc[1, [f"home_p{i}" for i in range(1, 6)]]) == [10, 11, 12, 13, 15]


def test_four_player_gap_stint_is_excluded_and_counted_never_padded() -> None:
    home = _rotation(
        HOME, 10, [(p, 0, 1000) for p in range(4)] + [(4, 0, 300), (5, 600, 1000)]
    )  # only 4 home players on court from 30 s to 60 s
    away = _rotation(AWAY, 20, [(p, 0, 1000) for p in range(5)])
    st = build_stints(home, away, _gap_pbp().frame())
    assert list(st["stint"]) == [0, 2]  # stint 1 (30 s to 60 s) is gone, indices are not reused
    assert int(st["n_excluded_stints"].iloc[0]) == 1
    assert int(st["excluded_home_pts"].iloc[0]) == 2
    assert int(st["excluded_away_pts"].iloc[0]) == 3
    # nothing is lost: kept + excluded points equal the final score
    assert st["home_pts"].sum() + st["excluded_home_pts"].iloc[0] == 4
    assert st["away_pts"].sum() + st["excluded_away_pts"].iloc[0] == 3


def _gap_pbp() -> Pbp:
    """Home 2 at 10 s and 2 at 40 s (in the gap), away 3 at 45 s (in the gap)."""
    p = Pbp().add(710, HOME, "Made Shot", pts=2)
    p.add(680, HOME, "Made Shot", pts=2)
    p.add(675, AWAY, "Made Shot", pts=3)
    return p


def test_zero_length_rotation_intervals_do_not_create_stints() -> None:
    home, away = _full_rotation()
    home = pd.concat([home, _rotation(HOME, 10, [(7, 400, 400)])], ignore_index=True)
    st = build_stints(home, away, Pbp().add(600, HOME, "Made Shot", pts=2).frame())
    assert len(st) == 1


def test_game_with_no_valid_stint_returns_empty_frame_with_counters() -> None:
    home = _rotation(HOME, 10, [(p, 0, 1000) for p in range(4)])
    away = _rotation(AWAY, 20, [(p, 0, 1000) for p in range(5)])
    st = build_stints(home, away, Pbp().add(600, HOME, "Made Shot", pts=2).frame())
    assert st.empty
    assert "n_excluded_stints" in st.columns


def test_build_stints_rejects_mixed_games_and_missing_columns() -> None:
    home, away = _full_rotation()
    pbp = Pbp().add(600, HOME, "Made Shot", pts=2).frame()
    with pytest.raises(StintError):
        build_stints(home, away, pbp.assign(game_id="other"))
    with pytest.raises(StintError):
        build_stints(home.drop(columns=["in_time_real"]), away, pbp)


# ---------------------------------------------------------------- real captured game (2023-24 OT)


def _load_fixture() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    home = pd.read_csv(FIXTURE_DIR / "rotation_home.csv", dtype={"game_id": str})
    away = pd.read_csv(FIXTURE_DIR / "rotation_away.csv", dtype={"game_id": str})
    pbp = pd.read_csv(FIXTURE_DIR / "pbp.csv", dtype=str, keep_default_na=False)
    for col in ("action_id", "action_number", "period", "team_id", "person_id"):
        pbp[col] = pbp[col].astype("int64")
    teams = pd.read_csv(FIXTURE_DIR / "team_games.csv", dtype={"game_id": str})
    return home, away, pbp, teams


def test_fixture_stint_points_sum_to_the_final_score() -> None:
    home, away, pbp, teams = _load_fixture()
    st = build_stints(home, away, pbp)
    final = teams.set_index("team_id")["pts"]
    home_id, away_id = int(home["team_id"].iloc[0]), int(away["team_id"].iloc[0])
    assert (final[home_id], final[away_id]) == (131, 137)
    assert st["home_pts"].sum() + st["excluded_home_pts"].iloc[0] == final[home_id]
    assert st["away_pts"].sum() + st["excluded_away_pts"].iloc[0] == final[away_id]
    assert int(st["n_excluded_stints"].iloc[0]) == 0
    assert st["end"].max() == 3180.0  # 4 x 720 s + 300 s of overtime = 3180 s
    for side in ("home", "away"):
        ids = st[[f"{side}_p{i}" for i in range(1, 6)]].to_numpy()
        assert (np.diff(ids, axis=1) > 0).all()  # five distinct players, sorted


def test_fixture_possessions_match_a_hand_count_including_period_ends() -> None:
    # Independent hand count of the PBP rows (game 0022300623, HOU home v POR away), one credit
    # per possession-ending event: made FG without and-one, last FT made, defensive rebound
    # (credited to the team that missed), turnover. Offensive rebounds, dead-ball team rebounds
    # after a missed first FT and technical FTs credit nothing. At each period end the team
    # holding the ball gets one more, unless it got the ball at 0:00 exactly:
    #   Q1: HOU 24, POR 25 (POR misses a three at 0:00 and rebounds it itself), 31-30. A HOU FT
    #       trip at 4:52 was cut short by a double-lane violation after its first FT, so a human
    #       would give HOU 25; the rules credit nothing for it.
    #   Q2: POR holds the ball from a defensive rebound at 6.1 s, misses at 0:00 and rebounds.
    #   Q3: HOU misses at 0.5 s and takes the team rebound: HOU.
    #   Q4: POR makes a three at 0.1 s, HOU holds the ball for 0.1 s: HOU.
    #   OT: HOU 9, POR 10 (POR's defensive rebound at 1.2 s is never shot), 7 and 13 points.
    home, away, pbp, _ = _load_fixture()
    ev = game_events(pbp, int(home["team_id"].iloc[0]), int(away["team_id"].iloc[0]))
    q1 = ev[ev["time"] <= elapsed_tenths(2, "PT12M00.00S")]
    ot = ev[ev["time"] > elapsed_tenths(5, "PT05M00.00S")]
    assert (q1["home_poss"].sum(), q1["away_poss"].sum()) == (24, 25)
    assert (q1["home_pts"].sum(), q1["away_pts"].sum()) == (31, 30)
    assert (ot["home_poss"].sum(), ot["away_poss"].sum()) == (9, 10)
    assert (ot["home_pts"].sum(), ot["away_pts"].sum()) == (7, 13)
    ends = {p: ev[ev["time"] == elapsed_tenths(p, "PT00M00.00S")] for p in range(1, 6)}
    credited = {p: (int(e["home_poss"].sum()), int(e["away_poss"].sum())) for p, e in ends.items()}
    assert credited == {1: (0, 1), 2: (0, 1), 3: (1, 0), 4: (1, 0), 5: (0, 1)}


# ---------------------------------------------------------- rotation integrity (season runner)

SEASON = "1996-97"
REGULATION = 4 * 7200  # tenths of a second, the four 12-minute periods
OVERTIME = 3000  # one 5-minute overtime
RUNS_BACKWARDS = "rotation spell runs backwards"
MINUTES_DO_NOT_ADD_UP = "rotation minutes do not add up"


def _store(home: pd.DataFrame, away: pd.DataFrame, pbp: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    """In-memory store with one 1996-97 game, as the season runner reads it."""
    frames = (
        ("raw_gamerotation__hometeam", home),
        ("raw_gamerotation__awayteam", away),
        ("raw_playbyplayv3__playbyplay", pbp),
    )
    con = duckdb.connect(":memory:")
    for name, frame in frames:
        con.register("_f", frame.assign(season=SEASON))
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _f")
    return con


def _season_store(
    home: list[tuple[int, int, int]], away: list[tuple[int, int, int]], last_period: int
) -> duckdb.DuckDBPyConnection:
    """Toy store: rotation spells (offset, in, out) for both teams and one PBP row."""
    pbp = Pbp().add(200, HOME, "Made Shot", pts=2, period=last_period).frame()
    return _store(_rotation(HOME, 10, home), _rotation(AWAY, 20, away), pbp)


def _five_full(length: int) -> list[tuple[int, int, int]]:
    """Five players on court for the whole game: 5 x ``length`` tenths in total."""
    return [(p, 0, length) for p in range(5)]


@pytest.mark.parametrize(
    ("last_period", "length", "reason"),
    [
        (1, REGULATION, None),  # a game is four periods long whatever its last PBP period
        (5, REGULATION + OVERTIME, None),  # one overtime: 4 x 7200 + 3000 tenths
        (5, REGULATION, MINUTES_DO_NOT_ADD_UP),  # regulation length in a game that went to overtime
        (1, REGULATION - 1, MINUTES_DO_NOT_ADD_UP),  # one tenth short is not tolerated
    ],
)
def test_season_checks_rotation_minutes_against_the_game_length(
    last_period: int, length: int, reason: str | None
) -> None:
    con = _season_store(_five_full(length), _five_full(length), last_period)
    stints, skipped = build_season_stints(con, SEASON)
    if reason is None:
        assert skipped.empty
        assert len(stints) == 1
    else:
        assert stints.empty
        assert skipped["reason"].tolist() == [reason]


def test_season_skips_a_rotation_spell_that_runs_backwards() -> None:
    spells = [*_five_full(REGULATION)[:4], (4, 5000, 3000)]
    con = _season_store(spells, _five_full(REGULATION), last_period=1)
    stints, skipped = build_season_stints(con, SEASON)
    assert stints.empty
    assert skipped["reason"].tolist() == [RUNS_BACKWARDS]


def test_season_accepts_zero_length_rotation_spells() -> None:
    spells = [*_five_full(REGULATION), (5, 3600, 3600)]  # a player who never was on court
    con = _season_store(spells, _five_full(REGULATION), last_period=1)
    stints, skipped = build_season_stints(con, SEASON)
    assert skipped.empty
    assert len(stints) == 1


@pytest.mark.parametrize("broken", ["home", "away"])
@pytest.mark.parametrize(
    ("spells", "reason"),
    [
        # one spell one tenth short: a tolerance of a tenth would let this through
        ([*_five_full(REGULATION)[:4], (4, 0, REGULATION - 1)], MINUTES_DO_NOT_ADD_UP),
        ([*_five_full(REGULATION)[:4], (4, 5000, 3000)], RUNS_BACKWARDS),
    ],
)
def test_each_team_rotation_is_checked_on_its_own(
    broken: str, spells: list[tuple[int, int, int]], reason: str
) -> None:
    # Only one team is broken per case, so a check that looked at one team alone would pass.
    good = _five_full(REGULATION)
    home = spells if broken == "home" else good
    away = spells if broken == "away" else good
    stints, skipped = build_season_stints(_season_store(home, away, last_period=1), SEASON)
    assert stints.empty
    assert skipped["reason"].tolist() == [reason]


# Real rotation rows, trimmed to tests/fixtures/raw/GameRotation__<game>.csv (columns of the
# GameRotation table plus ``side``). The game's last PBP period comes from the sample database.
RAW_FIXTURES = Path(__file__).parent / "fixtures" / "raw"
SPELL = ["person_id", "in_time_real", "out_time_real"]
OKC_GAME = "0020800870"  # 2008-09, five periods: Oklahoma City (away) lists every spell twice
BACKWARDS_GAME = "0029600004"  # 1996-97, four periods: spells end before they start
SHORT_GAME = "0029600009"  # 1996-97, four periods: minutes do not add up on either team


def _raw_rotation(game_id: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Home and away GameRotation rows of a real game (the ``side`` column is dropped)."""
    df = pd.read_csv(RAW_FIXTURES / f"GameRotation__{game_id}.csv", dtype={"game_id": str})
    return (
        df[df["side"] == "home"].drop(columns="side"),
        df[df["side"] == "away"].drop(columns="side"),
    )


def _real_game_store(
    game_id: str, home: pd.DataFrame, away: pd.DataFrame, last_period: int
) -> duckdb.DuckDBPyConnection:
    """Store with a real game's rotation and one PBP row in its last period."""
    home_id = int(home["team_id"].iloc[0])
    pbp = _real_pbp(game_id, [(1, last_period, "PT01M00.00S", home_id, 0, None, None, "Foul", "")])
    return _store(home, away, pbp)


def test_real_repeated_spells_are_counted_once() -> None:
    home, away = _raw_rotation(OKC_GAME)
    assert len(away) == 2 * len(away.drop_duplicates(SPELL))  # every spell is listed twice
    stints, skipped = build_season_stints(_real_game_store(OKC_GAME, home, away, 5), SEASON)
    assert skipped.empty
    assert len(stints) > 0


def test_real_repeated_spells_build_the_same_stints_as_one_copy() -> None:
    home, away = _raw_rotation(OKC_GAME)
    once, _ = build_season_stints(
        _real_game_store(OKC_GAME, home, away.drop_duplicates(SPELL), 5), SEASON
    )
    twice, _ = build_season_stints(_real_game_store(OKC_GAME, home, away, 5), SEASON)
    assert len(once) > 0
    pd.testing.assert_frame_equal(twice, once)


def test_real_team_short_by_one_spell_fails_even_when_every_row_is_repeated() -> None:
    home, away = _raw_rotation(OKC_GAME)
    without_one = away[~((away["person_id"] == 990) & (away["in_time_real"] == 6590))]
    repeated = pd.concat([without_one, without_one], ignore_index=True)
    stints, skipped = build_season_stints(_real_game_store(OKC_GAME, home, repeated, 5), SEASON)
    assert stints.empty
    assert skipped["reason"].tolist() == [MINUTES_DO_NOT_ADD_UP]


@pytest.mark.parametrize(
    ("game_id", "reason"),
    [(BACKWARDS_GAME, RUNS_BACKWARDS), (SHORT_GAME, MINUTES_DO_NOT_ADD_UP)],
)
def test_real_broken_rotation_games_are_skipped_with_their_reason(
    game_id: str, reason: str
) -> None:
    home, away = _raw_rotation(game_id)
    stints, skipped = build_season_stints(_real_game_store(game_id, home, away, 4), SEASON)
    assert stints.empty
    assert skipped["reason"].tolist() == [reason]


def test_real_flagrant_pair_keeps_the_ball_and_places_its_points_at_the_foul() -> None:
    # Game 0029600007, 1996-97, home 1610612765 v away 1610612754. Period 3 at 7:52: a
    # "Flagrant Type 1" foul (269), a missed "Clear Path" free throw (270), a team rebound (271),
    # a substitution (272) and "Flagrant 1 of 2" made (273). 274 is Indiana's made shot at 7:39.
    rows = [
        (269, 3, "PT07M52.00S", 1610612765, 3, None, None, "Foul", "Flagrant Type 1"),
        (270, 3, "PT07M52.00S", 1610612754, 213, None, None, "Free Throw", "Free Throw Clear Path"),
        (271, 3, "PT07M52.00S", 0, 1610612754, None, None, "Rebound", "Unknown"),
        (272, 3, "PT07M52.00S", 1610612754, 696, None, None, "Substitution", ""),
        (
            273,
            3,
            "PT07M52.00S",
            1610612754,
            213,
            47,
            48,
            "Free Throw",
            "Free Throw Flagrant 1 of 2",
        ),
        (274, 3, "PT07M39.00S", 1610612754, 213, 47, 50, "Made Shot", "Jump Shot"),
    ]
    ev = game_events(_real_pbp("0029600007", rows), 1610612765, 1610612754)
    foul_time = elapsed_tenths(3, "PT07M52.00S")
    at_foul = ev[ev["time"] == foul_time]
    assert _poss(at_foul) == (0, 0)  # the pair credits no possession
    assert _poss(ev) == (0, 1)  # only Indiana's made shot at 7:39 ends a possession
    assert set(ev.loc[ev["home_pts"] > 0, "time"]) == {foul_time}
    assert foul_time in set(ev.loc[ev["away_pts"] > 0, "time"])


def test_build_stints_keeps_its_contract_for_a_rotation_that_does_not_add_up() -> None:
    # The integrity rule belongs to the season runner; one game still builds from its inputs.
    home, away = _rotation(HOME, 10, _five_full(7199)), _rotation(AWAY, 20, _five_full(7200))
    st = build_stints(home, away, Pbp().add(200, HOME, "Made Shot", pts=2).frame())
    assert len(st) == 1


# ---------------------------------------------------------------- storage and season runner


def _store_with_fixture(tmp_path: Path) -> duckdb.DuckDBPyConnection:
    """In-memory DuckDB with the raw views the season runner reads, filled from the fixture."""
    home, away, pbp, teams = _load_fixture()
    con = duckdb.connect(":memory:")
    for name, frame in (
        ("raw_gamerotation__hometeam", home),
        ("raw_gamerotation__awayteam", away),
    ):
        con.register("_f", frame.assign(season="2023-24"))
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM _f")
    con.register("_p", pbp.assign(season="2023-24"))
    con.execute("CREATE TABLE raw_playbyplayv3__playbyplay AS SELECT * FROM _p")
    # a second game with rotation but no PBP is skipped with a reason
    orphan = home.assign(game_id="0022300000", season="2023-24")
    con.register("_o", orphan)
    con.execute("INSERT INTO raw_gamerotation__hometeam SELECT * FROM _o")
    con.register("_oa", away.assign(game_id="0022300000", season="2023-24"))
    con.execute("INSERT INTO raw_gamerotation__awayteam SELECT * FROM _oa")
    gl = teams.assign(season="2023-24", wl="W")
    gl["min"] = gl["min"].astype(float)
    con.register("_g", gl)
    con.execute("CREATE TABLE raw_leaguegamelog__t AS SELECT * FROM _g")
    return con


def test_build_season_stints_returns_stints_and_skipped_games(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    stints, skipped = build_season_stints(con, "2023-24")
    assert set(stints["game_id"]) == {"0022300623"}
    assert list(skipped["game_id"]) == ["0022300000"]
    assert "play-by-play" in skipped["reason"].iloc[0]
    assert (stints["season"] == "2023-24").all()


def test_build_season_stints_validates_the_season(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        build_season_stints(_store_with_fixture(tmp_path), "2023")


def test_write_stints_uses_the_derived_layout(tmp_path: Path) -> None:
    home, away, pbp, _ = _load_fixture()
    st = build_stints(home, away, pbp).assign(season="2023-24")
    path = write_stints(st, tmp_path, "2023-24")
    assert path == tmp_path / "derived" / "stints" / "season=2023-24" / "data.parquet"
    back = pd.read_parquet(path)
    assert len(back) == len(st)
    assert back["home_pts"].sum() == st["home_pts"].sum()


def test_write_stints_rejects_other_seasons_and_empty_frames(tmp_path: Path) -> None:
    home, away, pbp, _ = _load_fixture()
    st = build_stints(home, away, pbp).assign(season="2022-23")
    with pytest.raises(ValueError):
        write_stints(st, tmp_path, "2023-24")
    with pytest.raises(ValueError):
        write_stints(st.iloc[0:0], tmp_path, "2022-23")


def test_possession_diagnostic_compares_with_the_m1_formula(tmp_path: Path) -> None:
    con = _store_with_fixture(tmp_path)
    stints, _ = build_season_stints(con, "2023-24")
    diag = possession_diagnostic(con, stints, coef=0.44)
    assert len(diag) == 2
    assert set(diag.columns) >= {"game_id", "team_id", "stint_poss", "m1_poss", "abs_diff"}
    # HOU: 94 + 0.44 * 22 - 8 + 8 = 103.68
    hou = diag[diag["team_id"] == 1610612745].iloc[0]
    assert hou["m1_poss"] == pytest.approx(103.68)
    assert (diag["abs_diff"] >= 0).all()


# ---------------------------------------------------------------- real 2023-24 (needs the store)

DB_PATH = os.environ.get("SIMNBA_DUCKDB")


@pytest.mark.skipif(not DB_PATH or not Path(DB_PATH).exists(), reason="needs SIMNBA_DUCKDB")
def test_real_2023_24_points_equal_the_final_score_for_every_game() -> None:
    assert DB_PATH is not None
    con = duckdb.connect(DB_PATH, read_only=True)
    stints, skipped = build_season_stints(con, "2023-24")
    games = con.execute(
        "SELECT game_id, team_id, pts FROM raw_leaguegamelog__t WHERE season = '2023-24' "
        'AND "min" > 0 AND wl IS NOT NULL'
    ).df()
    per_game = stints.groupby("game_id").agg(
        home_id=("home_team_id", "first"),
        away_id=("away_team_id", "first"),
        home=("home_pts", "sum"),
        away=("away_pts", "sum"),
        xh=("excluded_home_pts", "first"),
        xa=("excluded_away_pts", "first"),
    )
    pts = games.set_index(["game_id", "team_id"])["pts"]
    bad = 0
    for game_id, row in per_game.iterrows():
        bad += int(pts[(game_id, row["home_id"])] != row["home"] + row["xh"])
        bad += int(pts[(game_id, row["away_id"])] != row["away"] + row["xa"])
    assert bad == 0
    assert len(per_game) + len(skipped) == games["game_id"].nunique()
    # every skipped game is a rotation-data defect, not a parse error: four games have a spell
    # that runs backwards and two have a team whose spells do not add up. Exact, not a subset.
    assert set(skipped["reason"]) == {ROTATION_RUNS_BACKWARDS, ROTATION_MINUTES_DO_NOT_ADD_UP}
    assert len(skipped) == 6

    # Diagnostics, printed (run with -s): no thresholds, only the exact point reconciliation above.
    coef = fit_possession_coef(con, [season_str(y) for y in range(1996, 2024)])
    diag = possession_diagnostic(con, stints, coef)
    signed = diag["stint_poss"] - diag["m1_poss"]
    n_stints = len(stints)
    first = stints.groupby("game_id").first()
    n_excluded = int(first["n_excluded_stints"].sum())
    n_ft = int(first["n_ft_undetermined"].sum())
    print(f"\ngames {len(per_game)}, skipped {len(skipped)}, stints {n_stints}")
    print(f"excluded stints {n_excluded}, undetermined free throws {n_ft}")
    print(
        f"stint - M1 (c={coef:.4f}) per team-game: mean {signed.mean():.2f}, "
        f"median |d| {diag['abs_diff'].median():.2f}, p95 |d| {diag['abs_diff'].quantile(0.95):.2f}"
    )
    nba = con.execute(
        "SELECT team_id, gp, poss FROM raw_leaguedashteamstats__advanced WHERE season = '2023-24'"
    ).df()
    per_team = diag.groupby("team_id")["stint_poss"].agg(["mean", "size"]).reset_index()
    per_team = per_team.merge(nba, on="team_id", validate="one_to_one")
    gap = per_team["mean"] - per_team["poss"] / per_team["gp"]
    print(
        f"stint - NBA POSS per team-game: mean {gap.mean():.2f}, "
        f"median |d| {gap.abs().median():.2f}"
    )
    games_ = stints.groupby("game_id").agg(
        h=("home_poss", "sum"),
        a=("away_poss", "sum"),
        xh=("excluded_home_poss", "first"),
        xa=("excluded_away_poss", "first"),
    )
    balance = (games_["h"] + games_["xh"]) - (games_["a"] + games_["xa"])
    print(
        f"home - away possessions per game: mean {balance.mean():.2f}, "
        f"mean |d| {balance.abs().mean():.2f}"
    )
