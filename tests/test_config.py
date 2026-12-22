"""Tests for season helpers and tier availability."""

import pytest

from simnba import config


def test_season_str_boundaries() -> None:
    assert config.season_str(2023) == "2023-24"
    assert config.season_str(1999) == "1999-00"
    assert config.season_str(2009) == "2009-10"


def test_season_start_year_roundtrip() -> None:
    assert config.season_start_year("1999-00") == 1999
    assert config.season_start_year("2023-24") == 2023


@pytest.mark.parametrize("bad", ["2023", "2023-25", "23-24", "2023-2024", "abcd-ef", "", "1999-99"])
def test_season_start_year_rejects_bad(bad: str) -> None:
    with pytest.raises(ValueError):
        config.season_start_year(bad)


def test_season_id() -> None:
    assert config.season_id("2023-24") == "22023"
    assert config.season_id("1999-00") == "21999"


def test_tiers_order() -> None:
    assert config.TIERS[0] == "gamelogs"
    assert config.TIERS[-2:] == ("rotation", "pbp")
    assert len(config.TIERS) == 11


@pytest.mark.parametrize(
    ("tier", "season", "expected"),
    [
        ("tracking", "2012-13", False),
        ("tracking", "2013-14", True),
        ("playtypes", "2011-12", False),
        ("playtypes", "2012-13", True),
        ("hustle", "2013-14", False),
        ("gamelogs", "1979-80", True),
        ("gamelogs", "2025-26", True),
        ("gamelogs", "2026-27", False),
        ("pbp", "2026-27", False),
    ],
)
def test_tier_available(tier: config.Tier, season: str, expected: bool) -> None:
    assert config.tier_available(tier, season) is expected


def test_season_start_year_rejects_trailing_newline() -> None:
    with pytest.raises(ValueError):
        config.season_start_year("2023-24\n")


def test_season_range_spans_the_1999_00_boundary() -> None:
    assert config.season_range("1998-99", "2000-01") == ["1998-99", "1999-00", "2000-01"]


def test_season_range_includes_both_ends_and_is_empty_when_reversed() -> None:
    assert config.season_range("2023-24", "2023-24") == ["2023-24"]
    assert config.season_range("2000-01", "1998-99") == []


def test_season_range_rejects_a_malformed_end() -> None:
    with pytest.raises(ValueError):
        config.season_range("2023", "2024-25")


def test_training_range_is_the_plan_45_seasons() -> None:
    seasons = config.season_range("1979-80", config.TRAIN_LAST)
    assert len(seasons) == 45
    assert seasons[0] == "1979-80"
    assert seasons[-1] == "2023-24"


def test_held_out_seasons_follow_training_in_the_plan() -> None:
    assert config.TRAIN_LAST == "2023-24"
    assert config.HELDOUT_SEASONS == ("2024-25", "2025-26")
    assert config.season_start_year(config.TRAIN_LAST) + 1 == config.season_start_year(
        config.HELDOUT_SEASONS[0]
    )
    assert config.TIE_Z == 1.96
