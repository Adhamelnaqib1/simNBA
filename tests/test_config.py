"""Tests for season helpers and tier availability."""

import ast
from pathlib import Path
from types import ModuleType

import pytest

from simnba import (
    benchmarks,
    config,
    era_data,
    phase2,
    phase3,
    phase4,
    phase5,
    rapm,
    system_factors,
)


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
        ("pbp", "2026-27", False),
    ],
)
def test_tier_available(tier: config.Tier, season: str, expected: bool) -> None:
    assert config.tier_available(tier, season) is expected


@pytest.mark.parametrize("tier", config.TIERS)
def test_current_season_has_only_the_site_tiers(tier: config.Tier) -> None:
    # The running season is fetched for the site's rosters and schedule only.
    expected = tier in ("gamelogs", "schedule", "rosters")
    assert config.tier_available(tier, "2026-27") is expected


@pytest.mark.parametrize("tier", config.TIERS)
def test_season_after_current_has_no_tiers(tier: config.Tier) -> None:
    assert config.tier_available(tier, "2027-28") is False


@pytest.mark.parametrize("tier", config.TIERS)
def test_last_complete_season_is_unchanged_by_current_season(tier: config.Tier) -> None:
    first_year = config.season_start_year(config.FIRST_SEASON[tier])
    expected = first_year <= config.season_start_year(config.LAST_COMPLETE_SEASON)
    assert config.tier_available(tier, config.LAST_COMPLETE_SEASON) is expected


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


@pytest.mark.parametrize(
    ("module", "name"),
    [
        (phase2, "HELDOUT_SEASONS"),
        (rapm, "HELDOUT_SEASONS"),
        (system_factors, "HELDOUT_SEASONS"),
        (phase3, "TRAIN_LAST"),
        (phase3, "TIE_Z"),
        (phase4, "TRAIN_LAST"),
        (phase4, "TIE_Z"),
        (phase5, "TIE_Z"),
        (benchmarks, "TIE_Z"),
    ],
)
def test_importers_use_the_config_objects(module: ModuleType, name: str) -> None:
    assert getattr(module, name) is getattr(config, name)


def test_targets_are_the_config_heldout_seasons() -> None:
    assert phase3.TARGETS is config.HELDOUT_SEASONS


def test_era_last_is_the_config_train_last() -> None:
    assert era_data.ERA_LAST is config.TRAIN_LAST


def _simnba_phase_imports(source: str) -> set[str]:
    """Every simnba.phase* module the source names, in any import form."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            # "from simnba import phase2" names the module only in the alias list.
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return {name for name in found if name.startswith("simnba.phase")}


@pytest.mark.parametrize("module", ["rapm", "system_factors", "benchmarks", "usage_curve"])
def test_library_modules_import_no_phase_script(module: str) -> None:
    source = Path(config.__file__).with_name(f"{module}.py").read_text()
    assert _simnba_phase_imports(source) == set()
