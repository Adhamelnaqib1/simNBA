"""Shared pytest helpers.

Fixtures are trimmed real stats.nba.com responses (see tests/fixtures/raw/).
"""

import json
from pathlib import Path
from typing import Any

import pytest

FIXTURE_DIR = Path(__file__).parent / "fixtures" / "raw"


def load_fixture(name: str) -> dict[str, Any]:
    """Return the envelope stored in ``tests/fixtures/raw/<name>.json``.

    An envelope is ``{"endpoint", "params", "season", "fetched_at", "nba_api_version",
    "response"}``, the same shape the raw cache stores. ``response`` is nba_api's ``get_dict()``
    output, trimmed to 5 rows per result set (40 actions for PlayByPlayV3, 2 dates x 2 games for
    ScheduleLeagueV2).
    """
    path = FIXTURE_DIR / f"{name}.json"
    envelope: dict[str, Any] = json.loads(path.read_text())
    return envelope


@pytest.fixture
def fixture_envelope() -> Any:
    """Pytest fixture form of :func:`load_fixture`."""
    return load_fixture
