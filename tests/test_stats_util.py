"""Tests for the shared statistics helpers (stats_util.py): the verdict rule and usable SEs."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from simnba import stats_util
from simnba.config import TIE_Z

NAN = float("nan")
INF = float("inf")


@pytest.mark.parametrize(
    ("diff", "se", "expected"),
    [
        (0.5, 0.1, "beats"),  # clear win: 5 SE above zero
        (-0.5, 0.1, "loses to"),  # clear loss: 5 SE below zero
        (0.1, 0.1, "ties"),  # inside the band: 1 SE
        (-0.1, 0.1, "ties"),
        (0.0, 0.1, "ties"),  # zero difference with a usable SE
        (TIE_Z * 0.1, 0.1, "beats"),  # exactly on the band is not a tie (strict <)
        (-TIE_Z * 0.1, 0.1, "loses to"),
        (TIE_Z * 0.1 - 1e-9, 0.1, "ties"),  # just inside the band
        (TIE_Z * 0.1 + 1e-9, 0.1, "beats"),  # just outside the band
        (1e-9, 1.0, "ties"),
        (-1e-9, 1.0, "ties"),
        (NAN, 0.1, "loses to"),  # NaN difference loses, as every copy of the rule did
        (0.5, NAN, "beats"),  # no usable SE: the sign decides
        (-0.5, NAN, "loses to"),
        (0.0, NAN, "ties"),  # no usable SE and zero difference: a tie
        (0.5, 0.0, "beats"),
        (-0.5, 0.0, "loses to"),
        (0.0, 0.0, "ties"),
        (0.5, -0.1, "beats"),  # a negative SE is not usable
        (-0.5, -0.1, "loses to"),
        (0.0, INF, "ties"),
        (0.5, INF, "beats"),
        (NAN, NAN, "loses to"),
    ],
)
def test_verdict_table(diff: float, se: float, expected: str) -> None:
    assert stats_util.verdict(diff, se) == expected


@pytest.mark.parametrize(
    ("se", "expected"),
    [(0.1, True), (1.0, True), (0.0, False), (-0.1, False), (NAN, False), (INF, False)],
)
def test_usable_accepts_only_finite_positive_se(se: float, expected: bool) -> None:
    assert stats_util.usable(se) is expected


def test_wilson_matches_a_hand_computed_interval() -> None:
    lo, hi = stats_util.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-4)
    assert hi == pytest.approx(0.7634, abs=1e-4)


def test_wilson_is_mirror_symmetric_and_brackets_the_share() -> None:
    lo, hi = stats_util.wilson(3, 20)
    mirror_lo, mirror_hi = stats_util.wilson(17, 20)
    assert (lo, hi) == pytest.approx((1 - mirror_hi, 1 - mirror_lo))
    assert lo < 3 / 20 < hi


def test_clustered_se_matches_a_hand_computation() -> None:
    # mean 0.5; centred per-player sums are -1 (player a) and +1 (player b);
    # SE = sqrt(G/(G-1) * sum of squares) / n = sqrt(2 * 2) / 4
    diff = np.array([1.0, -1.0, 2.0, 0.0])
    players = np.array(["a", "a", "b", "b"])
    assert stats_util.clustered_se(diff, players) == pytest.approx(0.5)


def test_clustered_se_is_nan_with_fewer_than_two_players() -> None:
    assert math.isnan(stats_util.clustered_se(np.array([1.0, 2.0]), np.array([7, 7])))


def test_paired_gain_returns_mean_clustered_se_and_z() -> None:
    units = pd.DataFrame(
        {"worse": [2.0, 3.0, 4.0], "better": [1.0, 1.0, 1.0], "player_id": [1, 2, 3]}
    )
    mean, se, z = stats_util.paired_gain(units, "worse", "better")
    assert mean == pytest.approx(2.0)
    assert se == pytest.approx(1 / math.sqrt(3))
    assert z == pytest.approx(2 * math.sqrt(3))


def test_paired_gain_z_is_nan_without_a_usable_se() -> None:
    units = pd.DataFrame({"worse": [2.0, 2.0], "better": [1.0, 1.0], "player_id": [1, 2]})
    mean, se, z = stats_util.paired_gain(units, "worse", "better")
    assert mean == pytest.approx(1.0)
    assert se == pytest.approx(0.0)
    assert math.isnan(z)
