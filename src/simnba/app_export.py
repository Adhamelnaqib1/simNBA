"""Export the team, rating, league, simulator and test-statement files the site reads.

Writes ``players.json``, ``teams.json``, ``field.json``, ``league.json``, ``sim.json``,
``units.json``, ``draws.bin`` and ``meta.json`` (contract version 2, web/lib/data/types.ts). Reads
saved outputs only, read only; the learned shrink is applied once here, through
``app_range.scale_ratings``, and every number the site shows comes from a saved file.

Run: ``python -m simnba.app_export --db <duckdb> --main <folder> --app <folder> --out <dir>``
where ``--main`` holds ``models/``, ``outputs/`` and ``data/`` and ``--app`` holds
``models/app``, ``outputs/app`` and ``outputs/app_lineups``.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.app_model import AppRatings
from simnba.app_range import Z95, ScaledRatings, scale_ratings

FloatArray = npt.NDArray[np.float64]

# Contract version: web/lib/data/types.ts CONTRACT_VERSION. The site refuses any other value.
CONTRACT_VERSION = 2
# The season the site projects and the held-out check is named for (user decision 2026-12-16).
LATEST_SEASON = "2025-26"
# One Int16 step per draw. The largest rounding error is DRAW_SCALE / 2, about 0.0005 points,
# which is below the 0.005 tolerance of the brief. At this step the Int16 range is +-32 points.
DRAW_SCALE = 2.0**-10
INT16_MAX = 32767
# A team plays five players for 48 minutes: 240 minutes a game, in tenths for exact sums.
TEAM_MINUTES = 240.0
REGULATION = 48.0
TENTHS_PER_TEAM = 2400
# Two-sided 95% tie band of a verdict: |z| below this is a tie (the brief's rule).
TIE_Z = Z95


def scale_team_ratings(ratings: AppRatings, shares: pd.DataFrame, factor: float) -> ScaledRatings:
    """Apply the learned shrink once to the latest season's ratings and its on-court shares.

    This is the only place the shrink is applied; every exported rating and league mean comes from
    the returned ``ScaledRatings``, never from the unscaled fit.
    """
    return scale_ratings(ratings, LATEST_SEASON, shares, factor)


def shrink_factor(range_doc: Mapping[str, Any]) -> float:
    """The learned shrink factor from ``range.json``; it must be finite, positive, and inside its
    own interval. Anything else is an error, never a default."""
    shrink = range_doc.get("shrink")
    if not isinstance(shrink, dict):
        raise ValueError("range.json has no shrink block")
    factor = float(shrink["factor"])
    lo = float(shrink["lo"])
    hi = float(shrink["hi"])
    if not (np.isfinite(factor) and factor > 0):
        raise ValueError(f"shrink factor must be positive and finite, got {factor}")
    if not lo <= factor <= hi:
        raise ValueError(f"shrink factor {factor} is not between lo and hi ({lo}, {hi})")
    return factor


def fill_draws(draws: FloatArray, point: FloatArray) -> FloatArray:
    """Replace NaN draws (player absent from a bootstrap sample) by the point value.

    Same rule as ``projection._effects``: ``np.where(np.isnan(d), point[p], d)``. ``draws`` is
    B x players and ``point`` one value per player, the scaled point the site shows.
    """
    return np.asarray(np.where(np.isnan(draws), point[None, :], draws), dtype="float64")


def encode_draws(offence: FloatArray, defence: FloatArray, scale: float) -> bytes:
    """Int16 little-endian draws, one player after another: B offence values, then B defence.

    ``offence`` and ``defence`` are players x draws. A value that does not fit the Int16 range at
    this scale is refused; nothing is clipped, because a clipped draw would be a silent error.
    """
    if offence.shape != defence.shape or offence.ndim != 2:
        raise ValueError("offence and defence draws must be players x draws of one shape")
    if not (np.isfinite(scale) and scale > 0):
        raise ValueError(f"draw scale must be positive and finite, got {scale}")
    cells = np.concatenate([offence, defence], axis=1)
    if not np.isfinite(cells).all():
        raise ValueError("a draw is not finite; NaN draws must be filled before encoding")
    units = np.round(cells / scale)
    largest = float(np.abs(units).max()) if units.size else 0.0
    if largest > INT16_MAX:
        raise ValueError(
            f"a draw value does not fit Int16 at scale {scale}: needs {largest:.0f} steps "
            f"against a limit of {INT16_MAX}"
        )
    return units.astype("<i2").tobytes()


def team_minutes(share_o: FloatArray, share_d: FloatArray) -> FloatArray:
    """Minutes per game for one team's players, in tenths, summing to 240.0 exactly.

    A player's minutes are 48 times the mean of his offence and defence shares, because the shares
    of one team sum to 5 players on court on each side. The raw values are rounded to tenths by
    largest remainder, so the total is exactly 2400 tenths and the rounding is the least possible.
    """
    if share_o.shape != share_d.shape or share_o.ndim != 1:
        raise ValueError("offence and defence shares must be one vector per team, of one length")
    for side, shares in (("offence", share_o), ("defence", share_d)):
        if abs(float(shares.sum()) - 5.0) > 1e-6:
            raise ValueError(f"{side} shares of a team must sum to 5, got {shares.sum():.9f}")
    tenths = REGULATION * 10.0 * (share_o + share_d) / 2.0
    floors = np.floor(tenths)
    short = int(round(TENTHS_PER_TEAM - floors.sum()))
    # Largest remainder; ties go to the earlier row so the same inputs always give the same bytes.
    order = np.argsort(-(tenths - floors), kind="stable")
    floors[order[:short]] += 1.0
    return floors / 10.0


def keep_played(minutes: FloatArray) -> npt.NDArray[np.bool_]:
    """Players with minutes above 0.0 after rounding; the rest are left out of the roster."""
    return np.asarray(minutes > 0.0, dtype=bool)


def verdict_for(z: float) -> str:
    """beats, ties or loses from a signed z where positive means the model is better."""
    if abs(z) < TIE_Z:
        return "ties"
    return "beats" if z > 0 else "loses"


def checked_statement(
    *,
    model: float,
    baseline: float,
    z: float,
    verdict: str,
    lower_is_better: bool,
    label: str,
    z_sign: float = 1.0,
) -> dict[str, object]:
    """One model-against-baseline statement, checked before it is exported.

    ``z_sign`` turns the saved z into the contract's sign (positive = model better); it is applied
    only when the saved source uses the other convention, and the scores below must agree with the
    result. A verdict that disagrees with its z, or a z whose sign disagrees with the two scores,
    is an error with the label named.
    """
    z_out = z_sign * z
    model_better = model < baseline if lower_is_better else model > baseline
    if abs(z_out) >= TIE_Z and (z_out > 0) != model_better:
        raise ValueError(f"{label}: the z sign disagrees with the two scores")
    expected = verdict_for(z_out)
    if verdict != expected:
        raise ValueError(
            f"{label}: verdict {verdict} disagrees with z {z_out:.3f} (expects {expected})"
        )
    return {
        "modelScore": float(model),
        "baselineScore": float(baseline),
        "z": float(z_out),
        "verdict": verdict,
    }
