"""Shared statistics helpers: the one copy of the beats / ties / loses rule and its SE helpers.

Every verdict sentence in the Phase 3 to 5 reports goes through ``verdict``, so one change to the
tie rule cannot give two verdicts in the same report. ``phase2.verdict`` is a different function
(nats per unit, no tie band).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import pandas as pd

from simnba.config import TIE_Z

Verdict = Literal["beats", "ties", "loses to"]


def usable(se: float) -> bool:
    """True when ``se`` is a finite, positive standard error."""
    return bool(np.isfinite(se) and se > 0)


def verdict(diff: float, se: float) -> Verdict:
    """Verdict for a paired difference (positive favours the model) against its standard error.

    With a usable SE, the difference is a tie when ``|diff| < TIE_Z * se``; exactly on the band
    is not a tie. Without a usable SE, only a zero difference is a tie and the sign decides
    otherwise. A NaN ``diff`` gives "loses to" (the comparison is false, so it falls through to
    the sign test), as the report has always worded it.
    """
    if usable(se):
        if abs(diff) < TIE_Z * se:
            return "ties"
    elif diff == 0:
        return "ties"
    return "beats" if diff > 0 else "loses to"


def clustered_se(diff: npt.NDArray[np.float64], players: npt.NDArray[Any]) -> float:
    """Player-clustered SE of the mean of `diff` (CR1: G/(G-1) small-sample factor).

    SE = sqrt(G/(G-1) * sum_g (sum_{u in g} (d_u - dbar))^2) / n. NaN with fewer than two
    players. With one unit per player it equals the independence SE exactly.
    """
    n = len(diff)
    g = len(np.unique(players))
    if g < 2:
        return float("nan")
    per_player = pd.Series(diff - diff.mean()).groupby(players).sum().to_numpy()
    return float(np.sqrt(g / (g - 1) * np.sum(per_player**2)) / n)


def wilson(k: float, n: int, z: float = TIE_Z) -> tuple[float, float]:
    """Wilson score interval for a binomial share (z is the two-sided 95% normal quantile)."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return float(centre - half), float(centre + half)


def paired_gain(units: pd.DataFrame, worse: str, better: str) -> tuple[float, float, float]:
    """Mean of ``units[worse] - units[better]``, its player-clustered SE (CR1) and z.

    z is NaN without a usable SE.
    """
    diff = (units[worse] - units[better]).to_numpy(dtype=float)
    se = clustered_se(diff, units["player_id"].to_numpy())
    mean = float(diff.mean())
    return mean, se, (mean / se if usable(se) else float("nan"))
