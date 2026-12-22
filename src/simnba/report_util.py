"""Shared formatting helpers for the phase report writers.

Every phase report formats numbers, tables and bullet lists through these functions, so a
formatting change is made once here. This module imports nothing from the phase modules.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any, cast

import numpy as np
import pandas as pd


def fmt(value: object, spec: str = ".3f") -> str:
    """Format ``value`` with ``spec``; None and NaN become ``n/a``."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return format(value, spec)


def fmt_small(value: float) -> str:
    """3 decimals, but 3 significant figures for a nonzero value below 0.001 (not '0.000')."""
    if value != 0 and abs(value) < 0.001:
        return format(value, ".3g")
    return format(value, ".3f")


def fmt_diff(value: object) -> str:
    """``fmt`` for held-out differences and SEs, keeping tiny nonzero values readable."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return fmt_small(float(cast(float, value)))


def md_table(headers: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    """Render a markdown table; ``|`` inside cells is escaped."""
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for row in rows:
        out.append("| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |")
    return "\n".join(out)


def bullets(items: Iterable[str]) -> str:
    """One markdown bullet per item, one per line."""
    return "\n".join(f"- {item}" for item in items)


def interval(lo: object, hi: object, spec: str) -> str:
    """A ``[lo, hi]`` interval, both ends formatted by ``spec`` (required: no hidden default)."""
    return f"[{fmt(lo, spec)}, {fmt(hi, spec)}]"


def by_predictor(frame: pd.DataFrame) -> dict[str, dict[Any, Any]]:
    """Index the rows of a frame that has a ``predictor`` column by that predictor."""
    return {str(r["predictor"]): r for r in frame.to_dict("records")}
