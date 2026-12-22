"""Shared helpers for the phase runners and report writers.

Every phase report formats numbers, tables and bullet lists through these functions, and every
runner writes its JSON, Parquet, timings and provenance through the file, timing and provenance
helpers below, so a change is made once here. This module imports nothing from the phase
modules, ``roles``, ``systems`` or ``report_phase1``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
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


# ------------------------------------------------------------------ files


def _native(value: Any) -> Any:
    """JSON-safe copy of ``value``: numpy scalars and arrays become Python types."""
    if isinstance(value, Mapping):
        return {str(k): _native(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_native(v) for v in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def write_json(path: Path, value: object) -> None:
    """Write ``value`` as indented JSON with sorted keys, numpy values converted, folder created."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_native(value), indent=2, sort_keys=True))


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write ``frame`` to ``path`` without its index, creating the folder first."""
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(path, index=False)


def read_table(out: Path, name: str) -> pd.DataFrame:
    """Read the Parquet file ``name`` (the full file name, extension included) under ``out``."""
    return pd.read_parquet(out / name)


def parse_subset(
    raw: str, allowed: Sequence[str], flag: str, parser: argparse.ArgumentParser
) -> list[str]:
    """Split a comma list; ``parser`` exits unless the items are a non-empty subset of allowed."""
    items = [x.strip() for x in raw.split(",") if x.strip()]
    bad = [x for x in items if x not in allowed]
    if bad or not items:
        parser.error(f"{flag} must be a non-empty subset of {list(allowed)}")
    return items


# ------------------------------------------------------------------ timing and provenance


@contextmanager
def timed(timings: dict[str, float], step: str) -> Iterator[None]:
    """Record the wall time of the ``with`` block under ``step`` in ``timings``, even on error."""
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[step] = round(time.perf_counter() - start, 2)


def git_commit() -> str:
    """HEAD commit of the repository this package lives in, or ``unknown``."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() or "unknown"


def model_meta(
    *, seed: int, B: int, train: Sequence[str], tiers: Sequence[str], commit: str, wall: float
) -> dict[str, Any]:
    """Provenance every model JSON carries: seed, B, training seasons, tiers, commit, time."""
    return {
        "seed": seed,
        "B": B,
        "train_seasons": list(train),
        "tiers": list(tiers),
        "git_commit": commit,
        "wall_seconds": round(wall, 2),
    }
