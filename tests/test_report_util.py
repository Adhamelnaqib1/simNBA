"""Contracts of the shared report formatting helpers."""

from __future__ import annotations

import pandas as pd
import pytest

from simnba.report_util import bullets, by_predictor, fmt, fmt_diff, fmt_small, interval, md_table


def test_fmt_uses_the_given_spec_and_three_decimals_by_default() -> None:
    assert fmt(1.23456) == "1.235"
    assert fmt(1.23456, ".1f") == "1.2"
    assert fmt(2, ".3f") == "2.000"


def test_fmt_reports_none_and_nan_as_na() -> None:
    assert fmt(None) == "n/a"
    assert fmt(float("nan"), ".2f") == "n/a"


def test_fmt_small_keeps_tiny_nonzero_values_readable() -> None:
    assert fmt_small(0.0004) == "0.0004"
    assert fmt_small(-0.0004) == "-0.0004"
    assert fmt_small(0.0) == "0.000"
    assert fmt_small(0.25) == "0.250"


def test_fmt_diff_formats_like_fmt_small_and_reports_missing_as_na() -> None:
    assert fmt_diff(0.0004) == "0.0004"
    assert fmt_diff(0.5) == "0.500"
    assert fmt_diff(None) == "n/a"
    assert fmt_diff(float("nan")) == "n/a"


def test_md_table_renders_header_rule_and_rows_and_escapes_pipes() -> None:
    table = md_table(["a", "b"], [(1, "x|y"), (2.5, "z")])
    assert table == "| a | b |\n|---|---|\n| 1 | x\\|y |\n| 2.5 | z |"


def test_bullets_joins_items_one_per_line() -> None:
    assert bullets(["first", "second"]) == "- first\n- second"
    assert bullets([]) == ""


def test_interval_uses_the_given_spec_for_both_ends() -> None:
    assert interval(0.1234, 0.5, ".2f") == "[0.12, 0.50]"
    assert interval(1.0, 2.0, ".3f") == "[1.000, 2.000]"


def test_interval_renders_a_missing_end_as_na() -> None:
    assert interval(float("nan"), 1.0, ".2f") == "[n/a, 1.00]"


def test_interval_requires_an_explicit_spec() -> None:
    # A silent default would change the number of decimals in a report.
    with pytest.raises(TypeError):
        interval(0.1, 0.2)  # type: ignore[call-arg]


def test_by_predictor_keys_each_row_by_its_predictor() -> None:
    frame = pd.DataFrame({"predictor": ["model", "B1"], "rmse": [0.1, 0.2]})
    indexed = by_predictor(frame)
    assert set(indexed) == {"model", "B1"}
    assert indexed["B1"]["rmse"] == pytest.approx(0.2)
