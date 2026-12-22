"""Contracts of the shared report formatting helpers."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simnba import report_util
from simnba.report_util import (
    bullets,
    by_predictor,
    fmt,
    fmt_diff,
    fmt_small,
    git_commit,
    interval,
    md_table,
    model_meta,
    parse_subset,
    read_table,
    timed,
    write_json,
    write_parquet,
)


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


def test_write_json_sorts_keys_and_converts_numpy_values(tmp_path: Path) -> None:
    path = tmp_path / "model.json"
    write_json(path, {"b": np.float64(1.5), "a": np.arange(2), "c": {"z": np.int64(3), "y": 0}})
    text = path.read_text()
    assert list(json.loads(text)) == ["a", "b", "c"]
    assert list(json.loads(text)["c"]) == ["y", "z"]
    assert json.loads(text) == {"a": [0, 1], "b": 1.5, "c": {"y": 0, "z": 3}}


def test_write_json_creates_the_missing_folder(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "deeper" / "out.json"
    write_json(path, {"k": 1})
    assert json.loads(path.read_text()) == {"k": 1}


def test_write_parquet_creates_the_folder_and_drops_the_index(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "table.parquet"
    frame = pd.DataFrame({"x": [1, 2]}, index=[10, 20])
    write_parquet(frame, path)
    back = pd.read_parquet(path)
    assert list(back.columns) == ["x"] and back["x"].tolist() == [1, 2]


def test_model_meta_records_the_provenance_fields() -> None:
    meta = model_meta(seed=42, B=5, train=["2022-23"], tiers=["box"], commit="abc", wall=1.234)
    assert meta == {
        "seed": 42,
        "B": 5,
        "train_seasons": ["2022-23"],
        "tiers": ["box"],
        "git_commit": "abc",
        "wall_seconds": 1.23,
    }


def test_read_table_reads_the_parquet_with_exactly_the_given_name(tmp_path: Path) -> None:
    pd.DataFrame({"x": [1]}).to_parquet(tmp_path / "table.parquet", index=False)
    assert read_table(tmp_path, "table.parquet")["x"].tolist() == [1]
    with pytest.raises(FileNotFoundError):
        read_table(tmp_path, "table")


def test_timed_records_the_elapsed_seconds_under_its_step() -> None:
    timings: dict[str, float] = {}
    with timed(timings, "fit"):
        pass
    assert set(timings) == {"fit"} and timings["fit"] >= 0.0


def test_timed_records_the_step_even_when_the_block_raises() -> None:
    timings: dict[str, float] = {}
    with pytest.raises(RuntimeError), timed(timings, "fit"):
        raise RuntimeError("boom")
    assert "fit" in timings


def test_parse_subset_splits_strips_and_drops_blanks() -> None:
    parser = argparse.ArgumentParser()
    assert parse_subset(" a, ,b ", ["a", "b", "c"], "--parts", parser) == ["a", "b"]


def test_parse_subset_error_names_the_flag_and_the_allowed_items(
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = argparse.ArgumentParser(prog="runner")
    with pytest.raises(SystemExit):
        parse_subset("a,zz", ["a", "b"], "--parts", parser)
    assert "--parts must be a non-empty subset of ['a', 'b']" in capsys.readouterr().err


def test_parse_subset_rejects_an_empty_selection(capsys: pytest.CaptureFixture[str]) -> None:
    parser = argparse.ArgumentParser(prog="runner")
    with pytest.raises(SystemExit):
        parse_subset(" , ", ["a"], "--stats", parser)
    assert "--stats must be a non-empty subset" in capsys.readouterr().err


def test_git_commit_returns_the_stripped_head_hash_from_the_package_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    def fake_run(args: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        calls.append({"args": args, **kwargs})
        return subprocess.CompletedProcess(args=args, returncode=0, stdout="  abc123  \n")

    monkeypatch.setattr(report_util.subprocess, "run", fake_run)
    assert git_commit() == "abc123"
    [call] = calls
    assert call["args"] == ["git", "rev-parse", "HEAD"]
    assert call["cwd"] == Path(report_util.__file__).resolve().parent
    assert call["timeout"] == 10


def test_git_commit_falls_back_to_unknown_when_git_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("git")

    monkeypatch.setattr(report_util.subprocess, "run", missing)
    assert git_commit() == "unknown"


def test_git_commit_falls_back_to_unknown_on_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    def slow(*args: object, **kwargs: object) -> None:
        raise subprocess.TimeoutExpired(cmd="git", timeout=10)

    monkeypatch.setattr(report_util.subprocess, "run", slow)
    assert git_commit() == "unknown"


def test_git_commit_falls_back_to_unknown_for_empty_output(monkeypatch: pytest.MonkeyPatch) -> None:
    def blank(*args: object, **kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["git"], returncode=0, stdout="\n")

    monkeypatch.setattr(report_util.subprocess, "run", blank)
    assert git_commit() == "unknown"
