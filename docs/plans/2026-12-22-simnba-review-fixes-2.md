# simNBA review fixes, part 2 (tasks that waited for Phase 5)

**Status:** approved by user on 2026-12-22 ("start executing what can be executed from the changes.md file"; "phase 5 is done now")
**Feature branch:** feat/simnba-fixes-2, cut from `main` (= `feat/simnba-p5` at cc2a752); part 1 merged as d8b2b02 (task branches: feat/simnba-fixes-2-t<ID>)
**Source:** `docs/plans/changes.md` (untracked, in the main checkout). Task IDs are kept. Finding numbers refer to that file.

## Goal
Finish the review findings: T6-T8, T10-T12, T14 (refactors) and T16 (README). Success: every acceptance criterion
passes, the full suite, ruff, format and mypy are green, and every saved report renders byte-identically.

## Non-goals
- No refit of saved models, no live API call, no dependency, no schema, cache-key or CLI change.
- Everything under "Known issues" and "Looks removable, but leave it" in `changes.md`.
- Follow-ups F1-F4 of the part 1 ledger (F1 changes stored data and needs the user's approval).
- Phase 6.

## Constraints
- Python 3.12, `uv`. Line numbers in the findings are from `73718cd`; Phase 5 grew since then. Search by name.

## Skills read during planning
- superpowers:dispatching-parallel-agents

## Refactor gate (every task except T16)
Full suite, ruff, format, mypy, then re-render the Phase 2, 3, 4 and 5 reports from the saved outputs and compare them
byte for byte with the reference renders. Existing test assertions stay as they are; tests may only be repointed to new names.

## Tasks

### T6 — Move shared constants and the season range to config
- **Findings:** 8, 11 (era_seasons)
- **Files:** `src/simnba/config.py`, `src/simnba/phase2.py`, `src/simnba/phase3.py`, `src/simnba/phase4.py`, `src/simnba/phase5.py`, `src/simnba/benchmarks.py`, `src/simnba/rapm.py`, `src/simnba/system_factors.py`, `src/simnba/usage_curve.py`, `src/simnba/era_data.py`, `tests/test_config.py`, `tests/test_era_data.py`, `tests/test_benchmarks.py`, `tests/test_usage_curve.py`, `tests/test_phase3.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `HELDOUT_SEASONS`, `TRAIN_LAST`, `TIE_Z` and `season_range` are defined only in `config.py`; `phase5.SE_MULTIPLE` is replaced by `TIE_Z`
  - [ ] `rapm.py`, `system_factors.py` and `benchmarks.py` import nothing from a `phase*` module
  - [ ] The held-out guard in `usage_curve.py` is derived from `HELDOUT_SEASONS`
  - [ ] `era_data.era_seasons` is gone
  - [ ] The refactor gate passes
  - [ ] Separate commit, test first: `phase3`'s own season pattern is gone and "2023-99" in the rotation-unavailable file is rejected
- **Tests:** `season_range` across 1999-00; the usage guard uses the first held-out season
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — the leakage guard

### T7a — Create the report helper module: formatting
- **Findings:** 9
- **Files:** `src/simnba/report_util.py`, `src/simnba/phase2.py`, `src/simnba/phase3.py`, `src/simnba/phase4.py`, `src/simnba/phase5.py`, `src/simnba/report_phase1.py`, `tests/test_report_util.py`, `tests/test_phase2.py`, `tests/test_phase3.py`, `tests/test_phase4.py`, `tests/test_phase5.py`, `tests/test_report_phase1.py`
- **Shared resources:** none
- **Depends on:** T6
- **Acceptance criteria:**
  - [ ] `fmt`, `fmt_small`, `fmt_diff`, `md_table`, `bullets`, `interval` and `by_predictor` are each defined once, in `report_util.py`
  - [ ] No module imports one of these from a `phase*` module
  - [ ] The refactor gate passes, and the Phase 1 report is byte-identical before and after
- **Tests:** short tests for the table, interval, bullet and number formats
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — touches every runner

### T7b — Move the file, timing and provenance helpers to the report helper module
- **Findings:** 9
- **Files:** `src/simnba/report_util.py`, `src/simnba/phase2.py`, `src/simnba/phase3.py`, `src/simnba/phase4.py`, `src/simnba/phase5.py`, `src/simnba/roles.py`, `src/simnba/systems.py`, `tests/test_report_util.py`, `tests/test_phase2.py`, `tests/test_phase3.py`, `tests/test_phase4.py`, `tests/test_phase5.py`, `tests/test_roles.py`, `tests/test_systems.py`, `tests/test_system_factors.py`
- **Shared resources:** none
- **Depends on:** T7a
- **Acceptance criteria:**
  - [ ] `git_commit`, `timed`, `write_json`, `write_parquet`, `model_meta`, `read_table` and `parse_subset` are each defined once, in `report_util.py`
  - [ ] `phase3` and `phase4` read the possession coefficient through `era_data.load_possession_coef`
  - [ ] No module imports a private name from a `phase*` module, except the statistics helpers that T8 moves
  - [ ] Phase 2 JSON files keep their current key order (`phase2._write_json` stays where it is)
  - [ ] The refactor gate passes
- **Tests:** JSON key order and numpy values, subset parsing errors, git commit fallback
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — provenance of saved models

### T8 — Create one statistics helper module
- **Findings:** 10
- **Files:** `src/simnba/stats_util.py`, `src/simnba/phase3.py`, `src/simnba/phase4.py`, `src/simnba/phase5.py`, `src/simnba/benchmarks.py`, `src/simnba/factor_validation.py`, `src/simnba/era_translate.py`, `src/simnba/projection.py`, `src/simnba/simulator.py`, `tests/test_stats_util.py`, `tests/test_phase3.py`, `tests/test_phase4.py`, `tests/test_phase5.py`, `tests/test_benchmarks.py`, `tests/test_factor_validation.py`
- **Shared resources:** none
- **Depends on:** T7b
- **Acceptance criteria:**
  - [ ] One `verdict(diff, se)` serves all five places in finding 10
  - [ ] `clustered_se`, `wilson`, `usable` and `paired_gain` are public and defined once
  - [ ] A zero difference with no usable standard error gives "ties" everywhere (separate commit, test first)
  - [ ] No module imports a private name from another module's statistics helpers or from a `phase*` module
  - [ ] The refactor gate passes
- **Tests:** a table of cases: clear win, clear loss, inside the band, exactly on the band, NaN and zero standard error
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — statistical rule

### T10 — Share the coefficient readers of the two factor fits
- **Findings:** 12, 11 (validate_factors)
- **Files:** `src/simnba/system_factors.py`, `src/simnba/factor_validation.py`, `tests/test_factor_validation.py`
- **Shared resources:** none
- **Depends on:** T6, T8
- **Acceptance criteria:**
  - [ ] `alpha`, `delta` and `age2` are defined once
  - [ ] `validate_factors` is gone and its tests use `validate_factors_detailed(...)[0]`
  - [ ] The refactor gate passes
- **Tests:** existing recovery tests, unchanged
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — model code

### T11 — Shorten the 3-point back-test
- **Findings:** 13
- **Files:** `src/simnba/three_point.py`, `tests/test_three_point.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `_BacktestPair` is gone
  - [ ] Output equals the old function exactly on a fixed synthetic input (`assert_frame_equal(check_exact=True)`), including `distance`, `lo` and `hi`
  - [ ] Every current error and the empty result are unchanged
- **Tests:** first save the current function's output on a small synthetic input as expected values, then refactor
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — random draw order and held-out pairs

### T12 — Remove functions that only tests use
- **Findings:** 11 (predict_offence, segment_sse)
- **Files:** `src/simnba/rapm.py`, `src/simnba/era_segments.py`, `tests/test_rapm.py`, `tests/test_era_segments.py`
- **Shared resources:** none
- **Depends on:** T6
- **Acceptance criteria:**
  - [ ] `predict_offence` is gone; its unseen-player and season-fallback checks run through `validate_rapm`
  - [ ] `segment_sse` lives in the test file
  - [ ] No behaviour loses its test
- **Tests:** existing tests, repointed
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — must confirm that no coverage is lost

### T14 — Use one RAPM fit-and-save helper
- **Findings:** 16
- **Files:** `src/simnba/phase3.py`, `tests/test_phase3.py`
- **Shared resources:** none
- **Depends on:** T8
- **Acceptance criteria:**
  - [ ] Season and pooled fits go through one helper
  - [ ] File names, JSON keys and seeds are unchanged
  - [ ] The refactor gate passes
  - [ ] The comment "raised before any write" and the `run_rapm` docstring say what really happens (part 1 finals m1, T2 m4)
- **Tests:** a small synthetic run compares the written files before and after
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — model output

### T16 — Update the README
- **Findings:** 15
- **Files:** `README.md`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] The status names the current phase
  - [ ] Every command in the run order exists and its flags match `--help`
  - [ ] The style-gate run and the worktree path rule are included
- **Tests:** run `--help` for each command listed
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer-routine`

## Dependency analysis
- T6 comes first of the runner tasks: it breaks the library-to-runner imports the later moves rely on.
- T7 is split by helper group (its note in `changes.md` asks for that above 300 lines). T7a, T7b, T8 and T14 edit the same runners, so they are sequential.
- T11 and T16 share no file with T6. T12 shares no file with T7a. T10 and T14 share no file.

## Execution waves
Output of `plan_waves.py --max-parallel 4` (exit 0):

| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T6 Move shared constants and the season range to config, T11 Shorten the 3-point back-test, T16 Update the README | — |
| 2 | T7a Create the report helper module: formatting, T12 Remove functions that only tests use | W1 |
| 3 | T7b Move the file, timing and provenance helpers to the report helper module | W2 |
| 4 | T8 Create one statistics helper module | W3 |
| 5 | T10 Share the coefficient readers of the two factor fits, T14 Use one RAPM fit-and-save helper | W4 |

## Live API budget
None.

## Risks and open questions
- A moved helper that differs in one detail between copies (spec default, escaping, key order) changes a report. The gate, now with Phase 5, catches it for saved outputs; the Phase 1 report is compared by hand in T7a.
- The gate does not run fits. Phase 5 refits in 40 s, so the closing check runs the whole Phase 5 fit into a scratch folder and compares every table with `outputs/phase5`.

## Verification plan
```bash
uv run pytest -q          # with SIMNBA_DUCKDB set, in 3 parallel parts
uv run ruff check . && uv run ruff format --check .
uv run mypy src
# the refactor gate for phase2-5, then a full Phase 5 fit into a scratch folder compared with outputs/phase5
```
