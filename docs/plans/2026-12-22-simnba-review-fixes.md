# simNBA review fixes, part 1 (tasks that do not wait for Phase 5)

**Status:** approved by user on 2026-12-22 ("start executing what can be executed from the changes.md file")
**Feature branch:** feat/simnba-fixes, cut from feat/simnba-p5 at fef63e9 (task branches: feat/simnba-fixes-t<ID>)
**Outcome:** T1-T5, T9, T13, T15 merged; T11 approved but held on its branch, because Phase 5 T8 now edits `three_point.py` (see the ledger). The text below is the plan as approved.
**Source:** `docs/plans/changes.md` in the main checkout (untracked; in the repo root when this plan was written). Task IDs are kept from that file.

## Goal
Apply the review findings whose tasks touch no file Phase 5 is still changing: T1-T5 (behaviour fixes) and
T9, T11, T13, T15 (refactors). Success: every acceptance criterion below passes, the full suite, ruff, format and
mypy are green, and the refactor gate prints nothing.

## Non-goals
- T6, T7, T8 edit `phase5.py`, which Phase 5 T5 is still changing. T10, T12 and T14 depend on them. All six wait.
- T16 (README) waits: the Phase 5 commands and outputs do not exist yet.
- Creating `main`, switching the main folder, committing the Haiku edits and deleting the scratch folders wait for
  the Phase 5 close (order fixed in `changes.md`).
- No refit, no live API call, no dependency, no schema or cache-key change.

## Constraints
- Python 3.12, `uv`. Line numbers in the findings refer to `73718cd`; the files these tasks touch are the same here.
- Another session is working on Phase 5 in `simNBA-worktrees/p5`, `t5` and `p5-scratch`. Never touch those.

## Skills read during planning
- superpowers:dispatching-parallel-agents: wave dispatch. The task list itself was written in the review.

## Refactor gate (T9, T11, T13, T15)

Behaviour must not change. Run the full suite, ruff, format and mypy, then re-render each report and compare it with the reference. All four `cmp` calls must print nothing.

Run this from the worktree under test, with `$REF` holding the reference renders and `$NEW` an empty scratch folder. Paths are explicit because the defaults point inside the worktree, which has no data.

```bash
D=/Users/a/simNBA
uv run python -m simnba.phase2 --report-only --outputs-dir $D/outputs/phase2 --report $NEW/phase2.md
uv run python -m simnba.phase3 --report-only --outputs-dir $D/outputs/phase3 --models-dir $D/models/phase3 --report $NEW/phase3.md
uv run python -m simnba.phase4 --report-only --outputs-dir $D/outputs/phase4 --models-dir $D/models/phase4 --phase3-outputs-dir $D/outputs/phase3 --report $NEW/phase4.md --svg $NEW/phase4_calibration.svg
for f in phase2.md phase3.md phase4.md phase4_calibration.svg; do cmp $REF/$f $NEW/$f; done
```

Add the matching Phase 5 command once `outputs/phase5` exists. It did not exist at review time.

## Findings covered

1. **A crash leaves new tables with old labels** (`phase3.py:2123-2170`, `phase4.py:1649-1691`)
   - **What this is:** `run_parts` runs several parts in a row. Each part overwrites its own tables. The summary file, which holds the seed, commit and counts, is written once at the very end.
   - **Problem:** If a later part fails, the earlier parts' new tables sit beside the old summary. I reproduced this with stubbed parts: `factors` finished, `rapm` raised, the table was new and the summary still named the old commit. `--report-only` would then print new numbers under old provenance.
   - **Fix:** Write the summary after each part finishes, using the existing `_write_json(summary_path, summary)`.
   - **If we skip it:** A report can name the wrong commit and seed. A finished part must also be rerun, and `factors` takes about 7 minutes.
   - **Task:** T1

2. **A new output folder silently drops most RAPM seasons** (`phase3.py:380-386`, `phase3.py:882-900`)
   - **What this is:** RAPM rates players from stints, which are stretches with the same ten players. Stints are cached per season. The count of games skipped when building them is stored in a different place: `stint_skipped.parquet` in the outputs folder.
   - **Problem:** With a new `--outputs-dir`, that count is missing. The cached season then looks incomplete and is left out of the fit. On the real cache, 18 of 19 seasons become "partial" and only 2007-08 is used. The run still exits normally.
   - **Fix:** In `run_rapm`, stop with a clear error when a cached season is partial and `stint_skipped.parquet` does not exist. The message should tell the user to pass `--rebuild-stints`. This needs no storage change.
   - **If we skip it:** Someone tests in a scratch folder and gets RAPM from one season without an error.
   - **Task:** T2

3. **The saved Phase 3 report is out of date** (`reports/generated/phase3.md`)
   - **What this is:** The report is generated from saved outputs and is not in git.
   - **Problem:** Commit `43081d4` added the line "Design axes: each team-season's own axes", and the report was not rendered again. The numbers are the same.
   - **Fix:** Run the Phase 3 `--report-only` command above with `--report /Users/a/simNBA/reports/generated/phase3.md`. No code change.
   - **If we skip it:** The report misses one disclosure, and the first byte comparison fails for a harmless reason.
   - **Task:** orchestrator step, no task

4. **The Phase 1 report prints one season's count for every season** (`report_phase1.py:393-403`)
   - **What this is:** The report explains why events cannot be sorted by clock time.
   - **Problem:** "296,891 rows share a (game, period, clock)" is typed into the code. It is right only for 2023-24. The real count for 2015-16 is 321,941.
   - **Fix:** Count the rows from the `pbp` frame the report already loads, and pass the count to `render_non_chronological`.
   - **If we skip it:** A report for any other season states a false number.
   - **Task:** T3

5. **Phase 2 notes contain typed-in facts** (`phase2.py:1074-1080`, `1091-1095`, `1114-1116`)
   - **What this is:** Method notes in a generated report.
   - **Problem:** "about a quarter of FGA", "1996-97…2023-24" and "17 in 2023-24" are fixed text. They stay the same if the data or the training seasons change. Part of this is already parked in the Phase 2 ledger as T20 m1 and m3.
   - **Fix:** Build the season range from the summary and the share from the saved table. Where no saved output holds the number, remove the number and keep the explanation.
   - **If we skip it:** The next refit can produce a report that contradicts its own tables.
   - **Task:** T4

6. **Three modules accept impossible seasons** (`store.py:25-36`, `coaches.py:41,90`, `report_phase1.py:57,766`)
   - **What this is:** Each has its own season pattern, although `config.season_start_year` already checks seasons properly.
   - **Problem:** "2023-99" passes all three patterns. `config.season_start_year` rejects it with a clear message.
   - **Fix:** Call `config.season_start_year` in all three, and keep "none" allowed in `store.py`. Change `config.py` to use `fullmatch` in place of `match`, so a trailing newline is also rejected.
   - **If we skip it:** A typing mistake builds nothing, or fails later with a confusing error.
   - **Task:** T5

7. **A failed coach download ends in a traceback** (`bref_coaches.py:414-419`)
   - **What this is:** The command that downloads coach pages, one season at a time.
   - **Problem:** Only the rate-limit error is caught. A 404, or a page without the coach table, raises `BrefError` and prints a Python traceback.
   - **Fix:** Catch `BrefError` after `BrefRateLimited`, print the season and the message, and return 1.
   - **If we skip it:** The user sees a stack trace where one line would do. No data is lost.
   - **Task:** T5

13. **The 3-point back-test is much longer than its logic** (`three_point.py:495-658`)
    - **What this is:** It pairs a player's seasons from different eras and checks the predictions.
    - **Problem:** Each of about 16 fields is copied three times: from row to dataclass, from dataclass to dict, and from dict to table. It takes about 160 lines.
    - **Fix:** Remove `_BacktestPair`. Build the pairs as one table, for example with a self-merge on `player_id` that keeps later seasons from another era. Compute the predictions on whole columns. Keep the loop only for the random draws.
    - **Careful:** Sort by `(player_id, season_s, season_t)` before drawing. Call `rng.beta` and then `rng.binomial` once per pair, as now. Otherwise the saved intervals change.
    - **If we skip it:** Adding one column means editing four places.
    - **Task:** T11

14. **The feature modules copy their input checks**
    - **What this is:** Small helpers that check season lists and run queries.
    - **Problem:** `_ratio` and `_query` are identical in `player_features.py:101,118` and `team_features.py:120,137`. `_validate` is identical in `exposure.py:53` and `games.py:27`. In `pbp_features.py:39` it lacks the empty check, so an empty season list passes there and raises an error elsewhere.
    - **Fix:** Make the `games.py` version public as `check_seasons` and import it in the other two. Import `_ratio` and `_query` from one public place.
    - **If we skip it:** The modules keep treating an empty list differently.
    - **Task:** T9

17. **`season_requests` is long for a list of requests** (`fetch/requests.py:38-158`)
    - **What this is:** It lists the API calls for each data tier.
    - **Problem:** It is 121 lines, mostly the same `_req(...)` call spread over eight lines.
    - **Fix:** Use a table of tier, endpoint, fixed parameters and varying parameter values, with one loop over it.
    - **Careful:** The cache file name is a hash of the endpoint and its parameters. If one parameter changes, the data is downloaded again. The test must prove that the request lists are equal before and after.
    - **If we skip it:** Nothing breaks. Adding an endpoint stays wordy.
    - **Task:** T15

18. **The Phase 1 report repeats two functions** (`report_phase1.py:376`, `406`, `132`)
    - **What this is:** Data-quality checks and a request planner.
    - **Problem:** `non_chronological_games` and `action_id_period_decreases` differ only in the column they sort by. `_plan` repeats the tier choice in `fetch/__main__.py:104`.
    - **Fix:** Merge the first two into one function with a column argument. Leave `_plan` unless T15 makes sharing it trivial.
    - **If we skip it:** About 15 extra lines.
    - **Task:** T3, as a separate commit

19. **Test setup is copied between files**
    - **What this is:** Helpers that find the real database and build fake clusters.
    - **Problem:** `_real_duckdb` exists in four files: `test_coaches.py:546`, `test_phase2.py:1387`, `test_roles.py:431` and `test_systems.py:605`. `planted_centers` exists in two: `test_phase2.py:74` and `test_systems.py:40`.
    - **Fix:** Move `_real_duckdb` to `tests/conftest.py` and `planted_centers` to `tests/synthetic.py`.
    - **If we skip it:** A change to how tests find the database needs four edits.
    - **Task:** T13

About 15 smaller items were left out, such as repeated type aliases, empty-table builders in `era_translate.py`, and two similar dicts in `clustering.select_model`.

## Tasks

### T1 — Save the run summary after each part
- **Files:** `src/simnba/phase3.py`, `src/simnba/phase4.py`, `tests/test_phase3.py`, `tests/test_phase4.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] When part 2 raises, the summary on disk holds part 1's new seed, commit and counts
  - [ ] The original exception still reaches the caller
  - [ ] A full successful run writes the same summary content as before, apart from timestamps and timings
- **Tests:** one new test per runner, with stubbed parts where the second raises
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — provenance of saved models
- **Note:** a crash inside a part can still leave that one part half-written. This task does not cover that.

### T2 — Stop when cached stints have no skipped-game record
- **Files:** `src/simnba/phase3.py`, `tests/test_phase3.py`
- **Shared resources:** none
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] Cached stints that look partial, with no `stint_skipped.parquet`, raise an error naming the seasons and `--rebuild-stints`
  - [ ] With the record present, behaviour is unchanged
  - [ ] With `--rebuild-stints`, a new outputs folder works
  - [ ] A season that is partial because rotation data is missing is still reported as partial
- **Tests:** one test per criterion, on small synthetic stints
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — decides which seasons enter a fit

### T3 — Compute the shared-clock count and merge the order checks
- **Files:** `src/simnba/report_phase1.py`, `tests/test_report_phase1.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] The sentence shows the count from the loaded play-by-play frame
  - [ ] The report for 2023-24 still says 296,891
  - [ ] `--season 2023-99` gives a clean usage error through `config.season_start_year`
  - [ ] One function with a column argument replaces the two order checks (separate commit)
- **Tests:** a small frame with a known number of shared-clock rows; a bad-season test
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer-routine`

### T4 — Remove typed-in facts from the Phase 2 report
- **Files:** `src/simnba/phase2.py`, `tests/test_phase2.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] The season range in the coefficient note comes from the summary
  - [ ] The (0,0) shot share comes from the saved table, or the number is gone
  - [ ] "17 in 2023-24" is computed from saved outputs, or the number is gone
  - [ ] Only these sentences change in the rendered report
- **Tests:** render with changed seasons and shares, and check that the text follows
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer-routine`

### T5 — Use one season check and report coach download errors cleanly
- **Files:** `src/simnba/config.py`, `src/simnba/store.py`, `src/simnba/coaches.py`, `src/simnba/bref_coaches.py`, `tests/test_config.py`, `tests/test_store.py`, `tests/test_coaches.py`, `tests/test_bref_coaches.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `store` and `coaches` reject "2023-99"; `store` still accepts "none"
  - [ ] `season_start_year("2023-24\n")` raises `ValueError`
  - [ ] A `BrefError` in the coach command prints one line and returns 1, with no traceback
  - [ ] `load_coach_changes` still lists every bad row in one error, so it must collect the `ValueError`, not let it escape
  - [ ] The rate-limit message is unchanged
- **Tests:** one test per criterion, with no network calls
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer-routine`

### T9 — Share season checks and query helpers between feature modules
- **Files:** `src/simnba/games.py`, `src/simnba/exposure.py`, `src/simnba/pbp_features.py`, `src/simnba/player_features.py`, `src/simnba/team_features.py`, `tests/test_games.py`, `tests/test_pbp_features.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `check_seasons`, `ratio` and `query` are each defined once
  - [ ] `pbp_features` raises `ValueError` for an empty season list (separate commit, test first)
  - [ ] Real-database tests for these modules pass with `SIMNBA_DUCKDB` set
- **Tests:** empty and malformed season lists
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer-routine`

### T11 — Shorten the 3-point back-test
- **Files:** `src/simnba/three_point.py`, `tests/test_three_point.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `_BacktestPair` is gone
  - [ ] Output equals the old function exactly on a fixed synthetic input (`assert_frame_equal(check_exact=True)`), including `lo` and `hi`
  - [ ] Every current `ValueError` and the empty result are unchanged
- **Tests:** first save the old function's output on a small synthetic input as expected values, then refactor
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — random draw order and held-out pairs

### T13 — Share test setup
- **Files:** `tests/conftest.py`, `tests/synthetic.py`, `tests/test_coaches.py`, `tests/test_phase2.py`, `tests/test_roles.py`, `tests/test_systems.py`
- **Shared resources:** none
- **Depends on:** T4, T5
- **Acceptance criteria:**
  - [ ] `_real_duckdb` and `planted_centers` are each defined once
  - [ ] The passed and skipped counts are the same before and after, with and without `SIMNBA_DUCKDB`
- **Tests:** the full suite, run both ways
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer-routine`

### T15 — Build season requests from a table
- **Files:** `src/simnba/fetch/requests.py`, `tests/test_fetch.py`, `tests/fixtures/season_requests_2023-24.json`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] For every season tier, the request list is equal to the old one, in the same order
  - [ ] `python -m simnba.fetch` with its dry-run flag shows 0 to fetch for a fully cached season
  - [ ] No live request is made
- **Tests:** first save the old request lists for one season as expected values, then refactor
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — cache keys

## Dependency analysis
- T2 → T1 (sequential, same files): both edit `phase3.py` and `test_phase3.py`
- T13 → T4, T5 (sequential): T13 moves helpers in test files those tasks edit
- T9, T11, T15: independent of all others (disjoint files, no shared resource); wave 2 only because of the width cap

## Execution waves
| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Save the run summary after each part, T3 Compute the shared-clock count and merge the order checks, T4 Remove typed-in facts from the Phase 2 report, T5 Use one season check and report coach download errors cleanly | — |
| 2 | T9 Share season checks and query helpers between feature modules, T11 Shorten the 3-point back-test, T15 Build season requests from a table | W1 |
| 3 | T2 Stop when cached stints have no skipped-game record, T13 Share test setup | W2 |

## Risks and open questions
- `feat/simnba-p5` keeps moving. Its remaining work adds only `phase5.py`, `test_phase5.py`, plans and ledgers, so the
  later merge should be clean. `phase5.py` imports from `phase2`, `phase3`, `phase4` and `three_point`; no task here
  renames or removes a name it imports.

## Verification plan
```
SIMNBA_DUCKDB=/Users/a/simNBA/data/simnba.duckdb uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
```
plus the refactor gate.
