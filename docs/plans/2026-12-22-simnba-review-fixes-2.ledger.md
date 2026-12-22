# Ledger: simNBA review fixes, part 2

Plan: `docs/plans/2026-12-22-simnba-review-fixes-2.md`. Part 1: `2026-12-22-simnba-review-fixes.ledger.md`.

Phase 5 closed: its ledger ends with "reported to user on 2026-12-22" (cc2a752); the user confirmed in chat on 2026-12-22 ("phase 5 is done now").
Step: `main` created at cc2a752 (local only, not pushed); the main folder switched from feat/simnba-p2 to main, then to feat/simnba-fixes-2; the three Haiku edits kept byte-identical and committed first (23b6de8).
Decision: the main folder stays on feat/simnba-fixes-2, not on main. Why: main does not have the Haiku edits until this branch is merged, so on main the implementer agent would fall back to Sonnet. Cost if wrong: one `git switch main`.
Merge: feat/simnba-fixes (part 1) into feat/simnba-fixes-2 (d8b2b02), no conflicts; gate green: 1561 passed, 1 skipped with DB; ruff, format, mypy clean; Phase 2-5 reports byte-identical to the reference (Phase 5 added to the gate; its reference equals reports/generated/phase5.md).
Decision: T7 split into T7a (formatting) and T7b (files, timing, provenance), as its note in changes.md allows above 300 lines. Cost if wrong: one more review.
Decision: small leftovers of part 1 go to the task that already edits the file: phase3's own season pattern to T6, the wrong comment in run_rapm and its docstring to T14. Cost if wrong: two small commits to revert.
Notice: a Phase 6 session opened worktree simNBA-worktrees/p6 (branch feat/simnba-p6 at cc2a752, only docs/plans/p6-design so far). It was told by message which names move or go; no shared source file is being edited there yet. Check p6 again before each wave.
Wave 1: dispatched T6, T11, T16 (implementer, worktrees simNBA-worktrees/fx2-t<ID>, branches from 901c170)
Task T16: implementer report accepted (branch feat/simnba-fixes-2-t16, commit 76e2fd2; 60 flags checked against --help; suite 1559 passed, 3 skipped with DB, the 2 extra skips need data files a worktree lacks; gate OK); review pending. The 274 KB DuckDB file is as designed (views only).
Task T16: review 1 (reviewer-routine) changes required: the run order used one season although Phases 2-5 need 1979-80 to 2025-26 (Important), six Minor wording and table gaps, one of them from the planner's own note (SIMNBA_DUCKDB). Fix round 1 sent to the same implementer.
Task T6: implementer report accepted (branch feat/simnba-fixes-2-t6, commits 6fb0c5d, c772b26, dbac2e1; red then green; suite 1579 passed, 3 skipped with DB; gate OK); review dispatched (reviewer)
Decision: T6 also edits tests/test_phase2.py (one assertion on TRAIN_SEASONS), which the plan's file list missed; no wave-mate owns that file. Cost if wrong: none.
Task T11: implementer report accepted (branch feat/simnba-fixes-2-t11, commits 01db67c golden on unchanged code, 67551cc refactor; identical output on 5 random 300-player cases and 3 error cases; suite 1567 passed, 3 skipped with DB; gate OK); the module is 14 lines longer, not shorter; review dispatched (reviewer)
Task T16: fix round 1 report accepted (commit 2115e3f, all seven findings); scoped re-review dispatched (same reviewer)
Task T16: complete (branch feat/simnba-fixes-2-t16, commits 76e2fd2..d01f51b, re-review approved; its one Minor fixed by the orchestrator with the reviewer's wording)
Task T11: review 1 (reviewer) changes required: production code identical to the old function on the 5,781 real pairs at 4,000 draws and equal to the saved three_units.parquet; Important: the golden test does not catch removal of the equal-intercept rule; Minor: second sort is a no-op, _raise_first_bad_pair is mostly needless. Fix round 1 sent to the same implementer.
Task T6: review approved first pass (reviewer); guards probed for 1979-80 to 2034-35, identical to before, and all three follow a moved config.HELDOUT_SEASONS. Five Minors; four cheap ones (guard test, TARGETS, import test forms, stale docstrings) plus era_data.ERA_LAST (same hazard as finding 8) sent back before the merge.
Decision: factor_validation.py's literal defaults "2023-24" and ("2024-25", "2025-26") go to T10, which owns that file. Cost if wrong: one small commit to revert.
Parked (Minor): T6 m5 phase5.py:624 prints "1.96 SE" as text beside bounds computed from TIE_Z.
Task T11: fix round 1 report accepted (commits d4610b8, 60fda7c; module 822 lines, was 827; guard mutation now caught; suite 1567 passed, 3 skipped; gate OK); scoped re-review dispatched (same reviewer)
Task T11: complete (branch feat/simnba-fixes-2-t11, commits 01db67c..60fda7c, re-review approved; identical on the 5,781 real pairs at 4,000 draws; 9 of 9 mutations caught)
Parked (Minor): T11 a stale comment in test_backtest_units_reports_first_bad_player_in_order; duplicate labels in the league series now raise even when unused (not reachable with real data)
Task T6: fix round report accepted (commits 33ac200, abb3c36; three bite proofs; suite 1583 passed, 3 skipped; gate OK); scoped re-review dispatched
Task T6: complete (branch feat/simnba-fixes-2-t6, commits 6fb0c5d..abb3c36, scoped re-review approved, no findings left)
Merge: T6 e3974f8, T11 bd6ffa0, T16 80f3330 into feat/simnba-fixes-2 (no conflicts)
Wave 1: merged into feat/simnba-fixes-2 (80f3330), integration gate green (1593 passed, 1 skipped with DB; ruff, format, mypy clean; Phase 2-5 reports byte-identical; a full Phase 5 fit into a scratch folder equals the saved 26 output and model files); worktrees and task branches t6, t11, t16 removed (-d)
Wave 2: dispatched T7a, T12 (implementer, worktrees simNBA-worktrees/fx2-t<ID>)
Task T7a: implementer report accepted (branch feat/simnba-fixes-2-t7a, commits fb67a61, 7653b8f; suite 1601 passed, 3 skipped with DB; gate OK; Phase 1 report identical except its Generated: timestamp); review dispatched (reviewer)
Task T7a: complete (branch feat/simnba-fixes-2-t7a, commits fb67a61..7653b8f, review approved first pass (reviewer): old and new syntax trees equal in all six files after undoing the renames and writing the old defaults out)
Parked (Minor): T7a no unit test pins the decimals of six interval calls in phase3 and phase4; the report gate does, but the gate script is not in the repo
Task T12: implementer report accepted (branch feat/simnba-fixes-2-t12, commits 448a959..8b9aecc; 4 of 4 mutations caught; suite 1593 passed, 3 skipped with DB; gate OK); review dispatched (reviewer)
Task T12: review 1 (reviewer) changes required: the per-row unseen count of _side_prediction lost its test (Important). Everything else is covered, and 7 mutations the old tests missed are now caught.
Decision: drop that count instead of testing it. Why: no run reads it once predict_offence is gone, and the reviewer showed the validation table and predictions stay byte-identical. Cost if wrong: three lines to restore.
Task T12: fix round 1 report accepted (commit 7a53ccd; predictions and validation table byte-identical to 259321a; suite 1593 passed, 3 skipped; gate OK); scoped re-review dispatched
Task T12: complete (branch feat/simnba-fixes-2-t12, commits 448a959..7a53ccd, re-review approved, no findings left)
Incident: two wait loops of the T12 reviewer matched each other and never ended; the orchestrator stopped those two processes (started by this session). No result affected.
Merge: T7a 386cd47, T12 f84c013 into feat/simnba-fixes-2 (no conflicts)
Wave 2: merged into feat/simnba-fixes-2 (f84c013), integration gate green (1605 passed, 1 skipped with DB; ruff, format, mypy clean; Phase 2-5 reports byte-identical; Phase 5 refit identical, 26 files); worktrees and task branches t7a, t12 removed (-d)
Wave 3: dispatched T7b (implementer, worktree simNBA-worktrees/fx2-t7b)
Task T7b: implementer report accepted (branch feat/simnba-fixes-2-t7b, commits 91dc9e6, 940a7ab, de2d8e8, 1c9f639; coefficient step red then green; suite 1621 passed, 3 skipped with DB; gate OK); review dispatched (reviewer)
Task T7b: review approved first pass (reviewer): old and new syntax trees differ only in the two intended behaviour changes; the saved coefficient reads the same (0.3790851139153653). Three Minors, all missing tests; sent back as one test-only commit before the merge.
Note: load_possession_coef now also rejects a numeric string or a boolean in phase3 and phase4 (before: silently converted). Intended by the plan.
Task T7b: complete (branch feat/simnba-fixes-2-t7b, commits 91dc9e6..94bd4e6, review approved; the three Minors closed by 94bd4e6, tests only, read by the orchestrator, 7 of 7 source breaks caught)
Merge: T7b efac383 into feat/simnba-fixes-2 (no conflicts)
Wave 3: merged into feat/simnba-fixes-2 (efac383), integration gate green (1626 passed, 1 skipped with DB; ruff, format, mypy clean; Phase 2-5 reports byte-identical; Phase 5 refit identical, 26 files); worktree and task branch t7b removed (-d)
Wave 4: dispatched T8 (implementer, worktree simNBA-worktrees/fx2-t8)
Task T8: implementer report accepted (branch feat/simnba-fixes-2-t8, commits df4b27c, 3ed1c57, a8e644a; behaviour change red then green in its own commit; 54-row grid against the old copies, only the allowed difference; suite 1660 passed, 3 skipped with DB; gate OK); review dispatched (reviewer)
Task T8: review approved first pass (reviewer): 996 inputs per old copy and every renderer side by side, only the allowed difference (zero difference without a usable SE now ties); 14 of 15 breaks caught. Two Minors (no test for phase5._counts; local names that shadow the new imports) sent back before the merge.
Parked (follow-up, outside this work): private imports between modules that are no statistics helper and no phase module: era_segments uses systems._parallel_analysis, benchmarks uses system_factors._axis_table
Task T8: complete (branch feat/simnba-fixes-2-t8, commits df4b27c..bc317bc, review approved; the two Minors closed by 443b009 and bc317bc, read by the orchestrator)
Merge: T8 f3543c7 into feat/simnba-fixes-2 (no conflicts)
Wave 4: merged into feat/simnba-fixes-2 (f3543c7), integration gate green (1663 passed, 1 skipped with DB; ruff, format, mypy clean; Phase 2-5 reports byte-identical; Phase 5 refit identical, 26 files); worktree and task branch t8 removed (-d)
Wave 5: dispatched T10, T14 (implementer, worktrees simNBA-worktrees/fx2-t<ID>)
Task T10: implementer report accepted (branch feat/simnba-fixes-2-t10, commits d26bcf0, 2336dfb, fac3a9f; signatures and all alpha, delta, age2, beta values equal to the old code on the synthetic fixtures; suite 1664 passed, 3 skipped with DB; gate OK); review dispatched (reviewer)
Task T14: implementer report accepted (branch feat/simnba-fixes-2-t14, commits 2ad4e34 golden on unchanged code, 431dfeb refactor, 14df7af text; old and new output files byte-identical on a synthetic world; suite 1663 passed, 3 skipped with DB; gate OK); review dispatched (reviewer)
Task T10: complete (branch feat/simnba-fixes-2-t10, commits d26bcf0..53c3c51, review approved first pass (reviewer); a real stl fit gives exactly the old readers, movers, table and units, and the saved lambda; three Minors in the test file fixed by the orchestrator, the fourth (identity checks on shared methods) kept on purpose)
Task T14: review 1 (reviewer) changes required: code correct, and on real stints (2022-23 to 2024-25, B=100) old and new files are identical and the season files equal the saved ones; Important: the golden test pins 6 of 16 JSON keys. Two Minors (timer coverage untested, wording). Fix round 1 sent to the same implementer.
Task T14: fix round 1 report accepted (commits ef56fdd tests, 10b2605 wording; 4 of 4 mutations caught; new tests pass on the pre-refactor source; gate OK); scoped re-review dispatched
Task T14: complete (branch feat/simnba-fixes-2-t14, commits 2ad4e34..54ecac8, re-review approved; its one wording nit fixed by the orchestrator)
Merge: T10 f26d534, T14 57f54c8 into feat/simnba-fixes-2 (no conflicts)
Wave 5: merged into feat/simnba-fixes-2 (57f54c8), integration gate green (1668 passed, 1 skipped with DB; ruff, format, mypy clean; Phase 2-5 reports byte-identical; Phase 5 refit identical, 26 files); worktrees and task branches t10, t14 removed (-d)
Step 4: final whole-branch review dispatched (reviewer), range main..57f54c8
Step 4: final whole-branch review approved (reviewer, main..57f54c8): all 19 findings of changes.md fixed, no Critical or Important, 7 Minors. Minor 1 (stats_util docstring) and Minor 7 (README: generated reports are not in git) fixed by the orchestrator.
Correction: changes.md estimated about 350 fewer lines in src; the real change is +1347 / -1314, so 33 more. The copies are gone, but docstrings, checks and error texts were added.
Parked (follow-up): phase2.verdict has no tie band, so phase2.md says "beats" at 1.8 SE where the Phase 3-5 rule says "ties"; fixed season text at phase5.py:1744 and phase4.py:1416; era_data._ratio is a third copy of games.ratio; three_point.IntArray is unused (all older than this work).
Check: a scratch merge with feat/simnba-p6 and feat/simnba-p6-t4 has no conflict but 5 mypy errors (names now only re-imported by phase2 and phase3); the Phase 6 session was told the new import places.
Check: real Phase 3 (all parts) and Phase 4 (all parts) fits with 57f54c8 into a scratch folder, 85 files compared with the saved ones. Equal except: (1) the 22 factor models and the factors summary carry the key axis_source, which main already writes (43081d4) and the saved run predates; all other values are equal; (2) benchmark_teams net_se and net_z differ in the last digit (relative 1e-15 or less). The code of main differs from itself in the same way from run to run, so it is not from this work.
Parked (follow-up): benchmark net_se is not bit-for-bit repeatable between runs (summation order); no printed number changes.
Phase review-fixes-2: reported to user on 2026-12-22; waiting for approval (merge into main)
Approved: the user approved the merge into local main in chat on 2026-12-22 ("Merge into main"); not pushed
