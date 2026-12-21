# Ledger — simNBA review fixes, part 1

Plan: docs/plans/2026-12-22-simnba-review-fixes.md
Approved: 2026-12-22 (user: "start executing what can be executed from the changes.md file")

Decision: only the tasks that touch no file Phase 5 is still changing run now (T1-T5, T9, T11, T13, T15). T6-T8, T10, T12, T14 and T16 wait for the Phase 5 close. — `changes.md` says to wait for Phase 5; its stated reason is that T6-T8 edit `phase5.py`, and the user asked for what can run now. — Cost if wrong: one extra merge between two branches with disjoint source files.
Decision: feature branch `feat/simnba-fixes` is cut from feat/simnba-p5 at fef63e9, not from `main`, which does not exist yet. — Cost if wrong: a rebase or merge at the Phase 5 close.
Decision: worktrees are made by hand (`simNBA-worktrees/fx-t<ID>`), not with native isolation, because native worktrees would start from the main folder's branch (feat/simnba-p2). — Cost if wrong: none.
Decision: `ratio`, `query` and `check_seasons` (T9) live in `games.py`. `era_data._ratio` stays; it is outside T9's files. — Cost if wrong: one more small move later.
Decision: T15 adds the golden file tests/fixtures/season_requests_2023-24.json (not in `changes.md`). — Cost if wrong: one extra fixture.
Finding 3: reports/generated/phase3.md re-rendered with --report-only from fef63e9; the diff was exactly the one missing line ("Design axes: ...").
Reference renders for the refactor gate saved from fef63e9; phase2.md, phase4.md and the SVG are byte-identical to the saved reports.
Checked: 2023-24 has 296,891 play-by-play rows that share a (game, period, clock), so T3's reference number is right.
Baseline (fef63e9, with DB): 1377 passed, 3 skipped, 200 s
Decision: the full suite runs through a scratch runner that splits the test files into 3 parallel pytest processes, one suite at a time across agents (8 GB RAM, Phase 5 session also running). Every test still runs. — Cost if wrong: an order-dependent test could behave differently; pass counts are compared with the baseline.
Wave 1: dispatched T1, T3, T4, T5 (implementer, worktrees simNBA-worktrees/fx-t<ID>, branches from 9e43f6a)
Task T1: implementer report accepted (branch feat/simnba-fixes-t1, commit d0d1b39; red 1 failed per runner, then green; suite 1383 passed, 3 skipped with DB; gate OK; ruff, format, mypy clean); review pending
Task T3: implementer report accepted (branch feat/simnba-fixes-t3, commits cbafe02, 345ecb9; red 3 failed then green; real 2023-24 count 296,891; suite 1380 passed, 3 skipped with DB; gate OK; ruff, format, mypy clean); review pending
Task T5: implementer report accepted (branch feat/simnba-fixes-t5, commits c881ef2, a57410b; red 6 failed then green; suite 1384 passed, 3 skipped with DB; gate OK; ruff, format, mypy clean). It also catches the ValueError that parse_coaches raises for a cached page without the coach table; review pending
Task T4: implementer report accepted (branch feat/simnba-fixes-t4, commit c284b06; red 5 failed then green; suite 1381 passed, 3 skipped with DB; render differs from the reference in the two intended sentences only; ruff, format, mypy clean)
Wave 1: reviews dispatched (T1 reviewer; T3, T4, T5 reviewer-routine)
Task T3: review 1 changes required (reviewer-routine; code correct, two test gaps: build_report's count wiring untested, count test does not exercise game_id/period). Fix round 1 sent to the same implementer (I1, I2, M2, M3). Its Minor 1 (config fullmatch) is T5's work.
Task T5: complete (branch feat/simnba-fixes-t5, commits c881ef2..a57410b, review approved first pass (reviewer-routine); 6/7 mutations caught; all 374 real raw season folders still accepted)
Parked (Minor): T5 M1 test_bref_coaches.py:536 rate-limit wording not pinned by a test; M2 a ValueError from a parser bug prints one line without a traceback; M3 (older) nba_client.py:85 a corrupt cache file raises NbaApiError, the parent of BrefError, so the coach command still shows a traceback for it
Task T1: complete (branch feat/simnba-fixes-t1, commit d0d1b39, review approved first pass (reviewer); old and new run_parts compared over 28 stubbed runs: same summary content on success)
Parked (Minor): T1 M1 phase4 summary["gate"] is one label per run, so after a crash the summary can show a newer gate than two of its parts (metadata only; a successful --parts subset run already did this); possible follow-up: store the gate per part. M2 middle write covered by older tests only. M3 stub helpers near-copied between test_phase3.py and test_phase4.py
Task T4: complete (branch feat/simnba-fixes-t4, commit c284b06, review approved first pass (reviewer-routine); red run, suite exit 0 and skills line confirmed in the implementer's report)
Parked (Minor): T4 season sort before the tie rule is untested; stray blank line phase2.py:1089
Task T3: fix round 1 report accepted (commit fc8b611, tests only; 4 mutations now fail; suite 1381 passed, 3 skipped with DB); scoped re-review dispatched (same reviewer)
Task T3: complete (branch feat/simnba-fixes-t3, commits cbafe02..fc8b611, review approved after 1 fix round (reviewer-routine); 5/5 mutations caught)
Merge: T1 2d73ad4, T3 da5b683, T4 69e3740, T5 2180fd0 into feat/simnba-fixes (no conflicts)
Wave 1: merged into feat/simnba-fixes (2180fd0), integration gate green (1398 passed, 3 skipped with DB; ruff, format, mypy clean; only the two T4 sentences differ from the reference renders); worktrees removed, task branches deleted (-d)
Decision: the refactor gate's phase2.md reference is now the render at 2180fd0. reports/generated/phase2.md in the main folder keeps the old two sentences until this branch is merged and the report is re-rendered. — Cost if wrong: none, the report is regenerated.
Wave 2: dispatched T9, T11, T15 (implementer, worktrees simNBA-worktrees/fx-t<ID>)
