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
Task T15: implementer report accepted (branch feat/simnba-fixes-t15, commits 42db43e golden on old code, a95464d refactor; suite 1400 passed, 3 skipped with DB; gate OK; 5 mutations caught); review pending
Decision: T15's "0 to fetch for a fully cached season" is met in substance. The dry run shows 4 to fetch for 2023-24: four defensive player Synergy requests that the API answered empty on 2026-12-16 (in the fetch log), and empty responses are never cached. The request list is identical before and after. — Cost if wrong: none for T15.
Decision: T15 kept although requests.py grew by 11 lines: the loop is short and a new endpoint is now one row. — Cost if wrong: a revert of one commit.
Decision: suite runner back to 3 shards; with 4 it took 205 s at load 16 (other sessions running). — Cost if wrong: none.
User request 2026-12-22: keep a ledger of what is done and what is untouched: /Users/a/simNBA/changes.ledger.md (untracked, beside changes.md).
Task T9: implementer report accepted (branch feat/simnba-fixes-t9, commits c87f44b refactor, 4ca8970 empty list; red then green; suite 1408 passed, 3 skipped with DB; gate OK; no src caller passes an empty list); review pending
Task T11: implementer report accepted (branch feat/simnba-fixes-t11, commits cdc5325 golden on old code, f93c1ae refactor; old and new output identical on 8 random 300-player cases; 15 mutations caught; suite 1409 passed, 3 skipped with DB; gate OK). The function lost its dataclass and copy chain but is not much shorter (164 to 159 lines). translate_pct now also takes per-row intercepts.
Wave 2: reviews dispatched (T9 reviewer-routine; T11, T15 reviewer)
Task T15: review approved first pass (reviewer): 1,678 requests over 174 tier-seasons equal in order, params, types and cache path; 570 error cases equal; 6/6 mutations caught. Two comments are wrong (Minor 1 came from the planner's note: param order is NOT part of the cache key, RequestKey sorts). Comment-only fix sent to the implementer.
Risk: Phase 5 opened an interval-fix amendment (its ledger, 2026-12-22) that may edit three_point.py, which T11 rewrites. Check its plan before merging T11.
Task T9: complete (branch feat/simnba-fixes-t9, commits c87f44b..4ca8970, review approved first pass (reviewer-routine); 4/4 mutations caught; no src caller can pass an empty season list)
Parked (Minor): T9 team_features.py:142 fit_possession_coef still spells out the season check; era_data.py keeps its own _ratio and empty check
Task T15: complete (branch feat/simnba-fixes-t15, commits 42db43e..ca8543f; the last commit changes comments only, diff read by the orchestrator)
Task T11: review approved first pass (reviewer): identical output on the 5,781 real held-out pairs (check_exact) and 12/12 mutations caught; NOT merged
Decision: T11 is held on branch feat/simnba-fixes-t11 (f93c1ae). Phase 5 T8 ("Intervals that widen with era distance", dispatched 2026-12-22) edits three_point.py and its tests, so T11 now breaks this plan's rule of touching no file Phase 5 is changing. After Phase 5 closes: re-apply the refactor on the new code, take the golden output from that code, review again. — Cost if wrong: T11 is partly redone; merging it now would cost a hand-made conflict in back-test code instead.
Parked (Minor): T11 M1 reindex runs for all pairs (needs a unique league index), M2 error order with two corrupt rows, M3 test that only checks the dataclass is gone, M4 5 lines shorter only
Merge: T9 81a48f1, T15 70f8e5b into feat/simnba-fixes (no conflicts)
Wave 2: merged into feat/simnba-fixes (70f8e5b), integration gate green (1410 passed, 3 skipped with DB; ruff, format, mypy clean; refactor gate OK); worktrees t9, t11, t15 removed, branches t9 and t15 deleted (-d), branch t11 kept
Wave 3: dispatched T2, T13 (implementer, worktrees simNBA-worktrees/fx-t<ID>, branches from 70f8e5b)
Task T2: implementer report accepted (branch feat/simnba-fixes-t2, commit ae29c6d; red 1 failed then green; 5 mutations caught; suite 1415 passed, 3 skipped with DB; gate OK). One old test encoded the bug (partial cache without a skip record expected "partial"); it now writes the record first, its assertions are unchanged; review pending
Task T13: implementer report accepted (branch feat/simnba-fixes-t13, commit 514be2e; counts equal before and after: 1410 passed / 3 skipped with DB, 1389 / 24 without; gate OK)
Wave 3: reviews dispatched (T2 reviewer; T13 reviewer-routine)
Task T13: complete (branch feat/simnba-fixes-t13, commit 514be2e, review approved first pass (reviewer-routine), no findings; copies compared by AST, skips equal in 4 database settings)
Task T2: complete (branch feat/simnba-fixes-t2, commit ae29c6d, review approved first pass (reviewer); 7/7 mutations caught; on the real cache the error cannot fire with the default outputs folder, and without the record 18 of 19 seasons would raise). The changed old test was ruled legitimate.
Parked (Minor): T2 m1 test_phase3.py:1023 rebuild test ends as "pending data", so it does not really rebuild; m2 _with_processed repeats rapm_cli; m3 stint path built in three places; m4 run_rapm docstring lacks the ValueError
Follow-ups (not started): F1 a skip record that exists but has no row for a cached partial season still drops that season silently; the root fix stores the skipped count beside the stints (storage change, needs approval). F2 Phase 4 does not check the coverage of held-out stints. F3 the new error comes only after the factor and usage fits when all parts run. F4 --rebuild-stints from a scratch outputs folder overwrites the shared cache in data/processed (existing behaviour, but the new message points to it).
Merge: T2 ba7e323, T13 6800421 into feat/simnba-fixes (no conflicts)
Wave 3: merged into feat/simnba-fixes (6800421), integration gate green (1415 passed, 3 skipped with DB; ruff, format, mypy clean; refactor gate OK); worktrees and task branches removed (-d); trial merge with feat/simnba-p5 (git merge-tree) has no conflict
Step 4: final whole-branch review dispatched (reviewer, opus; base fef63e9)
Step 4: final whole-branch review approved (reviewer, opus): no Critical or Important findings; T1 and T2 checked together end to end; Phase 5 code (feat/simnba-p5 and -t8) runs on this branch (69 and 72 tests passed, mypy clean)
Parked (Minor): final m1 phase3.py:950 comment "raised before any write" is wrong for the shared stint cache (written inside the loop; --rebuild-stints repairs it); fix with the next phase3.py task. m4 phase3.py:127 fourth season pattern (for T6). m5 six test files build the database path inline. m2, m3, m6 (plan path, T11 status, uncommitted ledger lines) fixed here.
Review fixes part 1: reported to user on 2026-12-22; waiting for the Phase 5 close (T6-T8, T10-T12, T14, T16, main branch, Haiku edits, scratch folders)
