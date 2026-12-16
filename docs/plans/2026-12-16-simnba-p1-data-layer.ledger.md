# Ledger — simnba-p1-data-layer

Plan: docs/plans/2026-12-16-simnba-p1-data-layer.md
Approved: 2026-12-16 (user: "all approved, go to phase 1")

Decision: bootstrap done by the orchestrator (git init, .claude/ copy, uv project, deps, conftest, fixtures, coach CSV) — touches enforcement files and deps, which no implementer may touch — cost if wrong: low, all reviewed in the final review
Decision: "earliest 1980" read as the 1979-80 season (first 3-point season) — cost if wrong: one config constant
Decision: "start at 07-08 for the backfill" read as the PBP/rotation backfill; season-level tiers still start at their first available season — cost if wrong: config constant, ~600 cheap requests
Decision: tests/fixtures/raw/ (62 trimmed real responses, 332 KB, 5 rows per set) committed to git as test fixtures, unlike the gitignored data/raw/ cache — needed for worktree tests; user can veto — cost if wrong: remove from git history
Decision: coach_changes.csv covers 2007-08 → 2024-25 from Claude's recall, flagged unverified; 1996-97 → 2006-07 and 2025-26 not covered — cost if wrong: misplaced segment boundaries
Decision: Phase 1 plan treated as approved by "go to phase 1" — cost if wrong: user wanted to review the plan first
Decision: commits go to feat/simnba-p1 from the start; main has no commits until the user merges a phase
Task bootstrap: committed 517c26b on feat/simnba-p1
Decision: I6 head_coaches gains a `season` argument (roster SEASON column is a start year, e.g. "2023") — plan updated before dispatch — cost if wrong: none
Wave 1: dispatched T1, T2, T5 (parallel, worktrees; general-purpose agents on sonnet with the implementer brief, since project agent files load only at session start)
Task T1: report received (branch feat/simnba-p1-t1, commits 517c26b..fb5b55b, 20 tests); review dispatched (reviewer, opus)
Task T5: report received (branch feat/simnba-p1-t5, commits 517c26b..d2979b5, 18 tests); review dispatched (reviewer-routine, sonnet)
Task T5: review approved (reviewer-routine) — 3 parked
Parked (Minor): T5 coaches.py loader — missing CSV column raises KeyError, not CoachDataError
Parked (Minor): T5 coaches.py — two changes on the same date for one team are not flagged by check_coach_changes
Parked (Minor): T5 tests — loader line-number text and same-date ties not asserted
Note: T5 segment dates are datetime64 (T6 brief must say so)
Task T2: report received (branch feat/simnba-p1-t2, commits 517c26b..c473749, 192 tests); review dispatched (reviewer, opus)
Decision: table_name uses a plain lowercase slug, not snake() — the plan's own examples (hometeam, catchshoot) require it — cost if wrong: table renames before any data exists
Task T1: review 1 changes required — I1 iter_envelopes scans whole cache; fix round 1 sent to same implementer
Ruling: T1 spacing = gap from END of previous attempt (matches PossessionMaxxing's tested 1.5 s, which the user approved) — accepted reviewer's flag
Ruling: T1 M2 (server error payload logged as empty) promoted to must-fix — would hide throttling during the backfill
Ruling: T1 M1 (no retry on TypeError), M3 (corrupt cache file → clear error, fsync), T-a, T-b, M5 → fix; M4 (orphan tmp files) → parked
Parked (Minor): T1 nba_client.py — orphaned tmp files after SIGKILL are never cleaned (harmless, never read)
Task T1: fix round 1 committed fe737ed (40 tests); scoped re-review dispatched (same opus reviewer)
Task T2: review 1 changes required — I1 schedule dup overwrite, I2 empty schedule raises; fix round 1 sent with M1,M2,M3,M5,M6,M7
Ruling: T2 M4 (REQUIRED loose for player variants; validate can't see params) — parked, fails loudly at join time — revisit in Phase 2
Parked (Minor): T2 schema.py REQUIRED does not require player_id for player variants of LeagueGameLog/Synergy/PtStats
Task T1: cross-review (T2 reviewer) found is_empty_response treats dict resultSets (shot locations) as empty → fix round 2 sent to same implementer (2nd failed review for T1)
Task T1: scoped re-review of fe737ed approved; N1 (TypeError fast-fail misfires on malformed server response) added to fix round 2
Parked (Minor): T1 N2 — for classic endpoints a server {"message"} payload surfaces as KeyError('resultSet') in the fetch log, not the server text (still retried and marked failed)
Task T1: fix round 2 committed 689f488 (106 tests; dict resultSets fix + N1 signature bind); scoped re-review dispatched
Task T1: complete (branch feat/simnba-p1-t1, commits 517c26b..689f488, review approved after 2 fix rounds, 3 parked)
Parked (Minor): T1 R1 — inspect.signature ValueError on uninspectable callables escapes unlogged (cannot happen with nba_api classes)
Parked (Minor): T1 — {"resultSets": null} from a tolerant parser logs as "empty" rather than "failed" (never cached)
Wave 1: merged T1 into feat/simnba-p1 (e75f472); T2 in fix round, T5 approved awaiting merge order
