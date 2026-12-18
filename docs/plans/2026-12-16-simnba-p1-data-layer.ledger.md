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
Task T2: fix round 1 committed 2cd680c (242 tests); scoped re-review dispatched; M2 deviation (skipped-columns check) noted
Task T2: complete (branch feat/simnba-p1-t2, commits 517c26b..2cd680c, review approved after 1 fix round, 3 parked)
Parked (Minor): T2 tests/test_schema.py — stray blank lines in two test bodies; test_validate_unknown_endpoint_or_set_is_noop name now stale
Task T5: complete (branch feat/simnba-p1-t5, commits 517c26b..d2979b5, review clean, 3 parked)
Wave 1: merged into feat/simnba-p1 (T1 e75f472, T2 afacc4d, T5 f338191), integration gate green (366 passed, ruff, format, mypy clean); worktrees and task branches removed
Decision: T4's store CLI duplicates config path defaults (config.py is written in parallel by T3) — unify in the final fix pass — cost if wrong: path drift, caught by review
Wave 2: dispatched T3, T4 (parallel, worktrees)
Task T3: report received (branch feat/simnba-p1-t3, commit c8097c7, 405 tests, dry-run OK); review dispatched (reviewer, opus)
Task T4: report received (branch feat/simnba-p1-t4, commit 4711f08, 380 tests); review dispatched (reviewer, opus); deviation: roster season column renamed source_season (T6 brief must know)
Task T3: review approved (reviewer, opus) — 0 critical/important; minors parked for the final consolidated fix pass
Parked (Minor, fix in final pass): T3 __main__.py summary prints client.stats.failed but exit uses run.failed (print run.failed)
Parked (Minor, fix in final pass): T3 --limit-games accepts negatives; progress totals are run-wide; no season header on the rotation+pbp stream
Parked (Minor): T3 pbp skipped whenever rotation is also selected — latent if FIRST_SEASON values ever diverge
Parked (Minor): T3 dry-run ignores --refresh; errors print to stdout; corrupt T log crashes with traceback; duplicate tiers-order test
Ruling: reviewer's belief that Synergy starts 2015-16 rejected — Phase 0 live probe returned 2012-13 data (SEASON_ID 22012, 313 players)
Follow-up (backfill): empty responses are never cached, so seasons with legitimately empty endpoints are re-requested on every resume — decide before the 2007-08+ backfill (e.g. cache empties with a marker)
Task T3: complete (branch feat/simnba-p1-t3, commit c8097c7, review approved, minors parked)
Wave 2: merged T3 into feat/simnba-p1 (ffd0fe7); suite 405 passed, mypy clean; T4 under review
Decision: T7's fetch started early (after T3 merge, before T4/T6) — single approved season, writes only gitignored data/raw, no code change; saves ~3.5 h — cost if wrong: a later client fix could require --refresh of affected endpoints
Fetch: smoke test gamelogs+box 2023-24 — 14 live, 0 failed
Task T4: review 1 changes required — I1 season-less envelopes dropped, I2 partial table-season written, I3 int/float mixes stringified; fix round 1 sent (with M1 doc, M2, M3, test gaps)
Parked (Minor): T4 M4 — glob metacharacters in processed_root not escaped (not injection)
Task T4: fix round 1 committed 966bc39 (390 tests); scoped re-review dispatched
Task T4: complete (branch feat/simnba-p1-t4, commits f338191..966bc39, review approved after 1 fix round)
Parked (Minor): T4 m1 — season "none" build scans the whole cache (only if season-less endpoints are ever fetched)
Parked (Minor): T4 m2 — dict/list-only or bool+int object columns are cast to str
Wave 2: merged into feat/simnba-p1 (T3 ffd0fe7, T4 e06f5be), integration gate green (429 passed, ruff, format, mypy clean); worktrees and task branches removed
Wave 3: dispatched T6
Task T6: report received (branch feat/simnba-p1-t6, commit 4d50b18, 445 tests); review dispatched (reviewer-routine — project agent types now loaded)
Task T6: complete (branch feat/simnba-p1-t6, commit 4d50b18, review approved, 2 parked)
Parked (Minor): T6 __all__ re-exports teams_and_games; PBP games absent from the game log show None/None rather than "not in game log"
Wave 3: merged T6 into feat/simnba-p1, integration gate green; worktree and branches removed
Fetch: 2023-24 progress at 17:09 UTC — 251 live, 0 failed, 4 empty (Synergy P defensive Transition/Cut/OffRebound/Misc — likely not published at player level), ~2.5 s/request
Fetch: 2023-24 complete — 2,650 requests, 2,636 live + 14 cached, 0 failed, 4 empty (Synergy P defensive Transition/Cut/OffRebound/Misc; team-level has all 11); 2,646 cache files, 30 MB; rerun = 4 live (the empties), 2,646 cached → resumable
Store: 65 tables, 0 schema errors, 22 MB Parquet, built in 8 s; PBP 598,705 actions
Finding: PBP score check flagged 16/1,230 games, but max scores match the game log in all 16 — PlayByPlayV3 action_number is not chronological in ~1.3% of games (check bug, not data loss). Phase 3 must order by (period, clock) [CORRECTED below: order by action_id]
Finding: GameRotation corrupt in 6/1,230 games (4 with out<in stints: 0022300452, 0022300501, 0022300503, 0022300820; 2 with overlapping stints: 0022300324, 0022300380) — Phase 3 must rebuild lineups from PBP substitutions or drop these games
Task T6a: dispatched — fix PBP score check (max score), add non-chronological action_number count, T6 minors (integration fix after the live run)
Task T6a: complete (branch feat/simnba-p1-t6a, commit f224acd, review approved)
Report: regenerated on real 2023-24 — PBP score check 1230/1230 match; action_number non-chronological (period regression) in 409/1230 games; rotation check 2448/2460 game-teams pass (6 corrupt games)
Final review (reviewer, opus): changes required — I1 coach snapshot/no-head-coach flag, I2 ordering key, I3 spacing floor, I4 known gaps; M1 store paths, M2 fetch CLI, M4 "from recall" wording + date_confidence; M3 reports/generated → ask user
Correction: line 77's "order by (period, clock)" is wrong — 296,891 rows share (game, period, clock). Verified: ordering by action_id gives 0 period regressions; (game_id, action_id) unique over 598,705 rows → Phase 3 orders by action_id
Finding: CommonTeamRoster Coaches is a fetch-time snapshot — 2023-24 BKN=Jordi Fernandez, PHX=Mike Budenholzer (2024-25 hires); LAL, DET no Head Coach row; 28/30 teams have one. coach_changes.csv missed BKN 2023-24 (Vaughn → Ollie, 2024-02-19)
Task P1-FINAL: dispatched consolidated fix pass (implementer, worktree, branch feat/simnba-p1-final)
Task P1-FINAL: complete (branch feat/simnba-p1-final, commits 6b83e1f..9f7676b, scoped re-review approved (reviewer, opus), 5 parked)
Parked (Minor): render_coaches date_confidence shows "-" when a change predates the team's first game; keyed by incoming coach (repeat incoming coach in one season overwrites)
Parked (Minor): fetch progress line prints client s.failed, summary prints run.failed
Parked (Minor): --spacing accepts nan/inf (add math.isfinite)
Parked (Minor): KNOWN_GAPS schedule wording — 1,396 is the total; 166 non-regular-season, 1,230 with 002 ids
Parked (Minor, process): P1-FINAL commits lack a "why" body
Final fix pass: merged into feat/simnba-p1 (9981b21), integration gate green (465 passed, ruff, format, mypy clean); store rebuilt (65 tables); report regenerated — action_id period regressions 0, duplicate (game_id, action_id) 0, coach problems 3 (DET, LAL no head coach; BKN roster snapshot mismatch); worktree and branches removed
Decision: reports/generated/ left untracked pending user choice (gitignore vs commit) — cost if wrong: none, one-line .gitignore change
Decision: tests/fixtures/raw (62 trimmed real responses) committed — needs user confirmation (CLAUDE.md forbids committing raw cache, not trimmed fixtures)
Phase 1: reported to user on 2026-12-16; waiting for approval
Phase 1: approved by user on 2026-12-18 — fixtures commit OK; reports/generated/ to be gitignored (folded into Phase 2's dependency task); multi-season backfill approved; scikit-learn approved
Decision: backfill scope = season-level tiers (gamelogs, box, shots, schedule, rosters, lineups, tracking, playtypes, hustle) from each tier's FIRST_SEASON through 2025-26, plus rotation+pbp 2007-08 → 2025-26 only (user: "start at 07-08"), game-level newest season first so tracking-era seasons land first — cost if wrong: pre-2007 PBP can be added later, resumable
Decision: empty Synergy responses stay uncached (CLAUDE.md §13 rule); they cost ~4 repeat requests per Synergy season per rerun (~1 min) — cheaper than a cache-layout change, which would need approval
Decision: Phase 2 branches from feat/simnba-p1 (main has no commits; the guard hook blocks commits to main) — cost if wrong: one merge later
Unanswered (carried to Phase 2 plan): source of per-season head coaches (CommonTeamRoster Coaches is a fetch-time snapshot)
Fetch: backfill started 2026-12-18T13:58Z (caffeinate, background) — season-level 1979-80→2025-26 (~3,500 req), then rotation+pbp 2025-26→2007-08 (~43,158 req); est. ~32 h at ~2.5 s/req; stdout log in session scratchpad, outcomes in data/raw/_fetch_log.jsonl
