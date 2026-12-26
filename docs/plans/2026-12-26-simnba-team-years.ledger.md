# Ledger: simnba-team-years

Plan: docs/plans/2026-12-26-simnba-team-years.md
Approved: 2026-12-26 (user: "plan A and you have approval", including the 33 live requests for 2026-27)

Decision: the approval was given on the design in chat, before this plan file existed; the plan adds nothing outside it — cost if wrong: the user wanted to read the file first
Decision: branch cut from fix/linux-checks (main plus the open Linux fix) — main alone fails its checks — cost if wrong: one rebase
Decision: 2026-27 data stays in this worktree, apart from the shared tables that two other sessions read — cost if wrong: one more copy step later
Decision: a link with a team and no year means 2025-26 — older links could mean nothing else — cost if wrong: none
Decision: worktrees are made by hand — the built-in isolation would start from the session's own branch — cost if wrong: none
Wave 1: dispatched T1, T2, T3 (implementer, Haiku, worktrees simNBA-worktrees/ty-t1 to ty-t3)
Task T1: built (e35c15d, 102 relevant tests, full Python suite 2,167 passed, 51 skipped); routine review running
Fetch: LeagueGameLog P and T, ScheduleLeagueV2, CommonTeamRoster, 2026-27, on 2026-12-26 — 33 requests, 0 cache hits, 0 failures (run with the T1 code after the orchestrator read the diff; the routine review came after)
Check of 2026-27: 1,230 regular-season games in the schedule, 82 per team, none without teams; 457 played, 2026-10-20 to 2026-12-25; 526 roster players on 30 teams, 29 without a minute this season; 256 of 220,359 minutes belong to players on no roster now
Task T3: review round 1 (226a53c): changes required, 0 Critical, 2 Important (sample answer breaks its own contract; four loader guards without a test), 6 Minor; fix round 1 sent
For T6 and T7 (from the T3 review): known years come from loadSeasonIndex; pages must write the real season, never null, once a team is chosen; check the team id against the loaded season file; the same franchise may stand on both sides
Decision: commit trailers of implementers name the model that wrote the commit (Haiku 5.5) — their own session instructions say so — cost if wrong: none
Task T1: complete (branch feat/simnba-team-years-t1, commit e35c15d, review approved | 3 parked)
Parked (Minor): T1 test of LAST_COMPLETE_SEASON uses the constant instead of the text; report_phase1's skip text misleads for the running season; a rerun for 2026-27 needs --refresh, or the cached rosters and logs go stale (T9 writes this into web/README.md)
Task T3: complete (branch feat/simnba-team-years-t3, commits 6dc15aa..7852f75, approved in review round 2 | 2 parked)
Parked (Minor): T3 the unknown-year sentence does not say home or away; the sample season answer fits only replaced teams 1 and 3
Task T2: built (02f7ba7; 54 tests, full Python suite 2,188 passed, 51 skipped). Forward, 390 team seasons: RMSE 7.63 wins against 10.27 for last season's win share, z 8.29, real wins in the 95% range 372 of 390. These seasons also taught the miss, the shrink, hca and sigma, so they are no clean test. Review running (reviewer); the held-out run waits for it
Finding: 5 games a season in 2024-25 and 2025-26 were played on neutral ground and have "@" in both rows of the game log
Decision: such a game takes its home side from ScheduleLeagueV2 and gets the usual home edge — no game is dropped and no side is guessed; decided before any held-out score — cost if wrong: about 5 of 1,230 games lean a little to the named home team
Task T2: review round 1 (02f7ba7): changes required, 0 Critical, 4 Important (forward block not labelled in-sample; one-time guard reads one file only; runner untested, 10 planted faults survive; season.json names a commit without the code), 3 Minor. Scores reproduced independently: 7.62 against 10.27, z 8.34, 372 of 390; with miss and shrink learned only from earlier seasons z 7.32 on 300 rows; one shared draw or one per team changes the range by less than 0.3 wins on average
Task T2: review round 2 approved (352dd1d | 3 parked, Minor: module docstring still says neutral games are refused; no test pins the season_id filter; test header says "No files")
Held-out run of the season model: started once from 352dd1d (clean tree), 2024-25 and 2025-26; its result is written below whatever it says
Held-out result (60 team seasons, 2024-25 and 2025-26, ratings to 2023-24, real minutes): RMSE 9.86 wins against 12.74 for last season's win share, z 2.53, beats; each season alone is a tie (z 1.83 and 1.73); real wins in the 95% range 54 of 60 (90%). Files copied to this worktree's models/app_season and outputs/app_season
Task T2: complete (branch feat/simnba-team-years-t2, commits 02f7ba7..352dd1d, approved in review round 2 | 3 parked)
Wave 1: merged into feat/simnba-team-years
Wave 1 integration gate: Python 2,259 passed, 30 skipped (3 parts, real database), ruff, format, mypy clean; site 1,229 passed, 14 skipped, typecheck and lint clean. A first run showed 12 failures: real-data tests had opened the small 2026-27 database at the default path; it now lies in data/processed/current/ of this worktree
Wave 2: dispatched T4, T5, T6 (worktrees simNBA-worktrees/ty-t4 to ty-t6)
Task T4: stopped at the pace gate (needs-input, no code): box pace 2025-26 is 0.65 possessions a game above stint pace on average (gate 0.5), largest gap 2.89 (Charlotte)
Decision: 2026-27 uses box-score pace all the same; the 0.5 gate was my own guess and is dropped after seeing the number; no correction is fitted — all 30 teams of that season share the method and a net rating of 5 moves by about 0.03 points a game (0.15 at the largest gap) — cost if wrong: a very small lean in games between a 2026-27 team and an older one
Decision: the conference map comes from knowledge and is checked against 2018-19 game counts (exactly 2 games against each team of the other conference, 3 or 4 in the own one)
Task T4: resumed with the pace ruling; 2026-27 database rebuilt with absolute view paths
Task T5: built (cacfa91..7be1e51; site 1,279 passed, 14 skipped; golden 25 passed; 157 ms for 2,000 seasons). Review running (reviewer)
Decision: the season golden compares tail shares at the range ends, not the ends themselves — win counts are whole numbers, so an end can jump by a win — cost if wrong: a weaker check of the range; the reviewer tests its power
Task T4: built (e13072b, 890b4a8; 231 passed with real data; 20 season files, about 143 KB gzip together; the six older files byte-identical; conference pattern holds on 2018-19). Review running (reviewer)
Finding: Charlotte's 2025-26 stint pace is low, 1.03 of the 2.89 gap from one game (0022500620, 16 possessions in the stints against 101 in the box score); the rest is unexplained. Existing data, not touched here; a follow-up
Task T5: review round 1 (7be1e51): changes required, no wrong number found (TypeScript against Python on 30 teams, 1,230 games, 20,000 seasons: means, SDs, win counts, places agree); 4 Important, all tests or duplication: the golden league hides the home edge, pace and most of the miss; the season summary, the place order and the worker's error paths are untested; worker client copied. 4 Minor, two of them notes for T7 (write the real season, never null) and T8 (two rows can share a teamId; use `built`)
Decision: T5 may add web/lib/model/seasonRun.ts and edit results.test.ts, simulateClient.ts and rng.ts (comment) — outside its file list, no wave-mate owns them — cost if wrong: none
Task T6: built (e253e64..4e6d71f), blocked on two test files outside its list; site 1,243 passed, 14 skipped, e2e 465 passed with a temporary patch
Decision: T6 may edit minutesDrag.test.ts, e2e/real/team.spec.ts and the shared RangeTable/RangeMark — the range text is cut off in a half-width editor, which T7 needs — cost if wrong: other pages with range tables could shift; their e2e specs are run and screenshots compared
Task T4: review round 1 (890b4a8): changes required; every exported value checked by independent SQL is right, all 30 conferences right; 2 Important (five planted faults pass all tests; the conference check never runs on data), 3 Minor. Fix round 1 sent. For T9: web/README.md export command, types.ts comments on Player.teams
Task T5: fix round 1 done (0c64343..f35e1b9; site 1,297 passed, 14 skipped; 17 planted faults caught; also fixed: a late reply after an abort ended the worker twice). Re-review running
Task T6: rulings done (1a271d2, a39c3c9, e8dfed5; e2e 1,212 passed, 2 failed at a 340 px table on a wide window)
Decision: the 340 px probe is dropped, two editors stand side by side only at 450 px or more each and stack below — 340 px was the orchestrator's own number and conflicts with existing checks for phones — cost if wrong: none on the pages planned
Task T5: review round 2 approved (f35e1b9 | 1 parked, Minor N4: a constant pace of 88.5 and a reused noise stream pass the tests); golden 0 false alarms in 400 seeds. N1 to N3 (tests only) are fixed before the merge. The Decision on extra files also covers web/lib/model/runInWorker.ts and its test
Task T5: complete (branch feat/simnba-team-years-t5, commits cacfa91..1fe18d8, review clean | 1 parked); merge waits for T4 (plan order)
Task T6: 07ae719 (stacks below 450 px per editor, range track 80 px from 500 px on; site 1,244 passed, e2e 606 passed on four specs). Review running (reviewer). Known: at 450 px per editor the range bar is hidden by its dot, the numbers stay readable
Task T4: fix round 1 done (47159a7, acdbfc4; 211 passed without real data, 243 with; all five planted faults caught by synthetic tests; export byte-identical). Re-review running
Task T4: review round 2 (acdbfc4): changes required, 1 Important (real-data tests fix the date 2026-12-26 and break at the next refresh), 2 Minor; code and data right, export identical. Second failed review: a fresh implementer does the test-only fix
Task T4: fix round 2 by a fresh implementer (5b90a5b, tests only; 212 passed without real data, 244 with, 244 on a refreshed copy). Last scoped check running
Task T6: review round 1 (07ae719): changes required, 0 Critical, 7 Important (old rating kept when only the year changes; first visit opens 2025-26; five planted faults pass; onChange fires without a change; picker announcements; dialogs unnamed with two editors; state cannot be rebuilt by a page), 5 Minor. Real data: Miami 2012-13, Seattle and New Jersey 2007-08, Toronto 2026-27 open correctly
Decision: the first visit opens the 2026-27 roster of the team that was best in the newest full season — the user asked for the 2027 teams, and Player swap already does so — cost if wrong: one line to change
Decision: T6 may edit ui.test.ts for the picker
Task T4: complete (branch feat/simnba-team-years-t4, commits e13072b..5b90a5b, approved in review round 3, review clean)
Wave 2: T4 (50855fd) and T5 (22966d5) merged into feat/simnba-team-years; gate on both, with real data: Python 2,336 passed, 3 skipped; site 1,297 passed, 14 skipped; ruff, format, mypy, typecheck, lint clean. T6 still in fix round 1; the gate runs again after its merge
Task T6: fix round 1 done (6690b21, 6d6fee1, be00cdc; site 1,255 passed, 14 skipped; e2e 864 passed on five specs; seven planted faults caught). Re-review running
Task T6: review round 2 (be00cdc): changes required, all first-round findings fixed in the code; 2 Important (loading and failure announced twice; no test sees onChange fire on dialog open), 4 Minor. Merged copy with ece891b: site 1,323 passed, e2e 942 passed, page opens on Oklahoma City 2026-27. Interface judged enough for T7 and T8. Second failed review: a fresh implementer finishes
For T7: seed with viewOf, swap keys and own views together, choose the away side's first team. For T9: e2e/real/team.spec.ts presses buttons of a player who changed teams (3 tests); take a player from the opened roster
Task T6: fix round 2 by a fresh implementer (a568c80, 17306ca, 6c1cf07; site 1,255 passed; team-layout, ui, parts 507 passed on both projects; four planted faults caught). Last scoped check running
Task T6: complete (branch feat/simnba-team-years-t6, commits e253e64..6c1cf07, approved in review round 3, review clean)
Wave 2: merged into feat/simnba-team-years (ccd89d5), integration gate green: Python 2,336 passed, 3 skipped (real data); site 1,323 passed, 14 skipped; ruff, format, mypy, typecheck, lint, e2e build clean
Wave 3: dispatched T7, T8 (worktrees ty-t7, ty-t8)
Task T8: built (2e8e1f0..2ae6fcf; site 1,349 passed; e2e season 46 passed), blocked on one line in globals.css: the menu now has eight links
Decision: T8 may edit web/app/globals.css (scroll padding) and app/parts/page.parts.tsx — the eighth link hides 0.25 px under the scroll hint at 390 px — cost if wrong: one line
Decision: the standings go under the court at full width instead of into the side panel — 30 teams would leave an empty column — cost if wrong: layout only
User (2026-12-26): the 2026-27 play-by-play is being fetched in a different session; nothing is fetched or refitted here, and this session makes no live request while that runs
Task T7: built (8aadde7..1a83eb5; site 1,318 passed; e2e 226 passed, 8 failed for two causes outside its files)
Decision: T7 may edit tests/fixtures/sampleEngine.ts (sample refused a player on both sides, the real engine does not) and PlayersSection.tsx, TeamEditor.tsx (accessible names per editor) — cost if wrong: names only
Note: simBoard.ts was removed with git rm on the T7 branch, its rules now live in TeamEditor; boardsFit.ts is left unused (cleanup later). Both go into the phase report
Finding: that session is feat/simnba-recent-ratings ("pick the season of a player"). By its ledger its 914-request fetch is approved but waits for its T12 and T20, and its site tasks wait for team-years in main. No file is changed on both branches so far; the main database is unchanged since 2026-12-23
Decision: keep simNBA-worktrees/ty and its data/ (raw 2026-27 logs, rosters, schedule) after this plan; that session reads them
Task T8: rulings done (556f863, 218ca29; site 1,353 passed, 14 skipped; e2e season 68, shell and parts 64 passed). Review running (reviewer)
Task T7: rulings done (32159ab, 7a02951, d9ef32c; site 1,320 passed, 13 skipped; e2e games, team, parts 509 passed). Review running (reviewer)
Task T8: review round 1 (218ca29): changes required, 0 Critical, 6 Important (garbled and wrong test sentence, two untrue sentences, unrated opponents not mentioned, silent year loading, table view fails axe, eight planted wiring faults pass), 7 Minor. Six real cases agree with 20,000 Python seasons (largest gap in average wins 0.4); a run takes 0.2 to 0.35 s in the browser
Correction: 9.86 wins (held-out) and 7.63 (forward) are RMSEs; the plain average miss on the 60 held-out rows is 8.2 wins against 9.8 for the baseline. The site says "typical miss" for the RMSE
Follow-up for T9 or later: MarginHistogram.tsx:128 and TeamField.tsx:126 have the same unfocusable table box; the first Play is not announced on both simulator pages (M2); seed wrap on the Simulator (M3)
Task T7: review round 1 (d9ef32c): changes required, 1 Critical (a moved franchise shows the home side's city on both sides: "Seattle 2025-26"), 2 Important (a side the link does not name can fall back to the other side's franchise; eight planted faults pass), 6 Minor. Win chances agree with 40,000 Python games on four real cases (48 to 47.5, 62 to 59.9, 55 to 53.7, 25 to 23.6 percent; one run has a standard error of 1.1)
Decision: T7 also takes the shared chart table boxes (axe), the seed wrap on the Simulator, the url.ts comment and, if small, the announcement of a first answer — both reviews found them and no other task owns them — cost if wrong: other pages' layout specs, all run
Task T8: fix round 1 done (20c7ce6, 2f6d8b7; site 1,362 passed, 14 skipped; e2e season 92, shell and parts 64 passed; eight planted faults caught). Re-review running
Decision: T8's one-word export of MAX_SEED in lib/state/url.ts is accepted after the fact — outside its files, T7 edits a comment in the same file — cost if wrong: a trivial merge
Task T8: review round 2 (2f6d8b7): changes required, 0 Critical, 2 Important (the note under the title is false for an edited team; five of ten planted faults pass), 4 Minor. Real data: Oklahoma City 2026-27 says 61 unrated players on the other teams, checked against the export (64 in the league, 3 its own); every other season has none
Task T8: second failed review, so a fresh implementer takes over (section 1 ladder) with the open findings, m1 and m2
Task T8: fix round 2 done by a fresh implementer (c958bdb, 47d7a94, 0742e9e; site 1,365 passed, 14 skipped; e2e season, shell, parts 166 passed, 44 skipped by design; five planted faults and m2 caught). Re-review running
Decision: the sample check expects 3 unrated opponents, not 1 — the fixture has one unrated player on each team and the built team replaces one — cost if wrong: none, the singular wording has a unit test
Note: a usage limit stopped T7's implementer and T8's reviewer on 2026-12-26; both resumed at 20:25. Both worktrees were clean (T7 at f48f478, T8 at 0742e9e); the orchestrator read T7's changes under web/components and web/lib since d9ef32c before resuming
Task T8: review round 3 (0742e9e): changes required for one missing test; 0 Critical, 1 Important (R3: the corrected line for an edited team can be undone at the page's call with every test green), 1 Minor (m5: wording for an edited team of the running season). R1, R2, m1, m2 fixed; seven real cases read, Undo and reload included
Task T8: third failed review, so R3 and m5 go to Opus (general-purpose, model opus; section 1 ladder), then a scoped re-review
Task T8: R3 and m5 done by Opus (22ecffd, e5a98f1; site 1,366 passed, 14 skipped; e2e season, shell, parts 170 passed; both planted faults caught on both projects). Two timeouts in earlier full runs on a busy Mac (url.test.ts 10,000 random strings, 5 s limit; the wins table e2e), both pass alone and in the final run
Decision: the "other teams' minutes" wording is extended to a team of another year that plays in the running season — its own minutes are not partial either, one condition — cost if wrong: one sentence
Task T8: wording extended (9db8ff0; site 1,367 passed, 14 skipped; e2e season 106 passed). Last scoped re-review running
Note: url.test.ts "10,000 random strings" passes its 5 s limit only when the Mac is not overloaded (0.6 s alone, 3.9 s in a full run); run the gate's unit tests with --maxWorkers=2, every test included
Task T8: complete (branch feat/simnba-team-years-t8, commits 3ee7c6c..9db8ff0, approved in review round 4; both R3 faults caught; unit 1,367 passed, e2e season 106 passed). Merge waits for T7 (plan order)
Follow-up for T9: T7 gives the shared Answer an announceFirst prop; the season page should pass it too (parked M2), with an e2e check
Task T7: fix round 1 done (061f4e3, 9546cc2, 75812e0, f48f478, 1d7afb9; site 1,328 passed, 13 skipped; e2e games, team, eras, ui, parts 890 passed, 4 skipped; 15 planted faults caught). Titles on real data: "Seattle 2007-08 against Oklahoma City 2025-26" and the reverse. Two earlier e2e runs had time-outs on a busy Mac (load 33), all pass on rerun. Re-review running
Decision: picking the team and year already on the board changes nothing in the Team builder too — the editor is shared, and an accidental pick no longer wipes the visitor's edits; Reset team does that on purpose — cost if wrong: one condition
Task T7: review round 2 (1d7afb9): changes required, 0 Critical, 1 Important (I3: the idle panel's Play loses keyboard focus, there since d9ef32c), 4 Minor. C1, I1, I2 and all minors of round 1 fixed; 13 planted faults caught; real data checked for Seattle/Oklahoma City and New Jersey/Brooklyn in both orders; e2e 890 passed
Task T7: second failed review, so a fresh implementer (section 1 ladder) fixes I3 and two minors (parallel loading when both teams are named, one MAX_SEED)
Parked: picking the team already on the board closes the dialog without a word (edits kept); a franchise named twice and missing in one year opens twice (no such case in the data)
Task T7: fix round 2 done by a fresh implementer (e849e9d, b9994e4, 98d1410; site 1,329 passed, 13 skipped; e2e games, team, parts 526 passed, 3 skipped, 1 Chrome start stall that passes alone). Last scoped re-review running
Task T7: complete (branch feat/simnba-team-years-t7, commits 3ee7c6c..98d1410, approved in review round 3; 1 parked: a failed or refused run leaves focus on the page body, on Play again too)
Wave 3: merged into feat/simnba-team-years (eeb9b22 T7, d338ae3 T8); integration gate running
Decision: merge conflict in lib/state/url.ts resolved by the orchestrator — both branches export the same MAX_SEED, T8 with a comment above it, which is kept — cost if wrong: none
Wave 3: integration gate green (d338ae3): Python 2,336 passed, 3 skipped with real data; site unit tests, typecheck, lint, build:e2e, ruff, format, mypy clean; full e2e desktop and phone 1,376 passed, 48 skipped (test-page and first-project guards)
Wave 4: dispatched T9 (branch feat/simnba-team-years-t9, worktree ty-t9)
Decision: T9 also edits lib/data/types.ts (two comments) and SeasonPage.tsx (announceFirst, parked M2) with its e2e check — small leftovers no other task owns — cost if wrong: two files outside the plan's list, reviewed
Task T9: data commit b715511 (exporter's files); the browser tests are being written
Note: session local_d8f4eee4 (feat/simnba-pbp-1996, pull request 2) says the user approved merging it into main and swapping the shared data/processed, models, outputs and reports/generated for a refit from 1996-97; the old results move to simNBA-worktrees/results-2007-08_2026-12-26. T9 was told to read nothing in the main checkout from now on; "free now" is sent only after its yes
Consequence: the ratings on this branch are the old ones. After the swap this branch needs main merged (conflicts in app_export.py, config.py, test_app_export.py, types.ts, meta.json, teams.json, gamesPage.test.ts), a new export with --app at the main checkout, and the season model refitted and scored again, because season.json was fitted on the old ratings and spreads
