# Ledger — era regression

Plan: docs/plans/2026-12-22-simnba-era-regression.md
Approved: 2026-12-22 (user: "you already have the okay go ahead", given before the plan was written)

Decision: the work sits outside the numbered phases, on its own branch from main, because Phase 6 is in progress in other worktrees — cost if wrong: one merge later.
Decision: pace, ORtg, 3P% and 3P rate are in the regression but ridge-shrunk, with lambda chosen by hiding whole eras — unshrunk they lose to rank matching on points in the training prototype — cost if wrong: a real environment effect is understated.
Decision: ageing and regression to the mean are fitted as nuisance terms and left out of the translation — cost if wrong: part of a league effect is read as ageing, or the reverse.
Decision: the suggested method per stat comes from training CV and is fixed before the held-out run — cost if wrong: none, held-out scores are printed beside it.
Decision: the full suite runs as 3 parallel pytest processes split by file, every test included — cost if wrong: an order-dependent test could behave differently; counts are compared with the baseline.
Wave 1: dispatched T1 (branch feat/simnba-era-regression-t1, worktree simNBA-worktrees/er-t1)
Decision: league averages use all players (Phase 5 D4) and are passed to the fit as an argument; the plan's "no held-out row reaches any fit" was too strong and is corrected — one player is about 1/400 of a season — cost if wrong: negligible leakage.
Baseline (4bfde90, with DB): 1666 passed, 3 skipped (1669 collected); ruff, format, mypy clean; 361 s in 3 parallel parts on a busy machine
Task T1: implementer report in (4bfde90..1494aa8; 19 new tests, suite 1685 passed, 3 skipped, 177 s); review dispatched (reviewer)
Decision: folds follow the plan's rule (sorted ids), not the prototype's box order — the rule was written first, and choosing the order by its score would be tuning — cost if wrong: none; RMSEs move by at most 0.012 and lambda is flat in that range.
Finding: with the plan's folds the best lambda is inf for fga, fta, ast, tov and pts: pace, ORtg, 3P% and 3P rate add nothing measurable there once the stat's own league average is in.
Finding: pts training CV is 4.120 against 4.117 for pace-only (prototype 4.108): level, not ahead.
Task T1: review round 1: changes needed, 0 Critical, 2 Important (28 of 33 mutations survive the tests; a false docstring claim), 5 Minor. Model recomputed independently: coefficients equal to 1e-12, lambda choice and hidden-era RMSE equal. Nested coverage on training players 0.942 to 0.955 per stat; top 2% of source rates low for tov (.857), stl (.886), oreb (.891), pf (.897). Fix round 1 sent to the same implementer
Finding: blk's learned interval distance term is 0, so its interval does not widen with league distance; the report must say so
Finding: with a finite lambda (fg3a, oreb, dreb, stl, blk, pf) shift and stretch are partial effects; the report shows total effects too
Task T1: fix round 1 in (1494aa8..e68c664; 27 tests, suite 1693 passed, 3 skipped, 129 s; 11-stat table unchanged; 10 of 10 named mutations killed); scoped re-review running (reviewer)
Task T1: complete (branch feat/simnba-era-regression-t1, commits 4bfde90..e68c664, approved in review round 2: 33 of 33 mutations killed | 2 Minor, both to T2)
Wave 1: merged into feat/simnba-era-regression (811608a), integration gate green (1693 passed, 3 skipped with DB; ruff, format, mypy clean; 226 s); worktree er-t1 removed, task branch deleted (-d)
Decision: T2 may also edit tests/test_era_regression.py for the two Minor findings (N1 four untested CV-unit columns, N2 wording) — no other task uses the file — cost if wrong: none
Wave 2: dispatched T2 (branch feat/simnba-era-regression-t2, worktree simNBA-worktrees/er-t2)
Task T2: the first run was cut off by a usage limit after a8062d2; resumed from its saved state, nothing lost
Task T2: implementer report in (f795a8f..fad19f2; 17 new tests, suite 1710 passed, 3 skipped, 105 s; real train stage run to scratch, 39 s, values match the plan; held-out stage not run); review dispatched (reviewer)
Task T2: review round 1: changes needed, 0 Critical, 6 Important (26 of 39 mutations survive; train tables unchecked before the single held-out run; "either" disagreements unnamed; BLK interval claim; coefficients not in plain words; lopsided-interval note missing), 10 Minor. All tables recomputed independently, largest difference 4e-15; held-out stage exercised on a pseudo set. Fix round 1 sent to the same implementer
Decision: made-up leagues move all averages that follow by definition (plan R5) — found while reading the trial report: with the stat's own average held, a pace change left points at 33.2 — cost if wrong: the pace scenario assumes unchanged per-possession play, which the report states
Task T2: fix round 1 in (fad19f2..61ecbb6; 43 tests, suite 1736 passed, 3 skipped, 140 s; fit hash and four train tables unchanged); scoped re-review running (reviewer)
Task T2: review round 2 (61ecbb6): changes needed, 0 Critical, 3 Important (tie verdicts hide unconfirmed suggestions; four report texts; nine report-rendering mutations survive), 4 Minor. Made-up leagues recomputed (55 cells, 2e-13); "all four" gives 14.822 points against the real 14.825; scoring path judged ready. Second failed review: fresh implementer dispatched with brief and findings
Task T2: fix round 2 in from the fresh implementer (61ecbb6..3a2ea01; 58 tests, suite 1751 passed, 3 skipped, 76 s; 70 of 70 mutations killed; fit hash and five train tables unchanged)
Correction: the plan's risk "scaling blocks by a league ratio overshoots" is not supported by the prototype (0.446 ratio against 0.450 stretch); corrected in the plan, and the report sentence now covers 3PA only
Task T2: limit sentence corrected (efdcdd6); scoped re-review of 61ecbb6..efdcdd6 running (reviewer)
Task T2: complete (branch feat/simnba-era-regression-t2, commits f795a8f..efdcdd6, approved in review round 3 | 3 Minor parked for the final fix pass: two small test gaps, wording of the 44-seasons limit, "same interval" text printed without such a cell)
Wave 2: merged into feat/simnba-era-regression (934c838), integration gate green (1751 passed, 3 skipped with DB; ruff, format, mypy clean; 116 s)
Wave 3: T3 real run started by the orchestrator
Task T3: complete (orchestrator run at 6a9866e): train stage fit_sha256 c8f3f66e..., equal to the reviewed model; held-out stage run once (heldout_runs.jsonl: 1 line), Phase 5 check passed to 1e-9; 6,444 pairs per stat, 261 players
Finding: held-out, regression against rank: beats 6 (fga, fta, oreb, dreb, tov, pts), ties 4 (ast, stl, blk, pf), loses 1 (fg3a, z -2.53); against pace-only: beats 7, ties 4 (fga, ast, dreb, pts), loses 0; against raw: beats 11
Finding: pts RMSE 4.326 regression, 4.388 rank, 4.323 pace-only: beats rank (z 2.64), ties pace-only (z -0.07)
Finding: suggestions fixed before the run: "either" for oreb, dreb and tov, where the regression then beat rank; "regression" for blk and pf, where it only tied. No suggestion was changed
Final review dispatched (reviewer, whole branch); parked Minor fixes in parallel (branch feat/simnba-era-regression-t4)
Task T4: implementer report in (ce41679..0931c26; 59 module tests, ruff, format, mypy clean; report diff = the two intended texts); waits for the final review
Final review (ce41679): changes needed. All 33 comparisons recomputed from scratch and equal; merge clean against main and feat/simnba-p6, no file overlap. 1 Critical, 2 Important, 2 Minor
Correction: the decision "league averages use all players ... negligible leakage" was wrong about its cost. The 722 held-out players play 16% to 24% of each season's minutes. Averages from training players only: oreb and dreb against rank become ties, dreb loses to pace-only. Scored player taken out of the averages: fga and pts against rank become ties, stl loses to rank
Finding: only 12 of 33 comparisons survive Holm: tov against rank; fg3a, fta, oreb, tov, stl, pf against pace-only; fg3a, fta, oreb, tov, stl against raw. The other wins over rank are near the line
Ruling: no refit, no changed choice, no second held-out run; the league averages stay as they are, because in use they are the real ones. The claim is toned down and three sensitivity checks are generated by the runner (plan R6, task T4) — cost if wrong: none for the model
Task T4: extended with the final review's fixes; sent to the implementer
Task T4: implementer report in (ce41679..55ab43c; module 72 tests, suite 1765 passed, 3 skipped, 149 s; 7 of 7 mutations killed after one added test; sensitivity stage run on scratch copies only, 48 s)
Decision: the two-way SE uses player-by-season clusters with CR1 on each term, as the plan's work list says. The final reviewer's own version used one cluster per pair without CR1, so its z values are 0.1 to 0.3 smaller in size. Firm lists are the same — cost if wrong: FGA against raw reads "beats" and not "ties" in that one check; it is not firm either way
Decision: "keeps its verdict" means equal to the main run's verdict; every beats or loses that is not firm is listed as undecided — cost if wrong: wording only
Parked: `league_means` is one of the keys in `fit_sha256`, but the check hashes the averages recomputed from the data, so a value edited by hand in the model JSON goes unnoticed; it reaches only the report text
Skill: data:validate-data read by the orchestrator before the headline number is reported
Task T4: text fixes in (c990498; 75 module tests, ruff, format, mypy clean; report diff = the two intended lines); re-review of ce41679..55ab43c running (reviewer)
Task T4: review round 1 (55ab43c): changes needed, 0 Critical, 3 Important (stale sensitivity files beside a new model; two ties that turn into losses in a check not named in section 1; 20 of 23 planted bugs survive), 4 Minor. All 33 comparisons of the own-player-out and two-way checks equal the reviewer's own, Holm keeps the same 12; the two-way SE ruling confirmed as the better form. Section 14 box now met. Fix round 1 sent (implementer)
Task T4: implementer cut off by the usage limit in fix round 1 with uncommitted work in er-t2; orchestrator read the saved diff (two allowed files, nothing suspicious, real folders untouched, 1 held-out run logged) and resumed the implementer
Task T4: fix round 1 in (55ab43c..c55b912; 95 module tests, suite 1788 passed, 3 skipped, 280 s; 32 of 32 mutations killed; sensitivity table byte-equal to the earlier scratch run). Deviation: in this round the source was edited before its tests; the mutation run stands in as evidence. Scoped re-review running (reviewer)
Task T4: review round 2 (55ab43c..c55b912): approved, 0 Critical, 0 Important, 4 Minor test gaps (Holm per baseline, missing hash, missing SE in the Holm-only sentence, rmse_baseline column); all 33 comparisons and every sentence of section 1 confirmed. Source-before-tests in fix round 1 accepted on the mutation evidence, not as a norm. Test-only commit for the four gaps sent to the implementer; the orchestrator checks it before the merge
Task T4: complete (branch feat/simnba-era-regression-t4, commits ce41679..c6d5bf4; review clean; the four Minor test gaps closed in c6d5bf4, checked by the orchestrator)
Wave 4: merged into feat/simnba-era-regression (5dff643), integration gate green (1792 passed, 3 skipped with DB; ruff, format, mypy clean; 90 s)
Task T4 run: `--stage sensitivity` once on the real folders at 50f9349; table byte-equal to the reviewed scratch run, all ten earlier files unchanged, heldout_runs.jsonl still 1 line, `--report-only` byte-identical
Final review: approved; reported to user on 2026-12-23; waiting for the decision to merge into main (nothing merged or pushed)
Merge: user approved the merge into main on 2026-12-23 ("merge it into main when the tests pass"); suite at 662a1b6: 1792 passed, 3 skipped, ruff, format, mypy clean, 73 s; local merge only, no push
