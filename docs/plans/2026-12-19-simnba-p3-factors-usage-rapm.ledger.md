# Ledger — simNBA Phase 3: system factors, usage curve, RAPM
Plan: docs/plans/2026-12-19-simnba-p3-factors-usage-rapm.md
Phase 3: plan drafted 2026-12-19 while Phase 2 wave 3 ran (Step 1–2 only; no implementation before Phase 2 closes)
Decision: plan self-approved by the orchestrator under the user's 2026-12-18 instruction "do not stop for any decisions… finish this phase and start the next" — cost if wrong: the user disagrees with a modelling choice; every choice is in the plan and this ledger
Decision: Poisson pseudo-likelihood + player-cluster bootstrap instead of negative binomial — consistent means under overdispersion, and intervals that account for it and for within-player correlation without a dispersion model — cost if wrong: intervals a little wider than NB would give
Decision: free-throw trip coefficient k fitted from PBP instead of the conventional 0.44 (CLAUDE.md §5 learned weights); one k for every season — cost if wrong: small TS% level bias in early eras; disclosed
Decision: movers' predictions use the previous season's role and the new coach's last training-season system (season-t assignments are built from season-t stats, which would leak) — cost if wrong: a role change at the move is missed, which is a conservative choice
Decision: identification flag at n_movers < 20 is a reporting threshold only (CLAUDE.md §14 asks the plan for a minimum); the model handles sparse cells by shrinkage — cost if wrong: different cells flagged, no effect on estimates
Decision: (draft revision 2026-12-19) system factors use role × continuous style-axis terms, following Phase 2 M5 amendment C (BIC K=1 for every system side × tier) — w_{r,j} = exp(β_{r,j}) per +1 SD of axis j, shrunk to 1.0; identification counts per (r, j) with axis_shift_sd — cost if wrong: if discrete systems exist, a linear-in-axes log factor may miss non-linear system effects (testable later by adding axis² terms)
Decision: Phase 3 started while Phase 2's T9/T10/close-out are still running, under the user instruction "finish this phase and start the next" — wave 1 (T1–T4) touches only new files and runs on synthetic data plus read-only DB checks, so it does not depend on Phase 2 outputs; feat/simnba-p3 branched from feat/simnba-p2 at f4f1e9a+ledger and will merge feat/simnba-p2 again after Phase 2 close-out — cost if wrong: a Phase 2 close-out fix touching an interface Phase 3 uses would need a follow-up in Phase 3 (T5+ start only after Phase 2 outputs exist)
Decision: system design uses box-tier style axes for all seasons (one coordinate system 1985-86…2025-26); full-tier axes (2013-14+) only as a sensitivity fit — axes are tier-specific PCA bases — cost if wrong: box axes carry less scheme detail than full-tier ones; the sensitivity fit shows the difference
Plan approved by the orchestrator under the user instruction (2026-12-18); plan_waves exit 0: W1 T1 ∥ T2 ∥ T3 ∥ T4; W2 T5 ∥ T6; W3 T7; W4 T8; W5 T9; W6 T10
Decision: M1 exposure divides by the team's summed player-minutes in the game, not the team row's minutes — game log P minutes are integers (2023-24 sums 238–242 for regulation) — cost if wrong: none material; shares sum exactly to team possessions
Wave 1: dispatched T1, T2, T3, T4 (parallel worktrees; briefs scratchpad/p3/brief_T1..T4.md)
Task T2: implementer report accepted (branch feat/simnba-p3-t2, commit 376a40f; 789 passed, 3 skipped with DB; recovery |Δβ| < 0.03 at n=20k); review dispatched (reviewer, opus)
Task T1: implementer report accepted (branch feat/simnba-p3-t1, commit f58fd95; 796 passed, 3 skipped with DB; 2023-24 656 player-team rows); review dispatched (reviewer-routine)
Task T3: implementer report accepted (branch feat/simnba-p3-t3, commit a10408e; 818 passed, 3 skipped with DB; synthetic FE slope −0.829 vs true −0.818, naive −0.091); real k = 0.4305 (2007-08…2023-24); review dispatched (reviewer, opus)
Finding: T3 implementer ran the held-out 2024-25 usage-curve comparison once, informationally (curve RMSE 0.045139 vs carry-over 0.045293, +1.1 SE); nothing was tuned on it — recorded so the T9 run's number is not treated as a fresh look
Task T1: review 1 approved with Important items (reviewer-routine) — I2 played team-games with no P rows silently dropped (count them); I3 team_min includes dropped NULL-stat player-games (document + test); fix round 1 sent to same implementer
Finding: (T1 review I1) age definition shifts at 1996-97: LeagueDash age (in-season) vs roster start-year − birth-year (integer, up to 1 year off) — the GLM's age terms see an era shift; to be disclosed in the Phase 3 report and considered in T5 (e.g. season FE absorb a level shift; the curvature term is unaffected to first order)
Task T2: review 1 changes required (reviewer, opus) — formulas correct; I1 convergence flag unreliable and slow at real size (25k rows × 4k FE: 28 s cold, false non-convergence; Jacobi column scaling → 0.35 s, 77 iterations); I2 cv_lambda ignores non-converged fits; I3 (plan) CV grouped by player scores between-player talent, not β; linear age unidentified (age–period–cohort); I4 non-convergence paths untested
Decision: M2 CV folds grouped by player-team-season unit (not player); held-out rows touching training-empty columns excluded and counted; bootstrap stays player-clustered — λ must be chosen against the within-player target that M3 validates — cost if wrong: λ slightly smaller than a player-grouped CV would choose
Decision: M2 drops linear age (age = season − birth year is collinear with player + season FE); keep age² — cost if wrong: none for β; the ageing level trend lives in α/δ
Decision: keep summed-NLL λ convention (fixed prior precision, transfers across fold and bootstrap sizes); document it
Task T2: fix round 1 sent to same implementer (Jacobi preconditioning + scale-free convergence, maxiter kwarg, cv_lambda n_nonconverged + warning, drop_unseen option, non-convergence tests, Minors 1–6)
Task T1: fix round 1 committed 0e5b7f0 (799 passed, 3 skipped; 2 red before; n_games_no_player_rows 0 on 2023-24); scoped re-review dispatched (same reviewer-routine)
Task T1: complete (branch feat/simnba-p3-t1, commits f58fd95..0e5b7f0, scoped re-review approved after 1 fix round)
Merge: feat/simnba-p3-t1 into feat/simnba-p3 (8a2d7e6); gate green (801 passed, 1 skipped with DB; ruff, format, mypy clean)
Task T3: review 1 changes required (reviewer, opus): core estimator and CV are correct. I1: bases are tied in CV (paired diff SE ≥ diff), but the median slope moves from −0.050 (linear) to −0.061 (quadratic) to −0.100 (spline), and the band ignores selection. I2: linear age is only near-collinear on real data (3 multi-season players have a 1-yr jump), so a₁ is estimated from glitches; effect on g is 0.3%. I3: fit_ft_trip_coef has no held-out guard. Minors 4–9.
Decision: T3 basis selection stays the pre-registered M4 CV argmin (no one-SE rule). The bootstrap re-runs CV selection in every draw, so the band includes basis uncertainty, and the selection frequency is reported. Why: a one-SE rule would be chosen after seeing the 2024-25 held-out comparison. Cost if wrong: the point slope (spline, −0.10) may be steeper than a parsimonious fit; the wider band discloses this.
Decision: flagrant and clear-path 1-of-N FTs count as trips for k even though possession is retained (≈0.5% of FTs) — negligible effect on k, documented in the docstring — cost if wrong: k off in the 3rd decimal
Task T3: fix round 1 sent to same implementer (I1 selection-aware bootstrap + cv_fold_mse/cv_diff_se, I2 drop linear age, I3 held-out guard on k, M4–M8; M9 git commit deferred to T8 runner)
Task T2: fix round 1 committed 8c5007a (16 tests in test_glm; 25k×4k cold fit 0.84 s converged; Newton-CG polish added after L-BFGS); scoped re-review dispatched (same opus reviewer)
Task T4: implementer report accepted (branch feat/simnba-p3-t4, commit 5832b58; 815 passed, 3 skipped with DB; 2023-24: 1,226/1,230 games, 35,875 stints, points reconcile exactly; stint poss − M1 = −2.40/team-game at c=0.379); review dispatched (reviewer, opus)
Task T2: scoped re-review 1 changes required (reviewer, opus): I1–I4 and M1–M6 resolved (cold 25k×4k fit 0.58 s, converged; B=200 × 11 stats ≈ 16 min). New I-A: the Newton-polish CG fails on a rank-deficient unpenalized block, so converged=False at the optimum. Minors N1 (unseen check should cover only unpenalized columns), N2 (full_fit.lam check), N3 (f-guard on polish), N4 (trailer, cosmetic, parked).
Task T2: fix round 2 sent to same implementer (MINRES + rank-deficient regression test, N1–N3); a further failure goes to a fresh implementer per §1
Incident: 5-hour rate limit stopped the T2 and T3 implementers and the T4 reviewer around 13:xx EET; they were resumed with SendMessage after the reset (15:47 EET)
Task T3: fix round 1 committed e9252e1 (826 passed, 3 skipped with DB; 8 red before). Real 2007-08…2023-24: k=0.4305, 8,491 rows, 1,881 players, slope at median −0.135 [−0.202, −0.039], basis_freq linear 0.03 / quad 0.14 / spline 0.83, fit 27.7 s. The slope moved from −0.100 in round 0, so the re-review was asked to explain the shift. Scoped re-review dispatched (same opus reviewer).
Task T4: review 1 changes required (reviewer, opus).
  C1: end-of-period possessions are credited only for a pending miss, so the final possession is lost in 95% of periods. Stints run −1.93 per team-game vs NBA POSS, uniform across teams, which withdraws the team-rebound hypothesis.
  I1: Transition Take and Away From Play 1-of-1 FTs keep the ball but are counted as ending possessions.
  I2: the real-data test doesn't compute the M1 diagnostic.
  I3: the hand-count test pins rule output.
  Minors: m1 (period-start rows carry a score), m2 (FT skippable rows), m3 (away_id), m4 (count).
  Fix round 1 sent to the same implementer.
Task T2: fix round 2 committed e87be49 (MINRES polish, N1–N3; 19 tests; 3 red before)
Task T2: complete (branch feat/simnba-p3-t2, commits 376a40f..e87be49, scoped re-review 2 approved after 2 fix rounds; 25k×4k cold fit 0.83 s converged; B=200 × 11 stats ≈ 25 min; parked N4 trailer)
Task T3: scoped re-review 1 changes required (reviewer, opus).
  I2, I3, M4–M8 resolved.
  New C1: per-draw CV groups by per-copy codes, so duplicated players straddle folds (over 60 draws, spline wins 48 with copy codes vs 33 with ids).
  Slope shift −0.100 → −0.135 is the training window (1996-97 → 2007-08 start), not the code: at 1996+ the spline gives −0.1002 again. Spline slope is 35% window-sensitive; linear and quadratic about 10%.
Decision: the usage-curve headline trains on 1996-97…2023-24, the M4 unit as specified; 2007-08…2023-24 is reported as a sensitivity fit. Made without reference to the 2024-25 held-out result. Cost if wrong: none for the code; the report shows both.
Task T3: fix round 2 sent to same implementer (C1 group copies by original id + regression test; both real windows; docstring minors). A further failure goes to a fresh implementer per §1.
Merge: feat/simnba-p3-t2 into feat/simnba-p3 (5fffa37); gate green (820 passed, 1 skipped with DB; ruff, format, mypy clean)
Task T4: fix round 1 committed f3537cf (47 tests; buzzer crediting, retained trips, m1–m4; 2023-24 stint − NBA POSS mean −0.09/team-game, median |diff| 0.07 (was −1.93); stint − M1 mean −0.56, p95 4.38; undetermined FTs 93); scoped re-review dispatched (same opus reviewer)
Task T3: fix round 2 committed 1c8dfbb (CV groups by original id; 47 tests; headline 1996-97…2023-24 slope −0.100 [−0.148, −0.028], basis_freq lin/quad/spline 0.35/0.36/0.29; sensitivity 2007-08+ −0.135 [−0.200, −0.020]); scoped re-review 2 dispatched
Task T4: complete (branch feat/simnba-p3-t4, commits 5832b58..f3537cf, scoped re-review approved after 1 fix round). Reviewer's independent check: hand count on 0022300777 Q2 matches (CHA 24, ATL 25). Retained-FT examples verified. Stint − NBA POSS −0.085/team-game, all teams within ±0.2. Red run verified with a shim (14 assertion failures). Skills read (TDD, explore-data), as confirmed in the implementer's round-1 report.
Parked (Minor): T4 a missing rebound row before a 0:00 heave leaves the heaving team uncredited (reset `since` on a shot); 93 undetermined FTs mostly follow dead-ball rebounds; jump-ball possession changes not tracked (negligible against NBA POSS); `games_` naming
Decision: T4 merged before T3 (plan order T3 then T4) because T3 is still in re-review — disjoint files, no shared resources — cost if wrong: none
Task T3: complete (branch feat/simnba-p3-t3, commits a10408e..1c8dfbb, scoped re-review 2 approved after 2 fix rounds). Fold leak fixed: the 60-draw check gives 9/18/33, matching the original-id grouping. Headline reproduced: −0.1002 [−0.1481, −0.0283]. The point estimate sits at about the 21st percentile of the draws; bootstrap median −0.066.
Decision: the usage-curve headline stays the M4 CV-argmin point estimate. The report must also show the bootstrap median, basis_freq and the per-basis slopes, and state that the three bases are tied, so plausible slopes run from about −0.05 to −0.10. Why: the selection rule was pre-registered, and switching to a bagged estimate after seeing results would be a specification change. Cost if wrong: the headline magnitude leans to the steepest tied basis; the report discloses this. Carried into the T8 brief.
Parked: T3 M9 git commit field on UsageCurve → T8 runner records git commit for every model
Merge: feat/simnba-p3-t4 into feat/simnba-p3 (e71cf82); gate green (868 passed, 1 skipped with DB; ruff, format, mypy clean)
Merge: feat/simnba-p3-t3 into feat/simnba-p3 (e3b724c)
Wave 1: merged into feat/simnba-p3 (e3b724c), integration gate green (916 passed, 1 skipped with DB; ruff, format, mypy clean)
Wave 2: dispatched T5, T6 (parallel worktrees branched from feat/simnba-p3 at e3b724c+; briefs scratchpad/p3/brief_T5.md, brief_T6.md)
Task T5: implementer report accepted (branch feat/simnba-p3-t5, commit 00ba5ce; 26 tests; 923 passed, 20 skipped without DB; recovery max |Δβ| 0.0097, 6/6 intervals cover at B=40, no-mover term 0.0000); concern: all-zero-count players have α → −∞; review dispatched (reviewer, opus) with a real-data smoke fit (blk, fg3a)
Task T6: implementer report accepted (branch feat/simnba-p3-t6, commit c5f2710; 18 tests; recovery corr O 0.923 / D 0.936, home 1.975 vs 2; bootstrap coverage 90.0%/88.7% at B=30; real 2023-24 λ=2154 interior, home 2.06, 4,974 zero-poss offence rows with 505 pts dropped); review dispatched (reviewer, opus)
Finding (carried from Phase 2 final review M6): three_contest_share duplicates opp_fg3a_share (r=0.99998), so 3PA share counts twice in the D/full axes. Phase 3 main fits use box-tier axes, so only the full-tier sensitivity fit is affected; the phase report must note it.
Task T5: review 1 changes required (reviewer, opus).
  Design verified correct.
  Real smoke fit (1985-86…2023-24, 19,584 units, 3,260 players):
  - blk and fg3a converge; λ sits at the lower grid edge, which is harmless (β at λ=0 is identical to 1e-11).
  - fg3a: φ 10.1; role 0 (interior big) w = 0.928 per SD of O axis 1 and 1.143 per SD of axis 2. blk terms all within 0.97–1.04.
  - Every identification cell has 138–1,161 movers; none flagged.
  Findings:
  - I1: all-zero players (about 340 per stat) push α to −20 and slow fits 4×. Excluding them is exact; verified |Δβ| ≤ 3e-11.
  - I2: 3 CV fits at the selected λ did not converge, and this was not surfaced.
  - I3: coach changes vanish for the full tier, since systems_assign has no full-tier segments.
  - I4: synthetic interval coverage is 81% (B=40) and 85% (B=200) against nominal 95%; the coverage test passes on the seed only.
  - Minors m1–m6.
Decision: all-zero players are excluded and counted as an exact limiting-MLE reduction (not a filter); T7 predicts them via the stored ids — cost if wrong: none for β; T7 must handle those players explicitly
Task T5: fix round 1 sent to same implementer (I1–I4; I4 adds a multi-world coverage check and an MC-vs-bootstrap SD diagnostic; m1–m5)
Task T6: complete (branch feat/simnba-p3-t6, commit c5f2710, review approved first pass (reviewer, opus))
  - Solver matches an exact dense solve to 7e-9.
  - Bootstrap coverage 92.7% (O) / 93.3% (D) at B=100. The shortfall is ridge shrinkage (estimate-on-truth slope 0.86); the earlier 88–90% figure came from B=30.
  - Zero-poss rows: 505 pts of 279,625 (0.18%), negligible bias; keep dropping and report.
  - Split-half iid paired SE is adequate (clustered SE within 10%).
Finding (T6 review, plan-level Important): in a pooled multi-season fit with one intercept, league ORtg drift (104.7 in 2007-08 to 112.5 in 2023-24) leaks into the O/D split, about ±0.4–0.5 per 100 by era. Home advantage drift also leaks into the single home_off term.
Decision: pooled RAPM adds unpenalized season-level columns (offence intercept per season) and season×home columns. It is fitted by an exact penalized normal-equations solve (Cholesky), with λ on player columns only. Per-season fits are unchanged in substance. This is new task T11 (rapm.py), which also covers T6 Minors 1–5. Why: the O/D split must not carry era scoring levels; an exact solve also removes sparse_cg's silent non-convergence. Cost if wrong: about 34 extra unpenalized columns, negligible.
Parked (Minor): T6 m6 commit trailer names Sonnet (cosmetic)
Merge: feat/simnba-p3-t6 into feat/simnba-p3 (b7cb0c4); gate green (934 passed, 1 skipped with DB; ruff, format, mypy clean)
Plan amended: T11 (pooled RAPM season terms + exact solver) added; T8 depends on T11; plan_waves exit 0 → W3 = T7 ∥ T11
Incident (2026-12-20): session restart; the T5 implementer and reviewer could not be resumed. The fix commit d721b01 was found complete on inspection; the orchestrator ran the gate in the T5 worktree: 951 passed, 1 skipped (with DB); ruff, format, mypy clean; multi-world coverage 36/48 = 0.750 (B=40, 8 worlds).
Decision: T5 fix round 1 goes to a fresh scoped re-review (reviewer, opus) on d721b01 without an implementer report, since the implementer's work is committed and verifiable — why: re-running the fix would redo finished work — cost if wrong: the red-run evidence for round 1 is missing; the reviewer judges the tests on content.
Decision: wave 3 (T7, T11) waits for T5 approval per CLAUDE.md §2 step 5, although T11 does not depend on T5 — cost if wrong: some hours of idle time.
Merge: feat/simnba-p2 (Phase 2 closed, T20 in) into feat/simnba-p3 (bcf77e4); gate green (953 passed, 1 skipped with DB; ruff, format, mypy clean)
Task T5: scoped re-review 1 (fresh reviewer, opus) changes required. I1–I3 and m1–m5 resolved (real smoke: blk 357 / fg3a 338 all-zero players excluded, min α −7.6; fg3a 1 CV fold non-converged at best, now warned and counted; full-tier movers 124–619, 0 team-seasons without coach). I4 partly: multi-world coverage test present, MC-vs-bootstrap SD check missing, and the test comment's 81%/85% coverage claim is wrong.
Finding: T5 interval calibration (synthetic, 50 worlds, seeds 8–57): percentile 95% interval covers 92.3% at B=200 and 90.7% at B=40; bootstrap SD / Monte Carlo SD = 1.00; shrinkage bias ≈ 0.17 SD. Seeds 0–7 are an unlucky draw (z SD 1.31 vs 1.07; 75%). Ruling: ship with disclosure; interval method unchanged. Not tested on real-data structure (single-unit players). Phase report must state these numbers.
Parked (Minor): T5 docstring line wrap system_factors.py:430-432. Follow-up for T9: report cv_nonconverged_at_best per stat.
Task T5: second failed review → fresh implementer per §1 (fix round 2: test comment + bootstrap-vs-MC SD test; tests file only), in the existing T5 worktree
Decision: T8 files amended to include usage_curve.py + its test for band["slope_median"] and band["slope_by_basis"] (needed for the T3 reporting Decision; UsageCurve stores neither) — why: phase3.py cannot reach private basis fits — cost if wrong: an additive JSON key in models/phase3/usage_curve.json (gitignored, not yet written). Reviewer for T8 upgraded to `reviewer` (opus). plan_waves exit 0, waves unchanged.
Task T5: fix round 2 committed b9fc5f6 (fresh implementer; tests only: corrected coverage comment, bootstrap-vs-MC SD test ratio 1.026, forced failure at (1.3,2.0) shown; 952 passed, 1 skipped with DB; ruff, format, mypy clean); scoped re-review 2 sent to the same opus reviewer
Task T5: complete (branch feat/simnba-p3-t5, commits 00ba5ce..b9fc5f6, scoped re-review 2 approved after 2 fix rounds (round 2 by a fresh implementer per §1); 1 parked)
Parked (Minor): T5 docstring line wrap system_factors.py:430-432
Merge: feat/simnba-p3-t5 into feat/simnba-p3 (b9c1d75)
Wave 2: complete — T6 (b7cb0c4), T5 (b9c1d75) merged; integration gate green (989 passed, 1 skipped with DB; ruff, format, mypy clean)
Wave 3: dispatched T7, T11 (parallel worktrees from feat/simnba-p3; briefs scratchpad/p3/brief_T7.md, brief_T11.md of session 415074291258)
Task T7: implementer report accepted (branch feat/simnba-p3-t7, commit af738c9; 13 tests, red then green; 1000 passed, 3 skipped with DB). Synthetic planted: model beats B1 by +36.0 pooled dev (SE 2.9), ablation by +23.2 (SE 1.6). Real pseudo-validation (fit ≤2021-22, targets 2022-24, B=5): 585 mover units; fg3a model loses to B1 (−2.00, SE 1.17), ast beats B1 (+1.77, SE 0.70); ablation marginally better than the model on both; λ at grid edge. Deviation: rate = exp(η) (offset already log(poss/100)); brief's 100·exp was wrong. Review dispatched (reviewer, opus).
Task T11: implementer report accepted (branch feat/simnba-p3-t11, commit f4771c7; 26 passed in test_rapm; 996 passed, 3 skipped with DB; red run partial (-x first failure only)). Synthetic era bias of late-only players: pooled O +0.08 / D +0.30 vs single-level +3.22 / −2.84. sklearn agreement 3.7e-14 on the same objective (home unpenalized; T6 penalized home, so T6 itself cannot match). Real 2023-24: λ 2154 interior, level 110.36, home 2.14, fit 1.9 s. Review dispatched (reviewer, opus).
Finding: the store has no 2022-23 (or 2024-25) GameRotation rows although the raw cache holds them; the store must be rebuilt for every backfilled season before T9 (T9 step, read-only for fits).
Incident: the rotation backfill died with session 1 (last fetch 2026-12-19T22:22:29Z, 2021-22 game 0022100843). Restarted 2026-12-20T00:48Z with the same approved script, detached (nohup caffeinate), log /private/tmp/claude-501/s/036684545115/scratchpad/backfill_rot.log. Resume check: 2025-26…2022-23 all 1,230 cached, 0 live requests; 2021-22 resumed at 0022100844+.
Fetch: GameRotation 2021-22 (partial, before the restart) — about 843 requests, 0 failures (from _fetch_log.jsonl)
