# Ledger — simnba-p4-benchmarks-projection-sim

Plan: docs/plans/2026-12-21-simnba-p4-benchmarks-projection-sim.md
Approved: 2026-12-21

Phase 4: user instruction 2026-12-21 "start phase 4 implementation"; Phase 3 approval implied. Answers to the Step 1 questions: self-approve the plan and run the whole phase (stop only at the end of Phase 4); benchmark teams = top net rating per season with k from data, no playoff fetch; G uses actual held-out minutes; style terms get a sensitivity fit, then a gate.
Branch: feat/simnba-p4 from feat/simnba-p3 @ 79b56bf, worktree /Users/a/simNBA-worktrees/p4. Canonical data/models/outputs stay under /Users/a/simNBA (as in Phase 3).
Finding: the season-centred net rating of 832 team-seasons (1996-97…2023-24) has a single mode (sd 4.84, skew −0.23). A 1-D GMM gives BIC K1 4997.5, K2 4994.5 (a 60/40 split at −4.2/+2.8), K3 5007.4, so there is no natural elite group. Teams per season more than 1 SD above the mean: median 4 (range 3–6).
Decision: benchmark teams are the team-seasons whose centred net rating is significantly positive (z = net_c / game-level SE ≥ 1.96, the project's TIE_Z) — why: the data have no natural top group, so significance above average is the data-driven top-k the user chose — cost if wrong: benchmark percentiles describe "clearly good" teams, not contenders; one rule edit and a rerun.
Decision: no era-varying possession coefficient c in Phase 4 — why: G and H use stint possessions (which match the NBA's own count), and F uses season-centred values — cost if wrong: about 0.5 ORtg points of level drift in uncentred F values.
Decision: the style gate rule is fixed before the gate runs: style β is used downstream iff the box pooled held-out gain over the ablation has player-clustered z ≥ 1.96 — cost if wrong: style terms are dropped from Phase 4; reversible once the evidence changes.
Decision: no new dependency; the calibration plot is a standard-library SVG — why: CLAUDE.md §8.4 — cost if wrong: a plainer figure.
Plan approved by the orchestrator under the user's 2026-12-21 answer; plan_waves exit 0: W1 T1 ∥ T2 ∥ T3 ∥ T4; W2 T5 ∥ T6; W3 T7; W4 T8
Wave 1: dispatched T1, T2, T3, T4 (implementers in parallel; fallback worktrees /Users/a/simNBA-worktrees/t1…t4 on feat/simnba-p4-t1…t4; briefs scratchpad/p4/brief_T<ID>.md, session 267239703391)
Decision: user instruction 2026-12-21 "keep going, finish phase 4 then stop" — run all waves and Step 4 without pausing; stop after the Phase 4 report — cost if wrong: none
Task T2: implementer report accepted (branch feat/simnba-p4-t2, commit 923ce0e; red = ImportError at collection; 1155 passed, 3 skipped with DB; ruff, format, mypy clean). Draw-mean tolerance moved to z-units (mean |z| 0.85, max 3.4 over 150 players). Review dispatched (reviewer-routine).
Task T4: implementer report received (branch feat/simnba-p4-t4, commit 4e775d6; 1162 passed, 3 skipped with DB). Real 2024-25 check: net RMSE 7.82 vs carry-over 5.23, mean net̂ +6.69 vs 0, unseen 0.472.
Finding: the T4 unseen share 0.472 is in player slots (out of 5). Orchestrator check: 81.7% of 2024-25 stint players are in the pooled RAPM table, which is 90.5% of on-court possessions, so unseen ≈ 9.5%.
Decision: plan M3 was wrong. It left out the opponent's lineup terms: actual DRtg contains the opponents' O effects, and the possession-weighted mean RAPM of players who play is positive, so every net̂ was biased upward. Amended to a league-average opponent (Ō, D̄ = possession-weighted means over the season's teams), with unseen share as a fraction. The fix goes to the T4 implementer as a spec change, not a failed review — cost if wrong: one more fix round.
Task T2: complete (branch feat/simnba-p4-t2, commit 923ce0e, review approved first pass (reviewer-routine); frozen-copy equality checked line by line)
Task T3: implementer report accepted (branch feat/simnba-p4-t3, commit d269b46; red = ModuleNotFoundError; 1160 passed, 3 skipped with DB; ruff, format, mypy clean). Real: 832 team-seasons, 0 games excluded, 231 benchmark team-seasons, 5/8/12 per season. Review dispatched (reviewer, opus).
