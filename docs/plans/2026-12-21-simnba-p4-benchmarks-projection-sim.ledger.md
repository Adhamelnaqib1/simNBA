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
