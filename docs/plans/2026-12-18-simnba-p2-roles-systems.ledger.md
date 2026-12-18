# Ledger — simNBA Phase 2 (roles and systems)

Plan: docs/plans/2026-12-18-simnba-p2-roles-systems.md — branch feat/simnba-p2 (from feat/simnba-p1 @ bee1ad9)
Context: Phase 1 approved 2026-12-18; backfill running since 2026-12-18T13:58Z (see Phase 1 ledger)
Decision: held-out seasons for Phase 2 and every later phase = 2024-25, 2025-26 — fixed before any fit
Decision: minutes-weighted GMM written in-house (sklearn GaussianMixture has no sample weights); avoids a hand-set minimum-minutes cut — cost if wrong: custom EM bug, guarded by sklearn-equivalence and recovery tests
Decision: features rank-normalised within season (weighted Hazen ECDF → Φ⁻¹) — roles/systems relative to their league; raw-unit centroids reported alongside — cost if wrong: era-level differences invisible to clusters (Phase 5 handles levels)
Decision: Synergy player rows absent (<10 poss) counted as 0 possessions — censored, not a missing tier; bias ≤10/total poss, disclosed
Decision: hustle excluded from Phase 2 features (starts 2016-17; would leave 8 training seasons)
Decision: outputs/ gitignored alongside reports/generated/ (generated artefacts, data out of git)
Phase 2: plan written 2026-12-18; waiting for user approval
