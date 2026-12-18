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
Phase 2: plan approved by user on 2026-12-18 ("approved, go with (b) for coaches")
Decision: user chose option (b) — head coaches from Basketball-Reference. Verified before planning: robots.txt allows /leagues/ for * (Crawl-delay 3); NBA_2024_coaches.html has an uncommented `NBA_coaches` table with per-coach G/W/L in tenure order (BRK: Vaughn 54, Ollie 28). Plan amended with T11–T13; waves recomputed (W1: T1,T3,T4,T11; W2: T2,T5,T12,T13; W3: T6,T7; W4: T8; W5: T9; W6: T10)
Fetch: bref robots.txt + NBA_2024_coaches.html — 2 requests (curl, 4 s apart), 0 failures; saved to session scratchpad as T11's fixture source
Decision: BR spacing 6 s (2× robots Crawl-delay), stdlib urllib/html.parser — no new dependency — cost if wrong: none
Wave 1: dispatched T1, T3, T4, T11
Decision: BR cache root = data/external/ (not data/raw/): store.build_raw_tables iterates every endpoint folder under data/raw/<season>/ and would fail parsing HTML envelopes — T1 gitignores data/external/ — cost if wrong: none
