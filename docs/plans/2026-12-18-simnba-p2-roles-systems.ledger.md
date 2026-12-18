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
Task T1: report received (branch feat/simnba-p2-t1, commit 54ca828, 465 tests; sklearn 1.10.0, scipy 1.18.1); review dispatched (reviewer-routine)
Task T1: complete (branch feat/simnba-p2-t1, commits 5b0964e..54ca828, review clean)
Task T4: report received (branch feat/simnba-p2-t4, commit 1e10ab5, 480 tests; 2023-24 zones vs API within 0.65%, unknown_fga 0); review dispatched (reviewer-routine)
Task T3: report received (branch feat/simnba-p2-t3, commit c5071ff, 479 tests; 2023-24 defined rows: box 568/571, shots 557/571, full 432/571); review dispatched (reviewer, opus)
Finding: full-tier undefined rows (139/571 players with no offensive Synergy rows) hold 2.7% of 2023-24 minutes (median 66 min, max 576) — they take roles from the shots tier via mapping; acceptable, report it in T8
Note: 571 not 572 player-seasons in 2023-24 — one player (1628382) has 0 total minutes and is dropped by spec
Task T4: review approved (reviewer-routine) with one unchecked box (tests not written first) — Ruling: blocking per CLAUDE.md §9; remedy = mutation evidence (4 planted defects must fail the tests) + minor cleanups (redundant null check, noqa S608, NOT IN → NOT EXISTS); fix round 1 sent to same implementer
Task T11: report received (branch feat/simnba-p2-t11, commit 716108e, 493 tests, no live requests); review dispatched (reviewer, opus)
Concern: bref_team_codes.csv maps CHH 1988-2002 to the New Orleans id per the orchestrator's brief — stats.nba.com may assign that era to Charlotte (1610612766) after the 2014 history swap; T12's acceptance (mapped team_ids == game-log team_ids every season) will catch it once older seasons are backfilled
Task T4: fix round 1 committed fe764d1 — 5/5 planted mutations fail tests; kept 'or shot_value is null' (SQL NULL semantics, mutation e proves it); scoped re-review dispatched (same reviewer)
Task T3: complete (branch feat/simnba-p2-t3, commits 5b0964e..c5071ff, review approved (reviewer, opus), 6 parked; test-first confirmed by implementer report — tests failed on missing module first)
Decision: T3 acceptance "572 players" amended to 571 — M4 drops zero-minute units (Justin Jackson, 2 GP, 0 min) — cost if wrong: none
Parked (Minor): T3 no tests for empty-seasons ValueError, multi-season call, zero-touches denominator; real-data test bounds only zone shares
Parked (Minor, carry to T8 brief): censoring is per (player, team, play type) — traded player's bias up to 10 poss per team per type; T8 disclosure must say so (player_features.py docstring says per player)
Parked (Minor, carry to T6/T8 briefs): 17 defined 2023-24 rows have a Synergy share of exactly 1.0 (censoring artefact; 0.64% of defined minutes) — report as known artefact
Parked (Minor): simnba.player_features.Tier vs simnba.config.Tier name clash
Task T4: complete (branch feat/simnba-p2-t4, commits 5b0964e..fe764d1, scoped re-review approved after 1 fix round; reviewer re-verified 3/5 mutations; null-clause Minor withdrawn)
Note: T4 reviewer's rm -rf of its own scratch dir was blocked by the guard hook; it did not work around it (scratch outside project, harmless)
Wave 1: merged T1 (1b695e8), T3 (4a60df2), T4 (93b6f9e) into feat/simnba-p2, integration gate green (496 passed incl. real-data tests, ruff, format, mypy clean); T11 under review; worktrees and task branches removed
Task T11: review 1 changes required (reviewer, opus) — I1 CHH team_id should be 1610612766 (nba_api static teams: Charlotte founded 1988, New Orleans 2002); I2 real-data test lacks season filter; fix round 1 sent to same implementer with M3 (429 final + CLI stops), M4 (log every exception), M5, M6/M7 (parser raises on malformed rows), M8 (team_id unique per season), to_nba_teams default codes, M9 spacing test, M11 comment
Parked (Minor): T11 fixture rows not in page order (harmless)
Task T11: fix round 1 committed 7920879 (500 tests; 9 red before fix; CHH → 1610612766, all other team_ids match nba_api static teams); scoped re-review dispatched (same opus reviewer)
Task T11: complete (branch feat/simnba-p2-t11, commits 5b0964e..7920879, scoped re-review approved after 1 fix round, 2 parked)
Parked (Minor): T11 theoretical double log line if writing the "ok" line fails; 429/exception tests don't assert exactly one log line (reviewer probe confirms behaviour)
Wave 1: complete — T1, T3, T4, T11 merged (T11 0e77f80), integration gate green (532 passed, ruff, format, mypy clean); worktrees and branches removed
Wave 2: dispatched T2, T5, T13 (parallel worktrees); T12 running (orchestrator, BR fetch 47 pages @ 6 s, background)
Fetch: bref_coaches 1979-80..2025-26 — 47 requests, 0 cache hits, 0 failures (6 s spacing, ~5 min); all 47 pages parse and map via bref_team_codes.csv; league sizes 22/23/25/27/29/30 as expected; team-season game totals match schedule quirks (50 in 1998-99, 66 in 2011-12, 64–75 in 2019-20); 159/1,314 team-seasons have >1 coach
Task T12: fetch complete; team-id cross-check vs game logs OK for the 5 seasons backfilled so far (2021-22..2025-26 excl. none) — remaining 42 seasons re-checked as a T9 pre-flight step once the season-level backfill reaches them
Fetch: backfill progress 2026-12-18T14:31Z — 722 requests (706 ok, 16 empty = the 4 Synergy P defensive empties × 4 seasons, 0 failed), ~2.7 s/request, at 2021-22
Decision: user chose options 1+2 (2026-12-18 ~14:40Z) — (1) fit Phase 2 on season-level data first, PBP system tier added later (new T14; T9 runs with --system-tiers box,full; T7/T8 gain tier subsets); (2) backfill reordered: season-level (still running, pid 6318, untouched) → PBP all seasons 2025-26..2007-08 → rotations. Old outer script stopped with SIGTERM (exit 143) before it reached the game-level loop; new script backfill2.sh waits on pid 6318. No data lost (atomic cache, resumable). Plan amended, waves recomputed (W7: T14)
Task T5: report received (branch feat/simnba-p2-t5, commit 088b4a6, 553 tests; c=0.358 on 2023-24, pace r=0.996, 30/30 defined every tier/side); review dispatched (reviewer, opus)
Task T2: report received (branch feat/simnba-p2-t2, commit f5108ef, 562 tests; recovery ARI 0.995, sklearn Δloglik ≤ 7.5e-11, split-half ARI 0.992); deviations: map_clusters returns (M, empty_rows) — plan I1 updated; recovery test uses 6 sd separation (4 sd caps Bayes-optimal ARI near 0.92) — accepted
Task T13: report received (branch feat/simnba-p2-t13, commit f59b9b9, 546 tests; 2023-24 BR segments MIL 3 / BKN 2 / WAS 2, no W-L mismatches; reconcile flags WAS: BR Unseld 43 / Keefe 39 vs CSV 44 / 38 plus "Wes Unseld" vs "Wes Unseld Jr.")
Finding: coach_changes.csv WAS 2023-24 is one game late vs BR (Keefe's first game); BR is now the segment source, the CSV only a cross-check — fix the CSV row in a later reference-data update
Task T13: review 1 changes required (reviewer, opus) — I1 seasons without game data → false per-coach mismatches; I2 non-contiguous CSV stints undetected (W-L check can miss them); I3 BR credits acting coaches to head coach of record (2015-16 GSW Walton, 2017-18 CHA Silas) — docstring overclaimed; fix round 1 sent with M1 (outgoing-name check, suffix match within team-season only), M2, M4, M5, M6, M7, M8 + CSV corrections (WAS 2023-24 boundary, NJN 2009-10 Barrise, CHI 2018-19 Boylen)
Finding: reconcile over 47 BR seasons vs CSV — 159 multi-coach team-seasons in BR, 115 not in the CSV (BR-only); BR never lists a coach twice per team-season
Parked (Minor): T13 M3 duplicated cache-read logic vs bref_coaches._html_of
Task T5: review 1 changes required (reviewer, opus) — I1 missing season returns 0 rows silently; I2 null game-log stats summed as 0 (silent imputation); I9 partial-Synergy NaN rule untested; fix round 1 sent with minors 3 (segment coverage), 4 (runtime Literal checks), 5, 6, 7, 10 (leakage regression test)
Finding: T5 formulas hand-verified on BOS/DEN 2023-24 to ~1e-15; c=0.358 is genuine — NBA POSS runs ~1.8% below the 0.44 textbook formula and the no-intercept fit folds that offset into c (estimate/API ratio 0.9998, sd 0.004); c partly tracks era FTA rate (~0.5 poss/game in high-FTA 1980s) — disclose in T8 report
Parked (Minor): T5 full tier lacks n_games_no_pbp; test imports read_view from report_phase1; helper duplication with player_features
Task T2: review 1 changes required (reviewer, opus) — EM maths verified (sklearn agreement for full/tied/diag, monotone loglik, scale invariance, bit-exact persistence); I1 component collapse onto point masses (tied rank-normal values) or one heavy-weight player is rewarded by BIC, making reg_covar decide K; I2 failed starts skipped without record; P1 BIC fit/penalty scale mismatch (n vs n_eff)
Decision (Opus re-plan, CLAUDE.md §1): M1 ties → randomized PIT (Dunn & Smyth), seeded per (seed, season, feature); M2 BIC → −2·(n_eff/n)·ℓ + p·ln(n_eff); configs with any component's Kish effective membership below the rank minimum (full d+1, diag 2, tied 1) are degenerate → bic=inf, never selected; grid gains min_mass, min_eff_members, min_var_ratio, n_failed_starts — cost if wrong: randomized ties add noise inside tie blocks (bounded by the block's share); recovery tests guard it
Task T2: fix round 1 sent to same implementer (I1 via the ruling, I2, minors M1–M5)
Task T5: fix round 1 committed debc67b (560 tests; 5 red before fix); scoped re-review dispatched (same opus reviewer)
Task T13: fix round 1 committed f2245a9 (557 tests; 9 red before fix; 2023-24 reconcile with game-log W-L now []); CSV corrected: WAS 2023-24 first_game 2024-01-25 (43/39), NJN 2009-10 Barrise (2 chained rows), CHI 2018-19 Boylen; scoped re-review dispatched (same opus reviewer)
Task T5: complete (branch feat/simnba-p2-t5, commits 0e77f80..debc67b, scoped re-review approved after 1 fix round; reviewer reproduced the 5 red tests against the old code)
Parked (Minor): T5 segment-gap test is confounded (whole-team gap also triggers it; code verified by probe)
Task T13: complete (branch feat/simnba-p2-t13, commits c3e4969..f2245a9, scoped re-review approved after 1 fix round; all-47-season probe: 0 false "CSV 0 games" lines, only 2 "CSV change not in BR" = GSW 2015-16, CHA 2017-18 acting-coach cases)
Decision: T13 edited data/reference/coach_changes.csv (not in its declared files) at orchestrator direction to fix 3 rows BR exposed — no wave-mate touches the file (checked t2, t5, feature branch) — cost if wrong: none beyond plan bookkeeping
Parked (Minor): T13 commit f2245a9 mixes code hardening with the CSV data fix (Section 6); not worth rewriting history
Task T2: fix round 1 committed fe241e4 (582 tests; 20 red before fix; probe A full/diag → k=1; 25%-ties selection same k at reg_covar 1e-6 and 1e-2)
Decision: tied-covariance degeneracy minimum raised from 1 to 2 effective members — probe A showed tied k=2 placing a component on one heavy point (m_k=1 never trips "<1"); rule unified as "own parameters + ≥1 residual df" (full d+1, diag 2, tied 2) — cost if wrong: a genuine one-player tied component is rejected, which no role or system should be anyway
Task T2: fix round 1b committed d1f5bcc (tied minimum 2; probe A with full grid → k=1, red→green; 583 tests); scoped re-review of f5108ef..d1f5bcc dispatched (same opus reviewer)
Task T2: scoped re-review of f5108ef..d1f5bcc approved (opus); new Minor N1 (tie seed by column position, not feature name), N2 (grid loglik unscaled vs bic), N3 (.tmp left on failed save, parked); plan-level Important: rank-normal → BIC over-splits planted clusters
Decision: keep M1 rank-normal + BIC selection; add ICL and split-half ARI as reported diagnostics, an M1→M2 recovery test, and feature-name tie seeds — evidence: synthetic grid (24 cases, sep 3–5, K 2–3, ±zero-inflated feature) BIC exact-K 0.63 / mean ARI 0.69 vs ICL 0.58 / 0.60, neither dominates; real 2023-24 single season: rank-normal BIC K box 1 / shots 2 tied / full 4 diag with half-split ARI 1.00/0.42/0.59 vs z-score 0.49/−0.01/0.57, so z-score is no better on real data; CLAUDE.md mandates BIC + basketball sense — cost if wrong: pooled 26-season fits pick extra components that T10 must group, with evidence
