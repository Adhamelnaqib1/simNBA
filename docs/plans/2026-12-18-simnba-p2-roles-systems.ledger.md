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
Task T13 + T5: merged into feat/simnba-p2 ahead of T2 (def6df5 T5, 0579b7e T13); disjoint files from T2; integration gate green (593 passed, ruff clean, mypy clean)
Decision: merged approved T5/T13 before T2 instead of plan order T2,T5,T13 — files disjoint, saves wall time while T2 round 1c runs — cost if wrong: none (no shared files)
User instruction 2026-12-18: "get to work until you hit your limit do not stop for any decisions, make them and record them. finish this phase and start the next" — overrides CLAUDE.md §8.10/§8.11 phase-end stop and §14 name-review stop for Phase 2→3; destructive/dependency/external-site/.claude stops still apply; all decisions recorded here
Task T2: round 1c interrupted (implementer hit the Sonnet 5-hour limit before editing; worktree clean at d1f5bcc); resumed after reset
T9 (early, run-only part): store built for all 47 seasons 1979-80…2025-26 in 89 s, 0 schema errors (log scratchpad/store_all.log); PBP partially present (2016-17 onward) — rebuilt again in T14
Decision: ran T9's store build and pre-flight before T8 exists — no code dependency, no implementer reads the DB right now — cost if wrong: one rebuild
T9 pre-flight: BR team_ids == game-log T team_ids for 47/47 seasons; gamelog T 105,698 rows
Finding: game 0021201214 (BOS v IND 2013-04-16, cancelled after the Boston Marathon bombing, never played) is in gamelog T as 2 rows with min 0 / wl NULL — the only such rows in 47 seasons; BR credits 81 games to each team so bref_segments raises
Decision: added T15 (played_team_games with one shared predicate min>0 AND wl IS NOT NULL; applied in team_features and games_without_pbp) to wave 3, Depends on T4,T5; T8 now depends on T15 — root-cause fix in the readers, the store and views are unchanged — cost if wrong: none; the predicate removes exactly 2 rows
Finding: reconcile_coaches over 47 seasons gives 143 problems: 115 BR-only changes (consecutive-order unverified), 2 acting-coach cases (GSW 2015-16, CHA 2017-18), 2 from the cancelled game, 24 off-by-one CSV count mismatches across 12 team-seasons 2007-08…2022-23 (CSV dates from recall, unverified)
Decision: segments come from BR as planned; the 24 CSV off-by-ones are disclosed in the report's coach-source section, not hand-fixed — BR has per-coach game counts, the CSV is the unverified cross-check — cost if wrong: a one-game boundary error in 12 segments
Task T2: round 1c committed 7d41c62 (feature-name tie seeds, icl method + grid column, M1→M2 recovery K=2 dist 5 diagonal → k=2 ARI 0.971; 5 red before; 588 passed); scoped re-review dispatched
Finding: rank-normal erases a cluster separation carried by one feature alone (planted 5 sd on one axis → k=1, ARI 0); separation on every axis → k=6, ARI 0.37
Decision: keep rank-normal (M1) — real pooled 2013-14…2023-24 check against roster position (G/F/C): AMI rank-normal vs within-season z-score = shots 0.186 vs 0.199, full 0.301 vs 0.314 (BIC-best), 0.220/0.235 and 0.316/0.328 at k=5 diag; split-half ARI 0.70/0.73 and 0.48/0.45 — the transform is not the bottleneck on real data, and z-score reintroduces point-mass collapse — cost if wrong: roles defined by one feature alone are blurred; disclosed in the report
Finding: on pooled real data BIC picks k=11–12 tied at the top of a 1–12 grid (shots, full); expect the 1–15 grid to pick large K; T10 groups components using ICL/stability/centroids per the M2 amendment
Task T2: complete (branch feat/simnba-p2-t2, commits f5108ef..7d41c62, approved after 3 fix rounds — 1: ruling I1/I2/M1–M5, 1b: tied minimum 2, 1c: N1/N2/ICL/M1→M2 test; reviewer re-ran recovery over 8 seeds: k=2, ARI 0.967–0.980, Bayes-optimal ≈0.975)
Parked (Minor): T2 icl hand-computation test mirrors the implementation (other icl tests carry the check); N3 .tmp left on failed save_model
Decision: plan amendments T6/T7 write roles_summary.json / systems_summary.json, and T8 combines them into phase2_summary.json — two parallel tasks cannot share one output file — cost if wrong: none
Decision: wave-3 briefs carry the CLAUDE.md §6/§7/§14 excerpt as a file (scratchpad rules_excerpt.md) that the brief tells the implementer to read, instead of pasting it — same text, smaller prompts — cost if wrong: an implementer skips reading it; reviewers check compliance
Wave 2: merged into feat/simnba-p2 (T5 def6df5, T13 0579b7e, T2 49b447b), integration gate green (652 passed, ruff clean, mypy clean); worktrees and task branches removed
Wave 3: dispatched T6, T7, T15 (one message, worktree isolation; briefs scratchpad/brief_T6.md, brief_T7.md, brief_T15.md)
Decision: Phase 3 plan + ledger drafted and parked in scratchpad/p3draft/ (not docs/plans) until Phase 2 closes, so the session-start hook keeps loading the Phase 2 ledger — cost if wrong: scratchpad cleared → redraft
Task T15: implementer report accepted (branch feat/simnba-p2-t15, commits 987acc3..8538595; 663 passed with real DB + BR cache); review dispatched (reviewer-routine)
Task T6: implementer report accepted (branch feat/simnba-p2-t6, commits 987acc3..5d34a3f; 667 passed, 1 skipped; recovery ARI 1.0); real-data smoke (diag only, k≤3, n_init 1) loses to 1-Gaussian full-cov held-out log-lik on both tiers — flagged for review; review dispatched (reviewer, opus)
Task T15: complete (branch feat/simnba-p2-t15, commits 987acc3..8538595, review clean (reviewer-routine approve, 663 passed re-run), 3 parked)
Parked (Minor): T15 real-data red run not captured (synthetic tests are red-capable); test_seasons_are_bound_not_interpolated tests validation not binding (name); _game_rows relies on predicate for wl non-NULL
Task T7: implementer report accepted (branch feat/simnba-p2-t7, commits 987acc3..f64e835; 665 passed, 1 skipped; recovery ARI O 1.000, D 0.987); real-data box smoke: O K=1 beats 1-Gaussian full baseline, D K=2 loses (−9.555 vs −8.974) — flagged for review; review dispatched (reviewer, opus)
Task T6: review 1 changes required (reviewer, opus) — no leakage (held-out fit bit-identical to no-held-out fit); smoke loss is config artifact (full grid: box k=4 tied +0.153, full k=2 tied +0.326 vs 1-Gaussian); I1 untested warning/NaN/raise paths; fix round 1 sent to same implementer with M1 (loss-to-baseline warning), M2 (empty-season warning), M4 (top3 k=1 dedupe), M5, M6, M7 (unique (season, player_id))
Parked (Minor): T6 M3 split_half_ari uses WeightedGMM defaults (clustering API); M8 best_tier column order; M9 commit trailer names Sonnet
Task T6: fix round 1 committed ce7d2bc (674 passed, 1 skipped; 5 red before fix); scoped re-review dispatched (same opus reviewer)
Task T6: complete (branch feat/simnba-p2-t6, commits 987acc3..ce7d2bc, scoped re-review approved after 1 fix round, 5 parked)
Parked (Minor): T6 N1 fit_roles "no requested season" raise untested; N2 (1,tied) label if caller orders tied before full
Task T7: review 1 changes required (reviewer, opus) — I1 map_clusters leakage spy vacuous (mutation not caught); I2 meta train_seasons is global list not tier's; I3 systems_summary.json drops top3/per-season heldout/config; m1 no diff/loss warning; fix round 1 sent to same implementer with m3, m4
Parked (Minor): T7 m2 commit subject 78 chars, trailer names Sonnet
Finding: (T7 reviewer F1) team_features raises on 1979-80 null game-log stats. Orchestrator probe: team game logs have nulls in every 1979-80 row and in 17–23 of 23 team-seasons per season 1980-81…1984-85; complete from 1985-86. Player game logs: oreb/dreb 16–36%, stl/tov 7–22%, blk 3–8%, fg3a 3–7% null per row in 1979-80…1982-83, complete from 1983-84; missingness is partly whole-game, mostly mixed within a game
Finding: player_features._gamelog_totals uses SQL sum(), which skips NULL stats but keeps those games' minutes — implicit zero imputation of early-era box features (violates CLAUDE.md §14 never impute). Pre-existing in merged T4 code
Finding: (T7 reviewer F2, production-shaped probe) full system tier: d≈22–27 with ~300 training team-seasons, so every full/tied configuration has p ≥ n_eff (bic=inf); only diag K≤5 selectable; chosen diag models lose clearly to the K=1 full baseline on held-out (O −35.85 vs −29.11, D −29.30 vs −22.29), split-half ARI 0.28/0.39; box tier on 2013+ picks K=1
Decision: early-era missing game-log stats — players use available-case rates per statistic (games where the stat is recorded), plus a box_coverage disclosure column; teams mark any unit with an incomplete played game undefined (NaN, n_games_incomplete) instead of raising — no imputation; players' missingness is mostly within-game partial, so dropping whole player-seasons would discard 1979-83 almost entirely, while team composites (poss) need every stat in the same game — cost if wrong: if missingness correlates with a player's rates, 1979-83 box features are biased (disclosed via box_coverage); box system tier effectively starts 1985-86
Decision: rejected rebuilding team stats from summed player logs — team rebounds/turnovers are not credited to players, creating a source break at the era boundary — cost if wrong: lose 1983-85 team-seasons from the box system tier
Decision: system mixtures in a learned PCA subspace (Minka MLE q, training rows only; generative density x = m + Ws + e with isotropic residual; held-out log-lik in original space vs K=1 full and PCA-Gaussian baselines) — full/tied covariance otherwise infeasible at ~300 team-seasons in 22–27 dims and diag loses to the baseline — cost if wrong: q too small merges real systems (visible in centroids and held-out comparison); roles unchanged (n ≫ p)
Plan amended (M5 amendments A and B; T16, T17 added; T8 → T17; T9 → T16; T16 → T3, T15); plan_waves re-run, exit 0: W4 T16 ∥ T17, W5 T8, W6 T9, W7 T10, W8 T14
Wave 3 (partial): merged T6 (c950669) and T15 (4bd3198) into feat/simnba-p2; integration gate green with real DB + BR cache (686 passed, ruff, format, mypy clean); T7 in scoped re-review
Task T7: fix round 1 committed 48f59c6 (669 passed, 1 skipped; 4 red before fix; I1 mutation now red); scoped re-review dispatched (same opus reviewer)
Task T7: complete (branch feat/simnba-p2-t7, commits 987acc3..48f59c6, scoped re-review approved after 1 fix round, 1 parked; reviewer corrected its own mutation: real two-sided mapping leak now caught)
Wave 3: complete — T6 (c950669), T15 (4bd3198), T7 (0ba6b98) merged into feat/simnba-p2; integration gate green with real DB + BR cache (704 passed, ruff, format, mypy clean)
Wave 4: dispatched T16, T17 (parallel worktrees; briefs scratchpad/brief_T16.md, brief_T17.md)
Task T16: implementer report accepted (branch feat/simnba-p2-t16, commits f37451d..ee24060; 713 passed with real DB + BR cache); real data: box team-seasons undefined 22/22, 19, 20, 18, 23, 23 of 23 for 1979-80…1984-85, 0 from 1985-86; median player box_coverage 0.60/0.54/0.52/0.79 in 1979-83, 1.0 from 1983-84; review dispatched (reviewer, opus)
Task T16: complete (branch feat/simnba-p2-t16, commits f37451d..ee24060, review clean (reviewer, opus: complete-data outputs bit-identical to old code across tiers; red run reproduced), 5 parked)
Parked (Minor): T16 m1 tracking cs_share/pullup_share use unfiltered sum(fga) (no NULL fga in tracking era); m2 2023-24 real-data reference covers 4 of 10 box features; m3 docstring overstates NULL-min handling (PLAYED_PREDICATE drops the row first → 2-rows raise); m4 no synthetic case for NULL fga with fg3a recorded / NULL fta; m5 trailer names Sonnet
Finding: box_coverage minimum is 0.976 in 1983-84 (one NULL fta row); 1.0 from 1984-85. box_coverage / n_games_incomplete are not carried into roles/systems assignment outputs — T8's early-coverage section reports them instead
Task T17: implementer report accepted (branch feat/simnba-p2-t17, commit 83d2c4a; 709 passed, 2 skipped with DB; 8 red before); real data: Minka q = d−1 on 3/4 models, every side × tier selects K=1, held-out ties both baselines; review dispatched (reviewer, opus)
Finding: box systems trained 1985-86…2023-24 (1177 team-seasons): K=1 (ΔBIC to K=2 ≈ 54 D, 51 O); the same under within-season z-scores (O 18896 vs 18912; D 20110 vs 20142); features near-Gaussian (skew < 0.41, |excess kurtosis| < 0.2) — no discrete team systems at season level
Decision: M5 amendment C — report K=1 as a finding (no override; ΔBIC > 10); systems represented by continuous style axes (training PCA; interpretable count by Horn parallel analysis, B=200 permutations, seeded; sign fixed by largest loading); axis scores for units and segments in systems_assign; T10 names axes not system clusters; Phase 3 system factors become role-specific shrunk slopes on axes — cost if wrong: discrete systems invisible here would still appear as regions of axis space; only user-facing system names are lost
Wave 4 (partial): merged T16 (3c0c532) into feat/simnba-p2; integration gate green (713 passed with real DB + BR cache, ruff, format, mypy clean)
Task T17: review 1 changes required (reviewer, opus) — density, leakage and BIC-on-scores confirmed correct; I1 held-out residual term untested (mutation survives); I2 q=0 and σ²=0 unguarded (sklearn MLE returns 0 on degenerate spectrum); I3 diff_pca warning fires on round-off at K=1 (K=1 on scores ≡ PCA Gaussian by construction; SE alone would not fix it); M1 z_mean = m + Wμ undocumented/untested; M2 grid on scores not documented
Decision: amendment C work (sign convention, Horn parallel analysis pa_axes, axis scores in systems_assign) folded into the T17 fix round — same files and same PCA object; a separate task would conflict on systems.py — cost if wrong: larger fix diff to re-review
Task T17: fix round 1 sent to same implementer (I1, I2, I3 with paired SE columns and K=1 note, M1 keep model mean + document + test, M2, C1–C3)
Parked (Minor): T17 M3 σ² uses sklearn n−1 variance (spec-compliant); M4 PCA-failure test has no red run
Task T17: fix round 1 committed 318ee98 (721 passed, 2 skipped; 12 red before; I1 mutation red); real data pa_axes box D 2, box O 3, full D 4, full O 6; scoped re-review dispatched (same opus reviewer)
Task T17: scoped re-review 1 changes required (reviewer, opus) — I1, I2, I3, M1, M2, C1–C3 resolved; F1 pure-noise PA test asserts a property Horn's mean criterion lacks (reviewer simulation: pa ≥ 1 on 22/40 noise draws, ≥ 3 on 11/40); Mn1 relative σ² guard (float rank tolerance); Mn2 sign-flip untestable since sklearn already flips (add a monkeypatch test); Mn3 expected RuntimeWarning; Mn4 n_permutations validation
Decision: parallel analysis uses the 95th percentile of the permutation null (Glorfeld 1995) instead of the mean — the mean criterion over-extracts on pure noise (evidence above); 95th is the standard conventional level for this test, not a tuned value — cost if wrong: a weak real axis is dropped (it stays in the PCA density; only naming and Phase 3 axes lose it). Plan M5 amendment C updated
Task T17: fix round 2 sent to same implementer (95th-percentile PA, F1 tests, Mn1–Mn4)
Fetch: pbp 2025-26…2007-08 — 19 seasons, 21,579 live requests, 1,230 cache hits (2024-25 from Phase 1), 0 failures, 1 empty (0021201214, cancelled); finished 2026-12-19T07:05:47Z
Finding: backfill2.sh stopped before rotations — `${tier^^}` is bash-4 syntax and macOS /bin/bash is 3.2 ("bad substitution"); rotations resumed with backfill_rot.sh (same approved backfill, sequential, caffeinate) at 07:07Z
Finding: T17 implementer hit the Sonnet 5-hour limit mid fix round 2; resumed via SendMessage after reset
Task T17: fix round 2 committed d1ef920 (724 passed, 2 skipped; 7 red before; noise false-positive 2/20 under 95th-percentile PA; real pa_axes box D 2, box O 2, full D 4, full O 6); scoped re-review 2 dispatched (same opus reviewer)
Task T17: complete (branch feat/simnba-p2-t17, commits f37451d..d1ef920, scoped re-review 2 approved after 2 fix rounds, 3 parked)
Parked (Minor): T17 Mn5 σ² tolerance comment says matrix_rank but uses max(n, d) not d
Wave 4: complete — T16 (3c0c532), T17 (e041d00) merged into feat/simnba-p2; integration gate green with real DB + BR cache (735 passed, ruff, format, mypy clean)
Store: rebuilt 2007-08…2025-26 with full PBP cache — 0 errors, 1475 s wall; games_without_pbp empty for every season 2007-08…2025-26
Decision: T9 runs all system tiers (box, pbp, full) since PBP is complete before T9; T14 reduces to confirming no change is needed (it was only the deferred PBP-tier run) — cost if wrong: none (T14's acceptance criteria are met by T9's run)
Wave 5: dispatched T8 (brief scratchpad/brief_T8.md, updated for T16/T17 fields and style axes)
Task T8: implementer report accepted (branch feat/simnba-p2-t8, commit fe1acb5; 756 passed, 15 skipped; new DB queries checked read-only); review dispatched (reviewer, opus)
Task T8: review 1 changes required (reviewer, opus) — C1 real run crashes in systems._segment_assignments (segment seasons 1979-80, 1983-84, 1984-85 have no fitted box team-seasons; outside T8's files); I1 leftover optional parquet files render sections for unfitted tiers; I2 verdict sentence lacks SE; I3 smoke test fails in worktrees (BR cache path) and was never run; I4 conditional/weak assertions; M1–M8; report length (~340 of 872 lines are system-change lists)
Plan amended: T18 (systems.py: defined segments in seasons with no fitted team-season are counted as unassigned with a warning, not raised) — Depends on T17; T9 → T18; plan_waves exit 0: W5 T8 ∥ T18
Task T8: fix round 1 sent to same implementer (I1–I4, M1–M3, M5, M7, M8, top-20 system changes in report + full list in system_changes.parquet; M4 always compute early coverage; M6 note in docstring)
Wave 5: dispatched T18 (parallel with T8 fix round)
Task T18: implementer report accepted (branch feat/simnba-p2-t18, commit ca63129; 736 passed with DB + BR cache; real box fit with 1498 BR segments completes, 139 undefined, 0 unassigned-no-reference); review dispatched (reviewer-routine)
Task T8: fix round 1 committed cf8ffb2 (783 passed, 1 skipped; 18 red before); scoped re-review dispatched (same opus reviewer)
Task T18: complete (branch feat/simnba-p2-t18, commits 85589e4..ca63129, review clean (reviewer-routine), 2 parked)
Parked (Minor): T18 segment undefined count only in warning text; empty `kept` path (all defined segments in no-reference seasons) untested
Wave 5 (partial): merged T18 into feat/simnba-p2; T8 in scoped re-review
Task T8: complete (branch feat/simnba-p2-t8, commits 3309218..cf8ffb2, scoped re-review approved after 1 fix round; reviewer ran SIMNBA_SLOW smoke on a scratch T8+T18 merge: passed in 169 s, --report-only byte-identical, 574 lines; 2 parked)
Parked (Minor): T8 N1 verdict prints "0.000 nats/unit (SE 0.000)" for |diff| < 0.001 (use .3g); N2 models with pa_axes == 0 count every coach change as hidden with the wrong reason
Wave 5: complete — T18 (6c2214b), T8 (f4f1e9a) merged; integration gate green (784 passed, 1 skipped [SIMNBA_SLOW smoke], ruff, format, mypy clean)
Task T9: started full run `uv run python -m simnba.phase2 --system-tiers box,pbp,full` at 2026-12-19T09:12:19Z (git f4f1e9a)
Task T9: full run finished, exit 0. Wall time 8,497 s (user 3,346 s); git 951f697. Command: phase2 --system-tiers box,pbp,full.
  Roles box: K=7 full, 20,475 units, ARI 0.531; held-out beats K=1 by 0.181 nats/unit.
  Roles shots: K=7, 13,536 units, ARI 0.411; +0.882.
  Roles full: K=4, 5,527 units, max-post 0.974, ARI 0.771; +2.729.
  Systems: K=1 on every side × tier. Held-out O/box loses to the full-cov K=1 by 0.015 nats/unit (SE 0.004, 3.3 SE); D/box loses by 0.0001 (1.5 SE); pbp O and D beat by 0.001.
  pa_axes: box O 2, box D 2, pbp O 3, pbp D 3, full O 6, full D 4.
  Output validation dispatched to reviewer (opus, data:validate-data).
Finding: O/box system model (the PCA-Gaussian on 2 axes) loses to the full-covariance Gaussian on held-out by 0.015 nats/unit (3.3 SE). The style-axis description discards some real covariance in the residual, so the cost is small but significant. Reported in the phase report.
Task T10: complete (a93fc6b). The orchestrator wrote data/reference/cluster_names.csv with 43 names, each with a confidence and evidence, covering role clusters for all tiers, the K=1 system models and every style axis. Report regenerated with --report-only; 0 "unnamed" left.
Decision: T10 names were not reviewed by the user. CLAUDE.md §15 asks Phase 2 to stop for name review, but the user's 2026-12-18 instruction waived it. The names stay hypotheses with a confidence attached, and defensive-scheme words are capped at low. Cost if wrong: a misleading label in reports and the app; renaming means editing the CSV and regenerating.
Task T14: folded into T9 (PBP complete before the run; pbp and full system tiers fitted in the same run)
Task T9: output validation (reviewer, opus, data:validate-data) changes required, no refit needed.
  Checks that pass:
  - No leakage.
  - BIC/ICL reproduce exactly. Pooled held-out reproduces (minutes-weighted for roles).
  - Assignment invariants hold. Early coverage matches.
  - Phase 3 inputs are complete: 17,477/17,477 player-seasons 1985-86…2023-24 have modern_p at their best_tier, and 1,117 box team-seasons per side have axes.
  Important:
  - I1: system-change top-20 lists are dominated by short segments (median 2–7 games).
  - I2: 1980-81…1982-83 box system units are rank-normalised against only 3–5 defined teams, so their scores are not comparable across seasons.
  - I3: the O/box Finding below is wrong.
  Minors 4–8.
Finding (CORRECTS the O/box Finding above):
  - O/box is a PCA-Gaussian with q=4 (pa_axes=2 is only the named/Phase 3 count). The residual's in-sample cost is 0.0005 nats/unit.
  - The 0.015 held-out loss comes from covariance drift in 2024-26 along the 5th eigendirection (fg3a_share +0.44, fta_per_fga −0.61, tov +0.57). Variance there was 0.66 in training and 1.20 held-out, rising steadily since 2005 (0.46 → 1.43), and corr(fg3a_share, fta_per_fga) fell from −0.03 to −0.40.
  - This is an emerging 3PA-vs-FTA trade-off outside the 4-dimensional subspace, not overfitting or missed clusters. Phase 3 and Phase 5 should watch it.
  - D/box's loss (−8.9e-5) is an n/(n−1) σ² artifact; −9.0e-5 is predicted. A tie, not a finding.
Finding: Box O axis 1 is not an era artifact (per-season mean ≤ 1.9e-4, corr with year 0.000)
Finding: (Minor 4) 2007-08…2009-10 have 25% of FGA at exactly (0,0), classed as rim (mostly layups/dunks/tips, but 2007-08 has 62 jumpers and 125 hooks). Paint share steps 0.128 → 0.152 at 2010-11; the within-season transform neutralises the level. Disclosed in the phase report.
Finding: (Minor 5) three_contest_share duplicates opp_fg3a_share (r=0.99998) and double-weights 3PA share in D/full axes; rim_contest_share is mostly location frequency (r=0.82). This is a spec-level redundancy, left for a later feature revision. The T10 name for axes_D_full 2 is changed to "Concedes rim attempts and second chances".
Finding: (Minor 8) the 9 play-type shares sum to 1 in the full tiers, so they are near-dependent after rank-normal (O/full keeps q=d−1). Informational.
Decision: close-out fix for T9 I1, I2 and Minors 6–7 is a renderer-only task (phase2.py report plus system_changes columns), with no refit. 1980-83 box system units are disclosed and flagged in the report, not excluded. Why: K=1 regardless, Phase 3 uses 1985-86+, and they are about 1% of rows. Cost if wrong: early-era axis scores for 12 team-seasons stay incomparable, but they are flagged.
Task T19 (close-out, added): renderer fixes for T9 validation I1 (shift_z ranking + n_games), I2 (early-season disclosure), M6, M7; dispatched to implementer (worktree, branch feat/simnba-p2-t19; files phase2.py, test_phase2.py)
Task T19: implementer report accepted (branch feat/simnba-p2-t19, commit b18a3b1; 8 red then green; 791 passed, 3 skipped with DB; real check: top-10 O/box changes ranked by shift_z, shortest segment 11 games; early table 1979-80…1984-85); review dispatched (reviewer-routine)
Task T19: complete (branch feat/simnba-p2-t19, commit b18a3b1, review approved first pass (reviewer-routine); system-change ranking changed from raw distance to shift_z = distance/√(1/n₁+1/n₂), display only)
Parked (Minor): T19 n_games 0/NaN unguarded in shift_z (invariant holds on real data: min 1, no NaN); partial-season sentence slightly off for seasons with 0 defined
Merge: feat/simnba-p2-t19 into feat/simnba-p2 (2ad230c); report regenerated --report-only; gate green (793 passed, 1 skipped with DB; ruff, format, mypy clean)
Phase 2 Step 4: final whole-branch review dispatched (reviewer, opus; base bee1ad9)
