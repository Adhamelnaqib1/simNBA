# simNBA Phase 4: Benchmarks (F), team projection (G), possession simulator (H)

**Status:** approved 2026-12-21 by the orchestrator under the user's 2026-12-21 answer "Self-approve, run phase" (stop only at the end of Phase 4).
**Feature branch:** feat/simnba-p4, branched from feat/simnba-p3 at 79b56bf (Phase 3 is not merged to main). Worktree `/Users/a/simNBA-worktrees/p4`.
**Task branches:** feat/simnba-p4-t<ID>

## Goal

1. **Style gate.** Refit the Phase 3 system factors with prior-season axes (no own-stat feedback) and decide, by a rule fixed here, whether any style β is used downstream.
2. **Benchmarks (F).** Percentile tables of league-relative team stats for benchmark teams, the thresholds the app will show.
3. **Team projection (G).** Held-out team-season ORtg, DRtg and net rating from actual rosters and actual minutes, with intervals, against last season's rating.
4. **Possession simulator (H).** Monte Carlo games of possessions between five-man lineups, with usage rescaled to 100% per lineup. Win probabilities on held-out games against rating-only baselines (Brier, log loss, calibration plot).

**Success criteria (CLAUDE.md §15, §14):** benchmark table; G and H scored against every named baseline on 2024-25 and 2025-26, reported plainly where they lose; every projection carries an interval and its tiers; recovery tests for every new model.

## User decisions (2026-12-21)
- Benchmark teams: top net rating per season, k from data (no playoff fetch).
- G minutes: actual held-out minutes (a conditional test of the player model).
- Style terms: sensitivity fit first, then a gate; the ablation is used if the gate fails.

## Non-goals
- Era translation (Phase 5). App (Phase 6).
- New fetching. Playoff data. Era-varying possession coefficient c (Phase 3 follow-up): G and H use stint possessions, which match the NBA's own count; F uses season-centred values, which remove the level drift. Recorded as a Decision.
- Forecasting minutes or rotations. Rookie priors other than RAPM's own 0.

## Constraints
- Python 3.12, uv, mypy strict, ruff, pytest. **No new dependencies.** The calibration plot is an SVG written with the standard library.
- **Held-out seasons 2024-25 and 2025-26.** Nothing from them enters a fit, a λ, a σ or a distribution. They enter only as targets and, by the user's choice, as actual minutes and lineups (disclosed as conditional).
- **Training:** RAPM-based parts use the pooled RAPM (2007-08…2023-24). Benchmarks use 1996-97…2023-24 (box game logs, where c was fitted).
- **Seed 42**, recorded in every model and output.
- **Storage (new, no existing table changes):** `models/phase4/`, `outputs/phase4/`, `reports/generated/phase4.md`, `reports/generated/phase4_calibration.svg`. Gate run: `models/phase4/gate/`, `outputs/phase4/gate/`, `reports/generated/phase4_gate.md`.
- **Data tiers:** F box (game logs) + Phase 2 box axes; G and H pbp + rotation (stints, RAPM) + box (usage curve, usage). Every output declares them.

## Skills read during planning
- `superpowers:writing-plans` (structure), `data:statistical-analysis` (percentiles over means, paired/clustered comparisons, calibration, no false precision).

## Model specification

### M1. Style gate (prior-season axes)
- Phase 3 final review I1: the training design uses each unit's own team-season axes, which contain the player's own stats. Fix: replace every team-season's axes by **prior-season axes**, built the way validation already builds them (`factor_validation._system_axes`): the head coach's latest box-tier segment in an earlier season (any team); else the team's previous-season team-season axes; else missing (unit excluded, counted). Full tier has no segments, so only the team fallback applies there.
- Everything else in Phase 3 M2/M3 is unchanged (same λ grid and CV, same movers, same baselines, same clustered SEs). B = 0 for the gate (point fits only); intervals are not needed to decide.
- **Gate rule (fixed now):** style terms are used downstream iff, on box tier, the pooled held-out deviance gain of the model over the ablation is positive with player-clustered z ≥ 1.96 (the project's TIE_Z). Otherwise every downstream part uses the ablation (β ≡ 0) and the report says the system features were excluded by the gate.
- If the gate passes, the orchestrator re-plans (a system-aware box projection task and the trades ablation) before T6. If it fails, the CLAUDE.md §14 trades row is answered as "model = ablation; system features excluded by the gate".

### M2. Benchmarks (F)
- **Unit:** team-season, 1996-97…2023-24 (training) and 2024-25, 2025-26 (held-out check), from `raw_leaguegamelog__t` played games and M1 possessions (`exposure.team_game_poss`).
- **Stats** (each also season-centred, value − the season's mean over teams): ortg, drtg, net, pace; offence and defence four factors efg, tov_pct (tov/poss), orb_pct (oreb/(oreb+opp dreb)), ft_rate (fta/fga); fg3a_rate (fg3a/fga) O and D; Phase 2 box axes O and D (already centred).
- **Benchmark teams:** a team-season is a benchmark team iff its centred net rating is significantly above its season's mean: z = net_c / se ≥ 1.96, with se = SD over its games of per-game net (100·margin/poss) / √games. Evidence for this rule: a 1-D GMM on centred net (832 team-seasons) finds no elite group (BIC K=1 4997.5, K=2 4994.5 as a 60/40 split, K≥3 worse).
- **Table:** percentiles 10, 25, 50, 75, 90 of every centred stat for benchmark teams and for all teams, with counts. The benchmark p10 is the "floor" and p50 the "typical" threshold the app shows.
- **Held-out check:** the share of 2024-25/2025-26 benchmark teams (same rule) whose value lies in the benchmark p10–p90 band, per stat, against the expected 0.80, with a Wilson 95% interval.

### M3. Team projection (G)
- **Actual ratings:** from stints (`data/processed/derived/stints/season=<s>`): team ortg = 100·Σpts/Σposs over its offence rows, drtg the same over its defence rows, net = ortg − drtg.
- **Shares:** player i's offence share = Σ offence poss with i on court / team offence poss (Σ_i = 5); defence share the same. Actual held-out shares (user decision).
- **Projection:** ortĝ = level_2023-24 + home_2023-24/2 + Σ_i s_i^O·O_i; drtĝ = level_2023-24 + home_2023-24/2 − Σ_i s_i^D·D_i; net̂ = ortĝ − drtĝ. O_i, D_i are pooled RAPM; a player the fit never saw contributes 0 (the ridge prior) and the unseen share is reported. No calibration weights.
  - **Amended 2026-12-21 at T4:** the formulas above leave out the opponent's lineup terms. Because the possession-weighted mean RAPM of players who play is positive, mean net̂ came out +6.7 on 2024-25. The corrected formulas, with O_T = Σ_i s_i^O·O_i, D_T = Σ_i s_i^D·D_i, and Ō, D̄ their possession-weighted means over the season's teams (a league-average opponent), are: ortĝ = level + home/2 + O_T − D̄; drtĝ = level + home/2 + Ō − D_T. The unseen share is a fraction of on-court possessions (0–1).
- **Interval:** for each of B = 100 game-bootstrap RAPM draws (seed 42), the team sum; a player absent from a draw uses his point estimate. Add the season sampling noise N(0, σ²_ts), σ²_ts = Var over a team-season's games of per-game rating / games, pooled over training seasons 2007-08…2023-24 (one σ per rating). 2.5/97.5 percentiles of draw + noise (seeded). Held-out empirical coverage is reported.
- **Baselines:** (B1) last season's actual rating (2023-24 for 2024-25, 2024-25 for 2025-26); (B1s) 2023-24 rating for both targets (same information as the model).
- **Metric:** RMSE over team-seasons of ortg, drtg, net, and of season-centred ortg, drtg (level drift removed); paired squared-error difference model − baseline with a team-clustered SE (30 clusters); per target season and pooled.

### M4. Possession simulator (H)
- **Lineups:** each team's held-out season lineups from its stints, weighted by offence possessions (when on offence) and defence possessions (when on defence). Each possession samples one offence lineup and one defence lineup independently from these weights. The game's own stints are included (about 1% of a season; disclosed).
- **Expected points per possession:** μ = (level_2023-24 + h·home_2023-24 + Σ_{i∈L} O_i − Σ_{j∈M} D_j + U(L)) / 100, h = 1 for the home offence. O, D come from one RAPM bootstrap draw per simulation (draw b = sim mod B), so parameter uncertainty enters.
- **Usage rescale (CLAUDE.md §14):** u_i = player's usg (fraction) in his latest training season ≤ 2023-24; u'_i = u_i / Σ_{j∈L} u_j (sums to 1). a_i = (fga + k·fta) / (fga + k·fta + tov) in that season (k from the usage curve). U(L) = 100 · Σ_i u'_i · a_i · 2 · (g(u'_i) − g(u_i)), g the Phase 3 usage curve (fraction units). A lineup with any player lacking usage gets U = 0 and is counted. No new weight: the curve is used as fitted.
- **Points distribution:** π_s(k), k = 0…4, the season's share of offence stint rows with exactly 1 possession and k points, pooled over training seasons 2007-08…2023-24. Each possession's points ~ exponential tilt of π: p_k ∝ π_k·e^{θk}, θ solved so Σ k·p_k = μ (precomputed on a μ grid, interpolated). μ outside the reachable range is clipped and counted.
- **Game:** possessions per team = round(mean of both teams' actual possessions per game this season, from stints). A tie plays overtime: round(poss·5/48) more each, until decided. n_sims = 2,000 per game, seeded per game (`np.random.SeedSequence(42).spawn`). Output: home win probability, mean margin, 2.5/97.5 margin.
- **Baselines (fitted on training games only):**
  - (R1) rating-only logistic: P(home win) = logistic(a + b·(net_prev,home − net_prev,away)), net_prev = the team's previous-season stint net rating; fitted on 2008-09…2023-24 games.
  - (R2) same-information normal approximation: P = Φ((Δnet̂·pace/100 + hca)/σ_m), Δnet̂ from M3's projection of both teams, pace as in the game; hca and σ_m = mean and SD of home margin minus its rating prediction on training games (2008-09…2023-24, using that season's actual stint ratings).
  - (H0) the simulator with U ≡ 0 (usage ablation).
- **Metrics:** Brier score and log loss per target season and pooled; paired difference vs each baseline with a game-level SE and a team-clustered SE; reliability table (10 equal-width bins: count, mean predicted, observed share); calibration SVG for H, R1, R2.
- **Sanity:** simulated margin SD vs actual margin SD on held-out games; mean simulated ppp vs actual.

## Tasks

### T1 — Prior-season axes and a `--axis-source` option for the Phase 3 factor runner
- **Files:** `src/simnba/system_factors.py`, `src/simnba/phase3.py`, `tests/test_system_factors.py`, `tests/test_phase3.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `prior_axes(systems_assign: pd.DataFrame, system_tier: str) -> pd.DataFrame` in `system_factors.py`: returns a copy of systems_assign whose `team_season` rows of `system_tier` carry M1 prior-season axes, plus a `prior_source` column ("coach_segment", "team_fallback", "none"; axes NaN for "none"). Reuses or shares the logic of `factor_validation._system_axes` (no second copy of the rule).
  - [ ] Tests: synthetic systems_assign where a coach moves teams (coach source picks his latest earlier segment on the old team), a new coach (team fallback = team's t−1 axes), a first season ("none", NaN, then excluded by `build_design` as missing_axes); no row ever uses its own season's axes.
  - [ ] `python -m simnba.phase3 --axis-source {own,prior}` (default own, output unchanged: existing tests pass unchanged). With prior, the factor part builds designs from `prior_axes(...)`; the value is recorded in the factors summary and in every factor model JSON, and the report states it.
- **Tests:** `uv run pytest -q tests/test_system_factors.py tests/test_phase3.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical design change)
- **Skills for the brief:** superpowers:test-driven-development, engineering:testing-strategy

### T2 — RAPM bootstrap draws
- **Files:** `src/simnba/rapm.py`, `tests/test_rapm.py`
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `bootstrap_rapm_draws(stints, fit, *, B=100, seed=SEED) -> tuple[np.ndarray, np.ndarray]` returns the (B × players) O and D draw matrices (NaN for a player absent from a draw), players in `fit.table` order. `bootstrap_rapm` is rebuilt on it and its output is unchanged (test compares to the old function's output on the synthetic fixture).
  - [ ] Test: same seed gives identical draws; draw means are near the point estimates on the synthetic recovery fixture.
- **Tests:** `uv run pytest -q tests/test_rapm.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine` (escalate if the refactor changes numerics)
- **Skills for the brief:** superpowers:test-driven-development

### T3 — Benchmarks (F)
- **Files:** `src/simnba/benchmarks.py` (new), `tests/test_benchmarks.py` (new)
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `team_season_stats(con, seasons, coef) -> pd.DataFrame`: one row per (season, team_id) with the M2 stats, their `_c` centred versions, `games`, `net_se`, `net_z`. Played games only (`games.PLAYED_PREDICATE`); opponent stats by self-join on game_id; SQL parameters bound, never formatted.
  - [ ] `add_axes(stats, systems_assign) -> pd.DataFrame`: merges box-tier team-season axes O and D (`axis_o_<j>`, `axis_d_<j>`); missing axes stay NaN (never filled).
  - [ ] `is_benchmark(stats) -> pd.Series[bool]`: net_z ≥ 1.96 (`TIE_Z`, imported, not retyped).
  - [ ] `benchmark_table(stats, mask, qs=(0.1,0.25,0.5,0.75,0.9)) -> pd.DataFrame` long table: stat, group (benchmark/all), q, value, n.
  - [ ] `heldout_coverage(table, heldout_stats) -> pd.DataFrame`: per stat, n, share inside benchmark p10–p90, Wilson 95% interval.
  - [ ] Tests: synthetic seasons with planted elite teams (they and only they pass the z rule; a high-net team with huge game variance fails); centred columns sum to 0 per season; percentiles match numpy on a planted distribution; coverage of a draw from the same distribution ≈ 0.80 (tolerance stated); real 2023-24 (DB test, skipped without `SIMNBA_DUCKDB` like the existing DB tests): 30 teams, Σ net·poss ≈ 0.
- **Tests:** `uv run pytest -q tests/test_benchmarks.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical method)
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries, data:statistical-analysis

### T4 — Team projection (G)
- **Files:** `src/simnba/projection.py` (new), `tests/test_projection.py` (new)
- **Shared resources:** none
- **Depends on:** none (consumes the `bootstrap_rapm_draws` output shape only: O, D as B × players arrays plus a player-id list)
- **Acceptance criteria:**
  - [ ] `team_ratings(stints) -> pd.DataFrame` (season, team_id, poss_o, pts_o, poss_d, pts_d, ortg, drtg, net, games).
  - [ ] `oncourt_shares(stints) -> pd.DataFrame` (season, team_id, player_id, share_o, share_d); Σ shares = 5 per team-season and side.
  - [ ] `rating_noise_sd(stints) -> dict[str, float]` (M3 σ for ortg, drtg, net, pooled over the given seasons).
  - [ ] `project_teams(shares, rapm_table, level, home, draws_o, draws_d, draw_players, noise_sd, *, seed=42) -> pd.DataFrame` (season, team_id, ortg_hat, drtg_hat, net_hat, each with _lo/_hi, unseen_share_o, unseen_share_d).
  - [ ] `validate_projection(proj, actual, baselines: Mapping[str, pd.DataFrame]) -> pd.DataFrame`: M3 metrics, per target season and pooled, with team-clustered SE of the paired difference and interval coverage.
  - [ ] Tests: synthetic stints with planted player effects and no noise: projection with the true effects reproduces the actual team ratings exactly (aggregation identity, 1e-9); shares sum to 5; an unseen player contributes 0 and raises unseen_share; intervals widen when draws spread; clustered SE equals a hand computation on a 3-team example.
- **Tests:** `uv run pytest -q tests/test_projection.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical method)
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis, engineering:testing-strategy

### T5 — Possession simulator (H)
- **Files:** `src/simnba/simulator.py` (new), `tests/test_simulator.py` (new)
- **Shared resources:** none
- **Depends on:** none (consumes the same draw shape as T4; the usage curve via `UsageCurve.predict`)
- **Acceptance criteria:**
  - [ ] `points_distribution(stints) -> np.ndarray` (π over 0..4 from single-possession offence rows; rows with > 4 points are counted and dropped).
  - [ ] `tilt(pi, mu) -> np.ndarray` (exact mean match, vectorised over mu; clipping counted by the caller).
  - [ ] `lineup_table(stints) -> pd.DataFrame` (season, team_id, side, p1..p5 sorted, weight).
  - [ ] `usage_adjustment(lineups, usage: pd.DataFrame, curve: UsageCurve) -> np.ndarray` (M4 U(L) per 100; 0 and counted for lineups with a player lacking usage). `usage` columns: player_id, usg, a.
  - [ ] `simulate_games(games, lineups, o_draws, d_draws, players, level, home, pi, pace, *, n_sims=2000, seed=42, use_usage=True) -> pd.DataFrame` (game_id, p_home, margin_mean, margin_lo, margin_hi).
  - [ ] `fit_rating_logistic(train_games) -> tuple[float, float]` and `normal_approx(...)` for R1 and R2; `score_probs(frame, cols) -> pd.DataFrame` (Brier, log loss, paired diffs with game-level and team-clustered SE, reliability bins).
  - [ ] Tests: tilt mean exact and θ=0 returns π; two identical teams on a neutral court → p ≈ 0.5 (tolerance from n_sims); a planted +10 per-100 offence edge gives the analytic win probability within Monte Carlo error; U = 0 when the lineup's usages already sum to 1 (u'_i = u_i); usage rescale sums to 1; seeded runs identical; logistic recovers planted a, b.
- **Tests:** `uv run pytest -q tests/test_simulator.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical method, simulation)
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis, engineering:testing-strategy

### T6 — Run the style gate
- **Files:** none
- **Shared resources:** `models/phase4/gate/`, `outputs/phase4/gate/`, `reports/generated/phase4_gate.md`
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] `uv run python -m simnba.phase3 --parts factors --axis-source prior --B-factors 0 --models-dir /Users/a/simNBA/models/phase4/gate --outputs-dir /Users/a/simNBA/outputs/phase4/gate --report /Users/a/simNBA/reports/generated/phase4_gate.md` exits 0 (canonical data paths as in Phase 3).
  - [ ] Gate result (pooled box model − ablation gain, clustered SE, z, verdict) recorded in the ledger as a Finding, plus the coach/team/none source counts.
- **Tests:** the command above
- **Model:** orchestrator (opus)
- **Reviewer:** `reviewer` (`data:validate-data`)
- **Skills for the brief:** data:validate-data

### T7 — Phase 4 runner and report
- **Files:** `src/simnba/phase4.py` (new), `tests/test_phase4.py` (new)
- **Shared resources:** `models/phase4/`, `outputs/phase4/`, `reports/generated/phase4.md`, `reports/generated/phase4_calibration.svg`
- **Depends on:** T2, T3, T4, T5, T6
- **Acceptance criteria:**
  - [ ] `python -m simnba.phase4 [--parts benchmarks,projection,sim] [--report-only] [--n-sims 2000] [--B 100]` with Phase 3's dir/seed flags. Loads the pooled RAPM (refit with `fit_rapm(train_stints, lams=[saved lam])`, asserting the table equals `outputs/phase3/rapm_pooled.parquet` within 1e-8), draws via `bootstrap_rapm_draws`, the usage curve, Phase 2 axes, stints for 2007-08…2025-26.
  - [ ] Writes parquet outputs (benchmark table, coverage, projections, projection validation, game probabilities, sim scores, reliability bins), model JSONs (seed, tiers, training seasons, git commit, n_sims, B, gate verdict) and the report: per part the tiers, the headline against every baseline (a loss stated in the first line), intervals, counts (unseen shares, U=0 lineups, clipped μ, >4-point rows), the gate result and the trades/signings statement, the conditional-minutes disclosure, and the calibration SVG (dataviz palette; no new dependency).
  - [ ] `--report-only` re-renders byte-identically.
  - [ ] Tests: tiny synthetic end-to-end (fixture DB or frames) through all parts; report contains each headline; SVG is well-formed XML with one series per predictor.
- **Tests:** `uv run pytest -q tests/test_phase4.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`
- **Skills for the brief:** superpowers:test-driven-development, dataviz, superpowers:verification-before-completion

### T8 — Run Phase 4
- **Files:** none
- **Shared resources:** `models/phase4/`, `outputs/phase4/`, `reports/generated/phase4.md`, `reports/generated/phase4_calibration.svg`
- **Depends on:** T7
- **Acceptance criteria:**
  - [ ] `uv run python -m simnba.phase4` exits 0 on canonical paths; wall time, row counts and every headline recorded in the ledger; a loss to a baseline recorded as a Finding.
  - [ ] Output validation by `reviewer` with `data:validate-data`.
- **Tests:** the command above; `uv run pytest -q`
- **Model:** orchestrator (opus)
- **Reviewer:** `reviewer` (`data:validate-data`)
- **Skills for the brief:** data:validate-data

### T9 — Report disclosures from the T8 output validation (added 2026-12-21)
- **Files:** `src/simnba/phase4.py`, `tests/test_phase4.py`
- **Shared resources:** none (renderer only; `reports/generated/phase4.md` is regenerated with `--report-only`, no refit)
- **Depends on:** T8
- **Acceptance criteria:**
  - [ ] I1: a computed sentence for each season: the raw ortg/drtg offset (mean actual − projected), the league points per 100 stint possessions against 2023-24, and the projection's own league level (the poss_o-weighted mean of ortg_hat). It names unseen players at 0 as the cause and says which per-season losses and raw-coverage drops the offset explains. The report defines `_c`.
  - [ ] I2: the simulator's expected points per 100 possessions excluding U (the poss_o-weighted ortg_hat), set against the actual for each season, replaces "the tilt fixes each possession's mean".
  - [ ] Minors m1–m5 from the validation: the cause of the mean-margin excess, margin-interval coverage with Wilson interval and the iid-possession reason, a calibration statistic (logistic recalibration slope and intercept with SE, or Spiegelhalter z), the "consistent with" wording, the R1/R2 training seasons, and training games without stints.
  - [ ] Every new sentence is computed from saved outputs and pinned by a test; `--report-only` stays byte-identical.
- **Tests:** `uv run pytest -q tests/test_phase4.py`; full gate
- **Model:** sonnet (implementer)
- **Reviewer:** `reviewer` (statistical disclosures)
- **Skills for the brief:** superpowers:test-driven-development, data:validate-data

### T10 — Final-review report fixes (added 2026-12-21)
- **Files:** `src/simnba/phase4.py`, `tests/test_phase4.py`
- **Shared resources:** none (renderer only; report regenerated with `--report-only`)
- **Depends on:** T9
- **Acceptance criteria:**
  - [ ] The projection headline is built from every pooled rating row and every per-season loss (beats/ties/loses), so ties and losses are in the first line (§12).
  - [ ] Benchmarks section: one computed or static sentence that benchmarks use the box M1 possession count while G/H use stint possessions, so the two are not directly comparable.
  - [ ] "calibrated" is reworded to "no evidence of miscalibration at n = …"; the simulator headline gets the clause that it sees actual held-out lineups and pace, which R1 does not, and that R2 has the same information.
  - [ ] R2 disclosure: hca and σ are fitted against in-sample season ratings, so R2 is over-confident out of sample.
  - [ ] Wording: the home term is named as the pooled RAPM's 2023-24 (TRAIN_LAST) home term, and R1's intercept is not called a mean.
  - [ ] Each change is pinned by a test, and `--report-only` stays byte-identical.
- **Tests:** `uv run pytest -q tests/test_phase4.py`; full gate
- **Model:** sonnet (implementer)
- **Reviewer:** `reviewer` (scoped)
- **Skills for the brief:** superpowers:test-driven-development, superpowers:verification-before-completion

## Dependency analysis
- T1 edits system_factors.py and phase3.py; T2 edits rapm.py; T3, T4, T5 create new modules. Disjoint files and resources: **independent**, one wave (cap 4, so the scheduler splits it).
- T6 consumes T1's flag: **sequential**.
- T4 and T5 consume only the draw-array shape that T2 defines in this plan (interface fixed here), so they run beside T2; T7 wires the real function: **sequential** after T2–T6.
- T8 consumes T7: **sequential**.
- T9 (added after T8) changes the renderer in phase4.py, which T7 created, and needs T8's outputs: **sequential** after T8.
- T10 (final-review fix) edits the same renderer: **sequential** after T9.
- No live API access anywhere.

## Execution waves
| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Prior-season axes and a `--axis-source` option for the Phase 3 factor runner, T2 RAPM bootstrap draws, T3 Benchmarks (F), T4 Team projection (G) | — |
| 2 | T5 Possession simulator (H), T6 Run the style gate | W1 |
| 3 | T7 Phase 4 runner and report | W2 |
| 4 | T8 Run Phase 4 | W3 |
| 5 | T9 Report disclosures from the T8 output validation (added 2026-12-21) | W4 |
| 6 | T10 Final-review report fixes (added 2026-12-21) | W5 |

## Live API budget
None.

## Risks and open questions
1. **Rookies at RAPM 0.** RAPM's prior is the fitted population mean, above a typical rookie. Teams with many unseen minutes will be over-projected; the report shows the residual against unseen share. A learned rookie prior is a later option, not done now.
2. **Simulator vs R2.** H and R2 share the ratings; H can only win through the lineup mix, the points distribution and usage. A tie with R2 is a likely, reportable result.
3. **Single-possession stints** are short and may misstate π's shape; the margin-SD sanity check shows it.
4. **Gate likely fails** (Phase 3 ablation z −2.7). Then the trades row is answered by the gate, as planned.

## Verification plan
```
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
python3 .claude/tools/plan_waves.py docs/plans/2026-12-21-simnba-p4-benchmarks-projection-sim.md --max-parallel 4
uv run python -m simnba.phase4 --report-only   # byte-identical re-render after T8
```
