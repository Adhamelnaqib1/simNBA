# simNBA Phase 3: System factors (C), usage–efficiency curve (D), RAPM (E)

**Status:** draft 2026-12-19. User instruction 2026-12-18: "do not stop for any decisions, make them and record them. finish this phase and start the next". Under it the orchestrator approves this plan and records that in the ledger.
**Feature branch:** feat/simnba-p3, branched from feat/simnba-p2 once Phase 2 has finished.
**Task branches:** feat/simnba-p3-t<ID>

## Goal

Estimate three things, each with intervals, identification counts and comparisons against named baselines:

1. **System factors** `w(r, j, s) = exp(β_{r,j,s})`: how much a +1 SD shift of team style axis j changes the per-100 rate of stat s for a player in role r (Phase 2 M5 amendment C: no discrete systems, so style axes replace system clusters). They are fitted, and shrunk toward 1.0.
2. **The usage–efficiency curve:** how a player's scoring efficiency moves when their usage moves.
3. **Single-season and multi-season RAPM:** offensive and defensive.

**Success criteria (CLAUDE.md §15, Phase 3):**
- the system-factor table for the main role × style-axis terms;
- identification counts for every role × style-axis term (CLAUDE.md §14's system × role cells; Phase 2 found no discrete systems, so axes replace cells);
- every model passes a synthetic recovery test;
- the held-out comparisons below, reported plainly even where a model loses.

## Non-goals

- Team projection, benchmarks and the simulator. Those are Phase 4.
- Era translation. That is Phase 5.
- The trade and signing ablation (CLAUDE.md §14's "same model without system features"). It needs Phase 4's team projection. Phase 3 delivers the parts that ablation will use.
- New fetching. This phase uses the approved backfill only. RAPM for seasons without cached rotation data is "pending data".

## Constraints

- **Toolchain:** Python 3.12, uv, mypy strict, ruff, pytest. **No new dependencies.** Use scipy (`optimize`, `sparse`), scikit-learn (`Ridge`, `GroupKFold`), numpy and pandas only.
- **Held-out seasons: 2024-25 and 2025-26** (fixed in Phase 2). Nothing from them enters any fit, λ choice or bootstrap.
- **Phase 2 assignments are inputs.** Use the modern role probabilities (`modern_p_*`) and the team style-axis scores (`axis_*`), so every era shares one design space.
  - The role for player-season t comes from `roles_assign` at the player's `best_tier`.
  - The system is the team-season's **box-tier** style-axis scores (`axis_*` of `systems_assign`, tier `box`) for each side. Axes are tier-specific PCA bases, so mixing tiers across eras would mix coordinate systems; the box tier is the one space defined from 1985-86 to 2025-26. A sensitivity fit on 2013-14+ with the full-tier axes is reported beside it.
  - Where a prediction needs a role or system, it uses the **previous** season's assignment (see M3), because season-t assignments are built from season-t stats.
- **Data tiers:**

  | Model | Tiers |
  |---|---|
  | System factors | box game logs for counts and exposure; Phase 2 roles and box-tier style axes (1985-86+, the first season with defined box team-seasons) for the design; full-tier axes (2013-14+) for the sensitivity fit |
  | Usage curve | box + advanced `usg_pct` (1996-97+); PBP free-throw trips (2007-08+) for the attempt coefficient |
  | RAPM | PBP + GameRotation (2007-08+), and only for seasons where both are cached |

  Every output declares its tiers.
- **Seed:** 42, recorded in every model.
- **Storage (new):**
  - `models/phase3/*.json`;
  - `outputs/phase3/*.parquet`;
  - `reports/generated/phase3.md`;
  - stints at `data/processed/derived/stints/season=<s>/data.parquet`.

  `derived/` is a new directory beside `raw/`. The store only scans `raw/`, so no existing table, view or layout changes.

## Skills read during planning
- `data:statistical-analysis`: overdispersed counts, ranges rather than point claims, grouped cross-validation to avoid leakage.
- `superpowers:writing-plans`: plan structure.

## Model specification

### M1. Exposure (possessions)
- Team possessions per game: `poss_g = fga + c·fta − oreb + tov`, with `c` from `team_features.fit_possession_coef` on training seasons 1996-97…2023-24.
- A player's on-court possessions in a game: `poss_ig = poss_g · 5 · min_ig / Σ_j min_jg`, where the sum is over the team's players in that game, so the on-court shares sum exactly to the team's possessions and overtime is handled. (Amended 2026-12-19: game log P stores whole minutes, so Σ_j min_jg is 238–242 for regulation games in 2023-24, not the team row's 240; dividing by the team row's minutes would make the shares miss the team total.)
- A player-season's exposure is `Σ_g poss_ig`. Only played games count (T15's predicate).

### M2. System-factor GLM (one fit per stat s)
- **Stats:** `fga, fg3a, fta, ast, oreb, dreb, tov, stl, blk, pf, pts` from game log P.
- **Unit:** player-team-season (a traded player's stints are separate units), with exposure from M1.
- **Model:**

  log E[y_u] = log(poss_u / 100) + α_{i(u)} + δ_{t(u)} + a₂·age_u² + Σ_{r,j} x_{u,r,j} · β_{r,j}

  (Amended 2026-12-19 after the T2 review: linear age is dropped. age = season − birth year is an exact linear combination of the player and season effects, the age–period–cohort identity, exactly before 1996-97 and nearly after, so a₁ is not identified. The ageing curvature a₂ is identified and kept; the linear ageing trend is absorbed by α and δ.)

  - α_i: a player effect, unpenalized; it is the player's talent across seasons.
  - δ_t: a league-season effect.
  - Age comes from `leaguedashplayerstats__base.age` (1996-97+). Before then it is the season start year minus the birth year from `commonteamroster`; rows with no age are excluded and counted.
  - `x_{u,r,j} = p_r(player-season) · axis_j(team-season, side)`: the player's modern-role probability times the team's score on style axis j (Phase 2, M5 amendment C: BIC found no discrete team systems, so systems are continuous PCA style axes; j = 1…pa_axes of the **box** system tier for every season, per the Constraints decision; the 2013-14+ sensitivity fit uses the full-tier axes instead).
  - So w_{r,j} = exp(β_{r,j}) is the multiplicative factor on stat s for a role-r player per +1 unit of team style axis j. (Amended 2026-12-20, Phase 3 final review C1: Phase 2 axes are raw, unwhitened PCA scores, so one unit is not one SD (training SDs 1.07–2.62). The report's "w at ±1 SD" is exp(±β·sd_j), where sd_j is the SD of axis j over the distinct team-season rows of the fit's training design (the regressor's own distribution; amended at T21 review); intervals map as w_lo^sd_j, w_hi^sd_j. β, the fits and the validation are unchanged.) A team at the league-average style (all axes 0) has factor 1.0 for every role.
  - **Side:** `dreb, stl, blk, pf` use the team's D system; everything else uses the O system.
- **Likelihood:** Poisson pseudo-likelihood, which gives consistent means under overdispersion.
  - Overdispersion is estimated as φ = Pearson χ² / (n − p) and reported.
  - Intervals: a player-cluster bootstrap, B = 200, seed 42. Resample players, refit at the selected λ, and take the 2.5–97.5% percentiles of w = exp(β). The width therefore reflects overdispersion and within-player correlation.
- **Shrinkage:** an L2 penalty `λ·Σβ²` on β only. β = 0 means w = 1.0.
  - λ comes from a grid of 10 log-spaced values, 1e-2…1e3 times n_units/1000. (Amended 2026-12-20, T13: that grid never shrank much, about 0.98 at its maximum. The grid is now (median_j I_j / 2) × 10^{−3…2} in half-decade steps, 11 values, where I_j is the within-player Fisher information of β column j at the player-rate start, so the shrink factor I/(I+2λ) spans about 0.999 to 0.0099. In each fold, players whose training rows are all zero have those rows dropped (exact in the limit) and their held-out rows excluded and counted.) The grid only brackets the choice; λ itself is chosen by 5-fold GroupKFold **by player-team-season unit** on training seasons, minimizing mean held-out Poisson deviance. (Amended after the T2 review: grouping by player would hold out a player's α, so held-out deviance would score between-player talent, not the within-player system terms β that M3 validates. With unit grouping each held-out unit's α is estimated from the player's other units. Held-out rows touching a column that is empty in the training fold are excluded from that fold's score and counted.)
  - The penalty is on the summed negative log-likelihood, so λ is a fixed prior precision and carries over unchanged between fold sizes, the full fit and bootstrap samples.
  - If the selected λ is at a grid edge, the report says so.
- **Solver:** scipy L-BFGS-B on the exact penalized negative log-likelihood, with a sparse design and an analytic gradient. Convergence is checked.
- **Identification (CLAUDE.md §14):**
  - For each term (r, j), `n_movers` = the number of players with role-r probability ≥ 0.5 in at least two training player-team-seasons on different teams or under different head coaches. Also `axis_shift_sd` = the exposure-weighted SD of their within-player change in axis_j, which is the variation that identifies β_{r,j} separately from α_i.
  - Also report the soft exposure mass of role r.
  - Terms with `n_movers < 20` are **flagged** in the report. This is a reporting threshold only, never a model weight. Shrinkage already keeps sparse terms near 1.0.
- **Main terms:** the roles covering at least 80% of training exposure, sorted by mass, × every axis. The report prints these as w at axis = −1 and +1 with intervals, and the full table goes to parquet.

### M3. System-factor validation (CLAUDE.md §14 table)
- **Targets:** held-out movers. These are players in 2024-25 (one season ahead) or 2025-26 (two seasons ahead) whose team, or whose team's head coach, differs from their last training season (2023-24). The target is the per-100 rate of each stat, weighted by possessions.
- **Model prediction:** exp(α_i + δ_{2023-24} + age terms at the target age + Σ x·β).
  - The role is the player's 2023-24 role.
  - The system is the new head coach's most recent training-season axis scores for that side, on any team. If the coach has no training season, it is the new team's 2023-24 axis scores.
  - Coach identity comes from Basketball-Reference segments (the first segment's coach). It is known before the season starts.
- **Baselines:**
  - (B1) carry over the 2023-24 per-100 rate;
  - (B2) B1 × (new team's 2023-24 pace / old team's 2023-24 pace).
- **Metrics:** possession-weighted RMSE of per-100 rates and mean Poisson deviance (predicted count = rate × actual possessions), per stat and pooled.
- **Ablation:** the same GLM with β ≡ 0, which shows what the system features add.
- Players without a 2023-24 row are excluded and counted.

### M4. Usage–efficiency curve
- **Efficiency:** `eff = pts / (2·(fga + k·fta))`.
  - k is the free-throw trips coefficient: a least-squares fit, on training seasons 2007-08…2023-24, of PBP-counted scoring trips against FTA, per player-season.
  - It replaces the conventional 0.44 with a fitted value. Fitting it once over the PBP era and applying it to every season is disclosed.
- **Unit:** player-season (1996-97+, where `usg_pct` exists), weighted by attempts `fga + k·fta`.
- **Model:** `eff_it = α_i + δ_t + g(usg_it) + a₂·age²`, so the curve is identified within player. (Amended 2026-12-19 after the T3 review: linear age is dropped for the same age–period–cohort reason as M2. The bootstrap re-runs basis selection in every draw, so the band includes basis uncertainty; the point estimate stays the CV argmin.)
  - g is chosen from {linear, quadratic, natural cubic spline with 3 interior knots at weighted usage quantiles 25/50/75} by GroupKFold (by player) weighted MSE.
  - Fitted by weighted least squares with player and season fixed effects (sparse lsqr).
- **Interval:** a player-cluster bootstrap (B = 200) band for g, and the slope at the median usage.
- **Caveat stated in the report:** the usage–efficiency relationship is endogenous (coaches give usage to hot shooters), so the curve is descriptive within a player, not causal.
- **Validation:**
  - Targets: held-out 2024-25 player-seasons with a 2023-24 season.
  - Model: Δeff = g(usg_2024-25) − g(usg_2023-24).
  - Baseline: Δeff = 0 (carry over).
  - Metric: attempt-weighted RMSE of eff_2024-25.
  - This is a conditional test of the curve's shape: it uses actual held-out usage, which Phase 4's 5-man rescaling will supply.

### M5. Stints
- **Source:** GameRotation `in_time_real` and `out_time_real` (tenths of a second of elapsed game time) for both teams give the 10 players on court as a step function of elapsed time.
- PBP V3 events are placed at elapsed time from (period, clock). Elapsed time is 4×720 s for regulation, then 300 s per overtime period.
- **Points** come from changes in `score_home`/`score_away`, attributed to the stint whose interval contains the event. Ties at a boundary go to the earlier stint for events at exactly the substitution time, except free throws, which go to the stint on court when the foul was committed. If that cannot be determined, the event goes to the earlier stint and the case is counted.
- **Possessions per team per stint:** possession-ending events. These are:
  - a made FG not followed by an and-one FT;
  - the last FT of a trip, when made;
  - a defensive rebound;
  - a turnover;
  - end of period.

  Team rebounds and dead-ball events follow PBP V3 `action_type` and `sub_type`.
- **Checks** (tests and report): stint points sum to the final score for every game, exactly. Per-game possessions equal the M1 formula's within a reported tolerance (a diagnostic, not a model parameter).

### M6. RAPM
- **Stint rows** (both directions): y = 100 · pts_off / poss_off for each stint and offence, with weight poss_off.
- **Design:** +1 for the 5 offensive players (O columns), +1 for the 5 defensive players (D columns), and a home-offence indicator. Fit with `sklearn.linear_model.Ridge` (sparse, sample_weight) with an intercept.
  - O-RAPM = the O coefficient.
  - D-RAPM = −(the D coefficient), so positive means good.
- **λ:** one per fit, by 5-fold GroupKFold by game, over a log grid that only brackets the choice (it reports a grid-edge hit).
- **Fits:**
  - one per season (each cached season with rotations, 2007-08+);
  - one pooled fit over all training seasons, with a player effect per player.
- **Recovery test:** synthetic stints with planted player effects; correlation with the truth ≥ 0.9 and correct sign of the home effect.
- **Validation:** fit on the training seasons that have rotations; predict 2024-25 stint efficiency margins.
  - Baselines: (B1) intercept only (league average); (B2) each team's 2023-24 net rating, split equally over the lineup.
  - Metric: possession-weighted RMSE of the stint margin. RAPM is expected to beat B1 only narrowly at stint level; whatever happens is reported.
- **Intervals:** for the pooled fit, a bootstrap by game (B = 100, seed 42), giving percentile intervals per player. Players under 500 training possessions are flagged as low-information. That is a reporting label; shrinkage does the modelling.

## Tasks

### T1 — Possession exposure per player-team-season
- **Files:** `src/simnba/exposure.py` (new), `tests/test_exposure.py` (new)
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `player_exposure(con, seasons, coef) -> DataFrame`: one row per (season, player_id, team_id), with `poss`, `minutes`, `games` and the M2 stat counts (`fga, fg3a, fta, ast, oreb, dreb, tov, stl, blk, pf, pts`). Played games only (`games.PLAYED_PREDICATE`).
  - [ ] `team_game_poss(con, seasons, coef) -> DataFrame` (season, game_id, team_id, poss, team_min).
  - [ ] `player_age(con, seasons) -> DataFrame` (season, player_id, age), from `leaguedashplayerstats__base.age` where present, else roster birth date. If neither exists, the row is absent.
  - [ ] Tests:
    - synthetic: the five on-court shares sum to team possessions, and overtime is handled;
    - real 2023-24: the sum over players of poss/5 equals the team's possessions within 1e-6.
- **Tests:** `uv run pytest -q tests/test_exposure.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries

### T2 — Penalized Poisson GLM solver with grouped CV and cluster bootstrap
- **Files:** `src/simnba/glm.py` (new), `tests/test_glm.py` (new)
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `fit_poisson(X: scipy.sparse.csr_matrix, y, offset, penalized: np.ndarray[bool], lam) -> PoissonFit`, giving `coef`, `converged`, `n_iter`, `deviance` and `pearson_phi`. L-BFGS-B with an analytic gradient; the intercept or unpenalized columns stay free.
  - [ ] `cv_lambda(X, y, offset, penalized, groups, lams, n_splits=5, seed=42) -> (best_lam, table)`: GroupKFold, mean Poisson deviance on held-out folds, and an edge flag.
  - [ ] `cluster_bootstrap(X, y, offset, penalized, groups, lam, B=200, seed=42, cols=None) -> np.ndarray` (B × len(cols)).
  - [ ] Tests:
    - agrees with `sklearn.linear_model.PoissonRegressor` when unpenalized (dense, small), to 1e-5;
    - recovers planted coefficients (n = 20,000; tolerance stated);
    - a sparse term shrinks toward 0 as λ rises;
    - CV picks a smaller λ on planted signal than on pure noise;
    - the bootstrap is deterministic under the seed.
- **Tests:** `uv run pytest -q tests/test_glm.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: statistical method
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis, engineering:testing-strategy

### T3 — Usage–efficiency curve
- **Files:** `src/simnba/usage_curve.py` (new), `tests/test_usage_curve.py` (new)
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `fit_ft_trip_coef(con, seasons) -> float`, from PBP free-throw sub_types ("Free Throw 1 of 2", "1 of 1", "1 of 3" and so on): the number of trips started, against FTA, by least squares over player-seasons.
  - [ ] `usage_frame(con, seasons, k) -> DataFrame` (season, player_id, usg, eff, attempts, age).
  - [ ] `fit_usage_curve(frame, *, train, seed=42) -> UsageCurve`, with the M4 model, a basis chosen by GroupKFold, a bootstrap band, `predict(usg)`, `slope_at(usg)` and `save`/`load`.
  - [ ] `validate_usage_curve(curve, frame, heldout_pairs) -> DataFrame`: model against the carry-over baseline (M4).
  - [ ] Tests: synthetic players with planted α_i and a planted quadratic g with negative slope, where usage correlates with α (players are confounded). Within-player recovery of g's slope at the median is within 10%, and a naive pooled regression is shown to be biased.
- **Tests:** `uv run pytest -q tests/test_usage_curve.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: statistical method
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T4 — Stint builder (GameRotation + PBP V3)
- **Files:** `src/simnba/stints.py` (new), `tests/test_stints.py` (new), `tests/fixtures/stints/` (new: a trimmed real 2023-24 game's rotation and PBP rows)
- **Shared resources:** `data/processed/derived/stints/` (new layout)
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `build_stints(rotation_home, rotation_away, pbp) -> DataFrame` per game: `game_id, stint, start, end, home_ids (5), away_ids (5), home_pts, away_pts, home_poss, away_poss`, with M5 rules.
  - [ ] `build_season_stints(con, season) -> DataFrame` and `write_stints(df, processed_dir, season)`. Games lacking rotation or PBP are skipped and listed in the return. Lineups that are not exactly 5 per side are counted and excluded, never padded.
  - [ ] Tests:
    - the fixture game's stint points sum to its final score;
    - possessions per team equal hand-counted values on the fixture;
    - real 2023-24 (skipped without the DB): every game's points match the final score, and the median |possessions − M1 possessions| per game is reported.
- **Tests:** `uv run pytest -q tests/test_stints.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: new derived storage layout, and correctness drives RAPM
- **Skills for the brief:** superpowers:test-driven-development, data:explore-data

### T5 — System-factor model, identification and table
- **Files:** `src/simnba/system_factors.py` (new), `tests/test_system_factors.py` (new)
- **Shared resources:** none
- **Depends on:** T1, T2
- **Acceptance criteria:**
  - [ ] `build_design(exposure, ages, roles_assign, systems_assign, stat) -> Design`: sparse X (player, season, age, age², role × axis terms), y, offset, penalized mask, groups. The side for each stat is as in M2. Units missing a role or axis scores are excluded and counted.
  - [ ] `fit_system_factors(design, *, lams, seed) -> FactorFit`: λ by CV, the fit, bootstrap intervals for w, and φ.
  - [ ] `identification(roles_assign, systems_assign, train) -> DataFrame` (r, j, side, n_movers, axis_shift_sd, exposure_mass, flagged).
  - [ ] `factor_table(fits) -> DataFrame` (stat, side, r, j, beta, w_per_sd, w_lo, w_hi, w_at_minus1, w_at_plus1, n_movers, mass, flagged, main_term).
  - [ ] **Recovery test:** synthetic players moving between teams with 3 continuous style axes in 4 roles, with planted β ∈ {log 0.8, 0, log 1.25} on 6 (r, j) terms and 0 elsewhere. Planted terms recovered within ±0.05 on log scale with enough movers; a term with no movers (role never changes team) stays within 0.02 of 0; the planted terms' intervals cover the truth.
- **Tests:** `uv run pytest -q tests/test_system_factors.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: statistical method, leakage
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T6 — RAPM
- **Files:** `src/simnba/rapm.py` (new), `tests/test_rapm.py` (new)
- **Shared resources:** none
- **Depends on:** T4
- **Acceptance criteria:**
  - [ ] `rapm_design(stints) -> (X, y, w, groups, players)`, per M6.
  - [ ] `fit_rapm(stints, *, lams, seed) -> RapmFit` (O, D and net per player, possessions, λ, edge flag). `bootstrap_rapm(...)` by game.
  - [ ] `validate_rapm(fit, heldout_stints, team_prev_net) -> DataFrame`: RMSE against B1 and B2.
  - [ ] Recovery test as in M6. A low-possession player shrinks toward 0.
- **Tests:** `uv run pytest -q tests/test_rapm.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: statistical method
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T11 — Pooled RAPM: unpenalized season-level and season-home terms, exact solver
- **Why (added 2026-12-19, T6 review):**
  - A pooled fit with a single intercept lets league ORtg drift (104.7 in 2007-08 to 112.5 in 2023-24) leak into the O/D split, by about ±0.4–0.5 per 100 by era.
  - Home advantage drift likewise leaks into the single `home_off` term.
  - sklearn's `sparse_cg` with `max_iter` set can fail to converge without any warning.
- **Files:** `src/simnba/rapm.py`, `tests/test_rapm.py`
- **Shared resources:** none
- **Depends on:** T6
- **Acceptance criteria:**
  - [ ] **Design.** One offence-level column per season (replacing the global intercept) and one `home_off` column per season, both unpenalized. A single-season fit has one level and one home column, so it is the T6 model.
  - [ ] **Solver.** The exact penalized weighted normal equations (XᵀWX + λ·D)β = XᵀWy, where D is 1 on player columns and 0 on the season columns. Solve with a Cholesky factorization (`scipy.linalg.cho_factor`), and raise if the system is not positive definite.
    - CV computes the fold's XᵀWX once and refactors for each λ.
    - On single-season data, the result agrees with T6's sklearn Ridge fit (intercept plus home) to 1e-6.
  - [ ] **Prediction.** `predict_offence` and `validate_rapm` use each season's own level and home terms.
    - A season absent from the fit (held-out) uses the most recent training season's level and home coefficient. This is documented and counted.
    - B1 and B2 are unchanged.
  - [ ] **Recovery test.** Synthetic data over 3 seasons with planted season levels 8 per 100 apart, planted O/D effects, and players who span seasons.
    - The pooled fit recovers O and D without era bias: the mean O of players seen only in the late season matches the planted mean, within a stated tolerance.
    - A single-intercept fit is shown to be biased.
  - [ ] **T6 minors.**
    - Docstrings state that bootstrap intervals are percentile intervals of the shrunken estimator, with coverage ≈ 93% synthetic at B=100, and that the level terms are not the league average.
    - `_require` checks `home_team_id`, `away_team_id` and `stint`.
    - A duplicate `team_id` in `team_prev_net` raises `ValueError`.
    - The always-true bootstrap assertion is replaced by a meaningful one.
- **Tests:** `uv run pytest -q tests/test_rapm.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical method)
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T7 — System-factor validation against baselines
- **Files:** `src/simnba/factor_validation.py` (new), `tests/test_factor_validation.py` (new)
- **Shared resources:** none
- **Depends on:** T5
- **Acceptance criteria:**
  - [ ] `movers(exposure, segments, train_last="2023-24", targets=("2024-25","2025-26")) -> DataFrame`: team or coach changed, per M3.
  - [ ] `validate_factors(fits, ablation_fits, movers, ...) -> DataFrame`: per stat and pooled, the model, B1, B2 and the ablation, with RMSE and deviance, n and possessions.
  - [ ] A leakage test: no held-out row reaches `fit_poisson` or `cv_lambda` (spy).
  - [ ] Synthetic test: with planted system effects, the model beats B1 on movers; with no effects, the model and the ablation tie within noise.
- **Tests:** `uv run pytest -q tests/test_factor_validation.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: leakage
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T8 — Phase 3 runner and report
- **Files:** `src/simnba/phase3.py` (new), `tests/test_phase3.py` (new), `src/simnba/usage_curve.py`, `tests/test_usage_curve.py`
- **Amended 2026-12-20:** usage_curve.py gains `band["slope_median"]` and `band["slope_by_basis"]` (T3 reporting Decision: report bootstrap median and per-basis slopes); every model JSON records `git_commit` (parked T3 M9). Reviewer upgraded to `reviewer` (opus) because the task touches a statistical module.
- **Shared resources:** `reports/generated/phase3.md`, `models/phase3/`, `outputs/phase3/`
- **Depends on:** T3, T5, T6, T7, T11
- **Acceptance criteria:**
  - [ ] `python -m simnba.phase3 [--seed 42] [--parts factors,usage,rapm] [--report-only]`. A part whose data is not cached (for example, rotations) is shown as "pending data", with the missing seasons listed.
  - [ ] The report has the following sections. Every number is computed and tiers are declared everywhere.
    - **System factors:** the main-term table with w and its interval, n_movers and flags for every stat; the full identification table; φ, λ and edge flags; validation against B1, B2 and the ablation, with the first line saying plainly whether the model wins.
    - **Usage curve:** k, the basis choice, a band table at usage deciles, and the validation.
    - **RAPM:** per-season and pooled top and bottom 15 with intervals and possessions, low-information flags, the validation, and stint checks (the point-sum mismatch count, and the possession difference distribution).
  - [ ] Tests run on synthetic inputs with fast settings injected.
- **Tests:** `uv run pytest -q tests/test_phase3.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** superpowers:test-driven-development

### T9 — Run Phase 3: system factors and usage curve, plus RAPM on cached seasons
- **Files:** none
- **Shared resources:** `data/processed/derived/stints/`, `models/phase3/`, `outputs/phase3/`, `reports/generated/phase3.md`
- **Depends on:** T8, T12, T13, T14, T15
- **Acceptance criteria:**
  - [ ] `uv run python -m simnba.phase3` finishes. RAPM covers the seasons whose rotations are cached; the rest are listed as pending.
  - [ ] Row counts, wall time and every validation headline are recorded in the ledger. A loss to a baseline is recorded as a finding.
- **Tests:** the command above; `uv run pytest -q`
- **Model:** orchestrator (opus)
- **Reviewer:** `reviewer` (`data:validate-data`)
- **Skills for the brief:** data:validate-data

### T10 — RAPM on the full rotation backfill
- **Files:** none
- **Shared resources:** `data/processed/derived/stints/`, `models/phase3/`, `outputs/phase3/`, `reports/generated/phase3.md`
- **Depends on:** T9
- **Acceptance criteria:**
  - [ ] Runs after GameRotation is cached for 2007-08…2025-26.
  - [ ] The store is rebuilt, stints are built for every season, and `phase3 --parts rapm` finishes.
  - [ ] The pooled RAPM and the validation are in the report.
- **Tests:** the command; `uv run pytest -q`
- **Model:** orchestrator (opus)
- **Reviewer:** `reviewer`
- **Skills for the brief:** data:validate-data

### T12 — GLM convergence from a player-rate start (fix found by the T9 run)
- **Why (added 2026-12-20, T9 run):** the T9 run stopped with `RuntimeError: full fit for fga did not converge at lambda=0.196`.
  - Root cause: `fit_poisson` starts from zero. L-BFGS stops on its relative-f rule (|f| ≈ 4e7 for fga), leaving one-unit low-exposure players far from their optimum (a player with y=1 sat at α = −192).
  - The undamped Newton polish then rejects its first step (μ≈0 gives a huge step), so 0 polish steps are taken.
  - On real fga data a zero start fails at every λ tried (0.196, 0.705, 196); a start with α_i = log(Σy_i / Σexp(offset_i)) converges at all three to the same deviance (116,825.489).
  - CV warm-starts across λ, but its first λ, the full fit and `fit_ablation` all start from zero.
- **Files:** `src/simnba/glm.py`, `src/simnba/system_factors.py`, `src/simnba/factor_validation.py`, `tests/test_glm.py`, `tests/test_system_factors.py`, `tests/test_factor_validation.py`
- **Shared resources:** none
- **Depends on:** T8
- **Acceptance criteria:**
  - [ ] `glm.cv_lambda` accepts an optional `x0` (beta units) used to start the first λ of every fold, with later λ warm-started as now. Default `None` keeps current behaviour.
  - [ ] `system_factors` builds a start vector: each player column α_i = log(max(Σy_i, 0.5) / Σexp(offset_i)) over that player's rows, and 0 elsewhere. The 0.5 floor is a numerical start value only; the optimum does not depend on it.
    - It passes the start to `cv_lambda` and to the full `fit_poisson`.
  - [ ] `factor_validation.fit_ablation` uses the same start.
  - [ ] **Regression tests, red first:**
    - a synthetic design shaped like the failure (thousands of players, large total counts, some one-unit players with ~2 possessions) on which a zero start does not converge and the new start does, for `fit_system_factors` and `fit_ablation`;
    - a DB-backed test (skipped without `SIMNBA_DUCKDB`) showing that the real fga box design converges at the lowest grid λ.
  - [ ] The fitted optimum is unchanged where the old code converged: on an existing synthetic world, old-start and new-start coefficients agree to 1e-6.
  - [ ] **Real check:** every one of the 11 stats, on both the box (1985-86…2023-24) and full (2013-14…2023-24) tiers, converges at every CV λ and at the chosen λ (`B=2`). Report a table of stat, tier, λ, lam_at_edge, `cv_nonconverged`.
- **Tests:** `uv run pytest -q tests/test_glm.py tests/test_system_factors.py tests/test_factor_validation.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical method)
- **Skills for the brief:** superpowers:test-driven-development, superpowers:systematic-debugging, data:statistical-analysis

### T13 — CV fold-zero players and an information-scaled λ grid (found by the T12 review)
- **Why (added 2026-12-20, T12 review C1):**
  - `glm.cv_lambda` drops only columns a fold never saw. A player whose training rows in a fold are all y=0 has α → −∞. Each warm-started λ step pushes that α down by exactly 1 more, so the player's held-out rows (y>0) gain about 2y deviance per step.
  - For fg3a box this artifact is 9–22% of held-out deviance and makes the lowest λ win (gap 0.157, SE 0.024). Without it the curve is flat, and the minimum is interior (λ≈5256) for fg3a and at the upper edge for fga.
  - The default grid (1e-2…1e3 × n/1000, max ≈ 2e4) never reaches real shrinkage. The within-player information on a β column is about 8e5 for fga, so the strongest grid shrinkage is about 0.98.
- **Files:** `src/simnba/glm.py`, `src/simnba/system_factors.py`, `tests/test_glm.py`, `tests/test_system_factors.py`, `tests/test_factor_validation.py`
- **Shared resources:** none
- **Depends on:** T12
- **Amended 2026-12-20:** adds `tests/test_factor_validation.py`. The single-seed null "ties within 2 SE" test is replaced by a 10-seed one-sample t check on z (see ledger).
- **Acceptance criteria:**
  - [ ] **Fold-zero columns.** In `cv_lambda` with `drop_unseen=True`, an unpenalized column with non-negative entries whose training y-sum in a fold is 0 is handled like an unseen column. Its training rows are dropped from that fold's fit, which is exact in the limit because all of them have y=0. Its held-out rows are excluded from the held-out deviance.
    - Report the count per fold separately: `n_excluded_zero` in the table, plus `table.attrs["n_excluded_zero_by_fold"]`.
    - A fold left with no training or held-out rows raises `ValueError`.
  - [ ] **Information-scaled grid.** `fit_system_factors`' default grid becomes λ_k = (median_j I_j / 2) × 10^c_k, with c_k = −3, −2.5, …, 2 (11 values).
    - I_j is the within-player Fisher information of penalized column j at the player-rate start: Σ μ x_j² − Σ_i (Σ_{rows of i} μ x_j)² / Σ_{rows of i} μ, with μ = exp(offset + X·rate_start).
    - The shrink factor I/(I+2λ) then spans about 0.999 to 0.0099. The grid is derived from the design, not chosen.
    - Explicit `lams` still override it. The docstring states the formula.
  - [ ] **Tests, red first:**
    - a synthetic fold with one planted player whose training rows are all zero: that player's held-out rows are excluded and counted, every fit converges, and the warm-started CV table equals one built from independent per-λ fits (each started at the rate start) to 1e-5 relative, so the curve no longer depends on how far the path has run;
    - the default grid equals the formula on a small design;
    - on a synthetic world with a planted strong β, the chosen λ is not at the upper edge, and with β ≡ 0 planted the chosen λ is not at the lower edge;
    - fix T12 review M1: the spy must record the full fit's `x0` (the call outside `cv_lambda`), not CV fold 0's.
  - [ ] **Real check:** for all 11 stats × box and full tiers, report λ, edge, `n_excluded_zero` total, CV non-converged (all λ) and the CV curve range (max − min mean deviance) against its SE at the best λ. Every full fit and CV fit converges.
- **Tests:** `uv run pytest -q tests/test_glm.py tests/test_system_factors.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical method)
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T14 — Paired CV curve reporting and T13 minors (before the T9 rerun)
- **Why (added 2026-12-20, T13 review):**
  - `se_dev` is the across-fold SD of absolute fold deviance. It is dominated by fold composition, so curves looked "flat within 1 SE".
  - Paired SEs against the best λ show that strong shrinkage is rejected (z ≥ 2 within 1–3 half-decades above the best λ) while the lower side is flat (z 0.2–1.9). λ is identified from above only.
  - The report must show this and drop the superseded wording "unit-grouped CV favours the style terms", which came from the C1 artifact.
- **Files:** `src/simnba/glm.py`, `src/simnba/system_factors.py`, `src/simnba/phase3.py`, `tests/test_glm.py`, `tests/test_system_factors.py`, `tests/test_phase3.py`, `tests/test_factor_validation.py`
- **Shared resources:** none
- **Depends on:** T13
- **Acceptance criteria:**
  - [ ] **Paired CV columns.** `cv_lambda` adds `diff_vs_best` (the mean over folds of fold deviance minus that fold's deviance at the best λ) and `se_diff_vs_best` (SD over folds, ddof=1, / √n_splits; 0 at the best row). Existing columns are unchanged.
  - [ ] **Saved CV tables.** phase3 writes every tier × stat CV table to `outputs/phase3/factor_cv.parquet`, with columns stat, system_tier, lam, mean_dev, se_dev, diff_vs_best, se_diff_vs_best, n_nonconverged, n_excluded_unseen, n_excluded_zero. `--report-only` renders from it.
  - [ ] **Report, per stat** (box and full): the chosen λ's grid index, `upper_rejected_from` (the smallest λ above the best with z = diff/se ≥ 2, or "none"), `lower_flat` (whether every λ below the best has z < 2) and Σ n_excluded_zero.
  - [ ] **Report sentence, computed:** "For N of M stats CV cannot distinguish the chosen λ from the smallest grid value (paired z < 2 below the best); the largest grid value is rejected (paired z ≥ 2) for K of M. λ is identified from above: strong shrinkage is rejected, near-unpenalized fits are not." The counts are computed.
  - [ ] **Lower-edge sentence.** `lam_edge_sentence` drops "unit-grouped CV favours the style terms" and keeps "effectively unpenalized" and "Compare with the ablation result above".
  - [ ] **Method notes, fixed text:** the information-scaled grid formula and the fold-zero exclusion rule.
  - [ ] **T13 review minors:**
    - 1: a spy pins that the fold fit receives only the kept training rows in the normal fold-zero case;
    - 2: the `information_grid` docstring says the median includes I=0 columns, and that δ and age2 are not profiled out (measured effect < 1.2% on fga box);
    - 3: a test for the `information_grid` ValueError branch;
    - 5: the t critical value comes from `scipy.stats.t.ppf(0.975, 9)`;
    - 6: `np.linspace(-3, 2, 11)`.
  - [ ] **Amended 2026-12-20: source-unavailable rotations.** phase3 reads an optional reference file, `--rotation-unavailable` (default `data/reference/rotation_unavailable.csv`, columns season, game_id, evidence; a missing file means empty). Listed played games are removed from the coverage denominator and shown in the skipped-games table with the reason "rotation unavailable at source". Unlisted missing games still make a season partial. The orchestrator writes the CSV in T10 after a retry.
- **Tests:** `uv run pytest -q tests/test_glm.py tests/test_system_factors.py tests/test_phase3.py tests/test_factor_validation.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical reporting)
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T15 — Player-clustered validation SEs and report honesty fixes (found by T9 output validation)
- **Why (added 2026-12-20, T9 output validation):**
  - `factor_validation._summarise` computes the paired SE as if the 6,709 pooled stat-units were independent. They come from 347 players, with correlated stats and seasons.
  - Clustered by player, the headline z changes from 4.0 to 2.2 (B1), from 4.3 to 2.4 (B2), and from −4.0 to −2.7 (ablation).
  - Main-term intervals round to 2 decimals, which hides whether they cross 1.
  - "11 of 11 stats" counts signs, not wins.
  - tov loses to B1 on RMSE, and no sentence says so.
  - The offensive style terms disagree between the box and full tiers (unit-multiplier r = 0.03–0.46); nothing discloses this.
- **Files:** `src/simnba/factor_validation.py`, `src/simnba/phase3.py`, `tests/test_factor_validation.py`, `tests/test_phase3.py`
- **Shared resources:** `outputs/phase3/` schema (new columns and files)
- **Depends on:** T14
- **Acceptance criteria:**
  - [ ] **Clustered SE.** `validate_factors` makes `se_dev_diff` a player-clustered SE of the mean paired difference: SE = sqrt(G/(G−1) · Σ_g (Σ_{u∈g}(d_u − d̄))²) / n, where g is the player, per row (per stat, per target, both, and pooled).
    - The old independence SE is kept as `se_dev_diff_iid`.
    - It also adds `n_players`.
    - It writes per-unit paired scores (stat, target_season, player_id, team_id, deviance for the model, B1, B2 and the ablation) to `factor_validation_units.parquet`.
  - [ ] **Report verdict.**
    - The tie rule uses the clustered SE.
    - The verdict also counts stats that win on their own: "beats B1 on its own (clustered |z| ≥ 1.96) for k of 11 stats; same sign for s of 11".
    - It adds a computed sentence naming every stat whose model RMSE exceeds a baseline's RMSE.
    - It reports the per-target verdicts (2024-25 alone, 2025-26 alone) in one computed line.
    - The fixed caveat "The pooled SE treats … optimistic" is replaced by "SEs are clustered by player: a player's stats and seasons are correlated."
  - [ ] **Intervals** render with 3 decimals everywhere w is shown. Main-term rows whose interval excludes 1 are marked.
  - [ ] **Tier agreement.**
    - For each stat, compute the correlation, over the 2013-14…2023-24 training units present in both tiers' designs, of the unit system multiplier Σ x_pen·β from the box fit and from the full fit.
    - Write it to `factor_tier_agreement.parquet` (stat, side, n_units, r, sd_box, sd_full).
    - Render a table, plus a computed sentence that gives the r range for O stats and for D stats.
  - [ ] **Minors.**
    - The usage per-basis table uses scientific notation for the MSE columns.
    - The usage JSON's `tiers` equals the report's tier list (`box`, `pbp`).
    - The per-stat "units excluded" column includes all-zero-player units, so that units plus exclusions equals the training unit count.
- **Tests:** `uv run pytest -q tests/test_factor_validation.py tests/test_phase3.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical reporting)
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T21 — Phase 3 final-review fix pass (per-SD factors, per-season RAPM intervals, disclosures)
- **Why (added 2026-12-20, Phase 3 final whole-branch review and T10 output validation):** the factor table labels per-unit multipliers as per-SD (C1); per-season RAPM has no intervals (I2); the own-team-axis feedback in the factor design is undisclosed (final I1); low-information RAPM bootstrap intervals overstate certainty (T10 I1); and several disclosures are missing (ledger minors).
- **Files:** `src/simnba/system_factors.py`, `src/simnba/phase3.py`, `src/simnba/rapm.py`, `tests/test_system_factors.py`, `tests/test_phase3.py`, `tests/test_rapm.py`
- **Shared resources:** `outputs/phase3/` schema (new columns)
- **Depends on:** T15, T9, T10
- **Acceptance criteria:**
  - [ ] **Per-SD factors (C1, m4).** `axis_sd` per (system tier, side, axis) over the distinct training team-season rows of each fit's design, stored in `factor_table.parquet` and `identification.parquet`; `w_at_minus1/plus1` and intervals are per SD (exp(±β·sd), w_lo^sd, w_hi^sd); `w_per_unit` kept; captions say per SD and print the SDs; `axis_shift_sd` is expressed in SD units or labelled as axis units. Test: synthetic axes with SD 2 give `w_at_plus1 == exp(2β)`.
  - [ ] **Per-season RAPM intervals (I2).** Each per-season fit is bootstrapped by game (B = `--B-rapm`, seed 42); per-season tables show intervals; draw failures are counted and rendered.
  - [ ] **RAPM disclosures.** Computed sentence on interval width by exposure band (< 500, 500–2k, 2k–10k, ≥ 10k possessions) and bootstrap draw failures (players with fewer than B draws, players with 0), stating that intervals of low-information players describe the shrunken estimate, not uncertainty about the player. The validation SE is labelled and is the game-clustered SE (iid kept as a column). The pooled level/home table says levels are the prediction for all-zero player effects, not league ratings, and per-season home terms are noisy (computed SE). Coverage shows stint coverage (games with stints / played games) next to rotation coverage. Undetermined free throws per season are rendered. The "event from team 0" skip reason notes that the rotation was complete.
  - [ ] **Factor disclosures.** Method note on own-contribution feedback (team axes include the player's own stats in training, while validation uses coach-prior axes); the tier-agreement sentence no longer reads r as evidence of stable system effects. Computed sentence that the gain over B1/B2 comes from the α+δ+a₂ structure (ablation vs B1). Age-definition shift at 1996-97 disclosed. Usage: computed sentences that the three bases are tied (paired z) and where the band includes 0. "excl. 1" caption says "at full precision". RMSE sentence also names stats where the ablation's RMSE beats the model's. Stale coverage comment in `tests/test_system_factors.py` fixed.
- **Tests:** `uv run pytest -q tests/test_system_factors.py tests/test_phase3.py tests/test_rapm.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` (statistical reporting)
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T22 — Rerun factors and RAPM after T21
- **Files:** none
- **Shared resources:** `models/phase3/`, `outputs/phase3/`, `reports/generated/phase3.md`
- **Depends on:** T21, T10
- **Acceptance criteria:**
  - [ ] One invocation `phase3 --parts factors,usage,rapm` (stints cached, no `--rebuild-stints`) finishes (amended at T21 review I2: two invocations would render a mixed-version summary); β, λ and validation numbers equal run 3 and T10; the new columns and sentences are validated.
- **Tests:** the commands; `uv run pytest -q`
- **Model:** orchestrator (opus)
- **Reviewer:** `reviewer` (`data:validate-data`)
- **Skills for the brief:** data:validate-data

## Dependency analysis
- T1, T2, T3 and T4 are independent: disjoint new files, no shared resources apart from T4's new derived layout, which only T4 touches.
- T5 depends on T1 (exposure) and T2 (solver). T6 depends on T4 (stints). T7 depends on T5.
- T5 and T6 are independent of each other; so are T3 and T5, and T3 and T6.
- T11 depends on T6 (same files; season-level RAPM terms, added after the T6 review). T11 and T7 are independent: disjoint files.
- T8 depends on T3, T5, T6, T7 and T11. T12 depends on T8 (it fixes the solver start the T9 run exposed). T13 depends on T12 (same files; CV fold-zero handling and the grid, found by the T12 review). T14 depends on T13 (shared glm/system_factors files and the reporting of its CV results). T15 depends on T14 (phase3.py and the validation SEs; found by the T9 output validation). T9 depends on T8, T12, T13, T14 and T15 (T9 run 3 after T15). T10 depends on T9 and on the rotation backfill. T21 depends on T15 (phase3.py and the factor outputs; found by the Phase 3 final review and the T10 validation). T22 depends on T21 and T10.
- Codependent pairs: none.

## Execution waves
| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Possession exposure per player-team-season, T2 Penalized Poisson GLM solver with grouped CV and cluster bootstrap, T3 Usage–efficiency curve, T4 Stint builder (GameRotation + PBP V3) | — |
| 2 | T5 System-factor model, identification and table, T6 RAPM | W1 |
| 3 | T11 Pooled RAPM: unpenalized season-level and season-home terms, exact solver, T7 System-factor validation against baselines | W2 |
| 4 | T8 Phase 3 runner and report | W3 |
| 5 | T12 GLM convergence from a player-rate start (fix found by the T9 run) | W4 |
| 6 | T13 CV fold-zero players and an information-scaled λ grid (found by the T12 review) | W5 |
| 7 | T14 Paired CV curve reporting and T13 minors (before the T9 rerun) | W6 |
| 8 | T15 Player-clustered validation SEs and report honesty fixes (found by T9 output validation) | W7 |
| 9 | T9 Run Phase 3: system factors and usage curve, plus RAPM on cached seasons | W8 |
| 10 | T10 RAPM on the full rotation backfill | W9 |
| 11 | T21 Phase 3 final-review fix pass (per-SD factors, per-season RAPM intervals, disclosures) | W10 |
| 12 | T22 Rerun factors and RAPM after T21 | W11 |

Re-planned 2026-12-19 after the T6 review: T11 added in wave 3. Re-planned 2026-12-20 after the first T9 run failed: T12 added in wave 5. Re-planned 2026-12-20 after the T12 review: T13 added in wave 6. Re-planned 2026-12-20 after the T13 review: T14 added in wave 7. Re-planned 2026-12-20 after the T9 output validation: T15 added in wave 8; T9 run 3 follows. Re-planned 2026-12-20 after the Phase 3 final review: T21 (fix pass) and T22 (rerun) added.

## Live API budget
None. The approved backfill (PBP, then rotations for 2007-08…2025-26) is still running and feeds T10.

## Risks and open questions
1. **Phase 2 K may be large** (about 12 components per tier on pooled data). Cells are K_S × K_r per side, roughly 100–150. Many will be flagged as sparse. Shrinkage handles that, and the report makes it visible. If T10 groups components into named roles, Phase 3 is rerun on the grouped probabilities, summed over the components of each group.
2. **Collinearity between α_i and the system terms:** a player who never moves identifies nothing about system terms (apart from within-team axis drift across seasons), and that is correct. The identification table shows how many players do move.
3. **Age before 1996-97** depends on roster birth dates. If they are missing, those rows are excluded and counted, never imputed.
4. **Possession matching in stints:** PBP V3 event semantics (and-ones, technical free throws, team rebounds) are subtle. The exact point check is the hard gate; the possession difference is a reported diagnostic.

## Verification plan
```
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run python -m simnba.phase3          # T9; T10 after the rotations finish
```
