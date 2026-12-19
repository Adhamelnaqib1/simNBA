# simNBA Phase 2: Roles (A) and systems (B)

**Status:** approved by user on 2026-12-18 ("approved, go with (b) for coaches"); amended the same day with T11–T13 (Basketball-Reference coaches, user option b)
**Feature branch:** feat/simnba-p2, branched from feat/simnba-p1. `main` has no commits and the guard hook blocks commits to it.
**Task branches:** feat/simnba-p2-t<ID>

## Goal

Cluster **player-seasons into roles** and **team-seasons into offensive and defensive systems** using minutes-weighted Gaussian mixtures.

Each data tier gets its own model:
- full (tracking era);
- shots (1996-97+);
- box (1979-80+);
- for systems only, a PBP tier (2007-08+).

Each lower tier is mapped to the modern (full-tier) clusters through the player- or team-seasons where both tiers exist.

Outputs:
- centroid tables;
- cluster sizes;
- BIC tables;
- assignment certainty;
- held-out fit against a no-clusters baseline;
- split-half stability;
- proposed names with a confidence for each.

**Success criteria:**
- Every model passes synthetic recovery tests.
- Every model is fitted on training seasons only.
- The generated report shows, for every model:
  - the BIC grid;
  - the chosen K and covariance type, with the reasoning written down;
  - cluster sizes;
  - centroids;
  - held-out mean log-likelihood against the single-Gaussian baseline;
  - split-half ARI;
  - for lower tiers, the mapping matrix with its entropy.
- Proposed names are written and Phase 2 **stops for the user to review them** (CLAUDE.md §15).

## Non-goals

- System factors, RAPM and usage curves. Those are Phase 3.
- Identification counts for system × role cells. These are reported in Phase 3, where the cells are used.
- PBP and rotation data before 2007-08. Following the user's backfill decision, the systems PBP tier starts in 2007-08.
- Hustle features. Hustle starts in 2016-17, which would cut the full tier to 8 training seasons. It is left for later.
- Playoffs.
- Fetching anything new. This phase uses only the approved backfill.

## User decisions

- **2026-12-16:** PBP and rotation backfill from 2007-08. Game logs from 1979-80.
- **2026-12-18:**
  - Head coaches per season come from Basketball-Reference (option b): one coaches page per season, about 47 pages.
  - Fixtures commit is OK.
  - `reports/generated/` is gitignored.
  - The multi-season backfill is approved and running.
  - scikit-learn is approved.

## Constraints

- **Toolchain:** Python 3.12, uv, pandas 3.x, mypy strict, ruff (line 100).
- **Dependencies:** scikit-learn is the only new one, added in T1. scipy comes in as its dependency and is used for `scipy.stats.norm` and `scipy.special.logsumexp`. T1 declares it explicitly, because it becomes a direct import.
- **Data tiers** (CLAUDE.md §14): every output carries its tier.
  - No tier is imputed. A player- or team-season without tracking data never enters the full-tier model.
  - It gets roles from a lower tier, mapped to the modern clusters, with the mapping's uncertainty attached.
- **Held-out seasons (fixed now, before any fit): 2024-25 and 2025-26.**
  - Nothing from them enters any fit, BIC, mapping or stability statistic.
  - They are only transformed, using their own season's reference distribution, and assigned.
  - Phase 3 and later use the same held-out seasons.
- **Learned, not hand-set:**
  - K and covariance type are chosen by BIC, with the basketball-sense reasoning written in the report.
  - Weights are minutes for players and 1 for each team-season. There is no minimum-minutes cut.
  - The possession formula's free-throw coefficient is fitted (T5).
  - Zone geometry uses the NBA's own court definitions. These are definitions, not tuned values.
- **Seed:** 42 everywhere. The seed is recorded in every model file.
- **Storage (new, nothing existing changes):**
  - `models/phase2/<model>.json`: fitted parameters plus metadata (gitignored).
  - `outputs/phase2/*.parquet`: assignments, centroids, BIC grids. `outputs/` is added to `.gitignore` in T1, consistent with "data out of git".
  - `reports/generated/phase2.md`.
- **No network except T12.** Nothing in this phase calls stats.nba.com. T12 fetches about 47 Basketball-Reference coaches pages (user-approved 2026-12-18).
  - robots.txt allows `/leagues/` for `*` with `Crawl-delay: 3`; we use 6 s spacing.
  - Standard library only (`urllib.request`, `html.parser`), honest User-Agent `simNBA-research/0.1`, timeout, at most 3 retries with backoff.
  - Pages are cached under `data/external/bref_coaches/<season>/<digest>.json.gz` (a separate root, because the store scans every endpoint under `data/raw/`; log at `data/external/_fetch_log.jsonl`) and never re-requested without `--refresh`.

## Skills read during planning

- `superpowers:writing-plans`: plan structure and task sizing.
- `data:statistical-analysis`: skewed rate features and choosing a robust transform; small-sample caution behind minutes weighting; no automatic outlier removal; ranges, not point claims.

Skills for briefs:
- `superpowers:test-driven-development` (all tasks)
- `superpowers:verification-before-completion` (all tasks)
- `data:statistical-analysis` (T2, T6, T7)
- `engineering:testing-strategy` (T2: synthetic data with planted clusters)
- `data:sql-queries` (T4, T5: DuckDB)

## Model specification

### M1. Feature transform: within-season weighted rank-normal

For each feature and each season:

1. Compute a weighted empirical CDF over the reference units of that season (training or held-out alike). The weights are the units' clustering weights.
2. Take each value's Hazen mid-rank position: `(cum_w_below + 0.5 · w_tied_total) / Σw`. Tied values share one position.
3. Apply `Φ⁻¹` to the position.

A new value that is not a reference unit (for example a coach segment) is placed by linear interpolation of the ECDF over the reference values. Values outside the reference range are clamped to the smallest and largest reference positions.

Why this transform:
- It removes era drift in levels, so roles are relative to their own league.
- It removes the skew of rate features.
- It has no tuned constants.

The cost is that absolute magnitudes are lost, so centroids are reported in **raw units** as well.

**M1 amendment (2026-12-18, Opus ruling after the T2 review).** Tied values are spread with a randomized probability integral transform (Dunn & Smyth 1996).
- A reference row in a tie block, whose weighted ECDF positions run from a to b, gets position a + U·(b − a), where U ~ Uniform(0, 1).
- U comes from `numpy.random.default_rng` seeded by (seed, season, feature). The seed defaults to 42 and is recorded.
- Reference rows keep their drawn positions.
- New rows whose value equals a reference tie block draw a fresh U from a generator seeded the same way, in row order. They are deterministic for the same input.
- New rows with values between distinct reference values are interpolated as before.

Why: exact ties (zero 3PA, censored play types) otherwise form point masses that a mixture component can collapse onto, which inflates the likelihood. Then `reg_covar`, a numerical constant, would decide K. That would be a hand-set value deciding the model.

**M1 caveat (2026-12-19, T2 re-review).** Making each marginal N(0, 1) keeps only the dependence between features. A cluster separated on one feature alone, or on features that are independent of each other, is erased: planted 5 sd apart on one axis gives k = 1, ARI 0. Basketball roles are mostly joint across features. On pooled 2013-14…2023-24 data, rank-normal and within-season z-score agree with roster position equally well (AMI 0.30 against 0.31, full tier), so M1 stays. The report states this caveat, and raw-unit centroids show any one-feature structure.

### M2. Weighted Gaussian mixture

Within a cluster:

  x_i | z_i = k ~ N(μ_k, Σ_k)

The weighted log-likelihood is:

  ℓ = Σ_i w̃_i log Σ_k π_k N(x_i | μ_k, Σ_k)

where w̃ = w / mean(w), so that Σw̃ = n.

**Estimation:** EM.
- The M-step uses weighted responsibilities `w̃_i γ_ik`.
- `reg_covar = 1e-6` is added to covariance diagonals. This is sklearn's default and a numerical stabiliser, not a model weight.
- Initialisation: `n_init = 10` seeded starts. Each is `sklearn.cluster.KMeans(k, n_init=1, random_state=seed+j)` fitted with `sample_weight=w̃`.
- Keep the start with the highest ℓ.
- Stop when the change in mean weighted log-likelihood is below `tol = 1e-6`, or after `max_iter = 500`. If max_iter is reached, record it as a warning in the model metadata.

**Covariance types:** `full`, `tied`, `diag`.

**Selection:**

  BIC = −2·(n_eff/n)·ℓ + p · ln(n_eff) (see the M2 amendments)

- n_eff = (Σw)² / Σw² is Kish's effective sample size.
- p is the free-parameter count:

| Covariance type | p |
|---|---|
| full | (k−1) + k·d + k·d(d+1)/2 |
| tied | (k−1) + k·d + d(d+1)/2 |
| diag | (k−1) + 2k·d |

- The grid is K ∈ {1, …, 15} × the three covariance types.
- Pick the minimum BIC. The report then lists the three best configurations with ΔBIC, and the orchestrator records "basketball sense" reasoning. Overriding the BIC choice requires ΔBIC < 10 and a written reason.

**M2 amendments (2026-12-18, Opus ruling after the T2 review).**
- **BIC scale.** BIC = −2·(n_eff/n)·ℓ + p·ln(n_eff). The weighted log-likelihood is rescaled to the Kish effective sample size, the design-effect adjustment for weighted pseudo-likelihoods, so fit and penalty use the same scale. Selection stays invariant to the scale of the weights.
- **Degeneracy.** For each component k, its effective membership is m_k = (Σ_i w_i γ_ik)² / Σ_i (w_i γ_ik)². The configuration is **degenerate** if any m_k is below the identifiability minimum:
  - full: d + 1;
  - diag: 2;
  - tied: 2 (amended after the T2 fix round: the covariance is shared, so one member fixes the mean exactly but leaves no residual degree of freedom, and a one-point component cannot be told apart from an outlier of another component).

  The rule is the same for every type: a component needs enough effective members to estimate its own parameters with at least one residual degree of freedom. It is a structural minimum, not a tuned threshold. Degenerate configurations are listed in the grid with bic = inf and `degenerate = True`, and are never selected.
- **Grid columns.** The grid also reports `min_mass` (the smallest N_k), `min_eff_members` (the smallest m_k), `min_var_ratio` (the smallest covariance eigenvalue or variance, divided by reg_covar) and `n_failed_starts`.
- **Failed starts.** A start that fails with LinAlgError is counted in `n_failed_starts_` and stored in the model diagnostics. If every start fails, fitting raises.
- **Selection diagnostics (amended after the T2 re-review).** The rank-normal transform closes the gaps between clusters, so a cluster is no longer Gaussian on that scale. On planted data BIC can then pick more components than there are clusters, especially when a feature has a cluster-specific block of zeros; ICL picks fewer (probes 8–10 in the ledger). Selection stays the minimum BIC, as CLAUDE.md requires (BIC plus basketball sense). For the BIC-best configuration and the next two, T6 and T7 also report:
  - ICL = BIC + 2·(n_eff/n)·Σ_i w̃_i·H(γ_i), the entropy of the soft assignments;
  - split-half ARI.

  The report says plainly that the BIC K is the density-optimal number of components, which can be larger than the number of interpretable roles. T10 may group components only with the ICL, stability and centroid evidence written down. The existing ΔBIC < 10 override rule is unchanged.
- **Feature-keyed tie seeds.** The tie generator is seeded by (seed, season, feature name), not by column position, so a feature gets the same draws in every tier.

**Baseline:** K = 1 with full covariance (a single Gaussian: "no roles/systems"). The held-out mean weighted log-likelihood per unit is reported for the chosen model and for the baseline, on 2024-25 and 2025-26. Losing to the baseline is reported as a finding.

**Stability:** refit the chosen configuration separately on odd and even training seasons (by start year). Assign all training units with both fits and report the ARI of the hard labels (`sklearn.metrics.adjusted_rand_score`).

### M3. Cross-tier mapping

On units present in both the lower tier L and the full tier F (training seasons only), with posteriors γ^L (n × K_L) and γ^F (n × K_F):

  M[c, k] = Σ_i w_i γ^L_ic γ^F_ik / Σ_i w_i γ^L_ic

Each row of M sums to 1. Any unit's modern-role probabilities are `γ^L @ M`.

Reported for each lower-tier cluster:
- the row entropy, in bits;
- the top modern cluster and its probability.

This is how earlier eras get modern roles with honest, wider uncertainty.

### M4. Role models: units, weights and features

**Unit:** player-season, with traded players combined across teams, keyed by (season, player_id).

**Weight:** total regular-season minutes from `raw_leaguegamelog__p`.

**Exclusions:** units with zero minutes. Units with any undefined feature (a zero denominator, such as FGA = 0) are left out of the fit and of assignment for that tier, and counted as `unassigned_undefined` in the report. They are not imputed.

All rates use totals.

**Box tier** (1979-80+, from game logs P; 10 features): `fga_pm`, `fg3a_share` = fg3a/fga, `fta_per_fga`, `ast_pm`, `oreb_pm`, `dreb_pm`, `stl_pm`, `blk_pm`, `tov_pm`, `pf_pm`.
- `_pm` means per minute.
- Before 1979-80 the 3-pointer did not exist, so it is not an issue here.

**Shots tier** (1996-97+; the box features plus 5):
- From `raw_leaguedashplayershotlocations__base`, shares of total FGA:
  - `rim_share` (restricted_area__fga);
  - `paint_share` (in_the_paint_non_ra__fga);
  - `mid_share` (mid_range__fga);
  - `corner3_share` (corner_3__fga).
- `usg_pct` from `raw_leaguedashplayerstats__advanced`.
- Above-the-break threes are implied by the others and `fg3a_share`, so they are dropped to avoid an exact linear dependency.

**Full tier** (2013-14+; the shots features plus 19, for 34 in total):
- From the tracking tables:
  - `touches_pm` (possessions.touches / min);
  - `sec_per_touch` (possessions.avg_sec_per_touch);
  - `drives_pm` (drives.drives / min);
  - `cs_share` (catchshoot.catch_shoot_fga / fga);
  - `pullup_share` (pullupshot.pull_up_fga / fga);
  - `post_touch_share`, `paint_touch_share`, `elbow_touch_share` (each / touches);
  - `passes_per_touch` (passing.passes_made / touches);
  - `rim_dfga_pm` (defense.def_rim_fga / min).
- From Synergy P **offensive** play types, 9 shares of play-type possessions:
  - `pt_isolation`, `pt_prballhandler`, `pt_prrollman`, `pt_postup`, `pt_spotup`, `pt_cut`, `pt_transition`, `pt_offrebound`;
  - `pt_offball_screen`, which combines Handoff and OffScreen.
  - Misc is excluded.
  - The denominator is the sum over the included types.
  - **A missing player row means under 10 possessions of that type (Synergy's censoring), so it counts as 0 possessions.** This is a known downward bias of at most 10/total possessions. It is a censored value, not a missing tier, and it is disclosed in the report.

The full tier starts in 2013-14 because tracking starts then. Synergy starts in 2012-13.

### M5. System models: units, weights and features

**Unit:** team-season for fitting, with every team-season weighted 1.

**Coach segments:** segments from `simnba.coaches.coach_segments` are assigned, never fitted. They are scored with the PBP and box tiers only, because the full-tier features exist only per season.

Offence (O) and defence (D) are separate models in every tier.

**Box tier** (1979-80+, from game logs T, aggregable over any game subset):
- Possessions per game: `poss = fga + c·fta − oreb + tov`.
  - `c` is fitted by least squares on 1996-97–2023-24 team-seasons against `raw_leaguedashteamstats__advanced.poss`.
  - `c` is stored in the model metadata.
- O features: `pace` (poss per 48 min), `fg3a_share`, `fta_per_fga`, `ast_per_fgm`, `oreb_rate` = oreb / (oreb + opp dreb), `tov_per_poss`.
- D features: the opponent mirror, from the opponent's row in the same game: `opp_fg3a_share`, `opp_fta_per_fga`, `opp_ast_per_fgm`, `dreb_rate`, `forced_tov_per_poss`, `stl_per_poss`, `blk_per_opp_fga`.

**PBP tier** (2007-08+; the box features plus zone shares from PBPv3 shots):
- Coordinates are `x_legacy`, `y_legacy` in tenths of a foot, with the hoop at (0, 0).
- Zones:

| Zone | Definition |
|---|---|
| `rim` | shot_value 2 and √(x²+y²) ≤ 40 |
| `paint` | shot_value 2, not rim, \|x\| ≤ 80 and y ≤ 137.5 |
| `mid` | other 2s |
| `corner3` | shot_value 3 and y ≤ 87.5 |
| `ab3` | other 3s; dropped from features, as in M4 |

- O gets the team's shares; D gets the opponent's shares.

**Full tier** (2013-14+, team-season only; the PBP features plus the following):
- O:
  - team tracking: `touches_per_poss`, `sec_per_touch`, `drives_per_poss`, `passes_per_poss`, `cs_share`, `pullup_share`, `post_touch_share`, `paint_touch_share`;
  - Synergy T offensive shares: the 9 play-type features as in M4. Team rows are not censored.
- D:
  - Synergy T defensive shares: 9 features, the frequency of the opponent's play types;
  - pt team defend: `rim_contest_share` = less_than_6ft fga_lt_06 / overall d_fga, and `three_contest_share` = 3_pointers fg3a / overall d_fga.

These scheme hints are partial. Names for D clusters must carry a confidence (CLAUDE.md §14).

**M5 amendment A — reduced space for system mixtures (2026-12-19, Opus ruling after the T7 review).**
- **Problem.** A production-shaped probe of the full tier (d ≈ 22–27, about 300 training team-seasons, 2013-14…2023-24) puts every full and tied configuration at p ≥ n_eff, so their BIC is inf. Only diag K ≤ 5 can be selected. The chosen diag models lose clearly on held-out data to the K = 1 full Gaussian (O −35.85 vs −29.11, D −29.30 vs −22.29), and split-half ARI is 0.28 and 0.39. Diagonal covariances cannot represent the strong correlations among team style features, so team-season counts are too small for M2 in the raw transformed space.
- **Model.** Use M2 on a learned low-dimensional subspace. For each side × tier:
  1. After M1, fit PCA on the **training** rows only, with every team-season weighted 1. Use `sklearn.decomposition.PCA(n_components="mle", svd_solver="full")`. Minka's MLE chooses q from the data; q is not set by hand.
  2. The scores s = Wᵀ(x − m) ∈ ℝ^q, where W = `components_.T` (d × q, orthonormal), go into M2's selection grid unchanged (K 1–15 × full, tied, diag).
  3. Generative density in the original transformed space: x = m + W s + e, where s ~ the selected mixture and e lies in the orthogonal complement of W with e ~ N(0, σ² I_{d−q}), σ² = `noise_variance_`. So
     log p(x) = log p_GMM(s) − ((d−q)/2)·log(2πσ²) − ‖r‖² / (2σ²), with r = (x − m) − W s.
     The residual term is the same for every K and covariance type, so BIC over the grid can be computed on s alone. Held-out log-likelihoods are reported in the original space, using the formula above.
  4. If q = d, the residual term is 0 and the model reduces to M2.
- **Baselines (held-out, same rows, original space).** (i) The named baseline: K = 1 full Gaussian on x, as in M2. (ii) Diagnostic: K = 1 full on s plus the residual term ("PCA Gaussian, no systems"). Losing to either is reported as a finding.
- **Recorded per model:** q, the explained-variance ratios, σ², m and W (in the model JSON), and the PCA's training seasons.
- **Not changed:** M1, centroids (still computed on the M5 features), mapping (M3 uses posteriors), assignment of held-out seasons and coach segments (transform → project with the training PCA → posterior). Roles (M4) are unchanged: player-seasons outnumber their parameters by more than 10×.

**M5 amendment C — no discrete systems at team-season level; continuous style axes (2026-12-19, Opus ruling after T17).**
- **Finding.** On real data, BIC selects K = 1 for every side × tier:
  - T17 probe, train 2013-14…2023-24: Minka's MLE keeps q = d−1 on 3 of 4 models. Held-out log-likelihood ties both K = 1 baselines.
  - Box tier, train 1985-86…2023-24, 1,177 team-seasons: K = 1, ΔBIC to K = 2 ≈ 54.
  - The same holds with within-season z-scores instead of M1. Feature skew is < 0.41 and |excess kurtosis| < 0.2. So the result is not an artefact of the rank-normal transform: within a season, team style is close to a single multivariate Gaussian.
  - CLAUDE.md §14 requires cluster counts from BIC plus basketball sense. Basketball sense recognises styles, but the data shows them as positions on continua, not as separate groups. Overriding K = 1 would need ΔBIC < 10, which is not met.
- **Ruling.**
  1. The GMM selection stays as specified and its K = 1 result is reported as a Phase 2 finding, not tuned away. The machinery stays in place, so a tier that does support K > 1 (e.g. after the PBP tier is added) is reported as such.
  2. The system representation becomes **continuous style axes**: the PCA components of M5 amendment A, fitted on training rows.
     - The number of interpretable axes, `pa_axes`, is chosen by Horn's parallel analysis: keep the leading eigenvalues of the training covariance of x that exceed the 95th percentile of the same-rank eigenvalue over B = 200 column-wise permutations of x_train (seed recorded): Glorfeld's (1995) version of Horn's test. This is a learned null, not a hand-set count. (Amended after the T17 re-review: the mean criterion kept ≥ 1 axis on 22 of 40 pure-noise draws, and ≥ 3 on 11 of 40.)
     - Each component's sign is fixed so that its largest-|loading| feature is positive, for determinism.
  3. Every unit and coach segment gets scores `axis_1…axis_<pa_axes>`, projected with the training PCA, in `systems_assign`.
  4. T10 names **axes** (from their loadings), with a confidence each, instead of system clusters. It still names role clusters.
  5. Phase 3 consequence (carried into the Phase 3 plan): system factors are role-specific slopes on the style axes, log w(S, r) = Σ_j β_{r,j}·axis_j(S), with β shrunk toward 0, i.e. w toward 1.0. A discrete-cell model would be the special case with indicator axes. Coach-change "system change" becomes the shift in axis scores between consecutive segments, not a label change.
- **Cost if wrong.** If real discrete systems exist but are invisible in these features or at n ≈ 300–1,200, the continuous representation still carries them as regions of axis space, so Phase 3 loses little. What is lost is only the user-facing "system names".

**M5 amendment B — incomplete early-era game logs (2026-12-19, Opus ruling after the T7 review).**
- **Finding.** Team game logs have NULL stats in every 1979-80 row and in 17–23 of the 23 team-seasons in each season 1980-81…1984-85; they are complete from 1985-86. Player game logs have NULL oreb/dreb (16–36% of rows), stl/tov, blk and fg3a in 1979-80…1982-83; they are complete from 1983-84. Missingness is partly whole-game and mostly mixed within a game.
- **Players (M4 box and shots).** Available-case rates per statistic: for each statistic, the numerator and its minutes (or FGA) denominator are summed only over the player's games where that statistic is recorded. Ratios of two statistics (`fg3a_share`, `fta_per_fga`) use games where both are recorded. Nothing is filled in. The unit weight stays total minutes. A new column `box_coverage` = min over the box features of (denominator over games where the statistic is recorded) / (total denominator) discloses coverage. It is 1.0 from 1983-84 onward. This replaces the current SQL `sum()`, which skipped NULL stats while keeping those games' minutes, an implicit zero-imputation.
- **Teams (M5).** A team-game is complete iff both rows of the game have `min` and every game-log stat that M5 uses non-NULL. A unit (team-season or segment) with any incomplete played game is **undefined**: its features are NaN, and it gets a new count column `n_games_incomplete`. It is excluded from fitting and counted, as M4 does for missing tiers. `team_features` no longer raises on NULL stats. In practice the box system tier is defined from 1985-86, plus the few complete team-seasons in 1980-81…1982-83.
- **Rejected alternative.** Rebuilding team stats from summed player logs, which are complete from 1983-84. Team rebounds and team turnovers are not credited to players, so the totals would differ from team-log totals and introduce a source break at the era boundary.

## Tasks

### T1 — Add scikit-learn and scipy, ignore generated outputs
- **Files:** `pyproject.toml`, `uv.lock`, `.gitignore`
- **Shared resources:** pyproject.toml/uv.lock
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `uv add scikit-learn scipy` is run. Both appear in `[project].dependencies`, and `uv.lock` is updated.
  - [ ] mypy config: add `ignore_missing_imports` overrides for `sklearn.*` and `scipy.*` only if `uv run mypy src` needs them.
  - [ ] `.gitignore` gains `reports/generated/`, `outputs/` and `data/external/`.
  - [ ] `git status` no longer lists `reports/`.
  - [ ] The full suite, lint and mypy pass.
- **Tests:** `uv run pytest -q`, `uv run python -c "import sklearn, scipy; print(sklearn.__version__, scipy.__version__)"`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** superpowers:verification-before-completion

### T2 — Weighted GMM, rank-normal transform, model selection, mapping, stability
- **Files:** `src/simnba/clustering.py` (new), `tests/test_clustering.py` (new), `tests/synthetic.py` (new)
- **Shared resources:** clustering public interface (I1 below)
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] Implements M1–M3 exactly as specified, with the I1 signatures.
  - [ ] Recovery: three planted Gaussian clusters in d = 6 (n = 3,000, seed 42). `select_model` picks K = 3, and the ARI against the truth is ≥ 0.95.
  - [ ] On single-Gaussian data `select_model` picks K = 1.
  - [ ] Weights: integer weights give the same parameters as duplicating rows (same starts, atol 1e-6).
  - [ ] With unit weights, the mean log-likelihood is within 1e-3 of sklearn `GaussianMixture` on the same data from the same initial means.
  - [ ] Down-weighting a planted cluster's units to near zero removes it from the BIC choice.
  - [ ] `SeasonRankNormal` checks:
    - per season, the output has a weighted mean ≈ 0 and is monotone in the input;
    - ties share one value;
    - new values interpolate and clamp;
    - a level shift of a whole season leaves the output unchanged.
  - [ ] `map_clusters` recovers a planted 4→3 mapping matrix within 0.05. Its rows sum to 1.
  - [ ] Determinism: the same seed gives identical parameters.
  - [ ] `max_iter` exhaustion is recorded, not swallowed.
  - [ ] Model JSON save/load round-trips the parameters and metadata.
- **Tests:** `uv run pytest -q tests/test_clustering.py`
- **Model:** sonnet (`implementer`), with the full M1–M3 specification pasted into the brief.
- **Reviewer:** `reviewer`: a statistical method.
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis, engineering:testing-strategy

### T3 — Player-season role features per tier
- **Files:** `src/simnba/player_features.py` (new), `tests/test_player_features.py` (new)
- **Shared resources:** none (reads the existing `raw_*` views; writes nothing)
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `player_features(con, seasons, tier)` implements M4 for each tier and returns I2's frame.
  - [ ] Traded players form one row per (season, player_id). Minutes and box come from game logs P summed over teams.
  - [ ] It raises if a joined LeagueDash table has a duplicate (season, player_id).
  - [ ] Zero-denominator features are NaN. `defined` is False for those rows. Nothing is filled.
  - [ ] Synergy censoring: an absent (player, play type) counts as 0 possessions. A player absent from every play type has `defined = False` in the full tier.
  - [ ] A tier requested for a season before its first season raises ValueError.
  - [ ] Tests run against in-memory DuckDB views built from small synthetic frames with hand-computed expected values.
  - [ ] One sanity test runs on the real `data/simnba.duckdb` for 2023-24, read-only, and is skipped when the file is absent. It checks 572 players in the shots tier and the share bounds.
  - [ ] Before writing code, the implementer verifies every source column against the real DuckDB (read-only) and lists them in the report.
- **Tests:** `uv run pytest -q tests/test_player_features.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: defines the model's inputs.
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries

### T4 — PBP shot-zone counts per team-game
- **Files:** `src/simnba/pbp_features.py` (new), `tests/test_pbp_features.py` (new)
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `pbp_zone_counts(con, seasons)` returns I3's frame, using one DuckDB SQL aggregation over `raw_playbyplayv3__playbyplay`. Zones are as in M5. Only field-goal attempts count (`is_field_goal = 1`).
  - [ ] Each row carries the team's own and the opponent's counts. The opponent is the other team_id in the same game.
  - [ ] Shots with null coordinates are counted in `unknown_fga` and excluded from the shares.
  - [ ] Boundary tests cover each zone edge: distance 40 inside the rim and 41 outside; y = 87.5 corner and 88 above the break; |x| = 80 paint.
  - [ ] Real-data check (read-only, skipped if absent): 2023-24 league zone FGA totals from PBP against `raw_leaguedashteamshotlocations__base`. Each zone's total is within 3%, and the agreement is printed in the report. A larger gap is a finding to report, not something to tune.
  - [ ] SQL takes season values as bound parameters, never string-built.
- **Tests:** `uv run pytest -q tests/test_pbp_features.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries

### T5 — Team system features per tier, team-seasons and coach segments
- **Files:** `src/simnba/team_features.py` (new), `tests/test_team_features.py` (new)
- **Shared resources:** none
- **Depends on:** T4
- **Acceptance criteria:**
  - [ ] `fit_possession_coef(con, seasons) -> float` fits `c` by least squares (M5). A test plants c = 0.44 on synthetic data and recovers it within 1e-6.
  - [ ] `team_features(con, seasons, tier, side, coef, units)` implements M5 and returns I4's frame.
    - `side` is "O" or "D".
    - `units` is "team_season" or "segment". Segments come from `coaches.coach_segments` and `load_coach_changes`.
    - The full tier with "segment" raises ValueError.
    - Head coaches and segments are passed in as `segments: pd.DataFrame | None`, in `coach_segments`' column layout. T5 never chooses the coach source; the T8 runner passes T13's segments.
  - [ ] Game-level aggregation sums counts over the unit's games first, then forms ratios (a ratio of sums, not a mean of ratios).
  - [ ] Opponent mirrors come from the opponent's row in the same game.
  - [ ] It raises if a game lacks exactly two team rows.
  - [ ] Synthetic tests use hand-computed values for one two-game segment.
  - [ ] Real-data sanity (read-only, skipped if absent), 2023-24:
    - 30 team-seasons;
    - MIL has 3 segments, WAS 2, BKN 2;
    - computed `pace` correlates with API `pace` at r > 0.95.
- **Tests:** `uv run pytest -q tests/test_team_features.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: model inputs and a learned coefficient.
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries, data:statistical-analysis

### T6 — Role models: fit, select, map, assign
- **Files:** `src/simnba/roles.py` (new), `tests/test_roles.py` (new)
- **Shared resources:** `models/phase2/roles_*.json`, `outputs/phase2/roles_*.parquet` (new layout, I5)
- **Depends on:** T2, T3
- **Acceptance criteria:**
  - [ ] `fit_roles(con, *, train, heldout, seed) -> RoleResult`.
    - Each of the box, shots and full tiers is fitted on its own training seasons: tier first season through 2023-24.
    - Each tier's selection, baseline, stability and (for box and shots) mapping to full are computed per M2–M3.
    - All seasons, including held-out ones, are assigned.
  - [ ] Assignments give every (season, player_id, tier):
    - posterior probabilities;
    - hard label;
    - max posterior;
    - for lower tiers, modern-cluster probabilities via M.
  - [ ] Each player-season gets a `best_tier`: the highest tier with defined features.
  - [ ] Centroid tables per tier and cluster:
    - weighted mean of the **raw** features;
    - weighted mean of the transformed features;
    - weighted size (minutes share);
    - unit count.
  - [ ] Leakage guard: a test asserts that held-out rows never reach `fit`. It spies on the fit inputs' seasons.
  - [ ] Recovery test: synthetic player tables with 4 planted roles across 6 seasons. The planted roles are recovered (ARI ≥ 0.9), and the box-tier mapping to full recovers the planted correspondence.
  - [ ] `write_outputs(result, models_dir, outputs_dir)` writes I5 files. Model JSON metadata includes the seed, tier, features, training seasons, the git commit (`git rev-parse HEAD`) and `created_at`.
- **Tests:** `uv run pytest -q tests/test_roles.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: statistical method, leakage.
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T7 — System models: fit, select, map, assign (offence and defence)
- **Files:** `src/simnba/systems.py` (new), `tests/test_systems.py` (new)
- **Shared resources:** `models/phase2/systems_*.json`, `outputs/phase2/systems_*.parquet` (new layout, I5)
- **Depends on:** T2, T5
- **Acceptance criteria:**
  - [ ] Same contract as T6, for O and D separately.
  - [ ] Tiers are box, PBP and full. Weights are 1 per team-season. Box and PBP map to full.
  - [ ] Coach segments are assigned, never fitted, with the box and PBP tiers. Each gets modern-cluster probabilities through M.
  - [ ] A team-season whose segments get different hard labels is flagged as a "system change".
  - [ ] Leakage guard and synthetic recovery tests as in T6. The synthetic data plants 3 O systems and 3 D systems over 8 seasons × 30 teams.
  - [ ] The possession coefficient `c` is fitted on training seasons only and stored in the metadata.
  - [ ] `fit_systems(con, *, train, heldout, seed, tiers=("box","pbp","full"))` fits only the requested tiers (user option 1: PBP may be pending). Box→full and PBP→full mappings need full among the tiers. Segments are assigned with whichever of box and PBP is present.
- **Tests:** `uv run pytest -q tests/test_systems.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: statistical method, leakage.
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis

### T8 — Phase 2 runner and report
- **Files:** `src/simnba/phase2.py` (new), `tests/test_phase2.py` (new)
- **Shared resources:** `reports/generated/phase2.md`
- **Depends on:** T6, T7, T13, T15, T17
- **Acceptance criteria:**
  - [ ] `python -m simnba.phase2 [--seed 42] [--system-tiers box,pbp,full] [--report-only]` runs. A tier left out is shown as "pending data" in the report.
  - [ ] The runner `fit_roles` and `fit_systems`, writes the outputs, and writes `reports/generated/phase2.md`.
  - [ ] The report has one section per model (roles × 3 tiers, systems O/D × 3 tiers), each with:
    - tier and seasons;
    - unit counts, including `unassigned_undefined`;
    - the BIC grid's top 10 and the chosen configuration, plus any `max_iter` warnings;
    - cluster sizes;
    - centroid table in raw units, plus the 3 most distinctive transformed features per cluster;
    - mean max-posterior;
    - held-out mean log-likelihood against the K = 1 baseline, with the difference stated plainly;
    - split-half ARI;
    - for lower tiers, the mapping matrix with row entropy.
  - [ ] Role × roster-position cross-tab for the full tier, using `commonteamroster.position`, so roles can be compared with positions.
  - [ ] Coach segments come from T13's `bref_segments`, fed by T15's `played_team_games`. The report has a coach-source section listing T13's reconciliation problems.
  - [ ] System-change list for coach segments.
  - [ ] Disclosures: the Synergy censoring rule; the coach-data caveats from `coaches.py`; the held-out seasons.
  - [ ] If `data/reference/cluster_names.csv` exists (`model,cluster,name,confidence,evidence`), names and confidences are shown next to each cluster. If not, it shows "unnamed".
  - [ ] Tests run on a tiny synthetic DuckDB, with fast settings injectable (K grid ≤ 3, n_init 1).
- **Tests:** `uv run pytest -q tests/test_phase2.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** superpowers:test-driven-development

### T9 — Build the store and run Phase 2 on season-level data (PBP tier pending)
- **Amended 2026-12-19:** PBP finished before the run, so T9 ran every tier (`--system-tiers box,pbp,full`) and absorbed T14. The "pending data" criterion no longer applies. Ledger Decision: "T14 folds into T9".
- **Files:** none
- **Shared resources:** `data/processed/`, `data/simnba.duckdb`, `models/phase2/`, `outputs/phase2/`, `reports/generated/phase2.md`
- **Depends on:** T8, T12, T16, T18
- **Acceptance criteria:**
  - [ ] Runs after the season-level backfill has finished (user option 1, 2026-12-18). PBP is not required.
  - [ ] Pre-flight check: BR team_ids equal game-log team_ids for every season 1979-80…2025-26.
  - [ ] `uv run python -m simnba.store --season <each season 1979-80…2025-26>` finishes with 0 schema errors.
  - [ ] `uv run python -m simnba.phase2 --system-tiers box,full` finishes. The report marks the PBP system tier as "pending data".
  - [ ] Row counts and wall time are recorded in the ledger.
- **Tests:** the commands above; `uv run pytest -q`
- **Model:** orchestrator (opus) runs the commands. There is no code.
- **Reviewer:** `reviewer` reviews the generated report against M1–M5 (`data:validate-data`).
- **Skills for the brief:** data:validate-data

### T10 — Propose cluster names with confidence
- **Files:** `data/reference/cluster_names.csv` (new)
- **Shared resources:** none
- **Depends on:** T9
- **Acceptance criteria:**
  - [ ] Every cluster of every model has a row: `model,cluster,name,confidence(high|medium|low),evidence`.
  - [ ] Evidence cites centroid values from the report.
  - [ ] Defensive scheme names (switch, drop, etc.) are at most "medium" unless the play-type and contest evidence is unambiguous. CLAUDE.md §14 says these are only partly visible in this data.
  - [ ] The report is regenerated with the names, then Phase 2 **stops for user review**.
- **Tests:** `uv run python -m simnba.phase2 --report-only`. T8 must support `--report-only`, which re-renders from `outputs/` without refitting.
- **Model:** opus (orchestrator). Naming is a judgment task the plan cannot pre-decide.
- **Reviewer:** the user (the Phase 2 stop).
- **Skills for the brief:** n/a

### T14 — Fit the PBP system tier once PBP is backfilled
- **Folded into T9 (2026-12-19):** PBP was complete before T9 ran, so T9 fitted the PBP tier. No separate run. The criteria below were met by T9's run and its validation.
- **Files:** none
- **Shared resources:** `data/processed/`, `data/simnba.duckdb`, `models/phase2/`, `outputs/phase2/`, `reports/generated/phase2.md`
- **Depends on:** T10
- **Acceptance criteria:**
  - [ ] Runs after PBP is cached for every game 2007-08…2025-26 (`games_without_pbp` is empty, or each gap is explained in the ledger).
  - [ ] The store is rebuilt.
  - [ ] `uv run python -m simnba.phase2` with all tiers finishes.
  - [ ] Role and full/box system results are unchanged from T9 (same seed and data), or any difference is explained.
  - [ ] The PBP-tier mapping to full-tier clusters, and the coach-segment assignments, are in the report.
- **Tests:** the commands above; `uv run pytest -q`
- **Model:** orchestrator (opus) runs the commands. There is no code.
- **Reviewer:** `reviewer` reviews the PBP-tier sections (`data:validate-data`).
- **Skills for the brief:** data:validate-data

### T15 — Exclude unplayed games from team-game inputs
- **Why (added 2026-12-19, T9 pre-flight):** `raw_leaguegamelog__t` has two rows, both for game 0021201214 (BOS v IND, 2013-04-16), for a game that was cancelled after the Boston Marathon bombing and never played. Both rows have `min = 0` and `wl` NULL, and they are the only such rows in 1979-80…2025-26. The P log has no rows for this game. Basketball-Reference credits 81 games to each team, so `bref_segments` raises. `team_features` overcounts `n_games` (and `n_games_no_pbp`), and `games_without_pbp` lists the game.
- **Files:** `src/simnba/games.py` (new), `src/simnba/team_features.py`, `src/simnba/pbp_features.py`, `tests/test_games.py` (new), `tests/test_team_features.py`, `tests/test_pbp_features.py`
- **Shared resources:** none (the views are unchanged; only queries change)
- **Depends on:** T4, T5
- **Acceptance criteria:**
  - [ ] `games.played_team_games(con, seasons) -> pd.DataFrame` returns columns `season, team_id, team_abbreviation, game_id, game_date, wl`, one row per played team-game. A team-game is played iff `min > 0 AND wl IS NOT NULL`. The predicate is defined once, as the module constant `PLAYED_PREDICATE`. An unknown season raises ValueError.
  - [ ] `team_features` and `games_without_pbp` apply the same predicate. 2012-13 BOS and IND have `n_games == 81`, and 0021201214 is not listed by `games_without_pbp`.
  - [ ] Tests, written first:
    - synthetic: an unplayed row is excluded everywhere;
    - real data (read-only, skipped without the DB): 2012-13 BOS and IND have 81 played games, every other team-season in 2012-13 has 82, and `bref_segments` succeeds for 2012-13.
- **Tests:** `uv run pytest -q tests/test_games.py tests/test_team_features.py tests/test_pbp_features.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries

### T16 — Available-case early-era box stats; undefined incomplete team units
- **Why (added 2026-12-19, T7 review F1):** see M5 amendment B.
- **Files:** `src/simnba/player_features.py`, `src/simnba/team_features.py`, `tests/test_player_features.py`, `tests/test_team_features.py`
- **Shared resources:** none (function return frames gain one column each; no stored table or view changes)
- **Depends on:** T3, T15
- **Acceptance criteria:**
  - [ ] `player_features` computes each box and shots ratio from games where its statistic(s) are recorded (M5 amendment B), and adds `box_coverage`. No SQL `sum()` over a column with NULLs feeds a ratio whose denominator includes those games.
  - [ ] `team_features` marks units with any incomplete played game as undefined (NaN features), adds `n_games_incomplete`, and no longer raises on NULL stats. The check for exactly 2 team rows per game still raises.
  - [ ] Synthetic tests written first: a player with oreb NULL in one of two games gets `oreb_pm` from the other game only, and `box_coverage` < 1; a team-season with one incomplete game has NaN features and `n_games_incomplete == 1`; complete data gives results identical to before.
  - [ ] Real-data tests (read-only, skipped without the DB): 1979-80 `team_features` box O returns 22 rows, all undefined, without raising; 1985-86 has no undefined team-seasons; 2023-24 player box features are identical to the current code's.
- **Tests:** `uv run pytest -q tests/test_player_features.py tests/test_team_features.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: model inputs and a missing-data rule.
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries, data:statistical-analysis

### T17 — System mixtures in a learned PCA subspace
- **Why (added 2026-12-19, T7 review F2):** see M5 amendment A.
- **Files:** `src/simnba/systems.py`, `tests/test_systems.py`
- **Shared resources:** none
- **Depends on:** T7
- **Acceptance criteria:**
  - [ ] Each side × tier fits PCA(n_components="mle", svd_solver="full") on training rows only and runs the M2 grid on the scores. Held-out log-likelihoods are reported in the original space with the residual term, against both baselines of M5 amendment A.
  - [ ] Model JSON stores q, the explained-variance ratios, σ², m and W. `systems_summary.json` reports q and both baselines per side × tier.
  - [ ] Held-out seasons and coach segments are projected with the training PCA. The leakage test covers the PCA fit (its input rows are training rows only).
  - [ ] Tests written first:
    - the planted recovery test still passes (ARI ≥ 0.9);
    - a new test with d close to n (e.g. 24 features, 8 seasons × 30 teams, 3 planted clusters in a 2-dim subspace) shows at least one full or tied configuration with finite BIC, and recovers the planted clusters with ARI ≥ 0.9;
    - the original-space log-likelihood equals a direct evaluation of the generative density on a small example (to 1e-8);
    - q = d reduces exactly to the unreduced log-likelihood.
- **Tests:** `uv run pytest -q tests/test_systems.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: statistical method.
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis, engineering:testing-strategy

### T18 — Coach segments in seasons without fitted team-seasons
- **Why (added 2026-12-19, T8 review C1):** `systems._segment_assignments` raises when a segment's season has no fitted team-season. Under M5 amendment B, 1979-80, 1983-84 and 1984-85 have no defined box team-seasons, so the real Phase 2 run crashes.
- **Files:** `src/simnba/systems.py`, `tests/test_systems.py`
- **Shared resources:** none
- **Depends on:** T17
- **Acceptance criteria:**
  - [ ] Undefined segments are dropped and counted as before. A **defined** segment whose season has no fitted team-season of that tier is not assigned: there is no within-season reference for M1. Such segments are counted as `n_unassigned_no_reference` and produce one warning per (side, tier) naming the seasons. Nothing raises for this case.
  - [ ] Segments in fitted seasons are assigned exactly as before.
  - [ ] Tests written first: a synthetic season whose team-seasons are all undefined, with (a) all segments undefined and (b) one segment defined. Neither raises; the counts and the warning are right; the other seasons' assignments are unchanged.
- **Tests:** `uv run pytest -q tests/test_systems.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`. This is an input-validation path; no method changes.
- **Skills for the brief:** superpowers:test-driven-development

### T19 — Report fixes after the T9 output validation
- **Why (added 2026-12-19, T9 validation I1, I2, M6, M7):**
  - The system-change lists were dominated by short segments.
  - 1980-81…1982-83 box units are rank-normalised against 3–5 teams.
  - Some report wording was unclear.
- **Files:** `src/simnba/phase2.py`, `tests/test_phase2.py`
- **Shared resources:** `reports/generated/phase2.md` (regenerated with `--report-only`; no refit)
- **Depends on:** T9, T10, T14
- **Acceptance criteria:**
  - [ ] `system_changes` returns `from_n_games`, `to_n_games` and `shift_z = distance/√(1/n₁+1/n₂)`. The top 20 are ranked by `shift_z`, with a caveat.
  - [ ] A table of box seasons with undefined team-seasons, and a † marker on their changes.
  - [ ] A note on inf-BIC rows. "minutes-weighted" in the roles held-out sentence. "(seasons with defined units)". Small differences shown to 3 significant figures.
  - [ ] `--report-only` works on the existing T9 outputs.
- **Tests:** `uv run pytest -q tests/test_phase2.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine` (renderer only)
- **Skills for the brief:** superpowers:test-driven-development

### T20 — Consolidated fix after the final whole-branch review
- **Why (added 2026-12-19, final review I1, I2, M1, M5, M8):**
  - The report omitted disclosures the ledger assigned to it: Synergy censoring for traded players, shares of exactly 1.0, the reason for full-tier undefined units, and c.
  - The PBP table said 0% unusable coordinates while about 25% of 2007-10 FGA sit at (0,0).
- **Files:** `src/simnba/phase2.py`, `tests/test_phase2.py`
- **Shared resources:** `outputs/phase2/pbp_unknown.parquet` (recomputed from the read-only DB by `--refresh-pbp-unknown`; no refit), `reports/generated/phase2.md`
- **Depends on:** T19
- **Acceptance criteria:**
  - [ ] The method notes carry the corrected Synergy bound, the share-1.0 count, the full-tier undefined reason with its minutes share, and c with its caveat.
  - [ ] The PBP table has `origin_fga` and `origin_share` per season, plus the (0,0) sentence. Old parquets render without the columns.
  - [ ] A K=1 note on trivial ARI and max-posterior. A test is renamed. The cross-tab seasons are stated.
- **Tests:** `uv run pytest -q tests/test_phase2.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine` (renderer plus a read-only diagnostic query)
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries

### T11 — Basketball-Reference coaches fetcher and parser
- **Files:** `src/simnba/bref_coaches.py` (new), `tests/test_bref_coaches.py` (new), `tests/fixtures/bref/NBA_2024_coaches.html` (new, trimmed), `data/reference/bref_team_codes.csv` (new)
- **Shared resources:** cache `data/external/bref_coaches/` (new root; reuses `RawCache`/`RequestKey` from nba_client unchanged)
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `season_url(season)`: the URL for season "2023-24" is `https://www.basketball-reference.com/leagues/NBA_2024_coaches.html`. BR names a season by its end year.
  - [ ] `BrefClient(cache_root, *, refresh=False, spacing=6.0, timeout=30, max_retries=3, sleep=time.sleep, opener=urllib.request.urlopen)`:
    - spacing is measured from the end of the previous request;
    - backoff is exponential;
    - HTTP 429 or 5xx is retried, any other 4xx fails at once;
    - the envelope is `{source:"basketball-reference", url, season, fetched_at, status, html}`, gzipped and written atomically;
    - every live outcome is appended to `data/external/_fetch_log.jsonl` with `endpoint: "bref_coaches"`;
    - a page without the `NBA_coaches` table is not cached.
  - [ ] `parse_coaches(html, season) -> pd.DataFrame`, using `html.parser` from the standard library and the `data-stat` attributes. One row per coach-team, columns `season, bref_team, coach, order (row order within team, 0-based), games, wins, losses`. Header rows are skipped. Missing table or columns raise ValueError.
  - [ ] `data/reference/bref_team_codes.csv` has columns `bref_team,first_season,last_season,team_id,nba_abbreviation`. It covers every franchise 1979-80…2025-26, including relocations and renames (NJN/BRK, SEA/OKC, VAN/MEM, KCK/SAC, SDC/LAC, CHH/CHA/CHO, NOH/NOK/NOP, WSB/WAS and the others).
  - [ ] `to_nba_teams(df) -> pd.DataFrame` adds `team_id` and `nba_abbreviation`, and raises on an unmapped (season, bref_team).
  - [ ] CLI `python -m simnba.bref_coaches --season S [--allow-multi-season] [--refresh] [--dry-run]`. More than one season without the flag exits 2.
  - [ ] Tests use the trimmed real fixture (copy from `/private/tmp/claude-501/s/415074291258/scratchpad/bref/NBA_2024_coaches.html`, keep the BRK and MIL rows plus 3 single-coach teams) and an injected opener. No network.
  - [ ] Real-data test (read-only DuckDB, skipped if absent): for 2023-24 the mapped team_ids equal the 30 in `raw_leaguegamelog__t`.
- **Tests:** `uv run pytest -q tests/test_bref_coaches.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: a new external data source and a new raw-cache layout.
- **Skills for the brief:** superpowers:test-driven-development

### T12 — Fetch Basketball-Reference coaches 1979-80…2025-26
- **Files:** none
- **Shared resources:** live Basketball-Reference, `data/external/bref_coaches/`
- **Depends on:** T11
- **Acceptance criteria:**
  - [ ] 47 pages are cached, or every failure is listed in the ledger.
  - [ ] Spacing is 6 s, for about 5 minutes total.
  - [ ] For every season, the set of mapped team_ids equals the set of team_ids in game logs T, once those seasons are backfilled.
- **Tests:** the CLI run plus a parse of every cached page
- **Model:** orchestrator (opus) runs it. There is no code.
- **Reviewer:** none (a run task). Its results are checked in T13 and T9.
- **Skills for the brief:** n/a

### T13 — Coach segments from Basketball-Reference, reconciled with the CSV
- **Files:** `src/simnba/coaches.py`, `tests/test_coaches.py`
- **Shared resources:** coach segment interface (`coach_segments` columns unchanged)
- **Depends on:** T11
- **Acceptance criteria:**
  - [ ] `bref_segments(bref: pd.DataFrame, team_games: pd.DataFrame) -> pd.DataFrame` returns `coach_segments`' exact columns, with `source = "basketball-reference"`.
    - Within a team-season, coaches in BR row order take consecutive games by game date: coach k gets games Σ_{j<k} g_j + 1 … Σ_{j≤k} g_j.
    - It raises if Σ games ≠ the team's game count.
  - [ ] `reconcile_coaches(bref, changes, team_games) -> list[str]` reports each problem:
    - a CSV change whose implied segment game counts differ from BR's;
    - a BR multi-coach team-season with no CSV rows ("BR-only change; consecutive-order assumption unverified");
    - a coach who appears in BR with a non-contiguous stint, which shows as a CSV/BR disagreement;
    - a CSV row with no BR counterpart.
  - [ ] Tests:
    - a synthetic team-season with 3 coaches gives the exact segment boundaries;
    - a game-count mismatch raises;
    - each reconcile problem type is detected;
    - the existing tests keep passing.
- **Tests:** `uv run pytest -q tests/test_coaches.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer`: the coach segment logic feeds the system models.
- **Skills for the brief:** superpowers:test-driven-development

## Interfaces

### I1 — `simnba.clustering` (T2)

```python
CovType = Literal["full", "tied", "diag"]

class SeasonRankNormal:
    def fit(self, df: pd.DataFrame, cols: Sequence[str], weight: str, season: str = "season") -> "SeasonRankNormal"
    def transform(self, df: pd.DataFrame) -> pd.DataFrame   # same index, cols replaced; raises on unseen season

@dataclass
class WeightedGMM:
    k: int
    cov_type: CovType
    seed: int = 42
    n_init: int = 10
    max_iter: int = 500
    tol: float = 1e-6
    reg_covar: float = 1e-6
    # fitted: weights_ (k,), means_ (k,d), covariances_ (full: k,d,d; tied: d,d; diag: k,d),
    #         loglik_ (weighted total), converged_ (bool), n_iter_
    def fit(self, X: np.ndarray, w: np.ndarray) -> "WeightedGMM"
    def predict_proba(self, X: np.ndarray) -> np.ndarray
    def score_samples(self, X: np.ndarray) -> np.ndarray     # per-row log density
    def n_params(self) -> int
    def bic(self, X: np.ndarray, w: np.ndarray) -> float

def kish_n_eff(w: np.ndarray) -> float

def select_model(
    X: np.ndarray, w: np.ndarray, ks: Sequence[int] = range(1, 16),
    cov_types: Sequence[CovType] = ("full", "tied", "diag"), seed: int = 42, n_init: int = 10,
) -> tuple[WeightedGMM, pd.DataFrame]   # grid columns: k, cov_type, bic, loglik, n_params, converged

def map_clusters(gamma_src: np.ndarray, gamma_tgt: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]  # (M, source_mass); callers judge sparse source clusters by source_mass
def row_entropy_bits(m: np.ndarray) -> np.ndarray
def heldout_mean_loglik(model: WeightedGMM, X: np.ndarray, w: np.ndarray) -> float
def split_half_ari(X: np.ndarray, w: np.ndarray, seasons: np.ndarray, k: int, cov_type: CovType, seed: int = 42) -> float
def save_model(path: Path, model: WeightedGMM, meta: Mapping[str, object]) -> None
def load_model(path: Path) -> tuple[WeightedGMM, dict[str, object]]
```

`tests/synthetic.py` holds planted-cluster generators that T6 and T7 reuse:

```python
def planted_gaussians(n: int, centers: np.ndarray, scale: float, seed: int = 42) -> tuple[np.ndarray, np.ndarray]  # X, labels
```

### I2 — `player_features` frame (T3)

```python
Tier = Literal["box", "shots", "full"]
ROLE_FEATURES: dict[Tier, tuple[str, ...]]   # exact M4 lists, in order
def player_features(con: duckdb.DuckDBPyConnection, seasons: Sequence[str], tier: Tier) -> pd.DataFrame
```

Columns: `season, player_id, player_name, minutes, defined (bool), <ROLE_FEATURES[tier]...>`. One row per (season, player_id).

### I3 — `pbp_zone_counts` frame (T4)

```python
ZONES = ("rim", "paint", "mid", "corner3", "ab3")
def pbp_zone_counts(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> pd.DataFrame
```

Columns: `season, game_id, team_id, <zone>_fga..., unknown_fga, opp_<zone>_fga..., opp_unknown_fga`. One row per (game_id, team_id).

### I4 — `team_features` frame (T5)

```python
SystemTier = Literal["box", "pbp", "full"]
Side = Literal["O", "D"]
SYSTEM_FEATURES: dict[tuple[SystemTier, Side], tuple[str, ...]]
def fit_possession_coef(con: duckdb.DuckDBPyConnection, seasons: Sequence[str]) -> float
def team_features(con, seasons, tier: SystemTier, side: Side, coef: float,
                  units: Literal["team_season", "segment"] = "team_season",
                  segments: pd.DataFrame | None = None) -> pd.DataFrame   # required when units == "segment" 
```

Columns: `season, team_id, team_abbreviation, segment (int, 0 for team_season), coach, n_games, defined, <features...>`.

### I5 — Phase 2 outputs (T6, T7, T8)

Under `models/phase2/`:
- `roles_<tier>.json`
- `systems_<side>_<tier>.json`

Each is a `save_model` file.

Under `outputs/phase2/`:
- `roles_assign.parquet`: season, player_id, tier, cluster, max_post, p_<k>..., modern_p_<k>..., best_tier.
- `roles_centroids.parquet`
- `roles_bic.parquet`
- `roles_mapping.parquet`
- `systems_assign.parquet`: adds side, segment, coach, system_change.
- `systems_centroids.parquet`
- `systems_bic.parquet`
- `systems_mapping.parquet`
- `phase2_summary.json`: per model, the chosen configuration, baseline log-likelihoods, ARI and seeds.

## Dependency analysis

- T2 → T1 (sequential): imports sklearn and scipy.
- T5 → T4 (sequential): uses the zone counts.
- T6 → T2, T3 (sequential). T7 → T2, T5 (sequential).
- T6 ∥ T7 (independent): disjoint files and output names. Both import the clustering interface, which neither changes.
- T8 → T6, T7. T9 → T8 (and the season-level backfill finishing). T10 → T9. T14 → T10 (and the PBP backfill finishing).
- T1 ∥ T3 ∥ T4 (independent): disjoint files. T3 and T4 import neither sklearn nor scipy.
- T2 ∥ T5 (independent): disjoint files.
- T12 → T11 and T13 → T11 (sequential). T8 → T13 (it wires BR segments into the runner). T9 → T12.
- T13 ∥ T5 (independent): T5 receives segments as a parameter.
- T11 ∥ T1, T3, T4 (independent): disjoint files. The BR fetch never runs in parallel with itself and does not touch stats.nba.com.
- T15 ∥ T6, T7 (independent): T15 edits team_features.py and pbp_features.py, which T7 imports but does not edit. T8 → T15 (it uses `played_team_games`).
- T16 → T15 (conflicting: both edit team_features.py; T15 first). T16 ∥ T17 (independent: disjoint files; T17 consumes team_features' frame, whose feature columns T16 does not change). T9 → T16 (the run needs the early-era fix).
- T17 → T7 (sequential and conflicting: same files). T8 → T17 (the runner renders T17's summary fields).
- T18 → T17 (same files). T18 ∥ T8 (disjoint files). T9 → T18 (the real run needs it).
- T19 → T9, T10, T14 (it renders the T9 outputs, with names; T14 is folded into T9). T20 → T19 (conflicting: same files).
- Codependent pairs: none. `tests/synthetic.py` is owned by T2 only. T6 and T7 import it and never edit it.

## Execution waves

| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Add scikit-learn and scipy, ignore generated outputs, T3 Player-season role features per tier, T4 PBP shot-zone counts per team-game, T11 Basketball-Reference coaches fetcher and parser | — |
| 2 | T2 Weighted GMM, rank-normal transform, model selection, mapping, stability, T5 Team system features per tier, team-seasons and coach segments, T12 Fetch Basketball-Reference coaches 1979-80…2025-26, T13 Coach segments from Basketball-Reference, reconciled with the CSV | W1 |
| 3 | T6 Role models: fit, select, map, assign, T7 System models: fit, select, map, assign (offence and defence), T15 Exclude unplayed games from team-game inputs | W2 |
| 4 | T16 Available-case early-era box stats; undefined incomplete team units, T17 System mixtures in a learned PCA subspace | W3 |
| 5 | T8 Phase 2 runner and report, T18 Coach segments in seasons without fitted team-seasons | W4 |
| 6 | T9 Build the store and run Phase 2 on season-level data (PBP tier pending) | W5 |
| 7 | T10 Propose cluster names with confidence | W6 |
| 8 | T14 Fit the PBP system tier once PBP is backfilled | W7 |
| 9 | T19 Report fixes after the T9 output validation | W8 |
| 10 | T20 Consolidated fix after the final whole-branch review | W9 |

Re-planned 2026-12-19 after the wave 3 reviews (T16, T17 added) and the T8 review (T18 added, joining wave 5). Re-planned again on 2026-12-19 for the close-out: T19 was added after the T9 output validation and T20 after the final review; T14 is folded into T9.

## Live API budget

None in this phase. The approved backfill, started 2026-12-18 13:58Z (about 46,600 requests, about 32 h), feeds T9 and T14. On 2026-12-18 the user chose to reorder it: season-level first (about 17:00Z), then PBP for every season (about 15 h), then rotations (about 15 h). T9 and T10 run on season-level data; T14 adds the PBP tier. T1–T8 run on synthetic data and 2023-24 while it runs.

## Risks and open questions

1. **Head coaches per season: resolved 2026-12-18, option (b), Basketball-Reference (T11–T13).** Original note: CommonTeamRoster's Coaches set is a fetch-time snapshot. The system models do not need coach names: segments are split by `coach_changes.csv` dates, and fits are per team-season. But segment labels, and Phase 3's "players who changed coach", need correct names. Options:
   - (a) the orchestrator extends `coach_changes.csv` into a full per-season head-coach table from recall, unverified;
   - (b) the user allows fetching coach lists from another site (needs approval; Basketball-Reference's terms restrict scraping);
   - (c) the user supplies a list.

   Phase 2 can proceed without the answer. Phase 3 cannot.
2. **Few full-tier team-seasons.** There are 330 training team-seasons (11 × 30) for 27–35 features. BIC will likely choose few, diagonal or tied clusters. That is an honest result, not something to tune.
3. **Rank-normal loses magnitude.** A league-wide 3-point shift is invisible to roles by design. Raw-unit centroids show it, and era translation (Phase 5) handles levels.
4. **Older PBP shot coordinates.** `x_legacy`/`y_legacy` may be sparse or zeroed in older seasons. T4 counts these shots as `unknown_fga`. Zone shares use known-coordinate shots only, with no cut-off, and the report lists the unknown share per season. A high share is a finding for the user, not a reason to invent a threshold.
5. **The backfill may surface new schema variants** in older seasons, such as missing columns before 2001. T9 records them. A schema change to REQUIRED is a stop condition (CLAUDE.md §8 item 5).

## Verification plan

```
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run python -m simnba.phase2          # after the backfill and store build (T9)
```
