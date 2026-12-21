# Ledger — simnba-p5-era-translation

Append-only. Never re-dispatch a task marked complete. Read this first after any restart or compaction.

Plan: docs/plans/2026-12-21-simnba-p5-era-translation.md
Approved: 2026-12-21

Plan: written 2026-12-21 by the Opus planner on feat/simnba-p5 (from feat/simnba-p4 at bf19209); plan_waves exit 0, 3 waves (W1 T1-T4, W2 T5, W3 T6). Briefs in /Users/a/simNBA-worktrees/p5-scratch/.
User decisions 2026-12-21: a cheaper model executes every role (exception to CLAUDE.md §1); held-out = seeded 20% player split; Phase 4 follow-ups (newcomer prior, projection interval back-test) deferred to Phase 6 prerequisites.
Decision: D1. No per-season GLM effects for era translation. With player effects, season effects and age, a linear era trend and linear ageing are not separately identified (age–period–cohort identity; Phase 3 hit the same problem and dropped linear age). Quantile mapping needs no such constraint. — Cost if wrong: a multiplicative within-player translation would have been sharper for stats whose spread changes little.
Decision: D2. Per-36-minute rates, not per-100 possessions. Team logs have NULL oreb/tov in every 1979-80 game and in 1,840 of 1,886 (1983-84) and 1,868 of 1,886 (1984-85) team rows, so possessions are undefined there. Player-log minutes exist for every season. — Cost if wrong: per-minute rates carry team pace; baseline B2 and the report's pace column show how much.
Decision: D3. Era count K comes from GMM BIC on the Horn-selected PCA scores. Plain-BIC contiguous segmentation is not used: on these autocorrelated league trends BIC keeps falling up to K = 12 (prototype), so it cannot choose K. An autocorrelation-corrected BIC picks K = 1, also useless. Boundaries come from an exact contiguous DP segmentation at that K. — Cost if wrong: a different K changes which pairs are "cross-era"; the translation itself does not depend on K.
Decision: D4. League features and league pace use all players' rows, held-out included. They are league context, not targets, and one player is about 1/400 of a season. — Cost if wrong: negligible leakage into era boundaries.
Decision: D5. A translation's point estimate keeps the player's within-season rank (no regression to the mean), because the product question is "this season, in another environment". The back-test targets are later actual seasons, so their errors include ageing and regression to the mean. The fitted slope ρ is reported as a diagnostic. — Cost if wrong: point errors on the back-test are larger than a projection model's would be.
Decision: D6. Hypothetical translations (the worked example, Phase 6's Era Machine) use the interval model with gap = 0 and target minutes = source minutes. This setting is not separately validated. — Cost if wrong: those intervals can be somewhat too wide or too narrow.
Decision: D7. The rule-change candidates are 1994-95 (3-point line shortened), 1997-98 (line restored), 2001-02 (zone defence legal), 2004-05 (hand-check enforcement) and 2018-19 ("freedom of movement"). They come from the planner's memory and are not verified against a source; the report says so. — Cost if wrong: a mislabelled candidate row.
Decision: D8. The 3P model shares κ and b across seasons and uses the FT% posterior mean as a fixed covariate (two-stage). First-stage uncertainty is not propagated. — Cost if wrong: 3P intervals slightly too narrow; held-out coverage shows it.
Decision: D9. Executor exception to CLAUDE.md §1 (user decision). The escalation ladder's Opus step becomes "stop and ask the user" (S4).
