# Ledger — era regression

Plan: docs/plans/2026-12-22-simnba-era-regression.md
Approved: 2026-12-22 (user: "you already have the okay go ahead", given before the plan was written)

Decision: the work sits outside the numbered phases, on its own branch from main, because Phase 6 is in progress in other worktrees — cost if wrong: one merge later.
Decision: pace, ORtg, 3P% and 3P rate are in the regression but ridge-shrunk, with lambda chosen by hiding whole eras — unshrunk they lose to rank matching on points in the training prototype — cost if wrong: a real environment effect is understated.
Decision: ageing and regression to the mean are fitted as nuisance terms and left out of the translation — cost if wrong: part of a league effect is read as ageing, or the reverse.
Decision: the suggested method per stat comes from training CV and is fixed before the held-out run — cost if wrong: none, held-out scores are printed beside it.
Decision: the full suite runs as 3 parallel pytest processes split by file, every test included — cost if wrong: an order-dependent test could behave differently; counts are compared with the baseline.
Wave 1: dispatched T1 (branch feat/simnba-era-regression-t1, worktree simNBA-worktrees/er-t1)
Decision: league averages use all players (Phase 5 D4) and are passed to the fit as an argument; the plan's "no held-out row reaches any fit" was too strong and is corrected — one player is about 1/400 of a season — cost if wrong: negligible leakage.
Baseline (4bfde90, with DB): 1666 passed, 3 skipped (1669 collected); ruff, format, mypy clean; 361 s in 3 parallel parts on a busy machine
