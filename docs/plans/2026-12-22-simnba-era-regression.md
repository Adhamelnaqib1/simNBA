# Era regression: translate a player by the league's averages

**Status:** approved by user on 2026-12-22 ("you already have the okay go ahead")
**Feature branch:** feat/simnba-era-regression, cut from main at 7c98468 (task branches: feat/simnba-era-regression-t<ID>)
**Worktree:** /Users/a/simNBA-worktrees/er

## Goal
Fit a regression of a player's per-36 stats on the league's averages, then predict the same player when those averages change: either to a real season's or to made-up ones. Done means a fitted model for 11 stats with intervals, a what-if function, and one held-out comparison with rank matching (Phase 5), pace-only and raw carry-over.

## Non-goals
- 3P% itself: `three_point.py` already shifts it by the league's change.
- Changing Phase 5's model, outputs or report, or anything in Phase 6 (in progress in other worktrees).
- Forcing translated pts to agree with fga, fta and 3P%. Each stat is still fitted alone.

## Constraints
- Python 3.12, no new dependency, no live API request (budget 0), no existing schema changed.
- Data tier: box (game logs), 1979-80 to 2023-24. Label `["box"]`.
- Existing files are read, never edited. `outputs/phase5/` and `models/phase5/` are read only.
- Seed 42.
- Full suite: run test files in 3 parallel pytest processes (8 GB machine). Every test still runs.

## Skills read during planning
- superpowers:writing-plans, data:statistical-analysis

## Model specification

### R0. League averages
- Own-stat average, per stat and season: `m_s = 36 * sum(stat) / sum(min_stat)` over all players of `player_season_box` with `min_stat > 0`.
- `ENV = ("pace", "ortg", "fg3_pct", "fg3a_share")`:
  - `fg3_pct` and `fg3a_share` from `era_data.league_features`;
  - `pace` as `era_data.league_pace`;
  - `ortg = 100 * sum(pts) / sum(fga + c*fta - oreb + tov)` over the same usable team-games with `pts` not null.
- 1979-80 has no pace, so no pair touches it. 1983-84 and 1984-85 rest on 46 and 18 team-games; the report says so.
- `Z` = ENV standardised over the seasons with a pace (ddof 0). The scale is saved with the model.
- League averages use all players, held-out included (as Phase 5 decision D4).

### R1. Regression, one per stat
Rows: every ordered pair of a training player's seasons, both directions. Weight `w = min_s*min_t/(min_s+min_t)`. Response `rate_t - rate_s`. With `d = m_t - m_s` and `rel = rate_s/m_s - 1`:

| Block | Terms | Used to translate | Penalised |
|---|---|---|---|
| league average | `d`, `rel*d` | yes | no |
| environment | `dZ` (4), `rel*dZ` (4) | yes | ridge, lambda |
| nuisance | `g`, `(exp_t^2 - exp_s^2)/100`, `rel`, `rel*abs(g)`, `rel*g` | no | no |

- `g` = (start year t - start year s)/10. `exp` = years since the player's first season in the box table (left-censored at 1979-80).
- Shift 1 and stretch 0 mean "everyone moves by the league's change". Shift 1 and stretch 1 mean "scale by the league ratio". The data picks where between.
- The nuisance block takes out ageing and regression to the mean, so the translation answers "same season, other league". With no league change it returns the source rate exactly.
- Objective: `sum(w*(y - X b)^2)/sum(w) + lambda * sum over environment terms of (s_j b_j)^2`, `s_j` = weighted root mean square of column j.
- Point = `max(0, rate_s + translation terms)`.

### R2. Choice of lambda (training players only)
- Grid `(0, 0.01, 0.1, 1, 10, 100, inf)`; `inf` drops the environment block.
- For each of 5 player folds (seeded permutation of sorted training ids, modulo 5) and each era h: fit on the other folds' pairs with neither end in h; score this fold's cross-era pairs whose target is in h, using translation terms only.
- Pick the lambda with the lowest pooled weighted MSE; ties go to the larger. Whole eras are hidden because all folds share the same 44 seasons, so player folds alone would not catch overfitting to seasons.

### R3. Interval
- Out-of-fold points `p` for all training pairs (player folds, chosen lambda).
- `era_translate._fit_centre_and_variance(p, rate_t, D, h)`: `rate_t ~ N(a + b*p, c0 + cD*D + ch*h + cp*p^2)`, all c >= 0, `h = 1000/min_s + 1000/min_t`.
- `D` = RMS over the 5 league changes: the 4 `dZ` and `d / sd(m over seasons)`.
- `q_lo, q_hi` = 2.5% and 97.5% quantiles of the standardised residuals over cross-era training pairs.
- `lo = min(point, max(0, a + b*p + q_lo*sigma))`, `hi = max(point, a + b*p + q_hi*sigma)`.

### R4. Validation
- Held-out players: Phase 5's 722, which must equal `era_data.heldout_players`. Forward cross-era pairs, both seasons with a pace. They are scored **once**, after the code is reviewed.
- Baselines: rank matching and pace-only and raw carry-over, all recomputed here on the same pairs. The rank RMSEs must equal `outputs/phase5/translation_summary.parquet` to 1e-9.
- Gain and player-clustered SE from `era_translate.weighted_comparison`; verdict words from `stats_util.verdict`. 11 stats x 3 comparisons, no multiplicity correction; the report says so.
- **Suggested method per stat** is fixed from the training CV of R2 (regression at the chosen lambda against rank with fold references, both directions), before the held-out run. "either" when |z| < 1.96. Held-out scores never change it.
- Disclosure: these held-out players were already scored for the Phase 5 method, and the idea for this model came after seeing that rank lost to pace-only there. This is not a fresh test.

### R6. Sensitivity checks (added after the final review; they change no choice)
League averages include the held-out players, who play 16% to 24% of each season's minutes, so the averages carry a little of the answer. Three checks on the held-out result: the scored player taken out of the averages; averages from training players only, refitted; standard errors clustered by player and target season. A result is called firm only when it survives Holm over all 33 comparisons and keeps its verdict in all three checks.

### R5. Made-up leagues
A made-up league starts from 2023-24, sets one input to its 1995-96 value and moves every average that follows from it by definition: pace scales every per-36 average, ORtg scales points, the 3PA share scales 3PA, and 3P% moves nothing else because ORtg is held. "All four" applies them together. Holding a stat's own average fixed while pace changes was the first version; it is wrong because the own average carries most of the effect.

### Planning prototype (training players, cross-era pairs both directions, approximate)
Weighted RMSE per 36. "Hidden era" = R2 scores.

| stat | shift | stretch | rank | pace-only | regression, lambda inf, hidden era | best lambda, hidden era |
|---|---|---|---|---|---|---|
| fga | 1.01 | 1.00 | 2.958 | 2.926 | 2.917 | 10 (2.917) |
| fg3a | 1.00 | 0.44 | 1.471 | 1.929 | 1.499 | 1 (1.499) |
| fta | 0.98 | 0.74 | 1.677 | 1.760 | 1.655 | 100 (1.655) |
| ast | 1.18 | 0.85 | 1.293 | 1.268 | 1.275 | 0.1 (1.273) |
| oreb | 0.93 | 0.50 | 0.680 | 0.714 | 0.679 | 1 (0.671) |
| dreb | 1.23 | 1.22 | 1.094 | 1.108 | 1.092 | 1 (1.088) |
| tov | 1.11 | 0.93 | 0.632 | 0.662 | 0.629 | 10 (0.629) |
| stl | 1.01 | 0.73 | 0.374 | 0.389 | 0.373 | 1 (0.372) |
| blk | 1.08 | 0.17 | 0.452 | 0.449 | 0.449 | 1 (0.444) |
| pf | 0.95 | 0.85 | 0.902 | 0.912 | 0.893 | 0.1 (0.891) |
| pts | 1.03 | 0.90 | 4.179 | 4.117 | 4.108 | 10 (4.108) |

The prototype split players into folds in box-table order. The plan's rule (R2, sorted ids) stands, so cross-validated numbers move a little. T1's values under the rule, which T3 must match to three decimals: hidden-era RMSE / lambda: fga 2.924 / inf, fg3a 1.499 / 10, fta 1.656 / inf, ast 1.272 / inf, oreb 0.672 / 1, dreb 1.089 / 1, tov 0.629 / inf, stl 0.372 / 1, blk 0.444 / 1, pf 0.892 / 1, pts 4.120 / inf. Shift and stretch without the environment block, and pace-only, equal the table above.

## Tasks

### T1 — Regression model, interval and what-if
- **Files:** `src/simnba/era_regression.py` (new), `tests/test_era_regression.py` (new)
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `league_env(con, seasons, coef) -> pd.DataFrame` indexed by season, columns ENV; its pace equals `league_pace`
  - [ ] `league_means(box, stat) -> pd.Series`; the model carries each ENV mean and sd and the stat's sd of `m`, all over the seasons with a pace
  - [ ] `fit(...) -> EraRegression` (frozen: stat, shift, stretch, env and env-by-rel coefficients, nuisance coefficients, lambda, cv table, interval parameters, scale, seed) per R1 to R3
  - [ ] `EraRegression.predict(rate, minutes, source: LeagueState, target: LeagueState) -> (point, lo, hi)`; `LeagueState` = the stat's league average plus the 4 ENV values, so made-up leagues work. Non-finite, or non-positive minutes or league average: `ValueError`
  - [ ] `backtest_units(...)` returns the pairs with regression, rank, pace-only and raw predictions, `lo`, `hi`
  - [ ] Held-out players reach the fit only through the league averages, which cover all players (R0, D4); `fit_regression` and `backtest_units` take those averages as an argument
- **Tests:** planted recovery of shift 1.0, stretch 0.5 and one ENV effect with ageing in the data (0.1); lambda goes to `inf` or shrinks a pure-noise ENV block; no league change returns the source rate exactly; shift 1/stretch 1 equals the ratio, shift 1/stretch 0 the shift; planted 95% interval covers 0.93 to 0.97; intervals widen with D and with fewer minutes; with the league averages held fixed, changing held-out rows leaves the fit identical; bad input raises. `uv run pytest -q tests/test_era_regression.py`
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` (statistical method)
- **Skills for the brief:** superpowers:test-driven-development, data:statistical-analysis, superpowers:verification-before-completion

### T2 — Runner and report
- **Files:** `src/simnba/era_regression_run.py` (new), `tests/test_era_regression_run.py` (new), `tests/test_era_regression.py` (two Minor findings of the T1 review)
- **Shared resources:** `outputs/era_regression/`, `models/era_regression/` (new folders)
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] `python -m simnba.era_regression_run` has two stages: `--stage train` (fit, CV, suggested methods, model JSON) and `--stage heldout` (needs the train stage's files, refuses to score when the model's inputs changed, appends one line per run to `heldout_runs.jsonl`), plus `--report-only`
  - [ ] Paths are arguments: `--db`, `--phase2-dir`, `--phase5-dir`, `--outputs-dir`, `--models-dir`, `--report`
  - [ ] Report `reports/generated/era_regression.md`: losses first; held-out table with all baselines; coefficients in plain words; suggested method per stat; coverage; Jordan and the top-8 1995-96 Bulls in 2023-24, regression beside rank; a what-if table for Jordan; tier, limits and the R4 disclosure
  - [ ] `--report-only` is byte-identical
- **Tests:** end-to-end on a small in-memory league written to a temporary DuckDB file; stage order; losses named first; suggested method ignores held-out scores. `uv run pytest -q tests/test_era_regression_run.py`
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` (statistical claims in a report)
- **Skills for the brief:** superpowers:test-driven-development, superpowers:verification-before-completion

### T3 — Real run
- **Files:** none
- **Shared resources:** `outputs/era_regression/`, `models/era_regression/`, `reports/generated/era_regression.md`
- **Depends on:** T2
- **Acceptance criteria:**
  - [ ] Train stage matches the prototype table; rank RMSEs match Phase 5; the held-out stage runs once
- **Tests:** `--report-only` twice, then compare
- **Model:** opus (orchestrator run)
- **Reviewer:** `reviewer` (final whole-branch review)

### T4 — Final fixes and sensitivity checks
- **Files:** `src/simnba/era_regression_run.py`, `tests/test_era_regression_run.py`
- **Shared resources:** `outputs/era_regression/` (new files only)
- **Depends on:** T3
- **Acceptance criteria:**
  - [ ] `--stage sensitivity` per R6 writes its own files and changes no existing one
  - [ ] The summary separates firm results from those near the line
- **Tests:** `uv run pytest -q tests/test_era_regression_run.py`
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` (statistical claims)

## Dependency analysis
- T2 -> T1 (sequential): the runner calls the model's functions
- T3 -> T2 (sequential): the run needs the runner
- T4 -> T3 (sequential): it follows the final review of the real run

## Execution waves
| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Regression model, interval and what-if | — |
| 2 | T2 Runner and report | W1 |
| 3 | T3 Real run | W2 |
| 4 | T4 Final fixes and sensitivity checks | W3 |

## Risks and open questions
- Ageing and league trends both move with time. The nuisance block separates them only as far as players of different ages lived through the same league change.
- Only 44 seasons carry league averages, so the four extra averages are weakly pinned down. R2 shrinks them; a made-up league far from any real one is extrapolation, and `D` widens its interval.
- Multiplying 3PA by the league ratio overshoots (training RMSE 1.596 against 1.493 with a fitted stretch). For blocks it does not (0.446 against 0.450); the first version of this line said it did.

## Verification plan
```
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run python -m simnba.era_regression_run --report-only
```
