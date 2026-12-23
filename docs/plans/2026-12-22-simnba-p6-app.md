# simNBA Phase 6: the app

**Status:** approved by user on 2026-12-22 (open questions 1, 2 and 3 all yes)
**Feature branch:** feat/simnba-p6 (from cc2a752; task branches feat/simnba-p6-t<ID>)
**Design:** `docs/plans/p6-design/mockup.html` (throwaway page with real numbers; rebuild with `python3 build_mockup.py real_team_nets.csv`)

## Goal
A deployed-ready website with six tools: Team builder, Player swap, System fit, Era machine, Simulator, Trade lab. Every output shows its range and its data tiers, and says where the model lost its test. Done when all six run in a browser from static files, the TypeScript maths matches Python on golden cases, and the checks in the verification plan pass.

## Non-goals
- No accounts, database, server, live scores, salary rules, logos or player photos.
- No new model. No change to saved Phase 2-5 models, outputs or reports.
- No deploy inside this plan. Deploying is a separate yes from the user.

## Decision: framework (user delegated it, 2026-12-22)

| Option | For | Against |
|---|---|---|
| Streamlit (CLAUDE.md §13) | Python runs directly | Needs an always-on Python server, so it fits neither Vercel nor a Worker. Little control over layout, drag or phone |
| Next.js with Python functions | Python maths stays as is | numpy and pandas in a function: slow start, size limits, not possible on a Worker |
| **Next.js + TypeScript, static export (chosen)** | Full design control. Output is a folder of files that Vercel or a Cloudflare Worker can serve unchanged. Nothing to keep running | The maths must be ported to TypeScript. Golden tests against Python cover that risk |

The simulator needs about 400,000 random possessions per game, which a browser worker does easily. This replaces the Streamlit row of CLAUDE.md §13 and §15; T16 updates both.

## Constraints
- **Node** 26 (installed). **Dependencies (need approval):** `next` 16, `react` and `react-dom` 19, `react-aria-components` 1.23 (accessible picker, slider, dialog). Dev only: `typescript`, `vitest`, `@playwright/test`, `eslint`, `eslint-config-next`, `@types/node`, `@types/react`, `@types/react-dom`, `@axe-core/playwright`. If TypeScript 7 or ESLint 10 is not yet supported by `eslint-config-next`, pin the newest supported major and record a Decision. No Python dependency.
- **Live API requests: 0.** Everything comes from data already on disk.
- `web/public/data/` is generated and gitignored; the site is built on this Mac and the built folder is deployed.
- **Another session is refactoring** `phase2-5.py`, `rapm.py`, `usage_curve.py`, `three_point.py`, `config.py` on `feat/simnba-fixes-2`. This phase adds new Python files only and edits none of those. Import `HELDOUT_SEASONS`, `TRAIN_LAST` from wherever they live at merge time.
- `strict` TypeScript, no `any`. All calculation is in `web/lib/model/` as pure functions; components never calculate.

## Model specification

**M1. App ratings (needs approval, see open question 1).** Same pooled ridge RAPM as Phase 3, lambda fixed at the saved 2154.4346900318824 (not re-tuned), B = 100 game bootstraps, seed 42, trained on 2007-08 to 2025-26 instead of to 2023-24. Tiers: pbp + rotation. Saved apart, in `models/app/` and `outputs/app/`; the validated Phase 3-4 files stay untouched and remain the only source of accuracy claims. Usage inputs use each player's latest season to 2025-26; the usage curve itself is not refitted. Check: with training cut at 2023-24 the same code must reproduce `rapm_pooled.parquet` to 1e-8.

**M2. Team projection.** Phase 4 G. With s_i = minutes_i / 48 and sum of minutes = 240: `ortg = level + home/2 + sum s_i o_i - Dbar`, `drtg = level + home/2 + Obar - sum s_i d_i`, `net = ortg - drtg`. Obar and Dbar are the possession-weighted 2025-26 league means, one per draw. Range: 2.5 and 97.5 percentiles of the equal mixture over draws b of N(rating_b, noise_sd^2 + miss_sd^2) (miss_sd from M7), solved by bisection. This is the limit of the Phase 4 method (which adds one random noise value per draw), so it needs no random numbers. A player without a rating counts as 0 and is flagged.

**M3. Swap and trade change.** Change per draw = after minus before, using the same draw for both, league means held fixed. Range: 2.5 and 97.5 percentiles of the equal mixture over draws b of N(change_b, change_miss_sd^2 * C), with C = sum over players of (change in share)^2 (M7). C = 0 gives a change of exactly 0. No game noise, because it is a change in expected rating. A player's own range is the same formula against an average player, C = 1.

**M4. Simulator.** Phase 4 H, ported: tilted points distribution, home term, usage rescale U(L), overtime, 2,000 games, seed 42. Built teams have no real five-man units, so each possession's five is drawn by systematic sampling over a freshly shuffled roster with inclusion probability s_i, which hits every player's minutes exactly. **Baseline check before use (T3):** on the 2,454 held-out games, Brier of sampled fives against actual fives, paired, SE clustered by home team. If sampled fives are worse with z >= 1.96, real unedited teams use their actual units and the app says which one it used. Pace is the base team's; an all-new team uses the league mean.

**M5. Era translation and 3-point skill (changed 2026-12-23).** The eleven stats use the league-average regression (`src/simnba/era_regression.py`, `models/era_regression/era_regression.json`, merged into main at c2505a7), not the Phase 5 rank method. Point: `max(0, rate + shift d + stretch rel d + env dZ + envRel rel dZ)`; range: centre a + b point, sigma from distance, minutes and point, learned quantiles, ends clipped around the point (`EraRegression.predict`). Nothing is refitted. 3-point percentage stays Phase 5 M5b (posterior plus drift by era distance). Seasons 1980-81 to 2023-24: 1979-80 has no pace, so it is left out.
- Why: on the same 261 held-out players the regression loses to pace-only on nothing (beats 7, ties 4), where the rank method lost on two stats; against the rank method it beats 6, ties 4 and loses 3-point attempts (z -2.5). One method for all eleven stats, also where rank did better, so the page says one thing; the 3-point attempts loss is shown on its row.
- To be said on the page or the testing page: only 12 of the 33 comparisons hold after correction for many tests; points only tie the pace adjustment; these players had been scored before for Phase 5; the point means the same season in another league, the range covers a real later season with ageing, so it is lopsided for stars; each stat is translated alone.
- Warn when the upper end is above the largest actual rate of the target season.

**M6. System fit.** `w = exp(sum_r p_r sum_j beta_rj axis_j)` per stat from the box factor fits, with the 200 bootstrap betas for the range; if the saved models hold only point betas, T2 regenerates the draws with the Phase 3 code and seed and must match the saved `w_lo`/`w_hi`. No other tool uses it.

**M7. Learned miss (added 2026-12-22 at the user's request: fix the range or call it an estimate; both are done).** The Phase 4 range counted rating uncertainty and game luck, not how far the model itself misses. Learned on training seasons only:
- Back-test: for every origin season Y from 2010-11 to 2022-23, fit `fit_app_rapm` (saved lambda, B = 100, seed 42) on 2007-08 to Y, project every team of Y+1 and Y+2 (as the Phase 4 test does) up to 2023-24. 750 team seasons.
- Error e = actual - projected; for ortg and drtg e is centred on its origin-season mean, because the app knows the season's scoring level. `miss_sd_r^2 = max(0, mean(e^2 - draw_var - noise_sd^2))`, all rows equal weight.
- Change: for each origin and team, de = e(Y+2) - e(Y+1); least squares of de^2 - (noise variances) - (variance over the draws of the paired projected change) on [1, C]; `change_miss_sd_r^2 = max(0, slope)`. The intercept is what changes with time at a team whose players stay; the tools change players, not time, so it is reported and not used.
- Honest checks: (a) forward: miss_sd learned only from targets no later than the origin, coverage on later targets; (b) held-out 2024-25 and 2025-26, once, with values from training only. The recipe was fixed before (b) and is not changed after it.
- Correction after review (2026-12-22): the first version did not subtract the draw variance of the change, although the tool adds it again through the mixture, so it was counted twice. This is a correction of the definition, decided before the new held-out counts were known.
- Change coverage is reported twice: the range the tools show (slope only) and with the intercept (a real season change also has a year passing). Neither is a clean test of a swap, and the testing page says so.
- Miss of 0 with C above 0: the ends are the plain 2.5 and 97.5 percentiles of the draws (linear interpolation, as numpy).
- Disclosure for the testing page: the miss was added after the first held-out test had shown the range too narrow (37 of 60).
- Prototype (orchestrator, scratch, before the correction): miss_sd net 2.89, ortg 2.06, drtg 1.85; change 1.88, 1.43, 1.04; forward coverage 96%, 95%, 97% of 570; held-out 53, 56, 53 of 60; held-out changes 24, 29, 26 of 30.
- The simulator does not use it: its margin ranges already hold 97%.

**M8. Learned shrink (added 2026-12-22, user: "fix all problems").** Projections run too far from the league average: in the back-test actual net moved 0.72 per projected point.
- One factor k for offence and defence (separate factors do not help: forward net rmse 3.26 with one, 3.29 with two; with one, ortg and drtg still run slightly far): k = sum(a p) / sum(p^2), a and p = actual and projected net minus their origin-season means, all M7 back-test rows (training seasons only). 95% interval by team bootstrap (seed 42).
- Applied to every rating: o, d and their draws times k, Obar and Dbar (point and draws) times k, level' = level + (1 - k)(Obar - Dbar) with the point means. So rating' = league mean + k (rating - league mean). An unrated player stays 0. All tools use the scaled values; the exporter scales once and the site knows only scaled numbers.
- Criterion, recorded before any held-out number of the scaled model is computed (the prototype had already met it on training rows, so it is a record, not a test): in the forward check (k from targets no later than the origin) the squared error of net falls with z >= 1.96, SE clustered by team, and the rmse of ortg and drtg is not higher. Prototype: net rmse 3.51 to 3.26, z 3.5, ortg and drtg also better.
- M7 is learned after the shrink: errors, draw variances and changes all use scaled values. Centred squared errors, and the squared changes of ortg and drtg, are multiplied by n/(n - 1), n = teams in the origin and season.
- Held-out, once, reported whatever it shows: rmse before and after, both against the Phase 4 baselines (`validate_projection`), coverage as in M7. Disclosure: the decision came after the unscaled held-out results were known.
- Simulator: T18 scores the 2,454 held-out games again with scaled ratings, against the same baselines, and repeats the lineup check; the site quotes only these numbers.
- **Meaning of the number:** a forecast of how good this group should be from here, not a description of 2025-26. With a season inside the ratings its own slope is about 1, so the scaled number is a worse description of that season. Every team screen says "how good this group should be from here, not how it did in 2025-26", and an unedited real team shows its actual 2025-26 net rating beside the estimate (from field.json). The number is never called the team's rating.
- **Held-out result, to be shown on the testing page as it is:** the shrink met its criterion on training rows (net rmse 3.50 to 3.26, z 3.6, 570 rows), but the 60 held-out team-seasons do not confirm it: net rmse 4.42 to 4.51 (slightly worse, z -0.5), ortg 3.43 to 3.37 and drtg 3.47 to 3.44 (slightly better, z 0.6 and 0.4, on errors minus the season mean). Coverage of net 49 of 60. No page may say that the shrink made held-out team scores better.
- Limits for the testing page: k is learned one (0.76) and two (0.68) seasons ahead, so ageing is part of it; its own uncertainty (SE about 0.04) is not in the ranges; k belongs to this lambda and is learned again if lambda changes; lambda itself was chosen on seasons that include the back-test targets; ortg and drtg coverage is judged relative to the season average; the change range is a rough estimate, no data here tests a pure swap; held-out teams missed by more than the training ones.

**What each screen must say (from the reports; T5 exports the numbers, nobody types them):**

| Screen | Statement |
|---|---|
| Team, swap, trade | "This is an estimate." plus one sentence on what the range is made of, the data tiers and the link to the testing page (user, 2026-12-22: no claim about a too narrow range on tool pages). The testing page gives the coverage before and after M7, for teams and for changes, and says that age is not modelled: one rating per player covers all his seasons since 2007-08 |
| Team, swap, trade, simulator | If M1 is approved: the test used ratings trained to 2023-24; the app adds two seasons |
| Trade | System fit is left out because it did not improve predictions |
| System fit | The style terms lost to the same model without them (0.107 worse, 2.7 SE). First line of the page |
| Era machine | Every row says where the regression lost to a baseline (3-point attempts, against rank matching); nothing is said where it won or tied |
| Simulator | Result against the rating-only baseline and the simple normal model, and margin coverage, from the T18 rerun (with unscaled ratings: Brier 0.224 against 0.234, a tie with the normal model, 97% coverage) |

## Design direction
- **Product:** test a basketball decision and see how sure the answer is. **Character:** direct, physical, honest. **World:** a coach's magnet board in a school gym.
- **Signature:** the magnet board. Players are magnets on a maple half court with a painted key; you move them. **Each magnet shows the player's position, not his number (user, 2026-12-22)**, as the roster gives it: G, F, C, G-F, C-F.
- **Second constant:** the range mark. Every estimate is a dot on a bar with its two ends written out. A bare number never appears.
- **One rich chart per screen**, everything else quiet. Team builder: 570 real team seasons as dots with this team's range over them.
- **Hallmark:** app-screen scope, theme Sport (dealt 2/3): cool paper, blue-black ink, Saira Condensed for large figures only, Albert Sans for the rest. Two changes: court green replaces the volt accent, since acid accents are a known AI look, and headings are sentence case.
- **Colour (light / dark):** paper #f6f8fa / #0f131b, card #ffffff / #161b25, ink #0d1526 / #e9edf4, accent #12805f / #2fa383, second team #c9480f / #e8743b, maple #e2c08d / #8a6b41. The pair passes the colour-blind check in both modes. Follows the system setting; no switch.
- **Type:** 88 hero figure, 28 figures, 22 page title, 18 section, 17 lead, 15 body, 13 small, 12 minimum. **Spacing:** 4px grid. **Controls:** 40px, 44px on touch. **Radius:** 12 panel, 8 control.
- **Motion:** state only, 140ms, one curve; a magnet lifts and settles; nothing on load; off with reduced motion.
- **Never:** gradients, glass, glow, emoji, eyebrows, tracked capitals, icon tiles, three equal cards, coloured-border cards, scroll fade-ins, default component styling, em dashes in copy.
- **Copy:** plain words. "Likely between", not "95% CI"; the exact definition sits on the testing page.

| Screen | Left | Right | Main action |
|---|---|---|---|
| Team builder | Court with five, bench tray | Net rating, 570-dot field, offence and defence | Add player |
| Player swap | Court with one empty ring, the two magnets beside it | Change in net with range, before and after on one axis | Swap |
| System fit | Verdict line, then player and team pickers | One range mark per stat around "no change" | none |
| Era machine | Player, season, target season; season strip with the five eras | Table: then, translated, range, per 36 minutes | Translate |
| Simulator | Two small boards, home and away | Win chance, margin histogram in two colours | Play 2,000 games |
| Trade lab | Two boards, trade lane between them | Both teams: change with range, before and after | Clear trade |

Each screen has loading, empty, error and full states. The state is in the URL so a result can be shared.

## Skills read during planning
brainstorming, writing-plans, caveman, no-ai-slop, apple-design, hallmark, unslop, dataviz. Briefs name: test-driven-development, verification-before-completion for all; plus those listed per task.

## Review focus
Each line has a test in the named task.
1. Minutes that do not add to 240, or a player above 48: blocked with a plain message, no projection (T7).
2. The same player on both teams or twice in one team: refused (T10).
3. A shared URL with an unknown player id or season, or cut short: opens with what is valid and says what was dropped (T4).
4. A player with no rating, no position or no usage row: shown as unrated, never as 0.0 with a range (T7, T9).
5. Data file fails to load, or a phone goes offline midway: error state with Retry, chosen team kept (T4).

## UI first (user, 2026-12-22; ended 2026-12-23)
Ended: the formula branch is merged into main (c2505a7) and main is merged here; the tasks on hold go on. As it was: another branch is changing the formulas. Until it is done: work on the site's look and menus only (`web/`), no maths, no `src/`, no `main` merge, no model runs.
- **Was on hold (now going on):** T17 (built, last review stopped, not merged), T18, T5, T6, T7, T8, T9, T12, T13, T14, T15.
- **Go on:** T21, T22, T10, T11, T23, T24, T25, T26.
- Pages never calculate. They ask an `Engine` (T22) and draw its answer. The site ships with the engine "not connected", which shows a plain message and no number. T12 to T14 later connect the real maths.
- Sample numbers exist only in test pages under `/parts/`. A normal build leaves those pages out.

## Tasks

### T1 — Web project, tokens, shell
- **Files:** `web/package.json`, `web/package-lock.json`, `web/next.config.ts`, `web/tsconfig.json`, `web/eslint.config.mjs`, `web/vitest.config.ts`, `web/playwright.config.ts`, `web/app/layout.tsx`, `web/app/globals.css`, `web/app/tokens.css`, `web/components/TopNav.tsx`, `web/tests/e2e/shell.spec.ts`, `.gitignore`
- **Shared resources:** `web dependencies`
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `output: "export"`; `npm run build` writes `web/out/`; scripts `dev`, `build`, `test`, `lint`, `typecheck`, `e2e` exist
  - [ ] Tokens equal the mockup's, light and dark; no literal colour or font family outside `tokens.css`; fonts self-hosted through `next/font`
  - [ ] Nav has six tools plus "How it was tested", marks the current page, scrolls sideways under 720px, no page-level sideways scroll at 390px
- **Tests:** `npm --prefix web run e2e -- shell`
- **Model:** haiku. **Reviewer:** `reviewer` (new dependencies). **Skills:** hallmark, unslop, nextjs-developer

### T2 — App ratings
- **Files:** `src/simnba/app_model.py`, `tests/test_app_model.py`
- **Shared resources:** `models/app`, `outputs/app`
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `fit_app_rapm(stints, lam, *, B=100, seed=42) -> AppRatings` (table, level, home, draws_o, draws_d, seasons, lam) built on `rapm.rapm_design` and its solver; no edit to `rapm.py`
  - [ ] Real data to 2023-24 reproduces `rapm_pooled.parquet` within 1e-8; synthetic recovery test passes; writes seed, seasons, tiers, commit
  - [ ] Betas for M6: saved draws or regenerated ones matching `factor_table.parquet`
  - [ ] `--train-last` chooses 2023-24 or 2025-26, so either answer to open question 1 needs no code change
- **Tests:** `uv run pytest -q tests/test_app_model.py`
- **Model:** haiku. **Reviewer:** `reviewer` (statistical). **Skills:** python-pro, data:statistical-analysis

### T3 — Sampled fives check
- **Files:** `src/simnba/app_lineups.py`, `tests/test_app_lineups.py`
- **Shared resources:** `outputs/app_lineups`
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `sample_fives(shares, n, rng) -> int array (n, 5)`: five different players every row; each player's share within 4 SE of his target at n = 200,000; error if a share is above 1 or the sum is not 5
  - [ ] Runner scores the 2,454 held-out games per M4 and writes the Brier difference, clustered SE, z and verdict
- **Tests:** `uv run pytest -q tests/test_app_lineups.py`
- **Model:** haiku. **Reviewer:** `reviewer` (statistical). **Skills:** python-pro, data:validate-data

### T17 — Learned miss for the ranges
- **Files:** `src/simnba/app_range.py`, `tests/test_app_range.py`
- **Shared resources:** `outputs/app_range`, `models/app/range.json`
- **Depends on:** T2
- **Acceptance criteria:**
  - [ ] M7 exactly; pure functions for the miss, the change miss and coverage, a runner that never reads a held-out season while learning
  - [ ] Synthetic recovery: a planted team miss and a planted per-share miss come back within a stated tolerance; no planted miss gives about 0
  - [ ] Real run reproduces the prototype numbers; writes seed, seasons, tiers, commit
- **Tests:** `uv run pytest -q tests/test_app_range.py`
- **Model:** haiku. **Reviewer:** `reviewer` (statistical). **Skills:** python-pro, data:statistical-analysis

### T18 — Simulator check with scaled ratings
- **Files:** `src/simnba/app_lineups.py`, `tests/test_app_lineups.py`
- **Shared resources:** `outputs/app_lineups`
- **Depends on:** T3, T17
- **Acceptance criteria:**
  - [ ] With k = 1 the Phase 4 probabilities come back exactly; with the learned k: Brier, log loss, margin coverage and verdicts against both Phase 4 baselines, and the sampled-lineup check, on the same 2,454 games
  - [ ] The parked minors of T3 are fixed (simpler edge guard, two wiring tests, note built from numbers, stale comment)
- **Tests:** `uv run pytest -q tests/test_app_lineups.py`
- **Model:** haiku. **Reviewer:** `reviewer` (statistical). **Skills:** python-pro, data:validate-data

### T19 — Leftovers in the app ratings
- **Files:** `src/simnba/app_model.py`, `tests/test_app_model.py`
- **Shared resources:** none
- **Depends on:** T2
- **Acceptance criteria:**
  - [ ] The `covers` text in the check is right for every `--train-last`; the factor branch of `main` is tested; synthetic tests raise no warnings; fitted numbers unchanged
- **Tests:** `uv run pytest -q tests/test_app_model.py`
- **Model:** haiku. **Reviewer:** `reviewer-routine`. **Skills:** python-pro

### T20 — Leftovers in the web shell
- **Files:** `web/components/TopNav.tsx`, `web/tests/e2e/shell.spec.ts`, `web/tests/e2e/helpers.ts`, `web/app/globals.css`
- **Shared resources:** none
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] Focus scrolling uses a React handler, not an effect; width tests do not depend on a project name; the nav shows that more links follow whenever it is cut off; the shell tests pass 5 times in a row with the machine busy
- **Tests:** `npm --prefix web run e2e -- shell`
- **Model:** haiku. **Reviewer:** `reviewer-routine`. **Skills:** hallmark, unslop

### T21 — Test server that drops no requests
- **Files:** `web/playwright.config.ts`, `web/tests/e2e/server.mjs`, `web/tests/e2e/shell.spec.ts`, `web/components/TopNav.tsx`
- **Shared resources:** none
- **Depends on:** T20
- **Acceptance criteria:**
  - [ ] e2e serves `web/out` with a small Node server (standard library only) instead of `python3 -m http.server`, which drops script requests under load (2 to 13% of runs of one test); each checkout gets its own port and never reuses another checkout's server
  - [ ] "a hint appears when the links grow wider" passes 200 of 200; no retries, no longer timeouts
  - [ ] Tests that need a running page wait for it; comment and code lines at most 100 characters
- **Tests:** `npm --prefix web run e2e`
- **Model:** haiku. **Reviewer:** `reviewer-routine`. **Skills:** superpowers:systematic-debugging, engineering:testing-strategy

### T4 — Data contract, loader, URL state, golden cases
- **Files:** `web/lib/data/types.ts`, `web/lib/data/load.ts`, `web/lib/state/url.ts`, `web/tests/unit/data.test.ts`, `web/tests/unit/url.test.ts`, `web/tests/fixtures`, `web/tests/golden`, `src/simnba/app_golden.py`, `tests/test_app_golden.py`
- **Shared resources:** `web data contract`
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] Types for `meta.json` (statements, tiers, seasons, commit), `players.json`, `teams.json`, `field.json` (570 real nets), `draws.bin` (Int16, scale in meta), `league.json`, `sim.json`, `eras/index.json`, `eras/<season>.json`, `fit.json`
  - [ ] Loader checks shape and version, returns loading / error / ready, retries on request, keeps chosen state on failure
  - [ ] URL encode and decode round-trips every tool's state; bad parts are dropped and reported
  - [ ] Golden files from the existing Python functions on synthetic input: projection, usage curve, tilt, game simulation (50 match-ups, 20,000 games), translation (member, outsider, tiny minutes), 3-point translation
- **Tests:** `npm --prefix web test -- data url`; `uv run pytest -q tests/test_app_golden.py`
- **Model:** haiku. **Reviewer:** `reviewer` (public interface). **Skills:** typescript-pro, engineering:testing-strategy

### T5 — Export: teams, ratings, statements
- **Files:** `src/simnba/app_export.py`, `tests/test_app_export.py`
- **Shared resources:** `web/public/data teams`
- **Depends on:** T2, T3, T4, T17, T18
- **Acceptance criteria:**
  - [ ] Writes the T4 team files for the 30 teams of 2025-26: roster, position, minutes scaled to 240, pace; plus every player rated since 2007-08
  - [ ] A traded player appears once per team with that team's minutes; a player with no roster position gets `null`
  - [ ] Every number in the statement table is read from saved outputs; missing input is an error
- **Tests:** `uv run pytest -q tests/test_app_export.py`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** python-pro, data:validate-data

### T6 — Export: eras and system fit
- **Files:** `src/simnba/app_export_eras.py`, `tests/test_app_export_eras.py`
- **Shared resources:** `web/public/data eras`
- **Depends on:** T2, T4, T28
- **Acceptance criteria:**
  - [ ] One file per season 1980-81 to 2023-24 with player totals, minutes, 3-point posterior; index with the regression models, league averages, environment, distances, eras, actual maxima
  - [ ] `fit.json` with role shares, 2025-26 team axes, betas and draws
  - [ ] Stats a season did not record are absent, not zero
- **Tests:** `uv run pytest -q tests/test_app_export_eras.py`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** python-pro, pandas-pro

### T7 — Model: projection, swap, trade, usage
- **Files:** `web/lib/model/project.ts`, `web/lib/model/usage.ts`, `web/lib/model/mixture.ts`, `web/lib/model/normal.ts`, `web/tests/unit/project.test.ts`
- **Shared resources:** none
- **Depends on:** T4
- **Acceptance criteria:**
  - [ ] `projectTeam(slots, ratings, league)`, `changeInNet(before, after, ratings)`, `usageAdjust(five, curve)`, `mixtureQuantile(means, sd, p)`; points match golden to 1e-6
  - [ ] Ranges on golden cases match a 200,000-draw Python run within 0.05; invalid minutes return a typed error
- **Tests:** `npm --prefix web test -- project`
- **Model:** haiku. **Reviewer:** `reviewer` (statistical). **Skills:** typescript-pro

### T28 — Data contract version 2 for the eras
- **Files:** `web/lib/data/types.ts`, `web/lib/data/load.ts`, `web/tests/fixtures/make_fixtures.py`, `web/tests/fixtures/data`, `web/tests/golden/era.json`, `src/simnba/app_golden.py`, `tests/test_app_golden.py`, `web/tests/unit/data.test.ts`
- **Shared resources:** `web data contract`
- **Depends on:** T4, T22
- **Acceptance criteria:**
  - [ ] eras/index.json holds the regression models, league averages and environment; noise and training flags are gone; every field checked on load
  - [ ] era.json golden cases come from `EraRegression.predict`; all other golden files keep their bytes
- **Tests:** `npm --prefix web test -- data`; `uv run pytest -q tests/test_app_golden.py`
- **Model:** haiku. **Reviewer:** `reviewer` (public interface). **Skills:** typescript-pro, python-pro

### T8 — Model: era translation, 3-point, system fit
- **Files:** `web/lib/model/era.ts`, `web/lib/model/fit.ts`, `web/tests/unit/era.test.ts`
- **Shared resources:** none
- **Depends on:** T4, T28
- **Acceptance criteria:**
  - [ ] `translateSeason(row, source, target, index)` matches golden point, low and high to 1e-6; sets the warning flag of M5
- **Tests:** `npm --prefix web test -- era`
- **Model:** haiku. **Reviewer:** `reviewer` (statistical). **Skills:** typescript-pro

### T9 — Model: simulator and worker
- **Files:** `web/lib/model/rng.ts`, `web/lib/model/simulate.ts`, `web/lib/model/simulate.worker.ts`, `web/tests/unit/simulate.test.ts`
- **Shared resources:** none
- **Depends on:** T3, T4
- **Acceptance criteria:**
  - [ ] Same seed gives the same result; win chance on the 50 golden match-ups within 4 combined Monte Carlo SEs each, and mean signed difference within 2 SEs of 0
  - [ ] Lineup source follows the T3 verdict; 2,000 games finish in the worker with the page responsive; a new run cancels the old one
- **Tests:** `npm --prefix web test -- simulate`
- **Model:** haiku. **Reviewer:** `reviewer` (statistical). **Skills:** typescript-pro

### T22 — Results interface and test pages
- **Files:** `web/lib/results`, `web/tests/fixtures/sampleEngine.ts`, `web/tests/unit/results.test.ts`, `web/next.config.ts`, `web/package.json`, `web/eslint.config.mjs`, `web/app/parts/page.parts.tsx`, `web/tests/e2e/parts.spec.ts`
- **Shared resources:** `web results interface`
- **Depends on:** T4, T21
- **Acceptance criteria:**
  - [ ] Types and `Engine` as in the brief; `notConnected` answers every call with the problem `not_connected`; no calculation
  - [ ] `npm run build` holds no `/parts/` page and no sample number; `npm run build:e2e` holds them
  - [ ] No new package; the lockfile does not change
- **Tests:** `npm --prefix web test -- results`; `npm --prefix web run e2e -- parts`
- **Model:** haiku. **Reviewer:** `reviewer` (public interface). **Skills:** typescript-pro

### T10 — Magnet board
- **Files:** `web/components/board`, `web/app/parts/board`, `web/tests/e2e/board.spec.ts`
- **Shared resources:** none
- **Depends on:** T4, T22
- **Acceptance criteria:**
  - [ ] Court, five spots, bench tray, magnets as in the mockup, position on the disc; unrated players have a dashed disc and say so in text
  - [ ] Three ways to move a player: drag (mouse and touch), tap then tap, keyboard; each move announced to screen readers; Undo restores the last move
  - [ ] A bad drop returns the magnet; a player already on a board is refused with a reason
- **Tests:** `npm --prefix web run e2e -- board`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** hallmark, unslop, apple-design

### T11 — Range mark, dot field, histogram, picker, notes
- **Files:** `web/components/ui`, `web/components/charts`, `web/app/parts/ui`, `web/tests/e2e/ui.spec.ts`
- **Shared resources:** none
- **Depends on:** T4, T22
- **Acceptance criteria:**
  - [ ] `RangeMark`, `TeamField`, `MarginHistogram`, `RangeTable`, `PlayerPicker` (search ignores accents and case), `MinutesSlider`, `TestNote`, `Button`, `LoadState`
  - [ ] Charts have hover and keyboard read-out, a text summary and a table view; axis text is HTML, at least 12px on a phone
- **Tests:** `npm --prefix web run e2e -- ui`
- **Model:** haiku. **Reviewer:** `reviewer-routine`. **Skills:** dataviz, hallmark, unslop

### T27 — Shared frame of the tool pages
- **Files:** `web/components/pages/frame`, `web/lib/state/minutes.ts`, `web/lib/state/useLinkState.ts`, `web/lib/results/source.ts`, `web/tests/fixtures/sampleSource.ts`, `web/app/parts/frame`, `web/app/parts/page.parts.tsx`, `web/tests/unit/minutes.test.ts`, `web/tests/unit/linkState.test.ts`, `web/tests/e2e/frame.spec.ts`
- **Shared resources:** none
- **Depends on:** T10, T11, T22
- **Acceptance criteria:**
  - [ ] One page source (files and engine), link state with Back and Forward, minutes that always add to 240.0, page head, panel, answer states, copy link
  - [ ] No model number is calculated; no new package
- **Tests:** `npm --prefix web test -- minutes linkState`; `npm --prefix web run e2e -- frame`
- **Model:** haiku. **Reviewer:** `reviewer` (public interface). **Skills:** typescript-pro, vercel:react-best-practices

### T23 — Layout: Team builder and Player swap
- **Files:** `web/components/pages/team`, `web/app/page.tsx`, `web/app/swap`, `web/app/parts/team`, `web/app/parts/swap`, `web/tests/e2e/team-layout.spec.ts`
- **Shared resources:** none
- **Depends on:** T10, T11, T22, T27
- **Acceptance criteria:**
  - [ ] Both screens match the design table and the mockup, with sample numbers under `/parts/`; minutes keep 240 and the user sees whose minutes moved
  - [ ] Loading, empty, error, not connected and full states; state in the URL; dropped link parts named; light, dark, 390, 768 and 1360px
- **Tests:** `npm --prefix web run e2e -- team-layout`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** hallmark, unslop, apple-design

### T24 — Layout: Simulator and Trade lab
- **Files:** `web/components/pages/games`, `web/app/simulator`, `web/app/trade`, `web/app/parts/simulator`, `web/app/parts/trade`, `web/tests/e2e/games-layout.spec.ts`
- **Shared resources:** none
- **Depends on:** T10, T11, T22, T27
- **Acceptance criteria:**
  - [ ] Both screens match the design table, with sample numbers under `/parts/`; Trade lab says salaries are not checked
  - [ ] Loading, empty, error, not connected and full states; state in the URL; dropped link parts named; light, dark, 390, 768 and 1360px
- **Tests:** `npm --prefix web run e2e -- games-layout`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** hallmark, unslop, apple-design

### T25 — Layout: Era machine, System fit, How it was tested
- **Files:** `web/components/pages/eras`, `web/app/eras`, `web/app/fit`, `web/app/tested`, `web/app/parts/eras`, `web/app/parts/fit`, `web/app/parts/tested`, `web/tests/e2e/eras-layout.spec.ts`
- **Shared resources:** none
- **Depends on:** T10, T11, T22, T27, T28
- **Acceptance criteria:**
  - [ ] The three screens match the design table, with sample numbers under `/parts/`; System fit opens with its verdict
  - [ ] Loading, empty, error, not connected and full states; state in the URL; dropped link parts named; light, dark, 390, 768 and 1360px
- **Tests:** `npm --prefix web run e2e -- eras-layout`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** hallmark, unslop, apple-design

### T26 — UI audit before the numbers
- **Files:** `web/app`, `web/components`, `web/tests/e2e`
- **Shared resources:** none
- **Depends on:** T23, T24, T25
- **Acceptance criteria:**
  - [ ] sloplint app scope 0 FAIL; no-ai-slop, unslop and apple-design findings fixed; axe 0 violations in light and dark at 390, 768 and 1360px; full keyboard run; 200% text
  - [ ] Pictures of all screens, marked as sample numbers, shown to the user
- **Tests:** `npm --prefix web run e2e`
- **Model:** haiku for fixes, opus for the audit. **Reviewer:** `reviewer`. **Skills:** hallmark, unslop, no-ai-slop, apple-design

### T12 — Real engine: team, swap, system fit, era
- **Files:** `web/lib/engine/shared.ts`, `web/lib/engine/team.ts`, `web/lib/engine/eras.ts`, `web/tests/unit/engineTeam.test.ts`, `web/tests/unit/engineEras.test.ts`, `web/tests/golden/engine_real.json`
- **Shared resources:** none
- **Depends on:** T7, T8, T10, T11
- **Acceptance criteria:**
  - [ ] Factories over the data loaders answer the questions `team`, `swap`, `fit`, `era` of `Engine` by calling `lib/model`; no formula of their own; every problem named as the pages expect
  - [ ] With the real export: Oklahoma City equals the Python projection to 0.1; Michael Jordan 1995-96 to 2023-24 equals `outputs/era_regression/example.parquet` to 0.1
- **Tests:** `npm --prefix web test`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** superpowers:test-driven-development, typescript-pro

### T13 — Real engine: trade and simulator
- **Files:** `web/lib/engine/games.ts`, `web/tests/unit/engineGames.test.ts`
- **Shared resources:** none
- **Depends on:** T9, T12, T24
- **Acceptance criteria:**
  - [ ] `trade` uses `minutesAfterTrade`, both teams with change and range; `simulate` runs in the worker, real units only for an unedited team, the same seed repeats the result, aborting ends the worker
- **Tests:** `npm --prefix web test`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** superpowers:test-driven-development, typescript-pro

### T14 — Connect the engine and test every page on the real export
- **Files:** `web/lib/results/source.ts`, `web/lib/engine/index.ts`, `web/tests/e2e/team.spec.ts`, `web/tests/e2e/games.spec.ts`, `web/tests/e2e/eras.spec.ts`
- **Shared resources:** none
- **Depends on:** T12, T13, T15, T23, T24, T25, T26
- **Acceptance criteria:**
  - [ ] All six tools answer from the real files in a normal build; no sample number and no "not connected" text left in it
  - [ ] Numbers move when minutes or players change; a share link repeats a simulator result; System fit opens with its verdict; the testing page lists every model with its baseline, win, tie or loss
- **Tests:** `npm --prefix web run e2e`
- **Model:** haiku. **Reviewer:** `reviewer`. **Skills:** superpowers:test-driven-development, dataviz

### T15 — Full export run and output check
- **Files:** none
- **Shared resources:** `web/public/data teams`, `web/public/data eras`, `models/app`, `outputs/app`, `outputs/app_lineups`
- **Depends on:** T5, T6
- **Acceptance criteria:**
  - [ ] Orchestrator runs T2, T3, T5, T6 runners; an Opus reviewer checks the output with data:validate-data; file sizes recorded; first load of any tool under 1.5 MB compressed
- **Tests:** run log and reviewer verdict
- **Model:** opus (orchestrator run, no code)

### T16 — Finish pass, docs, commands
- **Files:** `web/app`, `web/components`, `web/tests/e2e/a11y.spec.ts`, `web/README.md`, `CLAUDE.md`, `.claude/project.env`
- **Shared resources:** `project commands`
- **Depends on:** T12, T13, T14, T15
- **Acceptance criteria:**
  - [ ] sloplint app scope 0 FAIL on all seven pages; no-ai-slop list and the unslop checklist walked, findings fixed; apple-design audit has no Critical or High left
  - [ ] axe: 0 violations, light and dark, 390, 768, 1360px; usable at 200% text; full keyboard run of all six tools
  - [ ] CLAUDE.md §13 and §15 name the new stack; test, lint and type commands include `web/` (both are approval items below)
- **Tests:** full verification plan
- **Model:** haiku for fixes, opus for the audit. **Reviewer:** `reviewer`. **Skills:** hallmark, unslop, no-ai-slop, apple-design, vercel:react-best-practices

## Dependency analysis
- T1 → T4: the contract lives in the web project. T4 is the interface task: types and golden files let maths (T7-T9), parts (T10, T11) and exporters (T5, T6) run side by side.
- T2, T3 → T5; T2 → T6: exporters read the app ratings, the lineup verdict and the betas. T3 → T9: the verdict picks the lineup source.
- T12-T14 need the maths and the parts, not the real data; they use the T4 fixtures until T15.
- T5 and T6 write different files under `web/public/data`; T15 is the only task that writes both.

## Execution waves
Nothing is on hold any more (2026-12-23). A task starts as soon as what it waits for is merged, at most four builders at once.

| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Web project, tokens, shell, T2 App ratings, T3 Sampled fives check | — |
| 2 | T17 Learned miss for the ranges, T19 Leftovers in the app ratings, T20 Leftovers in the web shell, T4 Data contract, loader, URL state, golden cases | W1 |
| 3 | T18 Simulator check with scaled ratings, T21 Test server that drops no requests, T7 Model: projection, swap, trade, usage, T9 Model: simulator and worker | W2 |
| 4 | T5 Export: teams, ratings, statements, T22 Results interface and test pages | W3 |
| 5 | T28 Data contract version 2 for the eras, T10 Magnet board, T11 Range mark, dot field, histogram, picker, notes | W4 |
| 6 | T6 Export: eras and system fit, T8 Model: era translation, 3-point, system fit, T27 Shared frame of the tool pages | W5 |
| 7 | T23 Layout: Team builder and Player swap, T24 Layout: Simulator and Trade lab, T25 Layout: Era machine, System fit, How it was tested, T12 Real engine: team, swap, system fit, era | W6 |
| 8 | T15 Full export run and output check | W7 |
| 9 | T26 UI audit before the numbers, T13 Real engine: trade and simulator | W8 |
| 10 | T14 Connect the engine and test every page on the real export | W9 |
| 11 | T16 Finish pass, docs, commands | W10 |

## Risks
1. **Ported maths drifts from Python.** Golden tests in T7-T9 and two real-number checks in T12 and T14.
2. **Team ranges were too narrow (62% coverage).** Fixed with a learned miss (M7, T17) at the user's request. On the held-out teams it holds 49 of 60 (82%) after the shrink, was 37 of 60; still under 95%, the testing page says so.
3. **Haiku on visual work.** The mockup fixes the look, and T16 has an Opus audit.
4. **Merge with `feat/simnba-fixes-2`.** New files only; imports are the one contact point.
5. **Public data.** The site would publish figures derived from stats.nba.com. The user should be comfortable with that before deploying.

## Open questions for the user
1. **App ratings to 2025-26 (M1)?** Recommended: yes. Without it, everyone who debuted after 2023-24 counts as 0; that was 22% of 2025-26 playing time, Ajay Mitchell's 18 minutes a game among them. It uses the two held-out seasons for the app's ratings, which §14 forbids for validated models, so it needs an explicit yes. The validated files and every accuracy figure stay as they are.
2. Approve the npm packages listed under Constraints.
3. Approve T16's edits to `CLAUDE.md` and `.claude/project.env`.

## Verification plan
```
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
npm --prefix web run typecheck && npm --prefix web run lint && npm --prefix web test
npm --prefix web run build
npm --prefix web run e2e
node ~/.claude/skills/hallmark/scripts/sloplint.mjs web/app web/components --scope app
```
