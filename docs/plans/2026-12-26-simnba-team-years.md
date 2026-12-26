# Teams from every year, team against team, and a season simulator

> **For agentic workers:** one `implementer` per task from a brief, one fresh reviewer per task (CLAUDE.md sections 1 to 4).

**Status:** approved by user on 2026-12-26 ("plan A and you have approval", said to the design in chat, before this file was written)
**Feature branch:** feat/simnba-team-years, cut from fix/linux-checks at 7f7c8f7 (main plus the open Linux fix). Task branches: feat/simnba-team-years-t<ID>

## Goal
On the site a visitor can pick any team from 2007-08 to 2026-27, edit it, play it against any other edited team, and play a whole season with it in a year of his choice. Done when all three work in a browser on real data, every number has its range and tiers, and the season model is scored against a named baseline.

## Non-goals
- Teams before 2007-08: their players had no rating when the user chose A. T12 would add 1996-97 to 2006-07 and waits for the user's yes; without it T10 keeps the season files at 2007-08 and later. Teams before 1996-97 stay out.
- Playoffs, play-in, injuries, trades during a season, ageing.
- No refit of any rating. No change to Swap, Trade and System fit beyond the new 2026-27 rosters.
- No push, no deploy, no merge into main without a new yes.

## Approaches considered
| Choice | Taken | Not taken |
|---|---|---|
| Team of a year | season next to the team id, one file per season | one made-up id per team season: breaks links and `fit.json` |
| Two boards in the simulator | two separate boards | one board for both sides: a magnet id must be unique, so one player could not be on both teams |
| Season games | normal margin model, same as baseline R2 of Phase 4 | possession simulator for 1,230 games times 2,000 seasons: far too slow, and it only tied R2 on held-out games (z 0.4 and below 1 per season) |
| Opponents' strength | projected from their real minutes with the same ratings | their real net rating: built teams are pulled toward the average, real ones are not, so built teams would lose unfairly (2016-17 GSW: +5.6 projected, +11.2 real) |

## Constraints
- Python 3.12, Node 26. No new dependency.
- **Live API budget:** season 2026-27 only: LeagueGameLog P and T, CommonTeamRoster for 30 teams, ScheduleLeagueV2 = 33 requests, about 1 minute at 1.5 s spacing. Run once by the orchestrator, when no other session fetches.
- 2026-27 data stays apart from the shared tables: raw cache, parquet and DuckDB in this worktree's `data/`. The shared `data/`, `models/` and `outputs/` of the main checkout and of `simNBA-worktrees/p6` are read only.
- Three other branches are active (recent-ratings, pbp-1996, linux-checks). This plan edits none of their new files. `app_export.py` is also edited by recent-ratings: a merge is expected later.
- 8 GB of memory, 10 GB of free disk: at most 3 implementers at once.
- Copy rules of Phase 6 hold: plain words, "likely between", no em dash, tokens only from `app/tokens.css`.

## Facts checked on 2026-12-26
| Fact | Value |
|---|---|
| Share of minutes played by rated players, every season 2007-08 to 2025-26 | 100% |
| The same in 1995-96 / 2003-04 / 2006-07 | 10% / 73% / 97% |
| Projected against real net, 570 team seasons (the ratings saw these games, so this is no test) | r 0.92, RMSE 2.4 |
| Regular-season games in the game log | all seasons, 1,230 in a normal year (2011-12: 990, 2019-20: 1,059, 2020-21: 1,080) |
| Lineups sampled from minutes against real units, held-out games | z 1.24, passed |

## Model specification
**S1. Season model.** For simulated season k: draw one rating draw b (uniform over the 100), and for each team one miss m_t ~ N(0, missSd.net^2). Then
`net_t = sum_i minutes_i / 48 * (o_ib + d_ib) + m_t` and, per scheduled game,
`margin = (net_home - net_away) * n / 100 + hca + N(0, sigma^2)`, n = mean pace of the two teams (`simulator.n_possessions`). Home wins when margin > 0.
- League means cancel in the difference, so no season mean is needed.
- `hca` and `sigma`: the saved Phase 4 R2 values (learned on 2008-09 to 2023-24). `missSd.net`: `range.json`. Nothing is hand-set and nothing is refitted.
- An unrated player counts as 0 and is named. 2,000 seasons, seed 42.
- Tiers: pbp + rotation (ratings, minutes, pace), game logs (schedule). For 2026-27, minutes and pace come from game logs and the schedule from ScheduleLeagueV2; the whole season is played from the first game, results so far are not used.
- Output: wins (mean, 2.5 and 97.5 percentiles), win counts, place in the conference (ties broken at random), average wins of every team.

**S2. Validation, fixed before any score is seen.** Rows of `outputs/app_range/rows.parquet`: forward (season = origin + 1, 2011-12 to 2023-24) and held-out (2024-25, 2025-26, ratings to 2023-24). `proj_net` with `draw_var_net` replaces the player draws; opponents and own team alike. Real schedules.
- Metric: RMSE of wins; share of teams whose real wins lie in the 95% range.
- **Baseline: last season's win share times this season's games.** Paired squared error, SE clustered by team. |z| < 1.96 is a tie.
- Minutes are the real ones of the season being scored, so this tests strength to wins, not a preseason forecast. The page says so.
- The missSd was learned on the forward rows, so only the held-out coverage is a clean check. Held-out is run once, logged, and shown whatever comes out.

**S3. 2026-27 rosters.** Team = CommonTeamRoster on the fetch day. A player's weight = all his 2026-27 minutes for any team; scaled to 240 with the largest-remainder rule of `team_minutes`. Players on a roster without a minute this season get no slot. `Player.teams` = the current team. Pace = possessions per game from the box score with the estimator already in `exposure.py`. The fetch date is shown on the page.

## Data contract, version 4
```ts
// teams.json: season becomes "2026-27"; new field asOf: string (ISO date of the fetch)
// seasons/index.json
interface SeasonIndex { seasons: string[]; /* newest first, 2026-27 .. 2007-08 */
  model: { hca: number; sigma: number; missSd: number; sims: number; seed: number };
  test: { rmse: number; baselineRmse: number; z: number; verdict: Verdict; n: number; held: number; heldout: string } }
// seasons/<season>.json
interface SeasonFile { season: string; teams: SeasonTeam[]; games: [home: number, away: number][] /* positions in teams */ }
interface SeasonTeam extends Team { conf: "East" | "West"; record: { w: number; l: number } | null /* null: season not over */ }
```
Link format: `y` (Team builder), `hy` and `ay` (Simulator), Season page `t,y,s,f` + `in` (year) + `r` (replaced team id) + `seed`. A link with a team and no year means 2025-26, the only season older links could mean.

## Review Focus
1. The same player on both sides (2012-13 Heat against 2025-26 Lakers): both boards keep him, the games run (T5, T7).
2. The same franchise on both sides in different years: every label names the year (T7).
3. An old link without a year, or with a year the data lacks: opens, and says what was dropped (T3).
4. A team that did not exist or had another name that year (Seattle 2007-08, New Jersey): named as it was then; the replaced team falls back to the first team of that year (T8).
5. A season file that fails to load while the picker is open: error with Retry, the chosen team stays (T6).

## Tasks

### T1 — Let the fetch reach the running season
- **Files:** `src/simnba/config.py`, `tests/test_config.py`, `tests/test_fetch.py`
- **Shared resources:** `config keys`
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `CURRENT_SEASON = "2026-27"` and `CURRENT_TIERS = ("gamelogs", "schedule", "rosters")`; `tier_available` is true for these in 2026-27 and false for every other tier; `LAST_COMPLETE_SEASON` unchanged
  - [ ] A dry run for 2026-27 lists gamelogs 2, schedule 1, rosters unknown until gamelogs are cached
- **Tests:** `uv run pytest -q tests/test_config.py tests/test_fetch.py`
- **Model:** haiku. **Reviewer:** `reviewer-routine`

### T2 — Season model and its test
- **Files:** `src/simnba/season_sim.py`, `tests/test_season_sim.py`
- **Shared resources:** `models/app_season`, `outputs/app_season`
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `simulate_seasons(net_draws, miss_sd, pace, games, hca, sigma, sims, seed) -> wins array (sims x teams)`, vectorised, 2,000 seasons of 1,230 games in under 10 s
  - [ ] Every simulated season has exactly one win per game; equal teams with hca 0 average half their games; a planted net gap gives the exact normal win share within 3 simulation SE
  - [ ] Runner writes `season.json` (parameters, scores, coverage, seed, tiers, git commit) as in S2 and logs the held-out run
- **Tests:** `uv run pytest -q tests/test_season_sim.py`
- **Model:** haiku. **Reviewer:** `reviewer` (statistical)

### T3 — Contract 4 in the site: types, loader, links
- **Files:** `web/lib/data/types.ts`, `web/lib/data/load.ts`, `web/lib/state/url.ts`, `web/lib/results/source.ts`, `web/lib/results/types.ts`, `web/tests/fixtures`, `web/tests/unit/data.test.ts`, `web/tests/unit/url.test.ts`
- **Shared resources:** `web contract`
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `loadSeasonIndex()` and `loadSeason(season)`; the loader refuses a wrong version, a game position outside `teams`, a team that plays itself, minutes that do not total 240
  - [ ] `SideState` and `TeamState` gain `season: string | null`; `SeasonState`, `SeasonAnswer` and `Engine.season` exist; round trip of every link; Review Focus 3
- **Tests:** `npm --prefix web test -- data url`
- **Model:** haiku. **Reviewer:** `reviewer`

### T4 — Export the season files and the 2026-27 teams
- **Files:** `src/simnba/app_export.py`, `src/simnba/app_seasons.py`, `tests/test_app_export.py`, `tests/test_app_seasons.py`
- **Shared resources:** `web contract`
- **Depends on:** T1, T2, T3
- **Acceptance criteria:**
  - [ ] New options `--current-db` and `--season-model`; writes the contract above; past rosters through the existing `team_records`
  - [ ] Every slot's player is in players.json; every team season totals 240.0; games per season equal the game log (2026-27: the schedule's regular season, 82 per team)
  - [ ] Ratings, draws, league, field, sim, units and fit files stay byte-identical apart from the version
- **Tests:** `uv run pytest -q tests/test_app_export.py tests/test_app_seasons.py`
- **Model:** haiku. **Reviewer:** `reviewer`

### T5 — Season maths and engine in TypeScript
- **Files:** `web/lib/model/season.ts`, `web/lib/model/season.worker.ts`, `web/lib/model/seasonClient.ts`, `web/lib/engine/season.ts`, `web/lib/engine/index.ts`, `web/lib/engine/games.ts`, `web/lib/engine/shared.ts`, `src/simnba/app_golden.py`, `tests/test_app_golden.py`, `web/tests/golden/season.json`, `web/tests/unit/season.test.ts`, `web/tests/unit/engineGames.test.ts`
- **Shared resources:** none
- **Depends on:** T2, T3
- **Acceptance criteria:**
  - [ ] Game win chance equals Python to 1e-9; mean wins and range ends within simulation noise of the Python run
  - [ ] The simulator reads each side's team from its own season file and no longer refuses a player on both sides; real units only for an unedited 2025-26 team
- **Tests:** `npm --prefix web test -- season engineGames`; `uv run pytest -q tests/test_app_golden.py`
- **Model:** haiku. **Reviewer:** `reviewer`

### T6 — Team and year picker, reusable team editor, Team builder
- **Files:** `web/components/ui/TeamYearPicker.tsx`, `web/components/ui/TeamYearPicker.module.css`, `web/components/ui/index.ts`, `web/components/pages/team`, `web/app/parts/team`, `web/app/parts/ui`, `web/tests/unit/teamPage.test.ts`, `web/tests/unit/teamFiles.test.ts`, `web/tests/e2e/team-layout.spec.ts`
- **Shared resources:** none
- **Depends on:** T3
- **Acceptance criteria:**
  - [ ] `TeamEditor` holds court, bench, picker, add, remove, minutes, undo and reset; Team builder is built from it and loses no function
  - [ ] One dialog: year on top, that year's teams below; loading, error and Retry states; keyboard and screen reader use as in the other pickers
  - [ ] Titles name the year; 2026-27 says "rosters of <date>"; a real past team shows its real net rating beside the estimate
- **Tests:** `npm --prefix web test -- team`, `npm --prefix web run e2e -- team-layout`
- **Model:** haiku. **Reviewer:** `reviewer`

### T7 — Simulator: two team builders
- **Files:** `web/components/pages/games/SimulatorPage.tsx`, `web/components/pages/games/SimulatorPage.module.css`, `web/components/pages/games/simState.ts`, `web/components/pages/games/simBoard.ts`, `web/components/pages/games/words.ts`, `web/app/parts/simulator`, `web/tests/unit/gamesPage.test.ts`, `web/tests/e2e/games-layout.spec.ts`
- **Shared resources:** none
- **Depends on:** T5, T6
- **Acceptance criteria:**
  - [ ] Each side is a `TeamEditor` with its own year and team; swap, share, Play, stale note and seed work as before
  - [ ] Review Focus 1 and 2
- **Tests:** `npm --prefix web test -- gamesPage`, `npm --prefix web run e2e -- games-layout`
- **Model:** haiku. **Reviewer:** `reviewer`

### T8 — Season simulator page
- **Files:** `web/app/season`, `web/app/parts/season`, `web/components/pages/season`, `web/components/TopNav.tsx`, `web/tests/unit/seasonPage.test.ts`, `web/tests/e2e/season-layout.spec.ts`, `web/tests/e2e/shell.spec.ts`
- **Shared resources:** none
- **Depends on:** T5, T6
- **Acceptance criteria:**
  - [ ] Build a team, pick the year and the team it replaces, press Play: wins with range, win chart, place in the conference, standings with average wins, the replaced team's real record
  - [ ] Says: no playoffs, one rating per player for all years, the S2 result against last season's wins, tiers
  - [ ] No sideways scroll at 390 px; axe 0; Review Focus 4
- **Tests:** `npm --prefix web test -- seasonPage`, `npm --prefix web run e2e -- season-layout shell`
- **Model:** haiku. **Reviewer:** `reviewer`

### T9 — Real data, real-browser tests, docs
- **Files:** `web/public/data`, `web/tests/e2e/real`, `web/README.md`
- **Shared resources:** `web contract`
- **Depends on:** T4, T7, T8
- **Acceptance criteria:**
  - [ ] Files made by the exporter; real-data tests open five past teams, a 2026-27 team, one cross-year game and one season, and compare one of each with Python
- **Tests:** the verification plan
- **Model:** haiku. **Reviewer:** `reviewer`

### T10 — Merge main (play-by-play and ratings from 1996-97)
- **Files:** `src/simnba/app_export.py`, `src/simnba/config.py`, `tests/test_app_export.py`, `web/lib/data/types.ts`, `web/tests/unit/gamesPage.test.ts`, `web/public/data`
- **Shared resources:** `web contract`
- **Depends on:** T9
- **Acceptance criteria:**
  - [ ] Both sides' intent kept: 2026-27 rosters and season files from this branch, draw step 2^-7 and play-by-play from 1996-97 from main; old one-side-only simulator tests dropped because their code is gone
  - [ ] No name or number of players typed where the data can say it
- **Tests:** full Python and site unit suites
- **Model:** haiku. **Reviewer:** `reviewer`

### T11 — Refit and score the season model on the new ratings
- **Files:** `models/app_season`, `outputs/app_season`
- **Shared resources:** none
- **Depends on:** T10
- **Acceptance criteria:**
  - [ ] Same specification S1, seasons, baseline and seed; no choice changed after seeing a score
  - [ ] Old and new scores side by side; the second look at 2024-25 and 2025-26 is called that
- **Tests:** `uv run pytest -q tests/test_season_sim.py`
- **Model:** opus (orchestrator runs the command; statistical result). **Reviewer:** `reviewer`

### T12 — Team seasons from 1996-97
- **Files:** `src/simnba/app_seasons.py`, `tests/test_app_seasons.py`, `web/lib/data/load.ts`, `web/lib/engine/season.ts`, `web/components/pages/season`, `web/components/ui/TeamYearPicker.tsx`, `web/tests/unit`
- **Shared resources:** none
- **Depends on:** T10
- **Acceptance criteria:**
  - [ ] New Orleans is in the East in 2002-03 and 2003-04, and every season from 1996-97 passes a conference check on its own schedule (29 teams, 1998-99 with 50 games)
  - [ ] Seasons with 29 teams and 14 or 15 a conference load, simulate and match Python; names of the year (Vancouver, Washington Bullets, first Charlotte Hornets)
- **Tests:** `uv run pytest -q tests/test_app_seasons.py`, site unit tests
- **Model:** haiku. **Reviewer:** `reviewer`

### T13 — Final export and real checks
- **Files:** `web/public/data`, `web/tests/e2e/real`, `web/README.md`
- **Shared resources:** `web contract`
- **Depends on:** T9, T11, T12
- **Acceptance criteria:**
  - [ ] One export with --app at the main checkout and the new season.json; Python comparison constants refreshed; Chicago 1996-97, a 29-team season and the 50-game season opened in a real browser
  - [ ] Every page's first visit under 1.5 MB gzipped
- **Tests:** the verification plan
- **Model:** haiku. **Reviewer:** `reviewer`

## Dependency analysis
- Added 2026-12-26 after main got the 1996-97 results: T10 before all else, because T11 and T12 read merged code; T11 (model files) and T12 (code) share nothing; T13 needs both. No live request, no new dependency.
- T4 needs T1 (data), T2 (`season.json`) and T3 (types); T5 needs T2 (truth) and T3; T6 needs T3; T7 and T8 need T5 and T6; T9 needs all.
- T1, T2, T3 are independent. T4, T5, T6 are independent: Python exporter, engine, team pages. T7 and T8 share no file: T8 owns the nav.

## Execution waves
| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Let the fetch reach the running season, T2 Season model and its test, T3 Contract 4 in the site: types, loader, links | — |
| 2 | T4 Export the season files and the 2026-27 teams, T5 Season maths and engine in TypeScript, T6 Team and year picker, reusable team editor, Team builder | W1 |
| 3 | T7 Simulator: two team builders, T8 Season simulator page | W2 |
| 4 | T9 Real data, real-browser tests, docs | W3 |
| 5 | T10 Merge main (play-by-play and ratings from 1996-97) | W4 |
| 6 | T11 Refit and score the season model on the new ratings, T12 Team seasons from 1996-97 | W5 |
| 7 | T13 Final export and real checks | W6 |

## Risks and open questions
- One rating per player for all years: 2012-13 LeBron equals 2025-26 LeBron. The recent-ratings branch may change that; the season files carry only minutes, so a new rating needs no change here.
- 2026-27 rookies have no rating and count as average. Minutes are those so far, and injured players look small.
- The strongest real teams are projected too low; the season page plays all teams on the same scale.

## Verification plan
```
uv run pytest -q            (3 processes, split by file)
uv run ruff check . && uv run ruff format --check . && uv run mypy src
npm --prefix web run typecheck && npm --prefix web run lint
SIMNBA_SITE_DATA=$PWD/web/public/data npm --prefix web test
npm --prefix web run build && npm --prefix web run e2e -- --project=real --project=real-phone
npm --prefix web run build:e2e && npm --prefix web run e2e -- --project=desktop --project=phone
```
