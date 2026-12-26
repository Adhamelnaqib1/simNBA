# simNBA

simNBA models what happens to an NBA player's numbers when his surroundings change: a new team, new
team-mates or a different era. It learns player roles and team styles from public NBA data, measures
individual impact, projects team strength from a roster, simulates games, and translates seasons
between eras.

Each model was tested on seasons or players it never saw, against simple baselines where a fair one
exists. **Losses are reported next to wins**, including for the idea the project started from.

- [Results](#results)
- [How it works](#how-it-works)
- [Install](#install)
- [Run the pipeline](#run-the-pipeline)
- [Development](#development)
- [Limits](#limits)

## Status

| Part | State |
|---|---|
| Data layer, roles, styles, player impact, projection, simulator, era translation | Done |
| League-average era regression | Done |
| Web app | Done, live at [simnba.vercel.app](https://simnba.vercel.app). Source in `web/`, see [`web/README.md`](web/README.md) |

## Results

"Beats" and "loses" mean a difference of at least 1.96 standard errors. Anything closer is a tie.

| Model | Held-out test | Result |
|---|---|---|
| Player roles (Gaussian mixture) | 2024-25 and 2025-26 | Four modern roles; beats a single-group model |
| Team systems (Gaussian mixture) | Same | **No discrete systems found.** Teams vary along continuous style axes |
| Style effects on player stats (penalised Poisson regression) | 622 player-seasons after a team or coach change | Beats carrying last season over, but **loses to the same model without style**. Style is excluded downstream |
| Usage against efficiency (spline regression) | 445 players | **Ties** carrying efficiency over |
| Player impact (regularised adjusted plus-minus, RAPM) | 36,179 stints | Beats the league average and last season's team ratings |
| Team net rating from the roster | 60 team-seasons, actual minutes | Error 4.41, against 5.53 for last season's rating. **95% intervals cover only 60%** |
| Possession simulator (Monte Carlo) | 2,451 games, actual lineups | Brier score 0.2239, against 0.2348 for a rating-only model and 0.2255 for a normal approximation. **Ties** the normal approximation (see note) |
| Era translation by rank (quantile mapping) | 6,444 season pairs, 261 players | Against a pace adjustment: beats 4 stats, ties 5, **loses 2** |
| Era translation by league averages (ridge regression) | Same pairs | Against a pace adjustment: beats 7 stats, ties 4. Only 12 of its 33 baseline comparisons hold up under stricter checks |
| Three-point skill (beta-binomial regression) | 5,781 season pairs, 240 players | Beats the raw percentage; **ties** the version without free-throw data |

**Note on the simulator.** With errors clustered by home team, it beats the rating-only model (2.9
standard errors). Clustered by both teams, the lead is 2.0 standard errors, right at the cut-off of
1.96, and it was 1.9 before the older seasons were added. Treat that advantage as unproven.

**Note on the older seasons.** Play-by-play from 1996-97 to 2006-07 was added later. It changed no
verdict in the table. Team net rating and win chances barely moved, but the error in team offence and
defence ratings went up (3.43 to 3.55 and 3.47 to 3.58 points per 100 possessions). The player impact
model now covers 2,652 players in its training seasons, against 1,893 before.

**Note on the web app.** The site uses team ratings pulled toward the average, so its scores differ
from the table. There, team net rating (error 4.49 against 5.53) and win chances (Brier score 0.2263
against 0.2348 for the rating-only model) are both **ties** with the simple baselines.

## How it works

```mermaid
flowchart TD
    A[NBA stats and coach history] --> B[Raw cache, Parquet and DuckDB]
    B --> C[Player roles and team style axes]
    B --> D[Stints: who was on the court]
    C --> E[Style effects on player stats]
    B --> F[Usage and efficiency curve]
    D --> G[Player impact]
    E -. failed its test, not used .-> H
    G --> H[Team projection]
    G --> I[Possession simulator]
    F --> I
    B --> J[Eras and era translation]
```

Rules the models follow:

- **Learned, not hand-set.** Multipliers are fitted and shrunk toward "no effect".
- **No invented data.** Tracking starts in 2013-14, so earlier seasons have no tracking features.
- **Held-out data stays out of fitting.** The seasons 2024-25 and 2025-26 are held out for roles, styles,
  impact, projection and simulation. One player in five is held out for era translation. League
  averages used for era translation include all players.
- **Projections carry intervals**, and the reports state how often those intervals were right.
- **Fixed seed (42)** for every random step.

### Data

| Data | First season used |
|---|---|
| Game logs | 1979-80 |
| Season dashboards, shot zones | 1996-97 |
| Play-by-play, rotations | 1996-97 |
| Lineups | 2007-08 |
| Play types | 2012-13 |
| Player tracking | 2013-14 |

The last season is 2025-26. Statistics come from stats.nba.com through
[`nba_api`](https://github.com/swar/nba_api). Coach history comes from Basketball-Reference.

### Repository layout

```
src/simnba/       pipeline and models
tests/            unit, recovery and real-data tests
data/reference/   small hand-kept tables
docs/plans/       plan and decision log for each phase
web/              the web app
```

Raw data, fitted models, outputs and generated reports are **not** in the repository, so a fresh clone
has to fetch the data and run the pipeline. The exception is `web/public/data/`: the figures the web
app shows are committed, so the site builds without running the pipeline.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/Adhamelnaqib1/simNBA.git
cd simNBA
uv sync
```

Check the install. Tests that need the real database are skipped when it is missing.

```bash
uv run pytest -q
```

## Run the pipeline

Every command has `--help`. Times are approximate, from one laptop.

> **Before you fetch.** A full history means tens of thousands of requests and takes days. Requests run
> one at a time with a pause between them. Never run two fetches at once, and check each site's terms
> of use first. Finished downloads are cached, so an interrupted run resumes where it stopped.

Steps 1 to 4 show one season. Steps 5 to 10 need **every** season listed under [Data](#data), so repeat
steps 1 to 3 for each one first. `--allow-multi-season` lets the fetch commands take more than one.

| Step | Command | Result | Time |
|---|---|---|---|
| 1 | `uv run python -m simnba.fetch --season 2023-24` | Raw API cache | Not recorded |
| 2 | `uv run python -m simnba.bref_coaches --season 2023-24` | Coach history | Not recorded |
| 3 | `uv run python -m simnba.store --season 2023-24` | Parquet and DuckDB | 20 min for 2007-08 to 2025-26, not timed from 1996-97 |
| 4 | `uv run python -m simnba.report_phase1 --season 2023-24` | Data report | Not recorded |
| 5 | `uv run python -m simnba.phase2` | Roles and styles | 1 to 2.5 hours |
| 6 | `uv run python -m simnba.phase3` | Style effects, usage curve, player impact | 30 min with cached stints |
| 7 | Style gate, below | Whether later steps may use style | 81 s |
| 8 | `uv run python -m simnba.phase4` | Benchmarks, projection, simulator | 25 min |
| 9 | `uv run python -m simnba.phase5` | Eras, translation, three-point skill | 40 s |
| 10 | Era regression, below | Second translation method | 18 s to train, 48 s for sensitivity |

Reports are written to `reports/generated/`. Steps 5 to 9 overwrite their earlier results. Add
`--report-only` to steps 5, 6, 8, 9 or 10 to rebuild a report without fitting.

**Style gate (step 7).** Step 8 reads its result, so run it first. If style ever passes the gate, step 8
stops with `NotImplementedError`, because using style there has not been built.

```bash
uv run python -m simnba.phase3 --parts factors --axis-source prior --B-factors 0 \
  --models-dir models/phase4/gate --outputs-dir outputs/phase4/gate \
  --report reports/generated/phase4_gate.md
```

**Era regression (step 10).** Run the stages in order. Each held-out run is logged.

```bash
uv run python -m simnba.era_regression_run --stage train
uv run python -m simnba.era_regression_run --stage heldout
uv run python -m simnba.era_regression_run --stage sensitivity
```

## Development

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src

npm --prefix web ci
npm --prefix web test
```

The other web checks are in [`web/README.md`](web/README.md).

- **Real-data tests** use `data/simnba.duckdb`. To use another file, set `SIMNBA_DUCKDB`:

  ```bash
  SIMNBA_DUCKDB=/path/to/simnba.duckdb uv run pytest -q
  ```

- **Git worktrees** have no data of their own. Pass absolute paths to the main checkout, for example
  `--db`, `--outputs-dir` and `--models-dir`. Such a run overwrites the main checkout's results. Run
  `fetch` and `bref_coaches` only from the main checkout, because they have no path options.
- **Stints** are cached. `uv run python -m simnba.phase3 --rebuild-stints` rewrites that shared cache.
- **Project rules** are in [`CLAUDE.md`](CLAUDE.md). Plans and decisions are in
  [`docs/plans/`](docs/plans/). The code was written with AI coding agents under those rules, with
  separate review of each task.

## Limits

- The projection and simulator tests use the minutes and lineups that were really played. They test the
  player ratings and are not forecasts.
- Players the impact model has never seen count as zero, which hurts projections with many newcomers.
- Player impact is one value across all seasons since 1996-97. Ageing is not modelled there.
- A translated season is "the same season in another league", not a prediction of a career.
- Role and style names are interpretations of averages, each with a stated confidence.
- The held-out seasons and the held-out players for era translation have been scored more than once,
  the seasons again after the older play-by-play was added, so those results are not a completely
  fresh test.
- Games whose lineups cannot be rebuilt from the data are left out. In 1996-97 that is 54
  of 1,189 games, about 1 in 22, and 44 of them involve Sacramento or Golden State.

simNBA is an independent project and is not affiliated with the NBA or Basketball-Reference.
