# simNBA web app

Seven tools and a testing page: Team builder, Player swap, System fit, Era machine, Simulator,
Season simulator, Trade lab, and How it was tested. It is a static site. The browser loads data files and computes every
answer itself, so there is no server and no account.

## Run it

Tested with Node 26.

```bash
npm --prefix web ci
```

```bash
npm --prefix web run dev
```

## Make the data files

The files are in git, so this is only needed after a change of the models or the export. Commit the
new files, or the live site keeps the old numbers.

Run from the repository root. Both commands read saved models and outputs (Phases 2 to 6), write to
`web/public/data/`, and make no live request. `--main` is the folder with
`models/`, `outputs/` and `data/`; `--app` the one with `models/app/` and `outputs/app/`.

```bash
uv run python -m simnba.app_export --db data/simnba.duckdb --main . --app . \
  --out web/public/data --current-db <2026-27 database> --season-model <season.json> \
  --as-of 2026-12-26
```

- `--db`: the main DuckDB file, opened read only. It holds the tables up to 2025-26.
- `--current-db`: a DuckDB file with only the 2026-27 tables (see below). It gives the 2026-27
  rosters, minutes so far and schedule.
- `--season-model`: `models/app_season/season.json`, the season simulator's saved model (its
  home-court and noise terms, the season-long miss, and the scores of its held-out test).
- `--as-of`: the date the 2026-27 rosters were read, `YYYY-MM-DD`. The Team builder and the Season
  simulator print it as "Rosters of <date>". It cannot be before the last played 2026-27 game or
  after today.

```bash
uv run python -m simnba.app_export_eras --db data/simnba.duckdb --main . --app . --out web/public/data
```

The 2026-27 database comes from the schedule and game logs fetched for that season. Build it with
the store, from absolute paths (the views keep them):

```bash
uv run python -m simnba.store --season 2026-27 \
  --processed-dir <absolute path>/data/processed/current/processed \
  --db <absolute path>/data/processed/current/simnba.duckdb
```

The season model comes from `simnba.season_sim`, which writes `models/app_season/season.json` and
`outputs/app_season/` under the repository it runs in. Its inputs: `--db` the main DuckDB file,
`--main` the folder with `models/phase4/sim.json` and the processed play-by-play, and `--app` the
folder with `models/app/range.json` and `outputs/app_range/rows.parquet`. Its held-out seasons were
run twice, both logged in `outputs/app_season/heldout_runs.jsonl`: first on the ratings before the
1996-97 refit, then (with the same specification, seasons, baseline and seed) on the refitted
ratings, with the reason written in the log. A plain run beside that held-out block is refused, and
so is `--repeat-heldout` on its own. Any further rerun of the held-out seasons is only for a planned
change of the model, and needs both flags:
`--heldout --repeat-heldout "<reason>"`. The reason is written into the log. The exporter refuses a
`season.json` without the held-out block, since the page would have no test to show.
Any rerun that changes the held-out seasons also needs `TWICE_SCORED_SENTENCE` in `components/ui/words.ts` rewritten: the sentence names them, and `seasonIndex.test.ts` fails until it matches.

To bring 2026-27 up to date, first ask the owner: the fetch makes live requests to stats.nba.com
(about 33 for the season: two game logs, the schedule and one roster per team). Then:

```bash
uv run python -m simnba.fetch --season 2026-27 --refresh
```

`--refresh` is needed because the rosters and game logs of 2026-27 are already cached, and a run
without it keeps those old files. After the fetch, build the 2026-27 database again and export with
the new `--as-of` date. The export writes `seasons/2026-27.json` and `seasons/index.json` as well
as `teams.json`. Past seasons come from the same export, one file per season (`seasons/<season>.json`,
1996-97 to 2026-27).

Some games have no play-by-play, so the minutes of their players come from the other games.
Fifty-four games of 1996-97 have none, most of them in Sacramento (28 of its 82 games), Golden State
(18), Denver (8), Dallas (6) and Seattle (6). Each team's record and schedule are complete. Its
players' minutes come from the games it has, so a player who played only in the games without
play-by-play has no slot on that team. Four players of 1996-97 are in that case: Aaron Williams
(Denver), Melvin Booker (Golden State), Donald Royal and Felton Spencer (Orlando). Each also played
for another team that season and has a slot there. Their minutes in the lost games are not made up.
Two players above the 0.05 a game limit have no slot because the exporter's rounding gives them 0.0
minutes: Michael McDonald (Charlotte 1997-98) and Johnny Taylor (Denver 1999-00). The export tests
name them.

The Oklahoma City golden for the engine tests, `web/tests/golden/engine_real.json`, is written by
`web/tests/golden/make_engine_real.py` from the Python model (its header gives the command with
`--main`, `--app`, `--export` and `--out`). Run it again after the ratings or the league in the export
change, then commit the JSON; the tests read it as it is.

The saved models behind them come from `simnba.app_model` (player ratings to 2025-26),
`simnba.app_range` (likely ranges, pull toward the average) and `simnba.app_lineups` (sampled
fives). Running those three again fits or scores again; the last two use the held-out seasons, so
do it only for a planned change of the model. The shape of every file is `lib/data/types.ts`, and
the loader refuses files of another contract version.

## Checks

| What | Command (from the repository root) |
|---|---|
| Types, lint, unit tests | `npm --prefix web run typecheck`, `npm --prefix web run lint`, `npm --prefix web test` |
| Unit tests on the real files too | `SIMNBA_SITE_DATA=$PWD/web/public/data npm --prefix web test` |
| Site build, checked for sample numbers | `npm --prefix web run build` |
| Browser tests on real data | `npm --prefix web run build`, then `npm --prefix web run e2e -- --project=real --project=real-phone` |
| Browser tests on the test pages | `npm --prefix web run build:e2e`, then `npm --prefix web run e2e -- --project=desktop --project=phone` |
| Python values the real-data checks compare with | `uv run python web/tests/e2e/real/reference.py`, from the repository root; it writes `web/tests/e2e/real/reference.json`, which `years.spec.ts` reads. The spec fails with a sentence when the export has changed since, so rerun the script after every new export |

Both builds write `web/out`. Run `npm --prefix web run build` last before you publish: the other
build contains test pages with made-up numbers. The browser tests use the installed Chrome;
`SIMNBA_E2E_BROWSER` names another Chromium.

`tests/golden/` holds answers of the Python functions on made-up input. The TypeScript in
`lib/model/` must give the same numbers. `uv run python -m simnba.app_golden --out web/tests`
writes them again.

## Publish

Vercel publishes `main` on every push, and gives every other branch its own preview address. It
builds the folder `web` with the settings in `vercel.json`: unit tests, lint, build, and the check for
sample numbers. If one fails, the last good version stays live. GitHub runs all checks on every push
too (`.github/workflows/ci.yml`).

The site publishes figures derived from stats.nba.com data.

## Where things are

| Folder | What |
|---|---|
| `app/` | One route per tool. `app/parts/` are test pages and exist only in `build:e2e` |
| `components/board`, `components/charts`, `components/ui` | Magnet board, range marks and charts, pickers and buttons |
| `components/pages` | The pages of the tools |
| `lib/model` | The formulas, ported from Python |
| `lib/engine` | Answers of each tool, built from `lib/model` and the data files |
| `lib/data`, `lib/state` | File loading and checks; state in the address, minutes, undo |

New pages use the tokens in `app/tokens.css`: no colour or font outside them.
