# simNBA

NBA system fit, player swap and era translation model. Learns each team's offensive and defensive
system from stats.nba.com data, learns how each system changes each role's stats, and projects
players, lineups and teams across systems and eras with intervals.

Status: Phases 0 to 5 are done. Their reports are in `reports/generated/` (`phase1_2023-24.md`,
`phase2.md`, `phase3.md`, `phase4.md`, `phase5.md`, and the style gate `phase4_gate.md`); that folder
is not in git, so a fresh clone has to run the steps below first. Phase 6 (the app) is next. Phase
plans and ledgers are in `docs/plans/`; `CLAUDE.md` says how the project is built.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Run order

Every command below has `--help`, which lists its flags. Run times are approximate, measured on
this Mac from the ledgers. Run from the main checkout (`/Users/a/simNBA`), or see Worktrees below.

Steps 1 to 4 show one season (2023-24) as an example. Phases 2 to 5 need the raw cache and the store
for 1979-80 to 2025-26, each tier from its first season (`config.FIRST_SEASON`). Play-by-play and
rotation are backfilled from 2007-08 (`config.PBP_BACKFILL_FIRST_SEASON`). Phase 2 loads the
Basketball-Reference pages for 1979-80 to 2025-26 and raises if one is missing. Phase 3 needs
1985-86 to 2025-26, with RAPM from 2007-08. Phase 5 needs 1979-80 to 2023-24. Such a multi-season
fetch needs the user's approval and `--allow-multi-season`.

| Step | Command | Reads | Writes | Approx. time |
|---|---|---|---|---|
| 1 | `uv run python -m simnba.fetch --season 2023-24` | stats.nba.com (live) | `data/raw/` cache and `data/raw/_fetch_log.jsonl` | not recorded |
| 2 | `uv run python -m simnba.bref_coaches --season 2023-24` | Basketball-Reference (live, at least 3 s apart) | `data/external/bref_coaches/` | not recorded |
| 3 | `uv run python -m simnba.store --season 2023-24` | `data/raw/` | `data/processed/raw/` Parquet and DuckDB views in `data/simnba.duckdb` | about 20 min for 2007-08 to 2025-26 |
| 4 | `uv run python -m simnba.report_phase1 --season 2023-24` | raw cache, fetch log, DuckDB | `reports/generated/phase1_2023-24.md` | not recorded |
| 5 | `uv run python -m simnba.phase2` | DuckDB, `data/external/`, `data/reference/` | `models/phase2/`, `outputs/phase2/`, `reports/generated/phase2.md` | 1 to 2.5 hours |
| 6 | `uv run python -m simnba.phase3` | DuckDB, Phase 2 outputs, stint cache | `models/phase3/`, `outputs/phase3/`, `reports/generated/phase3.md`, and the stint cache `data/processed/derived/stints/` if it is missing | about 15 min with cached stints |
| 7 | Style gate (below) | DuckDB, Phase 2 outputs | `models/phase4/gate/`, `outputs/phase4/gate/`, `reports/generated/phase4_gate.md` | about 81 s |
| 8 | `uv run python -m simnba.phase4` | DuckDB, Phase 2 and 3 outputs, gate outputs, stint cache | `models/phase4/`, `outputs/phase4/`, `reports/generated/phase4.md`, `phase4_calibration.svg` | about 6 to 11 min |
| 9 | `uv run python -m simnba.phase5` | DuckDB, Phase 2 outputs | `models/phase5/`, `outputs/phase5/`, `reports/generated/phase5.md` | about 40 s |

Notes:

- **Fetch** makes live calls to stats.nba.com, one at a time, at least 0.6 s apart. Use `--tier` to
  limit tiers. A multi-season fetch (`--allow-multi-season`) needs the user's approval first. Never
  run two fetches at the same time, in any checkout. Run fetch only from the main checkout: it has
  no path flags.
- **Bref coaches** is the only non-stats.nba.com source. It is user-approved and low volume. A
  multi-season run needs `--allow-multi-season` and the user's approval.
- **`simnba.coaches`** has no command line. It is a library module that the Phase 2 code uses.
- **Store** takes `--season` once per season. It builds the Parquet and DuckDB views from the raw cache.
- **Phases 2 to 5** refit and overwrite their models, outputs and reports on every run. Add
  `--report-only` to re-render the saved report without fitting. This works for `phase2`, `phase3`,
  `phase4` and `phase5`.
- **Phase 3 `--rebuild-stints`** rewrites the shared stint cache under `data/processed/`.

### Style gate

`phase4` reads the style gate's Phase 3 outputs from `outputs/phase4/gate` (its `--gate-dir` default),
so the gate must run first. If the gate passes, `phase4` raises `NotImplementedError` and needs a
re-plan (see `uv run python -m simnba.phase4 --help`).

```bash
uv run python -m simnba.phase3 --parts factors --axis-source prior --B-factors 0 \
  --models-dir models/phase4/gate --outputs-dir outputs/phase4/gate \
  --report reports/generated/phase4_gate.md
```

## Worktrees

Every default path is derived from the code's own folder (`config.ROOT`). A git worktree has no
`data/`, `models/`, `outputs/` or `reports/` of its own. The committed `data/reference/` is there,
but everything else must come from the main checkout. In a worktree, pass every path flag as an
absolute path to the main checkout (`/Users/a/simNBA`). Example:

```bash
uv run python -m simnba.store --season 2023-24 \
  --raw-dir /Users/a/simNBA/data/raw \
  --processed-dir /Users/a/simNBA/data/processed \
  --db /Users/a/simNBA/data/simnba.duckdb
```

Warning: with the main checkout's paths, a worktree run overwrites the main checkout's store, models,
outputs and reports with that branch's code. `--report-only` still overwrites the report (and the
Phase 4 SVG).

The path flags per command are: `store` (`--raw-dir`, `--processed-dir`, `--db`); `report_phase1`
(`--raw-dir`, `--processed-dir`, `--db`, `--fetch-log`, `--coach-csv`, `--out-dir`); `phase2`
(`--db`, `--bref-cache`, `--models-dir`, `--outputs-dir`, `--report`, `--names`); `phase3` and the
style gate (`--db`, `--processed-dir`, `--phase2-dir`, `--models-dir`, `--outputs-dir`, `--report`,
optional `--rotation-unavailable`, whose default file is committed);
`phase4` (`--db`, `--processed-dir`, `--phase2-dir`, `--phase3-models-dir`, `--phase3-outputs-dir`,
`--gate-dir`, `--models-dir`, `--outputs-dir`, `--report`, `--svg`); `phase5` (`--db`,
`--phase2-dir`, `--models-dir`, `--outputs-dir`, `--report`). `fetch` and `bref_coaches` have no path
flags, so run them only from the main checkout.

## Checks

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
```

Some tests use the real database at `SIMNBA_DUCKDB` and skip without it. Others fall back to the
default `data/simnba.duckdb` of the checkout they run in, so in the main checkout they run without the
variable. In a worktree that default file is absent, so every real-database test needs the variable.
The full suite with the database takes about 3 minutes:

```bash
SIMNBA_DUCKDB=/Users/a/simNBA/data/simnba.duckdb uv run pytest -q
```
