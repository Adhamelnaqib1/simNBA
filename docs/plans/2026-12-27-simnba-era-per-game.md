# Era machine: per game at the player's own minutes

**Status:** approved by user on 2026-12-27
**Feature branch:** feat/simnba-era-per-game  (task branches: feat/simnba-era-per-game-t<ID>)

## Goal
The Era machine shows per-game numbers instead of per-36 numbers. "Then" and "Moved" both use the
minutes per game the player really played in the source season, and the page shows those minutes.
Success: Stephen Curry 2023-24 (74 games, 2,420 minutes, 1,956 points) shows 32.7 minutes and
26.4 points under "Then", not 29.1.

## Non-goals
- No refit. The era model stays fitted on per-36 rates; only what is shown is scaled.
- No estimate of how many minutes the player would get in the other league.
- 3-point percentage does not change.

## Constraints
- Python 3.12, TypeScript strict. No new dependency. No live request.
- Data tier: box.

## Model specification
No new model. For each count stat: shown value = per-36 value * (minutes per game / 36), applied to
"Then", the moved point and both ends of the range. Minutes per game = season minutes / games, over
games with minutes above 0. The "above every regular player" mark is still judged on the per-36
rate, before scaling.

The range is for the same minutes: it does not cover a change in minutes, and the page says so.
The past tests scored per-36 rates, so the Tested page keeps its per-36 wording.

## Tasks

### T1 — Export games played and show per-game numbers
- **Files:** `src/simnba/era_data.py`, `src/simnba/app_export_eras.py`, `src/simnba/app_export.py`, `tests/test_era_data.py`, `tests/test_app_export_eras.py`, `web/lib/data/types.ts`, `web/lib/data/load.ts`, `web/lib/model/era.ts`, `web/lib/engine/eras.ts`, `web/lib/results/types.ts`, `web/components/pages/eras/eraLogic.ts`, `web/components/pages/eras/EraResult.tsx`, `web/tests/unit`, `web/tests/e2e/eras-layout.spec.ts`, `web/tests/fixtures`, `web/tests/golden`
- **Shared resources:** site data contract (`games` and `gameMinutes` per player in `eras/<season>.json`; version 4 to 5)
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] Each `eras/<season>.json` has whole `games` above 0 and season minutes for every player; the loader refuses a file without them
  - [ ] Then, Moved and range are per game at the same minutes; 3-point percentage is unchanged
  - [ ] The page shows the minutes per game used, and no "per 36" text is left on the Era machine
  - [ ] The above-real mark is the same as before for the same player and seasons
- **Tests:** failing tests first; `uv run pytest -q tests/test_era_data.py tests/test_app_export_eras.py` and `npm --prefix web test`
- **Model:** haiku (`implementer`)
- **Reviewer:** `reviewer` — changes the data contract

### T2 — Export the site data again and check the page
- **Files:** `web/tests/e2e/real/reference.json`
- **Shared resources:** `web/public/data/`
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] Both exporters run from saved data; only the version, the export stamps and the new era columns differ from the old files
  - [ ] Curry 2023-24 shows 32.7 minutes and 26.4 points in the browser
- **Tests:** the real-data browser tests in `web/README.md`
- **Model:** opus — run by the orchestrator
- **Reviewer:** `reviewer`

## Dependency analysis
- T2 → T1 (sequential): the export needs the new code

## Execution waves
| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Export games played and show per-game numbers | — |
| 2 | T2 Export the site data again and check the page | W1 |

Warnings:
- Plan is fully sequential: no two tasks can run in parallel.

## Risks and open questions
- "Match minutes" is read as: the player's own minutes per game, the same in both seasons.
- The site refuses old data after the version change, so code and data must be deployed together.

## Verification plan
```
uv run pytest -q && npm --prefix web test
uv run ruff check . && uv run ruff format --check . && npm --prefix web run lint
uv run mypy src && npm --prefix web run typecheck
npm --prefix web run build
```
