# simNBA — Phase 0 proposal

**Status:** awaiting user approval (2026-12-16)
**Evidence:** 90 live probe requests against stats.nba.com through nba_api 1.12.0 (PossessionMaxxing's venv, used read-only). Probe script and raw responses: `/private/tmp/claude-501/s/415074291258/scratchpad/probe*.py`, `.../probe_cache/` (scratch, not part of the project).

## 1. Workspace

- `/Users/a/simNBA` holds only `CLAUDE.md`. It is not a git repo and has no `.claude/` tooling, no venv, no code.
- Reusable code: PossessionMaxxing `src/possmax/nba_client.py` (header set incl. `Sec-Fetch-*`, injectable `sleep`, `NbaApiError`, retry loop) and its `.claude/` enforcement kit. STEPH Score (`steph_explorer.py`) sets the Streamlit + plotly convention for the app.
- nba_api 1.12.0 defaults `season` to `2026-27` (in progress). The latest complete season is **2025-26**.

## 2. Endpoint verification (installed nba_api 1.12.0, live probes)

| Tier | Endpoint(s) | Verified first season | Evidence | Notes |
|---|---|---|---|---|
| Box (league dash) | `LeagueDashPlayerStats`, `LeagueDashTeamStats` (Base, Advanced, Usage, Scoring, Defense, Misc, Opponent) | **1996-97** | 1996-97: 441 players / 29 teams; 1995-96 and 1979-80: 0 rows | "Basic box for all seasons" is **not** true for the league-dash endpoints |
| Box (pre-1996) | `LeagueGameLog` (P and T), `PlayerCareerStats` | ≤1979-80 (earliest probed) | 1979-80 P: 17,698 rows; 1995-96 P: 23,906 rows | The only source for pre-1996 seasons. Game-level box, no advanced stats |
| Shot zones | `LeagueDashPlayerShotLocations`, `LeagueDashTeamShotLocations` (Base, Opponent) | **1996-97** | 1996-97: 441 players, 29 teams (Opponent); 1995-96: 0 | One request per season |
| Shot chart | `ShotChartDetail` | 1996-97 (per team) | CHI 1996-97: 6,923 shots; 1995-96: 0 | **League-wide call (team 0, player 0) fails** for 1996-97 and 2023-24 (empty body). Redundant: PBPv3 carries shot x/y/distance |
| Play-by-play | `PlayByPlayV3` | **1996-97** | 1996-97 game: 475 actions; 1995-96 game: 0 | **`PlayByPlayV2` is broken in 1.12.0** (`KeyError: 'resultSet'`) for every season probed. V3 has `personId`, `actionType`, `subType`, `xLegacy/yLegacy`, `shotDistance`, scores |
| Stints | `GameRotation` | **1996-97** | 1996-97: 36/31 stints; 1995-96: 0 | `IN_TIME_REAL`/`OUT_TIME_REAL` per player stint: solves period-start lineups for RAPM |
| Lineups | `LeagueDashLineups` | **2007-08** | CHI 2007-08: 465 lineups; CHI 2006-07: 0 | **League-wide call is capped at 2,000 rows** (2023-24) or times out (2007-08). Fetch per team |
| Tracking | `LeagueDashPtStats` (12 measure types), `LeagueDashPtDefend`, `LeagueDashPtTeamDefend` (6 categories) | **2013-14** | 2013-14: 482 players; 2012-13: 0 | Measure types incl. `Efficiency` |
| Play types | `SynergyPlayTypes` | **2012-13** (not 2015-16) | 2012-13: 313 players / 30 teams (SEASON_ID 22012); 2011-12: 0 | `play_type_nullable` is required (omitted → 0 rows). Putbacks are **`OffRebound`** (`Putbacks` → error). `Misc` also exists. Player rows only at **≥10 possessions** per play type: a missing row is "<10", not 0 |
| Hustle | `LeagueHustleStatsPlayer/Team` | **2016-17** (not 2015-16) | 2016-17: 485 players; 2015-16: 147 players, max 78 min (playoffs only) | |
| Rosters / coaches | `CommonTeamRoster` | ≤1995-96 | CHI 1995-96: 15 players + Phil Jackson | **Coaches set lists only the final staff** (MIL 2023-24 shows Doc Rivers, not Adrian Griffin). No nba_api endpoint gives mid-season coach-change dates (`TeamDetails`/`TeamInfoCommon` are current-only) |
| Schedule | `LeagueGameLog` (T), `ScheduleLeagueV2` | — | 2025-26: 2,460 team-games | Actual schedules for season simulation |

## 3. Consequences for the method

1. **Three data eras, not two.** Pre-1996 seasons have game-log box stats only (no advanced, no shots, no PBP, no RAPM). 1996-97 → 2012-13 has box + shot zones + PBP/stints. 2013-14 onward adds tracking (play types from 2012-13, hustle from 2016-17). I propose three role models (early: box only; middle: box + shot + PBP-derived; modern: all tiers), with early and middle clusters mapped to modern ones.
2. **The 1995-96 Bulls example works on box features only.** Their translation will carry the widest intervals the model produces. Possessions for pre-1996 seasons must be estimated from box totals. To keep "no hand-set weights", the estimator's coefficients (the usual FTA factor, etc.) are **learned** from 1996-97+ seasons where PBP gives true possession counts, then applied backwards.
3. **Shot tier comes from PBPv3 + league-dash zones.** No ShotChartDetail backfill needed (saves ~900 requests).
4. **Coach segments need a data source.** nba_api cannot date a mid-season coach change. Options in Section 7.

## 4. Proposed season range per tier (regular season only)

| Tier | Seasons | Count |
|---|---|---|
| Pre-1996 box (game logs) | 1979-80 → 1995-96 (3-point era) | 17 |
| Box, shot zones, rosters | 1996-97 → 2025-26 | 30 |
| PBP + GameRotation | 1996-97 → 2025-26 | 30 |
| Lineups (cross-check for the stint builder) | 2007-08 → 2025-26 | 19 |
| Play types | 2012-13 → 2025-26 | 14 |
| Tracking | 2013-14 → 2025-26 | 13 |
| Hustle | 2016-17 → 2025-26 | 10 |

2026-27 (in progress) is excluded from training; it can be a target season later. Playoffs are excluded for now. Pre-1979 game logs are cheap (2 requests/season) and can be added later.

## 5. Request count and wall time

Observed: **~4.7 s per live request** at 1.5 s spacing (server latency dominates for PBP).

| Block | Requests per season | Seasons | Total |
|---|---|---|---|
| Box: 6 player + 5 team measure types + 2 game logs | 13 | 30 | 390 |
| Shot zones: player + team + team-opponent | 3 | 30 | 90 |
| Rosters (per team) | 29–30 | 30 | ~892 |
| Lineups (per team, Advanced) | 30 | 19 | 570 |
| Tracking: 12 player + 12 team + 6 + 6 defend | 36 | 13 | 468 |
| Play types: 11 types × off/def × P/T (upper bound) | 44 | 14 | 616 |
| Hustle: player + team | 2 | 10 | 20 |
| Pre-1996 game logs: P + T | 2 | 17 | 34 |
| **Subtotal, season-level** | | | **~3,080 (~4 h)** |
| PlayByPlayV3, 1 per game | ~1,185 avg | 30 | ~35,550 |
| GameRotation, 1 per game | ~1,185 avg | 30 | ~35,550 |
| **Subtotal, game-level** | | | **~71,100 (~70–93 h)** |
| **Total** | | | **~74,200 (~75–97 h)** |

Game counts: 29 teams × 41 = 1,189 games (1996-97 → 2003-04, except 1998-99: 725), 1,230 from 2004-05 (except 2011-12: 990, 2019-20: 1,059, 2020-21: 1,080). Total ≈ 35,550 games.

**Phase 1 (2023-24 only):** ~2,620 requests (~3.5 h): 13 box + 3 shot + 30 rosters + 30 lineups + 36 tracking + 44 play types + 2 hustle + 1,230 PBP + 1,230 rotations.

Raw size: PBPv3 ≈ 250 KB/game raw, 18.5 KB gzipped → ~0.7 GB gzipped for all games; everything else ≈ 0.2 GB.

## 6. Proposed layout and storage

```
simNBA/
  CLAUDE.md  README.md  pyproject.toml  uv.lock  .python-version  .gitignore
  .claude/              enforcement kit copied from PossessionMaxxing, retargeted
  docs/plans/           phase plans + ledgers (+ templates)
  src/simnba/
    config.py           seasons, tier table, paths, seed
    nba_client.py       the only nba_api importer: headers, spacing, timeout, ≤3 retries, cache, --refresh
    schema.py           column contracts per raw endpoint and per processed table
    fetch/              one module per tier + __main__ CLI (python -m simnba.fetch --season 2023-24 --tier pbp)
    store.py            Parquet writers + DuckDB views
    build/              tidy tables: player_season, team_season, games, actions, possessions, stints
    roles/ systems/ factors/ usage/ rapm/ benchmarks/ projection/ sim/ era/ validate/   (phases 2–5)
    run_all.py
  app/                  Streamlit pages (phase 6)
  data/raw/             gzipped JSON cache (gitignored)
  data/processed/       Parquet (gitignored)
  data/simnba.duckdb    views over Parquet (gitignored)
  models/ outputs/ reports/
  tests/  fixtures/raw/ (trimmed real responses)  synthetic.py
```

- **Raw cache:** `data/raw/<endpoint>/<season>/<sha1(sorted params)[:16]>.json.gz`, each file holding `{endpoint, params, fetched_at, nba_api_version, response}`. This changes CLAUDE.md §13's `.json` to `.json.gz` plus a season folder (gzip shrinks PBP 13×). A cached file is never re-requested without `--refresh`. Empty and error responses are not cached; they go to a fetch log (`data/raw/_fetch_log.parquet`). Reruns skip anything cached, so runs are resumable at request granularity.
- **Processed:** Parquet partitioned by season; DuckDB holds views only (no duplicated data). PossessionMaxxing uses CSV, but this repo is new and the actions table will be ~18M rows, so Parquet + DuckDB as you proposed.
- **Spacing:** keep PossessionMaxxing's tested 1.5 s. Server latency (~3 s for PBP) dominates, so dropping to 0.6 s would save ~18 h of ~90 h and raise the block risk.

## 7. Decisions needed from the user

1. **Approve the bootstrap:** `git init`, copy `.claude/` tooling from PossessionMaxxing (retargeted), `.python-version` 3.12, `uv` project.
2. **Approve Phase 1 dependencies:** `nba_api>=1.12`, `pandas`, `numpy`, `pyarrow`, `duckdb`; dev: `pytest`, `ruff`, `mypy`, `pandas-stubs`. (Later phases will ask separately for `scipy`, `statsmodels`, `scikit-learn`, possibly a penalised-GLM library such as `glum`, then `streamlit`, `plotly`, `matplotlib`.)
3. **Coach-change source:** (a) team-season segments only for now; (b) you supply a small CSV of mid-season changes (team, season, date, outgoing, incoming); or (c) approve another source. Recommendation: (b), with (a) as the fallback.
4. **PBP backfill scope** (for the later backfill, not Phase 1): full 1996-97 → 2025-26 (~93 h), or start at 2007-08 (~55 h) and extend later.
5. **Pre-1996 range:** 1979-80 → 1995-96 (proposed) or back to 1946-47.
6. **Processed data in git:** gitignored (proposed; ~1 GB) or committed.
7. **Request spacing:** 1.5 s (proposed) or lower.
