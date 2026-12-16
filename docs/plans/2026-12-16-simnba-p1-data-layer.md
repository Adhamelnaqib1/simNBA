# simNBA Phase 1 — Data layer

**Status:** approved by user on 2026-12-16 ("all approved, go to phase 1")
**Feature branch:** feat/simnba-p1  (task branches: feat/simnba-p1-t<ID>)

## Goal
Ingest every data tier from stats.nba.com through one rate-limited, cached, resumable client. Store the raw data as gzipped JSON and tidy Parquet behind DuckDB views. Run it on **2023-24 only** and report row counts, endpoint gaps and coach segments. Success: all tiers for 2023-24 are fetched or their gaps are explained, the checks pass, and a generated report lists row counts.

## Non-goals
- No multi-season backfill. The CLI refuses more than one season without `--allow-multi-season`.
- No modelling and no derived tables such as possessions, stints or player-season aggregates. Those belong to Phase 2/3 builders.
- No ShotChartDetail (PBPv3 carries shot x/y; see the Phase 0 proposal).

## Constraints
- Python 3.12, uv, pandas 3.x (copy-on-write and the default string dtype are on), mypy strict, ruff (line 100).
- Dependencies are fixed: nba_api 1.12.0, pandas, numpy, pyarrow, duckdb; dev: pytest, ruff, mypy, pandas-stubs. No task adds one.
- Network: only `src/simnba/nba_client.py` imports `nba_api.stats.endpoints`. Spacing 1.5 s, timeout 60 s, at most 3 retries with exponential backoff, never parallel. Tests never touch the network.
- Raw cache gitignored. Fixtures in `tests/fixtures/raw/` are trimmed real responses (5 rows per set).

## User decisions (2026-12-16)
- PBP/rotation backfill starts at 2007-08 (later phase). Earliest season for game logs is 1979-80 ("1980"). Data stays out of git. Coach changes come from a hand-made CSV (`data/reference/coach_changes.csv`, written by the orchestrator, unverified).

## Interfaces (contracts every task codes against)

### I1 — Envelope (raw cache file content and fixture content)
```python
{"endpoint": "LeagueDashPlayerStats",      # nba_api class name
 "params": {"season": "2023-24", ...},     # exactly the kwargs passed to the class (no headers/timeout), values as given
 "season": "2023-24" | None,
 "fetched_at": "2026-12-16T12:00:00+00:00",
 "nba_api_version": "1.12.0",
 "response": {...}}                        # nba_api get_dict()
```

### I2 — `simnba.nba_client` (T1)
```python
REQUEST_SPACING_SEC = 1.5; REQUEST_TIMEOUT_SEC = 60; MAX_RETRIES = 3; BACKOFF_BASE_SEC = 2.0
STATS_HEADERS: dict[str, str]          # copy PossessionMaxxing's, incl. Sec-Fetch-* headers
Params = Mapping[str, str | int]
class NbaApiError(RuntimeError)
@dataclass(frozen=True)
class RequestKey:
    endpoint: str; params: tuple[tuple[str, str], ...]; season: str | None
    @classmethod
    def make(cls, endpoint: str, params: Params, season: str | None) -> "RequestKey"  # str() values, sorted by name
    def digest(self) -> str   # sha1(json.dumps({"endpoint": e, "params": dict(p)}, sort_keys=True)).hexdigest()[:16]
class RawCache:
    def __init__(self, root: Path) -> None
    def path_for(self, key: RequestKey) -> Path   # root/<endpoint.lower()>/<season or "none">/<digest>.json.gz
    def load(self, key: RequestKey) -> dict[str, Any] | None           # the envelope
    def save(self, key: RequestKey, envelope: dict[str, Any]) -> Path   # atomic: write tmp then os.replace
    def iter_envelopes(self, endpoint: str | None = None, season: str | None = None) -> Iterator[dict[str, Any]]
def is_empty_response(response: Mapping[str, Any]) -> bool
    # True when every resultSets/resultSet rowSet is empty, or (V3 / nested payloads) no non-empty list is found
@dataclass
class FetchStats: live: int = 0; cached: int = 0; empty: int = 0; failed: int = 0
class NbaClient:
    def __init__(self, cache: RawCache, *, refresh: bool = False, spacing: float = REQUEST_SPACING_SEC,
                 timeout: float = REQUEST_TIMEOUT_SEC, max_retries: int = MAX_RETRIES,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 now: Callable[[], str] = <utc iso>, endpoint_factory: Callable[[str], Callable[..., Any]] = <getattr on nba_api.stats.endpoints>,
                 log_path: Path | None = None) -> None
    stats: FetchStats
    def get(self, endpoint: str, params: Params, *, season: str | None) -> dict[str, Any]   # returns an envelope
```
`get` semantics: on a cache hit with `refresh=False`, return the cached envelope (`stats.cached += 1`, no sleep). Otherwise wait until `spacing` seconds have passed since the previous live attempt (measured with `clock`), then call `endpoint_factory(endpoint)(**params, headers=STATS_HEADERS, timeout=timeout).get_dict()`. On exception, sleep `BACKOFF_BASE_SEC * 2**attempt` and retry, up to `max_retries` retries. Success with data: save and return. Success but empty (`is_empty_response`): **do not cache**, `stats.empty += 1`, return the envelope. All attempts failed: `stats.failed += 1`, raise `NbaApiError` chained to the last error. Every live outcome appends one JSON line to `log_path` (if set): `{"ts", "endpoint", "season", "params", "status": "ok"|"empty"|"failed", "attempts", "error": str|null}`.

### I3 — `simnba.parse` and `simnba.schema` (T2)
```python
# parse.py
def snake(name: str) -> str        # "FG_PCT"->"fg_pct", "TeamID"->"team_id", "gameId"->"game_id", "PLAYER_ID"->"player_id", "In The Paint (Non-RA)"->"in_the_paint_non_ra"
def frames(envelope: Mapping[str, Any]) -> dict[str, pd.DataFrame]   # result-set name -> frame; all column names snake()d
```
- `resultSets` (list) or `resultSet` (dict) with plain string headers → one frame per set, keyed by the set's `name`.
- Two-level headers (shot locations: first header has `columnsToSkip`, `columnSpan`, `columnNames` groups; second has the flat names) → the first `columnsToSkip` columns keep their own names; grouped columns become `<snake(group)>__<snake(stat)>`, e.g. `restricted_area__fgm`, `above_the_break_3__opp_fga`. If there are more group names than column groups (the response lists 8 names but carries 8×3 columns after the skip), map groups in order and ignore surplus names.
- PlayByPlayV3 (`response["game"]["actions"]`) → key `"PlayByPlay"`, plus a `game_id` column from `response["game"]["gameId"]`.
- ScheduleLeagueV2 (`response["leagueSchedule"]["gameDates"][*]["games"][*]`) → key `"SeasonGames"`: scalar fields only, nested `homeTeam`/`awayTeam` dicts flattened to `home_team__team_id` etc., lists dropped.
- A result set with no rows → an empty frame **with** its columns.
```python
# schema.py
class SchemaError(ValueError)
REQUIRED: dict[tuple[str, str], frozenset[str]]   # (endpoint class name, set name) -> required snake columns
TABLE_VARIANT_PARAMS: dict[str, tuple[str, ...]]  # endpoint -> params whose value changes the columns
def table_name(endpoint: str, set_name: str, params: Mapping[str, str | int]) -> str
def validate(endpoint: str, set_name: str, df: pd.DataFrame) -> None   # raises SchemaError naming missing columns
```
`table_name` = `endpoint.lower()`, plus `"__" + snake(set_name)` when the endpoint has more than one result set (`COMMON_MULTI_SET` in schema.py: PlayerCareerStats, CommonTeamRoster, GameRotation, ShotChartDetail, PlayByPlayV3, ScheduleLeagueV2), plus `"__" + snake(value)` for each param in `TABLE_VARIANT_PARAMS[endpoint]`, in order. A missing variant param uses the nba_api default. Variant params: LeagueDashPlayerStats/LeagueDashTeamStats/LeagueDashLineups → `measure_type_detailed_defense` (default `Base`); LeagueDashPtStats → `player_or_team`, `pt_measure_type`; LeagueDashPtDefend/LeagueDashPtTeamDefend → `defense_category` (default `Overall`); LeagueDashPlayerShotLocations/LeagueDashTeamShotLocations → `measure_type_simple` (default `Base`); LeagueGameLog/SynergyPlayTypes → `player_or_team_abbreviation` (default `T`). Examples: `leaguedashplayerstats__advanced`, `leaguedashptstats__player__catchshoot`, `commonteamroster__coaches`, `leaguegamelog__p`, `synergyplaytypes__p`, `leaguedashptdefend__less_than_6ft`.
REQUIRED covers, at minimum, the id/key columns downstream code joins on (`player_id`, `team_id`, `game_id`, `game_date`, `season_id`, `person_id`, `in_time_real`, `out_time_real`, `action_number`, `period`, `clock`, `play_type`, `type_grouping`, `poss`, `coach_name`, `coach_type`, `group_id`, `min` as applicable) for every endpoint in the fetch list (I4).

### I4 — `simnba.config` and `simnba.fetch` (T3)
```python
# config.py
Tier = Literal["gamelogs", "box", "shots", "schedule", "rosters", "lineups", "tracking", "playtypes", "hustle", "rotation", "pbp"]
TIERS: tuple[Tier, ...]                 # in fetch order, as listed above
FIRST_SEASON: dict[Tier, str] = {"gamelogs": "1979-80", "box": "1996-97", "shots": "1996-97", "schedule": "1996-97",
    "rosters": "1979-80", "lineups": "2007-08", "tracking": "2013-14", "playtypes": "2012-13", "hustle": "2016-17",
    "rotation": "1996-97", "pbp": "1996-97"}
LAST_COMPLETE_SEASON = "2025-26"; PBP_BACKFILL_FIRST_SEASON = "2007-08"; SEED = 42
ROOT, RAW_DIR, PROCESSED_DIR, DUCKDB_PATH, FETCH_LOG, REFERENCE_DIR, REPORTS_GENERATED_DIR: Path   # data/raw, data/processed, data/simnba.duckdb, data/raw/_fetch_log.jsonl, data/reference, reports/generated
def season_str(start_year: int) -> str; def season_start_year(season: str) -> int; def season_id(season: str) -> str  # "2023-24" -> "22023"
def tier_available(tier: Tier, season: str) -> bool
# fetch/requests.py
@dataclass(frozen=True)
class Request: endpoint: str; params: tuple[tuple[str, str | int], ...]; season: str
    def kwargs(self) -> dict[str, str | int]
def season_requests(tier: Tier, season: str) -> list[Request]                        # gamelogs, box, shots, schedule, tracking, playtypes, hustle
def team_requests(tier: Tier, season: str, team_ids: Sequence[int]) -> list[Request]  # rosters, lineups
def game_requests(tier: Tier, season: str, game_ids: Sequence[str]) -> list[Request]  # rotation, pbp
def teams_and_games(cache: RawCache, season: str) -> tuple[list[int], list[str]] | None   # from the cached LeagueGameLog T; None if not cached
# fetch/__main__.py  ->  uv run python -m simnba.fetch --season 2023-24 [--tier T ...] [--refresh] [--dry-run] [--limit-games N] [--spacing S] [--allow-multi-season]
```
Exact request lists (always `season_type_all_star="Regular Season"` where the class accepts it):
- gamelogs: `LeagueGameLog` × `player_or_team_abbreviation` ∈ {T, P}
- box: `LeagueDashPlayerStats` × `measure_type_detailed_defense` ∈ {Base, Advanced, Usage, Scoring, Defense, Misc}; `LeagueDashTeamStats` × {Base, Advanced, Four Factors, Misc, Scoring, Opponent}; `per_mode_detailed="Totals"`
- shots: `LeagueDashPlayerShotLocations` (`distance_range="By Zone"`, `measure_type_simple="Base"`); `LeagueDashTeamShotLocations` × `measure_type_simple` ∈ {Base, Opponent}; `per_mode_detailed="Totals"`
- schedule: `ScheduleLeagueV2` (`season` only)
- tracking: `LeagueDashPtStats` × `player_or_team` ∈ {Player, Team} × `pt_measure_type` ∈ {SpeedDistance, Rebounding, Possessions, CatchShoot, PullUpShot, Defense, Drives, Passing, ElbowTouch, PostTouch, PaintTouch, Efficiency}, `per_mode_simple="Totals"`; `LeagueDashPtDefend` and `LeagueDashPtTeamDefend` × `defense_category` ∈ {Overall, 3 Pointers, 2 Pointers, Less Than 6Ft, Less Than 10Ft, Greater Than 15Ft}, `per_mode_simple="Totals"`
- playtypes: `SynergyPlayTypes` × `player_or_team_abbreviation` ∈ {P, T} × `type_grouping_nullable` ∈ {offensive, defensive} × `play_type_nullable` ∈ {Transition, Isolation, PRBallHandler, PRRollman, Postup, Spotup, Handoff, Cut, OffScreen, OffRebound, Misc}, `per_mode_simple="Totals"`
- hustle: `LeagueHustleStatsPlayer`, `LeagueHustleStatsTeam`, `per_mode_time="Totals"`
- rosters: `CommonTeamRoster(team_id, season)` per team
- lineups: `LeagueDashLineups(team_id_nullable=tid, group_quantity="5", per_mode_detailed="Totals")` × `measure_type_detailed_defense` ∈ {Base, Advanced} per team
- rotation: `GameRotation(game_id)`; pbp: `PlayByPlayV3(game_id)`; fetched interleaved per game (rotation then pbp)

CLI behaviour: gamelogs first; team/game tiers resolve ids through `teams_and_games` and are skipped with a message if the T game log is not cached. A failed request is logged and the run continues; exit code 1 if any request failed. `--dry-run` makes no network calls and prints, per tier, total / cached / to-fetch counts. More than one `--season` without `--allow-multi-season` exits 2 with a message citing CLAUDE.md §8. Ctrl-C leaves the cache consistent (atomic saves), so a rerun resumes.

### I5 — `simnba.store` (T4)
```python
def build_raw_tables(cache: RawCache, processed_root: Path, *, seasons: Sequence[str] | None = None) -> dict[str, int]   # table -> rows written
def connect(db_path: Path, processed_root: Path) -> duckdb.DuckDBPyConnection   # (re)creates views raw_<table>
def row_counts(con: duckdb.DuckDBPyConnection) -> pd.DataFrame                    # columns: table, season, rows
# __main__: uv run python -m simnba.store --season 2023-24
```
Layout: `processed_root/raw/<table>/season=<season>/data.parquet`, one file per table-season that concatenates every envelope mapping to that table. Each frame gets `season` (str) and `param_<name>` columns for every request param except `season`/`season_nullable`. Frames are validated with `schema.validate` before writing. All schema errors are collected and raised together after the loop. Empty frames are skipped. Rewriting a partition replaces it. DuckDB views: `CREATE OR REPLACE VIEW raw_<table> AS SELECT * FROM read_parquet('<processed_root>/raw/<table>/*/*.parquet', hive_partitioning=true, union_by_name=true)`.

### I6 — `simnba.coaches` (T5)
```python
class CoachDataError(ValueError)
def load_coach_changes(path: Path) -> pd.DataFrame
    # columns as in data/reference/coach_changes.csv; change_date parsed to datetime64; validates date_kind ∈ {announced, first_game},
    # date_confidence ∈ {exact, approx}; raises CoachDataError listing bad rows
def head_coaches(coaches_frame: pd.DataFrame, season: str) -> pd.DataFrame
    # input: snake-cased CommonTeamRoster "Coaches" rows (team_id, season, coach_name, coach_type, ...); output: season (the passed "2023-24" string; the roster's own SEASON is a start year), team_id, coach_name for coach_type == "Head Coach"
def coach_segments(changes: pd.DataFrame, team_games: pd.DataFrame, heads: pd.DataFrame) -> pd.DataFrame
    # team_games: snake-cased LeagueGameLog T rows with a `season` column (team_id, team_abbreviation, game_id, game_date)
    # returns: season, team_id, team_abbreviation, segment (0-based), coach, first_game_id, last_game_id, first_game_date, last_game_date, n_games, source ("roster" | "coach_changes.csv")
def check_coach_changes(changes: pd.DataFrame, team_games: pd.DataFrame, heads: pd.DataFrame) -> list[str]
    # chain breaks, final incoming != roster head coach, change_date outside the team's game range, unknown team abbreviation
```
Boundary rule: `announced` → the new segment starts at the team's first game with `game_date > change_date`; `first_game` → the first game with `game_date >= change_date`. A team-season with no rows → one segment, coach = roster head coach (`source="roster"`), or `"unknown"` if no head coach is available.

## Tasks

### T1 — Rate-limited cached nba_api client
- **Files:** `src/simnba/nba_client.py` (new), `tests/test_nba_client.py` (new)
- **Shared resources:** raw-cache key format and envelope (I1, I2)
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] Implements I2 exactly; only module importing `nba_api.stats.endpoints`
  - [ ] Cache hit makes no call and no sleep; `refresh=True` bypasses and overwrites
  - [ ] Spacing enforced between live attempts using injected `clock`/`sleep` (no real sleeping in tests)
  - [ ] Retries ≤ 3 with backoff 2, 4, 8 s; then `NbaApiError`; fetch-log line per live outcome
  - [ ] Empty responses (checked against `tests/fixtures/raw/LeagueDashPlayerStats__Base_1995-96.json` and `PlayByPlayV3__0029500001.json`) are not cached; non-empty fixtures are
  - [ ] Saves are atomic; key digest is stable for reordered params
- **Tests:** `uv run pytest -q tests/test_nba_client.py` with a fake `endpoint_factory`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` — defines the cache format every later phase reads
- **Skills for the brief:** superpowers:test-driven-development, engineering:testing-strategy, superpowers:verification-before-completion

### T2 — Response parser and schema contracts
- **Files:** `src/simnba/parse.py` (new), `src/simnba/schema.py` (new), `tests/test_parse.py` (new), `tests/test_schema.py` (new)
- **Shared resources:** table naming and required-column contracts (I3)
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `frames` parses every fixture in `tests/fixtures/raw/` without error (parametrized over the directory)
  - [ ] Shot-location fixtures produce `restricted_area__fgm`-style columns; team opponent fixture produces `restricted_area__opp_fga`
  - [ ] PBPv3 fixture → `PlayByPlay` frame with `game_id`, `action_number`, `period`, `clock`, `person_id`, `x_legacy`, `shot_distance`; schedule fixture → `SeasonGames` with `game_id`, `home_team__team_id`
  - [ ] Empty fixtures → empty frames with columns
  - [ ] `table_name` matches the I3 examples; `validate` passes on every non-empty fixture and raises `SchemaError` naming the missing column when one is dropped
- **Tests:** `uv run pytest -q tests/test_parse.py tests/test_schema.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` — table names and contracts are shared by every later phase
- **Skills for the brief:** superpowers:test-driven-development, data:explore-data, superpowers:verification-before-completion

### T5 — Coach-change loader, segments and checks
- **Files:** `src/simnba/coaches.py` (new), `tests/test_coaches.py` (new)
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] Implements I6; loads the real `data/reference/coach_changes.csv` without error
  - [ ] Synthetic team-season with 82 games and an `announced` change → two segments whose `n_games` sum to 82 and whose boundary follows the rule; `first_game` rule tested separately
  - [ ] Two changes in one team-season (interim then hire) → three segments
  - [ ] `check_coach_changes` reports a chain break, a final-coach mismatch and an out-of-range date (one synthetic case each), and nothing for a clean case
  - [ ] `head_coaches` works on `tests/fixtures/raw/CommonTeamRoster__2023-24_1610612749.json` parsed by hand in the test (no dependency on T2's parser): Doc Rivers for MIL 2023-24
- **Tests:** `uv run pytest -q tests/test_coaches.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** superpowers:test-driven-development, superpowers:verification-before-completion

### T3 — Config, request planner and fetch CLI
- **Files:** `src/simnba/config.py` (new), `src/simnba/fetch/__init__.py` (new), `src/simnba/fetch/requests.py` (new), `src/simnba/fetch/__main__.py` (new), `tests/test_config.py` (new), `tests/test_fetch.py` (new)
- **Shared resources:** fetch CLI
- **Depends on:** T1, T2
- **Acceptance criteria:**
  - [ ] Implements I4; request lists match the plan exactly (tested by counts per tier for 2023-24: gamelogs 2, box 12, shots 3, schedule 1, tracking 36, playtypes 44, hustle 2, rosters 30, lineups 60, rotation/pbp 1 per game)
  - [ ] `tier_available` honours FIRST_SEASON (e.g. tracking 2012-13 → False, 2013-14 → True)
  - [ ] Every request's kwargs are accepted by the real nba_api class signature (test with `inspect.signature`, no network)
  - [ ] CLI with a fake client: gamelogs first, ids resolved from a cached T log, failures logged and exit 1, `--dry-run` makes zero calls, two seasons without `--allow-multi-season` exits 2
- **Tests:** `uv run pytest -q tests/test_config.py tests/test_fetch.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` — drives live API traffic
- **Skills for the brief:** superpowers:test-driven-development, engineering:testing-strategy, superpowers:verification-before-completion

### T4 — Parquet store and DuckDB views
- **Files:** `src/simnba/store.py` (new), `tests/test_store.py` (new)
- **Shared resources:** Parquet layout and DuckDB views (I5)
- **Depends on:** T1, T2
- **Acceptance criteria:**
  - [ ] Implements I5; building from a temp cache seeded with fixture envelopes writes the expected tables and row counts
  - [ ] Two envelopes mapping to one table-season (e.g. two Synergy play types) are concatenated with distinguishing `param_*` columns
  - [ ] Rebuilding replaces partitions (row counts unchanged after a second build)
  - [ ] A frame missing a required column raises `SchemaError` listing every bad table after the loop
  - [ ] `connect` + `row_counts` return the counts via DuckDB views
- **Tests:** `uv run pytest -q tests/test_store.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` — storage layout
- **Skills for the brief:** superpowers:test-driven-development, data:sql-queries, superpowers:verification-before-completion

### T6 — Phase 1 data report
- **Files:** `src/simnba/report_phase1.py` (new), `tests/test_report_phase1.py` (new)
- **Shared resources:** none
- **Depends on:** T3, T4, T5
- **Acceptance criteria:**
  - [ ] `uv run python -m simnba.report_phase1 --season 2023-24` writes `reports/generated/phase1_2023-24.md` with: row counts per table; fetch-log summary per endpoint (ok/empty/failed); expected vs cached requests per tier with the missing list; games in the T game log vs games with PBP vs with rotation; PBP final score vs game-log PTS mismatches; rotation check (each team's summed stint seconds vs 5 × game length incl. OT) failures; coach segments and `check_coach_changes` output; count of Synergy player rows (≥10-possession censoring note)
  - [ ] Tested on a temp data dir built from fixtures (no network); report sections present; a planted score mismatch is reported
- **Tests:** `uv run pytest -q tests/test_report_phase1.py`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** superpowers:test-driven-development, data:validate-data, superpowers:verification-before-completion

### T7 — Run 2023-24 and report
- **Files:** none
- **Shared resources:** live API, `data/raw/`, `data/processed/`, `data/simnba.duckdb`
- **Depends on:** T6
- **Acceptance criteria:**
  - [ ] `uv run python -m simnba.fetch --season 2023-24` completes (failures listed); rerun makes 0 live requests except previously empty ones
  - [ ] `uv run python -m simnba.store --season 2023-24` and `uv run python -m simnba.report_phase1 --season 2023-24` succeed
- **Tests:** the commands above
- **Model:** orchestrator (runs commands only)
- **Reviewer:** none (data run; the report is reviewed with the user)
- **Skills for the brief:** data:validate-data

## Dependency analysis
- T3 → T1 (sequential): uses `NbaClient`, `RawCache`
- T3 → T2 (sequential): `teams_and_games` parses the cached game log with `frames`
- T4 → T1, T2 (sequential): reads `RawCache.iter_envelopes`, uses `frames`, `table_name`, `validate`
- T6 → T3, T4, T5 (sequential): reads config, store views, coach segments
- T7 → T6 (sequential): the run uses everything
- T1 ∥ T2 ∥ T5 (independent): disjoint files; T2 and T5 test against fixtures, not T1's code
- T3 ∥ T4 (independent): disjoint files; both only consume T1/T2

## Execution waves
| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Rate-limited cached nba_api client, T2 Response parser and schema contracts, T5 Coach-change loader, segments and checks | — |
| 2 | T3 Config, request planner and fetch CLI, T4 Parquet store and DuckDB views | W1 |
| 3 | T6 Phase 1 data report | W2 |
| 4 | T7 Run 2023-24 and report | W3 |

## Risks and open questions
- stats.nba.com may throttle a ~2,700-request run; the cache makes it resumable.
- ScheduleLeagueV2 is verified for 2024-25 only; 2023-24 is checked in T7.
- PlayByPlayV3 may lack possession markers; possession building is a Phase 3 concern.
- The coach CSV is unverified recall; T6 surfaces mismatches against rosters.

## Verification plan
```
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
uv run python -m simnba.fetch --season 2023-24 --dry-run
```
