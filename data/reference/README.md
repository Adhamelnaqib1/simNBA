# Reference data (committed, hand-maintained)

## coach_changes.csv

Mid-season head-coach changes. nba_api has no endpoint that dates them (`CommonTeamRoster` lists only the final staff).

- **Coverage:** regular seasons 2007-08 → 2024-25. Seasons with no rows had no mid-season change.
- **Not yet covered:** 1996-97 → 2006-07, and 2025-26.
- **Source:** compiled by Claude from memory on 2026-12-16. **Every row is unverified** until it passes the checks below or the user confirms it.
- `date_kind = announced`: the change was announced that day, and the incoming coach's first game is the team's first game *after* `change_date`.
- `date_kind = first_game`: `change_date` is the incoming coach's first game. The segment starts with the team's first game *on or after* it.
- `date_confidence = approx`: the date may be off by a few days, so a segment boundary may be off by one to three games.

### Automatic checks (`simnba.coaches`)

1. Within a team-season, each row's `outgoing_coach` equals the previous row's `incoming_coach`.
2. The last `incoming_coach` equals the head coach in that season's `CommonTeamRoster` → `Coaches` (needs that season's rosters cached).
3. Every `change_date` falls between the team's first and last regular-season game.
4. Every team-season has a head coach, from the CSV or from the roster's `Head Coach` row.

A team-season with no row is assumed to have one coach all season. That cannot be checked from nba_api, so a missing row is the main residual risk.

### Roster snapshot caveat

The `CommonTeamRoster` Coaches set is a snapshot of the staff at fetch time, not the season's staff. For 2023-24 it shows:

- **BKN:** Jordi Fernandez, a 2024-25 hire. The CSV ends BKN 2023-24 with Kevin Ollie (interim, added 2024-02-19), so check 2 flags a mismatch. That flag is expected.
- **PHX:** Mike Budenholzer, also a 2024-25 hire. PHX 2023-24 is wrong in the roster data: Frank Vogel coached that season (from recall). This cannot be detected automatically because PHX has no CSV row.
- **LAL and DET:** no `Head Coach` row at all, and no CSV rows, so check 4 flags both.

Segments whose `source` is `roster` are therefore unverified.

### Changes

- The 2023-24 BKN row (Vaughn to Ollie, interim) was added after the final review found BKN's mid-season change missing.

## cluster_names.csv

Names for the Phase 2 role clusters and style axes. Columns: `model, cluster, name, confidence, evidence`.

- **Model keys:** `roles_<tier>`, `systems_<side>_<tier>`, and `axes_<side>_<tier>`. For axes, `cluster` is the 1-based axis number.
- **Source:** written by the orchestrator (Claude Opus) on 2026-12-19, from the centroids, loadings and the roster-position cross-tab in `reports/generated/phase2.md`.
- **Status:** names are hypotheses (CLAUDE.md §14).
- **Confidence:** `high`, `medium` or `low`, based on how distinctive the centroid or loadings are, the split-half ARI, and the mapping entropy. The last kept axis of every model is `low`.
- **Defensive scheme words** (switch, drop, paint denial) are only partly visible in this data, so they are capped at `low`.
- **Review:** the user did not review these names before Phase 3. The user instruction of 2026-12-18 waived that stop.

## rotation_unavailable.csv

Played regular-season games whose `GameRotation` response is empty at stats.nba.com. Columns: `season, game_id, evidence`.

- **Read by:** `simnba.phase3` (`--rotation-unavailable`). A listed game leaves the stint-coverage denominator, so one missing game does not mark its season partial. The report lists every entry with its evidence.
- **Rule:** a game is listed only after a retry also came back empty. `evidence` cites the `data/raw/_fetch_log.jsonl` timestamps.
- **Source:** written by the orchestrator (Claude Opus) on 2026-12-20 after the 2007-08 → 2025-26 rotation backfill and one retry per game.
- **Cost:** a listed game's possessions are missing from RAPM (about 0.1% of its season).
