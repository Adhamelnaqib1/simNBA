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

A team-season with no row is assumed to have one coach all season. That cannot be checked from nba_api, so a missing row is the main residual risk.
