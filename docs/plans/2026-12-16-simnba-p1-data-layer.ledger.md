# Ledger — simnba-p1-data-layer

Plan: docs/plans/2026-12-16-simnba-p1-data-layer.md
Approved: 2026-12-16 (user: "all approved, go to phase 1")

Decision: bootstrap done by the orchestrator (git init, .claude/ copy, uv project, deps, conftest, fixtures, coach CSV) — touches enforcement files and deps, which no implementer may touch — cost if wrong: low, all reviewed in the final review
Decision: "earliest 1980" read as the 1979-80 season (first 3-point season) — cost if wrong: one config constant
Decision: "start at 07-08 for the backfill" read as the PBP/rotation backfill; season-level tiers still start at their first available season — cost if wrong: config constant, ~600 cheap requests
Decision: tests/fixtures/raw/ (62 trimmed real responses, 332 KB, 5 rows per set) committed to git as test fixtures, unlike the gitignored data/raw/ cache — needed for worktree tests; user can veto — cost if wrong: remove from git history
Decision: coach_changes.csv covers 2007-08 → 2024-25 from Claude's recall, flagged unverified; 1996-97 → 2006-07 and 2025-26 not covered — cost if wrong: misplaced segment boundaries
Decision: Phase 1 plan treated as approved by "go to phase 1" — cost if wrong: user wanted to review the plan first
Decision: commits go to feat/simnba-p1 from the start; main has no commits until the user merges a phase
