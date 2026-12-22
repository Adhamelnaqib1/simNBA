# Ledger: simNBA review fixes, part 2

Plan: `docs/plans/2026-12-22-simnba-review-fixes-2.md`. Part 1: `2026-12-22-simnba-review-fixes.ledger.md`.

Phase 5 closed: its ledger ends with "reported to user on 2026-12-22" (cc2a752); the user confirmed in chat on 2026-12-22 ("phase 5 is done now").
Step: `main` created at cc2a752 (local only, not pushed); the main folder switched from feat/simnba-p2 to main, then to feat/simnba-fixes-2; the three Haiku edits kept byte-identical and committed first (23b6de8).
Decision: the main folder stays on feat/simnba-fixes-2, not on main. Why: main does not have the Haiku edits until this branch is merged, so on main the implementer agent would fall back to Sonnet. Cost if wrong: one `git switch main`.
Merge: feat/simnba-fixes (part 1) into feat/simnba-fixes-2 (d8b2b02), no conflicts; gate green: 1561 passed, 1 skipped with DB; ruff, format, mypy clean; Phase 2-5 reports byte-identical to the reference (Phase 5 added to the gate; its reference equals reports/generated/phase5.md).
Decision: T7 split into T7a (formatting) and T7b (files, timing, provenance), as its note in changes.md allows above 300 lines. Cost if wrong: one more review.
Decision: small leftovers of part 1 go to the task that already edits the file: phase3's own season pattern to T6, the wrong comment in run_rapm and its docstring to T14. Cost if wrong: two small commits to revert.
