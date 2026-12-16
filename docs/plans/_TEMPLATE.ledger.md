# Ledger — <plan slug>

Copy to `docs/plans/<yyyy-mm-dd>-<slug>.ledger.md`. Append-only. The session-start hook loads the
newest ledger into context after startup, resume and compaction. Never re-dispatch a task marked complete.

Plan: docs/plans/<yyyy-mm-dd>-<slug>.md
Approved: <date>

<!-- Entry formats (CLAUDE.md Sections 8, 9, 10):
Wave 1: dispatched T1
Task T1: complete (branch feat/x-t1, commits abc123..def456, review clean)
Wave 1: merged into feat/x (9f8e7d6), integration gate green
Wave 2: dispatched T2, T3 (parallel)
Task T2: complete (branch feat/x-t2, commits ..., review clean | 2 parked)
Wave 2: merge conflict T2/T3 in <file> → resolved by <orchestrator | fresh implementer>; dependency analysis missed <why>
Task T3: review failed 2x → fresh implementer
Task T3: escalated to opus — <reason>
Decision: <what> — <why> — <cost if wrong>
Parked (Minor): T2 <file:line> <finding>
Ruling: T4 <finding> — <accepted | rejected> — <why>
-->
