# <Title>

Copy to `docs/plans/<yyyy-mm-dd>-<slug>.md`. Written by the Opus orchestrator in Phase 2 (CLAUDE.md Section 2).
The tasks below are a worked example (adding CSV export). Replace them, keeping the field names exactly:
`plan_waves.py` reads `### T<n> — title`, `**Files:**`, `**Shared resources:**` and `**Depends on:**`.

**Status:** draft | approved by user on <date>
**Feature branch:** feat/<slug>  (task branches: feat/<slug>-t<ID>)

## Goal
<One or two sentences, with success criteria.>

## Non-goals
- 

## Constraints
- Language / framework:
- Performance:
- Compatibility:
- Security:

## Skills read during planning
- <path to SKILL.md> — why it applies

## Tasks

### T1 — Define the Exporter interface and contract tests
- **Files:** `src/export/base.py` (new), `tests/export/test_contract.py` (new)
- **Shared resources:** none
- **Depends on:** none
- **Acceptance criteria:**
  - [ ] `Exporter.export(rows) -> bytes` protocol exists with docstring
  - [ ] Contract tests are parametrized over registered exporters (none yet; tests skip cleanly)
- **Tests:** contract tests — run with `python3 -m pytest -q tests/export`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` — defines a public interface other tasks build on
- **Skills for the brief:** <paths>

### T2 — CSV exporter
- **Files:** `src/export/csv_exporter.py` (new), `tests/export/test_csv.py` (new)
- **Shared resources:** none
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] Passes the T1 contract tests; quotes commas and newlines per RFC 4180
- **Tests:** `python3 -m pytest -q tests/export`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** <paths>

### T3 — Export button in the UI
- **Files:** `web/components/ExportButton.tsx` (new), `web/components/ExportButton.test.tsx` (new)
- **Shared resources:** none
- **Depends on:** T1
- **Acceptance criteria:**
  - [ ] Button calls `/api/export?format=csv` and downloads the response
- **Tests:** `npm test -- ExportButton`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer-routine`
- **Skills for the brief:** <paths>

### T4 — `/api/export` endpoint
- **Files:** `src/api/export.py` (new), `src/api/routes.py` (modify), `tests/api/test_export.py` (new)
- **Shared resources:** public API
- **Depends on:** T2
- **Acceptance criteria:**
  - [ ] `GET /api/export?format=csv` returns `text/csv`; unknown format → 400
- **Tests:** `python3 -m pytest -q tests/api`
- **Model:** sonnet (`implementer`)
- **Reviewer:** `reviewer` — new public endpoint, input validation
- **Skills for the brief:** <paths>

## Dependency analysis
<!-- One line per non-independent pair, with the reason. Independent pairs need no line. -->
- T2, T3 → T1 (sequential): both build on the `Exporter` interface
- T4 → T2 (sequential): the endpoint calls the CSV exporter
- T2 ∥ T3 (independent): disjoint files, no shared resources

## Execution waves
<!-- Paste the output of: python3 .claude/tools/plan_waves.py docs/plans/<this file>.md -->
| Wave | Tasks (run simultaneously) | Waits for |
|---|---|---|
| 1 | T1 Define the Exporter interface and contract tests | — |
| 2 | T2 CSV exporter, T3 Export button in the UI | W1 |
| 3 | T4 `/api/export` endpoint | W2 |

## Risks and open questions
- 

## Verification plan
```
<TEST_CMD>
<LINT_CMD>
<TYPECHECK_CMD>
<BUILD_CMD>
```
