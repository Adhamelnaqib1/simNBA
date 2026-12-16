#!/usr/bin/env bash
# SessionStart hook (startup | resume | compact). Puts the newest plan ledger into context so
# completed tasks are never re-dispatched after compaction (CLAUDE.md Section 9, Level 2).
# Stdout from this hook is added to Claude's context.
. "$(dirname "$0")/lib.sh"

ledger="$(ls -t "$PROJECT_DIR"/docs/plans/*.ledger.md 2>/dev/null | grep -v "/_" | head -n 1)"
load_commands

echo "CLAUDE.md is binding. You are the Opus orchestrator: plan, brief, review; sub-agents implement."
echo "Verified means: test=\`${TEST_CMD:-unset}\` lint=\`${LINT_CMD:-unset}\` typecheck=\`${TYPECHECK_CMD:-unset}\` build=\`${BUILD_CMD:-unset}\`."
if [ -n "$ledger" ]; then
  echo "Active ledger: ${ledger#$PROJECT_DIR/} (last 60 lines below). Never re-dispatch a task marked complete."
  echo "-----"
  tail -n 60 "$ledger"
  echo "-----"
else
  echo "No ledger found in docs/plans/. Start at Phase 1 (Understand)."
fi
exit 0
