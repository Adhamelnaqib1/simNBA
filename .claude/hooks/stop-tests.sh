#!/usr/bin/env bash
# Stop / SubagentStop hook. If files were edited since the last green run, runs the test suite
# and refuses to let the agent finish while it fails. Exit 2 = block stopping; stderr goes to Claude.
. "$(dirname "$0")/lib.sh"

input="$(cat)"
# Second stop attempt in a row: let it through so a genuinely blocked agent can report back
# instead of looping forever. The failure message from the first attempt is already in context.
[ "$(json_get "$input" "stop_hook_active")" = "true" ] && exit 0
[ -f "$STATE_DIR/dirty" ] || exit 0

load_commands
if [ -z "$TEST_CMD" ]; then
  echo "No test command configured or detected; set TEST_CMD in .claude/project.env (CLAUDE.md Section 13)." >&2
  exit 0
fi

log="$STATE_DIR/last-test-run.log"
( cd "$PROJECT_DIR" && eval "$TEST_CMD" ) >"$log" 2>&1
status=$?

# pytest exits 5 when no tests were collected: not a failure of existing tests.
if [ $status -eq 0 ] || { [ $status -eq 5 ] && printf '%s' "$TEST_CMD" | grep -q pytest; }; then
  rm -f "$STATE_DIR/dirty"
  exit 0
fi

{
  echo "Test suite FAILED (\`$TEST_CMD\`, exit $status). You may not finish with failing tests (CLAUDE.md Sections 4 and 6)."
  echo "Fix the code (never weaken or skip tests). If you are truly blocked, report Status: blocked with this output."
  echo "--- last 60 lines ---"
  tail -n 60 "$log"
} >&2
exit 2
