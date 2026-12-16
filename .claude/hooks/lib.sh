#!/usr/bin/env bash
# Shared helpers for the CLAUDE.md enforcement hooks. Sourced, not executed.

PROJECT_DIR="${CLAUDE_PROJECT_DIR:-$(pwd)}"
STATE_DIR="$PROJECT_DIR/.claude/.state"

# json_get <json> <dotted.path> — prints the value or an empty string.
# Uses jq when present, falls back to python3 (both ship with recent macOS).
json_get() {
  local json="$1" path="$2"
  if command -v jq >/dev/null 2>&1; then
    printf '%s' "$json" | jq -r ".${path} // empty" 2>/dev/null
  elif command -v python3 >/dev/null 2>&1; then
    printf '%s' "$json" | python3 -c '
import json, sys
data = json.load(sys.stdin)
for key in sys.argv[1].split("."):
    data = data.get(key) if isinstance(data, dict) else None
print("" if data is None else (str(data).lower() if isinstance(data, bool) else data))
' "$path" 2>/dev/null
  else
    echo "claude-kit hooks need jq or python3 to parse hook input" >&2
    return 1
  fi
}

has() { command -v "$1" >/dev/null 2>&1; }

node_pm() {
  if [ -f "$PROJECT_DIR/pnpm-lock.yaml" ]; then echo pnpm
  elif [ -f "$PROJECT_DIR/yarn.lock" ]; then echo yarn
  elif [ -f "$PROJECT_DIR/bun.lockb" ] || [ -f "$PROJECT_DIR/bun.lock" ]; then echo bun
  else echo npm
  fi
}

# node_has_script <name> — true if package.json defines a real (non-placeholder) script.
node_has_script() {
  local pkg="$PROJECT_DIR/package.json" s
  [ -f "$pkg" ] || return 1
  s="$(json_get "$(cat "$pkg")" "scripts.$1")"
  [ -n "$s" ] && ! printf '%s' "$s" | grep -q 'no test specified'
}

# py_runner [dir] — "uv run" / "poetry run" / "" for the Python project rooted at dir (default: project).
py_runner() {
  local d="${1:-$PROJECT_DIR}"
  if [ -f "$d/uv.lock" ] && has uv; then echo "uv run"
  elif [ -f "$d/poetry.lock" ] && has poetry; then echo "poetry run"
  else echo ""
  fi
}

# py_root_for <file> — nearest directory at or above the file (stopping at the project root) that
# holds pyproject.toml, uv.lock or poetry.lock. Handles monorepos such as backend/ + web/.
py_root_for() {
  local d; d="$(cd "$(dirname "$1")" 2>/dev/null && pwd)" || { echo "$PROJECT_DIR"; return; }
  while :; do
    if [ -f "$d/pyproject.toml" ] || [ -f "$d/uv.lock" ] || [ -f "$d/poetry.lock" ]; then echo "$d"; return; fi
    case "$d" in "$PROJECT_DIR"|/) break ;; esac
    d="$(dirname "$d")"
  done
  echo "$PROJECT_DIR"
}

is_python_project() {
  [ -f "$PROJECT_DIR/pyproject.toml" ] || [ -f "$PROJECT_DIR/setup.py" ] || \
    ls "$PROJECT_DIR"/requirements*.txt >/dev/null 2>&1
}

# load_commands — sets TEST_CMD, LINT_CMD, TYPECHECK_CMD, BUILD_CMD, PROTECTED_BRANCHES.
load_commands() {
  TEST_CMD=""; LINT_CMD=""; TYPECHECK_CMD=""; BUILD_CMD=""; PROTECTED_BRANCHES="main master"
  # shellcheck disable=SC1091
  [ -f "$PROJECT_DIR/.claude/project.env" ] && . "$PROJECT_DIR/.claude/project.env"

  if is_python_project; then
    local run; run="$(py_runner)"
    [ -z "$TEST_CMD" ] && TEST_CMD="${run:+$run }python3 -m pytest -q"
    [ -z "$LINT_CMD" ] && { has ruff || [ -n "$run" ]; } && LINT_CMD="${run:+$run }ruff check ."
  fi
  if [ -f "$PROJECT_DIR/package.json" ]; then
    local pm; pm="$(node_pm)"
    [ -z "$TEST_CMD" ] && node_has_script test && TEST_CMD="$pm test"
    [ -z "$LINT_CMD" ] && node_has_script lint && LINT_CMD="$pm run lint"
    [ -z "$TYPECHECK_CMD" ] && node_has_script typecheck && TYPECHECK_CMD="$pm run typecheck"
    [ -z "$BUILD_CMD" ] && node_has_script build && BUILD_CMD="$pm run build"
  fi

  [ "$TEST_CMD" = none ] && TEST_CMD=""
  [ "$LINT_CMD" = none ] && LINT_CMD=""
  [ "$TYPECHECK_CMD" = none ] && TYPECHECK_CMD=""
  [ "$BUILD_CMD" = none ] && BUILD_CMD=""
  return 0
}

# current_branch [dir] — branch checked out in dir (default: project). Works on unborn branches
# and inside git worktrees, where each worktree has its own branch.
current_branch() {
  git -C "${1:-$PROJECT_DIR}" symbolic-ref --short -q HEAD 2>/dev/null
}

is_protected() {
  local b="$1" p
  for p in $PROTECTED_BRANCHES; do [ "$b" = "$p" ] && return 0; done
  return 1
}
