#!/usr/bin/env bash
# PostToolUse hook (matcher: Edit|Write|MultiEdit). Formats and lints the edited file,
# and marks the tree dirty so the Stop hook knows the test suite must run.
# Exit 2 = feed lint errors back to Claude (the edit itself already happened).
. "$(dirname "$0")/lib.sh"

input="$(cat)"
file="$(json_get "$input" "tool_input.file_path")"
[ -z "$file" ] && exit 0
case "$file" in /*) ;; *) file="$PROJECT_DIR/$file" ;; esac
[ -f "$file" ] || exit 0

# Only files inside the project or one of its git worktrees (parallel implementers) count;
# edits to ~/.claude etc. are ignored.
inside=0
case "$file" in "$PROJECT_DIR"/*) inside=1 ;; esac
if [ $inside -eq 0 ]; then
  while IFS= read -r wt; do
    case "$file" in "$wt"/*) inside=1; break ;; esac
  done <<EOF_WT
$(git -C "$PROJECT_DIR" worktree list --porcelain 2>/dev/null | sed -n 's/^worktree //p')
EOF_WT
fi
[ $inside -eq 1 ] || exit 0
case "$file" in "$PROJECT_DIR"/.claude/.state/*) exit 0 ;; esac

# Plans, ledgers and CLAUDE.md are process docs, not code: they don't oblige a test run.
case "$file" in
  "$PROJECT_DIR"/docs/plans/*|"$PROJECT_DIR"/CLAUDE.md) ;;
  *) mkdir -p "$STATE_DIR" && : >"$STATE_DIR/dirty" ;;
esac

# Nearest node_modules/.bin at or above the file (monorepos keep it in e.g. web/).
bin="$PROJECT_DIR/node_modules/.bin"
d="$(dirname "$file")"
while [ "$d" != "$PROJECT_DIR" ] && [ "$d" != "/" ]; do
  [ -d "$d/node_modules/.bin" ] && { bin="$d/node_modules/.bin"; break; }
  d="$(dirname "$d")"
done
out=""; status=0

case "$file" in
  *.py|*.pyi)
    # Run ruff from the file's own Python project so its pyproject config and venv apply.
    pyroot="$(py_root_for "$file")"
    run="$(py_runner "$pyroot")"
    if has ruff || [ -n "$run" ]; then
      out="$(cd "$pyroot" && ${run} ruff check --fix --quiet "$file" 2>&1)" || status=$?
      (cd "$pyroot" && ${run} ruff format --quiet "$file" >/dev/null 2>&1)
    fi
    ;;
  *.js|*.jsx|*.ts|*.tsx|*.mjs|*.cjs|*.vue|*.svelte|*.css|*.scss|*.json|*.md|*.html|*.yml|*.yaml)
    [ -x "$bin/prettier" ] && "$bin/prettier" --write --log-level warn "$file" >/dev/null 2>&1
    case "$file" in
      *.js|*.jsx|*.ts|*.tsx|*.mjs|*.cjs|*.vue|*.svelte)
        [ -x "$bin/eslint" ] && { out="$("$bin/eslint" --fix "$file" 2>&1)" || status=$?; }
        ;;
    esac
    ;;
  *.tf|*.tfvars)
    has terraform && terraform fmt "$file" >/dev/null 2>&1
    ;;
  *.go)
    has gofmt && gofmt -w "$file"
    ;;
  *.rs)
    has rustfmt && rustfmt --quiet "$file" 2>/dev/null
    ;;
esac

if [ $status -ne 0 ]; then
  echo "Lint errors remain in ${file#$PROJECT_DIR/} after auto-fix. Fix them before moving on (CLAUDE.md Section 6):" >&2
  printf '%s\n' "$out" | tail -n 40 >&2
  exit 2
fi
exit 0
