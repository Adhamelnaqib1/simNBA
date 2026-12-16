#!/usr/bin/env bash
# PreToolUse hook (matcher: Bash). Blocks destructive commands and writes to protected branches.
# Exit 2 = block the tool call; stderr is shown to Claude. (CLAUDE.md Sections 6 and 9.)
# No `set -u`: macOS ships bash 3.2, where empty arrays trip it.
. "$(dirname "$0")/lib.sh"

input="$(cat)"
cmd="$(json_get "$input" "tool_input.command")" || exit 0
[ -z "$cmd" ] && exit 0
load_commands
# Branch checks use the directory the command runs in, so parallel implementers committing in
# their own worktrees are judged by the worktree's branch, not the main checkout's.
workdir="$(json_get "$input" "cwd")"
[ -d "$workdir" ] || workdir="$PROJECT_DIR"

block() {
  echo "BLOCKED by CLAUDE.md safety hook: $1" >&2
  echo "Do not retry or work around this. Stop and ask the user for explicit approval (CLAUDE.md Section 8); they can run it themselves." >&2
  exit 2
}

# SQL destruction anywhere in the command line.
if printf '%s' "$cmd" | grep -Eiq 'drop[[:space:]]+(table|database|schema)|truncate[[:space:]]+table'; then
  block "dropping or truncating database objects"
fi

# Did this same command line create or switch to a new branch before committing?
switches_branch=0
printf '%s' "$cmd" | grep -Eq 'git[[:space:]]+(checkout[[:space:]]+-[bB]|switch[[:space:]]+(-c|-C|--create))' && switches_branch=1

# Split on ; && || | and newlines, then inspect each simple command.
segments="$(printf '%s\n' "$cmd" | awk '{ gsub(/&&|\|\||;|\|/, "\n"); print }')"
while IFS= read -r seg; do
  read -ra t <<<"$seg" || true
  [ "${#t[@]}" -eq 0 ] && continue
  i=0
  # Skip sudo, env assignments (FOO=bar), and the `command`/`env` wrappers.
  while [ $i -lt ${#t[@]} ] && { [[ "${t[$i]}" == sudo ]] || [[ "${t[$i]}" == env ]] || [[ "${t[$i]}" == command ]] || [[ "${t[$i]}" == *=* && "${t[$i]}" != -* ]]; }; do
    i=$((i + 1))
  done
  [ $i -ge ${#t[@]} ] && continue
  prog="${t[$i]##*/}"
  args=("${t[@]:$((i + 1))}")
  dir="$workdir"

  # Track `cd <dir> && ...` so later segments are checked against the right checkout.
  if [ "$prog" = cd ] && [ ${#args[@]} -gt 0 ]; then
    target="${args[0]/#\~/$HOME}"
    case "$target" in /*) ;; *) target="$workdir/$target" ;; esac
    [ -d "$target" ] && workdir="$(cd "$target" && pwd)"
    continue
  fi

  case "$prog" in
    rm)
      has_r=0; has_f=0
      for a in "${args[@]}"; do
        case "$a" in
          --recursive) has_r=1 ;;
          --force) has_f=1 ;;
          --*) ;;
          -*) [[ "$a" == *[rR]* ]] && has_r=1; [[ "$a" == *f* ]] && has_f=1 ;;
        esac
      done
      [ $has_r -eq 1 ] && [ $has_f -eq 1 ] && block "recursive forced delete (rm -rf)"
      ;;
    git)
      # Skip global options such as -C <dir>, -c <k=v>, --no-pager.
      j=0
      while [ $j -lt ${#args[@]} ] && [[ "${args[$j]}" == -* ]]; do
        case "${args[$j]}" in
          -C)
            target="${args[$((j + 1))]}"
            case "$target" in /*) ;; *) target="$workdir/$target" ;; esac
            [ -d "$target" ] && dir="$target"
            j=$((j + 2)) ;;
          -c|--git-dir|--work-tree) j=$((j + 2)) ;;
          *) j=$((j + 1)) ;;
        esac
      done
      branch="$(current_branch "$dir")"
      [ $j -ge ${#args[@]} ] && continue
      sub="${args[$j]}"
      rest=("${args[@]:$((j + 1))}")
      case "$sub" in
        push)
          positional=()
          for a in "${rest[@]}"; do
            case "$a" in
              --force|--force-with-lease*|--force-if-includes|--mirror|--delete) block "git push $a" ;;
              --*) ;;
              -*) [[ "$a" == *f* || "$a" == *d* ]] && block "git push $a" ;;
              +*) block "forced push refspec ($a)" ;;
              *) positional+=("$a") ;;
            esac
          done
          # positional[0] is the remote; anything after it is a refspec.
          if [ ${#positional[@]} -le 1 ]; then
            is_protected "$branch" && block "git push while on protected branch '$branch'"
          else
            for ref in "${positional[@]:1}"; do
              is_protected "${ref##*:}" && block "git push to protected branch '${ref##*:}'"
            done
          fi
          ;;
        reset)
          for a in "${rest[@]}"; do [ "$a" = --hard ] && block "git reset --hard"; done ;;
        clean)
          for a in "${rest[@]}"; do
            case "$a" in --force) block "git clean --force" ;; --*) ;; -*) [[ "$a" == *f* ]] && block "git clean $a" ;; esac
          done ;;
        branch)
          for a in "${rest[@]}"; do [ "$a" = -D ] && block "git branch -D (force-delete branch)"; done ;;
        commit)
          if is_protected "$branch" && [ $switches_branch -eq 0 ]; then
            block "committing directly to protected branch '$branch'. Create a feature branch or worktree first"
          fi ;;
      esac
      ;;
  esac
done <<<"$segments"

exit 0
