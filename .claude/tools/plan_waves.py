#!/usr/bin/env python3
"""Compute parallel execution waves from a CLAUDE.md plan file.

Reads the task blocks of a plan (``### T<n> — title`` followed by ``- **Files:**``,
``- **Shared resources:**`` and ``- **Depends on:**`` lines), then:

1. rejects unknown dependencies, tasks without files, and dependency cycles
   (codependent tasks must be merged into one task);
2. finds tasks that touch the same file, directory or shared resource without a
   declared ordering, and orders them by plan position (they can never run together);
3. layers the resulting DAG into waves: every task in a wave depends only on
   earlier waves and shares nothing with the other tasks in its wave.

Usage:
    python3 .claude/tools/plan_waves.py docs/plans/2026-11-02-x.md [--max-parallel 4] [--json]

Exit status: 0 = valid plan, 1 = plan errors (printed), 2 = usage error.
Standard library only, so it runs anywhere python3 does.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

TASK_HEADER = re.compile(r"^#{2,4}\s+(T\d+[a-z]?)\b\s*[—–:-]?\s*(.*)$")
FIELD = re.compile(r"^\s*[-*]\s+\*\*(?P<name>[^*:]+):?\*\*:?\s*(?P<value>.*)$")
TASK_ID = re.compile(r"\bT\d+[a-z]?\b")
BACKTICKED = re.compile(r"`([^`]+)`")


@dataclass
class Task:
    """One plan task and the facts needed to schedule it."""

    tid: str
    title: str
    order: int
    files: set[str] = field(default_factory=set)
    resources: set[str] = field(default_factory=set)
    deps: set[str] = field(default_factory=set)
    files_declared: bool = False


def _norm_path(raw: str) -> str:
    path = raw.strip()
    return path.removeprefix("./")


def _parse_list(value: str) -> set[str]:
    """Backticked items if any, else comma-separated words; 'none' means empty."""
    items = BACKTICKED.findall(value)
    if not items:
        items = [v for v in re.split(r"[,;]", value) if v.strip()]
    return {
        _norm_path(i)
        for i in items
        if i.strip().lower() not in {"none", "n/a", "-", ""}
    }


def parse_plan(text: str) -> list[Task]:
    """Extract tasks from plan markdown. Fields outside a task block are ignored."""
    tasks: list[Task] = []
    current: Task | None = None
    for line in text.splitlines():
        header = TASK_HEADER.match(line)
        if header:
            current = Task(header.group(1), header.group(2).strip(), len(tasks))
            tasks.append(current)
            continue
        if line.startswith(("## ", "# ")):
            current = None  # left the task list
            continue
        if current is None:
            continue
        m = FIELD.match(line)
        if not m:
            continue
        name, value = m.group("name").strip().lower(), m.group("value")
        if name == "files":
            current.files_declared = True
            current.files |= _parse_list(value)
        elif name in {"shared resources", "resources"}:
            current.resources |= {r.lower() for r in _parse_list(value)}
        elif name in {"depends on", "dependencies"}:
            current.deps |= set(TASK_ID.findall(value)) - {current.tid}
    return tasks


def _overlap(a: str, b: str) -> bool:
    """Same file, or one is a directory (trailing /) containing the other."""
    if a == b:
        return True
    if a.endswith("/") and b.startswith(a):
        return True
    return b.endswith("/") and a.startswith(b)


def _find_cycle(graph: dict[str, set[str]]) -> list[str] | None:
    """Return one dependency cycle as a list of task IDs, or None."""
    state: dict[str, int] = {}  # 0 = visiting, 1 = done
    stack: list[str] = []

    def visit(node: str) -> list[str] | None:
        state[node] = 0
        stack.append(node)
        for dep in sorted(graph[node]):
            if state.get(dep) == 0:
                return stack[stack.index(dep) :] + [dep]
            if dep not in state:
                found = visit(dep)
                if found:
                    return found
        stack.pop()
        state[node] = 1
        return None

    for node in sorted(graph):
        if node not in state:
            found = visit(node)
            if found:
                return found
    return None


def _ancestors(graph: dict[str, set[str]], node: str) -> set[str]:
    seen: set[str] = set()
    todo = list(graph[node])
    while todo:
        n = todo.pop()
        if n not in seen:
            seen.add(n)
            todo.extend(graph[n])
    return seen


def schedule(tasks: list[Task], max_parallel: int) -> dict:
    """Validate the plan and return waves, implied orderings, errors and warnings."""
    errors: list[str] = []
    warnings: list[str] = []
    by_id = {t.tid: t for t in tasks}

    if not tasks:
        return {
            "errors": ["No tasks found. Task headers must look like '### T1 — title'."],
            "warnings": [],
            "implied": [],
            "waves": [],
        }
    dupes = {t.tid for t in tasks if sum(1 for u in tasks if u.tid == t.tid) > 1}
    if dupes:
        errors.append(f"Duplicate task IDs: {', '.join(sorted(dupes))}")
    for t in tasks:
        if not t.files_declared:
            errors.append(
                f"{t.tid}: no **Files:** line, so it cannot be checked for conflicts. "
                "Use '**Files:** none' for a no-code task and list what it changes "
                "under **Shared resources:**."
            )
        unknown = t.deps - by_id.keys()
        if unknown:
            errors.append(
                f"{t.tid}: depends on unknown task(s) {', '.join(sorted(unknown))}."
            )
    if errors:
        return {"errors": errors, "warnings": warnings, "implied": [], "waves": []}

    graph = {t.tid: set(t.deps) for t in tasks}
    cycle = _find_cycle(graph)
    if cycle:
        errors.append(
            "Codependent tasks (dependency cycle): "
            + " -> ".join(cycle)
            + ". Merge them into one task or split out the shared piece as its own earlier task."
        )
        return {"errors": errors, "warnings": warnings, "implied": [], "waves": []}

    # Tasks sharing a file/resource with no declared order get ordered by plan position.
    implied: list[dict] = []
    ordered = sorted(tasks, key=lambda t: t.order)
    for i, a in enumerate(ordered):
        for b in ordered[i + 1 :]:
            shared = sorted(
                {f for f in a.files for g in b.files if _overlap(f, g)}
                | (a.resources & b.resources)
            )
            if not shared:
                continue
            if a.tid in _ancestors(graph, b.tid) or b.tid in _ancestors(graph, a.tid):
                continue  # already ordered, sequential by declaration
            graph[b.tid].add(a.tid)
            implied.append({"before": a.tid, "after": b.tid, "shared": shared})
            warnings.append(
                f"{b.tid} now runs after {a.tid}: both touch {', '.join(shared)}. "
                f"Add 'Depends on: {a.tid}' to {b.tid} to make this explicit, or split the shared change out."
            )

    level: dict[str, int] = {}

    def lvl(tid: str) -> int:
        if tid not in level:
            level[tid] = 1 + max((lvl(d) for d in graph[tid]), default=0)
        return level[tid]

    for t in ordered:
        lvl(t.tid)

    waves: list[list[str]] = []
    for n in range(1, max(level.values()) + 1):
        members = [t.tid for t in ordered if level[t.tid] == n]
        for start in range(0, len(members), max_parallel):
            waves.append(members[start : start + max_parallel])
    if len(tasks) > 1 and len(set(level.values())) == len(tasks):
        warnings.append("Plan is fully sequential: no two tasks can run in parallel.")

    return {"errors": [], "warnings": warnings, "implied": implied, "waves": waves}


def render(tasks: list[Task], result: dict) -> str:
    """Markdown block to paste into the plan's '## Execution waves' section."""
    by_id = {t.tid: t for t in tasks}
    out: list[str] = []
    if result["errors"]:
        out.append("PLAN ERRORS (fix before asking for approval):")
        out += [f"- {e}" for e in result["errors"]]
        return "\n".join(out)
    out.append("| Wave | Tasks (run simultaneously) | Waits for |")
    out.append("|---|---|---|")
    done: list[str] = []
    for i, wave in enumerate(result["waves"], 1):
        names = ", ".join(f"{tid} {by_id[tid].title}".strip() for tid in wave)
        out.append(f"| {i} | {names} | {', '.join(done) if done else '—'} |")
        done = [f"W{i}"]
    if result["implied"]:
        out.append("")
        out.append("Implied orderings (shared files/resources):")
        out += [
            f"- {d['before']} → {d['after']} ({', '.join(d['shared'])})"
            for d in result["implied"]
        ]
    if result["warnings"]:
        out.append("")
        out.append("Warnings:")
        out += [f"- {w}" for w in result["warnings"]]
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("plan", type=Path)
    parser.add_argument(
        "--max-parallel",
        type=int,
        default=4,
        help="Upper bound on simultaneous implementers per wave (default 4).",
    )
    parser.add_argument("--json", action="store_true", help="Machine-readable output.")
    args = parser.parse_args(argv)
    if args.max_parallel < 1:
        parser.error("--max-parallel must be >= 1")
    try:
        text = args.plan.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"Cannot read plan: {exc}", file=sys.stderr)
        return 2

    tasks = parse_plan(text)
    result = schedule(tasks, args.max_parallel)
    print(json.dumps(result, indent=2) if args.json else render(tasks, result))
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
