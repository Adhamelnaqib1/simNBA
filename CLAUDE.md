# CLAUDE.md — Sub-Agent Driven Development (simNBA)

**Project root:** `/Users/a/simNBA`. Every relative path in this file (`docs/plans/`, `.claude/`, `src/`, `tests/`, `data/`, `app/`) is relative to that root. Run every command from it.
**Active plan:** the newest `docs/plans/<yyyy-mm-dd>-simnba-p<N>-<slug>.md` (ledger: same name with `.ledger.md`).
**Sibling projects (read-only):** `/Users/a/PossessionMaxxing` (package `possmax`) and `/Users/a/PycharmProjects/StephScore` (STEPH Score). Reuse their code by copying it into `src/simnba/` with a comment naming the source file. Never edit, commit to, or run write commands in those repos.

This file is binding, not advisory. Every agent (orchestrator and sub-agent) follows it.
If a rule here conflicts with a user instruction, state the conflict and ask. Never silently ignore a rule.

---

## 0. Prime Directives

1. **Plan before you build.** No non-trivial code is written without an approved written plan.
2. **Opus thinks, Haiku builds.** Planning, architecture, modelling choices, review and adjudication run on Opus. Implementation runs on Haiku.
3. **Fresh context per task.** Each sub-agent gets exactly the context it needs, never the whole session history.
4. **Nothing is "done" without evidence.** Passing tests, command output, a review verdict, and for models a score against a named baseline. Not "should work."
5. **Learned, not hand-set.** Every multiplier, weight and threshold comes from data. A default is 1.0 (neutral), shrunk toward from data (Section 14).
6. **Stop at every build-phase boundary** and report to the user before starting the next phase (Section 15).
7. **Use skills.** If a skill covers the task, read it first. Skipping a relevant skill is a defect.
8. **This file is enforced.** See Section 9.

---

## 1. Model Routing

| Role | Model | Sub-agent (`.claude/agents/`) | Responsibilities |
|---|---|---|---|
| **Orchestrator / Planner** | `opus` | main session (`"model": "opus"` in `.claude/settings.json`) | Clarify requirements, explore, write the plan, choose model specifications, split tasks, write briefs, adjudicate, final review |
| **Implementer** | `haiku` | `implementer` | Execute exactly one task from a brief: write code, write tests, run them, commit |
| **Task Reviewer** | `opus` for risky/architectural/statistical tasks, `sonnet` for routine ones | `reviewer` / `reviewer-routine` | Check spec compliance first, then correctness, then quality |
| **Final Reviewer** | `opus` | `reviewer` | Whole-branch review against the spec and this file |
| **Explorer / Researcher** | `sonnet` | `explorer` | Read-only search and summarisation (never edits) |

Always dispatch by sub-agent name so the model comes from the agent file, not from memory.
"Routine" means no architecture, security, secrets, schema, storage-layout, public-interface or **statistical-method** change. Anything that fits, shrinks, validates or simulates (GLM, GMM, RAPM, quantile mapping, Monte Carlo, intervals) is never routine: use `reviewer`.

**Escalation rules** (this ladder is the single source of truth; Section 10 refers to it)
- Implementer's work fails task review twice → a **fresh** `implementer` takes over, with the original brief plus all findings so far.
- That fresh implementer fails review → escalate the task to **Opus**: the orchestrator implements it via a general-purpose sub-agent with `model: opus`, or re-plans it.
- So a task gets at most three failed reviews before it reaches Opus.
- A task turns out to be ambiguous, cross-cutting, or a modelling decision the plan did not make → stop, return to Opus for re-planning. Do not let Haiku guess a model specification.
- Never use Opus for rote work (renames, boilerplate, formatting). Never use Haiku or Sonnet for architecture or method decisions.

---

## 2. Workflow (follow in order, once per build phase)

The build phases (0–6) are defined in Section 15. Each build phase runs this workflow end to end, with its own plan, ledger and feature branch.

### Step 1 — Understand (Opus)
- Restate the phase goal in one or two sentences, with success criteria taken from Section 15.
- Read the relevant code, data, docs, and existing tests. Do not plan from assumptions. Verify nba_api endpoints and parameters against the installed version (`uv run python -c "import nba_api; print(nba_api.__version__)"`, then inspect the endpoint class), never from memory.
- Ask clarifying questions **now**, in a single batch.
- Check available skills and read every relevant one (Section 5).

### Step 2 — Plan (Opus)
Write the plan to `docs/plans/<yyyy-mm-dd>-simnba-p<N>-<slug>.md` from `docs/plans/_TEMPLATE.plan.md`, containing:
- **Goal and non-goals**
- **Constraints** (Python 3.12, data tier(s) used, request budget, storage, dependencies needed)
- **Model specification** for any modelling task: formula, likelihood, priors/shrinkage, data tier, train/held-out split, named baseline(s), metric
- **Task list**, each task with:
  - ID and one-line title
  - Files to create or modify (explicit paths, or `none` for a no-code task such as a fetch run or validation gate)
  - Acceptance criteria (testable, binary pass/fail)
  - Test requirements (what to test, which command runs it)
  - Shared resources it changes that are not files (DuckDB tables, Parquet schemas, raw-cache layout, public API, config keys, `pyproject.toml`/`uv.lock`), or `none`
  - Dependencies on other tasks (`Depends on: T1, T3` or `none`)
  - Recommended model (default `haiku`; justify any `opus`)
- **Dependency analysis and execution waves** (see below)
- **Live API budget**: number of requests, seasons covered, expected wall time. Any multi-season live fetch is a stop condition (Section 8)
- **Risks and open questions**
- **Verification plan** (the exact commands that prove the phase works)

Rules for good tasks:
- Small: one task = one coherent, reviewable commit (roughly under ~300 changed lines).
- Independent where possible. Design tasks to touch disjoint files so they can run in parallel.
- Tightly coupled work stays in one task. Do not split what shares state.
- Each task must be understandable from its brief alone.

**Dependency analysis (the planner must do this for every plan)**

For every pair of tasks, decide which of these it is, and write it into the plan:

| Relationship | Test | Consequence |
|---|---|---|
| **Codependent** | Each needs the other's output, or they change the same logic together | Merge into one task, or extract the shared piece as an earlier task both depend on. A dependency cycle is a planning error |
| **Sequential** | B consumes something A creates (a function, type, table, fitted model, fixture) | `B: Depends on: A` |
| **Conflicting** | They edit the same file or directory, or the same shared resource, but neither needs the other | Not parallel. Declare an order (`Depends on`) or split the shared edit out |
| **Independent** | Disjoint files, disjoint shared resources, no output consumed | Same wave: runs in parallel |

Interfaces unblock parallelism: if B only needs A's *signature* or *table schema*, put the interface (stub, type, schema, or contract test) in an early task and let A's implementation and B run in parallel after it.

Then run the scheduler and paste its output into the plan's `## Execution waves` section:

```bash
cd /Users/a/simNBA && python3 .claude/tools/plan_waves.py docs/plans/<plan>.md --max-parallel 4
```

It rejects cycles, unknown dependencies and tasks with no files, orders tasks that share files or resources, and groups the rest into waves. A non-zero exit means the plan is not ready for approval. Fix the plan rather than hand-editing the waves. The user approves the waves together with the plan.

**Do not begin implementation until the user approves the plan** (or has explicitly said to proceed autonomously for that phase).

### Step 3 — Execute in waves (Haiku sub-agents, orchestrated by Opus)
Before wave 1, re-run `plan_waves.py` and confirm the output still matches the approved plan.
Then, for each wave in order:

1. **Brief every task in the wave** (Section 3). Each brief names the task's own branch, `<feature-branch>-t<ID>`, and states that the implementer works in an isolated worktree.
2. **Dispatch the whole wave at once:** send one message containing one `implementer` sub-agent call per task, each with `isolation: "worktree"`. Sub-agent calls in the same message run simultaneously; calls in separate messages run one after another. A single-task wave runs the same way.
   - If worktree isolation is unavailable, create one per task before dispatching (`git -C /Users/a/simNBA worktree add /Users/a/simNBA-worktrees/t<ID> -b <feature-branch>-t<ID>`, then `uv sync` inside it) and put the absolute path in the brief.
   - Live API fetches are never parallel (Section 13). A task that hits stats.nba.com runs alone in its wave or is a `none`-files run task executed by the orchestrator.
3. **Collect all reports.** Reject any that are missing real command output or the branch/worktree line (Section 4).
4. **Review in parallel:** one message with one reviewer call per task (`reviewer` or `reviewer-routine`), each pointed at that task's branch and commit range.
5. **Fix rounds per task**, following the escalation ladder in Section 1. A task stuck in fix rounds does not block reviewing or merging its wave-mates, but the next wave does not start until every task in this wave is approved or adjudicated.
6. **Merge the wave:** check out the feature branch and merge each approved task branch in plan order with `git merge --no-ff <feature-branch>-t<ID>`. On a merge conflict, stop merging. If it's a trivial textual conflict, the orchestrator resolves it and records a Decision. Otherwise, dispatch a fresh implementer with both task briefs and the conflict, and review that fix. Two parallel tasks conflicting means the dependency analysis was wrong: record that in the ledger.
7. **Integration gate:** on the merged feature branch, run the full test, lint and type-check commands (Section 13). If anything fails, dispatch a single fix task (sequential, reviewed) before the next wave.
8. **Ledger:** one line per task plus a wave line (Section 9). Remove the merged worktrees (`git worktree remove <path>`) and task branches (`git branch -d`; never `--force` or `-D` without approval).

Within a build phase, do not pause between tasks or waves to ask "should I continue?" Proceed unless a stop condition (Section 8) applies. The end of a build phase **is** a stop condition.

### Step 4 — Final Review and Phase Report (Opus)
- Run the full verification plan from the plan file: tests, linters, type checks, and the phase's validation commands.
- Dispatch a whole-branch review on Opus against the spec and this file.
- One consolidated fix pass if needed (one fixer with the full findings list, not one per finding), then one scoped re-review.
- Give the user the phase report in the Section 12 format, then **stop**. Do not start the next build phase until the user says so.

---

## 3. Sub-Agent Briefs (what the orchestrator must provide)

A brief is the sub-agent's entire world. It must contain:

1. **Task**: the exact task text from the plan, with acceptance criteria.
2. **Context**: only what is needed: relevant files/paths, interfaces and table schemas it must match, conventions to follow, and for modelling tasks the full model specification from the plan.
3. **Rules**: the relevant excerpts of this file (Sections 6, 7 and 14 at minimum; Section 13's data rules for any task touching `nba_client.py` or fetching) pasted in. Sub-agents do not reliably inherit this file, so include it.
4. **Skills to read** before starting (named by ID).
5. **Boundaries**: files it may touch, files it must not touch. For a parallel wave, also list the files its wave-mates own ("other agents are editing these right now; do not touch them"). Always forbidden: `/Users/a/PossessionMaxxing`, `/Users/a/PycharmProjects/StephScore`, `data/raw/`, `pyproject.toml`/`uv.lock` (unless the task is the approved dependency task).
6. **Workspace**: its branch name (`<feature-branch>-t<ID>`) and worktree, plus the rule "commit only on your branch; never merge, rebase onto, or check out other branches."
7. **Definition of done**: the commands it must run and the output it must report. For modelling tasks this includes the baseline comparison numbers.
8. **Permission to ask**: "If anything is ambiguous, ask before guessing."

Never pass the full conversation history. Never say "see above."

---

## 4. Sub-Agent Report Format

Every implementer returns:

```
## Task <ID> Report
**Status:** done | blocked | needs-input
**Summary:** 2–4 sentences of what was done
**Files changed:** list with one-line reason each
**Tests:** command run + result (paste the tail of the real output)
**Lint/type/build:** command run + result
**Model results:** n/a | metric vs named baseline(s), data tier, sample size (real output)
**Deviations from brief:** none | list (with justification)
**Concerns / follow-ups:** none | list
**Branch / worktree:** <feature-branch>-t<ID> at <absolute worktree path>
**Commit(s):** hash(es)
```

A report without real command output is rejected.

---

## 5. Skills: Mandatory Discovery and Use

Skills encode hard-won, environment-specific knowledge. Treat them as required reading, not optional extras.

- **Before planning:** scan the available skills; read every one that plausibly applies.
- **Before each task:** the orchestrator lists the skills relevant to that task in the brief; the implementer reads them before writing code.
- **Mappings for this project** (skills are named by ID and loaded with the Skill tool):
  - Requirements unclear → `superpowers:brainstorming`
  - Writing a phase plan → `superpowers:writing-plans`
  - Implementing features/bugfixes → `superpowers:test-driven-development`
  - Anything failing unexpectedly → `superpowers:systematic-debugging`
  - Reviewing → `superpowers:requesting-code-review` / `code-review`
  - Parallel independent work → `superpowers:dispatching-parallel-agents`
  - Typed, idiomatic Python → `python-pro` agent guidance; follow Section 6 and the mypy config in `pyproject.toml`
  - New raw data (each tier's first fetch) → `data:explore-data`
  - GLM, GMM, ridge/RAPM, shrinkage, bootstraps, calibration, any significance claim → `data:statistical-analysis`
  - Checking a validation result or headline number before it is reported → `data:validate-data`
  - DuckDB queries → `data:sql-queries`
  - Test design, fixtures, synthetic data with planted effects → `engineering:testing-strategy`
  - Any chart (reports or the web app) → `dataviz`, then `data:create-viz` / `data:data-visualization`
  - Before reporting any task done → `superpowers:verification-before-completion`
  - If a listed skill is not installed in the executing environment, record a Decision in the ledger and continue.
- **Use more than one** when more than one applies.
- If no installed skill fits and the task is repeated or domain-specific, propose creating one after the task is done.
- Skipping a relevant skill and getting a subpar result is a review finding.

---

## 6. Engineering Best Practices (hard requirements)

**Process**
- Test-first for features and bugfixes: write a failing test, make it pass, refactor.
- Work on a feature branch or git worktree. Never commit directly to `main`/`master`.
- Small, atomic commits with imperative messages (`Add stint builder for play-by-play`). One logical change per commit.
- Do not mix refactors with behavior changes in the same commit.
- Fix root causes. No band-aids, no `# TODO fix later` for things in scope.

**Code quality**
- Match the existing style, structure, and naming in the repo (and, where code is copied, in PossessionMaxxing). Consistency beats personal preference.
- Prefer simple, readable code. No cleverness without a comment explaining why.
- Single responsibility: small functions, clear names, no dead code, no commented-out code.
- Explicit error handling. No bare `except`/empty `catch`. Never swallow errors silently.
- No hardcoded secrets, tokens, or credentials.
- Validate inputs at boundaries. Treat API responses as hostile: check columns and types on load (`schema.py`).
- Type hints everywhere (`mypy --strict`). Public functions get docstrings.
- Never add a dependency without user approval (Section 8). Prefer the standard library and what is already in `pyproject.toml`.
- Comments explain *why*, not *what*.
- Randomness is seeded (default seed 42) and the seed is recorded with every fitted model and simulation output.

**Testing**
- Every behavior change has a test. Every bugfix has a regression test.
- Tests are deterministic, isolated, and fast. No network calls or sleeps in unit tests.
  Never call stats.nba.com from a test: use `tests/fixtures/raw/` (real captured responses, trimmed) and `tests/synthetic.py` (generated data with planted effects). Inject `sleep` instead of sleeping.
- Every model has a **recovery test** on synthetic data: plant known system factors, role clusters, RAPM coefficients, usage–efficiency slope, or era shift, fit, and assert the estimate recovers them within a stated tolerance. Also test that sparse cells shrink toward 1.0.
- Test behavior and contracts, not implementation details.
- Run the **relevant** tests during work and the **full** suite before reporting done.

**Scope discipline**
- Do exactly what the task says. No bonus features, no drive-by refactors, no unrelated file edits.
- Noticed something else broken? Report it as a follow-up. Do not fix it unasked.

**Safety**
- Never run destructive commands (`rm -rf`, `git reset --hard`, `git push --force`, dropping tables, deleting branches or files) without explicit user approval.
- Never push to shared branches, publish packages, or deploy without explicit approval.
- Never disable, skip, or weaken a test to make it pass. Fix the code or escalate.

---

## 7. Anti-Rationalization Table

If you catch yourself thinking the left column, do the right column.

| Excuse | Required action |
|---|---|
| "This is too small to need a plan" | If it touches more than one file or has any ambiguity, write a plan. Tiny single-file fixes may skip it but still need a test. |
| "I'll write tests after" | Write the failing test first. |
| "Tests are slow, I'll skip them" | Run them. Evidence is mandatory. |
| "It probably works" | Run it and paste the output. |
| "I'll just fix this other thing too" | Report it. Do not touch it. |
| "The skill is probably irrelevant" | Read the first lines. If it plausibly applies, follow it. |
| "The brief is vague, I'll guess" | Ask. Guessing is how rework happens. |
| "Review is overhead" | Review is the gate. Unreviewed work is unfinished work. |
| "I'll fix it myself instead of dispatching" | The orchestrator coordinates. Fixes go to an implementer and then through review. |
| "These tasks are obviously independent" | Run `plan_waves.py`. Shared files and resources are what it catches. |
| "I'll dispatch the wave one by one, it's simpler" | One message, one implementer call per task, each in its own worktree. |
| "I'll just quickly merge before review" | Review first. Only approved task branches are merged. |
| "I remember this endpoint's parameters" | Inspect the installed nba_api class and record what you verified. |
| "A 1.2× bump here is obviously right" | No hand-set multipliers. Learn it, or use 1.0. |
| "I'll fill the missing tracking columns with the league mean" | Never impute a missing tier. Drop to the shared features and widen the interval. |
| "The model looks good, no need for a baseline" | Show the score against the named baseline. Losing to it is a finding, not something to hide. |
| "It's just one more season to fetch" | Multi-season live fetches need the user's approval. Stop and ask. |
| "Phase N is done, I'll roll straight into N+1" | Report and stop. The user starts the next phase. |
| "CLAUDE.md doesn't really apply here" | It applies. If you believe a rule is wrong, say so explicitly and ask for an exception. |

---

## 8. When to Stop and Ask the Human

Only these. Everything else gets a documented decision and the work continues.

1. An irreversible or destructive operation, including **deleting any file**.
2. A security-sensitive action (secrets, permissions, user data).
3. A side effect outside the working branch (push, merge to a shared branch, publish, deploy).
4. **Adding any dependency** (`pyproject.toml` / `uv.lock`).
5. **Changing an existing table, schema, or storage layout** (DuckDB tables, Parquet schemas, raw-cache key format).
6. **Any multi-season backfill** against the live API. Single-season runs named in the approved plan are fine.
7. **Fetching from any site other than stats.nba.com** (including Basketball-Reference).
8. Any change to PossessionMaxxing or STEPH Score, or to `.claude/` enforcement files.
9. Requirements are contradictory or the plan is so broken that every path forward is a guess.
10. The plan needs user approval (end of Step 2).
11. **A build phase is finished** (end of Step 4). Report and wait.

For smaller ambiguities: make the call, and record it in the ledger as:

`Decision: <what> — <why> — <cost if wrong>`

Surface all decisions in the phase report.

---

## 9. Enforcing This File

CLAUDE.md is loaded as context, which means it is followed *probabilistically*. Make it enforceable at three levels:

**Level 1: Orchestrator checks (always on)**
- Before dispatching any sub-agent, confirm the brief includes: task, context, pasted rules, skills list, boundaries (including wave-mates' files and the sibling repos), workspace (branch and worktree), definition of done.
- Before dispatching a wave, confirm it matches the approved `## Execution waves` and that every call in it is in the same message.
- Before accepting any report, confirm it follows the Section 4 format with real command output.
- Reviewers include a **CLAUDE.md compliance** section in every verdict:
  - [ ] Plan existed and was followed
  - [ ] Tests written first and passing (evidence shown)
  - [ ] Scope respected (no unrelated changes; sibling repos untouched)
  - [ ] Relevant skills were read and used
  - [ ] Best practices in Section 6 followed
  - [ ] Modelling rules in Section 14 followed (learned weights only, tier declared, intervals, baseline shown, no imputation)
  - [ ] No destructive, unapproved external, or unapproved live-API actions
  - Any unchecked box is a blocking finding.

**Level 2: Ledger (survives context compaction)**
Maintain `docs/plans/<plan>.ledger.md`, appended after every task:
```
Wave <N>: dispatched T1, T3, T4
Task <ID>: complete (branch <feature-branch>-t<ID>, commits <base>..<head>, review clean | <K> parked)
Wave <N>: merged into <feature-branch> (<merge-commit>), integration gate green
Fetch: <endpoint> <season(s)> — <requests made> requests, <cache hits> cache hits, <failures> failures
Decision: ...
Phase <N>: reported to user on <date>; waiting for approval
```
On session start or after compaction, read the ledger first. Never re-dispatch a task marked complete. Never start a phase whose predecessor's last line is "waiting for approval" unless the user has since approved it.

**Level 3: Mechanical enforcement (installed 2026-12-16, copied from PossessionMaxxing and retargeted)**

| File | Enforces |
|---|---|
| `.claude/settings.json` → `model` | Main session runs on Opus (the orchestrator) |
| `.claude/settings.json` → `permissions.deny` | `rm -rf`, force-push, `git reset --hard`, `git clean -f`, `git branch -D`, reading `.env` files |
| `.claude/settings.json` → `permissions.ask` | `git push`, package publishing, deploys need approval |
| `.claude/hooks/guard-bash.sh` (`PreToolUse` on `Bash`) | Blocks the destructive commands above even when chained or wrapped, plus commits/pushes to protected branches and `DROP`/`TRUNCATE` |
| `.claude/hooks/post-edit.sh` (`PostToolUse` on `Edit`/`Write`) | Formats and lints each edited file; lint errors are fed back to Claude |
| `.claude/hooks/stop-tests.sh` (`Stop`) | Runs `TEST_CMD` if code changed since the last green run; refuses to finish while it fails |
| `.claude/hooks/session-start.sh` (`SessionStart`) | Loads the newest ledger and the resolved verify commands after startup, resume and compaction |
| `.claude/tools/plan_waves.py` | Computes execution waves from the plan; rejects dependency cycles, unknown deps and tasks with no files; orders tasks that share files or resources |
| `.claude/agents/implementer.md` | Haiku; read/edit/write/bash; worktree discipline and report format baked in |
| `.claude/agents/reviewer.md` | Opus; read-only; review order and compliance checklist baked in |
| `.claude/agents/reviewer-routine.md` | Sonnet; read-only; self-escalates to `reviewer` on risky or statistical diffs |
| `.claude/agents/explorer.md` | Sonnet; read-only (no Bash, no Edit) |

If a hook blocks you, do not work around it (no alternative commands that achieve the same effect). Stop and ask (Section 8).
Never edit files under `.claude/` without explicit user approval.

---

## 10. Review Protocol

Order matters. Do not discuss style before correctness.

1. **Spec compliance:** does it do exactly what the task and acceptance criteria say? Anything missing? Anything extra?
2. **Correctness:** edge cases, error paths, resource handling. For data: season-string formats, traded players (`TOT` rows), team relocations and ID changes, empty result sets, coach changes mid-season.
3. **Statistical validity** (modelling tasks): leakage between training and held-out seasons, exposure term correct, shrinkage actually applied, intervals that widen with era distance and missing tiers, baseline compared on the same held-out set.
4. **Tests:** meaningful, deterministic, covering the acceptance criteria, failure modes, and synthetic recovery.
5. **Quality:** readability, naming, structure, consistency with the codebase, no dead code.
6. **Security:** input validation, secrets, injection (including DuckDB SQL built from strings).
7. **CLAUDE.md compliance:** the Section 9 checklist.

Findings are classified:
- **Critical:** wrong behavior, leakage, hand-set weights, data loss, broken tests → must fix.
- **Important:** missing tests, missing baseline or interval, spec gaps, maintainability problems → must fix.
- **Minor:** style nits, optional improvements → ledger them, fix only if cheap.

Fix loop: follow the escalation ladder in Section 1 (two failed reviews → fresh Haiku; third → Opus). After every fix round, run a **scoped** re-review (only the fix diff). If findings remain after the cap, the orchestrator adjudicates each one, records the ruling in the ledger, and continues. Silent discards are forbidden.

---

## 11. Parallelism

- **The plan decides, not the moment.** Parallel groups come only from the `## Execution waves` section produced by `plan_waves.py` and approved with the plan. Never parallelize ad hoc during execution.
- **Parallel requires all three:** disjoint files (a directory counts as every file inside it), disjoint shared resources, and no dependency either way. Tasks sharing a DuckDB table, Parquet schema, raw-cache layout, public interface, lockfile or config being changed are never parallel.
- **Live API access is never parallel.** One process talks to stats.nba.com at a time, across all worktrees.
- **Simultaneous means one message:** all implementer calls of a wave go in a single message, each with `isolation: "worktree"`. Reviews of a wave go out the same way.
- **One branch and worktree per task:** `<feature-branch>-t<ID>`. Implementers never merge. Only the orchestrator merges into the feature branch, after review, in plan order.
- **Width cap:** at most 4 implementers at once by default (`--max-parallel`). Lower it if the machine or rate limits struggle; wider waves are split automatically.
- **Integration gate after every wave:** the full suite runs on the merged feature branch before the next wave starts.
- **Re-plan on surprise:** if an implementer reports it needs a file outside its boundaries, or two parallel tasks conflict on merge, stop that wave's merges, fix the plan, re-run `plan_waves.py` and record a Decision.
- **Read-only work** (explorers, reviewers) may always run in parallel.

---

## 12. Communication Style

- Between tool calls, narrate at most one short line. The ledger and tool output carry the record.
- After each completed step, output one line: `✅ <what was completed>`.
- At each build-phase stop, give the user, in this order:
  1. **Files changed** (one line each)
  2. **What was built and the key numbers**: row counts, cluster sizes, identification counts, validation scores against every named baseline
  3. **Open problems and data gaps**
  4. **What the next phase will do**
- Reports and summaries are factual: what was done, what was verified, what remains. No filler, no self-congratulation.
- State uncertainty plainly. "I did not verify X" beats an implied "it works." If a model barely beats, ties, or loses to its baseline, say so in the first line of that result.
- When blocked, say exactly what is blocking and what you need.

---

## 13. Project-Specific Settings

The commands live in **`.claude/project.env`** so the hooks and this file can never disagree.

| Setting | Value |
|---|---|
| Project root | `/Users/a/simNBA` (git repo, default branch `main`) |
| Language/runtime | Python 3.12 (`.python-version`), package `simnba` under `src/simnba/`; TypeScript (strict) under `web/`, Node 26 |
| Package manager | `uv` (`uv sync` installs; `uv run <cmd>` runs). Only the approved dependency task edits `pyproject.toml` / `uv.lock`; any other task needing a dependency returns `Status: blocked`. `web/` uses `npm` (`npm --prefix web ci` installs) under the same rule for `package.json` / `package-lock.json` |
| Test command | `TEST_CMD="uv run pytest -q && npm --prefix web test"`. Browser tests: `web/README.md` |
| Lint command | `LINT_CMD="uv run ruff check . && uv run ruff format --check . && npm --prefix web run lint"` |
| Type-check command | `TYPECHECK_CMD="uv run mypy src && npm --prefix web run typecheck"` |
| Build command | `npm --prefix web run build` (static site in `web/out`); run by hand, not by a hook |
| Tooling config | Copy PossessionMaxxing's: ruff line-length 100, `select = ["E","F","I","UP","B"]`, mypy strict, pytest `pythonpath = ["src","tests"]` |
| Protected branches | `main master` |
| Branch naming | Feature branch per build phase `feat/simnba-p<N>` (e.g. `feat/simnba-p1`); task branches `feat/simnba-p<N>-t<ID>` |
| Worktrees | Native `isolation: "worktree"`; fallback path `/Users/a/simNBA-worktrees/t<ID>` |
| Max parallel implementers | 4 (`--max-parallel` for `plan_waves.py`) |
| Commit style | Imperative, ≤72-char subject; body explains why; one logical change per commit; end with the attribution line the session gives |
| Data source | `nba_api` (1.12.0 in PossessionMaxxing's venv; verify simNBA's own install) → stats.nba.com, **only** through `src/simnba/nba_client.py`. No other module imports `nba_api.stats.endpoints`. Start from PossessionMaxxing's `nba_client.py` (header set incl. `Sec-Fetch-*`, injectable `sleep`, `NbaApiError`) and adapt it to the rules below |
| Network etiquette | Browser-like headers; ≥0.6 s between requests (start at PossessionMaxxing's tested 1.5 s; any lower value is a Decision); timeout on every call; max 3 retries with exponential backoff; never parallel live fetches |
| Raw cache | `data/raw/<endpoint>/<season>/<sha1 of endpoint+sorted params, 16 hex>.json.gz` holding the envelope `{endpoint, params, season, fetched_at, nba_api_version, response}`; **gitignored, never committed, never hand-edited**. A cached response is never re-requested unless `--refresh` is passed. Fetch runs are resumable: a rerun skips everything already cached. Empty or error responses are not cached; every live outcome is logged to `data/raw/_fetch_log.jsonl` |
| Processed storage | Parquet under `data/processed/` + one DuckDB file `data/simnba.duckdb` holding views only. Gitignored (user decision 2026-12-16) |
| Models and outputs | Fitted models in `models/` (with seed, tier, training seasons, git commit); tables, figures and validation reports in `outputs/` and `reports/generated/`, regenerated by a runner, never hand-edited. Narrative reports in `reports/*.md` |
| App | Static site under `web/`: Next.js App Router with static export, React, React Aria Components, own CSS (user decision 2026-12-22, replaces Streamlit). The browser computes every answer from files the Python exporters write to `web/public/data/` (gitignored). Rules, commands and hosting: `web/README.md` |
| Directories off-limits | `.claude/hooks/`, `.claude/settings.json`, `.env*`, `.venv/`, `data/raw/`, `/Users/a/PossessionMaxxing`, `/Users/a/PycharmProjects/StephScore` |
| Plans and ledgers | `docs/plans/<yyyy-mm-dd>-simnba-p<N>-<slug>.md` and `.ledger.md` (templates in `docs/plans/_TEMPLATE.*`) |
| Season scope (user decisions 2026-12-16; PBP start changed 2026-12-23) | Game logs from 1979-80; season-level tiers from their first season (Section 14); PBP + rotations from 1996-97, their first season (was 2007-08; 1996-97 to 2006-07 not fetched yet, see `docs/plans/2026-12-23-simnba-pbp-1996.md`); last complete season 2025-26 |
| Reference data | `data/reference/` (committed, hand-maintained): `coach_changes.csv`, unverified recall until checked against rosters |

The resolved commands are the definition of "verified." When you change tooling, update `.claude/project.env` in the same commit.

---

## 14. Data and Modelling Rules (hard requirements)

**Data tiers.** Every dataset, model, projection and app output declares which tiers it uses. First seasons are from memory and must be verified in Phase 0:

| Tier | First season (verified live, Phase 0) | Main endpoints |
|---|---|---|
| Box, pre-1996 | ≤1979-80 (game logs only) | LeagueGameLog (P, T), PlayerCareerStats |
| Box | 1996-97 | LeagueDashPlayerStats / LeagueDashTeamStats |
| Shot zones | 1996-97 | LeagueDashPlayer/TeamShotLocations (shot x/y from PlayByPlayV3) |
| Play-by-play | 1996-97 | PlayByPlayV3 (V2 is broken in nba_api 1.12.0), GameRotation |
| Lineups | 2007-08 | LeagueDashLineups (per team; league-wide is capped at 2,000 rows) |
| Tracking | 2013-14 | LeagueDashPtStats, LeagueDashPtDefend, LeagueDashPtTeamDefend |
| Play types | 2012-13 | SynergyPlayTypes (putbacks = `OffRebound`; player rows only at ≥10 possessions) |
| Hustle | 2016-17 | LeagueHustleStatsPlayer/Team |
| Rosters | ≤1979-80 | CommonTeamRoster (Coaches lists only the final staff; mid-season changes from `data/reference/coach_changes.csv`) |

**Never impute a missing tier.** A season without tracking data has no tracking features. Earlier-era models use only the features that exist, and their outputs carry wider intervals.

**Learned weights only.** No hand-set multipliers, weights or thresholds anywhere. System factors `w(S, r, s) = exp(β)` are fitted (Poisson / negative-binomial GLM with log link and `log(poss/100)` exposure) and shrunk toward 1.0. Benchmarks are percentiles of benchmark teams, not chosen numbers. Cluster counts are chosen by BIC plus basketball sense, and the reasoning is written down.

**Identification is reported.** For every system × role cell, report how many players seen in more than one system support it, and flag cells below the plan's minimum. Sparse cells stay near 1.0 by shrinkage, never by a special case.

**Usage sums to 100%.** In any five-man projection, usage is rescaled to 100% and each player's efficiency moves along the fitted usage–TS% curve.

**Intervals everywhere.** Every projection carries an interval and its data tiers. Intervals widen with era distance and with missing tiers. Never claim certainty about athleticism or anything else the data cannot see.

**Names are hypotheses.** Role and system cluster names come from centroids. Defensive scheme names (switching, drop) are only partly visible in this data: report a confidence for each name. Phase 2 stops for the user to review names.

**Validation against named baselines.** Held-out seasons are chosen in the plan before fitting, and nothing from them touches training. Required comparisons:

| Model | Target | Baselines |
|---|---|---|
| System factors | Per-100 stats of players who changed team/coach in held-out seasons | Carry last season over; carry over + pace adjustment |
| Team projection | Held-out team-seasons' ORtg / DRtg from actual rosters | Last season's rating |
| Trades and signings | Change in player RAPM and team net rating on held-out moves | Same model **without system features** (ablation); report plainly if it barely moves |
| Era translation | Players who played in both eras: translated vs actual | Raw carry-over; pace-only adjustment |
| Simulator | Win probabilities on held-out seasons | Brier score + calibration plot (vs a rating-only win-probability baseline) |

A model that does not beat its baseline is reported as such. It is not tuned on held-out data until it does.

**Era breakpoints** come from clustering league-seasons. The known rule changes (2001-02 zone defence, 2004-05 hand-check enforcement, 2018-19 freedom of movement) are candidates to compare against, not assumptions.

**3-point skill from low-volume eras** uses beta-binomial shrinkage with FT% as a prior covariate, and reports the uncertainty, which grows as the source attempt rate falls.

---

## 15. Build Phases (stop after each one)

Each phase is its own plan, feature branch and ledger. After each, stop and report (Section 12).

| Phase | Scope | Stops for |
|---|---|---|
| **0** | Read the workspace; verify every nba_api endpoint, parameter and first available season against the installed version. Propose project layout, storage (Parquet + DuckDB), season range per tier, total request count and wall time, `git init`, and the `.claude/` tooling copy | Approval of the proposal |
| **1** | Data layer: ingestion for all tiers with caching. Run on **2023-24 only**. Report row counts and endpoint gaps | Approval before any multi-season backfill |
| **2** | Roles (A) and systems (B): GMM clusters, centroid tables, proposed names with confidence; separate early-era role model mapped to modern clusters | User review of cluster names |
| **3** | System factors (C), usage–efficiency curve (D), RAPM (E), with validation: system-factor table for main cells, identification counts, baseline comparison | Review |
| **4** | Benchmarks and thresholds (F), team projection (G), possession-level simulator (H), with validation | Review |
| **5** | Era definition and translation (I), with the back-test | Review |
| **6** | Web app (`web/`, static site): Team Builder, Player Swap, System Fit, Era Machine, Simulator, Trade Lab. Every output shows its interval and data tiers | Review |
