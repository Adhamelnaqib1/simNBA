# simNBA

NBA system fit, player swap and era translation model. Learns each team's offensive and defensive
system from stats.nba.com data, learns how each system changes each role's stats, and projects
players, lineups and teams across systems and eras with intervals.

Status: Phase 1 (data layer). See `docs/plans/` for phase plans and `CLAUDE.md` for how the project is built.

## Install

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

## Checks

```bash
uv run pytest -q
uv run ruff check . && uv run ruff format --check .
uv run mypy src
```
