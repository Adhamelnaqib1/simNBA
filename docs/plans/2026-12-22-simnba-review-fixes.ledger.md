# Ledger — simNBA review fixes, part 1

Plan: docs/plans/2026-12-22-simnba-review-fixes.md
Approved: 2026-12-22 (user: "start executing what can be executed from the changes.md file")

Decision: only the tasks that touch no file Phase 5 is still changing run now (T1-T5, T9, T11, T13, T15). T6-T8, T10, T12, T14 and T16 wait for the Phase 5 close. — `changes.md` says to wait for Phase 5; its stated reason is that T6-T8 edit `phase5.py`, and the user asked for what can run now. — Cost if wrong: one extra merge between two branches with disjoint source files.
Decision: feature branch `feat/simnba-fixes` is cut from feat/simnba-p5 at fef63e9, not from `main`, which does not exist yet. — Cost if wrong: a rebase or merge at the Phase 5 close.
Decision: worktrees are made by hand (`simNBA-worktrees/fx-t<ID>`), not with native isolation, because native worktrees would start from the main folder's branch (feat/simnba-p2). — Cost if wrong: none.
Decision: `ratio`, `query` and `check_seasons` (T9) live in `games.py`. `era_data._ratio` stays; it is outside T9's files. — Cost if wrong: one more small move later.
Decision: T15 adds the golden file tests/fixtures/season_requests_2023-24.json (not in `changes.md`). — Cost if wrong: one extra fixture.
Finding 3: reports/generated/phase3.md re-rendered with --report-only from fef63e9; the diff was exactly the one missing line ("Design axes: ...").
Reference renders for the refactor gate saved from fef63e9; phase2.md, phase4.md and the SVG are byte-identical to the saved reports.
Checked: 2023-24 has 296,891 play-by-play rows that share a (game, period, clock), so T3's reference number is right.
