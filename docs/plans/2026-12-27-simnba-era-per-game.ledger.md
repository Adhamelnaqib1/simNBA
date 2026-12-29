# Ledger: era machine per game

Approved: 2026-12-27, user: "Build it"
Decision: work stays uncommitted in /Users/a/simNBA-worktrees/epg, one worktree, no task branch — guard-bash blocked the orchestrator's commit twice (it read the branch of the shell's folder, main) and says to ask the user — cost if wrong: one larger commit later
Wave 1: dispatched T1
Task T1: complete (uncommitted, review approved | 1 parked: load.ts has no check that a stat's minutes stay within gameMinutes)
Decision: comment, two test checks and three docstrings from the review fixed by the orchestrator, no re-review — comment and test lines only — cost if wrong: small
Task T2: site data exported again with --as-of 2026-12-26; only games, gameMinutes and the version differ. Curry 2023-24 shows 32.7 minutes, 26.4 points in the browser
Finding: the desktop/phone browser run spanned a laptop sleep; 65 failed, mostly time-outs; reruns under caffeinate followed
Finding: session local_366997cb says feat/simnba-recent-ratings also takes contract version 5; the second to land must take 6
