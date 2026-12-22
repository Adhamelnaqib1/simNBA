# Ledger: 2026-12-22-simnba-p6-app

Plan: docs/plans/2026-12-22-simnba-p6-app.md
Approved: 2026-12-22 (plan and waves; app ratings trained to 2025-26; npm packages; edits to CLAUDE.md and .claude/project.env in T16)

Phase 6: started on user request 2026-12-22 (this also accepts the Phase 5 report)
User decision 2026-12-22: the orchestrator picks the framework; the target is Vercel or a Cloudflare Worker
User decision 2026-12-22: magnets show the player's position, not his number
Decision: Next.js static export with the maths ported to TypeScript, replacing Streamlit (CLAUDE.md §13) — both hosts serve plain files, and Streamlit needs a running server — cost if wrong: the port (T7-T9) is wasted, the design and exports stay useful
Decision: Hallmark theme Sport (dealt 2/3) with court green in place of volt — acid accents are a known AI look — cost if wrong: change one token
Decision: new Python files only, no edits to rapm.py or usage_curve.py — feat/simnba-fixes-2 is refactoring them (message from that session, 2026-12-22) — cost if wrong: a small import fix at merge
Mockup: docs/plans/p6-design/mockup.html (real numbers; sloplint app scope clean; checked at 1360px light and dark, 390px light)
Phase 6 plan: approved by user on 2026-12-22
