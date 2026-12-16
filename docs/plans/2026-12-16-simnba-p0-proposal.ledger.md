# Ledger — simNBA Phase 0

Decision: Phase 0 ran without a task plan — it is read-and-propose only, no project code — cost if wrong: none (no code written)
Decision: verified endpoints with PossessionMaxxing's venv (nba_api 1.12.0) read-only, since simNBA has no env and deps need approval — cost if wrong: simNBA's own install may differ; re-check version in Phase 1
Decision: CLAUDE.md §9 Level 3 tooling not installed yet; rules enforced by hand — cost if wrong: a rule slips without a hook to catch it
Fetch: probes across 17 endpoints, 1979-80..2025-26 boundaries — 90 live requests, 0 cache hits, failures: ShotChartDetail league-wide (x2), LeagueDashLineups league 2007-08, PlayByPlayV2 (x3), Synergy "Putbacks" (x1)
Phase 0: reported to user on 2026-12-16; waiting for approval
