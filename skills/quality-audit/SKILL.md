---
name: quality-audit
description: Coordinate the DLNet quality-audit agent team (reliability, cutting edge, feasibility, algorithm) per qa/CHECKLIST.md and merge the results into a report with an upgrade roadmap.
triggers: quality, audit, QA, checklist, harness, agent team, cutting edge, SOTA, reliability, feasibility
---
# Quality audit with an agent team

Documents: `qa/README.md` (roles, report template), `qa/CHECKLIST.md` (criteria), agent definitions in `.claude/agents/dlnet-*-auditor.md`.

0. Run `python qa/run_scenarios.py --rpm <built rpm> --target container` (see `qa/scenarios/README.md`) and keep the `install-<date>.md` it writes in `qa/reports/<version>/`; the agent tier (`--agent`) runs only on a machine with logged-in CLIs. Cite it in the summary under group I.
1. Determine the version being audited (`dlnet/__init__.py`), create `qa/reports/<version>/`.
2. Prepare `QA_DATA` (real data, outside the repo) and `QA_WORK` (working directory outside the repo). Put the data list in the task assignment.
3. Start the 4 agents in parallel. If the `dlnet-*-auditor` agent type has not been loaded in the session (definition newly added), use a general-purpose agent and ask it to read and follow the corresponding definition file. The assignment states: version, `QA_DATA`, `QA_WORK/<agent name>`, report path, time limit.
4. When the reports arrive: read all 4, **re-verify** every "critical" finding by re-running the evidence command; a finding that cannot be reproduced is downgraded with the reason recorded.
5. Write `qa/reports/<version>/SUMMARY.md`: a scoring table for the whole checklist, the weak parts by severity, upgrade proposals with sources and effort, and a priority order.
6. Update `agent.md` §18 (roadmap) and record the audit milestone; report to the user in English.
7. A finding that is a real bug is fixed in a later milestone following the `audit-and-regression` skill (regression test first), not during the audit.
