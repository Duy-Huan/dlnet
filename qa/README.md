# DLNet quality-audit agent team

A reusable audit framework: 4 independent agents grade DLNet against [`CHECKLIST.md`](CHECKLIST.md), each agent covering one group of criteria. A coordinating agent merges the results into a summary report and an upgrade roadmap. The results of each audit are in `qa/reports/<version>/`.

| Agent (defined in `.claude/agents/`) | Group | Main question |
|---|---|---|
| `dlnet-reliability-auditor` | R1–R11 | Can the leaderboard be trusted? (leakage, reproducibility, ranking stability, val vs test, short vs long) |
| `dlnet-sota-auditor` | C1–C6 | Are the output networks state of the art? (architecture, training recipe, versus a standard network at the same budget) |
| `dlnet-feasibility-auditor` | F1–F8 | Can a real user get from data to a usable model? |
| `dlnet-algorithm-auditor` | A1–A9 | Are the algorithms faithful to their sources and do they have a measurable benefit? |

## How to run

In Claude Code, in the repo directory:

1. Put real data in a directory (`QA_DATA`), e.g. image `.npz` sets (MNIST, Fashion-MNIST, a CIFAR subset), tabular CSVs, hyperspectral `.mat` images, and a working directory (`QA_WORK`) outside the repo.
2. Ask: *"Run the DLNet quality-audit team following qa/README.md, data in <QA_DATA>, working in <QA_WORK>"*. The coordinating agent starts the 4 agents above in parallel, each receiving these two paths and the version being audited.
3. Each agent writes `qa/reports/<version>/<agent name>.md`. The coordinating agent reads all 4 reports, re-verifies the critical findings (re-runs the evidence commands), then writes `SUMMARY.md` and updates `agent.md` §18.

Detailed procedure for the coordinating agent: skill [`skills/quality-audit`](../skills/quality-audit/SKILL.md).

Install and agent-integration scenarios (group I of the checklist) live in [`scenarios/`](scenarios/README.md) and are run by `python qa/run_scenarios.py`.

The QA matrix ([`matrix/`](matrix/README.md)) covers every user flow of the installed product, with a test that proves it, and is run by `python qa/matrix/run_matrix.py`; its reports are `qa/reports/<version>/matrix-<date>-<target>.md` (summary: `matrix-RESULTS.md`; browser screenshots: `ui-screenshots/`; researcher-journey evidence: `research2/`), bug write-ups `qa/reports/<version>/bugs/BUG-NNN.md`. The user journeys `J1`..`J9`, `J11` (first use, HSI lab, long train and resume, sweep and LaTeX, agent over MCP, update, uninstall and reinstall, project and git, MLflow, next to LeafGit) run through every entry point that can drive them (`J-<journey>-<entry>`; `python qa/matrix/run_matrix.py --dry-run --group J` lists them). Scenarios for features not built yet are marked `pending` (reported PENDING, see `matrix/README.md`); `--upgrade-from` runs the update path.

## Report template for each agent

```markdown
# Audit of <group> — DLNet <version>

## Environment and data
(machine, number of CPUs, GPU or not, datasets used, total time)

## Scoring table
| ID | Result (PASS / PARTIAL / FAIL / NOT MEASURED) | Evidence (command, measurement, file:line) |

## Findings
### Critical (wrong or misleading results, crashes, data loss)
### Important (clearly reduce quality or usability)
### Nice to have

## Upgrade proposals
| Proposal | Why (evidence) | Source (paper / reference code) | Effort S/M/L | Expected benefit |

## Limits of this audit
```

## Principles

- Audit agents **do not edit** DLNet code; fixes belong to later development milestones, based on the reports.
- Epoch budgets and `--threads 1` so that measurements are reproducible and the agents do not compete for CPU.
- No evidence, no conclusion. If the audit has not run on a GPU, state it explicitly.
