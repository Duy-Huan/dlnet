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

**After a release** the whole QA of the installed product is one command, `python qa/release_qa.py --level quick|standard|full` ([`PROCESS.md`](PROCESS.md), skill `release-qa`): `dlnet update` in the Toolbx, the checklist matrix ([`checklist.md`](checklist.md)), the matrix (`--target installed`), regression, stress, GPU and a real agent, then `qa/reports/<version>/results.json` and a `summary.md` with the *stable* verdict ([`results.py`](results.py)). [`guard.py`](guard.py) keeps it from changing the owner's machine. Also here: [`regression.md`](regression.md) (every bug, its test and its black-box check, from `regression_gen.py`; `regression_prove.py` proves a check red then green on release rpms) and `compare.py` (`python qa/compare.py 2.12.0 2.15.0`: rows that got worse between two versions).

Install and agent-integration scenarios (group I of the checklist) live in [`scenarios/`](scenarios/README.md) and are run by `python qa/run_scenarios.py`.

The QA matrix ([`matrix/`](matrix/README.md)) covers every user flow of the installed product, with a test that proves it, and is run by `python qa/matrix/run_matrix.py`; its reports are `qa/reports/<version>/matrix-<date>-<target>.md` (summary: `matrix-RESULTS.md`; browser screenshots: `ui-screenshots/`; researcher-journey evidence: `research2/`), bug write-ups `qa/reports/<version>/bugs/BUG-NNN.md`. The user journeys `J1`..`J9`, `J11` (first use, HSI lab, long train and resume, sweep and LaTeX, agent over MCP, update, uninstall and reinstall, project and git, MLflow, next to LeafGit) run through every entry point that can drive them (`J-<journey>-<entry>`; `python qa/matrix/run_matrix.py --dry-run --group J` lists them). Scenarios for features not built yet are marked `pending` (reported PENDING, see `matrix/README.md`); `--upgrade-from` runs the update path.

The stress rows ([`stress/`](stress/run_stress.py)) push the installed product (the release rpm in a clean Fedora container, one throwaway container per row, ports 8780 dashboard / 8781 MCP) until something gives. Run `python qa/stress/run_stress.py --version X.Y.Z [--select S3,S6] [--dry-run] [--gpu] [--soak]` (`--gpu` enables S10, `--soak` the 6 h S15); the report is `qa/reports/<version>/stress.md` and the failure logs `stress-logs/`.

| Row | What it does | Limits (`stress/thresholds.yaml`) |
|---|---|---|
| S1 | 8 designs + 8 trials submitted over MCP HTTP while the dashboard is polled | no lost or failed job, queue order kept, no corrupt `metrics.jsonl`, no dashboard error |
| S2 `long` | the dashboard polled by 3 tabs for 2 h (`--duration` shortens) | resident memory growth < 10 %, p95 API latency < 300 ms |
| S3 | 200 concurrent read-only MCP calls, every 4th with a wrong token | 0 5xx, 0 transport errors, every wrong token rejected |
| S4 | tabular 1M rows and HSI 512x512x200 under `--memory 8g` | finishes or a clear `E-...` error, no traceback or kill |
| S5 | 20 random SIGKILLs of a trial, resumed each time | every trial ends `succeeded`, `metrics.jsonl` whole and in order |
| S6 | a design on a 48 MB tmpfs that fills mid-run, then a read-only workspace | clear message, no traceback, the old run byte-identical |
| S7 | update chain N-2 -> N-1 -> N (`--update-via dnf` or `dlnet` for the last step) | the workspace opens after every step |
| S8 `long` | 2 h design budget on an HSI scene | regular progress, memory growth < 25 %, verdict follows the rule |

A key of `thresholds.yaml` ending in `_max` / `_min` is a limit on the metric of the same name that the row prints (`METRIC name=value`); the other keys are parameters of the row. `--duration S` shortens S2 and the S8 budget, `--memory` overrides the container limit of S4, `--long` also runs S2 and S8 (before a version is marked stable), `--select` takes row ids. Only the `container` target exists, never the Toolbx `ai-agents`. The rows are `stress/support/stress_rows.py` (run with `dlnet run-script` inside the container); S7 is driven from outside because an rpm upgrade replaces the Python a row would run on. A product bug found by a row is root-caused like a matrix failure: `qa/reports/<version>/bugs/BUG-NNN.md`, a regression test and a fix. The unit tests are `tests/test_qa_stress.py` (no podman).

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
