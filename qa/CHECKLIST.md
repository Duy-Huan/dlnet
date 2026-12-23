# DLNet quality-audit checklist

Used by the audit agent team (`qa/README.md`). Each criterion has an **ID**, a **question**, a **how to measure** and a **pass threshold**. Each agent grades every criterion of its group as **PASS / PARTIAL / FAIL / NOT MEASURED**, with evidence: the command run, the measurement, the file and line of code. With no evidence, write "NOT MEASURED"; do not guess.

Measurement conventions:
- Use epoch budgets (`--budget Nep`) and `--threads 1` so results are reproducible and the agents do not compete for CPU.
- Every quality conclusion needs at least 2 datasets; every A/B comparison needs at least 2 seeds.
- The shared real data is in the directory recorded in `qa/README.md`.

## R. Reliability (can the results be trusted)

| ID | Question | How to measure | Pass threshold |
|---|---|---|---|
| R1 | Is there data leakage? | Read the `prepare` code of every plugin: normalization, PCA, imputation, HSI block splitting fit only on train; also check with an experiment, e.g. change the test labels and val must not change | No fit step uses val/test |
| R2 | Is the "beats the baseline" verdict rule correct? | Read `export.verdict`; build edge cases (wins on val but loses on test, difference within noise) | "Win" only when better by more than noise on val **and** better on test |
| R3 | Does the same command give the same result? | Run twice with `--budget Nep --seed S` (default threads: an epoch budget pins them to 1 on a CPU) | Identical leaderboard |
| R4 | Is the ranking stable across seeds? | Same data, `--seed 0/1/2`: compare top-1 and the top-3 set | Top-1 is in the top-3 of the other seeds in ≥ 2/3 of cases; record Kendall tau |
| R5 | Does val predict test? | Spearman(val_mean, test) over all finalists; test rank of the val top-1 | Spearman ≥ 0.5; the val top-1 is in the test top-3 |
| R6 | Does the short-budget ranking hold under full training? | Retrain the top-K with `train.py` (e.g. 30–60 epochs), compare the order with the leaderboard | Spearman ≥ 0.5; top-1 still in the top-2 |
| R7 | Is the budget respected? | Budget section of the leaderboard, measure real time | Seconds ≤ 1.1 × budget; epochs ≤ budget |
| R8 | Is bad input handled clearly? | NaN, constant columns, string labels, classes with only 1–2 samples, 1:50 imbalance, very small data, wrong shape, wrongly formatted file | Understandable error or correct handling; no obscure traceback, no hang |
| R9 | Does one failing candidate crash the whole run? | A candidate that produces NaN/inf loss or fails at run time (e.g. an extreme lr via `--extra-specs` or monkeypatch) | That candidate is dropped, the run still finishes |
| R10 | Does the exported package reproduce the numbers? | `train.py --epochs <number of epochs used>` against val in `config.yaml` | Deviation within ±2 seed standard deviations |
| R11 | Is the statistical reporting honest? | Number of seeds, std, indistinguishable group, warnings in the leaderboard | Every main number has a std and a number of runs |

## C. Cutting edge of the output networks

| ID | Question | How to measure | Pass threshold |
|---|---|---|---|
| C1 | Does the architecture zoo have the modern families of each domain? | Compare `doc/zoo.md`, `zoo/presets.py`, `zoo/families.py` with a sourced list of SOTA 2023–2026 for images, segmentation, sequences, tables, graphs, recommenders, HSI | Every domain has ≥ 1 family in the currently strong group, or a clear reason why not |
| C2 | Is the training recipe modern? | Read `core.Trainer`, `train_full`: augmentation, label smoothing, warmup, EMA, mixup/cutmix, stochastic depth, gradient clipping, scheduler | Has the standard components of a modern recipe for each domain, or states which are missing |
| C3 | Is DLNet's top-1 competitive? | On real data (MNIST/Fashion/CIFAR subset, tabular, HSI): compare top-1 with a strong classical baseline and with a hand-written standard network (e.g. small ResNet-18, standard MLP) **at the same number of epochs** | Top-1 ≥ the hand-written standard network at the same budget on ≥ 2/3 of the sets |
| C4 | Is the search algorithm up to date? | Compare SH, Hyperband, aging evolution, ZAP with BOHB, DEHB, ASHA, PriorBand, LLM-guided NAS, zero-shot NAS 2024+ | List the gaps, with sources |
| C5 | Does it use pretrained / foundation models? | Check fine-tuning from available weights (ImageNet, TabPFN, ...) | Yes, or the gap is stated explicitly |
| C6 | Is the output ready for modern deployment? | Mixed precision, `torch.compile`, ONNX/TorchScript, quantization, RepVGG fusion | List what is present and missing |

## F. Feasibility when a real user uses DLNet to propose designs

| ID | Question | How to measure | Pass threshold |
|---|---|---|---|
| F1 | Is installing from scratch easy? | Follow `doc/user-guide.md` §1 in a fresh venv; `python -m dlnet selfcheck` | Succeeds, no step outside the documentation needed |
| F2 | Does each problem type run following the instructions? | Run every command of `doc/user-guide.md` §4 on real or synthetic data | Every command runs, the result is as described |
| F3 | Does the documentation match the code? | Compare options, output file names, JSON keys in the documentation with real behaviour | No discrepancy |
| F4 | Do error messages point to a fix? | Trigger 10 common errors (wrong `--target`, wrong key, existing `--out` directory, ...) | ≥ 8/10 messages say clearly what to do |
| F5 | Is the output package immediately usable? | Run the package's tests, `train.py`, load the model in other code; check there is an inference (predict) path and weight save/load | Can train, save, load, predict without reading DLNet code |
| F6 | Does it run with real-scale data? | Measure time and RAM as size grows (e.g. 3k → 30k images, 100k table rows) | Does not exceed RAM; time grows near-linearly; limits are recorded in the documentation |
| F7 | Can the user understand the results? | Read `leaderboard.md` as a newcomer: is it enough to choose a model and know the next step? | Clear recommendation, columns can be explained |
| F8 | Does the AI integration (advisor, MCP) work? | MCP server via JSON-RPC; advisor with a fake `--advisor-cmd` | Runs correctly, errors are handled |

## A. Algorithms (faithful to the source, with measurable benefit)

| ID | Question | How to measure | Pass threshold |
|---|---|---|---|
| A1 | Is each algorithm faithful to its source? | Randomly cross-check ≥ 4 algorithms in `doc/algorithms.md` against the paper or the official code | No deviation, or the deviation is recorded |
| A2 | Is seed selection better than random? | `--seeds N` with `--seed-order data` versus `random`, same epoch budget, ≥ 2 sets × 2 seeds | The val of the top-1 is stably better than random (beyond noise) |
| A3 | Does Hyperband beat successive halving? | `--scheduler hyperband` versus `sh`, same epoch budget | Record the result; the default recommendation is based on the measurement |
| A4 | Does evolution add value? | `--evolve 0` versus `--evolve 2`, same budget | Record the result; evolution should win or not lose |
| A5 | Does hyperparameter estimation help? | Rate of accepted proposals and val improvement in `leaderboard.json` | Record the rate and the benefit |
| A6 | Does the zero-cost proxy predict? | Proxies section of the leaderboard on ≥ 3 sets | Record Spearman; compare with parameter count |
| A7 | Does the ZAP surrogate reproduce the published numbers? | `scripts/bench_surrogate.py` or a subset | Matches the numbers in `doc/algorithms.md` within noise |
| A8 | Does the optimization direction (`--objective`) give the right order? | `params`, `pareto` on real data: is the top-1 smaller while still within the allowed difference threshold | Matches the definition |
| A9 | Is the budget allocated efficiently? | Budget section: percentage of time not spent training, number of candidates trained for full rounds | Record the measurement; point out wasteful stages |

## I. Install and agent integration

| ID | Question | How to measure | Pass threshold |
|---|---|---|---|
| I1 | Does the RPM install, run and selfcheck? | `qa/run_scenarios.py --group INST` (INST-001, INST-002) | All PASS |
| I2 | Does removing the package leave nothing behind? | INST-003 | `/opt/dlnet` and `/usr/bin/dlnet` gone |
| I3 | Does `dlnet update --check` behave per contract? | UPD-001, UPD-002 | PASS, or SKIPPED until the feature is merged |
| I4 | Does `dlnet uninstall` remove the user files and keep the workspace? | UNI-001, UNI-002 | PASS, or SKIPPED until the feature is merged |
| I5 | Does MCP work over stdio and HTTP? | MCP-001, MCP-002, MCP-003 | All PASS |
| I6 | Does client registration write the real config files? | REG-001, REG-002, REG-003 | All PASS |
| I7 | Can a real agent CLI call a dlnet tool? | AGENT-001, AGENT-002, AGENT-003 with `--agent` | A `dlnet_*` call in the transcript and the expected workspace file; SKIPPED when the CLI is not logged in |
| I8 | Is every flow of the product in a scenario and run on the installed product? | `python qa/matrix/run_matrix.py` (see [`matrix/README.md`](matrix/README.md)); `tests/test_qa_matrix.py` proves the coverage | 0 FAIL; every SKIPPED and human item explained in the report |

## Summary

The coordinator (main agent) merges the agents' reports into `qa/reports/<version>/SUMMARY.md`:
1. A scoring table for the whole checklist.
2. The weak parts, ordered by severity (critical / important / nice to have).
3. Features and algorithms to upgrade, with reference sources and effort estimates.
4. Update the roadmap in `agent.md` §18.
