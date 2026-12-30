---
name: run-on-real-data
description: Run DLNet on real data, then verify and report the results honestly.
triggers: experiment, dataset, budget, real data, run, report, Indian Pines, Pavia
---
# Run on real data

1. Install: `pip install -e ".[dev,design]"` (needs torch, scikit-learn; HSI needs scipy). The environment may have no GPU: keep the budget small (3 to 8 minutes) and say so in the report.
2. Put downloaded data outside the repo (scratchpad directory or `/tmp`), never commit raw data. Check that the size and statistics match the published ones before use (HSI: number of labeled pixels, number of classes). Discard empty or wrongly sized files.
3. Run `python -m dlnet design --data ... --budget 5m --topk 3 --out <directory outside the repo>`. For HSI run both modes `--split pixel` (as many papers do) and `--split disjoint` (honest, the default).
4. Read `leaderboard.md`, `profile.json`, `reference/results.json`. Compare val with test for each candidate: if the val top1 is not the test top1, record ranking noise.
5. Check the real time against the budget: the "Budget" section in `leaderboard.md` records seconds and epochs of each stage. When running several commands at once, set `--threads` so that the total number of threads is ≤ the number of CPUs (`agent.md` §9.2).
6. Report following the `evaluate-honestly` skill: state the deep model's number, the classical baseline's, the verdict, and the limitations. Do not generalize from one run.
7. If a new bug or limitation is found, record it in `agent.md` §9.
