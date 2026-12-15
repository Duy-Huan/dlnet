# Self-run: a real `design` on real data (2026-12-15, integration agent)

Command (dev container, branch `dlnet` at 82cc8da, CPU): `dlnet design --data bc.csv --target target --budget 2m --topk 3` on scikit-learn's breast cancer table (569 rows, 30 features, binary).

## Result

- Finished in 119 s for a 120 s budget (the budget is respected; the hyperparameter stage uses what is left before the deadline, so its 70 s share is by design, not an overrun).
- 71 candidates (presets, random zoo samples) -> three halving rungs (4, 12, 30 epochs) -> one evolution generation -> hyperparameter estimation -> Top-3 packages, `leaderboard.md/json`, `results.tex`, `baselines.ipynb`, per-package `report.md`, `architecture.svg`.
- Honest verdict: "No significant win over the best reference (logistic_regression)": val margin 0.0118 below noise 0.0187; test margin -0.0029. The report says to consider the baseline first.
- Zero-cost proxies were measured and reported as information only (Spearman between -0.27 and 0.31 against rung-1 validation), nothing was pruned on them: consistent with agent.md 16.1.

## What it shows about usability

- The end-to-end path works and the output is reproducible and self-describing (config, origin of each design, cost, hyperparameter provenance, noise-aware ranking).
- On this easy table the library finds nothing better than logistic regression, which is the correct answer; it does not show that the library can produce a better design on a problem where one exists. That is what the module-library work (v2.10.0, v2.6.0) and the design studies (v2.11.0) must demonstrate with measured evidence on data where deep models are expected to win.
- Not exercised here: dashboard, MCP, the installed bundle, image/HSI/time-series data (covered by the QA matrix, in progress).
