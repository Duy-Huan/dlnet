# Tabular Sample Classification

A tiny, self-contained runnable example that exercises the full DLNet notebook framework on
the built-in synthetic tabular dataset (`dlnet.samples`).

## What it covers

1. Load and visualize the synthetic 240-row tabular dataset.
2. Profile and build a leak-free 60/20/20 split checked by `dlnet.leakage`.
3. Evaluate classical baselines (Logistic Regression, Random Forest) across 3 seeds.
4. Design a new neural network with `dlnet design`.
5. Load the exported top-1 package as an additional benchmark row.
6. Run a multi-seed paired t-test with Holm correction via `dlnet.stats`.
7. Generate the results sentence from computed metrics and save `results.json`.
8. Cite the statistical references.

## Run

```bash
dlnet example open tabular/sample_classification --to ~/dlnet-projects/sample_classification
dlnet example check ~/dlnet-projects/sample_classification
dlnet example run ~/dlnet-projects/sample_classification
```
