---
name: evaluate-honestly
description: Protocol for splitting data, reference baselines and the win/no-win verdict rule, so that no inflated results are reported.
triggers: split, leakage, reference, baseline, verdict, acceptance, overfit, selection bias
---
# Honest evaluation

Lessons from real runs: the two biggest errors are **data leakage** and **unfair reference baselines**.

## Splitting data
- Every fit step (scaler, PCA, preprocessing) uses the train set only.
- Data with spatial/temporal structure: split by block or by time, and drop samples whose window (patch, window) touches another split. An automated test checks this.
- Random split by pixel/sample is only a "literature" mode: report it with a warning that OA may be inflated.
- Report the number of dropped samples, and the classes absent from train or test.

## Reference baselines
- Must have the same information level as the deep model (a model that uses patches needs a baseline with spatial features).
- Tune the baseline's hyperparameters on validation (e.g. SVM's `C`).
- Tabular: logistic/ridge, RandomForest, HistGradientBoosting.

## Acceptance rule (conservative)
Top1 may be declared a "win" only when:
1. it beats the best validation baseline by a margin larger than max(standard deviation across seeds, sampling error `search.sampling_noise`, which follows from the class sizes for metrics that weigh the classes equally), and
2. it beats **every** baseline on test,
3. its test and validation numbers come from a split without leakage (an HSI pixel split with patches > 1 is not), and
4. it has at least two runs: with one run the +/- is only the validation sampling error, so the verdict reads "indicative, single seed" and no win is declared.

Otherwise: record "no win" and state clearly that the difference cannot be concluded either way.

## Reporting
- Each number is a single run unless stated otherwise. Record seed, budget, hardware.
- A small validation set (few blocks) makes the ranking noisy: see the `fix-ranking-noise` skill.
- See `agent.md` §12.2.
