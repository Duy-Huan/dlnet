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
1. it beats the best validation baseline by a margin larger than the standard deviation across seeds, **and** the paired interval of the difference over the validation samples (`dlnet/paired.py`: both models on the same samples) is above 0, and
2. the paired interval of the difference on test is above 0 against **every** baseline (an intersection-union test: no correction for the number of baselines),
3. its test and validation numbers come from a split without leakage (an HSI pixel split with patches > 1 is not), and
4. it has at least two runs: with one run the +/- is only the validation sampling error, so the verdict reads "indicative, single seed" and no win is declared, and
5. every part has at least 10 independent units (`paired.MIN_UNITS`): samples that belong together (group, time block, spatial block, cube) are one unit.

Never compare a margin with `search.sampling_noise`: that is the error of ONE score. It hid real wins of paired models (BUG-329) and it is no test (one standard error). It stays as the +/- of a score and as the stand-in for runs without a per-sample record. The spread over seeds alone is no test either: it says nothing about other samples (BUG-330). A new data kind whose samples depend on each other writes `data["units"] = {"va": ids, "te": ids}`.

Otherwise: record "no win" and state clearly that the difference cannot be concluded either way.

## Reporting
- Each number is a single run unless stated otherwise. Record seed, budget, hardware.
- A small validation set (few blocks) makes the ranking noisy: see the `fix-ranking-noise` skill.
- See `agent.md` §12.2.
