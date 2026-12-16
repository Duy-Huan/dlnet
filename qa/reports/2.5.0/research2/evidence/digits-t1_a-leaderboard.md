# Leaderboard (classification, primary metric = accuracy, higher is better)

**Warnings**

- Some models were trained only once: their +/- is the sampling error of the validation set, not run-to-run noise. A larger --budget repeats the finalists.
- The Top-K models have different numbers of runs ([1, 3]): compare their means with care.
- Only 14 of 124 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.

| rank | model | roles | group | epochs | runs | params | MFLOPs | MB | lr | wd | batch | val (mean+/-noise) | test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | top1_zoo_simam | top1 | 0 | 30 | 3 | 103,466 | 2.4 | 7 | 0.003 | 0.0001 | 32 | 0.99155 +/- 0.00528 | acc 0.99638, bal 0.9963, kappa 0.99597 (+/- 0.00128) |
| 2 | top2_zoo_basic_block | most-different | 0 | 30 | 1 | 174,970 | 3.3 | 16 | 0.001 | 0.01 | 64 | 0.99155 +/- 0.00528 | acc 0.98913, bal 0.98896, kappa 0.98792 (+/- 0.0) |

Each number is a mean over `runs` (seeds); +/- is the larger of the std over those runs and the sampling error of the validation set (the only noise estimate when runs = 1). Models are ranked within the same `epochs` (more epochs first). Finalists were ranked on 1 split(s).

The Top-K models have different numbers of runs: [3, 1] (a run that failed is not counted; see `failed_runs` in leaderboard.json).

## Reference baselines (same split(s))

| model | val | test |
|---|---|---|
| random_forest | 0.96901 | acc 0.97283, bal 0.97267, kappa 0.96981 |
| hist_gradient_boosting | 0.96901 | acc 0.96467, bal 0.96441, kappa 0.96075 |
| logistic_regression | 0.96338 | acc 0.98098, bal 0.98093, kappa 0.97886 |

## Verdict

top1 beats the best reference (random_forest): val margin 0.02254 (> noise 0.00528) and test margin 0.0154 (> noise 0.00519).

## Objective: accuracy

Pareto front of (validation, parameters) among the ranked finalists:

| family | val | params | FLOPs |
|---|---|---|---|
| densenet | 0.97465 | 70,330 | 1,497,600 |
| zoo_bottleneck_pconv_block | 0.98732 | 90,298 | 6,115,840 |
| zoo_simam | 0.99155 | 103,466 | 2,398,720 |

## Zero-cost proxies (information only, nothing was pruned)

Spearman rank correlation with the validation score after 4 epochs (rung 1):

| proxy | Spearman | candidates |
|---|---|---|
| naswot | 0.163 | 13 |
| synflow | 0.245 | 12 |
| grad_norm | 0.176 | 14 |
| snip | 0.13 | 14 |
| zico | 0.022 | 14 |
| params | 0.497 | 14 |
| vote | 0.392 | 14 |
| seed_prior | -0.359 | 14 |

Clearly better than the parameter count: none.

## Budget: 400ep (training epochs)

Wall clock 170.6 s, 394.0 epochs trained, overrun -1.5%.

| stage | seconds | epochs |
|---|---|---|
| load | 0.89 | 0 |
| reference | 1.65 | 0 |
| generate | 9.07 | 0 |
| proxies | 13.49 | 0 |
| seed_selection | 0.77 | 0 |
| search | 75.97 | 168 |
| evolution | 42.47 | 136 |
| runs | 26.24 | 90 |
| hparams | 0.0 | 0 |
| export | 0.0 | 0 |
