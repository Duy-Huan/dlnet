# Leaderboard (classification, primary metric = accuracy, higher is better)

**Warnings**

- The Top-K models have different numbers of runs ([2, 3]): compare their means with care.
- Only 14 of 124 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.

| rank | model | roles | group | epochs | runs | params | MFLOPs | MB | lr | wd | batch | val (mean+/-noise) | test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | top1_zoo_simam | top1, most-stable | 0 | 30 | 3 | 103,466 | 2.4 | 7 | 0.003 | 0.0001 | 32 | 0.98779 +/- 0.00583 | acc 0.99638, bal 0.9963, kappa 0.99597 (+/- 0.00128) |
| 2 | top2_zoo_conv_bn_act_pool | most-different | 0 | 30 | 2 | 112,746 | 3.6 | 8 | 0.003 | 0.0001 | 32 | 0.98732 +/- 0.00594 | acc 0.99457, bal 0.99448, kappa 0.99396 (+/- 0.00272) |

Each number is a mean over `runs` (seeds); +/- is the larger of the std over those runs and the sampling error of the validation set (the only noise estimate when runs = 1). Models are ranked within the same `epochs` (more epochs first). Finalists were ranked on 1 split(s).

The Top-K models have different numbers of runs: [3, 2] (a run that failed is not counted; see `failed_runs` in leaderboard.json).

## Reference baselines (same split(s))

| model | val | test |
|---|---|---|
| random_forest | 0.96901 | acc 0.97283, bal 0.97267, kappa 0.96981 |
| hist_gradient_boosting | 0.96901 | acc 0.96467, bal 0.96441, kappa 0.96075 |
| logistic_regression | 0.96338 | acc 0.98098, bal 0.98093, kappa 0.97886 |

## Verdict

top1 beats the best reference (random_forest): val margin 0.01878 (> noise 0.00583) and test margin 0.0154 (> noise 0.00519).

## Objective: accuracy

Pareto front of (validation, parameters) among the ranked finalists:

| family | val | params | FLOPs |
|---|---|---|---|
| zoo_bottleneck | 0.9831 | 72,762 | 3,887,616 |
| zoo_simam | 0.98779 | 103,466 | 2,398,720 |

## Zero-cost proxies (information only, nothing was pruned)

Spearman rank correlation with the validation score after 4 epochs (rung 1):

| proxy | Spearman | candidates |
|---|---|---|
| naswot | 0.223 | 13 |
| synflow | 0.214 | 12 |
| grad_norm | 0.29 | 14 |
| snip | 0.255 | 14 |
| zico | -0.048 | 14 |
| params | 0.497 | 14 |
| vote | 0.378 | 14 |
| seed_prior | -0.356 | 14 |

Clearly better than the parameter count: none.

## Budget: 400ep (training epochs)

Wall clock 107.4 s, 394.0 epochs trained, overrun -1.5%.

| stage | seconds | epochs |
|---|---|---|
| load | 1.08 | 0 |
| reference | 1.54 | 0 |
| generate | 8.93 | 0 |
| proxies | 10.28 | 0 |
| seed_selection | 0.71 | 0 |
| search | 50.13 | 168 |
| evolution | 23.33 | 136 |
| runs | 11.37 | 90 |
| hparams | 0.0 | 0 |
| export | 0.0 | 0 |
