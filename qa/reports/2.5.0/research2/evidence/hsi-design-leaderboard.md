# Leaderboard (classification, primary metric = accuracy, higher is better)

**Warnings**

- --split pixel with --patch 9: validation/test pixels sit inside the patches of training pixels, so scores are optimistic (spatial leakage). Use --split block for an honest estimate of performance on new areas.
- Only 23 of 159 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.

| rank | model | roles | group | epochs | runs | params | MFLOPs | MB | lr | wd | batch | val (mean+/-noise) | test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | top1_tucker_cnn2d | top1, most-stable | 0 | 30 | 3 | 34,310 | 5.0 | 10 | 0.001 | 0.0001 | 32 | 0.97826 +/- 0.00962 | acc 0.98156, bal 0.98202, kappa 0.97741 (+/- 0.00234) |
| 2 | top2_composed | most-different | 0 | 30 | 3 | 27,878 | 4.4 | 13 | 0.001 | 0.001 | 64 | 0.97681 +/- 0.00992 | acc 0.98789, bal 0.98737, kappa 0.98516 (+/- 0.00271) |
| 3 | top3_cnn2d | best-small | 0 | 30 | 3 | 19,718 | 2.9 | 9 | 0.003 | 0.0001 | 64 | 0.97391 +/- 0.01051 | acc 0.98048, bal 0.97996, kappa 0.97609 (+/- 0.0) |

Each number is a mean over `runs` (seeds); +/- is the larger of the std over those runs and the sampling error of the validation set (the only noise estimate when runs = 1). Models are ranked within the same `epochs` (more epochs first). Finalists were ranked on 1 split(s).

## Reference baselines (same split(s))

| model | val | test |
|---|---|---|
| svm_rbf_spectral | 1.0 | acc 1.0, bal 1.0, kappa 1.0 |
| random_forest_spectral | 1.0 | acc 1.0, bal 1.0, kappa 1.0 |
| svm_rbf_spectral_spatial | 1.0 | acc 1.0, bal 1.0, kappa 1.0 |
| random_forest_spectral_spatial | 0.99565 | acc 0.9962, bal 0.99639, kappa 0.99535 |

## Verdict

**No significant win over the best reference (svm_rbf_spectral).** Val margin -0.02174 vs noise 0.00962; test margin -0.01844 vs noise 0.00313. Consider the reference baseline first; the deep-learning candidates below are still valid to try.

## Objective: accuracy

Pareto front of (validation, parameters) among the ranked finalists:

| family | val | params | FLOPs |
|---|---|---|---|
| afno2d | 0.96957 | 18,022 | 2,819,328 |
| cnn2d | 0.97391 | 19,718 | 2,896,128 |
| composed | 0.97681 | 27,878 | 4,396,032 |
| tucker_cnn2d | 0.97826 | 34,310 | 4,962,816 |

## Zero-cost proxies (information only, nothing was pruned)

Spearman rank correlation with the validation score after 4 epochs (rung 1):

| proxy | Spearman | candidates |
|---|---|---|
| naswot | -0.311 | 8 |
| synflow | -0.095 | 8 |
| grad_norm | 0.976 | 8 |
| snip | 0.738 | 8 |
| zico | -0.048 | 8 |
| params | 0.416 | 23 |
| seed_prior | -0.229 | 23 |

Clearly better than the parameter count: ['grad_norm', 'snip'].

## Budget: 180s (seconds)

Wall clock 175.4 s, 2857.5 epochs trained, overrun -2.5%.

| stage | seconds | epochs |
|---|---|---|
| load | 0.9 | 0 |
| reference | 1.18 | 0 |
| generate | 19.71 | 0 |
| proxies | 18.24 | 0 |
| seed_selection | 0.0 | 0 |
| search | 39.12 | 624 |
| evolution | 25.38 | 548 |
| runs | 0.0 | 0 |
| hparams | 70.88 | 1685 |
| export | 0.0 | 0 |
