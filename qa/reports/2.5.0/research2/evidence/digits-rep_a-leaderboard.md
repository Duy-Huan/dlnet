# Leaderboard (classification, primary metric = accuracy, higher is better)

**Warnings**

- top1 was trained only 4 epochs: its rank is a rough early estimate. Increase --budget, or reduce --zoo / --per-family.
- Only 1 of 124 candidates could be trained within the budget; raise --budget, or lower --zoo / --per-family, or use --seeds N.
- Only 1 of the 2 requested models could be exported (too few trained candidates).

| rank | model | roles | group | epochs | runs | params | MFLOPs | MB | lr | wd | batch | val (mean+/-noise) | test |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | top1_zoo_dw_sep_global_filter_res2net_block | top1 | 0 | 4 | 3 | 98,802 | 1.0 | 7 | 0.001 | 0.0001 | 64 | 0.18122 +/- 0.08113 | acc 0.18931, bal 0.19099, kappa 0.10029 (+/- 0.08195) |

Each number is a mean over `runs` (seeds); +/- is the larger of the std over those runs and the sampling error of the validation set (the only noise estimate when runs = 1). Models are ranked within the same `epochs` (more epochs first). Finalists were ranked on 1 split(s).

## Reference baselines (same split(s))

| model | val | test |
|---|---|---|
| random_forest | 0.96901 | acc 0.97283, bal 0.97267, kappa 0.96981 |
| hist_gradient_boosting | 0.96901 | acc 0.96467, bal 0.96441, kappa 0.96075 |
| logistic_regression | 0.96338 | acc 0.98098, bal 0.98093, kappa 0.97886 |

## Verdict

**No significant win over the best reference (random_forest).** Val margin -0.78779 vs noise 0.08113; test margin -0.79167 vs noise 0.02042. Consider the reference baseline first; the deep-learning candidates below are still valid to try.

## Objective: accuracy

Pareto front of (validation, parameters) among the ranked finalists:

| family | val | params | FLOPs |
|---|---|---|---|
| zoo_dw_sep_global_filter_res2net_block | 0.18122 | 98,802 | 1,035,168 |

## Budget: 25ep (training epochs)

Wall clock 30.8 s, 12.0 epochs trained, overrun -52.0%.

| stage | seconds | epochs |
|---|---|---|
| load | 1.94 | 0 |
| reference | 2.12 | 0 |
| generate | 9.66 | 0 |
| proxies | 12.79 | 0 |
| seed_selection | 0.8 | 0 |
| search | 2.69 | 8 |
| evolution | 0.0 | 0 |
| runs | 0.75 | 4 |
| hparams | 0.0 | 0 |
| export | 0.0 | 0 |
