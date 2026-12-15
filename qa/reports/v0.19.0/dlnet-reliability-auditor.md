# Reliability audit (R1–R11) — DLNet 0.19.0

## Environment and data

- A 4-CPU machine, **no GPU**, torch 2.15.0, Python 3.13. The machine is shared with 3 other audit agents (load average 4–8 during measurement), so every measurement in **seconds** is noisy because of CPU contention; measurements in **epochs** are not.
- Every `dlnet design` command uses `--threads 1 --no-cache` and an epoch budget (`--budget Nep`), except two R7 measurements in seconds mode.
- Real data (`$QA_DATA`): `fashion3k.npz`, `fashion14.npz`, `digits.npz`, `breast_cancer.csv`, `wine.csv`, `diabetes_reg.csv` (regression), `Indian_pines_corrected.mat` + `Indian_pines_gt.mat`. Bad data created for R8 (26 files).
- Working directory: `$QA_WORK/reliability/` (logs, leaderboards, scripts `analyze.py`, `analyze2.py`, `retrain.py`, `r1.py`, `r9.py`).
- Total time about 85 machine-minutes (plus waiting caused by CPU contention).

Common configuration of the multi-seed runs (to fit the machine's budget):
- tabular: `--budget 2000ep --topk 6 --per-family 2 --zoo 4 --evolve 0` (only this budget is enough to have a multi-seed stage, see R11);
- small images (`digits`, `fashion14`): `--budget 300ep --topk 6 --per-family 1 --zoo 4 --evolve 0`;
- `fashion3k`: one run with the default configuration at `--budget 150ep --topk 3` (took 1744 s, so no more seeds were run).

## Scoring table

| ID | Result | Evidence (command, measurement, file:line) |
|---|---|---|
| R1 | PARTIAL | The fit steps use train only: median imputation and normalization (`dlnet/core.py:76-83`), image/series normalization (`array_data.py:87-89`), HSI PCA and normalization on train pixels (`hsi_data.py:182-195`), classical baselines fit on train only (`reference.py:37`). Experiment `r1.py`: multiplying test features ×100 (tabular) or overwriting test images (fashion3k) leaves the train/val tensors **unchanged** (True/True). But **HSI defaults to `--split pixel`** (`plugins/hsi.py:110`): on Indian Pines, 99.6% of val pixels and 99.6% of test pixels (n = 1025 / 8198) lie inside the 9×9 window of a train pixel; changing the spectrum of a test pixel changes a train patch (True). With `--split block` it is 0.0%. The documentation recommends `block` (`doc/user-guide.md:66`) but the default is still `pixel` and the leaderboard gives no warning. |
| R2 | PARTIAL | `export.verdict` (`export.py:58-85`): a win when val beats the best baseline by more than noise **and** test beats **every** baseline. Edge cases (calling `verdict` directly): wins val but loses test → False (correct); val difference within noise → False (correct); loses to 1 baseline on test → False (correct). Gaps: (a) test only needs to be better by > 0, with no noise threshold: `test_margin=0.0001` → True; (b) regression with `val_std=0` (only 1 run, common, see R11) makes the noise 0: val better by 0.001 RMSE and test better by 0.001 → `beats_reference=True`; (c) no correction for the fact that the top-1 is the max over many candidates. |
| R3 | PASS | Two identical runs: `breast_cancer` 400ep, `diabetes_reg` 400ep, `digits` 300ep: `leaderboard.json` identical (dropping the `budget` key, which contains real time): True/True/True. |
| R4 | FAIL | Seeds 0/1/2 (the seed changes both the split and the candidate pool, so compare at the model **family** level). Top-1 is in the top-3 of **both** other seeds: breast_cancer 1/3, wine 3/3, diabetes_reg 0/3, digits 0/3, fashion14 0/3. Kendall tau over shared families (2–5 families): from −1.0 to 1.0, mostly ≤ 0.33. The ≥ 2/3 threshold is met on only 1/5 sets. |
| R5 | PARTIAL | Spearman(val_mean, test) over the finalists (top-k 5–6) and the test rank of the top-1: fashion14 ρ = 0.67/0.72/0.60, rank 1/1/2 (pass); digits ρ = 0.36/0.15/0.63, rank 2/2/2; breast_cancer ρ = −0.15/0.66/−0.07, rank 6/1/1; wine ρ = −0.30/−0.62/−0.02, rank 3/6/5; diabetes_reg ρ = 0.14/0.94/−0.09, rank 4/2/5; fashion3k (1 seed, top-3) ρ = 0.50, rank 2. Passes on the larger image sets, fails on the small tabular sets (val 34–113 samples). |
| R6 | FAIL | `retrain.py`: retrain each top-k package with its own `train.py`. fashion3k 30 epochs: Spearman(search val, retrained val) = −0.50; the top-1 ranks 3/3 by val, 2/3 by test. digits 60 ep: ρ = 0.00, top-1 rank 3 (val) / 2 (test). breast_cancer 60 ep: ρ = 0.02, rank 3/2. diabetes_reg 60 ep: ρ = 0.20, rank 5/5. wine 60 ep: ρ = −0.53, rank 2/4. No set reaches ρ ≥ 0.5; the top-1 is in the top-2 by test on 2/5 sets. |
| R7 | PARTIAL | Epochs: always ≤ budget (150ep → 144; 400ep → 372–398; 2000ep → ≤ 2000). Seconds: 20s → 20 s internal, 24.8 s whole process (×1.24 due to import); 60s → 59 s internal, 63.2 s whole process (×1.05). But the epoch budget **does not bound real time**: `fashion3k --budget 150ep` ran for **1744 s**; the hparams stage took 751 s for 24 epochs that were counted (search: 351 s / 64 ep), because the LR range test and gradient-noise-scale are treated as "free" in work mode (`hparams.py:190-197`); proxies took 63 s, also not counted. |
| R8 | PARTIAL | 26 cases. Handled correctly or a clear error (15): NaN in features (imputed), constant columns, string labels, NaN labels (rows dropped), classes with 1–2 samples, 1:50 (automatically switches to `balanced_accuracy`), 8 rows, images with NaN ("X contains NaN or infinite values; clean the data first"), X/y row-count mismatch, string image labels, images 1:50, images with a 1-sample class... A traceback or misleading message (10): `inf` in a CSV → sklearn traceback "Input X contains NaN" from `profile.py:20`; garbage CSV → `UnicodeDecodeError` (`core.py:31`); empty CSV → `EmptyDataError`; 4 rows → traceback `ValueError: too few samples` (`core.py:77`); 6 images → a similar traceback; images with 1 class → sklearn traceback "needs samples of at least 2 classes" (`reference.py:39`); a corrupted `.npz` → `BadZipFile` in `arrays.py:217` (`detect`); an `.npz` with 2-D X, 5-D X, keys other than X/y, or an `.npy` → routed to the **hsi** plugin and reports "cannot pick the cube/ground truth ... pass --cube-key", completely misleading. **Silently wrong** (1): a numeric column mixed with strings (`str_in_numeric.csv`) → `get_dummies` turns the signal column into 133 one-hot columns (`core.py:34`), test accuracy 0.54 instead of ~0.95, no warning. No case hangs. |
| R9 | FAIL | `r9.py` wraps one candidate family (`mlp`). (1) A candidate throws an exception during training → **the whole run crashes** (rc=1, `search.py:184` → `core.py:263`, no leaderboard). (2) A candidate produces NaN on a regression problem (diabetes_reg): val = NaN breaks the sort (`search.py:62`, `search.py:271`): the NaN candidate ranks **2nd** ("nan +/- nan"), and the top-1 (val −54.47) is **worse** than rank 3 (−52.12); when there is no failing candidate, the top-1 is −52.12. The log also wrongly reports "best val=-54.4674". (3) Classification: NaN logits → argmax = class 0, so it is only ranked low, not flagged. |
| R10 | PARTIAL | `train.py --epochs <epochs_used> --seed 0` versus `val_mean ± 2·val_std` in `config.yaml`: tabular 15/18 fall inside the interval (breast_cancer 5/6, diabetes_reg 5/6, wine 5/6); the 3 deviating cases are all **higher**, consistent with `train.py` using a cosine schedule and choosing the best checkpoint by val (`core.py:303-313`), unlike the search recipe (fixed LR, last epoch). digits: std = 0 (1 run) so the criterion cannot be applied; retrained val 0.977–0.994 versus 0.975–0.989. |
| R11 | FAIL | Every number has `n_runs` and std, but at commonly used budgets the multi-seed stage **does not run**: 300ep (digits, fashion14), 400ep (all 3 tabular sets), 150ep (fashion3k) → every finalist has `n_runs=1`, the leaderboard prints "+/- 0.0" and gives no warning. When std = 0, `assign_groups` (`search.py:331-341`) uses a threshold of 1e-9, so every 1-sample val difference becomes a **separate group** (digits: 0.98873 and 0.98592, differing by 1/355 images, in groups 0 and 1), i.e. it reports "distinguishable" exactly when there is no noise information. In addition the top-k mixes candidates trained for **different numbers of epochs** (fashion3k: top-1 and top-2 have 12 epochs, top-3 has 4 epochs), contrary to the principle recorded at `search.py:189`; `leaderboard.md` has no epoch column. Only at 1000–2000ep (tabular) does `n_runs=3` appear. |

## Findings

### Critical (wrong or misleading results, crashes, data loss)

1. **One failing candidate crashes the whole run, or makes the top-1 wrong (R9).** An exception in `Trainer.fit` is not caught in `run_search`/`run_hyperband`/`stage2`/`hparams.refine`, so the entire budget already spent is lost (`search.py:184`). A NaN val (regression) is not dropped: `sorted(key=-val)` with NaN gives an arbitrary order, so the NaN candidate lands in the top-2 and the top-1 is not the model with the best val (−54.47 versus −52.12). Evidence: `$QA_WORK/reliability/r9_nan_diabetes_reg/leaderboard.md`, `r9_raise_breast_cancer.log`.
2. **The leaderboard reports false precision at small budgets (R11).** With 150–400ep, every number is a single run but is printed as "+/- 0.0", and the `group` column splits every 1-sample difference into its own group. A user reading it this way will believe the ranking is certain, while R4/R6 show that the ranking is nearly noise.
3. **The ranking from a short budget does not hold under full training (R6) and is not stable across seeds (R4).** Spearman after retraining ranges from −0.53 to 0.20 on 5 sets; the top-1 across seeds is stable only on wine. Consequence: the leaderboard should only be read as a **set of good candidates**, not as an order. The documentation already says "adjacent ranks may swap" (`doc/user-guide.md:69`), but the real extent is much larger than that.
4. **The top-k mixes different numbers of epochs (R11, R6).** Generation 0 results (stopping at round 1, 4 epochs) are concatenated with evolution results (12 epochs) and then sorted together (`cli.py:355`, `hparams.refine`, `assign_groups`). On fashion3k, mobilenetv2 (4 ep) is directly compared with zoo_mbconv (12 ep).

### Important (clearly reduce quality or usability)

5. **HSI defaults to `--split pixel`, which causes spatial leakage (R1).** 99.6% of test pixels lie inside patches of train pixels on Indian Pines. The default needs to change to `block`, or a warning should be printed in the leaderboard.
6. **The epoch budget does not bound real time (R7).** The LR range test, gradient-noise-scale and proxies are not counted in the budget: `150ep` takes 29 minutes on fashion3k, with the hparams stage taking 43%.
7. **Bad input (R8).** 10/26 cases give a traceback or a misleading message (wrongly routed to HSI when an `.npz` has the wrong shape or keys). A numeric column mixed with strings is silently one-hot encoded, which ruins the model.
8. **The beats-baseline rule (R2)** has no noise threshold on test and treats noise = 0 when there is only 1 run (regression).

### Nice to have

9. `train.py` uses a different recipe from the search (cosine, best checkpoint by val), so the val in the package is always slightly optimistic (R10). It should also print the val at the last epoch, or state this clearly in `report.md`.
10. `train_full` would call `load_state_dict(None)` if val is NaN at every epoch (`core.py:309-313`) (inferred from the code, not run).
11. Accepting the estimated hparams (choosing the max of 2 configurations on the same val) makes `val_mean` optimistic (`hparams.py:248`).

## Upgrade proposals

| Proposal | Why (evidence) | Source (paper / reference code) | Effort S/M/L | Expected benefit |
|---|---|---|---|---|
| Wrap each `fit`/`evaluate` in try/except; a non-finite score → drop (−inf) and record it in a "failed" section of the leaderboard | R9: crash rc=1; NaN lands in the top-2 | Ray Tune, Optuna (`TrialState.FAIL`, prune on NaN) | S | A run is never lost; the top-1 is correct |
| Reserve part of the budget for stage 2 (≥ 3 seeds for the top-k), or warn clearly when `n_runs=1`; do not assign groups when std is unavailable (print "n/a" instead of "+/- 0.0") | R11: n_runs=1 at 150–400ep; false groups | Bouthillier et al. 2021 "Accounting for variance in ML benchmarks"; Dodge et al. 2019 | S–M | An honest leaderboard |
| Do not rank candidates with different numbers of epochs together; add an epoch column to `leaderboard.md`; train the finalists up to the same number of epochs | R11/finding 4 (fashion3k 12 versus 4 ep) | Li et al. 2018 (Hyperband: compare only at the same resource) | M | A comparable order |
| A final "confirmation" step: train the top-k with the full recipe (a few seeds) before the official ranking, or use learning-curve extrapolation | R6: ρ ≤ 0.2 | Domhan et al. 2015; Klein et al. 2017 (LC-Bayesian NN); ASHA (Li et al. 2020) | M | The top-1 holds up under long training |
| A statistical test for the verdict: paired bootstrap / McNemar on test, a minimum noise from the sample size, also for regression | R2 edge cases (b), (a) | Dietterich 1998; Bouthillier et al. 2021 | S | Avoids a "win" caused by noise |
| Default HSI to `--split block`, or warn when pixel is used | R1: 99.6% overlap | Nalepa et al. 2019 (IEEE GRSL, "Validating hyperspectral image segmentation") | S | HSI numbers are not inflated |
| Count the cost of the LR range test, GNS and proxies in the epoch budget (convert to equivalent epochs) | R7: 150ep → 1744 s | — | S | The epoch budget predicts real time |
| Validate input before routing: an `.npz` with X/y is not sent to HSI; `inf` → report like NaN; catch CSV/ZIP read errors; warn on an object column with many numeric values | R8: 10/26 cases | — | S | Understandable errors, no silent errors |

## Limits of this audit

- CPU only, no GPU. The machine suffered heavy CPU contention (load 4–8), so seconds (R7) are noisy; epochs are reproducible.
- To fit the budget, the multi-seed runs use a shrunken candidate pool (`--per-family 1–2 --zoo 4 --evolve 0`) and small image sets (digits 8×8, fashion14 14×14). `fashion3k` has only 1 seed (default configuration, 150ep). **cifar10_3k and HSI were not run through `design`**; HSI was checked only by the data-split experiment (R1).
- R4 compares at the model-family level, because `--seed` changes both the data split and each family's random configuration.
- R5/R6 are computed over the exported top-k (3–6 models), not over all finalists (the leaderboard does not store them), so the Spearman has large variance. R6 retrains 1 seed per package.
- R9 uses a monkeypatch (`r9.py`), because `--extra-specs` does not allow setting lr. The `train_full` case with NaN (item 10) is inferred from the code, not run.
- Some steps ran 2 of my processes in parallel (R8 and retrain at the same time as the image runs) to meet the time limit. This does not affect epochs or results, only seconds.
