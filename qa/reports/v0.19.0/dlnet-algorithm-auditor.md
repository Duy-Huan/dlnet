# Algorithm audit (group A1–A9) — DLNet 0.19.0

## Environment and data

- Machine: Linux, 4 CPUs, **no GPU**, shared with 3 other audit agents (load average 4–7 during measurement, so seconds are for reference only; every comparison uses an **epoch** budget).
- Every command: `--threads 1 --no-cache`, budget `--budget 150ep`, run sequentially.
- Real data (read-only): `mnist14` (2000 images 14×14), `fashion14` (2000 images 14×14), `digits` (1797 images 8×8); the existing meta-dataset `dlnet/data/meta_image.jsonl` (14 sets) for A7.
- Working directory: `$QA_WORK/algorithm/` (`runs/`, `scripts/`, `pilot/`, `bench_surrogate.json`, `hb_crash_mnist14_s0.log`).
- Total measured time about 70 minutes (04:01–05:07 UTC); 26 `design` runs completed (1 pilot, 20 A/B, 1 re-run of the hb arm, 4 default/objective runs), 1 crash (Hyperband), 1 run stopped midway (fashion14 seed 1, cut off because time ran out); 1 `bench_surrogate.py` run; 1 extra LODO variant.

**A/B experiment design (A2, A3, A4).** The base configuration `base` = `--seeds 16 --seed-order data --scheduler sh --evolve 0 --no-proxies`; each arm changes exactly one factor: `random` (`--seed-order random`), `hb` (`--scheduler hyperband`), `evo2` (`--evolve 2`). Paired by (dataset, `--seed`), because `--seed` also changes how the data is split. To get enough repetitions, the hyperparameter estimation stage was replaced by an identity function (the same for every arm) through `scripts/driver.py` in the working directory — the repo is not modified. That stage is measured separately in A5 with the default command. The `hb` arm needs an extra **error guard** in the driver (see finding N1); without the guard this arm crashes.

Reference noise: the val set of mnist14/fashion14 has 198 images (1 image = 0.005), digits about 355 images (1 image = 0.0028). Top-1 difference between seed 0 and seed 1 of `base`: mnist14 0.010 (val) / 0.012 (test); digits 0 / 0.008. Every top-1 in these runs has only **1 run** (`n_runs = 1`, std = 0), because the budget runs out before the multi-seed stage, so the noise level has to be taken from the seed pairs.

## Scoring table

| ID | Result | Evidence (command, measurement, file:line) |
|---|---|---|
| A1 | PARTIAL | Cross-checked 7 algorithms against the PDFs in `ref/` or the official code: Hyperband (Algorithm 1 and Table 1 in `ref/optimazeDL/hp_hyperband_1603.06560.pdf`), aging evolution (Algorithm 1 in `ref/02_regularized-evolution_1802.01548.pdf`), MnasNet reward (eq. 2, α = β = −0.07), NSGA-II crowding distance, gradient noise scale (McCandlish appendix A.1), ZiCo (`official_code/ZiCo/compute_zico.py`), NASWOT (`official_code/nas-without-training`). The formulas are correct in all 7; the deviations are all recorded in docstrings. 2 deviations remain **unrecorded**: (1) the LR range test takes lr_max = the **minimum** of the loss and then proposes lr_max/2 (`hparams.py:157-161`); Smith defines max_lr as the LR at which accuracy starts to drop (for SGD + CLR), while the commonly used fastai rule takes an LR about 10 times lower than the minimum. Applied as-is to AdamW this produces lr 0.013–0.056, 5–56 times the lr that was found (see A5). (2) `run_search` is not the SH of Jamieson & Talwalkar: round 30 instead of 36 = 4·3², and it always keeps at least `2·topk` = 6 candidates (`search.py:195`), so with 16 candidates round 2 eliminates no one |
| A2 | FAIL | `--seeds 16`, data versus random, 150ep, 5 pairs (mnist14 s0/s1, digits s0/s1, fashion14 s0). Val top-1 random − data = +0.0101, 0, −0.0028, −0.0028, −0.0025 (mean +0.0004, sd 0.0050); test 0, 0, 0, +0.0081, −0.0123 (mean −0.0008). The selector beats random in only 3/5 pairs on val (each time by less than 0.003, i.e. 1 val image) and 1/5 on test. No difference exceeds the noise (≈ 0.01) |
| A3 | PARTIAL (measurements exist; Hyperband **crashes**) | `--scheduler hyperband` crashes with `KeyError: 'val0'` at `search.py:305` (`hb_crash_mnist14_s0.log`). The QA error guard was triggered in **5/5** runs, meaning that without the guard all 5 crash. With the error guarded, hb − sh: val +0.0177, −0.0253, −0.1058, −0.0028, −0.0141 (mean −0.026, sd 0.042); test +0.0074, −0.0123, −0.0711, 0, 0 (mean −0.015). HB wins 1/5. Hyperband outputs only **1** model instead of 3 in every run. Recommendation: keep `sh` as the default |
| A4 | FAIL | `--evolve 2` versus 0, same 150ep, 5 pairs: val +0.0050, −0.0354, −0.0050, +0.0028, +0.0056; **test −0.0098, −0.0368, −0.0441, 0, −0.0027** (mean −0.0187, sd 0.018; wins on test **0/5**, beyond noise ≈ 0.01). The top-1 of the evo2 arm is always trained for only **4 epochs** (base arm: 12), because the 55/45 budget split means no round goes beyond round 1 (`cli.py:292`) |
| A5 | FAIL | 5 default runs (mnist14, fashion14, digits ×3): **0/15** proposals accepted; the proposal's val is always lower, sometimes far lower (0.957→0.922; 0.809→0.655; 0.778→0.458; 0.986→0.870). Proposed lr 0.013–0.056 against the found lr 0.001–0.003. This stage costs 39–50 % of real time (100.9/261 s; 191.3/381 s; 53.4/130 s) while taking only 24/144 epochs. The top-1 is never estimated (the budget runs out). The acceptance threshold `v − val > max(sd, val_std, 1e-9)` (`hparams.py:248`) becomes 1e-9 with only 1 seed, i.e. it does not account for noise |
| A6 | PASS (measured, bad result for the proxies) | Spearman with val at round 1 (n = 16), 3 sets: grad_norm 0.67 / 0.73 / 0.56; snip 0.70 / 0.73 / 0.59; **params 0.70 / 0.60 / 0.78**; naswot −0.17 / −0.11 / 0.05; synflow −0.05 / 0.06 / 0.12; zico −0.15 / −0.13 / −0.31; vote 0.14 / 0.27 / 0.20; **seed_prior −0.35 / −0.37 / −0.25** (order mnist14 / fashion14 / digits). Only grad_norm and snip are slightly above parameter count on fashion14, equal on mnist14, worse on digits. The hand-written prior is **negative** on all 3 sets |
| A7 | PASS | `scripts/bench_surrogate.py --store dlnet/data/meta_image.jsonl` (28 s): Borda +0.668 / 0.0607 / 4/14; ZAP +0.536 / 0.0608 / 3/14; ZAP without φ +0.687 / 0.0745 / 5/14; kNN +0.553 / 0.0963 / 9/14; prior +0.192 / 0.1037; params +0.329 / 0.1084; random 0 / 0.175. Matches `doc/algorithms.md` §3 to the 2nd digit. Note: the combination `design` actually uses (Borda of the prior and ZAP, `cli.py:262`, `surrogate.py:188-190`) is **not** measured in the bench; measured additionally (`scripts/lodo_design_combo.py`): Spearman +0.540, regret@1 0.048, hit@3 4/14, versus ZAP-Borda alone +0.659 / 0.051 / 2/14 |
| A8 | PASS (with a caveat) | digits 150ep: `--objective params --tolerance 0.01` → top-1 37 628 parameters, val 0.99155 = the best val (vgg has the same val but 103 466 parameters and ranks 3rd), matching the ε-constraint definition. `--objective pareto` → top-1 vgg (0.99155; 103 466) and top-2 res2net (0.8845; 2 043): both are boundary points with infinite crowding, correct for NSGA-II. Caveat: the Pareto front and the order mix models of 4 and 12 epochs (see N2) |
| A9 | FAIL (measurements recorded) | In 26 runs at 150ep: **0** candidates reach round 30 epochs; the maximum epochs of any top-1 is 12 (SH) or 36 (a single HB candidate). Default (evolve 1): the search stage only finishes round 1 (64 ep), then "time budget reached"; non-training time (load, reference, generate, proxies, seed) = 13–14 % of real time; hparams 39–50 % of real time and 17 % of epochs, 0 benefit. HB: bracket 2 spends 36 ep without any candidate reaching R = 36 ⇒ excluded from the final ranking (30 % of the search budget wasted). The base arm leaves 38/150 ep (25 %) unused because the driver skips hparams; in default mode this share goes into hparams |

## A/B experiment results

Top-1 (by val) of each run, `--budget 150ep --threads 1 --seeds 16 --no-proxies`, hparams skipped identically in every arm. "epoch" = the number of epochs the top-1 was actually trained for.

| set | seed | arm | top-1 | epoch | val | test | models exported |
|---|---|---|---|---|---|---|---|
| digits | 0 | base | cnn | 12 | 0.9944 | 1.0000 | 3 |
| digits | 0 | evo2 | zoo_regnet_block | 4 | 0.9972 | 1.0000 | 3 |
| digits | 0 | hb | vgg | 36 | 0.9916 | 1.0000 | 1 |
| digits | 0 | random | cnn | 12 | 0.9916 | 1.0000 | 3 |
| digits | 1 | base | vgg | 12 | 0.9944 | 0.9919 | 3 |
| digits | 1 | evo2 | zoo_conv_bn_act_pool | 4 | 1.0000 | 0.9891 | 3 |
| digits | 1 | hb | vgg | 36 | 0.9803 | 0.9919 | 1 |
| digits | 1 | random | cnn | 12 | 0.9916 | 1.0000 | 3 |
| fashion14 | 0 | base | mobilenetv2 | 12 | 0.8237 | 0.8407 | 3 |
| fashion14 | 0 | evo2 | zoo_conv_bn_act_pool | 4 | 0.8186 | 0.7966 | 3 |
| fashion14 | 0 | hb | allconv | 36 | 0.7179 | 0.7696 | 1 |
| fashion14 | 0 | random | mobilenetv2 | 12 | 0.8212 | 0.8284 | 3 |
| mnist14 | 0 | base | vgg | 12 | 0.9596 | 0.9583 | 3 |
| mnist14 | 0 | evo2 | vgg | 4 | 0.9647 | 0.9485 | 3 |
| mnist14 | 0 | hb | vgg | 36 | 0.9773 | 0.9657 | 1 |
| mnist14 | 0 | random | resnet | 12 | 0.9697 | 0.9583 | 3 |
| mnist14 | 1 | base | cnn | 12 | 0.9697 | 0.9706 | 3 |
| mnist14 | 1 | evo2 | allconv | 4 | 0.9343 | 0.9338 | 3 |
| mnist14 | 1 | hb | allconv | 36 | 0.9444 | 0.9583 | 1 |
| mnist14 | 1 | random | cnn | 12 | 0.9697 | 0.9706 | 3 |

Difference against `base` (same set, same seed), 5 pairs (mnist14 s0/s1, digits s0/s1, fashion14 s0):

| Arm − base | Δval mean (sd) | Δtest mean (sd) | wins val | wins test | Δtest per pair (mnist14 s0, s1, fashion14 s0, digits s0, s1) |
|---|---|---|---|---|---|
| random (A2) | +0.0004 (0.0050) | −0.0008 (0.0065) | 1/5 | 1/5 | 0; 0; −0.0123; 0; +0.0081 |
| hyperband (A3) | −0.0261 (0.0423) | −0.0152 (0.0286) | 1/5 | 1/5 | +0.0074; −0.0123; −0.0711; 0; 0 |
| evolve 2 (A4) | −0.0054 (0.0155) | **−0.0187 (0.0182)** | 3/5 | **0/5** | −0.0098; −0.0368; −0.0441; 0; −0.0027 |

Reference noise (base, seed 0 versus 1): mnist14 0.010 val / 0.012 test; digits 0 / 0.008. Only evolution loses on test consistently (0/5, mean −0.019 > noise ≈ 0.01); random and hyperband are within noise, except for one large hyperband loss on fashion14 (−0.106 val), because the single top-1 at 36 epochs is a poor allconv.


## Findings

### Critical

**N1. `--scheduler hyperband` crashes with an epoch budget (KeyError 'val0').** `run_hyperband` (`dlnet/search.py:275`) opens a new bracket when `clock.now() == deadline`, because the test is `>` and not `>=`. Then no candidate fits the budget (`clock.fits` is false), `finished` is empty, the round loop `break`s, and the log line `alive[0]['val0']` accesses a candidate that was never trained. If it did not crash, `done += full or alive[:1]` would also put an **untrained** candidate into the ranking. Reproduce: `python -m dlnet design --data mnist14.npz --budget 150ep --threads 1 --no-cache --no-proxies --seeds 16 --seed 0 --scheduler hyperband --evolve 0 --out X` (log: `hb_crash_mnist14_s0.log`). Seen in 5/5 runs (mnist14 s0/s1, digits s0/s1, fashion14 s0). The epoch budget is the recommended mode for reproducibility, so the `--scheduler hyperband` option is effectively unusable. Fix: try `>=`, and skip a bracket in which no candidate finished round 0.

**N2. The final ranking mixes models trained for different numbers of epochs.** The results of generation 0 (stopping at round 1 = 4 epochs) and of evolution (sometimes up to 12 epochs) are merged (`cli.py:355`) and then sorted by `val_mean` (`search.assign_groups`, `hparams.refine`). Example: in the default mnist14 run (`pilot/`): top-1 `zoo_vgg_stage` has `epochs_used` 12, top-2 `vgg` has 4. The Pareto front in A8 mixes them in the same way. This contradicts the principle recorded in the code ("never rank different epoch counts", `search.py:193`). Consequence: evolution benefits from being trained for longer, and the top-1 rank is skewed.

**N3. With 150ep, SH never goes beyond round 2.** Every top-1 is trained for only 4–12 epochs, and the top-1 always has only 1 run (std = 0), so the "group" and "most-stable" labels carry no meaning. Search budget = 0.8 × 150 = 120 ep (`cli.py:139`); when evolution is on, generation 0 gets only 55 % (`cli.py:292`), i.e. 66 ep, exactly enough for one 4-epoch round for 16 candidates.

### Important

**Q1. The seed selector is not better than random when measured end to end (A2).** On LODO, the hand-written prior itself has a Spearman of only +0.19, and in the real `design` it is **negative** (−0.25 to −0.37 on 3 sets). Even so, `seeds.select` still gives the prior a weight of 1.0, equal to the ZAP surrogate (`seeds.py:231-242`). The prior + ZAP combination has a lower LODO Spearman than ZAP alone (+0.54 versus +0.66). In addition, the "random" arm also keeps the resnet anchor and the cap of 2 candidates per family (`seeds.py:243-266`), and the log/leaderboard still records `rankers ['prior', 'zap_surrogate']` even though the order is random (misleading reporting).

**Q2. Hyperparameter estimation (A5) only costs, with no benefit.** lr = lr_max/2, where lr_max is the minimum of the loss when sweeping 80 batches (`hparams.py:157-161`), is too large for AdamW. The proposal loses every time; some proposals drop val by up to 0.11 (resnet, pilot). This stage takes 39–50 % of real time. The acceptance threshold does not account for noise when `n_seeds = 1`.

**Q3. Evolution (A4) adds no value at small budgets.** 2 generations × 8 children, each 4 epochs, with a population P ≈ 16, so the number of cycles C ≈ P. The "aging" effect of Real et al. needs C ≫ P. Evolution also takes 45 % of generation 0's budget, which makes generation 0 lose its 12-epoch round.

**Q4. SH keeps a minimum of `2·topk`** (`search.py:195`), so with a small group η is effectively 1 at round 2: it spends 12 epochs on all 6 candidates without eliminating anyone.

**Q5. Hyperband wastes unfinished brackets.** Only configurations that reach R = 36 epochs enter the final ranking (`search.py:306-308`), so bracket 2 (36 ep) is thrown away entirely, and with only 1 finalist only 1 model is exported (topk = 3). Example: digits s1 has a 12-epoch candidate reaching val 0.9915, but the HB top-1 (36 epochs) has only 0.9803.

### Nice to have

- Proxies (A6): naswot, synflow and zico do not predict (|ρ| ≤ 0.31, often negative); vote (0.14–0.27) is worse than parameter count. Keep the rule "measure only, do not eliminate".
- NASWOT hooks only `nn.ReLU`, so networks that use GELU/SiLU or a functional ReLU return None (n = 14/16 on mnist14). This is a limitation of the original code and should be recorded in `doc/algorithms.md`.
- MnasNet: the coefficient w = −0.07 is calibrated by the paper for **latency** (doubling latency ≈ +5 % accuracy). DLNet uses it for parameter count and FLOPs without recalibration; this should be stated explicitly, or re-measured on the meta-dataset.
- The gradient noise scale is measured in train mode with BatchNorm: gradients at batch 16 and batch 256 are subject to different BN statistics, so McCandlish's assumption (same G, variance ∝ 1/B) is skewed. It should be recorded as a deviation.

## Upgrade proposals

| Proposal | Why (evidence) | Source (paper / reference code) | Effort S/M/L | Expected benefit |
|---|---|---|---|---|
| Fix Hyperband: `>=` deadline, drop empty brackets, let unfinished brackets enter the ranking at the largest common round; add a test with an epoch budget | N1, Q5: crashes 5/5; only 1 model exported | Li et al. arXiv:1603.06560 Alg. 1 | S | `--scheduler hyperband` becomes usable |
| Replace synchronous SH/HB with **ASHA** (asynchronous promotion, no need for full brackets) | N3, Q4, Q5: small budgets never reach the upper round | Li et al., ASHA, arXiv:1810.05934 (PDF at `ref/optimazeDL/hp_asha_1810.05934.pdf`) | M | No wasted partial brackets; there is always a candidate at a high round |
| Final ranking only at the same number of epochs: resume the top-K to the same round before comparing, or compare at the common round | N2: top-1 at 12 ep compared with top-2 at 4 ep | the principle of SH (Jamieson & Talwalkar arXiv:1502.07943) | S | A fair ranking; the evaluation of evolution is no longer biased |
| Remove the hand-written prior from Borda (weight 0) or learn the weights on LODO; use ZAP-Borda + kNN | Q1: prior ρ negative on 3/3 sets; LODO combination 0.54 < 0.66 | ZAP arXiv:2206.08476; Feurer et al. AAAI 2015 | S | The seed selector at least does not lose to random |
| Replace the LR range test with the standard rule for Adam (lr ≈ minimum/10, or "steepest slope"), or drop the hparams stage when the budget is < ~500 ep; accept a proposal only when `n_seeds ≥ 2` | Q2: 0/15 accepted, 39–50 % of real time | Smith arXiv:1506.01186 §3.3; fastai `lr_find` (suggestion = min/10) | S | Gets back 40 % of real time for search |
| Replace the hyperparameter search with **BOHB** or **DEHB** combining architecture + lr/wd | A5 brings no benefit; HB/SH lack a model | Falkner et al. arXiv:1807.01774 (PDF in `ref/`); Awad et al. DEHB arXiv:2105.09821 | L | Learned hyperparameters instead of a one-step heuristic |
| Enable evolution only when the budget is enough for C ≫ P (e.g. ≥ 600 ep), or use directed mutation (REA + predictor) | Q3: test −0.019 mean, 0/5 wins | Real et al. arXiv:1802.01548 §Discussion; White et al. BANANAS arXiv:1910.11858 | M | Avoids losing the 12-epoch round at small budgets |

## Limits of this audit

- CPU only, no GPU; the machine is shared, so seconds are a noisy measurement (epochs are not).
- Each A/B comparison: mnist14 and digits × seed 0/1 (exactly the minimum threshold), plus fashion14 seed 0 (seed 1 of fashion14 did not run in time). cifar10gray_3k and breast_cancer were not run. The digits set is nearly saturated (val 0.98–1.0), with little ability to discriminate. With 4–5 pairs, only differences larger than about 0.01–0.015 can be detected; conclusions of "not better" mean "no benefit detected at a 150ep budget", **not** generalized to large budgets.
- A 150ep budget is very small compared with the round configuration (4/12/30) and Hyperband's R = 36; at large budgets (≥ 600ep) the A3/A4 results may differ. Not measured because of the time limit.
- A2–A4 ran with the hparams stage skipped (identically in every arm) and the Hyperband error guard in QA's driver; the repo code was not modified.
- A1 cross-checked 7 algorithms by reading the code against the PDF/original code, without re-running separate numerical tests.
