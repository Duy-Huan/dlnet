# Algorithms in DLNet

Each section: which algorithm, the source (paper / official code), where it lives in the code, what has or has not been checked against the source, and measurements if any. PDFs are in `ref/` (index in `ref/README.md`, `ref/optimazeDL/README.md`). Full measurements: `agent.md` §12, §16.

## 1. Search and training schedule

| Algorithm | Source | Code | Notes |
|---|---|---|---|
| Successive halving (default) | Jamieson & Talwalkar, arXiv:1502.07943 | `search.run_search` | rungs of 4 / 12 / 30 epochs, η = 3, keeps at least 2 × Top-K (DLNet, differs from the paper); **each rung gets an equal share of the budget**, any remainder carries over to the next rung (Algorithm 1 of the paper, since v0.21); only candidates with the same number of epochs are compared, including in the final ranking (`equalize`, `final_order`, since v0.20); seconds budget: a candidate not yet trained is priced with one real measured step (`Trainer.probe_epoch_seconds`, v1.0), not by FLOPs |
| Hyperband (`--scheduler hyperband`) | Li et al., arXiv:1603.06560, Algorithm 1 | `search.hyperband_brackets`, `run_hyperband` | R = 36 epochs, unit of 4 epochs, η = 3; Table 1 of the paper deviates from Algorithm 1 at s = 1..3, DLNet follows Algorithm 1 (with a test); `--rungs` does not apply, evolved candidates train for 4 / 12 / 36 epochs too |
| Per-round ranking (`--rung-score val\|tse\|val+tse`, `--rungs`, v1.5) | TSE: Ru et al., NeurIPS 2021, arXiv:2006.04492, original code rubinxin/TSE@5f55142 | `search._ranked`, `search.tse`, `core.Trainer.epoch_losses` | TSE = sum of the mean training loss of each epoch (lower is better); `val+tse` = sum of the Borda scores of the two rankings, ties broken by val. Default `val`. Measured (`qa/reports/v1.5.0/`): after 1 epoch TSE correlates with the epoch-6 score better than val (Spearman 0.60 vs 0.44), but val keeps the top part better (regret when keeping 1/3: 0.0029 vs 0.0046 at epoch 2); end to end at 150 epochs on 3 image sets, `val` and `val+tse` give the same top-1. No measurable benefit, so the default is unchanged |
| Aging (regularized) evolution | Real et al., arXiv:1802.01548, Algorithm 1 | `zoo/space.tournament`, `aging_children`, the `[evolve]` loop in `design_run.py` | tournament of size S sampled with replacement, child added on the right, oldest removed; runs in batches; DLNet adds crossover with probability 0.3; since v0.21 it runs a single generation only when the remaining search budget is enough to train every child to 12 epochs (measured: at 150 epochs evolution lost on test in 5/5 pairs) |
| Multi-seed, multi-split stage | DLNet | `search.stage2`, `eval_runs`, `more_runs` | the standard deviation includes the noise from how the data is split when `--cv-splits` > 1; since v0.21 the remaining budget is used to rerun the best models (up to 3 runs) |
| Models on different splits | Population marginal means: Searle, Speed & Milliken, The American Statistician 34(4), 1980 | `search.same_split_scores`, `final_order` | only when the budget let some finalists run on fewer splits: the additive model score = model + split is fitted by least squares over the runs, and the order and the groups use the mean of each model over all splits (`val_adjusted`), since v2.19. Equal splits, or splits that no model links: the plain means |
| References on the splits of top-1 | DLNet | `export.reference_on`, `mean_reference` | the verdict averages each classical reference over the splits top-1 ran on (`reference_splits` when it is not all of them), since v2.19 |

## 2. Optimization objectives (`--objective`)

| Objective | Source | Formula |
|---|---|---|
| `params`, `flops` | ε-constraint method (written from memory) | the smallest among models with score ≥ best score − window. Window = `tolerance` for scores in [0, 1] (accuracy, balanced accuracy, mIoU, kappa); `tolerance × |best score|` for unbounded scores (−RMSE in target units, PSNR in dB), so 0.01 means "within 1 % of the best RMSE" whatever the scale of the target |
| `balanced` | MnasNet, Tan et al., arXiv:1807.11626, equation 2 | `ACC × (COST / T)^w`, w = −0.07 (the paper's soft constraint); scores outside [0, 1] are min-max normalized |
| `pareto` | NSGA-II (Deb et al. 2002, written from memory); LEMONADE arXiv:1804.09081 | non-dominated sorting, then crowding distance within each front |

**Splits and the test set.** The default split is 60/20/20 (train/validation/test). With `--cv-splits K` the extra splits share the fold-0 test set: only the train and validation rows are re-split (seed + i), so no test row is ever a row that architecture, hyperparameters or epochs were selected on (before, fold i had its own test set, about 80 % of which sat in fold 0's train/validation rows). Plugins with their own splitter (`hsi --split block`, super-resolution; the other `hsi` splits share it since v2.20.0) cannot share the test set yet: with `--cv-splits` > 1 their test numbers are flagged `test_optimistic` and `beats_reference` is false. The run cache key contains the recipe, AMP and device, so changing `--recipe`, `--amp` or `--device` never returns scores of an earlier run; since v2.19.2 it also covers the inputs and targets of all three parts, so changed test rows are scored again. On an epoch budget a run reused from an earlier command counts its epochs once: it saves the time, but the later stages get the same budget as the first time.

**The disjoint split of `hsi`** (`hsi_data.make_split`, v2.20.0). Two patches of side p = 2r + 1 share no pixel when the Chebyshev distance of their centres is at least p (d >= 2r + 1, Faghih et al., arXiv:2609.01786). That is the only rule taken from a paper; how the pixels are placed is DLNet's own heuristic:

1. The smallest class chooses first. It places 2, 3 or 6 compact groups (a start pixel and its nearest pixels of the class) at least p apart; the best of 48 random placements (192 for a class of up to 300 pixels) keeps the groups near the wanted size and leaves the most test pixels. All its pixels that are p or more away from every group are test.
2. The next classes do the same with the pixels that are left. A class that could be split alone, but not next to the others, moves to the front and the placement starts again. A class that has no room even alone is reported.
3. Each class gives its share of groups to validation. The choice is random, then improved class by class so that few training pixels lie near validation pixels of another class; those that do are left out.

The extra splits of a design repeat only step 3, so the test pixels never change. `data["units"]` numbers the connected region of every validation and test pixel, cut into parts of about 2p (at least 16) pixels: neighbours are not independent samples. Time on one CPU core: 1 to 2 s for Pavia University, under 1 s for Salinas (table: `qa/reports/2.20.0/hsi-splits.md`).

**Sampling noise** (`search.sampling_noise`). The ± of a model is never smaller than the standard error of one score on the validation part, and it is the threshold of a comparison only where no per-sample record exists (section 14). `p` is the score, `n` the number of samples, `n_c` the number of samples of class c, K the number of classes:

| Metric | Standard error | Source |
|---|---|---|
| accuracy, mIoU, kappa | √(p(1−p)/n) | binomial (an approximation for mIoU and kappa) |
| balanced accuracy | √(p(1−p) Σ 1/n_c) / K | mean of K independent binomial recalls; equals the accuracy formula for equal classes |
| AUROC | √((p(1−p) + (n₊−1)(Q₁−p²) + (n₋−1)(Q₂−p²)) / (n₊n₋)), Q₁ = p/(2−p), Q₂ = 2p²/(1+p) | Hanley and McNeil, Radiology 143(1), 1982 |
| average precision | √(p(1−p)/n₊) | binomial interval of Boyd, Eng and Page, ECML PKDD 2013 |
| macro F1 (several labels) | √(Σ F(1−F)(2−F)/(2 n_c)) / K | Takahashi et al., Applied Intelligence 52, 2022, diagonal terms, with as many false positives as false negatives |
| RMSE, MSE | RMSE/√(2n), MSE·√(2/n) | normal errors, delta method |

Before v2.19.2 the four metrics that weigh the classes equally used the accuracy formula. **Verdicts on unbalanced data are therefore stricter now**: with a rare class the ± is larger, more models share a group and a small lead is not a win. Plain accuracy is unchanged. Only the mean score is known, so it stands for the score of every class.

The same function `objectives.order` is used between rungs, in the tournament, and when ranking Top-K. Closed-answer test: `tests/test_objectives.py`.

## 3. Seed selection and learning from earlier runs

| Component | Source | Code |
|---|---|---|
| Image data card (power spectrum, correlation length, edge density, position dependence, channel correlation, 1-NN, random convolution probe) | natural image statistics (Field 1987; van der Schaaf & van Hateren 1996), classification complexity (Ho & Basu 2002), random convolutional features (Jarrett 2009, Saxe 2011); all written from memory | `datacard.py` |
| Rules from features → architecture traits, context (`--context`) | DLNet heuristics, each rule prints its reason | `seeds.trait_weights`, `CONTEXT`, `OP_TRAITS` |
| Rank aggregation | Weighted Borda count | `seeds.borda`; since v0.21 the hand-written prior has weight 0 when a surrogate exists and there is no `--context` (measured: the prior's Spearman is negative on 3 image sets, and the prior makes Borda worse: +0.54 vs +0.66) |
| k nearest datasets vote on the family order | Feurer et al. AAAI 2015 (written from memory) | `meta.recommend` |
| Greedy portfolio | Auto-sklearn 2.0, arXiv:2007.04074, Algorithm 1 | `meta.portfolio` |
| Majority vote of proxies | Abdelfattah et al., arXiv:2101.08134 §4 (synflow, jacob_cov → naswot, snip) | `seeds.proxy_vote` (read as pairwise comparisons, not checked against the code) |
| **Zero-shot ZAP surrogate** | Öztürk et al., ICML 2022, arXiv:2206.08476, §3.2, equations 3–4: `f(x, φ)` learned with the pairwise ranking loss `−log σ(f_j − f_k)` on a meta-dataset | `surrogate.py`; `x` = architecture traits + log params + log FLOPs + number of modules, `φ` = data card; 2×32 MLP, 3 members (the paper's network size is not copied) |
| Built-in meta-dataset | `scripts/build_meta.py` on 14 image sets (CIFAR-10, grayscale CIFAR-10, CIFAR cat/dog, CIFAR-100 20 classes, flowers 5 classes, MNIST/Fashion in several sizes, colored MNIST, digits, 2 synthetic sets), 24 random architectures per set, 4 epochs | `dlnet/data/meta_image.jsonl` (disable with `--no-builtin-meta`) |

**Leave-one-dataset-out measurement** (`scripts/bench_surrogate.py`, 14 sets × 24 architectures): learn on 13 sets, rank the remaining one.

| Ranker | Mean Spearman | Mean regret@1 | best in top-3 |
|---|---|---|---|
| Borda(ZAP, ZAP without φ, kNN) | +0.67 | **0.061** | 4/14 |
| ZAP (with data card) | +0.54 | **0.061** | 3/14 |
| ZAP without data card | **+0.69** | 0.075 | 5/14 |
| kNN by family | +0.55 | 0.096 | **9/14** |
| prior (hand rules) | +0.19 | 0.104 | 3/14 |
| parameter count | +0.33 | 0.108 | 8/14 |
| random | 0 | 0.175 | 1.8/14 |

Conclusion: learning from earlier runs is clearly better than hand rules and parameter count; but with 14 sets, adding the data card does **not** yet improve Spearman (it only lowers regret@1). `design` uses the Borda of ZAP with and without the data card for the seed order.

**Older prior measurements** (`scripts/bench_prior.py`, 20 random candidates, 4 epochs, MNIST/Fashion-MNIST subsets of 3000 images and two synthetic sets): the data-card prior score has Spearman −0.18…+0.35 with real validation and never hit the top-3; parameter count reaches +0.45…+0.83 on MNIST/Fashion. Hence `--seeds` does not drop candidates by default.

## 3b. AI advisor (optional)

An external AI CLI ranks candidates and proposes specs; the answer is treated as data, statically checked, and then enters Borda as one ranker. Its effectiveness on real data is **not yet measured**. Details: [ai-advisor.md](ai-advisor.md).

## 3c. Dataset-to-method advice (`dlnet advise`, v2.7.0 first slice)

`dlnet/explore.py` turns a run's `profile.json` (its `problem_spec` block, intrinsic dimension, sizes) into ordered hypotheses: which families of the plugin to try first, the profile field each reason cites, catalog modules of the plugin's domain whose tag matches (`tensor` for low rank, `efficient` for few samples, `attn` for many), and a falsifier that uses the validation sampling noise. The rules are priors: few training samples (< 2000) favour compact families and disfavour attention, many (>= 50000) favour attention, an intrinsic dimension below 25% of the features favours the low-rank families. The meta-recommender's vote (`--meta-store`, at least 3 records of the plugin) is averaged in by rank position. One slot is always reserved for a family the rules did not favour. Limits: the rule prior has not been measured against the baselines (agent.md 16.5 found a hand-written prior did not predict ranking), `dlnet design` does not use the advice yet, and no agent is involved; every reply is checked by `explore.check` (only family and catalog names pass).

## 3d. Conditional diffusion for HSI super-resolution (v2.13.0)

`dlnet/diffusion.py` (copied into exported packages). Formulas follow the papers and are checked by `scripts/verify_diffusion.py`.

- **Schedule**: linear beta 1e-4 to 0.02, T = 1000, gamma_t = prod(1 - beta) (DDPM, Ho et al. 2020).
- **Training (SR3, Saharia et al. 2021)**: the network sees the packed input `[y_t | upsampled LR cube | gamma]`, with data scaled to [-1, 1]; t is uniform, gamma is drawn uniformly between gamma_t and gamma_(t-1) (sec. 2.4) and the network is conditioned on gamma; it predicts, with an L1 loss, what `prediction` says: `x0_res` (default: the clean cube minus the upsampled condition, so the network output is added to the condition; the residual idea of SRDiff, Li et al. 2021, arXiv:2104.14951 sec. 3, but SRDiff diffuses the residual itself while here the diffusion state stays the cube), `x0` (x-prediction, Salimans and Ho 2022, arXiv:2202.00512 sec. 4; Li and He 2025, arXiv:2511.13720) or `eps` (the noise, SR3 as published). The sampler converts the output to x0, clips it to [-1, 1] at every step (as the DDPM and SR3 samplers do) and recomputes eps before the DDIM step; `eps` without clipping is the plain DDIM used by the cross-check. Weights are tracked with an EMA (decay 0.999 with warm-up ramp).
- **Why not noise prediction by default**: it needs `bands` full-rank outputs per pixel and its error is amplified by 1/sqrt(gamma) (about 100) in the first DDIM step; see the user guide for the measured gap.
- **Sampling (DDIM, Song et al. 2021)**: eq. 12 with sigma from eq. 16 (eta 0 is deterministic), on the sub-sequence tau_i = floor(i T / S). Validation and test use the EMA weights and a fixed sampling seed, so two runs with the same `--seed` agree. The validation PSNR is therefore a sampled result, evaluated about five times per run.
- **Blocks**: `diff_unet` (DDPM/SR3 U-Net with time-conditioned residual blocks and attention), `dit_block` (adaLN-Zero, Peebles and Xie 2023), written from the papers (DiT is CC-BY-NC, no code copied).
- **Cost**: one validation pass costs `steps x forward`. `dlnet plan` counts it (`sec_per_evaluation_mean`), `--max-flops` applies to `steps x forward`, and the search stops at 60% of the budget so the comparison with the non-diffusion baseline (same epochs, split, at least 3 seeds) fits. The verdict uses max(seed standard deviation, sampling noise) as the threshold.
- **Limits**: the hyperparameter stage does not tune diffusion models; the comparison can and does say "baseline better" when the training budget is small (a smooth synthetic cube trained for a few hundred steps scores far below bicubic). Restoration without downsampling is a task of `image_restoration` (3f), without diffusion.

## 3e. Super-resolution protocol (`dlnet/hsi_sr_data.py`, v2.20.0)

- **Regions.** Along the longer side of n = floor(side / tile) tiles, max(1, round(0.2 n)) tiles at the start are the test region and as many at the end the validation region, over the full width (`--region-place` swaps them or takes the shorter side). Margin = reach of the blur outside a block, (size - s) / 2 pixels (bicubic: 1.5 s), rounded up to a multiple of the scale s. Training patches lie on a grid with the given stride; the grid starts where most patches fit. `tests/test_hsi_sr_protocol.py` changes the pixels of the test region and checks that no training tensor changes, for every kernel.
- **Kernels**, sampled at the pixel centres around the centre of an s x s block, sum 1; r is the distance in pixels. The width at half maximum of each is w = 2 sqrt(2 ln 2) sigma.

| `--degrade` | formula | source |
|---|---|---|
| `gauss` | exp(-r^2 / (2 sigma^2)), cut at 2 sigma | |
| `aniso-gauss` | the same with sigma along `--blur-angle` and sigma2 across | |
| `moffat` | (1 + (r/a)^2)^-b, b = 4.765, a = w / (2 sqrt(2^(1/b) - 1)) | Moffat 1969; b for turbulence: Trujillo et al. 2001 |
| `lorentzian2` | the same with b = 2 | squared Lorentzian |
| `airy` | (2 J1(x) / x)^2, x = 3.2327 r / w | Airy 1835 |
| `kolmogorov` | Hankel transform of exp(-3.44 (f/f0)^(5/3)), f0 = 0.9759 / w | Fried 1966 |
| `sinc` | sinc(x/a) sinc(y/a), a = w / 1.2067; has negative lobes | Shannon 1949 |
| `parabolic` | max(0, 1 - 2 (r/w)^2) | Epanechnikov 1969 |

  HyperBench (arXiv:2605.21671) names these kernels (except the anisotropic Gaussian) but gives no formula or width, so its numbers cannot be repeated exactly with them. Its Gabor, Hermite and delta kernels are not included.
- **A region in one piece** (`Region`, `Windows`, `restore` in `dlnet/hsi_sr_data.py`; BUG-349). The low-resolution image of a whole region goes through every method and the 32 x 32 blocks of the result are scored, so every block has its real neighbours; no low-resolution pixel outside the region is read. A network gets the largest input it takes: (1) the region, if its output has at most 2^16 pixels; (2) windows of a whole number of training tiles below that limit; (3) windows of the training tile. "Takes" means that the network raises no error and returns the expected size. Windows overlap by half, and neighbours share the overlap at its middle, so at least a quarter of a window lies between a used pixel and the window's border: `forward_chop` with `shave` of the official EDSR code (Lim et al., CVPRW 2017; there `shave` is 10 low-resolution pixels). `predict.py` calls the same function. Measured on PaviaU x4 (`gauss`, every third band, one seed, 1 to 8 epochs on the CPU) with the same weights: for the nine `hsi_sr` families, one piece is 0.13 to 0.33 dB above tiles restored alone, and windows of the training tile are within 0.02 dB of one piece. Of 37 small networks with a spectral, attention or mixing block, six take only their training tile (`fno_block`, `gfnet_block`, `global_filter`, `grid_spectral_conv`, `rope_vit_block`, `spectral_conv`); the others differ by less than 0.05 dB, except `mobilevitv2_block`, which is 0.12 dB worse in one piece than in windows.
- **Invalid pixels inside a region** get the spectrum of the nearest valid pixel of their row before the scene is made small, so that a fill value does not disturb the blocks next to it. Their own blocks are not scored.
- **Noise**: sigma_b^2 = mean(x_b^2) / 10^(SNR/10) per band b, x_b the noise-free training tiles.
- **Spectral responses**: for a channel with the edges a and b, l((w - a)/t) l((b - w)/t) with the logistic function l and t = 0.08 (b - a), rows with sum 1. Edges: ESA Earth Online, IKONOS-2 and WorldView-3 pages. They are approximations; other sources give edges that differ by up to 20 nm.
- **Invalid values** (`_limits`): a known fill value with no other value within 10 % of its size; a group at one end (less than half of the values) whose gap to the rest is larger than the rest is wide, measured from its 1st or 99th percentile. The rule for training comes from training pixels only. This rule is a heuristic of DLNet, not from a paper.
- **Iterative back-projection** (`dlnet/hsi_sr_ref.py`; Irani and Peleg 1991, for one image): x <- x + up(y - A x) with the known degradation A and bicubic upsampling `up`, starting at the bicubic image; the number of iterations (0 to 100) is chosen on validation. It is the fairer opponent, because a network has seen the blur in training and interpolation has not.
- **The image a network starts from** (`--sr-base`; `BackProjection` in `dlnet/hsi_sr_ref.py`, `Head` in `dlnet/zoo/core_blocks.py`): the global residual of VDSR (Kim, Lee and Lee, CVPR 2016), y = b(x) + f(x), where f ends in a layer that starts at zero. b is bicubic interpolation, or x_n of the iteration above (Irani and Peleg 1991) with the known A and the n that the reference chose on validation. b has no weights and no gradient, runs in 32-bit floats under mixed precision and is not in the `state_dict`. The images of the fixed training tiles are made once and kept (up to 2 GB), flipped together with their targets; for a blur with a direction nothing is flipped, because the flipped tile would need the flipped kernel. The noise of x passes through every iteration: x_n - x_0 = sum of up(y - A x_i), and y contains it.

Test PSNR in dB with the defaults (regions restored in one piece, no noise, 32-pixel blocks), bicubic interpolation / back-projection:

| degradation | PaviaU | Salinas |
|---|---|---|
| x2 `bicubic` | 33.97 / 35.09 | 49.75 / 50.54 |
| x4 `bicubic` | 29.39 / 29.94 | 45.66 / 46.08 |
| x8 `bicubic` | 26.35 / 26.84 | 42.87 / 43.23 |
| x4 `gauss` | 28.62 / 29.94 | 45.01 / 46.07 |
| x4 `moffat` | 27.92 / 29.93 | 44.38 / 46.04 |
| x4 `airy` | 28.42 / 29.94 | 44.83 / 46.07 |
| x4 `sinc` | 28.74 / 29.92 | 45.19 / 46.04 |
| x4 `lorentzian2` | 27.34 / 29.90 | 43.83 / 45.97 |
| x4 `kolmogorov` | 27.98 / 29.93 | 44.44 / 46.04 |
| x4 `parabolic` | 29.15 / 29.90 | 45.47 / 46.03 |
| x4 `aniso-gauss` | 28.69 / 29.51 | 45.46 / 45.74 |

On PaviaU x4 with a Gaussian blur, back-projection gains 1.3 dB over interpolation without any training.

## 3f. Image restoration (`dlnet/restoration_data.py`, `dlnet/restoration_ref.py`, v2.21.0)

- **Model**: y = D(k * x) + n with the clean image x scaled to [0, 1], a blur k (deblurring, super-resolution), one value per block D (super-resolution) and noise n. The degradation acts on the whole image, patches are cut afterwards.
- **Noise.** `white`: n ~ N(0, (L/255)^2) for the level L of `--noise-sigma`. The other cases follow Wei, Fu and Huang (QRNN3D, IEEE TNNLS 32(1), 2021) and the settings of the authors' training code; the repository has no licence, so they are written from the description:

| `--noise` | what happens |
|---|---|
| `per-band` | N(0, (L_b/255)^2) with L_b drawn for every band from 10, 30, 50, 70 |
| `stripes` | the same, and in a third of the bands 5 to 15 % of the columns get one offset each, uniform in [-0.25, 0.25] |
| `deadlines` | the same, and in a third of the bands 5 to 15 % of the columns are 0 |
| `impulse` | the same, and in a third of the bands 10, 30, 50 or 70 % of the pixels are 0 or 1, half each |
| `mixture` | `per-band`, and a third of the bands each with stripes, dead lines and impulses |

- **Motion blur**: a line of the given length through the centre, one pixel wide with linear falloff at its sides, sum 1. The other kernels: 3e. At scale 1 the kernels are cut at 4 sigma; the default sigma of 1.6 is the Gaussian blur of Zhang et al. (IRCNN, CVPR 2017).
- **PSNR** of an image with peak 1: -10 log10(mean over pixels and channels of (x - x_hat)^2); with more than 4 bands the mean over the bands of the PSNR of each band. The score is the mean over the images, not the PSNR of the pooled error, which is never higher (Jensen). **SSIM**: Wang et al. 2004, 11 x 11 Gaussian window with sigma 1.5, K1 = 0.01, K2 = 0.03, windows inside the image. **psnr_y**: Y = (65.481 R + 128.553 G + 24.966 B + 16)/255 without a border of `scale` pixels (Lim et al., EDSR, CVPRW 2017).
- **References.** Total variation: min_u |u - y|^2 / 2 + lambda TV(u) by the projection of Chambolle (2004). Non-local means: Buades, Coll and Morel (2005). Low-rank projection: the mean and the leading principal directions of the clean training spectra. Wiener: conj(K) Y / (|K|^2 + c). Richardson-Lucy: u <- u k^T * (y / (k * u)) (Richardson 1972, Lucy 1974). Each has one parameter, chosen on the middle 128 x 128 pixels of at most 8 validation images.
- **Residual or direct.** A network gives x_hat = y + f(y) (Zhang et al., DnCNN, IEEE TIP 2017), and x_hat = f(y) for a noisy cube with more than 16 bands: f ends in a convolution from w channels, so its output spectra lie in w directions, while white noise of B > w bands fills B; the best correction leaves (B - w)/B of the noise. Clean spectra lie in few directions. Measured on PaviaU (B = 103, level 25, 6 epochs, validation PSNR): NAFNet w = 32: 21.6 dB residual, 32.0 dB direct; low-rank CNN w = 32: 21.6 and 30.0 dB.
- **NAFNet** (`dlnet/zoo/ops_restoration.py`; Chen et al., ECCV 2022): y = x + beta SCA(SG(DW(PW(LN(x))))), z = y + gamma PW(SG(PW(LN(y)))); SG multiplies the two halves of the channels, SCA multiplies by a 1 x 1 convolution of the channel means. beta = gamma = 0 at the start.

## 4. Zero-cost proxies (measure only, do not drop)

| Proxy | Source | Checked against |
|---|---|---|
| NASWOT | Mellor et al., arXiv:2006.04647 | the official `score_networks.py` |
| SynFlow | Tanaka et al., arXiv:2006.05467 | the paper's formula; used as a whole-network score following Abdelfattah (not checked against the code) |
| grad_norm, SNIP | Abdelfattah et al., arXiv:2101.08134, equation 1 | the paper's formula |
| ZiCo | Li et al., arXiv:2301.11300 | the official `compute_zico.py` (with a test against the formula) |

Rule (`agent.md` §16.1): a proxy may be used to drop candidates only after its Spearman is measured on DLNet's data and stably beats parameter count. As of v0.15 no proxy qualifies.

## 5. Hyperparameters of each baseline

| Algorithm | Source | Code |
|---|---|---|
| LR range test | Smith, arXiv:1506.01186 §3.3 | `hparams.lr_range_test`; suggestion = LR at the loss minimum / 10 (the practice of the fastai LR finder for adaptive optimizers; before v0.21 it was /2, the suggestion was 10–20 times higher than the LR found and 0/15 were accepted) |
| Gradient noise scale → batch | McCandlish et al., arXiv:1812.06162, equation 2.9, appendix A.1 | `hparams.gradient_noise_scale`, `suggest_batch` |
| Normalized weight decay | Loshchilov & Hutter, arXiv:1711.05101, appendix B.1 | `hparams.normalized_wd` |

A suggestion is accepted only when retraining with the same budget gives a validation score better by more than the standard deviation across runs and the paired interval over the validation samples is above 0 (section 14); with one run, or without a per-sample record, the sampling error of one validation score is the floor. `--hparams auto` (default, v0.21) only estimates for finalists with ≥ 2 runs; the cost of estimation is counted in the epoch budget.

## 6. Data and cost estimation

| Component | Source | Code |
|---|---|---|
| Intrinsic dimension (TwoNN, MLE) | Facco 2017; Levina & Bickel 2004 (written from memory) | `profile.py` |
| FLOPs, activation memory, VRAM | `torch.utils.flop_counter` on the `meta` device | `zoo/cost.py` (VRAM not checked against a GPU; FLOPs ignore elementwise operations) |
| Cost of a recurrence | DLNet: every step costs the same | `zoo/ops_seq.constant_time_probe`: on the `meta` device 2 steps run and count for all of them, so the probe takes the same time for any length (BUG-337); compared with the whole loop in `tests/test_long_sequences.py` |
| Memory of a training step | DLNet: bytes of all results of the forward pass × batch | `cost.Results`; on a CPU 0.5 to 0.9 of it was used by most of the networks measured, so `design` leaves a network out when half of it is more than the memory of the machine |
| Seconds of an epoch before any training | DLNet, a rough heuristic, not from a paper: 3 × FLOPs / speed + rounds of the Python loops × 1 ms | `cost.epoch_seconds`; only leaves out networks on a seconds budget; the search still times a real training step |

## 7. v1.0: new blocks and families, summary of measurements

Sources and the results of the numerical check of each block against the original code: [THIRD_PARTY.md](../THIRD_PARTY.md) (5 CI jobs, 32 + 8 + 19 + 9 comparisons; bit-identical or deviating by ≤ 8.3e-7). Full measurements: `agent.md` §9.9.

| Domain | New families | Result (same split, same epochs as the old families) |
|---|---|---|
| Tabular | `realmlp` | best on 1/3 sklearn sets (breast_cancer 0.9855), difference within seed deviation |
| Image | `mambavision`, `kat` | digits: 0.9420 and 0.8922, losing to cnn 0.9909 |
| Time series | `xlstm`, `gated_deltanet`, `timemixer`, `timexer` | xlstm and gated_deltanet on par with tcn (≥ 0.97 on both tasks); timexer at chance level on the task that needs channel comparison |
| HSI | `fahm`, `mambahsi_plus`, `ssftt`, `mambahsi` | Indian Pines pixel split, 2 seeds: OA 0.9733 / 0.9732 / 0.9620 / 0.9419; resnet2d 0.9841 |
| Graph, recommendation | `gps_net`, `polynormer_net`, `sgformer_net`, `finalmlp`, `dcnv3`, `wukong` | not yet measured on real data |

**v1.4 families, same protocol** (`scripts/bench_v1.py`, 3 seeds, mean ± deviation):

| Data | New families | Compared with old families |
|---|---|---|
| Tabular | `tide_mlp` | wine 0.983 ± 0.012 (realmlp 0.983, mlp 0.966); breast_cancer 0.983 (realmlp 0.986); diabetes RMSE 60.5 (mlp 56.0): on par for classification, worse for regression |
| Time series | `tsmixer`, `dlinear` | `ts_freq`: tsmixer 0.863 ± 0.131, dlinear 0.355 (tcn 0.979, itransformer 1.000); `ts_crosschannel`: both at chance level (tcn 0.992). DLinear is a linear forecasting model: on frequency classification with random phase it cannot learn, as the theory says; kept as a reference point |
| Image | `pvt`, `inceptionnext`, `focalnet` | digits 8x8: 0.976 / 0.972 / 0.961, losing to cnn 0.989 and resnet 0.988, 5–8 times slower than cnn |
| Graph, recommendation | `gatv2_net`, `gcnii_net`, `appnp_net`, `sgc_net`, `xdeepfm`, `autoint`, `fibinet` | not yet measured on real data |

No new family has beaten an old family at a small budget on CPU; families with Python loops (Mamba, xLSTM, Gated DeltaNet) are tens to hundreds of times slower than CNNs.

**Exported network code** (`dlnet/standalone.py`): `model.py` in each package is the pure-PyTorch source of the network itself, generated by recording the constructor arguments while building the network and then collecting the source of the layers used; verified by comparing same-seed weights and output with the original network (see [architecture.md](architecture.md)).

**Prediction of the TabM ensembles** (`tabm`, `tabm_plr`, `tabm_mini`, `tabm_packed`; arXiv:2410.24210 and the official `tabm` example): every member has its own loss in training; in evaluation the k members are combined by task (`arch.task` in `config.yaml`): the mean of the predictions for regression (also with several targets), the mean of the class probabilities for classification (as log probability), the mean of the sigmoid probability of each label for multilabel (as logit). Until 2.19.1 several targets and labels were read as class scores (BUG-242): a run of an earlier version on such data has to be repeated.

## 8. v2.12.0: HSI classification blocks (`dlnet/zoo/ops_hsicls.py`)

Four blocks from the literature, each against its official code where that code can run here (`scripts/verify_hsicls.py`, CI job `verify-hsicls`, same weights in and same output out, eval mode, float32; sources, commits and licences in [THIRD_PARTY.md](../THIRD_PARTY.md)):

| Block (op) | Source | Axis | Check against the official code |
|---|---|---|---|
| `vss_block` | VMamba (arXiv:2401.10166), MIT | 2-D selective scan over four paths (rows, columns, both reversed), merged by summation | `SS2D` and `VSSBlock` x3 each, <= 4.8e-7 (the repository's `v0` path; its pure-PyTorch scan) |
| `vim_block` | Vision Mamba (arXiv:2401.09417), Apache-2.0 | bidirectional state-space block: forward and backward scans with their own conv / x_proj / dt_proj / A / D, shared in/out projections | `Block` with `Mamba(bimamba_type="v2")` x2, <= 1.2e-7 against the repository's reference path (the fused CUDA function is replaced by its `mamba_inner_ref` composition: **not** checked against the kernel) |
| `gse_embed`, `caf_encoder` | SpectralFormer (arXiv:2107.02988), no licence file: written from the paper, run for the check, never copied | band token = patch of the band and its circular neighbours; learned 1x2 mix with the input of the layer two blocks earlier | encoder x4 <= 1.7e-6, token layout x4 identical |
| `moe_ffn` | Shazeer et al. 2017 (arXiv:1701.06538), Switch Transformers (arXiv:2101.03961) | per-token top-k routing; noisy top-k gating with importance + load losses, or the Switch router with loss `N * sum f_i P_i`; per-sample capacity | **not cross-checked** (official code is TensorFlow): closed forms in `tests/test_hsicls.py` |

What already existed and was reused or left alone: `selective_scan` (extended to accept grouped B and C, the `B G N L` form of `selective_scan_ref`), `RMSNorm`, the `moe` combinator (one gate per **sample** over whole sub-networks, `soft|topk|product`, no balancing loss: kept as it is). What was missing and is added for item 4: the per-token layer and the balancing loss reaching the trainer (`ZooNet.balance_loss()`, added to the loss in `Trainer.fit`; a model without such a layer is unchanged). `mamba_block`, `mamba2_block`, `mamba3_block`, `mambavision_block`, `mambahsi_block`, `mambahsi_plus_block` and `fahm` are other axes (causal 1-D scans over tokens, or MambaHSI's pixel/band tokens), so `vss_block` and `vim_block` are not duplicates of them (`tests/test_zoo_reachability.py` also checks that no two ops share a builder or a signature).

**Reach.** Every op is drawn by the grammar (`space.sample`, tags `block` / `adapt` / `stem`; `tests/test_hsicls.py::test_the_ops_are_found_by_the_grammar`) and named by a family: `vmamba`, `vim_hsi`, `spectralformer` and `spectral_moe` (`dlnet/zoo/families_hsi.py`). Shapes at HSI patch sizes (9x9, 7x7, 5x5, 1xN) are tested; impossible shapes are refused with a clear message (a scan longer than 256, an even band group, heads that do not divide the width, Shazeer gating with `k < 2` or `k >= experts`).

**Cost of the sequential scan.** SS2D scans H*W positions four times, Vim scans the tokens twice, in a Python loop: blocks refuse more than `MAMBA_MAX_LEN` = 256 positions (9x9 patches: 81; 16x16: 256; 17x17 and up: refused; Vim over bands: PCA to <= 256 bands). The FLOP counter sees the contractions of a scan but not the elementwise exp / multiply / add of the recurrence, so every scan now reports that work per sample (`ops_seq.note_scan_flops`, recorded by `cost.model_cost`: 3 per channel, state and step for `selective_scan`; 7 per head, p, n and step for Mamba-3), including the **existing** `mamba_block`, `mambavision_block`, `mambahsi_block`, `mambahsi_plus_block`, `fahm` and `mamba3_block`, whose `--max-flops` figure rises accordingly (an old Mamba no longer looks cheaper than an equivalent new block; `tests/test_hsicls.py` checks each against its own formula). `mamba2_block` uses the einsum-based SSD, which the counter already sees, so nothing is added. The other recurrences (xLSTM, Gated DeltaNet, RWKV-7, Kimi) are still under-counted. The time budget is governed by the measured `Trainer.probe_epoch_seconds` as for every family. Measured on this CPU machine, one training step (forward + backward), batch 64, patch 9, 2 cores that were shared with other jobs (load average about 11, so **only the order of magnitude is meaningful**; `qa/reports/2.12.0/bench_hsicls_step_time.json`): `resnet2d` 0.1-0.2 s; `spectralformer` 0.1 s at 30 bands, 1.1 s at 200; `spectral_moe` 0.1 s at 30, 1.1 s at 200, 2.2 s at 300; `vmamba` (width 32, depth 2) 4-7 s at any band count; `vim_hsi` 1.8 s at 30 bands, 4.7 s at 100, 9.0 s at 200 (300: refused).

**Does the library help? Honest answer: not on this task.** Indian Pines (`examples/hsi/indian_pines`), PCA 30, patch 9, pixel split, **20 epochs**, 3 seeds (0, 1, 2), the same split and recipe for every entry (`scripts/bench_hsicls.py`, `plain` recipe, width 64, depth 2, dropout 0.2; `vmamba` width 32, `spectralformer` depth 3), test OA / AA, mean +- std over the seeds (`qa/reports/2.12.0/bench_hsicls_indian_pines.json`):

| Family | OA | AA | params | Reading |
|---|---|---|---|---|
| `resnet2d` (the best existing HSI family) | **0.9830 +- 0.0015** | 0.9548 | 166k | reference |
| `cnn2d` | 0.9725 +- 0.0023 | 0.9051 | 64k | |
| `vmamba` (new) | 0.9609 +- 0.0064 | 0.7786 | 68k | loses to `resnet2d` by 2.2 points of OA (about 3.4 times the larger std) and by 18 points of AA (rare classes), and is roughly 30-60 times slower per step |
| `spectralformer` (new) | 0.7961 +- 0.0134 | 0.6399 | 74k | much worse than the conv families after 20 epochs; **better than the plain band-token transformer** `spec_transformer` (0.4207 +- 0.0210, 69k) by 37 points, a difference far outside the noise |
| `vim_hsi` (new) | 0.6951 +- 0.0275 | 0.5433 | 100k | far below the conv families; roughly 10-50 times slower per step than `resnet2d` |
| `spectral_moe` (new) | 0.5447 +- 0.0118 | 0.3854 | 175k | above `spec_transformer` (0.42), below every other new family |
| `spectral_moe`, `aux_weight = 0` (no balancing loss) | 0.5407 +- 0.0139 | 0.3802 | 175k | the balancing loss makes **no measurable difference** (0.4 points, inside the noise of both) |

No new family beats `resnet2d`, and none gets within the noise of it. The band-token families (`spectralformer`, `vim_hsi`, `spectral_moe`, `spec_transformer`) are far below the convolutional ones at 20 epochs; whether that is under-training or the lack of a spatial inductive bias was not tested. The comparison does not isolate the MoE: `spectral_moe` differs from `spec_transformer` in its embedding and feed-forward layer together, and no dense-FFN control with the same embedding was run, so nothing here shows that the experts help. Not measured: more epochs, other cubes (only Indian Pines was run), block splits, larger widths, the grammar's own composition of these ops (the search may still pick them). The numbers are on CPU with a pixel split, which inflates OA.

**The same question with a block split, on three scenes and a GPU.** The table above uses a pixel split, whose test pixels lie next to training pixels: its OA of 0.98 says little about new ground. So the families were trained again with DLNet's block split on Indian Pines, KSC and Botswana (PCA 30, patch 9, 50 epochs, seeds 0, 1, 2; a seed fixes the split and the first weights, so every family sees the same three splits; RTX 3060; `scripts/bench_hsicls.py --split block`, `qa/reports/2.12.0/bench_hsicls_block_gpu/`). Test OA, mean +- std over the seeds; the last but one column is the paired difference to `resnet2d` over the 9 scene and seed pairs and how many of them the family wins:

| Family | Indian Pines | KSC | Botswana | against `resnet2d` | s per epoch (Indian Pines, GPU shared with other jobs) |
|---|---|---|---|---|---|
| `resnet2d` | 0.497 +- 0.025 | 0.555 +- 0.153 | 0.381 +- 0.097 | reference | 0.07 |
| `ssrn` | 0.492 +- 0.030 | 0.561 +- 0.107 | 0.340 +- 0.019 | -0.013 +- 0.060, 3/9 | 0.16 |
| `ssftt` | 0.450 +- 0.054 | 0.524 +- 0.057 | 0.379 +- 0.024 | -0.027 +- 0.147, 3/9 | 0.09 |
| `mambahsi` | 0.402 +- 0.069 | 0.541 +- 0.108 | 0.388 +- 0.060 | -0.034 +- 0.190, 2/9 | 0.71 |
| `cnn2d` | 0.448 +- 0.048 | 0.409 +- 0.138 | 0.379 +- 0.029 | -0.066 +- 0.124, 2/9 | 0.04 |
| `vmamba` (new) | 0.491 +- 0.014 | 0.253 +- 0.132 | 0.382 +- 0.056 | -0.102 +- 0.221, 2/9 | 1.65 |
| `spectralformer` (new) | 0.306 +- 0.083 | 0.411 +- 0.182 | 0.283 +- 0.056 | -0.144 +- 0.084, 0/9 | 0.15 |
| `vim_hsi` (new) | 0.210 +- 0.138 | 0.393 +- 0.026 | 0.124 +- 0.070 | -0.236 +- 0.144, 1/9 | 0.76 |
| `spectral_moe` (new) | 0.168 +- 0.076 | 0.278 +- 0.027 | 0.135 +- 0.063 | -0.284 +- 0.130, 0/9 | 0.19 |

What it says: no family beats `resnet2d`. `ssrn`, `ssftt`, `mambahsi`, `cnn2d` and `vmamba` cannot be told from it (the difference is smaller than its own spread), and `vmamba` takes 15 to 25 times as long per epoch and collapses on KSC. `spectralformer`, `vim_hsi` and `spectral_moe` are clearly worse. They do learn: in a check run on Indian Pines `vim_hsi` and `spectral_moe` reached 100% on the 761 training pixels, so with this few labels they memorise. What it does not say: anything about more labels, larger patches, pretraining, or tuned hyperparameters (every family ran once with the same recipe). The spread between splits (up to 0.15 of OA) is larger than most differences between families: compare your own network on several block splits before you believe a gain.

**Does the default search get worse?** `dlnet design` on Indian Pines (`--plugin hsi -b 5m --seed S --topk 3`, defaults otherwise: 3 block splits, `--zoo 12`, `--per-family 8`), on `dlnet` (the branch before this package) and on this branch, seeds 0 and 1, one container with 2 CPUs on a machine shared with other jobs (load average 10-28), time per family counted around `Pace.cost` (the probe: one timed training step) and `search._train_step` (`qa/reports/2.12.0/design_runs/`):

| Run | candidates | finished (trained) | seconds on the 4 new families (of 300) | top-1 test OA (by validation) |
|---|---|---|---|---|
| `dlnet`, seed 0 | 188 | 13 | - | 0.489 |
| branch before the cap below, seed 0 | 220 | 20 | 3.6 | 0.421 |
| branch final, seed 0 | 208 | 6 | 0 | 0.415 |
| `dlnet`, seed 1 | 188 | 6 | - | 0.497 |
| branch before the cap, seed 1 | 220 | 7 | 0 | 0.491 |
| branch final, seed 1 | 208 | 8 | 0 | 0.497 |

What this shows and does not show: the branch never tries fewer candidates (208-220 against 188: the new families add 20 after the cap), and the new families took 0 to 1.2% of the budget, because a five-minute search is spent on the first families of the prior order (convolutional ones) and the new ones are probed late or not at all; no new family reached the top three. The number of candidates that finish varies from 6 to 26 between runs of the **same** tree, because the machine load changed during the runs, and the seed-0 top-1 test OA is 7 points lower on the branch (0.415-0.421 against 0.489) with the new families not involved: the zoo's random architectures are drawn from the registry's block lists, so adding ops changes those draws, and with two seeds and this load noise a 7-point difference of one run cannot be separated from that. Two runs per tree do not prove that the default search is unchanged. Protective measures taken: the new families are listed after `composed` (the random draws of every earlier family keep their order, `tests/test_hsicls.py`), and `vmamba` and `vim_hsi`, the two that are 30-60 times slower per step, get at most 2 sampled configurations each (`SLOW_FAMILIES` in `dlnet/plugins/hsi.py`; the other new families keep the full sample); the existing check that a run is only started when it is predicted to end before its deadline (`search.Pace`) applies to them as to every family. Not measured: longer budgets (30 minutes or more, where the probes of slow families would matter more), other cubes, more than two seeds.

## 9. Search at library scale (`--dse`, v2.14.0, off by default)

With hundreds of modules the space is far larger than one successive-halving bracket and one mutation round can cover, and the hand-written prior does not predict ranking (`agent.md` 16.5). `--dse` adds learned parts; **every part is off by default** and the default search is unchanged (see "Measurement and decision" below). Parts: `--dse all` or a comma list.

| Part | Algorithm and source | Code | What DLNet adds or changes |
|---|---|---|---|
| `predictor` | BANANAS, White et al., AAAI 2021, arXiv:1910.11858: an ensemble of feed-forward networks over a path encoding, independent Thompson sampling (eq. 5.5). Official code naszilla/bananas `e2c12ade` (Apache-2.0): `acquisition_functions.py` `its`, `meta_neural_net.py` | `dse.Encoder`, `dse.PathEnsemble`, `dse.its`, `dse.propose`, `dse.Guide` | Paper: 10 layers of width 20, Adam lr 0.01, MAE, ensemble of 5; official defaults 200 epochs and batch 32 (`dse_run.FIT` uses 100 epochs). **Adaptations (not in the paper):** the path encoding of a zoo spec tree (one cell per element of the top-level sequence; a route is the tuple of op names through the cell; a residual wrapper adds the empty skip route), the vocabulary is the 128 most frequent routes (the paper truncates by length), numeric size and recipe features are appended, targets are min-max normalised per dataset and fidelity, a finite costed pool is scored instead of mutated architectures (the paper mutates the best, Algorithm 1 step ii). Orders the pool before the search (zero-shot, from the store) and chooses the evolution children (6 times as many are proposed as trained) |
| `bohb` | BOHB, Falkner et al., ICML 2018, arXiv:1807.01774; official code automl/HpBandSter `0ec0ce23` (BSD-3): `config_generators/bohb.py` | `dse.BohbModel`, `dse.Kde`, `dse.bohb_order`, with `--scheduler hyperband` | Top 15 % versus the rest, `min_points_in_model` = dim + 1, random fraction 1/3, bandwidth floor 1e-3, the model of the largest budget with enough points. The KDE is statsmodels' product kernel (Gaussian, Aitchison-Aitken, normal-reference bandwidth 1.06 s n^(-1/(4+k)), statsmodels `d8aa0ff5`) re-written in numpy (no new dependency). **Adaptation:** a finite pool is ordered by l(x)/g(x) instead of sampling from the good KDE |
| `lc` | Learning-curve extrapolation, Domhan et al., IJCAI 2015 (pow3 curve c - a x^-alpha, Table 1); TSE, Ru et al. 2021 | `dse.fit_pow3`, `dse.extrapolate`, `dse.curve_features`, `dse.CurveModel` | Which candidates to train longer: features of a partial run (validation score, TSE, last loss, the fall of the loss, the pow3-extrapolated final loss, log size) feed a ridge model of the final score trained on the stored curves of other datasets. One least-squares fit, not the paper's MCMC over eleven curves. Falls back to validation-score promotion without stored curves |
| `qd` | MAP-Elites (Mouret and Clune 2015, arXiv:1504.04909; not cross-checked) | `dse.Archive`, `dse.cell_of` | One elite per cell (family from the architecture traits, size bin, FLOPs bin); promotion and evolution parents are drawn round-robin over families, so one family cannot take the whole selection |
| `motifs` | DLNet (cell and stage search spaces in the spirit of NASNet, arXiv:1707.07012; not checked against it) | `zoo/motifs.py`, `space.motif_children` | Stem, stage and block patterns of the best candidates are a library; a motif replaces or is inserted into a parent, and stages are swapped between parents |

**No leakage.** The store is the `--meta-store` file; `dse.Guide` drops every observation of the dataset being designed (by name) when it is built, observations hold no test score (`dse.Obs` has no such field), and `Guide.predict` raises `LeakError` if a candidate is predicted while its own score at that fidelity is already known. Tests: `tests/test_dse_predictor.py`.

**Too little data.** A predictor needs `MIN_OBSERVATIONS = 10` observations at the fidelity in question (BANANAS trains 10 architectures per iteration; its t0 is not given in the text, so this is not cross-checked), the BOHB model needs 2 x (dim + 1) = 36 points at one budget (HpBandSter's `min_points_in_model` = dim + 1 for the good KDE and as many for the bad one; `BohbModel.needed`, tested against `BohbModel.fit`; with `--scheduler hyperband` and a normal budget one fidelity often has fewer, then the option does nothing and `search_report.json` says `bohb: 0 of N proposals were guided: 22 observations, 36 needed`), the curve model needs 10 stored curves. Below that the part does nothing, and says so in the log (`[dse] ...: fallback`) and in `search_report.json` (`notes`).

**Reproducible.** The same seed and the same budget in epochs give the same proposals (seeded ensembles, ITS drawn from `numpy.random.default_rng(seed)`, one thread).

**Reports.** `search_report.json` (written next to `leaderboard.json` when `--dse` is on): the flags, the notes, every proposal with its predicted score, uncertainty and (once trained) measured score, the Spearman and mean absolute error between them, the epochs spent per fidelity, the motif library and the archive. `leaderboard.json` always has `search_coverage.library`: the share of the registered ops, tags and kinds that the candidates sampled, and the ops never sampled.

**Measurement and decision** (`scripts/bench_search_scale.py`, stored in `examples/search_scale/`; leave-one-dataset-out replay of searches on the real learning curves of about 90 zoo architectures (98 at most; crashed or over-90-s candidates are dropped) trained on each of the five HSI datasets of `examples/hsi/`, block split, 16 epochs, CPU; equal budget in epochs; 10 seeds; verdicts by the rule of `skills/evaluate-honestly`). **The numbers belong to the shipped predictor setting**: the ensemble of `dse_run.FIT` (5 members, 10 layers, width 20, 100 epochs, batch 32; the library default of `PathEnsemble` and the official BANANAS code use 200 epochs). The run took 3594 s on 4 processes on a machine that was shared with other jobs (under the 60-minute limit).

| strategy | budget (epochs) | mean gain vs default | wins / losses (of 5) | guided / slots per run | beats the default |
|---|---|---|---|---|---|
| bananas | 60 | +0.0085 | 2 / 0 | 10.0 / 10.0 | no |
| bananas_online | 60 | +0.0000 | 0 / 0 | 0.0 / 10.0 | not exercised |
| bohb | 60 | +0.0000 | 0 / 0 | 0.0 / 10.0 | not exercised |
| lc | 60 | -0.0015 | 0 / 0 | 14.0 / 26.0 | no |
| qd | 60 | +0.0002 | 0 / 0 | 16.0 / 26.0 | no |
| all | 60 | +0.0059 | 1 / 0 | 40.0 / 42.0 | no |
| bananas | 120 | +0.0063 | 0 / 0 | 20.0 / 20.0 | no |
| bananas_online | 120 | -0.0002 | 0 / 0 | 10.0 / 20.0 | no |
| bohb | 120 | +0.0000 | 0 / 0 | 0.0 / 20.0 | not exercised |
| lc | 120 | -0.0058 | 0 / 0 | 27.0 / 50.0 | no |
| qd | 120 | -0.0035 | 0 / 0 | 30.0 / 50.0 | no |
| all | 120 | +0.0039 | 0 / 0 | 77.0 / 80.0 | no |
| bananas | 240 | +0.0044 | 0 / 0 | 40.0 / 40.0 | no |
| bananas_online | 240 | +0.0012 | 0 / 0 | 30.0 / 40.0 | no |
| bohb | 240 | +0.0000 | 0 / 0 | 0.0 / 40.0 | not exercised |
| lc | 240 | -0.0005 | 0 / 0 | 54.0 / 99.0 | no |
| qd | 240 | +0.0005 | 0 / 0 | 59.0 / 99.0 | no |
| all | 240 | +0.0035 | 0 / 0 | 153.0 / 158.0 | no |
| bananas | 360 | +0.0038 | 0 / 0 | 60.0 / 60.0 | no |
| bananas_online | 360 | +0.0030 | 0 / 0 | 50.0 / 60.0 | no |
| bohb | 360 | +0.0035 | 0 / 0 | 13.1 / 60.0 | no |
| lc | 360 | -0.0017 | 0 / 0 | 80.0 / 147.0 | no |
| qd | 360 | +0.0038 | 0 / 0 | 87.0 / 147.0 | no |
| all | 360 | +0.0037 | 0 / 0 | 227.0 / 234.0 | no |

Pool: 90 candidates per dataset on average. Rung 0 trains, per budget: 60 epochs: 11% of the pool; 120 epochs: 22% of the pool; 240 epochs: 45% of the pool; 360 epochs: 67% of the pool. Near 100 % every strategy sees the whole pool and the comparison loses meaning.

"guided / slots per run" counts, per run, how many of the proposals (rung-0 trainings) and promotions came from a model rather than from the fallback order, over the slots of the same kind (`lc` and `qd` count every finisher of every rung once per active mechanism). A row with no guided slot at all is **not exercised**: it measured the fallback, not the method, and is never written "no".

Verdict rule (`skills/evaluate-honestly`): a dataset counts as a win or a loss only when the mean paired gain over the 10 seeds exceeds both the standard deviation of the paired gain and the binomial noise; anything smaller is "no conclusion". A strategy replaces the default only if it has no loss and wins on more than half of the datasets at every budget.

**Decision: the default search is unchanged; every flag stays opt-in, and the first acceptance item of `upgrade/v2.14.0.md` is not met.** No strategy beats the default at all four budgets. What the table shows:

- `bananas` is the only one with conclusive datasets (2 wins, 0 losses of 5 at 60 epochs: pavia_university and salinas), not enough for "beats" (needs 3 of 5), and nothing conclusive at 120, 240 and 360.
- `bohb` needs 36 observations at one budget. At 60, 120 and 240 epochs rung 0 trains 10, 20 and 40 candidates, so the model exists only at the end of rung 0 (or never) and **no proposal was guided: not exercised**, not a loss. At 360 epochs rung 0 trains about 60 of about 90 candidates (67 % of the pool), 13 proposals per run are guided, and the mean gain is +0.0035 with no conclusive dataset. At that budget a comparison starts to lose meaning because most of the pool is trained anyway.
- `bananas_online` is not exercised at 60 epochs (the 10 observations of the first batch are the whole rung); at 120 to 360 epochs it is within noise.
- `lc` is slightly negative at every budget: a curve model trained on the other datasets ranks worse than the raw validation score at the same epoch (Spearman 0.14-0.65 against 0.31-0.70 in the earlier diagnostic).
- `qd` and `all` are within noise.

This is a negative result and is kept as such.

Limits of the measurement: it replays searches on stored curves of one training seed (it is not an end-to-end `design` run), the stage-2 multi-seed step is not simulated, and the pools skip candidates that crashed or took more than 90 s to train. The tables are in `examples/search_scale/`; `results.json` holds the per-dataset numbers.

## 10. Design studies (`dlnet study`, `dlnet/study*.py`, v2.15.0)

An ablation compares a variant of a design with the design itself, on the same seeds and the same split. Nothing here is a new estimator: the tests are the ones of `dlnet/stats.py`, the verdict is the rule of `dlnet/exp/verdict.py`, the training is `train.py` of the package.

**Design of the comparison.** Variant v and the original are trained with seed s = 0..n-1 (n >= 3, default 5), same split, same epochs, same lr / weight decay / batch. The score is the validation score of the best-validation checkpoint (the closing row of `metrics.jsonl`; higher is better, a regression score is -RMSE); the test score is carried along and never selects, ranks or judges. For the seeds both sides finished, d_s = score_v(s) - score_orig(s).

**Per variant.**

| Column | Definition |
|---|---|
| mean diff | mean of d_s (variant minus original, in the units of the score) |
| sd of diff | sample standard deviation of d_s (ddof 1) |
| effect size g | d_z = mean(d) / sd(d), the paired Cohen's d (Cohen 1988), times the small-sample factor J = 1 - 3 / (4 (n - 1) - 1) (Hedges 1981); empty when sd(d) = 0 |
| p | two-sided paired t test of d (`stats.paired`, Student 1908); empty when the differences are identical |
| p (Holm) | Holm (1979) step-down adjustment over the p of ALL compared variants (`stats.holm`), so many variants do not make a false finding likely |
| noise | the larger sample standard deviation of the two sides' scores over the seeds |

**The words** (`exp.verdict.judge(symmetric=True)`): `lower` / `higher` than the original needs the adjusted p below 0.05 AND |mean diff| larger than the noise; anything else is `not distinguishable` (with the reason: not significant, within the noise, or no variance to test). The merge gate calls the same function and asks for the margin only to declare a win (`symmetric=False`: its loss needs only the rejection, a constant loss is a loss). An ablation asks it in both directions: a part must not be called important, or its removal harmful, because of a difference the seeds can make alone. Fewer than 3 paired seeds: `too few seeds`.

**No variance.** When every seed gives the same difference the paired test has nothing to divide by and no p-value exists. A non-zero constant difference (say the original scores 1.0 and the variant 0.25 on every seed) is `constant difference`: the words give its size and say that no test was possible; it is a measured difference on these seeds, not a tested finding, and it is not called `not distinguishable`. A zero difference on every seed is `identical scores`: no difference to test, no evidence of one. "The same" has no unit: with s the largest |score| of the two networks, a spread (or a mean difference) of at most 1e-12 s is rounding (one subtraction rounds by about 1e-16 s), and anything larger is tested; t and p are those of `scipy.stats.ttest_rel` at every scale (`tests/test_regression.py`, BUG-194). The merge gate keeps its own rule (a constant loss is a loss).

**The weakest detectable effect.** With n seeds and m variants Holm asks the smallest p to be below alpha/m (alpha = 0.05), so |mean difference| / sd of the per-seed differences must reach `t_crit(alpha/m, two-sided, n-1) / sqrt(n)` for any variant to be called lower or higher (5 seeds and 11 variants: 2.57; 5 seeds and 1 variant: 1.24; 3 seeds and 2 variants: 3.58). `plan`, `ablate` (before training) and the notes print it. A smaller effect almost always ends `not distinguishable` (only when other variants are already significant does Holm ask less of the next one): use more `--seeds`, or `--only` for the parts that matter, decided before any result is seen (seeds added after a look at the results are a second look).

**What the numbers cannot say.** The seeds change the initialisation and the batch order; the split is fixed (it is the one of the design), so the sd does not contain the sampling noise of the validation set, nor the choice of the split. A large p after n = 5 means "not shown", never "equal" (little power). The effect of removing a part is measured in this network; effects of different parts do not add (interactions), so the table is a list of single edits, never a decomposition of the gain. The variant is trained for the same number of epochs as the original, which may be more than the design's search used (the report says so).

**Variants** (`study_variants.py`): remove (the node leaves its `seq`, or its branch of a `par`), replace (a plain op of the registry with the same input kind and the same output shape: `conv_bn_act` 3x3 for attention and blocks on maps and series, `ffn` on tokens, `linear_act` for dense blocks and factorised layers, the body of a `res`, one expert of a `moe`), shrink (a width key halved down to 4, `depth` / `layers` / `rep.n` minus one). Each is checked with `zoo.core.check`; a replacement that changes the output shape is `not possible`.

**Motifs** (`study_motifs.py`): per data kind, with R runs, the motif m is in r_m of them (counted once per run: the top-K of one run are relatives). Interval: Wilson score (Wilson 1927) of r_m / R at 95%, lower end used to order. With R < `--min-runs` nothing is ranked. Only winners are stored, so there is no base rate: a motif in every winner may be in every candidate. `rank_with` / `rank_without` (mean relative rank of the designs with and without the motif) are descriptive.

**Not cross-checked against a reference implementation:** the Hedges factor and the Wilson interval are written from the formulas (checked by hand in `tests/test_study_ablate.py` and `tests/test_study_motifs.py`), not against a statistics package.

## 11. Novelty check (`dlnet novelty`, `dlnet/novelty*.py`, v2.16.0)

The question is "is this network known already?", answered with evidence from the sources on the machine. Nothing here is a new estimator and nothing is a score: the numbers are reported apart and the text never says "new".

**Canonical form** (`novelty_form.canonical`). Two specs that build the same computation get the same tree. Rewrites made, each with a test that builds both specs with the same seed, copies the weights of one into the other and compares the outputs (`tests/test_novelty_form.py`): nested `seq` (`seq[a, seq[b, c]]` = `seq[a, b, c]`, a bare list, a `seq` of one element); `rep` with fresh weights written out as `n` copies, a shared `rep` with `n` = 1 as its body; default parameters of the registered op or combinator filled in; the `moe` shorthand `{"n", "body"}` as a list of experts; the branches of a `par` with `merge` sum or gate sorted by their ops, then by their parameters (addition is symmetric and the gate weights move with the branches); the node ids of a `graph` renamed by position with every `from`, `share` and `out` written out. Not made: the order of `par` branches that concatenate (the next layer reads the channels in another order: a test shows the output changes), the order of `moe` experts and of `graph` nodes, a shared `rep` with `n` > 1 (fewer weights), equal widths reached differently, ops that compute alike, the spelling of numbers (`2` against `2.0`). An op outside the registry is kept as written.

**Distance.** Ordered trees, unit cost for delete, insert and relabel: Zhang and Shasha, "Simple fast algorithms for the editing distance between trees and related problems", SIAM J. Comput. 18(6), 1989 (post-order numbering, leftmost leaf descendants, key roots, the forest-distance recurrences of their section 3). Written from the paper; checked against the textbook recursion on 300 random trees of up to 6 nodes, against the example of their figure, and for the metric axioms. The edit script is read off the table by back-tracking. Two distances, apart: `ted_ops` on the op names (a combinator carries its mode: `par/sum`, `moe/topk`, `encdec/unet`, `rep/shared`), `ted_full` on the whole node with its parameters. The overlap of op sets and of op pairs (`a -> b`, consecutive in the form, the glue `act`, `norm`, `dropout`, `tokens`, `pos` left out, as in `dlnet study motifs`) is given as shared / union and Jaccard. No weighted combination is made.

**Nearest neighbours** are exact: candidates are tried in the order of a lower bound (the larger tree minus the labels the two share), and the search stops when the bound exceeds the k-th best distance (tested against the distance to every entry). Entries with the same canonical form are one neighbour that names the others (`also`). Ties are broken by source and name, so the same inputs give the same bytes.

**Sources and their limits.** `preset` (`zoo/presets.py` at the shapes of `zoo/reach.PRESET_INPUTS`), `family` (`zoo/families.py` at one reference configuration, width 16 and depth 2: its structure is comparable, its sizes are not), `paper` (the cards of `papers/`; a card without `architecture` is listed as skipped), `meta` (the `dse` candidates of a `--meta-store`), `run` (the exported designs of `<workspace>/runs/`). A run is not its own neighbour; its other designs are listed apart (`same_run`) and the ops they alone contain are NOT counted as seen. "Unseen" ops and op pairs are those of the design that occur in no other source entry. What this cannot say: the literature is not searched, a design absent from the sources may be in a paper, and a small distance is not a copy.

**Cost.** The index is rebuilt per source when the hash of what it reads changes. On this repository (127 presets, 132 family recipes, 6 cards, 15 runs with 39 designs) a full build takes 0.2 s inside a running process and the cached index 0.0 s; `design` does it after the search, outside the budget.

## 12. Research pack (`dlnet pack`, `dlnet/pack*.py`, v2.17.0)

No new estimator: the pack stores what the other stages produced and re-runs them. Two rules are its own.

- **Which comparison.** A number is compared `exact` (equal) only if the run that made it and the run that checks it have the same device kind, torch version and CUDA version and are both CPU with one thread, or, for the stored weights, both on the same GPU model. Everywhere else two rules apply, because two different things are repeated.
  - `close` (the stored weights scored again). The network is the same; the kernels and the precision (bfloat16 on CUDA, float32 on a CPU) round differently, which flips predictions that were nearly undecided. Allowed: 0.005 of a share of the rows, at least 2/n for n rows; four times that for an average over classes (balanced accuracy, kappa, macro F1, IoU), because one prediction of a class with m of n rows moves the average over K classes by 1/(K m); a relative 0.01 for a number with a unit. Measured on 18 networks of the Indian Pines benchmark (148 validation, 3806 test pixels), CUDA against CPU: test accuracy at most 0.0021 (8 pixels), validation accuracy at most 0.0068 (1 pixel), kappa at most 0.0075. The tolerance does not depend on the seeds: their standard deviation (0.0003 to 0.21 in that pack) says how much a seed matters, not how much rounding does.
  - `mean` (training again, on the same GPU as well). A GPU does not repeat a training bit for bit: `scripts/verify_gpu_repeat.py` trains a small network of every (op, kind) pair of the zoo for 8 steps three times from one seed; on an RTX 3060 (torch 2.15.0+cu134) 57 of 337 pairs ended with other weights, a plain 1-d convolution among them, and none scored a batch differently a second time. DLNet does not switch the deterministic kernels on. Rounding errors grow during training, so the new network of a seed is another draw. Two draws with standard deviation s differ by more than s about every second time (P(|Z| > 1/sqrt 2) = 0.48), so single seeds are not judged. For n >= 2 seeds the means are compared: t = |mean(new) - mean(stored)| / sqrt((s_new^2 + s_stored^2) / n) with 2n - 2 degrees of freedom, two-sided, level 0.01 divided by the number of numbers tested in this verification (Bonferroni). A difference below the `close` tolerance is never a failure. It finds only large differences with few seeds; the sharp check is the re-evaluation. One seed: `unchecked`, unless every number is equal bit for bit.
- **What is repeated.** A design is repeated from its stored command line with one thread and the stored seed; only a budget in epochs repeats exactly. A trained package is re-evaluated by loading its weights (and the averaged diffusion weights) and scoring the stored test split.

## 13. Benchmark of your own network (`dlnet benchmark`, `dlnet/benchmark*.py`, v2.19.0)

Nothing here is a new estimator. Yours is the `original` of the study statistics (`study_stats.analyze`, section 10) and every other network (a baseline, another `--model`, a classical reference) is paired with it on the seeds both have: d_s = score_it(s) - score_yours(s) on the validation score (the table shows yours minus it), the paired t test of `dlnet/stats.py`, Holm over ALL of them together, and the words of `exp.verdict.judge` (symmetric: a loss needs the margin over the seed noise as a win does). Since v2.20.0 `better` and `worse` also need the paired interval over the validation samples on the same side of 0 (section 14): the seeds cannot say whether another validation set would agree.

**Learning-rate stage.** For every network and every rate g of the grid one training with the tuning seed 1000 (never an evaluation seed, same split and epochs); the rate with the best validation score is kept (ties: the smaller rate); then the seeds 0..n-1 train at that rate. This is the same procedure for yours and the baselines, so the comparison is not tuned on one side; with `--lr` it is, and the report says so. Seed 0 of the evaluation is therefore not the seed that chose the rate; a seed that chose the rate would favour the network that had more rates to choose from.

**Classical references.** A reference (SVM, random forest...) is one score on the split of the packages (the first split of the design, the one every network here is trained on; not the mean over `--cv-splits`); it has no seeds. A reference whose score on that split is not stored (a run made before v2.19 with several splits) or that was scored on another data file (sha256) is `not compared` and takes no part in the Holm adjustment. It enters as a network that scores that number on every seed, so the paired test is a one-sample t test of yours against it (the sd is the sd of your per-seed scores). A network that is worse than a reference by a difference larger than the seed noise and with Holm-adjusted p below 0.05 is `worse`, and the report names the reference first.

**How large a difference must be.** With n seeds and k comparisons the smallest |mean difference| / sd of differences that can pass Holm is `study_stats.min_effect(n, k)`; with 3 seeds and 5 comparisons it is large (about 4 sd), so a small true difference is `not distinguishable`. Use more seeds, fewer baselines or decide the comparisons before the results.

**FLOPs and time.** FLOPs are the matrix-multiply and convolution FLOPs of one sample in evaluation mode (`torch.utils.flop_counter`, 2 x multiply-accumulates), measured by the same script (`benchmark_measure.py`) in every package; recurrences counted by the zoo's own cost model are not included. Seconds per epoch is the training time of the trial divided by its epochs, on the machine of the trial (trials running side by side slow each other down: use `--jobs 1` for a timing table).

**Not cross-checked** against a statistics package: the one-sample use of the paired test (it is the same function, with a constant on one side, tested in `tests/test_benchmark.py`).
- **The table of a benchmark pack** is rebuilt from the stored per-seed scores by the functions that wrote it. The numbers of `benchmark.json` are equal within a relative 1e-9 (a library that differs in the 12th digit is not a failure; a larger difference is, and names the network and the field); the verdict, its words and the network meant must be equal for every version; the Markdown and LaTeX text and the other sentences only have to be equal when the DLNet version is the one that wrote the pack, and are reported `n/a` otherwise (never a silent pass).

### Many scenes: ranks and tests (`dlnet/benchmark_suite_stats.py`, v2.20.0)

Inside a cell (one scene under one condition) nothing is new: a win or a loss is the verdict above together with the paired interval of section 14. Over the cells `dlnet benchmark suite` follows Demsar, *Statistical Comparisons of Classifiers over Multiple Data Sets*, JMLR 7, 2006.

- **Ranks.** In every cell the methods are ranked by the validation score, 1 is the best, equal scores share the mean rank. The mean rank averages the conditions of a scene first, then the scenes. Only scenes in which every method has a score under every condition are used; the others are named.
- **The unit is the scene.** The scores of one scene under two blurs come from the same ground and nearly the same pixels, so they are not two observations. They are averaged before a test; 3 scenes under 4 conditions are 3 observations, not 12.
- **All methods.** Friedman chi2 = 12 N / (k (k + 1)) (sum R_j^2 - k (k + 1)^2 / 4) with the correction of Iman and Davenport, F = (N - 1) chi2 / (N (k - 1) - chi2) on k - 1 and (k - 1)(N - 1) degrees of freedom. When every scene gives the same order F is infinite and p = (1 / k!)^(N - 1) (Conover 1999, section 5.8).
- **Yours against each other method.** The two-sided Wilcoxon signed-rank test with the exact distribution (all sign patterns counted, ranks of zero differences split), then Holm over the methods.
- **Fewer than 6 scenes: no test and no p value.** With 5 scenes the smallest possible two-sided p of the signed-rank test is 2 / 2^5 = 0.0625, so not even a method that wins everywhere could reach 0.05. Ranks, wins and intervals are still shown.
- **Does the order depend on the condition?** The mean rank of a method under each condition and the difference between its worst and its best. The question is that of HyperBench (arXiv:2605.21671): an order found under one degradation need not hold under another.

Checked against `scipy.stats` (`friedmanchisquare`, `wilcoxon`) and the worked example of Demsar's paper (Table 6, 14 data sets, F = 3.69) in `tests/test_benchmark_suite_stats.py`.

## 14. Is one model better than another? (`dlnet/paired.py`, v2.20.0)

One rule for the verdict of `dlnet design`, the groups of its ranking, the adoption of estimated hyperparameters, the diffusion comparison and the table of `dlnet benchmark`: a difference counts when it is **beyond the spread over the runs** and the **paired interval over the samples does not contain 0**. The two conditions answer two questions: would another training agree, and would another set of samples agree.

**Method.** The paired bootstrap (Efron and Tibshirani, *An Introduction to the Bootstrap*, 1993, chapter 8). Both models are scored on the same samples, so they share the easy and the hard ones, and the error of their difference is often far smaller than the error of either score: on PaviaU x4 one PSNR is uncertain by 1 dB, the difference between a network and bicubic interpolation by 0.03 dB. The independent units are drawn with replacement 2000 times (fixed seed), the primary metric of both models is computed on every draw, and the interval holds the middle 95 % of the differences. It is the metric DLNet reports, not a mean over the samples that stands in for it: a PSNR of pooled errors, a balanced accuracy, an AUROC; for restored images (section 3f) the mean of the PSNR of every image.

**Units.** A sample is a unit unless samples depend on each other; then the whole group is drawn (cluster bootstrap, Davison and Hinkley 1997, section 3.8): the group of a grouped split, the cube when several cubes give tiles, spatial blocks of at least 16 x 16 pixels (the `--block-size` when larger) for labelled pixels of a scene, time blocks of twice the horizon for forecasts (the errors of an h-step forecast depend on each other over h - 1 steps, Diebold and Mariano 1995; non-overlapping blocks, Carlstein 1986). The report names the unit and how many there are. Neighbouring blocks still touch, so for one scene the interval is a lower bound of the real uncertainty about *another* scene.

**Few units.** A percentile interval is too short for small n. The quantiles are those of the expanded percentile interval (Hesterberg, *The American Statistician* 69(4), 2015): level Phi(sqrt(n / (n - 1)) t(0.025, n - 1)) instead of 0.025. Below **10 units** the interval is shown as not reliable and nothing is declared. The limit comes from the simulation below and from what a unit is worth: with 5 units one odd unit decides.

**Several runs.** Run i of one model meets run i of the other (same split, same seed); a reference is met on the split of the run. Every draw is applied to all runs and the difference is the mean over the runs, exactly the difference of the mean scores in the tables. A sample that is in several splits (`--cv-splits` share the test part) is one unit, drawn once for all of them.

**Several references.** "Beats every classical reference" is an intersection-union test (Berger, *Technometrics* 24(4), 1982): it is claimed only when every single comparison rejects, so its error is at most that of one comparison and no correction is needed. The intervals of a benchmark table are 95 % each; there the p-values over the seeds are Holm-adjusted, the intervals are not.

**What is stored.** Per sample only what the metric needs: the squared error per band, the hit and the class, counts per class; for AUROC and average precision the score and the label. Finalists and references keep it (`reference/samples.npz`, the cache), every trial writes `samples.npz`. Runs and trials of an older version have none: the former rules apply (the sampling error of one score; the seeds alone) and the report says so.

**How often it is wrong, and what it finds** (`python scripts/verify_paired_verdict.py --trials 1000`; 250 trials for 5000 units; the 95 % range of a share of 2.5 % is about 1.6 to 3.7 % with 1000 trials and 1.0 to 5.0 % with 250). `false win`: no true difference, the lower limit is above 0; the aim is at most 2.5 %. `found`: a true difference of 0.05 / 0.2 dB, or of 1 / 4 points for labels on which the models disagree on 10 % of the samples. `rule before v2.20`: the margin beyond the sampling error of one score.

| metric | units | samples per unit | false win % | found % (small / large) | rule before v2.20: false win %, found % |
|---|---|---|---|---|---|
| psnr | 5 | 1 | 3.8 | 9.3 / 46.8 | 0.0, 0.0 / 0.0 |
| psnr | 10 | 1 | 3.1 | 11.8 / 67.0 | 0.0, 0.0 / 0.0 |
| psnr | 38 | 1 | 3.3 | 20.3 / 95.5 | 0.0, 0.0 / 0.0 |
| psnr | 200 | 1 | 3.8 | 56.5 / 99.9 | 0.0, 0.0 / 0.0 |
| psnr | 5000 | 1 | 2.0 | 100.0 / 100.0 | 0.0, 0.0 / 100.0 |
| psnr | 5 | 8 | 5.4 | 11.3 / 61.5 | 0.0, 0.0 / 0.0 |
| psnr | 10 | 8 | 4.4 | 14.1 / 80.4 | 0.0, 0.0 / 0.0 |
| psnr | 38 | 8 | 4.5 | 30.0 / 99.3 | 0.0, 0.0 / 0.3 |
| psnr | 200 | 8 | 3.0 | 77.1 / 100.0 | 0.0, 0.0 / 98.8 |
| psnr | 5000 | 8 | 2.0 | 100.0 / 100.0 | 0.0, 100.0 / 100.0 |
| accuracy | 5 | 1 | 0.0 | 0.0 / 0.0 | 16.9, 21.8 / 24.7 |
| accuracy | 10 | 1 | 0.0 | 0.2 / 0.4 | 22.7, 28.3 / 36.6 |
| accuracy | 38 | 1 | 2.1 | 3.6 / 9.0 | 15.9, 22.6 / 42.2 |
| accuracy | 200 | 1 | 2.3 | 6.1 / 39.3 | 15.3, 25.4 / 75.7 |
| accuracy | 5000 | 1 | 0.8 | 61.6 / 100.0 | 12.0, 90.4 / 100.0 |
| accuracy | 5 | 20 | 3.4 | 5.3 / 19.0 | 22.7, 29.4 / 57.9 |
| accuracy | 10 | 20 | 2.5 | 4.1 / 30.8 | 19.8, 33.0 / 74.1 |
| accuracy | 38 | 20 | 2.1 | 8.9 / 78.9 | 19.8, 41.5 / 97.4 |
| accuracy | 200 | 20 | 2.5 | 34.9 / 100.0 | 20.8, 79.7 / 100.0 |
| accuracy | 5000 | 20 | 3.6 | 100.0 / 100.0 | 20.0, 100.0 / 100.0 |
| balanced_accuracy | 5 | 1 | 0.0 | 0.0 / 0.1 | 14.8, 16.5 / 22.2 |
| balanced_accuracy | 10 | 1 | 0.1 | 0.1 / 0.3 | 17.4, 19.3 / 28.1 |
| balanced_accuracy | 38 | 1 | 2.3 | 2.7 / 9.9 | 15.4, 18.0 / 33.5 |
| balanced_accuracy | 200 | 1 | 1.8 | 7.6 / 44.6 | 12.1, 20.9 / 63.7 |
| balanced_accuracy | 5000 | 1 | 2.8 | 42.4 / 100.0 | 16.4, 71.2 / 100.0 |
| balanced_accuracy | 5 | 20 | 4.7 | 5.9 / 19.1 | 18.1, 22.3 / 47.0 |
| balanced_accuracy | 10 | 20 | 3.0 | 6.4 / 29.1 | 18.9, 26.7 / 60.4 |
| balanced_accuracy | 38 | 20 | 2.9 | 9.5 / 68.3 | 19.0, 37.5 / 93.3 |
| balanced_accuracy | 200 | 20 | 2.8 | 24.8 / 100.0 | 19.1, 65.3 / 100.0 |
| balanced_accuracy | 5000 | 20 | 4.8 | 100.0 / 100.0 | 21.6, 100.0 / 100.0 |

From 10 units on, the false wins stay between 0 and 4.8 %: near the aim, a little above it for a PSNR (a few hard images carry the pooled error), below it for labels of few samples.

The former rule erred in both directions: it could not see 0.2 dB on every image, and with labels it called a difference real in 12 to 23 % of the cases without one, because the error of one accuracy is about one standard deviation, not two.

**Limits.** An interval says how much other samples of the same kind would change the result. It does not know another scene, sensor or recording that is not in the data. Validation is also what chose the top-1 among many candidates, so its interval is a little optimistic; the test condition is there for that.
