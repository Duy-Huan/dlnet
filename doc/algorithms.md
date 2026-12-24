# Algorithms in DLNet

Each section: which algorithm, the source (paper / official code), where it lives in the code, what has or has not been checked against the source, and measurements if any. PDFs are in `ref/` (index in `ref/README.md`, `ref/optimazeDL/README.md`). Full measurements: `agent.md` §12, §16.

## 1. Search and training schedule

| Algorithm | Source | Code | Notes |
|---|---|---|---|
| Successive halving (default) | Jamieson & Talwalkar, arXiv:1502.07943 | `search.run_search` | rungs of 4 / 12 / 30 epochs, η = 3, keeps at least 2 × Top-K (DLNet, differs from the paper); **each rung gets an equal share of the budget**, any remainder carries over to the next rung (Algorithm 1 of the paper, since v0.21); only candidates with the same number of epochs are compared, including in the final ranking (`equalize`, `final_order`, since v0.20); seconds budget: a candidate not yet trained is priced with one real measured step (`Trainer.probe_epoch_seconds`, v1.0), not by FLOPs |
| Hyperband (`--scheduler hyperband`) | Li et al., arXiv:1603.06560, Algorithm 1 | `search.hyperband_brackets`, `run_hyperband` | R = 36 epochs, unit of 4 epochs, η = 3; Table 1 of the paper deviates from Algorithm 1 at s = 1..3, DLNet follows Algorithm 1 (with a test) |
| Per-round ranking (`--rung-score val\|tse\|val+tse`, `--rungs`, v1.5) | TSE: Ru et al., NeurIPS 2021, arXiv:2006.04492, original code rubinxin/TSE@5f55142 | `search._ranked`, `search.tse`, `core.Trainer.epoch_losses` | TSE = sum of the mean training loss of each epoch (lower is better); `val+tse` = sum of the Borda scores of the two rankings, ties broken by val. Default `val`. Measured (`qa/reports/v1.5.0/`): after 1 epoch TSE correlates with the epoch-6 score better than val (Spearman 0.60 vs 0.44), but val keeps the top part better (regret when keeping 1/3: 0.0029 vs 0.0046 at epoch 2); end to end at 150 epochs on 3 image sets, `val` and `val+tse` give the same top-1. No measurable benefit, so the default is unchanged |
| Aging (regularized) evolution | Real et al., arXiv:1802.01548, Algorithm 1 | `zoo/space.tournament`, `aging_children`, the `[evolve]` loop in `design_run.py` | tournament of size S sampled with replacement, child added on the right, oldest removed; runs in batches; DLNet adds crossover with probability 0.3; since v0.21 it runs a single generation only when the remaining search budget is enough to train every child to 12 epochs (measured: at 150 epochs evolution lost on test in 5/5 pairs) |
| Multi-seed, multi-split stage | DLNet | `search.stage2`, `eval_runs`, `more_runs` | the standard deviation includes the noise from how the data is split when `--cv-splits` > 1; since v0.21 the remaining budget is used to rerun the best models (up to 3 runs) |

## 2. Optimization objectives (`--objective`)

| Objective | Source | Formula |
|---|---|---|
| `params`, `flops` | ε-constraint method (written from memory) | the smallest among models with score ≥ best score − window. Window = `tolerance` for scores in [0, 1] (accuracy, balanced accuracy, mIoU, kappa); `tolerance × |best score|` for unbounded scores (−RMSE in target units, PSNR in dB), so 0.01 means "within 1 % of the best RMSE" whatever the scale of the target |
| `balanced` | MnasNet, Tan et al., arXiv:1807.11626, equation 2 | `ACC × (COST / T)^w`, w = −0.07 (the paper's soft constraint); scores outside [0, 1] are min-max normalized |
| `pareto` | NSGA-II (Deb et al. 2002, written from memory); LEMONADE arXiv:1804.09081 | non-dominated sorting, then crowding distance within each front |

**Splits and the test set.** The default split is 60/20/20 (train/validation/test). With `--cv-splits K` the extra splits share the fold-0 test set: only the train and validation rows are re-split (seed + i), so no test row is ever a row that architecture, hyperparameters or epochs were selected on (before, fold i had its own test set, about 80 % of which sat in fold 0's train/validation rows). Plugins with their own splitter (HSI block, super-resolution) cannot share the test set yet: with `--cv-splits` > 1 their test numbers are flagged `test_optimistic` and `beats_reference` is false. The run cache key contains the recipe, AMP and device, so changing `--recipe`, `--amp` or `--device` never returns scores of an earlier run.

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

A suggestion is accepted only when retraining with the same budget gives a validation score better by more than the noise (the standard deviation across runs, with the sampling error of validation as the floor). `--hparams auto` (default, v0.21) only estimates for finalists with ≥ 2 runs; the cost of estimation is counted in the epoch budget.

## 6. Data and cost estimation

| Component | Source | Code |
|---|---|---|
| Intrinsic dimension (TwoNN, MLE) | Facco 2017; Levina & Bickel 2004 (written from memory) | `profile.py` |
| FLOPs, activation memory, VRAM | `torch.utils.flop_counter` on the `meta` device | `zoo/cost.py` (VRAM not checked against a GPU; FLOPs ignore elementwise operations) |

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

## 8. Search at library scale (`--dse`, v2.14.0, off by default)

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
