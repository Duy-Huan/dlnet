# agent.md — Planned architecture of DLNet

> A **general** framework that automatically designs deep learning networks: the input is **any data** (tabular, time series, images, hyperspectral images (HSI), signals, tensors…). DLNet **analyzes the data, assembles and compares many architectures on its own**, then returns a **ranked Top-K list of PyTorch baselines** (top1, top2, …) that the user takes away for full training. Goal: replace manual trial and error, save time, and find the baseline with the highest accuracy.
> Theoretical basis: *Modular Deep Learning* (Pfeiffer, Ruder, Vulić, Ponti — arXiv:2302.11529).

---

## 1. Goals & scope

| | Content |
|---|---|
| **Input** | Data + labels (+ task type, or `auto` so DLNet detects it) + budget (GPU time, VRAM, parameters) + `K` (number of baselines wanted). |
| **Output** | **Top-K baselines**, ranked, each a self-contained PyTorch package (`model.py`, `config.yaml`, `train.py`, `report.md`, tests) + a comparison `leaderboard` + a suggested full training recipe (see §12.3). |
| **Generality** | The core (spec, registry, search, evaluation, packaging) does not depend on the data type; each data type is a **domain plugin** (§14). HSI is the first plugin, not the only scope. |
| **Core value** | **Automating manual trial and error**: one command yields Top-K baselines with evidence, saving the time of proposing baselines (§12). |
| **Approach** | (1) Analyze the data → (2) estimate "complexity" & structure → (3) choose the architecture family + modules → (4) search configurations in a constrained space → (5) package. |
| **Out of scope** | Writing papers, guaranteeing scientific novelty; data collection; large-scale from-scratch NAS; LLM training. |

### Important note about the paper
Paper 2302.11529 is a **survey of modular deep learning**, *not* an AutoML algorithm or tensor decomposition. We use it as a **standardized design language**: every network is described by four independent axes
**Computation · Routing · Aggregation · Training setting**. The *estimation* part (profiling, scaling law, tensor rank) and *unfolding* are DLNet's own contributions, layered on this frame.

---

## 2. Mapping the paper's framework → DLNet architecture

A module parameterizes a function per the paper: `y = g_γ( { f_i(x) · r_ρ(x)_i } )`.

| Axis (paper) | Choices in the paper | Role in DLNet |
|---|---|---|
| **Computation `f`** | Parameter composition (LoRA, sparse/masks, intrinsic dim.) · Input composition (prompt/prefix tuning) · Function composition (adapter, Compacter) · Hypernetwork | `ModuleZoo`: a library of standardized modules. **Added**: *Tensor-decomposed module* (CP/Tucker/TT/TR) and *Unfolded module*. |
| **Routing `r`** | Fixed · Learned (soft: MoE; hard: top-k, Routing Networks, PathNet) · Hypernetwork routing | `Router`: fixed when reliable metadata exists (domain/task/language), learned otherwise; with module-collapse protection. |
| **Aggregation `g`** | Parameter (weight merging, task arithmetic) · Representation (weighted avg, AdapterFusion) · Input (concat prompt) · Function (sequential/hierarchical) | `Aggregator`: chosen according to the network topology. |
| **Training setting** | Joint multitask · Continual · Parameter-efficient transfer (frozen backbone) | `TrainingRecipe`: tied to data constraints (few labels → PEFT; many domains → multitask/routing). |

Shortcut rules drawn from the paper (used as a *prior* for the recommender, to be validated experimentally):
- Need the lowest cost, "plug-in" replacement → **parameter composition** (LoRA, sparse).
- Extremely parameter-frugal, large backbone → **input composition**.
- Need the highest performance, accept extra parameters → **function composition** (adapter).
- Reliable metadata available → **fixed routing**; otherwise → **learned routing** + regularizer.

---

## 3. Overall architecture (pipeline)

```
  Data ──► [0 Plugin Router]  detect the data type → choose the domain plugin (§14)
                │                 (loader, split, metric, stem, preset, prior)
                ▼
          [1 Ingest & Profile] ──► DataProfile
                │
                ▼
          [2 Estimator]  (estimate complexity & structure)
     ┌──────────┬───────────────┬────────────────┬──────────────────┐
     ▼          ▼               ▼                ▼
 Capacity    Tensor-structure  Inverse-problem  Modularity est.
 (scaling)   (rank, unfolding) (physical model?) (domain/task)
     └──────────┴───────────────┴────────────────┘
                │  ProblemSpec
                ▼
          [3 Candidate Generator]  prior + preset + self-assembly from the Library (§13)
                │  tens to hundreds of valid candidates (already through the cost model)
                ▼
          [4 Search & Rank]  proxy → short-train → multi-seed (§12.3)
                │  ranking table ± std, "indistinguishable" groups
                ▼
          [5 Compiler]  ArchSpec ─► PyTorch nn.Module
                │
                ▼
          [6 Packager]  Top-K baseline packages + leaderboard + report
```

### 3.1 Ingest & Profile (`dlnet/data`)
Extract a `DataProfile`: modality, shape, sample size N, number of dimensions/channels, noise ratio, class imbalance, temporal/spatial dependence (ACF, FFT spectrum), sparsity, missing values, and **group metadata** (domain/task/language) if present. Includes a cache + consistency checks.

### 3.2 Estimator (`dlnet/estimate`) — "estimation via computational algorithms"
This is the part the user asked for: use **measurable algorithms**, not guesses.

1. **Capacity / difficulty**: 
   - Quick probe: train a small model at several levels of N (learning curve) → extrapolate the scaling law `L(N)=a·N^{-b}+c` to tell whether the data is "enough for a large model".
   - Intrinsic dimension (TwoNN / MLE), PCA/SVD spectrum → a reasonable hidden-layer width.
   - **Scaling exponent from intrinsic dimension** (Sharma & Kaplan, `ref/03_scaling-law-data-manifold_2004.10802.pdf`): when data is plentiful, loss versus parameter count follows `L ∝ N^{-α}` with `α ≈ 4/d` (d = intrinsic dimension). Use it as follows:
     1. Estimate `d` with TwoNN/MLE on (an embedding of) the data → `α̂ = 4/d`.
     2. In parallel, fit the empirical `α` from the learning curve; compare `α̂` with the measured `α` as a cross-check.
     3. From `α` derive **diminishing returns**: scaling parameters ×k only reduces loss ×`k^{-α}`; if `d` is large (α small) prefer smaller/compressed models, if `d` is small scaling up the model is effective. The result is a **recommended capacity** `N*` (parameters) fed into `ProblemSpec` as the default budget for Search.
     - Limitation: the formula is theoretical for the data-rich regime and cross-entropy/MSE loss; with small N use it only as a prior, always validate with short-train.
   - Zero-cost proxies (grad-norm, SynFlow, NTK condition number) for a preliminary ranking.
2. **Tensor structure** (`dlnet/tensor`):
   - Represent the data as an order-k tensor; compute the **mode-n unfolding** and the singular spectrum of each mode → estimate the **multilinear rank**.
   - Try CP / Tucker / Tensor-Train / Tensor-Ring; choose by reconstruction error vs. parameter count (energy threshold, or BIC/MDL).
   - Conclusion: *clearly low-rank* data → use decomposed layers (compress/initialize); *not* → keep dense.
3. **Is there a forward model?** (inverse problems: image restoration, sensor compression, sparse coding, source separation, matrix/tensor completion…): if a known or learnable operator `A` exists → a **Deep Unfolding** candidate (§5).
4. **Modularity**: if domain/task groups exist → check the distribution across groups (MMD/divergence) to decide between separate modules + routing or a shared network.

The `ProblemSpec` output (JSON) contains: modality, N, intrinsic-dim, rank estimate, the `has_forward_model` flag, the `has_groups` flag, resource constraints.

### 3.3 Architecture Recommender (`dlnet/recommend`)
- **Stage 1 — Rule prior** (deterministic, explainable): a rule table from §2 + modality (image→CNN/ViT, sequence→TCN/Transformer/SSM, tabular→MLP/FT-Transformer/GBDT-like MLP...).
- **Stage 2 — Meta-learned** (once experimental data exists): regress from `ProblemSpec` → the performance of each `ArchSpec` (an internal benchmark results store, like meta-learning/AutoML warm-start).
- Returns a set of candidate `ArchSpec`s with reasons (input to the Search & Rank step, not the final result).

### 3.4 Search & Refine (`dlnet/search`)
- A **structured, small** space (4 axes × hyperparameters) instead of unbounded NAS.
- Algorithms: Bayesian Optimization / Successive Halving / evolutionary; evaluate with zero-cost proxies and then short-train.
- Multi-objective: accuracy, #params, FLOPs, latency → Pareto front; always respect hard constraints.
- Every run records seed, config, metrics (reproducibility).
- The final result is the **Top-K ranking table** per §12.3.

### 3.5 Compiler (`dlnet/compile`)
`ArchSpec` (YAML/dataclass) ⟶ `torch.nn.Module` through the registry. Each module registers `Computation/Router/Aggregator`. Includes static shape checks and a `torch.fx`/`torch.compile` smoke test.

### 3.6 Packager (`dlnet/package`)
Exports the result folder; each baseline is self-contained and depends only on PyTorch:
```
dlnet_out/
 ├─ leaderboard.md / leaderboard.json   # ranking, metric ± std, params, FLOPs, time
 ├─ profile.json                        # DataProfile + ProblemSpec
 ├─ reference/                          # results of the reference baseline set (§12.2)
 ├─ top1_<name>/
 │   ├─ model.py        # generated nn.Module, readable, with docstrings
 │   ├─ config.yaml     # ArchSpec + hyperparams + seed
 │   ├─ train.py        # training loop (+ eval) with the suggested recipe
 │   ├─ init.pt         # (optional) initialization from tensor decomposition / pretrained
 │   ├─ report.md       # why chosen, score ± std, cost, risks
 │   └─ tests/          # shape, forward/backward, reproducibility tests
 ├─ top2_<name>/ ...
 └─ topK_<name>/
```

---

## 4. Tensor decomposition in the framework

Two uses, kept separate:
1. **On the data** (analysis): the estimated rank → decides size/compression (§3.2).
2. **On the weights** (modules): replace dense/conv layers with decomposed forms.

| Decomposition | Used for | Notes |
|---|---|---|
| CP | Conv kernel, embedding | Very compact, but training is sensitive |
| Tucker | Conv / multi-mode layers | Balances compression and accuracy |
| Tensor-Train / Tensor-Ring | Large FC, embedding, attention proj. | Strong compression, scales well |
| LoRA (low-rank) | Parameter composition (paper) | The matrix special case of decomposition |

Relation to the paper: low-rank decomposition is itself a form of **parameter composition** (`θ ⊕ Δθ` with Δθ low-rank/tensor-factorized). DLNet generalizes LoRA → **Tensor-LoRA** as a `Computation` module.

### Tensor-LoRA: basis and design
Tensor-LoRA = an adapter/delta-weight parameterized by a tensor structure instead of the matrix pair `B·A`. Based on three sources in `ref/`:

| Source | Contribution used |
|---|---|
| **Tensorizing Neural Networks** (Novikov, 1509.06569) | Reshape a matrix `W ∈ R^{M×N}` into an order-d tensor (`M=∏m_k`, `N=∏n_k`) and represent it with **Tensor-Train**; the parameter count drops from `MN` to `∑ r_{k-1} m_k n_k r_k`. Used for large FC/projection layers. |
| **Tensor Ring** (Zhao, 1606.05535) | A ring of tensor cores, without TT's fixed boundary rank → flexible parameterization, invariant under circular permutation; used when TT is rank-bottlenecked at both ends. |
| **Compacter** (Mahabadi, 2106.04647) | A low-rank adapter in the form of a **sum of Kronecker products** `W = ∑_i A_i ⊗ (u_i v_iᵀ)`, sharing `A_i` across layers → extremely few parameters; the design pattern for sharing tensor cores across many adapters/modules. |

`TensorLoRA` module design:
- `Δθ = TT/TR/Kronecker(cores)`, `θ_eff = θ_frozen + (α/r)·Δθ`; frozen backbone (training setting = parameter-efficient transfer).
- Control parameters in `ArchSpec`: `format ∈ {lora, tt, tr, kronecker}`, `factor_shape` (how to reshape), `rank` (or a list of ranks), `share_cores` (Compacter style).
- Choose `format` using the estimate in §3.2: if the weight/transform matrix has a singular spectrum that decays fast across several modes → TT/TR; otherwise keep LoRA (matrix).
- Initialization: decompose the pretrained weights (TT-SVD / TR-SVD) when available, otherwise use a small initialization so that `Δθ ≈ 0`.
- Mandatory tests: `Δθ` is reconstructed with the right shape; parameter count matches the formula; gradients flow through every core; with a large enough `rank` it can reproduce standard LoRA.
- Known risks: compressing CNNs with TT/TR easily loses accuracy, CP is prone to numerical instability (see `ref/04_stable-lowrank-cp-cnn_2008.05441.pdf`) → default to TT/TR for FC/projection, Tucker for conv, CP only with a stabilization step.

### M7 measurements (`python scripts/bench_tensor.py`, scikit-learn digits, 3 seeds, 40 epochs)
Available: `dlnet/tensor_lora.py` (`TensorLoRALinear` with `lora`/`tt`/`tr`/`kronecker`, `apply_tensor_lora`, `merge_tensor_lora`, `tt_svd`), `dlnet/tensor.py` (`hosvd`, `multilinear_rank`, `compress_report`), the `tr_linear` zoo op and the `tr_resmlp` family in `dlnet/zoo/families.py`. The LoRA (eq. 3), Compacter (eq. 5) and Tensor Ring (eq. 1) formulas were checked against the PDFs in `ref/`; TT-SVD and HOSVD were written from memory, with closed-form-answer tests.

**A. Weight compression** (ResMLP width 256, depth 2, 10 classes):

| Hidden layer | Parameters | Reduction | Test accuracy | Loss vs. dense |
|---|---|---|---|---|
| dense (`resmlp`) | 283,914 | 0% | 0.9755 ± 0.0044 | 0 |
| `tt_resmlp` r=16 | 54,538 | 80.8% | 0.9774 ± 0.0034 | −0.0018 |
| `tt_resmlp` r=4 | 29,962 | 89.4% | 0.9719 ± 0.0046 | +0.0036 |
| `tr_resmlp` r=4 | 54,538 | 80.8% | 0.9764 ± 0.0051 | −0.0009 |
| `tr_resmlp` r=2 | 29,962 | 89.4% | 0.9755 ± 0.0022 | 0.0000 |
| `lowrank_mlp` r=16 | 27,658 | 90.3% | 0.9792 ± 0.0026 | −0.0036 |

All differences fall within the standard deviation across seeds: 80–90% compression does not measurably reduce accuracy on this dataset. Plain low-rank (matrix) matches TT/TR, so there is no evidence yet that TT/TR beat low-rank.

**B. Tensor-LoRA** (pretrain on digits 0–4, adapt to 5–9 with 100 labels, frozen backbone, the new head always trained):

| Method | Trained parameters | Test accuracy on 5–9 |
|---|---|---|
| train from scratch | 41,989 | 0.9508 ± 0.0118 |
| full fine-tune | 41,989 | 0.9235 ± 0.0279 |
| head only | 645 | 0.5647 ± 0.0498 |
| LoRA r=4 | 3,461 | 0.7978 ± 0.0648 |
| TT r=4 | 3,973 | 0.8142 ± 0.0491 |
| TR r=2 | 3,973 | 0.8342 ± 0.0670 |
| Kronecker n=2, r=1 | 1,373 | 0.6321 ± 0.0545 |

Honest conclusion: with a small backbone pretrained on 5 digits, pretraining **does not help** (training from scratch is best) and every adapter falls 9–30 points short of full fine-tuning. TT/TR match LoRA at the same parameter count (differences within noise). This measurement only confirms that the module runs correctly; evaluating Tensor-LoRA properly needs a large pretrained backbone, which DLNet does not have yet.

**C. HOSVD** (48×48×40 synthetic block, Tucker rank (6,6,4) + 5% noise): keeping 99% of the energy per mode recovers exactly the rank [6,6,4], stores 0.95% of the elements, relative error 0.050 (theoretical bound 0.081). HOSVD is **not yet** used as preprocessing in the HSI plugin: the spatial factors would have to be fit on the whole image, including test pixels, which violates the "fit on train only" rule.

---

## 5. Deep Unfolding (when needed)

Activation condition: `has_forward_model = true` (an inverse problem / structured iterative optimization).
- Choose the underlying iterative algorithm: ISTA/FISTA, ADMM, Proximal Gradient, AMP, Unrolled Gradient Descent, (for tensors) **iterative tensor completion/ALS**.
- Each iteration → one **layer**; the parameters (step, threshold, operator) become **learnable**, and can be shared or separate per layer.
- The number of layers `K` is chosen by Search according to the compute budget.
- In the paper's framework: unfolding is **sequential function composition** (sequential aggregation); the learnable parameters can be generated by a hypernetwork.
- Benefits: few parameters, interpretable, fast convergence; accompanied by a comparison against the original iterative algorithm as a baseline.

### M8 measurements (`python scripts/bench_unfold.py`)
Available: `dlnet/unfold.py` (`ista`, `fista`, `LISTA` as weight-coupled LISTA-CP following Chen et al., arXiv:1808.10038 equation 10, checked against the PDF; FISTA written from memory), the command `dlnet unfold --data problem.npz --layers 4,8,16` (the `.npz` file holds `A` m×n, `Y` N×m, `X` N×n). The untrained network **equals exactly** K ISTA iterations (tested), so every improvement comes from learning.

Protocol: 60/20/20 split; ISTA and FISTA run **exactly K iterations** with λ tuned on validation (19 values); LISTA is trained end-to-end (Adam, MSE, cosine, keeping the best weights on validation), 3 seeds; it "wins" when mean + std on test is lower than the better classical solver.

Synthetic data m=64, n=128, 10% nonzero entries, SNR 30 dB, 3000/1000/1000 samples, 60 epochs (test NMSE in dB, lower is better):

| K | Parameters | LISTA | ISTA same K | FISTA same K | Gain | Beats both |
|---|---|---|---|---|---|---|
| 4 | 32,772 | −9.39 | −2.79 | −3.14 | +6.25 dB | yes |
| 8 | 65,544 | −11.43 | −4.11 | −5.68 | +5.75 dB | yes |
| 16 | 131,088 | −13.39 | −5.99 | −10.05 | +3.34 dB | yes |

The standard deviation across seeds is < 0.01 dB because initialization is deterministic (W = A/L); the seed only changes the batch order. Limits: a single synthetic problem, a single noise level; the advantage shrinks as K grows (FISTA catches up); classical solvers run to convergence (large K) were not compared. Not yet available: ADMM/AMP, support selection (LISTA-CPSS), the paper's layer-wise training schedule, and function-form operators A (blur, MRI).

---

## 6. Proposed repo structure

```
DLNet/
 ├─ agent.md  README.md  pyproject.toml
 ├─ dlnet/
 │   ├─ cli.py (+ cli_util, cli_tools, cli_schema)   # parser and dispatch; the pipeline is design_run.py
 │   ├─ core.py, search.py, proxies.py, seeds.py, hparams.py, objectives.py, surrogate.py, meta.py
 │   ├─ export.py, inference.py, generate.py, standalone.py   # packages, verdict, templates copied into packages
 │   ├─ plugins/     # tabular / arrays / hsi / hsi_sr (loader, split, metric, stem, preset, prior)
 │   ├─ zoo/         # module registry (ops_*.py), grammar (space.py), presets, cost model, families (see §13)
 │   ├─ paper.py, paper_import/   # paper cards and the importer
 │   ├─ tensor.py, tensor_lora.py, unfold.py, unfold_run.py
 │   ├─ mcp_*.py, service.py, ui_server.py, ui/   # MCP server (HTTP and stdio), shared job layer, dashboard
 │   └─ trials.py, sweep.py, report.py, envsetup.py, colab*.py   # Training Lab
 ├─ benchmarks/      # standard datasets + reference baselines
 ├─ examples/
 └─ tests/
```

Technology: Python ≥3.10, PyTorch, `tensorly` (+`tensorly-torch`) for decomposition, `optuna` for search, `pydantic` for spec, `pytest`.

---

## 7. Core data contract (abridged)

```yaml
# ArchSpec
backbone: {family: transformer|cnn|mlp|ssm|unfolded, depth: 6, width: 256}
computation:
  type: parameter|input|function|tensor_decomposed|unfolded
  method: lora|adapter|prefix|tucker|tt|ista|admm
  rank: 16
routing:      {type: fixed|learned, mode: soft|hard, top_k: 2}
aggregation:  {level: parameter|representation|input|function, mode: avg|attention|sequential}
training:     {setting: multitask|continual|peft, lr: 3e-4, epochs: 30}
constraints:  {max_params: 5e6, max_latency_ms: 20}
```

---

## 8. Implementation roadmap

Principle: **general core first**, validate end-to-end early on small cheap data (tabular), then add plugins; HSI is a high-priority plugin.

| Milestone | Content | Completion criterion |
|---|---|---|
| **M0** | Repo skeleton, `ArchSpec/ProblemSpec`, module registry, compiler, plugin interface (§14) | Generate a model from YAML, tests pass |
| **M1** | **General end-to-end**: tabular plugin + MLP/ResNet-MLP/FT-Transformer candidate set + proxy → short-train → **export Top-K + leaderboard** | `dlnet design --data x.csv --topk 3` produces 3 runnable baseline packages |
| **M2** | **HSI plugin**: loader, leakage-proof split, presets 1D/2D/3D-CNN + HybridSN-style + Tucker-2 decomposed CNN, OA/AA/Kappa metrics | **Done (v0.2.0)**: real runs on Indian Pines, Pavia University; ranking over 3 block splits (`--cv-splits`, §9 item 7) |
| **M3** | Full evaluation protocol (§12.2–12.3): multiple seeds, "indistinguishable" groups, acceptance rules | **Done (v0.2.0)**: reproducible report, val and test both have ± std across seeds and splits |
| **M4** | Extended library + grammar-based self-assembly (§13): SSRN, Transformer, Mamba/SSM, ResNet/ConvNeXt block | **Core done (v0.3.0)**: typed registry + grammar in `hsi_lib.py`, tests generate ≥20 valid candidates. Not yet: Mamba/SSM, ViT/Swin |
| **M5** | Cost model + time savings: zero-cost proxy (per §16.1), successive halving, cache, resume; **hyperparameter estimate (LR range test, noise scale) already available, §16.2** | **Measurable part done (v0.4.0)**, see §16.3: successive halving cuts time by 50–70% (synthetic data), same top-1 on tabular, differs within noise on HSI; the proxy is informational only because it does not yet beat parameter counting; cache for the multi-seed stage. Not yet: FLOPs/VRAM, resume for successive halving |
| **M6** | Estimator: intrinsic dim → capacity, tensor rank | **Measurable part done (v0.5.0)**, see §16.4: two estimators (TwoNN, MLE) with standard deviation across subsamples and a `stable` flag; measured on 5 known-answer sets and 5 real sets. Not yet: evidence that `capacity_hint` correctly predicts the best width (so informational only) |
| **M7** | Tensor: Tucker/HOSVD preprocessing, TT/Tucker/TR layers, Tensor-LoRA | **Module and measurements done (v0.6.0)**, see "M7 measurements" in §4: TT/TR layers compress 81–89% of parameters, losing ≤0.4 accuracy points (within noise) on digits. Tensor-LoRA has all 4 formats but is **not yet wired into `design`** (DLNet has no pretrained backbone) and in the small measurement did not beat training from scratch. HOSVD is not yet used as HSI preprocessing |
| **M8** | Deep unfolding (when a forward model exists) | **Done for the linear sparse problem (v0.7.0)**, see "M8 measurements" in §5: the `dlnet unfold` command, LISTA-CP beats ISTA and FISTA (λ tuned) by 3.3–6.3 dB at the same number of iterations K on synthetic data. Not yet: ADMM/AMP, support selection, implicit operators A (images), real data |
| **M13** | Port the missing groups: graph, id/recommender, autoencoder/VAE, GAN, Mamba-2; cost model; merge the old families | **Done (v0.11.0–v0.12.0)**, see §13.7. Not yet: CVAE, pairwise loss (BPR), conditional GAN/FID, large graphs (dense), learnable-edge graphs |
| **M14** | Image blocks from official libraries (timm, smp, MONAI, torchvision); numerical cross-check of blocks written from memory | **Done (v0.13.0)**, see §13.8 |
| **M25** | Milestone 4 after the audit: TabM, PLR, PatchTST, iTransformer (pretrained blocked by the network) | **v0.23.0**; numerical cross-check 7/7 match on CI (§9.7) |
| **M26** | Frequency-domain modules (FFT/iFFT): GFNet, AFNO, FNO, FFC, FcaNet, FNet; Fourier filtering along the spectral axis for HSI; 7 new HSI families | **v0.24.0**; 11/11 blocks bit-identical to the original code (CI), measured on Indian Pines (§9.8) |
| **M27** | v1.0: 33 ops and 17 new families (2023–2025) per the survey `qa/reports/v0.24.0/module-survey.md` (new attention/normalization/convolution; HSI Mamba/Transformer; RealMLP; TimeMixer/TimeXer/xLSTM/Gated DeltaNet; GraphGPS/Polynormer/SGFormer; FinalMLP/DCNv3/WuKong; KAT; MambaVision) | **v1.0.0**; numerical comparison with the original code on CI (§9.9) |
| **M24** | Milestone 3 after the audit: modern training recipe, packages with `model.pt`/`predict.py`/export, error messages | **Done (v0.22.0)**, see §9.6 |
| **M23** | Milestone 2 after the audit: budget allocation (SH split evenly per rung, evolution gating, finalist rerun, `--hparams auto`, drop hand-set priors) | **Done (v0.21.0)**, see §9.5 |
| **M22** | Milestone 1 after the audit: fix wrong results (Hyperband, failed candidates, same-epoch ranking, single-run noise, roles, verdict, warnings) | **Done (v0.20.0)**, see §9.4 |
| **M21** | GPU: `--device`, mixed precision (`--amp`), `channels_last`, exported packages use the GPU (§18 P1 item 1) | **Code done (v0.19.0), not yet measured on a real GPU**, see §9.3 |
| **M20** | Stability (§18 P0 items 1–3): the seconds budget is respected, `--threads`, standard JSON | **Done (v0.18.0)**, see §9.2 |
| **M19** | Regression tests for all of dlnet (coverage 90% → 97%, CI has a 95% floor), reproducible per-epoch budget, fixes for found bugs; upgrade roadmap | **Done (v0.17.0)**, see §9.1, §18 |
| **M17** | Learn the mapping data features → seeds: zero-shot ZAP surrogate, meta-dataset of 14 built-in image sets | **Done (v0.16.0)**, see §16.6 |
| **M18** | Optional AI: advisor calling Claude Code / Codex / Gemini CLI; MCP server `dlnet mcp` | **Done (v0.16.0)**, see `doc/ai-advisor.md`. Effectiveness with a real AI not yet measured |
| **M16** | Optimization objective (`--objective`: accuracy, params, flops, balanced, pareto); the `doc/` documentation set and version-based update rules | **Done (v0.15.0)**, see §17, `doc/` |
| **M15** | Image data analysis (data card), context, seed selection, Hyperband, aging evolution, portfolio, SNIP/ZiCo/vote | **Done (v0.14.0)**, see §16.5. Measured: the prior does **not** yet predict ranking; the default keeps every candidate |
| **M11** | Refactor the core into a typed module store `dlnet/zoo/` shared by all plugins + composition grammar + architecture evolution; gather modules from GitHub repos | **Core done (v0.10.0)**: §13.6; 54 ops from 6 repos, 14/14 blocks cross-checked against torchvision match; zoo-vs-old-families measurements in §13.6. Not yet: fully converting the old families into presets (still parallel), `graph`/`ids` types, pretrained weights |
| **M10** | Block library from 4 GitHub repos (§13.5), `image_classification` and `image_segmentation` plugins | **Done (v0.9.0)**: `dlnet/blocks.py` + `THIRD_PARTY.md`; measurements in §14.4. Not yet: pretrained, augmentation, real segmentation data |
| **M9** | Image and time-series plugins; a recommender that learns from the results store (meta-learning) | **Plugins and recommender exist (v0.8.0), the 80% criterion is NOT met**, see §14.3: the `image` (cnn, resnet, vit) and `timeseries` (tcn, gru, ts_transformer) plugins run end-to-end on synthetic data; the kNN recommender guesses the best family within the top 3 on 7/12 tabular datasets (58%, random 51%). Not yet: Mamba/SSM, ConvNeXt for images, real image/sequence data, a large enough results store |

---

## 9. Risks & decisions to settle

1. **Scope**: a general framework organized by plugin. Suggested plugin order: tabular (fast core validation) → HSI (your research priority) → image → time series. **To settle**: this order and the validation datasets.
2. **Level of automation**: run the whole pipeline automatically within the budget; full training is done by the user on the Top-K (the optional `--finalize` lets DLNet fully train top1).
   - **Ranking is only an estimate**: the ranking is based on budget-limited training; after full training, closely ranked entries may swap places. Hence we return Top-K rather than a single model.
3. **Reliability of estimates**: zero-cost proxies do not always correlate with performance → always validate with short-train.
4. **The paper is a survey**: it has no ready-made architecture selection algorithm; the rule prior in §2 is a hypothesis to be validated with internal benchmarks.
5. **Unfolding** only makes sense when a forward model exists; otherwise skip it (do not force it).
6. **Reproducibility & licensing** of datasets/pretrained models.
7. **Noisy ranking under block splits** (found from real runs on Indian Pines/Pavia University): the validation set consists of only a few image blocks, so the validation score deviates far from the test score (e.g. Pavia: top1 by validation 0.963 but test 0.859, lower than rank 3 at test 0.886). The std across seeds does not reflect this noise. **Implemented (v0.2.0)**: finalists are trained on several different splits (`--cv-splits`, default 3 for block splits; run i uses seed i on split i), and reference baselines are averaged over the same splits. This is a repeated split, not a k-fold that covers the whole image; successive halving still runs on a single split. Since v2.20.0 the default is `--split disjoint` (every class in every part, a shared test set for the extra splits).
8. **Block splitting loses much data and many classes**: 41–51% of labeled pixels are dropped at the margins, and some classes are absent from train or test. A more class-balanced block selection strategy or block-wise k-fold is needed. **Fixed in v2.20.0** by `--split disjoint` (BUG-331): `qa/reports/2.20.0/hsi-splits.md`.

9. **Audit results (regression tests lock each bug, `tests/test_regression.py`)** — fixed: (a) budget exhausted before the first rung → `IndexError`; (b) time running out mid-rung → candidates left behind kept their old score and were ranked alongside candidates trained for more epochs; (c) `--out` was `rmtree`d entirely (deleting unrelated files too); (d) imputing missing data with the median of all rows (test leaking into train), now uses the train median; (e) rows with missing labels were not dropped; (f) an empty split (data too small, block larger than the image) crashed `evaluate` with a confusing message, now reports a clear error; (g) no candidate could be generated → `IndexError`, now a clear error; (h) classes with ≥3 samples could be absent from val/test, now always present in every split. Not yet fixed: the time budget is still only checked between candidates; the limitations in items 7–8.

---

### 9.1 Audit v0.17 (covering all of dlnet) and findings
Measured with `coverage` (including CLI commands in subprocesses): **90% → 97%**, 590+ tests; CI has a `coverage` job with a 95% floor. **v1.9.0: 100%, floor 100%** (2,170+ tests); only lines that need a CUDA GPU or Windows are marked `# pragma: no cover - <reason>`. From v2.9.0 the floor counts branches too (`branch = true`: 21,330 statements and 6,180 branches, none missed). New code must come with tests that cover everything, including rejection branches.
- **Results depended on machine speed (fixed)**: every budget is in seconds, so 2 e2e tests asserting quality (time series, segmentation) went red on slow machines (under coverage). Added a per-epoch budget `--budget 400ep` (`dlnet/clock.py`): the same command gives the same leaderboard on every machine; the quality tests switched to epochs.
- **Crash (fixed)**: an advisor failing on the first call but answering in the evolution round made `design` crash (`None.setdefault`).
- **Doc/code mismatch (fixed)**: the CLI help said `autoencoder` but the alias did not exist.
- **Numerical warnings (fixed)**: constant / duplicate-point data gave 0/0 in TwoNN and `pca_dims_for_95pct_energy` > number of features.
- **Still open** (moved to §18): the seconds budget is exceeded (30 s runs take 35–138 s: baselines, data card, proxies are not bounded; HistGradientBoosting takes 0.07 s when idle but 11.6 s when the machine is busy because OpenMP threads contend); `NaN` is written into `profile.json` (non-standard JSON); no GPU use; `gan_data.py` is a copy of `gan_run.py` in the GAN package (a matching test exists, but they can still drift).

### 9.2 Stability v0.18 (M20): measure first, fix, measure again
4-CPU machine; image data 600 samples 16×16 and a 2000×20 table (`--budget 30s`).
- **Hang from OpenMP thread contention (fixed)**: 4 `design --budget 30s` commands run simultaneously on v0.17 were still stuck in `HistGradientBoosting` after **10 minutes** (py-spy: `run_reference` → `TreePredictor.predict` / `TreeGrower`). Measured separately: 4 processes × 4 threads did not finish in 300 s; 4 × 2 threads 1.0–1.3 s; 4 × 1 thread **0.2 s**. `OMP_WAIT_POLICY=PASSIVE` also removes the hang (0.8–1.6 s) but slows things down when the machine is idle (HistGradientBoosting 0.69 → 5.7 s, torch 0.57 → 1.0 s), so it is not used. Fix: `--threads` (`dlnet/threads.py`) limits torch, OpenBLAS, both OpenMPs (threadpoolctl) and the random forest `n_jobs` for the whole run; the default = the number of CPUs granted minus the CPUs used by other processes (`/proc/loadavg`), at least 1. After the fix: 4 simultaneous commands take **30.2–31.3 s**.
- **Training starting close to the deadline (fixed)**: previously a run was started if the clock was still before the deadline, so it could end far past the deadline (a 30-epoch rung, the multi-seed stage, hyperparameter estimation 11.8 s when ~6 s remained). Now `search.Pace` forecasts the cost (seconds/epoch measured on the trainer itself; for untrained candidates, from FLOPs) and only starts when the forecast ends before the deadline; the first run always runs. With `--budget 60ep` the number of epochs trained is ≤ 60 (before: ≤ 96).
- **Budget report**: the `budget` block in `leaderboard.json` and the "Budget" section in `leaderboard.md`: seconds and epochs per stage (load, reference, generate, proxies, seed_selection, search, evolution, hparams, export), thread count, % overrun; a warning when over by > 10%. Measured: at 30 s, the pre-search steps take ~13 s (candidate generation + costing ~5 s); this is where further optimization is needed.
- **Standard JSON (fixed)**: duplicate samples gave intrinsic dimension `NaN`, written to `profile.json` as a `NaN` token (not JSON). Every file DLNet writes now goes through `dlnet/jsonsafe.py` (`NaN`/`inf` → `null`, `allow_nan=False`).
- Tests: `tests/test_stability.py` (3 tests red on v0.17 code, green after the fix).

### 9.3 GPU v0.19 (M21): what can and cannot be checked
The development environment and CI **have no GPU**, so there are no speed or accuracy measurements on a real GPU. Instead:
- **Device mismatch bugs**: the `meta` device rejects CPU tensors mixed with its own, like CUDA does (only 0-dim CPU scalars are allowed). Every candidate of the 8 plugins (441 architectures: 63 image, 73 segmentation, 46 reconstruction, 49 sequence, 55 graph, 22 recommender, 70 HSI, 63 tabular) runs `forward` in both train and eval modes on `meta` without error; `Trainer.fit` runs fully on `meta` (data is copied over, the optimizer runs). Test: `tests/test_device.py` (samples the zoo grammar for 6 tensor types).
- **Mixed precision**: bf16 and fp16 autocast (with `GradScaler`) run on CPU; on test data all three precisions reach the same validation (0.68). On CPU they are slower than float32 (80 epochs: float32 45 s, bf16 64 s, fp16 315 s), so `auto` keeps float32 on CPU.
- **Unchanged on CPU**: the same command with `--threads 2` gives a leaderboard bit-identical to v0.18.0 (image and tabular).
- **Not done**: the `gan` and `unfold` commands still run on CPU only; the proxies, data card, and surrogate run on CPU (small); `torch.compile`; multi-GPU. The VRAM estimate (`--max-vram`) has not yet been checked against a real GPU.
- To do once a GPU is available: measure speed against CPU on a few datasets, compare bf16 accuracy with float32 at the same epoch budget, compare the estimated VRAM with `torch.cuda.max_memory_allocated`.

### 9.4 Milestone 1 after the audit (M22, v0.20): fix wrong results
Per `qa/reports/v0.19.0/SUMMARY.md` items S1–S6, each with a test in `tests/test_audit_fixes.py`:
- **S1** Hyperband crashed when the epoch budget ran out exactly at the deadline: a new bracket only opens when `now < deadline`; a bracket that cannot train anyone is skipped. The reproduction command (`mnist14 --budget 150ep --seeds 16 --scheduler hyperband --evolve 0`) now finishes.
- **S2** Isolate failed candidates: an exception, a NaN/inf loss in every batch of an epoch (`core.Trainer.fit` skips steps with a non-finite loss and raises `FloatingPointError` when a whole epoch is like that), or a non-finite validation score → the candidate is dropped and recorded in `failed_candidates`; stop only when every candidate fails.
- **S3** Rankings mixing epoch counts: `search.equalize` keeps training models with fewer epochs up to the highest level if the budget allows; `search.final_order` ranks the higher-epoch group first; the leaderboard has `epochs` and `runs` columns; the Pareto front is only over the highest-epoch group. Measured on fashion14 150ep: 3 models were raised from 4 to 12 epochs, Top-3 all at 12 epochs.
- **S4** Single-run noise: `search.sampling_noise` (accuracy: √(p(1−p)/n); RMSE: RMSE/√(2n); MSE: MSE·√(2/n)) is the floor for ± and for the groups; the hyperparameter acceptance rule uses the same floor; a warning when `runs` = 1. Since v2.20.0 two models are compared on the samples both share (`dlnet/paired.py`, BUG-329, BUG-330): the verdict, the groups and the hyperparameter rule need a difference beyond the spread of the runs AND a 95 % paired bootstrap interval off 0; the error of one score is only the floor for the ± of a row and for single runs.
- **S5** Roles: `best-small` only when smaller than top-1; `most-stable` only when every model has ≥ 2 runs.
- **S6/R1/R2** Columns mixing numbers and strings are read as numbers (odd values become missing) with a warning; a text column with > 50 values warns; a wrong `--target` reports clearly; HSI `--split pixel` warns about spatial leakage; the verdict has a noise threshold on test and noise for regression.
- The leaderboard **Warnings** section gathers the warnings above, plus "top-1 was only trained for < 12 epochs".

### 9.5 Milestone 2 after the audit (M23, v0.21): use the budget in the right place
Changes: each successive-halving rung gets an equal share of the budget (Jamieson & Talwalkar, Algorithm 1), finalists are topped up from the previous rung when the last rung is short of candidates; evolution only runs when a child can reach 12 epochs; `more_runs` reruns the best finalist when budget remains; `--hparams auto` (only finalists with ≥ 2 runs), the estimated cost counts toward the epoch budget, suggested LR = minimum/10; the hand-written prior gets weight 0 when a surrogate exists.

**A/B measurement** v0.20.0 vs. v0.21.0, default configuration, `--budget 150ep --threads 1`, mnist14 / fashion14 / digits × seed 0, 1:
| | v0.20.0 | v0.21.0 |
|---|---|---|
| epochs of Top-3 | 12, 12, 12 | **30, 30, 30** (all 6 runs) |
| top-1 test, difference new − old | | +0.005, −0.022, +0.039, +0.010, −0.003, +0.003 (mean **+0.005**, sd 0.02; 4/6 positive) |

Honest conclusion: Top-K is trained 2.5 times deeper so the ranking is closer to the full-training result; test accuracy shows **no meaningful difference** at this budget. The first version (without finalist top-up) exported only 1 model: fixed before release. With a 150-epoch budget, `more_runs` usually has no room left (top-1 still has 1 run).

### 9.6 Milestone 3 after the audit (M24, v0.22): better output networks, ready-to-use packages
- **Training recipe** (`--recipe modern`, default): augmentation for images (shift of up to 1/8 of the side; horizontal flip for color images and segmentation, the mask flipped together with the image; a single integer-pixel affine sampling on the device) and label smoothing 0.1; `train_full` 5% warm-up then cosine. Not done: EMA, mixup/cutmix, augmentation for time series.
- **A/B measurement** `--recipe plain` vs. `modern`, default, `--budget 150ep --threads 1`, top-1 test:

  | | seed 0 | seed 1 |
  |---|---|---|
  | CIFAR-10 3k (color 32×32) | 0.479 → **0.584** (+0.105) | 0.487 → **0.587** (+0.100) |
  | fashion14 (gray 14×14) | 0.863 → 0.836 (−0.027) | 0.821 → 0.828 (+0.007) |
  | digits (8×8) | 0.997 → 1.000 | 1.000 → 0.995 |

  Conclusion: +10 points, stable, on natural color images; on very small gray images it is neutral (within noise). `modern` is the default because no meaningful harm was seen.
- **Exported package**: `train.py` runs from any directory, saves `model.pt` + `preprocess.json` (each data-building function writes a `preprocess` block); `predict.py` + `inference.py` predict new files in the original label units for all 8 data types (`tests/test_package_inference.py`); `--export model.pt2` (torch.export, no extra package needed) or `.onnx` (needs onnx, onnxscript).
- **Error messages**: the router does not send a sample/label-style `.npz` to HSI and lists the arrays; a missing file; a badly formatted `--max-*`; a limit that eliminates every candidate (naming the smallest candidate); a wrong `--target` suggests a near-matching column; the leaderboard records the number of candidates actually trained (`search_coverage`) and warns when Top-K falls short.
- Docs: install CPU torch first, Python 3.10–3.13, the requirements of each package type (F1, F3).

### 9.7 Milestone 4 after the audit (M25, v0.23): new strong families; what is blocked
- **Added** (`dlnet/zoo/ops_modern.py`, written following the official code, keeping parameter order for cross-checking): TabM (BatchEnsemble with k members, `ensemble` head: one output layer and one loss per member, prediction = mean of probabilities), PLR(lite), PatchTST (RevIN, patches, channel-independent encoder, BatchNorm, residual attention), iTransformer (each variate is a token). New families: tabular `tabm`, `tabm_plr`; sequence `patchtst`, `itransformer`. `core.members` / `proxies` / `hparams` handle multi-member outputs.
- **Measured** (same split, 60 epochs tabular / 30 epochs sequence, lr 1e-3, 3 seeds, out-of-repo `scripts` file `fam_ab.py`): mean test
  - breast_cancer: MLP 0.977, ResMLP 0.980, TabM 0.980, TabM+PLR 0.977 (within noise);
  - wine: MLP 0.957, TabM 0.974, **TabM+PLR 1.000** (3/3 seeds);
  - diabetes (−RMSE): MLP −56.1, ResMLP −59.0, TabM −56.0, TabM+PLR −55.9 (within noise);
  - ts_freq (synthetic): TCN 1.00, old ts_transformer **0.37**, PatchTST 1.00, iTransformer 1.00.
  Conclusion: TabM is no worse than MLP, PLR helps on wine; for sequences, the two new families fix the weakness of the old Transformer. Only one sequence set (synthetic), so it does not generalize.
- **Numerical cross-check against the original code** (`scripts/verify_modern.py`, run on GitHub Actions because the development environment does not allow running code downloaded from outside; workflow `verify-modern.yml`): **7/7 match** after the v0.23.0 release — TabM, PLR, PatchTST bit-identical, iTransformer differs by ≤ 4.8e-7 ([run](https://github.com/Duy-Huan/DLNet/actions/runs/43025944848)). Table: THIRD_PARTY.md.
- **Blocked by the network (not done)**: pretrained models (timm/torchvision/DINOv2 weights, TabPFN) — download.pytorch.org, huggingface.co, dl.fbaipublicfiles.com return 403 through the proxy. **Not yet done**: model-based search (DEHB, PriorBand, LC-PFN); graph transformer, DCNv2, Mamba for HSI.

### 9.8 Frequency-domain modules (M26, v0.24): FFT → learned operation on the spectrum → iFFT
- **Rationale**: many recent HSI papers move the spectrum/space into the frequency domain (FFT), process there, then transform back. Standard blocks of this direction were added, written following the official code, in `dlnet/zoo/ops_freq.py`:
  - `global_filter`, `gfnet_block` (GFNet: a learnable complex filter over all frequencies, equivalent to a global circular convolution; 1/2/3-D and `seq`);
  - `afno`, `afno_block` (AFNO: block-diagonal complex MLP, soft-shrink);
  - `spectral_conv`, `fno_block` (FNO: keep the `modes` lowest frequencies, mix channels with a complex matrix);
  - `ffc_block` (FFC: a local 3×3 branch and a global Fourier branch that exchange information);
  - `fca` (FcaNet: SE with pooling by DCT coefficients);
  - `fnet_block` (FNet: the real part of a 2-D FFT replaces self-attention, for `seq`);
  - HSI (DLNet's own, not a port): `spectral_gf` (GFNet filtering along the **spectral axis**, with residual), `spectral_rfft` (Fourier coefficients of each pixel's spectrum as channels).
- **New HSI families**: `gfnet2d`, `fno2d`, `afno2d`, `ffc2d`, `fcanet2d`, `spec_fft2d`, `fourier_ss`; the spatial block of the composite model additionally gets `gfnet`, `fno`, `afno`, `ffc`, `fca`. The grammar uses the new ops on its own through the `block`/`attn`/`stem` tags.
- **Verification**: `scripts/verify_freq.py` (CI job `verify-freq`, original code pinned to a commit): GFNet, AFNO, FFC, FcaNet **11/11 bit-identical**. FNO/FNet have no runnable official PyTorch code: `tests/test_freq.py` checks them with closed-form answers (global filter = directly computed circular convolution; FNO keeps exactly the frequency corners; FNet = the real part of numpy's 2-D FFT; the DCT basis is orthonormal), plus bf16 autocast and `torch.export`.
- **Measured** (`scripts/bench_freq_hsi.py`): Indian Pines, same split per seed, 3 seeds, 40 epochs, width 64, depth 2, AdamW 1e-3, `train_full` recipe. Mean test OA ± std (AA):
  | Family | pixel, PCA 30 | pixel, all 200 bands (`--pca 0`) | spatial block, PCA 30 |
  |---|---|---|---|
  | `spec_fft2d` (new) | 0.9871 ± 0.0044 (0.974) | **0.9871 ± 0.0031 (0.984)** | 0.484 ± 0.039 |
  | `ffc2d` (new) | **0.9871 ± 0.0026** (0.951) | 0.9818 (0.868) | 0.497 ± 0.057 |
  | `fcanet2d` (new) | 0.9870 (0.932) | 0.9810 (0.843) | 0.461 ± 0.087 |
  | `resnet2d` (old) | 0.9864 ± 0.0029 (**0.982**) | 0.9855 ± 0.0016 (0.969) | **0.517 ± 0.043** |
  | `cnn2d` (old) | 0.9819 | 0.9784 | 0.420 ± 0.076 |
  | `gfnet2d` (new) | 0.9783 | 0.9731 | 0.513 ± 0.016 |
  | `fourier_ss` (new) | 0.9799 | 0.9717 | 0.437 ± 0.007 |
  | `afno2d` (new) | 0.9773 | 0.9650 | 0.454 ± 0.059 |
  | `fno2d` (new) | 0.9720 | 0.9360 | 0.496 ± 0.047 |
  | `convnext2d` (old) | 0.9692 | 0.9374 | 0.486 ± 0.056 |
  | `hybridsn` (old) | 0.8256 | 0.8575 | (not run) |

  Honest conclusion: **no frequency family beats ResNet beyond noise on OA**. What is worth keeping: `spec_fft2d` (Fourier coefficients of each pixel's spectrum), when all bands are kept, has OA on par with ResNet and a higher mean AA (0.984 vs. 0.969) but only on 2/3 seeds (seed 2: 0.975 vs. 0.978): suggesting it is better on small classes, not conclusive; `ffc2d`, `fcanet2d` are on par with ResNet at PCA 30; `gfnet2d` is the most stable under block splits (std 0.016). FNO and AFNO are worse than CNN on 9×9 patches (too few frequencies to model). Under block splits: every family 0.42–0.52 with noise ±0.02–0.09, indistinguishable. The families remain in the search space for Hyperband/evolution to choose from by data, with no preferential treatment.
- **Note**: FFT along the spectral axis is only meaningful when band order is kept (`--pca 0`); the FLOPs of the FFT itself are not counted by `cost.py`.

### 9.9 v1.0 (M27): fill out the block store following the 2023–2025 survey
- **Source**: the survey `qa/reports/v0.24.0/module-survey.md`. Every block was rewritten in pure torch following the official code, commit pinned; the source table and the places that differ from the original are in THIRD_PARTY.md, section v1.0. The store grew from 100 to 133 ops (33 new ops) plus 17 families; 80 families in total across 8 data domains.
  - **Drop-in** (`ops_next.py`): `gated_attn_block`, `diff_attn_block`, `dyt`, `rope_vit_block`, `wtconv`, `wtconvnext_block`, `uib`, `mobile_mqa`, `lsnet_block`, `star_block`, `efficientvit_block`, `msca`, `msca_block`. The grammar uses them on its own through tags.
  - **HSI** (`ops_hsi.py`): families `mambahsi`, `mambahsi_plus`, `ssftt`, `fahm`.
  - **Tabular / sequence** (`ops_domain.py`, `ops_seq2.py`): families `realmlp`, `timemixer`, `timexer`, `xlstm` (mLSTM), `gated_deltanet`.
  - **Graph / CTR** (`ops_graph2.py`): families `gps_net` (with RWSE), `polynormer_net`, `sgformer_net`, `finalmlp`, `dcnv3`, `wukong`.
  - **Image**: families `mambavision`, `kat` (GR-KAN).
- **Verification**: 5 CI jobs compare outputs with the original code after copying weights (THIRD_PARTY.md). `tests/test_v1.py` checks with closed-form answers:
  - the Haar wavelet reconstructs perfectly;
  - SKA equals the direct sum;
  - a one-step delta rule;
  - the causal mixers do not look ahead;
  - RWSE equals numpy matrix powers;
  - GAT gives 0 for isolated nodes as in PyG;
  - every new family trains, runs under bf16 autocast, and is `torch.export`-able (except families with Python loops).
- **Measured** (`scripts/bench_v1.py`, `scripts/bench_freq_hsi.py`; same split, same epochs, 3 seeds unless noted otherwise):
  - **Tabular** (sklearn, 60 epochs): wine: tabm 0.9915 ± 0.0121, **realmlp 0.9829 ± 0.0242**, mlp 0.9658, resmlp 0.9402; breast_cancer: **realmlp 0.9855 ± 0.0109**, resmlp 0.9797, mlp 0.9768, tabm 0.9768; diabetes (−RMSE): tabm −55.21, mlp −56.02, **realmlp −56.07**, resmlp −60.67. RealMLP is best on 1/3 sets, and on none is it clearly better beyond the seed deviation.
  - **Image** (digits 8×8, 30 epochs): cnn 0.9909, resnet 0.9900, **mambavision 0.9420**, **kat 0.8922**, vit 0.8850. The two new families lose to CNN on small, low-data images.
  - **Time series** (synthetic, 30 epochs): `ts_freq`: itransformer 1.0000, **xlstm 0.9973**, **gated_deltanet 0.9946**, **timemixer 0.9919**, tcn 0.9785, **timexer 0.7984**, patchtst 0.7608, ts_transformer 0.3898; `ts_crosschannel`: **xlstm 0.9945**, tcn 0.9918, **gated_deltanet 0.9727**, ts_transformer 0.9426, **timemixer 0.7923 ± 0.2027** (unstable across seeds), itransformer 0.3416, **timexer 0.3306**, patchtst 0.2978 (the last three are at random-guess level: the task needs lag comparison between channels). xLSTM and Gated DeltaNet are on par with TCN; TimeXer is weak on both classification tasks (the original was designed for forecasting with exogenous variables).
  - **HSI** (Indian Pines, pixel split 10/10/80, PCA 30, patch 9, **20 epochs, 2 seeds**; pixel splits inflate OA): resnet2d OA 0.9841 ± 0.0005 (AA 0.9485; 166k parameters), **fahm 0.9733 ± 0.0007** (AA 0.8257; 213k), **mambahsi_plus 0.9732 ± 0.0025** (AA 0.9202; 278k), cnn2d 0.9720 ± 0.0027 (AA 0.9038; 64k), **ssftt 0.9620 ± 0.0056** (AA 0.8958; 153k), **mambahsi 0.9419 ± 0.0045** (AA 0.7796; 76k). No new family beats resnet2d. Training time on CPU (the machine was running other work in parallel so only orders of magnitude are comparable): resnet2d 15–71 s, ssftt 9–36 s, mambahsi 5–6 min, fahm 8–25 min, mambahsi_plus 23–60 min.
  - **Honest conclusion**: v1.0 makes the store more diverse but has not shown any new family beating an old one at a small budget on CPU; the Mamba/xLSTM/GDN families run Python loops so they are tens to hundreds of times slower than CNNs (the O(L²) backward was fixed, §9.10).
- **Not done and why**:
  - OverLoCK needs the NATTEN kernel, and its three-subnetwork context-passing architecture does not fit the sequential grammar.
  - xLSTM-Mixer needs sLSTM.
  - TabR/ModernNCA need kNN retrieval inside the training loop.
  - Pretrained is blocked by the proxy.
- **Known limitations**:
  - The Mamba/mLSTM/Gated DeltaNet families run through a sequential Python scan, slow on CPU with long sequences. For example `mambahsi_plus` on Indian Pines is several times slower than ResNet.
  - The FLOPs of the scan loops are not fully counted by `cost.py`.
### 9.10 Bugs found while running the `examples/` QA before v1.0, and how they were fixed
- **O(L²) backward of the scan loops** (`selective_scan`, `recurrent_gated_delta_rule`): the index `dA[:, :, i]` made autograd allocate a whole-block zero tensor at every step. Switched to `unbind`: a train step with batch 64, 1 thread: FAHM 13.8 → 2.1 s; MambaHSI 5.3 → 1.3 s; MambaHSI+ 23.1 → 5.8 s; the numerics are unchanged.
- **Seconds budget exceeded**: `--budget 90s` on MNIST ran for over 12 minutes because the first candidate is always trained and untrained candidates were priced by FLOPs (which ignore Python loops). Now `Trainer.probe_epoch_seconds` measures one real step; the same command finishes in 85 s.
- **`model.py` did not contain the network**: the exported package only had `from zoo import build_model` + a copy of `zoo/`. Now `model.py` is the plain PyTorch source of the network itself (`dlnet/standalone.py`), run and compared with the searched network before being written; 238/238 (op, type) pairs and 79 families are identical.
- **Process**: data files > 50 MB and unformatted code turned CI red many times; added `scripts/ci_local.py` + a pre-push hook (runs the CI gate on the local machine before pushing), and a push that changes only example data/results does not trigger CI.
- **`model.pt2` contained the whole dataset** (after v1.0.0): the sample input of `torch.export` was a slice sharing memory with the entire dataset; CIFAR-10: 74 MB for a model of 73 thousand parameters. Copying the sample input separately: 0.4 MB.
- **Pre-building every candidate** (after v1.0.1): ISBI 256×256: one attention block demanded 60 GB and broke the whole `design` run; Oxford Pets trimap: 100 models resident in memory at once made the machine restart. Now they are built one at a time, and candidates that cannot be built are dropped (`search._open`). Remaining: a candidate demanding a few GB (under the machine's RAM) is still tried; the cost model's memory estimate does not count the attention matrix inside a block.
- **37 classes treated as regression** (after v1.0.1): integer labels with more than 20 values → regression, without a warning. Now an image/sequence file with consecutive class codes is classification; ambiguous cases carry a warning.
- **v1.1 (user request after QA)**: every output folder has a `baselines.ipynb` (Jupyter / Colab: setup, data, diagrams, training of each baseline, comparison, reload; `dlnet/notebook.py`, an e2e test runs the notebook as a script) and every package has an `architecture.svg` (a paper-style block diagram built from the spec, `dlnet/diagram.py`; drawable for 238/238 op/type pairs and every family). The per-layer graph in the notebook uses torchview (needs the graphviz program, available in Colab).
- **v1.2: networks from papers as baselines** (`dlnet/paper.py`, `papers/`, doc/user-guide.md): a YAML card (`paper`, `official`, `architecture` as a graph `{id, from, module, args}`, `blocks` with parameters, `training`), the command `dlnet paper check | build | verify`, measurable fidelity levels A/B/C. Real verification (job `verify-papers`, run 43257787470): **StarNet-S1** (CVPR 2024, a hand-written card from the diagram using the primitive layers `conv`/`norm`/`act`/`mul`/`add`) and **SSFTT** (TGRS 2022) are bit-identical to the authors' models, with equal parameter counts (2,869,168 and 153,224) → level B. ResNet-20 written from the paper (level C, 272,378 parameters vs. 0.27M). FAHM is level C in the card system because the original code needs a CUDA kernel (separate evidence in `verify-hsi`). Sample package: `examples/papers/`. Not done in v1.2: drafting a card from the original code, training under two protocols and a three-column table, `design --papers` (v1.3).
- **v1.3: card drafting and same-protocol comparison**: `dlnet paper import` (torch.fx on the original code → card; tested with a network with residual, concat, pooling: the draft reaches level B on `verify`); `dlnet design --papers` trains the card under the top-1 protocol and, with `--paper-recipe`, under the authors' recipe; a "Paper baselines" table. Real measurement (Indian Pines, pixel split 10/10/80, patch 13, PCA 30, 6-minute budget, 3 runs × 30 epochs): SSFTT (level B, 153,224 parameters) val 0.9730 ± 0.0051, test OA 0.9772; authors' recipe (Adam, lr 1e-3, 100 epochs) test 0.9810; DLNet's top-1 `tucker_cnn2d` (40,080 parameters) val 0.9847 ± 0.0028, test 0.9828. A single split, a pixel split: the differences are small, not enough to conclude which is better. Not done: cards as seeds for the search (mutation on `graph`), folding repeated blocks on import.
- **v1.4: fill out the store** (`dlnet/zoo/ops_more.py`, `scripts/verify_more.py`, job `verify-more`): 21 new modules and 13 new families after reviewing the store against timm / PyG / Time-Series-Library / FuxiCTR (source table in `THIRD_PARTY.md`). Measured (doc/algorithms.md): no new family beats an old one on small tasks; `dlinear` is at random level on sequence classification (true to its linear nature), kept as a reference point. TimesNet was not ported (period selection over the whole batch, not exportable). Lesson: a new module uses the same import names as the other op files, otherwise the standalone `model.py` reports a name conflict.
- **v1.5: MCP server over HTTP** (`dlnet serve`, doc/mcp-server.md): replaces the old stdio version. Lessons: (1) the MCP specification changes fast, read the original on GitHub (`modelcontextprotocol/modelcontextprotocol`, `docs/specification/<version>`) rather than relying on memory: version 2026-07-28 drops sessions and the handshake, and the official SDK already uses it; (2) only checking with the official SDK as the client (`scripts/verify_mcp.py`) revealed schema errors, self-written tests were not enough; (3) long work must be a background job + `wait`, not block the tool call; (4) a forward hook returning a non-None value replaces the module's output (a bug in the v1.4 tests).
- QA results per dataset: `examples/README.md`.

## 10. Conventions for agents (human/AI) developing the repo

- Every architecture change must update `agent.md` and the `ArchSpec` schema.
- Every new module: has a shape + forward/backward test + a docstring stating *which axis of the paper* it implements.
- Do not add heavy dependencies beyond the §6 list without agreement.
- Experimental results are stored with seed/config for reproducibility.
- Do not commit raw data or keys/secrets.
- **Python environment:** do not commit `.venv` (gigabytes in size, machine-specific, exceeds GitHub's 100 MB/file limit; `tests/test_env_setup.py` blocks it). The environment is reproduced with `scripts/setup_env.sh` / `scripts/setup_env.ps1` (or `requirements*.txt`), checked with `dlnet selfcheck`; the CI job `env-setup` runs exactly this procedure on Ubuntu and Windows. Adding a new dependency: edit `pyproject.toml` (extras `design`/`dev`), not just the scripts.
- **Containers:** development and tests run in Podman containers.
- Before working, pick the right skill in `skills/` (§15).
- **Every change or upgrade must update `README.md` and the docs in `doc/`** (§17, rule 0); CI checks this with `python scripts/release.py docs`.
- **Standard algorithms:** every network-quality or hyperparameter estimator must consult `ref/optimazeDL/` and implement the exact formula of the paper/official code (§16); do not invent your own.
- Every user-visible change must add a line to `CHANGELOG.md` under `[Unreleased]`; release per §11.2.
- **Run CI on the local machine before pushing** (`python scripts/ci_local.py`; the pre-push hook is installed with `--install`), so lint/test errors do not reach GitHub before being discovered (§11).
- **Test first, then code (TDD, `skills/test-first`):** for every feature, fix and refactor the test is written and seen failing before the production code; coverage of the change is proven (100% of lines and branches, `branch = true`; see the skill).
- Every fixed bug must come with a regression test (`tests/test_regression.py`, red before and green after); a change is only green when `lint`, `test`, `regression`, `e2e` are all green.

## 11. Git workflow, CI/CD & Release

**Only two long-lived branches; apart from short-lived worktree branches, do not create more:**
- `dev`: the only integration branch; changes land here (merged from a short-lived worktree branch, see the work rule below) and are pushed to `dev`.
- `main`: always stable, only receives code from `dev` (automatically, after CI is green); nobody pushes to it directly.
- Every other branch (including branches created automatically by tools) must be deleted immediately, except short-lived worktree branches, which are deleted right after they are merged; do not use hotfix or feature branches. Hotfixes also go through `dev`.

**Work rule (worktree → `dev` → release on `main`):**
1. Changes are made in a short-lived worktree branch.
2. The worktree branch is merged into `dev`.
3. After the merge, the agent on `main` is told to run the GitHub release (promote + `release.yml`, §11.1–11.2).
4. The short-lived worktree branch is deleted after the merge.
5. Nobody pushes to `main` directly.
6. **Orca flow:** each upgrade feature gets its own child worktree with its own agent (`orca worktree create --name <feature> --parent-worktree active --agent claude --prompt ...`); one feature per worktree and no two agents in one worktree. The child runs the gates in Podman (`python scripts/ci_local.py --podman`), commits, and mails `merge_ready` to the integration agent (`orca orchestration send --type merge_ready`). The integration agent merges the child branches into `dev`, removes the merged worktrees and tells the agent on `main` to release. In-process helper subagents are for read-only research only.
7. **Merge rule:** a branch reports `merge_ready` only when `python scripts/ci_local.py --podman --full` and `python scripts/ci_local.py --podman --coverage` are both green; `--coverage` runs exactly the commands of the CI `coverage` job (`coverage run -m pytest -q -p no:cacheprovider`, `coverage combine`, `coverage report` with `fail_under = 100`, lines and branches). No second container runs on the same worktree while a gate runs (a parallel container relabels the bind mount and kills the first). `ci_local.py --podman` enforces it: the container is named `dlnet-gate-<hash of the worktree path>`, runs with `--init`, is stopped on Ctrl-C/SIGTERM/exceptions, and a second run on the same worktree is refused naming the container, its start time and `podman stop <name>`; the orphan of a SIGKILLed `ci_local.py` is removed with `podman rm -f <name>`.

### 11.1 Full flow

```
commit ► push dev ► CI (lint · test 3.10-3.12 · regression · e2e)
                      │ all green
                      ▼
              promote: create a dev→main PR and merge it automatically
                      │ merge done
                      ▼
              release: does the version in pyproject.toml already have a vX.Y.Z tag?
                 ├─ yes → stop (main is updated but nothing is released)
                 └─ no  → check version·CHANGELOG
                           ► installers.yml: Windows · Linux (x64), each machine builds,
                             smoke-runs the program, creates the installer, REALLY INSTALLS, uses, UNINSTALLS
                           ► every installer present? (release.py assets) ─ missing → stop, no tag
                           ► build wheel, test install, create tag vX.Y.Z and GitHub Release
                             (wheel + sdist + Windows, Fedora and Ubuntu installers + SHA256SUMS; npm launcher)
```

Workflows (`.github/workflows/`):
- `ci.yml`: runs on push to `dev`/`main`, when called by `promote.yml`, and weekly (to catch breakage from library upgrades). Jobs: `lint` (ruff check + format), `test (py3.10–3.12)` (unit + regression + release checks, CPU torch, **fails if any test is skipped**), `regression` (separate, so a returning old bug is seen immediately), `e2e` (real CLI → exported package → `pytest` and `train.py` inside the package, for tabular and HSI). There is no `pull_request` trigger: PRs created by `GITHUB_TOKEN` have never been able to run any job (8 times all red or `action_required`, 0 jobs); the real check is the push to `dev` on exactly that SHA.
- `promote.yml`: **manual only** (`workflow_dispatch`, run by the agent that owns `main`; a push to `dev` never starts it): calls `ci.yml`; **when every job is green** and `dev` has newer commits than `main` → create a `dev → main` PR and merge it (if merging immediately is not possible, enable auto-merge); then call `release.yml`.
- `release.yml`: creates the tag and GitHub Release from `main` (see 11.2). Idempotent; can also be run by hand (`workflow_dispatch`, used when auto-merge is delayed) and weekly to catch up.
Manual setup on GitHub (not possible from code): see `.github/README.md`.

### 11.2 Release by version tag

- **Version** follows SemVer `X.Y.Z`. Before 1.0: bump **minor** when adding features or changing behavior (including the exported package format, CLI), bump **patch** when fixing bugs or docs. From 1.0: full SemVer.
- **Source of truth:** `pyproject.toml` (`version`). `dlnet/__init__.py` (`__version__`) and `CHANGELOG.md` must match; `tests/test_release.py` and `python scripts/release.py check` catch a mismatch.
- **Tag:** `vX.Y.Z`, created only on `main` by `release.yml`; do not create or move tags by hand. Do not re-push a published tag: if it is wrong, release a new patch.
- **Installers required per tag (from v1.5):** every tag must come with installers for every platform in `scripts/release.py` `PLATFORMS` (v2.9.0: `windows-x64-setup.exe`, `linux-x64.deb`, `linux-x64.rpm`; macOS, the portable `.zip`/`.tar.gz` and linux-arm64 were dropped by owner decision 2026-12-22) and the `SHA256SUMS-<os>-<arch>.txt` of each platform. An installer only counts when both `scripts/build_installer.py` (smoke-runs the packaged program) **and** `scripts/test_install.py` (real install, call `dlnet` from PATH, uninstall) pass. If a single file is missing, `release.yml` stops before creating the tag. Do not release by hand to get around this rule. Whatever you change in `packaging/`, push `dev` so `installers.yml` reruns before the bump. Guide: `doc/install.md`.
- **Changelog:** `CHANGELOG.md` (Keep a Changelog). Every user-visible change adds a line to `[Unreleased]` in the very commit that causes it (sections Added, Changed, Fixed, Removed, Security, Known limitations).

**How to release a version (all on `dev`):**
1. Make sure CI on `dev` is green and no unfinished work remains for this version.
2. Decide the version number by the rules above.
3. In **one commit** `release: vX.Y.Z`: rename `## [Unreleased]` to `## [X.Y.Z] - YYYY-MM-DD` and add an empty `## [Unreleased]` above it; edit `version` in `pyproject.toml` and `__version__` in `dlnet/__init__.py`; update the link lines at the end of `CHANGELOG.md`.
4. Run `python scripts/release.py check` and `python3 -m pytest -q -m "not e2e"`; push `dev`.
5. Wait for `promote` and then `release` to go green; check that the new tag and Release exist (`gh`/the Releases page). If `promote` only enabled auto-merge without merging, run the `Release` workflow by hand after the PR has merged.
6. Tell the user the version number and the Release link.

A push to `dev` **without** bumping the version still reaches `main` but does **not** create a release.
**Withdrawing a bad release:** do not delete a published tag/Release; fix on `dev` then release the next patch, add a "Fixed" entry and name the bad version in the CHANGELOG.

### 11.3 Release gate (QA): no tag unless regression and coverage are 100 %

A version is released only when **all** of this is true on the exact commit that gets the tag:

| Gate | Where it is enforced | Pass condition |
|---|---|---|
| Lint, format | `ci.yml` `lint` | ruff check and format clean |
| Unit + regression + release checks | `ci.yml` `test (py3.10-3.12)` | every test passes, **none skipped** |
| Regression | `ci.yml` `regression` (`pytest -m regression`) | 100 % of the pinned bugs still pass |
| End to end | `ci.yml` `e2e` | CLI -> exported package -> its own tests and `train.py` |
| Coverage | `ci.yml` `coverage` (`fail_under = 100`) | 100 % line coverage, unit + regression + e2e, CLI subprocesses included; a line only a GPU or Windows runs carries `# pragma: no cover - <reason>` |
| Installers | `installers.yml` | every platform builds, smoke-runs, really installs, uses and uninstalls |
| Assets | `release.py assets` | every installer and `SHA256SUMS-*` present |

`release.yml` job `gate` runs `ci.yml` before the installers when nothing ran it for this tree (manual or weekly run); `promote.yml` already ran it and passes `ci_done: true`. If any job fails there is no tag. `tests/test_release.py::test_release_gate_cannot_be_weakened` fails if the coverage floor drops below 100, a CI job is removed or the wiring is changed, so lowering the gate needs a visible change to that test.

Procedure for the agent that owns `main` (merge and release):
1. `git fetch`; read `git log origin/main..origin/dev` and the `[Unreleased]` section; check the CI run of the `dev` head is green (`gh run list --branch dev`).
2. Run `gh workflow run promote.yml --ref dev` (CI, the `dev -> main` PR and merge, then `release.yml`). Never push `main`, never touch a tag.
3. Watch `release.yml`: `plan`, `gate` (skipped after promote), `installers`, `release`, `image`, `npm`. Any red job means no release: report it, fix on `dev` through a worktree, release the next patch.
4. Verify the Release: every asset of 11.2, `SHA256SUMS-*`, the notes equal the CHANGELOG section, the ghcr image `:<version>` exists, npm published or skipped (`NPM_TOKEN`).
5. Report tag, asset list, image and npm status to the integration agent and the user.
6. QA of the released version on the installed product: `python qa/release_qa.py` (skill `release-qa`, `qa/PROCESS.md`). It runs `dlnet update` in the owner's Toolbx first, tests what is installed there without installing, removing or writing outside a scratch folder, and writes `qa/reports/<version>/results.json` and a `summary.md` whose *stable* / *not stable* verdict follows one fixed rule (`qa/results.py`).

## 12. Time savings & Evaluation protocol

### 12.1 Time-saving goals
Measured by **time-to-good-baseline**: from the moment data goes in to the moment a baseline of verified quality exists. Mechanisms:
1. **One command**: `dlnet design --data cube.mat --gt gt.mat --budget 2h` (every step below is automatic).
2. **Shared cache**: preprocessing (PCA/Tucker, patches, split) is done once for all candidates.
3. **Cost model blocks early**: estimate params/FLOPs/VRAM of each candidate, drop those that do not fit before training.
4. **Early elimination**: a zero-cost proxy gives a preliminary ranking, then Successive Halving (short training → keep the better half → longer training).
5. **Warm-start** from the previous benchmark results store (similar data → start from candidates that won before).
6. **Resume & parallel**: checkpoint each candidate, run several candidates at once according to VRAM.
7. **A single leaderboard report** instead of gathering results by hand.

### 12.2 Evaluation protocol (mandatory; configured per plugin, the example below is HSI)
- **Data splitting**
  - Standard pixel-wise few-shot (e.g. 10% / 5% / N samples per class), but **warn about spatial leakage**: the patches of train and test pixels overlap, inflating OA. By default there is also a **non-overlapping region split (spatial block split)** mode to give honest numbers.
  - Every mode is stated in `report.md` (seed, patch size, samples per class).
- **Reference baseline set** run on exactly the same split: SVM-RBF, Random Forest, 1D-CNN, 2D-CNN, 3D-CNN, HybridSN (SSRN, SpectralFormer can be added once the library is sufficient).
- **Metrics**: OA, AA, Kappa, per-class F1; other tasks use PSNR/SSIM/SAM (restoration), RMSE/SAD (unmixing), AUC (anomaly/target).
- **Repetition**: ≥ 5 seeds, report mean ± std.
- **Acceptance rule**: a model is proposed only when it beats the strongest reference baseline by a margin larger than the std, using the same split. Otherwise `report.md` says plainly "does not beat the baseline" and returns the best baseline instead of a self-assembled model.
- **Reproducibility**: seed, library versions, commit, config are all recorded in the report.

### 12.3 Ranking and exporting Top-K
**Optimization objective**: the plugin's main metric (accuracy, F1, RMSE, PSNR, AUC…) on the validation set under the correct protocol; params/FLOPs/latency constraints can be added.

**Tiered scoring procedure** (budget increasing, number of candidates decreasing):
1. Filter by prior + cost model → ~50–200 valid candidates.
2. Zero-cost proxy → keep ~30. (Currently it only measures and records the correlation, without dropping candidates: see §16.3.)
3. Short-train (Successive Halving) → keep ~8–10.
4. Medium training, multiple seeds and multiple splits (`--cv-splits`) → final ranking by mean ± std.

**Choosing Top-K**:
- Rank by mean metric; candidates whose difference is smaller than the std are grouped into an **"indistinguishable" group** and clearly marked in the leaderboard.
- **Diversity**: do not let the K slots be taken by near-identical variants; try to cover many architecture families.
- Role labels: `top1` (most accurate), `best-small` (efficiency/accuracy), `most-stable` (lowest std), `most-different` (a different family, worth trying).

**Each baseline in Top-K comes with**: score ± std, #params/FLOPs/VRAM, training time used, **full hyperparameters** (`hyperparameters` in `config.yaml` and `leaderboard.json`, see §16.2: optimizer, lr, weight decay, batch size, epochs, lr schedule, dropout, width/depth/rank, together with their origin: searched or estimated) and risk notes.

**Integrity**: if no candidate beats the reference baseline set (§12.2), the `leaderboard` says so clearly and puts the best reference baseline first.

**CLI**:
```bash
dlnet design --data data.csv --task auto --budget 2h --topk 5
```

## 13. Module Library & automatic baseline assembly

### 13.1 Registry
**Current state (v0.3.0):** the registry lives in `dlnet/hsi_lib.py` (a single file because it is copied into the exported package's `model.py`): `BLOCKS`, `@register(kind, name)`, the `Block` class with `features(in_ch, width, depth, patch)` as static shape inference; `plan_composed` checks the grammar; `sample_composed` samples; `PRESETS` are the preset families. Cost is still parameter counting (FLOPs/VRAM: M5). The snippet below is the target design.

Every block lives in `dlnet/library/` and registers through a common interface:
```python
@register("spectral_encoder", name="spectral_mamba")
class SpectralMamba(Block):
    in_spec = TensorSpec(("B", "L", "C"))  # input shape contract
    out_spec = TensorSpec(("B", "L", "D"))  # output shape contract

    def cost(self, in_shape) -> Cost: ...  # params, FLOPs, VRAM
```
The shape contract enables **static shape inference and dropping wrongly assembled candidates** before the model is created.

### 13.2 Block catalog (v1 → extended)
| Type | Example blocks |
|---|---|
| Stem / preprocessing | PCA, band selection, **Tucker/HOSVD dimensionality reduction**, spatial–spectral patch extraction |
| Spectral encoder | 1D-CNN, spectral attention, band-wise Transformer, Mamba/SSM |
| Spatial encoder | Conv 2D, ResNet block, depthwise-separable, ConvNeXt, light ViT/Swin |
| Joint encoder | Conv 3D, HybridSN-style block (3D → 2D) |
| Fusion | concat, gated, cross-attention |
| Tensor layers | Linear TT/TR, Conv Tucker, Tensor-LoRA (§4) |
| Unfolded blocks | Unrolled ISTA/ADMM for unmixing, fusion, restoration (§5) |
| Output | classification, segmentation, reconstruction |

### 13.3 Well-known preset baselines
Each classic model is rewritten as **a configuration of the registry** (not separate code), for example: 1D-CNN, 2D-CNN, 3D-CNN, HybridSN, SSRN, SpectralFormer, SSFTT, Mamba variants for HSI. Benefits: it is both the reference baseline set (§12.2) and a starting point for search. Already available as presets: `resnet2d`, `dwsep2d`, `convnext2d`, `spec_transformer`, `ssrn` (written from memory, not yet cross-checked against the original code). This list is a reference; **the origin must be re-checked and the numbers reproduced when implementing**, it is not yet in `ref/`.

### 13.4 Self-assembly (typed grammar)
```
Model := Stem → ( SpectralEnc ∥ SpatialEnc | JointEnc ) → Fusion → Head
```
1. Choose branches by `ProblemSpec` (e.g. `has_forward_model` → add an unfolded block; clearly low rank → tensor layers).
2. Sample from the prior (presets first, assembled combinations after), check shapes, compute cost.
3. Drop candidates that violate the budget, keep the Top-K for Search (§3.4).
4. Hyperparameters (depth, width, rank, patch size) are chosen by Search.

### 13.5 Shared block library `dlnet/blocks.py` (M10)
A torch-only block library, copied into the exported package (`blocks.py`). Sources, commits and licenses: `THIRD_PARTY.md`. List them with: `python -m dlnet blocks`.

| Type (`kind`) | Block | Source | Axis of paper 2302.11529 |
|---|---|---|---|
| stage (backbone) | `lenet`, `allconv`, `vgg`, `resnet`, `densenet` | rasbt/deeplearning-models (MIT), rewritten | computation |
| stage (backbone) | `mobilenetv2` | paper, from memory | computation |
| backbone | `Encoder` (stem + stages, returns the feature at each stride level) | DLNet | sequential function composition |
| attention | `se`, `self_attention_2d` | paper / `torch.nn.MultiheadAttention` | computation |
| decoder | `fcn`, `unet` (paper, from memory), `deconv` (rasbt) | | aggregation at the representation level (skip) |
| head | `Classifier`, `Segmenter` | DLNet | |
| routing | `MixtureOfExperts` (soft, top-k, product) | method of yamsgithub/modular_deep_learning, **reimplemented, not copied** (the repo has no license) | learned routing + aggregation |
| interaction / loss | `LatentFactor`, `SecondOrderInteraction`, `pairwise_log_loss` | ylongqi/openrec (Apache-2.0), ported from TensorFlow | computation |
| composition | `NeuralTree`, `SumTrunk`, `MeanPooling` | prescient-design/cortex (Apache-2.0), rewritten | aggregation (multiple inputs, multiple tasks) |

Where they are used:
- **Building networks:** the image families `lenet`, `allconv`, `vgg`, `densenet`, `mobilenetv2` (optional `attention`), the segmentation families `fcn`, `unet`, `deconvnet` (optional `encoder`, `attention`), the tabular families `moe_mlp`, `fm_mlp`.
- **Estimation:** every candidate built from the library goes through the same pipeline (parameter counting as the cost model, zero-cost proxy, successive halving, LR range test, noise scale).
- Not yet used by any plugin: `NeuralTree`, `SumTrunk`, `MeanPooling`, `LatentFactor`, `pairwise_log_loss`, and `self_attention_2d` only when `attention: self` is chosen. They have tests but there is no multi-input / recommendation problem yet.
- There are no pretrained weights; no block is a verified reproduction of the original model.

### 13.6 The `dlnet/zoo/` module store (M11): where new architectures are assembled and found
The platform's purpose is to **find new architectures for each application**, so the source of candidates is no longer a fixed list of families but an **architecture space**: typed modules + composition operators + search over the composition tree. Everything is torch-only and copied into the exported package (`zoo/`).

**Tensor types** (batch axis omitted): `vec (D)`, `seq (T,D)`, `map (C,H,W)`, `ser (C,T)`, `vol (C,D,H,W)`. HSI is a `map` with C = number of bands after PCA; an image is a `map`; a time series is a `ser`; a table is a `vec`.

**Module (`@op`)**: declares the input type, output type, a discrete parameter space (`space`), function tags (`block`, `down`, `attn`, `stem`, `adapt`, `norm`, `tensor`, ...) and the origin. `doc/zoo.md` (generated) has the current list, 265 ops in v2.12.0; the first 54 were (`python -m dlnet zoo`): generic conv blocks for 1-D/2-D/3-D (basic, bottleneck/ResNeXt/Wide, pre-act, dense, NiN, LeNet, VGG, MBConv, fused MBConv, MobileNetV3, ConvNeXt, RegNet, ShuffleNet, Fire, Inception, depthwise-separable), attention (SE, ECA, CBAM, spatial self-attention, Swin-style window attention, transformer block, sequence attention), sequence (RNN/GRU/LSTM, MLP-Mixer, Mamba, cortex-style residual conv1d, TextCNN), vector (MLP, FFN, GLU, TT/TR/low-rank, FM interaction, cross network), bridges between types (patchify, tokens, pooling, feature tokens, cls token, position).

**Architecture = a JSON spec tree** made of leaves `{"op": ...}` and composition operators: `seq`, `res` (residual, automatically projects 1×1 when the shape changes, with stochastic depth), `par` (concat/sum/gate), `rep` (repeat, with weight sharing), `moe` (soft / top-k / product-of-experts, experts are arbitrary specs), `encdec` (encoder–decoder for dense prediction: unet, fcn, fpn, aspp, deconv). The output head is not in the spec: it is added by task (`cls` or `dense`), so a mutation cannot break the head.

**Static check**: `zoo.check(spec, kind, dims)` builds the model on the `meta` device and runs a dummy batch, returning the parameter count and the output shape, or a `ValueError` (wrong type, a map shrinking to 0, a head count that does not divide the width...) within a few milliseconds, **before training**. The cost model is currently just parameter counting.

**Systematic search** (`zoo/space.py`):
1. **Initial candidates** (`--zoo N`, default 12): at most N/2 presets of well-known architectures written as specs (LeNet, VGG, ResNet/ResNeXt/Wide/pre-act/SE, DenseNet, MobileNet, EfficientNet, ConvNeXt, RegNet, ShuffleNet, SqueezeNet, NiN, Inception, ViT, Swin, hybrid CNN-transformer, TCN, TextCNN, GRU/LSTM, Mamba, MLP-Mixer, FT-Transformer, DCN, MoE, TT/TR-ResMLP, U-Net/FCN/FPN/DeepLab) and the rest are random samples from the grammar by tag (stem → resolution stages → extra blocks → attention).
2. **Evolution** (`--evolve G`, default 1 generation, `--evolve-pop` children per generation): parents are the best zoo candidates by validation at rung 1; children are produced by 8 mutations (`param`, `swap` with the same type and tag, `insert`, `delete`, `wrap_res`, `repeat`, `widen`, `to_moe`) and layer-wise crossover; every child passes `zoo.check` and the parameter budget, and duplicates are dropped (SHA-1 signature of the spec).
3. Every candidate goes through the **same old pipeline**: successive halving, multiple seeds and splits, LR range test, noise scale, diverse Top-K selection, a verdict against the classical baseline. The `origin` label (preset / random / mutation / crossover) is recorded in the leaderboard and `report.md` so you know where the architecture came from.

**The library as a whole (v2.12.0)**: `doc/library-catalog.md` (generated from `dlnet/zoo/library.py`) has every track with its sources, what was ported, planned or rejected and why, the status of every op against its original, and `EVIDENCE`: what a track was measured to do for a design, or "not measured". To extend it: add the candidate as a row of `PLAN` first (source, licence, axis; a rejected one keeps its reason), port the op, cross-check it (`scripts/verify_audit.py`), update `EVIDENCE` only with a number that has a report, then run `python scripts/gen_docs.py`.

**Adding a new module**: a function with the decorator `@op(name, kinds, space=..., tags=..., source=...)`; no need to change the grammar, mutations or tests: the tests automatically sweep every op on every type and every parameter value (`tests/test_zoo.py`). Skill: `module-zoo`.

**Sources and cross-checks** (`THIRD_PARTY.md`): rasbt/deeplearning-models, prescient-design/cortex, ylongqi/openrec, yamsgithub/modular_deep_learning (the four repos you specified), plus pytorch/vision and state-spaces/mamba. Every op records the licence of its source (since v2.12.0; three sources restrict commercial use and are named as such). `scripts/verify_zoo.py` compares 14 blocks with the original torchvision: 14/14 match in parameter count and shape (pinned in `tests/test_zoo.py::GOLDEN`). The list of unported classes and the reasons are in `THIRD_PARTY.md`.

**HSI classification blocks (v2.12.0, `dlnet/zoo/ops_hsicls.py`)**: `vss_block` (VMamba SS2D cross-scan + VSS), `vim_block` (Vision Mamba bidirectional), `gse_embed` + `caf_encoder` (SpectralFormer), `moe_ffn` (per-token top-k MoE FFN; its balancing loss is collected by `ZooNet.balance_loss()` and added by `Trainer.fit`). Pure PyTorch, scans refuse > 256 positions, every scan reports its recurrence work to the cost model (`ops_seq.note_scan_flops`). Matched against the official code to <= 1.7e-6 except the MoE (no PyTorch official code: not cross-checked). On Indian Pines (20 epochs, 3 seeds) none of the new families beats `resnet2d` (0.9830): `vmamba` 0.9609, `spectralformer` 0.7961, `vim_hsi` 0.6951, `spectral_moe` 0.5447, with the balancing loss making no measurable difference. With a block split on three scenes (50 epochs, 3 seeds, GPU) `vmamba` cannot be told from `resnet2d` and the other three are clearly worse; details and caveats in `doc/algorithms.md` section 8.

**Measurements (`python scripts/bench_zoo.py`, 100 s budget per run, 2 seeds, 6 datasets; "old families" = `--zoo 0 --evolve 0`, "zoo" = `--zoo 14 --evolve 1 --evolve-pop 8`):**

| Dataset | seed | val top-1 old families | test old families | val top-1 zoo | test zoo | Zoo winner (origin) |
|---|---|---|---|---|---|---|
| breast_cancer | 0 | 0.9617 | 0.9768 | 0.9617 | 0.9623 | lowrank_linear (insert mutation) |
| breast_cancer | 1 | 0.9735 | 0.9826 | 0.9852 | 0.9768 | lowrank+tr+tt linear (random) |
| wine | 0 | 0.9804 | 0.9915 | 0.9804 | 0.9829 | old family `resmlp` |
| wine | 1 | 0.9608 | 0.9487 | 0.9804 | 0.9744 | lowrank+mlp+tr (repeat mutation) |
| make_classification 1500×30 | 0 | 0.6544 | 0.6370 | 0.6790 | 0.6634 | `mlp` (param mutation) |
| make_classification 1500×30 | 1 | 0.6980 | 0.6920 | 0.7013 | 0.6678 | `tt_linear` (crossover) |
| digits 8×8 images | 0 | 0.9944 | 0.9973 | 0.9916 | 0.9946 | bottleneck + MoE (to_moe mutation) |
| digits 8×8 images | 1 | 0.9944 | 0.9973 | 0.9916 | 1.0000 | old family `cnn` |
| synthetic time series | 0 | 0.9887 | 0.9785 | 1.0000 | 1.0000 | mixer + mlp (random) |
| synthetic time series | 1 | 0.9859 | 0.9839 | 0.9915 | 0.9839 | mixer + mlp (repeat mutation) |
| synthetic segmentation (mIoU) | 0 | 0.9148 | 0.9339 | 0.9208 | 0.9333 | basic_block + CBAM + convnext (widen mutation) |
| synthetic segmentation (mIoU) | 1 | 0.9232 | 0.9412 | 0.9243 | 0.9381 | basic + convnext + pre-act (random) |

- **Validation**: zoo is higher in 8/12 pairs, equal in 2, lower in 2 (digits, a one-sample difference). **Test**: zoo is higher in 4/12, equal in 1, lower in 7. Most of the validation advantage is **selection bias** (the top-1 of more candidates makes validation more optimistic); test does not confirm it. The verdict against the classical baseline changes from not winning to winning in one pair (time series, seed 0).
- The zoo winners usually come from mutation or random sampling (10/12), not from presets: so the search does produce new structures that get selected, but **there is no evidence yet that they generalize better than the old families** at this budget.
- Limits of the measurement: small or synthetic datasets, a 100 s budget (candidates are only trained for 4–30 epochs), 2 seeds, only 1 evolution generation. No conclusion yet for budgets of hours or more or for large real data. What to do next to check: rerun with `--budget 30m --evolve 3` on your own real data.

**Model families = recipes on the zoo (M12)**: `library.py`, `array_lib.py`, `hsi_lib.py`, `blocks.py` have been removed. 33 families (tabular 8, image 8, segmentation 3, time series 3, HSI 11) are `configuration → spec` functions in `dlnet/zoo/families.py`; plugins still sample a small `SPACE` as before but every network is a zoo architecture, hence the same registry, static checks, cost model, mutations and crossover. The exported package has a one-line shim `model.py` (`from zoo import build_model`) alongside the `zoo/` folder. 22/33 families have parameter counts exactly equal to the old version, the rest differ by ≤ 10% (see `THIRD_PARTY.md`). HSI additionally needs the modules `center_spectrum`, `to_vol`, `vol_to_map`, `tucker_conv`, `pool_flatten`, per-axis conv kernels (`k=[7,3,3]`) and gated fusion (`par` with `merge: "gated"`).

**Cost model (M12)** (`dlnet/zoo/cost.py`, applied to every candidate, old and new): measured on the `meta` device (no memory cost): matrix/convolution FLOPs of one sample (`FlopCounterMode`; not counting elementwise operations, normalization, activations and Mamba's scan loop), activation memory from hooks on leaf modules, and an estimated training VRAM of `16·params + 2·batch·act` bytes (weights, gradients, two Adam moments, stored activations and their gradients). `--max-flops 50M` and `--max-vram 4000` (MB) drop candidates **before training**; the leaderboard has MFLOPs and MB columns. **Not yet checked against VRAM measured on a GPU** (the environment has no GPU): treat it as an estimate of ±30%.


**The toolbox view (v2.12.0, `toolbox-nn`)**: every op is also the toolbox entry `nn.<op>` (`dlnet/toolbox/nn.py`, generated from `OPS`, so a new op needs no list): summary, kinds, parameters, source with licence, cross-check status read from this repository's `THIRD_PARTY.md` (`crosscheck.py`: `cross-checked` only where a paragraph or table there names the block), a small default instance with size and FLOPs, and a runnable example that `tests/test_toolbox_nn.py` executes for every op; `dlnet vendor add nn.<op>` copies the block into a project's `lib/` as plain PyTorch. See `skills/module-zoo`.

### 13.7 New data types and tasks in the zoo (M13)
- **Type `graph`** `(N, F+N)` (node features followed by its adjacency row; dense graphs, small N) with GCN, GAT, GraphSAGE, GIN layers, readout; tests for invariance to node order (permuting nodes and the adjacency matrix does not change the output). Two grid filters from rasbt: `grid_graph_avg`, `grid_spectral_conv` (Laplacian of the pixel graph, `eigh` instead of `eigsh`, trained filter).
- **Type `ids`** (dims are the number of values of each field, an integer `(B,F)` tensor): `embed_fields` (openrec's LatentFactor), `gmf`, `pair_dots`; pointwise score tasks as regression or classification. Cold-start: an id unseen in train keeps its initial embedding.
- **Task `reconstruction`**: the target is the input image itself, metrics MSE and PSNR (score = −MSE); `vae_bottleneck` adds a KL gathered by `ZooNet.kl_loss()` and the trainer adds `beta·KL`. PCA baselines with 0/8/32 components: **fairness depends on the candidate's code size** (see `code` in `config.yaml`), the verdict does not match code size on its own.
- **Command `dlnet gan`**: a DCGAN built from the zoo, trained with Adam(2e-4, β=0.5/0.999) with a non-saturating generator loss, checkpoint chosen by MMD² (Gaussian kernel, median bandwidth × {0.5, 1, 2}) on validation images; the baselines are a Gaussian fit to the train images and the train images themselves. **No FID** (there is no Inception network): MMD² in pixel space is a crude measure that favors blurry images.
- **Measured on synthetic data (a single 120 s run, `design`, 8 zoo configurations + 1 evolution generation):**

| Problem | Data | Top-1 | Best baseline | Conclusion |
|---|---|---|---|---|
| graph | 400 graphs of 16 nodes: ER versus sparser plus planted triangles | GIN+GCN: val 0.72, test 0.75 | HistGradientBoosting on graph statistics: val 0.90, test 0.87 | **GNN is worse than the baseline** (the baseline has the triangle and clustering-coefficient features, exactly what separates the two classes) |
| recommender | 150 users × 80 items, 8000 interactions generated from a rank-4 factorization | MF: test RMSE 0.129 | random forest on one-hot: RMSE 1.77 | MF wins by a wide margin, **but the data was generated exactly from the MF model**, so this only shows that structure can be recovered |
| autoencoder | digits 8×8 (real) | `conv_ae` MSE 0.039 (code of 8–32 elements) | PCA with 32 components: MSE 0.019 | **PCA wins** on small, nearly linear images |

- **The cost model also applies to the child candidates** of the evolution round.

### 13.8 Image blocks from official libraries (M14)
- **Sources**: timm 1.0.31 (PyTorch's largest image block library), segmentation_models_pytorch 0.6.0 (segmentation decoders), MONAI 1.6.1 (2-D/3-D medical imaging), torchvision 0.29.2. Ported in pure PyTorch (`dlnet/zoo/ops_img.py`, `dlnet/zoo/dense.py`), so they do not become runtime dependencies.
- **New**: 9 smp decoders (`unet`, `unetpp`, `fpn`, `deeplabv3`, `deeplabv3plus`, `pspnet`, `linknet`, `upernet`, `segformer`) + `attention: scse`; 13 ops (`scse`, `coord_attn`, `gc_block`, `grn`, `sk_conv`, `split_attn`, `ghost_bottleneck`, `res2net_block`, `convmixer_block`, `repvgg_block` with `fuse()`, `poolformer_block`, `segres_block`, `unet_res_block`); presets `ghostnet`, `repvgg`, `poolformer`, `convmixer`, `segresnet`, `nnunet_res`, `res2net`, `sknet`, `resnest`, `resnet_cbam/eca/coord/gc` and 8 segmentation presets; the `decoder` mutation; 8 new segmentation families. The zoo has 85 ops.
- **Fixed following the original code**: `cbam`, `eca`, `inception`, `window_attn` (relative bias + mask), `mixer_block`; the old `unet`/`fpn`/`aspp` decoders replaced by the smp versions (`aspp` became another name for `deeplabv3`).
- **Cross-check**: `scripts/verify_vision_libs.py` 39/39 match (THIRD_PARTY.md). Together with `verify_numeric.py` (24/24), 63 blocks/decoders in total have been numerically cross-checked against the original code.
- **Not yet measured** whether the new blocks help accuracy on real data: that measurement belongs to M15 (data-driven seed selection).

## 14. Domain plugins (HSI is the first plugin)

### 14.1 Plugin interface
Each data type provides the same interface; the core does not know the details of each domain:
```python
class DomainPlugin:
    name: str
    def detect(self, data) -> float            # confidence "this is my data"
    def load(self, path) -> Dataset            # loader
    def split(self, ds, mode, seed) -> Splits  # domain-specific leakage-proof data split
    def metrics(self, task) -> list[Metric]    # the domain's standard metrics
    def stems(self) -> list[Block]             # preprocessing / dimensionality reduction
    def presets(self) -> list[ArchSpec]        # the domain's well-known baselines
    def prior(self, profile) -> Rules          # rules for choosing the architecture family
```

| Plugin | Data | Example presets | Priority |
|---|---|---|---|
| `tabular` | feature tables | MLP, ResNet-MLP, FT-Transformer | M1 (fast core validation) |
| `hsi` | hyperspectral `H×W×B` cube | 1D/2D/3D-CNN, HybridSN, SSRN, SpectralFormer | M2 |
| `image_classification` (the old name `image` still works) | RGB/gray images, `.npz` with `X` (N,H,W[,C]) and `y` (N) | **available:** `cnn`, `resnet`, `vit`, `lenet`, `allconv`, `vgg`, `densenet`, `mobilenetv2` | M9, M10 |
| `graph` | `.npz` with `X` (G,N,F), `A` (G,N,N), `y` (G): whole-graph classification | **available:** `gcn_net`, `gat_net`, `sage_net`, `gin_net`, `graph_mlp`; classical baselines on graph statistics (density, degree, triangles, clustering coefficient, Laplacian spectrum) | M13 |
| `recsys` | `.npz` with integer `ids` (N,F) and `y` (score or click) | **available:** `mf` (GMF), `ncf`, `fm`, `dlrm`; one-hot baselines | M13 |
| `image_reconstruction` | `.npz` with `X` images, no labels | **available:** `conv_ae`, `vae` (2–8 channel code); PCA baselines with 0/8/32 components | M13 |
| `hsi_sr` | high-resolution hyperspectral cube (`.npz` with `hr`, `.mat` / `.npy` with `--plugin hsi_sr`) | **available (v2.0):** `srcnn`, `vdsr`, `edsr`, `rcan`, `sspsr`, `fcnn3d` + zoo; conditional diffusion with `--diffusion-steps` (v2.13.0, `dlnet/diffusion.py`); nearest / bilinear / bicubic interpolation baselines | v2.0 |
| `image_segmentation` | images + masks, `.npz` with `X` (N,H,W[,C]) and `y` (N,H,W) | **available:** `fcn`, `unet`, `deconvnet` × encoder `vgg`/`resnet`/`densenet`/`mobilenetv2`; mIoU metric | M10 (v0.9.0) |
| `timeseries` | time series, `.npz` with `X` (N,T[,C]) and `y` | **available:** `tcn`, `gru`, `ts_transformer` | M9 (v0.8.0) |
| `signal`/other | signals, multidimensional tensors | per domain | later |

`--task auto`: the Plugin Router calls each plugin's `detect`, picks the most confident plugin, and asks the user again if ambiguous.

### 14.2 HSI plugin (details)

**Data**: an `H × W × B` cube (B usually 100–250 bands), labels sparse per pixel. Standard benchmark datasets: Indian Pines, Pavia University, Salinas, Houston.

**Supported tasks in priority order**: classification → restoration/denoising → unmixing → anomaly/target detection.

**Role of tensor decomposition (kept separate)**
| Use | Approach |
|---|---|
| Preprocessing / dimensionality reduction | HOSVD/Tucker on the `H×W×B` cube, choosing the multilinear rank by the singular spectrum of each mode (instead of PCA over the spectrum only) |
| Denoising, data completion | Low-rank tensor (Tucker/TT/TR) as preprocessing or as a layer in the network |
| Model compression | TT/TR layers for FC, Tucker for conv, Tensor-LoRA when fine-tuning (§4) |
| Unfolding | Linear model `y = A x + n` (spectral mixing, compressed sensing, HSI–MSI fusion) → unrolled ISTA/ADMM (§5) |

**Additional `ProblemSpec` for HSI**
```yaml
modality: hsi
cube: {height: 145, width: 145, bands: 200}
task: classification            # classification | denoise | unmixing | detection
labels: {classes: 16, labeled_ratio: 0.1}
split: {mode: spatial_block, seeds: 5}
budget: {time: 2h, vram_gb: 12}
```

**Known pitfalls**: leakage from overlapping patches; choosing hyperparameters with the test set itself; very few minority-class samples; evaluating a single seed. The §12.2 protocol handles these points.

### 14.3 Image, time-series plugins and the meta-learning recommender (M9)
- **`image` / `timeseries` plugins** (`dlnet/plugins/arrays.py`, `dlnet/array_data.py`, `dlnet/array_lib.py`): read a `.npz` with `X` and `y`; stratified 60/20/20 split; per-channel normalization with train statistics; classical reference baselines run on the flattened input (PCA to 64 dimensions fit on train if > 512 dimensions). The router distinguishes by the number of dimensions of `X`: 4 dimensions or (N,S,S) is an image, (N,T,C) with T≠C is a sequence; if ambiguous use `--plugin`.
- The model families were written from memory following ResNet (arXiv:1512.03385), ViT (arXiv:2010.11929), TCN (arXiv:1803.01271, deviating: non-causal padding, BatchNorm), **not yet cross-checked** against the authors' code, and these papers are not yet in `ref/`. There is no Mamba/SSM or ConvNeXt for images yet.
- Only run on small synthetic data so far (horizontal/vertical bars 8×8; a two-frequency sine), no numbers on real data yet.
- **Recommender** (`dlnet/meta.py`, enabled with `--meta-store file.jsonl`): each run writes one record (meta-features: log n, log d, intrinsic dim, number of classes; the best rung-1 validation score of each family). On later runs, the k=5 nearest datasets of the same plugin vote on the family order (mean normalized rank, weight 1/(distance+0.1)). **It only reorders, never drops a family.**
- **Measurements (`python scripts/bench_meta.py`, 12 tabular datasets, 30 s budget per set, leave-one-dataset-out):**

| Top-k | kNN by meta-features | All datasets (no neighbor filtering) | Random |
|---|---|---|---|
| 1 | 4/12 = 33% | 3/12 = 25% | 17% |
| 3 | 7/12 = 58% | 8/12 = 67% | 51% |

- **Conclusion:** the M9 criterion "Top-K contains the best model on ≥80% of held-out datasets" is **not met** (58%). With 12 datasets, the difference from random (1 dataset) is not statistically meaningful, and the meta-features do not beat a global ordering. The "best family" label comes from rung 1 (4 epochs) and is therefore noisy: four different families share the top spot. A much larger store (tens to hundreds of datasets) and labels from full training are needed before using the recommender for anything beyond reordering.

### 14.4 Image classification and segmentation plugins (M10)
- **Segmentation** (`image_segmentation`): a `.npz` with `X` (N,H,W[,C]) and `y` (N,H,W); pixels with a negative label are ignored in the loss and metrics. 60/20/20 split by **image** (not by pixel, to avoid leakage between pixels of the same image). Main metric: mIoU (mean IoU over the classes present in the ground truth); pixel accuracy and kappa are also given. Reference baselines: logistic regression and random forest on the 5×5 neighborhood of each pixel (at most 20,000 train pixels).
- The router detects by `y`: a 3-dimensional `y` matching `X` is segmentation; a 1-dimensional `y` is image or sequence classification.
- **Measurements (`dlnet design`, 4-minute budget, 2 candidates per family):**

| Problem | Data | Top-1 (val) | Test | Best baseline | Verdict conclusion |
|---|---|---|---|---|---|
| image classification | sklearn digits 8×8, 1797 images, 10 classes (real, small data) | `cnn` 0.9925 ± 0.0027; top-2 `vgg` 0.9925; top-3 `mobilenetv2` 0.9916 (89k parameters) | accuracy 0.9991 | random forest: val 0.9775, test 0.9891 | **wins** (val +0.015 > noise 0.005; test +0.010) |
| segmentation | synthetic: 300 images 24×24, two bright/dark squares on a noisy background | `fcn` (4,797 parameters) mIoU 0.985 ± 0.006; `deconvnet` 0.951; `unet` 0.871 ± 0.172 | mIoU 0.989 | random forest 5×5: val 0.971, test 0.989 | **no meaningful win** (margin 0.0145 < noise 0.0156; test +0.0004) |

- Limits: digits is very easy (every model ≥ 0.97), with 16 candidates and one split, so we cannot say which family is better than which; the two top candidates are in the same "indistinguishable" group. Segmentation only has very easy synthetic data (a single 5×5 baseline is already near the maximum), no real medical / satellite / Pascal images yet; `unet` has a large standard deviation (0.17), meaning training is not yet stable in a short budget. 5 valid candidates were generated for segmentation (some configurations were dropped because of shape or parameter budget).
- Not yet available: augmentation (flip, crop), losses for imbalanced classes (Dice, focal), pretrained models, large inputs (images > 128×128 have not been checked for speed and memory).

### 14.5 Hyperspectral image super-resolution plugin `hsi_sr` (v2.0)

- **Data** (`dlnet/hsi_sr_data.py`, copied into the exported package): a high-resolution cube (H, W, B) or a stack of cubes (N, H, W, B). The low-resolution input is simulated following the Wald protocol: `bicubic` (anti-aliased downscaling) or `gauss` (Gaussian with sigma = scale/2, sampled at the centre of every scale x scale block), or another kernel of `blur_kernel` (v2.20.0), with optional white noise. There are no real LR/HR pairs.
- **Splitting**: with ≥ 5 cubes, split by whole cube (test on unseen scenes); with fewer, one fixed test region and one fixed validation region per scene with a margin of the blur's reach, independent of the seed (v2.20.0; `--sr-split tile` is the random tile split before), with a warning in the leaderboard.
- **Scale**: (x − lo) / hi with lo = min(0, min train), hi = max train − lo; metrics are computed on this scale (PSNR peak 1).
- **Task `super_resolution`** in `core`: L1 loss (`core.loss_for`), metrics `core.sr_metrics` (MPSNR = score, MSSIM with a uniform 7x7 window, SAM in degrees, ERGAS, RMSE), dihedral augmentation shared by the input and target images (`Trainer._dihedral`), evaluation batch 64 (`data["eval_batch"]`). Sampling noise of PSNR: (10 / ln 10)·sqrt(2/n), n = number of validation tiles (`search.sampling_noise`).
- **Model**: the `srN` head of `zoo.core.Head` (conv 3x3 → PixelShuffle(N) → + bicubic of the input). The trunk must preserve spatial size; `build_model` and `space._candidate` drop trunks that shrink the image. Family: `families.HSI_SR`; blocks: `zoo/ops_sr.py` (tag `sr`, not part of other domains' random grammar).
- **Evaluation and prediction** share `hsi_sr_data.restore` (BUG-349): the image in one piece when the network takes it, else overlapping windows of which only the inner part counts. `data["whole"]` (`Region`) holds the validation and test regions (or cubes), scores are taken over their blocks; `inference.prepare_input` returns `hsi_sr_data.Tiles`, `predict` calls its `restore` → a cube (H·s, W·s, B) in the original scale. Every architecture (including those that only accept the exact tile size) can predict on a cube of any size. A new method must be scored on `hsi_sr_data.inputs` / `blocks`, never on `Xva` / `Xte` tiles.
- **Fusion** (`--task fusion`, v2.6.0): the MSI is simulated, msi = R x, from the ground-truth cube with a spectral response R (`--msi-response` file, or the default of orthonormal contiguous band groups; `--msi-bands`); the network input is the packed `[bicubic-upsampled LR cube | MSI]` on the high-resolution grid (`hsi_sr_data.build(task="fusion")`), the `fuse` head adds the HSI part back. Families `families.HSI_FUSION` on the blocks of `zoo/ops_hsisr_fusion.py`; `zoo_input` is None (the free grammar would break the packed state). Reference: `hsi_fusion_ref` (per-pixel low-rank least squares, training subspace, rank and prior chosen on validation). `predict.py --msi` is the second input.
- **Not yet available**: real LR/HR pairs (separately measured low-resolution images), real LR-HSI / HR-MSI sensor pairs, the CDDFuse and MCNet architectures, SR-specific band-group attention.

### 14.6 Sequence architectures 2024–2026 (v2.1, `zoo/ops_v21.py`)

- Layers: `RWKV7Attention` + `RWKV7FeedForward` (fla `rwkv7.py`), `KimiDeltaAttention` (fla `kda.py`), `ForgettingAttention` (fla `forgetting_attn.py`), `MultiheadLatentAttention` (fla `mla.py`), `Mamba3` SISO (`state-spaces/mamba` `modules/mamba3.py`). The Triton/CUDA kernels are replaced by the reference recurrences that the original repos themselves use to check kernels (`dplr_recurrence`, `naive_recurrent_kda`, `naive_forgetting_attn`, `mamba3_siso_step_ref`); flash-attn is replaced by exact softmax attention.
- Differences from the original: every RWKV-7 block is a "first layer" (no value residual `v_first` between blocks); Mamba-3 is SISO only, one B/C group, no output norm; MLA has no YaRN; FoX has no qk-norm and no window.
- Blocks: pre-normalization (RMSNorm, RWKV-7 alone uses LayerNorm) + SwiGLU (RWKV-7: ReLU² channel mixing; Mamba-3: no MLP, as in Mamba-2). `scan2d_block` is a DLNet component: scans pixels row-wise in two directions with two separate blocks and then averages.
- Verification: `scripts/verify_v21.py` (job `verify-v21` in `verify-modern.yml`) runs the original layer file unmodified, replacing only the kernels; the regression test `tests/test_v21.py` locks causality, the delta rule, the forget gate, and a hand-computed Mamba-3 step.

## 15. Skills (must be read before working)

The distilled procedures live in `skills/` (index: `skills/README.md`).

**Rules for agents (human/AI):**
1. Before doing any work, find the right skill: read the table in `skills/README.md` or run `grep -ril "<keyword>" skills/*/SKILL.md`.
2. Pick the best-matching skill, read `SKILL.md` in full and follow it. Multi-part work may need several skills (e.g. adding a plugin: `add-domain-plugin` + `evaluate-honestly` + `git-dev-main`).
3. If no skill matches: do the work, then add a new skill (a folder `skills/<name>/SKILL.md` with `name`, `description`, `triggers`) and a line in `skills/README.md`.
4. A wrong or outdated skill: fix the skill in the same commit as the change that caused the drift.
5. In the report to the user, state which skills were used.
6. After a release, QA of the installed product follows skill `release-qa` (`qa/PROCESS.md`, `python qa/release_qa.py`).

## 16. Standard algorithms and hyperparameter estimation

### 16.1 Rule: consult and implement according to the standard algorithm
`ref/optimazeDL/` contains papers (groups `zc_` zero-cost proxy, `wq_` weight quality, `hp_` hyperparameter, `bm_` benchmark) and the authors' official code (`official_code/`, commits pinned in `OFFICIAL_CODE.md`). When adding or changing an estimator of network quality or hyperparameters:
1. Read the paper and the official code first (skill `implement-standard-algorithm`). The formula in the code must match the paper; each function has a docstring stating the paper + arXiv id + equation.
2. Anything not cross-checked against the paper (taken from memory or common practice) must be marked "not cross-checked" in the docstring.
3. Have a test with an **analytic answer** (e.g. a noise scale estimate must match the closed-form formula), not only shape tests.
4. A zero-cost proxy may only be used to drop candidates after measuring its rank correlation (Spearman) with real training results on DLNet's data and comparing against the "parameter counting" baseline. Without that measurement it is informational only and drops nothing.
5. An estimate is only a **proposal**: it must be verified by training with the same budget and is only accepted when clearly better (see 16.2).

### 16.2 Hyperparameters accompanying each baseline
After the search, `dlnet/hparams.py` (running in the last 20% of `--budget`) does the following for each finalist:
- **LR range test** (Smith, arXiv:1506.01186 §3.3): sweep the lr increasing geometrically, take the largest lr that still converges `lr_max`; propose `lr_max/2` (the optimum is usually within a factor of 2 of the largest converging lr), range `[lr_max/4, lr_max]`.
- **Gradient noise scale** (McCandlish, arXiv:1812.06162, equation 2.9 and appendix A.1): `B_simple = tr(Σ)/|G|²` from two batch sizes (16 and 256); propose a batch size that is a power of 2 not exceeding `B_simple`, within [16, 512] and ≤ n_train/4.
- **Normalized weight decay** (Loshchilov & Hutter, arXiv:1711.05101 appendix B.1): when changing the batch `b`, keep `λ_norm` unchanged, i.e. `λ ∝ sqrt(b)`.
- **Verification**: retrain with the proposal using the same number of epochs and seed; only **accept** if the mean validation exceeds the searched version by more than the larger seed standard deviation. Otherwise keep the searched version and record both numbers.

Output: `top<i>_*/config.yaml` and `leaderboard.json` have a `hyperparameters` block (the final values used by `train.py`, with `source`: searched/estimated/accepted, the `noise scale` value, the lr range, the validation scores of both versions); `leaderboard.md` has lr, wd, batch columns.

Not yet done: epochs (currently a default recipe of 100 epochs, cosine, best checkpoint chosen on validation, not estimated), Hyperband/BOHB/ASHA (search is currently a single successive halving bracket).

### 16.3 Zero-cost proxies, cache and time-saving measurements (M5)
- `dlnet/proxies.py`: `naswot` (Mellor, arXiv:2006.04647, following the official `score_networks.py`: `K += x xᵀ + (1-x)(1-x)ᵀ` per ReLU, score `log|det K|`), `synflow` (Tanaka, arXiv:2006.05467: parameters taken in absolute value, all-ones input, score `Σ|θ·∂R/∂θ|`), `grad_norm` (Abdelfattah, arXiv:2101.08134), `params` (baseline). The "not cross-checked" parts are noted in the docstrings.
- **The measurement under rule 16.1 item 4** runs in every `design`: the Spearman of each proxy with the real validation score after rung 1, written to the leaderboard. `used_for_pruning` is always `false`.
- **Measurements (`scripts/bench_search.py`, synthetic data, 2 seeds, 16 epochs, compared with fully training every candidate):**

| Data | Candidates | Time reduction | Same top-1 | Spearman: naswot / synflow / grad_norm / params |
|---|---|---|---|---|
| tabular seed 0 | 10 | 50.0% | yes | not computable / −0.59 / 0.51 / 0.43 |
| tabular seed 1 | 10 | 66.5% | yes | not computable / −0.60 / 0.27 / −0.26 |
| HSI seed 0 | 20 | 68.9% | no (0.969 vs. 0.994) | 0.14 / 0.13 / −0.12 / 0.33 |
| HSI seed 1 | 20 | 69.7% | no (0.956 vs. 0.963) | 0.02 / 0.15 / −0.21 / −0.02 |

- **Conclusion:** no proxy consistently beats parameter counting, and the sign of the correlation even flips between seeds. Therefore **proxies are not used to drop candidates**; enabling that requires measurements on real data first. The time savings currently come from successive halving.
- **Cache** (`search.RunCache`, file `<out>/.dlnet_cache.json`): key = DLNet version + configuration + fingerprint of the split + seed + number of epochs. Only applies to from-scratch training runs (the multi-seed stage, hyperparameter verification).

### 16.4 Intrinsic dimension and capacity estimation (M6)
- `dlnet/profile.py`: `twonn_intrinsic_dim` (Facco 2017, maximum-likelihood form `N/Σ log(r2/r1)`), `mle_intrinsic_dim` (Levina & Bickel 2004 with the MacKay & Ghahramani correction, `k=20`). Both were written from memory, **not yet cross-checked** against the papers (not yet in `ref/`); the tests use data with known dimension and one hand-computed case.
- `intrinsic_dim_report`: runs both on 5 subsamples of 80%, returns mean ± std, `rel_disagreement` and a `stable` flag (std ≤ 15% of the mean and the two estimators differing by ≤ 30%; the thresholds are heuristic). Recorded in `profile.json` (`intrinsic_dim_estimators`) for both the tabular and HSI plugins.
- `capacity_hint`: `min_width` = the smallest power of 2 ≥ 2·d, `scaling_exponent` ≈ 4/d (Sharma & Kaplan, arXiv:2004.10802). **Informational only**, drops no candidates (rule 16.1 item 5).
- HSI: `multilinear_rank_levels` records the Tucker rank at three energy levels 0.90 / 0.95 / 0.99 to show the sensitivity to the threshold.
- **Measurements (`python scripts/bench_estimators.py`):**

| Data | True d | TwoNN | MLE | Disagreement | stable |
|---|---|---|---|---|---|
| linear d=5 in R^50 | 5 | 4.8 ± 0.1 | 5.0 ± 0.0 | 4% | yes |
| linear d=10 | 10 | 9.3 ± 0.1 | 8.4 ± 0.0 | 10% | yes |
| linear d=20 | 20 | 15.7 ± 0.5 | 12.9 ± 0.1 | 20% | yes |
| sphere S^5 in R^20 | 5 | 5.1 ± 0.1 | 4.8 ± 0.0 | 8% | yes |
| d=10 + 5% noise | 10 | 9.9 ± 0.1 | 8.6 ± 0.0 | 14% | yes |
| sklearn iris (150×4) | ? | 3.3 ± 0.3 | 2.4 ± 0.1 | 34% | no |
| sklearn wine (178×13) | ? | 7.4 ± 0.5 | 5.6 ± 0.0 | 28% | yes |
| sklearn breast_cancer (569×30) | ? | 9.5 ± 0.3 | 7.3 ± 0.1 | 27% | yes |
| sklearn digits (1797×64) | ? | 8.8 ± 0.1 | 7.0 ± 0.0 | 22% | yes |
| sklearn diabetes (442×10) | ? | 7.1 ± 0.4 | 5.7 ± 0.0 | 21% | yes |

- **Conclusion:** the estimates are stable across subsamples (std ≤ 0.5) but **biased low when d is large** (d=20 yields 13–16 with 1000 points; this is a known bias of nearest-neighbor-based estimators). On real data the two estimators differ by 21–34%, with MLE always lower. So the number should only be read as "low / medium / high", not trustworthy enough to cut the search space.

### 16.5 Data card, seed selection and standard search algorithms (M15)
- **Data card** (`dlnet/datacard.py`, on the train split only): size, samples per class, imbalance; power-spectrum slope and high-frequency energy; correlation length (absolute and relative to the image side); edge density; positional dependence (between-image variance averaged by class); color-channel correlation; 1-NN; a linear probe on pixels versus on random convolutional features (`conv_bias_gain`). Closed-form tests: 1/f noise gives slope ≈ 2, white noise slope ≈ 0, positional dependence 1 when the class is a fixed pixel.
- **Seed selection** (`dlnet/seeds.py`): architecture properties read from the modules in the spec; DLNet's rules (data card + context `--context`, goal `--goal`) give a prior score and print the reasons; combined by Borda count with meta-learning (Feurer 2015's kNN + the **greedy portfolio of Auto-sklearn 2.0**, arXiv:2007.04074 Algorithm 1) and the **majority vote** of synflow/naswot/snip (Abdelfattah, arXiv:2101.08134 §4) when `--seed-proxies` is on. `--seeds N` keeps N candidates, always including a ResNet as a reference point, at most 2 per family.
- **Search algorithms**: `--scheduler hyperband` (Li et al., arXiv:1603.06560 Algorithm 1; the paper's Table 1 deviates from Algorithm 1 at s = 1..3, DLNet follows Algorithm 1); evolution became **aging evolution** (Real et al., arXiv:1802.01548 Algorithm 1: tournament S drawn with replacement, children added on the right, the oldest is removed; run in batches; DLNet adds crossover with probability 0.3).
- **New proxies**: SNIP (eq. 1 of 2101.08134), ZiCo (following the official `compute_zico.py`), with closed-form tests.
- **Measurement 1: seed selection, same budget** (`scripts/bench_seeds.py`, 120 s, N = 10, pool of 104 candidates, 2 runs; MNIST and Fashion-MNIST: 3000 sub-images of the original train set; textures, shapes: synthetic 1600 images 32×32). Values: mean of the 2 runs of top-1 (val / test):

| Data | All, ordered by prior | Random 10 | Data-driven 10 | Data-driven 10 + Hyperband |
|---|---|---|---|---|
| MNIST 3k | 0.930 / 0.916 | 0.944 / 0.933 | 0.928 / 0.908 | **0.955 / 0.945** |
| Fashion 3k | 0.767 / 0.763 | 0.762 / 0.768 | **0.791 / 0.788** | 0.770 / 0.757 |
| textures | 0.991 / 0.985 | 0.991 / 0.978 | 0.991 / 0.985 | 0.989 / 0.985 |
| shapes | 0.991 / 0.983 | 0.989 / 0.986 | 0.991 / 0.983 | 0.978 / 0.988 |

- **Measurement 2: do the prior and proxies predict ranking** (`scripts/bench_prior.py`, 20 random candidates from the same pool, trained 4 epochs, 2 samplings). Spearman with validation (run 1 / run 2), in parentheses: the number of times in the true top-3 out of 6:

| Data | params | synflow | snip | zico | vote | **seed_prior** |
|---|---|---|---|---|---|---|
| MNIST 3k | +0.52 / +0.83 (2/6) | +0.35 / +0.49 | +0.39 / +0.62 | −0.09 / +0.58 | +0.26 / +0.51 | +0.07 / −0.16 (0/6) |
| Fashion 3k | +0.45 / +0.77 (3/6) | +0.34 / +0.36 | +0.37 / +0.41 | −0.04 / +0.47 | +0.23 / +0.34 | −0.15 / −0.18 (0/6) |
| textures | −0.25 / −0.44 (1/6) | −0.06 / +0.07 | −0.23 / +0.06 | −0.41 / −0.04 | −0.14 / +0.08 | −0.24 / +0.35 (0/6) |
| shapes | +0.22 / −0.20 (3/6) | +0.68 / +0.46 | +0.40 / +0.34 | −0.07 / +0.18 | +0.63 / +0.36 | +0.12 / +0.23 (0/6) |

- **Conclusion (honest):** (1) The prior from the data card **does not predict** the ranking after 4 epochs (Spearman −0.18…+0.35, never in the top-3), so `--seeds` defaults to 0 (keep every candidate, only reorder) and the differences in Measurement 1 are within the noise of 2 runs. (2) Parameter counting remains a strong baseline on MNIST/Fashion; synflow and vote beat it on shapes but not consistently across data, so proxies are still **not** used to drop candidates (§16.1). (3) Hyperband is best on MNIST, worse on Fashion: not enough evidence to change the default. (4) The data card describes the data correctly (textures/shapes: positional dependence ≈ 0, convolution gain +0.5…0.66; MNIST/Fashion: gain ≈ 0), but the hand-written "features → architecture" mapping is not right: that mapping must be learned from the meta-store once there are many real runs (`--meta-store`).
- **Side finding during measurement**: 3-channel images were stored with channels-last strides; torch 2.15 crashes (double free) on multithreaded backward. Fixed (`array_data.to_channels_first` returns a contiguous array) and has a regression test.

### 16.6 ZAP zero-shot surrogate and the AI advisor (M17, M18)
- **Research**: ways to learn the mapping data features → good configuration: kNN on meta-features (Feurer 2015, already present), a static portfolio (Auto-sklearn 2.0, already present), dataset × configuration matrix factorization (PMF, Fusi et al., arXiv:1705.05355: needs the same set of configurations on every dataset, not suited to DLNet's pool that varies with the data), a **zero-shot surrogate learned with a pairwise ranking loss (ZAP, Öztürk et al., arXiv:2206.08476)**: works with configurations described by features, so it was chosen. Task2Vec (arXiv:1902.03545) gives better meta-features but needs a pretrained probe network: not done.
- **Applied**: `dlnet/surrogate.py` (equation 4 of ZAP in score form), the meta-store records each candidate's result, `scripts/build_meta.py`, the built-in meta-dataset `dlnet/data/meta_image.jsonl` (14 sets: CIFAR-10, gray CIFAR-10, CIFAR cat/dog, CIFAR-100 20 classes, flowers, MNIST 3k/14×14/500/color, Fashion 3k/14×14, digits, textures, shapes; 24 random architectures, 4 epochs).
- **Leave-one-dataset-out measurement** (`scripts/bench_surrogate.py`): Borda(ZAP, ZAP without φ, kNN) Spearman +0.67, regret@1 0.061; ZAP +0.54 / 0.061; ZAP without φ +0.69 / 0.075; family kNN +0.55 / 0.096 (best within top-3: 9/14); hand-written rule prior +0.19 / 0.104; parameter counting +0.33 / 0.108; random 0 / 0.175.
- **Conclusion**: learning from previous runs is the best way DLNet has to rank seeds, so it is on by default for ordering (`--surrogate-weight 1`); `--seeds` still defaults to 0 because **dropping** candidates by surrogate at the same budget has not been measured. The data card has not made a Spearman difference with 14 sets: more sets are needed. The ranking after 4 epochs is the learning target, not the result after full training.
- **AI advisor / MCP**: implemented and tested with a simulated advisor and JSON-RPC tests; **not yet** run with real Claude Code, Codex, Antigravity, and its effectiveness has not been measured.

### 16.7 Ranking successive-halving rungs with TSE (v1.5)
- **Research**: TSE (Ru et al., NeurIPS 2021): the sum of training losses over epochs predicts the final ranking better than the early validation score. Ported following the original code rubinxin/TSE@5f55142 (TSE, TSE-E, TSE-EMA μ = 0.9).
- **Applied**: `--rung-score val|tse|val+tse` (Borda), custom `--rungs` (allows a 1-epoch screening rung), `Trainer.epoch_losses`; the MCP tool `dlnet_design` has the same parameters.
- **Measured** (`qa/reports/v1.5.0/`): 7 runs × 24 candidates, the target is val at epoch 6. Spearman: val@1 0.44, TSE@1 0.60, val@2 0.70, val+TSE@2 0.72. Keeping the best network when keeping 1/3: val@2 5/7, TSE@2 4/7. Regret: val@2 is lowest (0.0029). End-to-end (`scripts/bench_rungs.py`, 150 epochs, fashion3k / cifar10_3k / shapes, 1 seed): `val` and `val+tse` give the same top-1 and the same finalists on all 3 sets.
- **Conclusion**: TSE ranks the whole group better but does not keep the head of the ranking better; there is no end-to-end benefit, so **the default stays `val`, `4,12,30`**. The measurement plan was withdrawn (2 repetitions, the `screen` approach) because each run takes 15–23 minutes on CPU. HSI, tabular and large budgets have not been measured.

### 16.8 Basic layer library and rebuilding published networks (v1.8)
- **Goal (user)**: rebuild any network from a paper with a high degree of fidelity, first with basic modules; fill out the store so `design` can find better networks.
- **How it is measured**: `scripts/bench_import.py`, for each network (random weights, no download): `paper import` → card → DLNet network → copy weights by layer name → compare outputs. "Rebuilt" = the same parameter count and an output deviation ≤ 1e-5 × max(1, |y|) (level B).
- **Before v1.8**: 22/65 torchvision networks. The importer only knew conv / BN eps 1e-5 / linear / 7 activations / add / mul / cat / pooling, and stopped at `permute`, `x.shape`, LayerNorm, attention.
- **Changes, re-measured step by step**:
  1. the basic layer library `ops_prim.py`, the `nd` type, aggregation nodes with parameters, the `param` node: 52/65;
  2. probing into subclasses with their own forward (torchvision's LayerNorm2d), `param` created only when used as data: ConvNeXt;
  3. Swin ported from torchvision (`ops_lib.py`), copied by name, single-element concat: 74/75;
  4. a `static` node allows computations on weights only, and only unused parameters count as missing: MaxViT → **75/75**.
  5. For timm: replace sizes computed from shapes with real values; permute qkv `(2, 0, ...)` + `unbind(0)` → select + permute; reshape to merge / split the batch axis (tracking the "batch factor" when probing shapes); reused layers (`share`); constants in the model (`.constants.npz`); `linear_fn` with a bias computed from parameters (timm's Swin v2); LSTM time-major; fill / addcmul / repeat_interleave / norm.
- **Results**:
  - torchvision 0.29: **75/75 bit-identical** (difference 0 except a few networks ≤ 1e-6), 5 networks above 160M parameters not measured.
  - timm 1.0.31 (fixed sample of 200 networks, seed 0):
    - **115/163 networks rebuilt bit-identical (71%)**; 37 networks above 160M parameters not measured.
    - The first measurement with the final code gave 106; 9 more thanks to: dropout in computations on weights, sin / cos, constants created from sizes (`arange`), `~mask`, a filter that is a buffer (BlurPool).
    - Still broken: 26 because `torch.fx` cannot trace them; the rest is a long tail, 1–4 networks per error (`unfold`, `repeat`, `tile`, `getattr` on a module, function `batch_norm` with `training`, `build_grid`, a constant of 5.3 million values, a param used as the input of an operation).
    - On GitHub Actions (job `verify-v18`): torchvision 75/75; timm sample of 60 networks 32/54, measured before the last group of fixes.
- **v1.8.1 (fixing the backlog), re-measured on the same sample of 200 timm networks: 161/163 (99%)**, torchvision still 75/75. Group by group:
  1. tracing by real values (`_ConcreteTracer`): each operation runs on real data as soon as it is recorded, so `if` / `len` / `int` on sizes follow the values of that run; the argument `mask=None` keeps its default; model proxies that the model stores itself during forward (attributes, EfficientViT's cache dict) are removed after tracing. All 26 networks formerly "torch.fx cannot trace" are now rebuilt;
  2. everything computed only from sizes, constants, buffers becomes a constant (Sapiens / Lingbot grids, Swin v2's 5.3-million-value mask via `.constants.npz`);
  3. new static steps: tile / repeat, repeat_interleave, pad, interpolate, chunk / split / unbind, batch_norm (NF-Net's weight standardization), conv layers (XCiT);
  4. `unfold_axis`, `im2col`, `col2im` (HaloNet, TNT, VOLO);
  5. re-reading a tensor after an in-place operation (NFNet's `out.mul_(skipinit_gain)`: previously off by 0.025);
  6. `stack(xs, 0).sum(0)` (EfficientViM), params / constants expanded or repeated along the batch then passed through Linear (PE-Core, NaFlexViT, ConViT, XCiT), scalar parameters, `F.rms_norm`.
- **Memory**: import only keeps the shape of activations (Swin v2 384 px: 9.9 → 3.3 GB); `Graph.forward` frees outputs after their last read (forward 13.6 → 4.4 GB).
- **Stricter check**: `rebuild_check` compares on batch 3, different from the import's batch 2, so constants that happen to depend on the batch are caught (TinyViT's `cls.expand(B, ...)` had been frozen before the fix).
- **Real bug found along the way**: the head of a single-axis `nd` feature averaged over the batch axis too (`x.mean(())`).
- **2 networks remain that cannot be written as a card per sample**: CSATv2 (`q @ k.transpose(-1, -2)` on a (B, N) tensor mixes samples within the batch, although the comment in the original code says (B, N, N)); EfficientNet-CondConv (per-sample weights, merging the batch into channels and then a grouped conv). Use a level-A card.
- **Blocks for search** (`ops_v18.py`):
  - `pconv_block` (FasterNet), `gated_cnn_block` (MambaOut), `mobilevit_block`, `mobilevitv2_block` (MobileViT v1/v2), `sdta_block` (EdgeNeXt);
  - ported from timm 1.0.31, `scripts/verify_v18.py` 14/14 configurations bit-identical;
  - **not yet measured** whether they help `design` find better networks on real data.
- **Rules drawn**:
  - basic ops do not use `lambda` in the constructor, because the standalone `model.py` must be able to rewrite them;
  - an op built with wrong parameters must raise `ValueError`;
  - a torch.nn subclass with its own forward is not a leaf.

## 17. User documentation `doc/` and version-based update rules

`doc/` is documentation for users and developers; `agent.md` is the plan, rules and detailed measurements. Structure:

| File | Content | How it is updated |
|---|---|---|
| `doc/README.md` | table of contents, the line **"Docs version: X.Y.Z"** | the version line is edited by `scripts/release.py bump` |
| `doc/user-guide.md` | installation, data, running, optimization objectives, reading results, retraining, troubleshooting | hand-written |
| `doc/architecture.md` | pipeline, code folders, zoo, plugins, output package | hand-written |
| `doc/algorithms.md` | algorithms, sources, places not cross-checked, summary of measurements | hand-written |
| `doc/cli.md`, `doc/zoo.md` | command reference, module catalog | **auto-generated** (`python scripts/gen_docs.py`), do not edit by hand |

**Rules (mandatory for every change and every release):**
0. **Whenever there is a change or upgrade, `README.md` and the docs in `doc/` must be updated** (at least one hand-written page: `user-guide.md`, `architecture.md` or `algorithms.md`; the auto-generated `cli.md`/`zoo.md` do not count). The numbers in the README (module count, family count, version, features) must match the code; `tests/test_docs.py` checks the module count. Automatically: `python scripts/release.py docs` compares against the latest tag; if code in `dlnet/` changes but neither the README nor `doc/` changes, the `lint` job raises a warning on ordinary commits and **an error on release commits** (a version without a tag yet), so a release is impossible while the docs are not updated.
1. A commit that changes user-visible behavior (commands, options, data formats, output, algorithms, measurements) also fixes the relevant `doc/` page in the **same commit**, like the CHANGELOG rule. Adding a CLI option or a new op: run `python scripts/gen_docs.py`.
2. The docs only describe what exists in the code and has been measured; what is not done or negative results are stated clearly as in `agent.md`.
3. The release commit uses `python scripts/release.py bump X.Y.Z`: changes the version in `pyproject.toml`, `dlnet/__init__.py`, `doc/README.md`, opens the CHANGELOG section, regenerates `doc/cli.md`, `doc/zoo.md`.
4. Automatic checks: `python scripts/release.py check` (docs version = package version) and `tests/test_docs.py` (auto-generated docs match the code, no broken links, every optimization objective and command is mentioned). CI runs both, so out-of-date docs cannot be released.
5. Every new milestone: add a section to `doc/algorithms.md` (algorithm + source + measurements) and the usage guide to `doc/user-guide.md`.

## 18. Proposed upgrade roadmap (after the v0.17 audit)

Prioritized by (benefit to users) / (effort). P0 = stability, do first; P1 = efficiency; P2 = smarter. Each item has evidence from §9.1 or earlier measurements.

### P0. Stability and reproducibility
1. ~~**The seconds budget must be respected**~~ (done v0.18.0, §9.2): time limits for each stage before the search (data card, baselines, proxies), write a "budget spent per stage" table into the leaderboard, warn when over by > 10%. Evidence: 30 s runs take 35–138 s.
2. ~~**Thread-count control**~~ (done v0.18.0, §9.2) (`--threads`, `threadpoolctl` for sklearn/OpenMP + `torch.set_num_threads`): avoid thread contention (HistGradientBoosting 0.07 s → 11.6 s when the machine is busy) and multithreaded crashes like torch 2.15's (§16.5).
3. ~~**Valid JSON**~~ (done v0.18.0): write `NaN`/`inf` as `null` (`allow_nan=False` + sanitizing), with tests; currently `profile.json` can contain `NaN`.
4. **Reproducibility manifest** in `leaderboard.json`: DLNet version, torch, numpy, thread count, device, seed, budget mode, data fingerprint; `--deterministic` enables `torch.use_deterministic_algorithms`.
5. **Resume after interruption**: a step-by-step journal so `design` can rerun and continue from the unfinished rung, not just from the stage-2 cache.
6. **Check input data early**: classes with < 3 samples, extreme imbalance, images too large for RAM, segmentation labels out of range: report a clear error before spending budget.
7. **Stronger tests**: property-based tests (hypothesis) for the zoo grammar ("every sampled spec builds and backpropagates"), mutation testing (mutmut) for `objectives`, `search`, `export.verdict`; raise the coverage floor gradually.
8. **A single source for code in the exported package**: `gan_data.py` copied from `gan_run.py` instead of rewritten.

### P1. Efficiency
1. ~~**GPU and mixed precision**~~ (code done v0.19.0, not yet measured on a real GPU, §9.3) (`--device auto`, AMP bf16/fp16, `channels_last`): DLNet currently only runs on CPU; this is the largest possible speedup (typically 10–50× for CNNs).
2. **Train many candidates in parallel** (multiple processes / multiple GPUs) with **ASHA** (arXiv:1810.05934, already in `ref/`): asynchronous successive halving does not wait for the whole rung.
3. **Multi-fidelity over data**: the first rung uses a data subset / downscaled images (Hyperband with the number of samples as the resource), only good candidates see all the data.
4. **Early stopping by learning curve** (learning-curve extrapolation, freeze-thaw BO, arXiv:1406.3896 in `ref/`): drop a candidate mid-rung when its curve cannot beat the threshold.
5. **Initialize children from parents** in evolution (network morphism / Net2Net): children inherit weights instead of training from scratch.
6. **Classical baselines run in parallel** with the search and with a data-size limit (HistGradientBoosting on large data).
7. **Lighter exported packages**: export ONNX/TorchScript, fuse RepVGG on export, quantization for `--objective params|flops`.

### P2. Smarter
1. **A larger and better-targeted meta-dataset**: add datasets, with labels that are results after full training instead of 4 epochs; only then measure **dropping** candidates by surrogate at the same budget (§16.6).
2. **Better meta-features**: Task2Vec (arXiv:1902.03545) or embeddings from a small probe network instead of the hand-written data card.
3. **Model-based configuration proposals** (BOHB, arXiv:1807.01774; TPE): generate architectures from a learned distribution instead of random sampling in the grammar.
4. **Measure the AI advisor** on real data, multiple seeds, the same epoch budget; only raise the weight when it clearly wins.

### 18.1 New order after the v0.19 quality audit (replaces the order above)
A team of 4 audit agents (`qa/`, skill `quality-audit`) scored 34 criteria: 6 PASS, 17 PARTIAL, 11 FAIL. Details, evidence and sources: `qa/reports/v0.19.0/SUMMARY.md`.
- ~~**Milestone 1 (P0, fix wrong results)**~~ (done v0.20.0, §9.4): Hyperband crashing when hitting the deadline exactly; isolate failed or NaN candidates; rank only at the same epoch count, with an epoch column; honest noise when there is only 1 run; fix `best-small` and `most-stable`; verdict with a noise threshold on test; warnings for abnormal one-hot and HSI pixel splits.
- ~~**Milestone 2 (P1, budget)**~~ (done v0.21.0, §9.5): candidate pool sized by budget (finalists ≥ rung 2–3); the hyperparameter stage is off at small budgets and counts real hours too; drop the hand-written prior from Borda; evolution and Hyperband only on when the budget suffices, in the long run use ASHA.
- ~~**Milestone 3 (P1, output networks)**~~ (done v0.22.0, §9.6; EMA, mixup remain): a modern training recipe (augmentation, label smoothing, warmup, EMA, mixup; ablation shows up to 17 points on CIFAR); the exported package has `model.pt`, `preprocess.json`, `predict.py`, ONNX; error messages and input checks.
- **Milestone 4 (P2, cutting edge)**: pretrained (timm/DINOv2, TabPFN v2); TabM/PLR, PatchTST/iTransformer, Mamba-HSI, graph transformer; DEHB/PriorBand/LC-PFN; measure on GPU.
Each milestone ends with a rerun of the audit team.

### 18.2 Roadmap v1.5 – v1.7 (approved by the user)
- **v1.5**: MCP server over HTTP (`dlnet serve`, done); research on seed selection / qualifying-round ranking (TSE, end-to-end measurement in progress; the default only changes when top-1 is truly better).
- **v1.6**: Windows / macOS / Linux installers (since v2.9.0 only Windows x64 and Linux x64 .deb/.rpm); every release tag must have all installers (forcing machine: `release.yml` → `installers.yml` → `release.py assets`).
- **v1.7** (UI settled: Artifact "minimal DLNet UI", 6 screens: workspace, runs, files, new run, one run, AI/MCP):
  - The CLI remains primary; the UI is optional, only reads the workspace folder on disk and runs exactly the CLI commands (showing the corresponding command on every screen).
  - **English only, with a single string table** (`dlnet/ui/i18n/en.json`): the test fails if a key is missing, a string is empty, or a displayed string is hard-coded in HTML/JS outside the string table.
  - **Light / dark mode**: follows the operating system by default, has a toggle button, remembers the choice; every color is a token, with a contrast check ≥ 4.5:1 in both modes.
  - Comparing 10–20 papers in one command: `dlnet plan` (up-front estimates: parameters, FLOPs, VRAM, measured s/epoch, total time, level A/B/C, the number reported in the paper, a rough early forecast), robust running (a failure in one baseline does not stop the whole run, resumable, multiple GPUs), statistical significance tests, LaTeX table export.
  - Order: the CLI part first, the UI after.
- **Done in v1.7**:
  - CLI: `dlnet plan` (real s/epoch measurement, simulated successive halving, paper time, skipped cards, the classical score to beat), `design --papers` runs robustly (each card's error is recorded, progress i/N), paired t-test + Holm, `results.tex` and `dlnet latex`, the MCP tool `dlnet_plan`.
  - The `dlnet ui` interface: 6 screens; the string table checked by tests (`tests/test_ui.py`); light/dark with contrast tests ≥ 4.5:1; loopback security + token + Host/Origin.
  - **Not done** (stated clearly to avoid misunderstanding): the paper FLOPs/VRAM and the early score forecast in `plan`; resuming a paper comparison after interruption; multi-GPU splitting.

### 18.3 Versions after the audit roadmap (`upgrade/`)
The P0/P1/P2 history above stays. Planned versions from 2.5.0 (`dlnet update` / `uninstall`) to 3.5.0 (verifier, agent adapters, MAP-Elites archive, explore/evolve loop, MCP tools and GPU runner, paper bridge) are written one file each in [`upgrade/`](upgrade/README.md) (status table, scope, test plan, acceptance mapped to tests or `qa/scenarios/` IDs). Install and agent-integration checks run with `python qa/run_scenarios.py` (checklist group I).

## References
All PDFs are in `ref/` (index: `ref/README.md`); the algorithms for estimating quality and hyperparameters are in `ref/optimazeDL/` (§16).

- Pfeiffer, Ruder, Vulić, Ponti. *Modular Deep Learning.* arXiv:2302.11529.
- Hu et al. *LoRA*; Houlsby et al. *Adapters*; Li & Liang *Prefix-tuning*; Lester et al. *Prompt tuning*.
- Gregor & LeCun *LISTA*; Monga et al. *Algorithm Unrolling*.
- Kolda & Bader *Tensor Decompositions and Applications*; Oseledets *Tensor-Train*.
- Öztürk et al. *Zero-Shot AutoML with Pretrained Models* (ZAP, arXiv:2206.08476); Fusi et al. *Probabilistic Matrix Factorization for AutoML* (arXiv:1705.05355); Tan et al. *MnasNet* (arXiv:1807.11626); Elsken et al. *LEMONADE* (arXiv:1804.09081).
- Real et al. *Regularized Evolution* (arXiv:1802.01548); Feurer et al. *Auto-Sklearn 2.0* (arXiv:2007.04074); Öztürk et al. *Zero-Shot AutoML with Pretrained Models* (arXiv:2206.08476); Achille et al. *Task2Vec* (arXiv:1902.03545, not yet used).
