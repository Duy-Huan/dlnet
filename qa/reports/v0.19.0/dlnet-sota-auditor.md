# Audit of group C (cutting edge) — DLNet 0.19.0

## Environment and data

- Machine: 4 CPUs, no GPU, shared with 3 other audit agents running at the same time (load average 4–5 most of the time). Every `dlnet design` command uses `--threads 1 --no-cache`, an epoch budget; the self-written scripts set `torch.set_num_threads(1)`.
- Python, torch 2.15.0 (CPU), scikit-learn 1.9.1.
- Real datasets used (directory `QA_DATA`): `fashion3k.npz` (grayscale images 28×28, 10 classes), `cifar10_3k.npz` (32×32×3, 10 classes), `breast_cancer.csv`, `wine.csv` (tabular, target column `y`). A stratified 60/20/20 split, seed 0 (the same split for DLNet, the standard networks and the classical baselines).
- Working directory: `QA_WORK/sota/` (script `std_net.py`, `run_*.sh`, logs `d_*.log`, `t_*.log`, results `std_results.jsonl`, `std_ablation.jsonl`, `tab_top1_retrain.txt`, `top1_30ep_*.txt`, outputs `d_fashion3k/`, `d_cifar10_3k/`, `t_breast_cancer/`, `t_wine/`).
- Total time: about 2.5 wall-clock hours (over the 60–90 minute plan: one run of `fashion3k --budget 300ep` was stopped after 30 minutes in the `[hparams]` stage and its results were lost; the image `design` runs took 25–36 minutes for 60–100 epochs, see finding Q3).
- A web search tool was available: SOTA sources marked "(verified)" were looked up on the web during this audit; those marked "(from knowledge)" were not source-checked online.

## Scoring table

| ID | Result | Evidence (command, measurement, file:line) |
|---|---|---|
| C1 | PARTIAL | The zoo has modern families for images (ConvNeXt, EfficientNetV2 FusedMBConv, ConvNeXt-V2's GRN, RepVGG, ViT, MLP-Mixer, Mamba/Mamba-2 blocks), segmentation (SegFormer, UPerNet, DeepLabv3+, UNet++), tabular (FT-Transformer), series (TCN, Transformer, Mamba preset). Strong 2023–2026 families are missing for: tabular (TabM, PLR numeric encoding, TabPFN), series (PatchTST, iTransformer), HSI (Mamba HSI, SSFTT), graphs (graph transformer), recommenders (DCNv2, SASRec/HSTU). `doc/zoo.md`; `dlnet/zoo/families.py:24-62`; `dlnet/zoo/presets.py:25-474`. Detailed table in section C1 below. |
| C2 | FAIL | `core.Trainer` (`dlnet/core.py:190-299`): AdamW, grad clip 5.0 (`:272`), CrossEntropy **without** label smoothing (`:222`), AMP bf16/fp16 only on CUDA. `train_full` (`:302-313`): cosine without warmup, keeps the best val checkpoint. In the search (`search.run_search`, `dlnet/search.py:173-187`) `fit` is called without a scheduler → constant LR. No augmentation at all (grep `flip|crop|randaug|mixup|cutmix|smoothing` in `dlnet/` = 0 results), no EMA, no mixup/cutmix, no warmup; stochastic depth exists only in the `res` op and is only randomly mutated to 0/0.1 (`dlnet/zoo/space.py:342`), no preset turns it on. Measured ablation: augmentation + label smoothing raise the standard network's test by +2.3 points (Fashion) and **+17.3 points** (CIFAR) at the same 30 epochs. |
| C3 | PARTIAL | Measured on 4 sets (2 image, 2 tabular), table C3 below. At the same number of epochs the top-1 used: DLNet ≥ standard network on 2/4 sets (Fashion wins, CIFAR equal/slightly better; the 2 tabular sets lose slightly on test, saturated). At 30 epochs (the exported `train.py` recipe): CIFAR DLNet wins (test 0.609 vs 0.573), Fashion loses (0.800 vs 0.852). The top-1 DLNet delivered on Fashion (4 epochs) **loses** to RandomForest (test 0.779 vs 0.831). The "≥ 2/3 sets" threshold is met only under one way of counting, and the tabular difference is within noise → PARTIAL. |
| C4 | PARTIAL | Present: SH, Hyperband, aging evolution, ZAP surrogate, zero-cost proxy (including ZiCo 2023), AI advisor (LLM ranks/proposes specs, `doc/ai-advisor.md`, not measured). Missing: model-based multi-fidelity search (BOHB, DEHB), using expert priors in the schedule (PriorBand), learning-curve extrapolation (LC-PFN, ifBO), asynchronous ASHA for many GPUs, LLM-guided NAS generating verified code (EvoPrompting, LLMatic). `doc/algorithms.md` §1–4. |
| C5 | FAIL | There is no path to fine-tune from available weights: no `torch.hub`, `timm.create_model(pretrained=...)`, `weights=` or loading an external checkpoint (grep in `dlnet/`; only `load_state_dict` of its own best checkpoint, `dlnet/core.py:312`). No TabPFN for tabular. The word "pretrained" appears only in the ZAP description (`dlnet/surrogate.py:4,16`). Recorded as the biggest gap for small-data images/HSI. |
| C6 | PARTIAL | Present: mixed precision bf16/fp16 on CUDA (`dlnet/core.py:172-185`), `channels_last` on GPU (`:208-211`), `RepVggBlock.fuse()` (`dlnet/zoo/ops_img.py:385`). Missing: the exported package does not call `fuse()` (grep `.fuse(` in `dlnet/` = 0 calls), no `torch.compile`, no ONNX/TorchScript/`torch.export` export, no quantization (PTQ/QAT), no Conv+BN fusion at inference. |

## C1 — The architecture zoo versus SOTA 2023–2026

| Domain | DLNet has (family / preset / op) | Currently strong group | Missing / remarks |
|---|---|---|---|
| Image classification | cnn, resnet(+SE, preact, ResNeXt, Wide), densenet, mobilenetv2, efficientnet (FusedMBConv), convnext (+GRN), regnet, repvgg, vit, mixer, mamba2 patch, sknet, ghostnet, res2net | ConvNeXt V2 (arXiv:2301.00808, from knowledge), ViT/DeiT III with a strong recipe, small CNN + modern recipe (ResNet strikes back, arXiv:2110.00476, verified); for small data: fine-tune a pretrained backbone (DINOv2 arXiv:2304.07193, from knowledge) | The architectures are sufficient; the gaps are the **training recipe** (C2) and **pretrained models** (C5), not the block zoo |
| Segmentation | UNet, UNet++, FPN, DeepLabv3/v3+, PSPNet, LinkNet, UPerNet, SegFormer | Mask2Former (arXiv:2112.01527), SAM/SAM 2 (arXiv:2304.02643, 2408.00714), nnU-Net for medical (from knowledge) | Missing mask-transformer-style decoders and every pretrained encoder |
| Time series | tcn, gru, ts_transformer; presets mamba, textcnn, resnet1d | PatchTST (arXiv:2211.14730, ICLR 2023, verified), iTransformer (arXiv:2310.06625, ICLR 2024, verified) | Missing patching + channel independence (there is a `patchify` op for `ser` but not yet a family), missing per-variable tokens |
| Tabular | mlp, resmlp, tt/tr_resmlp, lowrank, ft_transformer, moe_mlp, fm_mlp, dcn | TabM (arXiv:2410.24210, ICLR 2025, verified), TabPFN v2 (Nature 2025, verified), PLR numeric embedding (arXiv:2203.05556, from knowledge) | Missing TabM/BatchEnsemble, numeric embedding, TabPFN. C3 measurement: on 2 tabular sets the top-1 does not beat a standard MLP or logistic regression |
| HSI | cnn1d/2d/3d, HybridSN, SSRN, resnet2d, convnext2d, spec_transformer, composed | SSFTT, SpectralFormer; Mamba for HSI: SS-Mamba (arXiv:2404.18401), S2Mamba (arXiv:2404.18213), MambaHSI (arXiv:2501.04944) (verified) | The `mamba_block` op exists but is not yet an HSI family; missing a spectral-spatial tokenizer like SSFTT |
| Graphs | GCN, GAT, GraphSAGE, GIN, graph_mlp | GraphGPS (arXiv:2205.12454, from knowledge), GNNs with positional encoding | Missing graph transformer / PE |
| Recommenders | MF, NCF, FM, DLRM, cross_net (DCN v1) | DCNv2 (arXiv:2008.13535, from knowledge), sequence models SASRec, HSTU (arXiv:2402.17152, verified) | Missing sequential user-behaviour models |

## C3 — A measured comparison

Hand-written standard network (`QA_WORK/sota/std_net.py`): images = ResNet-18 with a 2-2-2-2 BasicBlock layout, width 16-32-64-128 (≈ 0.70 M parameters); random crop (pad 2 for 28 px, pad 4 for 32 px, reflect) + horizontal flip; label smoothing 0.1; AdamW lr 2e-3, wd 0.05; 2-epoch warmup + cosine; batch 128; keep the best val checkpoint (like `train_full`). Tabular = MLP 3×256 + BN + dropout 0.1, same recipe (batch 64). The split is taken with `array_data.build` / `core.prepare` seed 0.

DLNet's top-1: `dlnet design --budget {100ep Fashion, 60ep CIFAR (--per-family 1 --zoo 6 --evolve 0), 1500ep tabular} --threads 1 --no-cache --seed 0 --topk 1 --no-proxies`. The image top-1 was trained for only **4 epochs** (`epochs_used: 4` in `config.yaml`), the tabular top-1 for 30 epochs.

| Set | DLNet top-1 as delivered (epochs) val / test | Standard network at the same epochs val / test (seed mean) | DLNet `train.py` 30 ep val / test | Standard network 30 ep val / test | Best classical baseline by val: val / test |
|---|---|---|---|---|---|
| fashion3k | mobilenetv2 78 k: **0.802 / 0.779** (4 ep, 1 seed) | ResNet 0.755 / 0.751 (4 ep, 2 seeds) | 0.857 / 0.800 (seed 0) | **0.875 / 0.852** (2 seeds: 0.881/0.854; 0.869/0.849) | RandomForest 0.840 / 0.831 |
| cifar10_3k | cnn 289 k: 0.404 / 0.426 (4 ep) | ResNet 0.399 / 0.419 (4 ep, 2 seeds) | **0.622 / 0.609** (seed 0) | 0.591 / 0.573 (2 seeds: 0.589/0.574; 0.594/0.572) | HistGB 0.362 / 0.355 |
| breast_cancer | zoo_glu_lowrank_linear 3.6 k: 0.965 / 0.983 (30 ep) | MLP 0.959 / **0.977** (3 seeds; test 0.991/0.957/0.983) | 0.965 / 0.962 (3 seeds) | 0.959 / 0.977 (MLP, 30 ep, 3 seeds) | LogReg 0.947 / **0.991** |
| wine | ft_transformer 17.5 k: 0.971 / 1.000 (30 ep) | MLP **1.000** / 0.974 (3 seeds) | 1.000 / 0.966 (3 seeds) | 1.000 / 0.974 (MLP, 30 ep, 3 seeds) | RandomForest 1.000 / 1.000 |

Retraining the tabular top-1 with `train.py --epochs 30` over 3 seeds (`tab_top1_retrain.txt`): breast_cancer val 0.965 (all 3 seeds) / test 0.983, 0.939, 0.965 (mean 0.962); wine val 1.000 / test 0.949, 0.974, 0.974 (mean 0.966). The standard MLP: test mean 0.977 (breast_cancer), 0.974 (wine). The differences are within seed noise (test std ≈ 0.02) — no win/loss can be concluded on tabular; neither beats logistic regression on breast_cancer.

Recipe ablation (standard network, 30 ep, seed 0, `std_ablation.jsonl`): removing augmentation and label smoothing → Fashion val 0.869 / test 0.831 (versus 0.881 / 0.854), CIFAR val 0.430 / test 0.401 (versus 0.589 / 0.574). That is, on the CIFAR subset, a ResNet without augmentation collapses by 17 points because of overfitting; DLNet currently trains every candidate **without** augmentation.

Reading the results (distinguishing measurement from inference):
- Measured: at the number of epochs DLNet actually uses to choose and report (4), the image top-1 ≥ the standard ResNet (Fashion +4.7 val / +2.8 test; CIFAR +0.5 / +0.7, within noise). At 30 epochs, the result splits: on CIFAR DLNet is 3 test points better, on Fashion it loses by 5 test points.
- Measured: with `--budget 100ep` on Fashion, the model DLNet delivers (0.779 test) loses to RandomForest (0.831) and the leaderboard says exactly that (`[verdict] beats_reference=False`). It is the too-small number of epochs (4) that makes the top-1 poor; `train.py` at 30 epochs lifts it to 0.800, still losing to RF.
- Inferred (not measured): adding augmentation + label smoothing to `Trainer` would probably raise DLNet's top-1 on colour images by many points, according to the ablation above.
- One seed for the DLNet image column and one split: not enough to generalize; it needs ≥ 2 seeds and ≥ 2 splits.

## Findings

### Critical
- **N1 (C2, C3). There is no data augmentation or label smoothing in any image/HSI training recipe.** `dlnet/core.py:222` (default CrossEntropyLoss), no data transformation in `Trainer.fit` (`:251-282`). Ablation: lacking them costs the standard ResNet 17.3 test points on the CIFAR-10 subset and 2.3 points on Fashion. With small data (exactly the scope DLNet targets), this is the largest deviation from standard practice, and it also biases the architecture ranking toward small, less overfitting networks.

### Important
- **Q1 (C3). With a moderate epoch budget, the top-1 is trained for only 4 epochs.** `--budget 100ep` over 76 candidates (Fashion) and `60ep` over 14 candidates (CIFAR) both stop at round 1 (`[search] round 1 (4 ep) … time budget reached`, `d_fashion3k.log`, `d_cifar10_3k.log`); `config.yaml` records `epochs_used: 4`. The leaderboard therefore compares networks that have not converged; the Fashion top-1 loses to RandomForest. The number of candidates should be estimated from the budget (e.g. ≥ η candidates reaching the final round) or a warning given when the top-1 has < 12 epochs.
- **Q2 (C5). No pretrained / foundation model.** With 1 800 training images, fine-tuning a pretrained backbone (e.g. ResNet/ConvNeXt from timm, DINOv2) usually far outperforms any network trained from scratch (from knowledge, not measured here — the machine has no weights and the network may be blocked). For tabular data ≤ 10 000 rows, TabPFN v2 is reported to beat tuned baselines (Nature 2025, verified).
- **Q3 (C4/operations). The `[hparams]` stage and evaluation take most of the wall-clock time.** `d_fashion3k` (`[budget]`): search 330 s/44 ep, evolution 552 s/36 ep, **hparams 1 242 s/20 ep**, a total of 2 174 s for "100ep"; `d_cifar10_3k`: hparams 616 s. The hparams estimate also gives a very low val (mobilenetv2: searched 0.802, estimated 0.175) and was never accepted on the 4 sets that were run. The epoch budget does not bound real time (related to R7/A5/A9 of the other groups).
- **Q4 (C2). The search uses a constant LR, the export recipe uses cosine without warmup.** `dlnet/search.py:183` calls `fit(...)` without a scheduler; `train_full` (`dlnet/core.py:305`) uses cosine. The ranking in the search and the final recipe differ; no warmup, no weight EMA, no mixup/cutmix, and no preset uses stochastic depth.
- **Q5 (C1). Tabular and time series lack the currently strong families** (TabM, PLR embedding, PatchTST, iTransformer). Measured: on 2 tabular sets, DLNet's top-1 does not beat a standard 3×256 MLP or logistic regression.

### Nice to have
- **K1 (C6).** The exported package does not fuse RepVGG itself (`fuse()` exists at `dlnet/zoo/ops_img.py:385` but is not called), no Conv+BN fusion, no ONNX/TorchScript export, no `torch.compile`, no quantization.
- **K2 (C1).** HSI has a Mamba op but no Mamba/SSFTT family for HSI; graphs lack a graph transformer; recommenders lack a sequential model.
- **K3 (C4).** Missing model-based multi-fidelity optimization (BOHB/DEHB), expert priors in the schedule (PriorBand), learning-curve extrapolation (LC-PFN) — methods that help avoid stopping at round 1 as in Q1.

## Upgrade proposals

| Proposal | Why (evidence) | Source (paper / reference code) | Effort | Expected benefit |
|---|---|---|---|---|
| A training recipe per domain: images = random crop + flip (+ TrivialAugment), label smoothing 0.1, linear warmup, optional mixup/cutmix, EMA; HSI = patch flip/rotation; record it in `config.yaml` and `train.py` | N1: ablation −17.3 points CIFAR, −2.3 points Fashion when missing | ResNet strikes back arXiv:2110.00476 (verified); timm `create_transform`; TrivialAugment arXiv:2103.10158 (from knowledge) | M | +3…+15 points on small images (estimated from the ablation); a fairer ranking for large networks |
| Use the same scheduler (warmup + cosine per round) in the search and the export recipe | Q4 | Li et al. Hyperband arXiv:1603.06560 (schedule by resource) | S | A ranking that matches full training better (related to R6) |
| Budget guard: a maximum number of candidates such that ≥ 1 candidate reaches round 30 ep; a warning when the top-1 has < 12 ep; allow dropping `[hparams]` or limiting it by time | Q1, Q3: top-1 at 4 ep loses to RF; hparams 57 % of Fashion's time | DEHB arXiv:2105.09821 (verified); PriorBand arXiv:2306.12370 (verified) | S–M | The delivered model is better converged, real time matches the budget |
| A pretrained fine-tune path (timm/torchvision backbone, DINOv2) as an image/segmentation candidate family; TabPFN v2 as a baseline/candidate for tabular ≤ 10 k rows | Q2, C5 FAIL | TabPFN v2 Nature 2025 (verified); DINOv2 arXiv:2304.07193 (from knowledge); timm | M–L | Usually the biggest jump on small data |
| A TabM tabular family + PLR numeric embedding | Q5: the tabular top-1 does not beat a standard MLP | TabM arXiv:2410.24210 ICLR 2025 (verified); Gorishniy et al. arXiv:2203.05556 (from knowledge) | M | The strongest published tabular DL family |
| PatchTST and iTransformer series families | C1 | arXiv:2211.14730, arXiv:2310.06625 (verified) | M | Catches up with the time-series standard |
| An HSI Mamba family (SS-Mamba/MambaHSI) and SSFTT, using the existing `mamba_block` | K2 | arXiv:2404.18401, 2501.04944 (verified) | M | Catches up with HSI SOTA 2024–2025 |
| Deployment export: call RepVGG `fuse()` + Conv-BN fusion at export, `torch.export`/ONNX, an optional `torch.compile`, PTQ int8 | K1 | PyTorch `torch.onnx`, `torch.ao.quantization`; RepVGG arXiv:2101.03697 | S–M | Faster inference, easier deployment |
| Measure the AI advisor as LLM-guided NAS, or add a verified code-generation loop (EvoPrompting style) | K3, C4 | EvoPrompting arXiv:2302.14838; LLMatic arXiv:2306.01102 (verified) | M | Extends the space beyond a fixed zoo |

## Limits of this audit

- CPU only, no GPU; the machine is shared, so seconds are not used to compare speed (only accuracy).
- The DLNet image column: 1 `design` run (seed 0) and 1 seed for `train.py` at 30 ep; the standard image network 2 seeds; tabular 3 seeds. A single split. Not enough to generalize; the tabular differences are within noise.
- The CIFAR `design` run used a reduced configuration (`--per-family 1 --zoo 6 --evolve 0 --budget 60ep`) because of time; the Fashion run `--budget 300ep` was stopped after 30 minutes in the `[hparams]` stage (no result). HSI, time series, segmentation, graphs and recommenders were not measured for C3.
- The standard networks were not tuned (one set of lr/wd); a ResNet-18 of width 16 may not be optimal for CIFAR at 30 epochs (DLNet wins there). Pretrained / TabPFN (C5) were not measured because the machine has no weights available.
- Sources marked "from knowledge" were not checked online this time.
