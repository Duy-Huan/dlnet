# Survey of cutting-edge modules for the zoo (after v0.24.0)

Date: 2026-11-11. Sources: paper and GitHub search (links at the end). Goal: choose the blocks to bring into `dlnet/zoo` to enrich the architecture search space.

## Selection criteria

A block should enter the zoo only when it meets all four conditions:

1. **Has official PyTorch code**: so it can be ported faithfully and compared numerically on CI (like `verify_freq.py`, `verify_modern.py`).
2. **Can be rewritten in pure torch**: no dedicated CUDA/Triton kernel, because DLNet runs on CPU.
3. **Suits the small-to-medium data** DLNet targets, not the kind that is only strong when pretrained on billions of samples.
4. **Fits into the grammar**: takes and returns the right tensor kinds (`vec`, `seq`, `map`, `ser`, `vol`, `graph`, `ids`), so that Hyperband and evolution can use it automatically.

The zoo currently has 100 ops. Already present: ResNet/ConvNeXt/MBConv/RepVGG/GhostNet, SE/CBAM/ECA/CoordAttn, Transformer/window attention, Mamba-1/2, PatchTST/iTransformer, TabM/PLR, GCN/GAT/SAGE/GIN, DLRM/FM, and since v0.24 GFNet/AFNO/FNO/FFC/FcaNet/FNet.

Every number below is **self-reported by the authors**, not independently re-measured; DLNet must re-measure at the same budget before concluding.

## Group 1: shared operators, high value, low cost (proposed for v0.25)

These blocks are drop-in replacements that apply to many data domains at once, so they multiply the number of architectures the grammar can produce.

| Block | Source | Idea | How it fits into DLNet | Official code |
|---|---|---|---|---|
| **Gated Attention** | Qiu et al., NeurIPS 2025 (oral; used by Qwen3-Next) | per-head sigmoid gate after SDPA: adds nonlinearity, sparse attention, removes the "attention sink", stable at large LR | an optional `gate` for `self_attn`, `transformer_block`, `window_attn`, PatchTST/iTransformer | qiuzh20/gated_attention |
| **Differential Attention** | Ye et al., ICLR 2025 (oral, Microsoft) | attention = difference of two softmax maps, cancels noise, sparser focus | op `diff_attn` / an option in `transformer_block` | microsoft/unilm (Diff-Transformer) |
| **DyT (Dynamic Tanh)** | Zhu, He, LeCun, Liu, CVPR 2025 | replaces LayerNorm with a learnable tanh(αx); equal or better, faster | add `norm="dyt"` for every block that uses `norm` | jiachenzhu/DyT |
| **2-D RoPE (RoPE-Mixed)** | Heo et al., ECCV 2024 (NAVER) | 2-D rotary position embedding for ViT, with learned axis-mixed frequencies; robust to resolution changes | `pos` mode `rope2d` for `vit`, `window_attn` | naver-ai/rope-vit |
| **WTConv** | Finder et al., ECCV 2024 | convolution over wavelet levels: a very large receptive field, parameters grow with log(k); robust to noise, biased toward shape | op `wtconv` (map, extensible to `ser`/`vol`); **a very good fit for HSI** and continues the frequency-domain direction of v0.24 | BGU-CS-VIL/WTConv (Haar wavelet written directly, no PyWavelets needed) |
| **MobileNetV4 UIB + Mobile MQA** | Qin et al., ECCV 2024 (Google) | the Universal Inverted Bottleneck unifies IB/ConvNeXt/FFN/ExtraDW; MQA is > 39 % faster than MHSA | op `uib` (gradually replacing `mbconv`), `mqa` | timm `mobilenetv4` (cross-checked with the existing `verify_vision_libs.py`) |
| **LSNet (LS conv)** | Wang et al., CVPR 2025 | "see large, focus small": a large kernel to perceive, a small kernel to aggregate | op `ls_conv` (map) | jameslahm/lsnet |
| **StarNet (star op)** | Ma et al., CVPR 2024 | element-wise multiplication of two branches (x₁ ⊙ x₂) implicitly maps to a high-dimensional space; very light | op `star_block` (map) | ma-xu/Rewrite-the-Stars |
| **EfficientViT ReLU linear attention** | Cai et al., ICCV 2023 (MIT Han lab) | ReLU linear attention + multi-scale tokens via small convs; fast for high-resolution segmentation | op `relu_linear_attn` (map, seq) | mit-han-lab/efficientvit |
| **SegNeXt MSCA** | Guo et al., NeurIPS 2022 | multi-scale convolutional attention (strip convs 1×k, k×1) in place of self-attention | op `msca` (map), a light segmentation decoder | Visual-Attention-Network/SegNeXt |

**Effort estimate**: each block 50–150 lines; the whole group about one milestone. Numerical cross-check: add a job to `.github/workflows/verify-modern.yml` as in v0.24.

## Group 2: families by data domain (proposed for v0.26)

### Hyperspectral images (HSI), a priority because it is your focus

| Block/family | Source | Notes | Code |
|---|---|---|---|
| **MambaHSI** | Li et al., arXiv 2501.04944 | a pixel-level spatial Mamba block over the whole image + a spectral block that groups bands; DLNet already has a pure-torch `mamba_block`, so it can be ported | li-yapeng/MambaHSI |
| **SSFTT** | Sun et al., TGRS 2022 | 3D/2D conv + tokenizer + transformer; a strong, cheap baseline, compared in almost every 2024–2025 HSI paper | zgr6010/HSISSFTT |
| **MambaHSI+** | TGRS 2025 | multi-directional state propagation, a lighter and more accurate V2 | RockAilab/MambaHSI_Plus |
| **FAHM** (Frequency-Aware Hierarchical Mamba) | 2025 | **Mamba + frequency domain**, matching exactly the FFT direction you care about | zhangxc0105/FAHM (need to check whether the repo has complete code) |
| **MambaMoE** | Information Fusion 2025 | Mamba + a spectral-spatial mixture-of-experts | YichuXu/MambaMoE |
| *Not proposed*: MorphFormer, GSC-ViT (no official code found); HyperSMamba (code "to be released") | | | |

### Tabular

| Block/family | Source | Notes | Code |
|---|---|---|---|
| **RealMLP** | Holzmüller et al., NeurIPS 2024 | an MLP with many small techniques (robust scaling, smooth clipping, PBLD embedding, front-scale, NTK init); **tops the TabArena Elo** (1564, TabM 1541) | dholzmueller/pytabkit |
| **TabR / ModernNCA** | ICLR 2024 / ICLR 2025 | retrieval-based models over neighbours in the train set; need a dedicated training path (a kNN query per batch) | yandex-research/tabular-dl-tabr |
| *Not feasible*: TabPFN v2/2.5 (Nature 2025) is strong on small data but is a **pretrained model**, its weights are blocked by the proxy; and it is not an architecture block | | | |

### Time series

| Block/family | Source | Notes | Code |
|---|---|---|---|
| **TimeMixer** | Wang et al., ICLR 2024 | multi-scale seasonal/trend decomposition, mixed with MLPs; light | kwuking/TimeMixer |
| **TimeXer** | NeurIPS 2024 (thuml) | a Transformer with exogenous variables; tops the Time-Series-Library table | thuml/TimeXer |
| **xLSTM-Mixer** | NeurIPS 2025 | xLSTM blocks (mLSTM/sLSTM) mixing variables; reports SOTA on 6/7 long-horizon sets | mauricekraus/xLSTM-Mixer |
| Series classification: HIVE-COTE 2 / MultiRocket are the strongest on UCR/UEA but are classical methods: use them as **reference baselines** in reports, not as zoo blocks | | | |

### Graphs

| Block/family | Source | Notes | Code |
|---|---|---|---|
| **GraphGPS + RWSE** | Rampasek et al., NeurIPS 2022; OpenGT 2025 | a local MPNN + global attention + random-walk positional encoding; OpenGT 2025 finds this the most stable choice for graph-level tasks | rampasek/GraphGPS |
| **Polynormer** | Deng et al., ICLR 2024 | a linear graph transformer, local then global attention, polynomial representation | cornell-zhang/Polynormer |
| **SGFormer** | Wu et al., NeurIPS 2023 | a single linear global-attention layer, no positional encoding needed | qitianwu/SGFormer |

### Recommender / CTR

| Block/family | Source | Notes | Code |
|---|---|---|---|
| **DCNv3 / FCN** | 2024–2025 | an exponential cross network + a linear one; top of Criteo (AUC 0.8162, per an aggregator page) | link in the paper (arXiv 2407.13349) |
| **FinalMLP** | AAAI 2023 (Huawei) | a two-stream MLP + feature gating + interaction aggregation | reczoo/FuxiCTR |
| **Wukong** | Meta, ICML 2024 | a stack of factorization machine blocks, with scaling laws | (code in the paper) |

## Group 3: new-generation sequence mixers and KAN (proposed for v0.27, need careful measurement)

| Block | Source | Why later | Code |
|---|---|---|---|
| **Gated DeltaNet** | Yang, Kautz, Hatamizadeh, ICLR 2025 | replaces Mamba-2 with a gated delta rule; strong on long sequences, but the fast version needs a Triton kernel (flash-linear-attention); pure torch runs in recurrent form, slowly | NVlabs/GatedDeltaNet, fla-org/flash-linear-attention |
| **mLSTM (xLSTM)** | Beck et al., NeurIPS 2024 | similar; has a pure-torch parallel form | NX-AI/xlstm |
| **GR-KAN (KAT)** | Yang & Wang, ICLR 2025 | replaces the MLP with a group-rational KAN; FlashKAT (AAAI) reports training **123 times slower** despite equal FLOPs; on tabular data KAN is only on par with MLP | Adamdad/kat |
| **OverLoCK (ContMix)** | Lou & Yu, CVPR 2025 (oral) | a dynamic kernel mixing context, 3 sub-networks; strong on ImageNet but heavy, and the branching structure is hard to fit into a sequential grammar | LMMMEng/OverLoCK |
| **MambaVision** | NVlabs, CVPR 2025 | a hybrid of Mamba + attention in the later stages; can be assembled from the existing `mamba_block` + `transformer_block` with one preset | NVlabs/MambaVision |

## Not proposed (and why)

- **Pretrained foundation models** (TabPFN v2.5, Chronos-2/TiRex, DINOv3, large ViTs): weights downloaded from huggingface.co / download.pytorch.org are blocked by the proxy in the development environment; if the environment opens the network, this is a **fine-tuning** direction, different from architecture search.
- **Vision-RWKV / RWKV-7**: need the WKV CUDA kernel; the pure-torch version is very slow on CPU.
- **ViT-5 (2026)**, CPUBone (2026): too new, no independent verification yet; revisit later.

## Proposed roadmap

| Version | Content | Ops added (est.) | How to verify |
|---|---|---|---|
| **v0.25** | Group 1: gated attention, diff attention, DyT, RoPE-2D, WTConv, UIB/MQA, LS conv, star block, ReLU linear attention, MSCA | ~10 | compare numbers with the original code on CI; measure on CIFAR-10 3k, digits, Indian Pines (block split) |
| **v0.26** | Group 2: MambaHSI, SSFTT, FAHM (HSI); RealMLP (tabular); TimeMixer, TimeXer (series); GraphGPS+RWSE, Polynormer (graphs); FinalMLP, DCNv3 (CTR) | ~10 families | as above + each plugin's existing benchmark set |
| **v0.27** | Group 3: Gated DeltaNet, mLSTM, GR-KAN, a MambaVision preset | ~4 | measure time/epoch on CPU before putting it into the default space |

Each milestone keeps the rules of v0.23–v0.24: port from the official code (pinned commit), compare numerics on GitHub Actions, measure at the same budget with 3 seeds, record real wins/losses in `agent.md`.

## Sources

- MambaVision: https://github.com/NVlabs/MambaVision ; https://openaccess.thecvf.com/content/CVPR2025/html/Hatamizadeh_MambaVision_A_Hybrid_Mamba-Transformer_Vision_Backbone_CVPR_2025_paper.html
- CPUBone: https://arxiv.org/html/2603.26425 ; ViT-5: https://arxiv.org/html/2602.08071
- MambaHSI+: https://github.com/RockAilab/MambaHSI_Plus ; FAHM: https://www.researchgate.net/publication/388808614_FAHM_Frequency-Aware_Hierarchical_Mamba_for_Hyperspectral_Image_Classification ; HyperSMamba: https://doi.org/10.3390/rs17122008 ; Awesome-Mamba: https://github.com/XiudingCai/Awesome-Mamba-Collection
- MambaHSI: https://arxiv.org/html/2501.04944v1 ; SSFTT & HSI comparison: https://arxiv.org/pdf/2410.03171 ; SpectralFormer: https://github.com/danfenghong/IEEE_TGRS_SpectralFormer
- TimeMixer: https://github.com/kwuking/TimeMixer ; TimeXer: https://github.com/thuml/TimeXer ; xLSTM-Mixer: https://github.com/mauricekraus/xlstm-mixer ; Time-Series-Library: https://github.com/thuml/Time-Series-Library ; list: https://github.com/TSCenter/awesome-time-series-papers
- Series classification: https://arxiv.org/html/2302.02515v2 ; https://www.alphaxiv.org/abs/2603.01348
- TabArena: https://papers.neurips.cc/paper_files/paper/2025/file/1697e3fb412da11dc9488249f9e7bbc9-Paper-Datasets_and_Benchmarks_Track.pdf ; TabPFN v2: https://arxiv.org/html/2502.17361v1 ; RealMLP: https://arxiv.org/abs/2407.04491 , https://pytabkit.readthedocs.io/ ; survey: https://github.com/LAMDA-Tabular/Tabular-Survey
- DyT: https://arxiv.org/abs/2503.10622 ; Differential Transformer: https://arxiv.org/abs/2410.05258 ; Gated Attention: https://github.com/qiuzh20/gated_attention , https://proceedings.neurips.cc/paper_files/paper/2025/hash/904e89bb4e632e75fb47f093b620b257-Abstract-Conference.html
- Gated DeltaNet: https://arxiv.org/abs/2412.06464 ; TFLA/xLSTM: https://arxiv.org/html/2503.14376v2
- MobileNetV4: https://arxiv.org/html/2404.10518v1 ; LSNet: https://arxiv.org/abs/2503.23135 ; OverLoCK: https://arxiv.org/abs/2502.20087v3 ; WTConv: https://github.com/BGU-CS-VIL/WTConv ; RoPE-ViT: https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/1584_ECCV_2024_paper.php ; Vision-RWKV: https://arxiv.org/pdf/2403.02308
- KAN: https://arxiv.org/pdf/2406.14529 , https://arxiv.org/abs/2411.14904v2 ; KAT: https://arxiv.org/html/2409.10594v1
- Graphs: Exphormer https://arxiv.org/pdf/2303.06147 ; OpenGT https://arxiv.org/html/2506.04765v1 ; PE benchmark https://arxiv.org/pdf/2411.12732v2 ; Polynormer https://www.github.com/cornell-zhang/Polynormer ; SGFormer https://arxiv.org/html/2306.10759v5
- Segmentation: SegNeXt https://arxiv.org/pdf/2209.08575 ; EfficientViT https://arxiv.org/pdf/2205.14756.pdf
- CTR: DCNv3 https://arxiv.org/html/2407.13349v1 ; ML-DCN https://arxiv.org/html/2602.09194 ; Criteo leaderboard https://hyper.ai/en/sota/tasks/click-through-rate-prediction/benchmark/click-through-rate-prediction-on-criteo

Not verified in this survey: the repos of StarNet (`ma-xu/Rewrite-the-Stars`), DyT (`jiachenzhu/DyT`), Gated DeltaNet (`NVlabs/GatedDeltaNet`), GraphGPS (`rampasek/GraphGPS`), TabR, FuxiCTR, xlstm: repo names are from my own knowledge and will be confirmed when porting. The "best paper" status of Gated Attention has conflicting sources; it is certainly a NeurIPS 2025 oral.
