# Third-party sources of the module zoo (`dlnet/zoo/`)

The tool is for internal use, so **licenses are not considered** when taking modules (a requirement of the project owner). The license column is only a reminder in case of distributing it externally later. Code is not copied verbatim file by file: each block is rewritten as a module that is **typed in/out, parameterized and independent of the input size** so that modules can be composed (`dlnet/zoo/core.py`). To list everything: `python -m dlnet zoo`.

| Source | Commit read | License (as a reminder) |
|---|---|---|
| [rasbt/deeplearning-models](https://github.com/rasbt/deeplearning-models) | `59beda3` | MIT |
| [prescient-design/cortex](https://github.com/prescient-design/cortex) | `d4f6bb7` | Apache-2.0 |
| [ylongqi/openrec](https://github.com/ylongqi/openrec) | `a00de23` | Apache-2.0 |
| [yamsgithub/modular_deep_learning](https://github.com/yamsgithub/modular_deep_learning) | `8e197b4` | no license file |
| [pytorch/vision](https://github.com/pytorch/vision) (added beyond the four repos, because it is the richest source of PyTorch blocks) | `4260301` | BSD-3 |
| [state-spaces/mamba](https://github.com/state-spaces/mamba) (added for SSM blocks) | `e9594ce` | Apache-2.0 |
| [huggingface/pytorch-image-models](https://github.com/huggingface/pytorch-image-models) (timm, the largest mainstream library of image blocks) | PyPI `timm==1.0.31` | Apache-2.0 |
| [qubvel-org/segmentation_models_pytorch](https://github.com/qubvel-org/segmentation_models_pytorch) (segmentation decoders) | PyPI `segmentation-models-pytorch==0.6.0` | MIT |
| [Project-MONAI/MONAI](https://github.com/Project-MONAI/MONAI) (2-D/3-D medical imaging) | PyPI `monai==1.6.1` | Apache-2.0 |

## Algorithms read for v2.14.0 (design space exploration; code under `ref/optimazeDL/official_code/`, not copied into `dlnet/`)

| Source | Commit read | License | Used for |
|---|---|---|---|
| [naszilla/bananas](https://github.com/naszilla/bananas) (BANANAS, arXiv:1910.11858) | `e2c12ade9e290e309e206fc3c8f97a373a136a81` | Apache-2.0 | `acquisition_functions.py` `its` (independent Thompson sampling, eq. 5.5) and `meta_neural_net.py` (dense predictor, Adam lr 0.01, 200 epochs, batch 32): `dlnet/dse.py` |
| [automl/HpBandSter](https://github.com/automl/HpBandSter) (BOHB, arXiv:1807.01774) | `0ec0ce23448ae7f27c0868b35a7086bc6d0fba2a` | BSD-3-Clause | `config_generators/bohb.py` (top 15 %, random fraction 1/3, min points = dim + 1, bandwidth floor 1e-3, the l / g criterion): `dlnet/dse.py` |
| [statsmodels/statsmodels](https://github.com/statsmodels/statsmodels) | `d8aa0ff5633500cb978a57bd9c8104dab4741c0a` | BSD-3-Clause | the product kernel of `KDEMultivariate` (`gpke`, Gaussian and Aitchison-Aitken kernels, the normal-reference bandwidth) that HpBandSter uses; re-written in numpy because statsmodels is not a dependency |
| Domhan, Springenberg, Hutter, IJCAI 2015 (paper only, `ref/optimazeDL/hp_learning-curve-extrapolation-domhan_ijcai2015.pdf`) | - | - | the pow3 learning curve (Table 1); one least-squares fit instead of their MCMC ensemble |

## Ported into the zoo

| Source | Original class | Op in the zoo |
|---|---|---|
| rasbt | `BasicBlock`, `ResidualBlock` | `basic_block` |
| rasbt | `Bottleneck` | `bottleneck` (with groups and base width like ResNeXt/Wide) |
| rasbt | `_DenseLayer`, `_DenseBlock`, `_Transition` | `dense_block`, `transition` |
| rasbt | `NiN` | `nin_block` |
| rasbt | `FilterResponseNormalization` | `norm` (`frn`) |
| rasbt | `LeNet5`, `VGG16` | `lenet_stage`, `vgg_stage` |
| rasbt | `MLP`, `MultilayerPerceptron`, `MultiLayerPerceptron` | `mlp` |
| rasbt | `RNN` (LSTM), `TextCNN` | `rnn`, `textcnn` |
| rasbt | the decoder of `ConvolutionalAutoencoder`; `AutoEncoder`, `ConvVariationalAutoencoder` | decoders `deconv`, `up_deconv`; families `conv_ae`, `vae` (`vae_bottleneck`: reparameterization, KL) on the `image_reconstruction` plugin |
| rasbt | `DCGAN` (generator, discriminator) | `vec_to_map`, `up_deconv`, `conv_bn_act`; the command `dlnet gan` (adversarial training, ranked by MMD²) |
| rasbt | `GraphNet` (3 notebooks: neighbor averaging, learned edges not ported, spectral filter) | `grid_graph_avg`, `grid_spectral_conv` (a pixel grid graph with a Gaussian kernel) |
| rasbt | `ResNet`, `AlexNet`, `ConvNet` (all-conv) | the preset `resnet`, composed from `conv_bn_act` |
| cortex | `BidirectionalSelfAttention`, `CausalSelfAttention` | `attn_seq`, `transformer_block` (flag `causal`) |
| cortex | `TransformerBlock`, `MLP` | `transformer_block`, `ffn` |
| cortex | `SinePosEncoder` | `pos` (`sine`) |
| cortex | `MeanPooling`, `WeightedMeanPooling` | `seq_pool` (`mean`, `attn`) |
| cortex | `Conv1dResidBlock` | `conv1d_resid` |
| openrec | `MLP`, `SecondOrderFeatureInteraction` (tf2) | `mlp`, `fm_interaction`, `pair_dots` |
| openrec | `LatentFactor`, `GMF`, DLRM (tf2) | `embed_fields`, `gmf`; families `mf`, `ncf`, `fm`, `dlrm` on the `recsys` plugin |
| modular_deep_learning | mixture of experts: expectation, top-k; `escort`; any expert/gate | the combinator `moe` (`soft`, `topk`, `product`), the activation `escort` |
| pytorch/vision | `BasicBlock`, `Bottleneck` (ResNeXt, Wide) | `basic_block`, `bottleneck` |
| pytorch/vision | `MBConv`, `FusedMBConv`, `mobilenetv3.InvertedResidual` | `mbconv`, `fused_mbconv` |
| pytorch/vision | `convnext.CNBlock`, `regnet.ResBottleneckBlock` | `convnext_block`, `regnet_block` |
| pytorch/vision | `shufflenetv2.InvertedResidual`, `squeezenet.Fire` | `shuffle_unit`, `fire` |
| pytorch/vision | `SqueezeExcitation`, `StochasticDepth`, `Conv2dNormActivation` | `se`, `res` (`drop_path`), `conv_bn_act` |
| pytorch/vision | Swin `PatchMerging`, `ShiftedWindowAttention` (relative position bias, shifted window mask) | `patch_merge`, `window_attn` (inside a pre-LayerNorm residual) |
| pytorch/vision | `googlenet.Inception`, `BasicConv2d` | `inception` (channel ratios as in inception 3a; `k5=3` as in torchvision, `k5=5` as in the paper) |
| pytorch/vision | `ViT` | the preset `vit` (`patchify` + `pos` + `transformer_block`) |
| smp | `UnetDecoder`, `UnetPlusPlusDecoder`, `FPNDecoder`, `DeepLabV3Decoder`, `DeepLabV3PlusDecoder` (ASPP, SeparableConv2d), `PSPDecoder`, `LinknetDecoder`, `UPerNetDecoder`, `SegformerDecoder`, `SCSEModule` | decoders `unet`, `unetpp`, `fpn`, `deeplabv3` (old name `aspp`), `deeplabv3plus`, `pspnet`, `linknet`, `upernet`, `segformer` (`dlnet/zoo/dense.py`); `attention: scse` for unet/unet++; the op `scse` |
| timm | `CbamModule`, `EcaModule` | `cbam`, `eca` (`k=0`: kernel chosen automatically from the channel count as in timm) |
| timm | `SelectiveKernel`, `SplitAttn`, `GlobalContext`, `CoordAttn`, `GlobalResponseNorm` | `sk_conv`, `split_attn`, `gc_block`, `coord_attn`, `grn` |
| timm | `ghostnet.GhostBottleneck`, `res2net.Bottle2neck`, the `convmixer` block, `byobnet.RepVggBlock` (with `fuse()` merging three branches into one conv), `metaformer.MetaFormerBlock` + `Pooling` (PoolFormer v1) | `ghost_bottleneck`, `res2net_block`, `convmixer_block`, `repvgg_block`, `poolformer_block` |
| timm | `mlp_mixer.MixerBlock`, `PatchEmbed`, `DepthwiseSeparableConv`, `resnetv2.PreActBasic` | cross-checks against the existing `mixer_block`, `patchify`, `dw_sep`, `preact_block` |
| MONAI | `segresnet_block.ResBlock`, `dynunet_block.UnetResBlock` | `segres_block`, `unet_res_block` (1-D/2-D/3-D) |
| mamba | `Mamba` (`mamba_simple.py`), `selective_scan_ref` | `mamba_block` (sequential scan, length limit 256) |
| mamba | `Mamba2Simple`, `ssd_minimal_discrete` | `mamba2_block` (chunked SSD, no length limit) |

From papers, written from memory (not in the sources above): GCN, GAT, GraphSAGE, GIN (graphs), CBAM, ECA, Inception, MobileNetV1 `dw_sep`, ResNet v2 `preact_block`, MLP-Mixer, GLU, DCN `cross_net`, FT-Transformer `feature_tokens`, U-Net.

### Strong 2022–2025 families (v0.23, `dlnet/zoo/ops_modern.py`)

| Official source | Original class | Op / family in DLNet |
|---|---|---|
| `tabm` 0.0.3 (PyPI, by Yandex Research), TabM arXiv:2410.24210 | `TabM` (`arch_type="tabm"`, `MLPBackboneBatchEnsemble`, `LinearBatchEnsemble`, `LinearEnsemble`) | op `tabm`, head `ensemble`, family `tabm` |
| `rtdl_num_embeddings` 0.0.12 (PyPI), arXiv:2203.05556 | `PeriodicEmbeddings(lite=True)` | op `plr_embed`, family `tabm_plr` |
| github.com/yuqinie98/PatchTST, arXiv:2211.14730 | `PatchTST_backbone` (RevIN, patching, `TSTiEncoder`, BatchNorm, residual attention) | op `patchtst`, family `patchtst` |
| github.com/thuml/iTransformer, arXiv:2310.06625 | `Model` (`DataEmbedding_inverted`, `EncoderLayer`, `FullAttention`, LayerNorm) | op `itransformer`, family `itransformer` |

Differences from the original (deliberate): the head is added by DLNet (PatchTST/iTransformer: average the tokens then linear, replacing the forecasting head); TabM defaults are smaller than in the paper (k = 8–16, width 128–256 instead of 32 and 512) to fit a CPU budget. TabM's loss is computed separately for each member and then averaged, and the prediction is the average of the probabilities, exactly as in the paper.

**Numerical comparison** (`scripts/verify_modern.py`, copies weights from the original code by name, compares outputs in eval mode; run on GitHub Actions by `.github/workflows/verify-modern.yml`, [the run](https://github.com/Duy-Huan/DLNet/actions/runs/43025944848)): **7/7 match**.

| Block | Original code (pinned) | Largest difference |
|---|---|---|
| TabM backbone (k=8 w=64 d=3; k=4 w=32 d=2) | `tabm` 0.0.3 `TabM` | 0 (bit-for-bit identical) |
| PLR(lite) | `rtdl_num_embeddings` 0.0.12 `PeriodicEmbeddings(lite=True)` | 0 |
| PatchTST (2 configurations) | yuqinie98/PatchTST `204c21e`, `PatchTST_backbone` | 0 |
| iTransformer (2 configurations) | thuml/iTransformer `c2426e6`, `Model` | 4.8e-7 |

### Frequency domain, FFT/iFFT (v0.24, `dlnet/zoo/ops_freq.py`)

| Official source (pinned commit) | Original class | Op / family in DLNet |
|---|---|---|
| github.com/raoyongming/GFNet `2de48b6`, arXiv:2107.00645 | `gfnet.py`: `GlobalFilter`, `Block`, `Mlp` | op `global_filter` (1/2/3-D, also `seq`), `gfnet_block`; HSI family `gfnet2d` |
| github.com/NVlabs/AFNO-transformer `941e924`, arXiv:2111.13587 | `afno/afno2d.py` `AFNO2D`; `classification/afnonet.py` `Block` | op `afno`, `afno_block`; HSI family `afno2d` |
| github.com/pkumivision/FFC `39dcc99`, NeurIPS 2020 | `model_zoo/ffc.py` `FourierUnit`, `SpectralTransform`, `FFC`, `FFC_BN_ACT`; `ffc_resnet.py` `BasicBlock` | op `ffc_block`; HSI family `ffc2d` |
| github.com/cfzd/FcaNet `aa5fb63`, arXiv:2012.11879 | `model/layer.py` `MultiSpectralAttentionLayer`, `MultiSpectralDCTLayer`, `get_freq_indices` | op `fca`; HSI family `fcanet2d` |
| FNO, Li et al. arXiv:2010.08895 (zongyi-li's original `fourier_2d.py` is no longer in the repo, now neuraloperator using tensorly) | `SpectralConv1d/2d/3d`, the FNO2d class | op `spectral_conv`, `fno_block`; HSI family `fno2d` |
| FNet, Lee-Thorp et al. arXiv:2105.03824 (the official code is JAX) | the Fourier mixing layer + post-LN encoder | op `fnet_block` (`seq`) |
| DLNet (not a port) | GFNet filtering along the **spectral axis**; Fourier coefficients of each pixel's spectrum | ops `spectral_gf`, `spectral_rfft`; HSI families `fourier_ss`, `spec_fft2d` |

Differences from the original (deliberate): every block takes the zoo's channels-first tensor and converts itself to channels-last where the original does (GFNet, AFNO); FFC only has stride 1 and takes one map (the last channels are the global part); `torch.rfft(normalized=True)` was removed from torch so `torch.fft.rfft2(norm="ortho")` is used (they are equal). FFT runs in float32 and then converts back to the type.

**Numerical comparison** (`scripts/verify_freq.py`, copies random weights and BatchNorm statistics by name, compares eval outputs; CI job `verify-freq`, [the run](https://github.com/Duy-Huan/DLNet/actions/runs/43027248014)): **11/11 bit-for-bit identical** (difference 0): GFNet Block ×2, AFNO2D ×3, FFC BasicBlock ×3 (with and without LFU, ratios 0.5 and 0.25), FcaNet ×3 (top16, low4, bot8; 5×5, 7×7, 9×9). FNO and FNet have no official PyTorch code that runs: they are checked by closed-form answers in `tests/test_freq.py` (a global filter = a directly computed circular convolution, FNO's frequency corners, FNet = the real part of numpy's 2-D FFT, the orthonormal DCT basis).

### v1.0: 2023–2025 blocks and families (`ops_next.py`, `ops_hsi.py`, `ops_domain.py`, `ops_graph2.py`, `ops_seq2.py`)

Each block is rewritten in plain torch following the official code (commit pinned in `.github/workflows/verify-modern.yml`), keeping parameter names so that weights can be copied by name.

| Group | Official source (commit) | Original class | Op / family in DLNet |
|---|---|---|---|
| Attention | qiuzh20/gated_attention `f4c2a5f` (NeurIPS 2025) | `Qwen3Attention`, `Qwen3DecoderLayer` (headwise / elementwise gate) | `gated_attn_block` |
| Attention | microsoft/unilm Diff-Transformer `31c5b90` (ICLR 2025) | `MultiheadDiffAttn` | `diff_attn_block` |
| Normalization | jiachenzhu/DyT `aab5dde` (CVPR 2025) | `DynamicTanh` | `dyt` |
| Position | naver-ai/rope-vit `48d8df5` (ECCV 2024) | `RoPEAttention`, `compute_axial_cis`, `compute_mixed_cis` | `rope_vit_block` (axial / mixed) |
| Convolution | BGU-CS-VIL/WTConv `4a84da2` (ECCV 2024) | `WTConv2d` (db1), `WTConvNeXtBlock` | `wtconv`, `wtconvnext_block` |
| Convolution | timm 1.0.31 (MobileNetV4, ECCV 2024) | `UniversalInvertedResidual`, `MobileAttention`, `MultiQueryAttention2d` | `uib`, `mobile_mqa` |
| Convolution | jameslahm/lsnet `cbe737c` (CVPR 2025) | `Block`, `LSConv`, `LKP`, `SKA` (Triton → unfold) | `lsnet_block` |
| Convolution | ma-xu/Rewrite-the-Stars `c999eb5` (CVPR 2024) | `starnet.Block` | `star_block` |
| Linear attention | mit-han-lab/efficientvit `de7d773` (ICCV 2023) | `EfficientViTBlock`, `LiteMLA`, `MBConv` | `efficientvit_block` |
| Convolutional attention | Visual-Attention-Network/SegNeXt `c87bcae` (NeurIPS 2022) | `mscan.Block`, `SpatialAttention`, `AttentionModule` | `msca`, `msca_block` |
| HSI | li-yapeng/MambaHSI `a705284` (TGRS 2024) | `BothMamba`, `SpaMamba`, `SpeMamba` | `mambahsi_block`, family `mambahsi` |
| HSI | RockAilab/MambaHSI_Plus `5ef6282` (TGRS 2025) | `BothMamba`, `ECALayer`, `Spa/SpeMambaProcessor` | `mambahsi_plus_block`, family `mambahsi_plus` |
| HSI | zgr6010/HSI_SSFTT `994f5d7` (TGRS 2022) | `SSFTTnet` (last layer removed) | `ssftt`, family `ssftt` |
| HSI | zhangxc0105/FAHM `6a3049e` (2025) | `FAHM`, `FGEM`, `RotaryEmbedding` | `fahm`, family `fahm` |
| Tabular | dholzmueller/pytabkit `d232eec` (NeurIPS 2024) | RealMLP-TD: `PLREmbeddingsLayerCosBias`, `ScaleLayer`, `WeightLayer` (ntk), `BiasLayer`, `ParametricActivationLayer` | `realmlp`, family `realmlp` |
| Sequence | kwuking/TimeMixer `e246105` (ICLR 2024) | `Model.classification`, `PastDecomposableMixing` | `timemixer`, family `timemixer` |
| Sequence | thuml/TimeXer `7601190` (NeurIPS 2024) | `Model.forecast_multi`, `EnEmbedding`, `EncoderLayer` | `timexer`, family `timexer` |
| Sequence | NVlabs/GatedDeltaNet `b53d6d3` (ICLR 2025) | `GatedDeltaNet` + `recurrent_gated_delta_rule_ref` | `gated_deltanet_block`, family `gated_deltanet` |
| Sequence | NX-AI/xlstm `ab22ead` (NeurIPS 2024) | `mLSTMLayer`, `mLSTMCell`, `parallel_stabilized_simple` | `mlstm_block`, family `xlstm` |
| Graph | rampasek/GraphGPS `2801570` (NeurIPS 2022) | `GPSLayer` (GIN + Transformer), `get_rw_landing_probs` | `gps_layer`, `rwse`, `graph_lin`, family `gps_net` |
| Graph | cornell-zhang/Polynormer `fc8c276` (ICLR 2024) | `Polynormer`, `GlobalAttn` (PyG's GATConv written in dense form) | `polynormer`, family `polynormer_net` |
| Graph | qitianwu/SGFormer `87d36a9` (NeurIPS 2023) | `SGFormer`, `TransConv`, `models.GCN` | `sgformer`, family `sgformer_net` |
| CTR | reczoo/FuxiCTR `183da1c` | `FinalMLP` (AAAI 2023), `WuKongLayer` (ICML 2024) | `finalmlp`, `wukong`, families `finalmlp`, `wukong` |
| CTR | salmon1802/FCN `8eaa864` (DCNv3) | `ExponentialCrossNetwork`, `LinearCrossNetwork`, `MultiHeadFeatureEmbedding` | `dcnv3`, family `dcnv3` |
| KAN | Adamdad/kat `d254de7` + rational_kat_cu `181bae8` (ICLR 2025) | `KAN`, `KAT_Group` | `gr_kan`, `kat_block`, image family `kat` |
| Image | NVlabs/MambaVision `7860a50` (CVPR 2025) | `MambaVisionMixer`, `Block` | `mambavision_block`, image family `mambavision` |
| HSI classification | MzeroMiko/VMamba `2ed52ea` (NeurIPS 2024, MIT) | `SS2D` (`SS2Dv0`, forward_type `v0`), `VSSBlock`, `mamba_init` | `vss_block`, family `vmamba` |
| HSI classification | hustvl/Vim `dd0358a` (ICML 2024, Apache-2.0) | `mamba_simple.Mamba` (`bimamba_type="v2"`, `if_divide_out`), `Block` | `vim_block`, family `vim_hsi` |
| HSI classification | danfenghong/IEEE_TGRS_SpectralFormer `fd08eb5` (TGRS 2022, **no licence file: written from the paper, run but not copied**) | `Transformer(mode="CAF")`, `gain_neighborhood_band` | `gse_embed`, `caf_encoder`, family `spectralformer` |
| HSI classification | paper: Shazeer et al. 2017 (arXiv:1701.06538), Fedus et al. 2021 (arXiv:2101.03961); official code is TensorFlow (tensor2tensor, mesh-tensorflow), not run | noisy top-k gating, importance and load losses; Switch router, capacity and loss `N * sum f_i P_i` | `moe_ffn`, family `spectral_moe` |

Differences from the original (deliberate, recorded in each class's docstring):
- CUDA/Triton kernels are replaced by the reference form that the repo itself provides. Specifically: LSNet's SKA is rewritten with unfold; Gated DeltaNet uses `recurrent_gated_delta_rule_ref`; mLSTM uses `parallel_stabilized_simple`; Mamba uses a sequential scan.
- The original MambaHSI scans every pixel of the whole scene as a single sequence. On patches, DLNet scans each patch.
- The head (last layer) of the original is replaced by a DLNet head: SSFTT, FAHM, TimeXer (FlattenHead), DCNv3 (logit, Tri-BCE), FinalMLP (the feature output `out`), WuKong (MLP), Polynormer/SGFormer.
- RealMLP does not port the separate learning rate factors per parameter group, the data-dependent initialization, and the dropout/weight decay schedules.
- KAT uses the denominator 1 + Σ|b_i|·|x|^i like the Triton kernel and the paper. The repo's torch/CPU path uses signed x^i, which differs from the kernel when x < 0.
- The oddities of the original code are kept so that the same function is computed exactly:
  - MambaVision adds the bias of `dt_proj` twice;
  - FAHM allows a hidden layer with 0 units;
  - SSFTT divides attention by dim^0.5.
- Parameters that are declared but unused in forward are dropped:
  - FAHM's `bn4` and the BatchNorm of `Channel_Merge`;
  - TimeMixer's `out_cross_layer` and the seasonal branch of the last block;
  - Gated DeltaNet's `D` is kept but not trained.

**Numerical comparison** (5 CI jobs: `verify-next`, `verify-hsi`, `verify-domain`, `verify-seq2`, together with the old `verify-freq`/`verify`; copies random weights and BatchNorm statistics by name, compares eval outputs):
- `verify-next` **32/32**:
  - Bit-for-bit identical: UIB ×4, DyT ×2, Diff Attention ×4, RoPE ×4, WTConv ×3, LSNet ×2, StarNet ×2, EfficientViT ×3, SegNeXt ×2.
  - The Haar filter matches pywt db1.
  - Gated Attention ×3 off by ≤ 4.8e-7; Mobile MQA ×2 off by ≤ 3.9e-7.
- `verify-hsi` **8/8**, bit-for-bit identical: MambaHSI ×2, MambaHSI+ ×2, SSFTT ×2, FAHM ×2.
- `verify-domain` **19/19**: RealMLP ×2, TimeMixer ×2, RWSE, GPSLayer ×2, FinalMLP ×2, WuKong ×2, DCNv3 ×2 bit-for-bit identical; TimeXer ×2 ≤ 8.3e-7; Polynormer ≤ 3.6e-7; SGFormer ≤ 1.2e-7.
- `verify-seq2` **9/9** (run 12): Gated DeltaNet: the recurrence bit-for-bit identical, layer ×2 ≤ 2.4e-7; mLSTM ×2 bit-for-bit identical; GR-KAN ×2 ≤ 7.2e-7 (input x ≥ 0, because the repo's torch path uses a signed power in the denominator while the Triton kernel uses |x|, and DLNet follows the kernel); MambaVision mixer ×2 bit-for-bit identical (dt's bias added twice as in the original).

### v2.12.0: HSI classification blocks (`dlnet/zoo/ops_hsicls.py`, `scripts/verify_hsicls.py`, job `verify-hsicls`)

Cross-check: same weights in, same output out, eval mode, float32, tolerance 1e-5 relative.
- `vss_block`: VMamba `VSSBlock` ×3 and `SS2D` ×3 (9x9, 5x7, 4x4; d_state 8/16; ssm_ratio 1/2; mlp_ratio 0/2/4): ≤ 4.8e-7. The official `selective_scan_fn` runs its own pure-PyTorch `selective_scan_torch` (no CUDA extension here); DLNet's scan is the `selective_scan_ref` form (grouped B/C of `selective_scan_ref` "B G N L"), so the check also ties the two scans together.
- `vim_block`: Vim `Block` with `Mamba(bimamba_type="v2")` ×2 (d_conv 3/4, expand 1/2, divide_out both ways): ≤ 1.2e-7. The fused CUDA `mamba_inner_fn_no_out_proj` is replaced by the repository's own reference pieces (conv + SiLU, x_proj, dt_proj, `selective_scan_ref` with the z gate), transcribed from `mamba_inner_ref`: this is checked against the reference path, **not against the kernel**. Block's RMSNorm is DLNet's.
- `caf_encoder`: SpectralFormer `Transformer` CAF ×3 and ViT mode ×1: ≤ 1.7e-6.
- `gse_embed`: SpectralFormer group-wise spectral embedding token layout ×4 (`gain_neighborhood_band` cut out of `demo.py` by `ast`: the file trains at import): bit-for-bit identical (identity projection).

- `moe_ffn`: **not cross-checked** against official code (TensorFlow only). Closed forms are tested in `tests/test_hsicls.py`: `switch_balance` (1 for a uniform router, N for a collapsed one), `cv_squared`, the normal-CDF load estimate of Shazeer appendix A, equality with the dense weighted sum of the routed experts.

Differences from the original, deliberate:
- No CUDA or Triton kernel: VMamba's `csm_triton` cross-scan/merge is written with `transpose`/`flip` (same maths, checked above); VMamba's `v2`/`v3`/`m0` forward types (the fused `selective_scan_cuda_oflex`/`core` kernels, channel-first layouts) are not ported, only the `v0` path that has a pure-PyTorch reference.
- VMamba is ported without `VSSM` (patch embedding, patch merging, `DropPath`): DLNet's grammar supplies the stem, pooling and head. Dropout of SS2D (`ssm_drop_rate`) and the `gmlp`/`post_norm` options are not ported.
- Vim is ported as the block only: the model-level class/middle cls token, rotary embedding and `final_pool_type` are the grammar's (`cls_token`, `pos`, `seq_pool`); the fused add-norm is the plain residual `x + mixer(norm(x))` (same function).
- SpectralFormer: the official ViT head, positional embedding and class token are the zoo's `cls_token`, `pos` and `seq_pool`; the official code uses `dim_head = 16` fixed, here `heads` divides the width. The block order of the group embedding for `patch = 1` and `band_patch > 3` differs in the official file (a permutation of the same neighbours); DLNet always orders the blocks -1, -2, ..., 0, +1, ....
- `moe_ffn`: per-sample capacity, tokens beyond it are dropped by the weakest gate (Switch drops by position); noisy-gating `W_noise` and `W_g` start at zero as in the paper; the softplus noise scale has no floor. Not cross-checked.
- The sequential scans are slow on CPU: lengths above 256 (SS2D: H*W, Vim: tokens) are refused with a clear message, and every scan reports its recurrence work (3 per channel, state and step, which the FLOP counter does not see) to `cost.model_cost` through `ops_seq.note_scan_flops`: this includes the existing `mamba_block`, `mambavision_block`, `mambahsi_block`, `mambahsi_plus_block`, `fahm` (their FLOPs rise accordingly) and `mamba3_block` (7 per head, p, n and step); `mamba2_block` is einsum-based, so the counter already sees it.

**Not ported**: OverLoCK (CVPR 2025) needs the NATTEN kernel and an architecture of three sub-networks passing context to each other, which does not fit the sequential grammar; xLSTM-Mixer needs sLSTM (not ported, mLSTM is); TabR/ModernNCA need kNN retrieval over the train set in every batch (a different training loop); pretrained models (the proxy blocks weights).

### v1.4: filling out the zoo (`dlnet/zoo/ops_more.py`)

A review of the 137-module zoo against timm, PyTorch Geometric, Time-Series-Library, FuxiCTR and the foundational papers; the 21 missing modules were rewritten in plain torch following the official code (pinned commit / version), numerically compared with `scripts/verify_more.py` (job `verify-more`).

| Zoo module | Official source (pinned) | Paper |
|---|---|---|
| `dlinear` | thuml/Time-Series-Library@4e938a1 `models/DLinear.py` (`encoder`) | Zeng et al., AAAI 2023 |
| `tsmixer_block` | Time-Series-Library `models/TSMixer.py` `ResBlock` | Chen et al., TMLR 2023 |
| `tide_block` | Time-Series-Library `models/TiDE.py` `ResBlock` | Das et al., TMLR 2023 |
| `gatv2` | torch_geometric 2.6.1 `GATv2Conv` (rewritten on a dense adjacency matrix) | Brody et al., ICLR 2022 |
| `gcnii` | torch_geometric `GCN2Conv` (shared weights) + `examples/gcn2_cora.py` | Chen et al., ICML 2020 |
| `appnp` | torch_geometric `APPNP` after a two-layer MLP | Gasteiger et al., ICLR 2019 |
| `sgc` | torch_geometric `SGConv` | Wu et al., ICML 2019 |
| `cin` | reczoo/FuxiCTR@183da1c `CompressedInteractionNet` (output layer removed) | xDeepFM, Lian et al., KDD 2018 |
| `autoint_attn` | FuxiCTR `model_zoo/AutoInt` `MultiHeadSelfAttention` | Song et al., CIKM 2019 |
| `senet_fields`, `bilinear_fields` | FuxiCTR `SqueezeExcitation`, `BilinearInteractionV2` (also compared with the pair-by-pair loop version `BilinearInteraction`) | FiBiNET, Huang et al., RecSys 2019 |
| `isab`, `pma` | juho-lee/set_transformer@73432c6 `modules.py` | Lee et al., ICML 2019 |
| `attn_pool` | timm 1.0.31 `AttentionPoolLatent` | Beyer et al., arXiv:2205.01580 |
| `inception_next_block` | timm 1.0.31 `inception_next.MetaNeXtBlock` + `InceptionDWConv2d` | Yu et al., CVPR 2024 |
| `focal_block` | timm 1.0.31 `focalnet.FocalNetBlock` + `FocalModulation` | Yang et al., NeurIPS 2022 |
| `non_local` | timm 1.0.31 `NonLocalAttn` | Wang et al., CVPR 2018 |
| `pvt_block` | timm 1.0.31 `pvt_v2.Block` (spatial-reduction attention, MLP with depthwise 3x3) | Wang et al., CVMJ 2022 |
| `blur_pool` | timm 1.0.31 `BlurPool2d` | Zhang, ICML 2019 |
| `simam` | ZjjConan/SimAM@ae98f43 `simam_module` | Yang et al., ICML 2021 |
| `gem` | filipradenovic/cnnimageretrieval-pytorch@1e66a41 `GeM` | Radenovic et al., TPAMI 2018 |

**Comparison results** (GitHub Actions `verify-more`, run 43351297903, torch CPU, weights copied from the original module, eval mode): 53/53 comparisons. The largest difference is 0 (bit-for-bit identical) for DLinear, TSMixer, TiDE, CIN, AutoInt, FiBiNET (both the V2 version and the pair-by-pair loop version), Set Transformer, and every timm block, SimAM, GeM; the graph layers rewritten on a dense adjacency matrix differ by ≤ 3.6e-7 from PyG on an edge list (GATv2 ≤ 3.6e-7; GCNII, APPNP, SGC ≤ 1.2e-7), which is float32 rounding error from a different summation order.

Not ported: dropout / drop-path inside the blocks (use the zoo's `res` with `drop_path`), FocalNet's `use_post_norm`, PVTv2's `linear_attn`, edge attributes (`edge_dim`) and `share_weights` of GATv2, `weight2` (unshared) of GCNII, CIN's output layer `fc`.

### v1.8: primitive layers and efficient blocks (`ops_prim.py`, `ops_lib.py`, `ops_v18.py`)

**Primitive layers** (`dlnet/zoo/ops_prim.py`, tag `primitive`, never picked by search): they wrap the `torch.nn` layer or `torch` function of the same name with the same parameters. They include conv / conv transpose (per-axis parameters, padding_mode), BatchNorm / LayerNorm / GroupNorm / InstanceNorm / RMSNorm / LRN, about 25 activations, pooling (max / avg / LP / adaptive), upsample, pixel shuffle, pad, embedding, LSTM / GRU / RNN, MultiheadAttention, scaled dot-product attention, and tensor operations (reshape, permute, transpose, slice, select, chunk, split, reduce, operations with constants, roll, flip, fft, learnable parameters, constants). There is no third-party code other than torch.

| DLNet module | Source | License |
|---|---|---|
| `window_attention`, `patch_merge_pad` (`ops_lib.py`) | torchvision 0.29 `models/swin_transformer.py`: `shifted_window_attention`, `ShiftedWindowAttention` / `V2`, `_patch_merging_pad` | BSD-3-Clause |
| `pconv_block` | timm 1.0.31 `models/fasternet.py` `MLPBlock` + `Partial_conv3` (FasterNet, arXiv:2303.03667) | Apache-2.0 |
| `gated_cnn_block` | timm 1.0.31 `models/mambaout.py` `GatedConvBlock` (MambaOut, arXiv:2405.07992) | Apache-2.0 |
| `mobilevit_block`, `mobilevitv2_block` | timm 1.0.31 `models/mobilevit.py` `MobileVitBlock`, `MobileVitV2Block`, `LinearSelfAttention` (arXiv:2110.02178, 2206.02680) | Apache-2.0 |
| `sdta_block` | timm 1.0.31 `models/edgenext.py` `SplitTransposeBlock`, `CrossCovarianceAttn`, `PositionalEncodingFourier` (EdgeNeXt, arXiv:2206.10589) | Apache-2.0 |

Verification: `scripts/verify_v18.py` (CI job `verify-v18`) copies timm's weights (with noise added) into the DLNet blocks in order and compares outputs: **14/14 configurations bit-for-bit identical** (difference 0), including odd sizes that force MobileViT to interpolate. `window_attention` is checked through rebuilding torchvision's Swin v1/v2 (difference 0, `scripts/bench_import.py`).

### v2.1: 2024–2026 sequence architectures (`dlnet/zoo/ops_v21.py`)

| Paper | Original code (pinned) | Original class | Op / family in DLNet |
|---|---|---|---|
| RWKV-7 "Goose" (2025) | fla-org/flash-linear-attention 0.6.0 (PyPI `fla-core`, `flash-linear-attention`) | `RWKV7Attention`, `RWKV7FeedForward` | `rwkv7_block`, family `rwkv7` |
| Kimi Linear (Kimi Team 2025, arXiv:2510.26692) | as above | `KimiDeltaAttention` | `kda_block`, family `kimi_linear` |
| Forgetting Transformer (ICLR 2025) | as above | `ForgettingAttention` | `fox_block`, family `fox` |
| DeepSeek-V2 / V3 (arXiv:2405.04434) | as above | `MultiheadLatentAttention` | `mla_block` (inside `kimi_linear`) |
| Mamba-3 (2025) | state-spaces/mamba `e9594ce` | `mamba_ssm/modules/mamba3.py` `Mamba3` (SISO) | `mamba3_block`, families `mamba3`, `mamba3_vision` |

Verification (job `verify-v21`, `scripts/verify_v21.py`): the original class files run verbatim, with Triton/CUDA kernels replaced by the repo's own references (`dplr_recurrence`, `naive_recurrent_kda` + `naive_kda_gate`, `naive_forgetting_attn`, `mamba3_siso_step_ref`, `rotary_embedding_ref`, `rms_norm_ref`), and flash-attn replaced by exact softmax attention. **5/5 layers match**, largest error 3.6e-7 (KDA, RWKV-7 time / channel mixing, FoX with / without an output gate, MLA with / without q-latent, Mamba-3); RWKV-7's deterministic initial values match (≤ 4.8e-7).

Differences from the original: RWKV-7 has no value residual `v_first` between blocks (each block is the first layer); Mamba-3 is SISO only, one group of B/C, no output norm, no MIMO; MLA has no YaRN; FoX has no qk-norm / window; KDA has no GVA. `scan2d_block` (two-directional scanning over pixels) is a DLNet component with no original to compare against.

### v2.6.0: HSI super-resolution, transformer line (`dlnet/zoo/ops_hsisr_transformer.py`)

Ported from the authors' code (read in full, pinned commits) and compared numerically: `scripts/verify_hsisr.py`, CI job `verify-hsisr`. State dict keys equal the original's, weights are copied by name with `strict=True`; outputs are **bit-for-bit identical** on all 6 configurations (3 MSAB, 3 RSTB incl. the `3conv` path and a window larger than the map).

| Paper | Original code (pinned) | Licence | Original class | Op / family in DLNet |
|---|---|---|---|---|
| SwinIR (Liang et al., ICCVW 2021) | JingyunLiang/SwinIR `6545850` | Apache-2.0 | `RSTB`, `BasicLayer`, `SwinTransformerBlock`, `WindowAttention` | `swinir_rstb`, family `swinir` |
| MST++ (Cai et al., CVPRW 2022) | caiyuanhao1998/MST-plus-plus `fd96df0` | MIT | `MSAB`, `MS_MSA`, `FeedForward` | `spectral_msab`, family `mst` |

Differences from the original: no dropout or stochastic depth; the `attn_mask` buffer is computed from the size at each call (so any size works); the block pads to a multiple of the window by reflection (replication for tiny maps) and crops, where SwinIR pads outside the network. The full MST / MST++ U-shaped networks and SwinIR's up-sampling tail are not ported: the trunk is the zoo's `srN` head.

### v2.10.0: invertible coupling block, written from the CDDFuse paper (`dlnet/zoo/ops_inn.py`)

Source: Zhao et al., "CDDFuse" (CVPR 2023, arXiv:2211.14461), eq. 4, written from the paper alone. The repository (Zhaozixiang1228/MMIF-CDDFuse, no licence file) was not read for this op and nothing was copied; MCNet and HSSDCT (no licence file either) were not ported (see `doc/library-catalog.md`).

| Original | Op in DLNet | Differences |
|---|---|---|
| eq. 4: K invertible affine-coupling layers, `y2 = x2 + I1(x1)`, `y1 = x1 * exp(I2(y2)) + I3(y2)` | `inn_coupling_block` | the paper leaves K, the channel split and the inner mappings open ("any mapping", a MobileNetV2 bottleneck residual block): here K and the expansion ratio are parameters, the split is C / 2, each I is 1x1 expand, 3x3 depthwise, 1x1 project; the exponent is soft-clamped, `exp(2 tanh(s / 2))`; the last projections start at zero (identity at initialisation) |

Cross-check: none against an original (there is none to run: written from the paper). The claim is limited to what the paper states: `tests/test_ops_inn.py` checks eq. 4 literally on one layer and the exact inverse for random weights (to float rounding, 3 widths and depths). The rest of CDDFuse (Restormer and Lite Transformer blocks, decoder, the two-stage loss) is defined in the paper only by citation and is not ported.

### v2.10.0: HSI super-resolution, CST line (`dlnet/zoo/ops_hsisr_cst.py`)

Source: [Tomchenshi/CST](https://github.com/Tomchenshi/CST), MIT (LICENSE read in the clone), commit `23974f8a517b` (`network/CST.py`, `network/csa.py`, `common.py`); Chen et al., "Cross-Scope Spatial-Spectral Transformer for Hyperspectral Image Super-Resolution" (arXiv:2311.17340). The cross-window attention builds on the Cross Aggregation Transformer and CrossFormer code the repository cites; only the CST files were read and ported.

| Original | Op in DLNet | Differences |
|---|---|---|
| `CSMA` (with `CSA`, `Attention_regular`, `DynamicPosBias`, `CSE`, `FeedForward`, `BSConvU`) | `cst_block` | window sides `win_h` x `win_w` as parameters, `shift` 0 / 1 (shift = half a window); no stochastic depth; attention mask built for the actual input size; pooled query tiled per sample (see below) |
| `Cstage` (CSMA blocks, shifted on every second, 1x1 conv, `ResAttentionBlock` with `CALayer`) | `cst_stage` | `depth` and heads as parameters, no stochastic depth |

Deviation on purpose: the original tiles the window-pooled query with `q.repeat(...)`, which pairs the windows of sample j with the pooled query of sample j mod B; for a batch larger than 1 a sample's output therefore depends on the other samples. DLNet uses `repeat_interleave` (per-sample pairing); the two are identical for a batch of 1, which is what the cross-check uses. Not ported: the whole network (shallow conv, upsampler, `lms` skip: the block runs inside the HSI-SR families), training code.

Cross-check: `scripts/verify_cst.py` (the original `CSMA` and `Cstage` run unchanged, timm's `DropPath` stubbed, weights copied by name with `strict=True`). Result (local, CPU float32, batch 1): `CSMA` matches bit for bit (max abs difference 0.00e+00, 4 configurations: 2 widths, plain and shifted windows); `Cstage` 9.5e-07; the CI job `verify-cst` repeats it.

### v2.10.0: TabM architecture variants (`dlnet/zoo/ops_tabm.py`)

Source: [yandex-research/tabm](https://github.com/yandex-research/tabm), Apache-2.0 (LICENSE read in the clone), commit `b53fd7cf2d9b` (the `tabm` package, PyPI 0.0.3; the BatchEnsemble backbone `tabm` itself is in `ops_modern.py`, see the table above). Rewritten in plain PyTorch with the original's parameter order.

| Original | Op in DLNet | Differences |
|---|---|---|
| `MLPBackboneMiniEnsemble` (`arch_type="tabm-mini"`) | `tabm_mini` | one elementwise scaling (k, d_in) without bias, random-signs or normal initialisation, no initialisation chunks (one chunk per scalar feature is the same); ReLU only |
| `MLPBackboneEnsemble` with `LinearEnsemble` (`arch_type="tabm-packed"`) | `tabm_packed` | ReLU only |

Cross-check: `scripts/verify_modern.py` (`check_tabm`, CI job `verify-modern`) builds the original `tabm.TabM` for both arch types (k 8 / 4, width 64 / 32, depth 3 / 2), copies weights in definition order and compares the outputs in eval mode: bit for bit (max abs difference 0.00e+00, 4 configurations). Families `tabm_mini` and `tabm_packed` (head `ensemble`) make the ops reachable from the tabular grammar. Not taken: the embedding wrappers of `tabm.TabM` (the zoo has `plr_embed`), the activation option, shared training batches. TabPFN-style in-context blocks: rejected (no reference code read; see `doc/library-catalog.md`).

### v2.10.0: linear-time token mixers (`dlnet/zoo/ops_fla.py`)

Source: [fla-org/flash-linear-attention](https://github.com/fla-org/flash-linear-attention), MIT (LICENSE read in the clone), commit `e84f38985618` (`fla/layers/*.py`; the earlier ops `rwkv7_block`, `kda_block`, `fox_block`, `mla_block` come from the same repository, 0.6.0). The Triton kernels are replaced by the repository's own reference recurrences (`fla/ops/<rule>/naive.py`), run step by step.

| Original | Op in DLNet | Differences |
|---|---|---|
| `layers/gla.py` GatedLinearAttention (Yang et al., ICML 2024) | `gla_block` | expand_k 0.5, expand_v 1, rank-16 gate with normaliser 16, no short convolution, no GQA, no cache |
| `layers/multiscale_retention.py` MultiScaleRetention (Sun et al., 2023) | `retention_block` | expand_k 1, expand_v 2, per-head decay 1 - 2^(-5-h), rotary (NeoX, not interleaved) on q and k |
| `layers/hgrn2.py` HGRN2Attention (Qin et al., COLM 2024) | `hgrn2_block` | no short convolution, no `lower_bound`; heads x f_dim replaces `expand_ratio` |
| `layers/linear_attn.py` LinearAttention (Katharopoulos et al., ICML 2020) | `linear_attn_block` | feature maps elu + 1, relu, identity only (not hadamard, hedgehog, t2r, dpfp); optional normalisation |
| `layers/gsa.py` GatedSlotAttention (Zhang et al., NeurIPS 2024) | `gsa_block` | swish feature map, no short convolution, no output gate, scale 1, `slots` per head (the original's `num_slots`), no GQA |
| `layers/rebased.py` ReBasedLinearAttention (Aksenov et al., ACL 2024) | `rebased_block` | the `parallel` mode only (quadratic form, as the kernel computes it), gamma / beta / normalize on, kv heads = heads |

Which weights are the original's and which are DLNet's: the state update rules and the parameterisation of the gates are the original's; the projections, per-head RMSNorm with swish gate, `o_proj` and the block wrapper (pre-RMSNorm, residual, SwiGLU MLP, as `gated_deltanet_block`) are written here, so a layer's weights are not loadable from a fla checkpoint. Cross-check: `scripts/verify_fla.py` runs the originals' reference functions (`naive_recurrent_gla`, `naive_retention`, `naive_recurrent_linear_attn`, `naive_recurrent_gsa`, `naive_parallel_rebased`, loaded by path, Triton not imported) against DLNet's recurrences, the cores of `gla_block`, `retention_block`, `linear_attn_block`, `gsa_block` and `rebased_block` (the projections, norms and gates around them are DLNet's and are not compared). Result (local, CPU float32): GLA, GSA, ReBased and linear attention (with and without normalisation) match bit for bit (max abs difference 0.00e+00, 2 shapes each; ReBased is run with the original reference's 1e-6 denominator, the layer itself uses 1e-5); retention 3.4e-06 at most (the original is the parallel form, DLNet's the recurrent one) (the original is the parallel form, DLNet's the recurrent one); the CI job `verify-fla` repeats it. HGRN2 is the GLA recurrence with the tied key and is checked against `recurrent_gla` in `tests/test_ops_fla.py`. Not ported: DeltaNet, SimpleGLA, HGRN, Based, RWKV6 and the Mamba layers (rejected with reasons in `doc/library-catalog.md`); the newer and sparse designs stay planned.

### v2.10.0: tensor-network layers (`dlnet/zoo/ops_tensorly.py`)

Source: [tensorly/tensorly-torch](https://github.com/tensorly/tensorly-torch), BSD-3-Clause (LICENSE read in the clone), commit `25c915d55447`; the cross-check also runs [tensorly/tensorly](https://github.com/tensorly/tensorly) (BSD-3-Clause, commit `1460fc0977d3`) as the numerical backend of the originals. Rewritten in plain PyTorch for 2-D maps, without the TensorLy dependency.

| Original | Op in DLNet | Differences |
|---|---|---|
| `tltorch/functional/convolution.py` `tt_conv` (Tensor-Train kernel) | `tt_conv` | 2-D only, equal ranks, 'same' padding, channels kept; run as 1x1, (k x 1), (1 x k), 1x1 convolutions with the original factor layout |
| `tltorch/factorized_layers/tensor_contraction_layers.py` TCL (Kossaifi et al., CVPRW 2017) | `tcl` | ranks set as `ceil(ratio * size)` per mode; no bias, no batch-norm option |
| `tltorch/factorized_layers/tensor_regression_layers.py` TRL (Kossaifi et al., JMLR 2020) | `tensor_regression` | CP, Tucker and TT only; one rank for every mode; initialisation scaled for unit output variance (tltorch draws the full tensor with std 1); dense rebuild in `forward` |

Cross-check: `scripts/verify_tensorly.py` (the original `tt_conv`, `TCL` and `TRL` run unchanged, weights copied). Result (local, CPU float32): `tt_conv` matches bit for bit (2 configurations); `TCL` max abs difference 1.9e-05 and `TRL` (CP, Tucker, TT) 1.1e-05 at most, float rounding of a different contraction order; the CI job `verify-tensorly` repeats it. Not ported: Tucker and CP convolutions of other orders, factorised linear layers and embeddings, tensor dropout, tntorch (no clone).

### v2.10.0: graph layers from PyTorch Geometric (`dlnet/zoo/ops_pyg.py`)

Source: [pyg-team/pytorch_geometric](https://github.com/pyg-team/pytorch_geometric), MIT (LICENSE read in the clone), commit `d1f2f8642387`; compared against the released 2.6.1 (`pip install torch_geometric==2.6.1`). Rewritten in plain PyTorch on the zoo's dense adjacency (no `torch_geometric` dependency); parameter names are PyG's, so weights copy by name (`strict`).

| Original | Op in DLNet | Differences |
|---|---|---|
| `ChebConv` (Defferrard et al., NeurIPS 2016) | `cheb_conv` | symmetric normalisation and `lambda_max = 2` only (PyG's default) |
| `TAGConv` (Du et al., 2017) | `tag_conv` | `normalize=True` only |
| `ARMAConv` (Bianchi et al., IEEE TPAMI 2021) | `arma_conv` | no dropout; activation `relu` or identity |
| `GraphConv` (Morris et al., AAAI 2019) | `graph_conv` | sum aggregation over the weighted adjacency |
| `ResGatedGraphConv` (Bresson & Laurent, 2017) | `res_gated_graph_conv` | no edge features; weights ignored like PyG |
| `TransformerConv` (Shi et al., IJCAI 2021) | `transformer_conv` | no edge features, no attention dropout; `beta` gate kept |
| `GatedGraphConv` (Li et al., ICLR 2016) | `gated_graph_conv` | output width is `max(out, F)` (PyG refuses a narrower output) |
| `SSGConv` (Zhu & Koniusz, ICLR 2021) | `ssg_conv` | `add_self_loops=True` only |
| `AGNNConv` (Thekumparampil et al., 2018) | `agnn_conv` | `beta` learned (PyG `requires_grad=True`) |
| `LEConv` (Ranjan et al., AAAI 2020) | `le_conv` | none |

Cross-check: `scripts/verify_pyg.py` builds the PyG layers behind `cheb_conv`, `tag_conv`, `arma_conv`, `graph_conv`, `le_conv`, `res_gated_graph_conv`, `transformer_conv`, `gated_graph_conv`, `ssg_conv` and `agnn_conv`, perturbs its weights, copies them by name and compares both on random symmetric graphs with edge weights and an isolated node (PyG on the edge list, DLNet on the dense adjacency). Result (local, CPU float32, PyG 2.6.1): all 25 configurations agree to at most 4.8e-07 (absolute); the CI job `verify-pyg` repeats it. Not ported: dropout, edge features, bipartite inputs, cached propagation, the sparse paths; the layers DLNet already had are recorded as covered in the library catalog.

### v2.10.0: inverse-problem denoisers (`dlnet/zoo/ops_deepinv.py`)

Source: [deepinv/deepinv](https://github.com/deepinv/deepinv), BSD-3-Clause (LICENSE read in the clone), commit `4379445e88a8`. Rewritten in plain PyTorch for 2-D maps; state-dict keys are the originals' (weights copy by name, `strict=True`).

| Original | Op in DLNet | Differences |
|---|---|---|
| `deepinv/models/dncnn.py` DnCNN (Zhang et al., IEEE TIP 2017, arXiv:1608.03981) | `dncnn_block` | none in the computation; no pretrained weights, no 3-D |
| `deepinv/models/drunet.py` DRUNet (Zhang et al., IEEE TPAMI 2021, arXiv:2008.13751) | `drunet_body` | blind variant: no noise-level input channel; replicate padding to a multiple of 8 instead of `test_pad` / `test_onesplit`; strided-conv down and transposed-conv up only |

Cross-check: `scripts/verify_deepinv.py` (original modules run unchanged, weights copied by name). Result (local, original modules unchanged, CPU float32): DnCNN (none / batch / instance norm) and DRUNet (nb 1 and 2) match bit for bit (max abs difference 0.00e+00, 5 configurations at 32 x 32); the CI job `verify-deepinv` repeats it. Not ported: the physics operators (blur, CASSI, compressed sensing), the unfolded and deep-equilibrium wrappers, the other denoisers (SCUNet, Restormer, DiffUNet), pretrained weights.

### v2.6.0: HSI super-resolution, fusion line (`dlnet/zoo/ops_hsisr_fusion.py`)

**Written from the papers, no code consulted or copied.** The reference repositories for fusion (CDDFuse, MCNet) carry no licence, so their code was not used. Licence of the ideas: not applicable (papers). Tests (`tests/test_hsisr_fusion.py`) use closed forms (dense spectral response, an independent einsum reference of the attention).

| Paper | Op in DLNet |
|---|---|
| Yang et al., PanNet, ICCV 2017 (input concatenation) | `fuse_concat` |
| Arevalo et al., Gated Multimodal Units, 2017 (arXiv:1702.01992) | `fuse_gated` |
| Zamir et al., Restormer, CVPR 2022 (transposed attention, arXiv:2111.09881), used across two modalities | `fuse_cross_attn` |
| Yokoya et al., IEEE TGRS 2012 (coupled NMF); Simoes et al., IEEE TGRS 2015 (HySure): the spectral-response observation model | `fuse_inject` |

Used by the `hsi_sr` plugin (`--task fusion`, families `fusion_*`, the classical reference `dlnet/hsi_fusion_ref.py`, a per-pixel low-rank least squares after the subspace models of Bioucas-Dias et al., IEEE JSTARS 2012 and Simoes et al., IEEE TGRS 2015; a simplified variant, not a reproduction of a published method).

Not done: the specific CDDFuse / MCNet architectures, a real LR-HSI / HR-MSI sensor pair (the MSI is simulated), spatial regularisation or an estimated blur / response in the classical reference.

### v2.6.0: HSI super-resolution, hybrid line (`dlnet/zoo/ops_hsisr_hybrid.py`)

**Written from the paper's scheme, no code consulted or copied.** Licence of the ideas: not applicable (paper). Tests (`tests/test_hsisr_hybrid.py`) compare the stage with the dense forward operator.

| Paper | Op / family in DLNet |
|---|---|
| Zhang & Ghanem, CVPR 2018, ISTA-Net (arXiv:1706.07929) | `sr_unfold_init`, `sr_pg_stage`, `sr_unfold_out`; family `unfold` |

Not ported: learned step sizes per stage beyond one scalar, the symmetric ISTA-Net+ transform pair, a non-circular boundary, and an operator estimated from the data (the Gaussian blur width is a search parameter).

### v2.6.0: HSI super-resolution, tensor line (`dlnet/zoo/ops_hsisr_tensor.py`)

**Written from the papers' equations, no code consulted or copied**, so there is no numerical comparison with an original; closed-form tests (`tests/test_hsisr_tensor.py`) compare each op with the dense operator it factorises. Licence of the ideas: not applicable (papers).

| Paper | Op / family in DLNet |
|---|---|
| Lebedev et al., ICLR 2015, CP-decomposition of convolution kernels (arXiv:1412.6553) | `cp_conv` |
| Bioucas-Dias et al., IEEE JSTARS 2012 (linear mixing model); Simoes et al., IEEE TGRS 2015 (HySure subspace) | `spectral_subspace`; family `lowrank` (CP convolution, ReLU, subspace correction) |

Not ported: Tensor-Train / Tensor-Ring convolutions, tensor regression and contraction layers (TensorLy-Torch), the classical non-learning low-rank tensor reconstruction baseline of the `hsi_sr` plugin.

### v2.0: super-resolution (`dlnet/zoo/ops_sr.py`, the `srN` head in `zoo/core.py`)

Rewritten following the structure described in the paper and the authors' public code, **not numerically compared with the original code** (unlike the ports above): small blocks consisting only of standard torch conv / ReLU / pooling.

| Paper | Public code consulted | Original class | Op / family in DLNet |
|---|---|---|---|
| EDSR (Lim et al., CVPRW 2017) | sanghyun-son/EDSR-PyTorch | `common.ResBlock` | `edsr_block`, family `edsr` |
| RCAN (Zhang et al., ECCV 2018) | yulunzhang/RCAN | `RCAB`, `CALayer` | `rcab`, family `rcan` (one residual group) |
| SSPSR (Jiang et al., IEEE TCI 2020) | junjun-jiang/SSPSR | `SSB` (ResBlock + ResAttentionBlock) | `ssb`, family `sspsr` (no band grouping, no progressive branch) |
| 3D-FCNN (Mei et al., Remote Sensing 2017) | (paper) | a 3-D convolutional network | `sr3d`, family `fcnn3d` |
| SRCNN (Dong et al., ECCV 2014), VDSR (Kim et al., CVPR 2016) | (paper) | | families `srcnn`, `vdsr` (from `conv_bn_act` without norm) |
| ESPCN (Shi et al., CVPR 2016) | `torch.nn.PixelShuffle` | sub-pixel convolution | head `srN` |

Differences from the original: every family shares the `srN` head (conv 3x3 → pixel shuffle → add the bicubic image), replacing each paper's own upsampler; the original SRCNN takes an image already upscaled bicubically, here it runs on the low-resolution image and upscales in the head.

## Torch wrappers (ops that are not published blocks)

An op that only calls one torch layer or one torch function (an activation, a convolution, a reshape, an FFT ...) is not a published block: there is no original code to compare it with beyond torch itself. Its status is `wraps torch`, never `cross-checked`. `tests/test_torch_wrappers.py` builds each op and an independently written torch call with the same weights (`load_state_dict(strict=True)`: the parameter names and shapes are compared too) and requires equal outputs (absolute difference <= 1e-6; `0` for the exact data movement ops) and equal gradients of the input. Licence of every row: PyTorch, BSD-3-Clause.

| Op | Torch call it wraps |
|---|---|
| `activation` | torch.nn activation modules (ReLU ... GLU) |
| `prelu` | torch.nn.PReLU |
| `batch_norm` | torch.nn.BatchNorm1d/2d/3d |
| `layer_norm` | torch.nn.LayerNorm |
| `group_norm` | torch.nn.GroupNorm |
| `instance_norm` | torch.nn.InstanceNorm1d/2d/3d |
| `rms_norm` | torch.nn.RMSNorm |
| `local_response_norm` | torch.nn.LocalResponseNorm |
| `conv` | torch.nn.Conv1d/2d/3d |
| `conv_t` | torch.nn.ConvTranspose1d/2d |
| `linear` | torch.nn.Linear |
| `embedding` | torch.nn.Embedding |
| `recurrent` | torch.nn.LSTM / GRU / RNN |
| `adaptive_pool` | torch.nn.functional.adaptive_avg/max_pool1d/2d/3d |
| `pooling` | torch.nn.functional.max/avg/lp_pool |
| `maxpool` | torch.nn.functional.max_pool2d/3d |
| `avgpool` | torch.nn.functional.avg_pool1d/2d |
| `upsample` | torch.nn.functional.interpolate |
| `up_bilinear` | torch.nn.functional.interpolate (linear, bilinear, trilinear) |
| `pixel_shuffle` | torch.nn.functional.pixel_shuffle / pixel_unshuffle |
| `channel_shuffle` | torch.nn.functional.channel_shuffle |
| `pad` | torch.nn.functional.pad |
| `reshape` | Tensor.reshape |
| `expand` | Tensor.expand |
| `flatten_axes` | torch.flatten |
| `unflatten` | torch.unflatten |
| `permute` | torch.permute |
| `transpose` | torch.transpose |
| `squeeze` | torch.squeeze |
| `unsqueeze` | torch.unsqueeze |
| `select` | torch.select |
| `slice` | Tensor slicing |
| `chunk_part` | torch.chunk |
| `split_part` | torch.split |
| `index_axis` | Tensor.index_select |
| `repeat_interleave` | torch.repeat_interleave |
| `flip` | torch.flip |
| `roll` | torch.roll |
| `cumsum` | torch.cumsum |
| `normalize` | torch.nn.functional.normalize |
| `clamp` | torch.clamp |
| `unfold_axis` | Tensor.unfold |
| `im2col` | torch.nn.functional.unfold |
| `col2im` | torch.nn.functional.fold |
| `dropout` | torch.nn.Dropout (identity in eval mode) |
| `fill` | torch.full |
| `cast` | Tensor.to(dtype) |
| `fft` | torch.fft.rfft/fft/ifft/rfft2/irfft |
| `unary` | torch.exp/abs/neg/sin/cos/sqrt/log/rsqrt |
| `scalar` | Tensor arithmetic with a constant |
| `gap` | mean / amax over the spatial axes |
| `flatten` | torch.flatten |
| `pool_flatten` | adaptive_avg_pool2d + torch.flatten |
| `linear_act` | torch.nn.Linear + activation |
| `glu` | torch.nn.Linear + torch.nn.functional.glu |

## Audit results (v2.12.0, `scripts/verify_audit.py`)

One row per op that was compared with its original (or read against the paper). **Status** is `cross-checked` only with a number in the last column: the largest absolute difference of the eval output (and of the input gradient where the script says so) between the original class, run unchanged from a clone at the commit named, and the zoo op carrying the same weights. `read against the paper` names the equations that were read next to the code; it is not a numerical check. Everything not in this table keeps the status the older sections of this file give it. Clones live outside the project (`refcode/` of the workspace); a repository without a licence file was read and run, never copied. The rows between the markers are generated: `python scripts/verify_audit.py --refcode <dir> --write-third-party --json qa/reports/2.12.0/lib-audit/verify_audit.json`.

| Op | Status | Original (commit) | Licence of the original | What was compared | Largest difference |
|---|---|---|---|---|---|
<!-- audit:begin -->
| `afno` | cross-checked | NVlabs/AFNO-transformer `941e924`, afno/afno2d.py AFNO2D | CC-BY-NC-SA-4.0 | eval output, random weights (`scripts/verify_freq.py`, 3 cases) | 0 |
| `afno_block` | cross-checked | NVlabs/AFNO-transformer `941e924`, classification/afnonet.py Block (mixing afno) | CC-BY-NC-SA-4.0 | eval output and input gradient, random weights (`scripts/verify_audit.py`, 2 cases) | 0 |
| `agnn_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, AGNNConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 2 cases) | 1.2e-07 |
| `appnp` | cross-checked | pyg-team/pytorch_geometric 2.6.1, APPNP | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_more.py`, 2 cases) | 6.0e-08 |
| `arma_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, ARMAConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 3 cases) | 1.2e-07 |
| `attn_pool` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.AttentionPoolLatent | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `autoint_attn` | cross-checked | reczoo/FuxiCTR `183da1c`, model_zoo/AutoInt MultiHeadSelfAttention | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 3 cases) | 0 |
| `basic_block` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/resnet.py BasicBlock | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `bilinear_fields` | cross-checked | reczoo/FuxiCTR `183da1c`, layers/interactions BilinearInteractionV2 | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 6 cases) | 1.4e-06 |
| `blur_pool` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.BlurPool2d | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 3 cases) | 0 |
| `bottleneck` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/resnet.py Bottleneck (ResNeXt) | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `caf_encoder` | cross-checked | danfenghong/IEEE_TGRS_SpectralFormer `fd08eb5`, vit_pytorch.py Transformer(mode CAF) | none (no licence file) | eval output, random weights (`scripts/verify_hsicls.py`, 3 cases) | 1.7e-06 |
| `cbam` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.CbamModule | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `cheb_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, ChebConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 3 cases) | 4.8e-07 |
| `cin` | cross-checked | reczoo/FuxiCTR `183da1c`, layers/interactions CompressedInteractionNet | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `conv1d_resid` | cross-checked | prescient-design/cortex `d4f6bb7`, Conv1dResidBlock | Apache-2.0 | eval output, random weights (`scripts/verify_numeric.py`, 2 cases) | 4.8e-07 |
| `conv_bn_act` | cross-checked | pytorch/vision (torchvision) 0.29.2, ops/misc.py Conv2dNormActivation | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `convnext_block` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/convnext.py CNBlock | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `coord_attn` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.coord_attn.CoordAttn | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `cp_conv` | read against the paper | Lebedev et al. 2015 (arXiv:1412.6553) | not applicable (paper) | eq. 4 (CP decomposition of the kernel) and the four-step convolution eq. 6-9 | - |
| `cst_block` | cross-checked | Tomchenshi/CST `23974f8`, network/CST.py CSMA + csa.py CSA | MIT | the original run unchanged, weights copied, eval output (`scripts/verify_cst.py`, 4 cases) | 0 |
| `cst_stage` | cross-checked | Tomchenshi/CST `23974f8`, network/CST.py Cstage | MIT | the original run unchanged, weights copied, eval output (`scripts/verify_cst.py`, 1 cases) | 9.5e-07 |
| `dcnv3` | cross-checked | salmon1802/FCN `8eaa864`, src/FCNv1.py ExponentialCrossNetwork + LinearCrossNetwork | none (no licence file) | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 0 |
| `diff_attn_block` | cross-checked | microsoft/unilm `31c5b90`, Diff-Transformer/multihead_diffattn.py MultiheadDiffAttn | MIT | eval output, random weights (`scripts/verify_next.py`, 4 cases) | 0 |
| `dlinear` | cross-checked | thuml/Time-Series-Library `4e938a1`, models/DLinear.py | MIT | eval output, random weights (`scripts/verify_more.py`, 3 cases) | 0 |
| `dncnn_block` | cross-checked | deepinv/deepinv `4379445`, models/dncnn.py DnCNN | BSD-3-Clause | the original run unchanged, weights copied, eval output (`scripts/verify_deepinv.py`, 3 cases) | 0 |
| `drunet_body` | cross-checked | deepinv/deepinv `4379445`, models/drunet.py DRUNet | BSD-3-Clause | the original run unchanged, weights copied, eval output (`scripts/verify_deepinv.py`, 2 cases) | 0 |
| `dw_sep` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.DepthwiseSeparableConv | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `dyt` | cross-checked | jiachenzhu/DyT `aab5dde`, dynamic_tanh.py DynamicTanh | MIT | eval output, random weights (`scripts/verify_next.py`, 2 cases) | 0 |
| `eca` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.EcaModule | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 2 cases) | 0 |
| `edsr_block` | cross-checked | sanghyun-son/EDSR-PyTorch `8dba558`, src/model/common.py ResBlock | MIT | eval output and input gradient, random weights (`scripts/verify_audit.py`, 2 cases) | 0 |
| `efficientvit_block` | cross-checked | mit-han-lab/efficientvit `de7d773`, models/nn/ops.py EfficientViTBlock + LiteMLA | Apache-2.0 | eval output, random weights (`scripts/verify_next.py`, 3 cases) | 0 |
| `fahm` | cross-checked | zhangxc0105/FAHM `6a3049e`, model/fahm.py FAHM + rope_spectral.RotaryEmbedding | none (no licence file) | eval output, random weights (`scripts/verify_hsi.py`, 2 cases) | 0 |
| `fca` | cross-checked | cfzd/FcaNet `aa5fb63`, model/layer.py MultiSpectralAttentionLayer | MIT | eval output, random weights (`scripts/verify_freq.py`, 3 cases) | 0 |
| `ffc_block` | cross-checked | pkumivision/FFC `39dcc99`, model_zoo/ffc_resnet.py BasicBlock + ffc.py | Apache-2.0 | eval output, random weights and BatchNorm statistics (`scripts/verify_freq.py`, 3 cases) | 0 |
| `finalmlp` | cross-checked | reczoo/FuxiCTR `183da1c`, model_zoo/FinalMLP | Apache-2.0 | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 0 |
| `fire` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/squeezenet.py Fire | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `fno_block` | read against the paper | Li et al. 2021 FNO (arXiv:2010.08895), as above | not applicable (paper) | eq. 2 and 4: act(K v + W v) with K the Fourier layer and W a 1x1 convolution; the activation is GELU as in the authors' FNO2d | - |
| `focal_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.focalnet FocalNetBlock | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 3 cases) | 0 |
| `fused_mbconv` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/efficientnet.py FusedMBConv | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 4 cases) | 0 |
| `gat` | cross-checked | pyg-team/pytorch_geometric 2.6.1, nn/conv/gat_conv.py GATConv | MIT | eval output on random symmetric graphs; weights mapped by hand (bias and activation placement stated) (`scripts/verify_audit.py`, 3 cases) | 6.0e-08 |
| `gated_attn_block` | cross-checked | qiuzh20/gated_attention `f4c2a5f`, modeling_qwen3.py Qwen3Attention/DecoderLayer | MIT | eval output, random weights (`scripts/verify_next.py`, 3 cases) | 4.8e-07 |
| `gated_cnn_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.mambaout GatedConvBlock | Apache-2.0 | eval output, random weights (`scripts/verify_v18.py`, 2 cases) | 0 |
| `gated_deltanet_block` | cross-checked | NVlabs/GatedDeltaNet `b53d6d3`, lit_gpt/gated_delta_net.py GatedDeltaNet | NVIDIA Source Code License-NC | eval output, random weights; the CUDA kernel replaced by the repository's reference rule (`scripts/verify_seq2.py`, 2 cases) | 2.4e-07 |
| `gated_graph_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, GatedGraphConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 2 cases) | 7.4e-08 |
| `gatv2` | cross-checked | pyg-team/pytorch_geometric 2.6.1, GATv2Conv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_more.py`, 3 cases) | 3.6e-07 |
| `gc_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.GlobalContext | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 8.8e-06 |
| `gcn` | cross-checked | pyg-team/pytorch_geometric 2.6.1, nn/conv/gcn_conv.py GCNConv | MIT | eval output on random symmetric graphs; weights mapped by hand (bias and activation placement stated) (`scripts/verify_audit.py`, 3 cases) | 1.2e-07 |
| `gcnii` | cross-checked | pyg-team/pytorch_geometric 2.6.1, GCN2Conv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_more.py`, 2 cases) | 6.0e-08 |
| `gem` | cross-checked | filipradenovic/cnnimageretrieval-pytorch `1e66a41`, cirtorch/layers/pooling.py GeM | MIT | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `gfnet_block` | cross-checked | raoyongming/GFNet `2de48b6`, gfnet.py Block | MIT | eval output, random weights (`scripts/verify_freq.py`, 2 cases) | 0 |
| `ghost_bottleneck` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.ghostnet GhostBottleneck | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 2 cases) | 0 |
| `gin` | cross-checked | pyg-team/pytorch_geometric 2.6.1, nn/conv/gin_conv.py GINConv | MIT | eval output on random symmetric graphs; weights mapped by hand (bias and activation placement stated) (`scripts/verify_audit.py`, 3 cases) | 1.2e-07 |
| `gla_block` | cross-checked | fla-org/flash-linear-attention `e84f389`, fla/ops/gla/naive.py | MIT | the recurrence rule of the layer only (the repository's naive reference); projections, norms and the block wrapper are the zoo's own and are not compared (`scripts/verify_fla.py`, 2 cases) | 0 |
| `global_filter` | cross-checked | raoyongming/GFNet `2de48b6`, gfnet.py GlobalFilter (inside Block) | MIT | eval output, random weights (`scripts/verify_freq.py`, 2 cases) | 0 |
| `gps_layer` | cross-checked | rampasek/GraphGPS `2801570`, graphgps/layer/gps_layer.py GPSLayer | MIT | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 8.3e-07 |
| `gr_kan` | cross-checked | Adamdad/kat `d254de7`, katransformer.py KAN | MIT | eval output, random weights; Rational_CUDA replaced by the repository's torch reference (`scripts/verify_seq2.py`, 2 cases) | 7.2e-07 |
| `graph_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, GraphConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 2 cases) | 1.2e-07 |
| `grn` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.GlobalResponseNorm | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `gsa_block` | cross-checked | fla-org/flash-linear-attention `e84f389`, fla/ops/gsa/naive.py | MIT | the recurrence rule of the layer only (the repository's naive reference); projections, norms and the block wrapper are the zoo's own and are not compared (`scripts/verify_fla.py`, 2 cases) | 0 |
| `gse_embed` | cross-checked | danfenghong/IEEE_TGRS_SpectralFormer `fd08eb5`, demo.py gain_neighborhood_band | none (no licence file) | eval output, random weights (`scripts/verify_hsicls.py`, 4 cases) | 0 |
| `inception` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/googlenet.py Inception | BSD-3-Clause | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `inception_next_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.inception_next MetaNeXtBlock | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `isab` | cross-checked | juho-lee/set_transformer `73432c6`, modules.py ISAB | MIT | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `itransformer` | cross-checked | thuml/iTransformer `c2426e6`, model/iTransformer.py | MIT | eval output, random weights (`scripts/verify_modern.py`, 2 cases) | 4.8e-07 |
| `le_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, LEConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 2 cases) | 4.8e-07 |
| `linear_attn_block` | cross-checked | fla-org/flash-linear-attention `e84f389`, fla/ops/linear_attn/naive.py | MIT | the recurrence rule of the layer only (the repository's naive reference); projections, norms and the block wrapper are the zoo's own and are not compared (`scripts/verify_fla.py`, 4 cases) | 0 |
| `lsnet_block` | cross-checked | jameslahm/lsnet `cbe737c`, model/lsnet.py Block, LSConv, LKP, SKA | none (no licence file) | eval output, random weights (`scripts/verify_next.py`, 2 cases) | 0 |
| `mamba2_block` | cross-checked | state-spaces/mamba v2.2.6.post3 `10b5d63`, mamba_ssm/modules/mamba2_simple.py Mamba2Simple + ssd_minimal | Apache-2.0 | eval output, random weights; the slow path (no CUDA kernel) (`scripts/verify_numeric.py`, 3 cases) | 2.4e-07 |
| `mamba_block` | cross-checked | state-spaces/mamba v2.2.6.post3 `10b5d63`, mamba_ssm/modules/mamba_simple.py Mamba + selective_scan_ref | Apache-2.0 | eval output, random weights; the slow path (no CUDA kernel) (`scripts/verify_numeric.py`, 3 cases) | 1.2e-07 |
| `mambahsi_block` | cross-checked | li-yapeng/MambaHSI `a705284`, model/MambaHSI.py BothMamba | none (no licence file) | eval output, random weights; mamba_ssm.Mamba replaced by the zoo's Mamba (equal to mamba_ssm's reference path) (`scripts/verify_hsi.py`, 2 cases) | 0 |
| `mambahsi_plus_block` | cross-checked | RockAilab/MambaHSI_Plus `5ef6282`, model/MambaHSI_Plus.py BothMamba | none (no licence file) | eval output, random weights; Mamba as above (`scripts/verify_hsi.py`, 2 cases) | 0 |
| `mambavision_block` | cross-checked | NVlabs/MambaVision `7860a50`, mambavision/models/mamba_vision.py Block + MambaVisionMixer | NVIDIA Source Code License-NC | eval output, random weights; the scan = selective_scan_ref semantics (`scripts/verify_seq2.py`, 2 cases) | 0 |
| `mbconv` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/efficientnet.py MBConv, mobilenetv3.py InvertedResidual | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 3 cases) | 0 |
| `mixer_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.mlp_mixer MixerBlock | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `mlstm_block` | cross-checked | NX-AI/xlstm `ab22ead`, blocks/mlstm mLSTMBlock (parallel stabilised backend) | Apache-2.0 | eval output, random weights (`scripts/verify_seq2.py`, 2 cases) | 0 |
| `mobile_mqa` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, MobileAttention + MultiQueryAttention2d | Apache-2.0 | eval output, random weights (`scripts/verify_next.py`, 2 cases) | 4.8e-07 |
| `mobilevit_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.mobilevit MobileVitBlock | Apache-2.0 | eval output, random weights (`scripts/verify_v18.py`, 2 cases) | 0 |
| `mobilevitv2_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.mobilevit MobileVitV2Block | Apache-2.0 | eval output, random weights (`scripts/verify_v18.py`, 2 cases) | 0 |
| `moe_ffn` | read against the paper | Shazeer et al. 2017 (arXiv:1701.06538); Fedus et al. 2021 (arXiv:2101.03961); tensorflow/tensor2tensor `utils/expert_utils.py` read, not run (TensorFlow) | not applicable (paper) | gating eq. 3-5, importance eq. 6-7, load eq. 8-11 (appendix A) and Switch loss eq. 4-6; `cv_squared` and `_prob_in_top_k` of tensor2tensor read line by line: BUG-040 (unbiased variance), the rest equal; deliberate: GELU experts, one `aux_weight` for both losses, capacity drops the weakest tokens (docstring) | - |
| `msca` | cross-checked | Visual-Attention-Network/SegNeXt `c87bcae`, mmseg/models/backbones/mscan.py SpatialAttention (inside Block) | Apache-2.0 | eval output, random weights (`scripts/verify_next.py`, 2 cases) | 0 |
| `msca_block` | cross-checked | Visual-Attention-Network/SegNeXt `c87bcae`, mmseg/models/backbones/mscan.py Block | Apache-2.0 | eval output, random weights (`scripts/verify_next.py`, 2 cases) | 0 |
| `non_local` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.NonLocalAttn | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `patch_merge` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/swin_transformer.py PatchMerging | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `patchify` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.PatchEmbed | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `patchtst` | cross-checked | yuqinie98/PatchTST `204c21e`, PatchTST_supervised layers | Apache-2.0 | eval output, random weights (`scripts/verify_modern.py`, 2 cases) | 0 |
| `pconv_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.fasternet MLPBlock | Apache-2.0 | eval output, random weights (`scripts/verify_v18.py`, 3 cases) | 0 |
| `plr_embed` | cross-checked | yandex-research/rtdl-num-embeddings (PyPI rtdl_num_embeddings) 0.0.12, PLR(lite) embeddings | MIT | eval output, random weights (`scripts/verify_modern.py`, 1 cases) | 0 |
| `pma` | cross-checked | juho-lee/set_transformer `73432c6`, modules.py PMA | MIT | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `polynormer` | cross-checked | cornell-zhang/Polynormer `fc8c276`, model.py | BSD-3-Clause | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 2.7e-07 |
| `poolformer_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.metaformer (PoolFormer v1 block) | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `preact_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.resnetv2 PreActBasic | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `pvt_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.pvt_v2 Block | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 3 cases) | 0 |
| `rcab` | cross-checked | yulunzhang/RCAN `f722e5d`, RCAN_TrainCode/code/model/rcan.py RCAB + CALayer | none (no licence file) | eval output and input gradient, random weights (`scripts/verify_audit.py`, 2 cases) | 0 |
| `realmlp` | cross-checked | dholzmueller/pytabkit `d232eec`, RealMLP-TD PBLD + NTK blocks | Apache-2.0 | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 0 |
| `rebased_block` | cross-checked | fla-org/flash-linear-attention `e84f389`, fla/ops/rebased/naive.py | MIT | the recurrence rule of the layer only (the repository's naive reference); projections, norms and the block wrapper are the zoo's own and are not compared (`scripts/verify_fla.py`, 2 cases) | 0 |
| `regnet_block` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/regnet.py ResBottleneckBlock | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `repvgg_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.byobnet RepVggBlock | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 2 cases) | 0 |
| `res2net_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.res2net Bottle2neck | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 2 cases) | 0 |
| `res_gated_graph_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, ResGatedGraphConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 2 cases) | 1.2e-07 |
| `retention_block` | cross-checked | fla-org/flash-linear-attention `e84f389`, fla/ops/retention/naive.py | MIT | the recurrence rule of the layer only (the repository's naive reference); projections, norms and the block wrapper are the zoo's own and are not compared (`scripts/verify_fla.py`, 2 cases) | 3.4e-06 |
| `rope_vit_block` | cross-checked | naver-ai/rope-vit `48d8df5`, models/vit_rope.py RoPEAttention | Apache-2.0 | eval output, random weights (`scripts/verify_next.py`, 4 cases) | 0 |
| `rwse` | cross-checked | rampasek/GraphGPS `2801570`, graphgps/transform/posenc_stats.py get_rw_landing_probs | MIT | eval output, random weights (`scripts/verify_domain.py`, 1 cases) | 3.0e-08 |
| `sage` | cross-checked | pyg-team/pytorch_geometric 2.6.1, nn/conv/sage_conv.py SAGEConv (mean) | MIT | eval output on random symmetric graphs; weights mapped by hand (bias and activation placement stated) (`scripts/verify_audit.py`, 3 cases) | 1.2e-07 |
| `scse` | cross-checked | qubvel-org/segmentation_models_pytorch 0.6.0, base.modules.SCSEModule | MIT | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `sdta_block` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, models.edgenext SplitTransposeBlock | Apache-2.0 | eval output, random weights (`scripts/verify_v18.py`, 3 cases) | 0 |
| `se` | cross-checked | pytorch/vision (torchvision) 0.29.2, ops/misc.py SqueezeExcitation | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `segres_block` | cross-checked | Project-MONAI/MONAI 1.6.1, networks.blocks.segresnet_block.ResBlock | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `senet_fields` | cross-checked | reczoo/FuxiCTR `183da1c`, layers/attentions SqueezeExcitation | Apache-2.0 | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `sgc` | cross-checked | pyg-team/pytorch_geometric 2.6.1, SGConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_more.py`, 2 cases) | 6.0e-08 |
| `sgformer` | cross-checked | qitianwu/SGFormer `87d36a9`, medium/ours.py SGFormer + GCN | MIT | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 1.2e-07 |
| `shuffle_unit` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/shufflenetv2.py InvertedResidual | BSD-3-Clause | eval output, random weights (`scripts/verify_numeric.py`, 1 cases) | 0 |
| `simam` | cross-checked | ZjjConan/SimAM `ae98f43`, networks/attentions/simam_module.py | none (no licence file) | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `sk_conv` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.SelectiveKernel | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 1 cases) | 0 |
| `spectral_conv` | read against the paper | Li et al. 2021 FNO (arXiv:2010.08895); the original `fourier_2d.py` is no longer in zongyi-li/fourier_neural_operator (the repository now holds neuraloperator) | not applicable (paper) | eq. 4-5: F^-1(R . F v), R truncated to the lowest modes, one weight tensor per corner of the rfft layout; closed forms in tests/test_freq.py | - |
| `spectral_msab` | cross-checked | caiyuanhao1998/MST-plus-plus `fd96df0`, predict_code/architecture/MST_Plus_Plus.py MSAB | MIT | eval output, random weights (`scripts/verify_hsisr.py`, 3 cases) | 0 |
| `split_attn` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, layers.SplitAttn | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 2 cases) | 0 |
| `sr_pg_stage` | read against the paper | Zhang and Ghanem, ISTA-Net (arXiv:1706.07929) | not applicable (paper) | eq. 7 (gradient step with a learned step size); deliberate: the proximal step is a learned residual convolution, not eq. 11 (learned transform + soft threshold) | - |
| `sr_unfold_init` | read against the paper | Zhang and Ghanem, ISTA-Net (arXiv:1706.07929) | not applicable (paper) | eq. 7 needs x(0): the paper starts from Phi^T y (compressive sensing), the op from the bicubic upsampling of the low-resolution cube (deliberate, super-resolution) | - |
| `sr_unfold_out` | read against the paper | Zhang and Ghanem, ISTA-Net (arXiv:1706.07929) | not applicable (paper) | read-out of the packed state of eq. 7 (layout only, no formula of the paper) | - |
| `ssb` | cross-checked | junjun-jiang/SSPSR `6200c7c`, SSPSR.py SSB (common.py ResBlock, ResAttentionBlock, CALayer) | none (no licence file) | eval output and input gradient, random weights (`scripts/verify_audit.py`, 2 cases) | 0 |
| `ssftt` | cross-checked | zgr6010/HSI_SSFTT `994f5d7`, cls_SSFTT_IP/SSFTTnet.py | none (no licence file) | eval output, random weights, without the last linear layer (`scripts/verify_hsi.py`, 2 cases) | 0 |
| `ssg_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, SSGConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 3 cases) | 1.2e-07 |
| `star_block` | cross-checked | ma-xu/Rewrite-the-Stars `c999eb5`, imagenet/starnet.py Block | Apache-2.0 | eval output, random weights (`scripts/verify_next.py`, 2 cases) | 0 |
| `swinir_rstb` | cross-checked | JingyunLiang/SwinIR `6545850`, models/network_swinir.py RSTB | Apache-2.0 | eval output, random weights (`scripts/verify_hsisr.py`, 3 cases) | 0 |
| `tabm` | cross-checked | yandex-research/tabm (PyPI tabm) 0.0.3, tabm.TabM | Apache-2.0 | eval output, random weights (`scripts/verify_modern.py`, 2 cases) | 0 |
| `tabm_mini` | cross-checked | yandex-research/tabm (PyPI tabm) 0.0.3, tabm.TabM (mini ensemble) | Apache-2.0 | eval output, random weights (`scripts/verify_modern.py`, 2 cases) | 0 |
| `tabm_packed` | cross-checked | yandex-research/tabm (PyPI tabm) 0.0.3, tabm.TabM (packed ensemble) | Apache-2.0 | eval output, random weights (`scripts/verify_modern.py`, 2 cases) | 0 |
| `tag_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, TAGConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 3 cases) | 4.8e-07 |
| `tcl` | cross-checked | tensorly/tensorly-torch `25c915d`, factorized_layers/tensor_contraction_layers.py TCL | BSD-3-Clause | the original run unchanged, weights copied, eval output (`scripts/verify_tensorly.py`, 2 cases) | 1.5e-05 |
| `tensor_regression` | cross-checked | tensorly/tensorly-torch `25c915d`, factorized_layers/tensor_regression_layers.py TRL | BSD-3-Clause | the original run unchanged, weights copied, eval output (`scripts/verify_tensorly.py`, 3 cases) | 5.7e-06 |
| `tide_block` | cross-checked | thuml/Time-Series-Library `4e938a1`, models/TiDE.py ResBlock | MIT | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `timemixer` | cross-checked | kwuking/TimeMixer `e246105`, models/TimeMixer.py | Apache-2.0 | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 0 |
| `timexer` | cross-checked | thuml/TimeXer `7601190`, models/TimeXer.py | none (no licence file) | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 7.2e-07 |
| `transformer_block` | cross-checked | prescient-design/cortex `d4f6bb7`, TransformerBlock | Apache-2.0 | eval output, random weights (`scripts/verify_numeric.py`, 3 cases) | 2.4e-07 |
| `transformer_conv` | cross-checked | pyg-team/pytorch_geometric 2.6.1, TransformerConv | MIT | eval output on random symmetric graphs (PyG edge list against the dense adjacency) (`scripts/verify_pyg.py`, 4 cases) | 6.0e-08 |
| `tsmixer_block` | cross-checked | thuml/Time-Series-Library `4e938a1`, models/TSMixer.py ResBlock | MIT | eval output, random weights (`scripts/verify_more.py`, 2 cases) | 0 |
| `tt_conv` | cross-checked | tensorly/tensorly-torch `25c915d`, functional/convolution.py tt_conv | BSD-3-Clause | the original run unchanged, weights copied, eval output (`scripts/verify_tensorly.py`, 2 cases) | 0 |
| `uib` | cross-checked | huggingface/pytorch-image-models (timm) 1.0.31, _efficientnet_blocks.UniversalInvertedResidual | Apache-2.0 | eval output, random weights (`scripts/verify_next.py`, 4 cases) | 0 |
| `unet_res_block` | cross-checked | Project-MONAI/MONAI 1.6.1, networks.blocks.dynunet_block.UnetResBlock | Apache-2.0 | eval output, random weights (`scripts/verify_vision.py`, 2 cases) | 0 |
| `vim_block` | cross-checked | hustvl/Vim `dd0358a`, mamba_simple.py Mamba(bimamba_type v2) + Block | Apache-2.0 | eval output; the fused kernel replaced by the repository's reference composition (`scripts/verify_hsicls.py`, 2 cases) | 1.2e-07 |
| `vss_block` | cross-checked | MzeroMiko/VMamba `2ed52ea`, vmamba.py SS2D (v0) + VSSBlock | MIT | eval output, random weights; selective scan = the repository's own selective_scan_torch (`scripts/verify_hsicls.py`, 6 cases) | 4.8e-07 |
| `window_attn` | cross-checked | pytorch/vision (torchvision) 0.29.2, models/swin_transformer.py ShiftedWindowAttention | BSD-3-Clause | eval output, random weights (`scripts/verify_vision.py`, 2 cases) | 0 |
| `wtconv` | cross-checked | BGU-CS-VIL/WTConv `4a84da2`, wtconv/wtconv2d.py WTConv2d | MIT | eval output, random weights (`scripts/verify_next.py`, 3 cases) | 0 |
| `wukong` | cross-checked | reczoo/FuxiCTR `183da1c`, model_zoo/WuKong | Apache-2.0 | eval output, random weights (`scripts/verify_domain.py`, 2 cases) | 0 |
<!-- audit:end -->

## Not ported and why

| Source | Class / part not present | Reason |
|---|---|---|
| rasbt | `CoralLayer` | needs an ordinal rank regression task |
| rasbt | `ConditionalVariationalAutoencoder`, the learned-edge `GraphNet` version (`gnn-basic-edge-1`), the MLP `GAN` | CVAE needs a conditioning input (label) together with the image; the learned-edge version has not been done; the GAN uses the convolutional DCGAN version |
| openrec | the BPR, WRMF, UCML, YouTube, RNN recommenders and the pairwise loss (`PairwiseLogLoss`) | need pairwise positive/negative training; the zoo only has pointwise regression/classification. Already present: `LatentFactor`, GMF, DLRM, FM |
| rasbt | `DistilBERTClass` | wraps a pretrained HuggingFace model |
| cortex | multi-task `root`/`branch`/`leaf`/`trunk`, padding mask, `MaskLayerNorm1d`, `PoolingSelfAttention` | the zoo handles fixed-length input and a single task; multi-output trees exist only in `dlnet/blocks.py` (the old version) |
| cortex | the protein part: tokenizer, BLOSUM, corruption/diffusion, acquisition | out of scope |
| modular_deep_learning | EM, stochastic, expert-loss; the two-temperature optimizer; attention over the experts' hidden states | these are training variants, not modules |
| pytorch/vision | Inception v3, GoogLeNet auxiliary, MaxViT, MNASNet, LRASPP, deform conv, DropBlock | not done; detection, video, optical flow, quantization, pretrained weights: out of scope |
| thuml/Time-Series-Library | TimesNet (`TimesBlock`) | selects periods by FFT **over the whole batch** and then branches in Python (`.cpu().numpy()`): one sample's output depends on the other samples in the batch and cannot be exported with `torch.export`; there is no static way to write it that keeps the original behavior |
| timm | MobileViT, MaxViT/CoAtNet, EfficientFormer, EdgeNeXt, CSPNet, GhostNet SE (hard-sigmoid), HaloAttn, BottleneckAttn, LambdaLayer, pretrained weights | not done (heavy 2-D attention blocks or needing many auxiliary layers); pretrained weights are out of scope (DLNet trains from scratch) |
| smp | `MAnet`, `PAN`, `DPT`, encoders using ImageNet weights | MAnet/PAN not done; DPT needs a multi-level ViT encoder; DLNet's encoders are the zoo's stages |
| MONAI | UNETR, SwinUNETR, `AttentionUnet` (an attention gate with two inputs), complete 3-D networks | the attention gate needs two input tensors (not in the one-in-one-out grammar yet); UNETR/SwinUNETR are large networks |
| mamba | Mamba3, CUDA/Triton kernels, the inference cache, the package's `Block`/`MHA`/`MLP` | need a GPU and dedicated kernels; Mamba and Mamba-2 are ported in plain PyTorch (Mamba runs sequentially, Mamba-2 in chunks) |

## Verification

Two checks, both needing a temporary install of the original repo (not a dependency of DLNet):

1. **Parameter counts and shapes** (`scripts/verify_zoo.py`, torchvision): 14/14 blocks match; the numbers are pinned in `tests/test_zoo.py::GOLDEN`.
2. **Real numerics** (`scripts/verify_numeric.py --mamba <dir> --cortex <dir>`): build the original block and the zoo's block with the same configuration, **copy the weights** from the original block, and compare outputs on the same input in eval mode. **24/24 blocks match** (largest difference 4.8e-7):

| Block | Origin | Largest difference |
|---|---|---|
| `selective_scan` | `mamba_ssm.selective_scan_ref` | 0 (bit-for-bit identical) |
| `mamba_block` (2 configurations) | `mamba_ssm.modules.mamba_simple.Mamba`, the slow path | 0 |
| `ssd_minimal` | `mamba_ssm.modules.ssd_minimal.ssd_minimal_discrete` (Mamba-2, Listing 1) | 0 |
| `mamba2_block` (2 configurations) | `mamba_ssm.modules.mamba2_simple.Mamba2Simple`, the non-fused path; the Triton kernel is replaced by the repo's own minimal SSD | ≤ 2.4e-7 |
| `transformer_block` (3 configurations, with/without causal, with/without a width change) | cortex `TransformerBlock` | ≤ 2.4e-7 |
| `conv1d_resid` (2 configurations, with dilation) | cortex `Conv1dResidBlock` | ≤ 2.4e-7 |
| `basic_block`, `bottleneck` (ResNeXt) | torchvision resnet | 0 |
| `convnext_block`, `mbconv`, `fused_mbconv`, `regnet_block`, `shuffle_unit`, `fire`, `se`, `conv_bn_act`, `patch_merge` | torchvision | 0 |
| `mbconv` in the MobileNetV3 style | torchvision mobilenetv3 | 0 with the default BatchNorm eps (torchvision uses 1e-3) |
| `transformer_block` in the ViT style (`bias=1`) | torchvision `EncoderBlock` | ≤ 4.8e-7 |

What this check **found and fixed**: (a) MobileNetV3 places SE on the expanded channels; (b) cortex's transformer block has no bias and its skip branch adds the MLP to the **block's input**, not to `x + attention` as in the standard transformer: the zoo keeps the standard version as the default and has the option `cortex_skip=1` to reproduce it exactly; (c) cortex's per-channel LayerNorm computes the variance as `E[x²]-E[x]²` clamped at eps, so `conv1d_resid` uses exactly that formula instead of `nn.LayerNorm`.

3. **Image libraries** (`scripts/verify_vision_libs.py`, needs `timm==1.0.31`, `segmentation-models-pytorch==0.6.0`, `monai==1.6.1`, `torchvision==0.29.2` installed temporarily): random weights (including BatchNorm statistics) copied from the original block. **38/38 match** (a 39th row, `glu`, is now under "Torch wrappers"), largest difference 8.8e-6 (`gc_block`, softmax rounding error), the rest 0:

| DLNet block | Original block |
|---|---|
| decoders `unet` (with/without scse), `unetpp`, `fpn`, `deeplabv3`, `deeplabv3plus` (output stride 16), `pspnet`, `linknet`, `upernet`, `segformer` | smp 0.6.0 of the same name, features at 5 stride-2 levels |
| `cbam`, `eca` (automatic k, k=5), `coord_attn`, `gc_block`, `grn`, `sk_conv`, `split_attn` (stride 1, 2), `ghost_bottleneck` (2 configurations), `res2net_block` (2 configurations), `repvgg_block` (2 configurations), `poolformer_block`, `dw_sep`, `preact_block`, `mixer_block`, `patchify` | timm 1.0.31 |
| `inception`, `window_attn` (shift 0 and 2) | torchvision 0.29.2 |
| `segres_block`, `unet_res_block` (2-D with stride, 3-D) | MONAI 1.6.1 |
| `scse` | smp |
| `repvgg_block.fuse()` | itself before fusing (difference 6.7e-6) |

### v2.21.0: image restoration (`dlnet/zoo/ops_restoration.py`)

Source: [megvii-research/NAFNet](https://github.com/megvii-research/NAFNet), MIT (LICENSE read), commit `2b4af71ebe09`. Rewritten in plain PyTorch for 2-D maps; state-dict keys are the originals' (weights copy by name, `strict=True`).

| Original | Op in DLNet | Differences |
|---|---|---|
| `basicsr/models/archs/NAFNet_arch.py` NAFBlock (Chen et al., ECCV 2022, arXiv:2204.04676) | `nafblock` | none in the computation; no dropout |
| the same file, NAFNet | `nafnet_body` | without the first and last convolution and the image residual (the recipe and the `srN` head do that); the same number of blocks at every scale; no test-time local converter (NAFNetLocal) |

Cross-check: `scripts/verify_nafnet.py` (original modules run unchanged, random weights copied by name). Result (local, CPU float32): `nafblock` matches bit for bit, `nafnet_body` in 4 configurations (1 to 3 scales, sizes 16, 27, 32 and 40) to a relative difference of 9.5e-08.

What the M14 check **found and fixed**: the old CBAM had a bias in the MLP and no BatchNorm after the 7x7 conv; the old ECA had no automatic kernel; the old Inception split channels arbitrarily and used 5x5 (torchvision uses 3x3); the old window attention had no relative position bias and no mask for shifted windows; the old MLP-Mixer computed the hidden width of the token branch from the number of tokens (timm uses the number of channels) and had a different LayerNorm eps; the old U-Net, FPN, ASPP decoders were reduced versions written from memory (now the smp versions). The parameter counts of the segmentation families therefore changed relative to v0.12.

**Still not compared**: DCN (`cross_net`), FT-Transformer (`feature_tokens`), the graph ops (`gcn`, `gat`, `sage`, `gin` written from papers), the `fcn` decoder (FCN-8s style). Mamba was only compared on the slow path on CPU, with no CUDA kernel.

## Old families converted into recipes (M12)

`library.py`, `array_lib.py`, `hsi_lib.py` and `blocks.py` were removed; every family is now a recipe generating a zoo spec (`dlnet/zoo/families.py`). The recipes' parameter counts versus the old version with the same configuration (width 16, depth 2): **22/33 families exactly equal**; the rest differ by ≤ 10% because of known differences (`ft_transformer`, `vit`, `ts_transformer`, `spec_transformer`: the zoo's transformer layer has no bias in LayerNorm/attention following cortex, −5% to −7%; `moe_mlp` +10%: each expert no longer has its own head but one shared head reads the mixture; `tcn` −0.9%; `fcn` +0.8%; `convnext2d` +0.3%; `densenet`, `hybridsn` ≈ 0%). The equal numbers are pinned in `tests/test_cost.py::test_family_param_counts_match_the_earlier_libraries`.

## v2.13.0: diffusion blocks (package `diffusion-sr`)

| Source | Commit | Licence | Use |
|---|---|---|---|
| ermongroup/ddim (DDIM, Song et al. 2021) | `e8df66cf02e457719930748b5c26e37e3126dfdd` | MIT | `generalized_steps` and `EMAHelper` are the numerical reference of `dlnet/diffusion.py`; formulas (eq. 12, eq. 16) written from the paper and compared, not copied |
| hojonathanho/diffusion (DDPM, Ho et al. 2020) | `1e0dceb3b3495bbe19116a5e1b3596cd0706c543` | none in the repository | read only for the schedule, the posterior and the residual/attention block layout; **no code copied** |
| SR3 (Saharia et al., arXiv 2104.07636) | paper only | n/a | conditional training, gamma sampling (sec. 2.4), L1 loss; written from the paper |
| facebookresearch/DiT (Peebles and Xie, 2023) | `ed81ce2229091fd4ecc9a223645f95cf379d582b` | CC-BY-NC 4.0 | **no code copied**; `dit_block`, `dit_final`, `dit_patchify` are written from the paper and compared at run time with a temporary clone |

Cross-check (`scripts/verify_diffusion.py`, CI job `verify-diffusion` in `verify-modern.yml`; tolerance stated by the script: 1e-9 for closed forms in float64, 1e-5 relative to max|reference| for the sampler in float32). Results:

- Beta schedule, gamma, `q_sample`: difference 0. Posterior mean 3e-14, variance 3e-18.
- DDIM sampler (`dlnet.diffusion.ddim_sample`) against `generalized_steps` of ermongroup/ddim with the same model and noise: 1, 10, 20 and 50 steps, eta 0 and 1, largest difference 4.8e-7 to 3.4e-4 (within the tolerance). The sub-sequence `tau` equals the official `range(0, T, T // S)` when S divides T.
- EMA (`diffusion.EMA`, decay only) against `EMAHelper`: difference 0.
- `dit_block` (hidden 32 and 48, `diff_adaln_zero` weights named as in DiT), `dit_final` with unpatchify and the 2-D sin-cos position embedding (`dit_patchify`) against the DiT code, weights copied: 0.0, 2.4e-7 and 0.0.

**Not cross-checked** (no runnable licensed original, or only the paper): the sinusoidal time embedding (`diff_time_embed`) against the TensorFlow code, `diff_resblock`, `diff_unet` and their attention against the unlicensed DDPM TensorFlow code, the SR3 gamma sampling and loss, the EMA warm-up ramp `min(mu, (1+n)/(10+n))`, and everything on a CUDA GPU.

## Bundled runtime dependencies (installers and product container)

In addition to the core runtime packages (`numpy`, `pandas`, `scipy`, `scikit-learn`, `torch`, `pyyaml`, `certifi`, `threadpoolctl`), the standalone installers (Windows `.exe`, Linux `.deb` / `.rpm`, `packaging/dlnet.spec`) and the product container (`Containerfile`) bundle four small data-format readers pinned in `requirements-bundle.txt` so users can import Excel, TIFF, HDF5 and JPEG/WebP/16-bit images without installing Python packages:

| Package | Version (pinned) | License | Role in DLNet |
|---|---|---|---|
| [Pillow](https://python-pillow.org/) (`PIL`) | `13.0.0` | MIT-CMU | JPEG, WebP, BMP, GIF, 16-bit PNG and EXIF orientation in `dlnet/importers/_png.py` |
| [openpyxl](https://openpyxl.readthedocs.io/) | `3.1.5` | MIT | Excel (`.xlsx`) reading in `dlnet/importers/tables.py` |
| [et-xmlfile](https://foss.heptapod.net/openpyxl/et_xmlfile) (dep of `openpyxl`) | `2.0.0` | MIT | Streaming XML helper used by `openpyxl` |
| [tifffile](https://github.com/cgohlke/tifffile) | `2026.12.12` | BSD-3-Clause | GeoTIFF and multi-page TIFF reading in `dlnet/importers/geotiff.py` |
| [h5py](https://www.h5py.org/) (bundles [HDF5](https://www.hdfgroup.org/solutions/hdf5/) native libraries) | `3.16.0` | BSD-3-Clause | HDF5 (`.h5`, `.hdf5`), PRISMA HDF-EOS5 (`.he5`) and MATLAB 7.3 (`.mat`) reading in `dlnet/importers/hdf5.py` |

`pyarrow` (Parquet) and `nibabel` (NIfTI) are **not** bundled in the installers or product container; they stay optional under the `import` extra of `pyproject.toml` for pip installs.
