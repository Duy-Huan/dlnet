"""DLNet module zoo: typed building blocks, architecture specs, grammar search (torch only).

Importing this package registers every op. Layout:
  core         registry, kinds, combinators, static checking, head, `build_model`
  ops_basic    primitives and adapters between kinds          ops_cnn   1-D/2-D/3-D convolutional blocks
  ops_seq      attention, transformer, RNN, Mamba, TextCNN     ops_vec   factorised linear, interaction
  ops_graph    GCN, GAT, SAGE, GIN, grid graphs, id embeddings  ops_gen   VAE bottleneck, DCGAN stem
  ops_img      image blocks ported from timm, smp and MONAI
  ops_domain   RealMLP (tabular), TimeMixer, TimeXer (time series)
  ops_graph2   GraphGPS + RWSE, Polynormer, SGFormer; FinalMLP, DCNv3, WuKong (CTR)
  ops_text     token embedding (shared table + positions) for the text plugin
  ops_seq2     Gated DeltaNet, mLSTM, GR-KAN / KAT, MambaVision (reference implementations)
  ops_hsi      HSI networks: MambaHSI, MambaHSI+, SSFTT, FAHM
  ops_hsicls   HSI classification blocks: VMamba SS2D/VSS, Vision Mamba, SpectralFormer GSE/CAF, MoE FFN
  ops_v21      2024-2026 mixers: RWKV-7, Kimi Delta Attention, Forgetting Transformer, MLA, Mamba-3, 2-D scan
  ops_sr       super-resolution blocks: EDSR, RCAN (RCAB), SSPSR (SSB), 3D-FCNN
  ops_hsisr_transformer  HSI super-resolution, transformer line: SwinIR RSTB, MST++ spectral attention
  ops_hsisr_tensor       HSI super-resolution, tensor line: CP convolution, spectral subspace
  ops_deepinv            DeepInverse denoisers: DnCNN, DRUNet (inverse-problem track)
  ops_restoration        NAFNet block and U-Net (restoration track)
  ops_fla                flash-linear-attention mixers: GLA, retention (sequence track)
  ops_tabm               TabM architecture variants: tabm-mini, tabm-packed (tabular track)
  ops_tensorly           TensorLy-Torch layers: TT convolution, tensor contraction, tensor regression
  ops_hsisr_cst          HSI super-resolution, CST line: cross-window + spectral attention (CST, MIT)
  ops_hsisr_fusion       HSI super-resolution, fusion line: LR-HSI + HR-MSI blocks on a packed two-input state
  ops_pyg                PyTorch Geometric layers on a dense adjacency: ChebConv, TAGConv, ARMAConv, TransformerConv, LEConv...
  ops_diffusion          diffusion blocks: time embedding, adaLN-Zero, DiT block, DDPM / SR3 residual block and U-Net
  ops_inn                invertible affine-coupling block (CDDFuse detail encoder, from the paper)
  ops_hsisr_hybrid       HSI super-resolution, hybrid line: unrolled proximal gradient with a learned prox
  ops_next     2023-2025 drop-ins: gated/diff attention, DyT, 2-D RoPE, WTConv, UIB, MQA, LSNet, StarNet, EfficientViT, MSCA
  ops_freq     frequency domain (FFT/iFFT): GFNet, AFNO, FNO, FFC, FcaNet, FNet, spectral filters
  ops_more     v1.4 additions: DLinear, TSMixer, TiDE; GATv2, GCNII, APPNP, SGC; CIN, AutoInt, FiBiNET; Set Transformer,
               attention pooling; InceptionNeXt, FocalNet, non-local, PVTv2, BlurPool, SimAM, GeM
  dense        encoder-decoder composition, smp decoders                    space     sampling, mutation, crossover
  presets      well-known architectures written as specs
Sources and what was and was not ported: THIRD_PARTY.md.
"""

from . import (  # noqa: F401  (registers the ops)
    dense,
    ops_basic,
    ops_cnn,
    ops_deepinv,
    ops_diffusion,
    ops_domain,
    ops_fla,
    ops_freq,
    ops_gen,
    ops_graph,
    ops_graph2,
    ops_hsi,
    ops_hsicls,
    ops_hsisr_cst,
    ops_hsisr_fusion,
    ops_hsisr_hybrid,
    ops_hsisr_tensor,
    ops_hsisr_transformer,
    ops_img,
    ops_inn,
    ops_lib,
    ops_modern,
    ops_more,
    ops_next,
    ops_paper,
    ops_prim,
    ops_pyg,
    ops_restoration,
    ops_seq,
    ops_seq2,
    ops_sr,
    ops_tabm,
    ops_tensorly,
    ops_text,
    ops_v18,
    ops_v21,
    ops_vec,
)
from .core import (
    COMBINATORS,
    KINDS,
    OPS,
    build_model,
    check,
    count_params,
    describe,
    label,
    leaf_ops,
    op,
    ops_with,
    signature,
)

__all__ = [
    "COMBINATORS", "KINDS", "OPS", "build_model", "check", "count_params", "describe", "label",
    "leaf_ops", "op", "ops_with", "signature",
]  # fmt: skip
