# ruff: noqa: ISC004, E501
"""The library audit (upgrade/v2.12.0.md, package `lib-audit`): one run that compares the zoo ops with
their ORIGINAL code and records the largest difference per op.

    python scripts/verify_audit.py --refcode /path/to/refcode            # run, print the table
    python scripts/verify_audit.py --refcode ... --json out.json         # also write the numbers
    python scripts/verify_audit.py --list                                # the ops and the originals

What it does, in two parts:

1. It RUNS the existing comparison scripts (`verify_freq.py`, `verify_hsi.py`, `verify_hsicls.py`,
   `verify_hsisr.py`, ...) unchanged, on clones at the pinned commits, and maps each printed case
   (`name  max|diff| = x  OK`) to the zoo op it proves. The scripts stay the single place where a
   comparison is written; this file only says which line belongs to which op.
2. It adds the comparisons no script had (`afno_block`, `edsr_block`, `rcab`, `ssb`, `spectral_conv`,
   ...): the original class is loaded from its file, its weights are copied into the zoo op by name
   and the outputs (and, where the block is differentiable, the gradients of the input) are compared
   in eval mode, float32 and float64.

`THIRD_PARTY.md` section "Audit results" is written from this table (op, status, original and
commit, licence, what was compared, largest difference). `tests/test_audit_record.py` fails when
the table and `ROWS` below disagree, so the record cannot drift from the script. Repositories are
cloned OUTSIDE the project (the `refcode` folder of the workspace); a repository without a licence
file is read and run, never copied.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


# key -> (github repo or library, pinned commit or version, licence). A key that is a directory of
# the `refcode` folder is a clone (its HEAD must be the commit); `lib:` keys are installed packages.
NONE = "none (no licence file)"
NC = "NVIDIA Source Code License-NC"
REPOS: dict[str, tuple[str, str, str]] = {
    "GFNet": ("raoyongming/GFNet", "2de48b6", "MIT"),
    "AFNO-transformer": ("NVlabs/AFNO-transformer", "941e924", "CC-BY-NC-SA-4.0"),
    "FFC": ("pkumivision/FFC", "39dcc99", "Apache-2.0"),
    "FcaNet": ("cfzd/FcaNet", "aa5fb63", "MIT"),
    "MambaHSI": ("li-yapeng/MambaHSI", "a705284", NONE),
    "MambaHSI_Plus": ("RockAilab/MambaHSI_Plus", "5ef6282", NONE),
    "HSI_SSFTT": ("zgr6010/HSI_SSFTT", "994f5d7", NONE),
    "FAHM": ("zhangxc0105/FAHM", "6a3049e", NONE),
    "VMamba": ("MzeroMiko/VMamba", "2ed52ea", "MIT"),
    "Vim": ("hustvl/Vim", "dd0358a", "Apache-2.0"),
    "IEEE_TGRS_SpectralFormer": ("danfenghong/IEEE_TGRS_SpectralFormer", "fd08eb5", NONE),
    "MST-plus-plus": ("caiyuanhao1998/MST-plus-plus", "fd96df0", "MIT"),
    "SwinIR": ("JingyunLiang/SwinIR", "6545850", "Apache-2.0"),
    "EDSR-PyTorch": ("sanghyun-son/EDSR-PyTorch", "8dba558", "MIT"),
    "RCAN": ("yulunzhang/RCAN", "f722e5d", NONE),
    "SSPSR": ("junjun-jiang/SSPSR", "6200c7c", NONE),
    "mamba-v2.2.6": ("state-spaces/mamba v2.2.6.post3", "10b5d63", "Apache-2.0"),
    "cortex": ("prescient-design/cortex", "d4f6bb7", "Apache-2.0"),
    "DyT": ("jiachenzhu/DyT", "aab5dde", "MIT"),
    "gated_attention": ("qiuzh20/gated_attention", "f4c2a5f", "MIT"),
    "rope-vit": ("naver-ai/rope-vit", "48d8df5", "Apache-2.0"),
    "WTConv": ("BGU-CS-VIL/WTConv", "4a84da2", "MIT"),
    "lsnet": ("jameslahm/lsnet", "cbe737c", NONE),
    "Rewrite-the-Stars": ("ma-xu/Rewrite-the-Stars", "c999eb5", "Apache-2.0"),
    "efficientvit": ("mit-han-lab/efficientvit", "de7d773", "Apache-2.0"),
    "SegNeXt": ("Visual-Attention-Network/SegNeXt", "c87bcae", "Apache-2.0"),
    "unilm": ("microsoft/unilm", "31c5b90", "MIT"),
    "pytabkit": ("dholzmueller/pytabkit", "d232eec", "Apache-2.0"),
    "TimeMixer": ("kwuking/TimeMixer", "e246105", "Apache-2.0"),
    "TimeXer": ("thuml/TimeXer", "7601190", NONE),
    "GraphGPS": ("rampasek/GraphGPS", "2801570", "MIT"),
    "Polynormer": ("cornell-zhang/Polynormer", "fc8c276", "BSD-3-Clause"),
    "SGFormer": ("qitianwu/SGFormer", "87d36a9", "MIT"),
    "FuxiCTR": ("reczoo/FuxiCTR", "183da1c", "Apache-2.0"),
    "FCN": ("salmon1802/FCN", "8eaa864", NONE),
    "GatedDeltaNet": ("NVlabs/GatedDeltaNet", "b53d6d3", NC),
    "xlstm": ("NX-AI/xlstm", "ab22ead", "Apache-2.0"),
    "kat": ("Adamdad/kat", "d254de7", "MIT"),
    "rational_kat_cu": ("Adamdad/rational_kat_cu", "181bae8", NONE),
    "MambaVision": ("NVlabs/MambaVision", "7860a50", NC),
    "Time-Series-Library": ("thuml/Time-Series-Library", "4e938a1", "MIT"),
    "set_transformer": ("juho-lee/set_transformer", "73432c6", "MIT"),
    "SimAM": ("ZjjConan/SimAM", "ae98f43", NONE),
    "cnnimageretrieval-pytorch": ("filipradenovic/cnnimageretrieval-pytorch", "1e66a41", "MIT"),
    "PatchTST": ("yuqinie98/PatchTST", "204c21e", "Apache-2.0"),
    "iTransformer": ("thuml/iTransformer", "c2426e6", "MIT"),
    "tensorly": ("tensorly/tensorly", "1460fc0", "BSD-3-Clause"),
    "tensorly-torch": ("tensorly/tensorly-torch", "25c915d", "BSD-3-Clause"),
    "CST": ("Tomchenshi/CST", "23974f8", "MIT"),
    "deepinv": ("deepinv/deepinv", "4379445", "BSD-3-Clause"),
    "flash-linear-attention": ("fla-org/flash-linear-attention", "e84f389", "MIT"),
    "lib:torchvision": ("pytorch/vision (torchvision)", "0.29.2", "BSD-3-Clause"),
    "lib:timm": ("huggingface/pytorch-image-models (timm)", "1.0.31", "Apache-2.0"),
    "lib:smp": ("qubvel-org/segmentation_models_pytorch", "0.6.0", "MIT"),
    "lib:monai": ("Project-MONAI/MONAI", "1.6.1", "Apache-2.0"),
    "lib:pyg": ("pyg-team/pytorch_geometric", "2.6.1", "MIT"),
    "lib:tabm": ("yandex-research/tabm (PyPI tabm)", "0.0.3", "Apache-2.0"),
    "lib:rtdl": ("yandex-research/rtdl-num-embeddings (PyPI rtdl_num_embeddings)", "0.0.12", "MIT"),
}  # fmt: skip


@dataclass(frozen=True)
class Job:
    """One existing script. `root`: folder of symlinks (name in the folder -> clone) given as
    `--root`; `flags`: option -> clone; `prepend`: key of the `--prepend` option, a folder put
    first on PYTHONPATH for this script only."""

    script: str
    root: dict[str, str] | None = None
    flags: dict[str, str] | None = None
    prepend: str = ""


def _same(*names: str) -> dict[str, str]:
    return {n: n for n in names}


JOBS: dict[str, Job] = {
    "freq": Job("verify_freq.py", flags={"--gfnet": "GFNet", "--afno": "AFNO-transformer",
                                         "--ffc": "FFC", "--fcanet": "FcaNet"}),
    "hsi": Job("verify_hsi.py", root=_same("MambaHSI", "MambaHSI_Plus", "HSI_SSFTT", "FAHM")),
    "hsicls": Job("verify_hsicls.py", root=_same("VMamba", "Vim", "IEEE_TGRS_SpectralFormer")),
    "hsisr": Job("verify_hsisr.py", flags={"--mst": "MST-plus-plus", "--swinir": "SwinIR"}),
    "numeric": Job("verify_numeric.py", flags={"--mamba": "mamba-v2.2.6", "--cortex": "cortex"}),
    "vision": Job("verify_vision_libs.py"),
    "v18": Job("verify_v18.py"),
    "pyg": Job("verify_pyg.py"),
    "more": Job("verify_more.py", root={**_same("Time-Series-Library", "FuxiCTR", "set_transformer", "SimAM"),
                                        "cirtorch": "cnnimageretrieval-pytorch"}),
    "domain": Job("verify_domain.py", root=_same("pytabkit", "TimeMixer", "TimeXer", "GraphGPS",
                                                 "Polynormer", "SGFormer", "FuxiCTR", "FCN")),
    "next": Job("verify_next.py", prepend="next", root=_same(
        "DyT", "gated_attention", "rope-vit", "WTConv", "lsnet", "Rewrite-the-Stars", "efficientvit",
        "SegNeXt", "unilm")),
    "seq2": Job("verify_seq2.py", root=_same("GatedDeltaNet", "xlstm", "kat", "rational_kat_cu", "MambaVision")),
    "fla": Job("verify_fla.py", flags={"--fla": "flash-linear-attention"}),
    "modern": Job("verify_modern.py", flags={"--patchtst": "PatchTST", "--itransformer": "iTransformer"}),
    "tensorly": Job("verify_tensorly.py", flags={"--tensorly": "tensorly", "--tltorch": "tensorly-torch"}),
    "deepinv": Job("verify_deepinv.py", flags={"--deepinv": "deepinv"}),
    "cst": Job("verify_cst.py", flags={"--cst": "CST"}),
}  # fmt: skip

EQUAL = "eval output, random weights"
SCOPE = "eval output and input gradient, random weights"
PYG = "eval output on random symmetric graphs (PyG edge list against the dense adjacency)"
UNCHANGED = "the original run unchanged, weights copied, eval output"
_R: list[tuple[str, str, str, str, str, str]] = []  # (op, job, regex, original, repo key, what)


def _rule(job: str, key: str, what: str, *ops: tuple[str, str, str]) -> None:
    """Register `(op, case regex, original class)` triples of one script and one original."""
    for op, pattern, original in ops:
        _R.append((op, job, pattern, original, key, what))


# --- group (a): what the HSI families, the HSI grammar and the presets use
_rule(
    "freq",
    "GFNet",
    EQUAL,
    ("gfnet_block", r"^GFNet Block", "gfnet.py Block"),
    ("global_filter", r"^GFNet Block", "gfnet.py GlobalFilter (inside Block)"),
)
_rule("freq", "AFNO-transformer", EQUAL, ("afno", r"^AFNO2D", "afno/afno2d.py AFNO2D"))
_rule(
    "freq",
    "FFC",
    EQUAL + " and BatchNorm statistics",
    ("ffc_block", r"^FFC BasicBlock", "model_zoo/ffc_resnet.py BasicBlock + ffc.py"),
)
_rule(
    "freq",
    "FcaNet",
    EQUAL,
    ("fca", r"^FcaNet attention", "model/layer.py MultiSpectralAttentionLayer"),
)
_rule(
    "hsi",
    "MambaHSI",
    EQUAL + "; mamba_ssm.Mamba replaced by the zoo's Mamba (equal to mamba_ssm's reference path)",
    ("mambahsi_block", r"^MambaHSI BothMamba", "model/MambaHSI.py BothMamba"),
)
_rule(
    "hsi",
    "MambaHSI_Plus",
    EQUAL + "; Mamba as above",
    ("mambahsi_plus_block", r"^MambaHSI\+ BothMamba", "model/MambaHSI_Plus.py BothMamba"),
)
_rule(
    "hsi",
    "HSI_SSFTT",
    EQUAL + ", without the last linear layer",
    ("ssftt", r"^SSFTT", "cls_SSFTT_IP/SSFTTnet.py"),
)
_rule(
    "hsi", "FAHM", EQUAL, ("fahm", r"^FAHM", "model/fahm.py FAHM + rope_spectral.RotaryEmbedding")
)
_rule(
    "hsicls",
    "VMamba",
    EQUAL + "; selective scan = the repository's own selective_scan_torch",
    ("vss_block", r"^VMamba", "vmamba.py SS2D (v0) + VSSBlock"),
)
_rule(
    "hsicls",
    "Vim",
    "eval output; the fused kernel replaced by the repository's reference composition",
    ("vim_block", r"^Vim Block", "mamba_simple.py Mamba(bimamba_type v2) + Block"),
)
_rule(
    "hsicls",
    "IEEE_TGRS_SpectralFormer",
    EQUAL,
    ("caf_encoder", r"^SpectralFormer CAF", "vit_pytorch.py Transformer(mode CAF)"),
    ("gse_embed", r"^SpectralFormer GSE", "demo.py gain_neighborhood_band"),
)
_rule(
    "hsisr",
    "MST-plus-plus",
    EQUAL,
    ("spectral_msab", r"^MSAB", "predict_code/architecture/MST_Plus_Plus.py MSAB"),
)
_rule("hsisr", "SwinIR", EQUAL, ("swinir_rstb", r"^RSTB", "models/network_swinir.py RSTB"))
_rule(
    "x_afno_block",
    "AFNO-transformer",
    SCOPE,
    ("afno_block", r"^AFNO Block", "classification/afnonet.py Block (mixing afno)"),
)
_rule("x_edsr", "EDSR-PyTorch", SCOPE, ("edsr_block", r"^EDSR", "src/model/common.py ResBlock"))
_rule(
    "x_rcab", "RCAN", SCOPE, ("rcab", r"^RCAN", "RCAN_TrainCode/code/model/rcan.py RCAB + CALayer")
)
_rule(
    "x_ssb",
    "SSPSR",
    SCOPE,
    ("ssb", r"^SSPSR", "SSPSR.py SSB (common.py ResBlock, ResAttentionBlock, CALayer)"),
)
_rule(
    "cst",
    "CST",
    UNCHANGED,
    ("cst_block", r"^CSMA", "network/CST.py CSMA + csa.py CSA"),
    ("cst_stage", r"^Cstage", "network/CST.py Cstage"),
)
_rule(
    "deepinv",
    "deepinv",
    UNCHANGED,
    ("dncnn_block", r"^DnCNN", "models/dncnn.py DnCNN"),
    ("drunet_body", r"^DRUNet", "models/drunet.py DRUNet"),
)
_rule(
    "tensorly",
    "tensorly-torch",
    UNCHANGED,
    ("tt_conv", r"^tt_conv", "functional/convolution.py tt_conv"),
    ("tcl", r"^TCL", "factorized_layers/tensor_contraction_layers.py TCL"),
    ("tensor_regression", r"^TRL", "factorized_layers/tensor_regression_layers.py TRL"),
)
# --- group (b): other image and map blocks
_rule(
    "numeric",
    "mamba-v2.2.6",
    "eval output, random weights; the slow path (no CUDA kernel)",
    (
        "mamba_block",
        r"^mamba_simple\.Mamba|^mamba selective_scan_ref",
        "mamba_ssm/modules/mamba_simple.py Mamba + selective_scan_ref",
    ),
    ("mamba2_block", r"^mamba2", "mamba_ssm/modules/mamba2_simple.py Mamba2Simple + ssd_minimal"),
)
_rule(
    "numeric",
    "cortex",
    EQUAL,
    ("transformer_block", r"^cortex TransformerBlock", "TransformerBlock"),
    ("conv1d_resid", r"^cortex Conv1dResidBlock", "Conv1dResidBlock"),
)
_rule(
    "numeric",
    "lib:torchvision",
    EQUAL,
    ("basic_block", r"^resnet BasicBlock", "models/resnet.py BasicBlock"),
    ("bottleneck", r"^resnext50 Bottleneck", "models/resnet.py Bottleneck (ResNeXt)"),
    ("convnext_block", r"^convnext CNBlock", "models/convnext.py CNBlock"),
    (
        "mbconv",
        r"^efficientnet MBConv|^mobilenetv3 InvertedResidual",
        "models/efficientnet.py MBConv, mobilenetv3.py InvertedResidual",
    ),
    ("fused_mbconv", r"^efficientnet FusedMBConv", "models/efficientnet.py FusedMBConv"),
    ("shuffle_unit", r"^shufflenetv2", "models/shufflenetv2.py InvertedResidual"),
    ("fire", r"^squeezenet Fire", "models/squeezenet.py Fire"),
    ("se", r"^SqueezeExcitation", "ops/misc.py SqueezeExcitation"),
    ("conv_bn_act", r"^Conv2dNormActivation", "ops/misc.py Conv2dNormActivation"),
    ("regnet_block", r"^regnet ResBottleneckBlock", "models/regnet.py ResBottleneckBlock"),
    ("patch_merge", r"^torchvision Swin PatchMerging", "models/swin_transformer.py PatchMerging"),
)
_rule(
    "vision",
    "lib:timm",
    EQUAL,
    ("cbam", r"^cbam\b", "layers.CbamModule"),
    ("eca", r"^eca\b", "layers.EcaModule"),
    ("coord_attn", r"^coord_attn", "layers.coord_attn.CoordAttn"),
    ("gc_block", r"^gc_block", "layers.GlobalContext"),
    ("grn", r"^grn\b", "layers.GlobalResponseNorm"),
    ("sk_conv", r"^sk_conv", "layers.SelectiveKernel"),
    ("split_attn", r"^split_attn", "layers.SplitAttn"),
    ("ghost_bottleneck", r"^ghost_bottleneck", "models.ghostnet GhostBottleneck"),
    ("res2net_block", r"^res2net_block", "models.res2net Bottle2neck"),
    ("repvgg_block", r"^repvgg_block", "models.byobnet RepVggBlock"),
    ("poolformer_block", r"^poolformer_block", "models.metaformer (PoolFormer v1 block)"),
    ("dw_sep", r"^dw_sep", "layers.DepthwiseSeparableConv"),
    ("preact_block", r"^preact_block", "models.resnetv2 PreActBasic"),
    ("mixer_block", r"^mixer_block", "models.mlp_mixer MixerBlock"),
    ("patchify", r"^patchify", "layers.PatchEmbed"),
)
_rule("vision", "lib:smp", EQUAL, ("scse", r"^scse", "base.modules.SCSEModule"))
_rule(
    "vision",
    "lib:monai",
    EQUAL,
    ("segres_block", r"^segres_block", "networks.blocks.segresnet_block.ResBlock"),
    ("unet_res_block", r"^unet_res_block", "networks.blocks.dynunet_block.UnetResBlock"),
)
_rule(
    "vision",
    "lib:torchvision",
    EQUAL,
    ("inception", r"^inception", "models/googlenet.py Inception"),
    ("window_attn", r"^window_attn", "models/swin_transformer.py ShiftedWindowAttention"),
)
_rule(
    "v18",
    "lib:timm",
    EQUAL,
    ("pconv_block", r"pconv_block", "models.fasternet MLPBlock"),
    ("gated_cnn_block", r"gated_cnn_block", "models.mambaout GatedConvBlock"),
    ("mobilevit_block", r"mobilevit_block", "models.mobilevit MobileVitBlock"),
    ("mobilevitv2_block", r"mobilevitv2_block", "models.mobilevit MobileVitV2Block"),
    ("sdta_block", r"sdta_block", "models.edgenext SplitTransposeBlock"),
)
_rule(
    "more",
    "lib:timm",
    EQUAL,
    ("inception_next_block", r"^timm MetaNeXtBlock", "models.inception_next MetaNeXtBlock"),
    ("focal_block", r"^timm FocalNetBlock", "models.focalnet FocalNetBlock"),
    ("non_local", r"^timm NonLocalAttn", "layers.NonLocalAttn"),
    ("pvt_block", r"^timm pvt_v2", "models.pvt_v2 Block"),
    ("attn_pool", r"^timm AttentionPoolLatent", "layers.AttentionPoolLatent"),
    ("blur_pool", r"^timm BlurPool2d", "layers.BlurPool2d"),
)
_rule("more", "SimAM", EQUAL, ("simam", r"^SimAM", "networks/attentions/simam_module.py"))
_rule(
    "more", "cnnimageretrieval-pytorch", EQUAL, ("gem", r"^GeM", "cirtorch/layers/pooling.py GeM")
)
_rule(
    "next",
    "lib:timm",
    EQUAL,
    ("uib", r"^MobileNetV4 UIB", "_efficientnet_blocks.UniversalInvertedResidual"),
    ("mobile_mqa", r"^MobileNetV4 Mobile MQA", "MobileAttention + MultiQueryAttention2d"),
)
_rule("next", "DyT", EQUAL, ("dyt", r"^DyT", "dynamic_tanh.py DynamicTanh"))
_rule(
    "next",
    "gated_attention",
    EQUAL,
    ("gated_attn_block", r"^Gated attention", "modeling_qwen3.py Qwen3Attention/DecoderLayer"),
)
_rule(
    "next",
    "unilm",
    EQUAL,
    (
        "diff_attn_block",
        r"^Differential attention",
        "Diff-Transformer/multihead_diffattn.py MultiheadDiffAttn",
    ),
)
_rule("next", "rope-vit", EQUAL, ("rope_vit_block", r"^RoPE", "models/vit_rope.py RoPEAttention"))
_rule("next", "WTConv", EQUAL, ("wtconv", r"^WTConv2d", "wtconv/wtconv2d.py WTConv2d"))
_rule("next", "lsnet", EQUAL, ("lsnet_block", r"^LSNet", "model/lsnet.py Block, LSConv, LKP, SKA"))
_rule("next", "Rewrite-the-Stars", EQUAL, ("star_block", r"^StarNet", "imagenet/starnet.py Block"))
_rule(
    "next",
    "efficientvit",
    EQUAL,
    ("efficientvit_block", r"^EfficientViT", "models/nn/ops.py EfficientViTBlock + LiteMLA"),
)
_rule(
    "next",
    "SegNeXt",
    EQUAL,
    ("msca", r"^SegNeXt MSCAN", "mmseg/models/backbones/mscan.py SpatialAttention (inside Block)"),
    ("msca_block", r"^SegNeXt MSCAN", "mmseg/models/backbones/mscan.py Block"),
)
# --- group (c): sequence, time series, tabular
_rule(
    "fla",
    "flash-linear-attention",
    "the recurrence rule of the layer only (the repository's naive reference); projections, norms and the block wrapper are the zoo's own and are not compared",
    ("gla_block", r"^GLA", "fla/ops/gla/naive.py"),
    ("retention_block", r"^retention", "fla/ops/retention/naive.py"),
    ("linear_attn_block", r"^linear attention", "fla/ops/linear_attn/naive.py"),
    ("gsa_block", r"^GSA", "fla/ops/gsa/naive.py"),
    ("rebased_block", r"^ReBased", "fla/ops/rebased/naive.py"),
)
_rule(
    "seq2",
    "GatedDeltaNet",
    EQUAL + "; the CUDA kernel replaced by the repository's reference rule",
    ("gated_deltanet_block", r"^GatedDeltaNet layer", "lit_gpt/gated_delta_net.py GatedDeltaNet"),
)
_rule(
    "seq2",
    "xlstm",
    EQUAL,
    ("mlstm_block", r"^mLSTM layer", "blocks/mlstm mLSTMBlock (parallel stabilised backend)"),
)
_rule(
    "seq2",
    "kat",
    EQUAL + "; Rational_CUDA replaced by the repository's torch reference",
    ("gr_kan", r"^GR-KAN", "katransformer.py KAN"),
)
_rule(
    "seq2",
    "MambaVision",
    EQUAL + "; the scan = selective_scan_ref semantics",
    (
        "mambavision_block",
        r"^MambaVision mixer",
        "mambavision/models/mamba_vision.py Block + MambaVisionMixer",
    ),
)
_rule(
    "more",
    "Time-Series-Library",
    EQUAL,
    ("dlinear", r"^DLinear", "models/DLinear.py"),
    ("tsmixer_block", r"^TSMixer", "models/TSMixer.py ResBlock"),
    ("tide_block", r"^TiDE", "models/TiDE.py ResBlock"),
)
_rule("modern", "PatchTST", EQUAL, ("patchtst", r"^PatchTST", "PatchTST_supervised layers"))
_rule("modern", "iTransformer", EQUAL, ("itransformer", r"^iTransformer", "model/iTransformer.py"))
_rule(
    "modern",
    "lib:tabm",
    EQUAL,
    ("tabm", r"^TabM backbone", "tabm.TabM"),
    ("tabm_mini", r"^tabm-mini", "tabm.TabM (mini ensemble)"),
    ("tabm_packed", r"^tabm-packed", "tabm.TabM (packed ensemble)"),
)
_rule("domain", "pytabkit", EQUAL, ("realmlp", r"^RealMLP", "RealMLP-TD PBLD + NTK blocks"))
_rule("domain", "TimeMixer", EQUAL, ("timemixer", r"^TimeMixer", "models/TimeMixer.py"))
_rule("domain", "TimeXer", EQUAL, ("timexer", r"^TimeXer", "models/TimeXer.py"))
_rule(
    "more",
    "FuxiCTR",
    EQUAL,
    ("cin", r"^CIN", "layers/interactions CompressedInteractionNet"),
    ("autoint_attn", r"^AutoInt", "model_zoo/AutoInt MultiHeadSelfAttention"),
    ("senet_fields", r"^FiBiNET SENET", "layers/attentions SqueezeExcitation"),
    ("bilinear_fields", r"^FiBiNET bilinear", "layers/interactions BilinearInteractionV2"),
)
_rule(
    "domain",
    "FuxiCTR",
    EQUAL,
    ("finalmlp", r"^FinalMLP", "model_zoo/FinalMLP"),
    ("wukong", r"^WuKong", "model_zoo/WuKong"),
)
_rule(
    "domain",
    "FCN",
    EQUAL,
    ("dcnv3", r"^DCNv3", "src/FCNv1.py ExponentialCrossNetwork + LinearCrossNetwork"),
)
_rule(
    "more",
    "set_transformer",
    EQUAL,
    ("isab", r"^Set Transformer ISAB", "modules.py ISAB"),
    ("pma", r"^Set Transformer PMA", "modules.py PMA"),
)
_rule("modern", "lib:rtdl", EQUAL, ("plr_embed", r"^PLR", "PLR(lite) embeddings"))
# --- group (d): graph
_rule(
    "pyg",
    "lib:pyg",
    PYG,
    ("cheb_conv", r"^ChebConv", "ChebConv"),
    ("tag_conv", r"^TAGConv", "TAGConv"),
    ("arma_conv", r"^ARMAConv", "ARMAConv"),
    ("graph_conv", r"^GraphConv", "GraphConv"),
    ("le_conv", r"^LEConv", "LEConv"),
    ("res_gated_graph_conv", r"^ResGatedGraphConv", "ResGatedGraphConv"),
    ("transformer_conv", r"^TransformerConv", "TransformerConv"),
    ("gated_graph_conv", r"^GatedGraphConv", "GatedGraphConv"),
    ("ssg_conv", r"^SSGConv", "SSGConv"),
    ("agnn_conv", r"^AGNNConv", "AGNNConv"),
)
_rule(
    "more",
    "lib:pyg",
    PYG,
    ("gatv2", r"^GATv2Conv", "GATv2Conv"),
    ("gcnii", r"^GCN2Conv", "GCN2Conv"),
    ("appnp", r"^APPNP", "APPNP"),
    ("sgc", r"^SGConv", "SGConv"),
)
_rule(
    "domain",
    "GraphGPS",
    EQUAL,
    ("rwse", r"^GraphGPS RWSE", "graphgps/transform/posenc_stats.py get_rw_landing_probs"),
    ("gps_layer", r"^GraphGPS GPSLayer", "graphgps/layer/gps_layer.py GPSLayer"),
)
_rule("domain", "Polynormer", EQUAL, ("polynormer", r"^Polynormer", "model.py"))
_rule("domain", "SGFormer", EQUAL, ("sgformer", r"^SGFormer", "medium/ours.py SGFormer + GCN"))

_rule(
    "x_gnn",
    "lib:pyg",
    "eval output on random symmetric graphs; weights mapped by hand (bias and activation placement stated)",
    ("gcn", r"^gcn vs", "nn/conv/gcn_conv.py GCNConv"),
    ("gat", r"^gat vs", "nn/conv/gat_conv.py GATConv"),
    ("sage", r"^sage vs", "nn/conv/sage_conv.py SAGEConv (mean)"),
    ("gin", r"^gin vs", "nn/conv/gin_conv.py GINConv"),
)

# op -> (job, case regex, original class, repo key, what was compared)
RULES: dict[str, tuple[str, str, str, str, str]] = {
    op: (job, pat, orig, key, what) for op, job, pat, orig, key, what in _R
}

# ---------------------------------------------------------------------------- comparisons added here
# Each takes the refcode folder and returns [(case name, largest difference, passed)]. The original
# class is loaded from its own file (never copied into DLNet); weights go from the original into the
# zoo op by order of the state dict (shapes checked), outputs and input gradients are compared.

TOL = 1e-5


def _load(path: Path, name: str):
    import importlib.util

    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _copy_in_order(src, dst) -> None:
    a = [t for k, t in src.state_dict().items() if not k.endswith("num_batches_tracked")]
    b = [(k, t) for k, t in dst.state_dict().items() if not k.endswith("num_batches_tracked")]
    if [tuple(t.shape) for t in a] != [tuple(t.shape) for _, t in b]:
        raise AssertionError(
            f"parameter shapes differ: original {[tuple(t.shape) for t in a]} "
            f"zoo {[tuple(t.shape) for _, t in b]}"
        )
    with __import__("torch").no_grad():
        for (_k, t), s in zip(b, a, strict=True):
            t.copy_(s)


def _perturb(m, scale: float = 0.1) -> None:
    import torch

    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * scale)


def _compare(name: str, ref, mine, x):
    """(name, largest difference of output and of input gradient, within tolerance)."""
    import torch

    x1, x2 = x.clone().requires_grad_(True), x.clone().requires_grad_(True)
    y1, y2 = ref(x1), mine(x2)
    w = torch.randn_like(y1)
    g1 = torch.autograd.grad((y1 * w).sum(), x1)[0]
    g2 = torch.autograd.grad((y2 * w).sum(), x2)[0]
    d = max((y1 - y2).abs().max().item(), (g1 - g2).abs().max().item())
    scale = max(1.0, y1.abs().max().item(), g1.abs().max().item())
    return name, d, d < TOL * scale


def x_edsr(refcode: Path):
    import torch
    from torch import nn

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    common = _load(refcode / "EDSR-PyTorch/src/model/common.py", "edsr_common")
    out = []
    torch.manual_seed(0)
    for c, scale in ((16, 0.1), (8, 1.0)):
        ref = common.ResBlock(
            lambda i, o, k, bias=True: nn.Conv2d(i, o, k, padding=k // 2, bias=bias),
            c,
            3,
            res_scale=scale,
        ).eval()
        mine = core.OPS["edsr_block"].build((c, 9, 9), "map", res_scale=scale).eval()
        _perturb(ref)
        _copy_in_order(ref, mine)
        out.append(
            _compare(f"EDSR ResBlock c={c} res_scale={scale}", ref, mine, torch.randn(2, c, 9, 9))
        )
    return out


def x_rcab(refcode: Path):
    import torch
    from torch import nn

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    pkg = __import__("types").ModuleType("model")
    pkg.__path__ = []
    sys.modules["model"] = pkg
    pkg.common = _load(refcode / "RCAN/RCAN_TrainCode/code/model/common.py", "model.common")
    sys.modules["model.common"] = pkg.common
    rcan = _load(refcode / "RCAN/RCAN_TrainCode/code/model/rcan.py", "model.rcan")
    out = []
    torch.manual_seed(0)
    for c, red in ((32, 16), (16, 8)):
        ref = rcan.RCAB(
            lambda i, o, k, bias=True: nn.Conv2d(i, o, k, padding=k // 2, bias=bias), c, 3, red
        ).eval()
        mine = core.OPS["rcab"].build((c, 9, 9), "map", reduction=red).eval()
        _perturb(ref)
        _copy_in_order(ref, mine)
        out.append(_compare(f"RCAN RCAB c={c} reduction={red}", ref, mine, torch.randn(2, c, 9, 9)))
    return out


def x_ssb(refcode: Path):
    import torch
    from torch import nn

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    sys.path.insert(0, str(refcode / "SSPSR"))
    try:
        mod = _load(refcode / "SSPSR/SSPSR.py", "sspsr_official")
    finally:
        sys.path.pop(0)
    out = []
    torch.manual_seed(0)
    for c, scale in ((32, 0.1), (16, 1.0)):
        ref = mod.SSB(c, 3, nn.ReLU(True), scale).eval()
        mine = core.OPS["ssb"].build((c, 9, 9), "map", res_scale=scale, reduction=16).eval()
        _perturb(ref)
        _copy_in_order(ref, mine)
        out.append(
            _compare(f"SSPSR SSB c={c} res_scale={scale}", ref, mine, torch.randn(2, c, 9, 9))
        )
    return out


def x_afno_block(refcode: Path):
    """afnonet.Block cut out of the file with `ast` (the file imports a training script)."""
    import ast
    import types

    import torch
    from torch import nn

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    base = refcode / "AFNO-transformer"
    afno2d = _load(base / "afno/afno2d.py", "afno2d_official")
    src = (base / "classification/afnonet.py").read_text(encoding="utf-8")
    keep = [
        n for n in ast.parse(src).body if isinstance(n, ast.ClassDef) and n.name in ("Mlp", "Block")
    ]
    ns: dict = {
        "nn": nn,
        "torch": torch,
        "AFNO2D": afno2d.AFNO2D,
        "DropPath": nn.Identity,
        "BFNO2D": None,
        "SelfAttention": None,
        "GlobalFilter": None,
        "AttentionLS": None,
    }
    out = []
    torch.manual_seed(0)
    for dim, blocks, ds, h in ((32, 4, False, 6), (16, 8, True, 7)):
        args = types.SimpleNamespace(
            mixing_type="afno", hidden_size=dim, fno_blocks=blocks, double_skip=ds
        )
        ns["get_args"] = lambda a=args: a
        exec(compile(ast.Module(body=keep, type_ignores=[]), "afnonet_block", "exec"), ns)  # noqa: S102
        ref = ns["Block"](dim, mlp_ratio=4.0).eval()
        mine = (
            core.OPS["afno_block"]
            .build(
                (dim, h, h), "map", num_blocks=blocks, mlp_ratio=4, double_skip=int(ds), dropout=0.0
            )
            .eval()
        )
        _perturb(ref)
        _copy_in_order(ref, mine)
        x = torch.randn(2, h, h, dim)
        # the zoo op takes (B, C, H, W); the original takes (B, N, C) tokens
        out.append(
            _compare(
                f"AFNO Block dim={dim} blocks={blocks} double_skip={ds}",
                lambda t, ref=ref, h=h, dim=dim: (
                    ref(t.permute(0, 2, 3, 1).reshape(2, h * h, dim))
                    .reshape(2, h, h, dim)
                    .permute(0, 3, 1, 2)
                ),
                mine,
                x.permute(0, 3, 1, 2),
            )
        )
    return out


def x_gnn(refcode: Path):
    """gcn, gat, sage, gin against the layers of PyTorch Geometric (the library the paper authors'
    reference code was merged into). Weights are mapped by hand: the zoo layers are dense (B, N, F + N)
    and carry their own bias / activation placement, which the mapping states."""
    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GATConv, GCNConv, GINConv, SAGEConv

    import dlnet.zoo  # noqa: F401
    from dlnet.zoo import core

    torch.manual_seed(0)
    out = []
    n, f, o = 9, 5, 8
    for trial in range(3):
        a = (torch.rand(n, n) < 0.35).float()
        a = torch.triu(a, 1)
        a = a + a.t()  # binary, symmetric, no self loops
        edge_index = a.nonzero().t().contiguous()
        h = torch.randn(n, f)
        x = torch.cat([h, a], -1).unsqueeze(0)  # (1, N, F + N)

        def mine(op, **kw):
            m = core.OPS[op].build((n, f + n), "graph", **kw).eval()
            _perturb(m)
            return m

        def nodes(m):
            return m(x)[0, :, :o]

        # GCN: Kipf and Welling eq. 2 with the bias of the reference code added AFTER the propagation
        m = mine("gcn", out=o, act="identity")
        ref = GCNConv(f, o).eval()
        with torch.no_grad():
            ref.lin.weight.copy_(m.lin.weight)
            ref.bias.copy_(m.lin.bias)
        out.append(
            (
                f"gcn vs GCNConv n={n} trial={trial}",
                (nodes(m) - ref(h, edge_index)).abs().max().item(),
                None,
            )
        )
        # GAT: DLNet's `src` scores the centre node, PyG's att_dst does; the activation is the ELU of the paper
        m = mine("gat", out=o, heads=2)
        ref = GATConv(f, o // 2, heads=2, bias=False).eval()
        with torch.no_grad():
            ref.lin.weight.copy_(m.lin.weight)
            ref.att_dst.copy_(m.src.unsqueeze(0))
            ref.att_src.copy_(m.dst.unsqueeze(0))
        out.append(
            (
                f"gat vs GATConv heads=2 trial={trial}",
                (nodes(m) - F.elu(ref(h, edge_index))).abs().max().item(),
                None,
            )
        )
        # GraphSAGE mean: W [h || mean] = W_root h + W_neigh mean, one bias; ReLU after
        m = mine("sage", out=o)
        ref = SAGEConv(f, o, aggr="mean").eval()
        with torch.no_grad():
            ref.lin_r.weight.copy_(m.lin.weight[:, :f])
            ref.lin_l.weight.copy_(m.lin.weight[:, f:])
            ref.lin_l.bias.copy_(m.lin.bias)
        out.append(
            (
                f"sage vs SAGEConv mean trial={trial}",
                (nodes(m) - F.relu(ref(h, edge_index))).abs().max().item(),
                None,
            )
        )
        # GIN: MLP((1 + eps) h + sum of neighbours), eps trained; ReLU after
        m = mine("gin", out=o)
        with torch.no_grad():
            m.eps.fill_(0.3)
        ref = GINConv(m.mlp, eps=0.3).eval()
        out.append(
            (
                f"gin vs GINConv trial={trial}",
                (nodes(m) - F.relu(ref(h, edge_index))).abs().max().item(),
                None,
            )
        )
    return [(name, d, d < TOL) for name, d, _ in out]


EXTRAS = {
    "x_edsr": x_edsr,
    "x_rcab": x_rcab,
    "x_ssb": x_ssb,
    "x_afno_block": x_afno_block,
    "x_gnn": x_gnn,
}


# Ops with no runnable original: read next to the paper's equations (and to the reference code
# where it was only READ, not run). op -> (source, what was compared with equation numbers).
PAPER_ROWS: dict[str, tuple[str, str]] = {
    "moe_ffn": (
        "Shazeer et al. 2017 (arXiv:1701.06538); Fedus et al. 2021 (arXiv:2101.03961); "
        "tensorflow/tensor2tensor `utils/expert_utils.py` read, not run (TensorFlow)",
        "gating eq. 3-5, importance eq. 6-7, load eq. 8-11 (appendix A) and Switch loss eq. 4-6; "
        "`cv_squared` and `_prob_in_top_k` of tensor2tensor read line by line: BUG-040 (unbiased "
        "variance), the rest equal; deliberate: GELU experts, one `aux_weight` for both losses, "
        "capacity drops the weakest tokens (docstring)",
    ),
    "spectral_conv": (
        "Li et al. 2021 FNO (arXiv:2010.08895); the original `fourier_2d.py` is no longer in "
        "zongyi-li/fourier_neural_operator (the repository now holds neuraloperator)",
        "eq. 4-5: F^-1(R . F v), R truncated to the lowest modes, one weight tensor per corner of "
        "the rfft layout; closed forms in tests/test_freq.py",
    ),
    "fno_block": (
        "Li et al. 2021 FNO (arXiv:2010.08895), as above",
        "eq. 2 and 4: act(K v + W v) with K the Fourier layer and W a 1x1 convolution; the "
        "activation is GELU as in the authors' FNO2d",
    ),
    "sr_pg_stage": (
        "Zhang and Ghanem, ISTA-Net (arXiv:1706.07929)",
        "eq. 7 (gradient step with a learned step size); deliberate: the proximal step is a "
        "learned residual convolution, not eq. 11 (learned transform + soft threshold)",
    ),
    "sr_unfold_init": (
        "Zhang and Ghanem, ISTA-Net (arXiv:1706.07929)",
        "eq. 7 needs x(0): the paper starts from Phi^T y (compressive sensing), the op from the "
        "bicubic upsampling of the low-resolution cube (deliberate, super-resolution)",
    ),
    "sr_unfold_out": (
        "Zhang and Ghanem, ISTA-Net (arXiv:1706.07929)",
        "read-out of the packed state of eq. 7 (layout only, no formula of the paper)",
    ),
    "cp_conv": (
        "Lebedev et al. 2015 (arXiv:1412.6553)",
        "eq. 4 (CP decomposition of the kernel) and the four-step convolution eq. 6-9",
    ),
}  # fmt: skip


# One printed case of an existing script. The scripts do not share a format; each is parsed here.
_NUM = r"(?P<diff>\d+(?:\.\d+)?(?:e[+-]?\d+)?)"
_LINES = (
    re.compile(rf"^(?P<name>.+?)\s+max\|diff\| = {_NUM}\s+(?P<v>OK|MISMATCH)\s*$"),  # report()
    re.compile(rf"^(?P<name>.+?)\s+maxdiff={_NUM}\s*$"),  # verify_vision_libs blocks
    re.compile(rf"^(?P<name>[a-z_0-9]+(?: [a-z0-9]+)*)\s+{_NUM}\s*$"),  # verify_vision_libs, bare
    re.compile(rf"^ok\s+(?P<name>.+?)\s{{2,}}\(.*\)\s+max\|diff\|\s+{_NUM}\s*$"),  # verify_v18
    re.compile(
        rf"^\|\s*(?P<name>.+?)\s*\|\s*(?P<v>OK|DIFFERENT)\s*\|\s*max abs diff {_NUM}\s*\|\s*$"
    ),  # numeric
)
_SKIP = ("blocks", "all ", "OK ", "repvgg fuse")
TOL_ABS = 1e-4  # the scripts print their own verdict; a bare number is judged here


def parse_cases(output: str) -> list[tuple[str, float, bool]]:
    """(case name, largest difference, within tolerance) for every printed case of a script."""
    found = []
    for raw in output.splitlines():
        line = raw.rstrip()
        if line.startswith(_SKIP):
            continue
        for rx in _LINES:
            m = rx.match(line)
            if m:
                verdict = m.groupdict().get("v")
                diff = float(m["diff"])
                ok = (
                    (verdict in ("OK", None)) and diff < TOL_ABS if verdict != "MISMATCH" else False
                )
                found.append((m["name"].strip(), diff, ok))
                break
    return found


def summarise(
    cases_by_job: dict[str, list[tuple[str, float, bool]]],
) -> dict[str, dict[str, object]]:
    """Per op: how many cases matched its rule, the largest difference and whether all passed."""
    out: dict[str, dict[str, object]] = {}
    for op, (job, pattern, *_rest) in RULES.items():
        hits = [c for c in cases_by_job.get(job, []) if re.search(pattern, c[0])]
        out[op] = {
            "cases": len(hits),
            "max_diff": max((c[1] for c in hits), default=None),
            "passed": bool(hits) and all(c[2] for c in hits),
        }
    return out


def run_job(name: str, refcode: Path, prepend: dict[str, str], python: str = sys.executable) -> str:
    """Run one script on the clones and return everything it printed (stdout and stderr)."""
    import os

    job = JOBS[name]
    env = dict(os.environ)
    if job.prepend and job.prepend in prepend:
        env["PYTHONPATH"] = os.pathsep.join([prepend[job.prepend], env.get("PYTHONPATH", "")])
    with tempfile.TemporaryDirectory() as tmp:
        argv = [python, str(HERE / job.script)]
        if job.root:
            for link, d in job.root.items():
                (Path(tmp) / link).symlink_to(refcode / d)
            argv += ["--root", tmp]
        for flag, d in (job.flags or {}).items():
            argv += [flag, str(refcode / d)]
        done = subprocess.run(argv, capture_output=True, text=True, cwd=ROOT, env=env, check=False)
    return done.stdout + "\n" + done.stderr


def check_commits(refcode: Path, keys: set[str] | None = None) -> list[str]:
    """Clones whose HEAD is not the pinned commit (the numbers would be about other code)."""
    bad = []
    for d, (_repo, commit, _lic) in REPOS.items():
        if d.startswith("lib:") or (keys is not None and d not in keys):
            continue
        head = subprocess.run(
            ["git", "-C", str(refcode / d), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        ).stdout.strip()
        if not head.startswith(commit):
            bad.append(f"{d}: HEAD {head[:7] or 'missing'} != pinned {commit}")
    return bad


def fmt(x: float | None) -> str:
    return "-" if x is None else ("0" if x == 0 else f"{x:.1e}")


def table(summary: dict[str, dict[str, object]]) -> str:
    """The rows of the THIRD_PARTY.md audit table, one per op (alphabetical)."""
    rows: dict[str, str] = {}
    for op, (source, what) in PAPER_ROWS.items():
        rows[op] = (
            f"| `{op}` | read against the paper | {source} | not applicable (paper) | {what} | - |"
        )
    for op, (job, _pat, original, key, what) in RULES.items():
        repo, commit, lic = REPOS[key]
        s = summary[op]
        status = "cross-checked" if s["passed"] else "not cross-checked"
        script = "verify_audit.py" if job in EXTRAS else f"verify_{job}.py"
        compared = f"{what} (`scripts/{script}`, {s['cases']} cases)"
        ref = f"{repo} `{commit}`" if not key.startswith("lib:") else f"{repo} {commit}"
        rows[op] = (
            f"| `{op}` | {status} | {ref}, {original} | {lic} | {compared} | {fmt(s['max_diff'])} |"  # type: ignore[arg-type]
        )
    return "\n".join(rows[op] for op in sorted(rows))


BEGIN, END = "<!-- audit:begin -->", "<!-- audit:end -->"


def write_third_party(summary: dict[str, dict[str, object]]) -> None:
    """Replace the generated rows between the markers of THIRD_PARTY.md (everything else is kept)."""
    path = ROOT / "THIRD_PARTY.md"
    text = path.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    _old, tail = rest.split(END)
    path.write_text(f"{head}{BEGIN}\n{table(summary)}\n{END}{tail}", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--refcode", type=Path, default=ROOT.parent / "refcode")
    ap.add_argument("--json", type=Path, help="write the per-op numbers here")
    ap.add_argument("--only", nargs="*", default=[*JOBS, *EXTRAS], help="jobs to run")
    ap.add_argument(
        "--prepend", nargs="*", default=[], metavar="KEY=DIR", help="PYTHONPATH of one job"
    )
    ap.add_argument(
        "--write-third-party", action="store_true", help="rewrite the audit table of THIRD_PARTY.md"
    )
    ap.add_argument("--list", action="store_true", help="print the ops and their originals")
    a = ap.parse_args(argv)
    if a.list:
        for op, (job, _p, original, key, _w) in RULES.items():
            print(f"{op:<22} {REPOS[key][0]}@{REPOS[key][1]}  {original}  [{job}]")
        return 0
    wanted = {RULES[op][3] for op in RULES if RULES[op][0] in a.only}
    bad = check_commits(a.refcode, wanted)
    if bad:
        print("\n".join(bad), file=sys.stderr)
        return 2
    prepend = dict(kv.split("=", 1) for kv in a.prepend)
    cases: dict[str, list[tuple[str, float, bool]]] = {}
    for name in a.only:
        if name in EXTRAS:
            cases[name] = EXTRAS[name](a.refcode)
        else:
            cases[name] = parse_cases(run_job(name, a.refcode, prepend))
        print(f"[{name}] {len(cases[name])} cases, {sum(not c[2] for c in cases[name])} mismatch")
    summary = summarise(cases)
    print(table(summary))
    if a.write_third_party:
        write_third_party(summary)
    if a.json:
        a.json.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    ok = all(s["passed"] for op, s in summary.items() if RULES[op][0] in a.only)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
