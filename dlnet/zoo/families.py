"""Model families as RECIPES over the zoo (torch only).

A family (`mlp`, `resnet`, `hybridsn`, `unet`, ...) is a function (config -> spec) of a few sizes:
width, depth, dropout, rank, ... so the search keeps its small discrete spaces while every network is a
zoo architecture: one registry of blocks, one static checker, one cost model, and the same mutation
and crossover operators apply to a family's spec. These recipes replace the separate libraries
(`library.py`, `array_lib.py`, `hsi_lib.py`, `blocks.py`) of earlier versions.

The recipes follow the structure of those earlier families; they are not bit-identical to them
(for example a mixture of experts now mixes features and a shared head reads the mixture).
The head (global pooling + dropout + linear, or a 1x1 convolution per pixel) is added by
`core.build_model` from `cfg["dropout"]`, so a recipe describes the feature extractor only.
"""

from __future__ import annotations

import functools
import json

import torch

from . import core
from .families_common import (  # noqa: F401  (re-exported: the old import path stays valid)
    BACKBONES,
    ENSEMBLE_FAMILIES,
    FUSIONS,
    GRAPH,
    HSI,
    HSI_PRESETS,
    HSI_SPATIAL,
    HSI_SPECTRAL,
    IMAGE,
    POINTSET,
    RECONSTRUCTION,
    RECSYS,
    SEGMENTATION,
    TABULAR,
    TB,
    TEXT,
    TIMESERIES,
    VOLUME,
    cba,
    rep,
)
from .families_hsi import (  # noqa: F401  (re-exported: the old import path stays valid)
    _joint,
    _res3d,
    _spatial,
    _spectral,
    hsi,
    sample_composed,
)
from .families_vision import (  # noqa: F401  (re-exported: the old import path stays valid)
    MODERN_STAGES,
    V21_SEQ,
    _attn,
    encoder_stages,
    image,
    n_levels,
    pointset,
    segmentation,
    text,
    timeseries,
    volume,
)
from .presets import N, R, S

# ------------------------------------------------------------------------ tabular


def tabular(cfg, dims):
    f, w, d, p, r = cfg["family"], cfg["width"], cfg["depth"], cfg["dropout"], cfg.get("rank", 8)
    if f == "tide_mlp":  # TiDE residual blocks (TMLR 2023): MLP with a linear skip and LayerNorm
        return S(*[N("tide_block", hidden=2 * w, out=w, dropout=p) for _ in range(d)])
    lin = lambda out, act="identity": N("linear_act", out=out, act=act)
    if f == "mlp":
        return S(N("mlp", width=w, depth=d, act="gelu", dropout=p))
    if f in ("resmlp", "tt_resmlp", "tr_resmlp"):
        inner = {
            "resmlp": lambda: lin(w),
            "tt_resmlp": lambda: N("tt_linear", out=w, rank=r),
            "tr_resmlp": lambda: N("tr_linear", out=w, rank=r),
        }[f]
        first = lin(w) if f == "resmlp" else inner()
        block = R(
            S(N("norm", norm="layer"), first, N("act", act="gelu"), N("dropout", p=p), inner())
        )
        return S(lin(w), rep(d, block), N("norm", norm="layer"))
    if f == "lowrank_mlp":
        return S(
            lin(w, "gelu"),
            N("dropout", p=p),
            *[
                S(N("lowrank_linear", out=w, rank=r), N("act", act="gelu"), N("dropout", p=p))
                for _ in range(d - 1)
            ],
        )
    if f == "ft_transformer":
        return S(
            N("feature_tokens", dim=w),
            N("cls_token"),
            rep(d, TB(4, 2, p)),
            N("seq_pool", mode="cls"),
            N("norm", norm="layer"),
        )
    if f == "moe_mlp":
        experts = {
            "n": cfg.get("experts", 4),
            "body": N("mlp", width=max(w // 2, 8), depth=d, act="gelu", dropout=p),
        }
        return S(
            {"op": "moe", "experts": experts, "mode": cfg.get("routing", "soft"), "k": 2},
            lin(w, "gelu"),
        )
    if f == "realmlp":  # RealMLP-TD (NeurIPS 2024): PBLD embedding, front scale, NTK layers
        return S(
            N(
                "realmlp",
                width=w,
                depth=d,
                act=cfg.get("act", "selu"),
                p_drop=p,
                emb="pbld",
                smooth_clip=1,
            )
        )
    if f in ("tabm", "tabm_plr"):  # TabM (arXiv:2410.24210): plain, or on PLR(lite) embeddings
        body = N("tabm", k=cfg.get("k", 16), width=w, depth=d, dropout=p,
                 init="normal" if f == "tabm_plr" else "random-signs")  # fmt: skip
        return S(N("plr_embed", d=cfg.get("emb", 16), freq=16, sigma=cfg.get("sigma", 0.01)), body) \
            if f == "tabm_plr" else S(body)  # fmt: skip
    if f == "tabm_mini":  # TabM-mini: every weight shared but one input scaling per member
        return S(N("tabm_mini", k=cfg.get("k", 16), width=w, depth=d, dropout=p))
    if f == "tabm_packed":  # TabM-packed: k independent MLPs (no sharing)
        return S(N("tabm_packed", k=cfg.get("k", 8), width=w, depth=d, dropout=p))
    if f == "fm_mlp":
        return S(
            N("fm_interaction", rank=r, self_interaction=0),
            N("mlp", width=w, depth=d, act="gelu", dropout=p),
        )
    raise ValueError(f"unknown tabular family {f!r}")


# ------------------------------------------------------------------ autoencoders


def code_size(cfg, dims) -> int:
    """Number of elements of the bottleneck code of an autoencoder recipe."""
    h, w = dims[1], dims[2]
    for _ in range(n_levels(min(dims[1:]), 3) - 1):
        h, w = -(-h // 2), -(-w // 2)
    return cfg["latent"] * h * w


def reconstruction(cfg, dims):
    """Encoder backbone, a bottleneck (plain 1x1 convolution, or variational) and a transposed-convolution decoder, no skips."""
    f = cfg["family"]
    stages = encoder_stages(cfg.get("encoder", "vgg"), cfg["width"], cfg["depth"], min(dims[1:]))
    if f == "conv_ae":
        stages.append(S(cba(cfg["latent"], 1, 1, "identity", "none")))
    elif f == "vae":
        stages.append(S(N("vae_bottleneck", latent=cfg["latent"])))
    else:
        raise ValueError(f"unknown autoencoder family {f!r}")
    return {"op": "encdec", "stages": stages, "dec": "deconv", "width": cfg["width"]}


# ------------------------------------------------------------ super-resolution

HSI_SR = ("srcnn", "vdsr", "edsr", "rcan", "sspsr", "fcnn3d", "swinir", "mst", "lowrank", "unfold")


def hsi_sr(cfg, dims):
    """Feature extractors on the low-resolution cube; the `srN` head upsamples (core.Head)."""
    f, w, d = cfg["family"], cfg["width"], cfg["depth"]
    conv = lambda out, k=3, act="relu": cba(out, k, 1, act, "none")
    if f == "srcnn":  # SRCNN (Dong et al., ECCV 2014): 9x9 feature extraction, 1x1 mapping
        return S(conv(w, 9), conv(max(w // 2, 1), 1))
    if f == "vdsr":  # VDSR (Kim et al., CVPR 2016): plain 3x3 stack, global residual in the head
        return S(*[conv(w) for _ in range(d)])
    if f == "unfold":  # unrolled proximal gradient with a learned prox (v2.6.0 hybrid line)
        sc, hid = int(cfg["scale"]), max(w, 8)
        return S(N("sr_unfold_init", scale=sc),
                 *[N("sr_pg_stage", scale=sc, sigma=0.8, ksize=3, hidden=hid) for _ in range(d)],
                 N("sr_unfold_out", scale=sc))  # fmt: skip
    if f == "fcnn3d":  # 3D-FCNN (Mei et al. 2017): 3-D convolutions over (bands, H, W)
        return S(N("sr3d", width=w, depth=d))
    block = {
        "edsr": lambda: N("edsr_block", res_scale=0.1),  # EDSR (Lim et al. 2017)
        "rcan": lambda: N("rcab", reduction=8),  # RCAN (Zhang et al. 2018), one residual group
        "sspsr": lambda: N("ssb", res_scale=0.1, reduction=8),  # SSPSR (Jiang et al. 2020)
        "swinir": lambda: N(
            "swinir_rstb", depth=2, heads=2, window=4, mlp_ratio=2.0, resi_connection="1conv"
        ),
        "mst": lambda: N("spectral_msab", heads=1, blocks=1),  # MST++ (Cai et al. 2022)
        "lowrank": lambda: (
            S(  # CP convolution, then a low-rank spectral correction (v2.6.0 tensor line)
                N("cp_conv", rank=8, k=3),
                N("act", act="relu"),
                N("spectral_subspace", rank=4, residual=1),
            )
        ),
    }
    if f not in block:
        raise ValueError(f"unknown super-resolution family {f!r}")
    # head conv, then the blocks and a conv inside one long skip (EDSR / RCAN / SSPSR trunk)
    return S(
        conv(w, act="identity"), R(S(*[block[f]() for _ in range(d)], conv(w, act="identity")))
    )


# ---------------------------------------------------------- image restoration (v2.21.0)

RESTORATION = ("dncnn", "drunet", "nafnet", "edsr", "rcan", "swinir")  # images
RESTORATION_CUBE = (*RESTORATION, "sspsr", "mst", "lowrank")  # more than 4 bands: spectral ones too


def restoration(cfg, dims):
    """Feature extractors on the degraded image; the `srN` head adds its correction to the input (N = 1:
    denoising and deblurring), so the untrained network returns the degraded image itself. Every family
    is convolutional or works in windows and pads itself, so it takes images of any size."""
    f, w, d = cfg["family"], cfg["width"], cfg["depth"]
    body = {
        # DnCNN (Zhang et al., IEEE TIP 2017); without batch norm, as DeepInverse trains it
        "dncnn": lambda: N("dncnn_block", depth=2 * d + 2, nf=w, norm="none"),
        # DRUNet (Zhang et al., IEEE TPAMI 2021): a 4-scale residual U-Net
        "drunet": lambda: N("drunet_body", nc0=w, nb=d),
        # NAFNet (Chen et al., ECCV 2022): a 3-scale U-Net of activation-free blocks
        "nafnet": lambda: N("nafnet_body", levels=2, blocks=d, middle=d),
    }
    if f in body:
        return S(cba(w, 3, 1, "identity", "none"), body[f]())
    return hsi_sr(cfg, dims)


# ------------------------------------------------- diffusion super-resolution (v2.13.0)

HSI_DIFFUSION = ("sr3_unet", "ddpm_resnet", "dit_sr", "adaln_net")


def hsi_diffusion(cfg, dims):
    """Noise-prediction networks of a conditional diffusion model (dlnet/diffusion.py). The input is
    the packed `[y_t | upsampled cube | gamma]` at the high-resolution size, the output the noise
    estimate (the dense head turns the features into `bands` channels)."""
    f, w, d = cfg["family"], cfg["width"], cfg["depth"]
    e = cfg.get("emb", 2 * w)
    te = N("diff_time_embed", width=w, emb=e, cond=1)
    if f == "sr3_unet":  # SR3 (Saharia et al. 2021): the DDPM U-Net, skips rescaled by 1/sqrt(2)
        return S(te, N("diff_unet", emb=e, levels=cfg.get("levels", 2), blocks=d, groups=8, attn=1))
    if f == "ddpm_resnet":  # DDPM residual blocks at one resolution (no down-sampling)
        return S(te, *[N("diff_resblock", emb=e, groups=8, dropout=0.0) for _ in range(2 * d)])
    if f == "dit_sr":  # DiT (Peebles & Xie 2023): patch tokens, adaLN-Zero blocks
        p = cfg.get("patch", 2)
        return S(te, N("dit_patchify", emb=e, patch=p),
                 *[N("dit_block", emb=e, heads=cfg.get("heads", 2), mlp_ratio=4.0) for _ in range(2 * d)],
                 N("dit_final", emb=e, patch=p))  # fmt: skip
    if f == "adaln_net":  # adaLN-Zero conditioned convolutional / pointwise residual branches
        return S(
            te, *[N("diff_adaln_zero", emb=e, inner=i) for _ in range(d) for i in ("conv", "mlp")]
        )
    raise ValueError(f"unknown diffusion family {f!r}")


# ---------------------------------------------------------------- graphs and ids


def graph(cfg, dims):
    f, w, d, p = cfg["family"], cfg["width"], cfg["depth"], cfg["dropout"]
    layer = {
        "gcn_net": lambda: N("gcn", out=w, act="relu"),
        "gat_net": lambda: N("gat", out=w, heads=2),
        "sage_net": lambda: N("sage", out=w),
        "gin_net": lambda: N("gin", out=w),
    }
    ro = N("graph_readout", mode=cfg.get("readout", "mean"))
    if (
        f == "gps_net"
    ):  # GraphGPS: RWSE, input projection, GPS layers (local GIN + global attention)
        heads = 4 if w % 4 == 0 else 1
        return S(
            N("rwse", k=8),
            N("graph_lin", out=w),
            *[N("gps_layer", heads=heads, dropout=p) for _ in range(d)],
            ro,
        )
    if f == "polynormer_net":  # Polynormer (ICLR 2024): local then global polynomial attention
        return S(
            N("polynormer", hidden=w, heads=1, local_layers=max(d, 1), global_layers=2, dropout=p),
            ro,
        )
    if f == "sgformer_net":  # SGFormer (NeurIPS 2023): simple global attention + GCN branch
        return S(N("sgformer", hidden=w, layers=max(d, 1), heads=1, dropout=p), ro)
    if f == "gatv2_net":  # GATv2 (ICLR 2022): dynamic attention
        heads = 2 if w % 2 == 0 else 1
        return S(*[N("gatv2", out=w, heads=heads, act="elu") for _ in range(d)], ro)
    if f == "gcnii_net":  # GCNII (ICML 2020): deep GCN with initial residual and identity mapping
        return S(N("gcnii", hidden=w, layers=4 * d, alpha=0.1, theta=0.5, dropout=p), ro)
    if f == "appnp_net":  # APPNP (ICLR 2019): predict, then personalised-PageRank propagation
        return S(N("appnp", hidden=w, out=w, k=5 * d, alpha=0.1, dropout=p), ro)
    if f == "sgc_net":  # SGC (ICML 2019): K-step propagation, one linear layer
        return S(N("sgc", out=w, k=d), ro)
    if f == "graph_mlp":  # no message passing: the flattened features and adjacency
        return S(N("flatten"), N("mlp", width=w, depth=d, act="gelu", dropout=p))
    if f not in layer:
        raise ValueError(f"unknown graph family {f!r}")
    return S(*[layer[f]() for _ in range(d)], N("graph_readout", mode=cfg.get("readout", "mean")))


def recsys(cfg, dims):
    f, w, d, p = cfg["family"], cfg["width"], cfg["depth"], cfg["dropout"]
    emb = N("embed_fields", dim=w)
    if f == "mf":
        return S(emb, N("gmf"))
    if f == "ncf":
        return S(emb, N("flatten"), N("mlp", width=2 * w, depth=d, act="relu", dropout=p))
    if f == "fm":
        return S(emb, N("pair_dots", self_interaction=0))
    if f == "dlrm":
        both = {
            "op": "par",
            "branches": [N("flatten"), N("pair_dots", self_interaction=0)],
            "merge": "concat",
        }
        return S(emb, both, N("mlp", width=2 * w, depth=d, act="relu", dropout=p))
    if f == "finalmlp":  # FinalMLP (AAAI 2023): two gated MLP streams, bilinear aggregation
        return S(emb, N("finalmlp", hidden=4 * w, depth=d + 1, heads=1, out=16, dropout=p))
    if f == "dcnv3":  # DCNv3 / FCN: exponential + linear cross networks
        return S(emb, N("dcnv3", exp_layers=d + 1, lin_layers=d + 1, dropout=p))
    if f == "wukong":  # WuKong (ICML 2024): stacked FM blocks + linear compression, then an MLP
        return S(emb, N("wukong", layers=d + 1, lcb=16, fmb=16, rank_k=8, dropout=p), N("flatten"),
                 N("mlp", width=2 * w, depth=2, act="relu", dropout=p))  # fmt: skip
    if f == "xdeepfm":  # xDeepFM (KDD 2018): CIN next to a plain MLP
        both = {
            "op": "par",
            "branches": [N("cin", units=2 * w, layers=d + 1),
                         S(N("flatten"), N("mlp", width=2 * w, depth=d, act="relu", dropout=p))],
            "merge": "concat",
        }  # fmt: skip
        return S(emb, both)
    if f == "autoint":  # AutoInt (CIKM 2019): stacked interacting (self-attention) layers
        heads = 2 if w % 2 == 0 else 1
        return S(emb, *[N("autoint_attn", out=w, heads=heads, dropout=p, use_scale=1, layer_norm=0) for _ in range(d + 1)],
                 N("flatten"))  # fmt: skip
    if f == "fibinet":  # FiBiNET (RecSys 2019): bilinear pairs of the raw and the SENET embeddings

        def pair(*pre):
            return S(*pre, N("bilinear_fields", bilinear_type="field_interaction"), N("flatten"))

        both = {
            "op": "par",
            "branches": [pair(), pair(N("senet_fields", reduction=3, act="relu"))],
            "merge": "concat",
        }
        return S(emb, both, N("mlp", width=2 * w, depth=d, act="relu", dropout=p))
    raise ValueError(f"unknown recsys family {f!r}")


# ------------------------------------------------------------------------ dispatch

# ------------------------------------------------------------ HSI-MSI fusion

HSI_FUSION = ("fusion_concat", "fusion_gated", "fusion_attn", "fusion_inject", "fusion_hybrid")


def hsi_fusion(cfg, dims):
    """Fusion stages on the packed state [upsampled HSI | MSI] (ops_hsisr_fusion); the `fuse` head
    reads the HSI part back. `cfg["msi"]` is the number of MSI channels, the bands are the rest."""
    f, w, d, m = cfg["family"], cfg["width"], cfg["depth"], int(cfg["msi"])
    stage = {
        "fusion_concat": lambda: [N("fuse_concat", msi=m)],
        "fusion_gated": lambda: [N("fuse_gated", msi=m)],
        "fusion_attn": lambda: [N("fuse_cross_attn", msi=m, heads=2, dim=2 * max(w // 2, 1))],
        "fusion_inject": lambda: [N("fuse_concat", msi=m), N("fuse_inject", msi=m)],
        "fusion_hybrid": lambda: [
            N("fuse_gated", msi=m),
            N("fuse_cross_attn", msi=m, heads=2, dim=2 * max(w // 2, 1)),
            N("fuse_inject", msi=m),
        ],
    }
    return S(
        *[n for _ in range(d) for n in stage[f]()], N("fusion_out", msi=m)
    )  # `complete` checked f


DOMAINS = {
    "tabular": (TABULAR, tabular, "vec", "cls"),
    "image": (IMAGE, image, "map", "cls"),
    "segmentation": (SEGMENTATION, segmentation, "map", "dense"),
    "timeseries": (TIMESERIES, timeseries, "ser", "cls"),
    "volume": (VOLUME, volume, "vol", "cls"),
    "text": (TEXT, text, "ids", "cls"),
    "pointset": (POINTSET, pointset, "seq", "cls"),
    "hsi": (HSI, hsi, "map", "cls"),
    "graph": (GRAPH, graph, "graph", "cls"),
    "recsys": (RECSYS, recsys, "ids", "cls"),
    "reconstruction": (RECONSTRUCTION, reconstruction, "map", "dense"),
    "hsi_sr": (HSI_SR, hsi_sr, "map", "sr"),
    "restoration": (RESTORATION_CUBE, restoration, "map", "sr"),
    "hsi_fusion": (HSI_FUSION, hsi_fusion, "map", "fuse"),
    "hsi_diffusion": (HSI_DIFFUSION, hsi_diffusion, "map", "dense"),
}


def complete(cfg: dict, domain: str, dims, out_dim: int, task: str | None = None) -> dict:
    """Add `spec`, `input`, `head`, `out_dim` to a family config (in place) and return it; an
    ensemble (TabM) also gets `task`, which decides how its members are combined (`core.Head`).

    Raises ValueError when the family does not fit the input.
    """
    fams, recipe, kind, head = DOMAINS[domain]
    if cfg["family"] not in fams:
        raise ValueError(f"unknown {domain} family {cfg['family']!r}")
    cfg["spec"] = recipe(cfg, tuple(dims))
    if cfg["family"] in ENSEMBLE_FAMILIES:
        head = "ensemble"
        if task:
            cfg["task"] = task
    if head == "sr":  # super-resolution: the head upsamples by the configured factor
        head = f"sr{int(cfg['scale'])}"
    cfg.update(input={"kind": kind, "dims": list(dims)}, head=head, out_dim=out_dim)
    return cfg


def count_params(cfg: dict) -> int:
    """Parameters of the whole model (head included) from the meta device: no memory. Candidates that
    differ in the training settings only are one network: it is built once."""
    keys = ("spec", "input", "head", "out_dim", "task", "dropout")
    return _count_params(json.dumps({k: cfg[k] for k in keys if k in cfg}))


@functools.lru_cache(maxsize=4096)
def _count_params(network: str) -> int:
    cfg = json.loads(network)
    try:
        with torch.device("meta"):
            return sum(p.numel() for p in core.build_model(cfg).parameters())
    except (RuntimeError, NotImplementedError, TypeError):
        return sum(p.numel() for p in core.build_model(cfg).parameters())


def build(cfg: dict, domain: str, dims, out_dim: int):
    """The model of a family config (does not modify `cfg`)."""
    return core.build_model(complete(dict(cfg), domain, dims, out_dim))


def tabular_model(cfg: dict, in_dim: int, out_dim: int):
    """`build_model(cfg, in_dim, out_dim)` for a tabular family config (used by tests and scripts)."""
    return build(cfg, "tabular", (in_dim,), out_dim)
