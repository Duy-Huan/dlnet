"""Recipes of the image, segmentation and time-series families.

Split out of families.py; the names stay importable from there.
"""

from __future__ import annotations

import math

from .families_common import (
    BACKBONES,
    SEGMENTATION,
    TB,
    cba,
    rep,
)
from .presets import N, S

# -------------------------------------------------------------------- image / series


def _attn(kind, ch):
    if kind in (None, "none"):
        return []
    if kind == "se":
        return [N("se", ratio=0.25)]
    if kind == "self":
        return [N("self_attn", heads=4 if ch and ch % 4 == 0 else 1)]
    raise ValueError(f"unknown attention {kind!r}")


def n_levels(size, cap):
    """Resolution levels so that the deepest map is at least 2 pixels wide."""
    return max(1, min(cap, int(math.log2(max(size, 2)))))


def encoder_stages(kind, width, depth, size, attention="none", cap=3):
    """List of stage specs of a backbone; stage s has stride 2 relative to s - 1 (stage 0 includes the stem)."""
    if kind not in BACKBONES:
        raise ValueError(f"unknown backbone {kind!r}; use one of {BACKBONES}")
    stages = []
    for s in range(n_levels(size, cap)):
        o, down = width * 2**s, s > 0
        if kind == "lenet":
            body = ([N("pool", mode="max", k=2, s=2)] if down else []) + [
                cba(o, 5, 1, "tanh", "none") for _ in range(depth)
            ]
        elif kind == "allconv":
            body = [cba(o, 3, 2 if down else 1)] + [cba(o) for _ in range(depth - 1)]
        elif kind == "vgg":
            body = ([N("pool", mode="max", k=2, s=2)] if down else []) + [
                cba(o) for _ in range(depth)
            ]
        elif kind == "resnet":
            body = [
                N("basic_block", out=o, s=2 if (down and b == 0) else 1, act="relu", norm="batch")
                for b in range(depth)
            ]
        elif kind == "densenet":
            c0 = max(o // 2, 4)
            growth = max((o - c0) // depth, 2)
            body = (
                [cba(c0, 1)]
                + ([N("pool", mode="avg", k=2, s=2)] if down else [])
                + [N("dense_block", layers=depth, growth=growth, bn_size=2, dropout=0.0)]
            )
        else:
            body = [
                N(
                    "mbconv",
                    out=o,
                    expand=4,
                    k=3,
                    s=2 if (down and b == 0) else 1,
                    se=0,
                    act="relu6",
                )
                for b in range(depth)
            ]
        att = _attn(attention, None if kind == "densenet" else o)
        if s == 0:
            body = [cba(width)] + body  # stem
        stages.append(S(*body, *att))
    return stages


MODERN_STAGES = {
    # InceptionNeXt (CVPR 2024), FocalNet (NeurIPS 2022), PVT v2 (spatial-reduction attention)
    "inceptionnext": lambda c, s: N(
        "inception_next_block",
        band=11 if s >= 12 else 7,
        branch_ratio=0.125 if c >= 8 else 0.25,
        mlp_ratio=4.0,
    ),
    "focalnet": lambda c, s: N("focal_block", focal_window=3, focal_level=2, mlp_ratio=4.0),
    "pvt": lambda c, s: N(
        "pvt_block", heads=2 if c % 2 == 0 else 1, sr_ratio=2 if s >= 8 else 1, mlp_ratio=4.0
    ),
}


def image(cfg, dims):
    f, w, d, p = cfg["family"], cfg["width"], cfg["depth"], cfg["dropout"]
    size = min(dims[1:])
    if f == "cnn":
        body, s, ww = [], size, w
        for i in range(d):
            body += [cba(ww), cba(ww)]
            if s >= 8 and i < d - 1:
                body.append(N("pool", mode="max", k=2, s=2))
                s //= 2
                ww *= 2
        return S(*body)
    if f == "resnet" and "encoder" not in cfg and cfg.get("attention") is None:
        s, body = size, [cba(w)]
        for stage in range(3):
            o, down = w * 2**stage, stage > 0 and s >= 8
            body += [
                N("basic_block", out=o, s=2 if (down and b == 0) else 1, act="relu", norm="batch")
                for b in range(d)
            ]
            s = s // 2 if down else s
        return S(*body)
    if f == "vit":
        return S(
            N("patchify", dim=w, patch=cfg["patch"]),
            N("cls_token"),
            N("pos", mode="learned"),
            rep(d, TB(4, 2, p)),
            N("seq_pool", mode="cls"),
            N("norm", norm="layer"),
        )
    if f == "mambavision":  # MambaVision (CVPR 2025): Mamba mixer blocks, then attention blocks
        half = max(1, d // 2)
        return S(N("patchify", dim=w, patch=cfg["patch"]), N("pos", mode="learned"),
                 rep(half, N("mambavision_block", mlp_ratio=4)), rep(max(1, d - half), TB(4, 4, p)),
                 N("seq_pool", mode="mean"), N("norm", norm="layer"))  # fmt: skip
    if f == "mamba3_vision":  # v2.1: Mamba-3 blocks over patch tokens (as MambaVision / Vim)
        return S(N("patchify", dim=w, patch=cfg["patch"]), N("pos", mode="learned"),
                 rep(d, N("mamba3_block", d_state=16, headdim=16)), N("seq_pool", mode="mean"),
                 N("norm", norm="layer"))  # fmt: skip
    if f == "kat":  # Kolmogorov-Arnold Transformer (ICLR 2025): ViT with GR-KAN instead of the MLP
        return S(N("patchify", dim=w, patch=cfg["patch"]), N("cls_token"), N("pos", mode="learned"),
                 rep(d, N("kat_block", heads=4, ratio=4, groups=8)), N("seq_pool", mode="cls"),
                 N("norm", norm="layer"))  # fmt: skip
    if f in MODERN_STAGES:  # v1.4: stem, then stages of one modern block, strided 3x3 between them
        s, ww, body = size, w, [cba(w)]
        for stage in range(3):
            body += [MODERN_STAGES[f](ww, s) for _ in range(d)]
            if stage < 2 and s >= 8:
                ww, s = ww * 2, s // 2
                body.append(cba(ww, 3, 2))
        return S(*body)
    if f in BACKBONES:
        return S(*encoder_stages(f, w, d, size, cfg.get("attention", "none")))
    raise ValueError(f"unknown image family {f!r}")


def segmentation(cfg, dims):
    f = cfg["family"]
    dec = {"deconvnet": "deconv"}.get(f, f)
    if dec not in SEGMENTATION and dec != "deconv":
        raise ValueError(f"unknown segmentation family {f!r}")
    stages = encoder_stages(
        cfg.get("encoder", "resnet"),
        cfg["width"],
        cfg["depth"],
        min(dims[1:]),
        cfg.get("attention", "none"),
    )
    spec = {"op": "encdec", "stages": stages, "dec": dec, "width": cfg["width"]}
    if dec in ("unet", "unetpp") and cfg.get("dec_attention", "none") != "none":
        spec["attention"] = cfg["dec_attention"]
    return spec


V21_SEQ = {
    "rwkv7": N("rwkv7_block", heads=4, ratio=4),  # RWKV-7 (2025)
    "kimi_linear": None,  # KDA + MLA hybrid (Kimi Linear, 2025)
    "fox": N("fox_block", heads=4, ratio=2, output_gate=1),  # Forgetting Transformer (ICLR 2025)
    "mamba3": N("mamba3_block", d_state=16, headdim=16),  # Mamba-3 (2025)
}


def volume(cfg, dims):
    """3D images (kind `vol`): the 2D `cnn` and `resnet` recipes with 3D convolutions (the ops take
    the spatial dimensionality from the kind). Paper axis: depth of the convolutional encoder."""
    f, w, d = cfg["family"], cfg["width"], cfg["depth"]
    size = min(dims[1:])
    if f == "cnn3d":
        body, s, ww = [], size, w
        for i in range(d):
            body += [cba(ww), cba(ww)]
            if s >= 8 and i < d - 1:
                body.append(N("pool", mode="max", k=2, s=2))
                s //= 2
                ww *= 2
        return S(*body)
    if f == "resnet3d":
        s, body = size, [cba(w)]
        for stage in range(min(d + 1, 3)):
            down = stage > 0 and s >= 8
            body.append(
                N("basic_block", out=w * 2**stage, s=2 if down else 1, act="relu", norm="batch")
            )
            s = s // 2 if down else s
        return S(*body)
    raise ValueError(f"unknown volume family {f!r}")


def timeseries(cfg, dims):
    f, w, d, p = cfg["family"], cfg["width"], cfg["depth"], cfg["dropout"]
    if f == "tcn":
        return S(
            *[
                N(
                    "conv1d_resid",
                    out=w,
                    k=cfg.get("kernel", 3),
                    dilation=2**i,
                    norm=1,
                    act="relu",
                    dropout=p,
                )
                for i in range(d)
            ]
        )
    if f == "gru":
        return S(N("tokens"), N("rnn", cell="gru", hidden=w, layers=d, bidir=1, dropout=p))
    if f in (
        "xlstm",
        "gated_deltanet",
    ):  # mLSTM (xLSTM, NeurIPS 2024) / Gated DeltaNet (ICLR 2025) over time
        blk = (
            N("mlstm_block", heads=4, proj_factor=2.0)
            if f == "xlstm"
            else N("gated_deltanet_block", heads=4, ratio=2)
        )
        return S(cba(w, 1, 1, "identity", "none"), N("tokens"), rep(d, blk))
    if f in V21_SEQ:  # v2.1 mixers over time (ops_v21.py)
        if (
            f == "kimi_linear"
        ):  # Kimi Linear: KDA blocks, then one MLA block (3:1 hybrid at depth 3)
            blocks = [rep(d, N("kda_block", heads=4, ratio=2)), N("mla_block", heads=4, ratio=2)]
        else:
            blocks = [rep(d, V21_SEQ[f])]
        return S(cba(w, 1, 1, "identity", "none"), N("tokens"), *blocks)
    if f == "ts_transformer":
        return S(
            cba(w, 1, 1, "identity", "none"),
            N("tokens"),
            N("pos", mode="sine"),
            rep(d, TB(4, 2, p)),
        )
    if f == "patchtst":  # PatchTST (arXiv:2211.14730)
        return S(N("patchtst", d=w, layers=d, heads=4, patch=cfg.get("patch", 8), dropout=p))
    if f == "timemixer":  # TimeMixer (ICLR 2024): decomposable multi-scale mixing
        return S(
            N(
                "timemixer",
                d_model=w,
                e_layers=d,
                down_layers=cfg.get("down", 1),
                moving_avg=cfg.get("moving_avg", 25),
                dropout=p,
            )
        )
    if (
        f == "timexer"
    ):  # TimeXer (NeurIPS 2024): patch tokens + global token + variate cross-attention
        return S(
            N("timexer", patch_len=cfg.get("patch", 8), d_model=w, heads=4, e_layers=d, dropout=p)
        )
    if f == "itransformer":  # iTransformer (arXiv:2310.06625)
        return S(N("itransformer", d=w, layers=d, heads=4, dropout=p))
    if f == "dlinear":  # DLinear (AAAI 2023): trend + seasonal linear maps; width and depth unused
        k = cfg.get("moving_avg", 25)
        return S(N("dlinear", moving_avg=k, individual=cfg.get("individual", 0)))
    if f == "tsmixer":  # TSMixer (TMLR 2023): MLPs over time and over the channels
        return S(*[N("tsmixer_block", d_model=w, dropout=p) for _ in range(d)])
    raise ValueError(f"unknown time-series family {f!r}")


def text(cfg, dims):
    """Token ids: a shared embedding table + positions, then a bag of tokens (fastText-like), a
    TextCNN (Kim 2014), a bidirectional GRU or a transformer encoder. Paper axis: how the
    sequence of tokens is aggregated into one vector."""
    f, w, d, p = cfg["family"], cfg["width"], cfg["depth"], cfg["dropout"]
    emb = N("embed_tokens", dim=w)
    if f == "bag":
        return S(emb, N("seq_pool", mode="mean"), N("mlp", width=w, depth=d, act="gelu", dropout=p))
    if f == "text_cnn":
        return S(emb, N("seq_to_ser"), N("textcnn", filters=w, ks=[3, 4, 5], dropout=p))
    if f == "text_gru":
        return S(emb, N("rnn", cell="gru", hidden=w, layers=d, bidir=1, dropout=p))
    if f == "text_transformer":
        return S(emb, rep(d, TB(4 if w % 4 == 0 else 1, 2, p)))
    raise ValueError(f"unknown text family {f!r}")


def pointset(cfg, dims):
    """Unordered sets of points (kind `seq`, no positions): a shared per-point network then a
    symmetric pooling (Deep Sets, Zaheer et al. 2017: mean; PointNet, Qi et al. 2017: max, without
    the input transform) or Set Transformer blocks (Lee et al. 2019: ISAB then pooling by
    multihead attention). Paper axis: permutation invariance of the aggregation."""
    f, w, d, p = cfg["family"], cfg["width"], cfg["depth"], cfg["dropout"]
    heads = 4 if w % 4 == 0 else 1
    per_point = [N("linear_act", out=w, act="gelu") for _ in range(d)]
    if f == "deepsets":
        return S(
            *per_point,
            N("seq_pool", mode="mean"),
            N("mlp", width=w, depth=1, act="gelu", dropout=p),
        )
    if f == "pointnet":
        return S(
            *per_point, N("seq_pool", mode="max"), N("mlp", width=w, depth=1, act="gelu", dropout=p)
        )
    if f == "set_transformer":
        return S(
            N("linear_act", out=w, act="identity"),
            *[N("isab", out=w, heads=heads, num_inds=8, ln=1) for _ in range(d)],
            N("pma", heads=heads, num_seeds=1, ln=1),
        )
    raise ValueError(f"unknown pointset family {f!r}")
