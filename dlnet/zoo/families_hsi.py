"""Recipes of the HSI families: spectral / spatial / joint branches and the composed family.

Split out of families.py; the names stay importable from there.
"""

from __future__ import annotations

from .families_common import (
    FUSIONS,
    HSI_PRESETS,
    HSI_SPATIAL,
    HSI_SPECTRAL,
    TB,
    cba,
    rep,
)
from .presets import N, R, S

# ------------------------------------------------------------------------------ HSI


def _spectral(name, w, d, p, bands):
    if name == "cnn1d":
        body = []
        for i in range(d):
            body.append(cba(w * min(2**i, 4), 5))
            if i < d - 1:
                body.append(N("pool", mode="max", k=2, s=2))
        return S(N("center_spectrum"), *body, N("gap", mode="avg"))
    if name == "transformer":
        if w % 4:
            raise ValueError("transformer width must be divisible by the 4 heads")
        return S(N("center_spectrum"), N("tokens"), N("linear_act", out=w, act="identity"), N("cls_token"), N("pos", mode="learned"),
                 rep(d, TB(4, 2, p)), N("seq_pool", mode="cls"), N("norm", norm="layer"))  # fmt: skip
    raise ValueError(f"unknown spectral block {name!r}")


def _spatial(name, w, d, patch):
    if name == "conv":
        block = lambda: cba(w)
    elif name == "res":
        block = lambda: R(S(cba(w), cba(w, act="identity")))
    elif name == "dwsep":
        block = lambda: N("dw_sep", out=w, k=3, s=1, act="relu")
    elif name == "convnext":
        block = lambda: N("convnext_block", k=7 if patch >= 7 else 3, ratio=4, layer_scale=1e-6)
    elif name == "tucker":
        block = lambda: N("tucker_conv", out=0, ratio=0.5, k=3)
    elif name == "gfnet":  # GFNet: global filter in the 2-D Fourier domain of the patch
        block = lambda: N("gfnet_block", mlp_ratio=4, dropout=0.0)
    elif name == "fno":  # FNO layer: lowest frequencies mixed across channels
        block = lambda: N("fno_block", modes=4)
    elif name == "afno":  # AFNO: block-diagonal complex MLP on every frequency
        block = lambda: N("afno_block", num_blocks=8 if w % 8 == 0 else 1, mlp_ratio=4,
                          double_skip=0, dropout=0.0)  # fmt: skip
    elif name == "ffc":  # FFC: local 3x3 conv branch + global Fourier branch
        lfu = int(patch % 2 == 0 and (int(w * 0.5) // 2) % 4 == 0)
        block = lambda: N("ffc_block", ratio=0.5, lfu=lfu)
    elif name == "fca":  # FcaNet basic block: conv-conv, DCT channel attention, residual, ReLU
        att = N("fca", reduction=16 if w >= 32 else 4, method="top16" if w % 16 == 0 else "top1")
        block = lambda: S(R(S(cba(w), cba(w, act="identity"), att)), N("act", act="relu"))
    else:
        raise ValueError(f"unknown spatial block {name!r}")
    return S(cba(w), *[block() for _ in range(d)], N("gap", mode="avg"))


def _res3d(w, k):
    return S(R(S(cba(w, k), cba(w, k, act="identity"))), N("act", act="relu"))


def _joint(name, w, d, bands):
    if name == "conv3d":
        body = []
        for i in range(d):
            body.append(cba(w, 3))
            if i < d - 1:
                body.append(N("pool", mode="max", k=[2, 1, 1], s=[2, 1, 1]))
        return S(N("to_vol"), *body, N("pool_flatten", size=[2, 3, 3]))
    if name == "ssrn":
        if bands < 7:
            raise ValueError("ssrn needs at least 7 spectral components")
        left = (bands - 7) // 2 + 1
        return S(N("to_vol"), cba(w, [7, 1, 1], [2, 1, 1], pad="valid"), rep(d, _res3d(w, [7, 1, 1])), cba(w, [left, 1, 1], 1, pad="valid"),
                 rep(d, _res3d(w, [1, 3, 3])), N("gap", mode="avg"))  # fmt: skip
    raise ValueError(f"unknown joint block {name!r}")


def hsi(cfg, dims):
    f, w, d, p = cfg["family"], cfg["width"], cfg.get("depth", 3), cfg["dropout"]
    bands, patch = dims[0], dims[1]
    if f == "cnn1d":
        return _spectral("cnn1d", w, d, p, bands)
    if f == "cnn2d":
        return S(*[cba(w) for _ in range(d)], N("pool_flatten", size=3))
    if f == "tucker_cnn2d":
        return S(
            cba(w),
            *[N("tucker_conv", out=w, ratio=cfg["rank_ratio"], k=3) for _ in range(d - 1)],
            N("pool_flatten", size=3),
        )
    if f == "cnn3d":
        return _joint("conv3d", w, d, bands)
    if f in (
        "mambahsi",
        "mambahsi_plus",
    ):  # 1x1 embedding, GN, SiLU; blocks with 2x2 pooling between
        blk = N(f + "_block", token_num=4, group_num=4 if f == "mambahsi" else 2)
        body, side = [], patch
        for i in range(d):
            body.append(blk)
            if i < d - 1 and side >= 4:
                body.append(N("pool", mode="avg", k=2, s=2))
                side //= 2
        return S(cba(w, 1, act="swish", norm="group"), *body, N("gap", mode="avg"))
    if f == "ssftt":  # SSFTT (TGRS 2022): 3-D/2-D conv, Gaussian tokenizer, transformer
        return S(N("ssftt", tokens=4, dim=64, heads=8, depth=1))
    if f == "fahm":  # FAHM (2025): frequency-domain embedding + RoPE + Mamba, 3 stages
        return S(N("fahm", size=cfg.get("size", "small"), groups=2))
    if (
        f == "vmamba"
    ):  # VMamba (arXiv:2401.10166): conv stem, VSS blocks (SS2D cross-scan), 2x2 pooling between
        body, side = [], patch
        for i in range(d):
            body.append(
                N(
                    "vss_block",
                    d_state=cfg.get("d_state", 16),
                    ssm_ratio=2.0,
                    mlp_ratio=cfg.get("mlp_ratio", 4.0),
                )
            )
            if i < d - 1 and side >= 4:
                body.append(N("pool", mode="avg", k=2, s=2))
                side //= 2
        return S(cba(w), *body, N("gap", mode="avg"))
    if (
        f == "vim_hsi"
    ):  # Vision Mamba (arXiv:2401.09417) over the band sequence: group tokens, bidirectional scan
        return S(N("gse_embed", dim=w, group=cfg.get("group", 3)), N("pos", mode="learned"),
                 rep(d, N("vim_block", d_state=16, d_conv=4, expand=2, divide_out=1)),
                 N("seq_pool", mode="mean"), N("norm", norm="layer"))  # fmt: skip
    if (
        f == "spectralformer"
    ):  # SpectralFormer (TGRS 2022): group-wise spectral embedding + cross-layer fusion
        return S(N("gse_embed", dim=w, group=cfg.get("group", 3)), N("cls_token"), N("pos", mode="learned"),
                 N("caf_encoder", depth=d, heads=4, mlp_dim=cfg.get("mlp_dim", 8), dropout=p, caf=cfg.get("caf", 1)),
                 N("seq_pool", mode="cls"), N("norm", norm="layer"))  # fmt: skip
    if (
        f == "spectral_moe"
    ):  # band-token transformer whose feed-forward layers are sparse mixtures of experts
        if w % 4:
            raise ValueError("spectral_moe width must be divisible by the 4 heads")
        moe = N("moe_ffn", experts=cfg.get("experts", 4), k=cfg.get("top_k", 2), mlp_ratio=2,
                routing=cfg.get("routing", "switch"), aux_weight=cfg.get("aux_weight", 0.01), capacity=1.25)  # fmt: skip
        return S(N("gse_embed", dim=w, group=1), N("cls_token"), N("pos", mode="learned"),
                 rep(d, S(N("attn_seq", heads=4, dropout=p, causal=0), moe)),
                 N("seq_pool", mode="cls"), N("norm", norm="layer"))  # fmt: skip
    if f == "spec_fft2d":  # each pixel's spectrum -> its Fourier coefficients, then a ResNet
        return S(N("spectral_rfft"), _spatial("res", w, d, patch))
    if f == "fourier_ss":  # spectral-axis Fourier filter, then spatial GFNet blocks
        return S(N("spectral_gf"), _spatial("gfnet", w, d, patch))
    if f == "hybridsn":
        if patch < 7 or bands < 13:
            raise ValueError("hybridsn needs patch >= 7 and >= 13 spectral components")
        pad = "same" if patch - 6 < 3 else "valid"
        return S(N("to_vol"), cba(w, [7, 3, 3], 1, pad="valid"), cba(2 * w, [5, 3, 3], 1, pad="valid"), cba(4 * w, [3, 3, 3], 1, pad="valid"),
                 N("vol_to_map"), cba(64, 3, 1, pad=pad), N("flatten"), N("linear_act", out=256, act="relu"), N("dropout", p=p),
                 N("linear_act", out=128, act="relu"), N("dropout", p=p))  # fmt: skip
    cfg = {**cfg, **HSI_PRESETS.get(f, {})}
    spectral, spatial, joint = (
        cfg.get("spectral") or "none",
        cfg.get("spatial") or "none",
        cfg.get("joint") or "none",
    )
    fusion = cfg.get("fusion") or "none"
    used = [
        k
        for k, v in (("spectral", spectral), ("spatial", spatial), ("joint", joint))
        if v != "none"
    ]
    if not used:
        raise ValueError("a composed model needs at least one encoder")
    if "joint" in used and len(used) > 1:
        raise ValueError("a joint encoder cannot be combined with spectral/spatial branches")
    if (len(used) == 2) != (fusion != "none"):
        raise ValueError("fusion is required for exactly two branches and forbidden otherwise")
    if fusion != "none" and fusion not in FUSIONS:
        raise ValueError(f"unknown fusion {fusion!r}")
    if joint != "none":
        return _joint(joint, w, d, bands)
    branches = []
    if spectral != "none":
        branches.append(_spectral(spectral, w, d, p, bands))
    if spatial != "none":
        branches.append(_spatial(spatial, w, d, patch))
    if len(branches) == 1:
        return branches[0]
    merge = (
        {"op": "par", "branches": branches, "merge": "concat"}
        if fusion == "concat"
        else {"op": "par", "branches": branches, "merge": "gated", "width": w}
    )
    return S(merge)


def sample_composed(rng) -> dict:
    """Block choice of one grammar-composed HSI model (always type-correct)."""
    pick = lambda xs: xs[int(rng.integers(len(xs)))]
    return {
        "spectral": pick(HSI_SPECTRAL),
        "spatial": pick(HSI_SPATIAL),
        "joint": "none",
        "fusion": pick(FUSIONS),
    }
