"""Names and shared spec helpers of the model families: the family lists per domain, the HSI preset table, TB / rep / cba.

Split out of families.py; the names stay importable from there.
"""

from __future__ import annotations

from .presets import N

TABULAR = (
    "mlp",
    "resmlp",
    "tt_resmlp",
    "tr_resmlp",
    "lowrank_mlp",
    "ft_transformer",
    "moe_mlp",
    "fm_mlp",
    "tabm",
    "tabm_plr",
    "tabm_mini",
    "tabm_packed",
    "realmlp",
    "tide_mlp",
)
ENSEMBLE_FAMILIES = (
    "tabm",
    "tabm_plr",
    "tabm_mini",
    "tabm_packed",
)  # one output layer and one loss per member (head "ensemble")
IMAGE = (
    "cnn",
    "resnet",
    "vit",
    "lenet",
    "allconv",
    "vgg",
    "densenet",
    "mobilenetv2",
    "mambavision",
    "kat",
    "inceptionnext",
    "focalnet",
    "pvt",
    "mamba3_vision",
)
SEGMENTATION = (
    "fcn", "unet", "deconvnet", "unetpp", "fpn", "deeplabv3", "deeplabv3plus", "pspnet", "linknet",
    "upernet", "segformer",
)  # fmt: skip
VOLUME = ("cnn3d", "resnet3d")  # 3D images (kind `vol`)
POINTSET = ("deepsets", "pointnet", "set_transformer")  # unordered sets of points (kind `seq`)
TEXT = ("bag", "text_cnn", "text_gru", "text_transformer")  # token ids (kind `ids`, a shared table)
TIMESERIES = (
    "tcn",
    "gru",
    "ts_transformer",
    "patchtst",
    "itransformer",
    "timemixer",
    "timexer",
    "xlstm",
    "gated_deltanet",
    "dlinear",
    "tsmixer",
    "rwkv7",
    "kimi_linear",
    "fox",
    "mamba3",
)
HSI = (
    "cnn1d",
    "cnn2d",
    "tucker_cnn2d",
    "cnn3d",
    "hybridsn",
    "resnet2d",
    "dwsep2d",
    "convnext2d",
    "spec_transformer",
    "ssrn",
    "gfnet2d",
    "fno2d",
    "afno2d",
    "ffc2d",
    "fcanet2d",
    "spec_fft2d",
    "fourier_ss",
    "mambahsi",
    "mambahsi_plus",
    "ssftt",
    "fahm",
    "composed",
    # v2.12.0, after "composed": the random draws of every earlier family keep their order
    "vmamba",
    "vim_hsi",
    "spectralformer",
    "spectral_moe",
)
HSI_PRESETS = {
    "resnet2d": {"spatial": "res"}, "dwsep2d": {"spatial": "dwsep"}, "convnext2d": {"spatial": "convnext"},
    "spec_transformer": {"spectral": "transformer"}, "ssrn": {"joint": "ssrn"},
    # frequency domain (dlnet/zoo/ops_freq.py)
    "gfnet2d": {"spatial": "gfnet"}, "fno2d": {"spatial": "fno"}, "afno2d": {"spatial": "afno"},
    "ffc2d": {"spatial": "ffc"}, "fcanet2d": {"spatial": "fca"},
}  # fmt: skip
HSI_SPECTRAL = ("cnn1d", "transformer")
HSI_SPATIAL = ("conv", "res", "dwsep", "convnext", "tucker", "gfnet", "fno", "afno", "ffc", "fca")
FUSIONS = ("concat", "gated")
GRAPH = (
    "gcn_net",
    "gat_net",
    "sage_net",
    "gin_net",
    "graph_mlp",
    "gps_net",
    "polynormer_net",
    "sgformer_net",
    "gatv2_net",
    "gcnii_net",
    "appnp_net",
    "sgc_net",
)
RECSYS = ("mf", "ncf", "fm", "dlrm", "finalmlp", "dcnv3", "wukong", "xdeepfm", "autoint", "fibinet")
RECONSTRUCTION = ("conv_ae", "vae")
BACKBONES = ("lenet", "allconv", "vgg", "resnet", "densenet", "mobilenetv2")


def TB(heads, ratio, p):
    return N(
        "transformer_block",
        heads=heads,
        ratio=ratio,
        out=0,
        dropout=p,
        causal=0,
        bias=0,
        cortex_skip=0,
    )


def rep(n, body, **kw):
    return {"op": "rep", "n": int(n), "body": body, **kw}


def cba(out, k=3, s=1, act="relu", norm="batch", **kw):
    return N("conv_bn_act", out=out, k=k, s=s, act=act, norm=norm, **kw)
