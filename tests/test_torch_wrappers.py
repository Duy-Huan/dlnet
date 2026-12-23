"""The ops that only wrap one torch layer or function are compared with that torch call.

`THIRD_PARTY.md` section "Torch wrappers" lists them; their status in `crosscheck.json` is
`wraps torch`, never `cross-checked` (a wrapper is not a published block). Per op, one or more
instances: the op and an independently written torch call get the same input and the same weights
(the reference layer loads the op's `state_dict` with `strict=True`, so the parameter names and
shapes are compared too); the outputs and the gradients (of the input and of every parameter) must
be equal. The reference never calls the op's own helpers: it is written here from torch.nn,
torch.nn.functional and torch.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

pytest.importorskip("torch")

import torch
import torch.nn.functional as F
from torch import nn

from dlnet.toolbox import crosscheck
from dlnet.zoo import core

ROOT = Path(__file__).resolve().parent.parent
TEXT = (ROOT / "THIRD_PARTY.md").read_text(encoding="utf-8")


REF_LAYERS: list[nn.Module] = []  # the reference layers of the running case (their weights)


def like(layer):
    """A reference function: the torch layer takes the op's weights, then runs."""

    def ref(x, m):
        layer.load_state_dict(m.state_dict(), strict=True)
        REF_LAYERS.append(layer)
        return layer.eval()(x)

    return ref


def fn(f, **kw):
    return lambda x, m: f(x, **kw)


ACTS = {
    "relu": nn.ReLU(), "relu6": nn.ReLU6(), "leaky_relu": nn.LeakyReLU(0.2), "elu": nn.ELU(0.5),
    "selu": nn.SELU(), "celu": nn.CELU(0.7), "gelu": nn.GELU(), "gelu_tanh": nn.GELU("tanh"),
    "silu": nn.SiLU(), "mish": nn.Mish(), "hardswish": nn.Hardswish(),
    "hardsigmoid": nn.Hardsigmoid(), "sigmoid": nn.Sigmoid(), "tanh": nn.Tanh(),
    "softsign": nn.Softsign(), "tanhshrink": nn.Tanhshrink(), "logsigmoid": nn.LogSigmoid(),
    "identity": nn.Identity(),
}  # fmt: skip
ACT_ARGS = {"leaky_relu": {"a": 0.2}, "elu": {"a": 0.5}, "celu": {"a": 0.7}}

M = ("map", (8, 6, 6))
S = ("ser", (8, 12))
V = ("vol", (4, 4, 4, 4))
SQ = ("seq", (5, 8))
VEC = ("vec", (12,))
ND = ("nd", (6, 4, 4))

# name -> list of (id, (kind, dims), parameters, reference)
CASES: dict[str, list[tuple[str, tuple, dict, object]]] = {
    "activation": [
        (fnm, M, {"fn": fnm, **ACT_ARGS.get(fnm, {})}, like(layer)) for fnm, layer in ACTS.items()
    ]
    + [
        ("hardtanh", M, {"fn": "hardtanh", "a": -2.0, "b": 3.0}, like(nn.Hardtanh(-2.0, 3.0))),
        ("softplus", M, {"fn": "softplus", "a": 2.0, "b": 5.0}, like(nn.Softplus(2.0, 5.0))),
        ("hardshrink", M, {"fn": "hardshrink", "a": 0.3}, like(nn.Hardshrink(0.3))),
        ("softshrink", M, {"fn": "softshrink", "a": 0.3}, like(nn.Softshrink(0.3))),
        ("threshold", M, {"fn": "threshold", "a": 0.1, "b": -1.0}, like(nn.Threshold(0.1, -1.0))),
        ("softmax", M, {"fn": "softmax", "a": 1}, like(nn.Softmax(1))),
        ("log_softmax", M, {"fn": "log_softmax", "a": 2}, like(nn.LogSoftmax(2))),
        ("glu", M, {"fn": "glu", "a": 1}, like(nn.GLU(1))),
    ],
    "prelu": [
        ("one", M, {"n": 1, "init": 0.3}, like(nn.PReLU(1, 0.3))),
        ("per-channel", M, {"n": 8, "init": 0.1}, like(nn.PReLU(8, 0.1))),
    ],
    "batch_norm": [
        (
            "2d",
            M,
            {"eps": 1e-3, "momentum": 0.1, "affine": True, "track": True},
            like(nn.BatchNorm2d(8, 1e-3, 0.1, True, True)),
        ),
        (
            "1d",
            ("seq", (8, 12)),
            {"eps": 1e-5, "momentum": 0.1, "affine": False, "track": False},
            like(nn.BatchNorm1d(8, 1e-5, 0.1, False, False)),
        ),
        (
            "3d",
            V,
            {"eps": 1e-5, "momentum": 0.1, "affine": True, "track": True},
            like(nn.BatchNorm3d(4)),
        ),
    ],
    "layer_norm": [
        (
            "last-1",
            M,
            {"axes": 1, "eps": 1e-6, "affine": True, "bias": True},
            like(nn.LayerNorm((6,), 1e-6)),
        ),
        (
            "last-2",
            M,
            {"axes": 2, "eps": 1e-5, "affine": True, "bias": False},
            like(nn.LayerNorm((6, 6), 1e-5, bias=False)),
        ),
        (
            "no-affine",
            M,
            {"axes": 1, "eps": 1e-5, "affine": False, "bias": True},
            like(nn.LayerNorm((6,), 1e-5, elementwise_affine=False)),
        ),
    ],
    "group_norm": [
        ("g4", M, {"groups": 4, "eps": 1e-6, "affine": True}, like(nn.GroupNorm(4, 8, 1e-6))),
        (
            "g1",
            M,
            {"groups": 1, "eps": 1e-5, "affine": False},
            like(nn.GroupNorm(1, 8, 1e-5, affine=False)),
        ),
    ],
    "instance_norm": [
        (
            "2d",
            M,
            {"eps": 1e-5, "affine": True, "track": False},
            like(nn.InstanceNorm2d(8, 1e-5, affine=True)),
        ),
        (
            "1d-track",
            S,
            {"eps": 1e-5, "affine": False, "track": True},
            like(nn.InstanceNorm1d(8, 1e-5, affine=False, track_running_stats=True)),
        ),
    ],
    "rms_norm": [
        ("eps", M, {"axes": 1, "eps": 1e-6, "affine": True}, like(nn.RMSNorm((6,), 1e-6))),
        (
            "default-eps",
            M,
            {"axes": 2, "eps": None, "affine": False},
            like(nn.RMSNorm((6, 6), None, False)),
        ),
    ],
    "local_response_norm": [
        (
            "lrn",
            M,
            {"size": 5, "alpha": 1e-4, "beta": 0.75, "k": 2.0},
            like(nn.LocalResponseNorm(5, 1e-4, 0.75, 2.0)),
        ),
    ],
    "conv": [
        (
            "2d-same",
            M,
            {
                "out": 16,
                "k": 3,
                "s": 1,
                "pad": "same",
                "groups": 1,
                "dilation": 1,
                "bias": True,
                "padding_mode": "zeros",
            },
            like(nn.Conv2d(8, 16, 3, 1, 1)),
        ),
        (
            "2d-stride-dilation",
            M,
            {
                "out": 8,
                "k": 3,
                "s": 2,
                "pad": 2,
                "groups": "depthwise",
                "dilation": 2,
                "bias": False,
                "padding_mode": "reflect",
            },
            like(nn.Conv2d(8, 8, 3, 2, 2, 2, 8, False, "reflect")),
        ),
        (
            "1d",
            S,
            {
                "out": 16,
                "k": 5,
                "s": 1,
                "pad": 0,
                "groups": 1,
                "dilation": 1,
                "bias": True,
                "padding_mode": "circular",
            },
            like(nn.Conv1d(8, 16, 5, 1, 0, padding_mode="circular")),
        ),
        (
            "3d",
            V,
            {
                "out": 8,
                "k": 1,
                "s": 1,
                "pad": 0,
                "groups": 1,
                "dilation": 1,
                "bias": True,
                "padding_mode": "zeros",
            },
            like(nn.Conv3d(4, 8, 1)),
        ),
        (
            "per-axis-kernel",
            M,
            {
                "out": 8,
                "k": [1, 3],
                "s": 1,
                "pad": "same",
                "groups": 1,
                "dilation": 1,
                "bias": True,
                "padding_mode": "zeros",
            },
            like(nn.Conv2d(8, 8, (1, 3), 1, (0, 1))),
        ),
    ],
    "conv_t": [
        (
            "2d",
            M,
            {
                "out": 16,
                "k": 3,
                "s": 2,
                "pad": 1,
                "out_pad": 1,
                "groups": 1,
                "dilation": 1,
                "bias": True,
            },
            like(nn.ConvTranspose2d(8, 16, 3, 2, 1, 1)),
        ),
        (
            "1d-nobias",
            S,
            {
                "out": 8,
                "k": 4,
                "s": 2,
                "pad": 1,
                "out_pad": 0,
                "groups": 1,
                "dilation": 1,
                "bias": False,
            },
            like(nn.ConvTranspose1d(8, 8, 4, 2, 1, 0, 1, False)),
        ),
    ],
    "linear": [
        ("bias", M, {"out": 5, "bias": True}, like(nn.Linear(6, 5))),
        ("no-bias", SQ, {"out": 7, "bias": False}, like(nn.Linear(8, 7, bias=False))),
    ],
    "embedding": [
        (
            "table",
            ("vec", (6,)),
            {"num": 10, "dim": 4, "padding_idx": None},
            lambda x, m: _embed(x, m, None),
        ),
        (
            "padding-idx",
            ("vec", (6,)),
            {"num": 10, "dim": 4, "padding_idx": 0},
            lambda x, m: _embed(x, m, 0),
        ),
    ],
    "recurrent": [
        (
            "lstm",
            SQ,
            {
                "cell": "lstm",
                "hidden": 6,
                "layers": 2,
                "bias": True,
                "batch_first": True,
                "bidirectional": True,
                "nonlinearity": "tanh",
                "proj": 0,
            },
            lambda x, m: _rnn(nn.LSTM(8, 6, 2, True, True, 0.0, True), x, m),
        ),
        (
            "gru",
            SQ,
            {
                "cell": "gru",
                "hidden": 6,
                "layers": 1,
                "bias": False,
                "batch_first": False,
                "bidirectional": False,
                "nonlinearity": "tanh",
                "proj": 0,
            },
            lambda x, m: _rnn(nn.GRU(8, 6, 1, False, False), x, m),
        ),
        (
            "rnn-relu",
            SQ,
            {
                "cell": "rnn",
                "hidden": 6,
                "layers": 1,
                "bias": True,
                "batch_first": True,
                "bidirectional": False,
                "nonlinearity": "relu",
                "proj": 0,
            },
            lambda x, m: _rnn(nn.RNN(8, 6, 1, "relu", True, True), x, m),
        ),
        (
            "lstm-proj",
            SQ,
            {
                "cell": "lstm",
                "hidden": 6,
                "layers": 1,
                "bias": True,
                "batch_first": True,
                "bidirectional": False,
                "nonlinearity": "tanh",
                "proj": 3,
            },
            lambda x, m: _rnn(nn.LSTM(8, 6, 1, True, True, proj_size=3), x, m),
        ),
    ],
    "adaptive_pool": [
        ("avg-1", M, {"mode": "avg", "size": 1}, fn(F.adaptive_avg_pool2d, output_size=1)),
        ("max-3", M, {"mode": "max", "size": 3}, fn(F.adaptive_max_pool2d, output_size=3)),
        ("avg-1d", S, {"mode": "avg", "size": 7}, fn(F.adaptive_avg_pool1d, output_size=7)),
        ("max-3d", V, {"mode": "max", "size": 2}, fn(F.adaptive_max_pool3d, output_size=2)),
    ],
    "pooling": [
        (
            "max",
            M,
            {
                "mode": "max",
                "k": 3,
                "s": 2,
                "pad": 1,
                "dilation": 1,
                "ceil": True,
                "count_pad": True,
                "divisor": None,
                "p": 2.0,
            },
            fn(F.max_pool2d, kernel_size=3, stride=2, padding=1, ceil_mode=True),
        ),
        (
            "max-dilated",
            M,
            {
                "mode": "max",
                "k": 2,
                "s": None,
                "pad": 0,
                "dilation": 2,
                "ceil": False,
                "count_pad": True,
                "divisor": None,
                "p": 2.0,
            },
            fn(F.max_pool2d, kernel_size=2, stride=2, dilation=2),
        ),
        (
            "avg",
            M,
            {
                "mode": "avg",
                "k": 3,
                "s": 2,
                "pad": 1,
                "dilation": 1,
                "ceil": False,
                "count_pad": False,
                "divisor": 4,
                "p": 2.0,
            },
            fn(
                F.avg_pool2d,
                kernel_size=3,
                stride=2,
                padding=1,
                count_include_pad=False,
                divisor_override=4,
            ),
        ),
        (
            "avg-1d",
            S,
            {
                "mode": "avg",
                "k": 3,
                "s": 1,
                "pad": 1,
                "dilation": 1,
                "ceil": False,
                "count_pad": True,
                "divisor": None,
                "p": 2.0,
            },
            fn(F.avg_pool1d, kernel_size=3, stride=1, padding=1),
        ),
        (
            "lp",
            M,
            {
                "mode": "lp",
                "k": 2,
                "s": None,
                "pad": 0,
                "dilation": 1,
                "ceil": False,
                "count_pad": True,
                "divisor": None,
                "p": 3.0,
            },
            fn(F.lp_pool2d, norm_type=3.0, kernel_size=2, stride=2),
        ),
    ],
    "maxpool": [
        (
            "2d",
            M,
            {"k": 3, "s": 2, "pad": 1, "ceil": True},
            fn(F.max_pool2d, kernel_size=3, stride=2, padding=1, ceil_mode=True),
        ),
        (
            "3d",
            V,
            {"k": 2, "s": 1, "pad": 0, "ceil": False},
            fn(F.max_pool3d, kernel_size=2, stride=1),
        ),
    ],
    "avgpool": [
        (
            "2d",
            M,
            {"k": 3, "s": 2, "pad": 1, "ceil": True},
            fn(F.avg_pool2d, kernel_size=3, stride=2, padding=1, ceil_mode=True),
        ),
        ("1d", S, {"k": 2, "s": 2, "pad": 0, "ceil": False}, fn(F.avg_pool1d, kernel_size=2)),
    ],
    "upsample": [
        (
            mode,
            M,
            {"scale": 2, "size": None, "mode": mode, "align_corners": ac},
            fn(F.interpolate, scale_factor=2.0, mode=mode, align_corners=ac),
        )
        for mode, ac in (
            ("nearest", None),
            ("bilinear", False),
            ("bicubic", True),
            ("nearest-exact", None),
            ("area", None),
        )
    ]
    + [
        (
            "size",
            M,
            {"scale": None, "size": [9, 11], "mode": "bilinear", "align_corners": None},
            fn(F.interpolate, size=(9, 11), mode="bilinear"),
        )
    ],
    "up_bilinear": [
        ("map", M, {"scale": 2}, fn(F.interpolate, scale_factor=2, mode="bilinear")),
        ("ser", S, {"scale": 3}, fn(F.interpolate, scale_factor=3, mode="linear")),
        ("vol", V, {"scale": 2}, fn(F.interpolate, scale_factor=2, mode="trilinear")),
    ],
    "pixel_shuffle": [
        ("shuffle", M, {"r": 2, "inverse": False}, fn(F.pixel_shuffle, upscale_factor=2)),
        ("unshuffle", M, {"r": 2, "inverse": True}, fn(F.pixel_unshuffle, downscale_factor=2)),
    ],
    "channel_shuffle": [
        ("g2", M, {"groups": 2}, fn(F.channel_shuffle, groups=2)),
        ("g4", M, {"groups": 4}, fn(F.channel_shuffle, groups=4)),
    ],
    "pad": [
        (
            "zeros",
            M,
            {"pads": [1, 2, 0, 1], "mode": "constant", "value": 0.5},
            fn(F.pad, pad=(1, 2, 0, 1), mode="constant", value=0.5),
        ),
        (
            "reflect",
            M,
            {"pads": [2, 1, 1, 0], "mode": "reflect", "value": 0.0},
            fn(F.pad, pad=(2, 1, 1, 0), mode="reflect"),
        ),
        (
            "replicate",
            M,
            {"pads": [1, 1, 1, 1], "mode": "replicate", "value": 0.0},
            fn(F.pad, pad=(1, 1, 1, 1), mode="replicate"),
        ),
        (
            "circular",
            M,
            {"pads": [1, 1, 2, 2], "mode": "circular", "value": 0.0},
            fn(F.pad, pad=(1, 1, 2, 2), mode="circular"),
        ),
    ],
    "reshape": [
        ("keep-batch", M, {"shape": [-1, 6]}, lambda x, m: x.reshape(x.shape[0], -1, 6)),
        (
            "merge-batch",
            ("nd", (4, 4, 6)),
            {"shape": [2, 2, 4, 6]},
            lambda x, m: x.reshape(-1, 2, 2, 4, 6),
        ),
    ],
    "expand": [
        ("expand", ("nd", (1, 4)), {"shape": [3, -1]}, lambda x, m: x.expand(x.shape[0], 3, -1))
    ],
    "flatten_axes": [
        ("mid", M, {"start": 1, "end": 2}, fn(torch.flatten, start_dim=1, end_dim=2)),
        ("neg", M, {"start": 2, "end": -1}, fn(torch.flatten, start_dim=2, end_dim=-1)),
    ],
    "unflatten": [
        ("split", M, {"axis": 1, "sizes": [2, 4]}, fn(torch.unflatten, dim=1, sizes=(2, 4)))
    ],
    "permute": [("order", M, {"order": [0, 2, 3, 1]}, fn(torch.permute, dims=(0, 2, 3, 1)))],
    "transpose": [("swap", M, {"a": 1, "b": 3}, fn(torch.transpose, dim0=1, dim1=3))],
    "squeeze": [("axis", ("nd", (1, 4, 4)), {"axis": 1}, fn(torch.squeeze, dim=1))],
    "unsqueeze": [("axis", M, {"axis": 2}, fn(torch.unsqueeze, dim=2))],
    "select": [("index", M, {"axis": 1, "index": 3}, fn(torch.select, dim=1, index=3))],
    "slice": [
        ("strided", M, {"axis": 2, "start": 1, "stop": 5, "step": 2}, lambda x, m: x[:, :, 1:5:2]),
        ("open", M, {"axis": 1, "start": 2, "stop": None, "step": 1}, lambda x, m: x[:, 2:]),
    ],
    "chunk_part": [
        ("second", M, {"chunks": 4, "axis": 1, "i": 2}, lambda x, m: torch.chunk(x, 4, 1)[2])
    ],
    "split_part": [
        (
            "sizes",
            ND,
            {"sizes": [2, 4], "axis": 1, "i": 1},
            lambda x, m: torch.split(x, [2, 4], 1)[1],
        )
    ],
    "index_axis": [
        (
            "pick",
            M,
            {"axis": 2, "index": [3, 0, 0, 5]},
            lambda x, m: x.index_select(2, torch.tensor([3, 0, 0, 5])),
        )
    ],
    "repeat_interleave": [
        ("axis1", M, {"repeats": 3, "axis": 1}, lambda x, m: torch.repeat_interleave(x, 3, dim=1)),
        ("batch", M, {"repeats": 2, "axis": 0}, lambda x, m: torch.repeat_interleave(x, 2, dim=0)),
    ],
    "flip": [("axes", M, {"axes": [2, 3]}, fn(torch.flip, dims=(2, 3)))],
    "roll": [
        (
            "shift",
            M,
            {"shifts": [1, -2], "axes": [2, 3]},
            fn(torch.roll, shifts=(1, -2), dims=(2, 3)),
        )
    ],
    "cumsum": [("axis", M, {"axis": 2}, fn(torch.cumsum, dim=2))],
    "normalize": [
        ("l2", M, {"p": 2.0, "axis": 1, "eps": 1e-12}, fn(F.normalize, p=2.0, dim=1)),
        ("l1", M, {"p": 1.0, "axis": 2, "eps": 1e-6}, fn(F.normalize, p=1.0, dim=2, eps=1e-6)),
    ],
    "clamp": [
        ("both", M, {"min": -0.2, "max": 0.4}, fn(torch.clamp, min=-0.2, max=0.4)),
        ("min-only", M, {"min": 0.0, "max": None}, fn(torch.clamp, min=0.0)),
    ],
    "unfold_axis": [
        ("windows", M, {"axis": 2, "size": 3, "step": 2}, lambda x, m: x.unfold(2, 3, 2))
    ],
    "im2col": [
        (
            "k3",
            M,
            {"k": 3, "dilation": 1, "pad": 1, "s": 2},
            fn(F.unfold, kernel_size=3, dilation=1, padding=1, stride=2),
        )
    ],
    "col2im": [
        (
            "k3",
            ("nd", (18, 16)),
            {"size": [6, 6], "k": 3, "dilation": 1, "pad": 0, "s": 1},
            fn(F.fold, output_size=(6, 6), kernel_size=3),
        )
    ],
    "dropout": [("eval-is-identity", M, {"p": 0.5}, lambda x, m: x)],
    "fill": [
        (
            "value",
            M,
            {"shape": [2, 3], "value": 1.5},
            lambda x, m: torch.full((x.shape[0], 2, 3), 1.5),
        )
    ],
    "cast": [
        ("float64", M, {"dtype": "float64"}, lambda x, m: x.to(torch.float64)),
        ("bool", M, {"dtype": "bool"}, lambda x, m: x.to(torch.bool)),
    ],
    "fft": [
        (
            f,
            M,
            {"fn": f, "axes": [3], "norm": "ortho", "size": None},
            fn(getattr(torch.fft, f), dim=3, norm="ortho"),
        )
        for f in ("rfft", "fft", "ifft")
    ]
    + [
        (
            "rfft2",
            M,
            {"fn": "rfft2", "axes": [2, 3], "norm": "forward", "size": None},
            fn(torch.fft.rfft2, dim=(2, 3), norm="forward"),
        ),
        (
            "irfft-size",
            M,
            {"fn": "irfft", "axes": [3], "norm": "backward", "size": 10},
            fn(torch.fft.irfft, n=10, dim=3),
        ),
    ],
}
UNARIES = {
    "exp": torch.exp,
    "abs": torch.abs,
    "neg": torch.neg,
    "sin": torch.sin,
    "cos": torch.cos,
    "sqrt": torch.sqrt,
    "log": torch.log,
    "rsqrt": torch.rsqrt,
}
CASES["unary"] = [(n, M, {"fn": n}, fn(f)) for n, f in UNARIES.items()]
SCALARS = {
    "add": lambda x, v: x + v, "sub": lambda x, v: x - v, "rsub": lambda x, v: v - x,
    "mul": lambda x, v: x * v, "div": lambda x, v: x / v, "rdiv": lambda x, v: v / x,
    "pow": lambda x, v: x**v, "rpow": lambda x, v: v**x,
}  # fmt: skip


def _scalar_ref(f):
    return lambda x, m: f(x, 1.7)


CASES["scalar"] = [(n, M, {"fn": n, "value": 1.7}, _scalar_ref(f)) for n, f in SCALARS.items()]
CASES["gap"] = [
    ("avg", M, {"mode": "avg"}, lambda x, m: x.mean((2, 3))),
    ("max", M, {"mode": "max"}, lambda x, m: x.amax((2, 3))),
    ("avg-1d", S, {"mode": "avg"}, lambda x, m: x.mean(2)),
]
CASES["flatten"] = [
    ("map", M, {}, lambda x, m: torch.flatten(x, 1)),
    ("seq", SQ, {}, lambda x, m: torch.flatten(x, 1)),
]
CASES["pool_flatten"] = [
    ("avg3", M, {"size": 3}, lambda x, m: torch.flatten(F.adaptive_avg_pool2d(x, 3), 1))
]
CASES["linear_act"] = [
    ("gelu", SQ, {"out": 7, "act": "gelu"}, lambda x, m: _lin_act(x, m, F.gelu)),
    ("relu", VEC, {"out": 3, "act": "relu"}, lambda x, m: _lin_act(x, m, F.relu)),
]
CASES["glu"] = [
    ("seq", SQ, {"out": 6}, lambda x, m: _glu(x, m)),
    ("vec", VEC, {"out": 4}, lambda x, m: _glu(x, m)),
]


def _glu(x, m):
    lin = nn.Linear(x.shape[-1], m.f.out_features)
    lin.load_state_dict(m.f.state_dict(), strict=True)
    REF_LAYERS.append(lin)
    return F.glu(lin(x), dim=-1)


def _lin_act(x, m, act):
    lin = nn.Linear(x.shape[-1], m[0].out_features)
    lin.load_state_dict(m[0].state_dict(), strict=True)
    REF_LAYERS.append(lin)
    return act(lin(x))


def _embed(x, m, pad):
    e = nn.Embedding(10, 4, padding_idx=pad)
    e.load_state_dict(m.state_dict(), strict=True)
    REF_LAYERS.append(e)
    return e(x.long())


def _rnn(layer, x, m):
    layer.load_state_dict(m.rnn.state_dict(), strict=True)
    REF_LAYERS.append(layer)
    return layer(x)[0]


# wrapper ops whose reference is a table above; the others of THIRD_PARTY.md are tested below
TABLED = sorted(CASES)
PARAMS = [
    pytest.param(op, case, id=f"{op}-{case[0]}") for op, cases in CASES.items() for case in cases
]


def _input(op, kind, dims, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(2, *dims, generator=g)
    if op in ("embedding",):
        x = torch.randint(0, 10, (2, *dims), generator=g).float()
    return x


@pytest.mark.parametrize(("op", "case"), PARAMS)
def test_the_op_equals_the_torch_call_in_output_and_gradients(op, case):
    _cid, (kind, dims), params, ref = case
    o = core.OPS[op]
    full = {**o.defaults, **params}
    m = o.build(dims, kind, **full)
    m.eval()
    x = _input(op, kind, dims)
    if op in ("unary",) and params["fn"] in ("log", "sqrt", "rsqrt"):
        x = x.abs() + 0.5
    if params.get("mode") == "lp":
        x = x.abs() + 0.5  # the p-norm of a negative number is not defined for odd p
    if op == "rdiv" or (op == "scalar" and params["fn"] in ("rdiv", "rpow", "pow")):
        x = x.abs() + 0.5
    x_ref = x.clone()
    REF_LAYERS.clear()
    differentiable = x.is_floating_point() and op not in ("embedding",)
    if differentiable:
        x.requires_grad_(True)
        x_ref.requires_grad_(True)
    got = m(x)
    exp = ref(x_ref, m)
    assert got.dtype == exp.dtype and got.shape == exp.shape
    if got.is_complex():
        torch.testing.assert_close(
            torch.view_as_real(got.resolve_conj()),
            torch.view_as_real(exp.resolve_conj()),
            rtol=0,
            atol=0,
        )
    else:
        torch.testing.assert_close(got, exp, rtol=0, atol=1e-6)
    if not got.requires_grad:
        return  # constant output (fill) or integer output (cast to bool)
    w = torch.randn_like(torch.view_as_real(got.resolve_conj()) if got.is_complex() else got)

    def loss(y):
        return ((torch.view_as_real(y.resolve_conj()) if y.is_complex() else y) * w).sum()

    mine = ([x] if x.requires_grad else []) + list(m.parameters())
    theirs = ([x_ref] if x_ref.requires_grad else []) + [
        p for layer in REF_LAYERS for p in layer.parameters()
    ]
    assert len(mine) == len(theirs)
    if not mine:
        return
    g1 = torch.autograd.grad(loss(got), mine, allow_unused=True)
    g2 = torch.autograd.grad(loss(exp), theirs, allow_unused=True)
    for a, b in zip(g1, g2, strict=True):
        if a is None or b is None:
            assert a is None and b is None
        else:
            torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_the_parameter_gradients_of_a_layer_equal_those_of_the_torch_layer():
    o = core.OPS["conv"]
    m = o.build((8, 6, 6), "map", **{**o.defaults, "out": 4, "k": 3, "pad": 1})
    ref = nn.Conv2d(8, 4, 3, padding=1)
    ref.load_state_dict(m.state_dict(), strict=True)
    x = torch.randn(2, 8, 6, 6)
    m(x).square().sum().backward()
    ref(x).square().sum().backward()
    for (name, p), (_, q) in zip(m.named_parameters(), ref.named_parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, rtol=1e-5, atol=1e-6), name


# ---------------------------------------------------------------- the record in THIRD_PARTY.md


def _section_ops() -> set[str]:
    rec = crosscheck.load()
    return {n for n, r in rec.items() if r["status"] == crosscheck.WRAPS}


def test_every_op_recorded_as_wrapping_torch_has_a_case_above():
    missing = sorted(_section_ops() - set(CASES) - set(EXTRA))
    assert missing == [], f"add a case for {missing}"


def test_no_op_with_a_case_is_missing_from_the_record():
    assert sorted((set(CASES) | set(EXTRA)) - _section_ops()) == []


def test_the_listed_torch_call_is_named_in_the_record():
    for op in _section_ops():
        assert re.search(rf"`{op}`", TEXT), op


# ops of the section compared by their own test below (not by the table)
EXTRA: dict[str, str] = {}
