"""The basic layers of torch.nn and the tensor operations of torch, as card nodes (v1.8).

A published network is first of all built from these: convolutions with any kernel / stride /
padding per axis, every normalisation and activation of torch.nn with its exact settings, pooling,
resampling, recurrent layers, attention, and the tensor operations between them (reshape, permute,
slicing, reductions, arithmetic with a constant, learned tensors such as a class token or a
position embedding). `dlnet paper import` writes the authors' model as nodes of this library and
`paper verify` checks the result against their code, so each op does exactly what torch does with
the same arguments (each wraps the torch.nn module or the torch function of the same name).

Every op accepts every tensor kind, plus "nd": a tensor whose layout is none of the named kinds
(after a permute to channels-last, a reshape into attention heads, ...). Spatial ops on "nd" use
the number of axes: (C, L) -> 1-d, (C, H, W) -> 2-d, (C, D, H, W) -> 3-d. Axis numbers (`dim`,
`order`, ...) count the batch axis as 0, as in torch. Ops that change the layout return "nd" (a
1-d result is "vec"); `as_kind` relabels a tensor for the blocks of the zoo.

All carry the tag "primitive" only: the random grammar and the mutations of the search never pick
them; they exist to write networks exactly.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .core import KINDS, ND, op
from .ops_seq import run_rnn
from .ops_static import (  # noqa: F401  (re-exported: the old import path stays valid)
    STATIC_BINARY,
    STATIC_UNARY,
    StaticExpr,
    _activation_table,
    _idx,
    _tup,
    static_module,
)

ANY = KINDS
P = {"primitive"}


def nd_of(kind, dims) -> int:
    """Spatial dimensionality: from the kind, or from the number of axes of an "nd" tensor."""
    if kind in ND:
        return ND[kind]
    n = len(dims) - 1
    if n not in (1, 2, 3):
        raise ValueError(
            f"a spatial layer needs (C, L), (C, H, W) or (C, D, H, W), got {tuple(dims)}"
        )
    return n


def tup(v, n):
    """An int, or one value per axis (a list), as the tuple torch.nn takes."""
    if isinstance(v, list | tuple):
        if len(v) != n:
            raise ValueError(f"{list(v)}: {n} values expected")
        return tuple(int(x) for x in v)
    return (int(v),) * n


class Fn(nn.Module):
    """A parameter-free torch function with fixed arguments (shown by repr for the diagrams)."""

    def __init__(self, name, fn, **kw):
        super().__init__()
        self.name, self.fn, self.kw = name, fn, kw

    def forward(self, x):
        return self.fn(x, **self.kw)

    def extra_repr(self):
        return f"{self.name}, {self.kw}"


class Reshape(nn.Module):
    def __init__(self, shape, keep_batch=False):
        super().__init__()
        self.shape, self.keep_batch = tuple(shape), keep_batch

    def forward(self, x):
        return x.reshape(x.shape[0] if self.keep_batch else -1, *self.shape)


class Expand(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.shape = tuple(shape)

    def forward(self, x):
        return x.expand(x.shape[0], *self.shape)


class ChannelShuffle(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        b, c = x.shape[:2]
        return (
            x.reshape(b, self.groups, c // self.groups, *x.shape[2:])
            .transpose(1, 2)
            .reshape(x.shape)
        )


class Slice(nn.Module):
    def __init__(self, axis, start, stop, step):
        super().__init__()
        self.axis, self.start, self.stop, self.step = axis, start, stop, step

    def forward(self, x):
        return x[(slice(None),) * self.axis + (slice(self.start, self.stop, self.step),)]


class ChunkPart(nn.Module):
    def __init__(self, chunks, axis, i):
        super().__init__()
        self.chunks, self.axis, self.i = chunks, axis, i

    def forward(self, x):
        return torch.chunk(x, self.chunks, self.axis)[self.i]


class SplitPart(nn.Module):
    def __init__(self, sizes, axis, i):
        super().__init__()
        self.sizes, self.axis, self.i = sizes, axis, i

    def forward(self, x):
        return torch.split(x, self.sizes, self.axis)[self.i]


class Reduce(nn.Module):
    def __init__(self, fn, axes, keepdim=False, correction=1):
        super().__init__()
        self.fn, self.axes, self.keepdim, self.correction = fn, tuple(axes), keepdim, correction

    def forward(self, x):
        f, ax, kd = self.fn, self.axes, self.keepdim
        if f == "mean":
            return x.mean(ax, keepdim=kd)
        if f == "sum":
            return x.sum(ax, keepdim=kd)
        if f == "amax":
            return x.amax(ax, keepdim=kd)
        if f == "amin":
            return x.amin(ax, keepdim=kd)
        if f == "std":
            return x.std(ax, correction=self.correction, keepdim=kd)
        if f == "var":
            return x.var(ax, correction=self.correction, keepdim=kd)
        if f == "logsumexp":
            return torch.logsumexp(x, ax, keepdim=kd)
        if f == "norm":
            return torch.linalg.vector_norm(x, dim=ax, keepdim=kd)
        return x.prod(ax[0], keepdim=kd)


class Scalar(nn.Module):
    def __init__(self, fn, value):
        super().__init__()
        self.fn, self.value = fn, value

    def forward(self, x):
        f, v = self.fn, self.value
        if f == "add":
            return x + v
        if f == "sub":
            return x - v
        if f == "rsub":
            return v - x
        if f == "mul":
            return x * v
        if f == "div":
            return x / v
        if f == "rdiv":
            return v / x
        if f == "pow":
            return x**v
        if f == "rpow":
            return v**x
        if f == "floordiv":
            return torch.div(x, v, rounding_mode="floor")
        if f == "max":
            return torch.clamp(x, min=v)
        if f == "min":
            return torch.clamp(x, max=v)
        if f == "fmod":
            return torch.fmod(x, v)
        if f in ("gt", "lt", "ge", "le", "eq", "ne"):
            return getattr(torch, f)(x, v)
        return torch.remainder(x, v)


# ----------------------------------------------------------------------------- layers


@op("conv_t", ANY, space={"out": [16, 32], "k": [2, 3, 4], "s": [2, 1], "pad": [0, 1], "out_pad": [0, 1],
                          "groups": [1], "dilation": [1], "bias": [True, False]},
    tags=P, source="torch.nn.ConvTranspose1d/2d/3d")  # fmt: skip
def _conv_t(dims, kind, out, k, s, pad, out_pad, groups, dilation, bias):
    """Transposed convolution (learned upsampling); every size may be one value per axis."""
    n = nd_of(kind, dims)
    cls = (nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d)[n - 1]
    return cls(
        dims[0],
        out,
        tup(k, n),
        tup(s, n),
        tup(pad, n),
        tup(out_pad, n),
        int(groups),
        bool(bias),
        tup(dilation, n),
    )


@op("batch_norm", ANY, space={"eps": [1e-5, 1e-3], "momentum": [0.1], "affine": [True, False], "track": [True, False]},
    tags=P, source="torch.nn.BatchNorm1d/2d/3d")  # fmt: skip
def _batch_norm(dims, kind, eps, momentum, affine, track):
    """Batch normalisation over the channel axis (axis 1), with torch's eps / momentum / affine."""
    n = 1 if kind in ("vec", "seq") or (kind == "nd" and len(dims) <= 2) else nd_of(kind, dims)
    cls = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)[n - 1]
    return cls(
        dims[0],
        float(eps),
        None if momentum is None else float(momentum),
        bool(affine),
        bool(track),
    )


@op("layer_norm", ANY, space={"axes": [1, 2], "eps": [1e-5, 1e-6], "affine": [True, False], "bias": [True, False]},
    tags=P, source="torch.nn.LayerNorm")  # fmt: skip
def _layer_norm(dims, kind, axes, eps, affine, bias):
    """Layer normalisation over the last `axes` axes (torch's normalized_shape)."""
    return nn.LayerNorm(tuple(dims[-int(axes) :]), float(eps), bool(affine), bias=bool(bias))


@op("group_norm", ANY, space={"groups": [32, 8, 1], "eps": [1e-5, 1e-6], "affine": [True, False]},
    tags=P, source="torch.nn.GroupNorm")  # fmt: skip
def _group_norm(dims, kind, groups, eps, affine):
    """Group normalisation over channels (axis 1); groups=1 is layer norm over (C, ...), groups=C instance norm."""
    return nn.GroupNorm(int(groups), dims[0], float(eps), bool(affine))


@op("instance_norm", ANY, space={"eps": [1e-5], "affine": [False, True], "track": [False, True]},
    tags=P, source="torch.nn.InstanceNorm1d/2d/3d")  # fmt: skip
def _instance_norm(dims, kind, eps, affine, track):
    """Instance normalisation: each channel of each sample over its spatial axes."""
    n = nd_of(kind, dims)
    cls = (nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d)[n - 1]
    return cls(dims[0], float(eps), affine=bool(affine), track_running_stats=bool(track))


@op("rms_norm", ANY, space={"axes": [1], "eps": [1e-6, 1e-5, None], "affine": [True, False]},
    tags=P, source="torch.nn.RMSNorm")  # fmt: skip
def _rms_norm(dims, kind, axes, eps, affine):
    """Root-mean-square normalisation over the last `axes` axes (eps None: torch's default)."""
    return nn.RMSNorm(tuple(dims[-int(axes) :]), None if eps is None else float(eps), bool(affine))


@op("local_response_norm", ANY, space={"size": [5], "alpha": [1e-4], "beta": [0.75], "k": [1.0, 2.0]},
    tags=P, source="torch.nn.LocalResponseNorm")  # fmt: skip
def _lrn(dims, kind, size, alpha, beta, k):
    """Local response normalisation across channels (AlexNet, GoogLeNet)."""
    return nn.LocalResponseNorm(int(size), float(alpha), float(beta), float(k))


ACT = {
    "relu": lambda a, b: nn.ReLU(), "relu6": lambda a, b: nn.ReLU6(),
    "leaky_relu": lambda a, b: nn.LeakyReLU(0.01 if a is None else a), "elu": lambda a, b: nn.ELU(1.0 if a is None else a),
    "selu": lambda a, b: nn.SELU(), "celu": lambda a, b: nn.CELU(1.0 if a is None else a),
    "gelu": lambda a, b: nn.GELU(), "gelu_tanh": lambda a, b: nn.GELU(approximate="tanh"),
    "silu": lambda a, b: nn.SiLU(), "mish": lambda a, b: nn.Mish(), "hardswish": lambda a, b: nn.Hardswish(),
    "hardsigmoid": lambda a, b: nn.Hardsigmoid(),
    "hardtanh": lambda a, b: nn.Hardtanh(-1.0 if a is None else a, 1.0 if b is None else b),
    "sigmoid": lambda a, b: nn.Sigmoid(), "tanh": lambda a, b: nn.Tanh(),
    "softplus": lambda a, b: nn.Softplus(1.0 if a is None else a, 20.0 if b is None else b),
    "softsign": lambda a, b: nn.Softsign(), "tanhshrink": lambda a, b: nn.Tanhshrink(), "logsigmoid": lambda a, b: nn.LogSigmoid(),
    "hardshrink": lambda a, b: nn.Hardshrink(0.5 if a is None else a), "softshrink": lambda a, b: nn.Softshrink(0.5 if a is None else a),
    "threshold": lambda a, b: nn.Threshold(a, b), "softmax": lambda a, b: nn.Softmax(int(a)),
    "log_softmax": lambda a, b: nn.LogSoftmax(int(a)), "glu": lambda a, b: nn.GLU(-1 if a is None else int(a)),
    "identity": lambda a, b: nn.Identity(),
}  # fmt: skip


@op("activation", ANY, space={"fn": list(ACT), "a": [None], "b": [None]}, tags=P,
    source="torch.nn activations (ReLU ... GLU)")  # fmt: skip
def _activation(dims, kind, fn, a, b):
    """Any activation of torch.nn by name; `a` / `b` are its arguments (negative_slope, alpha,
    min/max, beta/threshold, lambd, dim for softmax / log_softmax / glu)."""
    if fn not in ACT:
        raise ValueError(f"unknown activation {fn!r}; one of {sorted(ACT)}")
    return ACT[fn](a, b)


@op("prelu", ANY, space={"n": [1], "init": [0.25]}, tags=P, source="torch.nn.PReLU")
def _prelu(dims, kind, n, init):
    """PReLU: a learned negative slope, one (n=1) or one per channel (n=C)."""
    return nn.PReLU(int(n), float(init))


@op("adaptive_pool", ANY, space={"mode": ["avg", "max"], "size": [1, 7]}, tags=P,
    source="torch.nn.AdaptiveAvgPool / AdaptiveMaxPool 1d/2d/3d")  # fmt: skip
def _adaptive_pool(dims, kind, mode, size):
    """Pool to a fixed output size (one value, or one per axis; None keeps that axis)."""
    n = nd_of(kind, dims)
    size = tuple(size) if isinstance(size, list | tuple) else size
    cls = {"avg": (nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d),
           "max": (nn.AdaptiveMaxPool1d, nn.AdaptiveMaxPool2d, nn.AdaptiveMaxPool3d)}[mode][n - 1]  # fmt: skip
    return cls(size)


@op("pooling", ANY, space={"mode": ["max", "avg", "lp"], "k": [2, 3], "s": [None], "pad": [0], "dilation": [1],
                        "ceil": [False, True], "count_pad": [True, False], "divisor": [None], "p": [2.0]},
    tags=P, source="torch.nn.MaxPool / AvgPool / LPPool 1d/2d/3d")  # fmt: skip
def _pool(dims, kind, mode, k, s, pad, dilation, ceil, count_pad, divisor, p):
    """Pooling with every torch.nn option; sizes may be one value per axis (s None: = k)."""
    n = nd_of(kind, dims)
    kk = tup(k, n)
    ss = kk if s is None else tup(s, n)
    if mode == "max":
        return (nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d)[n - 1](
            kk, ss, tup(pad, n), tup(dilation, n), ceil_mode=bool(ceil)
        )
    if mode == "avg":
        return (nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d)[n - 1](kk, ss, tup(pad, n), bool(ceil), bool(count_pad),
                                                                 **({} if n == 1 else {"divisor_override": divisor}))  # fmt: skip
    if mode == "lp":
        if n == 3:
            return nn.LPPool3d(float(p), kk, ss, bool(ceil))
        return (nn.LPPool1d, nn.LPPool2d)[n - 1](
            float(p), kk if n > 1 else kk[0], ss if n > 1 else ss[0], bool(ceil)
        )
    raise ValueError(f"pool mode {mode!r}")


@op("upsample", ANY, space={"scale": [2], "size": [None], "mode": ["nearest", "bilinear", "bicubic", "linear",
                            "trilinear", "nearest-exact", "area"], "align_corners": [None]},
    tags=P, source="torch.nn.Upsample / torch.nn.functional.interpolate")  # fmt: skip
def _upsample(dims, kind, scale, size, mode, align_corners):
    """Resize the spatial axes: by a factor (`scale`) or to a `size`."""
    sz = tuple(size) if isinstance(size, list | tuple) else size
    sc = (
        tuple(float(x) for x in scale)
        if isinstance(scale, list | tuple) and not sz
        else (None if scale is None or sz else float(scale))
    )
    return nn.Upsample(size=sz, scale_factor=sc, mode=mode, align_corners=align_corners)


@op("pixel_shuffle", ANY, space={"r": [2], "inverse": [False, True]}, tags=P,
    source="torch.nn.PixelShuffle / PixelUnshuffle")  # fmt: skip
def _pixel_shuffle(dims, kind, r, inverse):
    """Sub-pixel rearrangement: (C r^2, H, W) <-> (C, H r, W r)."""
    return nn.PixelUnshuffle(int(r)) if inverse else nn.PixelShuffle(int(r))


@op(
    "channel_shuffle",
    ANY,
    space={"groups": [2, 4]},
    tags=P,
    source="torch.nn.ChannelShuffle (ShuffleNet)",
)
def _channel_shuffle(dims, kind, groups):
    """Interleave the channels of `groups` groups (ShuffleNet)."""
    return ChannelShuffle(int(groups))


@op("pad", ANY, space={"pads": [[1, 1]], "mode": ["constant", "reflect", "replicate", "circular"], "value": [0.0]},
    tags=P, source="torch.nn.functional.pad (ZeroPad / ReflectionPad / ReplicationPad / CircularPad)")  # fmt: skip
def _pad(dims, kind, pads, mode, value):
    """Pad the last axes: [left, right, (top, bottom, (front, back))] as torch.nn.functional.pad."""
    kw = {"pad": tuple(int(p) for p in pads), "mode": mode}
    if mode == "constant":
        kw["value"] = float(value)
    return Fn("pad", F.pad, **kw)


class Embedding(nn.Embedding):
    def forward(self, x):
        return super().forward(x.long())


@op(
    "embedding",
    ANY,
    "nd",
    space={"num": [1000], "dim": [64], "padding_idx": [None]},
    tags=P,
    source="torch.nn.Embedding",
)
def _embedding(dims, kind, num, dim, padding_idx):
    """A lookup table: integer ids -> vectors (a new last axis of size `dim`)."""
    return Embedding(int(num), int(dim), padding_idx)


class Recurrent(nn.Module):
    """torch.nn.LSTM / GRU / RNN returning only the output sequence (what `out, _ = rnn(x)` keeps)."""

    def __init__(self, cell, *a, **kw):
        super().__init__()
        self.rnn = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell](*a, **kw)

    def forward(self, x):
        return run_rnn(self.rnn, x)


@op("recurrent", ANY, space={"cell": ["lstm", "gru", "rnn"], "hidden": [64], "layers": [1], "bias": [True],
                             "batch_first": [True, False], "bidirectional": [False, True], "nonlinearity": ["tanh"],
                             "proj": [0]},
    tags=P, source="torch.nn.LSTM / GRU / RNN")  # fmt: skip
def _recurrent(
    dims, kind, cell, hidden, layers, bias, batch_first, bidirectional, nonlinearity, proj
):
    """A recurrent layer exactly as torch.nn builds it; returns the output sequence only."""
    kw = {
        "num_layers": int(layers),
        "bias": bool(bias),
        "batch_first": bool(batch_first),
        "bidirectional": bool(bidirectional),
    }
    if cell == "rnn":
        kw["nonlinearity"] = nonlinearity
    if cell == "lstm" and proj:
        kw["proj_size"] = int(proj)
    return Recurrent(cell, dims[-1], int(hidden), **kw)


# Registration order is part of the zoo listing: the split-off ops follow the ones above.
from . import ops_prim_tensor  # noqa: F401
from .ops_prim_tensor import (  # noqa: F401  (re-exported: the old import path stays valid)
    FFT,
    MERGE_ARITY,
    MERGE_FNS,
    MERGES,
    MHA,
    SCALAR,
    UNARY,
    Buffer,
    Cast,
    Fill,
    IndexAxis,
    Merge,
    Param,
    RepeatInterleave,
    UnfoldAxis,
    _as_kind,
    _batch,
    _cast,
    _chunk_part,
    _clamp,
    _col2im,
    _conv_fn,
    _cumsum,
    _expand,
    _fft,
    _fill,
    _flatten_axes,
    _flip,
    _fold,
    _im2col,
    _index_axis,
    _norm_axis,
    _normalize,
    _pair,
    _permute,
    _reduce,
    _repeat_interleave,
    _reshape,
    _roll,
    _scalar,
    _sdpa,
    _select,
    _slice,
    _split_part,
    _squeeze,
    _transpose,
    _unary,
    _unflatten,
    _unfold_axis,
    _unsqueeze,
    merge_module,
    param_module,
)
