"""Layout, elementwise, learned-tensor, merge and sliding-window primitives of the basic layer library.

Split out of ops_prim.py; the names stay importable from there (it imports this module last).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .core import KINDS, op
from .numeric import normalize
from .ops_prim import ANY, ChunkPart, Expand, Fn, P, Reduce, Reshape, Scalar, Slice, SplitPart


def _norm_axis(a, rank):
    a = int(a)
    return a + rank if a < 0 else a


@op("reshape", ANY, "nd", space={"shape": [[-1]]}, tags=P, source="torch.Tensor.reshape")
def _reshape(dims, kind, shape):
    """Reshape to (batch, *shape). With every size given, the leading axis is -1: the batch axis may
    then merge with others or split (window partition (B, H, W, C) -> (B nW, w, w, C) and back);
    with a -1 inside `shape`, the batch axis is kept as it is."""
    shape = tuple(int(s) for s in shape)
    return Reshape(shape, keep_batch=-1 in shape)


@op("expand", ANY, "nd", space={"shape": [[-1]]}, tags=P, source="torch.Tensor.expand")
def _expand(dims, kind, shape):
    """Broadcast size-1 axes to `shape` (the batch axis is kept; -1 keeps an axis)."""
    return Expand(tuple(int(s) for s in shape))


@op(
    "fill",
    ANY,
    "nd",
    space={"shape": [[1]], "value": [0.0]},
    tags=P,
    source="torch.zeros / ones / full",
)
def _fill(dims, kind, shape, value):
    """A constant tensor (batch, *shape) filled with `value`; its input only gives the batch size."""
    return Fill(tuple(int(s) for s in shape), float(value))


class Fill(nn.Module):
    def __init__(self, shape, value):
        super().__init__()
        self.shape, self.value = tuple(shape), value

    def forward(self, x):
        dt = x.dtype if x.is_floating_point() else torch.float32
        return torch.full((x.shape[0], *self.shape), self.value, dtype=dt, device=x.device)


@op(
    "repeat_interleave",
    ANY,
    "nd",
    space={"repeats": [2], "axis": [1]},
    tags=P,
    source="torch.repeat_interleave",
)
def _repeat_interleave(dims, kind, repeats, axis):
    """Repeat every element of one axis `repeats` times in place (1 1 2 2 3 3); on axis 0 every
    sample is repeated (a global query shared by the windows of an image, GC ViT)."""
    return RepeatInterleave(
        int(repeats), _norm_axis(axis, len(dims) + 1)
    )  # axis 0: the batch grows


class RepeatInterleave(nn.Module):
    def __init__(self, repeats, axis):
        super().__init__()
        self.repeats, self.axis = repeats, axis

    def forward(self, x):
        return torch.repeat_interleave(x, self.repeats, self.axis)


@op(
    "index_axis",
    ANY,
    "nd",
    space={"axis": [1], "index": [[0]]},
    tags=P,
    source="torch.index_select (x[:, [i, j, ...]])",
)
def _index_axis(dims, kind, axis, index):
    """Take the given positions of one axis, in that order (a fixed permutation or subset of tokens)."""
    a = _norm_axis(axis, len(dims) + 1)
    if a < 1:
        raise ValueError("index_axis cannot pick from the batch axis")
    idx = torch.tensor([int(i) for i in index], dtype=torch.long)
    return IndexAxis(a, idx)


class IndexAxis(nn.Module):
    def __init__(self, axis, index):
        super().__init__()
        self.axis = axis
        self.register_buffer("index", index, persistent=False)

    def forward(self, x):
        return x.index_select(self.axis, self.index.to(x.device))


@op("permute", ANY, "nd", space={"order": [[0, 2, 3, 1]]}, tags=P, source="torch.permute")
def _permute(dims, kind, order):
    """Reorder the axes (`order` includes the batch axis 0, which must stay first)."""
    order = tuple(_norm_axis(a, len(dims) + 1) for a in order)
    if order[0] != 0 or sorted(order) != list(range(len(dims) + 1)):
        raise ValueError(
            f"permute order {list(order)} must keep the batch axis first and name every axis once"
        )
    return Fn("permute", torch.permute, dims=order)


@op("transpose", ANY, "nd", space={"a": [1], "b": [2]}, tags=P, source="torch.transpose")
def _transpose(dims, kind, a, b):
    """Swap two axes (counted with the batch axis 0)."""
    r = len(dims) + 1
    a, b = _norm_axis(a, r), _norm_axis(b, r)
    if 0 in (a, b):
        raise ValueError("transpose cannot move the batch axis")
    return Fn("transpose", torch.transpose, dim0=a, dim1=b)


@op("flatten_axes", ANY, "nd", space={"start": [1], "end": [-1]}, tags=P, source="torch.flatten")
def _flatten_axes(dims, kind, start, end):
    """Merge the axes start..end (batch axis 0 excluded) into one."""
    r = len(dims) + 1
    s, e = _norm_axis(start, r), _norm_axis(end, r)
    if s < 1:
        raise ValueError("flatten_axes cannot merge the batch axis")
    return Fn("flatten", torch.flatten, start_dim=s, end_dim=e)


@op(
    "unflatten",
    ANY,
    "nd",
    space={"axis": [1], "sizes": [[-1, 2]]},
    tags=P,
    source="torch.unflatten",
)
def _unflatten(dims, kind, axis, sizes):
    """Split one axis into several of the given sizes."""
    a = _norm_axis(axis, len(dims) + 1)
    if a < 1:
        raise ValueError("unflatten cannot split the batch axis")
    return Fn("unflatten", torch.unflatten, dim=a, sizes=tuple(int(s) for s in sizes))


@op("unsqueeze", ANY, "nd", space={"axis": [1]}, tags=P, source="torch.unsqueeze")
def _unsqueeze(dims, kind, axis):
    """Add an axis of size 1."""
    a = _norm_axis(axis, len(dims) + 2)
    if a < 1:
        raise ValueError("unsqueeze cannot insert before the batch axis")
    return Fn("unsqueeze", torch.unsqueeze, dim=a)


@op("squeeze", ANY, "nd", space={"axis": [1]}, tags=P, source="torch.squeeze")
def _squeeze(dims, kind, axis):
    """Remove an axis of size 1."""
    a = _norm_axis(axis, len(dims) + 1)
    if a < 1 or dims[a - 1] != 1:
        raise ValueError(f"squeeze axis {axis}: not an axis of size 1 in {tuple(dims)}")
    return Fn("squeeze", torch.squeeze, dim=a)


@op("slice", ANY, "nd", space={"axis": [1], "start": [0], "stop": [None], "step": [1]}, tags=P,
    source="Tensor indexing x[..., start:stop:step]")  # fmt: skip
def _slice(dims, kind, axis, start, stop, step):
    """Keep start:stop:step of one axis."""
    a = _norm_axis(axis, len(dims) + 1)
    if a < 1:
        raise ValueError("slice cannot cut the batch axis")
    return Slice(a, start, stop, step)


@op("select", ANY, "nd", space={"axis": [1], "index": [0]}, tags=P, source="torch.select (x[:, i])")
def _select(dims, kind, axis, index):
    """Take one index of an axis and drop that axis (x[:, 0] = the class token)."""
    a = _norm_axis(axis, len(dims) + 1)
    if a < 1:
        raise ValueError("select cannot pick from the batch axis")
    return Fn("select", torch.select, dim=a, index=int(index))


@op(
    "chunk_part",
    ANY,
    "nd",
    space={"chunks": [2], "axis": [1], "i": [0]},
    tags=P,
    source="torch.chunk(...)[i]",
)
def _chunk_part(dims, kind, chunks, axis, i):
    """Piece i of torch.chunk(x, chunks, axis)."""
    return ChunkPart(int(chunks), _norm_axis(axis, len(dims) + 1), int(i))


@op(
    "split_part",
    ANY,
    "nd",
    space={"sizes": [[1]], "axis": [1], "i": [0]},
    tags=P,
    source="torch.split(...)[i]",
)
def _split_part(dims, kind, sizes, axis, i):
    """Piece i of torch.split(x, sizes, axis) (`sizes`: one int, or a list)."""
    sz = [int(s) for s in sizes] if isinstance(sizes, list | tuple) else int(sizes)
    return SplitPart(sz, _norm_axis(axis, len(dims) + 1), int(i))


@op("reduce", ANY, "nd", space={"fn": ["mean", "sum", "amax", "amin", "prod", "std", "var", "logsumexp", "norm"],
                                "axes": [[1]], "keepdim": [False, True], "correction": [1]},
    tags=P, source="torch.mean / sum / amax / amin / prod / std / var / logsumexp / linalg.vector_norm")  # fmt: skip
def _reduce(dims, kind, fn, axes, keepdim, correction):
    """Reduce over the given axes (batch axis excluded)."""
    r = len(dims) + 1
    ax = tuple(_norm_axis(a, r) for a in (axes if isinstance(axes, list | tuple) else [axes]))
    if 0 in ax:
        raise ValueError("reduce cannot reduce the batch axis")
    if fn not in ("mean", "sum", "amax", "amin", "prod", "std", "var", "logsumexp", "norm"):
        raise ValueError(f"reduce fn {fn!r}")
    if fn == "prod" and len(ax) != 1:
        raise ValueError("prod reduces one axis")
    return Reduce(fn, ax, bool(keepdim), int(correction))


@op("as_kind", ANY, space={"to": ["seq", "map", "vec", "ser", "vol", "nd"]}, tags=P, source="DLNet")
def _as_kind(dims, kind, to):
    """Relabel a tensor (nothing is computed): e.g. an "nd" (T, D) as "seq" for the zoo's blocks."""
    return nn.Identity()


# ----------------------------------------------------------------------------- elementwise

SCALAR = {
    "add": lambda x, v: x + v, "sub": lambda x, v: x - v, "rsub": lambda x, v: v - x, "mul": lambda x, v: x * v,
    "div": lambda x, v: x / v, "rdiv": lambda x, v: v / x, "pow": lambda x, v: x**v, "rpow": lambda x, v: v**x,
    "floordiv": lambda x, v: torch.div(x, v, rounding_mode="floor"), "max": lambda x, v: torch.clamp(x, min=v),
    "min": lambda x, v: torch.clamp(x, max=v), "fmod": torch.fmod, "remainder": torch.remainder,
    "gt": torch.gt, "lt": torch.lt, "ge": torch.ge, "le": torch.le, "eq": torch.eq, "ne": torch.ne,
}  # fmt: skip


@op(
    "scalar",
    ANY,
    space={"fn": list(SCALAR), "value": [1.0]},
    tags=P,
    source="Tensor arithmetic with a constant",
)
def _scalar(dims, kind, fn, value):
    """x (op) constant: add, sub, rsub (c - x), mul, div, rdiv (c / x), pow, rpow (c ** x), floordiv,
    max / min (clamp), fmod, remainder."""
    if fn not in SCALAR:
        raise ValueError(f"scalar fn {fn!r}")
    return Scalar(fn, value)


UNARY = {
    "exp": torch.exp, "log": torch.log, "sqrt": torch.sqrt, "rsqrt": torch.rsqrt, "abs": torch.abs, "neg": torch.neg,
    "sin": torch.sin, "cos": torch.cos, "reciprocal": torch.reciprocal, "square": torch.square, "sign": torch.sign,
    "floor": torch.floor, "ceil": torch.ceil, "round": torch.round, "erf": torch.erf, "log1p": torch.log1p,
    "expm1": torch.expm1, "sigmoid": torch.sigmoid, "tanh": torch.tanh, "atan": torch.atan, "log2": torch.log2,
    "real": torch.real, "imag": torch.imag, "angle": torch.angle, "conj": torch.conj_physical,
    "logical_not": torch.logical_not,
}  # fmt: skip


@op("unary", ANY, space={"fn": list(UNARY)}, tags=P, source="torch elementwise functions")
def _unary(dims, kind, fn):
    """An elementwise torch function without arguments (exp, log, sqrt, rsqrt, abs, erf, ...)."""
    if fn not in UNARY:
        raise ValueError(f"unary fn {fn!r}")
    return Fn(fn, UNARY[fn])


class Cast(nn.Module):
    """x.to(dtype): a mask made float before arithmetic (True + True is True for bool, 2 for float)."""

    def __init__(self, dtype):
        super().__init__()
        self.dtype = str(dtype)
        getattr(torch, self.dtype)  # a torch dtype name, checked when built

    def forward(self, x):
        return x.to(getattr(torch, self.dtype))

    def extra_repr(self):
        return self.dtype


@op(
    "cast",
    ANY,
    space={"dtype": ["float32", "int64", "bool"]},
    tags=P,
    source="torch.Tensor.to(dtype)",
)
def _cast(dims, kind, dtype):
    """Change the element type (float32, float64, int64, bool, ...); the shape stays."""
    if not isinstance(getattr(torch, str(dtype), None), torch.dtype):
        raise ValueError(f"cast dtype {dtype!r}: a torch dtype name (float32, int64, bool, ...)")  # noqa: TRY004
    return Cast(dtype)


@op("clamp", ANY, space={"min": [None, 0.0], "max": [None, 6.0]}, tags=P, source="torch.clamp")
def _clamp(dims, kind, min, max):
    """Clip to [min, max] (either may be None)."""
    return Fn("clamp", torch.clamp, min=min, max=max)


@op(
    "normalize",
    ANY,
    space={"p": [2.0], "axis": [1], "eps": [1e-12]},
    tags=P,
    source="torch.nn.functional.normalize",
)
def _normalize(dims, kind, p, axis, eps):
    """Divide by the p-norm along one axis."""
    return Fn(
        "normalize", normalize, p=float(p), dim=_norm_axis(axis, len(dims) + 1), eps=float(eps)
    )


@op(
    "roll",
    ANY,
    space={"shifts": [[1]], "axes": [[2]]},
    tags=P,
    source="torch.roll (Swin's shifted windows)",
)
def _roll(dims, kind, shifts, axes):
    """Cyclic shift along axes."""
    return Fn(
        "roll",
        torch.roll,
        shifts=tuple(int(s) for s in shifts),
        dims=tuple(_norm_axis(a, len(dims) + 1) for a in axes),
    )


@op("flip", ANY, space={"axes": [[2]]}, tags=P, source="torch.flip")
def _flip(dims, kind, axes):
    """Reverse the order along axes."""
    return Fn("flip", torch.flip, dims=tuple(_norm_axis(a, len(dims) + 1) for a in axes))


@op("cumsum", ANY, space={"axis": [1]}, tags=P, source="torch.cumsum")
def _cumsum(dims, kind, axis):
    """Cumulative sum along an axis."""
    return Fn("cumsum", torch.cumsum, dim=_norm_axis(axis, len(dims) + 1))


@op("fft", ANY, space={"fn": ["rfft", "irfft", "fft", "ifft", "rfft2", "irfft2", "fft2", "ifft2"], "axes": [[-1]],
                       "norm": ["backward", "ortho", "forward"], "size": [None]},
    tags=P, source="torch.fft")  # fmt: skip
def _fft(dims, kind, fn, axes, norm, size):
    """A torch.fft transform over the given axes (complex tensors stay complex)."""
    if fn not in ("rfft", "irfft", "fft", "ifft", "rfft2", "irfft2", "fft2", "ifft2"):
        raise ValueError(f"fft fn {fn!r}")
    ax = tuple(_norm_axis(a, len(dims) + 1) for a in axes)
    return FFT(
        fn, ax, norm, None if size is None else (tuple(size) if fn.endswith("2") else int(size))
    )


class FFT(nn.Module):
    """A torch.fft transform with fixed axes / norm / size."""

    def __init__(self, fn, axes, norm, size=None):
        super().__init__()
        self.fn, self.axes, self.norm, self.size = fn, tuple(axes), norm, size

    def forward(self, x):
        f = getattr(torch.fft, self.fn)
        if self.fn.endswith("2"):
            return f(x, s=self.size, dim=self.axes, norm=self.norm)
        return f(x, n=self.size, dim=self.axes[0], norm=self.norm)


# ----------------------------------------------------------------------------- learned tensors


class Param(nn.Module):
    """A learned tensor (a class token, a position embedding, a layer-scale vector): a graph node
    with no input; merges broadcast it against the batch."""

    def __init__(self, shape, init):
        super().__init__()
        t = torch.zeros(shape)
        if init == "normal":
            nn.init.trunc_normal_(t, std=0.02)
        elif init == "ones":
            t.fill_(1.0)
        elif isinstance(init, int | float):
            t.fill_(float(init))
        self.weight = nn.Parameter(t)

    def forward(self, x=None):
        return self.weight

    def extra_repr(self):
        return f"shape={tuple(self.weight.shape)}"


class Buffer(nn.Module):
    """A constant tensor of the network (not learned): saved with the weights, copied by verify."""

    def __init__(self, shape, dtype="float32"):
        super().__init__()
        self.register_buffer("value", torch.zeros(shape, dtype=getattr(torch, dtype)))

    def forward(self, x=None):
        return self.value


def param_module(shape, init="normal", learned=True, dtype="float32"):
    shape = tuple(int(s) for s in shape)
    return Param(shape, init) if learned else Buffer(shape, dtype)


# ----------------------------------------------------------------------------- merges (several inputs)


def _sdpa(q, k, v, causal=False, scale=None, mask=None):
    return F.scaled_dot_product_attention(
        q, k, v, attn_mask=mask, is_causal=bool(causal), scale=scale
    )


class MHA(nn.Module):
    """torch.nn.MultiheadAttention returning the attention output only (query, key, value)."""

    def __init__(
        self,
        dim,
        heads,
        bias=True,
        kdim=None,
        vdim=None,
        batch_first=True,
        add_bias_kv=False,
        add_zero_attn=False,
    ):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, bias=bias, kdim=kdim, vdim=vdim, batch_first=batch_first,
                                          add_bias_kv=add_bias_kv, add_zero_attn=add_zero_attn)  # fmt: skip

    def forward(self, q, k, v):
        return self.attn(q, k, v, need_weights=False)[0]


MERGE_FNS = {
    "add": lambda xs, a: _fold(xs, torch.add), "mul": lambda xs, a: _fold(xs, torch.mul),
    "sub": lambda xs, a: xs[0] - xs[1], "div": lambda xs, a: xs[0] / xs[1],
    "maximum": lambda xs, a: _fold(xs, torch.maximum), "minimum": lambda xs, a: _fold(xs, torch.minimum),
    "matmul": lambda xs, a: torch.matmul(xs[0], xs[1]),
    "concat": lambda xs, a: torch.cat(_batch(xs), a.get("axis", 1)),
    "stack": lambda xs, a: torch.stack(_batch(xs), a.get("axis", 1)),
    "attention": lambda xs, a: _sdpa(*xs[:3], a.get("causal", False), a.get("scale"), xs[3] if len(xs) > 3 else None),
    "where": lambda xs, a: torch.where(xs[0].bool(), xs[1], xs[2]),
    "pow2": lambda xs, a: torch.pow(xs[0], xs[1]),
    "complex": lambda xs, a: torch.complex(xs[0], xs[1]),
    "einsum": lambda xs, a: torch.einsum(a["equation"], *xs),
    "linear_fn": lambda xs, a: F.linear(xs[0], xs[1], xs[2] if len(xs) > 2 else None),
    "compare": lambda xs, a: getattr(torch, a["fn"])(xs[0], xs[1]),
    "conv_fn": lambda xs, a: _conv_fn(xs, a),
}  # fmt: skip


def _conv_fn(xs, a):
    """F.conv1d/2d/3d with weights that are inputs of the node (computed from parameters)."""
    f = (F.conv1d, F.conv2d, F.conv3d)[xs[0].dim() - 3]
    pad = a.get("padding", 0)
    return f(xs[0], xs[1], xs[2] if len(xs) > 2 else None, a.get("stride", 1), pad if isinstance(pad, str) else tuple(pad)
             if isinstance(pad, list) else pad, a.get("dilation", 1), a.get("groups", 1))  # fmt: skip


MERGE_ARITY = {
    "sub": 2,
    "div": 2,
    "matmul": 2,
    "attention": (3, 4),
    "where": 3,
    "pow2": 2,
    "complex": 2,
    "linear_fn": (2, 3),
    "conv_fn": (2, 3),
}


def _fold(xs, f):
    y = xs[0]
    for t in xs[1:]:
        y = f(y, t)
    return y


def _batch(xs):
    """Concatenating a learned tensor (batch 1) with a batch: expand it (the class token)."""
    b = max(x.shape[0] for x in xs)
    return [x.expand(b, *x.shape[1:]) if x.shape[0] == 1 and b > 1 else x for x in xs]


class Merge(nn.Module):
    """A node with several inputs: broadcasting arithmetic, concat / stack on an axis, matmul,
    scaled dot-product attention, multi-head attention (`mha`, with its weights)."""

    multi = True

    def __init__(self, how, args=None, mha=None):
        super().__init__()
        self.how, self.args = how, dict(args or {})
        self.mha = mha

    def forward(self, *xs):
        if self.how == "mha":
            return self.mha(*xs[:3]) if len(xs) >= 3 else self.mha(xs[0], xs[0], xs[0])
        return MERGE_FNS[self.how](list(xs), self.args)

    def extra_repr(self):
        return f"{self.how}, {self.args}" if self.args else self.how


def merge_module(how, args, in_dims):
    """(Merge module) for a graph node with several inputs; in_dims: the inputs' shapes (no batch)."""
    if how == "mha":
        a = dict(args)
        q = in_dims[0]
        mha = MHA(int(a.pop("dim", q[-1])), int(a.pop("heads")), bool(a.pop("bias", True)), a.pop("kdim", None),
                  a.pop("vdim", None), bool(a.pop("batch_first", True)), bool(a.pop("add_bias_kv", False)),
                  bool(a.pop("add_zero_attn", False)))  # fmt: skip
        if a:
            raise ValueError(f"mha: unknown argument(s) {sorted(a)}")
        return Merge("mha", {}, mha)
    if how not in MERGE_FNS:
        raise ValueError(f"unknown merge {how!r}")
    n = MERGE_ARITY.get(how)
    if n is not None and len(in_dims) not in ((n,) if isinstance(n, int) else n):
        raise ValueError(f"{how} takes {n} inputs, got {len(in_dims)}")
    return Merge(how, args)


MERGES = (*MERGE_FNS, "mha")


# ----------------------------------------------------------------------------- sliding windows (v1.8.1)


class UnfoldAxis(nn.Module):
    """Tensor.unfold: windows of `size` every `step` along `axis`, as a new last axis."""

    def __init__(self, axis, size, step):
        super().__init__()
        self.axis, self.size, self.step = int(axis), int(size), int(step)

    def forward(self, x):
        return x.unfold(self.axis, self.size, self.step)

    def extra_repr(self):
        return f"axis={self.axis}, size={self.size}, step={self.step}"


@op("unfold_axis", KINDS, "nd", space={"axis": [2], "size": [2], "step": [1]}, tags=P,
    source="torch.Tensor.unfold (HaloNet's halo windows)")  # fmt: skip
def _unfold_axis(dims, kind, axis, size, step):
    """Sliding windows along one axis (not the batch): (..., L, ...) -> (..., n, ..., size)."""
    ax = _norm_axis(axis, len(dims) + 1)
    if ax == 0:
        raise ValueError("unfold_axis cannot slide over the batch axis")
    if not 0 < int(size) <= dims[ax - 1] or int(step) < 1:
        raise ValueError(f"unfold_axis: window {size} step {step} on an axis of {dims[ax - 1]}")
    return UnfoldAxis(ax, size, step)


@op("im2col", KINDS, "nd", space={"k": [3], "dilation": [1], "pad": [0], "s": [1]}, tags=P,
    source="torch.nn.functional.unfold (TNT, VOLO outlook attention)")  # fmt: skip
def _im2col(dims, kind, k, dilation, pad, s):
    """(C, H, W) -> (C*kh*kw, L): every k x k patch as a column."""
    if len(dims) != 3:
        raise ValueError(f"im2col takes a (C, H, W) map, got {tuple(dims)}")
    return Fn("im2col", F.unfold, kernel_size=_pair(k), dilation=_pair(dilation), padding=_pair(pad),
              stride=_pair(s))  # fmt: skip


@op("col2im", KINDS, "map", space={"size": [[8, 8]], "k": [3], "dilation": [1], "pad": [0], "s": [1]}, tags=P,
    source="torch.nn.functional.fold (VOLO outlook attention)")  # fmt: skip
def _col2im(dims, kind, size, k, dilation, pad, s):
    """(C*kh*kw, L) -> (C, H, W): columns summed back into an H x W map (the inverse layout of im2col)."""
    if len(dims) != 2:
        raise ValueError(f"col2im takes (C*kh*kw, L), got {tuple(dims)}")
    return Fn("col2im", F.fold, output_size=_pair(size), kernel_size=_pair(k), dilation=_pair(dilation),
              padding=_pair(pad), stride=_pair(s))  # fmt: skip


def _pair(v):
    return tuple(int(x) for x in v) if isinstance(v, tuple | list) else (int(v), int(v))
