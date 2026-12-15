"""Tables of torch functions and the small helpers that read traced nodes."""

from __future__ import annotations

import torch

# ----------------------------------------------------------------------------- functions and methods

FUNC_ACT = {
    "relu": "relu", "relu6": "relu6", "silu": "silu", "sigmoid": "sigmoid", "tanh": "tanh", "hardswish": "hardswish",
    "hardsigmoid": "hardsigmoid", "mish": "mish", "selu": "selu", "softsign": "softsign", "logsigmoid": "logsigmoid",
}  # fmt: skip
UNARY_F = ("exp", "log", "sqrt", "rsqrt", "abs", "neg", "sin", "cos", "reciprocal", "square", "sign", "floor", "ceil",
           "round", "erf", "log1p", "expm1", "atan", "log2")  # fmt: skip
CAST_F = (
    "float",
    "to",
    "type_as",
    "type",
    "double",
    "long",
    "int",
    "bool",
    "half",
)  # dtype conversions
ALIAS_F = ("contiguous", "clone", "detach", "dropout", "dropout1d", "dropout2d", "dropout3d", "alpha_dropout",
           "stochastic_depth", "drop_path", "requires_grad_")  # fmt: skip
MERGE_USERS = ("add", "iadd", "radd", "sub", "rsub", "mul", "imul", "rmul", "truediv", "div", "cat", "concat", "stack",
               "matmul", "bmm", "scaled_dot_product_attention", "where", "maximum", "minimum", "einsum")  # fmt: skip
SIDECAR_MIN = 4096  # constants larger than this go to <card>.constants.npz instead of the YAML
INLINE_MAX = (
    8_000_000  # values of a constant tensor written with the card or its .constants.npz sidecar
)
NON_TENSOR = (
    int,
    float,
    bool,
    str,
    type(None),
    torch.Size,
    torch.dtype,
    torch.device,
    slice,
    type(Ellipsis),
)


def _const(t: torch.Tensor):
    """The values of a constant for the card: a list, or an array when large (it goes to the
    .constants.npz sidecar; a list of millions of Python numbers would take gigabytes)."""
    t = t.detach().cpu()
    return t.tolist() if t.numel() <= SIDECAR_MIN else t.numpy().copy()


def _has_tensor(v) -> bool:
    return isinstance(v, torch.Tensor) or (
        isinstance(v, tuple | list) and any(isinstance(x, torch.Tensor) for x in v)
    )


def _fname(n):
    if n.op == "call_method":
        return n.target
    t = n.target
    name = getattr(t, "__name__", str(t))
    return name.strip("_")


def _arg(n, i, key, default=None):
    if len(n.args) > i:
        return n.args[i]
    return n.kwargs.get(key, default)
