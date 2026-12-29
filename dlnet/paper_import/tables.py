"""Tables of torch functions and the small helpers that read traced nodes."""

from __future__ import annotations

import torch

from .errors import ImportUnsupported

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


# The options of every function a card can write, in torch's order. "!x": the card has no place for
# x, so any value but the default is refused; "*x": keyword only. An option not listed is refused
# as well (`_bind`): the importer must never drop an argument without a word.
_OPTIONS = {
    "add radd iadd sub isub rsub": "input other *alpha",
    "mul rmul imul matmul bmm maximum minimum gt lt ge le eq ne": "input other",
    "truediv div itruediv": "input other *rounding_mode",
    "pow": "input exponent",
    "cat concat concatenate stack": "tensors dim",
    " ".join(FUNC_ACT): "input inplace",
    "gelu": "input *approximate",
    "leaky_relu": "input negative_slope inplace",
    "elu celu": "input alpha inplace",
    "softplus": "input beta threshold",
    "hardtanh": "input min_val max_val inplace",
    "softmax log_softmax": "input dim _stacklevel !dtype",
    "clamp clip": "input min max",
    "clamp_min": "input min",
    "clamp_max": "input max",
    " ".join(UNARY_F) + " invert logical_not": "input !decimals",
    "flatten": "input start_dim end_dim",
    "transpose swapaxes": "input dim0 dim1",
    "unsqueeze squeeze glu unbind": "input dim",
    "cumsum": "input dim !dtype",
    "norm": "input p dim keepdim !out !dtype",
    "vector_norm linalg_vector_norm": "input ord dim keepdim !dtype",
    "mean sum": "input dim keepdim !dtype",
    "amax amin logsumexp max min": "input dim keepdim",
    "std var": "input dim unbiased keepdim *correction",
    "adaptive_avg_pool1d adaptive_avg_pool2d adaptive_avg_pool3d adaptive_max_pool2d": "input output_size !return_indices",
    "max_pool1d max_pool2d max_pool3d": "input kernel_size stride padding dilation ceil_mode !return_indices",
    "avg_pool1d avg_pool2d avg_pool3d": "input kernel_size stride padding ceil_mode count_include_pad divisor_override",
    "interpolate upsample": "input size scale_factor mode align_corners recompute_scale_factor antialias",
    "pad": "input pad mode value",
    "roll": "input shifts dims",
    "normalize": "input p dim eps",
    # (dropout does nothing at inference, here as for nn.Dropout)
    "scaled_dot_product_attention": "query key value attn_mask dropout_p is_causal scale !enable_gqa",
    "where": "condition input other",
    "layer_norm": "input normalized_shape weight bias eps cudnn_enabled",
    "rms_norm": "input normalized_shape weight eps",
    "linear": "input weight bias",
    "conv1d conv2d conv3d": "input weight bias stride padding dilation groups",
    "batch_norm": "input running_mean running_var weight bias training momentum eps",
    "group_norm": "input num_groups weight bias eps cudnn_enabled",
    "addcmul": "input tensor1 tensor2 *value",
    "repeat_interleave": "input repeats dim output_size",
    "Tensor.unfold": "input dimension size step",
    "unfold": "input kernel_size dilation padding stride",
    "fold": "input output_size kernel_size dilation padding stride",
    "unflatten": "input dim sizes",
    "chunk": "input chunks dim",
    "split": "input split_size_or_sections dim",
}  # fmt: skip
OPTIONS = {f: names.split() for fs, names in _OPTIONS.items() for f in fs.split()}
SAME_OPTION = {
    "self": "input", "x": "input", "axis": "dim", "keepdims": "keepdim", "mat2": "other", "axis0": "dim0", "axis1": "dim1",
    "split_size": "split_size_or_sections",
}  # fmt: skip


def _bind(n, vals) -> None:
    """Put the arguments of a call in torch's order (a keyword becomes positional where nothing is
    missing before it) and refuse an option the card cannot express."""
    f = _fname(n).rstrip("_")
    f = "Tensor.unfold" if f == "unfold" and n.op == "call_method" else f
    names = OPTIONS.get(f)
    if names is None:  # shapes and dtypes: read from the value of the run
        return
    places = [k for k in names if k[0] != "*"]
    args, kwargs = list(n.args), {SAME_OPTION.get(k, k): v for k, v in n.kwargs.items()}

    def refuse(key, v):
        if key == "dtype" and args and isinstance(args[0], torch.fx.Node):
            v = None if v == vals[args[0].name].dtype else v  # the input has it already
        if v is not None and v is not False and v != 0:
            raise ImportUnsupported(f"{n.name}: {f}({key}={v}) has no card equivalent")

    for i, v in enumerate(args):
        key = places[i] if i < len(places) else f"argument {i + 1}"
        if key[0] == "!" or i >= len(places) or isinstance(v, torch.dtype):
            refuse("dtype" if isinstance(v, torch.dtype) else key.lstrip("!"), v)
    for k, v in kwargs.items():
        if k not in names and f"*{k}" not in names:
            refuse(k, v)
    while len(args) < len(places) and places[len(args)].lstrip("!") in kwargs:
        args.append(kwargs.pop(places[len(args)].lstrip("!")))
    n.args, n.kwargs = tuple(args), kwargs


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
