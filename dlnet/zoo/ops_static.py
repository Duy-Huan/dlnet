"""Static sub-graphs: computations on the network's own tensors only (the `static` card node).

Split out of ops_prim.py; `StaticExpr`, `static_module`, `STATIC_UNARY` and `STATIC_BINARY` stay
importable from there.
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

_ACT_SPECS: dict[str, tuple[str, tuple]] = {
    "relu": ("ReLU", ()), "relu6": ("ReLU6", ()), "leaky_relu": ("LeakyReLU", (0.01,)),
    "elu": ("ELU", (1.0,)), "selu": ("SELU", ()), "celu": ("CELU", (1.0,)),
    "gelu": ("GELU", ()), "gelu_tanh": ("GELU", ()), "silu": ("SiLU", ()),
    "mish": ("Mish", ()), "hardswish": ("Hardswish", ()), "hardsigmoid": ("Hardsigmoid", ()),
    "hardtanh": ("Hardtanh", (-1.0, 1.0)), "sigmoid": ("Sigmoid", ()), "tanh": ("Tanh", ()),
    "softplus": ("Softplus", (1.0, 20.0)), "softsign": ("Softsign", ()),
    "tanhshrink": ("Tanhshrink", ()), "logsigmoid": ("LogSigmoid", ()),
    "hardshrink": ("Hardshrink", (0.5,)), "softshrink": ("Softshrink", (0.5,)),
    "threshold": ("Threshold", (None, None)), "softmax": ("Softmax", (None,)),
    "log_softmax": ("LogSoftmax", (None,)), "glu": ("GLU", (-1,)), "identity": ("Identity", ()),
}  # fmt: skip


def _build_act(fn: str, a=None, b=None) -> nn.Module:
    if fn == "gelu_tanh":
        return nn.GELU(approximate="tanh")
    cls_name, defaults = _ACT_SPECS[fn]
    args = [
        d if v is None else (int(v) if fn in ("softmax", "log_softmax", "glu") else v)
        for v, d in zip((a, b)[: len(defaults)], defaults, strict=True)
    ]
    return getattr(nn, cls_name)(*args)


def _activation_table() -> dict:
    """Activation builders for StaticExpr layers (self-contained, no late relative import)."""
    return {k: partial(_build_act, k) for k in _ACT_SPECS}


STATIC_UNARY = {"exp": torch.exp, "sigmoid": torch.sigmoid, "log": torch.log, "log2": torch.log2, "sign": torch.sign,
                "sin": torch.sin, "cos": torch.cos,
                "abs": torch.abs, "sqrt": torch.sqrt, "neg": torch.neg, "tanh": torch.tanh, "relu": torch.relu,
                "contiguous": lambda t: t.contiguous(), "float": lambda t: t.float(), "long": lambda t: t.long()}  # fmt: skip
STATIC_BINARY = {"add": torch.add, "sub": torch.sub, "mul": torch.mul, "div": torch.div, "pow": torch.pow,
                 "rsub": lambda a, b: b - a, "rdiv": lambda a, b: b / a, "rpow": lambda a, b: torch.pow(b, a),
                 "matmul": torch.matmul}  # fmt: skip


def _idx(spec, vals=()):
    """A JSON index ([1, null, [0, 4, 2], "...", {"t": 1}]) -> a Python index for x[...];
    {"t": i} is the i-th input of the step (an integer tensor)."""
    out = []
    for s in spec:
        if isinstance(s, dict):
            out.append(vals[int(s["t"])])
        elif s is None:
            out.append(None)
        elif s == "...":
            out.append(Ellipsis)
        elif isinstance(s, list):
            out.append(slice(*s))
        else:
            out.append(int(s))
    return tuple(out)


def _tup(v):
    return tuple(int(x) for x in v) if isinstance(v, tuple | list) else int(v)


class StaticExpr(nn.Module):
    """A computation on the network's own tensors only (no input): e.g. a relative position bias
    gathered from a learned table with a constant index, or Swin v2's bias MLP. `tensors` are the
    learned parameters and constant buffers it reads (copied from the original model by verify);
    `program` is a list of steps, each reading earlier values by number (the tensors first):

        {"op": "index", "in": [0, 1]}                     a[b]   (b an integer tensor)
        {"op": "item", "in": [2], "index": [[0, 4], 1]}   a[0:4, 1]
        {"op": "reshape", "in": [2], "shape": [49, 49, -1]}   permute / transpose / unsqueeze /
        squeeze / flatten / expand: their torch arguments, with every axis counted
        {"op": "mul", "in": [3], "value": 16.0}           add / sub / mul / div / pow, with a constant or two values
        {"op": "sigmoid", "in": [4]}                      exp, sigmoid, log, sign, abs, sqrt, ...
        {"op": "clamp", "in": [4], "min": null, "max": 4.6}   softmax {"dim"}
        {"op": "linear", "in": [4], "layer": 0}           the layer `layers[0]` (linear / activation)
        {"op": "tile", "in": [0], "reps": [1, 2]}         Tensor.repeat; repeat_interleave {"repeats", "dim"};
        chunk {"chunks", "dim"} / split {"size", "dim"} / unbind {"dim"} (parts read with item [i]);
        pad {"pad", "value"}; interpolate {"size", "mode", "align_corners"}; batch_norm {"eps", "affine": [has weight, has bias]} (batch statistics)

    The value of the last step is the node's output."""

    def __init__(self, tensors, program, layers=()):
        super().__init__()
        self.program = [dict(s) for s in program]
        self.kinds = []
        for i, t in enumerate(tensors):
            shape, dtype = (
                tuple(int(s) for s in t["shape"]),
                getattr(torch, t.get("dtype", "float32")),
            )
            if "value" in t:  # a constant written in the card (not a weight): not saved, not copied
                self.register_buffer(
                    f"t{i}",
                    torch.as_tensor(t["value"], dtype=dtype).reshape(shape).clone(),
                    persistent=False,
                )
            elif t.get("learned", True):
                self.register_parameter(f"t{i}", nn.Parameter(torch.zeros(shape, dtype=dtype)))
            else:
                self.register_buffer(f"t{i}", torch.zeros(shape, dtype=dtype))
        self.n = len(tensors)
        self.layers = nn.ModuleList()
        for spec in layers:
            if spec["op"] == "linear":
                self.layers.append(
                    nn.Linear(int(spec["in"]), int(spec["out"]), bias=bool(spec.get("bias", True)))
                )
            elif spec["op"] == "activation":
                self.layers.append(_activation_table()[spec["fn"]](spec.get("a"), spec.get("b")))
            elif spec["op"] == "conv":
                conv = {1: nn.Conv1d, 2: nn.Conv2d, 3: nn.Conv3d}[int(spec.get("dims", 2))]
                pad = spec.get("padding", 0)
                self.layers.append(conv(int(spec["in"]), int(spec["out"]), _tup(spec["kernel"]),
                                        stride=_tup(spec.get("stride", 1)), dilation=_tup(spec.get("dilation", 1)),
                                        padding=pad if isinstance(pad, str) else _tup(pad),
                                        groups=int(spec.get("groups", 1)), bias=bool(spec.get("bias", True))))  # fmt: skip
            else:
                raise ValueError(f"static layer {spec['op']!r}: linear, conv or activation")

    def forward(self, *inputs):
        # inputs: the param / static nodes it reads (the network's weights, shared with other nodes);
        # then its own constants; then one value per step
        vals = [*inputs, *(getattr(self, f"t{i}") for i in range(self.n))]
        for s in self.program:
            a = [vals[i] for i in s["in"]]
            o = s["op"]
            if o == "index":
                y = a[0][a[1]]
            elif o == "item":
                ix = _idx(s["index"], a)
                y = a[0][ix[0]] if isinstance(a[0], tuple | list) else a[0][ix]  # a tuple: one part
            elif o == "chunk":
                y = torch.chunk(a[0], int(s["chunks"]), int(s.get("dim", 0)))
            elif o == "split":
                y = torch.split(a[0], s["size"], int(s.get("dim", 0)))
            elif o == "unbind":
                y = torch.unbind(a[0], int(s.get("dim", 0)))
            elif o == "reshape":
                y = a[0].reshape(*s["shape"])
            elif o == "permute":
                y = a[0].permute(*s["order"])
            elif o == "transpose":
                y = a[0].transpose(s["a"], s["b"])
            elif o == "unsqueeze":
                y = a[0].unsqueeze(s["axis"])
            elif o == "squeeze":
                ax = s.get("axis")  # None: every axis of length 1, as Tensor.squeeze()
                y = a[0].squeeze() if ax is None else a[0].squeeze(ax)
            elif o == "flatten":
                y = a[0].flatten(s.get("start", 0), s.get("end", -1))
            elif o == "expand":
                y = a[0].expand(*s["shape"])
            elif o in STATIC_BINARY:
                y = STATIC_BINARY[o](a[0], a[1] if len(a) > 1 else s["value"])
            elif o in STATIC_UNARY:
                y = STATIC_UNARY[o](a[0])
            elif o == "clamp":
                y = torch.clamp(a[0], s.get("min"), s.get("max"))
            elif o == "softmax":
                y = torch.softmax(a[0], s["dim"])
            elif o == "layer":
                y = self.layers[s["layer"]](a[0])
            elif o == "cat":
                y = torch.cat(a, s.get("dim", 0))
            elif o == "stack":
                y = torch.stack(a, s.get("dim", 0))
            elif o == "reduce":
                y = getattr(a[0], s["fn"])(s["dim"], keepdim=bool(s.get("keepdim", False)))
            elif o == "tile":
                y = a[0].repeat(*s["reps"])
            elif o == "repeat_interleave":
                y = a[0].repeat_interleave(int(s["repeats"]), int(s["dim"]))
            elif (
                o == "interpolate"
            ):  # the size of the import run (or its scale factor, as the original computed it)
                sf = s.get("scale_factor")
                y = F.interpolate(a[0], size=None if sf is not None else list(s["size"]), scale_factor=sf,
                                  mode=s.get("mode", "nearest"), align_corners=s.get("align_corners"),
                                  antialias=bool(s.get("antialias", False)))  # fmt: skip
            elif o == "pad":
                y = F.pad(a[0], list(s["pad"]), value=float(s.get("value", 0.0)))
            elif (
                o == "batch_norm"
            ):  # batch statistics over axis 1 (weight standardisation, NF-Nets)
                has = list(s.get("affine", [len(a) > 1, len(a) > 2]))
                wb = iter(a[1:])
                w, b = (next(wb) if has[0] else None), (next(wb) if has[1] else None)
                y = F.batch_norm(
                    a[0],
                    None,
                    None,
                    w,
                    b,
                    training=True,
                    momentum=0.0,
                    eps=float(s.get("eps", 1e-5)),
                )
            elif o == "zeros_like":
                y = torch.zeros_like(a[0])
            elif o == "ones_like":
                y = torch.ones_like(a[0])
            else:
                raise ValueError(f"static step {o!r}")
            vals.append(y)
        return vals[-1]


def static_module(args):
    for s in args["program"]:
        known = {"index", "item", "reshape", "permute", "transpose", "unsqueeze", "squeeze", "flatten", "expand",
                 "clamp", "softmax", "layer", "cat", "stack", "reduce", "zeros_like", "ones_like", "tile",
                 "repeat_interleave", "pad", "batch_norm", "interpolate", "chunk", "split", "unbind", *STATIC_BINARY, *STATIC_UNARY}  # fmt: skip
        if s.get("op") not in known:
            raise ValueError(f"static step {s.get('op')!r}; one of {sorted(known)}")
    return StaticExpr(args["tensors"], args["program"], args.get("layers") or ())
