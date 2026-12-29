"""Tensor-network layers ported from TensorLy-Torch (v2.10.0, tensor-network track).

Source: tensorly/tensorly-torch (BSD-3-Clause, commit 25c915d), `tltorch/functional/convolution.py`
(`tt_conv`), `tltorch/factorized_layers/tensor_contraction_layers.py` (TCL) and
`tltorch/factorized_layers/tensor_regression_layers.py` (TRL), rewritten in plain PyTorch for 2-D
maps without the TensorLy dependency. Written for DLNet's typed grammar: the input shape comes from
the builder, so a layer's factors are sized for it.

- tt_conv, module axis: computation by a Tensor-Train kernel. The k x k kernel
  W[o, c, i, j] = sum G0[c, a] G1[a, i, b] G2[b, j, d] G3[d, o] is run as 1x1 (C -> r1),
  (k x 1) convolution (r1 -> r2), (1 x k) convolution (r2 -> r3), 1x1 (r3 -> C): the TT convolution
  of tltorch (Garipov et al., "Ultimate tensorization", 2016, arXiv:1611.03214, as implemented by
  Kossaifi et al., "TensorLy-Torch"). Unlike the depthwise CP convolution `cp_conv`, every spatial
  step mixes ranks.
- tcl, module axis: routing by mode-wise contraction. Every mode (channels, height, width) is
  projected to a smaller size with its own factor, y = x x_1 U_1 x_2 U_2 x_3 U_3 (Kossaifi et al.,
  "Tensor contraction layers for parsimonious deep nets", CVPRW 2017).
- tensor_regression, module axis: output through a low-rank weight tensor. The whole feature map
  (C, H, W) is contracted with a weight W[c, h, w, out] held in CP, Tucker or Tensor-Train form
  (Kossaifi et al., "Tensor regression networks", JMLR 2020). Differences from tltorch, on purpose:
  initialisation is scaled so the output has unit variance for unit-variance input (tltorch draws
  the full tensor with std 1), the weight is rebuilt densely in `forward` (as tltorch does for CP
  and TT), and `tucker` takes one rank for every mode (capped by the mode size).

Cost: the dense rebuild in `tensor_regression` is C * H * W * out entries per call; FLOP counting
sees the contraction, not the factorised saving. Keep `out` small (a classification head).
"""

from __future__ import annotations

import math

import torch
from torch import nn

from .core import op

SRC = "tensorly/tensorly-torch"  # BSD-3-Clause, commit 25c915d


class TTConv(nn.Module):
    """k x k convolution with a Tensor-Train kernel, 'same' padding, channels in = channels out."""

    def __init__(self, c, r1, r2, r3, k):
        super().__init__()
        self.pw_in = nn.Conv2d(c, r1, 1, bias=False)
        self.conv_h = nn.Conv2d(r1, r2, (k, 1), padding=(k // 2, 0), bias=False)
        self.conv_w = nn.Conv2d(r2, r3, (1, k), padding=(0, k // 2), bias=False)
        self.pw_out = nn.Conv2d(r3, c, 1)

    def forward(self, x):
        return self.pw_out(self.conv_w(self.conv_h(self.pw_in(x))))


class TCL(nn.Module):
    """Mode-wise contraction (C, H, W) -> (r_c, r_h, r_w) with factors U_i of shape (r_i, s_i)."""

    def __init__(self, shape, ranks):
        super().__init__()
        self.order = len(shape)
        for i, (s, r) in enumerate(zip(shape, ranks, strict=True)):
            p = nn.Parameter(torch.empty(r, s))
            nn.init.kaiming_uniform_(p, a=math.sqrt(5))
            self.register_parameter(f"factor_{i}", p)

    def forward(self, x):
        for i in range(self.order):
            # under autocast x is float16 after the first contraction; tensordot does not mix dtypes
            u = getattr(self, f"factor_{i}").to(x.dtype)
            x = torch.movedim(torch.tensordot(x, u, dims=([i + 1], [1])), -1, i + 1)
        return x


class TensorRegression(nn.Module):
    """y = <x, W> + b with W[c, h, w, out] in CP, Tucker or Tensor-Train form (see the module doc)."""

    def __init__(self, shape, out, factorization, rank):
        super().__init__()
        self.fact, self.shape = factorization, (*shape, out)
        n = len(self.shape)
        std = 1 / math.sqrt(math.prod(shape))  # unit-variance output for unit-variance input
        if factorization == "cp":
            self.weights = nn.Parameter(torch.ones(rank))
            sf = (std / math.sqrt(rank)) ** (1 / n)
            self.factors = nn.ParameterList(
                [nn.Parameter(torch.randn(s, rank) * sf) for s in self.shape]
            )
        elif factorization == "tucker":
            ranks = [min(rank, s) for s in self.shape]
            sc = math.sqrt(math.prod(self.shape) / math.prod(ranks)) * std
            self.core = nn.Parameter(torch.randn(*ranks) * sc)
            self.factors = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(s, r) / math.sqrt(s))
                    for s, r in zip(self.shape, ranks, strict=True)
                ]
            )
        else:  # tt
            ranks = [1, *([rank] * (n - 1)), 1]
            sg = (std**2 / rank ** (n - 1)) ** (1 / (2 * n))
            self.factors = nn.ParameterList(
                [
                    nn.Parameter(torch.randn(ranks[i], s, ranks[i + 1]) * sg)
                    for i, s in enumerate(self.shape)
                ]
            )
        self.bias = nn.Parameter(torch.zeros(out))

    def full_weight(self):
        f = list(self.factors)
        if self.fact == "cp":
            return torch.einsum("r,ar,br,cr,or->abco", self.weights, *f)
        if self.fact == "tucker":
            return torch.einsum("pqrs,ap,bq,cr,os->abco", self.core, *f)
        return torch.einsum("xay,ybz,zcw,wou->abco", *f)

    def forward(self, x):
        w = self.full_weight().reshape(-1, self.shape[-1])
        return x.flatten(1) @ w + self.bias


@op("tt_conv", "map", space={"rank": [8, 16, 4], "k": [3, 5]}, tags={"block", "tensor"},
    source=f"{SRC} tltorch/functional/convolution.py tt_conv (TT kernel), commit 25c915d")  # fmt: skip
def _tt_conv(dims, kind, rank, k):
    """k x k convolution with a Tensor-Train kernel of rank `rank` (channels kept)."""
    if int(rank) < 1 or int(k) % 2 == 0 or int(k) < 1:
        raise ValueError("tt_conv needs rank >= 1 and an odd k")
    return TTConv(dims[0], int(rank), int(rank), int(rank), int(k))


@op("tcl", "map", space={"ratio": [0.5, 0.25]}, tags={"down", "tensor"},
    source=f"{SRC} tltorch/factorized_layers/tensor_contraction_layers.py TCL (Kossaifi et al., CVPRW 2017), commit 25c915d")  # fmt: skip
def _tcl(dims, kind, ratio):
    """Tensor contraction layer: every mode of (C, H, W) is projected to ceil(ratio * size)."""
    if not 0 < float(ratio) <= 1:
        raise ValueError("tcl needs 0 < ratio <= 1")
    return TCL(dims, [max(1, math.ceil(float(ratio) * s)) for s in dims])


@op("tensor_regression", "map", "vec",
    space={"out": [10, 64], "factorization": ["cp", "tucker", "tt"], "rank": [4, 8]},
    tags={"tensor"},
    source=f"{SRC} tltorch/factorized_layers/tensor_regression_layers.py TRL (Kossaifi et al., JMLR 2020), commit 25c915d")  # fmt: skip
def _tensor_regression(dims, kind, out, factorization, rank):
    """Tensor regression layer: the whole (C, H, W) map times a low-rank weight tensor -> `out` values."""
    if int(out) < 1 or int(rank) < 1 or factorization not in ("cp", "tucker", "tt"):
        raise ValueError(
            "tensor_regression needs out >= 1, rank >= 1 and factorization cp, tucker or tt"
        )
    return TensorRegression(tuple(dims), int(out), factorization, int(rank))
