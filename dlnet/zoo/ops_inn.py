"""Invertible affine-coupling block (v2.10.0, HSI extras): the detail encoder of CDDFuse, from the paper.

Source: Zhao et al., "CDDFuse: Correlation-Driven Dual-Branch Feature Decomposition for Multi-Modality
Image Fusion" (CVPR 2023, arXiv:2211.14461), eq. 4, written from the paper alone: the repository
(Zhaozixiang1228/MMIF-CDDFuse) has no licence file, so its code was not copied (it was not needed). The
paper specifies the coupling; it does not specify K, the channel split, or the inner mappings (it says
they "can be any mapping" and names a bottleneck residual block of MobileNetV2), so those are DLNet's
choices, listed below.

For layer k = 1..K, x = [x1 | x2] split at c = C / 2 channels:
    y2 = x2 + I1(x1)
    y1 = x1 * exp(I2(y2)) + I3(y2)
    out = [y1 | y2]
The block is invertible whatever I1, I2, I3 are: x1 = (y1 - I3(y2)) * exp(-I2(y2)), x2 = y2 - I1(x1)
(`inverse`, tested to float rounding).

DLNet's choices (not in the paper): each I is a 1x1 expansion (ReLU6), 3x3 depthwise (ReLU6) and 1x1
projection, with the expansion ratio as parameter (the MobileNetV2 inverted-residual layout without the
skip, which is meaningless between different widths); the exponent is soft-clamped,
exp(2 tanh(s / 2)), so that stacked layers cannot overflow (the paper writes a bare exp); the last projection of I1, I2 and I3
starts at zero, so every layer starts as the identity.
"""

from __future__ import annotations

import torch
from torch import nn

from .core import op

SRC = "CDDFuse (Zhao et al., CVPR 2023, arXiv:2211.14461) eq. 4, written from the paper"
CLAMP = 2.0


class Inner(nn.Module):
    """I_i: 1x1 expand (ReLU6), 3x3 depthwise (ReLU6), 1x1 project; c_in -> c_out."""

    def __init__(self, c_in, c_out, expand):
        super().__init__()
        h = c_in * expand
        self.body = nn.Sequential(
            nn.Conv2d(c_in, h, 1),
            nn.ReLU6(),
            nn.Conv2d(h, h, 3, padding=1, groups=h),
            nn.ReLU6(),
            nn.Conv2d(h, c_out, 1),
        )

    def forward(self, x):
        return self.body(x)


class CouplingLayer(nn.Module):
    """One invertible layer of eq. 4 on C channels (C even)."""

    def __init__(self, c, expand):
        super().__init__()
        self.c1 = c // 2
        c2 = c - self.c1
        self.i1, self.i2, self.i3 = (
            Inner(self.c1, c2, expand),
            Inner(c2, self.c1, expand),
            Inner(c2, self.c1, expand),
        )
        for m in (self.i1, self.i2, self.i3):  # start as the identity (scale exp(0) = 1)
            nn.init.zeros_(m.body[-1].weight)
            nn.init.zeros_(m.body[-1].bias)

    def scale(self, s):
        return torch.exp(CLAMP * torch.tanh(s / CLAMP))

    def forward(self, x):
        x1, x2 = x[:, : self.c1], x[:, self.c1 :]
        y2 = x2 + self.i1(x1)
        y1 = x1 * self.scale(self.i2(y2)) + self.i3(y2)
        return torch.cat([y1, y2], 1)

    def inverse(self, y):
        y1, y2 = y[:, : self.c1], y[:, self.c1 :]
        x1 = (y1 - self.i3(y2)) / self.scale(self.i2(y2))
        return torch.cat([x1, y2 - self.i1(x1)], 1)


class InvertibleBlock(nn.Module):
    """K stacked coupling layers."""

    def __init__(self, c, layers, expand):
        super().__init__()
        self.layers = nn.ModuleList(CouplingLayer(c, expand) for _ in range(layers))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def inverse(self, y):
        for layer in reversed(self.layers):
            y = layer.inverse(y)
        return y


@op(
    "inn_coupling_block",
    "map",
    space={"layers": [2, 3, 1], "expand": [2, 4]},
    tags={"block"},
    source=f"{SRC}; this repository",
)
def _inn(dims, kind, layers, expand):
    """K invertible affine-coupling layers (CDDFuse detail encoder, eq. 4); channels kept, exactly invertible."""
    if dims[0] % 2 or dims[0] < 2:
        raise ValueError(f"inn_coupling_block needs an even number of channels, got {dims[0]}")
    if int(layers) < 1 or int(expand) < 1:
        raise ValueError("inn_coupling_block needs layers >= 1 and expand >= 1")
    return InvertibleBlock(dims[0], int(layers), int(expand))
