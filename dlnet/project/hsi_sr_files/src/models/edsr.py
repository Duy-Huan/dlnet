"""A small EDSR-like network: the first trained baseline.

After Lim, Son, Kim, Nah and Lee, "Enhanced Deep Residual Networks for Single Image Super-Resolution",
CVPR Workshops 2017: residual blocks without batch normalisation and upsampling by pixel shuffle at
the end. Own short code. Two differences: it is much smaller, and it learns the difference to bicubic
interpolation (the residual idea of VDSR, Kim et al., CVPR 2016). The last layer starts at zero, so an
untrained network IS bicubic interpolation.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn
from torch.nn import functional as F


class ResBlock(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.first = nn.Conv2d(width, width, 3, padding=1)
        self.second = nn.Conv2d(width, width, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.second(F.relu(self.first(x)))


def _prime_factors(n: int) -> list[int]:
    out, p = [], 2
    while n > 1:
        while n % p == 0:
            out.append(p)
            n //= p
        p += 1
    return out


class SmallEDSR(nn.Module):
    def __init__(
        self, bands: int, scale: int, low: Callable, width: int = 64, blocks: int = 8
    ) -> None:
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(bands, width, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(width) for _ in range(blocks)])
        up: list[nn.Module] = []
        for p in _prime_factors(scale):  # x4 is two steps of x2, as in EDSR
            up += [nn.Conv2d(width, width * p**2, 3, padding=1), nn.PixelShuffle(p)]
        self.up = nn.Sequential(*up)
        self.tail = nn.Conv2d(width, bands, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)  # type: ignore[arg-type]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        h = self.head(x)
        return base + self.tail(self.up(h + self.body(h)))
