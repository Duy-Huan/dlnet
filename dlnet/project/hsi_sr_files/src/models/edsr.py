"""A small EDSR-like network: the first trained baseline.

After Lim, Son, Kim, Nah and Lee, "Enhanced Deep Residual Networks for Single Image Super-Resolution",
CVPR Workshops 2017: residual blocks without batch normalisation and upsampling by pixel shuffle at
the end. Own short code. Two differences: it is much smaller, and it learns the difference to bicubic
interpolation (the residual idea of VDSR, Kim et al., CVPR 2016), or with `base: back_projection` the
difference to back-projection, which knows the blur. The last layer starts at zero, so an untrained
network IS that image.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from .classical import BackProjection, Bicubic

BASES: dict[str, type[nn.Module]] = {"bicubic": Bicubic, "back_projection": BackProjection}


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
        self, bands: int, scale: int, low: Callable, width: int = 64, blocks: int = 8,
        base: str = "bicubic",
    ) -> None:  # fmt: skip
        super().__init__()
        if base not in BASES:
            raise ValueError(
                f"model.small_edsr.base is {base!r}; known: {', '.join(sorted(BASES, reverse=True))}"
            )
        self.start = BASES[base](bands, scale, low)
        self.slow_start = base == "back_projection"  # the trainer makes these images once
        self.head = nn.Conv2d(bands, width, 3, padding=1)
        self.body = nn.Sequential(*[ResBlock(width) for _ in range(blocks)])
        up: list[nn.Module] = []
        for p in _prime_factors(scale):  # x4 is two steps of x2, as in EDSR
            up += [nn.Conv2d(width, width * p**2, 3, padding=1), nn.PixelShuffle(p)]
        self.up = nn.Sequential(*up)
        self.tail = nn.Conv2d(width, bands, 3, padding=1)
        nn.init.zeros_(self.tail.weight)
        nn.init.zeros_(self.tail.bias)  # type: ignore[arg-type]

    def fit(self, x: torch.Tensor, score: Callable[[torch.Tensor], Any]) -> None:
        """Back-projection picks its number of iterations on the validation region `x`."""
        if self.slow_start:
            self.start.fit(x, score)  # type: ignore[operator]

    def forward(self, x: torch.Tensor, start: torch.Tensor | None = None) -> torch.Tensor:
        """`start`: the image of `x` to start from, when it was made before."""
        if start is None:
            with torch.no_grad():
                start = self.start(x)
        h = self.head(x)
        return start + self.tail(self.up(h + self.body(h)))
