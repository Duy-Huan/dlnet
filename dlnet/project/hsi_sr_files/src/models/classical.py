"""The two opponents without training: every claim of the thesis is made against both."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch import nn

from ..lib import hsi_sr_data, hsi_sr_ref


class Bicubic(nn.Module):
    """Bicubic interpolation. It knows nothing about the blur."""

    def __init__(self, bands: int, scale: int, low: Callable) -> None:
        super().__init__()
        self.scale = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return hsi_sr_data.upsample(x, self.scale, "bicubic")


class BackProjection(nn.Module):
    """Iterative back-projection (Irani and Peleg, CVGIP: Graphical Models and Image Processing 53(3),
    1991; `lib/hsi_sr_ref.py`): it knows the degradation, so it is the fairer opponent of a network
    trained on that degradation. `fit` picks the number of iterations on the validation region."""

    steps: torch.Tensor

    def __init__(self, bands: int, scale: int, low: Callable) -> None:
        super().__init__()
        self.scale, self.low = scale, low
        self.register_buffer("steps", torch.tensor(0))

    @torch.no_grad()
    def fit(self, x: torch.Tensor, score: Callable[[torch.Tensor], Any]) -> None:
        """`score(estimate)`: higher is better."""
        best = None
        tries = hsi_sr_ref.back_project(x, self.scale, self.low, hsi_sr_ref.STEPS[-1])
        for n, estimate in enumerate(tries):
            if n in hsi_sr_ref.STEPS:
                value = score(estimate)
                if best is None or value > best:
                    best = value
                    self.steps.fill_(n)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        *_, out = hsi_sr_ref.back_project(x, self.scale, self.low, int(self.steps))
        return out
