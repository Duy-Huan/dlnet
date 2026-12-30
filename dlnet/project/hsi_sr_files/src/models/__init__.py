"""Models: add a file per architecture and register it here.

YOUR MODEL GOES HERE. 1. Write `models/mynet.py` with a class

    class MyNet(nn.Module):
        def __init__(self, bands, scale, low, width=64): ...
        def forward(self, x): ...      # (n, bands, h, w) -> (n, bands, h * scale, w * scale)

`low(image)` is the known degradation, for methods with a data term (deep unfolding, plug and play);
a network that does not use it ignores the argument. 2. Import it below and add a line to `REGISTRY`.
3. Name it in the config of the experiment: `model: {name: mynet, mynet: {width: 64}}`.
The tests in `tests/test_models.py` then check it too.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from torch import nn

from .classical import BackProjection, Bicubic
from .edsr import SmallEDSR

REGISTRY: dict[str, type[nn.Module]] = {
    "bicubic": Bicubic,
    "back_projection": BackProjection,
    "small_edsr": SmallEDSR,
    # "mynet": MyNet,
}


def build_model(cfg: dict[str, Any], bands: int, scale: int, low: Callable) -> nn.Module:
    """The model named by `model.name`, with the options in the part of `model` that has its name."""
    name = cfg["model"]["name"]
    if name not in REGISTRY:
        raise ValueError(f"unknown model {name!r}; known: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](bands, scale, low, **(cfg["model"].get(name) or {}))
