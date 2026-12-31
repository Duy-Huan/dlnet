"""Loss functions by name (`train.loss` in the config). Add yours to `LOSSES`: a class without
arguments whose `forward(estimate, truth)` takes two tensors (n, bands, rows, cols)."""

from __future__ import annotations

from torch import nn

LOSSES: dict[str, type[nn.Module]] = {
    "l1": nn.L1Loss,  # the usual loss of super-resolution since EDSR (Lim et al., CVPR Workshops 2017)
    "mse": nn.MSELoss,
}


def build_loss(name: str) -> nn.Module:
    if name not in LOSSES:
        raise ValueError(f"unknown loss {name!r}; known: {', '.join(sorted(LOSSES))}")
    return LOSSES[name]()
