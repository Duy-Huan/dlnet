"""TabM architecture variants beyond the BatchEnsemble backbone (v2.10.0, tabular track).

Source: the `tabm` package (yandex-research/tabm, Apache-2.0, commit b53fd7cf2d9b; PyPI 0.0.3),
`MLPBackboneMiniEnsemble` and `MLPBackboneEnsemble` of `make_tabm_backbone`, written in plain PyTorch.
`tabm` (BatchEnsemble, arch_type "tabm") is in ops_modern.py; these are the other two arch types of the
paper (Gorishniy et al., ICLR 2025, arXiv:2410.24210):

- tabm_mini: k members that share every weight; the only non-shared parameters are one elementwise
  scaling of the input, (k, d_in), without bias (random-signs or normal initialisation).
- tabm_packed: k independent MLPs run in parallel (a LinearEnsemble per layer, no shared weight); the
  no-sharing end of the paper's comparison.

Both read (B, D) and emit (B, k, width), like `tabm`, so the ensemble head and the per-member loss apply.
Not taken: the numerical and categorical embedding wrappers of `tabm.TabM` (the zoo has `plr_embed`
and the grammar's own encoders), the non-ReLU activation option, `share_training_batches`.
"""

from __future__ import annotations

import torch
from torch import nn

from .core import op

SRC = "yandex-research/tabm b53fd7c tabm.py"


class LinearEnsemble(nn.Module):
    """tabm.LinearEnsemble: k independent linear layers, x (B, K, D) -> (B, K, D')."""

    def __init__(self, d_in, d_out, k):
        super().__init__()
        b = d_in**-0.5
        self.weight = nn.Parameter(torch.empty(k, d_in, d_out).uniform_(-b, b))
        self.bias = nn.Parameter(torch.empty(k, d_out).uniform_(-b, b))

    def forward(self, x):
        return (x.transpose(0, 1) @ self.weight).transpose(0, 1) + self.bias


class Scaling(nn.Module):
    """tabm.ElementwiseAffine without bias: x * weight, weight (k, d)."""

    def __init__(self, k, d, init):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(k, d))
        with torch.no_grad():
            if init == "random-signs":
                self.weight.bernoulli_(0.5).mul_(2).add_(-1)
            else:
                nn.init.normal_(self.weight)

    def forward(self, x):
        return x * self.weight


class TabMMiniBackbone(nn.Module):
    """tabm.MLPBackboneMiniEnsemble (arch_type "tabm-mini"): affine -> shared MLP, (B, D) -> (B, K, width)."""

    def __init__(self, d_in, k, width, depth, dropout, init="random-signs"):
        super().__init__()
        self.k = k
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Linear(d_in if i == 0 else width, width), nn.ReLU(), nn.Dropout(dropout)
            )
            for i in range(depth)
        )
        self.affine = Scaling(k, d_in, init)

    def forward(self, x):
        x = self.affine(x.unsqueeze(-2).expand(-1, self.k, -1))
        for b in self.blocks:
            x = b(x)
        return x


class TabMPackedBackbone(nn.Module):
    """tabm.MLPBackboneEnsemble (arch_type "tabm-packed"): k independent MLPs, (B, D) -> (B, K, width)."""

    def __init__(self, d_in, k, width, depth, dropout):
        super().__init__()
        self.k = k
        self.blocks = nn.ModuleList(
            nn.Sequential(
                LinearEnsemble(d_in if i == 0 else width, width, k), nn.ReLU(), nn.Dropout(dropout)
            )
            for i in range(depth)
        )

    def forward(self, x):
        x = x.unsqueeze(-2).expand(-1, self.k, -1)
        for b in self.blocks:
            x = b(x)
        return x


def _check(k, width, depth):
    if min(int(k), int(width), int(depth)) < 1:
        raise ValueError("TabM needs k, width and depth >= 1")


@op("tabm_mini", "vec", "seq",
    space={"k": [8, 16, 32], "width": [128, 256, 512], "depth": [2, 3], "dropout": [0.0, 0.1],
           "init": ["random-signs", "normal"]},
    tags={"ensemble"}, source=f"{SRC} MLPBackboneMiniEnsemble (TabM-mini, Gorishniy et al. ICLR 2025)")  # fmt: skip
def _tabm_mini(dims, kind, k=8, width=256, depth=3, dropout=0.1, init="random-signs"):
    """k members sharing every weight but one input scaling (TabM-mini); output (k, width)."""
    _check(k, width, depth)
    if init not in ("random-signs", "normal"):
        raise ValueError(f"tabm_mini: unknown init {init!r}")
    return TabMMiniBackbone(dims[0], int(k), int(width), int(depth), float(dropout), init)


@op("tabm_packed", "vec", "seq",
    space={"k": [4, 8, 16], "width": [64, 128, 256], "depth": [2, 3], "dropout": [0.0, 0.1]},
    tags={"ensemble"}, source=f"{SRC} MLPBackboneEnsemble (TabM-packed, Gorishniy et al. ICLR 2025)")  # fmt: skip
def _tabm_packed(dims, kind, k=8, width=128, depth=3, dropout=0.1):
    """k independent MLPs run in parallel (TabM-packed, no sharing); output (k, width)."""
    _check(k, width, depth)
    return TabMPackedBackbone(dims[0], int(k), int(width), int(depth), float(dropout))
