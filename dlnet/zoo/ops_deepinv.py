"""Restoration denoisers ported from DeepInverse (v2.10.0, inverse-problem track).

Source: deepinv/deepinv (BSD-3-Clause, commit 4379445), `deepinv/models/dncnn.py` and
`deepinv/models/drunet.py`, rewritten in plain PyTorch for 2-D maps (kind `map`, shape kept).
State-dict keys are those of the original modules, so scripts/verify_deepinv.py copies weights by
name with `strict=True`. Both are denoisers, the building block of plug-and-play and unrolled
solvers (a learned proximal step, cf. `sr_pg_stage` of the hybrid line).

- dncnn_block, module axis: computation by a residual convolution stack. Conv-ReLU, depth - 2
  Conv(-norm)-ReLU, Conv, plus the input (Zhang et al., "Beyond a Gaussian denoiser", IEEE TIP 2017,
  arXiv:1608.03981). Like deepinv, no normalisation by default (`norm` = none | batch | instance).
- drunet_body, module axis: multi-scale computation, 4-scale U-Net of bias-free residual blocks
  (conv-ReLU-conv + skip), 2x2 stride-2 convolution down, 2x2 transposed convolution up, additive
  skips between scales (Zhang et al., "Plug-and-play image restoration with deep denoiser prior",
  IEEE TPAMI 2021, arXiv:2008.13751). Differences from DeepInverse's DRUNet, on purpose: the noise
  level channel is not an input (the typed grammar passes one tensor), so this is the blind
  variant, and sizes that are not a multiple of 8 are padded (replicate) and cropped instead of
  deepinv's `test_pad` / `test_onesplit`. The bias-free, norm-free network is positively
  homogeneous, f(a x) = a f(x).

Cost: convolutions only; FLOP counting sees all of it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .core import op

BLOCK = {"block"}
SRC = "deepinv/deepinv"  # BSD-3-Clause, commit 4379445


def pad_to_multiple(x: torch.Tensor, m: int) -> torch.Tensor:
    """Replicate-pad the bottom and right edges so both spatial sizes are multiples of m."""
    ph, pw = -x.shape[-2] % m, -x.shape[-1] % m
    return F.pad(x, (0, pw, 0, ph), mode="replicate") if ph or pw else x


class DnCNN(nn.Module):
    def __init__(self, c, depth, nf, norm):
        super().__init__()
        self.in_conv = nn.Conv2d(c, nf, 3, padding=1)
        self.conv_list = nn.ModuleList([nn.Conv2d(nf, nf, 3, padding=1) for _ in range(depth - 2)])
        self.out_conv = nn.Conv2d(nf, c, 3, padding=1)
        make = {
            "none": lambda n: nn.Identity(),
            "batch": nn.BatchNorm2d,
            "instance": nn.InstanceNorm2d,
        }[norm]
        self.norm_list = nn.ModuleList([make(nf) for _ in range(depth - 2)])
        self.relu = nn.ReLU(inplace=True)
        self.apply(_kaiming)

    def forward(self, x):
        h = self.relu(self.in_conv(x))
        for conv, norm in zip(self.conv_list, self.norm_list, strict=True):
            h = self.relu(norm(conv(h)))
        return self.out_conv(h) + x


def _kaiming(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, a=0, mode="fan_in")


class ResBlock(nn.Module):
    """x + conv(relu(conv(x))), bias-free."""

    def __init__(self, c):
        super().__init__()
        self.res = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(c, c, 3, padding=1, bias=False),
        )  # fmt: skip

    def forward(self, x):
        return x + self.res(x)


class DRUNet(nn.Module):
    def __init__(self, c, nc0, nb):
        super().__init__()
        nc = [nc0 * 2**i for i in range(4)]
        blocks = lambda w: [ResBlock(w) for _ in range(nb)]
        self.m_head = nn.Conv2d(c, nc[0], 3, padding=1, bias=False)
        for i in range(3):
            setattr(self, f"m_down{i + 1}", nn.Sequential(
                *blocks(nc[i]), nn.Conv2d(nc[i], nc[i + 1], 2, stride=2, bias=False)))  # fmt: skip
            setattr(self, f"m_up{3 - i}", nn.Sequential(
                nn.ConvTranspose2d(nc[3 - i], nc[2 - i], 2, stride=2, bias=False),
                *blocks(nc[2 - i])))  # fmt: skip
        # deepinv's `sequential` returns a single module unwrapped: keep its state-dict keys
        self.m_body = ResBlock(nc[3]) if nb == 1 else nn.Sequential(*blocks(nc[3]))
        self.m_tail = nn.Conv2d(nc[0], c, 3, padding=1, bias=False)
        self.apply(_orthogonal)

    def forward(self, x):
        h, w = x.shape[-2:]
        x0 = pad_to_multiple(x, 8)
        x1 = self.m_head(x0)
        x2 = self.m_down1(x1)
        x3 = self.m_down2(x2)
        x4 = self.m_down3(x3)
        y = self.m_body(x4)
        y = self.m_up3(y + x4)
        y = self.m_up2(y + x3)
        y = self.m_up1(y + x2)
        return self.m_tail(y + x1)[..., :h, :w]


def _orthogonal(m):
    if isinstance(m, nn.Conv2d | nn.ConvTranspose2d):
        nn.init.orthogonal_(m.weight, gain=0.2)


@op("dncnn_block", "map", space={"depth": [6, 4, 8], "nf": [32, 64], "norm": ["none", "batch", "instance"]},
    tags=BLOCK, source=f"{SRC} deepinv/models/dncnn.py DnCNN (Zhang et al., IEEE TIP 2017), commit 4379445")  # fmt: skip
def _dncnn(dims, kind, depth, nf, norm):
    """Residual DnCNN denoiser: conv-ReLU, depth - 2 conv-(norm)-ReLU, conv, plus the input."""
    if int(depth) < 2 or int(nf) < 1 or norm not in ("none", "batch", "instance"):
        raise ValueError(
            "dncnn_block needs depth >= 2, nf >= 1 and norm one of none, batch, instance"
        )
    return DnCNN(dims[0], int(depth), int(nf), norm)


@op("drunet_body", "map", space={"nc0": [16, 32, 64], "nb": [1, 2, 4]}, tags=BLOCK,
    source=f"{SRC} deepinv/models/drunet.py DRUNet (Zhang et al., IEEE TPAMI 2021), commit 4379445, blind variant")  # fmt: skip
def _drunet(dims, kind, nc0, nb):
    """DRUNet body: 4-scale residual U-Net of bias-free blocks, channels nc0 * (1, 2, 4, 8)."""
    if int(nc0) < 1 or int(nb) < 1:
        raise ValueError("drunet_body needs nc0 >= 1 and nb >= 1")
    return DRUNet(dims[0], int(nc0), int(nb))
