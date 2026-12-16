"""HSI super-resolution, fusion line (v2.6.0): LR-HSI + HR-MSI fusion blocks.

Fusion super-resolution recovers a high-resolution hyperspectral cube from a low-resolution cube
(already upsampled to the high-resolution grid) and a high-resolution multispectral image (MSI) of
the same scene. The typed grammar passes ONE tensor, so the two inputs travel packed in channels:

    state = [ hsi (C channels) | msi (m channels) ]        (C + m channels, high-resolution grid)

Every fusion op updates the HSI part and carries the MSI part unchanged (`fusion_out` returns the
HSI part), so any number of them chain in a `seq`. The data protocol that produces the packed input
(the `--task fusion` of `hsi_sr_data.py`) is NOT part of this module: these ops are registered,
tested and outside the search grammar until that protocol exists (`reach.OUTSIDE_THE_GRAMMAR`).

Written from the papers (no code copied; the reference repositories for CDDFuse and MCNet carry no
licence). Module axes (agent.md 13.2: fusion blocks):
  - concatenation: `fuse_concat`    channel concatenation, then a 3x3 convolution (residual on HSI)
  - gating:        `fuse_gated`     gated multimodal unit (Arevalo et al. 2017, arXiv:1702.01992)
  - cross-attention: `fuse_cross_attn`  queries from the HSI, keys and values from the MSI, attention
                    across channels (the transposed attention of Restormer, Zamir et al., CVPR 2022,
                    arXiv:2111.09881, applied across the two modalities)
  - response-guided injection: `fuse_inject`  the observation model msi = R hsi (R: m x C spectral
                    response) as a data-consistency step: hsi <- hsi + eta R^T (msi - R hsi)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .core import op

FUSION = {"fusion"}


def pack_pair(hsi: torch.Tensor, msi: torch.Tensor) -> torch.Tensor:
    """(B, C, H, W) and (B, m, H, W) -> the packed state (B, C + m, H, W)."""
    return torch.cat([hsi, msi], 1)


def split_pair(state: torch.Tensor, bands: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The packed state -> (hsi, msi)."""
    return state[:, :bands], state[:, bands:]


def default_response(msi: int, bands: int) -> torch.Tensor:
    """A documented default spectral response R (msi x bands): the bands are cut into `msi`
    contiguous groups and each MSI channel is the group's sum over sqrt(group size), so the rows are
    orthonormal (R R^T = I). A real sensor response (file) replaces it when one is known."""
    r = torch.zeros(msi, bands)
    for i in range(msi):
        lo, hi = round(i * bands / msi), round((i + 1) * bands / msi)
        r[i, lo:hi] = (hi - lo) ** -0.5
    return r


class FuseConcat(nn.Module):
    """hsi <- hsi + conv3x3([hsi | msi])."""

    def __init__(self, c, m):
        super().__init__()
        self.c = c
        self.conv = nn.Conv2d(c + m, c, 3, padding=1)

    def forward(self, state):
        hsi, msi = split_pair(state, self.c)
        return pack_pair(hsi + self.conv(state), msi)


class FuseGated(nn.Module):
    """Gated multimodal unit: hsi <- z * tanh(W_h hsi) + (1 - z) * tanh(W_m msi), z = sigmoid(W_z [hsi | msi])."""

    def __init__(self, c, m):
        super().__init__()
        self.c = c
        self.from_hsi = nn.Conv2d(c, c, 3, padding=1)
        self.from_msi = nn.Conv2d(m, c, 3, padding=1)
        self.gate = nn.Conv2d(c + m, c, 3, padding=1)

    def forward(self, state):
        hsi, msi = split_pair(state, self.c)
        z = torch.sigmoid(self.gate(state))
        return pack_pair(
            z * torch.tanh(self.from_hsi(hsi)) + (1 - z) * torch.tanh(self.from_msi(msi)), msi
        )


class FuseCrossAttn(nn.Module):
    """Cross-modal transposed attention: the attention map is (dim/heads) x (dim/heads) per head,
    from L2-normalised queries (HSI) and keys (MSI) over the pixels, scaled by a learned
    temperature; the values come from the MSI. hsi <- hsi + proj(attention)."""

    def __init__(self, c, m, heads, dim):
        super().__init__()
        self.c, self.heads = c, heads
        self.to_q = nn.Conv2d(c, dim, 1)
        self.to_k = nn.Conv2d(m, dim, 1)
        self.to_v = nn.Conv2d(m, dim, 1)
        self.proj = nn.Conv2d(dim, c, 1)
        self.temperature = nn.Parameter(torch.ones(heads))

    def forward(self, state):
        hsi, msi = split_pair(state, self.c)
        b, _, h, w = hsi.shape
        q, k, v = (f(x).reshape(b, self.heads, -1, h * w) for f, x in
                   ((self.to_q, hsi), (self.to_k, msi), (self.to_v, msi)))  # fmt: skip
        q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
        att = torch.softmax(
            torch.einsum("bhdn,bhen->bhde", q, k) * self.temperature.view(1, -1, 1, 1), -1
        )
        out = torch.einsum("bhde,bhen->bhdn", att, v).reshape(b, -1, h, w)
        return pack_pair(hsi + self.proj(out), msi)


class FuseInject(nn.Module):
    """Response-guided injection: hsi <- hsi + eta R^T (msi - R hsi), R a learnable 1x1 convolution
    initialised to `default_response`. With R R^T = I and eta = 1 the result satisfies R hsi = msi."""

    def __init__(self, c, m):
        super().__init__()
        self.c = c
        self.response = nn.Conv2d(c, m, 1, bias=False)
        with torch.no_grad():
            self.response.weight.copy_(default_response(m, c).view(m, c, 1, 1))
        self.eta = nn.Parameter(torch.ones(()))

    def forward(self, state):
        hsi, msi = split_pair(state, self.c)
        residual = msi - self.response(hsi)
        return pack_pair(hsi + self.eta * F.conv_transpose2d(residual, self.response.weight), msi)


class FusionOut(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c

    def forward(self, state):
        return state[:, : self.c]


def _check_pair(name, dims, msi):
    """(bands, msi) of a packed state: `msi` is the data's channel count, the bands are the rest."""
    msi = int(msi)
    bands = dims[0] - msi
    if msi < 1 or bands < msi:
        raise ValueError(
            f"{name}: {dims[0]} channels are not a packed [hsi | msi] pair with {msi} MSI channels "
            "(needs 1 <= msi <= bands)"
        )
    return bands, msi


_PAIR = {"msi": [4]}  # the MSI channel count; the bands are the rest of the state


@op("fuse_concat", "map", space=dict(_PAIR), tags=FUSION,
    source="Channel-concatenation fusion of the upsampled HSI and the MSI (PanNet-style input concatenation, Yang et al., ICCV 2017), written from the paper")  # fmt: skip
def _fuse_concat(dims, kind, msi):
    """Packed [hsi | msi] -> hsi + conv3x3(concat), MSI carried unchanged."""
    c, m = _check_pair("fuse_concat", dims, msi)
    return FuseConcat(c, m)


@op("fuse_gated", "map", space=dict(_PAIR), tags=FUSION,
    source="Gated multimodal unit (Arevalo et al., 2017, arXiv:1702.01992) with 3x3 convolutions, written from the paper")  # fmt: skip
def _fuse_gated(dims, kind, msi):
    """Packed [hsi | msi] -> a learned convex mix of an HSI branch and an MSI branch."""
    c, m = _check_pair("fuse_gated", dims, msi)
    return FuseGated(c, m)


@op("fuse_cross_attn", "map", space={**_PAIR, "heads": [2, 4], "dim": [16, 32]}, tags=FUSION,
    source="Cross-modal transposed attention: Restormer's channel attention (Zamir et al., CVPR 2022, arXiv:2111.09881) with queries from the HSI and keys/values from the MSI, written from the paper")  # fmt: skip
def _fuse_cross_attn(dims, kind, msi, heads, dim):
    """Packed [hsi | msi] -> hsi + attention over the MSI (attention across channels, linear in pixels)."""
    c, m = _check_pair("fuse_cross_attn", dims, msi)
    heads, dim = int(heads), int(dim)
    if heads < 1 or dim % heads:
        raise ValueError(f"fuse_cross_attn: dim ({dim}) must be a multiple of heads ({heads})")
    return FuseCrossAttn(c, m, heads, dim)


@op("fuse_inject", "map", space=dict(_PAIR), tags=FUSION,
    source="Spectral-response observation model of HSI-MSI fusion (Yokoya et al., IEEE TGRS 2012; Simoes et al., HySure, IEEE TGRS 2015) as a back-projection step, written from the papers")  # fmt: skip
def _fuse_inject(dims, kind, msi):
    """Packed [hsi | msi] -> hsi + eta R^T (msi - R hsi) with a learnable response R."""
    c, m = _check_pair("fuse_inject", dims, msi)
    return FuseInject(c, m)


@op("fusion_out", "map", space=dict(_PAIR), tags=FUSION,
    source="Read-out of the HSI part of the packed fusion state, written from the module's own convention")  # fmt: skip
def _fusion_out(dims, kind, msi):
    """Packed [hsi | msi] -> the HSI part (C channels)."""
    c, _ = _check_pair("fusion_out", dims, msi)
    return FusionOut(c)
