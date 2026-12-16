"""HSI super-resolution, hybrid line (v2.6.0): unrolled proximal gradient with a learned prox.

Hybrid tensor + deep learning: the classical model-based solver of y = A x + n, with the forward
operator in FUNCTION form (no matrix), unrolled into stages whose proximal step is a learned module
(Zhang & Ghanem, ISTA-Net, CVPR 2018, arXiv:1706.07929; Dong et al. and Xie et al. for HSI-SR use
the same scheme). Written from the papers' equations (no code copied); checks in
tests/test_hsisr_hybrid.py.

    A = D B     B: circular convolution with a symmetric Gaussian kernel, D: keep every s-th pixel
    A^T = B D^T D^T: zero-fill upsampling, then the same blur (B is self-adjoint: symmetric kernel,
                circular padding)
    stage       x <- x - eta A^T (A x - y);  x <- x + prox(x)   (prox: conv - ReLU - conv, last conv
                zero at init, so an untrained stage IS the classical gradient step)

The typed grammar passes one tensor, so the state is packed in channels at the LOW-resolution grid:
[ pixel_unshuffle(x, s) (s^2 C channels) | y (C channels) ]. `sr_unfold_init` builds it from the
low-resolution cube (x0 = bicubic upsampling), `sr_pg_stage` updates x and carries y unchanged,
`sr_unfold_out` returns the packed estimate, which the `srN` head turns into the high-resolution
image. The operator is a model of the degradation (blur sigma, kernel size); when the data were made
differently (bicubic downsampling, another blur) the learned prox absorbs the mismatch.

Module axes: computation by an unrolled solver (`sr_pg_stage`), routing/packing (`sr_unfold_init`,
`sr_unfold_out`). Cost: the operator is a depthwise convolution at the high-resolution grid; FLOP
counting sees it as a convolution.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .core import op

SR = {"sr"}


def gaussian_kernel(ksize: int, sigma: float) -> torch.Tensor:
    """Normalised, symmetric 2-D Gaussian (ksize odd), so that ||B|| <= 1 and B^T = B."""
    ax = torch.arange(ksize, dtype=torch.float32) - (ksize - 1) / 2
    g = torch.exp(-(ax**2) / (2 * sigma**2))
    k = torch.outer(g, g)
    return k / k.sum()


def blur(x: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """Circular depthwise convolution with `kernel` (self-adjoint for a symmetric kernel)."""
    c, k = x.shape[1], kernel.shape[-1]
    pad = k // 2
    x = F.pad(x, (pad, pad, pad, pad), mode="circular")
    return F.conv2d(x, kernel.to(x).expand(c, 1, k, k), groups=c)


def degrade(x: torch.Tensor, scale: int, kernel: torch.Tensor) -> torch.Tensor:
    """A x = D B x on a (B, C, sH, sW) high-resolution cube."""
    return blur(x, kernel)[..., ::scale, ::scale]


def degrade_adjoint(r: torch.Tensor, scale: int, kernel: torch.Tensor) -> torch.Tensor:
    """A^T r = B D^T r: zero-fill (B, C, H, W) up to (B, C, sH, sW), then blur."""
    up = r.new_zeros(*r.shape[:2], r.shape[2] * scale, r.shape[3] * scale)
    up[..., ::scale, ::scale] = r
    return blur(up, kernel)


def pack(x: torch.Tensor, scale: int) -> torch.Tensor:
    """(B, C, sH, sW) -> (B, s^2 C, H, W): the high-resolution estimate on the low-resolution grid."""
    return F.pixel_unshuffle(x, scale)


def unpack(x: torch.Tensor, scale: int) -> torch.Tensor:
    return F.pixel_shuffle(x, scale)


class UnfoldInit(nn.Module):
    """y -> [pack(bicubic(y)), y]."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, y):
        up = F.interpolate(y, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return torch.cat([pack(up, self.scale), y], 1)


class PGStage(nn.Module):
    """One unrolled proximal-gradient stage on the packed state [x | y] (see the module docstring)."""

    def __init__(self, c, scale, sigma, ksize, hidden):
        super().__init__()
        self.c, self.scale = c, scale
        self.register_buffer("kernel", gaussian_kernel(ksize, sigma))
        self.eta = nn.Parameter(torch.ones(()))  # 1 / L with L = ||A||^2 <= 1
        n = c * scale * scale
        self.prox = nn.Sequential(
            nn.Conv2d(n, hidden, 3, padding=1), nn.ReLU(), nn.Conv2d(hidden, n, 3, padding=1)
        )
        nn.init.zeros_(self.prox[2].weight)
        nn.init.zeros_(self.prox[2].bias)

    def forward(self, state):
        n = self.c * self.scale * self.scale
        x, y = unpack(state[:, :n], self.scale), state[:, n:]
        grad = degrade_adjoint(degrade(x, self.scale, self.kernel) - y, self.scale, self.kernel)
        z = pack(x - self.eta * grad, self.scale)
        return torch.cat([z + self.prox(z), y], 1)


class UnfoldOut(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.n = n

    def forward(self, state):
        return state[:, : self.n]


def _bands(name, dims, scale):
    """Number of bands C of a packed state with (s^2 + 1) C channels."""
    per = int(scale) ** 2 + 1
    if dims[0] % per:
        raise ValueError(
            f"{name}: {dims[0]} channels are not a packed state of scale {scale} ((s^2 + 1) * bands)"
        )
    return dims[0] // per


@op("sr_unfold_init", "map", space={"scale": [2, 4, 3]}, tags=SR,
    source="ISTA-Net (Zhang & Ghanem, CVPR 2018, arXiv:1706.07929) scheme: initial estimate x0 = bicubic upsampling, packed with the measurement, written from the paper")  # fmt: skip
def _sr_unfold_init(dims, kind, scale):
    """Low-resolution cube y -> packed state [pixel_unshuffle(bicubic(y)), y]: (s^2 + 1) C channels."""
    if int(scale) < 2:
        raise ValueError("sr_unfold_init needs scale >= 2")
    return UnfoldInit(int(scale))


@op("sr_pg_stage", "map",
    space={"scale": [2, 4, 3], "sigma": [0.8, 1.2, 0.5], "ksize": [3, 5], "hidden": [32, 16, 64]},
    tags=SR, source="ISTA-Net (Zhang & Ghanem, CVPR 2018, arXiv:1706.07929) scheme: one stage x - eta A^T (A x - y) followed by a learned prox, written from the paper")  # fmt: skip
def _sr_pg_stage(dims, kind, scale, sigma, ksize, hidden):
    """Proximal-gradient stage with the blur + decimation operator in function form and a learned prox."""
    c = _bands("sr_pg_stage", dims, scale)
    if int(ksize) % 2 == 0 or int(ksize) < 1 or float(sigma) <= 0 or int(hidden) < 1:
        raise ValueError("sr_pg_stage needs an odd ksize, sigma > 0 and hidden >= 1")
    return PGStage(c, int(scale), float(sigma), int(ksize), int(hidden))


@op("sr_unfold_out", "map", space={"scale": [2, 4, 3]}, tags=SR,
    source="ISTA-Net (Zhang & Ghanem, CVPR 2018, arXiv:1706.07929) scheme: read-out of the packed estimate after the last stage, written from the paper")  # fmt: skip
def _sr_unfold_out(dims, kind, scale):
    """Packed state -> the packed high-resolution estimate (s^2 C channels, the srN head upsamples)."""
    c = _bands("sr_unfold_out", dims, scale)
    return UnfoldOut(c * int(scale) ** 2)
