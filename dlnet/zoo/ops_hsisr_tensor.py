"""HSI super-resolution, tensor line (v2.6.0): modules that use the low-rank structure of a cube.

A hyperspectral cube is close to a low-rank tensor: pixel spectra live in a subspace of a few
endmembers (spectral mode) and filters of a convolution can be written as a sum of a few rank-one
terms. Both blocks keep the shape of their input (kind `map`; tag `sr`). Written from the papers'
equations (no code was copied); closed-form tests in tests/test_hsisr_tensor.py compare each block
with the dense operator it factorises.

- cp_conv, module axis: computation by a CP-factorised kernel. A k x k convolution
  W[o, c, i, j] = sum_r A[o, r] B[r, c] u[r, i] v[r, j] is run as 1x1 (C -> R), depthwise k x 1,
  depthwise 1 x k, 1x1 (R -> C) (Lebedev et al., "Speeding-up convolutional neural networks using
  fine-tuned CP-decomposition", ICLR 2015, arXiv:1412.6553). Parameters C*R + 2*R*k + R*C instead
  of C*C*k*k.
- spectral_subspace, module axis: routing through a spectral subspace. Every pixel spectrum x is
  mapped to U (V^T x) with U, V in R^{C x r}: the spectra are held in an r-dimensional subspace, the
  linear-mixing model of HSI (Bioucas-Dias et al., IEEE JSTARS 2012, "Hyperspectral unmixing
  overview"), also the subspace used by HySure (Simoes et al., IEEE TGRS 2015). `residual` adds the
  input back, so the block only learns a low-rank correction.

The classical Tucker convolution of the zoo is `tucker_conv` (ops_cnn.py); TT and TR convolutions
are not ported yet.
"""

from __future__ import annotations

from torch import nn

from .core import op

SR = {"sr"}


class CPConv(nn.Module):
    """k x k convolution with a rank-`rank` CP kernel, channels in = channels out, 'same' padding."""

    def __init__(self, c, rank, k):
        super().__init__()
        self.pw_in = nn.Conv2d(c, rank, 1, bias=False)
        self.dw_h = nn.Conv2d(rank, rank, (k, 1), padding=(k // 2, 0), groups=rank, bias=False)
        self.dw_w = nn.Conv2d(rank, rank, (1, k), padding=(0, k // 2), groups=rank, bias=False)
        self.pw_out = nn.Conv2d(rank, c, 1)

    def forward(self, x):
        return self.pw_out(self.dw_w(self.dw_h(self.pw_in(x))))


class SpectralSubspace(nn.Module):
    """x -> U (V^T x) per pixel (optionally + x): a rank-`rank` operator on the spectral axis."""

    def __init__(self, c, rank, residual):
        super().__init__()
        self.down = nn.Conv2d(c, rank, 1, bias=False)
        self.up = nn.Conv2d(rank, c, 1, bias=False)
        self.residual = residual

    def forward(self, x):
        y = self.up(self.down(x))
        return x + y if self.residual else y


@op("cp_conv", "map", space={"rank": [8, 4, 16], "k": [3, 5]}, tags=SR,
    source="Lebedev et al., ICLR 2015 (arXiv:1412.6553), written from the paper")  # fmt: skip
def _cp_conv(dims, kind, rank, k):
    """CP-factorised k x k convolution (C -> C). Cost: the cost model counts the four small convs."""
    if int(rank) < 1 or int(k) % 2 == 0 or int(k) < 1:
        raise ValueError("cp_conv needs rank >= 1 and an odd kernel size k")
    return CPConv(dims[0], int(rank), int(k))


@op("spectral_subspace", "map", space={"rank": [4, 2, 8], "residual": [1, 0]}, tags=SR,
    source="Bioucas-Dias et al., IEEE JSTARS 2012 (linear mixing model); Simoes et al., IEEE TGRS 2015 (HySure subspace), written from the papers")  # fmt: skip
def _spectral_subspace(dims, kind, rank, residual):
    """Rank-r projection of every pixel spectrum, optionally as a residual correction."""
    if not 1 <= int(rank) <= dims[0]:
        raise ValueError(f"spectral_subspace needs 1 <= rank <= {dims[0]} (the number of channels)")
    return SpectralSubspace(dims[0], int(rank), bool(int(residual)))
