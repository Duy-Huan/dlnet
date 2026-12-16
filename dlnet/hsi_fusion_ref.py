"""Classical low-rank reference for HSI-MSI fusion (the baseline every fusion network must beat).

Model (the linear mixing model of Bioucas-Dias et al., IEEE JSTARS 2012, and the subspace
formulation of HySure, Simoes et al., IEEE TGRS 2015): every pixel spectrum lies in a rank-r
subspace, x = E a (E: bands x r), and the MSI sees it through the spectral response R:
msi = R x = (R E) a. Given the upsampled low-resolution cube u and the MSI, the coefficients solve
the per-pixel regularised least squares

    min_a || msi - R E a ||^2 + prior * || a - E^T u ||^2
    a = (M^T M + prior I)^-1 (M^T msi + prior E^T u),   M = R E,   x = E a

in closed form. The subspace E comes from the TRAINING low-resolution pixels only (top-r
eigenvectors of their second-moment matrix); rank and prior are chosen on validation by the
plugin. This is a simplified, per-pixel variant (no spatial regularisation, no estimated blur or
response): a sanity floor for learned fusion, not a reproduction of a published method.
"""

from __future__ import annotations

import torch


def fit_subspace(lr: torch.Tensor, rank: int) -> torch.Tensor:
    """(N, C, h, w) low-resolution tiles -> E (C, rank): the top eigenvectors of sum x x^T."""
    x = lr.permute(0, 2, 3, 1).reshape(-1, lr.shape[1]).double()
    _, vecs = torch.linalg.eigh(x.T @ x)  # ascending eigenvalues
    return vecs[:, -rank:].flip(1).float().contiguous()


def fuse(
    basis: torch.Tensor,
    response: torch.Tensor,
    up: torch.Tensor,
    msi: torch.Tensor,
    prior: float,
) -> torch.Tensor:
    """Closed-form fusion of the upsampled cube (N, C, H, W) and the MSI (N, m, H, W) -> (N, C, H, W)."""
    m_ = response @ basis  # (m, r)
    gram = m_.T @ m_ + prior * torch.eye(basis.shape[1], dtype=basis.dtype)
    rhs = torch.einsum("mr,nmhw->nrhw", m_, msi) + prior * torch.einsum("cr,nchw->nrhw", basis, up)
    n, r, h, w = rhs.shape
    coef = torch.linalg.solve(gram.double(), rhs.permute(1, 0, 2, 3).reshape(r, -1).double())
    coef = coef.reshape(r, n, h, w).permute(1, 0, 2, 3).float()
    return torch.einsum("cr,nrhw->nchw", basis, coef)
