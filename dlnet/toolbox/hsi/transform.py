"""Spectral linear transforms: Principal Component Analysis (PCA) and Minimum Noise Fraction (MNF)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import eigh

from .io import _as_cube


def _canonical_sign(vectors: np.ndarray) -> np.ndarray:
    """Fix eigenvector/component signs deterministically by largest-magnitude entry."""
    out = vectors.copy()
    idx = np.argmax(np.abs(out), axis=1)
    signs = np.sign(out[np.arange(out.shape[0]), idx])
    signs[signs == 0.0] = 1.0
    return out * signs[:, None]


def pca(
    cube: ArrayLike,
    n_components: int | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal Component Analysis along the spectral axis of a ``[H, W, B]`` cube.

    Returns ``(scores [H, W, k], components [k, B], explained_variance_ratio [k])``.

    References
    ----------
    Hotelling, H. (1933). *Journal of Educational Psychology*, 24(6), 417-441;
    Jolliffe, I. T. (2002). *Principal Component Analysis*, 2nd ed., Springer.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    k = b if n_components is None else int(n_components)
    if k < 1 or k > b:
        raise ValueError(f"n_components must be in [1, {b}], got {k}")

    flat = arr.reshape(-1, b)
    centered = flat - flat.mean(axis=0, keepdims=True)
    # fewer pixels than bands: the full basis; its last components have no variance
    _, s, vt = np.linalg.svd(centered, full_matrices=(flat.shape[0] < b))
    eigvals = np.zeros(b, dtype=np.float64)
    eigvals[: s.size] = s**2
    total = float(eigvals.sum())
    evr = (eigvals[:k] / total) if total > 0.0 else np.zeros(k, dtype=np.float64)
    comps = _canonical_sign(vt[:k])
    scores = (centered @ comps.T).reshape(h, w, k)
    return scores, comps, evr


def mnf(
    cube: ArrayLike,
    n_components: int | None = None,
    *,
    noise_cov: ArrayLike | None = None,
    reg: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Minimum Noise Fraction (MNF) transform ordered by descending signal-to-noise ratio.

    Solves the generalized eigenproblem :math:`\\Sigma_D w = \\lambda \\Sigma_N w`
    where :math:`\\Sigma_D` is the data covariance and :math:`\\Sigma_N` is the noise
    covariance (estimated from vertical/horizontal spatial shift differences when omitted).

    Returns ``(transformed [H, W, k], transform_matrix [k, B], eigenvalues [k])``.

    References
    ----------
    Green, A. A., Berman, M., Switzer, P., & Craig, M. D. (1988).
    "A Transformation for Ordering Multispectral Data in Terms of Image Quality
    with Implications for Noise Removal." *IEEE TGRS*, 26(1), 65-74.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    k = b if n_components is None else int(n_components)
    if k < 1 or k > b:
        raise ValueError(f"n_components must be in [1, {b}], got {k}")

    if noise_cov is not None:
        ncov = np.asarray(noise_cov, dtype=np.float64)
        if ncov.shape != (b, b):
            raise ValueError(f"noise_cov must have shape ({b}, {b}), got {ncov.shape}")
    else:
        if h < 2 and w < 2:
            raise ValueError("cube must have at least 2 pixels along H or W to estimate noise")
        diffs = []
        if h >= 2:
            diffs.append((arr[1:, :, :] - arr[:-1, :, :]).reshape(-1, b) / np.sqrt(2.0))
        if w >= 2:
            diffs.append((arr[:, 1:, :] - arr[:, :-1, :]).reshape(-1, b) / np.sqrt(2.0))
        noise_samples = np.concatenate(diffs, axis=0)
        ncov = (
            np.atleast_2d(np.cov(noise_samples, rowvar=False))
            if noise_samples.shape[0] >= 2
            else noise_samples.T @ noise_samples  # one difference: its expected value is 0
        )

    flat = arr.reshape(-1, b)
    centered = flat - flat.mean(axis=0, keepdims=True)
    data_cov = np.atleast_2d(np.cov(centered, rowvar=False))

    ncov_reg = ncov + float(reg) * np.eye(b, dtype=np.float64)
    eigvals, eigvecs = eigh(data_cov, ncov_reg)
    order = np.argsort(eigvals)[::-1][:k]
    top_vals = eigvals[order]
    mat = _canonical_sign(eigvecs[:, order].T)
    transformed = (centered @ mat.T).reshape(h, w, k)
    return transformed, mat, top_vals
