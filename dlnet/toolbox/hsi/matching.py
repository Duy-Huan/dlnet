"""Spectral matching and target detection: CEM, matched filter, ACE, SAM classifier, PPI."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .io import _as_cube
from .spectral import sam


def _target(target: ArrayLike, bands: int) -> np.ndarray:
    d = np.asarray(target, dtype=np.float64)
    if d.ndim != 1 or d.shape[0] != bands:
        raise ValueError(f"target must be a 1D spectrum of length {bands}, got shape {d.shape}")
    return d


def _check_reg(reg: float) -> None:
    if reg < 0.0:
        raise ValueError(f"reg must be non-negative, got {reg}")


def _background(arr: np.ndarray, reg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return flat pixels ``[N, B]``, their mean, and the regularized covariance."""
    n, b = arr.shape[0] * arr.shape[1], arr.shape[2]
    if n < 2:
        raise ValueError("at least 2 pixels are needed to estimate the background covariance")
    flat = arr.reshape(n, b)
    cov = np.atleast_2d(np.cov(flat, rowvar=False)) + float(reg) * np.eye(b)
    return flat, flat.mean(axis=0), cov


def cem(cube: ArrayLike, target: ArrayLike, *, reg: float = 1e-6) -> np.ndarray:
    """Constrained Energy Minimization (CEM) target detector.

    Finds the FIR filter :math:`w = R^{-1} d / (d^T R^{-1} d)` that minimizes the average output
    energy :math:`\\frac{1}{N}\\sum_i (w^T x_i)^2` subject to :math:`w^T d = 1`, where
    :math:`R = \\frac{1}{N}\\sum_i x_i x_i^T` is the sample *correlation* matrix (no mean removal)
    and ``d`` is the target spectrum. Returns the ``[H, W]`` filter output.

    References
    ----------
    Harsanyi, J. C. (1993). *Detection and Classification of Subpixel Spectral Signatures in
    Hyperspectral Image Sequences*, PhD thesis, UMBC; Chang, C.-I. (2003). *Hyperspectral
    Imaging: Techniques for Spectral Detection and Classification*, Kluwer, Ch. 12.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    d = _target(target, b)
    _check_reg(reg)
    flat = arr.reshape(-1, b)
    corr = flat.T @ flat / flat.shape[0] + float(reg) * np.eye(b)
    r_inv_d = np.linalg.solve(corr, d)
    denom = float(d @ r_inv_d)
    if denom <= 0.0:
        raise ValueError("target must be a non-zero spectrum (zero energy under R^-1)")
    return (flat @ (r_inv_d / denom)).reshape(h, w)


def matched_filter(cube: ArrayLike, target: ArrayLike, *, reg: float = 1e-6) -> np.ndarray:
    """Matched filter (MF) with background mean and covariance estimated from the cube.

    :math:`\\text{MF}(x) = \\frac{(d-\\mu)^T \\Sigma^{-1} (x-\\mu)}{(d-\\mu)^T \\Sigma^{-1} (d-\\mu)}`
    so the score is 1 at the target spectrum and 0 at the background mean. Returns ``[H, W]``.

    References
    ----------
    Manolakis, D., Marden, D., & Shaw, G. A. (2003). "Hyperspectral Image Processing for
    Automatic Target Detection Applications." *Lincoln Laboratory Journal*, 14(1), 79-116.
    """
    arr = _as_cube(cube, dtype=np.float64)
    d = _target(target, arr.shape[2])
    _check_reg(reg)
    flat, mu, cov = _background(arr, reg)
    s = d - mu
    sig_s = np.linalg.solve(cov, s)
    denom = float(s @ sig_s)
    if denom <= 0.0:
        raise ValueError("target spectrum differs from the background mean by zero")
    return ((flat - mu) @ sig_s / denom).reshape(arr.shape[:2])


def ace(cube: ArrayLike, target: ArrayLike, *, reg: float = 1e-6) -> np.ndarray:
    """Adaptive Coherence/Cosine Estimator (ACE), also called the adaptive cosine estimator.

    :math:`\\text{ACE}(x) = \\frac{((d-\\mu)^T \\Sigma^{-1} (x-\\mu))^2}
    {((d-\\mu)^T \\Sigma^{-1} (d-\\mu)) ((x-\\mu)^T \\Sigma^{-1} (x-\\mu))}`, the squared cosine
    between the target and the pixel in the whitened space, in ``[0, 1]``. A pixel equal to the
    background mean scores 0. Returns ``[H, W]``.

    References
    ----------
    Kraut, S., Scharf, L. L., & McWhorter, L. T. (2001). "Adaptive Subspace Detectors."
    *IEEE Trans. Signal Processing*, 49(1), 1-16.
    """
    arr = _as_cube(cube, dtype=np.float64)
    d = _target(target, arr.shape[2])
    _check_reg(reg)
    flat, mu, cov = _background(arr, reg)
    s = d - mu
    sig_s = np.linalg.solve(cov, s)
    s_energy = float(s @ sig_s)
    if s_energy <= 0.0:
        raise ValueError("target spectrum differs from the background mean by zero")
    x = flat - mu
    x_energy = np.einsum("ij,ij->i", x, np.linalg.solve(cov, x.T).T)
    num = (x @ sig_s) ** 2
    den = s_energy * x_energy
    safe = np.where(den > 0.0, den, 1.0)
    return np.where(den > 0.0, num / safe, 0.0).reshape(arr.shape[:2])


def sam_classify(
    cube: ArrayLike, library: ArrayLike, *, threshold: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Classify every pixel by the smallest Spectral Angle to a spectral library.

    ``library`` is ``[K, B]``. Returns ``(labels [H, W] int64, min_angle [H, W])`` where the label
    is the index of the closest library spectrum (first one on ties) or ``-1`` when the smallest
    angle exceeds ``threshold`` (radians).

    References
    ----------
    Kruse, F. A. et al. (1993). "The Spectral Image Processing System (SIPS) -- Interactive
    Visualization and Analysis of Imaging Spectrometer Data." *Remote Sensing of Environment*,
    44(2-3), 145-163.
    """
    arr = _as_cube(cube, dtype=np.float64)
    lib = np.asarray(library, dtype=np.float64)
    if lib.ndim != 2 or lib.shape[1] != arr.shape[2]:
        raise ValueError(f"library must be [K, {arr.shape[2]}], got shape {lib.shape}")
    if threshold is not None and threshold < 0.0:
        raise ValueError(f"threshold must be non-negative, got {threshold}")
    angles = np.asarray(sam(arr, lib))
    labels = np.argmin(angles, axis=2).astype(np.int64)
    best = np.min(angles, axis=2)
    if threshold is not None:
        labels = np.where(best > threshold, -1, labels).astype(np.int64)
    return labels, best


def ppi(
    cube: ArrayLike, n_endmembers: int, *, n_skewers: int = 1000, seed: int = 0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pixel Purity Index (PPI) endmember extraction.

    Projects all pixels onto ``n_skewers`` random unit vectors; the pixels with the extreme
    (maximum and minimum) projection on each skewer get one count. The ``n_endmembers`` pixels
    with the highest counts are the endmembers (ties broken by pixel order). Boardman applied PPI
    to MNF-reduced data; use :func:`dlnet.toolbox.hsi.mnf` first for noisy cubes.

    Returns ``(endmembers [n, B], coords [n, 2] (row, col), counts [H, W] int64)``.

    References
    ----------
    Boardman, J. W., Kruse, F. A., & Green, R. O. (1995). "Mapping Target Signatures via
    Partial Unmixing of AVIRIS Data." *Summaries of the Fifth JPL Airborne Earth Science
    Workshop*, JPL Publication 95-1, 1, 23-26.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    n = h * w
    k = int(n_endmembers)
    if k < 1 or k > n:
        raise ValueError(f"n_endmembers must be in [1, {n}], got {k}")
    if n_skewers < 1:
        raise ValueError(f"n_skewers must be >= 1, got {n_skewers}")
    flat = arr.reshape(n, b)
    skewers = np.random.default_rng(seed).normal(size=(int(n_skewers), b))
    skewers /= np.maximum(np.linalg.norm(skewers, axis=1, keepdims=True), 1e-300)
    proj = flat @ skewers.T
    extremes = np.concatenate([np.argmax(proj, axis=0), np.argmin(proj, axis=0)])
    counts = np.bincount(extremes, minlength=n).astype(np.int64)
    order = np.argsort(-counts, kind="stable")[:k]
    coords = np.stack(np.divmod(order, w), axis=1).astype(np.int64)
    return flat[order].copy(), coords, counts.reshape(h, w)
