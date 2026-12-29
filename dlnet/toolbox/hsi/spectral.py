"""Spectral matching metrics (SAM, SID) and normalized-difference spectral indices."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .io import _as_cube, _nearest_band

_INDEX_WAVELENGTHS_NM: dict[str, tuple[float, float]] = {
    "ndvi": (850.0, 660.0),  # (NIR - Red) / (NIR + Red), Rouse et al. (1974)
    "ndwi": (550.0, 850.0),  # (Green - NIR) / (Green + NIR), McFeeters (1996)
    "ndbi": (1650.0, 850.0),  # (SWIR - NIR) / (SWIR + NIR), Zha et al. (2003)
    "nbr": (850.0, 2200.0),  # (NIR - SWIR2) / (NIR + SWIR2), Key & Benson (2006)
}


def _prepare_pair(
    a: ArrayLike, b: ArrayLike
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], bool]:
    arr_a = np.asarray(a, dtype=np.float64)
    arr_b = np.asarray(b, dtype=np.float64)
    if arr_a.ndim not in (1, 2, 3):
        raise ValueError(f"first argument must be 1D, 2D, or 3D, got shape {arr_a.shape}")
    if arr_b.ndim not in (1, 2):
        raise ValueError(f"reference argument must be 1D or 2D, got shape {arr_b.shape}")
    if arr_a.shape[-1] != arr_b.shape[-1]:
        raise ValueError(f"band counts must match: got {arr_a.shape[-1]} and {arr_b.shape[-1]}")
    spatial = arr_a.shape[:-1]
    single_ref = arr_b.ndim == 1
    flat_a = arr_a.reshape(-1, arr_a.shape[-1])
    refs = arr_b[None, :] if single_ref else arr_b
    return flat_a, refs, spatial, single_ref


def sam(a: ArrayLike, b: ArrayLike) -> np.ndarray | float:
    """Spectral Angle Mapper (SAM) angle in radians between spectra.

    Computes :math:`\\arccos(\\langle x, y \\rangle / (\\|x\\|_2 \\|y\\|_2)) \\in [0, \\pi]`.
    Zero-norm spectra yield :math:`\\pi / 2`.

    References
    ----------
    Kruse, F. A. et al. (1993). "The Spectral Image Processing System (SIPS) --
    Interactive Visualization and Analysis of Imaging Spectrometer Data."
    *Remote Sensing of Environment*, 44(2-3), 145-163.
    """
    flat_a, refs, spatial, single_ref = _prepare_pair(a, b)
    norm_a = np.linalg.norm(flat_a, axis=1, keepdims=True)
    norm_b = np.linalg.norm(refs, axis=1, keepdims=True).T
    denom = norm_a * norm_b
    dot = flat_a @ refs.T
    cos_sim = np.where(denom > 0.0, dot / np.where(denom > 0.0, denom, 1.0), 0.0)
    angles = np.arccos(np.clip(cos_sim, -1.0, 1.0))
    if single_ref:
        out = angles[:, 0].reshape(spatial)
        return float(out) if not spatial else out
    return angles.reshape(*spatial, refs.shape[0])


def sid(a: ArrayLike, b: ArrayLike, *, eps: float = 1e-12) -> np.ndarray | float:
    """Spectral Information Divergence (SID) between non-negative spectra.

    Normalizes each spectrum to a probability vector :math:`p, q` and computes
    the symmetric Kullback-Leibler divergence :math:`D(p \\| q) + D(q \\| p)`.

    References
    ----------
    Chang, C.-I. (2000). "An Information-Theoretic Approach to Spectral Variability,
    Similarity, and Discrimination for Hyperspectral Image Analysis."
    *IEEE Trans. Information Theory*, 46(5), 1927-1932.
    """
    flat_a, refs, spatial, single_ref = _prepare_pair(a, b)
    if np.any(flat_a < 0.0) or np.any(refs < 0.0):
        raise ValueError("SID requires non-negative spectra")
    pa = flat_a + eps
    pa = pa / pa.sum(axis=1, keepdims=True)
    pb = refs + eps
    pb = pb / pb.sum(axis=1, keepdims=True)
    # D(p || q) + D(q || p) = sum_i (p_i - q_i) * (log(p_i) - log(q_i))
    log_pa = np.log(pa)
    log_pb = np.log(pb)
    diff = pa[:, None, :] - pb[None, :, :]
    log_diff = log_pa[:, None, :] - log_pb[None, :, :]
    div = np.sum(diff * log_diff, axis=2)
    div = np.maximum(div, 0.0)
    if single_ref:
        out = div[:, 0].reshape(spatial)
        return float(out) if not spatial else out
    return div.reshape(*spatial, refs.shape[0])


def spectral_index(
    cube: ArrayLike,
    index: str = "ndvi",
    *,
    wavelengths: ArrayLike | None = None,
    bands: tuple[int, int] | None = None,
) -> np.ndarray:
    """Compute a normalized-difference spectral index ``(B1 - B2) / (B1 + B2)``.

    Built-in indices: ``ndvi`` (Rouse et al., 1974), ``ndwi`` (McFeeters, 1996),
    ``ndbi`` (Zha et al., 2003), and ``nbr`` (Key & Benson, 2006). Pass ``bands=(b1, b2)``
    for any custom band pair without wavelengths.

    References
    ----------
    Rouse, J. W. et al. (1974). *Third ERTS-1 Symposium*, NASA SP-351, pp. 309-317.
    """
    arr = _as_cube(cube, dtype=np.float64)
    n_bands = arr.shape[2]
    if bands is not None:
        if len(bands) != 2:
            raise ValueError(f"bands must specify two band indices, got {bands}")
        b1, b2 = int(bands[0]), int(bands[1])
        if b1 < 0 or b1 >= n_bands or b2 < 0 or b2 >= n_bands:
            raise ValueError(f"band indices {(b1, b2)} out of range for {n_bands} bands")
    else:
        key = index.lower()
        if key not in _INDEX_WAVELENGTHS_NM:
            raise ValueError(
                f"unknown spectral index {index!r}; expected one of {sorted(_INDEX_WAVELENGTHS_NM)}"
            )
        if wavelengths is None:
            raise ValueError(f"wavelengths must be provided for named index {index!r}")
        wls = np.asarray(wavelengths, dtype=np.float64)
        if wls.ndim != 1 or wls.shape[0] != n_bands:
            raise ValueError(f"wavelengths must be 1D with length {n_bands}, got shape {wls.shape}")
        t1, t2 = _INDEX_WAVELENGTHS_NM[key]
        b1 = _nearest_band(wls, t1)
        b2 = _nearest_band(wls, t2)

    p1 = arr[:, :, b1]
    p2 = arr[:, :, b2]
    denom = p1 + p2
    return np.where(denom != 0.0, (p1 - p2) / np.where(denom != 0.0, denom, 1.0), 0.0)
