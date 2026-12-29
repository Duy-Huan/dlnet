"""Band selection, MNF denoising, and pansharpening (Brovey, PCA substitution)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .io import _as_cube
from .transform import mnf, pca

_BAND_METHODS = ("variance", "mutual_info")


def _mutual_information(x: np.ndarray, classes: np.ndarray, n_classes: int, n_bins: int) -> float:
    """Mutual information (nats) between ``x`` binned into equal-width bins and class ids
    (over the finite pixels)."""
    finite = np.isfinite(x)
    x = x[finite]
    classes = classes[finite]
    if x.size == 0:
        return 0.0
    lo, hi = float(x.min()), float(x.max())
    if hi > lo:
        bins = np.minimum(((x - lo) / (hi - lo) * n_bins).astype(np.int64), n_bins - 1)
    else:
        bins = np.zeros(x.shape[0], dtype=np.int64)
    joint = np.bincount(bins * n_classes + classes, minlength=n_bins * n_classes)
    p_xy = joint.reshape(n_bins, n_classes) / x.shape[0]
    p_x = p_xy.sum(axis=1, keepdims=True)
    p_y = p_xy.sum(axis=0, keepdims=True)
    mask = p_xy > 0.0
    return float(np.sum(p_xy[mask] * np.log(p_xy[mask] / (p_x @ p_y)[mask])))


def band_selection(
    cube: ArrayLike,
    n_bands: int,
    *,
    method: str = "variance",
    labels: ArrayLike | None = None,
    n_bins: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Rank bands and keep the ``n_bands`` best, returned in spectral order.

    ``method="variance"`` scores each band by its variance over all pixels (unsupervised band
    prioritization). ``method="mutual_info"`` scores each band by the mutual information (nats)
    between its ``n_bins``-bin histogram and the ``[H, W]`` integer ``labels``. Pixels that are not
    finite in a band are left out of its score.

    Returns ``(indices [n_bands] int64 ascending, scores [B])``.

    References
    ----------
    Chang, C.-I., Du, Q., Sun, T.-L., & Althouse, M. L. G. (1999). "A Joint Band Prioritization
    and Band-Decorrelation Approach to Band Selection for Hyperspectral Image Classification."
    *IEEE TGRS*, 37(6), 2631-2641; Guo, B., Gunn, S. R., Damper, R. I., & Nelson, J. D. B.
    (2006). "Band Selection for Hyperspectral Image Classification Using Mutual Information."
    *IEEE Geoscience and Remote Sensing Letters*, 3(4), 522-526.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    k = int(n_bands)
    if k < 1 or k > b:
        raise ValueError(f"n_bands must be in [1, {b}], got {k}")
    if method not in _BAND_METHODS:
        raise ValueError(f"method must be one of {_BAND_METHODS}, got {method!r}")
    flat = arr.reshape(-1, b)
    if method == "variance":
        finite = np.isfinite(flat)  # one NaN pixel must not decide the rank of a band
        scores = np.array(
            [flat[finite[:, i], i].var() if finite[:, i].any() else 0.0 for i in range(b)]
        )
    else:
        if labels is None or np.shape(labels) != (h, w):
            raise ValueError(f"mutual_info needs labels with shape ({h}, {w})")
        if n_bins < 2:
            raise ValueError(f"n_bins must be >= 2, got {n_bins}")
        uniq, classes = np.unique(np.asarray(labels).reshape(-1), return_inverse=True)
        scores = np.array(
            [_mutual_information(flat[:, i], classes, uniq.size, int(n_bins)) for i in range(b)]
        )
    chosen = np.sort(np.argsort(-scores, kind="stable")[:k]).astype(np.int64)
    return chosen, scores


def mnf_denoise(
    cube: ArrayLike,
    n_components: int,
    *,
    noise_cov: ArrayLike | None = None,
    reg: float = 1e-8,
) -> np.ndarray:
    """Denoise a cube by keeping the top ``n_components`` MNF components and inverting the transform.

    Forward MNF (see :func:`dlnet.toolbox.hsi.mnf`) gives :math:`Y = (X-\\mu)W`; the components
    after the first ``k`` are set to zero and the cube is rebuilt as :math:`Y_k W^{-1} + \\mu`.
    Keeping all components returns the input.

    References
    ----------
    Green, A. A., Berman, M., Switzer, P., & Craig, M. D. (1988). "A Transformation for Ordering
    Multispectral Data in Terms of Image Quality with Implications for Noise Removal."
    *IEEE TGRS*, 26(1), 65-74.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    k = int(n_components)
    if k < 1 or k > b:
        raise ValueError(f"n_components must be in [1, {b}], got {k}")
    transformed, mat, _ = mnf(arr, None, noise_cov=noise_cov, reg=reg)
    inv = np.linalg.inv(mat.T)
    mean = arr.reshape(-1, b).mean(axis=0)
    recon = transformed[..., :k].reshape(-1, k) @ inv[:k]
    return (recon + mean).reshape(h, w, b)


def _check_pan(ms: ArrayLike, pan: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    m = _as_cube(ms, dtype=np.float64)
    p = np.asarray(pan, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"pan must be a 2D [H, W] image, got shape {p.shape}")
    if p.shape != m.shape[:2]:
        raise ValueError(
            f"ms and pan must have the same height and width, got {m.shape[:2]} and {p.shape}"
        )
    return m, p


def pansharpen_brovey(ms: ArrayLike, pan: ArrayLike) -> np.ndarray:
    """Brovey transform pansharpening: :math:`F_i = M_i \\cdot P / \\bar{M}`.

    ``ms`` is the multispectral/hyperspectral cube already resampled to the panchromatic grid
    (``[H, W, B]``) and ``pan`` is ``[H, W]``; :math:`\\bar{M}` is the per-pixel mean over bands
    (pixels with :math:`\\bar{M} = 0` stay 0).

    References
    ----------
    Gillespie, A. R., Kahle, A. B., & Walker, R. E. (1987). "Color Enhancement of Highly
    Correlated Images. II. Channel Ratio and 'Chromaticity' Transformation Techniques."
    *Remote Sensing of Environment*, 22(3), 343-365.
    """
    m, p = _check_pan(ms, pan)
    mean = m.mean(axis=2)
    ratio = np.where(mean > 0.0, p / np.where(mean > 0.0, mean, 1.0), 0.0)
    return m * ratio[..., None]


def pansharpen_pca(ms: ArrayLike, pan: ArrayLike) -> np.ndarray:
    """PCA-substitution pansharpening.

    Computes the PCA of ``ms``, replaces the first principal component by ``pan`` matched to its
    mean and standard deviation, and applies the inverse PCA. ``ms`` is ``[H, W, B]`` on the
    panchromatic grid and ``pan`` is ``[H, W]``.

    References
    ----------
    Chavez, P. S., Sides, S. C., & Anderson, J. A. (1991). "Comparison of Three Different
    Methods to Merge Multiresolution and Multispectral Data: Landsat TM and SPOT Panchromatic."
    *Photogrammetric Engineering & Remote Sensing*, 57(3), 295-303.
    """
    m, p = _check_pan(ms, pan)
    h, w, b = m.shape
    scores, comps, _ = pca(m, b)
    pc1 = scores[..., 0]
    spread = float(p.std())
    if spread > 0.0:
        matched = (p - p.mean()) / spread * float(pc1.std()) + float(pc1.mean())
    else:
        matched = np.full_like(p, float(pc1.mean()))
    scores = scores.copy()
    scores[..., 0] = matched
    mean = m.reshape(-1, b).mean(axis=0)
    return (scores.reshape(-1, b) @ comps + mean).reshape(h, w, b)
