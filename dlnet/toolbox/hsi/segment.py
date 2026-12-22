"""SLIC superpixels on the leading principal components of a hyperspectral cube."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike

from .io import _as_cube
from .transform import pca


def slic(
    cube: ArrayLike,
    n_segments: int,
    *,
    compactness: float = 10.0,
    n_components: int = 3,
    max_iter: int = 10,
) -> np.ndarray:
    """Simple Linear Iterative Clustering (SLIC) superpixels, pure NumPy.

    The first ``n_components`` PCA scores (rescaled jointly to ``[0, 100]`` so that the default
    ``compactness`` behaves like the CIELAB scale of the paper) replace the CIELAB colour. Cluster
    centres start on a regular grid of about ``n_segments`` cells; each iteration assigns every
    pixel to the centre with the smallest :math:`D^2 = d_c^2 + (d_s / S)^2 m^2` inside a window of
    one grid cell around the centre (:math:`d_c`: feature distance, :math:`d_s`: pixel distance,
    :math:`S`: grid interval, :math:`m`: ``compactness``) and moves each centre to the mean of its
    pixels. Differences from the paper: no gradient-based seed perturbation and no connectivity
    post-processing, so a segment can be disconnected.

    Returns ``[H, W]`` int64 labels numbered ``0 .. n-1``; ``n`` is close to ``n_segments``.

    References
    ----------
    Achanta, R., Shaji, A., Smith, K., Lucchi, A., Fua, P., & Susstrunk, S. (2012). "SLIC
    Superpixels Compared to State-of-the-Art Superpixel Methods." *IEEE TPAMI*, 34(11), 2274-2282.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    k_req = int(n_segments)
    if k_req < 1 or k_req > h * w:
        raise ValueError(f"n_segments must be in [1, {h * w}], got {k_req}")
    if compactness <= 0.0:
        raise ValueError(f"compactness must be positive, got {compactness}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if n_components < 1:
        raise ValueError(f"n_components must be >= 1, got {n_components}")

    feats, _, _ = pca(arr, min(int(n_components), b))
    lo, span = float(feats.min()), float(feats.max() - feats.min())
    feats = (feats - lo) * (100.0 / span) if span > 0.0 else np.zeros_like(feats)

    n_x = min(w, max(1, round(math.sqrt(k_req * w / h))))
    n_y = min(h, max(1, round(k_req / n_x)))
    k = n_x * n_y
    step = math.sqrt(h * w / k)
    ry, rx = h / n_y, w / n_x
    cy = (np.arange(n_y) + 0.5) * ry
    cx = (np.arange(n_x) + 0.5) * rx
    cys, cxs = np.repeat(cy, n_x), np.tile(cx, n_y)
    centre_feats = feats[cys.astype(int), cxs.astype(int)]

    yy, xx = np.mgrid[0:h, 0:w]
    labels = (np.floor(yy / ry) * n_x + np.floor(xx / rx)).astype(np.int64)
    m2 = float(compactness) ** 2 / step**2

    for _ in range(max_iter):
        best = np.full((h, w), np.inf)
        new = labels.copy()
        for c in range(k):
            y0, y1 = max(0, int(cys[c] - ry)), min(h, math.ceil(cys[c] + ry) + 1)
            x0, x1 = max(0, int(cxs[c] - rx)), min(w, math.ceil(cxs[c] + rx) + 1)
            dc = np.sum((feats[y0:y1, x0:x1] - centre_feats[c]) ** 2, axis=2)
            ds = (yy[y0:y1, x0:x1] - cys[c]) ** 2 + (xx[y0:y1, x0:x1] - cxs[c]) ** 2
            dist = dc + ds * m2
            better = dist < best[y0:y1, x0:x1]
            best[y0:y1, x0:x1] = np.where(better, dist, best[y0:y1, x0:x1])
            new[y0:y1, x0:x1] = np.where(better, c, new[y0:y1, x0:x1])
        converged = bool(np.array_equal(new, labels))
        labels = new
        flat_l = labels.reshape(-1)
        counts = np.bincount(flat_l, minlength=k).astype(np.float64)
        safe = np.maximum(counts, 1.0)
        has = counts > 0.0
        cys = np.where(has, np.bincount(flat_l, yy.reshape(-1), minlength=k) / safe, cys)
        cxs = np.where(has, np.bincount(flat_l, xx.reshape(-1), minlength=k) / safe, cxs)
        for j in range(feats.shape[2]):
            mean_j = np.bincount(flat_l, feats[..., j].reshape(-1), minlength=k) / safe
            centre_feats[:, j] = np.where(has, mean_j, centre_feats[:, j])
        if converged:
            break

    _, compact = np.unique(labels, return_inverse=True)
    return compact.reshape(h, w).astype(np.int64)
