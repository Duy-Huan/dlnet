"""Anomaly detection (Reed-Xiaoli / RX) and unsupervised spectral clustering (ISODATA)."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .io import _as_cube


def rx_detector(cube: ArrayLike, *, reg: float = 1e-6) -> np.ndarray:
    """Global Reed-Xiaoli (RX) Mahalanobis anomaly detector.

    Computes :math:`\\text{RX}(x) = (x - \\mu)^T (\\Sigma + \\lambda I)^{-1} (x - \\mu)`
    for every pixel :math:`x` in a ``[H, W, B]`` cube, returning a ``[H, W]`` score map.

    References
    ----------
    Reed, I. S., & Yu, X. (1990). "Adaptive Multiple-Band CFAR Detection of an
    Optical Pattern with Unknown Spectral Distribution." *IEEE Trans. Acoustics,
    Speech, and Signal Processing*, 38(10), 1760-1770.
    """
    arr = _as_cube(cube, dtype=np.float64)
    if reg < 0.0:
        raise ValueError(f"reg must be non-negative, got {reg}")
    h, w, b = arr.shape
    n = h * w
    if n < 2:
        raise ValueError("rx_detector requires at least 2 pixels to estimate covariance")

    flat = arr.reshape(n, b)
    mu = flat.mean(axis=0)
    diff = flat - mu
    cov = np.atleast_2d(np.cov(flat, rowvar=False)) + float(reg) * np.eye(b, dtype=np.float64)
    solved = np.linalg.solve(cov, diff.T)
    scores = np.sum(diff.T * solved, axis=0)
    return np.maximum(scores, 0.0).reshape(h, w)


def _assign_nearest(flat: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    diffs = flat[:, None, :] - centroids[None, :, :]
    sq_dists = np.sum(diffs * diffs, axis=2)
    return np.argmin(sq_dists, axis=1).astype(np.int64)


def isodata(
    cube: ArrayLike,
    n_clusters: int,
    *,
    max_iter: int = 50,
    min_samples: int = 2,
    split_std: float | None = None,
    merge_dist: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Iterative Self-Organizing Data Analysis Technique (ISODATA) pixel clustering.

    Iteratively assigns pixels to nearest centroids, prunes clusters smaller than
    ``min_samples``, optionally splits high-variance clusters (``split_std``), and
    optionally merges nearby centroids (``merge_dist``).

    Returns ``(labels [H, W] int64, centroids [K, B] float64)``.

    References
    ----------
    Ball, G. H., & Hall, D. J. (1965). "ISODATA, a Novel Method of Data Analysis
    and Pattern Classification." *Stanford Research Institute Technical Report*;
    Tou, J. T., & Gonzalez, R. C. (1974). *Pattern Recognition Principles*.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    n = h * w
    k = int(n_clusters)
    if k < 1 or k > n:
        raise ValueError(f"n_clusters must be in [1, {n}], got {k}")
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    if min_samples < 1:
        raise ValueError(f"min_samples must be >= 1, got {min_samples}")

    flat = arr.reshape(n, b)
    rng = np.random.default_rng(seed)
    chosen = [int(rng.integers(n))]
    for _ in range(1, k):
        diffs = flat[:, None, :] - flat[chosen][None, :, :]
        min_sq = np.min(np.sum(diffs * diffs, axis=2), axis=1)
        chosen.append(int(np.argmax(min_sq)))
    centroids = flat[chosen].copy()
    prev_labels: np.ndarray | None = None

    for _ in range(max_iter):
        labels = _assign_nearest(flat, centroids)
        counts = np.bincount(labels, minlength=centroids.shape[0])

        # Prune under-populated clusters (always keeping at least one cluster)
        keep = counts >= min_samples
        if not np.any(keep):
            keep[int(np.argmax(counts))] = True
        pruned = not bool(np.all(keep))
        if pruned:
            centroids = centroids[keep]
            labels = _assign_nearest(flat, centroids)
            counts = np.bincount(labels, minlength=centroids.shape[0])

        # Update centroids
        new_centroids = np.empty_like(centroids)
        for c in range(centroids.shape[0]):
            members = flat[labels == c]
            new_centroids[c] = members.mean(axis=0)
        centroids = new_centroids

        # Optional split step
        split_happened = False
        if split_std is not None:
            expanded: list[np.ndarray] = []
            for c in range(centroids.shape[0]):
                members = flat[labels == c]
                stds = members.std(axis=0)
                max_axis = int(np.argmax(stds))
                if members.shape[0] >= 2 * min_samples and float(stds[max_axis]) > float(split_std):
                    offset = np.zeros(b, dtype=np.float64)
                    offset[max_axis] = float(stds[max_axis])
                    expanded.append(centroids[c] + offset)
                    expanded.append(centroids[c] - offset)
                    split_happened = True
                else:
                    expanded.append(centroids[c])
            centroids = np.vstack(expanded)
            if split_happened:
                labels = _assign_nearest(flat, centroids)
                counts = np.bincount(labels, minlength=centroids.shape[0])

        # Optional merge step (closest pair below merge_dist)
        merged_happened = False
        if merge_dist is not None and centroids.shape[0] > 1:
            cdiff = centroids[:, None, :] - centroids[None, :, :]
            cdist = np.linalg.norm(cdiff, axis=2)
            np.fill_diagonal(cdist, np.inf)
            flat_min = int(np.argmin(cdist))
            ci, cj = divmod(flat_min, centroids.shape[0])
            if float(cdist[ci, cj]) < float(merge_dist):
                wi = max(1, int(counts[ci]))
                wj = max(1, int(counts[cj]))
                merged_center = (wi * centroids[ci] + wj * centroids[cj]) / (wi + wj)
                keep_rows = [r for r in range(centroids.shape[0]) if r not in (ci, cj)]
                centroids = (
                    np.vstack([centroids[keep_rows], merged_center])
                    if keep_rows
                    else merged_center[None, :]
                )
                merged_happened = True

        if (
            not pruned
            and not split_happened
            and not merged_happened
            and prev_labels is not None
            and np.array_equal(labels, prev_labels)
        ):
            break
        prev_labels = labels

    final_labels = _assign_nearest(flat, centroids).reshape(h, w)
    return final_labels, centroids
