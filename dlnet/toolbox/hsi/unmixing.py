"""Linear spectral unmixing: N-FINDR endmember extraction and FCLS abundance estimation."""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike

from .io import _as_cube
from .transform import pca


def _cofactor_vector(matrix: np.ndarray, col: int) -> np.ndarray:
    """Compute the cofactor vector for column ``col`` of a square matrix."""
    p = matrix.shape[0]
    sub_cols = np.delete(matrix, col, axis=1)
    cof = np.empty(p, dtype=np.float64)
    for row in range(p):
        minor = np.delete(sub_cols, row, axis=0)
        sign = -1.0 if ((row + col) % 2) else 1.0
        cof[row] = sign * float(np.linalg.det(minor))
    return cof


def _farthest_pixels(points: np.ndarray, p: int) -> np.ndarray:
    """``p`` rows of ``points``, each the farthest from the affine hull of the ones before it."""
    chosen = [int(np.argmax(np.sum(points * points, axis=1)))]
    rest = points - points[chosen[0]]
    for _ in range(p - 1):
        chosen.append(int(np.argmax(np.sum(rest * rest, axis=1))))
        axis = rest[chosen[-1]]
        axis = axis / max(float(np.linalg.norm(axis)), 1e-300)
        rest = rest - np.outer(rest @ axis, axis)
    return np.array(chosen, dtype=np.int64)


def nfindr(
    cube: ArrayLike,
    n_endmembers: int,
    *,
    max_iter: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract pure spectral endmembers by maximizing simplex volume (N-FINDR).

    Reduces the cube to ``p - 1`` dimensions via PCA, initializes ``p`` pixel
    vertices, and iteratively replaces each vertex with the pixel maximizing
    simplex volume :math:`|\\det([\\mathbf{1}; E])| / (p - 1)!`. When the random initial pixels
    span no volume (repeated spectra), the start is the sequence of pixels farthest from the
    simplex built so far, the orthogonal-projection initialization studied by Plaza & Chang.

    Returns ``(endmembers [p, B], coords [p, 2])`` with ``(row, col)`` pixel indices.

    References
    ----------
    Winter, M. E. (1999). "N-FINDR: an algorithm for fast autonomous spectral
    end-member determination in hyperspectral data." *Proc. SPIE 3753, Imaging
    Spectrometry V*, pp. 266-275; Plaza, A., & Chang, C.-I. (2006). "Impact of
    Initialization on Design of Endmember Extraction Algorithms." *IEEE TGRS*, 44(11),
    3397-3407.
    """
    arr = _as_cube(cube, dtype=np.float64)
    h, w, b = arr.shape
    p = int(n_endmembers)
    n_pixels = h * w
    if p < 2 or p > b + 1 or p > n_pixels:
        raise ValueError(
            f"n_endmembers must be in [2, min(B + 1, H * W)] = [2, {min(b + 1, n_pixels)}], got {p}"
        )
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")

    reduced, _, _ = pca(arr, n_components=p - 1)
    red_flat = reduced.reshape(n_pixels, p - 1)
    # Dividing an axis by a constant divides every simplex volume by it, so the best pixel stays the
    # same: each axis is brought to [-1, 1] and the search does not depend on the unit of the cube.
    # An axis without variance (up to rounding) is set to 0 instead of being blown up.
    span = np.max(np.abs(red_flat), axis=0)
    flat_axis = span <= 1e-12 * float(span.max())
    red_flat = np.where(flat_axis, 0.0, red_flat / np.where(flat_axis, 1.0, span))
    aug = np.vstack([np.ones((1, n_pixels), dtype=np.float64), red_flat.T])  # (p, N)

    rng = np.random.default_rng(seed)
    indices = rng.choice(n_pixels, size=p, replace=False)
    if np.linalg.matrix_rank(aug[:, indices]) < p:
        # A flat start (e.g. two equal background pixels) has only zero cofactors: nothing improves.
        spread = _farthest_pixels(red_flat, p)
        if np.linalg.matrix_rank(aug[:, spread]) == p:
            indices = spread
    simplex = aug[:, indices].copy()
    best_vol = abs(float(np.linalg.det(simplex)))

    for _ in range(max_iter):
        changed = False
        for k in range(p):
            cof = _cofactor_vector(simplex, k)
            vols = np.abs(cof @ aug)
            best_j = int(np.argmax(vols))
            if float(vols[best_j]) > best_vol * (1.0 + 1e-9):
                indices[k] = best_j
                simplex[:, k] = aug[:, best_j]
                best_vol = float(vols[best_j])
                changed = True
        if not changed:
            break

    flat = arr.reshape(n_pixels, b)
    rows, cols = np.unravel_index(indices, (h, w))
    coords = np.column_stack([rows, cols]).astype(np.int64)
    return flat[indices].copy(), coords


def _fit_on(mat: np.ndarray, y: np.ndarray, idx: list[int]) -> np.ndarray:
    """Least squares ``min ||mat[:, idx] a - y||`` with ``sum(a) == 1`` (signs free).

    The sum constraint is eliminated: with ``a[0] = 1 - sum(a[1:])`` the unknowns are the weights
    of the differences to the first column.
    """
    first = mat[:, idx[0]]
    rest = np.linalg.lstsq(mat[:, idx[1:]] - first[:, None], y - first, rcond=None)[0]
    return np.concatenate([[1.0 - rest.sum()], rest])


def _solve_fcls_pixel(mat: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Active-set solver of ``min ||mat a - y||^2`` s.t. ``a >= 0``, ``sum(a) == 1``.

    The NNLS iteration of Lawson & Hanson (1974, ch. 23), which Heinz & Chang (2001) build FCLS
    on, with the sum constraint kept exactly: an endmember enters where the KKT conditions are
    violated (its gradient is below the multiplier of the sum constraint), and the ones that turn
    negative leave. An endmember that left can enter again. Every accepted step lowers the
    residual, so no support comes back and the loop ends.
    """
    p = mat.shape[1]
    active = list(range(p))  # a good start: remove the most negative weight until none is left
    weights = _fit_on(mat, y, active)
    while float(weights.min()) <= 0.0:
        active.pop(int(np.argmin(weights)))
        weights = _fit_on(mat, y, active)
    alpha = np.zeros(p, dtype=np.float64)
    alpha[active] = weights
    residual = mat @ alpha - y
    scale = float(np.max(np.linalg.norm(mat, axis=0)))
    refused: set[int] = set()  # entering them did not lower the residual (rounding)
    while True:
        grad = mat.T @ residual
        slack = grad - float(alpha @ grad)  # KKT: >= 0 for every endmember outside the support
        slack[[*active, *refused]] = 0.0
        enter = int(np.argmin(slack))
        if slack[enter] >= -1e-13 * scale * float(np.linalg.norm(residual)):
            return alpha
        trial, support = alpha.copy(), [*active, enter]
        target = _fit_on(mat, y, support)
        while float(target.min()) <= 0.0:  # walk towards it until the first weight reaches 0
            now = trial[support]
            falling = target <= 0.0
            ratio = np.full(len(support), np.inf)
            ratio[falling] = now[falling] / np.maximum(now[falling] - target[falling], 1e-300)
            out = int(np.argmin(ratio))
            trial[support] = np.maximum(now + ratio[out] * (target - now), 0.0)
            trial[support[out]] = 0.0
            support.pop(out)
            target = _fit_on(mat, y, support)
        trial[:] = 0.0
        trial[support] = target
        new_residual = mat @ trial - y
        lower = float(new_residual @ new_residual) < float(residual @ residual)
        refused = set() if lower else refused | {enter}
        kept = (trial, support, new_residual) if lower else (alpha, active, residual)
        alpha, active, residual = kept


def fcls(cube: ArrayLike, endmembers: ArrayLike) -> np.ndarray:
    """Fully Constrained Least Squares (FCLS) linear spectral abundance estimation.

    Solves :math:`\\min_{\\alpha} \\|E^T \\alpha - y\\|_2^2` subject to the abundance
    non-negativity constraint (:math:`\\alpha_i \\ge 0`) and abundance sum-to-one
    constraint (:math:`\\sum_i \\alpha_i = 1`) for every pixel in the cube.

    Returns an abundance cube of shape ``[H, W, p]`` (``NaN`` for a pixel that is not finite).

    References
    ----------
    Heinz, D. C., & Chang, C.-I. (2001). "Fully Constrained Least Squares Linear
    Spectral Mixture Analysis Method for Material Quantification in Hyperspectral
    Imagery." *IEEE TGRS*, 39(3), 529-545; Lawson, C. L., & Hanson, R. J. (1974).
    *Solving Least Squares Problems*, Prentice-Hall, ch. 23.
    """
    arr = _as_cube(cube, dtype=np.float64)
    em = np.asarray(endmembers, dtype=np.float64)
    if em.ndim != 2 or em.shape[0] < 1:
        raise ValueError(f"endmembers must be a non-empty 2D [p, B] array, got shape {em.shape}")
    if em.shape[1] != arr.shape[2]:
        raise ValueError(
            f"endmembers band count ({em.shape[1]}) must match cube bands ({arr.shape[2]})"
        )

    h, w, b = arr.shape
    p = em.shape[0]
    flat = arr.reshape(-1, b)
    # Moving the origin to the mean endmember changes nothing under the sum constraint, and the
    # projection on the span of the endmembers leaves p coordinates per pixel instead of B.
    center = em.mean(axis=0)
    basis, mat = np.linalg.qr((em - center).T)
    target = (flat - center) @ basis
    out = np.full((flat.shape[0], p), np.nan, dtype=np.float64)
    finite = np.isfinite(target).all(axis=1)
    # Pixels inside the simplex: the solution without the sign constraint is already the answer.
    first = mat[:, :1]
    rest = np.linalg.lstsq(mat[:, 1:] - first, target[finite].T - first, rcond=None)[0]
    out[finite] = np.column_stack([1.0 - rest.sum(axis=0), rest.T])
    for i in np.flatnonzero(finite & (out.min(axis=1) < 0.0)):
        out[i] = _solve_fcls_pixel(mat, target[i])
    return out.reshape(h, w, p)
