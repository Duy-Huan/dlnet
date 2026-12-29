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
    simplex volume :math:`|\\det([\\mathbf{1}; E])| / (p - 1)!`.

    Returns ``(endmembers [p, B], coords [p, 2])`` with ``(row, col)`` pixel indices.

    References
    ----------
    Winter, M. E. (1999). "N-FINDR: an algorithm for fast autonomous spectral
    end-member determination in hyperspectral data." *Proc. SPIE 3753, Imaging
    Spectrometry V*, pp. 266-275.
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
    scale = float(np.max(np.abs(red_flat)))
    if scale > 0.0:
        red_flat = red_flat / scale
    aug = np.vstack([np.ones((1, n_pixels), dtype=np.float64), red_flat.T])  # (p, N)

    rng = np.random.default_rng(seed)
    indices = rng.choice(n_pixels, size=p, replace=False)
    simplex = aug[:, indices].copy()
    best_vol = abs(float(np.linalg.det(simplex)))
    if best_vol <= 1e-15:
        chosen = [int(np.argmax(np.sum(red_flat * red_flat, axis=1)))]
        while len(chosen) < p:
            base = red_flat[chosen[0]]
            rel = red_flat - base
            if len(chosen) > 1:
                basis, _ = np.linalg.qr((red_flat[chosen[1:]] - base).T, mode="reduced")
                rel = rel - (rel @ basis) @ basis.T
            chosen.append(int(np.argmax(np.sum(rel * rel, axis=1))))
        indices = np.array(chosen, dtype=np.int64)
        simplex = aug[:, indices].copy()
        best_vol = abs(float(np.linalg.det(simplex)))

    for _ in range(max_iter):
        changed = False
        for k in range(p):
            cof = _cofactor_vector(simplex, k)
            vols = np.abs(cof @ aug)
            best_j = int(np.argmax(vols))
            if float(vols[best_j]) > best_vol * (1.0 + 1e-12) + 1e-15:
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


def _solve_kkt(gram: np.ndarray, rhs: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Solve equality-constrained least squares on the subset ``idx``."""
    m = idx.size
    kkt = np.zeros((m + 1, m + 1), dtype=np.float64)
    kkt[:m, :m] = gram[np.ix_(idx, idx)]
    kkt[:m, m] = 1.0
    kkt[m, :m] = 1.0
    b_vec = np.empty(m + 1, dtype=np.float64)
    b_vec[:m] = rhs[idx]
    b_vec[m] = 1.0
    return np.linalg.lstsq(kkt, b_vec, rcond=None)[0][:m]


def _solve_fcls_pixel(gram: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    """Active-set QP solver with KKT re-entry for min ||E^T a - y||^2 s.t. a >= 0, sum(a) == 1.

    Implements the primal-dual active-set method on the unit simplex (Lawson & Hanson, 1974;
    Heinz & Chang, 2001; Nocedal & Wright, Ch. 16.5): interior pixels finish in a single KKT
    solve, while boundary pixels start from the best vertex and add/drop active variables until
    all KKT optimality conditions are satisfied.
    """
    p = gram.shape[0]
    if p == 1:
        return np.ones(1, dtype=np.float64)
    sol_all = _solve_kkt(gram, rhs, np.arange(p, dtype=np.int64))
    if float(np.min(sol_all)) >= -1e-12:
        alpha = np.maximum(sol_all, 0.0)
        return alpha / alpha.sum()

    best_v = int(np.argmin(np.diag(gram) - 2.0 * rhs))
    alpha = np.zeros(p, dtype=np.float64)
    alpha[best_v] = 1.0
    active = [best_v]
    for _ in range(5 * p):
        grad = gram @ alpha - rhs
        lam = float(alpha @ grad)
        tol = 1e-12 * max(1.0, float(np.max(np.abs(grad))))
        best_j = -1
        best_g = lam - tol
        for j in range(p):
            if j not in active and float(grad[j]) < best_g:
                best_g = float(grad[j])
                best_j = j
        if best_j < 0:
            break
        active.append(best_j)
        while len(active) > 1:
            idx = np.array(active, dtype=np.int64)
            sol = _solve_kkt(gram, rhs, idx)
            if float(np.min(sol)) >= -1e-12:
                alpha.fill(0.0)
                alpha[idx] = np.maximum(sol, 0.0)
                alpha /= alpha.sum()
                active = [int(i) for i in idx if alpha[i] > 1e-12]
                break
            step = 1.0
            for pos, i in enumerate(active):
                if sol[pos] < alpha[i] - 1e-15 and sol[pos] <= 0.0:
                    cand = alpha[i] / (alpha[i] - sol[pos])
                    if cand < step:
                        step = float(cand)
            delta = np.zeros(p, dtype=np.float64)
            delta[idx] = sol
            alpha = np.maximum((1.0 - step) * alpha + step * delta, 0.0)
            alpha /= alpha.sum()
            active = [i for i in active if alpha[i] > 1e-12]
    return alpha


def fcls(cube: ArrayLike, endmembers: ArrayLike) -> np.ndarray:
    """Fully Constrained Least Squares (FCLS) linear spectral abundance estimation.

    Solves :math:`\\min_{\\alpha} \\|E^T \\alpha - y\\|_2^2` subject to the abundance
    non-negativity constraint (:math:`\\alpha_i \\ge 0`) and abundance sum-to-one
    constraint (:math:`\\sum_i \\alpha_i = 1`) for every pixel in the cube.

    Returns an abundance cube of shape ``[H, W, p]``.

    References
    ----------
    Heinz, D. C., & Chang, C.-I. (2001). "Fully Constrained Least Squares Linear
    Spectral Mixture Analysis Method for Material Quantification in Hyperspectral
    Imagery." *IEEE TGRS*, 39(3), 529-545.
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
    gram = em @ em.T
    ey = flat @ em.T
    out = np.empty((flat.shape[0], p), dtype=np.float64)
    for i in range(flat.shape[0]):
        out[i] = _solve_fcls_pixel(gram, ey[i])
    return out.reshape(h, w, p)
