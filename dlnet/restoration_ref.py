"""Classical references for image restoration that know the degradation (plugin `image_restoration`).

Denoising: Gaussian smoothing, median filter, total variation (Chambolle 2004), non-local means (Buades,
Coll and Morel 2005) and, for cubes, a projection on a low-rank subspace of the training spectra.
Deblurring: Wiener deconvolution and Richardson-Lucy (Richardson 1972, Lucy 1974) with the true kernel.
Super-resolution: interpolation and iterative back-projection (hsi_sr_ref.py). The degraded input itself is
always a row (for super-resolution: its interpolations). The one parameter of a method is chosen on the
validation part; for speed on the middle of at most `PICK` validation images, and the chosen one is then
scored on the whole validation and test parts.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F

from . import hsi_sr_data, hsi_sr_ref
from . import restoration_data as R
from .core import samples_from

PICK, PICK_SIDE = 8, 128  # validation images, and the side of their middle, that choose a parameter


# ------------------------------------------------------------------------------------ methods


def _grad(u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward differences along the rows and the columns, 0 at the last one."""
    gy, gx = torch.zeros_like(u), torch.zeros_like(u)
    gy[..., :-1, :] = u[..., 1:, :] - u[..., :-1, :]
    gx[..., :-1] = u[..., 1:] - u[..., :-1]
    return gy, gx


def _div(py: torch.Tensor, px: torch.Tensor) -> torch.Tensor:
    """Minus the adjoint of `_grad` for fields that are 0 in the last row (py) or column (px)."""
    out = py + px
    out[..., 1:, :] -= py[..., :-1, :]
    out[..., 1:] -= px[..., :-1]
    return out


def tv(u: torch.Tensor) -> torch.Tensor:
    """Isotropic total variation, summed over all channels."""
    gy, gx = _grad(u)
    return torch.sqrt(gy**2 + gx**2).sum()


def total_variation(x: torch.Tensor, weight: float, steps: int = 60) -> torch.Tensor:
    """argmin_u TV(u) + |u - x|^2 / (2 weight), every channel alone, by the projection algorithm of
    Chambolle ("An algorithm for total variation minimization and applications", J. Math. Imaging and Vision
    20, 2004, eq. 9): p <- (p + tau g) / (1 + tau |g|), g = grad(div p - x / weight), tau = 1/8;
    u = x - weight div p. The divergence sums to 0, so u has the mean of x."""
    py, px = torch.zeros_like(x), torch.zeros_like(x)
    for _ in range(steps):
        gy, gx = _grad(_div(py, px) - x / weight)
        down = 1 + torch.sqrt(gy**2 + gx**2) / 8
        py, px = (py + gy / 8) / down, (px + gx / 8) / down
    return x - weight * _div(py, px)


def non_local_means(x: torch.Tensor, h: float, patch: int = 5, window: int = 11) -> torch.Tensor:
    """Non-local means (Buades, Coll and Morel, "A non-local algorithm for image denoising", CVPR 2005): every
    pixel is the mean of the pixels j of a window x window neighbourhood with the weights exp(-d^2 / h^2),
    d^2: the mean squared difference of the patches around both pixels, over all channels (flat patch window).
    The pixel itself gets the largest weight of the others. Mirrored border."""
    r, q = window // 2, patch // 2
    height, width = x.shape[-2:]
    big = F.pad(x, (r + q,) * 4, mode="reflect")
    here = big[..., r : r + height + 2 * q, r : r + width + 2 * q]
    total = torch.zeros_like(x)
    weights, top = torch.zeros_like(x[:, :1]), torch.zeros_like(x[:, :1])
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            if dy == r and dx == r:
                continue
            there = big[..., dy : dy + height + 2 * q, dx : dx + width + 2 * q]
            d2 = F.avg_pool2d(((here - there) ** 2).mean(1, keepdim=True), patch, 1)
            w = torch.exp(-d2 / h**2)
            total += w * there[..., q : q + height, q : q + width]
            weights += w
            top = torch.maximum(top, w)
    top = top.clamp_min(1e-12)  # nothing alike: the pixel stays as it is
    return (total + top * x) / (weights + top)


def wiener(y: torch.Tensor, kernel: torch.Tensor, nsr: float) -> torch.Tensor:
    """Wiener deconvolution X = conj(K) Y / (|K|^2 + nsr) (Wiener 1949; Gonzalez and Woods, Digital Image
    Processing, with a constant noise-to-signal ratio). The image is continued by its mirror image, which
    is the border of `hsi_sr_data.degrade`: with nsr = 0 a symmetric kernel without zeros in its spectrum
    is inverted exactly."""
    h, w = y.shape[-2:]
    big = torch.cat([y, y[..., 1:-1, :].flip(-2)], -2)
    big = torch.cat([big, big[..., 1:-1].flip(-1)], -1)
    n, m = big.shape[-2:]
    k, half = torch.zeros(n, m, dtype=y.dtype), len(kernel) // 2
    rows, cols = (torch.arange(-half, half + 1) % s for s in (n, m))
    k.index_put_((rows[:, None], cols[None, :]), kernel.to(y.dtype), accumulate=True)
    spec = torch.fft.rfft2(k)
    out = torch.fft.rfft2(big) * spec.conj() / (spec.abs() ** 2 + nsr)
    return torch.fft.irfft2(out, s=(n, m))[..., :h, :w]


def richardson_lucy(y: torch.Tensor, blur: Callable, steps: int) -> Iterator[torch.Tensor]:
    """x_0, ..., x_steps of x <- x K^T(y / K x) (Richardson, J. Opt. Soc. Am. 62, 1972; Lucy, Astron. J. 79,
    1974), from x_0 = y. `blur` is K; every kernel here is symmetric about its centre, so K^T is K too.
    The method is for values >= 0: smaller ones are set to 0."""
    y = y.clamp_min(0)
    x = y.clamp_min(1e-6)
    yield x
    for _ in range(steps):
        x = x * blur(y / blur(x).clamp_min(1e-6))
        yield x


def _filter(f: Callable) -> Callable:
    """A scipy.ndimage filter on the two image axes."""
    return lambda x, v: torch.from_numpy(f(x.numpy(), v))


gaussian = _filter(lambda a, s: ndimage.gaussian_filter(a, (0, 0, s, s), mode="mirror"))
median = _filter(lambda a, n: ndimage.median_filter(a, size=(1, 1, n, n), mode="mirror"))


def lowrank(data: dict) -> tuple[Callable, list[int]]:
    """Projection of the spectra on the mean and the first `rank` principal directions of the TRAINING pixels
    (their clean values), and the ranks to choose from: the linear mixing model puts the signal of a cube
    into few directions, noise into all (Bioucas-Dias et al., IEEE JSTARS 5(2), 2012)."""
    y = data["y_raw"]["tr"].transpose(1, 0, 2, 3).reshape(data["out_dim"], -1).astype(np.float64)
    mean = y.mean(1)
    _, v = np.linalg.eigh(np.cov(y))
    basis = torch.from_numpy(v[:, ::-1].copy()).float()
    mu = torch.from_numpy(mean).float()[None, :, None, None]

    def project(x, rank):
        b = basis[:, :rank]
        return torch.einsum("cr,dr,ndhw->nchw", b, b, x - mu) + mu

    return project, [r for r in (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24) if r < len(mean)]


# -------------------------------------------------------------------------------------- table


def _middle(x: torch.Tensor, scale: int):
    """The part that chooses a parameter: the middle of at most `PICK` images, as an index of the truth, and
    the same part of the inputs."""
    some = np.unique(np.linspace(0, len(x) - 1, PICK).astype(int))
    side = PICK_SIDE // scale
    a, b = (max(n - side, 0) // 2 for n in x.shape[-2:])
    small = x[some, :, a : a + side, b : b + side]
    h, w = small.shape[-2:]
    a, b, h, w = (v * scale for v in (a, b, h, w))
    return np.s_[some, :, a : a + h, b : b + w], small


def _row(data: dict, name: str, method: Callable, grid) -> dict[str, Any]:
    """One reference: the parameter of `grid` that is best on validation, then both parts."""
    t0, s = time.time(), data["scale"]
    if "whole" in data:  # regions: restored in one piece, scored by their blocks
        region, rows = data["whole"]["va"].middle(PICK, PICK_SIDE)
        truth = data["y_raw"]["va"][rows]
        tried = lambda v: region.cut(method(region.images, v))
    else:
        part, small = _middle(data["Xva"], s)
        truth = data["y_raw"]["va"][part]
        tried = lambda v: method(small, v)
    best = max(grid, key=lambda v: R.metrics(truth, tried(v).numpy(), s)["score"])
    res = {"name": name, "parameter": best, "samples": {}}
    for sp in ("va", "te"):
        out = torch.cat([method(xb, best) for xb in hsi_sr_data.inputs(data, sp).split(16)])
        found = hsi_sr_data.blocks(data, sp, out)
        res[sp] = R.metrics(data["y_raw"][sp], found, s)
        res["samples"][sp] = samples_from(data, sp, found)
    return {**res, "pred": found, "seconds": round(time.time() - t0, 2)}


def _last(images: Iterator[torch.Tensor]) -> torch.Tensor:
    return deque(images, maxlen=1)[0]  # the others are not kept


@torch.no_grad()
def back_projection(data: dict) -> dict:
    """The row of iterative back-projection; `parameter` is the number of iterations."""
    s, pre = data["scale"], data["preprocess"]
    low = lambda v: hsi_sr_data.degrade(v, s, pre["degradation"], pre["blur"])
    back = lambda x, steps: _last(hsi_sr_ref.back_project(x, s, low, steps))
    return _row(data, "iterative_back_projection", back, hsi_sr_ref.STEPS)


def _enlarging(data: dict, back: Callable) -> list[dict]:
    s = data["scale"]
    return [_row(data, f"{m}_interpolation", lambda x, v: hsi_sr_data.upsample(x, s, v), [m])
            for m in ("nearest", "bilinear", "bicubic")] + [
            back(data)]  # fmt: skip


def _deblurring(data: dict) -> list[dict]:
    pre = data["preprocess"]
    kernel = hsi_sr_data.blur_kernel(pre["degradation"], 1, **pre["blur"])
    blur = lambda v: hsi_sr_data.degrade(v, 1, pre["degradation"], pre["blur"])

    lucy = lambda x, steps: _last(richardson_lucy(x, blur, steps))
    return [_row(data, "wiener", lambda x, v: wiener(x, kernel, v), [float(10**e) for e in np.arange(-7, 0.1, 0.5)]),
            _row(data, "richardson_lucy", lucy, [1, 2, 3, 5, 8, 12, 20, 30, 50, 100])]  # fmt: skip


def _denoising(data: dict) -> list[dict]:
    # the size of the noise, for the ranges of the parameters
    sigma = max(float((data["Xva"] - data["yva"]).square().mean().sqrt()), 1e-4)
    rows = [
        _row(data, "gaussian_smoothing", gaussian, [0.4, 0.6, 0.8, 1.0, 1.3, 1.6, 2.0, 3.0]),
        _row(data, "median_filter", median, [3, 5, 7]),
        _row(data, "total_variation", total_variation, [k * sigma for k in (0.25, 0.5, 0.75, 1, 1.5, 2, 3)]),
        _row(data, "non_local_means", non_local_means, [k * sigma for k in (0.15, 0.3, 0.5, 0.7, 1, 1.5)]),
    ]  # fmt: skip
    if data["out_dim"] > R.FEW_BANDS:
        rows.append(_row(data, "lowrank_projection", *lowrank(data)))
    return rows


@torch.no_grad()
def references(data: dict, back: Callable | None = None) -> list[dict]:
    """The rows {"name", "va", "te", "samples", "seconds"}, the best on validation first. `samples`: what the
    method did on every image, for the paired comparison with a network. `back(data)` gives the row of back-projection when it is made already."""
    task = data["info"]["task"]
    if task == "super_resolution":
        rows = _enlarging(data, back or back_projection)
    else:
        rows = [_row(data, "degraded_input", lambda x, v: x, [None])]
        known = task == "deblurring" and not data["info"]["pairs"]
        rows += _deblurring(data) if known else _denoising(data)
    return sorted(rows, key=lambda r: -r["va"]["score"])
