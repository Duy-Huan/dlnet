"""Hyperspectral super-resolution data: high-resolution cubes -> (low-resolution tile, high-resolution tile) pairs.

Copied into every exported `hsi_sr` package (needs torch, numpy; scipy for .mat files).

Protocol (Wald et al. 1997, the usual one for single-image HSI super-resolution benchmarks): the given
cube is the ground truth; its low-resolution input is simulated by a known degradation, so every
metric compares the network output with real pixels.

    degrade "bicubic": bicubic downsampling with anti-aliasing (torch.nn.functional.interpolate)
    degrade "gauss":   Gaussian blur (sigma = scale / 2) sampled at the centre of every scale x scale
                       block, where `bicubic` and the interpolation references place the pixel too
    other kernels:     `blur_kernel` (Moffat, Airy, ...), sampled at the same place; white noise of a
                       chosen SNR on the low-resolution cube and on the MSI

Split: with 5 or more cubes, whole cubes go to train / validation / test (60/20/20, unseen scenes).
With fewer, every scene has one fixed test region and one fixed validation region ("region"), and the
training patches, which may overlap, keep a margin from both that is at least as wide as the support of
the blur. The regions do not depend on the seed. The low-resolution image is made from the whole scene
there, as a sensor would. Split "tile" is the one before 2.20.0: non-overlapping tiles, dealt at random.
Invalid values (NaN, fill values, wrapped or saturated numbers far from the rest) do not set the value
scale, and tiles that would see one are left out (`keep_invalid=False`).
`build` without these arguments gives the data of 2.19: a config.yaml of that time has no `protocol`.
Fusion (`task="fusion"`, LR-HSI + HR-MSI): the same cube, split and degradation, plus a simulated
multispectral image msi = R x on the high-resolution grid, R a spectral response (m x bands; the
documented default cuts the bands into m contiguous groups with orthonormal rows, or a file). The
network input is the packed state [bicubic-upsampled low-resolution cube | msi] (bands + m
channels at the high-resolution tile size), the target the high-resolution tile. R is applied to
the scaled cube, so the MSI shares the constants of the training part.
Scaling: values are divided by the largest training value (after shifting by the smallest one if it
is negative), so metrics are on a [0, 1]-like range: PSNR with peak 1, as in the literature.
"""

from __future__ import annotations

import itertools
import math
import re

import numpy as np
import torch
from torch.nn import functional as F

DEGRADATIONS = ("bicubic", "gauss", "moffat", "airy", "sinc", "lorentzian2", "kolmogorov",
                "parabolic", "aniso-gauss", "motion")  # fmt: skip
SPLITS = ("auto", "region", "cube", "tile")
PLACES = 4
FWHM = 2 * math.sqrt(2 * math.log(2))  # full width at half maximum of a Gaussian with sigma 1
# Values that data providers write where nothing was measured, and the largest 16-bit numbers.
FILL_CODES = (65535.0, 32767.0, -999.0, -9999.0, -32767.0, -32768.0)
# Band edges in nm as published by ESA (Earth Online, pages of the missions IKONOS-2 and WorldView-3; the
# eight bands of WorldView-2 have the edges of the first eight of WorldView-3). `sensor_response`
# draws a smooth curve through half of the peak at both edges: an APPROXIMATION, not the
# response tables measured by the vendor.
_IKONOS = ((450, 530), (520, 610), (640, 720), (760, 860))
_VNIR = ((400, 450), (450, 510), (510, 580), (585, 625), (630, 690), (705, 745), (770, 895), (860, 1040))  # fmt: skip
_SWIR = ((1195, 1225), (1550, 1590), (1640, 1680), (1710, 1750), (2145, 2185), (2185, 2225),
         (2235, 2285), (2295, 2365))  # fmt: skip
SENSORS = {
    "ikonos3": _IKONOS[:3],
    "ikonos4": _IKONOS,
    "worldview2": _VNIR,
    "worldview3": _VNIR + _SWIR,
}
TASKS = ("super_resolution", "fusion")
SPLIT_BY_CUBE = 5  # at least this many cubes: split whole cubes, not tiles


def read_mat(path) -> dict[str, np.ndarray]:
    """The arrays of a MATLAB file, by name. MATLAB 7.3 files are HDF5: they need the package h5py,
    and store the axes in the reverse order. (Several files have this function: each is copied alone.)"""
    from scipy.io import loadmat

    try:
        found = loadmat(path)
        return {k: v for k, v in found.items() if k[:2] != "__" and isinstance(v, np.ndarray)}
    except NotImplementedError:  # scipy's answer to version 7.3
        try:
            import h5py
        except ImportError:
            raise ValueError(
                f"{path} is a MATLAB 7.3 file (HDF5), which needs the Python package h5py. Convert it: "
                "in MATLAB `save('scene.mat', 'cube', 'gt', '-v7')` with your own names, or in a Python "
                "that has h5py read the arrays and write them with numpy.savez"
            ) from None
        with h5py.File(path, "r") as f:
            return {
                k: np.array(v).T
                for k, v in f.items()
                if getattr(getattr(v, "dtype", None), "kind", "") in ("b", "i", "u", "f")
            }


def _arrays(path: str) -> dict[str, np.ndarray]:
    p = str(path).lower()
    if p.endswith(".mat"):
        return read_mat(path)
    if p.endswith(".npz"):
        with np.load(path) as z:
            return {k: z[k] for k in z.files}
    if p.endswith(".npy"):
        return {"array": np.load(path)}
    raise ValueError(f"unsupported file type: {path} (use .mat, .npz or .npy)")


def load(path: str, key: str | None = None, nan_ok: bool = False) -> np.ndarray:
    """(N, H, W, B) float32: one cube (H, W, B) or a stack of cubes (N, H, W, B).

    NaN and infinite values are refused, except with `nan_ok` (`build` leaves their tiles out).
    The array is `key`, else `hr` (or `HR`), else the only 3-D or 4-D array of the file."""
    arrs = _arrays(path)
    if key:
        if key not in arrs:
            raise ValueError(f"{path}: array {key!r} not found (has {sorted(arrs)})")
        a = arrs[key]
    elif "hr" in arrs or "HR" in arrs:
        a = arrs.get("hr", arrs.get("HR"))
    else:
        cands = [v for v in arrs.values() if v.ndim in (3, 4)]
        if len(cands) != 1:
            raise ValueError(f"cannot pick the cube among {sorted(arrs)}; pass --cube-key")
        a = cands[0]
    if a.ndim not in (3, 4):
        raise ValueError(f"a cube is (H, W, bands) or (N, H, W, bands), got shape {a.shape}")
    if a.dtype.kind == "c":
        raise ValueError("the cube holds complex numbers: save the magnitude, or two sets of bands")
    a = np.asarray(a, dtype=np.float32)
    if not nan_ok and not np.isfinite(a).all():
        raise ValueError("the cube contains NaN or infinite values")
    return a[None] if a.ndim == 3 else a


def spectral_response(msi_bands: int, bands: int, path: str | None = None) -> np.ndarray:
    """The spectral response R (msi_bands x bands): from `path` (.npy / .npz / .mat, one 2-D array,
    or the array named `response` / `R`), else the documented default: the bands are cut into
    `msi_bands` contiguous groups, each MSI channel is the group sum over sqrt(group size), so the
    rows are orthonormal (R R^T = I)."""
    if path:
        arrs = _arrays(path)
        named = [k for k in ("response", "R", "srf") if k in arrs]
        cands = [arrs[named[0]]] if named else [v for v in arrs.values() if v.ndim == 2]
        if len(cands) != 1:
            raise ValueError(
                f"cannot pick the spectral response in {path}: name the array `response`"
            )
        r = np.asarray(cands[0], dtype=np.float32)
        if not np.isfinite(r).all():
            raise ValueError(f"the spectral response {path} contains NaN or infinite values")
        if r.shape != (msi_bands, bands):
            raise ValueError(f"the spectral response must be ({msi_bands}, {bands}) = (msi channels, "
                             f"bands), got {r.shape}")  # fmt: skip
        return r
    r = np.zeros((msi_bands, bands), dtype=np.float32)
    for i in range(msi_bands):
        lo, hi = round(i * bands / msi_bands), round((i + 1) * bands / msi_bands)
        r[i, lo:hi] = (hi - lo) ** -0.5
    return r


def sensor_response(name: str, wavelengths) -> np.ndarray:
    """A sensor-like response (channels x bands) for bands centred at `wavelengths` (nm, or micrometres
    when all are below 100): for a channel with the published edges a and b the product of two
    logistic curves, l((w - a) / t) l((b - w) / t) with t = 0.08 (b - a), which is half of the peak at both
    edges; every row sums to 1, so a flat spectrum keeps its value. See `SENSORS` for the source."""
    if wavelengths is None:
        raise ValueError(f"--msi-response {name} needs the wavelengths of the bands: give --wavelengths FILE "
                         "(one number per band, in nm) or put an array `wavelengths` into the data file")  # fmt: skip
    wl = np.asarray(wavelengths, dtype=np.float64)
    if not np.isfinite(wl).all():
        raise ValueError("the wavelengths contain NaN or infinite values")
    wl = wl * 1000 if wl.max() < 100 else wl
    rows = []
    for i, (lo, hi) in enumerate(SENSORS[name], 1):
        if not ((wl >= lo) & (wl <= hi)).any():
            raise ValueError(f"--msi-response {name}: channel {i} ({lo} to {hi} nm) has no band of the cube, whose "
                             f"bands go from {wl.min():g} to {wl.max():g} nm. Take a response inside that range "
                             f"({', '.join(SENSORS)}), or your own matrix as a file")  # fmt: skip
        t = 0.08 * (hi - lo)
        x = np.clip(np.stack([(wl - lo) / t, (hi - wl) / t]), -500, 500)
        row = (1 / (1 + np.exp(-x))).prod(0)
        rows.append(row / row.sum())
    return np.asarray(rows, dtype=np.float32)


def load_wavelengths(path: str, bands: int) -> np.ndarray:
    """The wavelength of every band: a text or CSV file with one number per band, or .npy / .npz / .mat
    (the array `wavelengths`, or the only vector of the file)."""
    if str(path).lower().endswith((".npy", ".npz", ".mat")):
        arrs = _arrays(path)
        named = [arrs[k] for k in ("wavelengths", "wavelength") if k in arrs]
        cands = named[:1] or [v for v in arrs.values() if v.size == max(v.shape, default=0)]
        if len(cands) != 1:
            raise ValueError(f"cannot pick the wavelengths in {path}: name the array `wavelengths`")
        wl = np.asarray(cands[0], dtype=np.float64).ravel()
    else:
        with open(path, encoding="utf-8", errors="replace") as f:
            found = re.findall(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?", f.read())
        wl = np.asarray(found, dtype=np.float64)
        if not len(wl):
            raise ValueError(f"{path} holds no numbers: give one wavelength per band, in nm")
    if len(wl) != bands:
        raise ValueError(f"{path} holds {len(wl)} numbers, but the cube has {bands} bands: give one "
                         "wavelength per band")  # fmt: skip
    return wl


def data_wavelengths(path: str, bands: int) -> np.ndarray | None:
    """The array `wavelengths` of the data file itself, or None."""
    if str(path).lower().endswith(".npy") or not {"wavelengths", "wavelength"} & set(_arrays(path)):
        return None
    return load_wavelengths(path, bands)


def known_wavelengths(path, bands: int, file=None) -> list[float] | None:
    """The wavelengths for the axis of a spectrum: from `file` (--wavelengths), else the array `wavelengths` of
    the data file, which is the only one read; None when there is none, or not one per band."""
    try:
        if file:
            return load_wavelengths(file, bands).tolist()
        names, p = ("wavelengths", "wavelength"), str(path).lower()
        found: dict = {}
        if p.endswith(".mat"):
            from scipy.io import loadmat

            found = loadmat(path, variable_names=names)
        elif p.endswith(".npz"):
            with np.load(path) as z:
                found = {n: z[n] for n in names if n in z.files}
        waves = next((np.asarray(found[n], dtype=float).ravel() for n in names if n in found), None)
    except Exception:  # noqa: BLE001 - scipy has errors of its own for a damaged file; the axis is an extra
        return None
    return waves.tolist() if waves is not None and len(waves) == bands else None


def load_msi(path: str, key: str | None = None) -> np.ndarray:
    """(H, W, m) float32: the multispectral image of a fusion input (one cube)."""
    msi = load(path, key)
    if len(msi) != 1:
        raise ValueError(f"{path}: give one multispectral image (H, W, channels), got {len(msi)}")
    return msi[0]


def _number(value, option: str, positive: bool = True) -> float:
    value = float(value)
    if not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(
            f"{option} must be a {'positive ' if positive else ''}number, got {value:g}"
        )
    return value


def blur_params(mode: str, scale: int, blur: dict | None = None) -> dict:
    """The complete parameters of a kernel: `sigma` (HR pixels), `size` (side of the window), and for
    `aniso-gauss` the second `sigma2` and the `angle` in degrees; `motion` has `length` (pixels) and
    `angle` instead of `sigma`. {} for `bicubic`, which has none.

    Defaults: sigma = scale / 2, and 1.6 at scale 1 (deblurring; the Gaussian blur of Zhang et al., IRCNN,
    CVPR 2017); `gauss` is cut at 2 sigma when it goes with a decimation (as always here), at 4 sigma
    otherwise, like the others, which have longer tails; sigma2 = sigma / 2, angle = 45, length = 9. The
    size is even for an even scale and odd for an odd one, so that the middle of the window is the centre
    of the block."""
    blur = {k: v for k, v in (blur or {}).items() if v is not None}
    if mode not in DEGRADATIONS:
        raise ValueError(f"unknown degradation {mode!r}: one of {DEGRADATIONS}")
    if unknown := set(blur) - {"sigma", "size", "sigma2", "angle", "length"}:
        raise ValueError(f"unknown blur option {sorted(unknown)}")
    if mode == "bicubic":
        if blur:
            raise ValueError(
                "--degrade bicubic has a fixed kernel: --blur-* options are for the other kernels"
            )
        return {}
    if mode == "motion":
        if {"sigma", "sigma2"} & set(blur):
            raise ValueError(
                "--degrade motion is set by --blur-length and --blur-angle, not by a sigma"
            )
        out = {"length": _number(blur.get("length", 9.0), "--blur-length")}
        if out["length"] < 1:
            raise ValueError(f"--blur-length must be at least 1 pixel, got {out['length']:g}")
        out["angle"] = _number(blur.get("angle", 45.0), "--blur-angle", positive=False)
        half = (out["length"] - 1) / 2  # the line reaches this far, its pixels one more
        full = 2 * math.ceil(half) + 1 if scale % 2 else 2 * math.ceil(half + 0.5)
    else:
        if "length" in blur:
            raise ValueError(f"--blur-length is for --degrade motion, not {mode}")
        if mode != "aniso-gauss" and {"sigma2", "angle"} & set(blur):
            raise ValueError(
                f"--blur-sigma2 and --blur-angle are for --degrade aniso-gauss, not {mode}"
            )
        out = {"sigma": _number(blur.get("sigma", scale / 2 if scale > 1 else 1.6), "--blur-sigma")}
        if mode == "aniso-gauss":
            out["sigma2"] = _number(blur.get("sigma2", out["sigma"] / 2), "--blur-sigma2")
            out["angle"] = _number(blur.get("angle", 45.0), "--blur-angle", positive=False)
        cut = 2 if mode == "gauss" and scale > 1 else 4
        full = 2 * math.ceil(cut * out["sigma"]) + scale % 2
    size = int(blur.get("size", full))
    if size < 1:
        raise ValueError(f"--blur-size must be at least 1, got {size}")
    if (size - scale) % 2:
        raise ValueError(f"--blur-size {size} cannot be centred on a block of {scale} x {scale} pixels: use "
                         f"{size - 1 or 2} or {size + 1}")  # fmt: skip
    return {**out, "size": size}


def _radial(mode: str, r: torch.Tensor, width: float) -> torch.Tensor:
    """A radially symmetric kernel at the distances `r`, with the full width at half maximum `width`:

    moffat       (1 + (r/a)^2)^-b, b = 4.765           Moffat 1969; b from Trujillo et al. 2001
    lorentzian2  (1 + (r/a)^2)^-2                       the squared Lorentzian (Moffat with b = 2)
    airy         (2 J1(x) / x)^2, x proportional to r   Airy 1835, circular aperture
    parabolic    max(0, 1 - (r/a)^2)                    Epanechnikov 1969
    kolmogorov   Hankel transform of exp(-3.44 (f/f0)^(5/3))   Fried 1966, long exposure
    """
    if mode in ("moffat", "lorentzian2"):
        b = 4.765 if mode == "moffat" else 2.0
        a = width / (2 * math.sqrt(2 ** (1 / b) - 1))
        return (1 + (r / a) ** 2) ** -b
    if mode == "airy":
        x = (2 * 1.61633995 * r / width).clamp_min(1e-9)  # half of the peak at x = 1.616
        return (2 * torch.special.bessel_j1(x) / x) ** 2
    if mode == "parabolic":
        return (1 - 2 * (r / width) ** 2).clamp_min(0)
    # u = f / f0; the transfer function is below 1e-18 at u = 4.5; width = 0.975865 / f0
    u = torch.linspace(0, 4.5, 4001, dtype=r.dtype)
    otf = u * torch.exp(-3.44 * u ** (5 / 3))
    phase = 2 * math.pi * 0.975865 / width * r.reshape(-1, 1) * u
    return torch.trapezoid(otf * torch.special.bessel_j0(phase), u, dim=1).reshape(r.shape)


def blur_kernel(mode: str, scale: int, sigma=None, size=None, sigma2=None, angle=None, length=None,
                dtype=torch.float32) -> torch.Tensor:  # fmt: skip
    """(size, size) blur kernel, sum 1, sampled at the pixel centres around the centre of a
    scale x scale block. `sigma` sets the width of every kernel: its full width at half maximum is that of
    a Gaussian with this sigma (2.355 sigma), so kernels of one sigma differ in shape, not in width.
    `sinc` is the ideal low-pass sinc(x/a) sinc(y/a) (Shannon 1949, with negative lobes); `aniso-gauss` has
    sigma along `angle` (degrees, from the columns towards the rows) and sigma2 across; `motion` is a line
    of `length` pixels along `angle`: the weight of a pixel is max(0, 1 - its distance to the line), as
    the kernel "motion" of MATLAB's fspecial; for the others see `_radial`."""
    p = blur_params(mode, scale, {"sigma": sigma, "size": size, "sigma2": sigma2, "angle": angle,
                                  "length": length})  # fmt: skip
    if mode == "gauss":
        t = torch.arange(p["size"], dtype=dtype) - (p["size"] - 1) / 2
        g = torch.exp(-(t**2) / (2 * p["sigma"] ** 2))
        g = g / g.sum()
        return g[:, None] * g[None, :]
    t = torch.arange(p["size"], dtype=torch.float64) - (p["size"] - 1) / 2
    y, x = t[:, None], t[None, :]
    if mode == "sinc":
        a = FWHM * p["sigma"] / 1.2067091288  # sinc(x) is one half at x = 0.60335
        k = torch.sinc(y / a) * torch.sinc(x / a)
    elif mode in ("aniso-gauss", "motion"):
        c, s = math.cos(math.radians(p["angle"])), math.sin(math.radians(p["angle"]))
        along, across = c * x + s * y, c * y - s * x
        if mode == "motion":
            past = (along.abs() - (p["length"] - 1) / 2).clamp_min(0)  # beyond the end of the line
            k = (1 - torch.sqrt(across**2 + past**2)).clamp_min(0)
            return (k / k.sum()).to(dtype)
        k = torch.exp(-(along**2) / (2 * p["sigma"] ** 2) - across**2 / (2 * p["sigma2"] ** 2))
    else:
        k = _radial(mode, torch.sqrt(x**2 + y**2), FWHM * p["sigma"])
    return (k / k.sum()).to(dtype)


def blur_reach(mode: str, scale: int, blur: dict | None = None) -> int:
    """How many pixels outside its own block a low-resolution pixel sees."""
    if mode == "bicubic":  # the cubic kernel is 2 low-resolution pixels wide on both sides
        return math.ceil(1.5 * scale)
    return max(blur_params(mode, scale, blur)["size"] - scale, 0) // 2


def degrade(
    hr: torch.Tensor, scale: int, mode: str = "bicubic", blur: dict | None = None
) -> torch.Tensor:
    """(N, B, H, W) -> (N, B, H / scale, W / scale): the simulated low-resolution observation, without
    noise. `blur`: the options of `blur_params`; the border is mirrored."""
    p = blur_params(mode, scale, blur)
    if mode == "bicubic":
        return F.interpolate(hr, scale_factor=1 / scale, mode="bicubic", align_corners=False,
                             antialias=True)  # fmt: skip
    return filtered(hr, scale, blur_kernel(mode, scale, **p, dtype=hr.dtype))


def filtered(hr: torch.Tensor, scale: int, k: torch.Tensor) -> torch.Tensor:
    """`degrade` with a kernel of `blur_kernel` that is made already (on any device)."""
    k, given = k.to(hr.device), len(k)
    if (gap := (scale - given) // 2) > 0:  # a kernel smaller than the block
        k = F.pad(k, (gap, gap, gap, gap))
    bands, size = hr.shape[1], len(k)
    pad = (size - scale) // 2 if scale % 2 == 0 else size // 2
    if pad >= min(hr.shape[2:]):
        raise ValueError(f"the blur kernel ({size} x {size}) is too wide for an image of {hr.shape[2]} x "
                         f"{hr.shape[3]} pixels: use a smaller --blur-size (or --blur-sigma), or a larger --sr-patch")  # fmt: skip
    k = k.expand(bands, 1, -1, -1)
    x = F.pad(hr, (pad, pad, pad, pad), mode="reflect")
    if scale % 2 == 0:  # the centre of an even block lies between two pixels: an even kernel
        return F.conv2d(x, k, stride=scale, groups=bands)
    return F.conv2d(x, k, groups=bands)[..., scale // 2 :: scale, scale // 2 :: scale].contiguous()


def upsample(lr: torch.Tensor, scale: int, mode: str = "bicubic") -> torch.Tensor:
    """Classical interpolation (the references): nearest, bilinear or bicubic."""
    if mode == "nearest":
        return F.interpolate(lr, scale_factor=scale, mode="nearest")
    return F.interpolate(lr, scale_factor=scale, mode=mode, align_corners=False)


def tiles(cube: np.ndarray, size: int) -> np.ndarray:
    """Non-overlapping (size x size) tiles of one cube (H, W, B) -> (n, B, size, size)."""
    h, w = cube.shape[0] // size, cube.shape[1] // size
    c = cube[: h * size, : w * size].reshape(h, size, w, size, -1)
    return np.ascontiguousarray(c.transpose(0, 2, 4, 1, 3).reshape(h * w, -1, size, size))


def _split(n: int, seed: int, frac=(0.6, 0.2, 0.2)):
    perm = np.random.default_rng(seed).permutation(n)
    a, b = round(frac[0] * n), round((frac[0] + frac[1]) * n)
    return perm[:a], perm[a:b], perm[b:]


# ------------------------------------------------------------------------------- where the tiles are

PARTS = ("tr", "va", "te")
_BOX = "row,col,height,width"


def parse_region(text) -> list[int] | None:
    """`"row,col,height,width"` (pixels) -> four integers; None and lists pass through."""
    if text is None or not isinstance(text, str):
        return text
    try:
        return [int(v) for v in text.split(",")]
    except ValueError:
        raise ValueError(
            f"a region is {_BOX} in pixels, for example 0,0,128,320; got {text!r}"
        ) from None


def _strips(h: int, w: int, patch: int, scale: int, place: int) -> list[list[int]]:
    """The two default regions, [test, validation], of a place: strips at the two ends of the longer side
    (places 0, 1) or of the shorter side (2, 3), over the full width; 20 % of the tiles each. An odd place
    swaps the two."""
    size = (h, w)
    axis = int(h < w) ^ int(place >= 2)
    n = size[axis] // patch
    deep = max(1, round(0.2 * n)) * patch
    wide = size[1 - axis] // patch * patch
    ends = [0, (size[axis] - deep) // scale * scale]
    boxes = [[at, 0, deep, wide] if axis == 0 else [0, at, wide, deep] for at in ends]
    return boxes[::-1] if place % 2 else boxes


def _has_room(h: int, w: int, patch: int, scale: int, margin: int, place: int = 0) -> bool:
    """Both strips of `_strips`, their margins and one row of training patches fit into the scene."""
    t, v = _strips(h, w, patch, scale, place)
    long = int(t[0] == v[0])  # the axis the strips lie on
    return 2 * t[2 + long] + 2 * margin + patch <= (h, w)[long]


def _apart(a, b, margin: int) -> bool:
    """Two boxes with at least `margin` pixels between them, along the rows or the columns."""
    return any(a[i] + a[i + 2] + margin <= b[i] or b[i] + b[i + 2] + margin <= a[i] for i in (0, 1))


def _check_region(box, option: str, h: int, w: int, patch: int, scale: int) -> list[int]:
    """A region of the user, cut to whole tiles."""
    if len(box) != 4:
        raise ValueError(f"{option} is {_BOX} in pixels, for example 0,0,128,320; got {list(box)}")
    r, c, bh, bw = (int(v) for v in box)
    if r % scale or c % scale:
        raise ValueError(f"{option}: row and col must be a multiple of the scale {scale}; the nearest is "
                         f"{r // scale * scale},{c // scale * scale},{bh},{bw}")  # fmt: skip
    if min(r, c) < 0 or r + bh > h or c + bw > w:
        raise ValueError(f"{option} {r},{c},{bh},{bw} is outside the scene ({h} x {w} pixels)")
    if min(bh, bw) < patch:
        raise ValueError(
            f"{option} is smaller than one tile ({patch} x {patch} pixels, --sr-patch)"
        )
    return [r, c, bh // patch * patch, bw // patch * patch]


def _regions(h, w, patch, scale, margin, place, test, val) -> dict[str, list[int]]:
    """The test and the validation region: the ones given, the default strips for the rest."""
    given = {k: _check_region(box, f"--{k}-region", h, w, patch, scale)
             for k, box in (("test", test), ("val", val)) if box is not None}  # fmt: skip
    if not given:
        t, v = _strips(h, w, patch, scale, place)
        if not _has_room(h, w, patch, scale, margin, place):
            raise ValueError(f"a scene of {h} x {w} pixels has no room for a test region, a validation region and a "
                             f"margin of {margin} pixels with tiles of {patch}: use a smaller --sr-patch, or the "
                             "random split of tiles with --sr-split tile (its scores depend on the seed)")  # fmt: skip
        return {"test": t, "val": v}
    for missing, other in (("test", "val"), ("val", "test")):
        if missing not in given:
            boxes = [b for p in (place, place ^ 2) for b in _strips(h, w, patch, scale, p)]
            boxes = boxes if missing == "test" else [boxes[i] for i in (1, 0, 3, 2)]
            free = [b for b in boxes if _apart(b, given[other], margin)]
            if not free:
                raise ValueError(f"no default place for the other region keeps {margin} pixels from --{other}-region: "
                                 f"give --{missing}-region too")  # fmt: skip
            given[missing] = free[0]
    if not _apart(given["test"], given["val"], margin):
        raise ValueError(f"--test-region and --val-region must be at least {margin} pixels apart (the margin: "
                         "the reach of the blur, in whole low-resolution pixels)")  # fmt: skip
    return given


def _grid(h: int, w: int, patch: int, stride: int, row0: int = 0, col0: int = 0) -> np.ndarray:
    """(n, 2) rows and columns of the patches of a regular grid that starts at (row0, col0)."""
    r, c = np.arange(row0, h - patch + 1, stride), np.arange(col0, w - patch + 1, stride)
    return np.stack(np.meshgrid(r, c, indexing="ij"), -1).reshape(-1, 2)


def _train_grid(h, w, patch, stride, scale, margin, boxes) -> np.ndarray:
    """The training patches of a scene: those of the grid that keep the margin from every box. The grid
    starts where most patches fit (the first such start), so the space next to a margin is used."""
    best = np.zeros((0, 2), dtype=np.int64)
    for r0 in range(0, stride, scale):
        for c0 in range(0, stride, scale):
            g = _grid(h, w, patch, stride, r0, c0)
            ok = np.ones(len(g), dtype=bool)
            for r, c, bh, bw in boxes:
                ok &= (
                    (g[:, 0] + patch + margin <= r)
                    | (r + bh + margin <= g[:, 0])
                    | (g[:, 1] + patch + margin <= c)
                    | (c + bw + margin <= g[:, 1])
                )
            if ok.sum() > len(best):
                best = g[ok]
    return best


def _of_cubes(cubes, grid: np.ndarray) -> np.ndarray:
    """(n, 3) cube, row, column: the same grid in each of `cubes`."""
    return np.concatenate([np.column_stack([np.full(len(grid), i), grid]) for i in cubes]).astype(
        np.int64
    )


def _layout(shape, split, seed, patch, stride, scale, margin, place, test, val):
    """Where every tile lies. Returns ({part: (n, 3) cube, row, column}, area (N, H, W): 0 training, 1
    validation, 2 test, 3 none of them, the regions or None, `order`: the numbers of a random split)."""
    n, h, w = shape
    area = np.full((n, h, w), 3, dtype=np.uint8)
    if split == "region":
        boxes = _regions(h, w, patch, scale, margin, place, test, val)
        at = {}
        area[:] = 0
        for r, c, bh, bw in boxes.values():
            area[:, max(r - margin, 0) : r + bh + margin, max(c - margin, 0) : c + bw + margin] = 3
        for part, code, name in (("va", 1, "val"), ("te", 2, "test")):
            r, c, bh, bw = boxes[name]
            at[part] = _of_cubes(range(n), _grid(bh, bw, patch, patch) + [r, c])
            area[:, r : r + bh, c : c + bw] = code
        train = _train_grid(h, w, patch, stride, scale, margin, boxes.values())
        if not len(train):
            raise ValueError(f"no training patch of {patch} pixels fits outside the test region {boxes['test']} and the "
                             f"validation region {boxes['val']} with a margin of {margin}: use smaller regions or a "
                             "smaller --sr-patch")  # fmt: skip
        return {"tr": _of_cubes(range(n), train), **at}, area, boxes, None
    whole = _grid(h, w, patch, patch)
    if split == "cube":
        order = _split(n, seed)
        if min(len(o) for o in order) == 0:
            raise ValueError(f"too few cubes ({n}) for a 60/20/20 split by cube: --sr-split region tests on fixed "
                             "regions of each scene")  # fmt: skip
        at = {p: _of_cubes(o, _grid(h, w, patch, stride if p == "tr" else patch))
              for p, o in zip(PARTS, order, strict=True)}  # fmt: skip
        for code, o in enumerate(order):
            area[o] = code
        return at, area, None, order
    allt = _of_cubes(range(n), whole)
    order = _split(len(allt), seed)
    if min(len(o) for o in order) == 0:
        raise ValueError(f"too few tiles ({len(allt)}) of {patch} pixels for a 60/20/20 "
                         "split: use a smaller --sr-patch or a larger cube")  # fmt: skip
    for code, o in enumerate(order):
        for i, r, c in allt[o]:
            area[i, r : r + patch, c : c + patch] = code
    return {p: allt[o] for p, o in zip(PARTS, order, strict=True)}, area, None, order


WHOLE = "+"  # after the name of a part: its images in one piece, not its tiles


def _pieces(at: dict, boxes: dict | None, shape, patch: int) -> tuple[dict, dict]:
    """Where the validation and test images lie that are restored in one piece: ({part: (n, 3) scene, row,
    column}, {part: (height, width)}). The region of every scene, or the whole cube (without a rest that is
    smaller than a tile)."""
    corner, size = {}, {}
    for p, name in (("va", "val"), ("te", "test")):
        r, c, h, w = boxes[name] if boxes else (0, 0, *(v // patch * patch for v in shape[1:]))
        corner[p] = _of_cubes(np.unique(at[p][:, 0]), np.array([[r, c]]))
        size[p] = (h, w)
    return corner, size


def _msi_whole(chw, corner, size, bad, found, response, lo, hi) -> torch.Tensor:
    """The multispectral image of whole regions, invalid pixels filled as in the low-resolution image."""
    out = []
    h, w = size
    for i, r, c in corner:
        img = np.ascontiguousarray((chw[i] - lo) / hi, dtype=np.float32)
        if found:
            fill_invalid(img, bad[i])
        out.append(
            torch.einsum("mc,chw->mhw", response, torch.from_numpy(img[:, r : r + h, c : c + w]))
        )
    return torch.stack(out)


def _crop(img: np.ndarray | list, at: np.ndarray, size) -> np.ndarray:
    """(n, C, h, w) patches of the images (N, C, H, W) at the positions (cube, row, column); `size` is the
    side of a square or (h, w)."""
    ph, pw = (size, size) if isinstance(size, int) else size
    out = np.empty((len(at), img[0].shape[0], ph, pw), dtype=np.float32)
    for k, (i, r, c) in enumerate(at):
        out[k] = img[i][:, r : r + ph, c : c + pw]
    return out


# -------------------------------------------------------------------------------- invalid values


def _limits(values: np.ndarray) -> dict:
    """What cannot be a measurement among finite values: {"codes": [...], "below": x, "above": x} (keys only
    when found; a value below / above the limit is invalid).

    - a known fill value (`FILL_CODES`) with no other value within 10 % of its size;
    - a group of values at one end, less than half of all, that lies farther from the rest than the
      rest is wide (measured from its 1st or 99th percentile): negative numbers that wrapped around in an
      unsigned file, saturated detectors, spikes. The rest must have at least 16 different values,
      in 1000 or more: gaps between a few levels say nothing."""
    v, out = np.sort(values, axis=None), {}
    codes = []
    for code in FILL_CODES:
        key = v.dtype.type(code) if v.dtype in (np.float32, np.float64) else code  # no copy of `v`
        i, j = np.searchsorted(v, key, "left"), np.searchsorted(v, key, "right")
        near = [abs(float(x) - code) for x in (*v[max(i - 1, 0) : i], *v[j : j + 1])]
        if j > i and near and min(near) >= 0.1 * abs(code) and 2 * (j - i) < len(v):
            codes.append(code)
            v = np.concatenate([v[:i], v[j:]])
    if codes:
        out["codes"] = codes
    if len(v) < 1000:
        return out
    half, tail = len(v) // 2, len(v) // 100
    low = np.flatnonzero(np.diff(v[: half + 1]) > v[-1 - tail] - v[1 : half + 1])
    if len(low) and len(np.unique(v[low[-1] + 1 :])) >= 16:
        v = v[low[-1] + 1 :]
        out["below"] = float(v[0])
    half, tail = len(v) // 2, len(v) // 100
    high = np.flatnonzero(np.diff(v[half:]) > v[half:-1] - v[tail])
    if len(high) and len(np.unique(v[: half + high[0] + 1])) >= 16:
        out["above"] = float(v[half + high[0]])
    return out


def _outside(x: np.ndarray, rule: dict) -> np.ndarray:
    """True where a value is not finite or is invalid by the rule of `_limits` (or `max`)."""
    bad = ~np.isfinite(x)
    for code in rule.get("codes", ()):
        bad |= x == code
    if "below" in rule:
        bad |= x < rule["below"]
    for k in ("above", "max"):
        if k in rule:
            bad |= x > rule[k]
    return bad


def count_invalid(cube: np.ndarray, pre: dict) -> int:
    """Values of a new cube that would have been called invalid in the training scene."""
    return int(_outside(cube, pre["valid"]).sum()) if "valid" in pre else 0


def _find_invalid(cubes, area, valid_max) -> tuple[dict, np.ndarray, dict | None]:
    """(rule, bad pixels (N, H, W), report or None). The rule comes from the training area alone. In the
    validation and test areas the same search runs on their values together with those of training, and it
    decides only which of their own tiles are left out."""
    fixed = {} if valid_max is None else {"max": _number(valid_max, "--valid-max", positive=False)}
    usable = lambda x: x[~_outside(x, fixed)]
    train = usable(cubes[area == 0])
    if not len(train):
        raise ValueError("the training part holds no valid number" + (
            f": --valid-max {valid_max:g} is below every value" if fixed else " (only NaN or infinite values)"))  # fmt: skip
    rule = {**_limits(train), **fixed}
    train = train[~_outside(train, rule)]
    rules, lo, hi = [rule], train.min(), train.max()
    values = _outside(cubes, rule)
    for code in (1, 2):
        own = cubes[area == code]
        new = usable(own)
        if len(new) and (new.min() < lo or new.max() > hi):
            rules.append({**_limits(np.concatenate([train, new])), **fixed})
            values[area == code] = _outside(own, rules[-1])
    flat = np.zeros(area.shape, dtype=bool)
    if cubes.shape[3] >= 3:  # no spectrum at all: the fill of a rotated or cut scene
        flat = (cubes == cubes[..., :1]).all(3)
    bad = values.any(3) | flat
    if not bad.any():
        return {k: v for k, v in rule.items() if k == "max"}, bad, None
    what = ["NaN or infinite"] if (~np.isfinite(cubes)).any() else []
    what += [
        f"the fill value {c:g}" for c in sorted({c for r in rules for c in r.get("codes", ())})
    ]
    report = {"values": int(values.sum()), "pixels": int(bad.sum()),
              "bands": np.flatnonzero(values.any((0, 1, 2))).tolist()}  # fmt: skip
    left = cubes[values]  # said with the values that were found, not with the limits next to them
    left = left[np.isfinite(left) & ~np.isin(left, [c for r in rules for c in r.get("codes", ())])]
    left = left[left <= fixed.get("max", np.inf)]
    if any("below" in r for r in rules):
        report["below"] = float(left[left < lo].max())
        what.append(f"{report['below']:g} and less, far from all other values")
    if any("above" in r for r in rules):
        report["above"] = float(left[left > hi].min())
        what.append(f"{report['above']:g} and more, far from all other values")
    if fixed:
        what.append(f"above --valid-max {valid_max:g}")
    if flat.any():
        what.append(f"{int(flat.sum())} pixels with the same value in every band")
    text = f"{report['values']} values in {report['pixels']} of {bad.size} pixels are not measurements ({'; '.join(what)})"
    if values.any():
        top = values.sum((0, 1, 2))
        most = [int(b) for b in np.argsort(-top, kind="stable")[:8] if top[b]]
        text += f", in {len(report['bands'])} band(s), most in band(s) {', '.join(map(str, most))} (counted from 0)"
    high = cubes[values & np.isfinite(cubes)]
    if "above" in report and report["above"] > 64000 and high.max() <= 65535:
        text += (". They look like small negative numbers stored as unsigned 16-bit integers: save the cube with "
                 "cube.astype('int16') and they are ordinary values")  # fmt: skip
    return rule, bad, {**report, "text": text}


def fill_invalid(img: np.ndarray, bad: np.ndarray) -> None:
    """Give the invalid pixels of an image (C, H, W) the spectrum of the nearest valid pixel of their row; a row
    without one gets the nearest row that has one. No scored block sees such a pixel itself, but the input
    of a whole region shows it to the network next to the blocks."""
    rows = np.flatnonzero(~bad.all(1))
    if not len(rows):
        img[:] = 0.0
        return
    nearest = lambda have, n: have[np.rint(np.interp(np.arange(n), have, np.arange(len(have)))).astype(int)]  # fmt: skip
    for r in rows[bad[rows].any(1)]:
        img[:, r] = img[:, r, nearest(np.flatnonzero(~bad[r]), bad.shape[1])]
    img[:] = img[:, nearest(rows, len(bad))]


def _drop_invalid(
    at: dict, bad: np.ndarray, patch: int, reach: int, found: dict, whole=None
) -> tuple[dict, dict]:
    """The tiles whose target or input (blur support included) holds no invalid pixel. `whole`: the (h, w)
    of the validation and test images when they are not tiles of `patch` pixels."""
    keep = {}
    for part, pos in at.items():
        h, w = whole if whole and part != "tr" else (patch, patch)
        keep[part] = np.array(
            [not bad[i, max(r - reach, 0) : r + h + reach, max(c - reach, 0) : c + w + reach].any()
             for i, r, c in pos], dtype=bool)  # fmt: skip
    for part, name in (("te", "test"), ("va", "validation"), ("tr", "training")):
        if not keep[part].any():
            raise ValueError(
                f"no {name} tile of {patch} pixels is left: {found['text']}. Tiles that see such a value are left out. "
                "Repair the data or remove those bands, use a smaller --sr-patch, move the regions "
                "(--region-place, --test-region, --val-region), or take the values as they are with --keep-invalid"
            )
    return {p: at[p][keep[p]] for p in at}, {p: int((~keep[p]).sum()) for p in at}


# ----------------------------------------------------------------------------------------- noise


def _noise_std(clean: torch.Tensor, snr: float, shift: torch.Tensor, hi: float) -> torch.Tensor:
    """Standard deviation per channel, in scaled units, of white Gaussian noise with
    SNR = 10 log10(mean(x^2) / sigma^2) dB; x: the noise-free training tiles in the units of the file."""
    power = (clean.double() * hi + shift[:, None, None]).square().mean((0, 2, 3))
    return ((power / 10 ** (snr / 10)).sqrt() / hi).float()


def _white(key: list[int], shape) -> np.ndarray:
    """Standard normal numbers: the same for the same key, on every computer."""
    return np.random.default_rng(key).standard_normal(shape, dtype=np.float32)


NOISE_KINDS = ("white", "per-band", "stripes", "deadlines", "impulse", "mixture")
IMPULSE_RATES = (0.1, 0.3, 0.5, 0.7)
COLUMN_SHARE = (0.05, 0.15)


def corrupt(img: np.ndarray, rng: np.random.Generator, case: dict) -> np.ndarray:
    """An image (C, H, W) with peak 1 plus one draw of the noise `case`: {"kind", and "std": the standard
    deviation of white noise (one number, or one per band), or "levels": what the level of every band is
    drawn from, on the 0-255 scale}.

    white       Gaussian noise, the same level everywhere (or the level of the band)
    per-band    Gaussian noise whose level is drawn for every band from `levels`
    stripes     per-band noise; in a third of the bands 5 to 15 % of the columns are shifted, each by its
                own constant from the uniform distribution on [-0.25, 0.25]
    deadlines   per-band noise; in a third of the bands 5 to 15 % of the columns are 0
    impulse     per-band noise; in a third of the bands 10, 30, 50 or 70 % of the pixels are 0 or 1 (salt and
                pepper, half each)
    mixture     per-band noise, and a third of the bands for each of the three

    The cases and their numbers are those of QRNN3D (Wei, Fu and Huang, IEEE TNNLS 32(1), 2021,
    arXiv:2003.04547) as in the training code of the authors (github.com/Vandermode/QRNN3D,
    utility/dataset.py; their test files put stripes, dead lines or impulses into 10 of 31 bands). Written
    from that description: no code was copied. Values are not clipped to [0, 1]."""
    n, h, w = img.shape
    kind = case["kind"]
    std = (np.asarray(case["std"], dtype=np.float32) if kind == "white"
           else rng.choice(np.asarray(case["levels"], dtype=np.float32), n) / 255)  # fmt: skip
    out = img + np.broadcast_to(std, (n,))[:, None, None] * rng.standard_normal(
        img.shape, dtype=np.float32
    )
    if kind in ("white", "per-band"):
        return out.astype(np.float32)
    bands, third = rng.permutation(n), n // 3
    low, high = (math.ceil(share * w) for share in COLUMN_SHARE)
    order = ("stripes", "deadlines", "impulse")
    for at, name in enumerate(order if kind == "mixture" else (kind,)):
        for b in bands[at * third : (at + 1) * third]:
            if name == "impulse":
                hit = rng.random((h, w)) < rng.choice(IMPULSE_RATES)
                out[b][hit] = (rng.random((h, w)) < 0.5)[hit]
                continue
            columns = rng.permutation(w)[: rng.integers(low, high + 1)]
            if name == "deadlines":
                out[b][:, columns] = 0
            else:
                out[b][:, columns] += rng.uniform(-0.25, 0.25, len(columns))
    return out.astype(np.float32)


# --------------------------------------------------------------------------------------- the data


def _check_options(split, task, scale, patch, stride, place, regions, noise_snr, msi_noise_snr,
                   valid_max, keep_invalid, least: int = 2):  # fmt: skip
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}: one of {SPLITS}")
    if scale < least:
        raise ValueError(f"--scale must be at least {least}")
    if patch % scale or patch // scale < 4:
        better = max(4, math.ceil(patch / scale)) * scale
        raise ValueError(f"--sr-patch {patch} must be a multiple of --scale {scale} and give low-resolution "
                         f"tiles of at least 4 pixels: use --sr-patch {better}")  # fmt: skip
    if stride is not None and (stride < 1 or stride % scale):
        raise ValueError(
            f"--sr-stride must be a positive multiple of --scale {scale}, got {stride}"
        )
    if stride is not None and split == "tile":
        raise ValueError("--sr-stride makes training patches overlap, which leaks with --sr-split tile: use "
                         "--sr-split region")  # fmt: skip
    if place not in range(PLACES):
        raise ValueError(f"--region-place must be 0 to {PLACES - 1}, got {place}")
    if split in ("tile", "cube") and (place or any(r is not None for r in regions)):
        raise ValueError(
            f"--region-place, --test-region and --val-region need --sr-split region, not {split}"
        )
    for value, option in ((noise_snr, "--noise-snr"), (msi_noise_snr, "--msi-noise-snr")):
        if value is not None:
            _number(value, option, positive=False)
    if msi_noise_snr is not None and task != "fusion":
        raise ValueError("--msi-noise-snr needs a multispectral image: --task fusion")
    if keep_invalid and valid_max is not None:
        raise ValueError(
            "--valid-max leaves values out and --keep-invalid keeps all: give one of them"
        )


def build(
    cubes: np.ndarray,
    scale: int = 2,
    patch: int = 32,
    seed: int = 0,
    degradation: str = "bicubic",
    task: str = "super_resolution",
    msi_bands: int = 4,
    response: np.ndarray | None = None,
    *,
    split: str | None = None,
    stride: int | None = None,
    place: int = 0,
    test_region=None,
    val_region=None,
    blur: dict | None = None,
    noise_snr: float | None = None,
    msi_noise_snr: float | None = None,
    valid_max: float | None = None,
    keep_invalid: bool = True,
    response_name: str | None = None,
) -> dict:
    """The data dict of the trainer: X = low-resolution tiles (fusion: the packed [bicubic-upsampled
    low-resolution tile | MSI tile]), y = high-resolution tiles.

    split: "region" (fixed regions, does not depend on `seed`), "cube", "tile", "auto" (cubes from 5 cubes,
        else regions, else tiles when a scene is too small for regions); None: as before 2.20.0 (cubes from 5 cubes, else tiles)
    stride: distance of the training patches (region: half a patch by default; cube: a whole patch)
    place: 0 to 3, where the default regions lie (`_strips`); test_region, val_region: (row, col, height,
        width) in pixels, the same in every cube
    blur: options of the kernel (`blur_params`)
    noise_snr, msi_noise_snr: white Gaussian noise in dB (`_noise_std`): one level per band for the whole
        data set, from the power of the training tiles, as a sensor has
    valid_max, keep_invalid: values above `valid_max` are invalid; `keep_invalid` takes every number as
        a measurement
    response_name: only written down

    `units` numbers the independent evaluation units (the cube, or the tile of one scene) and `tile_at` holds
    the cube, row and column of every tile."""
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}: one of {TASKS}")
    fusion = task == "fusion"
    count, height, width, bands = (int(v) for v in cubes.shape)
    if fusion:
        if not 1 <= msi_bands <= bands:
            raise ValueError(
                f"--msi-bands must be between 1 and the {bands} bands, got {msi_bands}"
            )
        resp = (
            spectral_response(msi_bands, bands)
            if response is None
            else np.asarray(response, dtype=np.float32)
        )
        if resp.shape != (msi_bands, bands):
            raise ValueError(
                f"the spectral response must be ({msi_bands}, {bands}), got {resp.shape}"
            )
    old = split is None  # a config.yaml from before 2.20.0
    split = "auto" if old else split
    _check_options(split, task, scale, patch, stride, place, (test_region, val_region), noise_snr,
                   msi_noise_snr, valid_max, keep_invalid)  # fmt: skip
    kernel = blur_params(degradation, scale, blur)
    if min(height, width) < patch:
        raise ValueError(f"the cube ({height} x {width}) is smaller than one tile ({patch})")
    reach = blur_reach(degradation, scale, kernel)
    margin = math.ceil(reach / scale) * scale
    if split == "auto":
        asked = place or any(v is not None for v in (stride, test_region, val_region))
        room = asked or _has_room(
            height // scale * scale, width // scale * scale, patch, scale, margin
        )
        split = "cube" if count >= SPLIT_BY_CUBE else "region" if room and not old else "tile"
    region = split == "region"
    whole = region or (split == "cube" and not old)
    if not whole:  # every tile is made small alone and sees only itself
        reach = 0
    if not region:
        margin = 0
    if whole:  # the whole scene is made small: whole low-resolution pixels only
        height, width = height // scale * scale, width // scale * scale
        cubes = cubes[:, :height, :width]
    if stride is None:
        stride = max(patch // 2 // scale, 1) * scale if region else patch
    at, area, boxes, order = _layout((count, height, width), split, seed, patch, stride, scale, margin, place,
                                     test_region, val_region)  # fmt: skip
    rule, found, bad = {}, None, None
    if keep_invalid:
        if not np.isfinite(cubes).all():
            raise ValueError(
                "the cube contains NaN or infinite values, which --keep-invalid cannot use"
            )
    else:
        rule, bad, found = _find_invalid(cubes, area, valid_max)
        if found:
            at, found["tiles_left_out"] = _drop_invalid(at, bad, patch, reach, found)
    chw = cubes.transpose(0, 3, 1, 2)
    hr = {p: _crop(chw, at[p], patch) for p in PARTS}
    lo = min(0.0, float(hr["tr"].min()))
    hi = float(hr["tr"].max()) - lo or 1.0
    y = {p: torch.from_numpy(((x - lo) / hi).astype(np.float32)) for p, x in hr.items()}
    del hr
    corner, wide = _pieces(at, boxes, (count, height, width), patch) if whole else ({}, {})
    if whole:
        small = []
        for i in range(count):
            img = np.ascontiguousarray((chw[i] - lo) / hi, dtype=np.float32)
            if found:
                fill_invalid(img, bad[i])
            small.append(
                degrade(torch.from_numpy(img)[None], scale, degradation, kernel)[0].numpy()
            )
        lr = {
            p: torch.from_numpy(_crop(small, at[p] // [1, scale, scale], patch // scale))
            for p in PARTS
        }
        lr |= {p + WHOLE: torch.from_numpy(_crop(small, corner[p] // [1, scale, scale],
                                                 [v // scale for v in wide[p]])) for p in corner}  # fmt: skip
    else:
        lr = {p: degrade(x, scale, degradation, kernel) for p, x in y.items()}

    def noisy(clean: dict, snr: float, shift: torch.Tensor, tag: int, step: int) -> dict:
        """`clean` tiles plus one noise field per image (whole scenes) or per part of the split."""
        std, n = _noise_std(clean["tr"], snr, shift, hi), len(shift)
        out = {}
        if whole:
            fields = [
                _white([place, tag, i], (n, height // step, width // step)) for i in range(count)
            ]
        for j, p in enumerate(clean):
            if whole:
                where = corner[p[:2]] if p.endswith(WHOLE) else at[p]
                z = _crop(fields, where // [1, step, step], tuple(clean[p].shape[2:]))
            else:
                z = _white([place, tag, j], tuple(clean[p].shape))
            out[p] = clean[p] + std[:, None, None] * torch.from_numpy(z)
        return out

    if noise_snr is not None:
        lr = noisy(lr, noise_snr, torch.full((bands,), lo, dtype=torch.float64), 1, scale)
    by_cube = split == "cube"
    in_bands = bands + msi_bands if fusion else bands
    side = (
        patch if fusion else patch // scale
    )  # the network sees the high-resolution grid in fusion
    info = {"task": task, "cubes": count, "cube_shape": [int(v) for v in cubes.shape[1:]], "split_by": split,
            "patch": patch, "scale": int(scale), "degradation": degradation, "blur": kernel,
            "n_train": len(y["tr"]), "n_val": len(y["va"]), "n_test": len(y["te"]), "stride": stride,
            "margin": margin, "regions": boxes, "invalid": found, "whole": whole,
            "noise": {"lr_snr": noise_snr, "msi_snr": msi_noise_snr}, "response": response_name}  # fmt: skip
    d = {
        "task": "super_resolution", "kind": "hsi_sr", "classes": None, "in_dim": in_bands, "out_dim": bands,
        "scale": int(scale), "primary": "psnr", "shape": [in_bands, side, side],
        "seed": seed, "keys": {}, "y_raw": {}, "Xnp": {}, "eval_batch": 64,
        "preprocess": {"type": "hsi_sr", "lo": lo, "hi": hi, "scale": int(scale), "tile": patch // scale,
                       "bands": bands, "degradation": degradation, "blur": kernel},
        "info": info, "tile_at": at,
        "units": {p: at[p][:, 0].copy() if by_cube else np.arange(len(at[p])) for p in ("va", "te")},
    }  # fmt: skip
    if rule:
        d["preprocess"]["valid"] = rule
    if region:  # the number of the first pixel of every tile
        order = [at[p] @ [height * width, width, 1] for p in PARTS]
    elif split == "tile":
        per_row = width // patch
        order = [
            at[p] // [1, patch, patch] @ [height // patch * per_row, per_row, 1] for p in PARTS
        ]
    d["split"] = {
        "unit": "region tile" if region else split,
        "train": order[0],
        "val": order[1],
        "test": order[2],
    }  # what `dlnet pack` stores: the row numbers of every part
    if fusion:
        d["preprocess"].update(fusion=True, msi_bands=int(msi_bands), response=resp.tolist())
        info["msi_bands"] = int(msi_bands)
        r = torch.from_numpy(resp)
        msi = {p: torch.einsum("mc,nchw->nmhw", r, y[p]) for p in PARTS}
        for p in corner:
            msi[p + WHOLE] = _msi_whole(chw, corner[p], wide[p], bad, found, r, lo, hi)
        if msi_noise_snr is not None:
            msi = noisy(msi, msi_noise_snr, lo * r.double().sum(1), 2, 1)
        d["Xlr"] = {p: lr[p] for p in PARTS}
    if whole:
        low = {p: lr[p + WHOLE] for p in corner}
        images = {p: torch.cat([upsample(low[p], scale, "bicubic"), msi[p + WHOLE]], 1) if fusion
                  else low[p] for p in corner}  # fmt: skip
        _whole(d, (side, side), 1 if fusion else scale, images, corner,
               dict.fromkeys(corner, (patch, patch)), low)  # fmt: skip
    for k in PARTS:
        d["y" + k] = y[k]
        d["y_raw"][k] = y[k].numpy()
        d["Xnp"][k] = lr[k].reshape(len(lr[k]), -1).numpy()
        d["X" + k] = torch.cat([upsample(lr[k], scale, "bicubic"), msi[k]], 1) if fusion else lr[k]
    d["protocol"] = _describe(info, d["preprocess"], place)
    options = {"split": split, "stride": None if split == "tile" else stride, "place": place, "test_region": test_region,
               "val_region": val_region, "blur": kernel or None, "noise_snr": noise_snr,
               "msi_noise_snr": msi_noise_snr, "valid_max": valid_max, "keep_invalid": keep_invalid,
               "response_name": response_name}  # fmt: skip
    d["options"] = {k: v for k, v in options.items() if v is not None}
    return d


def kernel_text(b: dict) -> str:
    """The parameters of `blur_params` in words."""
    if not b:
        return " with anti-aliasing"
    if "length" in b:
        return f", a line of {b['length']:g} pixels at {b['angle']:g} degrees, kernel {b['size']} x {b['size']}"
    text = f", sigma {b['sigma']:g} pixels, kernel {b['size']} x {b['size']}"
    if "angle" in b:
        text += f", sigma {b['sigma2']:g} across, angle {b['angle']:g} degrees"
    return text


def scale_text(pre: dict) -> str:
    """The scaling of the values as a formula: `(x + 27) / 616`, or `x / 8000` without a shift."""
    lo = f"{abs(pre['lo']):g}"
    top = "x" if lo == "0" else f"(x {'-' if pre['lo'] > 0 else '+'} {lo})"
    return f"{top} / {pre['hi']:g}"


_CUBES = "every method restores a validation or test cube in one piece"


def _describe(info: dict, pre: dict, place: int) -> list[str]:
    """The conditions of the experiment in sentences: the leaderboard, the profile and config.yaml carry
    them, and a paper needs them."""
    s, p = info["scale"], info["patch"]
    box = lambda b: ",".join(map(str, b))
    if info["split_by"] == "region":
        text = (f"Split: fixed regions ({_BOX}), place {place}: test {box(info['regions']['test'])}, validation "
               f"{box(info['regions']['val'])}{' in each scene' if info['cubes'] > 1 else ''}; every method restores a "
               f"region in one piece, and the scores are taken over its blocks of {p} x {p} pixels; training patches of {p} x {p} with stride {info['stride']} outside both "
               f"regions and a margin of {info['margin']} pixels. The seed does not move them.")  # fmt: skip
    elif info["split_by"] == "cube":
        text = (f"Split: whole cubes, 60/20/20 at random with the seed; training patches of {p} x {p} pixels with stride "
               f"{info['stride']}; {_CUBES if info['whole'] else 'tiles restored one by one'}.")  # fmt: skip
    else:
        text = (
            f"Split: tiles of {p} x {p} pixels of the same scene, 60/20/20 at random with the seed; every tile is "
            "restored alone, without its neighbours, so the scores are lower than those of a region in one piece."
        )
    out = [text]
    out.append(f"Degradation: {info['degradation']}{kernel_text(info['blur'])}, one value per block of {s} x {s} pixels "
               f"({'of the whole scene' if info['whole'] else 'of each tile alone'}).")  # fmt: skip
    for key, name in (("lr_snr", "low-resolution cube"), ("msi_snr", "multispectral image")):
        if (snr := info["noise"][key]) is not None:
            out.append(f"Noise: white Gaussian noise of {snr:g} dB SNR per band on the {name} (signal power of the "
                       "training tiles).")  # fmt: skip
    if pre.get("fusion"):
        out.append(f"Multispectral image: simulated, {pre['msi_bands']} channels, spectral response "
                   f"{info['response'] or 'contiguous groups of bands'}.")  # fmt: skip
    if info["invalid"]:
        left = info["invalid"]["tiles_left_out"]
        out.append(f"Invalid values: {info['invalid']['text']}. Tiles that would see one are left out: {left['tr']} "
                   f"training, {left['va']} validation, {left['te']} test.")  # fmt: skip
    out.append(
        f"Values: {scale_text(pre)} from the training patches; PSNR has peak 1 on this scale."
    )
    return out


def from_config(path: str, cube_key: str | None, dc: dict, seed: int) -> dict:
    """The data of a package from the `data` part of its config.yaml. One without `protocol` (before
    2.20.0) gives the split and the values of that time."""
    protocol = dc.get("protocol", {})
    d = build(load(path, cube_key, nan_ok=bool(protocol)), scale=dc["scale"], patch=dc["patch"], seed=seed,
              degradation=dc["degradation"],
              **{k: dc[k] for k in ("task", "msi_bands", "response") if k in dc}, **protocol)  # fmt: skip
    d["wavelengths"] = known_wavelengths(path, d["out_dim"])
    return d


# ----------------------------------------------------------------------------- prediction


WINDOW = 2**16  # output pixels of the largest window, as many as a batch of 64 tiles of 32 x 32


def starts(n: int, t: int) -> list[int]:
    """Where windows of `t` pixels with half a window of overlap start on a side of `n`, the end included."""
    s = list(range(0, n - t + 1, max(t // 2, 1)))
    return s if s[-1] == n - t else [*s, n - t]


def _kept(n: int, t: int) -> list[tuple[int, int, int]]:
    """(start, first, last + 1) of every window on a side of `n`: the pixels that are taken from it. Two
    neighbours share their overlap at its middle, so at least a quarter of a window lies between a pixel
    and the border of its window, unless that is the border of the image."""
    at = starts(n, t)
    cuts = [0, *((b + a + t) // 2 for a, b in itertools.pairwise(at)), n]
    return list(zip(at, cuts[:-1], cuts[1:], strict=True))


class Windows:
    """All windows of `side` (h, w) of the images (N, C, H, W), and their outputs put together again: of every
    window only the inner part counts, because a network does not see what lies outside. This is `forward_chop`
    with `shave` of the official code of EDSR (Lim et al., CVPRW 2017), with a quarter of a window as `shave`.
    One window of the size of the image is the image in one piece."""

    def __init__(self, images: torch.Tensor, side, scale: int):
        self.shape, self.side, self.scale = images.shape, tuple(side), scale
        th, tw = self.side
        self.at = [(i, r, c) for i in range(len(images)) for r in _kept(images.shape[2], th)
                   for c in _kept(images.shape[3], tw)]  # fmt: skip
        self.x = torch.stack(
            [images[i, :, r[0] : r[0] + th, c[0] : c[0] + tw] for i, r, c in self.at]
        )
        self.batch = max(1, WINDOW // (th * tw * scale**2))

    def stitch(self, out: torch.Tensor) -> torch.Tensor:
        """Outputs (windows, C', h * scale, w * scale) -> images (N, C', H * scale, W * scale)."""
        s, (n, _, h, w) = self.scale, self.shape
        full = torch.empty(n, out.shape[1], h * s, w * s, dtype=out.dtype)
        for (i, (r, r0, r1), (c, c0, c1)), o in zip(self.at, out, strict=True):
            full[i, :, r0 * s : r1 * s, c0 * s : c1 * s] = (
                o[:, (r0 - r) * s : (r1 - r) * s, (c0 - c) * s : (c1 - c) * s]
            )  # fmt: skip
        return full


def _sides(size, tile, scale: int) -> list[tuple[int, int]]:
    """The windows to try, the best first: the image in one piece, the largest whole number of training tiles
    with at most `WINDOW` output pixels, the training tile."""
    (h, w), (th, tw) = size, tile
    most = max(WINDOW // scale**2, th * tw)
    a = max(min(h, math.isqrt(most)) // th, 1) * th
    b = max(min(w, most // a) // tw, 1) * tw
    a = max(min(h, most // b) // th, 1) * th  # what a narrow image leaves goes to its length
    return list(dict.fromkeys([*([(h, w)] if h * w <= most else []), (a, b), (th, tw)]))


def _fit_windows(images: torch.Tensor, tile, scale: int, run) -> tuple[Windows, torch.Tensor]:
    """(the first windows of `_sides` that the network takes, its outputs for them)."""
    h, w = images.shape[2:]
    ph, pw = max(tile[0] - h, 0), max(tile[1] - w, 0)
    if ph or pw:  # smaller than one tile: replicate the border
        images = F.pad(images, (0, pw, 0, ph), mode="replicate")
    *larger, last = _sides(images.shape[2:], tile, scale)
    for side in larger:
        windows = Windows(images, side, scale)
        want = (len(windows.x), side[0] * scale, side[1] * scale)
        try:
            out = run(windows)
        except Exception:  # noqa: BLE001, S112 - a network may refuse another size in any way
            continue
        if (len(out), *out.shape[2:]) == want:
            return windows, out
    windows = Windows(images, last, scale)
    return windows, run(windows)


def restore(images: torch.Tensor, tile, scale: int, run) -> tuple[torch.Tensor, tuple[int, int]]:
    """(the output for whole images (N, C, H, W), the side of the windows that were used).

    `run(windows)` gives the outputs of the network for `windows.x`. The network decides: when it takes the
    image, or large windows, it gets them; one that only takes its training `tile` (it raises an error or
    returns another size) gets windows of that size."""
    windows, out = _fit_windows(images, tile, scale, run)
    h, w = images.shape[2:]
    return windows.stitch(out)[..., : h * scale, : w * scale], windows.side


class Region:
    """The validation or the test images in one piece: `images` (N, C, h, w) is the input, and `at` (image,
    row, column in output pixels) with `size` says where the scored blocks lie: the targets of the data
    dict. Every method restores `images` and is scored on `cut` of the result, so it sees the real
    neighbours of a block. Nothing outside the region is in `images`."""

    def __init__(self, images: torch.Tensor, tile, scale: int, at: np.ndarray, size, low=None):
        self.images, self.tile, self.scale = images, tuple(tile), scale
        self.at, self.size = at, tuple(size)
        self.low = images if low is None else low  # fusion: the low-resolution cube alone

    def cut(self, out: torch.Tensor) -> torch.Tensor:
        """The scored blocks (n, C, *size) of the restored images."""
        h, w = self.size
        return torch.stack([out[i, :, r : r + h, c : c + w] for i, r, c in self.at])

    def restore(self, run) -> tuple[torch.Tensor, tuple[int, int]]:
        out, side = restore(self.images, self.tile, self.scale, run)
        return self.cut(out), side

    def windows_for(self, run) -> tuple[Windows, tuple[int, int]]:
        """The windows in which `restore` gives the images to the network, and their side."""
        windows, _ = _fit_windows(self.images, self.tile, self.scale, run)
        return windows, windows.side

    def middle(self, count: int, side: int) -> tuple[Region, np.ndarray]:
        """(the middle `side` x `side` output pixels, in whole blocks, of at most `count` images, the numbers of
        the scored blocks in there): a smaller problem to choose a parameter on. The whole region when no
        scored block lies in its middle."""
        some = np.unique(np.linspace(0, len(self.images) - 1, count).astype(int))
        box = []
        for n, b in zip(self.images.shape[2:], self.size, strict=True):
            long = min(max(side // b, 1), n * self.scale // b) * b
            box.append(((n * self.scale - long) // 2 // b * b, long))
        (r, h), (c, w) = box
        i, y, x = self.at.T
        rows = np.flatnonzero(np.isin(i, some) & (y >= r) & (y < r + h) & (x >= c) & (x < c + w))
        if not len(rows):
            return self, np.arange(len(self.at))
        s = self.scale
        small = self.images[some, :, r // s : (r + h) // s, c // s : (c + w) // s]
        at = np.column_stack([np.searchsorted(some, i[rows]), y[rows] - r, x[rows] - c])
        return Region(small, self.tile, s, at, self.size), rows

    def work(self, side) -> float:
        """How many training tiles `restore` with windows of `side` is worth."""
        n, _, *size = self.images.shape
        for full, w in zip(size, side, strict=True):
            n *= len(starts(max(full, w), w)) * w
        return n / (self.tile[0] * self.tile[1])

    def text(self, side) -> str:
        """How `restore` went, for a reader."""
        if tuple(side) == tuple(self.images.shape[2:]):
            return "in one piece"
        kind = "its training tile" if tuple(side) == self.tile else "large windows"
        return f"in overlapping windows of {side[0]} x {side[1]} input pixels ({kind}), of which the inner part counts"


def _whole(
    d: dict, tile, scale: int, images: dict, corner: dict, size: dict, low: dict | None = None
):
    """`d["whole"]`: a `Region` for validation and test. `images[part]`: one input per scene `corner[part][k]`
    = (scene, row, column) of its first output pixel; `size`: of the scored blocks."""
    d["whole"] = {}
    for p, img in images.items():
        nr = {int(i): k for k, i in enumerate(corner[p][:, 0])}
        k = np.array([nr[int(i)] for i in d["tile_at"][p][:, 0]], dtype=np.int64)
        at = np.column_stack([k, d["tile_at"][p][:, 1:] - corner[p][k, 1:]])
        d["whole"][p] = Region(img, tile, scale, at, size[p], low and low[p])


def inputs(data: dict, part: str) -> torch.Tensor:
    """What a classical method restores: the low-resolution images of `part` in one piece, or its tiles when
    the tiles of a scene were dealt at random."""
    if "whole" in data:
        return data["whole"][part].low
    return data["Xlr"][part] if "Xlr" in data else data["X" + part]


def blocks(data: dict, part: str, out: torch.Tensor) -> np.ndarray:
    """The part of the restored `inputs` that is scored, in the order of the targets."""
    return (data["whole"][part].cut(out) if "whole" in data else out).numpy()


class Tiles:
    """A low-resolution cube as input of a trained network. `restore` gives the super-resolved cube (H * scale,
    W * scale, B): in one piece when the network takes it, else from overlapping windows (`restore` above), the
    rule by which the validation and test regions are scored. `tiles` are the windows of the training size."""

    def __init__(self, cube: np.ndarray, pre: dict):
        if cube.ndim != 3 or cube.shape[2] != pre["bands"]:
            raise ValueError(f"need a cube (H, W, {pre['bands']}), got shape {cube.shape}")
        x = torch.from_numpy(((cube - pre["lo"]) / pre["hi"]).astype(np.float32)).permute(2, 0, 1)
        self._set(x[None], pre, pre["tile"], pre["scale"])

    def _set(self, images: torch.Tensor, pre: dict, tile: int, scale: int):
        self.pre, self.images, self.tile, self.scale = pre, images, (tile, tile), scale
        h, w = images.shape[2:]
        ph, pw = max(tile - h, 0), max(tile - w, 0)
        full = F.pad(images, (0, pw, 0, ph), mode="replicate") if ph or pw else images
        self.tiles = Windows(full, self.tile, scale).x

    def __len__(self):
        return len(self.tiles)

    def __getitem__(self, k):
        return self.tiles[k]

    def restore(self, run) -> np.ndarray:
        """`run`: the network, or a function of `Windows` (see `restore`)."""
        out, self.side = restore(self.images, self.tile, self.scale, _runner(run))
        sr = out[0].permute(1, 2, 0).numpy()
        return (sr * self.pre["hi"] + self.pre["lo"]).astype(np.float32)


def _runner(run):
    """A network as the function that `restore` calls."""
    if not isinstance(run, torch.nn.Module):
        return run

    def go(windows):
        with torch.no_grad():
            return torch.cat([run(xb).float().cpu() for xb in windows.x.split(windows.batch)])

    return go


class FusionTiles(Tiles):
    """A low-resolution cube and its high-resolution MSI as the packed input [bicubic-upsampled
    low-resolution cube | MSI] on the high-resolution grid; see `Tiles`.
    The MSI is scaled like the training MSI: the response of the scaled cube,
    (msi - lo R 1) / hi = R (x - lo) / hi."""

    def __init__(self, lr: np.ndarray, msi: np.ndarray, pre: dict):
        bands, m, s = pre["bands"], pre["msi_bands"], pre["scale"]
        if lr.ndim != 3 or lr.shape[2] != bands:
            raise ValueError(
                f"need a low-resolution cube (H, W, {bands} bands), got shape {lr.shape}"
            )
        if msi.ndim != 3 or msi.shape[2] != m:
            raise ValueError(
                f"need an MSI (H * {s}, W * {s}, {m} MSI channels), got shape {msi.shape}"
            )
        if msi.shape[:2] != (lr.shape[0] * s, lr.shape[1] * s):
            raise ValueError(f"the MSI must be on the high-resolution grid {(lr.shape[0] * s, lr.shape[1] * s)} "
                             f"(the cube x {s}), got {msi.shape[:2]}")  # fmt: skip
        r = torch.tensor(pre["response"], dtype=torch.float32)
        x = torch.from_numpy(((lr - pre["lo"]) / pre["hi"]).astype(np.float32)).permute(2, 0, 1)
        z = torch.from_numpy(msi.astype(np.float32)).permute(2, 0, 1)
        z = (z - pre["lo"] * r.sum(1)[:, None, None]) / pre["hi"]
        full = torch.cat([upsample(x[None], s, "bicubic"), z[None]], 1)  # (1, B + m, H*s, W*s)
        self._set(full, pre, pre["tile"] * s, 1)
