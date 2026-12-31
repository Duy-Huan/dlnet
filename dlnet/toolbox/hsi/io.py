"""Hyperspectral cube I/O, colorization, and spectral band selection/resampling."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

_COLOR_TARGETS_NM: dict[str, tuple[float, float, float]] = {
    "rgb": (660.0, 550.0, 450.0),
    "cir": (850.0, 660.0, 550.0),
    "false_color": (1650.0, 850.0, 660.0),
}


def _as_cube(cube: ArrayLike, dtype: Any = np.float64) -> np.ndarray:
    """Validate and convert an array to a 3D ``[H, W, B]`` numpy array."""
    arr = np.asarray(cube, dtype=dtype)
    if arr.ndim != 3:
        raise ValueError(f"expected a 3D [H, W, B] hyperspectral cube, got shape {arr.shape}")
    return arr


def _nearest_band(wavelengths: np.ndarray, target_nm: float) -> int:
    return int(np.argmin(np.abs(wavelengths - target_nm)))


def _parse_envi_value(raw: str) -> Any:
    text = raw.strip()
    if text.startswith("{") and text.endswith("}"):
        inner = text[1:-1].strip()
        if not inner:
            return []
        parts = [p.strip() for p in inner.split(",") if p.strip()]
        try:
            return [float(p) for p in parts]
        except ValueError:
            return parts
    return text


def _parse_envi_header(text: str) -> dict[str, Any]:
    """Parse an ASCII ENVI ``.hdr`` metadata file into a dictionary."""
    meta: dict[str, Any] = {}
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        i += 1
        if not line or line.startswith(";") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        val = val.strip()
        while val.startswith("{") and "}" not in val and i < len(lines):
            val += " " + lines[i].strip()
            i += 1
        meta[key.strip().lower()] = _parse_envi_value(val)
    return meta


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


def _read_header(path: Path) -> dict[str, Any]:
    suffix = path.suffix.lower()
    text = path.read_text(encoding="utf-8")
    if suffix == ".hdr":
        return _parse_envi_header(text)
    if suffix == ".json":
        obj = json.loads(text)
        if not isinstance(obj, dict):
            raise ValueError(f"header {path} must contain a JSON object")
        return obj
    raise ValueError(f"unsupported header format: {path} (use .hdr or .json)")


def read_cube(
    path: str | Path,
    *,
    key: str | None = None,
    header: str | Path | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Read a 3D ``[H, W, B]`` hyperspectral cube from ``.npy``, ``.mat`` or ENVI (``.dat``+``.hdr``).

    Supports NumPy ``.npy`` files, MATLAB ``.mat`` files (version 7.3 needs h5py), and ENVI
    binary/header pairs (all interleaves BSQ/BIL/BIP, byte orders, offsets and data ignore values),
    plus optional ENVI ASCII ``.hdr`` or ``.json`` sidecar metadata files.

    References
    ----------
    ENVI Header Format Specification (NV5 Geospatial / L3Harris).
    """
    from ...importers import envi

    p = Path(path)
    suffix = p.suffix.lower()
    if envi.find_pair(p) is not None:
        cube, meta = envi.read_envi_cube(p)
        if header is not None:
            meta = {**meta, **_read_header(Path(header))}
        return cube, meta
    if suffix == ".npy":
        raw = np.load(p)
    elif suffix == ".mat":
        arrays = read_mat(p)
        if key is not None:
            if key not in arrays:
                raise ValueError(f"key {key!r} not found in {p}; available: {sorted(arrays)}")
            raw = arrays[key]
        else:
            cubes = {k: v for k, v in arrays.items() if v.ndim == 3}
            if len(cubes) != 1:
                raise ValueError(
                    f"expected 1 3D array in {p}, found multiple 3D or none: {sorted(arrays)}; pass key="
                )
            raw = next(iter(cubes.values()))
    else:
        raise ValueError(f"unsupported cube format: {p} (use .npy, .mat or ENVI .dat+.hdr)")

    cube = _as_cube(raw, dtype=np.float32)
    meta = _read_header(Path(header)) if header is not None else {}
    return cube, meta


def colorize(
    cube: ArrayLike,
    *,
    mode: str = "rgb",
    bands: Sequence[int] | None = None,
    wavelengths: ArrayLike | None = None,
    stretch: tuple[float, float] | None = (2.0, 98.0),
) -> np.ndarray:
    """Create a 3-channel ``[H, W, 3]`` float32 visualization in ``[0, 1]``.

    Supports true-colour RGB (660, 550, 450 nm), colour-infrared CIR (850, 660, 550 nm),
    SWIR/NIR false colour (1650, 850, 660 nm), or an explicit ``bands=(r, g, b)`` triple,
    with per-channel linear percentile contrast stretching.

    References
    ----------
    Richards, J. A. (2022). *Remote Sensing Digital Image Analysis*, 6th ed., Ch. 4.
    """
    arr = _as_cube(cube, dtype=np.float64)
    n_bands = arr.shape[2]
    if bands is not None:
        if len(bands) != 3:
            raise ValueError(f"bands must contain exactly 3 indices, got {len(bands)}")
        idx = tuple(int(b) for b in bands)
        if any(b < 0 or b >= n_bands for b in idx):
            raise ValueError(f"band indices {idx} out of range for {n_bands} bands")
    else:
        if mode not in _COLOR_TARGETS_NM:
            raise ValueError(f"unknown mode {mode!r}; expected one of {sorted(_COLOR_TARGETS_NM)}")
        if wavelengths is not None:
            wls = np.asarray(wavelengths, dtype=np.float64)
            if wls.ndim != 1 or wls.shape[0] != n_bands:
                raise ValueError(
                    f"wavelengths must be 1D with length {n_bands}, got shape {wls.shape}"
                )
            targets = _COLOR_TARGETS_NM[mode]
            idx = (
                _nearest_band(wls, targets[0]),
                _nearest_band(wls, targets[1]),
                _nearest_band(wls, targets[2]),
            )
        else:
            fracs = {
                "rgb": (0.65, 0.45, 0.2),
                "cir": (0.85, 0.65, 0.45),
                "false_color": (0.95, 0.8, 0.55),
            }[mode]
            idx = tuple(min(n_bands - 1, max(0, round(f * (n_bands - 1)))) for f in fracs)

    if stretch is not None:
        lo_p, hi_p = float(stretch[0]), float(stretch[1])
        if not (0.0 <= lo_p < hi_p <= 100.0):
            raise ValueError(f"stretch percentiles must satisfy 0 <= lo < hi <= 100, got {stretch}")

    out = np.zeros((arr.shape[0], arr.shape[1], 3), dtype=np.float32)
    for ch, b in enumerate(idx):
        plane = arr[:, :, b]
        valid = plane[np.isfinite(plane)]  # no-data pixels (NaN) do not count, and stay black
        if valid.size == 0:
            continue
        if stretch is None:
            lo, hi = float(valid.min()), float(valid.max())
        else:
            lo, hi = (float(v) for v in np.percentile(valid, [lo_p, hi_p]))
        if hi > lo:
            scaled = np.clip((plane - lo) / (hi - lo), 0.0, 1.0)
            out[:, :, ch] = np.nan_to_num(scaled, nan=0.0).astype(np.float32)
    return out


def select_bands(
    cube: ArrayLike,
    indices: Sequence[int] | np.ndarray | None = None,
    *,
    wavelengths: ArrayLike | None = None,
    wl_range: tuple[float, float] | None = None,
) -> np.ndarray:
    """Select a subset of spectral bands by integer indices, boolean mask, or wavelength range.

    References
    ----------
    Richards, J. A. (2022). *Remote Sensing Digital Image Analysis*, 6th ed., Ch. 10.
    """
    arr = _as_cube(cube, dtype=None)
    n_bands = arr.shape[2]
    if indices is None and wl_range is None:
        raise ValueError("provide either indices or wl_range")
    if wl_range is not None:
        if wavelengths is None:
            raise ValueError("wavelengths must be provided when using wl_range")
        wls = np.asarray(wavelengths, dtype=np.float64)
        if wls.ndim != 1 or wls.shape[0] != n_bands:
            raise ValueError(f"wavelengths must have length {n_bands}, got shape {wls.shape}")
        lo, hi = float(wl_range[0]), float(wl_range[1])
        mask = (wls >= lo) & (wls <= hi)
        if not np.any(mask):
            raise ValueError(f"no bands fall inside wavelength range ({lo}, {hi})")
        return arr[:, :, mask]

    idx_arr = np.asarray(indices)
    if idx_arr.dtype == bool:
        if idx_arr.ndim != 1 or idx_arr.shape[0] != n_bands:
            raise ValueError(f"boolean mask must have length {n_bands}, got shape {idx_arr.shape}")
        return arr[:, :, idx_arr]
    int_idx = idx_arr.astype(np.int64)
    if np.any((int_idx < 0) | (int_idx >= n_bands)):
        raise ValueError(f"band indices out of range for {n_bands} bands")
    return arr[:, :, int_idx]


def resample_bands(
    cube: ArrayLike,
    src_wavelengths: ArrayLike,
    dst_wavelengths: ArrayLike,
    *,
    method: str = "linear",
    fwhm: float | None = None,
) -> np.ndarray:
    """Resample the spectral axis of a cube to new center wavelengths.

    Supports piecewise linear interpolation (``method="linear"``) and Gaussian
    spectral response function convolution (``method="gaussian"`` with ``fwhm``).

    References
    ----------
    Kruse, F. A. et al. (1993). *Remote Sensing of Environment*, 44(2-3), 145-163.
    """
    arr = _as_cube(cube, dtype=np.float64)
    src = np.asarray(src_wavelengths, dtype=np.float64)
    dst = np.asarray(dst_wavelengths, dtype=np.float64)
    if src.ndim != 1 or src.shape[0] != arr.shape[2]:
        raise ValueError(
            f"src_wavelengths length must match cube band count {arr.shape[2]}, got {src.shape}"
        )
    if np.any(np.diff(src) <= 0.0):
        raise ValueError("src_wavelengths must be strictly increasing")
    if dst.ndim != 1 or dst.shape[0] == 0:
        raise ValueError("dst_wavelengths must be a non-empty 1D array")
    if method not in ("linear", "gaussian"):
        raise ValueError(f"unknown method {method!r}; expected 'linear' or 'gaussian'")

    h, w, _ = arr.shape
    flat = arr.reshape(-1, arr.shape[2])
    if method == "linear":
        if src.shape[0] == 1:  # one point: constant, like the ends of the range below
            return np.broadcast_to(arr, (h, w, dst.shape[0])).copy()
        # Vectorized linear interpolation along the spectral axis
        idx = np.clip(np.searchsorted(src, dst) - 1, 0, src.shape[0] - 2)
        x0 = src[idx]
        x1 = src[idx + 1]
        t = np.clip((dst - x0) / (x1 - x0), 0.0, 1.0)
        res = flat[:, idx] * (1.0 - t) + flat[:, idx + 1] * t
        return res.reshape(h, w, dst.shape[0])

    if fwhm is None:
        if src.shape[0] < 2:
            raise ValueError("fwhm must be provided for gaussian resampling with a single band")
        width = float(np.median(np.diff(src)))
    else:
        width = float(fwhm)
    if width <= 0.0:
        raise ValueError(f"fwhm must be positive, got {width}")
    sigma = width / (2.0 * math.sqrt(2.0 * math.log(2.0)))
    diff = src[None, :] - dst[:, None]
    log_w = -0.5 * (diff / sigma) ** 2
    log_w -= np.max(log_w, axis=1, keepdims=True)  # a target far from every band: 0 / 0 otherwise
    weights = np.exp(log_w)
    weights /= weights.sum(axis=1, keepdims=True)
    return (flat @ weights.T).reshape(h, w, dst.shape[0])
