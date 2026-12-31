"""HDF5 (`.h5`, `.hdf5`), HDF-EOS5 (`.he5`) and MATLAB 7.3 (`.mat`) importer (lazy `h5py`)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from ..cli_util import EXIT_DATA, CliError, command_line
from . import _deps, pictures
from .base import Guess, ImportResult, check_ram, format_bytes, value_range_of

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
HDF5_EXTS = frozenset({".h5", ".hdf5", ".he5"})


def signature_at(path: Path) -> int | None:
    """Where the HDF5 signature of a file lies: at byte 0, 512, 1024, 2048, ... (HDF5 File Format Specification
    3.0, II.A), None when it is no HDF5 file. MATLAB 7.3 always writes 512 bytes of its own before it."""
    if not path.is_file():
        return None
    try:
        size, at = path.stat().st_size, 0
        with open(path, "rb") as f:
            while at < size:
                f.seek(at)
                if f.read(len(HDF5_MAGIC)) == HDF5_MAGIC:
                    return at
                at = 2 * at or 512
    except OSError:
        pass
    return None


def is_hdf5_file(path: Path) -> bool:
    """HDF5, whatever its name says; tells a `.mat` of MATLAB 7.3 from v5 and v7."""
    return signature_at(path) is not None


def sniff(path: Path) -> list[Guess]:
    """Detect `.h5`/`.hdf5`/`.he5` files and MATLAB 7.3 `.mat` files."""
    if not path.is_file():
        return []
    suf = path.suffix.lower()
    if suf in HDF5_EXTS:
        return [
            Guess(
                importer="hdf5",
                kind="hsi_sr",
                confidence=0.95,
                summary=f"HDF5 / HE5 archive ({path.name})",
                command_hint=command_line("dlnet", "import", str(path)),
            )
        ]
    if suf == ".mat" and is_hdf5_file(path):
        return [
            Guess(
                importer="hdf5",
                kind="hsi_sr",
                confidence=0.95,
                summary=f"MATLAB 7.3 (HDF5) archive ({path.name})",
                command_hint=command_line("dlnet", "import", str(path)),
            )
        ]
    return []


def _list_numeric_datasets(f: Any) -> list[tuple[str, tuple[int, ...], np.dtype[Any]]]:
    found: list[tuple[str, tuple[int, ...], np.dtype[Any]]] = []

    def _visit(name: str, obj: Any) -> None:
        if (
            hasattr(obj, "shape")
            and hasattr(obj, "dtype")
            and obj.dtype.kind in "biuf"
            and not name.startswith("#")
        ):
            found.append((name, tuple(int(s) for s in obj.shape), np.dtype(obj.dtype)))

    f.visititems(_visit)
    return found


def _format_dataset_list(datasets: list[tuple[str, tuple[int, ...], np.dtype[Any]]]) -> str:
    lines = []
    for name, shape, dtype in datasets[:20]:
        est = int(np.prod(shape)) * dtype.itemsize if shape else dtype.itemsize
        lines.append(f"  - {name}: shape {shape}, dtype {dtype} ({format_bytes(est)})")
    if len(datasets) > 20:
        lines.append(f"  ... ({len(datasets) - 20} more)")
    return "\n".join(lines)


_PRISMA_RE = re.compile(r"(?:^|/)PRS_L[^/]*_HCO(?:/|$)", re.IGNORECASE)


def _is_prisma_hco(f: Any, key: str) -> bool:
    """PRISMA HDF-EOS5 L1/L2D HCO cubes use documented (lines, bands, pixels) = (H, B, W) layout.

    Reference: ASI PRISMA Products Specification Document, Section 7.2 (VNIR_Cube / SWIR_Cube).
    """
    if _PRISMA_RE.search(key):
        return True
    prod = str(f.attrs.get("Product_ID", "") or f.attrs.get("Product_Name", ""))
    return "PRS_L" in prod.upper() and "HCO" in prod.upper()


def _extract_wavelengths(
    f: Any, key: str, n_bands: int, choices: dict[str, Any]
) -> np.ndarray | None:
    """Find a 1D wavelength vector (in nm) matching `n_bands` in HDF5 attributes or datasets."""
    klow = key.lower()
    attr_candidates: list[str] = []
    if "vnir" in klow:
        attr_candidates.append("List_Cw_Vnir")
    elif "swir" in klow:
        attr_candidates.append("List_Cw_Swir")
    attr_candidates.extend(
        ["List_Cw_Vnir", "List_Cw_Swir", "wavelengths", "wavelength", "Wavelengths"]
    )

    raw_wl: np.ndarray | None = None
    for name in dict.fromkeys(attr_candidates):
        if name in f.attrs:
            vals = np.asarray(f.attrs[name], dtype=np.float64).ravel()
            if len(vals) == n_bands:
                raw_wl = vals
                break
            pos = vals[vals > 0]
            if len(pos) == n_bands:
                raw_wl = pos
                break
    if raw_wl is None:
        # Check dataset attributes and 1D sibling/root datasets
        ds = f[key]
        for name in ("wavelengths", "wavelength", "Wavelengths", "wl"):
            if name in ds.attrs:
                vals = np.asarray(ds.attrs[name], dtype=np.float64).ravel()
                if len(vals) == n_bands:
                    raw_wl = vals
                    break
    if raw_wl is None:
        for name, shape, dt in _list_numeric_datasets(f):
            base = name.rsplit("/", 1)[-1].lower()
            if (
                len(shape) == 1
                and shape[0] == n_bands
                and dt.kind in "iuf"
                and ("wavelength" in base or base in ("wl", "cw", "bands_nm"))
            ):
                raw_wl = np.asarray(f[name][...], dtype=np.float64)
                break
    if raw_wl is None or not np.isfinite(raw_wl).all() or len(raw_wl) != n_bands:
        return None
    # Convert micrometers to nanometers if all positive values are < 50
    if float(np.max(raw_wl)) > 0 and float(np.max(raw_wl)) < 50.0:
        raw_wl = raw_wl * 1000.0
        choices["wavelengths"] = f"{n_bands} bands (converted um -> nm)"
    else:
        choices["wavelengths"] = f"{n_bands} bands (nm)"
    return raw_wl.astype(np.float32)


def _orient_cube(
    arr: np.ndarray,
    f: Any,
    key: str,
    options: dict[str, Any],
    choices: dict[str, Any],
    warnings_list: list[str],
) -> np.ndarray:
    """Move the band axis of a 3D cube to axis 2 `(H, W, B)` using `--band-axis` or known specs."""
    req = options.get("band_axis")
    if req is not None and str(req) != "auto":
        try:
            ax = int(str(req))
        except ValueError:
            raise CliError(
                f"bad --band-axis {req!r}: expected auto, 0, 1 or 2", error_id="E-OPTION-VALUE"
            ) from None
        if ax not in (0, 1, 2):
            raise CliError(
                f"bad --band-axis {req!r}: expected auto, 0, 1 or 2", error_id="E-OPTION-VALUE"
            )
        if ax == 0:
            choices["band_axis"] = f"0 (requested --band-axis 0: {arr.shape} -> (H, W, B))"
            return np.transpose(arr, (1, 2, 0))
        if ax == 1:
            choices["band_axis"] = f"1 (requested --band-axis 1: {arr.shape} -> (H, W, B))"
            return np.transpose(arr, (0, 2, 1))
        choices["band_axis"] = f"2 (requested --band-axis 2: kept {arr.shape} as (H, W, B))"
        return arr

    if _is_prisma_hco(f, key):
        choices["band_axis"] = (
            f"1 (PRISMA HDF-EOS5 lines x bands x pixels: {arr.shape} -> "
            f"({arr.shape[0]}, {arr.shape[2]}, {arr.shape[1]}))"
        )
        return np.transpose(arr, (0, 2, 1))

    d0, d1, d2 = arr.shape
    choices["band_axis"] = "2 (assumed H x W x B)"
    if not (d0 == d1 and d2 != d0):
        warnings_list.append(
            f"assumed band axis 2 ({d0} x {d1} pixels, {d2} bands); "
            "if bands are on another axis, pass --band-axis 0 or --band-axis 1"
        )
    return arr


def _read_dataset(f: Any, key: str, is_mat73: bool, options: dict[str, Any]) -> np.ndarray:
    ds = f[key]
    shape = tuple(int(s) for s in ds.shape)
    dtype = np.dtype(ds.dtype)
    est = int(np.prod(shape)) * max(dtype.itemsize, 4) if shape else 4
    check_ram(est, options, what=f"HDF5 dataset {key!r} ({shape} {dtype})")
    arr = np.asarray(ds[...])
    if is_mat73 and arr.ndim >= 2:
        arr = arr.T.copy()
    return arr


def read(path: Path, options: dict[str, Any], *, importer_name: str | None = None) -> ImportResult:
    """Import an array from HDF5 / HE5 / MATLAB 7.3 (`--key`, lists arrays when choosing)."""
    h5py = _deps.require("h5py", "h5py", "reading HDF5 / HE5 / MATLAB 7.3 files")
    is_mat73 = path.suffix.lower() == ".mat"
    try:
        fh = h5py.File(path, "r")
    except OSError as e:
        raise CliError(
            f"{path.name}: cannot open as HDF5 ({e})", EXIT_DATA, error_id="E-DATA-UNUSABLE"
        ) from None

    choices: dict[str, Any] = {}
    warnings_list: list[str] = []
    wl: np.ndarray | None = None
    with fh as f:
        datasets = _list_numeric_datasets(f)
        if not datasets:
            raise CliError(
                f"{path.name}: no numeric datasets found inside HDF5 file",
                EXIT_DATA,
                error_id="E-DATA-EMPTY",
            )
        by_name = {name: (shape, dt) for name, shape, dt in datasets}
        key = options.get("key")
        if key is not None:
            key = str(key).lstrip("/")
            if key not in by_name:
                raise CliError(
                    f"--key {key!r} not found in {path.name}. Available datasets:\n"
                    + _format_dataset_list(datasets),
                    error_id="E-OPTION-VALUE",
                )
        else:
            candidates = [d for d in datasets if len(d[1]) >= 2]
            if len(candidates) == 1:
                key = candidates[0][0]
            else:
                example = candidates[0][0] if candidates else datasets[0][0]
                raise CliError(
                    f"{path.name} has {len(datasets)} numeric datasets; choose one with --key:\n"
                    + _format_dataset_list(datasets)
                    + "\nExample: "
                    + command_line("dlnet", "import", str(path), "--key", example),
                    EXIT_DATA,
                    error_id="E-OPTION-VALUE",
                )
        choices["key"] = key
        arr = _read_dataset(f, key, is_mat73, options)
        if arr.ndim == 3:
            arr = _orient_cube(arr, f, key, options, choices, warnings_list)
            wl = _extract_wavelengths(f, key, int(arr.shape[2]), choices)
        gt_arr = None
        gt_key = options.get("gt_key")
        if gt_key is not None:
            gt_key = str(gt_key).lstrip("/")
            if gt_key not in by_name:
                raise CliError(
                    f"--gt-key {gt_key!r} not found in {path.name}. Available datasets:\n"
                    + _format_dataset_list(datasets),
                    error_id="E-OPTION-VALUE",
                )
            gt_arr = _read_dataset(f, gt_key, is_mat73, options)

    if is_mat73:
        choices["matlab_v73_transpose"] = True
    restore = options.get("as_kind") == "image_restoration"  # leaves NaN pixels out by itself
    if arr.dtype.kind == "f" and not np.isfinite(arr).all() and not restore:
        n_bad = int((~np.isfinite(arr)).sum())
        warnings_list.append(f"{n_bad} non-finite value(s) replaced with 0.0")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    as_kind = options.get("as_kind")
    extra_meta: dict[str, Any] = {}
    source_files = [path]
    if restore and arr.ndim in (2, 3, 4):
        kind = "image_restoration"
        arrays: dict[str, np.ndarray] = {"X": pictures.scene(arr, arr.dtype)}
        n_samples = len(arrays["X"])
    elif gt_arr is not None or as_kind == "hsi" or options.get("gt"):
        kind = "hsi"
        arrays = {"cube": arr.astype(np.float32, copy=False)}
        if gt_arr is not None:
            arrays["gt"] = gt_arr.astype(np.int64, copy=False)
            choices["gt_key"] = gt_key
        elif options.get("gt"):
            gt_path = Path(str(options["gt"]))
            if not gt_path.is_file():
                raise CliError(f"--gt {options['gt']!r}: file not found", error_id="E-DATA-MISSING")
            extra_meta["gt_file"] = str(gt_path)
            source_files.append(gt_path)
        n_samples = 1
    elif arr.ndim == 3:
        kind = "hsi_sr"
        arrays = {"hr": arr.astype(np.float32, copy=False)}
        n_samples = 1
    elif arr.ndim == 4:
        kind = as_kind if as_kind in ("hsi_sr", "image_reconstruction") else "image_reconstruction"
        arr_f = arr.astype(np.float32, copy=False)
        arrays = {("hr" if kind == "hsi_sr" else "X"): arr_f}
        n_samples = int(arr_f.shape[0])
    elif arr.ndim == 2:
        kind = "forecasting"
        arr_f = arr.astype(np.float32, copy=False)
        arrays = {"series": arr_f}
        n_samples = int(arr_f.shape[0])
    else:
        raise CliError(
            f"{path.name} ({key!r}): shape {arr.shape} is not a 2D series, 3D cube or 4D image stack",
            EXIT_DATA,
            error_id="E-DATA-SHAPE",
        )
    if wl is not None:
        arrays["wavelengths"] = wl
    shape_summary = (
        f"{arr.shape[0]} x {arr.shape[1]} pixels, {arr.shape[2]} bands ({arr.dtype}, key={key})"
        if arr.ndim == 3
        else f"{tuple(arr.shape)} {arr.dtype} (key={key})"
    )
    return ImportResult(
        kind=kind,
        importer="hdf5",
        output_format="npz",
        arrays=arrays,
        n_samples=n_samples,
        shape_summary=shape_summary,
        value_range=value_range_of(arr),
        warnings=warnings_list,
        choices=choices,
        source_files=source_files,
        extra_meta=extra_meta,
    )
