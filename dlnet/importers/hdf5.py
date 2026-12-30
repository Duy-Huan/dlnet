"""HDF5 (`.h5`, `.hdf5`), HDF-EOS5 (`.he5`) and MATLAB 7.3 (`.mat`) importer (lazy `h5py`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..cli_util import EXIT_DATA, CliError, command_line
from . import _deps
from .base import Guess, ImportResult, check_ram, format_bytes, value_range_of

HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
HDF5_EXTS = frozenset({".h5", ".hdf5", ".he5"})


def is_hdf5_file(path: Path) -> bool:
    """Cheaply check the 8-byte HDF5 magic signature (distinguishes MATLAB 7.3 from v5/v7)."""
    if not path.is_file():
        return False
    try:
        return path.read_bytes()[:8] == HDF5_MAGIC
    except OSError:
        return False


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
        arr = _read_dataset(f, key, is_mat73, options)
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

    choices: dict[str, Any] = {"key": key}
    if is_mat73:
        choices["matlab_v73_transpose"] = True
    warnings_list: list[str] = []
    if arr.dtype.kind == "f" and not np.isfinite(arr).all():
        n_bad = int((~np.isfinite(arr)).sum())
        warnings_list.append(f"{n_bad} non-finite value(s) replaced with 0.0")
        arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    as_kind = options.get("as_kind")
    extra_meta: dict[str, Any] = {}
    source_files = [path]
    if gt_arr is not None or as_kind == "hsi" or options.get("gt"):
        kind = "hsi"
        arrays: dict[str, np.ndarray] = {"cube": arr.astype(np.float32, copy=False)}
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
    return ImportResult(
        kind=kind,
        importer="hdf5",
        output_format="npz",
        arrays=arrays,
        n_samples=n_samples,
        shape_summary=f"{tuple(arr.shape)} {arr.dtype} (key={key})",
        value_range=value_range_of(arr),
        warnings=warnings_list,
        choices=choices,
        source_files=source_files,
        extra_meta=extra_meta,
    )
