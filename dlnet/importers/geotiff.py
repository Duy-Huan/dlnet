"""GeoTIFF and multi-page TIFF importer (lazy `tifffile`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..cli_util import EXIT_DATA, CliError, command_line
from . import _deps, pictures
from .base import Guess, ImportResult, check_ram, value_range_of

TIFF_EXTS = frozenset({".tif", ".tiff"})


def sniff(path: Path) -> list[Guess]:
    """Detect a GeoTIFF or multi-page TIFF file."""
    if not path.is_file() or path.suffix.lower() not in TIFF_EXTS:
        return []
    return [
        Guess(
            importer="geotiff",
            kind="hsi_sr",
            confidence=0.92,
            summary=f"GeoTIFF / multi-page TIFF ({path.name})",
            command_hint=command_line("dlnet", "import", str(path)),
        )
    ]


def _normalize_cube(
    arr: np.ndarray,
    options: dict[str, Any],
    choices: dict[str, Any],
    warnings_list: list[str],
) -> np.ndarray:
    """Turn a 3D TIFF array into `(H, W, B)` float32, stating the axis interpretation."""
    if arr.ndim == 2:
        raise CliError(
            "single 2D TIFF image cannot be split into train/validation/test: put TIFF images "
            "into class folders or pass a multi-band GeoTIFF / multi-page TIFF stack",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    if arr.ndim == 3:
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
                choices["axes"] = f"transposed {arr.shape} (--band-axis 0) -> (H, W, B)"
                arr = np.transpose(arr, (1, 2, 0))
            elif ax == 1:
                choices["axes"] = f"transposed {arr.shape} (--band-axis 1) -> (H, W, B)"
                arr = np.transpose(arr, (0, 2, 1))
            else:
                choices["axes"] = f"kept {arr.shape} (--band-axis 2) as (H, W, B)"
            return arr.astype(np.float32, copy=False)
        # GDAL / multi-page GeoTIFF convention is (B, H, W) when axis 0 is bands and axis 1,2 >= axis 0,
        # or (H, W, B) when planarconfig is chunky (channels last).
        d0, d1, d2 = arr.shape
        if d0 <= d1 and d0 <= d2 and d0 != d2:
            choices["axes"] = f"transposed {arr.shape} (B, H, W) -> ({d1}, {d2}, {d0}) (H, W, B)"
            arr = np.transpose(arr, (1, 2, 0))
        else:
            choices["axes"] = f"kept {arr.shape} as (H, W, B)"
            if not (d0 == d1 and d2 != d0):
                warnings_list.append(
                    f"assumed band axis 2 ({d0} x {d1} pixels, {d2} bands); "
                    "pass --band-axis 0 or --band-axis 1 if bands are on another axis"
                )
        return arr.astype(np.float32, copy=False)
    raise CliError(
        f"TIFF has {arr.ndim} dimensions ({arr.shape}); expected a 3D multi-band cube or 4D image stack",
        EXIT_DATA,
        error_id="E-DATA-UNUSABLE",
    )


def read(path: Path, options: dict[str, Any], *, importer_name: str | None = None) -> ImportResult:
    """Read a GeoTIFF or multi-page TIFF using lazy `tifffile`, with header RAM check."""
    tifffile = _deps.require("tifffile", "tifffile", "reading GeoTIFF / multi-page TIFF files")
    choices: dict[str, Any] = {}
    extra_meta: dict[str, Any] = {}
    try:
        with tifffile.TiffFile(path) as tf:
            series = tf.series[0] if tf.series else None
            if series is None:
                raise CliError(
                    f"{path.name}: TIFF contains no image pages", EXIT_DATA, error_id="E-DATA-EMPTY"
                )
            shape = tuple(int(s) for s in series.shape)
            dtype = np.dtype(series.dtype)
            est = int(np.prod(shape)) * max(dtype.itemsize, 4)
            check_ram(est, options, what=f"TIFF {path.name} ({shape} {dtype})")
            if tf.geotiff_metadata:
                extra_meta["geotiff"] = True
            raw = series.asarray()
    except CliError:
        raise
    except Exception as e:  # noqa: BLE001
        raise CliError(
            f"{path.name}: cannot read TIFF ({e})", EXIT_DATA, error_id="E-DATA-UNUSABLE"
        ) from None

    as_kind = options.get("as_kind")
    warnings_list: list[str] = []
    if as_kind == "image_restoration":
        few = raw.ndim == 3 and raw.shape[2] <= 4  # (H, W, colours): nothing to assume
        if raw.ndim == 3:
            raw = _normalize_cube(raw, options, choices, [] if few else warnings_list)
        X = pictures.scene(raw, dtype)
        return ImportResult(
            kind="image_restoration",
            importer="geotiff",
            output_format="npz",
            arrays={"X": X},
            n_samples=len(X),
            shape_summary=f"{tuple(X.shape)} {X.dtype}",
            value_range=value_range_of(X),
            warnings=warnings_list,
            choices=choices,
            source_files=[path],
            extra_meta=extra_meta,
        )
    if as_kind == "image_reconstruction" or raw.ndim == 4:
        X = raw.astype(np.float32, copy=False)
        if X.ndim == 3:
            choices["axes"] = f"treated {X.shape} pages as (N, H, W)"
        return ImportResult(
            kind="image_reconstruction",
            importer="geotiff",
            output_format="npz",
            arrays={"X": X},
            n_samples=int(X.shape[0]),
            shape_summary=f"{tuple(X.shape)} {X.dtype}",
            value_range=value_range_of(X),
            choices=choices,
            source_files=[path],
            extra_meta=extra_meta,
        )

    cube = _normalize_cube(raw, options, choices, warnings_list)
    if not np.isfinite(cube).all():
        n_bad = int((~np.isfinite(cube)).sum())
        warnings_list.append(f"{n_bad} non-finite pixel(s) replaced with 0.0")
        cube = np.nan_to_num(cube, nan=0.0, posinf=0.0, neginf=0.0)
    gt_opt = options.get("gt")
    kind = "hsi" if (as_kind == "hsi" or gt_opt) else "hsi_sr"
    arrays: dict[str, np.ndarray] = {("cube" if kind == "hsi" else "hr"): cube}
    source_files = [path]
    if gt_opt:
        gt_path = Path(str(gt_opt))
        if not gt_path.is_file():
            raise CliError(f"--gt {gt_opt!r}: file not found", error_id="E-DATA-MISSING")
        extra_meta["gt_file"] = str(gt_path)
        source_files.append(gt_path)
    return ImportResult(
        kind=kind,
        importer="geotiff",
        output_format="npz",
        arrays=arrays,
        n_samples=1,
        shape_summary=f"{cube.shape[0]} x {cube.shape[1]} pixels, {cube.shape[2]} bands ({cube.dtype})",
        value_range=value_range_of(cube),
        warnings=warnings_list,
        choices=choices,
        source_files=source_files,
        extra_meta=extra_meta,
    )
