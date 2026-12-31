"""`dlnet import PATH [--as KIND] [--out FILE] [--check] [--json]`: convert real-world data
folders and sensor/tabular files into the `.npz` / `.csv` files DLNet plugins read, with a
plain-language summary and `FILE.origin.json` provenance."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import importers
from .cli_util import EXIT_OK
from .jsonsafe import dumps


def add_parser(sub: Any) -> Any:
    p = sub.add_parser(
        "import",
        help="read folders of images, masks, WAV audio, Excel, Parquet, text/time-series CSV, "
        "ENVI, GeoTIFF, HDF5/HE5/MATLAB 7.3 or NIfTI into DLNet's native .npz/.csv with origin metadata",
    )
    p.add_argument("path", help="data file or folder to import")
    p.add_argument(
        "--as",
        dest="as_kind",
        default="auto",
        choices=list(importers.ALL_KINDS),
        help="force the target data kind (default: auto-detect from names and headers)",
    )
    p.add_argument(
        "-o",
        "--out",
        help="output .npz or .csv file (default: <name>_imported.npz or .csv in the current folder)",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="inspect the data and print what was understood without writing any file",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="print the import summary as JSON on stdout",
    )
    p.add_argument(
        "--target", help="label or target column (CSV, Excel, Parquet, images+CSV, NIfTI+CSV)"
    )
    p.add_argument("--text-col", help="free-text column name for text CSV import")
    p.add_argument(
        "--document-col", help="document id column for text CSV import (keeps documents whole)"
    )
    p.add_argument("--time", help="date/time column name for forecasting CSV import")
    p.add_argument(
        "--date-format",
        default="auto",
        help="date order for --time: auto (infer from column), dmy (day/month/year), mdy "
        "(month/day/year), ymd, or a strftime pattern",
    )
    p.add_argument(
        "--series", help="series identifier column for multi-series forecasting CSV (e.g. store)"
    )
    p.add_argument("--sheet", help="Excel sheet name or 0-based index")
    p.add_argument("--key", help="dataset path inside HDF5 / HE5 / MATLAB 7.3 files")
    p.add_argument(
        "--band-axis",
        default="auto",
        choices=["auto", "0", "1", "2"],
        help="spectral band axis of a 3D HDF5 / GeoTIFF cube (auto detects PRISMA and GeoTIFF)",
    )
    p.add_argument(
        "--only",
        help="for pre-split image folders (train/val/test), import only these split subfolder(s), "
        "comma-separated (e.g. --only train or --only train,val)",
    )
    p.add_argument("--gt", help="ground-truth file for ENVI / GeoTIFF / HDF5 hyperspectral cubes")
    p.add_argument("--gt-key", help="ground-truth dataset path inside HDF5 / MATLAB 7.3 files")
    p.add_argument("--size", help="target image HxW (e.g. 64x64) or volume DxHxW (e.g. 32x32x32)")
    p.add_argument(
        "--resize-mode",
        default="resize",
        choices=["resize", "crop"],
        help="how images or volumes of different sizes are aligned (default: resize)",
    )
    p.add_argument(
        "--sample-rate",
        type=int,
        help="target audio sample rate in Hz (resamples mixed WAV sample rates)",
    )
    p.add_argument(
        "--duration",
        type=float,
        help="target audio clip duration in seconds (pads shorter clips, truncates longer ones)",
    )
    p.add_argument(
        "--max-ram-mb",
        type=float,
        help="refuse to allocate more than this many MB of RAM (default: half of available RAM)",
    )
    return p


def _options_from_args(args: Any) -> dict[str, Any]:
    keys = (
        "target",
        "text_col",
        "document_col",
        "time",
        "date_format",
        "series",
        "sheet",
        "key",
        "band_axis",
        "only",
        "gt",
        "gt_key",
        "size",
        "resize_mode",
        "sample_rate",
        "duration",
        "max_ram_mb",
    )
    return {k: getattr(args, k, None) for k in keys if getattr(args, k, None) is not None}


def run(args: Any) -> int:
    source = Path(args.path)
    result, out_path, origin_path = importers.import_data(
        source,
        as_kind=args.as_kind,
        out=args.out,
        check=args.check,
        options=_options_from_args(args),
    )
    if args.json:
        payload = {
            "source": str(source),
            "importer": result.importer,
            "kind": result.kind,
            "n_samples": result.n_samples,
            "classes": result.classes,
            "shape_summary": result.shape_summary,
            "value_range": list(result.value_range) if result.value_range is not None else None,
            "choices": result.choices,
            "skipped": [[p, why] for p, why in result.skipped],
            "warnings": result.warnings,
            "check_only": bool(args.check),
            "out": str(out_path) if out_path else None,
            "origin": str(origin_path) if origin_path else None,
            "next_command": result.next_command,
        }
        print(dumps(payload, indent=2))
    else:
        print(importers.format_summary(source, result, out_path, origin_path, check=args.check))
    return EXIT_OK
