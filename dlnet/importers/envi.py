"""ENVI hyperspectral cube reader (pure numpy, memory-mapped): `.dat`/`.raw`/`.img`/`.bil`/`.bip`/`.bsq` + `.hdr`.

Specification: NV5 Geospatial / L3Harris ENVI Header Format Reference
(interleave BSQ/BIL/BIP, data type codes 1,2,3,4,5,6,9,12,13,14,15, byte order 0/1,
header offset, wavelength, data ignore value).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ..cli_util import EXIT_DATA, CliError, command_line
from .base import Guess, ImportResult, check_ram, value_range_of

# ENVI data type codes -> numpy dtype kind/size (without byte order prefix)
ENVI_DTYPES: dict[int, str] = {
    1: "u1",  # 8-bit unsigned integer
    2: "i2",  # 16-bit signed integer
    3: "i4",  # 32-bit signed integer
    4: "f4",  # 32-bit IEEE float
    5: "f8",  # 64-bit IEEE float
    6: "c8",  # 2x32-bit complex (refused cleanly)
    9: "c16",  # 2x64-bit complex (refused cleanly)
    12: "u2",  # 16-bit unsigned integer
    13: "u4",  # 32-bit unsigned integer
    14: "i8",  # 64-bit signed integer
    15: "u8",  # 64-bit unsigned integer
}
_DATA_EXTS = (".dat", ".raw", ".img", ".bil", ".bip", ".bsq", "")


def parse_header(text: str) -> dict[str, Any]:
    """Parse an ASCII ENVI `.hdr` file into a lowercased metadata dict."""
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
        meta[key.strip().lower()] = _parse_value(val)
    return meta


def _parse_value(raw: str) -> Any:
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


def _is_envi_hdr(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".hdr":
        return False
    try:
        first = path.read_bytes()[:64].decode("utf-8", errors="ignore").lstrip()
    except OSError:
        return False
    return first.upper().startswith("ENVI")


def find_pair(path: Path) -> tuple[Path, Path] | None:
    """Return `(data_path, hdr_path)` for an ENVI data or header file, or None."""
    if not path.is_file():
        return None
    suf = path.suffix.lower()
    if suf == ".hdr":
        if not _is_envi_hdr(path):
            return None
        # `foo.dat.hdr` -> `foo.dat`, or `foo.hdr` -> `foo.dat` / `foo.raw` / `foo.img` / `foo`
        stem_path = path.with_suffix("")
        if stem_path.is_file():
            return stem_path, path
        for ext in _DATA_EXTS:
            cand = path.with_suffix(ext) if ext else stem_path
            if cand != path and cand.is_file():
                return cand, path
        return None
    if suf in (".dat", ".raw", ".img", ".bil", ".bip", ".bsq"):
        for hdr in (path.with_suffix(".hdr"), Path(f"{path}.hdr")):
            if _is_envi_hdr(hdr):
                return path, hdr
    return None


def read_envi_cube(
    path: str | Path, *, options: dict[str, Any] | None = None
) -> tuple[np.ndarray, dict[str, Any]]:
    """Memory-map an ENVI binary file and return `(cube [H, W, B] float32, metadata)`.

    Replaces `data ignore value` pixels with `np.nan`. Validates header dimensions, data type,
    byte order, header offset, binary file length, and RAM budget before materializing.
    """
    p = Path(path)
    pair = find_pair(p)
    if pair is None:
        raise ValueError(f"cannot find ENVI data/header pair for {p}")
    data_path, hdr_path = pair
    meta = parse_header(hdr_path.read_text(encoding="utf-8", errors="replace"))
    try:
        samples = int(meta["samples"])
        lines = int(meta["lines"])
        bands = int(meta["bands"])
        dtype_code = int(meta["data type"])
    except (KeyError, ValueError, TypeError) as e:
        raise ValueError(
            f"{hdr_path.name}: missing or invalid ENVI dimension/data type ({e})"
        ) from None
    if samples <= 0 or lines <= 0 or bands <= 0:
        raise ValueError(
            f"{hdr_path.name}: dimensions must be positive, got ({lines}, {samples}, {bands})"
        )
    if dtype_code not in ENVI_DTYPES:
        raise ValueError(f"{hdr_path.name}: unsupported ENVI data type code {dtype_code}")
    code = ENVI_DTYPES[dtype_code]
    if code.startswith("c"):
        raise ValueError(
            f"{hdr_path.name}: complex ENVI data type ({dtype_code}) is not supported directly; "
            "save real and imaginary parts as separate bands"
        )
    interleave = str(meta.get("interleave", "bsq")).strip().lower()
    if interleave not in ("bsq", "bil", "bip"):
        raise ValueError(
            f"{hdr_path.name}: unsupported interleave {interleave!r} (expected bsq, bil or bip)"
        )
    byte_order = int(meta.get("byte order", 0))
    if byte_order not in (0, 1):
        raise ValueError(
            f"{hdr_path.name}: byte order must be 0 (little) or 1 (big), got {byte_order}"
        )
    offset = int(meta.get("header offset", 0))
    if offset < 0:
        raise ValueError(f"{hdr_path.name}: negative header offset {offset}")

    endian = "<" if byte_order == 0 else ">"
    dt = np.dtype(endian + code if int(code[1:]) > 1 else code)
    n_elems = lines * samples * bands
    need_bytes = offset + n_elems * dt.itemsize
    actual_bytes = data_path.stat().st_size
    if actual_bytes < need_bytes:
        raise ValueError(
            f"{data_path.name}: file has {actual_bytes:,} bytes, header requires {need_bytes:,} bytes"
        )
    # Check RAM for float32 output cube before copying from memmap
    check_ram(n_elems * 4, options, what=f"ENVI cube {data_path.name} ({lines}x{samples}x{bands})")

    raw_shape = (
        (bands, lines, samples)
        if interleave == "bsq"
        else (lines, bands, samples)
        if interleave == "bil"
        else (lines, samples, bands)
    )
    mm = np.memmap(data_path, dtype=dt, mode="r", offset=offset, shape=raw_shape)
    if interleave == "bsq":
        view = np.transpose(mm, (1, 2, 0))
    elif interleave == "bil":
        view = np.transpose(mm, (0, 2, 1))
    else:
        view = mm
    cube = np.array(view, dtype=np.float32, copy=True)
    del mm

    if "data ignore value" in meta:
        try:
            ign = float(meta["data ignore value"])
            cube[cube == ign] = np.nan
        except (ValueError, TypeError):
            pass
    return cube, meta


def sniff(path: Path) -> list[Guess]:
    """Detect an ENVI binary + `.hdr` pair."""
    pair = find_pair(path)
    if pair is None:
        return []
    data_path, hdr_path = pair
    meta = parse_header(hdr_path.read_text(encoding="utf-8", errors="replace"))
    shape = f"{meta.get('lines', '?')}x{meta.get('samples', '?')}x{meta.get('bands', '?')}"
    return [
        Guess(
            importer="envi",
            kind="hsi_sr",
            confidence=0.97,
            summary=f"ENVI cube {data_path.name} + {hdr_path.name} ({shape}, {meta.get('interleave', 'bsq')})",
            command_hint=command_line("dlnet", "import", str(data_path)),
        )
    ]


def read(path: Path, options: dict[str, Any], *, importer_name: str | None = None) -> ImportResult:
    """Import an ENVI cube into `.npz` (`hr` for `hsi_sr`, or `cube` + optional `gt` for `hsi`)."""
    pair = find_pair(path)
    if pair is None:
        raise CliError(
            f"{path}: no matching ENVI .hdr / binary pair found",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    data_path, hdr_path = pair
    try:
        cube, meta = read_envi_cube(data_path, options=options)
    except ValueError as e:
        raise CliError(str(e), EXIT_DATA, error_id="E-DATA-UNUSABLE") from None

    warnings_list: list[str] = []
    restore = options.get("as_kind") == "image_restoration"  # leaves NaN pixels out by itself
    n_nan = int(np.isnan(cube).sum())
    if n_nan and not restore:
        # HSI plugins require finite cubes; replace ignore pixels with 0 and record mask + warning
        warnings_list.append(
            f"{n_nan} pixel/band value(s) matched data ignore value (replaced with 0.0; valid_mask saved)"
        )
        valid_mask = np.isfinite(cube)
        cube = np.nan_to_num(cube, nan=0.0)
    else:
        valid_mask = None

    as_kind = options.get("as_kind")
    gt_opt = options.get("gt")
    kind = "image_restoration" if restore else "hsi" if (as_kind == "hsi" or gt_opt) else "hsi_sr"
    arrays: dict[str, np.ndarray] = (
        {"X": cube[None]} if restore else {("cube" if kind == "hsi" else "hr"): cube}
    )
    source_files = [data_path, hdr_path]
    extra_meta: dict[str, Any] = {}
    if valid_mask is not None:
        arrays["valid_mask"] = valid_mask
    choices: dict[str, Any] = {
        "interleave": str(meta.get("interleave", "bsq")).lower(),
        "data_type": int(meta["data type"]),
        "byte_order": int(meta.get("byte order", 0)),
        "header_offset": int(meta.get("header offset", 0)),
    }
    if isinstance(meta.get("wavelength"), list) and len(meta["wavelength"]) == cube.shape[2]:
        wl = np.array(meta["wavelength"], dtype=np.float32)
        units = str(meta.get("wavelength units", "")).lower()
        if (
            "micro" in units
            or "um" in units
            or (float(np.max(wl)) > 0 and float(np.max(wl)) < 50.0)
        ):
            wl = wl * 1000.0
            choices["wavelengths"] = f"{len(wl)} bands (converted um -> nm)"
        else:
            choices["wavelengths"] = f"{len(wl)} bands (nm)"
        arrays["wavelengths"] = wl
    if gt_opt:
        gt_path = Path(str(gt_opt))
        if not gt_path.is_file():
            raise CliError(f"--gt {gt_opt!r}: file not found", error_id="E-DATA-MISSING")
        extra_meta["gt_file"] = str(gt_path)
        source_files.append(gt_path)
    return ImportResult(
        kind=kind,
        importer="envi",
        output_format="npz",
        arrays=arrays,
        n_samples=1,
        shape_summary=(
            f"{cube.shape[0]} x {cube.shape[1]} pixels, {cube.shape[2]} bands "
            f"({cube.dtype}, {choices['interleave']})"
        ),
        value_range=value_range_of(cube),
        warnings=warnings_list,
        choices=choices,
        source_files=source_files,
        extra_meta=extra_meta,
    )
