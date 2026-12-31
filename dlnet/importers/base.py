"""Shared data types, safety guards, deterministic writers and provenance for importers."""

from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import re
import tempfile
import zipfile
from collections.abc import Collection
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .. import __version__
from ..cli_util import EXIT_DATA, CliError, command_line

MAX_RAM_FRACTION = 0.5
FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
DEFAULT_FALLBACK_RAM = 4 * 1024**3


@dataclass(frozen=True)
class Guess:
    """Cheap sniff result from one format family (headers and file names only)."""

    importer: str
    kind: str
    confidence: float
    summary: str
    options: dict[str, Any] = field(default_factory=dict)
    command_hint: str = ""


@dataclass
class ImportResult:
    """In-memory result of reading one source into DLNet's native representation."""

    kind: str
    importer: str
    output_format: str  # "npz" or "csv"
    n_samples: int
    shape_summary: str
    arrays: dict[str, np.ndarray] | None = None
    csv_df: Any | None = None
    classes: dict[str, int] | None = None
    value_range: tuple[float, float] | None = None
    skipped: list[tuple[str, str]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    choices: dict[str, Any] = field(default_factory=dict)
    source_files: list[Path] = field(default_factory=list)
    next_command: str = ""
    extra_meta: dict[str, Any] = field(default_factory=dict)


def format_bytes(n: int) -> str:
    """Human-readable byte count."""
    if n < 1024:
        return f"{n} B"
    if n < 1024**2:
        return f"{n / 1024:.1f} KB"
    if n < 1024**3:
        return f"{n / 1024**2:.1f} MB"
    return f"{n / 1024**3:.2f} GB"


def available_ram_bytes() -> int:
    """Available system memory in bytes (Linux /proc/meminfo, fallback 4 GiB)."""
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        pass
    return DEFAULT_FALLBACK_RAM


def ram_limit_bytes(options: dict[str, Any] | None = None) -> int:
    """Byte budget allowed for one import (explicit option, else half of available RAM)."""
    opts = options or {}
    if opts.get("max_bytes") is not None:
        return int(opts["max_bytes"])
    if opts.get("max_ram_mb") is not None:
        return int(float(opts["max_ram_mb"]) * 1024 * 1024)
    return max(int(available_ram_bytes() * MAX_RAM_FRACTION), 64 * 1024**2)


def check_ram(
    estimated_bytes: int, options: dict[str, Any] | None = None, what: str = "data"
) -> None:
    """Refuse BEFORE allocating when `estimated_bytes` exceeds the memory budget."""
    limit = ram_limit_bytes(options)
    if estimated_bytes > limit:
        raise CliError(
            f"{what} needs about {format_bytes(estimated_bytes)} of RAM, over the "
            f"{format_bytes(limit)} limit: use a smaller subset, pass --size to downsample, "
            f"or raise --max-ram-mb",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )


def ensure_inside(path: Path, root: Path) -> bool:
    """True when `path` resolves inside (or equal to) `root`."""
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (OSError, ValueError):
        return False


def safe_walk_files(
    root: Path,
    skipped: list[tuple[str, str]],
    *,
    exts: Collection[str] | None = None,
    workspace_root: Path | None = None,
    recursive: bool = True,
) -> list[Path]:
    """Collect regular files under `root`, ignoring symlinks escaping `root` (or `workspace_root`)."""
    root_res = root.resolve()
    ws_res = workspace_root.resolve() if workspace_root is not None else None
    found: list[Path] = []
    seen_dirs: set[Path] = {root_res}

    def _scan(cur: Path) -> None:
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name)
        except OSError as e:
            skipped.append((str(cur), f"cannot list folder ({e.strerror or e})"))
            return
        for entry in entries:
            rel = str(entry.relative_to(root))
            if entry.is_symlink():
                try:
                    target = entry.resolve(strict=True)
                except OSError:
                    skipped.append((rel, "broken symlink (ignored)"))
                    continue
                if not ensure_inside(target, root_res) or (
                    ws_res is not None and not ensure_inside(target, ws_res)
                ):
                    skipped.append((rel, "symlink points outside folder (ignored)"))
                    continue
            if entry.is_dir():
                if not recursive:
                    continue
                d_res = entry.resolve()
                if d_res in seen_dirs:
                    skipped.append((rel, "symlink directory cycle (ignored)"))
                    continue
                seen_dirs.add(d_res)
                _scan(entry)
            elif entry.is_file() and (exts is None or entry.suffix.lower() in exts):
                found.append(entry)

    _scan(root)
    return found


def parse_size(text: str | None, ndim: int) -> tuple[int, ...] | None:
    """Parse `HxW` (ndim=2) or `DxHxW` (ndim=3) into positive integers."""
    if not text:
        return None
    parts = [p.strip() for p in re.split(r"[xX,]", str(text)) if p.strip()]
    if len(parts) != ndim or not all(p.isdecimal() and int(p) > 0 for p in parts):
        want = "HxW (e.g. 64x64)" if ndim == 2 else "DxHxW (e.g. 32x32x32)"
        raise CliError(
            f"bad --size {text!r}: give positive integers {want}", error_id="E-OPTION-VALUE"
        )
    return tuple(int(p) for p in parts)


def value_range_of(arr: np.ndarray) -> tuple[float, float] | None:
    """(min, max) of finite numeric values in `arr`, or None."""
    if arr.size == 0 or arr.dtype.kind not in "biuf":
        return None
    fin = arr[np.isfinite(arr)] if arr.dtype.kind == "f" else arr
    if fin.size == 0:
        return None
    return (float(fin.min()), float(fin.max()))


def sha256_file(path: Path) -> str:
    """Streaming SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_npz_deterministic(path: Path, arrays: dict[str, np.ndarray]) -> None:
    """Write a `.npz` archive with fixed ZIP timestamps so identical inputs share one sha256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".dlnet-imp-", suffix=".npz", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as zf:
            for key in sorted(arrays):
                buf = io.BytesIO()
                np.lib.format.write_array(buf, np.asarray(arrays[key]), allow_pickle=False)
                info = zipfile.ZipInfo(f"{key}.npy", date_time=FIXED_ZIP_TIME)
                info.compress_type = zipfile.ZIP_STORED
                zf.writestr(info, buf.getvalue())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def write_csv_atomic(path: Path, df: Any) -> None:
    """Write a pandas DataFrame to UTF-8 CSV atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".dlnet-imp-", suffix=".csv", dir=path.parent)
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        df.to_csv(tmp, index=False, lineterminator="\n")
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def origin_path_for(out_path: Path) -> Path:
    """`FILE.origin.json` next to `FILE`."""
    return Path(f"{out_path}.origin.json")


def write_origin(
    out_path: Path,
    result: ImportResult,
    source_path: Path,
    options: dict[str, Any],
    fingerprint: str,
) -> Path:
    """Write `FILE.origin.json` recording source paths, sha256 digests, choices and versions."""
    sources = [
        {
            "path": str(p.resolve()),
            "sha256": sha256_file(p),
            "bytes": p.stat().st_size,
        }
        for p in result.source_files
    ]
    doc = {
        "schema_version": 1,
        "versions": {
            "dlnet": __version__,
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "importer": result.importer,
        "kind": result.kind,
        "source": str(source_path.resolve()),
        "fingerprint": fingerprint,
        "output": {
            "path": str(out_path.resolve()),
            "sha256": sha256_file(out_path),
            "bytes": out_path.stat().st_size,
        },
        "options": {k: v for k, v in sorted(options.items()) if v is not None},
        "choices": result.choices,
        "n_samples": result.n_samples,
        "classes": result.classes,
        "shape_summary": result.shape_summary,
        "value_range": list(result.value_range) if result.value_range is not None else None,
        "skipped": [[p, why] for p, why in result.skipped],
        "warnings": list(result.warnings),
        "extra_meta": result.extra_meta,
        "sources": sources,
    }
    dest = origin_path_for(out_path)
    dest.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def read_origin(path: str | Path) -> dict[str, Any]:
    """`FILE.origin.json` of an imported file; {} for a file of the user."""
    try:
        doc = json.loads(origin_path_for(Path(path)).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return doc if isinstance(doc, dict) else {}


def import_notes(path: str | Path) -> list[str]:
    """What the import of a file had to say."""
    return [str(w) for w in read_origin(path).get("warnings") or []]


def source_fingerprint(
    source_path: Path,
    as_kind: str | None,
    options: dict[str, Any],
    workspace_root: Path | None = None,
) -> str:
    """Cheap fingerprint over source file paths, sizes, mtimes, and import options."""
    h = hashlib.sha256()
    resolved = source_path.resolve()
    h.update(f"kind={as_kind or 'auto'}\n".encode())
    stable_opts = {
        k: v
        for k, v in sorted(options.items())
        if k not in ("max_bytes", "max_ram_mb", "as_kind", "workspace_root") and v is not None
    }
    h.update(json.dumps(stable_opts, sort_keys=True, default=str).encode())
    if resolved.is_file():
        st = resolved.stat()
        h.update(f"\nF:{resolved.name}:{st.st_size}:{st.st_mtime_ns}".encode())
        # Include sibling .hdr / .dat for ENVI if present
        for cand in (resolved.with_suffix(".hdr"), Path(f"{resolved}.hdr")):
            if cand != resolved and cand.is_file():
                cst = cand.stat()
                h.update(f"\nS:{cand.name}:{cst.st_size}:{cst.st_mtime_ns}".encode())
    else:
        dummy_skip: list[tuple[str, str]] = []
        for f in safe_walk_files(resolved, dummy_skip, workspace_root=workspace_root):
            st = f.stat()
            rel = f.relative_to(resolved).as_posix()
            h.update(f"\nD:{rel}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()[:16]


def next_command_for(kind: str, out_path: Path, extra_meta: dict[str, Any]) -> str:
    """Complete `dlnet design` command to run on the imported file."""
    argv = ["dlnet", "design", "--data", str(out_path)]
    if kind == "tabular":
        target = extra_meta.get("target") or "<LABEL_COLUMN>"
        argv += ["--target", str(target)]
        if extra_meta.get("time_column"):
            argv += ["--time", str(extra_meta["time_column"])]
    elif kind == "hsi":
        argv += ["--plugin", "hsi"]
        if extra_meta.get("gt_file"):
            argv += ["--gt", str(extra_meta["gt_file"])]
    elif kind == "hsi_sr":
        argv += ["--plugin", "hsi_sr"]
    elif kind == "image_restoration":
        argv += ["--plugin", "image_restoration"]
        if not extra_meta.get("real_pairs"):
            argv += ["--task", "denoising"]
    elif kind == "forecasting":
        argv += ["--plugin", "forecasting"]
    elif kind == "text":
        argv += ["--plugin", "text"]
    argv += ["--budget", "5m"]
    return command_line(*argv)
