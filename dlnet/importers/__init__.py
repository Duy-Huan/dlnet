"""DLNet data importers: sniff, import with provenance, and shared workspace-cached resolver."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..cli_util import EXIT_DATA, CliError, command_line
from . import audio, envi, geotiff, hdf5, images, nifti, tables
from .base import (
    Guess,
    ImportResult,
    ensure_inside,
    import_notes,  # noqa: F401 - the plugins read it here
    next_command_for,
    origin_path_for,
    read_origin,  # noqa: F401 - used by dlnet start
    safe_walk_files,
    source_fingerprint,
    write_csv_atomic,
    write_npz_deterministic,
    write_origin,
)

ALL_KINDS = (
    "auto",
    "image_classification",
    "image_segmentation",
    "image_reconstruction",
    "image_restoration",
    "audio",
    "tabular",
    "text",
    "forecasting",
    "hsi",
    "hsi_sr",
    "volume",
)

_MODULES = (images, audio, tables, envi, geotiff, hdf5, nifti)

_IMPORTER_DISPATCH: dict[str, Any] = {
    "image_folders": images,
    "image_split_folders": images,
    "image_masks": images,
    "image_unlabelled": images,
    "image_csv": images,
    "image_pairs": images,
    "single_image": images,
    "coco": images,
    "audio_wav": audio,
    "excel": tables,
    "parquet": tables,
    "text_csv": tables,
    "forecast_csv": tables,
    "tabular_csv": tables,
    "envi": envi,
    "geotiff": geotiff,
    "hdf5": hdf5,
    "nifti_folders": nifti,
    "nifti_csv": nifti,
    "nifti_single": nifti,
}

_KIND_TO_IMPORTERS: dict[str, tuple[str, ...]] = {
    "image_classification": ("image_split_folders", "image_folders", "image_csv"),
    "image_segmentation": ("image_masks",),
    "image_reconstruction": ("image_unlabelled", "geotiff", "hdf5"),
    "image_restoration": (
        "image_pairs",
        "image_unlabelled",
        "image_folders",
        "image_split_folders",
        "image_masks",
        "image_csv",
        "single_image",
        "envi",
        "geotiff",
        "hdf5",
    ),
    "audio": ("audio_wav",),
    "tabular": ("excel", "parquet", "tabular_csv"),
    "text": ("text_csv", "excel", "parquet"),
    "forecasting": ("forecast_csv", "excel", "parquet", "hdf5"),
    "hsi": ("envi", "geotiff", "hdf5"),
    "hsi_sr": ("envi", "geotiff", "hdf5"),
    "volume": ("nifti_folders", "nifti_csv"),
}

# Thresholds for synchronous MCP / dashboard requests (large folders must run in a background job)
SYNC_MAX_FILES = 64
SYNC_MAX_BYTES = 25 * 1024 * 1024


@dataclass
class ResolvedData:
    """Result of resolving a `--data` path (native passthrough or workspace-cached import)."""

    path: Path
    plugin: str | None
    imported: bool
    reused: bool = False
    origin: Path | None = None
    summary_lines: tuple[str, ...] = ()
    target: str | None = None
    warnings: list[str] = field(default_factory=list)


def sniff_all(path: str | Path) -> list[Guess]:
    """Run every format family's cheap `sniff()` and return guesses sorted by confidence."""
    p = Path(path)
    if not p.exists():
        return []
    guesses: list[Guess] = []
    for mod in _MODULES:
        guesses.extend(mod.sniff(p))
    guesses.sort(key=lambda g: (-g.confidence, g.importer))
    return guesses


def ambiguous_message(path: Path, guesses: list[Guess]) -> str:
    """Ask by telling: print the 2-3 most likely readings as complete commands."""
    shown = [g for g in guesses if g.command_hint][:3]
    if shown:
        lines = [f"{path} matches more than one reading; run one of these commands:"]
        for g in shown:
            lines.append(f"  - {g.summary}:\n      {g.command_hint}")
        return "\n".join(lines)
    return undetected_message(path)


def undetected_message(path: str | Path) -> str:
    """Helpful 2-3 command suggestion when no plugin or importer can recognise `path`."""
    p = Path(path)
    if p.is_dir():
        return (
            f"cannot tell the data type of folder {str(p)!r}. Try one of:\n"
            f"  - Images per class folder:   {command_line('dlnet', 'import', str(p), '--as', 'image_classification')}\n"
            f"  - Images + masks folders:    {command_line('dlnet', 'import', str(p), '--as', 'image_segmentation')}\n"
            f"  - WAV audio per class:       {command_line('dlnet', 'import', str(p), '--as', 'audio')}"
        )
    return (
        f"cannot tell the data type of {str(p)!r}. Try one of:\n"
        f"  - Inspect and import:        {command_line('dlnet', 'import', str(p), '--check')}\n"
        f"  - Tabular CSV:               {command_line('dlnet', 'design', '--data', str(p), '--target', '<COLUMN>')}\n"
        f"  - Image / series .npz:       {command_line('dlnet', 'design', '--data', str(p), '--plugin', 'image_classification')}"
    )


def design_with(path: str | Path, kind: str) -> str:
    """The `dlnet design` command that reads `path` with the plugin `kind`."""
    task = ["--task", "denoising"] if kind == "image_restoration" else []
    return command_line("dlnet", "design", "--data", str(path), "--plugin", kind, *task)


def _not_for(path: Path, as_kind: str, guesses: list[Guess]) -> str:
    """Why `path` cannot be imported for the plugin `as_kind`, and the plugins that do read it."""
    from .. import plugins

    if not guesses:
        return f"cannot import {path} as {as_kind!r}. {undetected_message(path)}"
    kinds = [
        k for k, names in _KIND_TO_IMPORTERS.items() if any(g.importer in names for g in guesses)
    ]
    if not kinds:  # nothing reads it: its reader says why
        _IMPORTER_DISPATCH[guesses[0].importer].read(path, {}, importer_name=guesses[0].importer)
    why = ""
    if as_kind not in _KIND_TO_IMPORTERS:
        known = plugins._registry().get(as_kind)
        why = f" The plugin {as_kind} reads {', '.join(known.formats) if known else 'other'} files only."
    lines = "\n".join(f"  - {design_with(path, k)}" for k in kinds)
    return f"cannot import {path} as {as_kind!r}: it is {guesses[0].summary}.{why} These commands read it:\n{lines}"


def _select_guess(path: Path, as_kind: str | None, options: dict[str, Any]) -> Guess:
    guesses = sniff_all(path)
    if as_kind and as_kind != "auto":
        allowed = _KIND_TO_IMPORTERS.get(as_kind, ())
        for g in guesses:
            if g.kind == as_kind or g.importer in allowed:
                return g
        # Explicit --as on CSV / Excel / Parquet (e.g. text or forecasting on plain CSV without auto-trigger)
        if path.is_file() and path.suffix.lower() in (
            ".csv",
            ".tsv",
            ".xlsx",
            ".xlsm",
            ".parquet",
            ".pq",
        ):
            if as_kind == "text":
                return Guess("text_csv", "text", 1.0, f"table imported as text ({path.name})")
            if as_kind == "forecasting":
                return Guess(
                    "forecast_csv",
                    "forecasting",
                    1.0,
                    f"table imported as forecasting ({path.name})",
                )
            if as_kind == "tabular":
                return Guess(
                    "tabular_csv", "tabular", 1.0, f"table imported as tabular ({path.name})"
                )
        raise CliError(
            _not_for(path, as_kind, guesses),
            EXIT_DATA,
            error_id="E-DATA-TYPE",
        )
    if not guesses:
        raise CliError(undetected_message(path), EXIT_DATA, error_id="E-DATA-TYPE")
    # Ambiguous when top two distinct kinds are very close and below high certainty
    if (
        len(guesses) >= 2
        and guesses[0].kind != guesses[1].kind
        and guesses[0].confidence < 0.85
        and guesses[0].confidence - guesses[1].confidence <= 0.1
    ):
        raise CliError(ambiguous_message(path, guesses), EXIT_DATA, error_id="E-PLUGIN-UNDETECTED")
    return guesses[0]


def default_out_path(source: Path, output_format: str) -> Path:
    """Default output path in the current folder when `--out` is omitted."""
    stem = re.sub(r"[^A-Za-z0-9._-]", "_", source.stem or source.name) or "dataset"
    ext = ".csv" if output_format == "csv" else ".npz"
    return Path(f"{stem}_imported{ext}")


def import_data(
    path: str | Path,
    *,
    as_kind: str | None = None,
    out: str | Path | None = None,
    check: bool = False,
    options: dict[str, Any] | None = None,
    workspace_root: Path | None = None,
) -> tuple[ImportResult, Path | None, Path | None]:
    """Sniff, read, and (unless `check=True`) write the imported `.npz`/`.csv` and `FILE.origin.json`."""
    p = Path(path)
    if not p.exists():
        raise CliError(f"{path!r}: file or folder not found", error_id="E-DATA-MISSING")
    if workspace_root is not None and not ensure_inside(p, workspace_root):
        raise CliError(
            f"{path!r}: path is outside the workspace", EXIT_DATA, error_id="E-PATH-REFUSED"
        )
    opts = dict(options or {})
    if as_kind and as_kind != "auto":
        opts["as_kind"] = as_kind
    if workspace_root is not None:
        opts["workspace_root"] = str(workspace_root)

    guess = _select_guess(p, as_kind, opts)
    mod = _IMPORTER_DISPATCH[guess.importer]
    merged_opts = {**guess.options, **{k: v for k, v in opts.items() if v is not None}}
    result: ImportResult = mod.read(p, merged_opts, importer_name=guess.importer)

    if check:
        next_argv = ["dlnet", "import", str(p)]
        if as_kind and as_kind != "auto":
            next_argv += ["--as", as_kind]
        result.next_command = command_line(*next_argv)
        return result, None, None

    out_path = Path(out) if out is not None else default_out_path(p, result.output_format)
    if workspace_root is not None and not ensure_inside(out_path, workspace_root):
        raise CliError(
            f"{out_path!r}: output path is outside the workspace",
            EXIT_DATA,
            error_id="E-PATH-REFUSED",
        )
    if result.output_format == "csv":
        write_csv_atomic(out_path, result.csv_df)
    else:
        assert result.arrays is not None
        write_npz_deterministic(out_path, result.arrays)

    fp = source_fingerprint(p, as_kind, opts, workspace_root=workspace_root)
    orig = write_origin(out_path, result, p, opts, fp)
    result.next_command = next_command_for(result.kind, out_path, result.extra_meta)
    return result, out_path, orig


def format_summary(
    source: Path,
    result: ImportResult,
    out_path: Path | None,
    origin_path: Path | None,
    *,
    check: bool = False,
) -> str:
    """Plain-English summary of what DLNet understood, skipped, wrote, and what to run next."""
    lines = [
        f"Source:  {source} ({result.importer})",
        f"Task:    {result.kind}",
    ]
    if result.classes:
        cls_text = ", ".join(f"{k}: {v}" for k, v in list(result.classes.items())[:12])
        if len(result.classes) > 12:
            cls_text += f", ... ({len(result.classes) - 12} more)"
        lines.append(f"Samples: {result.n_samples} ({len(result.classes)} classes: {cls_text})")
    else:
        lines.append(f"Samples: {result.n_samples}")
    lines.append(f"Shape:   {result.shape_summary}")
    if result.value_range is not None:
        lo, hi = result.value_range
        lines.append(f"Range:   [{lo:.4g}, {hi:.4g}]")
    if result.choices:
        ch = "; ".join(f"{k}={v}" for k, v in result.choices.items())
        lines.append(f"Choices: {ch}")
    if result.skipped:
        lines.append(f"Skipped: {len(result.skipped)} item(s)")
        for item, why in result.skipped[:10]:
            lines.append(f"  - {item}: {why}")
        if len(result.skipped) > 10:
            lines.append(f"  ... ({len(result.skipped) - 10} more)")
    for w in result.warnings:
        lines.append(f"Warning: {w}")
    if check:
        lines.append("Mode:    check only (nothing written)")
    elif out_path is not None:
        lines.append(f"Output:  {out_path} (origin: {origin_path})")
    if result.next_command:
        lines.append(f"Next:    {result.next_command}")
    return "\n".join(lines)


# ------------------------------------------------------------------ shared auto-import resolver


def _ensure_private_dir(base: Path, target: Path) -> Path:
    """Create `target` under `base` with mode 0700, refusing any symlink along the chain."""
    cur = base
    rel_parts = target.relative_to(base).parts
    for part in ("", *rel_parts):
        if part:
            cur = cur / part
        if cur.is_symlink():
            raise CliError(
                f"refused symlink cache directory {cur}", EXIT_DATA, error_id="E-PATH-REFUSED"
            )
        if not cur.exists():
            cur.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.chmod(cur, 0o700)
    os.chmod(target, 0o700)
    return target


def _user_cache_dir() -> Path:
    env_cache = os.environ.get("DLNET_CACHE_DIR")
    if env_cache:
        base = Path(env_cache).expanduser()
        return _ensure_private_dir(base, base / "imported")
    base = Path.home() / ".dlnet"
    return _ensure_private_dir(base, base / "cache" / "imported")


def _cache_dir(workspace: str | Path | None) -> Path:
    if workspace is not None:
        return Path(workspace).expanduser().resolve() / "data" / "imported"
    env_ws = os.environ.get("DLNET_WORKSPACE")
    if env_ws:
        return Path(env_ws).expanduser().resolve() / "data" / "imported"
    cwd = Path.cwd()
    if (cwd / "data").is_dir() or (cwd / "runs").is_dir():
        return cwd / "data" / "imported"
    return _user_cache_dir()


def _needs_import(path: Path, plugin: str) -> tuple[bool, str | None]:
    """Return `(should_import, as_kind)` for a `--data` path given `--plugin`."""
    if not path.exists():
        return False, None
    suf = path.suffix.lower()
    if path.is_dir():
        return True, None if plugin == "auto" else plugin
    if suf in (".npz", ".npy"):
        return False, None
    if suf == ".mat":
        # what MATLAB 7.3 itself writes is read like its older files (labels in the same file, --cube-key, ...);
        # HDF5 under the name .mat without its header is not a file scipy or the plugins know
        if hdf5.signature_at(path) == 0:
            return True, None if plugin == "auto" else plugin
        return False, None
    if suf in (".csv", ".tsv"):
        if plugin in ("text", "forecasting"):
            return True, plugin
        if plugin == "auto":
            guesses = tables.sniff(path)
            if guesses and guesses[0].importer == "text_csv" and guesses[0].confidence >= 0.9:
                return True, "text"
        return False, None
    # Any other file (.xlsx, .parquet, .dat/.hdr, .tif/.tiff, .h5/.he5, .nii.gz, .png, .json)
    return True, None if plugin == "auto" else plugin


def _is_large_source(path: Path, workspace_root: Path | None) -> bool:
    if path.is_file():
        return path.stat().st_size > SYNC_MAX_BYTES
    dummy: list[tuple[str, str]] = []
    files = safe_walk_files(path, dummy, workspace_root=workspace_root)
    if len(files) > SYNC_MAX_FILES:
        return True
    return sum(f.stat().st_size for f in files) > SYNC_MAX_BYTES


_RESOLVE_OPT_KEYS = frozenset(
    {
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
    }
)


def resolve_data(
    path: str | Path,
    *,
    plugin: str = "auto",
    target: str | None = None,
    options: dict[str, Any] | None = None,
    workspace: str | Path | None = None,
    log_fn: Callable[[str], None] | None = None,
    allow_slow: bool = True,
) -> ResolvedData:
    """One shared resolver for `design`, `plan`, `start`, `benchmark`, MCP tools and dashboard.

    Native files pass through unchanged. Importable sources are imported into `<workspace>/data/imported`
    (reused when the source fingerprint has not changed) and reported in two lines.
    """
    from .. import plugins

    p = Path(path)
    plugin = plugins.ALIASES.get(plugin, plugin)
    need, as_kind = _needs_import(p, plugin)
    if not need:
        return ResolvedData(
            path=p, plugin=None if plugin == "auto" else plugin, imported=False, target=target
        )

    ws_root = Path(workspace).expanduser().resolve() if workspace is not None else None
    if ws_root is not None and not ensure_inside(p, ws_root):
        raise CliError(
            f"{path!r}: path is outside the workspace", EXIT_DATA, error_id="E-PATH-REFUSED"
        )

    opts = {
        k: v
        for k, v in (options or {}).items()
        if k in _RESOLVE_OPT_KEYS
        and v is not None
        and not (k in ("date_format", "band_axis") and v == "auto")
    }
    if target is not None:
        opts.setdefault("target", target)
    fp = source_fingerprint(p, as_kind, opts, workspace_root=ws_root)
    slug = re.sub(r"[^A-Za-z0-9._-]", "_", p.stem or p.name)[:40] or "data"
    cache = _cache_dir(ws_root)

    auto_text_csv = plugin == "auto" and p.suffix.lower() in (".csv", ".tsv") and as_kind == "text"
    auto_text_line = (
        f"[import] read CSV {p.name} as text (detected free-text column); "
        "pass --plugin tabular for the old table reading"
    )

    # Check both possible output suffixes (.npz / .csv) for an existing up-to-date cached import
    for ext in (".npz", ".csv"):
        cand = cache / f"{slug}-{fp}{ext}"
        orig = origin_path_for(cand)
        if cand.is_file() and orig.is_file():
            try:
                meta = json.loads(orig.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = None
            if isinstance(meta, dict) and meta.get("fingerprint") == fp:
                kind = str(meta.get("kind") or plugin)
                lines_list = [
                    f"[import] reused {cand} (source {p.name} unchanged; origin {orig.name})",
                    f"[import] kind={kind}, samples={meta.get('n_samples')}, shape={meta.get('shape_summary')}; data for train.py: {cand}",
                ]
                if auto_text_csv:
                    lines_list.append(auto_text_line)
                lines = tuple(lines_list)
                if log_fn:
                    for ln in lines:
                        log_fn(ln)
                warns = list(meta.get("warnings") or [])
                if auto_text_csv:
                    warns.append(auto_text_line)
                return ResolvedData(
                    path=cand,
                    plugin=kind if plugin == "auto" else plugin,
                    imported=True,
                    reused=True,
                    origin=orig,
                    summary_lines=lines,
                    target=target if ext == ".csv" else None,
                    warnings=warns,
                )

    if not allow_slow and _is_large_source(p, ws_root):
        raise CliError(
            f"{p.name} is too large to import synchronously in a request: run `dlnet import {p}` "
            "or start a `dlnet design` job first",
            EXIT_DATA,
            error_id="E-LIMIT",
        )

    guess = _select_guess(p, as_kind, opts)
    out_ext = (
        ".csv" if guess.kind == "tabular" and as_kind not in ("text", "forecasting") else ".npz"
    )
    dest = cache / f"{slug}-{fp}{out_ext}"
    result, out_path, orig_path = import_data(
        p, as_kind=as_kind, out=dest, check=False, options=opts, workspace_root=ws_root
    )
    assert out_path is not None and orig_path is not None
    lines_list = [
        f"[import] imported {p} -> {out_path} (origin {orig_path.name})",
        f"[import] kind={result.kind}, samples={result.n_samples}, shape={result.shape_summary}; data for train.py: {out_path}",
    ]
    if auto_text_csv:
        lines_list.append(auto_text_line)
    lines = tuple(lines_list)
    if log_fn:
        for ln in lines:
            log_fn(ln)
    warns = list(result.warnings)
    if auto_text_csv:
        warns.append(auto_text_line)
    return ResolvedData(
        path=out_path,
        plugin=result.kind if plugin == "auto" else plugin,
        imported=True,
        reused=False,
        origin=orig_path,
        summary_lines=lines,
        target=target if out_path.suffix == ".csv" else None,
        warnings=warns,
    )


def resolve_args(
    args: Any,
    *,
    workspace: str | Path | None = None,
    log_fn: Callable[[str], None] | None = None,
    allow_slow: bool = True,
) -> ResolvedData:
    """Resolve `args.data` in place for `design`, `plan` and MCP `_prepare`."""
    opts: dict[str, Any] = {}
    for attr, opt_key in (
        ("time", "time"),
        ("date_format", "date_format"),
        ("series", "series"),
        ("gt", "gt"),
        ("cube_key", "key"),
        ("gt_key", "gt_key"),
    ):
        val = getattr(args, attr, None)
        if val not in (None, ""):
            opts[opt_key] = val
    res = resolve_data(
        args.data,
        plugin=getattr(args, "plugin", "auto") or "auto",
        target=getattr(args, "target", None),
        options=opts,
        workspace=workspace,
        log_fn=log_fn,
        allow_slow=allow_slow,
    )
    if res.imported:
        args.data = str(res.path)
        for used in ("cube_key", "gt_key"):  # names in the source; the imported file has its own
            if hasattr(args, used):
                setattr(args, used, None)
        if getattr(args, "plugin", "auto") == "auto" and res.plugin:
            args.plugin = res.plugin
    return res


def resolve_path(
    path: str | Path,
    *,
    workspace: str | Path | None = None,
    options: dict[str, Any] | None = None,
    allow_slow: bool = True,
) -> Path:
    """Resolve a path to its native or workspace-cached imported file (used by `benchmark`)."""
    return resolve_data(
        path,
        options=options,
        workspace=workspace,
        allow_slow=allow_slow,
    ).path


def sniff_for_start(path: str | Path, plugin: str = "auto") -> tuple[str, str] | None:
    """Cheaply inspect an importable path for `dlnet start` / dashboard preview (never loads pixels)."""
    from .. import plugins

    p = Path(path)
    need, as_kind = _needs_import(p, plugins.ALIASES.get(plugin, plugin))
    if not need:
        return None
    guess = _select_guess(p, as_kind, {})
    if guess.kind == "unsupported" and not as_kind:
        # Invoke the clear refusal message immediately
        _IMPORTER_DISPATCH[guess.importer].read(p, {}, importer_name=guess.importer)
    return as_kind or guess.kind, guess.summary
