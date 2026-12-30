"""NIfTI 3D volume importer (`.nii`, `.nii.gz`) with class folders or a CSV of labels (lazy `nibabel`)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..cli_util import EXIT_DATA, CliError, command_line
from . import _deps
from .base import Guess, ImportResult, check_ram, parse_size, safe_walk_files, value_range_of


def _is_nifti_name(path: Path) -> bool:
    return path.name.lower().endswith((".nii", ".nii.gz"))


def _nifti_stem(path: Path) -> str:
    n = path.name
    if n.lower().endswith(".nii.gz"):
        return n[:-7]
    if n.lower().endswith(".nii"):
        return n[:-4]
    return path.stem


def _list_nifti(
    folder: Path, skipped: list[tuple[str, str]], ws: Path | None, *, recursive: bool
) -> list[Path]:
    files = safe_walk_files(folder, skipped, workspace_root=ws, recursive=recursive)
    return [p for p in files if _is_nifti_name(p)]


def sniff(path: Path) -> list[Guess]:
    """Detect NIfTI class folders, NIfTI + label CSV folder, or a single `.nii`/`.nii.gz` file."""
    if path.is_file() and _is_nifti_name(path):
        return [
            Guess(
                importer="nifti_single",
                kind="unsupported",
                confidence=0.96,
                summary=f"single NIfTI volume ({path.name})",
                command_hint="",
            )
        ]
    if not path.is_dir():
        return []
    guesses: list[Guess] = []
    csvs = [
        p for p in sorted(path.iterdir()) if p.is_file() and p.suffix.lower() in (".csv", ".tsv")
    ]
    dummy: list[tuple[str, str]] = []
    all_nii = _list_nifti(path, dummy, None, recursive=True)
    if csvs and all_nii:
        guesses.append(
            Guess(
                importer="nifti_csv",
                kind="volume",
                confidence=0.96,
                summary=f"{len(all_nii)} NIfTI volumes with label table {csvs[0].name}",
                command_hint=command_line("dlnet", "import", str(path), "--as", "volume"),
            )
        )
    subs = [p for p in sorted(path.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    class_dirs: list[tuple[str, int]] = []
    for sub in subs:
        d2: list[tuple[str, str]] = []
        cnt = len(_list_nifti(sub, d2, None, recursive=False))
        if cnt > 0:
            class_dirs.append((sub.name, cnt))
    if len(class_dirs) >= 2:
        total = sum(c for _, c in class_dirs)
        guesses.append(
            Guess(
                importer="nifti_folders",
                kind="volume",
                confidence=0.97,
                summary=f"{total} NIfTI volumes in {len(class_dirs)} class folders ({', '.join(n for n, _ in class_dirs[:5])})",
                command_hint=command_line("dlnet", "import", str(path), "--as", "volume"),
            )
        )
    return guesses


def _align_volume(vol: np.ndarray, target_dhw: tuple[int, int, int], mode: str) -> np.ndarray:
    """Resize (scipy.ndimage.zoom) or center-crop/pad a 3D or 4D volume to `target_dhw`."""
    cur = vol.shape[:3]
    if cur == target_dhw:
        return vol
    if mode == "crop":
        out_shape = (*target_dhw, *vol.shape[3:])
        out = np.zeros(out_shape, dtype=vol.dtype)
        slices_src = []
        slices_dst = []
        for s, t in zip(cur, target_dhw, strict=True):
            m = min(s, t)
            s0 = (s - m) // 2
            d0 = (t - m) // 2
            slices_src.append(slice(s0, s0 + m))
            slices_dst.append(slice(d0, d0 + m))
        out[tuple(slices_dst)] = vol[tuple(slices_src)]
        return out
    from scipy.ndimage import zoom

    factors = tuple(t / s for t, s in zip(target_dhw, cur, strict=True))
    if vol.ndim == 4:
        factors = (*factors, 1.0)
    return zoom(vol, factors, order=1).astype(np.float32, copy=False)


def _load_volumes(
    items: list[tuple[Path, str, str]],
    root: Path,
    options: dict[str, Any],
    skipped: list[tuple[str, str]],
) -> ImportResult:
    nib = _deps.require("nibabel", "nibabel", "reading NIfTI (.nii / .nii.gz) volumes")
    req_size = parse_size(options.get("size"), 3)
    mode = str(options.get("resize_mode") or "resize")
    if mode not in ("resize", "crop"):
        raise CliError(
            f"bad --resize-mode {mode!r}: choose 'resize' or 'crop'", error_id="E-OPTION-VALUE"
        )

    # Pass 1: inspect headers ONLY before allocating voxel data
    headers: list[tuple[Path, str, str, tuple[int, ...]]] = []
    for p, lbl, subj in items:
        rel = str(p.relative_to(root)) if p.is_relative_to(root) else p.name
        try:
            img = nib.load(str(p))
            shape = tuple(int(s) for s in img.header.get_data_shape())
        except Exception as e:  # noqa: BLE001
            skipped.append((rel, f"unreadable NIfTI header ({e})"))
            continue
        if len(shape) not in (3, 4) or any(s <= 0 for s in shape):
            skipped.append((rel, f"unsupported NIfTI shape {shape} (need 3D or 4D)"))
            continue
        headers.append((p, lbl, subj, shape))
    if not headers:
        raise CliError(
            f"{root}: no readable NIfTI volumes found", EXIT_DATA, error_id="E-DATA-UNUSABLE"
        )

    dhws = [h[3][:3] for h in headers]
    chs = [1 if len(h[3]) == 3 else h[3][3] for h in headers]
    choices: dict[str, Any] = {}
    if req_size is not None:
        target_dhw = (req_size[0], req_size[1], req_size[2])
        choices["size"] = f"{target_dhw[0]}x{target_dhw[1]}x{target_dhw[2]} (requested --size)"
        choices["resize_mode"] = mode
    elif len(set(dhws)) == 1:
        d0, d1, d2 = dhws[0]
        target_dhw = (d0, d1, d2)
    else:
        target_dhw = (
            int(np.median([s[0] for s in dhws])),
            int(np.median([s[1] for s in dhws])),
            int(np.median([s[2] for s in dhws])),
        )
        choices["size"] = f"{target_dhw[0]}x{target_dhw[1]}x{target_dhw[2]} (median)"
        choices["resize_mode"] = mode
    target_c = max(chs)
    check_ram(
        len(headers) * target_dhw[0] * target_dhw[1] * target_dhw[2] * target_c * 4,
        options,
        what=f"{len(headers)} NIfTI volumes of {target_dhw}",
    )

    vols: list[np.ndarray] = []
    labels: list[str] = []
    subjects: list[str] = []
    used: list[Path] = []
    warnings_list: list[str] = []
    for p, lbl, subj, _shape in headers:
        rel = str(p.relative_to(root)) if p.is_relative_to(root) else p.name
        try:
            arr = np.asarray(nib.load(str(p)).get_fdata(dtype=np.float32), dtype=np.float32)
        except Exception as e:  # noqa: BLE001
            skipped.append((rel, f"unreadable NIfTI data ({e})"))
            continue
        if not np.isfinite(arr).all():
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            warnings_list.append(f"{rel}: non-finite voxels replaced with 0.0")
        arr = _align_volume(arr, target_dhw, mode)
        if target_c > 1 and arr.ndim == 3:
            arr = np.repeat(arr[..., None], target_c, axis=3)
        elif target_c == 1 and arr.ndim == 4:
            arr = arr[..., 0]
        vols.append(arr)
        labels.append(lbl)
        subjects.append(subj)
        used.append(p)
    if not vols:
        raise CliError(f"{root}: no readable NIfTI volumes", EXIT_DATA, error_id="E-DATA-UNUSABLE")
    vol_arr = np.stack(vols, axis=0).astype(np.float32)
    y_arr = np.array(labels, dtype=str)
    subj_arr = np.array(subjects, dtype=str)
    return ImportResult(
        kind="volume",
        importer="nifti",
        output_format="npz",
        arrays={"vol": vol_arr, "y": y_arr, "subject": subj_arr},
        n_samples=len(vol_arr),
        classes=dict(sorted(Counter(labels).items())),
        shape_summary=f"{tuple(vol_arr.shape)} {vol_arr.dtype}",
        value_range=value_range_of(vol_arr),
        skipped=skipped,
        warnings=warnings_list,
        choices=choices,
        source_files=used,
    )


def read(path: Path, options: dict[str, Any], *, importer_name: str | None = None) -> ImportResult:
    """Import NIfTI volumes from class folders or a folder + CSV, or refuse a single volume cleanly."""
    if importer_name == "nifti_single" or (path.is_file() and _is_nifti_name(path)):
        raise CliError(
            f"{path.name} is a single NIfTI volume, so it cannot be split into train/validation/test. "
            "Put volumes into class folders (`scans/healthy/*.nii.gz`, `scans/lesion/*.nii.gz`) or "
            "a folder with a CSV of file names, labels and subject ids, then run `dlnet import <folder>`",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    if not path.is_dir():
        raise CliError(
            f"{path}: expected a folder of NIfTI volumes", EXIT_DATA, error_id="E-DATA-UNUSABLE"
        )
    ws = options.get("workspace_root")
    ws_path = Path(ws) if ws else None
    skipped: list[tuple[str, str]] = []

    if importer_name == "nifti_csv" or any(
        p.is_file() and p.suffix.lower() in (".csv", ".tsv") for p in path.iterdir()
    ):
        from .. import core

        csv_path = next(
            p
            for p in sorted(path.iterdir())
            if p.is_file() and p.suffix.lower() in (".csv", ".tsv")
        )
        all_nii = _list_nifti(path, skipped, ws_path, recursive=True)
        df = core.read_table(csv_path)
        by_rel = {p.relative_to(path).as_posix(): p for p in all_nii}
        by_name = {p.name: p for p in all_nii}
        by_stem = {_nifti_stem(p): p for p in all_nii}
        file_col = max(
            (str(c) for c in df.columns),
            key=lambda c: sum(
                1
                for v in df[c].dropna().astype(str).str.strip()
                if v in by_rel or v in by_name or v in by_stem
            ),
        )
        other = [str(c) for c in df.columns if str(c) != file_col]
        target_col = str(options.get("target") or other[-1])
        if target_col not in df.columns:
            raise CliError(
                f"--target {target_col!r} not in {csv_path.name}; columns: {', '.join(other)}",
                error_id="E-TARGET-UNKNOWN",
            )
        subj_col = next(
            (c for c in other if c.lower() in ("subject", "patient", "subject_id")), None
        )
        items: list[tuple[Path, str, str]] = []
        import pandas as pd

        for _, row in df.iterrows():
            key = str(row[file_col]).strip()
            val = row[target_col]
            if pd.isna(val):
                skipped.append((key, "missing label in CSV"))
                continue
            p = by_rel.get(key) or by_name.get(key) or by_stem.get(key)
            if p is None:
                skipped.append((key, "NIfTI volume not found in folder"))
                continue
            subj = str(row[subj_col]) if subj_col is not None else _nifti_stem(p)
            items.append((p, str(val), subj))
        res = _load_volumes(items, path, options, skipped)
        res.source_files.insert(0, csv_path)
        res.choices["csv"] = csv_path.name
        return res

    subs = [p for p in sorted(path.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    items = []
    for sub in subs:
        if sub.is_symlink():
            skipped.append((sub.name, "symlink folder ignored"))
            continue
        for p in _list_nifti(sub, skipped, ws_path, recursive=False):
            items.append((p, sub.name, _nifti_stem(p)))
    if len({lbl for _, lbl, _ in items}) < 2:
        raise CliError(
            f"{path}: NIfTI class folders need at least 2 class subfolders with .nii/.nii.gz files",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    return _load_volumes(items, path, options, skipped)
