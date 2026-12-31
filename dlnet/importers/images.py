"""Image dataset importers:
- class folders (`photos/cat/*.png, photos/dog/*.png`) -> image_classification
- image + mask folders (`images/`+`masks/`, `img/`+`label/`) -> image_segmentation
- images + CSV of file name and label/number -> image_classification (cls or reg)
- unlabelled folder of images -> image_reconstruction
- pairs of degraded and clean pictures, and anything `--as image_restoration`: see pictures.py
- clear refusals for a single image file (without that plugin) and COCO object-detection JSON
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

from ..cli_util import EXIT_DATA, CliError, command_line
from . import pictures
from ._png import (
    IMAGE_EXTS,
    align_image,
    harmonize_channels,
    image_header_shape,
    read_image,
)
from .base import (
    Guess,
    ImportResult,
    check_ram,
    parse_size,
    safe_walk_files,
    value_range_of,
)

_IMG_DIR_NAMES = frozenset({"images", "imgs", "img", "image", "x"})
_MASK_DIR_NAMES = frozenset({"masks", "mask", "labels", "label", "gt", "y", "annotations"})
_MASK_SUFFIXES = ("_mask", "_label", "_gt", "_seg", "-mask", "-label", "-gt", "-seg")
_SPLIT_ALIASES: dict[str, str] = {
    "train": "train",
    "training": "train",
    "tr": "train",
    "val": "val",
    "valid": "val",
    "validation": "val",
    "dev": "val",
    "test": "test",
    "testing": "test",
    "eval": "test",
}
_PLAIN_IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif"})


def _is_coco_json(path: Path) -> bool:
    if not path.is_file() or path.suffix.lower() != ".json":
        return False
    try:
        head = path.read_bytes()[:65536]
        text = head.decode("utf-8", errors="ignore")
        if '"images"' not in text or '"annotations"' not in text:
            return False
        obj = json.loads(path.read_text(encoding="utf-8"))
        return (
            isinstance(obj, dict)
            and isinstance(obj.get("images"), list)
            and isinstance(obj.get("annotations"), list)
        )
    except (OSError, ValueError):
        return False


def _find_mask_pair_dirs(root: Path) -> tuple[Path, Path] | None:
    if not root.is_dir():
        return None
    subs = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    img_dir = next((d for d in subs if d.name.lower() in _IMG_DIR_NAMES), None)
    mask_dir = next((d for d in subs if d.name.lower() in _MASK_DIR_NAMES), None)
    if img_dir is None or mask_dir is None or img_dir == mask_dir:
        return None
    return img_dir, mask_dir


def _list_images(
    folder: Path, skipped: list[tuple[str, str]], ws: Path | None, *, recursive: bool
) -> list[Path]:
    return safe_walk_files(folder, skipped, exts=IMAGE_EXTS, workspace_root=ws, recursive=recursive)


def _find_image_csv(root: Path) -> tuple[Path, list[Path]] | None:
    if not root.is_dir():
        return None
    csvs = [
        p for p in sorted(root.iterdir()) if p.is_file() and p.suffix.lower() in (".csv", ".tsv")
    ]
    if not csvs:
        return None
    dummy: list[tuple[str, str]] = []
    imgs = _list_images(root, dummy, None, recursive=True)
    if not imgs:
        return None
    return csvs[0], imgs


def _find_split_class_dirs(root: Path) -> list[tuple[str, Path, list[tuple[str, int]]]]:
    """Detect pre-split image folders such as `train/cat, train/dog, val/cat, test/cat`."""
    if not root.is_dir():
        return []
    subs = [p for p in sorted(root.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    splits: list[tuple[str, Path, list[tuple[str, int]]]] = []
    all_classes: set[str] = set()
    for sub in subs:
        if sub.name.lower() not in _SPLIT_ALIASES:
            continue
        inner = [p for p in sorted(sub.iterdir()) if p.is_dir() and not p.name.startswith(".")]
        cls_counts: list[tuple[str, int]] = []
        for cdir in inner:
            dummy: list[tuple[str, str]] = []
            cnt = len(_list_images(cdir, dummy, None, recursive=False))
            if cnt > 0:
                cls_counts.append((cdir.name, cnt))
                all_classes.add(cdir.name)
        if cls_counts:
            splits.append((sub.name, sub, cls_counts))
    if splits and len(all_classes) >= 2:
        return splits
    return []


def sniff(path: Path) -> list[Guess]:
    """Cheaply detect image layouts, single images, or COCO JSON."""
    if _is_coco_json(path):
        return [
            Guess(
                importer="coco",
                kind="unsupported",
                confidence=0.98,
                summary="COCO object-detection JSON (bounding boxes / annotations)",
                command_hint="",
            )
        ]
    if path.is_file() and path.suffix.lower() in _PLAIN_IMAGE_EXTS:
        return [
            Guess(
                importer="single_image",
                kind="unsupported",
                confidence=0.95,
                summary=f"single {path.suffix.lower()} image file",
                command_hint="",
            )
        ]
    if not path.is_dir():
        return []

    guesses: list[Guess] = pictures.sniff_pairs(path)
    pair = _find_mask_pair_dirs(path)
    if pair is not None:
        img_dir, mask_dir = pair
        d1: list[tuple[str, str]] = []
        n_im = len(_list_images(img_dir, d1, None, recursive=False))
        n_mk = len(_list_images(mask_dir, d1, None, recursive=False))
        if n_im > 0 and n_mk > 0:
            guesses.append(
                Guess(
                    importer="image_masks",
                    kind="image_segmentation",
                    confidence=0.97,
                    summary=f"paired image/mask folders ({img_dir.name}/: {n_im}, {mask_dir.name}/: {n_mk})",
                    command_hint=command_line(
                        "dlnet", "import", str(path), "--as", "image_segmentation"
                    ),
                )
            )

    csv_pair = _find_image_csv(path)
    if csv_pair is not None:
        csv_path, imgs = csv_pair
        guesses.append(
            Guess(
                importer="image_csv",
                kind="image_classification",
                confidence=0.94,
                summary=f"{len(imgs)} images with label table {csv_path.name}",
                command_hint=command_line(
                    "dlnet", "import", str(path), "--as", "image_classification"
                ),
            )
        )

    split_dirs = _find_split_class_dirs(path)
    if split_dirs:
        total = sum(cnt for _, _, clist in split_dirs for _, cnt in clist)
        split_names = [name for name, _, _ in split_dirs]
        cls_names = sorted({cname for _, _, clist in split_dirs for cname, _ in clist})
        has_test = any(_SPLIT_ALIASES.get(n.lower()) == "test" for n in split_names)
        non_test = [n for n in split_names if _SPLIT_ALIASES.get(n.lower()) != "test"]
        hint_argv = ["dlnet", "import", str(path), "--as", "image_classification"]
        if has_test and non_test:
            hint_argv += ["--only", ",".join(non_test)]
        guesses.append(
            Guess(
                importer="image_split_folders",
                kind="image_classification",
                confidence=0.97,
                summary=(
                    f"{total} images in pre-split folders ({', '.join(split_names)}; "
                    f"{len(cls_names)} classes: {', '.join(cls_names[:5])})"
                ),
                command_hint=command_line(*hint_argv),
            )
        )

    subs = [p for p in sorted(path.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    class_dirs: list[tuple[str, int]] = []
    for sub in subs:
        if pair is not None and sub in pair:
            continue
        d2: list[tuple[str, str]] = []
        cnt = len(_list_images(sub, d2, None, recursive=False))
        if cnt > 0:
            class_dirs.append((sub.name, cnt))
    if len(class_dirs) >= 2:
        total = sum(c for _, c in class_dirs)
        guesses.append(
            Guess(
                importer="image_folders",
                kind="image_classification",
                confidence=0.96,
                summary=f"{total} images in {len(class_dirs)} class folders ({', '.join(n for n, _ in class_dirs[:5])})",
                command_hint=command_line(
                    "dlnet", "import", str(path), "--as", "image_classification"
                ),
            )
        )

    d3: list[tuple[str, str]] = []
    direct = _list_images(path, d3, None, recursive=False)
    if direct and not class_dirs and csv_pair is None:
        guesses.append(
            Guess(
                importer="image_unlabelled",
                kind="image_reconstruction",
                confidence=0.88 if len(direct) >= 5 else 0.65,
                summary=f"{len(direct)} unlabelled images",
                command_hint=command_line(
                    "dlnet", "import", str(path), "--as", "image_reconstruction"
                ),
            )
        )
    return guesses


def _pick_target_shape(
    paths: list[Path], options: dict[str, Any]
) -> tuple[tuple[int, int] | None, int | None, bool, dict[str, Any]]:
    """Inspect headers to choose target (H, W) and channel count BEFORE allocating."""
    req_size = parse_size(options.get("size"), 2)
    shapes = [s for p in paths if (s := image_header_shape(p)) is not None]
    if not shapes:
        return (req_size[0], req_size[1]) if req_size else None, None, False, {}
    hws = [(h, w) for h, w, _ in shapes]
    chs = [c for _, _, c in shapes]
    unique_hw = sorted(set(hws))
    unique_c = sorted(set(chs))
    choices: dict[str, Any] = {}
    if req_size is not None:
        target_hw = (req_size[0], req_size[1])
        resized = any(hw != target_hw for hw in hws)
        choices["size"] = f"{target_hw[0]}x{target_hw[1]} (requested --size)"
    elif len(unique_hw) == 1:
        target_hw = unique_hw[0]
        resized = False
    else:
        # Median height and width, explicitly recorded
        th = int(np.median([h for h, _ in hws]))
        tw = int(np.median([w for _, w in hws]))
        target_hw = (th, tw)
        resized = True
        choices["size_mismatch"] = (
            f"{len(unique_hw)} distinct sizes found (e.g. {unique_hw[0]} to {unique_hw[-1]})"
        )
        choices["size"] = f"{th}x{tw} (median)"
    mode = str(options.get("resize_mode") or "resize")
    if mode not in ("resize", "crop"):
        raise CliError(
            f"bad --resize-mode {mode!r}: choose 'resize' or 'crop'", error_id="E-OPTION-VALUE"
        )
    if resized:
        choices["resize_mode"] = mode
    if len(unique_c) == 1:
        target_c = unique_c[0]
    else:
        target_c = 3 if any(c >= 3 for c in unique_c) else 1
        choices["channels"] = f"harmonized mixed channels {unique_c} to {target_c}"
    return target_hw, target_c, resized, choices


def _load_image_stack(
    paths: list[Path],
    root: Path,
    options: dict[str, Any],
    skipped: list[tuple[str, str]],
) -> tuple[np.ndarray, list[int], dict[str, Any], list[Path]]:
    """Load images into a single `(N, H, W[, C])` array with pre-allocation RAM check."""
    target_hw, target_c, _resized, choices = _pick_target_shape(paths, options)
    if target_hw is not None:
        est_c = target_c or 3
        check_ram(
            len(paths) * target_hw[0] * target_hw[1] * est_c * 4,
            options,
            what=f"{len(paths)} images of {target_hw[0]}x{target_hw[1]}x{est_c}",
        )
    mode = str(options.get("resize_mode") or "resize")
    loaded: list[np.ndarray] = []
    kept_idx: list[int] = []
    used_files: list[Path] = []
    exif_stats: dict[str, int] = {"rotated": 0}
    for idx, p in enumerate(paths):
        rel = str(p.relative_to(root)) if p.is_relative_to(root) else p.name
        try:
            arr = read_image(p, options=options, exif_stats=exif_stats)
        except (OSError, ValueError) as e:
            skipped.append((rel, f"unreadable image ({e})"))
            continue
        if target_hw is None:
            target_hw = (arr.shape[0], arr.shape[1])
            target_c = 1 if arr.ndim == 2 else arr.shape[2]
            check_ram(
                len(paths) * target_hw[0] * target_hw[1] * target_c * 4,
                options,
                what=f"{len(paths)} images of {target_hw[0]}x{target_hw[1]}x{target_c}",
            )
        if arr.shape[:2] != target_hw:
            arr = align_image(arr, target_hw, mode=mode)
            choices.setdefault("resize_mode", mode)
            choices.setdefault("size", f"{target_hw[0]}x{target_hw[1]}")
        assert target_c is not None
        arr = harmonize_channels(arr, target_c)
        loaded.append(arr)
        kept_idx.append(idx)
        used_files.append(p)
    if exif_stats["rotated"] > 0:
        choices["exif_orientation"] = f"applied to {exif_stats['rotated']} image(s)"
    if not loaded:
        raise CliError(
            f"no readable images found in {root} ({len(skipped)} skipped)",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    stack = np.stack(loaded, axis=0)
    return stack, kept_idx, choices, used_files


def _read_class_folders(path: Path, options: dict[str, Any], ws: Path | None) -> ImportResult:
    skipped: list[tuple[str, str]] = []
    subs = [p for p in sorted(path.iterdir()) if p.is_dir() and not p.name.startswith(".")]
    files: list[Path] = []
    labels: list[str] = []
    for sub in subs:
        if sub.is_symlink():
            skipped.append((sub.name, "symlink folder ignored"))
            continue
        imgs = _list_images(sub, skipped, ws, recursive=False)
        for im in imgs:
            files.append(im)
            labels.append(sub.name)
    if len(set(labels)) < 2:
        raise CliError(
            f"{path}: image classification folders need at least 2 class subfolders with images",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    X, kept, choices, used = _load_image_stack(files, path, options, skipped)
    y_list = [labels[i] for i in kept]
    y = np.array(y_list, dtype=str)
    counts = dict(sorted(Counter(y_list).items()))
    return ImportResult(
        kind="image_classification",
        importer="image_folders",
        output_format="npz",
        arrays={"X": X, "y": y},
        n_samples=len(X),
        classes=counts,
        shape_summary=f"{tuple(X.shape)} {X.dtype}",
        value_range=value_range_of(X),
        skipped=skipped,
        choices=choices,
        source_files=used,
    )


def _mask_to_int2d(mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 2:
        return mask.astype(np.int64)
    if mask.shape[2] == 1:
        return mask[:, :, 0].astype(np.int64)
    # RGB/RGBA mask: pack unique colours deterministically into integer class IDs
    flat = mask[:, :, :3].reshape(-1, 3)
    codes = (
        flat[:, 0].astype(np.int64) * 65536
        + flat[:, 1].astype(np.int64) * 256
        + flat[:, 2].astype(np.int64)
    )
    _, inv = np.unique(codes, return_inverse=True)
    return inv.reshape(mask.shape[:2]).astype(np.int64)


def _read_split_folders(path: Path, options: dict[str, Any], ws: Path | None) -> ImportResult:
    splits = _find_split_class_dirs(path)
    if not splits:
        raise CliError(
            f"{path}: expected pre-split image folders (train/<class>/..., val/<class>/...)",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    avail_names = [name for name, _, _ in splits]
    only_opt = options.get("only")
    if only_opt:
        wanted = [x.strip().lower() for x in str(only_opt).split(",") if x.strip()]
        selected: list[tuple[str, Path, list[tuple[str, int]]]] = []
        matched_tokens: set[str] = set()
        for name, sdir, clist in splits:
            low = name.lower()
            canon = _SPLIT_ALIASES.get(low, low)
            if low in wanted or canon in wanted:
                selected.append((name, sdir, clist))
                matched_tokens.add(low)
                matched_tokens.add(canon)
        unknown = [tok for tok in wanted if tok not in matched_tokens]
        if unknown or not selected:
            raise CliError(
                f"--only {only_opt!r}: unknown split folder(s) {', '.join(unknown or wanted)}; "
                f"available splits in {path.name}: {', '.join(avail_names)}",
                error_id="E-OPTION-VALUE",
            )
    else:
        selected = list(splits)

    skipped: list[tuple[str, str]] = []
    files: list[Path] = []
    labels: list[str] = []
    for sname, sdir, _ in selected:
        if sdir.is_symlink():
            skipped.append((sname, "symlink folder ignored"))
            continue
        for cdir in sorted(p for p in sdir.iterdir() if p.is_dir() and not p.name.startswith(".")):
            if cdir.is_symlink():
                skipped.append((f"{sname}/{cdir.name}", "symlink folder ignored"))
                continue
            for im in _list_images(cdir, skipped, ws, recursive=False):
                files.append(im)
                labels.append(cdir.name)
    if len(set(labels)) < 2:
        raise CliError(
            f"{path}: selected split(s) need at least 2 class subfolders with images",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    X, kept, choices, used = _load_image_stack(files, path, options, skipped)
    y_list = [labels[i] for i in kept]
    y = np.array(y_list, dtype=str)
    counts = dict(sorted(Counter(y_list).items()))
    sel_names = [name for name, _, _ in selected]
    choices["splits"] = (
        f"only {', '.join(sel_names)} (DLNet makes its own train/val/test split)"
        if only_opt
        else f"pooled {', '.join(sel_names)} (DLNet makes its own train/val/test split)"
    )
    warnings_list: list[str] = []
    has_test = any(_SPLIT_ALIASES.get(n.lower()) == "test" for n in sel_names)
    if has_test:
        non_test = [n for n in avail_names if _SPLIT_ALIASES.get(n.lower()) != "test"]
        rec = ",".join(non_test) if non_test else "train"
        warnings_list.append(
            f"pooled pre-split folders ({', '.join(sel_names)}); DLNet makes its own "
            f"train/val/test split from the pooled images. To keep the test folder out of search, "
            f"pass --only {rec}"
        )
    elif len(sel_names) > 1:
        warnings_list.append(
            f"pooled pre-split folders ({', '.join(sel_names)}); DLNet makes its own "
            "train/val/test split from the pooled images"
        )
    return ImportResult(
        kind="image_classification",
        importer="image_split_folders",
        output_format="npz",
        arrays={"X": X, "y": y},
        n_samples=len(X),
        classes=counts,
        shape_summary=f"{tuple(X.shape)} {X.dtype}",
        value_range=value_range_of(X),
        skipped=skipped,
        warnings=warnings_list,
        choices=choices,
        source_files=used,
    )


def _match_mask(
    stem: str, mask_by_stem: dict[str, Path], mask_by_lower: dict[str, Path]
) -> tuple[Path | None, str | None]:
    exact = mask_by_stem.get(stem)
    if exact is not None:
        return exact, None
    low = stem.lower()
    for suf in _MASK_SUFFIXES:
        cand = mask_by_lower.get(low + suf)
        if cand is not None:
            return cand, suf
    return None, None


def _read_image_masks(path: Path, options: dict[str, Any], ws: Path | None) -> ImportResult:
    pair = _find_mask_pair_dirs(path)
    if pair is None:
        raise CliError(
            f"{path}: expected paired folders images/ + masks/ (or img/ + label/)",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    img_dir, mask_dir = pair
    skipped: list[tuple[str, str]] = []
    imgs = _list_images(img_dir, skipped, ws, recursive=False)
    masks = _list_images(mask_dir, skipped, ws, recursive=False)
    mask_by_stem = {m.stem: m for m in masks}
    mask_by_lower = {m.stem.lower(): m for m in masks}
    paired_imgs: list[Path] = []
    paired_masks: list[Path] = []
    matched_masks: set[Path] = set()
    used_suffixes: set[str] = set()
    for im in imgs:
        m, suf = _match_mask(im.stem, mask_by_stem, mask_by_lower)
        if m is None:
            skipped.append(
                (
                    f"{img_dir.name}/{im.name}",
                    "no matching mask (same stem or _mask/_label/_gt/_seg)",
                )
            )
            continue
        paired_imgs.append(im)
        paired_masks.append(m)
        matched_masks.add(m)
        if suf is not None:
            used_suffixes.add(suf)
    for m in masks:
        if m not in matched_masks:
            skipped.append((f"{mask_dir.name}/{m.name}", "no matching image with same stem"))
    if not paired_imgs:
        raise CliError(
            f"{path}: no images in {img_dir.name}/ matched a mask in {mask_dir.name}/ by file stem "
            "or _mask/_label/_gt/_seg suffix",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    X_all, kept, choices, used_imgs = _load_image_stack(paired_imgs, path, options, skipped)
    if used_suffixes:
        choices["mask_matching"] = f"matched by suffix ({', '.join(sorted(used_suffixes))})"
    th, tw = int(X_all.shape[1]), int(X_all.shape[2])
    mode = str(options.get("resize_mode") or "resize")
    final_x: list[np.ndarray] = []
    final_y: list[np.ndarray] = []
    used_files: list[Path] = []
    for out_i, orig_i in enumerate(kept):
        mp = paired_masks[orig_i]
        rel = f"{mask_dir.name}/{mp.name}"
        try:
            m_arr = _mask_to_int2d(read_image(mp, options=options))
        except (OSError, ValueError) as e:
            skipped.append((rel, f"unreadable mask ({e})"))
            continue
        if m_arr.shape != (th, tw):
            m_arr = align_image(m_arr, (th, tw), mode=mode, is_mask=True)
            choices.setdefault("mask_align", f"aligned masks to {th}x{tw} ({mode}, nearest)")
        final_x.append(X_all[out_i])
        final_y.append(m_arr)
        used_files.extend([used_imgs[out_i], mp])
    if not final_x:
        raise CliError(
            f"{path}: no readable image+mask pairs found", EXIT_DATA, error_id="E-DATA-UNUSABLE"
        )
    X = np.stack(final_x, axis=0)
    y = np.stack(final_y, axis=0)
    valid_vals = set(np.unique(y[y >= 0]).tolist())
    if valid_vals == {0, 255}:
        y = np.where(y == 255, 1, y).astype(np.int64)
        choices["mask_values"] = "normalized binary 0/255 masks to 0/1"
    vals, cnts = np.unique(y[y >= 0], return_counts=True)
    classes = {f"class_{int(v)}": int(c) for v, c in zip(vals, cnts, strict=True)}
    return ImportResult(
        kind="image_segmentation",
        importer="image_masks",
        output_format="npz",
        arrays={"X": X, "y": y},
        n_samples=len(X),
        classes=classes,
        shape_summary=f"X {tuple(X.shape)} {X.dtype}, y {tuple(y.shape)} {y.dtype}",
        value_range=value_range_of(X),
        skipped=skipped,
        choices=choices,
        source_files=used_files,
    )


def _read_unlabelled(path: Path, options: dict[str, Any], ws: Path | None) -> ImportResult:
    skipped: list[tuple[str, str]] = []
    imgs = _list_images(path, skipped, ws, recursive=False)
    X, _kept, choices, used = _load_image_stack(imgs, path, options, skipped)
    return ImportResult(
        kind="image_reconstruction",
        importer="image_unlabelled",
        output_format="npz",
        arrays={"X": X},
        n_samples=len(X),
        shape_summary=f"{tuple(X.shape)} {X.dtype}",
        value_range=value_range_of(X),
        skipped=skipped,
        choices=choices,
        source_files=used,
    )


def _read_image_csv(path: Path, options: dict[str, Any], ws: Path | None) -> ImportResult:
    from .. import core

    csv_pair = _find_image_csv(path)
    if csv_pair is None:
        raise CliError(
            f"{path}: expected images and a CSV table of file names and labels",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    csv_path, all_imgs = csv_pair
    df = core.read_table(csv_path)
    if df.shape[1] < 2:
        raise CliError(
            f"{csv_path.name}: need at least two columns (image file name and label/number)",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    by_rel = {im.relative_to(path).as_posix(): im for im in all_imgs}
    by_name = {im.name: im for im in all_imgs}
    by_stem = {im.stem: im for im in all_imgs}

    # Find which column names the image files
    file_col = None
    best_hits = 0
    for col in df.columns:
        vals = df[col].dropna().astype(str).str.strip()
        hits = sum(
            1
            for v in vals
            if v in by_rel or v in by_name or Path(v).name in by_name or v in by_stem
        )
        if hits > best_hits:
            best_hits = hits
            file_col = str(col)
    if file_col is None or best_hits == 0:
        raise CliError(
            f"{csv_path.name}: no column matches image file names in {path}",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    other_cols = [str(c) for c in df.columns if str(c) != file_col]
    target_col = str(options.get("target") or other_cols[-1])
    if target_col not in df.columns:
        raise CliError(
            f"--target {target_col!r} not in {csv_path.name}; columns: {', '.join(other_cols)}",
            error_id="E-TARGET-UNKNOWN",
        )
    skipped: list[tuple[str, str]] = []
    # Re-walk with workspace/symlink guard so symlinks outside folder are recorded and never read
    safe_set = set(_list_images(path, skipped, ws, recursive=True))
    matched_paths: list[Path] = []
    raw_targets: list[Any] = []
    import pandas as pd

    for _, row in df.iterrows():
        key = str(row[file_col]).strip()
        val = row[target_col]
        if pd.isna(val):
            skipped.append((key, "missing label in CSV"))
            continue
        im = by_rel.get(key) or by_name.get(key) or by_name.get(Path(key).name) or by_stem.get(key)
        if im is None or im not in safe_set:
            skipped.append((key, "image file not found in folder"))
            continue
        matched_paths.append(im)
        raw_targets.append(val)
    if not matched_paths:
        raise CliError(
            f"{csv_path.name}: no rows matched readable images in {path}",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    X, kept, choices, used = _load_image_stack(matched_paths, path, options, skipped)
    kept_y = [raw_targets[i] for i in kept]
    choices["csv"] = csv_path.name
    choices["file_column"] = file_col
    choices["target_column"] = target_col
    # Determine numeric regression vs categorical labels
    y: np.ndarray | None = None
    classes: dict[str, int] | None = None
    if pd.api.types.is_numeric_dtype(df[target_col]):
        num = np.array([float(v) for v in kept_y], dtype=np.float32)
        if np.all(np.isfinite(num)):
            if np.allclose(num, np.round(num)) and len(np.unique(num)) <= 20:
                y = np.round(num).astype(np.int64)
                classes = {
                    str(int(k)): int(c)
                    for k, c in zip(*np.unique(y, return_counts=True), strict=True)
                }
            else:
                y = num
    if y is None:
        y = np.array([str(v) for v in kept_y], dtype=str)
        classes = dict(sorted(Counter(y.tolist()).items()))
    return ImportResult(
        kind="image_classification",
        importer="image_csv",
        output_format="npz",
        arrays={"X": X, "y": y},
        n_samples=len(X),
        classes=classes,
        shape_summary=f"{tuple(X.shape)} {X.dtype}",
        value_range=value_range_of(X),
        skipped=skipped,
        choices=choices,
        source_files=[csv_path, *used],
    )


def read(path: Path, options: dict[str, Any], *, importer_name: str | None = None) -> ImportResult:
    """Read one of the image dataset layouts, or refuse single image / COCO clearly."""
    ws = options.get("workspace_root")
    ws_path = Path(ws) if ws else None
    if importer_name == "coco" or _is_coco_json(path):
        raise CliError(
            f"{path.name} is a COCO object-detection annotation file (bounding boxes): "
            "object detection is outside DLNet's scope. For pixel segmentation, save masks as "
            "paired images/ + masks/ folders and run `dlnet import <folder> --as image_segmentation`",
            EXIT_DATA,
            error_id="E-DATA-TYPE",
        )
    if options.get("as_kind") == "image_restoration" or importer_name == "image_pairs":
        return pictures.read(path, options, importer_name)
    if importer_name == "single_image" or (
        path.is_file() and path.suffix.lower() in _PLAIN_IMAGE_EXTS
    ):
        raise CliError(
            f"{path.name} is a single image, so it cannot be split into train/validation/test samples. "
            "To learn to remove noise or blur, or to enlarge it, its regions are enough: "
            + command_line(
                "dlnet", "design", "--data", str(path), *pictures.PLUGIN, "--task", "denoising"
            )
            + ". For anything else put images into class folders (`photos/cat/*.png`, `photos/dog/*.png`) or "
            "paired `images/` + `masks/` folders, then run `dlnet import <folder>`",
            EXIT_DATA,
            error_id="E-DATA-UNUSABLE",
        )
    if importer_name == "image_split_folders":
        return _read_split_folders(path, options, ws_path)
    if importer_name == "image_masks":
        return _read_image_masks(path, options, ws_path)
    if importer_name == "image_csv":
        return _read_image_csv(path, options, ws_path)
    if importer_name == "image_unlabelled":
        return _read_unlabelled(path, options, ws_path)
    return _read_class_folders(path, options, ws_path)
