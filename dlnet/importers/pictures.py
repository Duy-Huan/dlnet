"""Pictures for image restoration (`--plugin image_restoration`): a folder of photos, one picture, or two
folders of real pairs (`noisy/` + `clean/`).

The pixels are the truth of every score, so a picture is never resampled here: pictures of different sizes
are cut to one size, and the notes of the import say how. 8 and 16 bit stay as they are.

What is written: `X` (N, H, W, C), or `noisy` and `clean`; when a picture gives several pieces, `photo` names
the picture of every piece, and the pieces of one picture stay in one part of the split."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ..cli_util import EXIT_DATA, CliError, command_line
from . import _deps
from ._png import IMAGE_EXTS, image_header_shape, png_ihdr, read_png
from .base import Guess, ImportResult, check_ram, parse_size, safe_walk_files, value_range_of

# folder of the degraded pictures -> the names their clean partners go by (compared in lower case)
PAIR_FOLDERS = {
    "noisy": ("clean", "gt", "target"),
    "input": ("target", "gt", "clean"),
    "blur": ("sharp", "gt", "clean"),
    "blurry": ("sharp", "gt", "clean"),
    "blurred": ("sharp", "gt", "clean"),
    "lq": ("gt", "hq"),
    "low": ("high",),  # also the names of two classes: see `_same_scenes`
}
MAX_VALUES = 200_000_000  # numbers in all pictures together; more: the middle of every picture
MIN_SIDE = 96  # a picture is not cut below this side to save memory; then fewer pictures are taken
BY_PICTURE = (
    5  # from this many pictures on whole pictures are split (restoration_data.SPLIT_BY_IMAGE)
)
TIFF = (".tif", ".tiff")
PLUGIN = ["--plugin", "image_restoration"]


# ------------------------------------------------------------------------------ one picture


def _of_tiff(path: Path, options: dict[str, Any]) -> np.ndarray:
    import tifffile

    with tifffile.TiffFile(path) as tf:
        series = tf.series[0]
        check_ram(int(np.prod(series.shape)) * series.dtype.itemsize, options, f"image {path.name}")
        a = series.asarray()
    if a.ndim == 2:
        return a[..., None]
    if a.ndim != 3:
        raise ValueError(f"a picture has 2 or 3 axes, this one has {a.ndim} axes")
    first_is_least = a.shape[0] <= min(a.shape[1:]) and a.shape[0] != a.shape[2]
    return np.moveaxis(a, 0, 2) if first_is_least else a


def _of_pillow(path: Path, options: dict[str, Any], seen: Counter) -> np.ndarray:
    pil = _deps.require("PIL.Image", "Pillow", f"reading {path.suffix} files")
    from PIL import ImageOps

    with pil.open(path) as im:
        check_ram(im.width * im.height * len(im.getbands()) * 4, options, f"image {path.name}")
        if im.getexif().get(274, 1) != 1:
            im = ImageOps.exif_transpose(im)  # as every viewer shows it: 90 degree turns only
            seen["rotated"] += 1
        if im.mode == "1":
            im = im.convert("L")
        elif im.mode not in ("L", "LA", "RGB", "RGBA", "F") and not im.mode.startswith("I"):
            im = im.convert("RGBA" if "transparency" in im.info else "RGB")  # palette, CMYK, ...
        a = np.asarray(im)
    if a.dtype == np.int32 and a.min() >= 0 and a.max() < 65536:  # how Pillow gives 16-bit grey
        a = a.astype(np.uint16)
    return a


def read_picture(path: Path, options: dict[str, Any], seen: Counter) -> np.ndarray:
    """(H, W, C) of one picture in its own depth, without its transparency. `seen` counts what was done."""
    if path.suffix.lower() in TIFF and _deps.has("tifffile"):
        return _of_tiff(path, options)
    head = png_ihdr(path) if path.suffix.lower() == ".png" else None
    deep = head is not None and head[2] == 16  # Pillow makes 8 bit of 16-bit colours
    if head and head[4] == 0 and head[3] != 3 and (deep or not _deps.has("PIL")):
        a = read_png(path, options=options, deep=True)
    else:
        a = _of_pillow(path, options, seen)
    a = a[..., None] if a.ndim == 2 else a
    if a.shape[2] in (2, 4):
        seen["alpha"] += 1
        a = a[..., :-1]
    return a


class _Reader:
    """Reads the pictures of one import, one after the other, and keeps the reasons of those left out."""

    def __init__(self, root: Path, options: dict[str, Any], skipped: list[tuple[str, str]]):
        self.root, self.options, self.skipped = root, options, skipped
        self.seen: Counter = Counter()

    def name(self, path: Path) -> str:
        return path.relative_to(self.root).as_posix() if path != self.root else path.name

    def _tried(self, path: Path, work):
        try:
            return work()
        except CliError:  # too large, or a reader is not installed: true for the next one as well
            raise
        except Exception as e:  # noqa: BLE001 - what a broken file raises depends on its format
            self.skipped.append((self.name(path), f"unreadable picture ({e})"))
            return None

    def size(self, path: Path) -> tuple[int, int] | None:
        """(height, width), from the header alone where that is possible."""

        def look():
            by_header = path.suffix.lower() not in TIFF and image_header_shape(path)
            return tuple((by_header or read_picture(path, self.options, Counter()).shape)[:2])

        return self._tried(path, look)

    def pixels(self, path: Path) -> np.ndarray | None:
        return self._tried(path, lambda: read_picture(path, self.options, self.seen))


# -------------------------------------------------------------------------------- one size


def _window(sizes: list[tuple[int, int]], asked: str | None) -> tuple[int, int]:
    """The (height, width) every picture is cut to: `--size`, else the smallest height and the smallest
    width, where pictures under half the usual size (a thumbnail) do not count."""
    if asked:
        h, w = parse_size(asked, 2)  # type: ignore[misc]
        return h, w
    sides = []
    for side in zip(*sizes, strict=True):
        usual = float(np.median(side))
        sides.append(min(v for v in side if 2 * v >= usual))
    return sides[0], sides[1]


def _starts(size: tuple[int, int], window: tuple[int, int], one: bool) -> list[tuple[int, int]]:
    """The upper left corners of the pieces of a picture: a centred grid, or the middle alone."""
    n = [1 if one else s // v for s, v in zip(size, window, strict=True)]
    first = [(s - k * v) // 2 for s, v, k in zip(size, window, n, strict=True)]
    return [(first[0] + r * window[0], first[1] + c * window[1]) for r in range(n[0]) for c in range(n[1])]  # fmt: skip


def _plan(sizes: list[tuple[int, int]], asked: str | None, layers: int):
    """(window, one piece per picture?, too much for the memory?). `layers`: the numbers per pixel."""
    window = _window(sizes, asked)
    fits = [s for s in sizes if s[0] >= window[0] and s[1] >= window[1]]
    one = bool(asked) or len(fits) < BY_PICTURE
    pieces = sum(len(_starts(s, window, one)) for s in fits)
    if pieces * window[0] * window[1] * layers <= MAX_VALUES:
        return window, one, False
    share = math.sqrt(min(1.0, MAX_VALUES / (max(len(fits), 1) * window[0] * window[1] * layers)))
    smaller = [max(int(v * share) // 8 * 8, min(v, MIN_SIDE)) if share < 1 else v for v in window]
    return (smaller[0], smaller[1]), True, True


def _cut_note(sizes, window, one, memory, used, taken, asked) -> str | None:
    """What was done to the pictures, and how much of them is used."""
    total = sum(h * w for h, w in sizes)
    if used == total:
        return None
    h, w = window
    text = lambda s: f"{s[0]} x {s[1]}"
    many = sorted(set(sizes))
    why = f"The pictures have {len(many)} sizes, from {text(many[0])} to {text(many[-1])} pixels. " if len(many) > 1 else ""  # fmt: skip
    how = f"Only the middle {h} x {w} pixels of every picture are used" if one else f"Every picture is cut into pieces of {h} x {w} pixels"  # fmt: skip
    if taken < len(sizes) and memory:
        how += f", and {taken} of {len(sizes)} pictures"
    because = " (--size)" if asked else ", to fit into memory (`dlnet import --size HxW` sets another size)" if memory else ""  # fmt: skip
    return f"{why}{how}{because}; nothing is resampled. {100 * used / total:.0f} % of all pixels are used."


def _one_kind(
    parts: list[np.ndarray], names: list[str], choices: dict[str, Any]
) -> list[np.ndarray]:
    """The pieces with one number of channels and one depth."""
    channels = sorted({a.shape[2] for a in parts})
    if len(channels) > 1:
        if channels[-1] > 4:
            odd = next(n for a, n in zip(parts, names, strict=True) if a.shape[2] == channels[-1])
            raise CliError(
                f"the pictures have {channels} channels ({odd}: {channels[-1]}): put pictures of one kind "
                "into one folder", EXIT_DATA, error_id="E-DATA-UNUSABLE",
            )  # fmt: skip
        choices["channels"] = "grey pictures stand in colour (three equal channels)"
        parts = [np.repeat(a, 3, 2) if a.shape[2] == 1 else a[..., :3] for a in parts]
    kinds = {a.dtype for a in parts}
    if kinds == {np.dtype(np.uint8), np.dtype(np.uint16)}:
        choices["depth"] = "8-bit pictures were brought to the 16-bit scale (x 257)"
        return [a if a.dtype == np.uint16 else a.astype(np.uint16) * 257 for a in parts]
    if len(kinds) > 1:
        odd = next(
            n for a, n in zip(parts, names, strict=True) if a.dtype not in (np.uint8, np.uint16)
        )
        raise CliError(
            f"{odd} holds real numbers and other pictures whole ones, so their scales cannot be compared: "
            "put pictures of one kind into one folder", EXIT_DATA, error_id="E-DATA-UNUSABLE",
        )  # fmt: skip
    return parts


def _stack(rows: Sequence[tuple[Path, ...]], reader: _Reader) -> tuple[list[np.ndarray], np.ndarray | None, dict, list[str], list[Path]]:  # fmt: skip
    """The pictures of `rows` (one path, or the degraded and the clean one) cut to one size at the same
    places: (one array per column, the picture of every piece or None, choices, notes, files used)."""
    looked = [(row, reader.size(row[-1])) for row in rows]
    known = [(row, size) for row, size in looked if size]
    if not known:
        reasons = "; ".join(f"{n}: {why}" for n, why in reader.skipped[:3])
        raise CliError(f"{reader.root}: no readable picture ({reasons or 'the folder holds none'})",
                       EXIT_DATA, error_id="E-DATA-UNUSABLE")  # fmt: skip
    sizes = [s for _, s in known]
    asked = reader.options.get("size")
    window, one, memory = _plan(sizes, asked, 3 * len(rows[0]))
    fits = [(row, s) for row, s in known if s[0] >= window[0] and s[1] >= window[1]]
    for row, s in known:
        if (row, s) not in fits:
            reader.skipped.append((reader.name(row[-1]), f"smaller ({s[0]} x {s[1]}) than the common {window[0]} x {window[1]} pixels"))  # fmt: skip
    if not fits:
        raise CliError(f"no picture is as large as --size {asked}: the largest is {max(sizes)[0]} x {max(sizes)[1]}",
                       error_id="E-OPTION-VALUE")  # fmt: skip
    most = max(MAX_VALUES // (window[0] * window[1] * 3 * len(rows[0])), 1)
    if memory and len(fits) > most:
        fits = [fits[int(i)] for i in np.linspace(0, len(fits) - 1, most).round()]
    pieces = sum(len(_starts(s, window, one)) for _, s in fits)
    check_ram(pieces * window[0] * window[1] * 3 * len(rows[0]), reader.options, f"{pieces} pieces of pictures")  # fmt: skip
    columns: list[list[np.ndarray]] = [[] for _ in rows[0]]
    photo: list[int] = []
    names: list[str] = []
    files: list[Path] = []
    used = taken = 0
    for row, size in fits:
        read = [reader.pixels(p) for p in row]
        whole = [a for a in read if a is not None]
        if len(whole) < len(row):
            continue
        _same_size(row, whole, reader)
        for r, c in _starts(size, window, one):
            for col, a in zip(columns, whole, strict=True):
                col.append(a[r : r + window[0], c : c + window[1]].copy())
            photo.append(taken)
            names.append(reader.name(row[-1]))
            used += window[0] * window[1]
        files += row
        taken += 1
    if not taken:
        return _stack([], reader)
    choices: dict[str, Any] = {}
    # one kind for the degraded and the clean pictures together
    flat = _one_kind([a for col in columns for a in col], names * len(columns), choices)
    stacks = [np.stack(flat[k * len(photo) : (k + 1) * len(photo)]) for k in range(len(columns))]
    if reader.seen["alpha"]:
        choices["alpha"] = f"the transparency of {reader.seen['alpha']} picture(s) is left out"
    if reader.seen["rotated"]:
        choices["exif_orientation"] = f"applied to {reader.seen['rotated']} image(s)"
    notes = [_cut_note(sizes, window, one, memory, used, taken, asked), _jpeg_note(files[len(rows[0]) - 1 :: len(rows[0])])]  # fmt: skip
    groups = np.array(photo) if len(photo) > taken else None
    return stacks, groups, choices, [n for n in notes if n], files


def _jpeg_note(files: list[Path]) -> str | None:
    n = sum(f.suffix.lower() in (".jpg", ".jpeg") for f in files)
    if not n:
        return None
    return (f"{n} of {len(files)} pictures are JPEG files: the artefacts of the compression are part of the \"clean\" "
            "pictures, so a network learns to keep them (PNG or TIFF files from the camera have none).")  # fmt: skip


def _same_size(row: tuple[Path, ...], whole: list[np.ndarray], reader: _Reader) -> None:
    a, b = whole[0].shape, whole[-1].shape
    if a[:2] == b[:2]:
        return
    clean = command_line("dlnet", "design", "--data", str(row[-1].parent), *PLUGIN, "--task",
                         "super_resolution", "--scale", "2")  # fmt: skip
    raise CliError(
        f"{reader.name(row[0])} is {a[0]} x {a[1]} pixels and {reader.name(row[-1])} {b[0]} x {b[1]}: real pairs have "
        f"the same size. For super-resolution give the clean pictures alone, their small version is simulated: {clean}",
        EXIT_DATA, error_id="E-DATA-UNUSABLE",
    )  # fmt: skip


# ------------------------------------------------------------------------------ real pairs


def _pictures(folder: Path, skipped: list, ws: Path | None = None, recursive=False) -> list[Path]:
    return safe_walk_files(folder, skipped, exts=IMAGE_EXTS, workspace_root=ws, recursive=recursive)


def _same_scenes(bad: Path, good: Path) -> bool:
    """`low` and `high` can be dark and bright photos of the same scenes, or two classes. Pairs have exactly
    the same names and show the same: the first three correlate."""
    a, b = ({f.stem: f for f in _pictures(d, [])} for d in (bad, good))
    if a.keys() != b.keys():
        return False
    for name in sorted(a)[:3]:
        try:
            x, y = (read_picture(d[name], {}, Counter()).mean(2) for d in (a, b))
        except Exception:  # noqa: BLE001 - a broken file says nothing for pairs
            return False
        if x.shape != y.shape or not np.corrcoef(x.ravel(), y.ravel())[0, 1] > 0.5:
            return False
    return True


def pair_folders(root: Path) -> tuple[Path, Path] | None:
    """The folders (degraded, clean) of `root`, or None."""
    subs = {p.name.lower(): p for p in sorted(root.iterdir()) if p.is_dir() and _pictures(p, [])}
    for bad, partners in PAIR_FOLDERS.items():
        good = next((g for g in partners if g in subs), None)
        if bad in subs and good:
            if bad == "low" and (len(subs) > 2 or not _same_scenes(subs[bad], subs[good])):
                continue
            return subs[bad], subs[good]
    return None


def sniff_pairs(root: Path) -> list[Guess]:
    found = pair_folders(root)
    if found is None:
        return []
    bad, good = found
    n = [len(_pictures(d, [])) for d in found]
    return [Guess("image_pairs", "image_restoration", 0.98,
                  f"real pairs of pictures ({bad.name}/: {n[0]} degraded, {good.name}/: {n[1]} clean)",
                  command_hint=command_line("dlnet", "import", str(root), "--as", "image_restoration"))]  # fmt: skip


def _read_pairs(root: Path, folders: tuple[Path, Path], reader: _Reader, ws: Path | None) -> ImportResult:  # fmt: skip
    bad, good = ({f.stem: f for f in _pictures(d, reader.skipped, ws)} for d in folders)
    rows = [(bad[k], good[k]) for k in sorted(good) if k in bad]
    alone = []
    for mine, other, d in ((good, bad, folders[0]), (bad, good, folders[1])):
        for k in sorted(mine.keys() - other.keys()):
            alone.append(f"{reader.name(mine[k])} (missing in {d.name}/)")
            reader.skipped.append((reader.name(mine[k]), f"no picture of this name in {d.name}/"))
    if not rows:
        raise CliError(
            f"{root}: a picture in {folders[0].name}/ and its clean partner in {folders[1].name}/ need the same file "
            f"name, and no two do; for example {', '.join(alone[:2])}", EXIT_DATA, error_id="E-DATA-UNUSABLE",
        )  # fmt: skip
    (noisy, clean), photo, choices, notes, files = _stack(rows, reader)
    if alone:
        more = f" and {len(alone) - 5} more" if len(alone) > 5 else ""
        notes.append(
            f"{len(alone)} picture(s) have no partner and are left out: {', '.join(alone[:5])}{more}."
        )
    choices["pairs"] = (
        f"{folders[0].name}/ is the degraded picture, {folders[1].name}/ the clean one"
    )
    return _result({"noisy": noisy, "clean": clean}, photo, choices, notes, files, len(files) // 2, "image_pairs", reader)  # fmt: skip


# ----------------------------------------------------------------------------------- entry


def _result(arrays, photo, choices, notes, files, count, importer, reader) -> ImportResult:
    main = arrays.get("clean", arrays.get("X"))
    if photo is not None:
        arrays["photo"] = photo
        choices["photo"] = "the array `photo` names the picture of every piece; pieces of one picture stay together"  # fmt: skip
    return ImportResult(
        kind="image_restoration", importer=importer, output_format="npz", arrays=arrays, n_samples=count,
        shape_summary=f"{tuple(main.shape)} {main.dtype}", value_range=value_range_of(main),
        skipped=reader.skipped, warnings=notes, choices=choices, source_files=files,
        extra_meta={"real_pairs": "noisy" in arrays},
    )  # fmt: skip


def read(path: Path, options: dict[str, Any], importer_name: str | None = None) -> ImportResult:
    """The pictures of `path` as `X`, or the pairs of two folders as `noisy` and `clean`."""
    ws = Path(options["workspace_root"]) if options.get("workspace_root") else None
    reader = _Reader(path, options, [])
    if path.is_file():
        (X,), photo, choices, notes, files = _stack([(path,)], reader)
        return _result({"X": X}, photo, choices, notes, files, 1, "single_image", reader)
    folders = pair_folders(path)
    if folders:
        return _read_pairs(path, folders, reader, ws)
    from .images import _find_mask_pair_dirs

    masks = _find_mask_pair_dirs(path)
    found = _pictures(masks[0] if masks else path, reader.skipped, ws, recursive=True)
    (X,), photo, choices, notes, files = _stack([(p,) for p in found], reader)
    if len({p.parent for p in files}) > 1:
        notes.append("The pictures of all subfolders were taken together; the names of the folders are not used.")  # fmt: skip
    return _result({"X": X}, photo, choices, notes, files, len(files), importer_name or "image_unlabelled", reader)  # fmt: skip


def scene(a: np.ndarray, raw: np.dtype) -> np.ndarray:
    """What a cube reader found, (H, W), (H, W, B) or (N, H, W, C), as images (N, H, W, C). Whole numbers of 8
    and 16 bit stay what they are, because their scale is known."""
    a = a.astype(
        raw if raw in (np.uint8, np.uint16) and np.isfinite(a).all() else np.float32, copy=False
    )
    return a[None, ..., None] if a.ndim == 2 else a[None] if a.ndim == 3 else a
