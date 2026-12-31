"""The pictures of a run: what every network made of the test region, kept to be looked at later.

This file is copied verbatim into every exported package, next to core.py: a tracked training keeps its
picture with it (`of_training`), and `dlnet design` keeps those of the Top-K and of the classical methods
(dlnet/view.py). numpy only, plus the data module of the package for the input picture.

A folder `view/` holds one .npz per picture and `view.json`, which is written last: a folder without it is
no view. Two kinds:

cube     restored images: `values` (n, C, h, w) float16, the scored blocks in the scale of the network
         (0 to 1, back to the units of the file with `lo` and `hi`); `blocks` says where each one lies
classes  the predicted class of every test pixel of a scene, with its place (`at`: row, column)

At most `limit()` MB: a larger test region is cut to whole blocks of its middle, with all its bands."""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import json
import math
import os
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FORMAT = 1
DOC = "view.json"
LIMIT_MB = 25.0
PICTURES = (
    8  # truth, three networks and four classical methods share the limit; more get smaller shares
)
PACKED = 0.8  # size of deflated float16 images against the raw ones (measured on PaviaU: 0.77)
FEW_IMAGES, SMALL = 4, 64 * 64  # several scenes: a few images of at least so many pixels
LARGEST = 65000.0  # float16 ends at 65504


def limit() -> float:
    """MB of pictures a run or a training keeps (DLNET_VIEW_MB); 0 keeps none."""
    try:
        mb = float(os.environ.get("DLNET_VIEW_MB") or LIMIT_MB)
    except ValueError:
        return LIMIT_MB
    return mb if mb >= 0 else LIMIT_MB


def digest(truth: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(truth).tobytes()).hexdigest()[:16]


def of(data: dict, mb: float, pictures: int = PICTURES):
    """What is kept of the test part of `data`, or None: another kind of data, or `mb` is 0."""
    if mb <= 0:
        return None
    if data["task"] in ("super_resolution", "restoration") and "te" in (data.get("tile_at") or {}):
        return Cubes(data, mb, pictures)
    scene = "cube_shape" in (data.get("info") or {})
    if data["task"] == "classification" and scene and (data.get("split") or {}).get("unit") == "pixel":  # fmt: skip
        return Classes(data)
    return None


def _module(name: str):
    """A file next to this one, in DLNet and in a package."""
    return importlib.import_module(f"{__package__ or ''}.{name}".lstrip("."))


# ------------------------------------------------------------------------------ which blocks


def _window(cells: np.ndarray, most: int, size) -> tuple[int, int, int, int]:
    """(row, column, rows, columns) of the window in the middle of the grid `cells` (True = a scored block)
    that has the most blocks, at most `most`; the squarest of equals. There is always one: the narrowest window
    with a block gets its rows, and with them its blocks, one by one."""
    rows, cols = cells.shape
    if cells.sum() <= most:
        return 0, 0, rows, cols
    total = np.pad(cells.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, found = (0, 0.0), (0, 0, rows, cols)
    for a in range(1, rows + 1):
        for b in range(1, cols + 1):
            r, c = (rows - a) // 2, (cols - b) // 2
            n = int(total[r + a, c + b] - total[r, c + b] - total[r + a, c] + total[r, c])
            rank = (n, -float(abs(a * size[0] - b * size[1])))
            if 0 < n <= most and (best[0] == 0 or rank > best):
                best, found = rank, (r, c, a, b)
    return found


def _choose(at: np.ndarray, size, budget: int) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:  # fmt: skip
    """(the numbers of the kept blocks of each kept scene, the part (row, col, height, width) of a block):
    at most `budget` pixels in all. A few scenes, spread over all of them, rather than a stamp of each."""
    scenes, (h, w) = np.unique(at[:, 0]), size
    area = len(at) * h * w // len(scenes)
    count = min(max(budget // area, min(len(scenes), FEW_IMAGES, budget // SMALL), 1), len(scenes))
    some = scenes[np.unique(np.linspace(0, len(scenes) - 1, count).round().astype(int))]
    each = budget // len(some)
    kept = []
    for s in some:
        rows = np.flatnonzero(at[:, 0] == s)
        cell = (at[rows, 1:] - at[rows, 1:].min(0)) // [h, w]
        grid = np.zeros(cell.max(0) + 1, dtype=bool)
        grid[tuple(cell.T)] = True
        r, c, a, b = _window(grid, max(each // (h * w), 1), size)
        inside = ((cell >= [r, c]) & (cell < [r + a, c + b])).all(1)
        kept.append(rows[inside])
    share = min(math.sqrt(each / (h * w)), 1.0) if h * w > each else 1.0
    part = (max(int(h * share), 1), max(int(w * share), 1))
    return kept, ((h - part[0]) // 2, (w - part[1]) // 2, *part)


# ------------------------------------------------------------------------------ the two kinds


class _View:
    """`truth()`, `keep(prediction)`, `row(...)` and `write(folder, rows)`."""

    kind = ""

    def __init__(self, data: dict):
        self.y, self.cut = np.asarray(data["y_raw"]["te"]), False
        self.digest = digest(self.y)
        self.names = data.get("class_names")
        self.references: list[
            dict
        ] = []  # `dlnet design` puts the pictures of the classical methods here
        self.unit = str((data.get("split") or {}).get("unit") or "")
        self.task = str((data.get("info") or {}).get("task") or data["task"])

    def keep(self, pred) -> np.ndarray:
        """The kept part of a prediction for the whole test part."""
        raise NotImplementedError  # pragma: no cover - both kinds have their own

    def about(self) -> dict:
        """What view.json says beyond the pictures."""
        raise NotImplementedError  # pragma: no cover - both kinds have their own

    def images_of(self, values: np.ndarray, scores: dict) -> list[dict]:
        """The scores of every kept image, from the kept numbers."""
        return []

    def tag(self) -> str:
        """Which part is kept, in short: the name of a picture in the cache of runs."""
        text = json.dumps([self.kind, self.digest, self.about()], default=str)
        return hashlib.sha256(text.encode()).hexdigest()[:12]

    def truth(self) -> dict:
        return {"id": "truth", "name": "truth", "kind": "truth", "values": self.keep(self.y)}

    def row(self, key: str, name: str, kind: str, values: np.ndarray, scores: dict, **more) -> dict:
        """One picture. `scores`: those of the whole test part, as the leaderboard has them for seed 0."""
        return {"id": key, "name": name, "kind": kind, "scores": scores,
                "images": self.images_of(values, scores), **more, "values": values}  # fmt: skip

    def write(self, folder, rows: list[dict], left_out: list[dict] | None = None, **more) -> None:
        """The folder: a file per picture, then view.json."""
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / DOC).unlink(missing_ok=True)
        pictures = []
        for r in rows:
            row = {k: v for k, v in r.items() if k not in ("values", "arrays")}
            row["file"] = f"{r['id']}.npz"
            _save(folder / row["file"], values=r["values"], **r.get("arrays", {}))
            pictures.append(row)
        doc = {"format": FORMAT, "kind": self.kind, "task": self.task, "seed": 0, "digest": self.digest,
               "cut": self.cut, **self.about(), **more, "pictures": pictures, "left_out": left_out or []}  # fmt: skip
        text = json.dumps(_plain(doc), indent=1)
        part = folder / f".{DOC}.{os.getpid()}"
        part.write_text(text, encoding="utf-8")
        os.replace(part, folder / DOC)


class Cubes(_View):
    kind = "cube"

    def __init__(self, data: dict, mb: float, pictures: int):
        super().__init__(data)
        at = np.asarray(data["tile_at"]["te"], dtype=np.int64)
        n, self.bands, *size = self.y.shape
        budget = int(mb * 1e6 / PACKED / max(pictures, PICTURES) / (2 * self.bands))  # pixels
        kept, self.part = _choose(at, size, max(budget, 1))
        self.rows, (r, c, h, w) = np.concatenate(kept), self.part
        self.size, self.scenes = (h, w), len(np.unique(at[:, 0]))
        self.cut = len(self.rows) * h * w < n * size[0] * size[1]
        self.scale, self.restoration = int(data.get("scale", 1)), data["task"] == "restoration"
        pre = data.get("preprocess") or {}
        self.lo, self.hi = float(pre.get("lo", 0.0)), float(pre.get("hi", 1.0))
        waves = data.get("wavelengths")
        self.wavelengths = None if waves is None else [float(v) for v in waves]
        self.images, self.blocks = [], []
        self.spans = np.cumsum([0, *map(len, kept)])
        for k, rows in enumerate(kept):
            place, all_of = at[rows, 1:], at[at[:, 0] == at[rows[0], 0], 1:]
            (r0, c0), (r1, c1) = place.min(0), place.max(0)
            (a0, b0), (a1, b1) = all_of.min(0), all_of.max(0)
            self.images.append({"scene": int(at[rows[0], 0]),
                                "region": [int(a0), int(b0), int(a1 - a0 + size[0]), int(b1 - b0 + size[1])],
                                "row": int(r0 + r), "col": int(c0 + c),
                                "height": int(r1 - r0 + h), "width": int(c1 - c0 + w)})  # fmt: skip
            self.blocks += [[k, int(y - r0), int(x - c0)] for y, x in place]

    def keep(self, pred) -> np.ndarray:
        r, c, h, w = self.part
        some = np.asarray(pred)[self.rows][:, :, r : r + h, c : c + w]
        return np.clip(some, -LARGEST, LARGEST).astype(np.float16)

    def about(self) -> dict:
        return {"scale": self.scale, "bands": self.bands, "wavelengths": self.wavelengths, "lo": self.lo,
                "hi": self.hi, "unit": self.unit, "size": list(self.size), "scenes": self.scenes,
                "images": self.images, "blocks": self.blocks}  # fmt: skip

    def _scores(self, truth: np.ndarray, values: np.ndarray) -> dict:
        """The scores of the task that are quick to compute, of some blocks."""
        if self.restoration:
            return _module("restoration_data").metrics(truth, values, self.scale)
        core = _module("core")  # a package of an older version has sr_metrics only
        return getattr(core, "sr_errors", core.sr_metrics)(truth, values, self.scale)

    def images_of(self, values: np.ndarray, scores: dict) -> list[dict]:
        keys = ("psnr", "sam", "rmse")
        if not self.cut and len(self.images) == 1:  # the picture is all that was scored
            return [{k: scores[k] for k in keys if k in scores}]
        truth, out = self.keep(self.y).astype(np.float64), []
        for a, b in zip(self.spans[:-1], self.spans[1:], strict=True):
            m = self._scores(truth[a:b], values[a:b].astype(np.float64))
            out.append({k: m[k] for k in keys if k in m})
        return out

    def input(self, data: dict) -> dict:
        """What the networks got: the degraded image, enlarged with bicubic interpolation when it is smaller."""
        name = "degraded_input" if self.scale == 1 else "bicubic_interpolation"
        out = _input(data)
        task = "restoration" if self.restoration else "super_resolution"
        scores = _module("core").compute_metrics(self.y, out, task, "psnr", self.scale)
        return self.row("input", name, "reference", self.keep(out), scores)


def _input(data: dict) -> np.ndarray:
    up = _module("hsi_sr_data")
    if hasattr(up, "inputs"):
        low = up.inputs(data, "te")
        cut = lambda out: up.blocks(data, "te", out)
    else:  # a package from before 2.20.0: its tiles are restored one by one
        low = data["Xlr"]["te"] if "Xlr" in data else data["Xte"]
        cut = lambda out: out.numpy()
    return cut(low if data["scale"] == 1 else up.upsample(low, data["scale"], "bicubic"))


class Classes(_View):
    kind = "classes"

    def __init__(self, data: dict):
        super().__init__(data)
        self.shape = [int(v) for v in data["info"]["cube_shape"][:2]]
        self.at = np.column_stack(np.divmod(np.asarray(data["split"]["test"]), self.shape[1]))
        counts = data["info"].get("class_pixels") or []
        names = self.names or {}
        self.classes = [{"class": c, "name": names.get(str(c)), "train": n.get("train"), "test": n.get("test")}
                        for c, n in zip(data["classes"], counts, strict=True)]  # fmt: skip

    def keep(self, pred) -> np.ndarray:
        return np.asarray(pred).astype(np.int16)

    def truth(self) -> dict:
        return {**super().truth(), "arrays": {"at": self.at.astype(np.int32)}}

    def about(self) -> dict:
        return {"shape": self.shape, "classes": self.classes}


# ------------------------------------------------------------------------------ files


def _plain(x):
    """Numbers JSON knows; one that is not finite becomes null."""
    if isinstance(x, dict):
        return {str(k): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return None if isinstance(x, float) and not math.isfinite(x) else x


def _save(path: Path, **arrays) -> None:
    """The file is there complete or not at all, also when two trainings write it at the same time."""
    part = path.with_name(f".{path.name}.{os.getpid()}")
    with open(part, "wb") as f:
        np.savez_compressed(f, **arrays)
    os.replace(part, path)


# ------------------------------------------------------------------------------ a training


def of_training(tr, track) -> None:
    """The picture of a tracked training in `<track>/view`, from its last `evaluate("te")`: with the truth and
    the input, or without them when they go to a folder that several trainings share (DLNET_VIEW_SHARED). A
    picture that cannot be written never ends a training."""
    data, pred = getattr(tr, "data", None), getattr(tr, "last_pred", None)
    if data is None or pred is None:
        return
    try:
        view = of(data, limit())
        if view is not None:
            _write_training(view, data, pred, Path(track) / "view")
    except Exception as e:  # noqa: BLE001 - the scores are what the training is for
        print(f"the pictures were not kept: {type(e).__name__}: {e}")


def _write_training(view, data: dict, pred, folder: Path) -> None:
    core = _module("core")
    scores = core.compute_metrics(
        data["y_raw"]["te"], pred, data["task"], data["primary"], data.get("scale", 1)
    )
    net = [view.row("net", "network", "network", view.keep(pred), scores)]
    shared = os.environ.get("DLNET_VIEW_SHARED")
    given = lambda: [view.truth(), *([view.input(data)] if view.kind == "cube" else [])]
    if not shared:
        view.write(folder, [*given(), *net])
        return
    view.write(folder, net)
    if not _has(Path(shared), view):
        view.write(shared, given())


def _has(folder: Path, view) -> bool:
    """The truth and the input of this view are in `folder` already."""
    with contextlib.suppress(OSError, ValueError):
        doc = json.loads((folder / DOC).read_text(encoding="utf-8"))
        return doc.get("digest") == view.digest and doc.get("blocks") == view.about().get("blocks")
    return False
