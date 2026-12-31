"""New design of the dashboard: what can be done with a file, and where the score of a run will come from.

`question`: one card per use of the data (dlnet/understood.py has the list, `dlnet start` speaks from it too),
the card that belongs to the settings, and the settings that contradict it. `parts`: the training, validation
and test part, drawn. Nothing here knows a rule of a split: the plugin of the run prepares the data with the
options of the run, and the picture shows what is in its data dict."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import zipfile
from collections import OrderedDict
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from . import cli_schema, picture, understood
from .cli_util import CliError
from .plain_words import several
from .service import ServiceError

LARGE = (
    60_000_000  # values of a scene that are still read while the page waits (Botswana: 55 million)
)
KEEP = 16  # answers that are kept
THUMBS = 4  # pictures of every part
SIDE = 1600  # the longest side of a drawn scene in pixels: larger ones are thinned
PARTS = (("train", "Training", "tr"), ("val", "Validation", "va"), ("test", "Test", "te"))
CODE = {part: code for code, (part, _, _) in enumerate(PARTS, 1)}  # of an area map; 0: in no part
COLOURS = {"train": (31, 95, 209), "val": (224, 138, 0), "test": (200, 40, 30)}
NO_DATA, NO_DATA_2 = (
    (214, 0, 168),
    (255, 255, 255),
)  # a pixel without a measurement: a chequer of both
UNUSED, STRIPE = (238, 238, 238), (120, 120, 120)  # used for nothing: pale, with stripes
SCENES = ("hsi", "hsi_sr", "image_restoration")
FILES = ("data", "gt", "split_file", "wavelengths", "msi_response")
_CACHE: OrderedDict[tuple, dict] = OrderedDict()


# ------------------------------------------------------------------- what the file holds


def _shapes(path: Path) -> dict[str, tuple[int, ...]]:
    """The shape of every array of a file, from the headers alone; {} when they cannot be read."""
    end = path.suffix.lower()
    try:
        if end == ".mat":
            return _mat_shapes(path)
        if end == ".npy":
            return {"array": np.load(path, mmap_mode="r").shape}
        if end == ".npz":
            with zipfile.ZipFile(path) as z:
                return {n.removesuffix(".npy"): _npy_shape(z.open(n)) for n in z.namelist()}
    except (OSError, ValueError, zipfile.BadZipFile, ImportError):
        pass
    return {}


def _npy_shape(f) -> tuple[int, ...]:
    with f:
        old = np.lib.format.read_magic(f) == (1, 0)
        read = np.lib.format.read_array_header_1_0 if old else np.lib.format.read_array_header_2_0
        return read(f)[0]


def _mat_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    from scipy.io import whosmat
    from scipy.io.matlab import MatReadError

    try:
        return {name: tuple(shape) for name, shape, _ in whosmat(path)}
    except (NotImplementedError, ValueError, MatReadError):  # MATLAB 7.3 is HDF5, or no MATLAB file
        import h5py

        with h5py.File(path, "r") as f:  # OSError when it is neither; the axes are in reverse order
            return {k: v.shape[::-1] for k, v in f.items() if hasattr(v, "shape")}


def _cube_of(shapes: dict, key: str | None = None) -> tuple[str | None, tuple[int, ...]]:
    """(name, shape) of the scene or the stack of scenes, as the readers pick it; (None, ()) without one."""
    names = [k for k in (key, "hr", "HR") if k in shapes] or [k for k, s in shapes.items() if len(s) in (3, 4)]  # fmt: skip
    return (names[0], shapes[names[0]]) if names else (None, ())


def _flat(shapes: dict, size: tuple[int, ...]) -> list[str]:
    """The names of the maps (rows, columns) that cover a scene of this size."""
    return [k for k, s in shapes.items() if tuple(s) == tuple(size[:2])]


def _kind(path: Path) -> str:
    """The plugin that reads the data without being asked, "picture" for a single one, "" when none does."""
    from . import importers, plugins
    from .start_results import PICTURES

    if path.suffix.lower() in PICTURES and path.is_file():
        return "picture"
    try:
        found = importers.sniff_for_start(path)
        return found[0] if found else plugins.route(str(path)).name
    except (CliError, OSError, ValueError):
        return ""


def _scene_uses(path: Path, kind: str, gt) -> list[dict]:
    shapes = _shapes(path)
    name, shape = _cube_of(shapes)
    if name is None and path.suffix.lower() in understood.ARRAY_EXT:
        return []
    labels = str(gt) if gt else "" if shape and _flat(shapes, shape) else None
    if labels is None and shape:
        near = understood.labels_near(path, sorted(path.parent.iterdir()))
        if near and _flat(_shapes(near), shape):
            labels = str(near)
    found = understood.uses(kind, cubes=shape[0] if len(shape) == 4 else 1, bands=shape[-1] if shape else None,
                            gt=labels, key=name if path.suffix.lower() == ".npz" else None)  # fmt: skip
    if gt and kind == "hsi_sr":  # with labels the importer reads such a file as a scene to classify
        for u in found:
            u["default"] = u["id"] == "classify_pixels"
    elif labels:
        found[0]["what"] += f" The labels are in {Path(labels).name}."
    return found


def _picture_uses(path: Path, kind: str) -> list[dict]:
    found = understood.uses(kind)
    if path.suffix.lower() != ".npz":
        return found
    x = _shapes(path).get("X", ())
    first = len(x) == 4 and x[1] <= 4 < x[3]  # channels first: the restoration refuses it
    return found if len(x) in (3, 4) and not first else found[:1]


def _found(path: Path, gt=None, target: str | None = None) -> tuple[list[dict], str]:
    from .importers import tables

    kind, found = _kind(path), []
    if kind in ("hsi", "hsi_sr"):
        found = _scene_uses(path, kind, gt)
    elif kind in understood.OFFERED:
        found = _picture_uses(path, kind)
    elif kind == "tabular" and target:
        found = understood.uses_of_table(tables.read_table_preview(path)[1], target)[0]
    return (found if sum(u["possible"] for u in found) > 1 else []), kind


def choices(path, gt=None, target: str | None = None) -> list[dict]:
    """What DLNet can do with these data: [{id, title, what, possible, why, options, settings, default}].
    `options`: what the choice sets of `dlnet design`; `why`: what is missing when it is not possible. []: there is
    only one use, so there is no question. `gt`: the labels the user named; `target`: the column of a table."""
    return _found(Path(path), gt, target)[0]


# ------------------------------------------------------------------- the card that is on


def _against(use: dict, values: dict) -> list[str]:
    """The settings that make the run another one than the card says, as the user wrote them."""
    from .plugins import ALIASES

    plugin, task = (values.get(k) or "auto" for k in ("plugin", "task"))
    own = use["options"]
    if ALIASES.get(plugin, plugin) != use["plugin"] and (plugin != "auto" or "plugin" in own):
        return [f"--plugin {plugin}"]
    same = task in (use["task"] or "auto", use["id"])  # --task super_resolution says it twice
    if use["plugin"] in SCENES and not same:
        return [f"--task {task}"]
    if use["plugin"] == "tabular" and values.get("time") != own.get("time"):
        return [f"--time {values.get('time') or 'not set'}"]
    return []


def chosen(found: list[dict], kind: str, values: dict, asked: str | None = None) -> tuple[str | None, list[str]]:  # fmt: skip
    """(id of the card that is on, the settings that contradict it). `asked`: the card the user pressed; without it
    the card is the one of the settings (a run that is started again), else today's detection."""
    from .plugins import ALIASES

    can = [u for u in found if u["possible"]]
    for u in can:
        if u["id"] == asked:
            return u["id"], _against(u, values)
    plugin, task = (values.get(k) or "auto" for k in ("plugin", "task"))
    if plugin == "auto" and task == "auto" and not values.get("time"):
        return next((u["id"] for u in can if u["default"]), None), []
    plugin = kind if plugin == "auto" else ALIASES.get(plugin, plugin)
    fits = [u for u in can if u["plugin"] == plugin and u["time"] == bool(values.get("time"))]
    exact = [u for u in fits if u["task"] == task] or [u for u in fits if not u["task"]]
    return (exact[0]["id"] if exact else None), []


def question(app, body: dict) -> dict:
    """The cards of New design for `{"data", "gt", "target", "values", "task"}`; paths as the page writes them."""
    path = _open(app.ws, body.get("data"))
    gt = _open(app.ws, body["gt"]) if body.get("gt") else None
    found, kind = _found(path, gt, body.get("target") or None)
    for u in found:
        if "gt" in u["options"]:
            u["options"]["gt"] = app.ws.rel(Path(u["options"]["gt"]))
    on, against = chosen(found, kind, body.get("values") or {}, body.get("task") or None)
    return {"name": path.name, "choices": found, "chosen": on, "against": against}


# ------------------------------------------------------------------- the data of the run


@dataclass
class Seen:
    """What the plugin of the run prepared, and what the picture needs of it."""

    plugin: Any
    args: Any
    data: dict
    nm: Any = None  # its wavelengths; None: the file has none, so three bands stand for red, green and blue
    rgb: Any = None  # the scene in colour; None: whole samples, or too large
    area: Any = None  # per pixel: 0 not used, 1 training, 2 validation, 3 test
    classes: Any = None  # per labelled pixel the number of its class from 1 on, else 0
    bad: Any = None  # pixels without a measurement
    unused: Any = None  # pixels that could be used and are not
    size: tuple[int, ...] = ()  # of a scene that is too large to draw
    facts: dict = field(default_factory=dict)


def _open(ws, name) -> Path:
    """A file or folder of the workspace that the page may use."""
    path = ws.path(name, must_exist=True)
    if ws.private(path):
        raise ServiceError(f"{ws.rel(path)} is private", error_id="E-PATH-REFUSED")
    return path


def _relevant(values: dict) -> dict:
    """The options that decide what the data are; nothing that writes a file."""
    design = next(c for c in cli_schema.commands() if c["name"] == "design")
    of_data = {o["dest"] for o in design["options"] if o["group"].startswith(("Data", "Plugin options"))}  # fmt: skip
    other = {o["dest"] for o in design["options"]} - of_data | {
        "out",
        "json",
        "save_split",
        "no_cache",
    }
    return {k: v for k, v in sorted(values.items()) if k not in other and v not in (None, "", False)}  # fmt: skip


def _arguments(ws, values: dict):
    """The arguments of `dlnet design` with these values, checked by its own parser, with full paths."""
    from . import cli, hsi_sr_data

    values = dict(values)
    for k in FILES:
        name = values.get(k)
        if name is None or (k == "msi_response" and name in hsi_sr_data.SENSORS):
            continue
        both = str(name).split(",") if k == "split_file" else [name]  # train.mat,test.mat
        values[k] = ",".join(str(_open(ws, n)) for n in both)
    if "data" not in values:
        raise ServiceError("no data file is chosen", error_id="E-ARGS-INVALID")
    return cli.build_parser().parse_args(cli_schema.argv("design", {**values, "out": "unused"}))


@contextlib.contextmanager
def _watched() -> Iterator[dict]:
    """What the readers and the search for invalid pixels give while a plugin prepares its data: the scene is
    read once, and the picture shows the pixels the run leaves out. Used under the lock of the service."""
    from . import hsi_data, hsi_sr_data, restoration_data

    seen: dict = {}

    def watch(name, real):
        def told(*a, **k):
            seen[name] = real(*a, **k)
            return seen[name]

        return told

    places = [(hsi_data, "load"), (hsi_sr_data, "load"), (hsi_sr_data, "_find_invalid"), (restoration_data, "read")]  # fmt: skip
    real = [(m, name, getattr(m, name)) for m, name in places]
    try:
        for m, name, f in real:
            setattr(m, name, watch((m.__name__.rpartition(".")[2], name), f))
        yield seen
    finally:
        for m, name, f in real:
            setattr(m, name, f)


def _prepare(plugin, args) -> tuple[dict, dict]:
    from . import design_run

    with _watched() as seen, contextlib.redirect_stdout(io.StringIO()):
        return design_run.prepare_data(plugin, args), seen


def _one_array(path: Path, name: str) -> np.ndarray:
    """One array of a .mat or .npz file, without reading the others."""
    if path.suffix.lower() == ".npz":
        with np.load(path) as z:
            return z[name]
    from scipy.io import loadmat

    return loadmat(path, variable_names=[name])[name]


def _stand_in(args, shapes: dict, size: tuple[int, ...], folder: Path) -> None:
    """Put a scene of the same size with a few invented bands into `args`: where the parts lie depends on the
    size, the labels and the options, not on the values. Pixels without data are not looked for."""
    maps = _flat(shapes, size)
    if not args.gt and (name := args.gt_key or (maps[0] if len(maps) == 1 else None)):
        np.save(folder / "labels.npy", _one_array(Path(args.data), name))
        args.gt, args.gt_key = str(folder / "labels.npy"), None
    bands = max(8, args.msi_bands)
    np.save(folder / "scene.npy", np.random.default_rng(0).random((*size[:2], bands), dtype=np.float32))  # fmt: skip
    args.data, args.cube_key = str(folder / "scene.npy"), None
    args.msi_response = args.wavelengths = args.valid_max = None


def _bands_nm(args, shapes: dict, bands: int) -> np.ndarray | None:
    """The wavelengths of the bands, from the option or from the data file; None when there are none."""
    from . import hsi_sr_data

    if args.wavelengths:
        return hsi_sr_data.load_wavelengths(args.wavelengths, bands)
    for name in ("wavelengths", "wavelength"):
        if name in shapes and int(np.prod(shapes[name])) == bands:
            return np.asarray(_one_array(Path(args.data), name), dtype=np.float64).ravel()
    return None


def _of_pixels(data: dict, shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """(area, classes) of a classification, from the pixel numbers in `data["split"]`."""
    area, classes = (np.zeros(shape, dtype=t) for t in (np.uint8, np.int64))
    for code, (part, _, own) in enumerate(PARTS, 1):
        area.flat[data["split"][part]] = code
        classes.flat[data["split"][part]] = np.asarray(data["y_raw"][own]) + 1
    return area, classes


def _of_tiles(data: dict, shape: tuple[int, int]) -> np.ndarray:
    """The area under the training patches and the validation and test blocks of the first scene."""
    area, side = np.zeros(shape, dtype=np.uint8), data["info"]["patch"]
    for code, (_, _, own) in enumerate(PARTS, 1):
        at = data["tile_at"][own]
        for _, r, c in at[at[:, 0] == 0]:
            area[r : r + side, c : c + side] = code
    return area


def _scene_of(plugin, seen: dict) -> np.ndarray:
    """The first scene the plugin has read."""
    if plugin.name == "hsi":
        return seen["hsi_data", "load"][0]
    if plugin.name == "hsi_sr":
        return seen["hsi_sr_data", "load"][0]
    return seen["restoration_data", "read"][0][0]


def _in_one_scene(data: dict) -> bool:
    return "split_mode" in data or (data.get("info") or {}).get("split_by") in ("region", "tile")


def look(app, values: dict) -> Seen | None:
    """Prepare the data as `dlnet design` with these values does. None: too large, and no single scene."""
    from . import importers, plugins

    args = _arguments(app.ws, _relevant(values))
    with app.svc._torch, tempfile.TemporaryDirectory(prefix="dlnet-parts-") as tmp:
        importers.resolve_args(args, workspace=app.ws.root, allow_slow=False)
        plugin = plugins.route(args.data) if args.plugin == "auto" else plugins.get_plugin(args.plugin)  # fmt: skip
        shapes = _shapes(Path(args.data))
        size = _cube_of(shapes, args.cube_key)[1]
        if large := int(np.prod(size)) > LARGE:
            if plugin.name not in SCENES or len(size) != 3:
                return None
            _stand_in(args, shapes, size, Path(tmp))
        data, seen = _prepare(plugin, args)
        out = Seen(plugin, args, data)
        if large:
            out.size = size
            return out
        out.facts = _facts(plugin, data, args)
        if plugin.name in SCENES and _in_one_scene(data):
            _draw_scene(out, seen, shapes)
        return out


def _draw_scene(out: Seen, seen: dict, shapes: dict) -> None:
    cube = _scene_of(out.plugin, seen)
    shape = (cube.shape[0], cube.shape[1])
    out.bad = np.zeros(shape, dtype=bool)
    out.nm = _bands_nm(out.args, shapes, cube.shape[2])
    out.rgb = picture.Look.of(cube, out.nm).draw(cube)
    if out.plugin.name == "hsi":
        out.area, out.classes = _of_pixels(out.data, shape)
        out.unused = (seen["hsi_data", "load"][1] > 0) & (out.area == 0)
        return
    out.area = _of_tiles(out.data, shape)
    out.unused = out.area == 0
    if ("hsi_sr_data", "_find_invalid") in seen:
        bad = seen["hsi_sr_data", "_find_invalid"][1][0]
        out.bad[: bad.shape[0], : bad.shape[1]] = bad


# ------------------------------------------------------------------- in words


def _facts(plugin, data: dict, args) -> dict:
    from . import core, problem_spec
    from .importers import tables

    columns = 0
    if plugin.name == "tabular":
        names = tables.read_table_preview(Path(args.data), nrows=5)[0]
        columns = len(names) - len(core.target_names(args.target))
    size = {"shape": data.get("shape") or [data["in_dim"]], "primary_metric": data["primary"]}
    spec = problem_spec.fields(plugin, data, size)
    return understood.facts(plugin, data, {"problem_spec": spec}, args.target, columns)


def _sees(seen: Seen) -> str:
    """What reaches the network."""
    data, info = seen.data, seen.data.get("info") or {}
    if seen.plugin.name == "hsi":
        less = f", made from its {info['bands']} bands by a PCA of the training pixels" if data["in_dim"] < info["bands"] else ""  # fmt: skip
        side = data["patch"]
        return f"a window of {side} x {side} pixels around the pixel, with {data['in_dim']} numbers per pixel{less}"
    if seen.plugin.name in SCENES:
        how = ("Degradation:", "Noise:", "Multispectral image:")
        return " ".join(line for line in data["protocol"] if line.startswith(how))
    return seen.facts["data"]


def _rows(seen: Seen) -> list[dict]:
    """The facts next to the picture."""
    if not seen.facts:
        return []
    f = seen.facts
    found = [("The network sees", _sees(seen)), ("It learns to", f["learns"]), ("Judged by", f["judged"]),
             ("Kept unseen", f["unseen"])]  # fmt: skip
    return [{"title": t, "text": x[:1].upper() + x[1:]} for t, x in found]


def _leakage(seen: Seen) -> str:
    """Whether the network can have seen something of the test part, in one or two sentences."""
    data, info = seen.data, seen.data.get("info") or {}
    if "split_mode" in data:
        share = info["overlap"]["test"]
        if not share:
            return "No test pixel shares a pixel of its window with a training pixel (measured)."
        return (f"The windows of {share:.0%} of the test pixels share pixels with training windows (measured). The network has "
                "seen them, so the score is optimistic and a reviewer will ask about it. The split `disjoint` avoids it.")  # fmt: skip
    by = info.get("split_by") if seen.plugin.name in SCENES else None
    if by == "region":
        gap = f", at a distance of at least {info['margin']} pixels, as far as the blur reaches" if info["margin"] else ""  # fmt: skip
        return f"Training patches lie outside the test and the validation region{gap}: nothing the test sees was learned from."  # fmt: skip
    if by == "tile":
        return ("Test tiles lie next to training tiles of the same scene, so the score is optimistic. The split `region` "
                "tests on one place of its own.")  # fmt: skip
    key = (data.get("keys") or {}).get("group_key")
    if key:
        return f"Everything with the same `{key}` stays whole in one part, so nothing of a test group was learned from."
    noun = "cubes" if seen.plugin.name == "hsi_sr" else "pictures"
    if by == "cube":
        return f"Whole {noun}: nothing of a test {noun[:-1]} was learned from. Several of one place or person belong into one group (--group-key)."  # fmt: skip
    if (data.get("preprocess") or {}).get("time_column"):
        return "The network learns from older rows only and is tested on the newest."
    if seen.plugin.name == "forecasting":
        return "The network learns from earlier values only, and a gap keeps the parts of the series apart."
    more = " If several belong together (one patient, one place), name the group with --group-key." if seen.plugin.splits_groups else ""  # fmt: skip
    return f"Drawn at random, whole samples.{more}"


def _seed(seen: Seen) -> str:
    """What the picture shows when the split changes with the seed or a design draws several."""
    data, args = seen.data, seen.args
    if (data.get("info") or {}).get("split_by") == "region":
        return "The regions do not move with the seed: every seed and every network is judged on the same place."
    if seen.plugin.name == "forecasting" or (data.get("preprocess") or {}).get("time_column"):
        return "The split follows the order of time, so the seed does not change it."
    n = args.cv_splits or seen.plugin.default_cv_splits(args)
    if data.get("split_mode") == "file":
        text = "The training and test pixels come from your file, so the seed does not move them."
    else:
        text = f"Drawn with --seed {args.seed}; another seed gives another split."
    if n == 1:
        return text
    text += f" The design draws {n} splits to choose between the networks, and this is the first."
    if data.get("split_mode") == "block":
        return text + " The others have other test pixels."
    return text + (" All have the same test pixels." if "split_mode" in data else "")


def _counts(seen: Seen) -> list[dict]:
    data, side = seen.data, (seen.data.get("info") or {}).get("patch")
    if seen.plugin.name == "hsi":
        nouns = ["pixel"] * 3
    elif seen.plugin.name in SCENES:
        whole = data["info"]["split_by"] == "cube"
        noun = "cube" if seen.plugin.name == "hsi_sr" else "picture"
        block = f"block of {side} x {side} pixels"
        nouns = [
            f"patch of {side} x {side} pixels",
            *[noun if whole and noun == "picture" else block] * 2,
        ]
    else:
        nouns = [seen.facts["sample"]] * 3
    sizes = [len(data[f"y{own}"]) for _, _, own in PARTS]
    return [{"part": p, "name": name, "n": n, "text": _plural(n, noun)}
            for (p, name, _), n, noun in zip(PARTS, sizes, nouns, strict=True)]  # fmt: skip


def _plural(n: int, noun: str) -> str:
    """`81 patches of 32 x 32 pixels`: the first word carries the number."""
    first, _, rest = noun.partition(" of ")
    words = f"{n:,} patch{'es' if n != 1 else ''}" if first == "patch" else several(n, first)
    return words + (f" of {rest}" if rest else "")


# ------------------------------------------------------------------- pictures


def _chequer(shape, size: int = 3) -> np.ndarray:
    r, c = np.indices(shape)
    return (r // size + c // size) % 2 == 0


def _paint(rgb: np.ndarray, area: np.ndarray, unused: np.ndarray, bad: np.ndarray, tint: bool) -> np.ndarray:  # fmt: skip
    """The scene with its parts: in their colours (`tint`), or as it is where boxes name them."""
    out = rgb.copy()
    if tint:
        for code, (part, _, _) in enumerate(PARTS, 1):
            out[area == code] = COLOURS[part]
    out[unused] = np.round(0.3 * out[unused] + 0.7 * np.array(UNUSED)).astype(np.uint8)
    diagonal = np.arange(area.shape[0])[:, None] + np.arange(area.shape[1])
    out[unused & (diagonal % 8 < 2)] = STRIPE
    out[bad] = NO_DATA
    out[bad & _chequer(area.shape)] = NO_DATA_2
    return out


def _swatch(kind: str | tuple[int, int, int]) -> str:
    """The small picture next to a word of the legend."""
    flat, no = np.zeros((14, 14), dtype=np.uint8), np.zeros((14, 14), dtype=bool)
    grey = np.full((14, 14, 3), 150, dtype=np.uint8)
    if kind == "unused":
        img = _paint(grey, flat, ~no, no, False)
    elif kind == "invalid":
        img = _paint(grey, flat, no, ~no, False)
    else:
        img = np.full((14, 14, 3), kind, dtype=np.uint8)
    return picture.data_uri(img)


def _boxes(seen: Seen) -> list[dict]:
    regions = (seen.data.get("info") or {}).get("regions") or {}
    return [{"part": p, "name": name, **dict(zip(("row", "col", "height", "width"), map(int, regions[p]), strict=True))}
            for p, name, _ in PARTS if p in regions]  # fmt: skip


def _legend(seen: Seen, tint: bool) -> list[dict]:
    area, unused, bad = seen.area, seen.unused, seen.bad
    pixels = lambda mask: several(int(mask.sum()), "pixel")
    out = []
    for part, name, _ in PARTS:
        own, box = area == CODE[part], next((b for b in _boxes(seen) if b["part"] == part), None)
        note = "" if tint else ", in the colours of the scene"
        if box:
            whole = own.sum() == box["height"] * box["width"]
            note = ", the box" if whole else ", what is not striped in the box"
        out.append({"id": part, "name": name, "note": pixels(own) + note, "swatch": _swatch(COLOURS[part]) if tint else None})  # fmt: skip
    if unused.any():
        margin = (seen.data["info"].get("margin") or 0) if not tint else 0
        why = (f"the margin of {margin} pixels, rests no patch fits into{', patches with pixels without data' if bad.any() else ''}" if margin else "labelled, but left out"
               if seen.classes is not None else "no patch fits there")  # fmt: skip
        out.append({"id": "unused", "name": "Used for nothing", "note": f"{pixels(unused)}: {why}", "swatch": _swatch("unused")})  # fmt: skip
    if bad.any():
        out.append({"id": "invalid", "name": "No data", "note": f"{pixels(bad)} without a measurement", "swatch": _swatch("invalid")})  # fmt: skip
    return out


def _alt(seen: Seen, shape) -> str:
    info = seen.data["info"]
    many = f", the first of {info['cubes']} scenes" if info.get("cubes", 1) > 1 else ""
    how = "in true colour" if seen.nm is not None else "drawn from three of its bands"
    text = f"The scene {how}, {shape[0]} rows and {shape[1]} columns{many}."
    for b in _boxes(seen):
        text += (f" {b['name']} region: rows {b['row']} to {b['row'] + b['height'] - 1}, columns {b['col']} to "
                 f"{b['col'] + b['width'] - 1}.")  # fmt: skip
    if not _boxes(seen):
        text += " The pixels of the training, validation and test part are marked in three colours."
    return text


def _picture(seen: Seen) -> dict:
    tint = not _boxes(seen)
    img = _paint(seen.rgb, seen.area, seen.unused, seen.bad, tint)
    return {
        "src": picture.data_uri(picture.thin(img, SIDE)[0]),
        "height": int(img.shape[0]),
        "width": int(img.shape[1]),
        "alt": _alt(seen, img.shape),
        "boxes": _boxes(seen),
        "legend": _legend(seen, tint),
    }


def _maps(seen: Seen) -> list[dict]:
    """The pixels of every part of a classification in the colours of their classes."""
    if seen.classes is None or seen.area is None:
        return []
    out = []
    for code, (part, name, _) in enumerate(PARTS, 1):
        own = np.where(seen.area == code, seen.classes, 0)
        n = several(int((own > 0).sum()), "pixel")
        k = len(np.unique(own[own > 0]))
        out.append({"part": part, "title": f"{name}: {n}", "src": picture.data_uri(picture.classes(picture.thin(own, SIDE)[0])),
                    "alt": f"Map of the {name.lower()} pixels, coloured by class: {n}, {k} of {len(seen.data['classes'])} classes."})  # fmt: skip
    return out


def _missing(pixels: list[dict]) -> list[str]:
    """One warning for all classes that have no pixels in the same parts."""
    gone: dict[tuple[str, ...], list[str]] = {}
    for c in pixels:
        if none := tuple(name.lower() for p, name, _ in PARTS if not c[p]):
            gone.setdefault(none, []).append(str(c["class"]))
    out = []
    for where, names in gone.items():
        one = len(names) == 1
        does = (f"{'it' if one else 'they'} cannot be learned" if "training" in where
                else f"the score says nothing about {'it' if one else 'them'}")  # fmt: skip
        out.append(f"{'class' if one else 'classes'} {', '.join(names)} {'has' if one else 'have'} no pixels for "
                   f"{' and '.join(where)}: {does}")  # fmt: skip
    return out


def _classes(seen: Seen) -> tuple[list[dict], list[str]]:
    """(rows per class, warnings for the classes that a part has not)."""
    if "split_mode" not in seen.data:
        return [], []
    pixels = seen.data["info"]["class_pixels"]
    rows = [{**c, "class": str(c["class"]), "swatch": _swatch(picture.class_colour(k))} for k, c in enumerate(pixels, 1)]  # fmt: skip
    return rows, _missing(pixels)


def _few(seen: Seen) -> str | None:
    """Too few independent samples for a verdict: the leaderboard says it after the run, this page before it."""
    from . import core, paired

    said, least = [], paired.MIN_UNITS
    for _, name, own in PARTS[1:]:
        found = core.sample_units(seen.data, own)
        ids = found["units"]
        n = len(seen.data["y_raw"][own]) if ids is None else len(np.unique(np.asarray(ids)))
        said.append((name, n, paired.plural(found["unit"], n)))
        least = min(least, n)
    if least >= paired.MIN_UNITS:
        return None
    (val, a, unit), (test, b, _) = said
    return (f"{val} has {a} independent {unit} and {test.lower()} has {b}. A run needs at least {paired.MIN_UNITS} in both to decide "
            "whether one network is better than another; with fewer it still trains and ranks them. Give more data.")  # fmt: skip


def _thumbs(seen: Seen) -> list[dict]:
    """A few samples of every part, when samples are pictures."""
    data = seen.data
    clean = data.get("kind") in ("hsi_sr", "restoration")
    if not clean and data.get("kind") not in ("image", "segmentation", "reconstruction"):
        return []
    out = []
    for part, name, own in PARTS:
        some = np.asarray((data["y_raw"][own] if clean else data[f"X{own}"])[:THUMBS])
        items = []
        for k, x in enumerate(some, 1):
            img = np.moveaxis(x, 0, 2)
            drawn = picture.thin(picture.Look.of(img).draw(img), 160)[0]
            items.append({"src": picture.data_uri(drawn), "alt": f"{name}, sample {k}"})
        out.append({"part": part, "name": name, "items": items})
    return out


# ------------------------------------------------------------------- the answer


def _place(seen: Seen) -> dict | None:
    from .hsi_sr_data import PLACES

    a = seen.args
    if (seen.data.get("info") or {}).get("split_by") != "region" or (
        a.test_region and a.val_region
    ):
        return None
    return {"value": a.region_place, "choices": list(range(PLACES))}


def _answer(seen: Seen | None) -> dict:
    none: dict = {"picture": None, "maps": [], "thumbs": [], "counts": [], "classes": [], "class_warnings": [], "facts": [],
                  "leakage": "", "seed": "", "place": None, "too_large": None, "few": None}  # fmt: skip
    if seen is None:
        return {
            **none,
            "too_large": "This file is too large to show here. The run reads it all the same.",
        }
    rows, warnings = _classes(seen)
    out = {**none, "counts": _counts(seen), "classes": rows, "class_warnings": warnings, "facts": _rows(seen),
           "leakage": _leakage(seen), "seed": _seed(seen), "place": _place(seen), "few": _few(seen)}  # fmt: skip
    if seen.size:
        h, w, b = seen.size
        out["too_large"] = (f"This scene is too large to draw while the page waits ({h:,} x {w:,} pixels, {b} bands). The numbers are "
                            "those of the run, except that pixels without data are not left out here yet.")  # fmt: skip
    elif seen.area is not None:
        out |= {"picture": _picture(seen), "maps": _maps(seen)}
    else:
        out["thumbs"] = _thumbs(seen)
    return out


def _key(ws, values: dict) -> tuple:
    """What an answer depends on: the options about the data, and the state of the files they name."""
    from .importers.base import source_fingerprint

    files = []
    for k in FILES:
        for name in str(values.get(k) or "").split(","):
            with contextlib.suppress(ServiceError):
                path = ws.path(name, must_exist=True)
                files.append(source_fingerprint(path, None, {}, workspace_root=ws.root) if path.is_dir()
                             else (str(path), path.stat().st_mtime_ns, path.stat().st_size))  # fmt: skip
    return json.dumps(values, sort_keys=True, default=str), LARGE, *files


def _remember(key: tuple, answer: dict) -> dict:
    _CACHE[key] = answer
    _CACHE.move_to_end(key)
    while len(_CACHE) > KEEP:
        _CACHE.popitem(last=False)
    return answer


def parts(app, body: dict) -> dict:
    """Where the score of `dlnet design` with `body["values"]` will come from: the picture and its words."""
    values = _relevant(body.get("values") or {})
    key = _key(app.ws, values)
    if key in _CACHE:
        return _remember(key, _CACHE[key])
    return _remember(key, _answer(look(app, values)))
