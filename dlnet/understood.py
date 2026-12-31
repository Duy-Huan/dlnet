"""What DLNet understood of a data set, in plain words: what the data are, what is learned, how it is
judged and what stays unseen (step 2 of `dlnet start`, the first run of the dashboard).

Every fact comes from the data as the plugin has loaded and split them, so the text cannot say anything
else than what is trained. `facts` makes the dictionary (`dlnet start --json`), `lines` the text."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .cli_util import command_line
from .plain_words import SAMPLES, TASKS, digits3, metric, several

PARTS = ("tr", "va", "te")
FEW_VALUES = 50  # a column of at most this many whole numbers can be a class or a number


def _task(plugin, data: dict) -> str:
    """The name of the task in `plain_words.TASKS`."""
    if plugin.name in ("anomaly", "forecasting"):
        return plugin.name
    if plugin.name == "image_segmentation":
        return "segmentation"
    return (data.get("info") or {}).get("task") or data["task"]


def _shape(plugin, data: dict, prof: dict, columns: int) -> str:
    """The size of one sample in words, or "" where the numbers would not help."""
    shape = prof["problem_spec"]["structure"]["shape"]
    kind = data.get("kind")
    info = data.get("info") or {}
    if plugin.name in ("image_restoration", "hsi_sr"):
        h, w, c = info["cube_shape"]
        return f"{h} x {w} pixels, {_colours(c)}"
    if kind in ("image", "segmentation", "reconstruction") and len(shape) == 3:
        return f"{shape[1]} x {shape[2]} pixels, {_colours(shape[0])}"
    if plugin.name == "hsi":
        return f"{info['bands']} bands"
    if kind in ("audio", "timeseries"):
        return f"{shape[1]:,} values" + (f" on {shape[0]} channels" if shape[0] > 1 else "")
    if kind == "volume":
        return " x ".join(map(str, shape[1:])) + " points"
    if plugin.name == "tabular":
        return several(columns, "column") + " to learn from" if columns else ""
    return ""


def _colours(c: int) -> str:
    return {1: "grey", 3: "in colour"}.get(c, f"{c} bands")


def _total(plugin, data: dict, size: dict) -> int:
    """How many samples there are, before patches or windows are cut."""
    info = data.get("info") or {}
    if plugin.name in ("image_restoration", "hsi_sr"):
        return int(info["cubes"])
    if plugin.name == "hsi":
        return int(info["n_labeled"])
    if plugin.name == "forecasting":
        return int(info["samples"])
    return sum(size.values())


def _label(x) -> str:
    return str(int(x)) if isinstance(x, float) and x.is_integer() else str(x)


def _classes(plugin, data: dict) -> dict | None:
    """{class: samples}, None as the number where the parts leave samples out; None without classes."""
    names = data.get("classes")
    if not names or data["task"] == "multilabel" or plugin.name in ("anomaly", "hsi_sr"):
        return None
    if plugin.name in ("hsi", "image_segmentation"):
        return dict.fromkeys(map(_label, names))
    y = np.concatenate([np.asarray(data["y" + p]).ravel() for p in PARTS])
    return dict(zip(map(_label, names), np.bincount(y, minlength=len(names)).tolist(), strict=True))


def _class_words(classes: dict, noun: str) -> str:
    counts = list(classes.values())
    if None in counts:
        text = list(classes)
    elif len(set(counts)) == 1:
        text = list(classes)
        return f"{_some(text)} ({several(counts[0], noun)} each)"
    else:
        text = [f"{k} ({n:,})" for k, n in classes.items()]
    return _some(text)


def _some(names: list[str]) -> str:
    return ", ".join(names[:8]) + (f", ... ({len(names) - 8} more)" if len(names) > 8 else "")


def _learns(task: str, f: dict, data: dict) -> str:
    noun, target = f["sample"], f["target"]
    if f["classes"] and task == "segmentation":
        return f"give every pixel one of {len(f['classes'])} classes: {_class_words(f['classes'], noun)}"
    if f["classes"]:
        what = f"`{target}`, " if target else ""
        return (
            f"predict {what}one of {len(f['classes'])} classes: {_class_words(f['classes'], noun)}"
        )
    if task == "regression":
        lo, hi = f["target_range"]
        return f"predict the number{'s' if target and ',' in target else ''} " + (
            f"in `{target}`" if target else f"that belongs to every {noun}") + f" (from {digits3(lo)} to {digits3(hi)})"  # fmt: skip
    if task == "forecasting":
        i = data["info"]
        return f"predict the next {several(i['horizon'], 'time step')} of the series from the last {i['lookback']}"
    if task == "multilabel":
        return f"say for each of {data['out_dim']} labels whether it applies to a {noun}"
    return TASKS[task]


def _judged(f: dict) -> str:
    text = metric(f["metric"]).name
    if f["metric"] == "neg_rmse":
        unit = f"`{f['target']}`" if f["target"] else "the values"
        text += f" in the unit of {unit} (RMSE)"
    return f"{text}; {metric(f['metric']).better}"


def _groups(data: dict) -> tuple[int, str] | None:
    """(how many whole units the test part holds, their name) when samples belong together."""
    key = (data.get("keys") or {}).get("group_key")
    of = (data.get("groups") or data.get("units") or {}).get("te")
    if not key or of is None:
        return None
    return len(np.unique(np.asarray(of))), str(key).replace("_", " ")


def _unseen(plugin, data: dict, f: dict) -> str:
    n, noun = f["n_test"], f["sample"]
    pre, info = data.get("preprocess") or {}, data.get("info") or {}
    if pre.get("time_column"):
        return f"the newest {several(n, noun)} by `{pre['time_column']}`; the network learns from older ones only"
    if plugin.name == "forecasting":
        a, b = info["segments"]["te"]
        return f"the end of the series ({several(int(b - a), noun)}); the network learns from earlier ones only"
    if plugin.name == "hsi":
        where = {
            "pixel": "drawn at random, so their neighbours were seen: the result is optimistic"
        }
        return f"{several(n, noun)}, " + where.get(data["split_mode"], "in other places of the scene than those the network learns from")  # fmt: skip
    if info.get("split_by") == "region":
        many = info["cubes"] > 1
        return f"one region of {'every' if many else 'the'} {noun} ({several(n, 'tile')}); the network learns from the rest"
    if info.get("split_by") == "tile":
        return f"{several(n, 'tile')} of the {noun}, next to tiles the network learns from: the result is optimistic"
    whole = _groups(data)
    if whole and whole[0] < n:
        return f"{several(whole[0], 'whole ' + whole[1])} ({several(n, noun)}); nothing of them is used for learning"
    return f"{several(n, 'whole ' + noun if plugin.name != 'tabular' else noun)}, drawn at random"


def facts(plugin, data: dict, prof: dict, target: str | None = None, columns: int = 0) -> dict:
    """What was understood, as plain values and the four sentences made from them. `columns`: how many columns
    of a table are there to learn from (the data hold them encoded: one per word of a text column)."""
    size, task = prof["problem_spec"]["size"], _task(plugin, data)
    pre = data.get("preprocess") or {}
    f: dict = {"plugin": plugin.name, "task": task, "sample": SAMPLES[plugin.name], "metric": data["primary"],
               "target": target or pre.get("target"), **size, "target_range": None}  # fmt: skip
    if plugin.name == "image_restoration" and data["in_dim"] > 4:
        f["sample"] = "cube"
    whole = _groups(data)
    if whole and whole[0] < size["n_test"] and whole[1] == f["sample"]:
        f["sample"] = "sample"  # several pieces of one recording: the recording is the group
    f["samples"] = _total(plugin, data, size)
    f["classes"] = _classes(plugin, data)
    if task == "regression":
        y = np.concatenate([np.asarray(data["y_raw"][p], dtype=float).ravel() for p in PARTS])
        f["target_range"] = [float(y.min()), float(y.max())]
        f["whole_numbers"] = bool((y == y.round()).all()) and len(np.unique(y)) <= FEW_VALUES
    shape = _shape(plugin, data, prof, columns)
    f["higher_is_better"] = not metric(f["metric"]).error
    f["split_by"] = (data.get("info") or {}).get("split_by")
    f["time_column"] = pre.get("time_column")
    f["data"] = several(f["samples"], f["sample"]) + (f" ({shape})" if shape else "")
    f["learns"] = _learns(task, f, data)
    f["judged"] = _judged(f)
    rest = (
        f"; {several(f['n_val'], 'other')} choose{'s' if f['n_val'] == 1 else ''} the best network"
        if plugin.name != "forecasting"
        else ""
    )
    f["unseen"] = _unseen(plugin, data, f) + rest
    return f


ROWS = (
    ("data", "the data"),
    ("learns", "to learn"),
    ("judged", "judged by"),
    ("unseen", "kept unseen"),
)


def lines(f: dict) -> list[str]:
    return [f"{title:<12} {f[key]}" for key, title in ROWS]


# ------------------------------------------------------------- what can be done with these data

# what marks a label file, and what only names a version of the same scene (Indian_pines_corrected.mat);
# the page has the same words in ui/js/forms.js
GT_WORDS = ("gt", "groundtruth", "truth", "label", "labels")
SCENE_WORDS = ("ground", "corrected", "cube", "data")
ARRAY_EXT = (".mat", ".npy", ".npz")
NEEDS_LABELS = (
    "It needs labels: a file with one class number per pixel (0 = unknown). Put it next to the scene, "
    "or choose it under Ground truth."
)

_BLUR = ("degrade", "blur_sigma", "noise_snr")
_SHARPER = ("scale", *_BLUR, "sr_base")
_RESTORE = {"plugin": "image_restoration"}

# what a person can want: title and one sentence (the cards of New design), the same as "to ..." for
# `dlnet start`, the options of `dlnet design` that say it, and the settings that matter for it
USES: dict[str, dict] = {
    "classify_pixels": {
        "title": "Classify the pixels",
        "what": "Name the material of every pixel, learned from the pixels you have labelled.",
        "meaning": "to name the material of every pixel: that needs labels, a file with one class number per "
        "pixel (0 = unknown), given with --gt",
        "options": {"plugin": "hsi"},
        "settings": ("split", "patch"),
    },
    "super_resolution": {
        "title": "Super-resolution",
        "what": "Make a coarse scene sharper. The coarse one is made from yours, so the truth is known.",
        "meaning": "to make a coarse scene sharper",
        "options": {"plugin": "hsi_sr"},
        "settings": _SHARPER,
    },
    "fusion": {
        "title": "Fusion with a multispectral image",
        "what": "Make a sharp cube from a coarse one with many bands and a sharp image with few. Both are made "
        "from your scene.",
        "meaning": "to make a sharp cube from a coarse one and a sharp image with few bands",
        "options": {"plugin": "hsi_sr", "task": "fusion"},
        "settings": ("scale", *_BLUR, "msi_bands"),
    },
    "enlarge": {
        "title": "Enlarge the pictures",
        "what": "Make small pictures larger. The small ones are made from yours, so the truth is known.",
        "meaning": "to enlarge small images",
        "options": {**_RESTORE, "task": "super_resolution"},
        "settings": _SHARPER,
    },
    "denoising": {
        "title": "Remove noise",
        "what": "Noise is added to your clean data, and the network learns to take it away.",
        "meaning": "to remove noise",
        "options": {**_RESTORE, "task": "denoising"},
        "settings": ("noise_sigma",),
    },
    "deblurring": {
        "title": "Remove blur",
        "what": "Your sharp data are blurred, and the network learns to undo it.",
        "meaning": "to remove blur",
        "options": {**_RESTORE, "task": "deblurring", "degrade": "gauss"},
        "settings": ("degrade", "blur_sigma", "blur_length", "noise_sigma"),
    },
    "classify_pictures": {
        "title": "Classify the pictures",
        "what": "Say what is on a picture, learned from the ones you have sorted or labelled.",
        "options": {"plugin": "image_classification"},
        "settings": (),
    },
    "segment": {
        "title": "Give every pixel a class",
        "what": "Mark what is where on a picture, learned from your masks.",
        "options": {"plugin": "image_segmentation"},
        "settings": (),
    },
    "autoencoder": {
        "title": "Describe and redraw",
        "what": "Put every picture into a short code and draw it again from that code. Nothing is predicted.",
        "options": {"plugin": "image_reconstruction"},
        "settings": (),
    },
    "predict": {
        "title": "Predict a column",
        "what": "Predict `{target}` from the other columns. Rows are drawn at random for the test.",
        "options": {"plugin": "tabular"},
        "settings": (),
    },
    "predict_future": {
        "title": "Predict a column, tested on the future",
        "what": "Learn from the older rows and be tested on the newest ones, by the dates in `{date}`.",
        "meaning": "to learn from the past and be tested on the future (`{date}` holds dates; now rows are drawn at random)",
        "options": {"plugin": "tabular"},
        "settings": (),
    },
    "forecast": {
        "title": "Forecast the next values",
        "what": "Predict the next values of `{target}` from its last ones.",
        "meaning": "to predict the next values of `{target}` from its last ones",
        "options": {"plugin": "forecasting"},
        "settings": ("lookback", "horizon"),
    },
}  # fmt: skip

_SCENE = ("classify_pixels", "super_resolution", "fusion", "denoising", "deblurring")
_PICTURES = ("enlarge", "denoising", "deblurring")
# plugin that reads the data without being asked -> its uses; the first is what it does today
OFFERED = {
    "hsi": _SCENE,
    "hsi_sr": _SCENE,
    "image_reconstruction": ("autoencoder", *_PICTURES),
    "image_classification": ("classify_pictures", *_PICTURES),
    "image_segmentation": ("segment", *_PICTURES),
    "picture": _PICTURES,  # one picture: the detection asks what to do with it
}


def _use(name: str, default: bool = False, why: str = "", options=None, **words) -> dict:
    """One use as plain values. `default`: what the detection does without any option, so none is set."""
    u = USES[name]
    own = dict(u["options"])
    fill = lambda text: text.format(**words) if words else text
    return {
        "id": name, "title": u["title"], "what": fill(u["what"]), "meaning": fill(u.get("meaning", "")),
        "possible": not why, "why": why, "default": default and not why, "settings": list(u["settings"]),
        "plugin": own["plugin"], "task": own.get("task"), "time": bool((options or {}).get("time")),
        "labels": name == "classify_pixels",  # the only one that reads a label map
        "options": {k: v for k, v in own.items() if not (default and k == "plugin")} | (options or {}),
    }  # fmt: skip


def uses(kind: str, cubes: int = 1, bands: int | None = None, gt: str | None = None, key: str | None = None) -> list[dict]:  # fmt: skip
    """What can be done with data that the plugin `kind` reads. `cubes` and `bands` of a scene; `gt`: its
    labels ("" = they are in the file, None = there are none); `key`: the name of its cube where a reader has to
    be told. `dlnet start` and the page take their words from here."""
    out = []
    for name in OFFERED.get(kind, ()):
        if name == "classify_pixels":
            if cubes == 1:
                options = {"gt": gt} if gt else {}
                out.append(_use(name, kind == "hsi", NEEDS_LABELS if gt is None else "", options))
        elif name in ("denoising", "deblurring") and kind in ("hsi", "hsi_sr"):
            if cubes == 1:
                use = _use(name, options={"cube_key": key} if key else None)
                out.append({**use, "settings": ["noise", *use["settings"]]})
        elif name == "fusion":
            few = f"It needs a scene with more than 4 bands, this one has {bands}." if bands is not None and bands <= 4 else ""  # fmt: skip
            out.append(_use(name, why=few))
        else:
            first = name == OFFERED[kind][0] or (name, kind) == ("super_resolution", "hsi_sr")
            out.append(_use(name, first and kind != "picture"))
    return out


def uses_of_table(df, target: str, time_column: str | None = None) -> tuple[list[dict], str | None]:
    """The same for a table: (uses, its column of dates). The rows of the preview are enough."""
    import pandas as pd

    from . import tabular_time

    out = [_use("predict", True, target=target)]
    dates = [c for c in tabular_time.detect_date_columns(df) if c not in target.split(",")]
    if not dates or time_column:
        return out, None
    date = dates[0]
    out.append(_use("predict_future", options={"time": date}, target=target, date=date))
    del out[-1]["options"]["plugin"]
    columns = [c for c in target.split(",") if c in df.columns]
    numbers = bool(columns) and all(pd.api.types.is_numeric_dtype(df[c]) for c in columns)
    words = [c for c in df.columns if c not in dates and not pd.api.types.is_numeric_dtype(df[c])]
    several_series = bool(words) and bool(df[date].duplicated().any())
    options = {"time": date, **({"series": str(words[0])} if several_series else {})}
    why = (
        ""
        if numbers
        else f"It needs a column of numbers as the target, and `{target}` holds words."
    )
    out.append(_use("forecast", why=why, options=options, target=target))
    return out, date


def labels_near(scene: Path, files) -> Path | None:
    """The label map that belongs to a scene, among `files`: the same name in the same folder (PaviaU.mat,
    PaviaU_gt.mat), else the only label file next to the only cube. None: a wrong map is worse than none."""
    words = lambda p: [w for w in re.split(r"[ _.-]+", p.stem.lower()) if w]
    marked = lambda p: any(w in GT_WORDS for w in words(p))
    stem = lambda p: [w for w in words(p) if w not in (*GT_WORDS, *SCENE_WORDS)]
    if scene.suffix.lower() not in ARRAY_EXT or marked(scene):
        return None
    near = [p for p in files if p.parent == scene.parent and p.suffix.lower() in ARRAY_EXT]
    found = [p for p in near if marked(p)]
    same = [p for p in found if stem(p) == stem(scene)]
    alone = len(found) == 1 and sum(not marked(p) for p in near) == 1
    return same[0] if same else found[0] if alone else None


# --------------------------------------------------------------- what else could be meant


def _start(source, *more) -> str:
    return command_line("dlnet", "start", "--data", source, *more)


def _flags(options: dict) -> list[str]:
    return [word for k, v in options.items() for word in (f"--{k.replace('_', '-')}", str(v))]


def _meant(source, use: dict, target: str | None = None) -> dict:
    """A use as `dlnet start` names it: what is meant, and the command (`start` where it has the options)."""
    options = dict(use["options"])
    if use["id"] == "classify_pixels":
        options = {"plugin": "hsi", "gt": options.get("gt") or "LABELS.mat"}
    goal = ["--target", target] if target else []
    if set(options) <= {"plugin", "task", "time"} and use["id"] != "forecast":
        return {"meaning": use["meaning"], "command": _start(source, *goal, *_flags(options))}
    return {"meaning": use["meaning"], "command": command_line("dlnet", "design", "--data", source, *_flags(options), *goal)}  # fmt: skip


def _of_table(source: Path, f: dict) -> list[dict]:
    import pandas as pd

    from .importers import tables

    target = ["--target", f["target"]]
    _, df = tables.read_table_preview(source)
    found, date = uses_of_table(df, f["target"], f["time_column"])
    if date:
        f["date_column"] = date
    # a column of names could be classes of a series, but no amounts to forecast
    out = [_meant(source, u, f["target"]) for u in found[1:]
           if u["possible"] and (u["id"] != "forecast" or f["task"] == "regression")]  # fmt: skip
    if f["classes"] and len(f["classes"]) > 2 and pd.api.types.is_numeric_dtype(df[f["target"]]):
        out.append({"meaning": f"`{f['target']}` is an amount, where 2 is nearer to 3 than to 9, and no name of a class",
                    "command": _start(source, *target, "--task", "regression")})  # fmt: skip
    if f.get("whole_numbers"):
        out.append({"meaning": f"the numbers in `{f['target']}` are names of classes, no amounts",
                    "command": _start(source, *target, "--task", "classification")})  # fmt: skip
    return out


def others(source: str | Path, f: dict, asked: dict) -> list[dict]:
    """Other readings of the same data, `[{"meaning", "command"}]`, only where there is a real choice. `asked`: the
    options the user gave (then that part is no question any more)."""
    source, name = Path(source), f["plugin"]
    if name == "tabular":
        return [] if asked.get("task") else _of_table(source, f)
    if asked.get("plugin"):
        return []
    if name in ("image_reconstruction", "hsi_sr"):
        return [_meant(source, u) for u in uses(name, cubes=f.get("samples", 1)) if not u["default"]]  # fmt: skip
    if name == "text" and source.suffix.lower() in (".csv", ".tsv") and f.get("label_column"):
        return [{"meaning": "to read it as an ordinary table",
                 "command": _start(source, "--plugin", "tabular", "--target", f["label_column"])}]  # fmt: skip
    return []
