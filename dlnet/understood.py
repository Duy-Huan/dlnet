"""What DLNet understood of a data set, in plain words: what the data are, what is learned, how it is
judged and what stays unseen (step 2 of `dlnet start`, the first run of the dashboard).

Every fact comes from the data as the plugin has loaded and split them, so the text cannot say anything
else than what is trained. `facts` makes the dictionary (`dlnet start --json`), `lines` the text."""

from __future__ import annotations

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


# --------------------------------------------------------------- what else could be meant


def _start(source, *more) -> str:
    return command_line("dlnet", "start", "--data", source, *more)


def _of_table(source: Path, f: dict) -> list[dict]:
    import pandas as pd

    from . import tabular_time
    from .importers import tables

    target = ["--target", f["target"]]
    _, df = tables.read_table_preview(source)
    out = []
    dates = [c for c in tabular_time.detect_date_columns(df) if c not in f["target"].split(",")]
    if dates and not f["time_column"]:
        when = ["--time", dates[0]]
        f["date_column"] = dates[0]
        out.append({"meaning": f"to learn from the past and be tested on the future (`{dates[0]}` holds dates; now rows "
                               "are drawn at random)", "command": _start(source, *target, *when)})  # fmt: skip
        if f["task"] == "regression":
            words = [
                c for c in df.columns if c not in dates and not pd.api.types.is_numeric_dtype(df[c])
            ]
            series = (
                ["--series", str(words[0])] if words and df[dates[0]].duplicated().any() else []
            )
            out.append({"meaning": f"to predict the next values of `{f['target']}` from its last ones",
                        "command": command_line("dlnet", "design", "--data", source, "--plugin", "forecasting",
                                                *when, *series, *target)})  # fmt: skip
    if f["classes"] and len(f["classes"]) > 2 and pd.api.types.is_numeric_dtype(df[f["target"]]):
        out.append({"meaning": f"`{f['target']}` is an amount, where 2 is nearer to 3 than to 9, and no name of a class",
                    "command": _start(source, *target, "--task", "regression")})  # fmt: skip
    if f.get("whole_numbers"):
        out.append({"meaning": f"the numbers in `{f['target']}` are names of classes, no amounts",
                    "command": _start(source, *target, "--task", "classification")})  # fmt: skip
    return out


def _restoration(source, tasks) -> list[dict]:
    given = ["--plugin", "image_restoration", "--task"]
    every = {
        "denoising": ("to remove noise", _start(source, *given, "denoising")),
        "super_resolution": ("to enlarge small images", _start(source, *given, "super_resolution")),
        "deblurring": ("to remove blur", command_line("dlnet", "design", "--data", source, *given, "deblurring",
                                                      "--degrade", "gauss")),
    }  # fmt: skip
    return [{"meaning": every[t][0], "command": every[t][1]} for t in tasks]


def others(source: str | Path, f: dict, asked: dict) -> list[dict]:
    """Other readings of the same data, `[{"meaning", "command"}]`, only where there is a real choice. `asked`: the
    options the user gave (then that part is no question any more)."""
    source, name = Path(source), f["plugin"]
    if name == "tabular":
        return [] if asked.get("task") else _of_table(source, f)
    if asked.get("plugin"):
        return []
    if name == "image_reconstruction":
        return _restoration(source, ("denoising", "super_resolution", "deblurring"))
    if name == "hsi_sr":
        out = _restoration(source, ("denoising",)) if f["samples"] == 1 else []
        return [*out, {"meaning": "to name the material of every pixel: that needs labels, a file with one class number "
                       "per pixel (0 = unknown), given with --gt", "command": command_line("dlnet", "design", "--data", source, "--plugin", "hsi", "--gt", "LABELS.mat")}]  # fmt: skip
    if name == "text" and source.suffix.lower() in (".csv", ".tsv") and f.get("label_column"):
        return [{"meaning": "to read it as an ordinary table",
                 "command": _start(source, "--plugin", "tabular", "--target", f["label_column"])}]  # fmt: skip
    return []
