"""The Toolbox page of the dashboard: read-only data behind `/api/toolbox/*`.

One tree: the registered domain functions (`dlnet.toolbox`, for example `hsi.sam`), the neural blocks
of the zoo (domain `nn`, generated from the zoo registry, for example `nn.se`) and the plot functions (`dlnet.toolbox.plot`, shown as `plot.<name>`). A plot has a live preview
drawn from the small sample data below; the figure is the real output of the plot function, passed
through `sanitize_svg` before it reaches the page. Nothing here runs a registered function or writes a file.
"""

from __future__ import annotations

import inspect
import json
import pprint
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from . import toolbox
from .cli_util import CliError
from .service import NAME, ServiceError
from .toolbox import plot
from .toolbox.plot import Figure

SVG_NS = "http://www.w3.org/2000/svg"
XLINK_NS = "http://www.w3.org/1999/xlink"
PREFIX = "plot."

# what each plot's own docstring or summary names; a plot that names no paper has no citation
CITATIONS = {
    "cd_diagram": (
        'Demsar, J. (2006). "Statistical Comparisons of Classifiers over Multiple Data Sets." '
        "Journal of Machine Learning Research, 7, 1-30."
    ),
    "roc_curve": "Fawcett, T. (2006). An introduction to ROC analysis. Pattern Recognition Letters.",
    "calibration_curve": (
        'Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). "On Calibration of Modern '
        'Neural Networks." ICML 2017, PMLR 70:1321-1330.'
    ),
}

_Y_TRUE = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]
_Y_PRED = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 0]
_LABELS = ["water", "soil", "crop"]
_PROBS = [
    [0.80, 0.15, 0.05], [0.70, 0.20, 0.10], [0.60, 0.30, 0.10], [0.30, 0.50, 0.20],
    [0.10, 0.80, 0.10], [0.20, 0.70, 0.10], [0.25, 0.55, 0.20], [0.10, 0.30, 0.60],
    [0.05, 0.15, 0.80], [0.10, 0.10, 0.80], [0.20, 0.20, 0.60], [0.45, 0.25, 0.30],
]  # fmt: skip
_CURVE_A = [(1.0, 0.52), (2.0, 0.66), (3.0, 0.74), (4.0, 0.79), (5.0, 0.82)]
_CURVE_B = [(1.0, 0.45), (2.0, 0.58), (3.0, 0.67), (4.0, 0.72), (5.0, 0.75)]

# keyword arguments of every plot function; the same literals are the "copy as code" example
SAMPLES: dict[str, dict[str, Any]] = {
    "ranking_bars": {
        "rows": [
            {"name": "resnet_small", "val_mean": 0.91, "val_noise": 0.012, "n_runs": 3},
            {"name": "conv_mixer", "val_mean": 0.88, "val_noise": 0.015, "n_runs": 3},
            {"name": "mlp_wide", "val_mean": 0.83, "val_noise": 0.02, "n_runs": 3},
        ],
        "metric": "accuracy",
    },
    "paired_difference": {
        "candidates": {
            "resnet_small": [0.91, 0.92, 0.90, 0.91],
            "conv_mixer": [0.88, 0.89, 0.87, 0.88],
        },
        "baseline_scores": [0.84, 0.85, 0.83, 0.84],
        "baseline_name": "logreg",
        "noise_threshold": 0.01,
        "metric": "accuracy",
    },
    "verdict_strip": {
        "verdict_data": {
            "best_reference": "logreg",
            "val_margin": 0.07,
            "val_noise": 0.012,
            "test_margin": 0.06,
            "test_noise": 0.015,
            "beats_reference": True,
        },
    },
    "cd_diagram": {
        "scores_by_model": {
            "resnet_small": [0.91, 0.88, 0.95, 0.80, 0.77, 0.90],
            "conv_mixer": [0.89, 0.86, 0.94, 0.78, 0.79, 0.88],
            "mlp_wide": [0.84, 0.80, 0.90, 0.70, 0.72, 0.81],
            "logreg": [0.80, 0.78, 0.86, 0.69, 0.70, 0.79],
        },
    },
    "seed_variance": {
        "scores_by_model": {
            "resnet_small": [0.90, 0.91, 0.92, 0.91],
            "conv_mixer": [0.86, 0.89, 0.88, 0.87],
            "mlp_wide": [0.80, 0.84, 0.82, 0.85],
        },
        "metric": "accuracy",
    },
    "pareto_front": {
        "points": [
            {"name": "resnet_small", "params": 120000, "score": 0.91},
            {"name": "conv_mixer", "params": 60000, "score": 0.88},
            {"name": "mlp_wide", "params": 40000, "score": 0.83},
            {"name": "vit_tiny", "params": 200000, "score": 0.87},
        ],
        "metric": "accuracy",
    },
    "learning_curves": {
        "curves": {"resnet_small": _CURVE_A, "conv_mixer": _CURVE_B},
        "metric": "val_accuracy",
    },
    "budget_vs_score": {
        "series": {
            "resnet_small": [(10.0, 0.60), (30.0, 0.78), (60.0, 0.88), (120.0, 0.91)],
            "conv_mixer": [(10.0, 0.55), (30.0, 0.70), (60.0, 0.80), (120.0, 0.86)],
        },
        "budget_unit": "seconds",
        "metric": "accuracy",
    },
    "confusion_matrix": {"y_true": _Y_TRUE, "y_pred": _Y_PRED, "labels": _LABELS},
    "per_class_metrics": {"y_true": _Y_TRUE, "y_pred": _Y_PRED, "labels": _LABELS},
    "oa_aa_kappa": {"y_true": _Y_TRUE, "y_pred": _Y_PRED, "labels": _LABELS},
    "roc_curve": {"y_true": _Y_TRUE, "y_score": _PROBS, "labels": _LABELS},
    "pr_curve": {"y_true": _Y_TRUE, "y_score": _PROBS, "labels": _LABELS},
    "calibration_curve": {"y_true": _Y_TRUE, "y_prob": _PROBS, "n_bins": 5},
}

PLOT_NAMES: tuple[str, ...] = tuple(plot.PLOTS)

# plots a run folder can feed on the Results page, and what a plot needs that the folder may lack
RUN_PLOTS = ("ranking_bars", "confusion_matrix")
CONFUSION_FILE = "confusion.json"


# ----------------------------------------------------------------------------- the sanitiser

_DROP = {"script", "foreignobject", "style", "iframe", "object", "embed", "image", "audio",
         "video", "animate", "set", "animatetransform", "animatemotion", "handler"}  # fmt: skip
_URL = re.compile(r"url\(\s*['\"]?\s*(?!#)", re.IGNORECASE)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower()


def _attr_ok(key: str, value: str) -> bool:
    local = _local(key)
    if local.startswith("on"):
        return False
    if local == "href":
        return value.startswith("#")  # only references to an element of the same figure
    if local == "style":
        return False
    return not _URL.search(value) and "javascript:" not in value.lower()


def _clean(node: ET.Element) -> None:
    for child in list(node):
        if not child.tag.startswith(f"{{{SVG_NS}}}") or _local(child.tag) in _DROP:
            node.remove(child)
            continue
        _clean(child)
    for key in list(node.attrib):
        if not _attr_ok(key, node.attrib[key]):
            del node.attrib[key]


def sanitize_svg(svg: str) -> str:
    """An SVG fit to be put inline in the page: no script, style, foreign content, event handler,
    external reference or inline style. The colours come from `var(--dlnet-*)`, defined by the page."""
    try:
        root = ET.fromstring(svg)
    except ET.ParseError as e:
        raise ValueError(f"not an SVG document: {e}") from None
    if root.tag != f"{{{SVG_NS}}}svg":
        raise ValueError("not an SVG document: the root element is not <svg>")
    _clean(root)
    ET.register_namespace("", SVG_NS)
    ET.register_namespace("xlink", XLINK_NS)
    return ET.tostring(root, encoding="unicode")


# ----------------------------------------------------------------------------- plots


def sample_figure(name: str) -> Figure:
    """The real figure of plot `name` drawn from its sample data."""
    return plot.PLOTS[name]["fn"](**SAMPLES[name])


def plot_example(name: str) -> str:
    """Python source that draws the sample figure: what "copy as code" puts on the clipboard."""
    args = ",\n".join(
        f"    {k}={pprint.pformat(v, width=76, compact=True, sort_dicts=False).replace(chr(10), chr(10) + '    ')}"
        for k, v in SAMPLES[name].items()
    )
    return (
        f"from dlnet.toolbox.plot import {name}\n\n"
        f"fig = {name}(\n{args},\n)\n"
        f"print(fig.caption)\n"
        f'# fig.save("{name}.svg")  # writes the figure; fig.data() holds the plotted numbers\n'
    )


def _plot_doc(name: str) -> str:
    return inspect.getdoc(plot.PLOTS[name]["fn"]) or ""


def _plot_detail(name: str) -> dict[str, Any]:
    meta = plot.PLOTS[name]
    return {
        "name": PREFIX + name,
        "domain": "plot",
        "summary": str(meta["summary"]),
        "signature": f"{name}{inspect.signature(meta['fn'])}",
        "citation": CITATIONS.get(name, ""),
        "topic": str(meta["group"]),
        "doc": _plot_doc(name),
        "example": plot_example(name),
        "preview": True,
    }


def _plot_brief(name: str) -> dict[str, Any]:
    meta = plot.PLOTS[name]
    return {"name": PREFIX + name, "domain": "plot", "summary": str(meta["summary"]),
            "topic": str(meta["group"]), "preview": True}  # fmt: skip


def _entry_brief(e: Any) -> dict[str, Any]:
    return {"name": e.name, "domain": e.domain, "summary": e.summary, "topic": e.topic,
            "preview": False}  # fmt: skip


def _plot_key(name: str) -> str | None:
    short = name.removeprefix(PREFIX)
    return short if short in plot.PLOTS else None


def catalog(domain: str = "", q: str = "") -> dict[str, Any]:
    """The whole tree (`domains` with their counts) and the functions of the filter."""
    funcs = [_entry_brief(e) for e in toolbox.list_entries()] + [_plot_brief(n) for n in PLOT_NAMES]
    counts: dict[str, int] = {}
    for f in funcs:
        counts[f["domain"]] = counts.get(f["domain"], 0) + 1
    needle = q.strip().lower()
    if domain:
        funcs = [f for f in funcs if f["domain"] == domain]
    if needle:
        keep = {e.name for e in toolbox.search(needle)}
        keep |= {PREFIX + n for n in PLOT_NAMES if _plot_matches(n, needle)}
        funcs = [f for f in funcs if f["name"] in keep]
    funcs.sort(key=lambda f: (f["domain"], f["name"]))
    return {"domains": [{"name": d, "count": counts[d]} for d in sorted(counts)],
            "functions": funcs, "total": len(funcs)}  # fmt: skip


def _plot_matches(name: str, needle: str) -> bool:
    d = _plot_detail(name)
    hay = "\n".join((d["name"], d["summary"], d["doc"], d["citation"], d["topic"]))
    return needle in hay.lower()


def detail(name: str) -> dict[str, Any]:
    """One function: summary, signature, citation, docstring and example."""
    if not name:
        raise ServiceError("name is required", error_id="E-ARGS-INVALID")
    key = _plot_key(name) if name.startswith(PREFIX) else None
    if key:
        return {"function": _plot_detail(key)}
    try:
        entry = toolbox.get(name)
    except KeyError as e:
        raise ServiceError(str(e.args[0]), error_id="E-NOT-FOUND") from None
    return {"function": {**entry.to_dict(full=entry.domain == toolbox.NN_DOMAIN), "preview": False}}


def _plot_or_error(name: str) -> str:
    key = _plot_key(name)
    if not key:
        raise ServiceError(f"no plot function {name!r}", error_id="E-NOT-FOUND")
    return key


def preview(name: str) -> dict[str, Any]:
    """The sanitised sample figure of a plot function (the short name `roc_curve` works too)."""
    key = _plot_or_error(name)
    fig = sample_figure(key)
    return {"name": PREFIX + key, "svg": sanitize_svg(fig.svg), "caption": fig.caption}


def run_plot(root: Path, run: str, name: str) -> dict[str, Any]:
    """A plot of a run folder for the Results tabs: `ranking_bars` from its leaderboard,
    `confusion_matrix` from `confusion.json` ({y_true, y_pred, labels}) when the run stores one;
    `svg` is None and `missing` names the file when it does not."""
    key = _plot_or_error(name)
    d = root / "runs" / run
    if key not in RUN_PLOTS:
        raise ServiceError(f"{key} is not a Results plot", error_id="E-ARGS-INVALID")
    if not NAME.match(run) or not d.is_dir():
        raise ServiceError(f"no run {run!r}", error_id="E-NOT-FOUND")
    if key == "confusion_matrix":
        f = d / CONFUSION_FILE
        if not f.is_file():
            return {"name": PREFIX + key, "svg": None, "caption": "", "missing": CONFUSION_FILE}
        try:
            c = json.loads(f.read_text(encoding="utf-8"))
            fig = plot.confusion_matrix(c["y_true"], c["y_pred"], labels=c.get("labels"))
        except (ValueError, KeyError, TypeError) as e:
            raise ServiceError(
                f"{CONFUSION_FILE} is not usable: {e}", error_id="E-ARGS-INVALID"
            ) from None
    else:
        try:
            fig = plot.render_from_run(key, d)
        except CliError as e:  # no leaderboard.json in this folder
            raise ServiceError(str(e), error_id="E-NOT-FOUND") from None
    return {"name": PREFIX + key, "svg": sanitize_svg(fig.svg), "caption": fig.caption,
            "missing": None}  # fmt: skip
