"""See what the networks did: the pictures of a run, a training or a benchmark (dlnet/view_keep.py keeps
them), what the dashboard shows of them and the figure for a paper.

Every number on the page comes from here: the page only draws."""

from __future__ import annotations

import json
import re
import threading
import zipfile
import zlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

from . import view_keep
from .cli_util import log

FOLDER = "view"
_OURS = re.compile(r"(truth|top\d+|ref\d+)\.npz$|view\.json$")

# ------------------------------------------------------------------------------ writing: a design


def start(data: dict, rows: list[list[dict]], topk: int, mb: float) -> None:
    """Decide which part of the test region this design keeps (`data["view"]`, or None) and keep it of the
    classical methods: `rows` are their results on every split, and their predictions (`pred`) go."""
    view = view_keep.of(data, mb, 1 + topk + len(rows[0]))
    if view is not None:
        view.references = [
            {"name": r["name"], "scores": r["te"], "values": view.keep(r["pred"]),
             "samples": (r.get("samples") or {}).get("te")}
            for r in rows[0] if r.get("pred") is not None
        ]  # fmt: skip
    for r in (*(r for fold in rows for r in fold), data.get("_back_projection") or {}):
        r.pop("pred", None)
    data["view"] = view


def remove(out: Path) -> None:
    """The pictures an earlier design wrote; other files stay."""
    folder = out / FOLDER
    if folder.is_dir():
        for p in folder.iterdir():
            if _OURS.fullmatch(p.name):
                p.unlink()
        if not any(folder.iterdir()):
            folder.rmdir()


def per_class(samples: list, count: int) -> tuple[list[dict] | None, int]:
    """(mean and spread of the accuracy of every class over the runs, how many runs): `samples` is what each
    run did on every test pixel (core.sample_stats). A run on other test pixels does not count."""
    first = samples[0] if samples else None
    if first is None:
        return None, 0
    same = [s for s in samples if s is not None and str(s["truth"]) == str(first["truth"])]
    y, rows = np.asarray(first["class"]), []
    for k in range(count):
        at = y == k
        shares = [float(np.asarray(s["hit"])[at].mean()) for s in same] if at.any() else []
        rows.append({"mean": float(np.mean(shares)) if shares else None,
                     "std": float(np.std(shares)) if len(shares) > 1 else None})  # fmt: skip
    return rows, len(same)


def _classes_of(view, samples: list) -> dict:
    if view.kind != "classes":
        return {}
    rows, n = per_class(samples, len(view.classes))
    return {} if rows is None else {"per_class": rows, "per_class_runs": n}


def _missing(r: dict) -> str:
    """Why a network of the Top-K has no picture."""
    if 0 not in (r.get("runs") or {}).get("run", [0]):
        return "its run with seed 0 failed"
    return ("its run with seed 0 came from the cache of an earlier command that kept no picture; repeat the "
            "design with --no-cache")  # fmt: skip


def write(out: Path, data: dict, chosen: list[dict], rows: list[dict]) -> None:
    """`<out>/view`: the truth, the Top-K (`rows` of the leaderboard) and the classical methods. A design is not
    lost because of its pictures."""
    view = data.get("view")
    if view is None:
        return
    pictures, left_out = [view.truth()], []
    for i, (r, row) in enumerate(zip(chosen, rows, strict=True), 1):
        shown = r.get("picture")
        if shown is None:
            left_out.append({"name": row["name"], "reason": _missing(r)})
            continue
        te = [(s or {}).get("te") for s in r.get("samples") or []]
        pictures.append(view.row(f"top{i}", row["name"], "network", shown["values"], shown["scores"],
                                 **_classes_of(view, te)))  # fmt: skip
    given = None
    for i, r in enumerate(view.references, 1):
        given = f"ref{i}" if r["name"] in ("bicubic_interpolation", "degraded_input") else given
        pictures.append(view.row(f"ref{i}", r["name"], "reference", r["values"], r["scores"],
                                 **_classes_of(view, [r["samples"]])))  # fmt: skip
    try:
        view.write(out / FOLDER, pictures, left_out, input=given)
    except Exception as e:  # noqa: BLE001
        log(f"[view] the pictures were not kept: {type(e).__name__}: {e}")


# ------------------------------------------------------------------------------ reading

PLUGINS = ("hsi", "hsi_sr", "image_restoration")  # the kinds of data that have pictures
OPEN_ARRAYS = 24  # arrays that stay in memory: two regions of twelve pictures


class NoView(Exception):
    """There is nothing to show. `state` is what the page has a sentence for: other (a kind of data without
    pictures), run, trial, many (a training of a benchmark or a search), benchmark or damaged."""

    def __init__(self, state: str, detail: str = ""):
        super().__init__(detail or state)
        self.state, self.detail = state, detail


def _json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


_ARRAYS: OrderedDict = OrderedDict()
_LOCK = threading.Lock()


def _arrays(path: Path) -> dict[str, np.ndarray]:
    """The arrays of one picture; the ones that were used last stay in memory."""
    try:
        st = path.stat()
        key = (str(path), st.st_mtime_ns, st.st_size)
        with _LOCK:
            if key in _ARRAYS:
                _ARRAYS.move_to_end(key)
                return _ARRAYS[key]
        with np.load(path) as z:
            out = {k: z[k] for k in z.files}
        out["values"]  # a file without it is damaged as well
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile, zlib.error) as e:
        raise NoView("damaged", f"{path.name}: {type(e).__name__}") from None
    with _LOCK:
        _ARRAYS[key] = out
        while len(_ARRAYS) > OPEN_ARRAYS:
            _ARRAYS.popitem(last=False)
    return out


def _document(folder: Path, missing: str) -> dict:
    """view.json of a folder, with the folder of every picture."""
    if not (folder / view_keep.DOC).is_file():
        raise NoView(missing)
    doc = _json(folder / view_keep.DOC)
    try:
        if doc["format"] != view_keep.FORMAT or doc["kind"] not in ("cube", "classes"):
            raise NoView("damaged", f"{view_keep.DOC} is of another version of DLNet")
        for p in doc["pictures"]:
            p["path"] = folder / Path(str(p["file"])).name
            p["scores"] = p.get("scores") or {}
        doc["images" if doc["kind"] == "cube" else "classes"]
    except (TypeError, KeyError):
        raise NoView("damaged", f"{view_keep.DOC} cannot be read") from None
    return doc


def _with(doc: dict, other: dict | None, kinds: tuple[str, ...]) -> dict:
    """`doc` with the pictures of `kinds` of another folder, when both show the same part of the same truth."""
    if other is None or any(doc.get(k) != other.get(k) for k in ("digest", "blocks", "size")):
        return doc
    have = {p["name"] for p in doc["pictures"]}
    more = [p for p in other["pictures"] if p["kind"] in kinds and p["name"] not in have]
    return {**doc, "pictures": [*doc["pictures"], *more]}


def _or_none(folder: Path) -> dict | None:
    try:
        return _document(folder, "damaged")
    except NoView:
        return None


def _order(doc: dict) -> dict:
    """The truth first, then the networks, the classical methods last."""
    rank = {"truth": 0, "network": 1, "reference": 2}
    return {**doc, "pictures": sorted(doc["pictures"], key=lambda p: rank.get(p["kind"], 1))}


def _plugin_of(run: Path) -> str | None:
    """The kind of data of a run folder: from a package, or from its leaderboard."""
    for f in sorted(run.glob("top*/config.yaml")):
        cfg = _json(f)
        if isinstance(cfg, dict):
            return cfg.get("plugin")
    return None


def of_run(folder: Path) -> dict:
    """The pictures of a design. NoView says why there are none."""
    if not (folder / FOLDER).is_dir() and _plugin_of(folder) not in PLUGINS:
        raise NoView("other")
    doc = _order(_document(folder / FOLDER, "run"))
    board = _json(folder / "leaderboard.json")
    if isinstance(board, dict):
        rows = {
            r.get("name"): r for r in (*(board.get("top_k") or []), *(board.get("reference") or []))
        }
        for p in doc["pictures"]:
            r = rows.get(p["name"]) or {}
            p["table"] = {**(r.get("test") or {}), "spread": r.get("test_std"), "runs": r.get("n_runs", r.get("n_splits", 1))}  # fmt: skip
    return doc


def of_trial(root: Path, trial: dict) -> dict:
    """The picture of one training, with the truth and the input: its own, or those of its benchmark.
    `trial`: its trial.json; `root`: the workspace."""
    if trial.get("plugin") not in PLUGINS:
        raise NoView("other")
    kept = trial.get("view") or {}
    doc = _document(
        root / "trials" / str(trial["id"]) / FOLDER, "many" if "mb" in kept else "trial"
    )
    for p in doc["pictures"]:
        if p["kind"] == "network":
            p["name"] = trial.get("name") or p["name"]
    if kept.get("shared"):
        doc = _with(doc, _or_none(root / kept["shared"]), ("truth", "reference"))
    if not any(p["kind"] == "truth" for p in doc["pictures"]):
        raise NoView("damaged", "the truth is missing")
    return _order(doc)


def of_benchmark(root: Path, name: str) -> dict:
    """The pictures of a benchmark: the evaluation with seed 0 of every network, and the classical methods of
    the run its baselines come from. `left_out` names the networks without a picture, and why. Data: the
    keys of view.json, `pictures` with the `path` of each file."""
    state = _json(root / "benchmarks" / name / "state.json")
    if not isinstance(state, dict):
        raise NoView("benchmark", f"no benchmark {name!r}")
    if state.get("plugin") not in PLUGINS:
        raise NoView("other")
    doc = _document(root / "benchmarks" / name / FOLDER, "benchmark")
    left_out, kept = [], list(doc["pictures"])
    first = {
        it["variant"]: it for it in state["items"] if it["phase"] == "eval" and it["seed"] == 0
    }
    for net in state["nets"]:
        if net["kind"] == "reference":
            continue
        folder = root / "trials" / str((first.get(net["id"]) or {}).get("trial")) / FOLDER
        found = _with({**doc, "pictures": []}, _or_none(folder), ("network",))["pictures"]
        if not found:
            left_out.append(
                {"name": net["name"], "reason": "its training with seed 0 has no picture (yet)"}
            )
        kept += [{**p, "id": net["id"], "name": net["name"]} for p in found]
    doc = {**doc, "pictures": kept, "left_out": left_out}
    source = next((n["source"] for n in state["nets"] if n.get("source")), None)
    if source:
        doc = _with(doc, _or_none((root / source).parent / FOLDER), ("reference",))
    return _order(doc)
