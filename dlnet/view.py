"""See what the networks did: the pictures of a run, a training or a benchmark (dlnet/view_keep.py keeps
them), what the dashboard shows of them and the figure for a paper.

Every number on the page comes from here: the page only draws."""

from __future__ import annotations

import re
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
