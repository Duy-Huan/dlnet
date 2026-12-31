"""The viewer of the dashboard (`/api/view*`): which folder a `source` means, and the answers of dlnet/view.py
and dlnet/view_draw.py as JSON. A source is `run/<name>`, `trial/<id>` or `benchmark/<name>`."""

from __future__ import annotations

import base64
from pathlib import Path

from . import view, view_draw
from .service import NAME, ServiceError, Workspace
from .toolbox.plot.pdf import pdf_from_svg
from .ui_toolbox import sanitize_svg

FOLDERS = {"run": "runs", "trial": "trials", "benchmark": "benchmarks"}
PNG, PDF = "data:image/png;base64,", "data:application/pdf;base64,"


def _folder(ws: Workspace, source: str) -> tuple[str, Path]:
    kind, _, name = source.partition("/")
    if kind not in FOLDERS or not NAME.match(name):
        raise ServiceError(f"no pictures of {source!r}: a source is run/<name>, trial/<id> or benchmark/<name>",
                           error_id="E-ARGS-INVALID")  # fmt: skip
    path = ws.path(f"{FOLDERS[kind]}/{name}")
    if not path.is_dir() or ws.private(path):
        raise ServiceError(f"no {kind} {name!r}", error_id="E-NOT-FOUND")
    return kind, path


def _document(ws: Workspace, source: str) -> dict:
    kind, path = _folder(ws, source)
    if kind == "run":
        return view.of_run(path)
    if kind == "benchmark":
        return view.of_benchmark(ws.root, path.name)
    return view.of_trial(ws.root, {**(view._json(path / "trial.json") or {}), "id": path.name})


def about(ws: Workspace, q: dict) -> dict:
    """What there is to see; `state` other than "ok" says why there is nothing (dlnet/view.py, NoView)."""
    try:
        return view_draw.about(_document(ws, q.get("source", "")))
    except view.NoView as e:
        return {"state": e.state, "detail": e.detail}


def _numbers(text: str, count: int, what: str) -> list[int]:
    try:
        found = [int(v) for v in text.split(",")]
    except ValueError:
        found = []
    if len(found) != count:
        raise ServiceError(f"{what} {text!r}: {count} whole number(s) are needed", error_id="E-ARGS-INVALID")  # fmt: skip
    return found


def _scene(ws: Workspace, q: dict) -> view_draw.Scene:
    one = lambda key: _numbers(q[key], 1, key)[0] if q.get(key) else None
    ids = q["ids"].split(",") if "ids" in q else None
    box = _numbers(q["box"], 4, "box") if q.get("box") else None
    return view_draw.Scene(_document(ws, q.get("source", "")), ids, one("image") or 0, one("band"), box)  # fmt: skip


def _pixel(q: dict) -> tuple[int, int] | None:
    return tuple(_numbers(q["at"], 2, "at")) if q.get("at") else None  # type: ignore[return-value]


def _answer(make):
    """`make(ws, q)` with every reason why it cannot draw as an error the page shows."""

    def answer(ws: Workspace, q: dict) -> dict:
        try:
            return make(ws, q)
        except view.NoView as e:
            raise ServiceError(f"the pictures cannot be read ({e.detail}): run the design or the training again to "
                               "make them again", error_id="E-NOT-FOUND") from None  # fmt: skip
        except ServiceError:
            raise
        except ValueError as e:
            raise ServiceError(str(e), error_id="E-ARGS-INVALID") from None

    return answer


@_answer
def pictures(ws: Workspace, q: dict) -> dict:
    return view_draw.pictures(_scene(ws, q))


@_answer
def pixel(ws: Workspace, q: dict) -> dict:
    row, col = _pixel(q) or (0, 0)
    res = view_draw.pixel(_scene(ws, q), row, col)
    # inside the page: the style sheet of a stand-alone SVG would colour every other SVG there
    return {**res, "svg": sanitize_svg(res["svg"])} if res.get("svg") else res


@_answer
def figure(ws: Workspace, q: dict) -> dict:
    """The figure for a paper as a file: `as` = svg or pdf (everything) or png (the panels alone)."""
    scene, at = _scene(ws, q), _pixel(q)
    name = q["source"].replace("/", "-")
    if q.get("as") == "png":
        return {
            "name": f"{name}.png",
            "href": PNG + base64.b64encode(view_draw.sheet(scene)).decode("ascii"),
        }
    svg = view_draw.figure(scene, at)
    if q.get("as") == "pdf":
        page = base64.b64encode(pdf_from_svg(svg)).decode("ascii")
        return {"name": f"{name}.pdf", "href": PDF + page}
    return {"name": f"{name}.svg", "svg": svg}
