"""What the page and the figure of a paper show of a view (dlnet/view.py): the pictures side by side with their
error maps, the spectrum of a pixel, the table of the classes.

All pictures of a view share one contrast, taken from the truth, and all error maps one scale."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import picture, view
from .toolbox.plot import core as plot

SIDE = 480  # pixels of the longest side of a picture on the page; a figure has them all
SHOWN = 6  # methods that are drawn before anybody chose
RIGHT, WRONG = (
    (118, 170, 219),
    (150, 18, 22),
)  # they differ in lightness too, and from no test pixel
DASHES = ("", "7 3", "2 2", "8 3 2 3")
INPUTS = ("bicubic_interpolation", "degraded_input")


class Scene:
    """One image of a view: the truth and the pictures of the methods `ids`, in the rectangle `box` (row,
    column, height, width in pixels of the image)."""

    def __init__(self, doc: dict, ids=None, image: int = 0, band: int | None = None, box=None):
        self.doc, self.cube = doc, doc["kind"] == "cube"
        rows = doc["pictures"]
        self.truth, self.methods = rows[0], [p for p in rows if p["kind"] != "truth"]
        some = _default(self.methods) if ids is None else [str(i) for i in ids]
        self.shown = [p for p in self.methods if p["id"] in some]
        self.image = _within(image, len(doc["images"]) if self.cube else 1, "image")
        self.band = band if band is None or not self.cube else _within(band, doc["bands"], "band")
        if self.cube:
            about = doc["images"][self.image]
            self.size = (about["height"], about["width"])
            self.corner = (about["row"], about["col"])
            self.blocks = [
                (n, r, c) for n, (k, r, c) in enumerate(doc["blocks"]) if k == self.image
            ]
        else:
            self.size, self.corner = tuple(doc["shape"]), (0, 0)
        self.box = self._box(box)

    def _box(self, box) -> tuple[int, int, int, int]:
        (height, width) = self.size
        if box is None:
            return 0, 0, height, width
        r, c, h, w = (int(v) for v in box)
        r, c = min(max(r, 0), height - 1), min(max(c, 0), width - 1)
        return r, c, min(max(h, 1), height - r), min(max(w, 1), width - c)

    # -------------------------------------------------------------------------- the numbers

    def full(self, p: dict) -> np.ndarray:
        """(rows, cols, bands) float32 with NaN where nothing was scored, or the class (0 = none) of a map."""
        arrays = view._arrays(p["path"])
        try:
            return self._cube(arrays["values"]) if self.cube else self._map(arrays["values"])
        except (ValueError, IndexError, KeyError):
            raise view.NoView("damaged", f"{p['path'].name} does not fit to view.json") from None

    def _cube(self, values: np.ndarray) -> np.ndarray:
        h, w = self.doc["size"]
        out = np.full((*self.size, self.doc["bands"]), np.nan, dtype=np.float32)
        for n, r, c in self.blocks:
            out[r : r + h, c : c + w] = values[n].transpose(1, 2, 0)
        return out

    def _map(self, values: np.ndarray) -> np.ndarray:
        at = view._arrays(self.truth["path"])["at"]
        out = np.zeros(self.size, dtype=np.int64)
        out[at[:, 0], at[:, 1]] = values.astype(np.int64) + 1
        return out

    def cut(self, full: np.ndarray) -> np.ndarray:
        r, c, h, w = self.box
        return full[r : r + h, c : c + w]

    def error(self, truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
        """The mean absolute error over the bands, or that of the chosen band, in the units of the data."""
        if self.band is not None:
            truth, pred = truth[:, :, self.band], pred[:, :, self.band]
            return np.abs(truth - pred) * self.doc["hi"]
        return np.abs(truth - pred).mean(2) * self.doc["hi"]

    # -------------------------------------------------------------------------- the pictures

    def look(self, truth: np.ndarray) -> picture.Look:
        waves = self.doc.get("wavelengths")
        if self.band is None:
            return picture.Look.of(truth, waves)
        one = picture.Look.of(truth[:, :, [self.band] * 3])
        return picture.Look((self.band,) * 3, one.low, one.high)

    def panels(self) -> tuple[list[dict], float]:
        """([{"id", "name", "kind", "rgb", "error" (none for the truth), "scores"}], the top of the error scale):
        the 99th percentile of the errors that are shown, rounded up."""
        full = self.full(self.truth)
        truth = self.cut(full)
        look = self.look(full) if self.cube else None
        draw = look.draw if look else picture.classes
        out, errors = (
            [{"id": "truth", "name": "truth", "kind": "truth", "rgb": draw(truth), "scores": {}}],
            [],
        )
        for p in self.shown:
            pred = self.cut(self.full(p))
            row = {
                "id": p["id"],
                "name": p["name"],
                "kind": p["kind"],
                "scores": self.scores(p),
                "rgb": draw(pred),
            }
            if self.cube:
                errors.append(self.error(truth, pred))
            else:
                row["error"] = right_or_wrong(truth, pred)
            out.append(row)
        top = _round_up(max((float(np.nanpercentile(e, 99)) for e in errors if np.isfinite(e).any()), default=0.0))  # fmt: skip
        for row, e in zip(out[1:], errors, strict=False):
            row["error"] = picture.heat(e, top)
        return out, top

    def scores(self, p: dict) -> dict:
        """The scores of this very picture: of this image, or of all test pixels of a map."""
        if self.cube:
            images = p.get("images") or []
            return images[self.image] if self.image < len(images) else {}
        return {k: p["scores"].get(k) for k in ("accuracy", "balanced_accuracy", "kappa")}

    def bands_text(self) -> str:
        """Which bands the picture shows."""
        waves, n = self.doc.get("wavelengths"), self.doc.get("bands") or 0
        at = lambda b: f"{b + 1}" + (f" ({waves[b]:g} nm)" if waves else "")
        if self.band is not None:
            return f"band {at(self.band)}"
        return (
            "bands "
            + ", ".join(at(b) for b in picture.rgb_bands(n, waves))
            + " as red, green, blue"
        )


def _default(methods: list[dict]) -> list[str]:
    """The networks first, then what they got as input, then the classical methods as they are listed."""
    given = [p for p in methods if p["id"] == "input" or p["name"] in INPUTS]
    first = [p for p in methods if p["kind"] == "network"][: SHOWN - 2]
    rest = [p for p in methods if p not in first and p not in given]
    return [p["id"] for p in (*first, *given[:1], *rest)][:SHOWN]


def _within(value, count: int, what: str) -> int:
    if not 0 <= int(value) < count:
        raise ValueError(f"there is no {what} {value}: the view has 0 to {count - 1}")
    return int(value)


def _round_up(x: float) -> float:
    """The next number with two digits, for the end of a scale."""
    if not x > 0:
        return 0.0
    unit = 10.0 ** (math.floor(math.log10(x)) - 1)
    return round(math.ceil(x / unit - 1e-9) * unit, 12)


def right_or_wrong(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    out = np.empty((*truth.shape, 3), dtype=np.uint8)
    out[:] = picture.NOTHING
    out[(truth > 0) & (truth == pred)] = RIGHT
    out[(truth > 0) & (truth != pred)] = WRONG
    return out


# ------------------------------------------------------------------------------ the page


def about(doc: dict) -> dict:
    """What the page needs to know before it asks for pictures."""
    methods = [p for p in doc["pictures"] if p["kind"] != "truth"]
    keys = ("kind", "task", "cut", "scenes", "bands", "scale", "left_out", "unit")
    out = {"state": "ok", **{k: doc.get(k) for k in keys}, "shown": _default(methods),
           "methods": [{k: p.get(k) for k in ("id", "name", "kind", "scores")} for p in methods]}  # fmt: skip
    if doc["kind"] == "cube":
        out["images"] = [{k: i[k] for k in ("scene", "region", "row", "col", "height", "width")}
                         for i in doc["images"]]  # fmt: skip
        out["wavelengths"] = doc.get("wavelengths")
    else:
        out["classes"] = class_table(doc)
    return out


def class_table(doc: dict) -> dict:
    """The accuracy of every class of every method, then OA, AA and kappa. The three last ones are the means of
    the leaderboard (`table`), else those of the picture. `seed0`: the methods whose class rows are from the
    run with seed 0 alone although the leaderboard has more runs."""
    methods = [p for p in doc["pictures"] if p["kind"] != "truth"]
    truth = view._arrays(doc["pictures"][0]["path"])["values"]
    rows, seed0 = [], []
    got = {}
    for p in methods:
        runs = (p.get("table") or {}).get("runs") or 1
        if p.get("per_class"):
            got[p["id"]] = p["per_class"]
            alone = p.get("per_class_runs", 1) < runs
        else:
            values = view._arrays(p["path"])["values"]
            got[p["id"]] = [_share(values, truth, k) for k in range(len(doc["classes"]))]
            alone = runs > 1
        if alone:
            seed0.append(p["id"])
    for k, c in enumerate(doc["classes"]):
        rows.append({**c, "color": "#{:02x}{:02x}{:02x}".format(*picture.class_colour(k + 1)),
                     "swatch": picture.data_uri(np.full((8, 8, 3), picture.class_colour(k + 1), dtype=np.uint8)),
                     "cells": {i: v[k] for i, v in got.items()}})  # fmt: skip
    totals = []
    for key, name in (("accuracy", "OA"), ("balanced_accuracy", "AA"), ("kappa", "kappa")):
        cells = {}
        for p in methods:
            table = p.get("table") or {}
            known = key in table
            cells[p["id"]] = {"mean": table[key] if known else p["scores"].get(key),
                              "std": table.get("spread") if key == "accuracy" and (table.get("runs") or 1) > 1 else None}  # fmt: skip
        totals.append({"name": name, "cells": cells})
    runs = {p["id"]: (p.get("table") or {}).get("runs") or 1 for p in methods}
    return {"rows": rows, "totals": totals, "seed0": seed0, "runs": runs}


def _share(values: np.ndarray, truth: np.ndarray, k: int) -> dict:
    at = truth == k
    return {"mean": float((values[at] == k).mean()) if at.any() else None, "std": None}


def start(scene: Scene) -> list[int]:
    """The pixel to begin with: the one nearest to the middle of the part that has something to show."""
    truth = scene.cut(scene.full(scene.truth))
    r, c, h, w = scene.box
    there = np.argwhere(np.isfinite(truth[:, :, 0]) if scene.cube else truth > 0)
    if not len(there):
        return [r + h // 2, c + w // 2]
    y, x = there[int(np.argmin(np.abs(there - (h // 2, w // 2)).sum(1)))]
    return [r + int(y), c + int(x)]


def pictures(scene: Scene) -> dict:
    """The panels as addresses of PNG pictures, small enough for the page."""
    rows, top = scene.panels()
    r, c, h, w = scene.box
    step, out = 1, []
    for p in rows:
        small, step = picture.thin(p["rgb"], SIDE)
        row = {k: p[k] for k in ("id", "name", "kind", "scores")} | {"src": picture.data_uri(small)}
        if "error" in p:
            row["error"] = picture.data_uri(picture.thin(p["error"], SIDE)[0])
        out.append(row)
    res = {
        "panels": out,
        "box": [r, c, h, w],
        "size": list(scene.size),
        "corner": list(scene.corner),
        "step": step,
        "start": start(scene),
    }
    if scene.cube:
        ramp = np.linspace(0, 1, 128)[None].repeat(6, 0)
        res |= {"top": top, "ramp": picture.data_uri(picture.heat(ramp, 1.0)), "bands": scene.bands_text(),
                "band": scene.band}  # fmt: skip
    return res


def _angle(a: np.ndarray, b: np.ndarray) -> float | None:
    """The spectral angle in degrees; None for a spectrum of zeros."""
    size = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.degrees(np.arccos(np.clip(float(a @ b) / size, -1, 1)))) if size > 0 else None


def pixel(scene: Scene, row: int, col: int) -> dict:
    """One pixel of the image: the spectra and the angle of every method, or the class each one gave."""
    row, col = _within(row, scene.size[0], "row"), _within(col, scene.size[1], "column")
    res = {
        "row": row,
        "col": col,
        "scene_row": scene.corner[0] + row,
        "scene_col": scene.corner[1] + col,
    }
    truth = scene.full(scene.truth)[row, col]
    if not scene.cube:
        return {**res, "empty": not truth, "truth": _class_name(scene.doc, truth),
                "rows": [{"id": p["id"], "name": p["name"], "class": _class_name(scene.doc, got := scene.full(p)[row, col]),
                          "right": bool(got == truth)} for p in scene.shown] if truth else []}  # fmt: skip
    if not np.isfinite(truth).all():
        return {**res, "empty": True, "rows": []}
    unit = lambda x: x.astype(np.float64) * scene.doc["hi"] + scene.doc["lo"]
    lines, rows = [("truth", unit(truth))], []
    for p in scene.shown:
        s = scene.full(p)[row, col]
        lines.append((p["name"], unit(s)))
        rows.append({"id": p["id"], "name": p["name"], "angle": _angle(truth.astype(np.float64), s.astype(np.float64)),
                     "error": float(np.abs(unit(s) - unit(truth)).mean())})  # fmt: skip
    place = f"row {res['scene_row']}, column {res['scene_col']} of the scene"
    marks = _marks(scene)
    body = spectrum(lines, scene.doc.get("wavelengths"), marks, 0, 0, 640, 260)
    svg = plot.svg_doc(640, 260 + 16 * math.ceil(len(lines) / 3), body, title=f"Spectra at {place}")
    return {**res, "empty": False, "rows": rows, "svg": svg, "caption": f"Spectra at {place}."}


def _class_name(doc: dict, k: int) -> str:
    if not k:
        return ""
    c = doc["classes"][k - 1] if k <= len(doc["classes"]) else {"class": k}
    return f"{c['class']} {c['name']}" if c.get("name") else str(c["class"])


def _marks(scene: Scene) -> list[int]:
    """The style of the line of every method that is shown: the same whichever others are chosen."""
    return [i for i, p in enumerate(scene.methods) if p in scene.shown]


def style(i: int) -> dict:
    return {"stroke": plot.PALETTE[i % len(plot.PALETTE)], "dash": DASHES[i % len(DASHES)], "width": 1.4}  # fmt: skip


def spectrum(lines, waves, marks, x: float, y: float, width: float, height: float, ink: str = "currentColor",
             muted: str = "currentColor") -> list[str]:  # fmt: skip
    """The spectra (`lines`: [(name, values)], the truth first) as SVG elements in a box, with a legend of three
    columns under it. The x axis has the wavelengths, else the numbers of the bands."""
    bands: Any = (
        np.arange(1, len(lines[0][1]) + 1) if waves is None else np.asarray(waves, dtype=float)
    )
    order = np.argsort(bands, kind="stable")
    low, high = min(float(v.min()) for _, v in lines), max(float(v.max()) for _, v in lines)
    ticks = plot.nice_ticks(low, high, 4)
    low, high = min(low, ticks[0]), max(high, ticks[-1])
    left, right, up, down = x + 58, x + width - 8, y + 8, y + height - 34
    px = lambda b: plot.scale_linear(float(b), float(bands.min()), float(bands.max()), left, right)
    py = lambda v: plot.scale_linear(float(v), low, high, down, up)
    out = []
    for v in ticks:
        out.append(plot.line(left, py(v), right, py(v), stroke=muted, width=0.3))
        out.append(plot.text(left - 5, py(v) + 3, f"{v:g}", anchor="end", size=10, fill=ink))
    for b in plot.nice_ticks(float(bands.min()), float(bands.max()), 6):
        if bands.min() <= b <= bands.max():
            out.append(plot.line(px(b), down, px(b), down + 4, stroke=ink))
            out.append(plot.text(px(b), down + 15, f"{b:g}", anchor="middle", size=10, fill=ink))
    out.append(plot.line(left, down, right, down, stroke=ink))
    label = "band" if waves is None else "wavelength" + (" (nm)" if bands.max() >= 100 else " (um)")
    out.append(plot.text((left + right) / 2, down + 29, label, anchor="middle", size=11, fill=ink))
    styles = [{"stroke": ink, "dash": "", "width": 2.0}, *(style(i) for i in marks)]
    for k in [*range(1, len(lines)), 0]:  # the truth on top
        out.append(plot.polyline([(px(bands[i]), py(lines[k][1][i])) for i in order], **styles[k]))
    third = (width - 20) / 3
    for k, (name, _) in enumerate(lines):
        a, b = x + 10 + (k % 3) * third, y + height + 10 + 16 * (k // 3)
        out.append(plot.line(a, b - 3, a + 26, b - 3, **styles[k]))
        out.append(plot.text(a + 31, b, _short(name, 30), size=10, fill=ink))
    return out


def _short(name: str, most: int) -> str:
    """Names often differ only at their end, so the middle goes."""
    end = (most - 3) // 2
    return name if len(name) <= most else name[: most - 3 - end] + "..." + name[len(name) - end :]


def _lines(name: str, most: int) -> list[str]:
    """The whole name in lines of at most `most` letters, broken after `_`, `-`, `:` or a space when it can be."""
    out = []
    while len(name) > most:
        at = max(name.rfind(c, 0, most) for c in "_-: ") + 1 or most
        out.append(name[:at].rstrip())
        name = name[at:]
    return [*out, name]


def _caption(p: dict, name: list[str], x: float, y: float) -> list[str]:
    out = [
        plot.text(x, y + 13 + 12 * k, part, anchor="middle", size=11, fill=INK)
        for k, part in enumerate(name)
    ]
    return [
        *out,
        plot.text(
            x, y + 13 + 12 * len(name), numbers(p["scores"]), anchor="middle", size=10, fill=GREY
        ),
    ]


# ------------------------------------------------------------------------------ the figure of a paper

PAGE = 643.0  # 17 cm at 96 pixels per inch
INK, GREY = "#111827", "#64748b"
COLUMNS = 5
GAP = 8.0


def numbers(scores: dict) -> str:
    """The scores under a picture."""
    if scores.get("psnr") is not None:
        sam = f", {scores['sam']:.2f} deg" if scores.get("sam") is not None else ""
        return f"{scores['psnr']:.2f} dB{sam}"
    return f"OA {100 * scores['accuracy']:.1f} %" if scores.get("accuracy") is not None else ""


def _img(rgb: np.ndarray, x: float, y: float, w: float, h: float) -> str:
    return (f'<image x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" preserveAspectRatio="none" '
            f'image-rendering="pixelated" href="{picture.data_uri(rgb)}"/>')  # fmt: skip


def figure(scene: Scene, at: tuple[int, int] | None = None) -> str:
    """One SVG, 17 cm wide: the pictures with their names and scores, under them the error maps with their
    scale (or right and wrong), and the spectra of the pixel `at`. Every picture has all its pixels."""
    rows, top = scene.panels()
    _, _, h, w = scene.box
    cols = min(COLUMNS, len(rows))
    side = min((PAGE - (cols - 1) * GAP) / cols, 210.0)
    tall = side * h / w
    if tall > 260:  # a narrow strip
        side, tall = side * 260 / tall, 260.0
    body: list[str] = []
    y = 4.0
    for start in range(0, len(rows), cols):
        line = rows[start : start + cols]
        names = [_lines(p["name"], int(side / 5.6)) for p in line]
        under = y + tall + 20 + 12 * max(map(len, names))
        ring: list[str] = []
        for k, p in enumerate(line):
            x = k * (side + GAP)
            if at is not None and scene.cube:
                ring = _marker(scene, at, x, y, side, tall)
            body += [
                _img(p["rgb"], x, y, side, tall),
                *ring,
                *_caption(p, names[k], x + side / 2, y + tall),
            ]
            if "error" in p:
                body.append(_img(p["error"], x, under, side, tall))
                body.append(plot.rect(x, under, side, tall, stroke=GREY, width=0.4))
        y = under + tall + 14
    body += _scale(scene, top, y)
    y += 38
    if at is not None:
        at = (_within(at[0], scene.size[0], "row"), _within(at[1], scene.size[1], "column"))
    if at is not None and scene.cube:
        got = [(p["name"], scene.full(p)[at]) for p in (scene.truth, *scene.shown)]
        if all(np.isfinite(v).all() for _, v in got):
            unit = lambda v: v.astype(np.float64) * scene.doc["hi"] + scene.doc["lo"]
            waves = scene.doc.get("wavelengths")
            body += spectrum(
                [(n, unit(v)) for n, v in got], waves, _marks(scene), 0, y, PAGE, 200, INK, GREY
            )
            y += 206 + 16 * math.ceil(len(got) / 3)
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {PAGE:g} {y:.0f}" width="17cm" '
            f'height="{17 * y / PAGE:.2f}cm" font-family="Helvetica,Arial,sans-serif" role="img">')  # fmt: skip
    white = plot.rect(0, 0, PAGE, y, fill="#ffffff")
    return "\n".join([head, "<title>Pictures of the test region</title>", white, *body, "</svg>"])


def _marker(scene: Scene, at, x: float, y: float, side: float, tall: float) -> list[str]:
    """A ring around the pixel of the spectra, when it lies in the part that is shown."""
    r, c, h, w = scene.box
    if not (r <= at[0] < r + h and c <= at[1] < c + w):
        return []
    cx, cy = x + (at[1] - c + 0.5) / w * side, y + (at[0] - r + 0.5) / h * tall
    return [plot.circle(cx, cy, 4, fill="none", stroke="#000000", width=2.2),
            plot.circle(cx, cy, 4, fill="none", stroke="#ffffff", width=1.0)]  # fmt: skip


def _scale(scene: Scene, top: float, y: float) -> list[str]:
    """What the colours of the second row mean."""
    if not scene.cube:
        out = []
        for x, colour, word in ((0, RIGHT, "right"), (90, WRONG, "wrong"), (190, picture.NOTHING, "no test pixel")):  # fmt: skip
            out.append(
                plot.rect(
                    x, y, 14, 10, fill="#{:02x}{:02x}{:02x}".format(*colour), stroke=GREY, width=0.4
                )
            )
            out.append(plot.text(x + 19, y + 9, word, size=10, fill=INK))
        return out
    ramp = picture.heat(np.linspace(0, 1, 256)[None], 1.0)
    what = (
        "mean absolute error over the bands"
        if scene.band is None
        else f"absolute error, {scene.bands_text()}"
    )
    return [_img(ramp, 0, y, 200, 9), plot.rect(0, y, 200, 9, stroke=GREY, width=0.4),
            plot.text(0, y + 21, "0", size=10, fill=INK), plot.text(200, y + 21, f"{top:g} and more", anchor="middle", size=10, fill=INK),
            plot.text(260, y + 9, what, size=10, fill=INK)]  # fmt: skip


def sheet(scene: Scene) -> bytes:
    """The picture panels alone as one PNG: the pictures in the first row, the error maps in the second, each
    pixel of a small region drawn as a square of whole pixels."""
    rows, _ = scene.panels()
    _, _, h, w = scene.box
    zoom = max(1, 240 // max(h, w))
    gap = 6
    out = np.full((2 * h * zoom + gap, len(rows) * (w * zoom + gap) - gap, 3), 255, dtype=np.uint8)
    for k, p in enumerate(rows):
        x = k * (w * zoom + gap)
        for y, rgb in ((0, p["rgb"]), (h * zoom + gap, p.get("error"))):
            if rgb is not None:
                out[y : y + h * zoom, x : x + w * zoom] = rgb.repeat(zoom, 0).repeat(zoom, 1)
    return picture.png(out)
