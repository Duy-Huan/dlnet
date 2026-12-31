"""Core SVG figure type, colour-blind-safe palette, and layout primitives (stdlib only).

All plots in ``dlnet.toolbox.plot`` return a :class:`Figure` containing:
- ``.svg``: self-contained, well-formed SVG string with light/dark CSS variables and no inline JS;
- ``.data()``: deep copy of the exact numeric payload plotted;
- ``.caption``: English summary sentence generated directly from the plotted data;
- ``.save(path)``: writes the SVG, or a PDF page of it, to disk.

Palette follows Okabe & Ito (2008), "Color Universal Design (CUD): How to make figures and
presentations that are friendly to colorblind people".
"""

from __future__ import annotations

import copy
import html
import math
import re
from pathlib import Path
from typing import Any

from .pdf import pdf_from_svg, text_width

# Okabe & Ito (2008) colour-blind-safe qualitative palette (8 distinct colours)
PALETTE: tuple[str, ...] = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#F0E442",  # yellow
    "#332288",  # indigo
)

COLOR_POS = "#009E73"
COLOR_NEG = "#D55E00"
COLOR_WARN = "#E69F00"
COLOR_MUTED = "#64748b"

THEME_CSS = (
    ":root{"
    "--dlnet-bg:#ffffff;--dlnet-fg:#111827;--dlnet-muted:#64748b;"
    "--dlnet-grid:#e2e8f0;--dlnet-axis:#334155;--dlnet-band:#e2e8f0;"
    "--dlnet-panel:#f8fafc;--dlnet-font:Helvetica,Arial,sans-serif;"
    "}"
    "@media (prefers-color-scheme: dark){:root{"
    "--dlnet-bg:#0f172a;--dlnet-fg:#f1f5f9;--dlnet-muted:#94a3b8;"
    "--dlnet-grid:#1e293b;--dlnet-axis:#cbd5e1;--dlnet-band:#1e293b;"
    "--dlnet-panel:#1e293b;"
    "}}"
    "svg{background:var(--dlnet-bg);font-family:var(--dlnet-font);color:var(--dlnet-fg);}"
    ".title{fill:var(--dlnet-fg);font-size:14px;font-weight:bold;}"
    ".axis-label{fill:var(--dlnet-fg);font-size:11px;}"
    ".tick{fill:var(--dlnet-muted);font-size:10px;}"
    ".label{fill:var(--dlnet-fg);font-size:10px;}"
    ".muted{fill:var(--dlnet-muted);font-size:10px;}"
    ".grid{stroke:var(--dlnet-grid);stroke-width:1;}"
    ".axis{stroke:var(--dlnet-axis);stroke-width:1.2;}"
)


class Figure:
    """Self-contained SVG figure with reproducible numeric data and data-driven caption."""

    def __init__(self, svg: str, payload: dict[str, Any], caption: str) -> None:
        self._svg = svg
        self._payload = copy.deepcopy(payload)
        self._caption = caption

    @property
    def svg(self) -> str:
        return self._svg

    @property
    def caption(self) -> str:
        return self._caption

    def data(self) -> dict[str, Any]:
        """Return a deep copy of the plotted numbers."""
        return copy.deepcopy(self._payload)

    def to_bytes(self, kind: str) -> bytes:
        """The figure as a file of ``kind``, ``svg`` or ``pdf``."""
        return pdf_from_svg(self._svg) if kind == "pdf" else self._svg.encode("utf-8")

    def save(self, path: str | Path) -> Path:
        """Write the figure to ``path``: ``.svg``, or ``.pdf`` (a page for a paper, see ``pdf.py``)."""
        dest = Path(path)
        kind = dest.suffix.lower()
        if kind not in (".svg", ".pdf"):
            raise ValueError(f"unsupported figure format {dest.suffix!r}; use a .svg or .pdf path")
        data = self.to_bytes(kind[1:])
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        return dest


def esc(value: Any) -> str:
    """XML-escape text for safe embedding in SVG elements and attributes."""
    return html.escape(str(value), quote=True)


def _fmt_num(x: float) -> str:
    return f"{x:.1f}"


def scale_linear(val: float, d0: float, d1: float, r0: float, r1: float) -> float:
    """Map ``val`` linearly from domain [d0, d1] to range [r0, r1]."""
    if d1 == d0:
        return 0.5 * (r0 + r1)
    return r0 + (val - d0) / (d1 - d0) * (r1 - r0)


def nice_ticks(lo: float, hi: float, count: int = 5) -> list[float]:
    """Compute human-friendly tick locations covering [lo, hi] (Heckbert 1990 nice numbers)."""
    if lo > hi:
        lo, hi = hi, lo
    if lo == hi:
        return [float(lo)]
    span = hi - lo
    raw_step = span / max(1, count - 1)
    mag = 10.0 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag
    start = math.floor(lo / step) * step
    end = math.ceil(hi / step) * step
    ticks: list[float] = []
    cur = start
    while cur <= end + step * 1e-9:
        ticks.append(round(cur, 10))
        cur += step
    return ticks


def rect(
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fill: str = "none",
    stroke: str = "none",
    width: float = 1.0,
    rx: float = 0.0,
    opacity: float | None = None,
    cls: str = "",
) -> str:
    parts = [
        (
            f'<rect x="{_fmt_num(x)}" y="{_fmt_num(y)}" width="{_fmt_num(max(0.0, w))}" '
            f'height="{_fmt_num(max(0.0, h))}" fill="{esc(fill)}" stroke="{esc(stroke)}" '
            f'stroke-width="{width}"'
        )
    ]
    if rx:
        parts.append(f' rx="{rx}"')
    if opacity is not None:
        parts.append(f' opacity="{opacity}"')
    if cls:
        parts.append(f' class="{esc(cls)}"')
    parts.append("/>")
    return "".join(parts)


def line(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    *,
    stroke: str = "currentColor",
    width: float = 1.0,
    dash: str = "",
    cls: str = "",
) -> str:
    parts = [
        (
            f'<line x1="{_fmt_num(x1)}" y1="{_fmt_num(y1)}" '
            f'x2="{_fmt_num(x2)}" y2="{_fmt_num(y2)}" '
            f'stroke="{esc(stroke)}" stroke-width="{width}"'
        )
    ]
    if dash:
        parts.append(f' stroke-dasharray="{esc(dash)}"')
    if cls:
        parts.append(f' class="{esc(cls)}"')
    parts.append("/>")
    return "".join(parts)


def polyline(
    points: list[tuple[float, float]],
    *,
    stroke: str = "currentColor",
    width: float = 1.8,
    fill: str = "none",
    dash: str = "",
    cls: str = "",
) -> str:
    pts = " ".join(f"{_fmt_num(x)},{_fmt_num(y)}" for x, y in points)
    parts = [
        f'<polyline points="{pts}" fill="{esc(fill)}" stroke="{esc(stroke)}" stroke-width="{width}"'
    ]
    if dash:
        parts.append(f' stroke-dasharray="{esc(dash)}"')
    if cls:
        parts.append(f' class="{esc(cls)}"')
    parts.append("/>")
    return "".join(parts)


def circle(
    cx: float,
    cy: float,
    r: float,
    *,
    fill: str = "currentColor",
    stroke: str = "none",
    width: float = 1.0,
    opacity: float | None = None,
    cls: str = "",
) -> str:
    parts = [
        (
            f'<circle cx="{_fmt_num(cx)}" cy="{_fmt_num(cy)}" r="{r}" '
            f'fill="{esc(fill)}" stroke="{esc(stroke)}" stroke-width="{width}"'
        )
    ]
    if opacity is not None:
        parts.append(f' opacity="{opacity}"')
    if cls:
        parts.append(f' class="{esc(cls)}"')
    parts.append("/>")
    return "".join(parts)


def text(
    x: float,
    y: float,
    content: str,
    *,
    anchor: str = "start",
    size: int | None = None,
    weight: str = "",
    fill: str = "",
    cls: str = "",
    rotate: float = 0.0,
) -> str:
    parts = [f'<text x="{_fmt_num(x)}" y="{_fmt_num(y)}" text-anchor="{esc(anchor)}"']
    if size is not None:
        parts.append(f' font-size="{size}"')
    if weight:
        parts.append(f' font-weight="{esc(weight)}"')
    if fill:
        parts.append(f' fill="{esc(fill)}"')
    if cls:
        parts.append(f' class="{esc(cls)}"')
    if rotate:
        parts.append(f' transform="rotate({rotate} {_fmt_num(x)} {_fmt_num(y)})"')
    parts.append(f">{esc(content)}</text>")
    return "".join(parts)


def group(children: list[str], *, cls: str = "") -> str:
    open_tag = f'<g class="{esc(cls)}">' if cls else "<g>"
    return f"{open_tag}{''.join(children)}</g>"


_TEXT = re.compile(r'<text x="(\S+)" y="\S+" text-anchor="(\w+)"([^>]*)>([^<]*)<')
_SIZES = {"title": 14.0, "axis-label": 11.0}  # those of THEME_CSS; every other class has 10
_EDGE = 8  # free space beside a text that needs a wider page


def text_ends(element: str) -> list[tuple[float, float]]:
    """The left and right end of every line of text in ``element``; a turned label is as wide as it is high."""
    out = []
    for at, anchor, rest, content in _TEXT.findall(element):
        cls = (re.search(r'class="([^"]*)"', rest) or ["", ""])[1]
        size = float((re.search(r'font-size="([^"]*)"', rest) or [0, _SIZES.get(cls, 10.0)])[1])
        words, x = html.unescape(content), float(at)
        try:
            wide = text_width(words, size, cls == "title" or 'font-weight="bold"' in rest)
        except ValueError:  # letters the PDF fonts do not have: at most a square each
            wide = len(words) * size
        if "rotate(" in rest:
            out.append((x - size, x + size))
        else:
            start = x - {"start": 0.0, "middle": wide / 2, "end": wide}[anchor]
            out.append((start, start + wide))
    return out


def svg_doc(width: int, height: int, body: list[str], *, title: str = "") -> str:
    """Wrap SVG body elements into a standalone XML-valid SVG document. The page is made wider than ``width``
    where a long name or number would be cut at its edge."""
    ends = [e for part in body for e in text_ends(part)]
    x0 = min((math.floor(a) - _EDGE for a, _ in ends if a < 0), default=0)
    x1 = max((math.ceil(b) + _EDGE for _, b in ends if b > width), default=width)
    head = [
        (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0} 0 {x1 - x0} {height}" '
            f'width="{x1 - x0}" height="{height}" role="img">'
        ),
        f"<title>{esc(title)}</title>" if title else "",
        f"<style>{THEME_CSS}</style>",
        f'<rect x="{x0}" y="0" width="{x1 - x0}" height="{height}" fill="var(--dlnet-bg)"/>',
    ]
    return "\n".join([p for p in head if p] + body + ["</svg>"])
