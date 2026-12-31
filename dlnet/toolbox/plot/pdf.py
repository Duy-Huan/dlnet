"""An SVG figure of DLNet as a PDF page for a paper, with the standard library alone.

`pdf_from_svg(svg)` takes the SVG our own figures use (`core.py`: rect, line, polyline, circle, text and
groups, with classes and the `--dlnet-*` colours of its style sheet) and `<image>` with the PNG of
`dlnet/picture.py`. The page is vector drawing in the light colours, 1 px of the figure = 0.75 pt.

What it does not know (an element, an attribute, a colour, a character without a glyph) is a ValueError
with its name: a figure for a paper must not lose a part without a word. The fonts are the standard ones of
every PDF reader (Helvetica, and Symbol for Greek and mathematics), so they are named and not embedded.

PDF: ISO 32000-1. Widths: Adobe Font Metrics of Helvetica, Helvetica-Bold and Symbol.
"""

from __future__ import annotations

import base64
import math
import re
import struct
import xml.etree.ElementTree as ET
import zlib
from typing import NamedTuple

PT = 0.75  # points of one CSS pixel
KAPPA = 0.5522847498  # the control points of a quarter circle
NUMBER = r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?"
NAMED = {"white": (1.0, 1.0, 1.0), "black": (0.0, 0.0, 0.0), "none": None, "transparent": None}
HREF = "{http://www.w3.org/1999/xlink}href"
# attributes that draw nothing: names, words for a screen reader, how pixels are smoothed
SILENT = re.compile(r"id|class|role|aria-.*|data-.*|image-rendering|shape-rendering|version")
# the properties a drawing may set, as an attribute, in a class or in `style`
PAINT = {"fill", "stroke", "stroke-width", "stroke-dasharray", "stroke-linecap", "stroke-linejoin",
         "opacity", "fill-opacity", "stroke-opacity", "font-size", "font-weight", "font-family", "text-anchor",
         "color", "background"}  # fmt: skip
OWN = ("opacity", "background")  # not handed down to the children
PLACE = {
    "svg": {"viewBox", "width", "height"},
    "g": set(),
    "rect": {"x", "y", "width", "height", "rx"},
    "line": {"x1", "y1", "x2", "y2"},
    "polyline": {"points"},
    "circle": {"cx", "cy", "r"},
    "text": {"x", "y"},
    "image": {"x", "y", "width", "height", "href", HREF, "preserveAspectRatio"},
}  # fmt: skip
CAPS = {"butt": 0, "round": 1, "square": 2}
JOINS = {"miter": 0, "round": 1, "bevel": 2}
START = {"fill": "black", "stroke": "none", "stroke-width": "1", "font-size": "16", "font-weight": "normal",
         "text-anchor": "start", "color": "black"}  # fmt: skip


def _widths(text: str) -> dict[int, int]:
    """The width of the codes 32 to 255 in thousandths of the size; 0: no character has this code."""
    return dict(enumerate(map(int, text.split()), 32))


def _symbols(text: str) -> dict[str, tuple[int, int]]:
    rows = (part.split(":") for part in text.split())
    return {char: (int(code), int(width)) for char, code, width in rows}


REGULAR = _widths(
    """
278 278 355 556 556 889 667 191 333 333 389 584 278 333 278 278 556 556 556 556 556 556 556 556
556 556 278 278 584 584 584 556 1015 667 667 722 722 667 611 778 722 278 500 667 556 833 722 778
667 778 722 667 611 722 667 944 667 667 611 278 278 278 469 556 333 556 556 500 556 556 278 556
556 222 222 500 222 833 556 556 556 556 333 500 278 556 500 722 500 500 500 334 260 334 584 0
556 0 222 556 333 1000 556 556 333 1000 667 333 1000 0 611 0 0 222 222 333 333 350 556 1000 333
1000 500 333 944 0 500 667 278 333 556 556 556 556 260 556 333 737 370 556 584 333 737 333 400
584 333 333 333 556 537 278 333 333 365 556 834 834 834 611 667 667 667 667 667 667 1000 722 667
667 667 667 278 278 278 278 722 722 778 778 778 778 778 584 778 722 722 722 722 667 667 611 556
556 556 556 556 556 889 500 556 556 556 556 278 278 278 278 556 556 556 556 556 556 556 584 611
556 556 556 556 500 556 500
    """
)
BOLD = _widths(
    """
278 333 474 556 556 889 722 238 333 333 389 584 278 333 278 278 556 556 556 556 556 556 556 556
556 556 333 333 584 584 584 611 975 722 722 722 722 667 611 778 722 278 556 722 611 833 722 778
667 778 722 667 611 722 667 944 667 667 611 333 278 333 584 556 333 556 611 556 611 556 333 611
611 278 278 556 278 889 611 611 611 611 389 556 333 611 556 778 556 556 500 389 280 389 584 0
556 0 278 556 500 1000 556 556 333 1000 667 333 1000 0 611 0 0 278 278 500 500 350 556 1000 333
1000 556 333 944 0 500 667 278 333 556 556 556 556 280 556 333 737 370 556 584 333 737 333 400
584 333 333 333 611 556 278 333 333 365 556 834 834 834 611 722 722 722 722 722 722 1000 722 667
667 667 667 278 278 278 278 722 722 778 778 778 778 778 584 778 722 722 722 722 667 667 611 556
556 556 556 556 556 889 556 556 556 556 556 278 278 278 278 611 611 611 611 611 611 611 584 611
611 611 611 611 556 611 556
    """
)
SYMBOL = _symbols(
    """
∀:34:713 ∃:36:549 ∋:39:439 ∗:42:500 −:45:549 ≅:64:549 Α:65:722 Β:66:667 Χ:67:722 Δ:68:612
Ε:69:611 Φ:70:763 Γ:71:603 Η:72:722 Ι:73:333 ϑ:74:631 Κ:75:722 Λ:76:686 Μ:77:889 Ν:78:722
Ο:79:722 Π:80:768 Θ:81:741 Ρ:82:556 Σ:83:592 Τ:84:611 Υ:85:690 ς:86:439 Ω:87:768 Ξ:88:645
Ψ:89:795 Ζ:90:611 ∴:92:863 ⊥:94:658 α:97:631 β:98:549 χ:99:549 δ:100:494 ε:101:439 φ:102:521
γ:103:411 η:104:603 ι:105:329 ϕ:106:603 κ:107:549 λ:108:549 μ:109:576 ν:110:521 ο:111:549
π:112:549 θ:113:521 ρ:114:549 σ:115:603 τ:116:439 υ:117:576 ϖ:118:713 ω:119:686 ξ:120:493
ψ:121:686 ζ:122:494 ∼:126:549 ϒ:161:620 ′:162:247 ≤:163:549 ⁄:164:167 ∞:165:713 ƒ:166:500
♣:167:753 ♦:168:753 ♥:169:753 ♠:170:753 ↔:171:1042 ←:172:987 ↑:173:603 →:174:987 ↓:175:603
°:176:400 ±:177:549 ″:178:411 ≥:179:549 ×:180:549 ∝:181:713 ∂:182:494 •:183:460 ÷:184:549
≠:185:549 ≡:186:549 ≈:187:549 …:188:1000 ↵:191:658 ℵ:192:823 ℑ:193:686 ℜ:194:795 ℘:195:987
⊗:196:768 ⊕:197:768 ∅:198:823 ∩:199:768 ∪:200:768 ⊃:201:713 ⊇:202:713 ⊄:203:713 ⊂:204:713
⊆:205:713 ∈:206:713 ∉:207:713 ∠:208:768 ∇:209:713 ∏:213:823 √:214:549 ⋅:215:250 ¬:216:713
∧:217:603 ∨:218:603 ⇔:219:1042 ⇐:220:987 ⇑:221:603 ⇒:222:987 ⇓:223:603 ◊:224:494 〈:225:329
∑:229:713 〉:241:329 ∫:242:274 ⌠:243:686 ⌡:245:686
    """
)


FONTS = ("Helvetica", "Helvetica-Bold", "Symbol")  # /F0, /F1, /F2


class Png(NamedTuple):
    cols: int
    rows: int
    data: bytes  # the compressed lines as they are in the file


def _n(x: float) -> str:
    """A number as PDF writes it: no exponent, no trailing zeros."""
    text = f"{x:.4f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def _number(text: str | None, what: str, default: float = 0.0) -> float:
    if text is None:
        return default
    if not re.fullmatch(NUMBER + "(?:px)?", text.strip()):
        raise ValueError(f"PDF: {what} {text!r} is not a number of pixels")
    return float(text.strip().removesuffix("px"))


def _side(root: ET.Element, name: str, default: float = 0.0) -> float:
    """A side of the whole figure in pixels: a page of a paper is also given in cm."""
    text = root.get(name, "").strip()
    if re.fullmatch(NUMBER + "cm", text):
        return float(text.removesuffix("cm")) * 96 / 2.54
    return _number(root.get(name), name, default)


def _declarations(text: str) -> dict[str, str]:
    pairs = (part.split(":", 1) for part in text.split(";") if part.strip())
    return {name.strip(): value.strip() for name, value in pairs}


def _style_sheet(text: str) -> dict[str, dict[str, str]]:
    """`{selector: properties}` of the light theme: what a media query sets is for a dark screen."""
    text = re.sub(r"@media[^{]*\{(?:[^{}]*\{[^{}]*\})*[^{}]*\}", "", text)
    rules: dict[str, dict[str, str]] = {}
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", text):
        selector = selector.strip()
        if not re.fullmatch(r":root|svg|\.[\w-]+", selector):
            raise ValueError(f"PDF: the style of {selector!r} is not known here")
        rules.setdefault(selector, {}).update(_declarations(body))
    return rules


def colour(value: str, variables: dict[str, str], current: str = "black") -> tuple | None:
    """`(r, g, b)` from 0 to 1, or None for no paint."""
    value = value.strip()
    if value == "currentColor":
        return colour(current, variables)
    if hit := re.fullmatch(r"var\((--[\w-]+)(?:\s*,\s*(.+))?\)", value):
        meant = variables.get(hit[1], hit[2])
        if meant is None:
            raise ValueError(f"PDF: the colour {hit[1]} has no value in the style of the figure")
        return colour(meant, variables)
    if value in NAMED:
        return NAMED[value]
    if hit := re.fullmatch(r"#([0-9a-fA-F]{6}|[0-9a-fA-F]{3})", value):
        digits = hit[1] if len(hit[1]) == 6 else "".join(2 * c for c in hit[1])
        return tuple(int(digits[i : i + 2], 16) / 255 for i in (0, 2, 4))
    if hit := re.fullmatch(r"rgb\(\s*(\d+)[\s,]+(\d+)[\s,]+(\d+)\s*\)", value):
        return tuple(min(int(x), 255) / 255 for x in hit.groups())
    raise ValueError(f"PDF: the colour {value!r} is not known here")


def _matrix(text: str) -> list[str]:
    """The operators of a `transform`."""
    out, rest = [], text
    for name, inside in re.findall(r"(\w+)\s*\(([^)]*)\)", text):
        v = [float(x) for x in re.findall(NUMBER, inside)]
        rest = re.sub(r"\w+\s*\([^)]*\)", "", rest, count=1)
        if name == "translate" and len(v) in (1, 2):
            rows = [(1, 0, 0, 1, *(v + [0])[:2])]
        elif name == "scale" and len(v) in (1, 2):
            rows = [(v[0], 0, 0, v[-1], 0, 0)]
        elif name == "matrix" and len(v) == 6:
            rows = [tuple(v)]
        elif name == "rotate" and len(v) in (1, 3):
            c, s = math.cos(math.radians(v[0])), math.sin(math.radians(v[0]))
            x, y = v[1:] or (0, 0)
            rows = [(1, 0, 0, 1, x, y), (c, s, -s, c, 0, 0), (1, 0, 0, 1, -x, -y)]
        else:
            raise ValueError(f"PDF: the transform {name}({inside}) is not known here")
        out += [" ".join(map(_n, row)) + " cm" for row in rows]
    if rest.strip(" ,\n"):
        raise ValueError(f"PDF: the transform {text!r} is not known here")
    return out


def _runs(text: str, bold: bool) -> list[tuple[int, bytes, int]]:
    """`(font, bytes, width)` of the pieces of a line: Helvetica as far as it goes, Symbol for the rest."""
    table = BOLD if bold else REGULAR
    out: list[tuple[int, bytes, int]] = []
    for char in text:
        code = char.encode("cp1252", "ignore")
        if code and table.get(code[0]):
            font, width = int(bold), table[code[0]]
        elif char in SYMBOL:
            font, width = 2, SYMBOL[char][1]
            code = bytes([SYMBOL[char][0]])
        else:
            raise ValueError(f"PDF: the standard fonts have no {char!r} (U+{ord(char):04X}): write it "
                             "in other letters, or save the figure as .svg")  # fmt: skip
        if out and out[-1][0] == font:
            out[-1] = (font, out[-1][1] + code, out[-1][2] + width)
        else:
            out.append((font, code, width))
    return out


def text_width(text: str, size: float, bold: bool = False) -> float:
    """How long a line of text is, in the unit of `size`."""
    return sum(w for _, _, w in _runs(text, bold)) * size / 1000


def _string(raw: bytes) -> str:
    """A PDF string: octal for what is not plain ASCII."""
    return "(" + "".join(f"\\{c:03o}" if c < 32 or c > 126 or c in b"()\\" else chr(c) for c in raw) + ")"  # fmt: skip


def read_png(href: str) -> Png:
    """The picture of a `data:` address. A PDF reads the compressed lines of an 8-bit RGB PNG as they are."""
    kind, _, coded = href.partition(",")
    if kind != "data:image/png;base64":
        raise ValueError(f"PDF: the picture {href[:40]!r} is not a PNG inside the figure")
    raw = base64.b64decode(coded)
    if not raw.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("PDF: a picture says it is a PNG and is not")
    at, head, data = 8, (0, 0, 0, 0, 0, 0, 0), b""
    while at < len(raw):
        size, name = struct.unpack(">I4s", raw[at : at + 8])
        body = raw[at + 8 : at + 8 + size]
        if name == b"IHDR":
            head = struct.unpack(">IIBBBBB", body)
        data += body if name == b"IDAT" else b""
        at += size + 12
    cols, rows, depth, colours, _, _, interlaced = head
    if (depth, colours, interlaced) != (8, 2, 0):
        raise ValueError(f"PDF: a picture has {depth} bits and colour type {colours}{', interlaced' if interlaced else ''}; "
                         "only 8-bit RGB is taken (dlnet/picture.py makes it)")  # fmt: skip
    return Png(cols, rows, data)


class _Page:
    """The drawing operators of one figure, and the transparencies and pictures they name."""

    def __init__(self, rules: dict[str, dict[str, str]]):
        self.rules = rules
        self.variables = rules.get(":root", {})
        self.ops: list[str] = []
        self.alphas: dict[tuple[float, float], str] = {}
        self.pictures: dict[Png, str] = {}

    def look(self, el: ET.Element, tag: str, above: dict[str, str]) -> dict[str, str]:
        """The properties of an element: from its parent, its attributes, its classes and its `style`."""
        own: dict[str, str] = {}
        for name, value in el.attrib.items():
            if name in PAINT:
                own[name] = value
            elif name not in PLACE[tag] | {"transform", "style"} and not SILENT.fullmatch(name):
                raise ValueError(f"PDF: the attribute {name!r} of <{tag}> is not known here")
        for name in el.get("class", "").split():
            own.update(self.rules.get("." + name, {}))
        own.update(_declarations(el.get("style", "")))
        if strange := sorted(set(own) - PAINT):
            raise ValueError(f"PDF: the property {strange[0]!r} of <{tag}> is not known here")
        return {**{k: v for k, v in above.items() if k not in OWN}, **own}

    def colour(self, look: dict[str, str], name: str) -> tuple | None:
        return colour(look[name], self.variables, look["color"])

    def alpha(self, look: dict[str, str]) -> None:
        whole = _number(look.get("opacity"), "opacity", 1.0)
        pair = tuple(round(min(max(whole * _number(look.get(k), k, 1.0), 0.0), 1.0), 4)
                     for k in ("fill-opacity", "stroke-opacity"))  # fmt: skip
        if pair != (1.0, 1.0):
            name = self.alphas.setdefault((pair[0], pair[1]), f"G{len(self.alphas)}")
            self.ops.append(f"/{name} gs")

    def paint(self, look: dict[str, str], shape: list[str], line_only: bool = False) -> None:
        """Fill and stroke a path as its look says."""
        fill = None if line_only else self.colour(look, "fill")
        stroke, width = self.colour(look, "stroke"), _number(look["stroke-width"], "stroke-width")
        stroke = stroke if width > 0 else None
        if not fill and not stroke:
            return
        self.ops.append("q")
        self.alpha(look)
        if fill:
            self.ops.append(" ".join(map(_n, fill)) + " rg")
        if stroke:
            self.ops += [" ".join(map(_n, stroke)) + " RG", f"{_n(width)} w"]
            for name, table, op in (("stroke-linecap", CAPS, "J"), ("stroke-linejoin", JOINS, "j")):
                if name in look:
                    if look[name] not in table:
                        raise ValueError(f"PDF: {name} {look[name]!r} is not known here")
                    self.ops.append(f"{table[look[name]]} {op}")
            dash = look.get("stroke-dasharray", "none")
            if dash != "none":
                parts = [_n(_number(x, "stroke-dasharray")) for x in re.split(r"[\s,]+", dash.strip())]  # fmt: skip
                self.ops.append(f"[{' '.join(parts)}] 0 d")
        self.ops += [*shape, "B" if fill and stroke else "f" if fill else "S", "Q"]

    def draw(self, el: ET.Element, above: dict[str, str]) -> None:
        tag = el.tag.rpartition("}")[2]
        if tag in ("title", "desc", "style"):
            return
        if tag not in PLACE:
            raise ValueError(f"PDF: the element <{tag}> is not known here")
        look = self.look(el, tag, above)
        moved = _matrix(el.get("transform", ""))
        self.ops += ["q", *moved] if moved else []
        if tag in ("svg", "g"):
            if "opacity" in look:
                raise ValueError(
                    f"PDF: opacity on <{tag}> is not known here: give it to the shapes"
                )
            for child in el:
                self.draw(child, look)
        else:
            if len(el):
                raise ValueError(f"PDF: <{tag}> with elements inside is not known here")
            getattr(self, "_" + tag)(el, look)
        self.ops += ["Q"] if moved else []

    def _at(self, el: ET.Element, *names: str) -> list[float]:
        return [_number(el.get(n), n) for n in names]

    def _rect(self, el: ET.Element, look: dict[str, str]) -> None:
        x, y, w, h, r = self._at(el, "x", "y", "width", "height", "rx")
        if w <= 0 or h <= 0:
            return
        if r <= 0:
            return self.paint(look, [" ".join(map(_n, (x, y, w, h))) + " re"])
        rx, ry = min(r, w / 2), min(r, h / 2)
        kx, ky = rx * (1 - KAPPA), ry * (1 - KAPPA)
        x1, y1 = x + w, y + h
        steps = [((x + rx, y), "m"), ((x1 - rx, y), "l"), ((x1 - kx, y, x1, y + ky, x1, y + ry), "c"),
                 ((x1, y1 - ry), "l"), ((x1, y1 - ky, x1 - kx, y1, x1 - rx, y1), "c"),
                 ((x + rx, y1), "l"), ((x + kx, y1, x, y1 - ky, x, y1 - ry), "c"),
                 ((x, y + ry), "l"), ((x, y + ky, x + kx, y, x + rx, y), "c")]  # fmt: skip
        return self.paint(look, [*(" ".join(map(_n, p)) + f" {op}" for p, op in steps), "h"])

    def _line(self, el: ET.Element, look: dict[str, str]) -> None:
        x1, y1, x2, y2 = self._at(el, "x1", "y1", "x2", "y2")
        self.paint(look, [f"{_n(x1)} {_n(y1)} m", f"{_n(x2)} {_n(y2)} l"], line_only=True)

    def _polyline(self, el: ET.Element, look: dict[str, str]) -> None:
        v = [float(x) for x in re.findall(NUMBER, el.get("points", ""))]
        points = list(zip(v[::2], v[1::2], strict=True))
        steps = [f"{_n(x)} {_n(y)} {'l' if i else 'm'}" for i, (x, y) in enumerate(points)]
        if len(points) > 1:
            self.paint(look, steps)

    def _circle(self, el: ET.Element, look: dict[str, str]) -> None:
        x, y, r = self._at(el, "cx", "cy", "r")
        k = r * KAPPA
        if r > 0:
            curves = [(x + r, y + k, x + k, y + r, x, y + r), (x - k, y + r, x - r, y + k, x - r, y),
                      (x - r, y - k, x - k, y - r, x, y - r), (x + k, y - r, x + r, y - k, x + r, y)]  # fmt: skip
            self.paint(look, [f"{_n(x + r)} {_n(y)} m", *(" ".join(map(_n, c)) + " c" for c in curves), "h"])  # fmt: skip

    def _text(self, el: ET.Element, look: dict[str, str]) -> None:
        words, fill = " ".join((el.text or "").split()), self.colour(look, "fill")
        x, y = self._at(el, "x", "y")
        size = _number(look["font-size"], "font-size")
        weight = look["font-weight"]
        if weight not in ("normal", "bold", *(str(100 * i) for i in range(1, 10))):
            raise ValueError(f"PDF: font-weight {weight!r} is not known here")
        family = look.get("font-family", "sans-serif")
        family = self.variables.get(family.removeprefix("var(").removesuffix(")"), family)
        if "sans-serif" not in family:
            raise ValueError(f"PDF: the font {family!r} is not known here (only sans-serif)")
        share = {"start": 0.0, "middle": 0.5, "end": 1.0}.get(look["text-anchor"])
        if share is None:
            raise ValueError(f"PDF: text-anchor {look['text-anchor']!r} is not known here")
        if not words or not fill:
            return
        runs = _runs(words, weight not in ("normal", "100", "200", "300", "400", "500"))
        x -= share * sum(w for _, _, w in runs) * size / 1000
        self.ops.append("q")
        self.alpha(look)
        self.ops += [" ".join(map(_n, fill)) + " rg", "BT", f"1 0 0 -1 {_n(x)} {_n(y)} Tm"]
        for font, raw, _ in runs:
            self.ops += [f"/F{font} {_n(size)} Tf", f"{_string(raw)} Tj"]
        self.ops += ["ET", "Q"]

    def _image(self, el: ET.Element, look: dict[str, str]) -> None:
        picture = read_png(el.get("href") or el.get(HREF) or "")
        x, y, w, h = self._at(el, "x", "y", "width", "height")
        fit = el.get("preserveAspectRatio", "xMidYMid")
        if fit.removesuffix(" meet") == "xMidYMid":
            scale = min(w / picture.cols, h / picture.rows)
            x, y = x + (w - scale * picture.cols) / 2, y + (h - scale * picture.rows) / 2
            w, h = scale * picture.cols, scale * picture.rows
        elif fit != "none":
            raise ValueError(f"PDF: preserveAspectRatio {fit!r} is not known here")
        name = self.pictures.setdefault(picture, f"P{len(self.pictures)}")
        self.ops.append("q")
        self.alpha(look)
        self.ops += [f"{_n(w)} 0 0 {_n(-h)} {_n(x)} {_n(y + h)} cm", f"/{name} Do", "Q"]


def _stream(head: str, data: bytes) -> bytes:
    return f"<<{head} /Length {len(data)}>>\nstream\n".encode() + data + b"\nendstream"


def _file(objects: list[bytes]) -> bytes:
    """Objects 1, 2, ... (1 is the catalogue, the last one the information) as a PDF file."""
    out = b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n"
    places = []
    for i, body in enumerate(objects, 1):
        places.append(len(out))
        out += f"{i} 0 obj\n".encode() + body + b"\nendobj\n"
    table = "".join(f"{p:010d} 00000 n \n" for p in places)
    size = len(objects) + 1
    return out + (f"xref\n0 {size}\n0000000000 65535 f \n{table}trailer\n<</Size {size} /Root 1 0 R "
                  f"/Info {size - 1} 0 R>>\nstartxref\n{len(out)}\n%%EOF\n").encode()  # fmt: skip


def pdf_from_svg(svg: str) -> bytes:
    """The figure as a PDF of one page. The same figure gives the same bytes: no date is written."""
    if "<!DOCTYPE" in svg or "<!ENTITY" in svg:
        raise ValueError("PDF: a figure with a document type is not taken")
    root = ET.fromstring(svg)
    tags = {tag: [e.text or "" for e in root.iter() if e.tag.rpartition("}")[2] == tag] for tag in ("title", "style")}  # fmt: skip
    if root.tag.rpartition("}")[2] != "svg":
        raise ValueError(f"PDF: <{root.tag}> is not an SVG figure")
    box = [float(x) for x in re.findall(NUMBER, root.get("viewBox", ""))]
    if len(box) != 4:
        box = [0.0, 0.0, _side(root, "width"), _side(root, "height")]
    if min(box[2:]) <= 0:
        raise ValueError("PDF: the figure has no size (viewBox, or width and height)")
    # a width of another shape than the viewBox leaves an empty border in a browser; a page has none
    scale = PT * _side(root, "width", box[2]) / box[2]
    page = _Page(_style_sheet("".join(tags["style"])))
    page.draw(root, {**START, **page.rules.get("svg", {})})
    height = scale * box[3]
    ops = [f"{_n(scale)} 0 0 {_n(-scale)} {_n(-scale * box[0])} {_n(height + scale * box[1])} cm", "4 M", *page.ops]  # fmt: skip
    first = 5 + len(FONTS)  # the number of the first picture
    fonts = "".join(f"/F{i} {5 + i} 0 R" for i in range(len(FONTS)))
    states = "".join(f"/{n}<</ca {_n(a)} /CA {_n(b)}>>" for (a, b), n in page.alphas.items())
    pictures = "".join(f"/{n} {first + i} 0 R" for i, n in enumerate(page.pictures.values()))
    objects = [
        b"<</Type /Catalog /Pages 2 0 R>>",
        b"<</Type /Pages /Kids [3 0 R] /Count 1>>",
        (f"<</Type /Page /Parent 2 0 R /MediaBox [0 0 {_n(scale * box[2])} {_n(height)}] /Contents 4 0 R /Resources "
         f"<</Font <<{fonts}>> /ExtGState <<{states}>> /XObject <<{pictures}>>>>>>").encode(),
        _stream("/Filter /FlateDecode", zlib.compress("\n".join(ops).encode("ascii"), 9)),
        *(f"<</Type /Font /Subtype /Type1 /BaseFont /{f}{'' if f == 'Symbol' else ' /Encoding /WinAnsiEncoding'}>>".encode()
          for f in FONTS),
        *(_stream(f"/Type /XObject /Subtype /Image /Width {p.cols} /Height {p.rows} /ColorSpace /DeviceRGB "
                  "/BitsPerComponent 8 /Filter /FlateDecode "
                  f"/DecodeParms <</Predictor 15 /Colors 3 /BitsPerComponent 8 /Columns {p.cols}>>", p.data)
          for p in page.pictures),
    ]  # fmt: skip
    title = "".join(tags["title"][:1]).encode("utf-16-be").hex().upper()
    objects.append(f"<</Title <FEFF{title}> /Producer (DLNet)>>".encode())
    return _file(objects)
