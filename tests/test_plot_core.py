"""Tests for dlnet.toolbox.plot.core: Figure, colour-blind-safe palette, and SVG primitives."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from dlnet.toolbox.plot.core import (
    PALETTE,
    Figure,
    circle,
    esc,
    group,
    line,
    nice_ticks,
    polyline,
    rect,
    scale_linear,
    svg_doc,
    text,
)


def assert_valid_svg(svg: str) -> ET.Element:
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")
    lower = svg.lower()
    assert "<script" not in lower
    assert not re.search(r"\bon[a-z]+\s*=", lower)
    assert "--dlnet-bg" in svg
    assert "prefers-color-scheme: dark" in svg
    return root


def test_palette_is_colour_blind_safe_hex():
    assert len(PALETTE) >= 7
    assert len(set(PALETTE)) == len(PALETTE)
    for col in PALETTE:
        assert re.fullmatch(r"#[0-9a-fA-F]{6}", col)


def test_figure_properties_copy_and_save(tmp_path: Path):
    payload = {"values": [1.0, 2.0], "meta": {"n": 2}}
    svg = svg_doc(320, 180, [rect(10, 10, 50, 20, fill=PALETTE[0])], title="Demo")
    fig = Figure(svg=svg, payload=payload, caption="Two values plotted (n=2).")

    assert_valid_svg(fig.svg)
    assert fig.caption == "Two values plotted (n=2)."
    d = fig.data()
    assert d == payload
    d["values"].append(99.0)
    d["meta"]["n"] = 999
    assert fig.data() == {"values": [1.0, 2.0], "meta": {"n": 2}}

    out = tmp_path / "sub" / "demo.svg"
    saved = fig.save(out)
    assert saved == out
    assert out.read_text(encoding="utf-8") == fig.svg

    with pytest.raises(ValueError, match="\\.svg"):
        fig.save(tmp_path / "demo.png")


def test_svg_primitives_and_escaping():
    assert esc('<a & "b">') == "&lt;a &amp; &quot;b&quot;&gt;"
    r = rect(1, 2, 30, 40, fill="#0072B2", stroke="#000000", rx=3, opacity=0.5, cls="bar")
    assert 'class="bar"' in r and 'rx="3"' in r and 'opacity="0.5"' in r
    ln = line(0, 0, 10, 20, stroke="#D55E00", width=2, dash="4,2")
    assert 'stroke-dasharray="4,2"' in ln
    pl = polyline([(0, 1), (10, 5)], stroke="#009E73", width=1.5, dash="2,2", cls="curve")
    assert (
        'points="0.0,1.0 10.0,5.0"' in pl
        and 'stroke-dasharray="2,2"' in pl
        and 'class="curve"' in pl
    )
    pl_plain = polyline([(0, 1), (10, 5)], stroke="#009E73")
    assert "stroke-dasharray" not in pl_plain
    c = circle(5, 6, 3, fill="#CC79A7", stroke="#111111", cls="dot")
    assert 'r="3"' in c and 'stroke="#111111"' in c and 'class="dot"' in c
    t = text(10, 20, "A < B", anchor="middle", size=12, weight="bold", cls="lbl", rotate=-45)
    assert "A &lt; B" in t and "rotate(-45" in t and 'font-weight="bold"' in t
    g = group([r, ln, pl, c, t], cls="layer")
    svg = svg_doc(200, 100, [g], title="Primitives <test>")
    assert_valid_svg(svg)


def test_scale_linear_and_nice_ticks():
    assert scale_linear(5.0, 0.0, 10.0, 0.0, 100.0) == pytest.approx(50.0)
    assert scale_linear(5.0, 5.0, 5.0, 10.0, 90.0) == pytest.approx(50.0)

    ticks = nice_ticks(0.0, 1.0, count=5)
    assert ticks[0] <= 0.0 and ticks[-1] >= 1.0
    assert len(ticks) >= 3

    same = nice_ticks(3.5, 3.5, count=4)
    assert same == [3.5]

    rev = nice_ticks(10.0, 0.0, count=5)
    assert rev[0] <= 0.0 and rev[-1] >= 10.0

    small = nice_ticks(0.001, 0.009, count=4)
    assert small[0] <= 0.001 and small[-1] >= 0.009

    wide = nice_ticks(-12.0, 87.0, count=5)
    assert wide[0] <= -12.0 and wide[-1] >= 87.0


def test_a_page_grows_with_its_text_also_for_letters_the_pdf_fonts_do_not_have():
    from dlnet.toolbox.plot.core import text, text_ends

    assert text_ends(text(10, 5, "\u6c34\u7a3b", cls="label")) == [(10.0, 30.0)]
    assert 'viewBox="0 0 100 50"' in svg_doc(100, 50, [text(10, 5, "a")])
    assert 'viewBox="-18 0 131 50"' in svg_doc(100, 50, [text(10, 5, "\u6c34\u7a3b", anchor="end"), text(85, 5, "\u6c34\u7a3b")])  # fmt: skip
