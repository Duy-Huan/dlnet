"""An SVG figure as a PDF page (dlnet/toolbox/plot/pdf.py): the structure of the file is read here with a
small reader of its own; how the pages look was compared with a browser by eye (see upgrade/v2.22.0.md)."""

from __future__ import annotations

import re
import zlib

import numpy as np
import pytest

from dlnet import picture, ui_toolbox
from dlnet.toolbox.plot import PLOTS, core
from dlnet.toolbox.plot.pdf import _matrix, colour, pdf_from_svg, text_width


def read(pdf: bytes) -> dict[int, bytes]:
    """The objects of a PDF, found through its xref table; every offset and every length must hold."""
    assert pdf.startswith(b"%PDF-1.4\n") and pdf.endswith(b"%%EOF\n")
    at = int(re.search(rb"startxref\n(\d+)\n%%EOF\n$", pdf)[1])
    table = pdf[at:].split(b"\n")
    first, size = map(int, table[1].split())
    assert table[0] == b"xref" and first == 0 and table[2] == b"0000000000 65535 f "
    assert f"/Size {size} ".encode() in pdf[at:]
    out = {}
    for i in range(1, size):
        line = table[2 + i]
        assert len(line) == 19 and line.endswith(
            b" 00000 n "
        )  # with its newline 20 bytes, as the format asks
        start = int(line[:10])
        head = f"{i} 0 obj\n".encode()
        assert pdf[start:].startswith(head)
        body = pdf[start + len(head) :]
        if (size_ := re.match(rb"<<[^\n]*/Length (\d+)>>\nstream\n", body)) is not None:
            end = size_.end() + int(size_[1])
            assert body[end:].startswith(b"\nendstream\nendobj\n")
            out[i] = body[:end]
        else:
            out[i] = body[: body.index(b"\nendobj\n")]
    return out


def ops(pdf: bytes) -> list[str]:
    return zlib.decompress(read(pdf)[4].partition(b"stream\n")[2]).decode("ascii").split("\n")


def svg(*body: str, w=200, h=100, title="A figure") -> str:
    return core.svg_doc(w, h, list(body), title=title)


@pytest.mark.parametrize("name", sorted(PLOTS))
def test_every_figure_of_the_toolbox_is_a_page(name, tmp_path):
    fig = ui_toolbox.sample_figure(name)
    out = fig.save(tmp_path / "x.pdf")
    objects = read(out.read_bytes())
    width, height = map(int, re.search(r'viewBox="0 0 (\d+) (\d+)"', fig.svg).groups())
    box = re.search(rb"/MediaBox \[0 0 (\S+) (\S+)\]", objects[3])
    assert (float(box[1]), float(box[2])) == (0.75 * width, 0.75 * height)
    drawn = ops(out.read_bytes())
    assert drawn.count("q") == drawn.count("Q")
    assert drawn.count("BT") == len(
        [t for t in re.findall(r"<text[^>]*>([^<]*)<", fig.svg) if t.strip()]
    )
    assert out.read_bytes() == pdf_from_svg(fig.svg)  # the same figure, the same bytes


def test_shapes_colours_and_lines():
    got = ops(pdf_from_svg(svg(
        core.rect(10, 20, 30, 40, fill="var(--dlnet-axis)", stroke="#f00", width=2, opacity=0.5),
        core.line(1, 2, 3, 4, stroke="var(--dlnet-grid)", width=1.4, dash="4,3"),
        core.line(1, 2, 3, 5, cls="axis"),
        core.polyline([(0, 0), (5.5, 6)], stroke="rgb(0, 128, 255)"),
        core.circle(50, 50, 4, fill="none"),
        core.circle(50, 50, 4, fill="white", stroke="none"),
        core.rect(0, 0, 9, 8, fill="black", rx=20),
    )))  # fmt: skip
    text = "\n".join(got)
    assert got[0] == "0.75 0 0 -0.75 0 75 cm"  # the y axis of a page points up
    assert (
        "1 1 1 rg\n0 0 200 100 re\nf" in text
    )  # the light background, whatever the reader's screen
    assert "/G0 gs\n0.2 0.2549 0.3333 rg\n1 0 0 RG\n2 w\n10 20 30 40 re\nB" in text
    assert "0.8863 0.9098 0.9412 RG\n1.4 w\n[4 3] 0 d\n1 2 m\n3 4 l\nS" in text
    assert "0.2 0.2549 0.3333 RG\n1.2 w\n1 2 m\n3 5 l\nS" in text  # the class says how
    assert "0 0.502 1 RG\n1.8 w\n0 0 m\n5.5 6 l\nS" in text
    assert text.count("54 50 m") == 1  # a circle without paint is not drawn
    assert "4.5 0 m\n4.5 0 l" in text  # a radius is at most half the side
    assert (
        b"/G0<</ca 0.5 /CA 0.5>>" in read(pdf_from_svg(svg(core.circle(5, 5, 4, opacity=0.5))))[3]
    )


def test_text_is_text_with_its_place():
    pdf = pdf_from_svg(svg(
        core.text(100, 50, "PSNR (dB) \\ ü", anchor="end", cls="title"),
        core.text(100, 50, "a − β ≥ 0", anchor="middle", size=10),
        core.text(20, 30, "up", rotate=-90, cls="tick"),
        core.text(20, 30, "   "),
        core.text(20, 30, "unseen", fill="none"),
    ))  # fmt: skip
    text = "\n".join(ops(pdf))
    wide = 100 - text_width("PSNR (dB) \\ ü", 14, bold=True)
    assert f"1 0 0 -1 {wide:.4f}".rstrip("0").rstrip(".") in text
    assert "/F1 14 Tf\n(PSNR \\050dB\\051 \\134 \\374) Tj" in text
    # what Helvetica has not comes from Symbol, in the order of the line
    assert "/F0 10 Tf\n(a ) Tj\n/F2 10 Tf\n(-) Tj\n/F0 10 Tf\n( ) Tj\n/F2 10 Tf\n(b) Tj" in text
    assert "1 0 0 1 20 30 cm\n0 -1 1 0 0 0 cm\n1 0 0 1 -20 -30 cm" in text
    assert text.count("BT") == 3
    fonts = [read(pdf)[i] for i in (5, 6, 7)]
    assert b"/Helvetica /Encoding /WinAnsiEncoding" in fonts[0] and b"/Encoding" not in fonts[2]
    assert (
        text_width("−", 1000) == 549
        and text_width("i", 1000) == 222
        and text_width("€", 1000) == 556
    )
    assert "A figure".encode("utf-16-be").hex().upper().encode() in list(read(pdf).values())[-1]


def test_a_picture_is_kept_as_it_is_and_once():
    img = np.random.default_rng(0).integers(0, 255, (6, 12, 3), dtype=np.uint8)
    uri = picture.data_uri(img)
    pdf = pdf_from_svg(svg(
        f'<image x="10" y="10" width="60" height="60" href="{uri}" image-rendering="pixelated"/>',
        f'<image x="80" y="10" width="60" height="60" opacity="0.5" preserveAspectRatio="none" href="{uri}"/>',
        f'<image xmlns:xlink="http://www.w3.org/1999/xlink" width="12" height="6" xlink:href="{uri}"/>',
    ))  # fmt: skip
    objects = read(pdf)
    held = [o for o in objects.values() if b"/Subtype /Image" in o]
    assert len(held) == 1 and b"/P0 8 0 R" in objects[3] and objects[8] is held[0]
    assert b"/Width 12 /Height 6" in held[0] and b"/Predictor 15 /Colors 3" in held[0]
    lines = zlib.decompress(held[0].partition(b"stream\n")[2])
    assert lines == b"".join(b"\0" + row.tobytes() for row in img)
    text = "\n".join(ops(pdf))
    assert "60 0 0 -30 10 55 cm\n/P0 Do" in text  # its shape is kept, in the middle of its place
    assert "/G0 gs\n60 0 0 -60 80 70 cm\n/P0 Do" in text


def test_groups_hand_their_look_down():
    text = "\n".join(ops(pdf_from_svg(svg(
        '<g fill="#fff" stroke="none" transform="translate(5) scale(2)"><desc>words</desc>'
        '<rect width="3" height="2" style="fill:#000"/><rect y="4" width="3" height="2"/></g>',
        '<g stroke="black" stroke-linecap="round" stroke-linejoin="bevel" color="#f00">'
        '<line x2="4"/><line x2="5" stroke-width="0"/><line x2="6" stroke="currentColor"/></g>',
        '<polyline points="1,1"/><rect width="0" height="3"/><circle r="0"/>',
        '<text font-weight="600" x="1" y="2" fill-opacity="0.2">b</text>',
    ))))  # fmt: skip
    assert (
        "q\n1 0 0 1 5 0 cm\n2 0 0 2 0 0 cm\nq\n0 0 0 rg\n0 0 3 2 re\nf\nQ\nq\n1 1 1 rg\n0 4 3 2 re\nf\nQ\nQ"
        in text
    )
    assert "0 0 0 RG\n1 w\n1 J\n2 j\n0 0 m\n4 0 l\nS" in text
    assert "5 0 l" not in text and "1 0 0 RG\n1 w\n1 J\n2 j\n0 0 m\n6 0 l" in text
    assert "/F1 16 Tf\n(b) Tj" in text
    assert _matrix("matrix(1 0 0 1 2 3)") == ["1 0 0 1 2 3 cm"]
    assert _matrix("rotate(90)")[1] == "0 1 -1 0 0 0 cm"


def test_the_size_of_a_page():
    page = '<svg xmlns="http://www.w3.org/2000/svg" {}><rect x="1" width="5" height="5"/></svg>'
    media = lambda how: re.search(rb"MediaBox \[(.*?)\]", read(pdf_from_svg(page.format(how)))[3])[1]  # fmt: skip
    assert media('width="40" height="20px"') == b"0 0 30 15"
    assert media('viewBox="10 10 40 20" width="80"') == b"0 0 60 30"
    assert media('viewBox="0 0 40 20" width="2.54cm" height="1.27cm"') == b"0 0 72 36"
    assert (
        ops(pdf_from_svg(page.format('viewBox="10 10 40 20"')))[0] == "0.75 0 0 -0.75 -7.5 22.5 cm"
    )
    with pytest.raises(ValueError, match="no size"):
        pdf_from_svg(page.format(""))


@pytest.mark.parametrize(("body", "says"), [
    ("<path d='M0 0'/>", "<path>"),
    ("<text>a<tspan>b</tspan></text>", "<text> with elements"),
    ("<rect width='2' height='2' filter='url(#a)'/>", "'filter' of <rect>"),
    ("<rect width='2' height='2' style='mix-blend-mode:hue'/>", "'mix-blend-mode'"),
    ("<rect width='2' height='2' fill='tomato'/>", "'tomato'"),
    ("<rect width='2' height='2' fill='var(--nothing)'/>", "--nothing"),
    ("<rect width='50%' height='2'/>", "width '50%'"),
    ("<rect width='2' height='2' transform='skewX(3)'/>", "skewX"),
    ("<rect width='2' height='2' transform='nonsense'/>", "nonsense"),
    ("<line x2='4' stroke='black' stroke-linecap='odd'/>", "stroke-linecap 'odd'"),
    ("<g opacity='0.5'/>", "opacity on <g>"),
    ("<text>数</text>", r"U\+6570"),
    ("<text font-weight='heavy'>a</text>", "font-weight 'heavy'"),
    ("<text font-family='monospace'>a</text>", "'monospace'"),
    ("<text text-anchor='left'>a</text>", "text-anchor 'left'"),
    ("<style>rect.a{fill:red}</style>", "'rect.a'"),
    ("<image width='2' height='2' href='data/a.png'/>", "not a PNG inside"),
    ("<image width='2' height='2' href='data:image/png;base64,AAAA'/>", "and is not"),
])  # fmt: skip
def test_what_it_does_not_know_is_an_error_with_its_name(body, says):
    with pytest.raises(ValueError, match=says):
        pdf_from_svg(svg(body))


def test_only_the_pictures_a_page_can_hold():
    img = np.zeros((2, 2, 3), dtype=np.uint8)
    place = '<image width="2" height="2" preserveAspectRatio="{}" href="{}"/>'
    with pytest.raises(ValueError, match="xMinYMin slice"):
        pdf_from_svg(svg(place.format("xMinYMin slice", picture.data_uri(img))))
    grey = picture.png(img).replace(b"\x08\x02\x00\x00\x00", b"\x08\x00\x00\x00\x01")
    uri = "data:image/png;base64," + __import__("base64").b64encode(grey).decode()
    with pytest.raises(ValueError, match="colour type 0, interlaced"):
        pdf_from_svg(svg(place.format("none", uri)))


def test_not_a_figure():
    with pytest.raises(ValueError, match="document type"):
        pdf_from_svg('<!DOCTYPE svg [<!ENTITY a "b">]><svg/>')
    with pytest.raises(ValueError, match="<html> is not"):
        pdf_from_svg("<html/>")
    assert colour("var(--x, #fff)", {}) == (1.0, 1.0, 1.0) and colour("transparent", {}) is None


def test_the_command_writes_a_pdf(tmp_path, capsys):
    import json

    from dlnet import cli

    (tmp_path / "leaderboard.json").write_text(json.dumps({"metric": "score", "top_k": [
        {"name": "top1", "val_mean": 0.9, "val_std": 0.1, "n_runs": 2, "params": 10, "runs": {"val": [0.8, 1.0]}}]}))  # fmt: skip
    out = tmp_path / "fig" / "seeds.pdf"
    assert (
        cli.main(["plot", "show", "seed_variance", "--run", str(tmp_path), "--out", str(out)]) == 0
    )
    assert len(read(out.read_bytes())) == 8 and str(out) in capsys.readouterr().out
