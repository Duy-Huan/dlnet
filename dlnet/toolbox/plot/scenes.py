"""The paired difference of one network to every other method over the scenes of a benchmark suite.

One mark is one scene under one condition; a line below them is the interval over the scenes. The numbers,
the intervals and whether a cell is judged come from the suite (`dlnet/benchmark_suite_paper.py`): nothing
is tested here, so the figure cannot say more than the tables do.
"""

from __future__ import annotations

from typing import Any

from .core import (
    PALETTE,
    Figure,
    circle,
    line,
    nice_ticks,
    polyline,
    rect,
    scale_linear,
    svg_doc,
    text,
)
from .pdf import text_width

WIDTH = 700
LANE = 13  # the height of the marks of one condition
FG, MUTED = "var(--dlnet-fg)", "var(--dlnet-muted)"


def _mark(x: float, y: float, lane: int, colour: str, sure: bool | None) -> list[str]:
    """Filled: the interval of the cell leaves 0 out; hollow: it holds 0; a cross: not judged. The condition is
    the colour, the shape and the place in the row."""
    if sure is None:
        return [line(x - 3, y - 3, x + 3, y + 3, stroke=colour, width=1.5), line(x - 3, y + 3, x + 3, y - 3, stroke=colour, width=1.5)]  # fmt: skip
    fill = colour if sure else "var(--dlnet-bg)"
    if lane % 3 == 0:
        return [circle(x, y, 3.8, fill=fill, stroke=colour, width=1.5)]
    if lane % 3 == 1:
        return [rect(x - 3.4, y - 3.4, 6.8, 6.8, fill=fill, stroke=colour, width=1.5)]
    corners = [(x, y - 4.4), (x + 4.2, y + 3.2), (x - 4.2, y + 3.2), (x, y - 4.4)]
    return [polyline(corners, fill=fill, stroke=colour, width=1.5)]


def _whisker(at, low: float, high: float, y: float, colour: str) -> list[str]:
    lo, hi = at(low), at(high)
    return [line(lo, y, hi, y, stroke=colour, width=2.0), *(line(x, y - 3, x, y + 3, stroke=colour, width=1.5) for x in (lo, hi))]  # fmt: skip


def _single(rows: list[dict[str, Any]]) -> bool:
    """One scene: the interval over its samples is drawn, there is nothing over scenes."""
    return len({m["scene"] for r in rows for m in r["marks"]}) == 1


def _said(row: dict[str, Any], higher: bool, digits: int, single: bool) -> str:
    """The words at the end of a row: the interval, or in how many cells yours is ahead."""
    mark = row["marks"][0]
    held = {**mark, "estimate": mark["diff"]} if single and len(row["marks"]) == 1 else row
    if held.get("low") is not None:
        return _minus(
            f"{held['estimate']:+.{digits}f} [{held['low']:+.{digits}f}, {held['high']:+.{digits}f}]"
        )
    ahead = sum((m["diff"] > 0) == higher and m["diff"] != 0 for m in row["marks"])
    return f"ahead in {ahead} of {len(row['marks'])}"


def _minus(number: str) -> str:
    return number.replace("-", "−")


def _legend(conditions: list[str], y: float, judged: bool) -> tuple[list[str], float]:
    """The conditions, then the kinds of marks, and the line they end on; a line is wrapped when it is full."""
    items: list[tuple[str, int, str, bool | None]] = []
    for i, c in enumerate(conditions if len(conditions) > 1 else []):
        items.append((c, i, PALETTE[i % len(PALETTE)], True))
    if judged:
        items += [("95% interval of the cell without 0", 0, MUTED, True), ("with 0", 0, MUTED, False),
                  ("not judged", 0, MUTED, None)]  # fmt: skip
    out, x = [], 16.0
    for words, lane, colour, sure in items:
        wide = 14 + text_width(words, 10) + 30  # a browser may take a wider font
        if x > 16 and x + wide > WIDTH:
            x, y = 16.0, y + 15
        out += [*_mark(x + 4, y - 3.5, lane, colour, sure), text(x + 14, y, words, cls="label")]
        x += wide
    return out, y if items else y - 24


def _caption(own: str, metric: str, part: str, conditions: list[str], rows: list[dict], needed: int, judged: bool, single: bool) -> str:  # fmt: skip
    level = next((r["level"] for r in rows if r.get("low") is not None), None)
    out = [f"{own} minus each method, {metric} on {part}. One mark is one scene" + (" under one condition." if len(conditions) > 1 else ".")]  # fmt: skip
    if judged:
        out.append("Filled: the 95% paired interval over the samples of that cell leaves 0 out; hollow: it holds 0; cross: too "
                   "few independent samples or no record.")  # fmt: skip
    if single:
        return " ".join(
            [
                *out,
                "One scene only: the line is the interval over its samples and says nothing about other scenes.",
            ]
        )
    if level is not None:
        out.append(f"Line below the marks: the interval over the scenes that belongs to the signed-rank test ({100 * level:.1f}%), tick: its "
                   "estimate; the conditions of a scene are averaged first.")  # fmt: skip
    if any(r.get("low") is None for r in rows):
        out.append(f"No interval over the scenes with fewer than {needed} scenes.")
    return " ".join(out)


def scene_differences(
    rows: list[dict[str, Any]],
    *,
    own: str,
    metric: str,
    unit: str = "",
    higher_is_better: bool = True,
    digits: int = 2,
    part: str = "test",
    needed: int = 6,
) -> Figure:
    """`rows`: `{name, marks: [{scene, condition, diff, sure}], estimate, low, high, level}` per method, `diff` is
    yours minus the method. `sure` is None when the cell is not judged; `low` is None below `needed` scenes.
    A mark may have the `low` and `high` of its cell: they are drawn when there is one scene only."""
    if not rows:
        raise ValueError("scene_differences needs at least one method")
    conditions = list(dict.fromkeys(m["condition"] for r in rows for m in r["marks"]))
    judged = any(m["sure"] is not None for r in rows for m in r["marks"])
    single = _single(rows)
    said = [_said(r, higher_is_better, digits, single) for r in rows]
    left = max(90.0, min(230.0, 24 + max(text_width(r["name"], 10) for r in rows)))
    right = WIDTH - 20 - max(text_width(s, 10) for s in said)
    over = not single and any(r.get("low") is not None for r in rows)  # a line below the marks
    row_h, top = LANE * len(conditions) + (24 if over else 16), 46
    base = top + row_h * len(rows)
    held = [m for r in rows for m in r["marks"]] if single else rows
    ends = [m["diff"] for r in rows for m in r["marks"]]
    ends += [r[k] for r in held for k in ("low", "high") if r.get(k) is not None]
    ticks = nice_ticks(min(ends + [0.0]), max(ends + [0.0]), count=6)
    at = lambda v: scale_linear(v, ticks[0], ticks[-1], left, right)

    els = [text(16, 24, f"{own} minus each method, {metric} ({part})", cls="title")]
    step = ticks[1] - ticks[0] if len(ticks) > 1 else 1.0
    places = next((d for d in range(8) if abs(round(step, d) - step) < 1e-9), 8)
    for tk in ticks:
        els += [line(at(tk), top, at(tk), base, cls="grid"),
                text(at(tk), base + 15, _minus(f"{tk + 0.0:.{places}f}"), anchor="middle", cls="tick")]  # fmt: skip
    for i, (r, words) in enumerate(zip(rows, said, strict=True)):
        y = top + i * row_h
        if i:
            els.append(line(16, y, WIDTH - 12, y, cls="grid"))
        els.append(text(left - 10, y + row_h / 2 + 3, r["name"], anchor="end", cls="label"))
        els.append(text(right + 10, y + row_h / 2 + 3, words, cls="muted"))
        for m in r["marks"]:
            lane = conditions.index(m["condition"])
            sure = m["sure"] if judged else True  # without any record every mark is a plain dot
            my, colour = y + 8 + LANE * (lane + 0.5), PALETTE[lane % len(PALETTE)]
            if single and m.get("low") is not None:
                els += _whisker(at, m["low"], m["high"], my, colour)
            els += _mark(at(m["diff"]), my, lane, colour, sure)
        if over and r.get("low") is not None:
            my, x = y + row_h - 8, at(r["estimate"])
            els += [*_whisker(at, r["low"], r["high"], my, FG), line(x, my - 5, x, my + 5, stroke=FG, width=2.5)]  # fmt: skip
    els += [line(at(0), top, at(0), base, stroke="var(--dlnet-axis)", width=1.4, dash="4,3"), line(left, base, right, base, cls="axis")]  # fmt: skip
    sides = (f"{own} better", "the other better") if not higher_is_better else ("the other better", f"{own} better")  # fmt: skip
    foot = base + 34
    els += [text(at(0) - 16, foot, sides[0], anchor="end", cls="axis-label"), text(at(0) + 16, foot, sides[1], cls="axis-label"),
            polyline([(at(0) - 8, foot - 7), (at(0) - 12, foot - 4), (at(0) - 8, foot - 1)], stroke=FG, width=1.2),
            polyline([(at(0) + 8, foot - 7), (at(0) + 12, foot - 4), (at(0) + 8, foot - 1)], stroke=FG, width=1.2)]  # fmt: skip
    legend, end = _legend(conditions, foot + 24, judged)
    height = round(end + 14)
    unit_text = f"difference in {metric}" + (f" ({unit})" if unit else "")
    els.append(text(WIDTH - 12, 24, unit_text, anchor="end", cls="muted"))
    payload = {"own": own, "metric": metric, "unit": unit, "part": part, "higher_is_better": higher_is_better, "rows": rows}  # fmt: skip
    title = f"{own} minus each method, {metric} ({part})"
    return Figure(svg_doc(WIDTH, height, els + legend, title=title), payload,
                  _caption(own, metric, part, conditions, rows, needed, judged, single))  # fmt: skip
