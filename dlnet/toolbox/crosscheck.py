"""Cross-check status of the zoo ops, read from `THIRD_PARTY.md` (no hand-kept list).

`THIRD_PARTY.md` records, per source, a "Cross-check:" paragraph (the original code run against the
port with copied weights) and a "Verification" section with tables of ops compared with torchvision,
timm, smp, MONAI or the Mamba reference. `parse` turns that text into one record per op:

    {"status": "cross-checked" | "not cross-checked", "evidence": "<sentence>", "section": "<title>"}

An op is `cross-checked` only when the evidence names it: its own name or the name of the original it
is the port of (the first two columns of the section's table row) appears inside the section's
"Cross-check:" paragraph, or the op is the first column of a "Verification" table row. Everything else
is `not cross-checked`; that is the default, never an assumption of success. The result is stored in
`dlnet/data/crosscheck.json` by `scripts/gen_docs.py` (the repository file is not shipped in the
installed program) and `tests/test_toolbox_nn.py` fails when the stored copy is stale.

This module imports no torch: the generator passes the registered op names in.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

DATA = Path(__file__).resolve().parent.parent / "data" / "crosscheck.json"
NONE_RECORDED = "no comparison with the original is recorded in THIRD_PARTY.md"
_TICKS = re.compile(r"`([^`]+)`")
_CLASS = re.compile(
    r"^(?=.*[a-z])(?=.*[A-Z]).{4,}$|^[A-Z]{4,}[A-Za-z0-9]*$"
)  # DnCNN, GatedLinearAttention
_SENTENCE = re.compile(r"(?<=[.;])\s+")


def _tokens(text: str) -> set[str]:
    out: set[str] = set()
    for raw in _TICKS.findall(text):
        out.add(raw.strip())
        out.update(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", raw))
    return out


def _sections(text: str) -> list[tuple[str, list[str]]]:
    parts: list[tuple[str, list[str]]] = [("", [])]
    for line in text.splitlines():
        if line.startswith(("## ", "### ")):
            parts.append((line.lstrip("# ").strip(), []))
        else:
            parts[-1][1].append(line)
    return parts


def _rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for line in lines:
        if line.startswith("|") and not re.match(r"^\|[\s:|-]+\|?\s*$", line):
            rows.append([c.strip() for c in line.strip().strip("|").split("|")])
    return rows


def _paragraph(lines: list[str], start: str) -> str:
    for i, line in enumerate(lines):
        if start in line:
            para = [line[line.index(start) :]]
            for nxt in lines[i + 1 :]:
                if not nxt.strip():
                    break
                para.append(nxt)
            return " ".join(para)
    return ""


def _first_sentences(text: str, limit: int = 320) -> str:
    out = ""
    for s in _SENTENCE.split(text):
        if out and len(out) + len(s) > limit:
            break
        out = f"{out} {s}".strip()
    return out if len(out) <= limit + 80 else out[:limit].rsplit(" ", 1)[0] + " ..."


def parse(text: str, ops: Iterable[str]) -> dict[str, dict[str, str]]:
    """The cross-check record of every op in `ops`, read from the text of THIRD_PARTY.md."""
    names = set(ops)
    found: dict[str, dict[str, str]] = {}
    notes: dict[str, dict[str, str]] = {}
    partial: dict[str, dict[str, str]] = {}
    for title, lines in _sections(text):
        para = _paragraph(lines, "Cross-check:")
        rows = _rows(lines)
        if title == "Verification":
            for cells in rows:
                first = {t for t in _TICKS.findall(cells[0]) if t in names} if cells else set()
                for op in first:
                    found.setdefault(
                        op,
                        {
                            "status": "cross-checked",
                            "evidence": f"compared with {cells[1]}" if len(cells) > 1 else "",
                            "section": title,
                        },
                    )
            continue
        if not para:
            continue
        sentence = _first_sentences(para.removeprefix("Cross-check:").strip())
        if para.removeprefix("Cross-check:").strip().startswith("none"):
            for cells in rows:
                for op in (t for c in cells[1:2] for t in _tokens(c) if t in names):
                    notes[op] = {
                        "status": "not cross-checked",
                        "evidence": sentence,
                        "section": title,
                    }
            continue
        claim = " ".join(  # what was not ported or not taken is no evidence for anything
            x for x in _SENTENCE.split(para) if not x.lstrip("( ").startswith(("Not ", "not "))
        )
        named = _tokens(claim)
        words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", claim))
        hits = {n for n in named if n in names}
        section_only: set[str] = set()
        for cells in rows:
            head = {t for c in cells[:2] for t in _TICKS.findall(c)}
            head |= {w for w in re.findall(r"[A-Za-z0-9_]+", cells[0]) if _CLASS.match(w)}
            ops_here = {t for c in cells[1:2] for t in _TICKS.findall(c) if t in names}
            if head & (named | words):
                hits |= ops_here
            else:
                section_only |= ops_here
        for op in section_only - hits:
            partial.setdefault(
                op,
                {
                    "status": "not cross-checked",
                    "evidence": f"the section records a cross-check but does not name this op: {sentence}",
                    "section": title,
                },
            )
        for op in hits:
            found.setdefault(
                op, {"status": "cross-checked", "evidence": sentence, "section": title}
            )
    out: dict[str, dict[str, str]] = {}
    for op in sorted(names):
        out[op] = (
            found.get(op)
            or notes.get(op)
            or partial.get(op)
            or {
                "status": "not cross-checked",
                "evidence": NONE_RECORDED,
                "section": "",
            }
        )
    return out


def dumps(records: dict[str, dict[str, str]]) -> str:
    """The stored form: sorted, indented, ends with a newline (stable under regeneration)."""
    return json.dumps(records, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


def load() -> dict[str, dict[str, Any]]:
    """The stored records (an empty mapping when the data file is missing)."""
    if not DATA.is_file():
        return {}
    return json.loads(DATA.read_text(encoding="utf-8"))


def status_of(op: str) -> dict[str, str]:
    """The record of one op; an op the file does not know is `not cross-checked`."""
    return load().get(op) or {
        "status": "not cross-checked",
        "evidence": NONE_RECORDED,
        "section": "",
    }
