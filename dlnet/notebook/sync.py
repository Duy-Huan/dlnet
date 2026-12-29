"""Percent-script (`example.py`) <-> Jupyter notebook (`example.ipynb`) sync.

`jupytext` and `nbformat` belong to the optional `notebook` extra (`pip install nbclient nbformat jupytext`).
Parsing percent cells and building an nbformat-v4 dictionary work in pure Python so linting and
static generation never require the extra; `py_to_ipynb` and `ipynb_to_py` require it and raise a
clear `MissingNotebookExtra` error when absent.
"""

from __future__ import annotations

import contextlib
import difflib
import importlib
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CELL_MARKER = re.compile(r"^#\s*%%(?:\s+(.*))?$")


class MissingNotebookExtra(ImportError):
    """Raised when an optional dependency from `dlnet[notebook]` is not installed."""


@dataclass(frozen=True)
class Cell:
    cell_type: str  # "code" | "markdown" | "raw"
    source: str


def _install_hint(missing: list[str]) -> str:
    """How to get the packages. DLNet is not on PyPI, so no hint may name a `dlnet` package there."""
    if getattr(sys, "frozen", False):
        return (
            "The installed DLNet program cannot load extra packages: run the lab without a notebook, "
            "with `dlnet run-script example.py` in its folder or Run on the dashboard's Examples page"
        )
    return "Install it with: pip install " + " ".join(missing)


def require_notebook_extra(*names: str) -> tuple[Any, ...]:
    """Import each optional notebook dependency or raise a clear install error."""
    loaded = []
    missing = []
    for name in names:
        try:
            loaded.append(importlib.import_module(name))
        except ImportError:
            missing.append(name)
    if missing:
        joined = ", ".join(missing)
        raise MissingNotebookExtra(
            f"Optional dependency ({joined}) is required for notebook sync/execution. "
            + _install_hint(missing)
        )
    return tuple(loaded)


def _strip_md_line(line: str) -> str:
    if line.startswith("# "):
        return line[2:]
    if line.startswith("#"):
        return line[1:]
    return line


# what can hold quotes on one line, before a triple quote opens a string over several lines
_PY_TOKEN = re.compile(r'''"""|\'\'\'|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|\#.*''')


def _open_string(line: str, quote: str) -> str:
    """The triple quote of the string that is open after `line`, `""` when none is; `quote` is the
    one that was open before it."""
    if not quote and line.lstrip()[:1] in ("%", "!"):  # a notebook magic or a shell line
        return ""
    pos = 0
    while True:
        if quote:
            end = re.compile(r"(?:\\.|[^\\])*?" + quote).match(line, pos)
            if end is None:
                return quote
            pos, quote = end.end(), ""
        token = _PY_TOKEN.search(line, pos)
        if token is None:
            return ""
        pos = token.end()
        if token[0] in ('"""', "'''"):
            quote = token[0]


def parse_percent(text: str) -> list[Cell]:
    """Parse a jupytext percent-format Python script into markdown, raw and code cells. A `# %%` line
    inside a triple-quoted string of a code cell is text of that string, as in jupytext."""
    cells: list[Cell] = []
    cur_type: str | None = None
    buf: list[str] = []
    quote = ""

    def flush() -> None:
        if cur_type is None:
            return
        body = "\n".join(buf).strip("\n")
        if cur_type != "code":
            body = "\n".join(_strip_md_line(ln) for ln in body.splitlines())
        if body.strip():
            cells.append(Cell(cur_type, body))

    for line in text.splitlines():
        m = None if quote else CELL_MARKER.match(line)
        if m:
            flush()
            tag = (m.group(1) or "").strip().lower()
            named = (kind for kind in ("markdown", "raw") if f"[{kind}]" in tag)
            cur_type = next(named, "code")
            buf = []
        else:
            if cur_type is None:
                cur_type = "code"
            buf.append(line)
            if cur_type == "code":
                quote = _open_string(line, quote)
    flush()
    return cells


def render_ipynb_from_percent(text: str) -> dict[str, Any]:
    """Build an nbformat v4.4 dictionary from a percent-format script (pure Python)."""
    nb_cells: list[dict[str, Any]] = []
    for c in parse_percent(text):
        src = c.source.splitlines(keepends=True)
        if c.cell_type != "code":
            nb_cells.append({"cell_type": c.cell_type, "metadata": {}, "source": src})
        else:
            nb_cells.append(
                {
                    "cell_type": "code",
                    "metadata": {},
                    "execution_count": None,
                    "outputs": [],
                    "source": src,
                }
            )
    return {
        "nbformat": 4,
        "nbformat_minor": 4,  # 4.5 wants an id in each cell
        "metadata": {
            "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
            "language_info": {"name": "python"},
        },
        "cells": nb_cells,
    }


def _keep_outputs(nb: Any, old: Any) -> None:
    """Give the code cells of `nb` the outputs of the same cells in `old`: same source, in the same
    order. A cell whose code changed stays without output: the old one is not its result."""

    def keys(book: Any) -> list[tuple[str, str]]:
        return [(c["cell_type"], "".join(c["source"])) for c in book["cells"]]

    match = difflib.SequenceMatcher(None, keys(old), keys(nb), autojunk=False)
    for a, b, size in match.get_matching_blocks():
        pairs = zip(old["cells"][a : a + size], nb["cells"][b : b + size], strict=True)
        for before, after in pairs:
            if after["cell_type"] == "code":
                after["outputs"] = before["outputs"]
                after["execution_count"] = before["execution_count"]


def py_to_ipynb(py_path: str | Path, out_path: str | Path | None = None) -> Path:
    """Sync a percent-format `example.py` to `example.ipynb` using jupytext + nbformat. A notebook
    that is there already keeps the outputs of the cells whose source did not change."""
    jupytext, nbformat = require_notebook_extra("jupytext", "nbformat")
    src = Path(py_path)
    dst = Path(out_path) if out_path is not None else src.with_suffix(".ipynb")
    nb = jupytext.read(src, fmt="py:percent")
    if dst.is_file():
        with contextlib.suppress(ValueError):  # not a notebook (any more): nothing to keep
            _keep_outputs(nb, nbformat.read(dst, as_version=4))
    nbformat.write(nb, dst)
    return dst


def ipynb_to_py(ipynb_path: str | Path, out_path: str | Path | None = None) -> Path:
    """Sync a Jupyter notebook `example.ipynb` back to percent-format `example.py`."""
    jupytext, nbformat = require_notebook_extra("jupytext", "nbformat")
    src = Path(ipynb_path)
    dst = Path(out_path) if out_path is not None else src.with_suffix(".py")
    nb = nbformat.read(src, as_version=4)
    jupytext.write(nb, dst, fmt="py:percent")
    return dst
