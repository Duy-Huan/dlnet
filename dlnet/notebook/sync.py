"""Percent-script (`example.py`) <-> Jupyter notebook (`example.ipynb`) sync.

`jupytext` and `nbformat` belong to the optional `notebook` extra (`pip install nbclient nbformat jupytext`).
Parsing percent cells and building an nbformat-v4 dictionary work in pure Python so linting and
static generation never require the extra; `py_to_ipynb` and `ipynb_to_py` require it and raise a
clear `MissingNotebookExtra` error when absent.
"""

from __future__ import annotations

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
    cell_type: str  # "code" | "markdown"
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


def parse_percent(text: str) -> list[Cell]:
    """Parse a jupytext percent-format Python script into markdown and code cells."""
    cells: list[Cell] = []
    cur_type: str | None = None
    buf: list[str] = []

    def flush() -> None:
        if cur_type is None:
            return
        body = "\n".join(buf).strip("\n")
        if cur_type == "markdown":
            body = "\n".join(_strip_md_line(ln) for ln in body.splitlines())
        if body.strip():
            cells.append(Cell(cur_type, body))

    for line in text.splitlines():
        m = CELL_MARKER.match(line)
        if m:
            flush()
            tag = (m.group(1) or "").strip().lower()
            cur_type = "markdown" if "[markdown]" in tag else "code"
            buf = []
        else:
            if cur_type is None:
                cur_type = "code"
            buf.append(line)
    flush()
    return cells


def render_ipynb_from_percent(text: str) -> dict[str, Any]:
    """Build an nbformat v4.4 dictionary from a percent-format script (pure Python)."""
    nb_cells: list[dict[str, Any]] = []
    for c in parse_percent(text):
        src = c.source.splitlines(keepends=True)
        if c.cell_type == "markdown":
            nb_cells.append({"cell_type": "markdown", "metadata": {}, "source": src})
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


def py_to_ipynb(py_path: str | Path, out_path: str | Path | None = None) -> Path:
    """Sync a percent-format `example.py` to `example.ipynb` using jupytext + nbformat."""
    jupytext, nbformat = require_notebook_extra("jupytext", "nbformat")
    src = Path(py_path)
    dst = Path(out_path) if out_path is not None else src.with_suffix(".ipynb")
    nb = jupytext.read(src, fmt="py:percent")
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
