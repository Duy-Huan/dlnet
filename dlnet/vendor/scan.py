"""Find what a project's scripts and notebooks use from `lib/` or from DLNet itself."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, field
from pathlib import Path

SKIP_DIRS = {"lib", "runs", "node_modules", "__pycache__", "venv", "env", "build", "dist"}


@dataclass
class Usage:
    scanned_files: int = 0
    uses: set[tuple[str, str]] = field(default_factory=set)  # (package, attribute)


def known_packages() -> set[str]:
    """Package names `lib/` can have: the toolbox domains, the zoo and the models."""
    from .. import toolbox

    return {*toolbox.domains(), "zoo", "models"}  # `nn` included, without importing torch


def _notebook_code(path: Path) -> list[str]:
    try:
        cells = json.loads(path.read_text(encoding="utf-8")).get("cells", [])
    except (ValueError, AttributeError):
        return []
    out = []
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        text = src if isinstance(src, str) else "".join(src)
        if text.lstrip().startswith("%%"):
            continue
        out.append(
            "\n".join("" if ln.lstrip().startswith(("%", "!")) else ln for ln in text.split("\n"))
        )
    return out


def uses_in_source(source: str, known: set[str]) -> set[tuple[str, str]]:
    """(package, attribute) pairs a Python source takes from `lib` or `dlnet.toolbox`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    alias: dict[str, str] = {}
    uses: set[tuple[str, str]] = set()
    nodes = list(ast.walk(tree))
    for node in nodes:
        if isinstance(node, ast.ImportFrom) and not node.level:
            parts = (node.module or "").split(".")
            depth = 1 if parts[0] == "lib" else 2 if parts[:2] == ["dlnet", "toolbox"] else 0
            if not depth:
                continue
            for a in node.names:
                if len(parts) == depth and a.name in known:
                    alias[a.asname or a.name] = a.name
                elif len(parts) > depth and parts[depth] in known:
                    uses.add((parts[depth], a.name))
        elif isinstance(node, ast.Import):
            for a in node.names:
                parts = a.name.split(".")
                if a.asname and parts[0] == "lib" and len(parts) == 2 and parts[1] in known:
                    alias[a.asname] = parts[1]
                elif (
                    a.asname
                    and parts[:2] == ["dlnet", "toolbox"]
                    and parts[2:3]
                    and parts[2] in known
                ):
                    alias[a.asname] = parts[2]
    for node in nodes:
        if not isinstance(node, ast.Attribute):
            continue
        base = node.value
        if isinstance(base, ast.Name) and base.id in alias:
            uses.add((alias[base.id], node.attr))
        elif (
            isinstance(base, ast.Attribute)
            and isinstance(base.value, ast.Name)
            and base.value.id == "lib"
            and base.attr in known
        ):
            uses.add((base.attr, node.attr))
    return uses


def scan_project(project: Path) -> Usage:
    """Scan the `.py` and `.ipynb` files of `project` (not lib/, runs/, venvs, dot-folders)."""
    known = known_packages()
    usage = Usage()
    for path in sorted(project.rglob("*")):
        rel = path.relative_to(project).parts
        if path.suffix not in (".py", ".ipynb") or not path.is_file():
            continue
        if any(p in SKIP_DIRS or p.startswith(".") for p in rel[:-1]):
            continue
        usage.scanned_files += 1
        if path.suffix == ".py":
            chunks = [path.read_text(encoding="utf-8", errors="replace")]
        else:
            chunks = _notebook_code(path)
        for chunk in chunks:
            usage.uses |= uses_in_source(chunk, known)
    return usage
