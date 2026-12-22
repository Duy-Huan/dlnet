"""Notebook bootstrap: the cells that make `from lib import ...` work and list missing packages."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

_PATH_CELL = """import sys
from pathlib import Path

# Put the project root (the folder that holds lib/) on sys.path, wherever this notebook lives.
ROOT = next(
    (p for p in [Path.cwd(), *Path.cwd().parents] if (p / "lib" / "MANIFEST.json").is_file()),
    Path.cwd(),
)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import lib
{imports}"""

_ENV_CELL = """# Lists the packages lib/ needs that are not installed, with the pip line to fix it.
lib.env_check()"""


def bootstrap_cells(
    packages: Sequence[str] = (), include_env_check: bool = True
) -> list[dict[str, Any]]:
    """Code cells (nbformat 4 dicts) for the top of a notebook of a project with a `lib/`."""
    imports = f"from lib import {', '.join(packages)}\n" if packages else ""
    sources = [_PATH_CELL.format(imports=imports).rstrip("\n")]
    if include_env_check:
        sources.append(_ENV_CELL)
    return [
        {
            "cell_type": "code",
            "metadata": {},
            "outputs": [],
            "execution_count": None,
            "source": src,
        }
        for src in sources
    ]


def bootstrap_percent(packages: Sequence[str] = (), include_env_check: bool = True) -> str:
    """The same cells as a `# %%` script (Jupytext, VS Code, Spyder)."""
    cells = bootstrap_cells(packages, include_env_check)
    return "\n\n".join(f"# %%\n{c['source']}" for c in cells) + "\n"
