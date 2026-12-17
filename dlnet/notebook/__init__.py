"""DLNet notebook package: baseline Colab notebooks (`baselines.py`) and the example/notebook
framework (`sync`, `template`, `runner`, `check`, `catalog`, `open_project`, `gitops_bridge`,
`data_fetch`).
"""

from __future__ import annotations

from pathlib import Path  # kept for callers/tests inspecting `notebook.Path`

from .baselines import (
    PLUGINS_ARRAYS,
    SUPPORT,
    cells,
    refresh_support,
    script,
    write,
)
from .catalog import (
    ALLOWED_FIELDS,
    NAME_RE,
    ExampleEntry,
    check_packaged_stale,
    discover_notebook_examples,
    generate_index_md,
    get_example,
    import_source,
    list_examples,
    pkg_examples_dir,
    register_example,
    show_example,
    sync_packaged_examples,
)
from .check import MAX_OUTPUT_BYTES, check_example, find_vietnamese
from .data_fetch import fetch_example_data
from .gitops_bridge import GitOpsUnavailableError, init_project_repo, setup_github
from .open_project import open_example
from .runner import collect_results, run_notebook
from .sync import (
    Cell,
    MissingNotebookExtra,
    ipynb_to_py,
    parse_percent,
    py_to_ipynb,
    render_ipynb_from_percent,
    require_notebook_extra,
)
from .template import (
    BOOTSTRAP_MARKER,
    REQUIRED_STEPS,
    benchmark_verdict,
    bootstrap_cell,
    format_results_sentence,
    skeleton,
)

__all__ = [
    "ALLOWED_FIELDS",
    "BOOTSTRAP_MARKER",
    "MAX_OUTPUT_BYTES",
    "NAME_RE",
    "PLUGINS_ARRAYS",
    "REQUIRED_STEPS",
    "SUPPORT",
    "Cell",
    "ExampleEntry",
    "GitOpsUnavailableError",
    "MissingNotebookExtra",
    "Path",
    "benchmark_verdict",
    "bootstrap_cell",
    "cells",
    "check_example",
    "check_packaged_stale",
    "collect_results",
    "discover_notebook_examples",
    "fetch_example_data",
    "find_vietnamese",
    "format_results_sentence",
    "generate_index_md",
    "get_example",
    "import_source",
    "init_project_repo",
    "ipynb_to_py",
    "list_examples",
    "open_example",
    "parse_percent",
    "pkg_examples_dir",
    "py_to_ipynb",
    "refresh_support",
    "register_example",
    "render_ipynb_from_percent",
    "require_notebook_extra",
    "run_notebook",
    "script",
    "setup_github",
    "show_example",
    "skeleton",
    "sync_packaged_examples",
    "write",
]
