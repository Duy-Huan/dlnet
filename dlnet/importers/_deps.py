"""Lazy loading of optional importer packages with one-line install guidance."""

from __future__ import annotations

import importlib
import importlib.util
import sys
from typing import Any

from ..cli_util import EXIT_DATA, CliError


def install_hint(pip_name: str) -> str:
    """One-line install command naming the exact Python environment that runs DLNet."""
    from .. import gpuenv

    if getattr(sys, "frozen", False):
        gpy = gpuenv.ready_python()
        if gpy:
            return f"install it in DLNet's GPU Python with: {gpy} -m pip install {pip_name}"
        return (
            f"the installed DLNet program bundles its own Python without pip; install "
            f'`pip install {pip_name}` (or `pip install "dlnet[import]"`) in a Python environment '
            f"or run `dlnet env setup` first"
        )
    if gpuenv.launcher():
        return f"install it in DLNet's GPU environment with: {sys.executable} -m pip install {pip_name}"
    return f"install it in this Python with: {sys.executable} -m pip install {pip_name}"


def missing_message(pip_name: str, purpose: str) -> str:
    """Single-line message for a missing optional package."""
    return f"{purpose} requires the optional package {pip_name}; {install_hint(pip_name)}"


def has(module: str) -> bool:
    """True when `module` can be imported without importing it yet."""
    top = module.split(".")[0]
    if top in sys.modules:
        return sys.modules[top] is not None
    return importlib.util.find_spec(top) is not None


def require(module: str, pip_name: str, purpose: str) -> Any:
    """Lazily import `module`, or raise a clear one-line CliError naming the package and Python."""
    try:
        return importlib.import_module(module)
    except ImportError:
        raise CliError(
            missing_message(pip_name, purpose), EXIT_DATA, error_id="E-DATA-UNUSABLE"
        ) from None
