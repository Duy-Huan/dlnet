"""Lazy loading of optional importer packages with one-line install or conversion guidance."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from typing import Any

from ..cli_util import EXIT_DATA, CliError

_CONVERSION_HINTS: dict[str, str] = {
    "pyarrow": (
        "save the table as CSV first "
        "(python -c \"import pandas as pd; pd.read_parquet('data.parquet').to_csv('data.csv', index=False)\")"
    ),
    "nibabel": (
        "save the volumes as .npz first "
        '(python -c "import nibabel as nib, numpy as np; '
        "np.savez('vol.npz', vol=nib.load('scan.nii.gz').get_fdata(dtype='float32')[None], y=np.array([0]))\")"
    ),
}


def install_hint(pip_name: str) -> str:
    """One-line guidance tailored to the running environment (frozen, container, GPU venv, or pip)."""
    from .. import gpuenv

    if getattr(sys, "frozen", False):
        gpy = gpuenv.ready_python()
        if gpy:
            return f"install it in DLNet's GPU Python with: {gpy} -m pip install {pip_name}"
        conv = _CONVERSION_HINTS.get(pip_name)
        if conv:
            return (
                f"the installed DLNet program does not include {pip_name} (no pip inside the bundle): "
                f"{conv}, or use the pip version of DLNet with {pip_name} (see doc/install.md)"
            )
        return (
            "the installed DLNet program bundles its own Python without pip: "
            f"convert the file to .csv or .npz first, or use the pip version of DLNet with {pip_name} "
            "(see doc/install.md)"
        )
    if os.environ.get("DLNET_CONTAINER") == "1":
        conv = _CONVERSION_HINTS.get(pip_name)
        if conv:
            return (
                f"the DLNet container image does not include {pip_name} (site-packages is read-only): "
                f"on the host, {conv}, or use the pip version of DLNet with {pip_name} (see doc/install.md)"
            )
        return (
            "the DLNet container image has read-only site-packages: "
            f"convert the file to .csv or .npz on the host first, or use the pip version of DLNet "
            f"with {pip_name} (see doc/install.md)"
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
