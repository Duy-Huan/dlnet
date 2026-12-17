"""Small bridge to the future `dlnet.gitops` module for `dlnet example open --git/--github`.

Stubbed with a clear `GitOpsUnavailableError` until `dlnet.gitops` merges.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any


class GitOpsUnavailableError(RuntimeError):
    """Raised when `dlnet.gitops` is not yet installed/merged."""


def _load_gitops() -> Any:
    try:
        return importlib.import_module("dlnet.gitops")
    except ImportError:
        raise GitOpsUnavailableError(
            "git/GitHub project integration (dlnet.gitops) is not available yet"
        ) from None


def init_project_repo(dest: Path) -> dict[str, Any]:
    """Initialize a git repository for an opened example project via `dlnet.gitops`."""
    mod = _load_gitops()
    return dict(mod.init_project_repo(dest))


def setup_github(dest: Path, target: str, visibility: str = "public") -> dict[str, Any]:
    """Create or link a GitHub repository for an opened project via `dlnet.gitops`."""
    mod = _load_gitops()
    return dict(mod.setup_github(dest, target, visibility))
