"""`protect_main`: the project setting and the checks built on it (the rules are in `gitops.guard`)."""

from __future__ import annotations

from pathlib import Path

from ..gitops import guard
from ..gitops import project as gitproject
from .paths import project_root


def protect_main(path: Path | str) -> bool:
    """Whether agents are kept from writing on the default branch of the project (default True)."""
    return guard.setting(path)


def set_protect_main(path: Path | str, enabled: bool) -> None:
    """Switch `protect_main` in `dlnet.project.yaml` (a change to commit like any other)."""
    gitproject.update_config(project_root(path), {guard.SETTING: bool(enabled)})
