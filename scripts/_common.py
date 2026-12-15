"""Helpers shared by the packaging and install scripts (build_installer, test_install, test_container)."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd, check: bool = True, **kw) -> subprocess.CompletedProcess:
    """Echo a command with a `+` prefix, then run it (arguments may be paths or numbers)."""
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run([str(c) for c in cmd], check=check, **kw)


def container_engine() -> str | None:
    """Path of podman (preferred) or docker, or None when neither is installed."""
    return shutil.which("podman") or shutil.which("docker")
