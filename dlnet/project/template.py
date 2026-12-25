"""`dlnet project new NAME`: write the long-running research project layout."""

from __future__ import annotations

import importlib.metadata
import keyword
import os
import re
from pathlib import Path
from typing import Any

from .. import __version__
from ..cli_util import ascii_letters
from ..gitops import project as gitproject
from ..gitops.check import REQUIRED_GITIGNORE
from ..notebook.gitops_bridge import init_project_repo, setup_github
from ..notebook.open_project import GITATTRIBUTES
from . import LIB_MODULES, explog, skeleton

LOCK_PACKAGES = ("numpy", "PyYAML", "torch", "pytest")


def package_name(name: str) -> str:
    """The import name for project `name`: lower case, letters, digits and underscores."""
    pkg = re.sub(r"[^a-z0-9]+", "_", ascii_letters(name).strip().lower()).strip("_")
    if not pkg:
        raise ValueError(f"cannot make a package name from {name!r}")
    if pkg[0].isdigit() or keyword.iskeyword(pkg):
        pkg = f"p_{pkg}"
    return pkg


def lock_text() -> str:
    """`requirements.lock`: the versions installed where the project was created."""
    lines = [skeleton.REQUIREMENTS_NOTE.rstrip("\n")]
    for dist in LOCK_PACKAGES:
        try:
            lines.append(f"{dist}=={importlib.metadata.version(dist)}")
        except importlib.metadata.PackageNotFoundError:
            lines.append(f"# {dist}: not installed when the project was created")
    return "\n".join(lines) + "\n"


def _lib_source(module: str) -> str:
    path = Path(__file__).with_name(f"{module}.py")
    if module == "mlflow_log":  # the same file every exported package gets
        path = Path(__file__).parent.with_name("mlflow_log.py")
    return path.read_text(encoding="utf-8")


def _link_claude(target: Path) -> None:
    """`CLAUDE.md` -> `AGENTS.md`: a symlink, or a one-line import where links are refused."""
    link = target / "CLAUDE.md"
    try:
        os.symlink("AGENTS.md", link)
    except OSError:  # no symlinks (some Windows set-ups, some file systems)
        link.write_text(skeleton.CLAUDE, encoding="utf-8")


def _write(target: Path, rel: str, text: str) -> None:
    path = target / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def create_project(
    name: str,
    dest: str | Path | None = None,
    *,
    git: bool = False,
    github: str | None = None,
    visibility: str = "public",
    registry: str | Path | None = None,
) -> dict[str, Any]:
    """Create `<dest>/<name>` (dest defaults to the current folder) and register it.

    `git` runs `git init` (first commit on `main`, work on `dev`); `github` (`create` or
    `owner/name`) implies `git` and never pushes.
    """
    name = name.strip()
    target = (Path(dest or ".") / name).expanduser().resolve()
    pkg = package_name(target.name)
    if target.exists() and any(target.iterdir()):
        raise ValueError(f"destination {target} already exists and is not empty")
    target.mkdir(parents=True, exist_ok=True)

    written = skeleton.files(pkg, target.name, __version__)
    for rel, text in written.items():
        _write(target, rel, text)
    for module in LIB_MODULES:
        _write(target, f"src/{pkg}/lib/{module}.py", _lib_source(module))
    (target / "experiments").mkdir()
    explog.new_log(target / "experiments" / "LOG.md")
    _write(target, "requirements.lock", lock_text())
    ignore = [*REQUIRED_GITIGNORE, *skeleton.GITIGNORE_EXTRA]
    ignore.remove("data/")  # `data/*` plus two exceptions keeps README.md and manifest.json
    _write(target, ".gitignore", "\n".join(ignore) + "\n")
    _write(target, ".gitattributes", GITATTRIBUTES)
    for rel in skeleton.GITKEEP_DIRS:
        _write(target, f"{rel}/.gitkeep", "")
    (target / "runs").mkdir(exist_ok=True)
    _link_claude(target)
    cfg = {
        "name": target.name,
        "dlnet_version": __version__,
        "template": "research",
        "package": pkg,
        "default_branch": "main",
        "work_branch": "dev",
    }
    _write(target, gitproject.CONFIG_FILE, gitproject._dump_yaml(cfg))

    git_result = gh_result = None
    if git or github:
        git_result = init_project_repo(target)
    if github:
        gh_result = setup_github(target, github, visibility=visibility)
    gitproject._register(target, target.name, gitproject.registry_path(registry))
    return {
        "name": target.name,
        "package": pkg,
        "path": str(target),
        "template": "research",
        "files": sorted([*written, f"src/{pkg}/lib/*", "experiments/LOG.md", "requirements.lock"]),
        "git": git_result,
        "github": gh_result,
    }
