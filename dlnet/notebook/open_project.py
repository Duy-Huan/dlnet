"""Open a built-in example into the user's own project folder outside DLNet."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from .. import __version__
from . import gitops_bridge
from .catalog import PACKAGED_FILES, get_example

GITIGNORE = """# Data, training outputs, checkpoints, caches, worktrees, secrets
.dlnet/worktree/
.env
data/
runs/
output/
*.pt
*.pth
*.ckpt
*.pt2
*.onnx
__pycache__/
.ipynb_checkpoints/
.pytest_cache/
.venv/
"""

GITATTRIBUTES = """# Track large scientific datasets and weights with Git LFS
*.mat filter=lfs diff=lfs merge=lfs -text
*.npz filter=lfs diff=lfs merge=lfs -text
*.npy filter=lfs diff=lfs merge=lfs -text
*.tif filter=lfs diff=lfs merge=lfs -text
*.tiff filter=lfs diff=lfs merge=lfs -text
*.h5 filter=lfs diff=lfs merge=lfs -text
*.hdf5 filter=lfs diff=lfs merge=lfs -text
*.parquet filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
"""


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _agents_md(project_name: str, example_id: str) -> str:
    return (
        f"# {project_name}\n\n"
        f"Project opened from DLNet example `{example_id}` (DLNet {__version__}).\n\n"
        "## Agent notes\n\n"
        "- `example.py` is the percent-cell source of truth; sync to `example.ipynb` with `dlnet[notebook]`.\n"
        "- Keep evaluation honest: no train/test leakage, multi-seed verdict via `dlnet.stats`, "
        "results sentence generated from `results.json`.\n"
        "- Run `dlnet example check .` before committing.\n"
        "- Project memory lives in `.agents/memory.md`.\n"
    )


def _memory_md(project_name: str, example_id: str) -> str:
    return (
        f"# Project memory: {project_name}\n\n"
        f"- Source example: `{example_id}`\n"
        f"- Created with DLNet `{__version__}`\n"
    )


def _project_yaml(project_name: str, example_id: str, example_version: str) -> str:
    # Strictly no tokens and no absolute paths
    return (
        f"name: {json.dumps(project_name, ensure_ascii=False)}\n"
        f"example_id: {example_id}\n"
        f"example_version: {example_version}\n"
        f"dlnet_version: {__version__}\n"
    )


def open_example(
    example_id: str,
    dest: str | Path | None = None,
    *,
    name: str | None = None,
    git: bool = False,
    github: str | None = None,
    visibility: str = "public",
    repo_root: str | Path | None = None,
    workspace_root: str | Path | None = None,
    pkg_root: str | Path | None = None,
) -> dict[str, Any]:
    """Copy a built-in example into an external user folder and scaffold project files."""
    entry = get_example(example_id, pkg_root=pkg_root)
    proj_name = name or entry.topic
    target = (
        Path(dest).expanduser().resolve()
        if dest is not None
        else (Path.home() / "dlnet-projects" / proj_name).resolve()
    )

    repo = Path(repo_root).resolve() if repo_root is not None else _default_repo_root()
    if _is_within(target, repo):
        raise ValueError(f"destination {target} must not be inside the DLNet repository ({repo})")
    if workspace_root is not None and _is_within(target, Path(workspace_root)):
        raise ValueError(
            f"destination {target} must not be inside the DLNet workspace ({workspace_root})"
        )
    if github:
        gitops_bridge.check_target(github, visibility)  # before anything is copied
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise FileExistsError(f"destination {target} already exists and is not empty")

    target.mkdir(parents=True, exist_ok=True)
    for fname in PACKAGED_FILES:
        src_file = entry.path / fname
        if src_file.is_file():
            shutil.copyfile(src_file, target / fname)

    (target / "AGENTS.md").write_text(_agents_md(proj_name, entry.id), encoding="utf-8")
    agents_dir = target / ".agents"
    agents_dir.mkdir(exist_ok=True)
    (agents_dir / "memory.md").write_text(_memory_md(proj_name, entry.id), encoding="utf-8")
    (target / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
    (target / ".gitattributes").write_text(GITATTRIBUTES, encoding="utf-8")
    ex_ver = str(entry.meta.get("version") or "1.0")
    (target / "dlnet.project.yaml").write_text(
        _project_yaml(proj_name, entry.id, ex_ver), encoding="utf-8"
    )

    git_result: dict[str, Any] | None = None
    gh_result: dict[str, Any] | None = None
    if git or github:
        git_result = gitops_bridge.init_project_repo(target)
    if github:
        gh_result = gitops_bridge.setup_github(target, github, visibility=visibility)

    return {
        "example_id": entry.id,
        "name": proj_name,
        "dest": str(target),
        "git": git_result,
        "github": gh_result,
    }
