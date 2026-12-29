"""DLNet project scaffolding, registry, and `dlnet.project.yaml` configuration."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .. import __version__
from .check import REQUIRED_GITIGNORE
from .repo import GitError, is_repo, run_git, status

CONFIG_FILE = "dlnet.project.yaml"
REGISTRY_ENV = "DLNET_PROJECTS_FILE"

_DEFAULT_GITATTRIBUTES = """# Git LFS patterns for large data and model weights
*.mat filter=lfs diff=lfs merge=lfs -text
*.h5 filter=lfs diff=lfs merge=lfs -text
*.hdf5 filter=lfs diff=lfs merge=lfs -text
*.npz filter=lfs diff=lfs merge=lfs -text
*.pt filter=lfs diff=lfs merge=lfs -text
*.pth filter=lfs diff=lfs merge=lfs -text
"""

_DEFAULT_AGENTS_MD = """# Project agent notes

This is a DLNet project repository.
- Project metadata lives in `dlnet.project.yaml`.
- Keep raw datasets under `data/` and training outputs under `runs/` (both are git-ignored).
- Worktrees created by DLNet live in `.dlnet/worktree/<name>` and are git-ignored.
"""


def registry_path(registry: Path | str | None = None) -> Path:
    """Return the path to the local project registry JSON file."""
    if registry is not None:
        return Path(registry)
    env_val = os.environ.get(REGISTRY_ENV)
    if env_val:
        return Path(env_val)
    return Path.home() / ".dlnet" / "projects.json"


def _load_registry(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    return list(json.loads(path.read_text(encoding="utf-8")))


def _save_registry(path: Path, items: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(items, indent=2) + "\n", encoding="utf-8")


def _register(project_dir: Path, name: str, reg_path: Path) -> None:
    resolved = str(project_dir.resolve())
    items = [it for it in _load_registry(reg_path) if it.get("path") != resolved]
    items.insert(0, {"name": name, "path": resolved})
    _save_registry(reg_path, items)


def _dump_yaml(data: dict[str, Any]) -> str:
    lines = []
    for k, v in data.items():
        val = json.dumps(v)
        lines.append(f"{k}: {val}")
    return "\n".join(lines) + "\n"


def _parse_yaml(text: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        vs = v.strip()
        try:
            out[k.strip()] = json.loads(vs)
        except json.JSONDecodeError:
            out[k.strip()] = vs
    return out


def read_config(path: Path | str) -> dict[str, Any]:
    """Read `dlnet.project.yaml` from a project directory."""
    cfg_path = Path(path) / CONFIG_FILE
    if not cfg_path.is_file():
        return {}
    return _parse_yaml(cfg_path.read_text(encoding="utf-8"))


def update_config(
    path: Path | str, updates: dict[str, Any], *, via_agent: bool = False
) -> dict[str, Any]:
    """Merge `updates` into `dlnet.project.yaml` and write it back (an agent session, or a handler
    that serves one with `via_agent=True`, may not touch `protect_main` or `default_branch`:
    `guard.check_agent_config`)."""
    from . import guard

    guard.check_agent_config(updates, via_agent=via_agent)
    pdir = Path(path)
    if not pdir.is_dir():
        raise GitError(f"project directory does not exist: {pdir}")
    cfg = read_config(pdir)
    cfg.update(updates)
    (pdir / CONFIG_FILE).write_text(_dump_yaml(cfg), encoding="utf-8")
    return cfg


def _ensure_git_identity(pdir: Path) -> None:
    name = run_git(pdir, ["config", "user.name"], check=False).stdout.strip()
    email = run_git(pdir, ["config", "user.email"], check=False).stdout.strip()
    if not name:
        run_git(pdir, ["config", "user.name", "DLNet User"])
    if not email:
        run_git(pdir, ["config", "user.email", "dlnet@local"])


def _same_text(path: Path, text: str) -> bool:
    return path.is_file() and path.read_text(encoding="utf-8", errors="replace") == text


def new_project(
    path: Path | str,
    name: str | None = None,
    *,
    git_init: bool = True,
    default_branch: str = "main",
    work_branch: str = "dev",
    registry: Path | str | None = None,
    agent_memory: bool = True,
    lfs: bool = True,
    extra_files: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Create a new DLNet project folder with standard config, agent notes, and git branches.

    `agent_memory=False` skips `AGENTS.md` and `.agents/`; `lfs=False` skips `.gitattributes`;
    `extra_files` (relative path -> text) are written before the first commit (templates). A folder
    that has files already is taken as it is, but none of them is overwritten: `GitError` when one
    of them has the name of a file the project needs."""
    pdir = Path(path).resolve()
    proj_name = (name or pdir.name).strip()
    cfg = {
        "name": proj_name,
        "dlnet_version": __version__,
        "default_branch": default_branch,
        "work_branch": work_branch,
    }
    files = {CONFIG_FILE: _dump_yaml(cfg)}
    if agent_memory:
        files["AGENTS.md"] = _DEFAULT_AGENTS_MD
        files[".agents/README.md"] = "Project memory for AI agents.\n"
    files[".gitignore"] = "\n".join(REQUIRED_GITIGNORE) + "\n"
    if lfs:
        files[".gitattributes"] = _DEFAULT_GITATTRIBUTES
    files.update(extra_files or {})
    clash = [
        rel
        for rel, text in files.items()
        if os.path.lexists(pdir / rel) and not _same_text(pdir / rel, text)
    ]
    if clash:
        raise GitError(
            f"{pdir} already has {', '.join(clash)}, and a new project would overwrite "
            f"{'it' if len(clash) == 1 else 'them'}; nothing was changed. Move "
            f"{'it' if len(clash) == 1 else 'them'} away, or register the folder as it is with "
            "`dlnet project open`"
        )
    for rel, text in files.items():
        (pdir / rel).parent.mkdir(parents=True, exist_ok=True)
        (pdir / rel).write_text(text, encoding="utf-8")

    branch_now = ""
    if git_init:
        run_git(pdir, ["init", "-b", default_branch])
        _ensure_git_identity(pdir)
        run_git(pdir, ["add", "-A"])
        run_git(pdir, ["commit", "-m", f"Initial commit for {proj_name}"])
        if work_branch and work_branch != default_branch:
            run_git(pdir, ["checkout", "-b", work_branch])
            branch_now = work_branch
        else:
            branch_now = default_branch

    _register(pdir, proj_name, registry_path(registry))
    return {"name": proj_name, "path": str(pdir), "branch": branch_now, "config": cfg}


def open_project(path: Path | str, *, registry: Path | str | None = None) -> dict[str, Any]:
    """Open an existing project folder, register it, and return its config + git status."""
    pdir = Path(path).resolve()
    if not pdir.is_dir():
        raise GitError(f"project directory does not exist: {pdir}")
    cfg = read_config(pdir)
    proj_name = str(cfg.get("name") or pdir.name)
    _register(pdir, proj_name, registry_path(registry))
    git_info = status(pdir) if is_repo(pdir) else None
    return {"name": proj_name, "path": str(pdir), "config": cfg, "git": git_info}


def list_projects(*, registry: Path | str | None = None) -> list[dict[str, Any]]:
    """List registered DLNet projects with live existence and git status."""
    items = _load_registry(registry_path(registry))
    out: list[dict[str, Any]] = []
    for item in items:
        pdir = Path(item["path"])
        exists = pdir.is_dir()
        st = status(pdir) if (exists and is_repo(pdir)) else None
        out.append(
            {
                "name": item["name"],
                "path": item["path"],
                "exists": exists,
                "branch": st["branch"] if st else "",
                "clean": st["clean"] if st else True,
                "changed_count": len(st["changed"]) if st else 0,
            }
        )
    return out
