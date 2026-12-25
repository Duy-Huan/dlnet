"""`dlnet example open --git/--github`: git and GitHub steps through `dlnet.gitops`.

Only the user's own `git` and `gh` are called (see `dlnet/gitops/`); nothing is pushed here.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from ..gitops import github
from ..gitops.repo import GitError, run_git

_OWNER_NAME = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def init_project_repo(dest: Path) -> dict[str, Any]:
    """`git init` (main), first commit, then work on `dev`; an existing repository is left alone."""
    dest = Path(dest)
    if (dest / ".git").exists():
        branch = run_git(dest, ["branch", "--show-current"]).stdout.strip()
        return {"initialized": False, "branch": branch, "default_branch": "main"}
    run_git(dest, ["init", "-b", "main"])
    for key, value in (("user.name", "DLNet User"), ("user.email", "dlnet@local")):
        if not run_git(dest, ["config", key], check=False).stdout.strip():
            run_git(dest, ["config", key, value])
    run_git(dest, ["add", "-A"])
    run_git(dest, ["commit", "--allow-empty", "-m", f"Initial commit for {dest.name}"])
    run_git(dest, ["checkout", "-b", "dev"])
    return {"initialized": True, "branch": "dev", "default_branch": "main"}


def check_target(target: str, visibility: str) -> None:
    """`target` is `create` or `owner/name`, `visibility` public or private; else `GitError`."""
    if visibility not in ("public", "private"):
        raise GitError(f"visibility must be 'public' or 'private', got {visibility!r}")
    if target != "create" and not _OWNER_NAME.match(target):
        raise GitError(f"GitHub target must be 'create' or 'owner/name', got {target!r}")


def setup_github(dest: Path, target: str, visibility: str = "public") -> dict[str, Any]:
    """`create` makes a repository named after the folder; `owner/name` only links `origin`.

    Public is the default, `private` on request; neither path pushes.
    """
    dest = Path(dest)
    check_target(target, visibility)
    if target == "create":
        return github.create_repo(dest, dest.name, private=visibility == "private")
    run_git(dest, ["remote", "add", "origin", f"https://github.com/{target}.git"])
    return {"name": target, "linked": True, "remote": "origin"}
