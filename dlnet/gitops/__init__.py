"""Git, GitHub, worktree, version, and project-health backend (`dlnet/gitops/`).

All operations call the user's own `git` and `gh` executables via subprocess (using
`cli_util.child_env`); DLNet never stores tokens or credentials.
"""

from __future__ import annotations

from .github import GhError
from .repo import GitError

__all__ = ["GhError", "GitError"]
