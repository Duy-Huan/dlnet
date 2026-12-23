"""`protect_main`: an agent session cannot write on the default branch; experiment branches stay local.

The chat runner marks every agent process with `DLNET_AGENT_SESSION=1`. Each gitops function that
writes (commit, pull, push, resolve, version, branch delete, stash apply) calls `check_agent_write`
first: in an agent session on `main` (or on a detached HEAD at the tip of `main`) it refuses, so
the rule does not depend on what the model was told. A person at a terminal is never refused. The
chat backend (`runner.start_turn`) uses `protected_reason` to keep an agent that runs in a project
checked out on `main` at the read-only level. Turn it off with `dlnet project config --set
protect_main=false` (in `dlnet.project.yaml`). `push_refusal` is the other rule: experiment
branches (`dlnet/exp/*`, `dlnet/archive/*`) are never pushed, by anyone.
"""

from __future__ import annotations

import os
from pathlib import Path

from . import project
from .repo import GitError, current_branch, run_git

AGENT_ENV = "DLNET_AGENT_SESSION"
SETTING = "protect_main"
DEFAULT_BRANCH = "main"
EXPERIMENT_PREFIXES = ("dlnet/exp/", "dlnet/archive/")
_FALSE = ("false", "0", "no", "off")


def _primary(repo: Path | str) -> Path:
    from .worktrees import primary_worktree

    return primary_worktree(repo)


def setting(repo: Path | str) -> bool:
    """`protect_main` of the project (default True; no project file: True, the safe answer)."""
    try:
        cfg = project.read_config(_primary(repo))
    except (GitError, OSError):
        return True
    value = cfg.get(SETTING, True)
    return value if isinstance(value, bool) else str(value).strip().lower() not in _FALSE


def default_branch(repo: Path | str) -> str:
    """The protected branch: `default_branch` of `dlnet.project.yaml`, else `main`."""
    try:
        return str(project.read_config(_primary(repo)).get("default_branch") or DEFAULT_BRANCH)
    except (GitError, OSError):
        return DEFAULT_BRANCH


def protected_reason(repo: Path | str) -> str | None:
    """Why the checkout at `repo` is protected (it is on the default branch), or None."""
    try:
        if not setting(repo):
            return None
        branch = current_branch(repo)
        main = default_branch(repo)
        if branch == main:
            return f"protect_main: this checkout is on {main!r}"
        if branch == "HEAD":
            head = run_git(repo, ["rev-parse", "HEAD"]).stdout.strip()
            tip = run_git(repo, ["rev-parse", "--verify", "-q", f"refs/heads/{main}"], check=False)
            if tip.returncode == 0 and tip.stdout.strip() == head:
                return f"protect_main: this checkout is a detached HEAD at {main}"
    except GitError:
        return None  # not a git checkout: nothing to protect
    return None


def in_agent_session() -> bool:
    return os.environ.get(AGENT_ENV) == "1"


def check_agent_write(repo: Path | str, action: str) -> None:
    """Refuse `action` (a word for the message) in an agent session on a protected checkout."""
    if not in_agent_session():
        return
    reason = protected_reason(repo)
    if reason:
        raise GitError(
            f"{reason}: an agent cannot {action} there. Work in an experiment worktree "
            "(`dlnet exp start`), or ask the user to turn protect_main off "
            "(`dlnet project config --set protect_main=false`)"
        )


def check_agent_push(repo: Path | str, branch: str) -> None:
    """Refuse a push of the default branch in an agent session (what is pushed is `branch`)."""
    if in_agent_session() and setting(repo) and branch == default_branch(repo):
        raise GitError(
            f"protect_main: an agent cannot push {branch!r}; ask the user to push it, or turn "
            "protect_main off (`dlnet project config --set protect_main=false`)"
        )


def push_refusal(branch: str) -> str | None:
    """The message for a branch that must never be pushed, else None."""
    if branch.startswith(EXPERIMENT_PREFIXES):
        return (
            f"experiment branches are never pushed ({branch}): merge the experiment into main "
            "with `dlnet exp merge`, and push main"
        )
    return None
