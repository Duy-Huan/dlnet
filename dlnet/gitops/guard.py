"""`protect_main`: an agent session cannot write on the default branch; experiment branches stay local.

The chat runner marks every agent process with `DLNET_AGENT_SESSION=1`. Each gitops function that
writes (commit, pull, push, resolve, version, branch delete, every stash operation but the list, the
removal of a worktree that is on `main`) calls `check_agent_write` first: in an agent session on
`main` (or on a detached HEAD at the tip of `main`) it refuses, so the rule does not depend on what
the model was told. It is a safety net, not a security boundary: an agent with a shell can call git
itself. A person at a terminal is never refused. The
chat backend (`runner.start_turn`) uses `protected_reason` to keep an agent that runs in a project
checked out on `main` at the read-only level. A person turns it off with `dlnet project config --set
protect_main=false` (in `dlnet.project.yaml`); an agent session cannot (`check_agent_config`).
`push_refusal` is the other rule: experiment branches (`dlnet/exp/*`, `dlnet/archive/*`) and the
tags `exp/*` are never pushed, by anyone; `plain_branch` keeps a refspec from getting around that.

Writes on `main` that only the user may allow (`exp merge`, `exp close`) call `agent_denied`: in an
agent session they need the permission level `full`, which the chat runner puts in
`DLNET_AGENT_PERMISSION`; a session without that variable counts as the lowest level.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
from collections.abc import Iterator
from pathlib import Path

from . import project
from .repo import GitError, current_branch, run_git

AGENT_ENV = "DLNET_AGENT_SESSION"
LEVEL_ENV = "DLNET_AGENT_PERMISSION"
PROTECTED_KEYS = ("protect_main", "default_branch")  # an agent may not change these settings
EXPERIMENT_TAG_PREFIX = "exp/"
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


# The caller of one call: the MCP server serves an agent without being in its session, so the
# environment of the server process says nothing about who is calling. `acting_as` marks the calls
# of one request instead (a contextvar: it follows the thread that runs the tool, nothing else).
_CALLER: contextvars.ContextVar[str | None] = contextvars.ContextVar("dlnet_caller", default=None)


@contextlib.contextmanager
def acting_as(level: str | None) -> Iterator[None]:
    """Everything run inside is a call of an agent with permission `level` (`None`: not an agent
    call; a person, whatever the environment of this process says is left alone). The level is
    what the transport can prove ("" when it cannot: the lowest)."""
    token = _CALLER.set(level)
    try:
        yield
    finally:
        _CALLER.reset(token)


def in_agent_session() -> bool:
    return _CALLER.get() is not None or os.environ.get(AGENT_ENV) == "1"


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


def tag_refusal(tag: str) -> str | None:
    """The message for a tag that must never be pushed (`exp/E012` marks a merge), else None."""
    if tag.startswith(EXPERIMENT_TAG_PREFIX):
        return f"experiment tags stay local ({tag}): push main and the release tags only"
    return None


def plain_branch(repo: Path | str, name: str, *, must_exist: bool = True) -> str:
    """`name` when it is the plain name of a local branch; `GitError` for anything else.

    A refspec (`HEAD:main`, `a:b`, `+dlnet/exp/E012-x`, `refs/tags/exp/E012`, `:main` to delete) would
    push something other than what the push rules checked, so only a bare branch name that exists
    in `refs/heads` passes (`must_exist=False` checks the spelling only)."""
    bad = (
        not name
        or name.startswith(("+", "-", "refs/"))
        or run_git(repo, ["check-ref-format", f"refs/heads/{name}"], check=False).returncode != 0
        or name.endswith("/")
    )
    if bad:
        raise GitError(
            f"{name!r} is not a plain branch name: a refspec (a:b, +branch, a tag, refs/...) is "
            "never pushed; give the name of a local branch"
        )
    missing = run_git(repo, ["rev-parse", "--verify", "-q", f"refs/heads/{name}"], check=False)
    if must_exist and missing.returncode:
        raise GitError(f"{name!r} is not a local branch: only a branch is pushed here")
    return name


def agent_level() -> str:
    """The permission level of this agent session (`ask` ... `full`); empty outside a session or
    when the runner did not say. A call made `acting_as` an agent has the level it was given."""
    level = _CALLER.get()
    return (os.environ.get(LEVEL_ENV, "") if level is None else level).strip().lower()


def agent_level_env() -> str:
    """The level in the environment of this process (the chat runner sets it), whoever calls."""
    return os.environ.get(LEVEL_ENV, "").strip().lower()


def agent_denied(action: str, *, via_agent: bool = False, level: str | None = None) -> str | None:
    """Why an agent session may not `action` (a write on `main` that needs the user's permission
    `full`), else None. A person at a terminal is never denied.

    The MCP server and the dashboard run in their own process, not in the agent's: a handler that
    knows its caller is an agent passes `via_agent=True` and the caller's permission `level`."""
    seen = (level if level is not None else agent_level()).strip().lower()
    if not (via_agent or in_agent_session()) or seen == "full":
        return None
    level = seen or "unknown"
    return (
        f"an agent cannot {action} at permission level {level!r}: it changes main, so the user must "
        "allow it for this session (`dlnet chat --permission full`) or run it themselves"
    )


def check_agent_config(updates: dict[str, object], *, via_agent: bool = False) -> None:
    """Refuse, in an agent session (or for a handler that serves an agent: `via_agent=True`), a
    change of a setting that switches the rules off."""
    if not (via_agent or in_agent_session()):
        return
    hit = sorted(k for k in updates if str(k).strip() in PROTECTED_KEYS)
    if hit:
        raise GitError(
            f"an agent cannot change {', '.join(hit)} in dlnet.project.yaml: those settings keep "
            "agents off main. Ask the user to run `dlnet project config --set ...` themselves"
        )
