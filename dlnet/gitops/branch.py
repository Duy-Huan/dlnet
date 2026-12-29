"""Branch management and stash operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import guard
from .repo import GitError, changed_files, check_ref, current_branch, repo_root, run_git
from .repo import branches as repo_branches


def list_branches(repo: Path | str) -> list[dict[str, Any]]:
    """List local branches."""
    return repo_branches(repo)


def create_branch(
    repo: Path | str,
    name: str,
    *,
    start_point: str | None = None,
    checkout: bool = True,
) -> dict[str, Any]:
    """Create a branch (and optionally switch to it)."""
    root = repo_root(repo)
    check_ref(name, "branch name")
    args = ["checkout", "-b", name] if checkout else ["branch", "--end-of-options", name]
    if start_point:
        args.append(check_ref(start_point, "start point"))
    run_git(root, args)
    return {"branch": name, "checked_out": checkout, "current": current_branch(root)}


def _stash_tip(root: Path) -> str:
    """The commit of `stash@{0}`, `""` when there is no stash."""
    return run_git(root, ["rev-parse", "--verify", "-q", "refs/stash"], check=False).stdout.strip()


def _can_switch_to(root: Path, name: str) -> bool:
    """True when `git checkout <name> --` has something to go to: a commit, or a branch of a remote."""
    commit = run_git(root, ["rev-parse", "--verify", "-q", f"{name}^{{commit}}"], check=False)
    if commit.returncode == 0:
        return True
    return bool(run_git(root, ["for-each-ref", f"refs/remotes/*/{name}"]).stdout)


def switch_branch(
    repo: Path | str,
    name: str,
    *,
    stash: bool = False,
) -> dict[str, Any]:
    """Switch to an existing branch, optionally stashing uncommitted work first. When the switch
    fails the work is where it was: nothing is stashed for a branch that does not exist, and a stash
    made for a switch that git refused is put back."""
    root = repo_root(repo)
    check_ref(name, "branch name")
    if not _can_switch_to(root, name):
        raise GitError(f"branch {name!r} does not exist; nothing was changed")
    stashed = False
    if stash and changed_files(root):
        before = _stash_tip(root)
        stash_save(root, f"auto-stash before switching to {name}")
        stashed = _stash_tip(root) != before  # git can find nothing to save (a dirty submodule)
    try:
        run_git(root, ["checkout", name, "--"])  # `--`: never the file of that name
    except GitError:
        if stashed:
            run_git(root, ["stash", "pop", "--index"])
        raise
    return {"branch": name, "stashed": stashed}


def delete_branch(repo: Path | str, name: str) -> dict[str, Any]:
    """Delete a merged branch (`git branch -d`; never force-deletes unmerged work)."""
    root = repo_root(repo)
    guard.check_agent_write(root, "delete a branch")
    run_git(root, ["branch", "-d", "--end-of-options", check_ref(name, "branch name")])
    return {"deleted": name}


def compare_branches(repo: Path | str, base: str, head: str = "HEAD") -> dict[str, Any]:
    """Compare `head` against `base`: ahead/behind counts, changed files, and commits."""
    root = repo_root(repo)
    check_ref(base, "base branch")
    check_ref(head, "branch name")
    both, new = ("--end-of-options", f"{base}...{head}"), ("--end-of-options", f"{base}..{head}")
    counts = run_git(root, ["rev-list", "--left-right", "--count", *both]).stdout
    behind_s, ahead_s = counts.strip().split()
    names = run_git(root, ["diff", "--name-only", "-z", *both]).stdout
    files = [name for name in names.split("\0") if name]
    commits = run_git(root, ["log", "--format=%h %s", *new]).stdout.splitlines()
    return {
        "base": base,
        "head": head,
        "ahead": int(ahead_s),
        "behind": int(behind_s),
        "files": files,
        "commits": commits,
    }


def stash_list(repo: Path | str) -> list[dict[str, Any]]:
    """List saved stashes."""
    root = repo_root(repo)
    out = run_git(root, ["stash", "list", "--format=%gd%x1f%gs"]).stdout
    rows: list[dict[str, Any]] = []
    for idx, line in enumerate(out.splitlines()):
        ref, msg = line.split("\x1f", 1)
        rows.append({"index": idx, "ref": ref, "message": msg})
    return rows


def _check_stash_owner(root: Path, ref: str, action: str) -> None:
    """Every worktree shares one stash list: an agent on its own branch must not remove work that
    was stashed on the protected branch either (git writes `On main: ...` or `WIP on main: ...`)."""
    if not guard.in_agent_session() or not guard.setting(root):
        return
    subject = run_git(root, ["log", "-g", "-1", "--format=%gs", ref, "--"], check=False).stdout
    main = guard.default_branch(root)
    if subject.startswith((f"On {main}:", f"WIP on {main}:")):
        raise GitError(
            f"protect_main: {ref} holds work that was stashed on {main!r}: an agent cannot "
            f"{action} it; ask the user"
        )


def stash_save(
    repo: Path | str,
    message: str | None = None,
    *,
    include_untracked: bool = True,
) -> dict[str, Any]:
    """Save uncommitted changes to the stash."""
    root = repo_root(repo)
    guard.check_agent_write(root, "stash changes")
    args = ["stash", "push"]
    if include_untracked:
        args.append("-u")
    if message:
        args += ["-m", message]
    out = run_git(root, args).stdout.strip()
    return {"saved": True, "output": out}


def stash_apply(
    repo: Path | str,
    ref: str = "stash@{0}",
    *,
    pop: bool = False,
) -> dict[str, Any]:
    """Apply (or pop) a stash entry."""
    root = repo_root(repo)
    guard.check_agent_write(root, "apply a stash")
    check_ref(ref, "stash")
    if pop:
        _check_stash_owner(root, ref, "pop")
    verb = "pop" if pop else "apply"
    out = run_git(root, ["stash", verb, ref]).stdout.strip()
    return {"ref": ref, "popped": pop, "output": out}


def stash_drop(repo: Path | str, ref: str = "stash@{0}") -> dict[str, Any]:
    """Drop a stash entry."""
    root = repo_root(repo)
    guard.check_agent_write(root, "drop a stash")
    check_ref(ref, "stash")
    _check_stash_owner(root, ref, "drop")
    out = run_git(root, ["stash", "drop", ref]).stdout.strip()
    return {"ref": ref, "dropped": True, "output": out}
