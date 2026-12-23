"""Branch management and stash operations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import guard
from .repo import branches as repo_branches
from .repo import changed_files, current_branch, repo_root, run_git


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
    args = ["checkout", "-b", name] if checkout else ["branch", name]
    if start_point:
        args.append(start_point)
    run_git(root, args)
    return {"branch": name, "checked_out": checkout, "current": current_branch(root)}


def switch_branch(
    repo: Path | str,
    name: str,
    *,
    stash: bool = False,
) -> dict[str, Any]:
    """Switch to an existing branch, optionally stashing uncommitted work first."""
    root = repo_root(repo)
    stashed = False
    if stash and changed_files(root):
        stash_save(root, f"auto-stash before switching to {name}")
        stashed = True
    run_git(root, ["checkout", name])
    return {"branch": name, "stashed": stashed}


def delete_branch(repo: Path | str, name: str) -> dict[str, Any]:
    """Delete a merged branch (`git branch -d`; never force-deletes unmerged work)."""
    root = repo_root(repo)
    guard.check_agent_write(root, "delete a branch")
    run_git(root, ["branch", "-d", name])
    return {"deleted": name}


def compare_branches(repo: Path | str, base: str, head: str = "HEAD") -> dict[str, Any]:
    """Compare `head` against `base`: ahead/behind counts, changed files, and commits."""
    root = repo_root(repo)
    counts = run_git(root, ["rev-list", "--left-right", "--count", f"{base}...{head}"]).stdout
    behind_s, ahead_s = counts.strip().split()
    files = run_git(root, ["diff", "--name-only", f"{base}...{head}"]).stdout.splitlines()
    commits = run_git(root, ["log", "--format=%h %s", f"{base}..{head}"]).stdout.splitlines()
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


def stash_save(
    repo: Path | str,
    message: str | None = None,
    *,
    include_untracked: bool = True,
) -> dict[str, Any]:
    """Save uncommitted changes to the stash."""
    root = repo_root(repo)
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
    verb = "pop" if pop else "apply"
    out = run_git(root, ["stash", verb, ref]).stdout.strip()
    return {"ref": ref, "popped": pop, "output": out}


def stash_drop(repo: Path | str, ref: str = "stash@{0}") -> dict[str, Any]:
    """Drop a stash entry."""
    root = repo_root(repo)
    out = run_git(root, ["stash", "drop", ref]).stdout.strip()
    return {"ref": ref, "dropped": True, "output": out}
