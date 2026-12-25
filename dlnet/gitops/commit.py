"""Commit, backup-commit, push (with safety checks), and pull (fetch + merge)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import check as project_check
from . import guard
from .repo import (
    GitError,
    ahead_behind,
    changed_files,
    current_branch,
    has_upstream,
    remotes,
    repo_root,
    run_git,
    status,
)


def backup_commit(repo: Path | str, label: str = "backup") -> dict[str, Any] | None:
    """If the working tree has uncommitted changes, commit them as a safety backup."""
    root = repo_root(repo)
    guard.check_agent_write(root, "commit")
    if not changed_files(root):
        return None
    msg = f"dlnet: backup before {label}"
    run_git(root, ["add", "-A"])
    run_git(root, ["commit", "-m", msg])
    sha = run_git(root, ["rev-parse", "HEAD"]).stdout.strip()
    return {"committed": True, "hash": sha, "short": sha[:7], "message": msg}


def commit(
    repo: Path | str,
    message: str,
    *,
    files: Sequence[str] | None = None,
    all_files: bool = False,
) -> dict[str, Any]:
    """Stage selected files (or all files, or use already-staged files) and commit. With `files` only
    those are committed: what was staged before stays staged (git commits a merge as a whole)."""
    root = repo_root(repo)
    guard.check_agent_write(root, "commit")
    msg = message.strip()
    if not msg:
        raise GitError("commit message must not be empty")
    st = status(root)
    if conflicts := st["conflicts"]:
        raise GitError(
            "cannot commit in an unresolved merge; conflicted file(s): "
            + ", ".join(conflicts)
            + "; fix them with `dlnet git resolve`, then finish the merge with "
            "`dlnet git resolve --complete`"
        )
    only: list[str] = []
    if files:
        run_git(root, ["add", "--", *files])
        if not st["merging"]:
            old = [f["from"] for f in st["changed"] if f["path"] in files and "from" in f]
            only = ["--", *files, *old]
    elif all_files:
        run_git(root, ["add", "-A"])
    names = run_git(root, ["diff", "--cached", "--name-only", "--no-renames", "-z", *only]).stdout
    staged = [name for name in names.split("\0") if name]
    if not staged:
        raise GitError("nothing staged to commit; select files or pass all_files=True")
    run_git(root, ["commit", "-m", msg, *only])
    sha = run_git(root, ["rev-parse", "HEAD"]).stdout.strip()
    return {
        "hash": sha,
        "short": sha[:7],
        "branch": current_branch(root),
        "message": msg,
        "files": staged,
    }


def push(
    repo: Path | str,
    *,
    remote: str = "origin",
    branch: str | None = None,
    set_upstream: bool = False,
    force: bool = False,
    confirm_force: str | None = None,
    check_first_push: bool = True,
    override_reason: str | None = None,
) -> dict[str, Any]:
    """Push commits to `remote`. Refuses when behind; force push requires typed confirmation."""
    root = repo_root(repo)
    target = branch or current_branch(root)
    if target == "HEAD":
        raise GitError("cannot push from a detached HEAD; pass a branch name")
    target = guard.plain_branch(root, target, must_exist=False)
    refusal = guard.push_refusal(target)
    if refusal:
        raise GitError(refusal)
    guard.plain_branch(root, target)
    guard.check_agent_push(root, target)
    if remote not in remotes(root):
        raise GitError(f"remote {remote!r} is not configured")

    expected_confirm = f"force-push:{target}"
    if force and confirm_force != expected_confirm:
        raise GitError(
            f"force push requires typed confirmation {expected_confirm!r}",
        )

    up = has_upstream(root)
    if check_first_push and not up:
        rep = project_check.check_project(root)
        if not rep["ok"] and not (override_reason and override_reason.strip()):
            kinds = ", ".join(sorted({e["kind"] for e in rep["errors"]}))
            raise GitError(
                f"project check failed before first push ({kinds}); fix errors or pass override_reason"
            )

    run_git(root, ["fetch", remote], check=False)
    ahead, behind = ahead_behind(root, f"{remote}/{target}")
    if behind > 0 and not force:
        raise GitError(
            f"branch {target!r} is behind {remote}/{target} by {behind} commit(s); pull first"
        )

    args = ["push"]
    if force:
        args.append("--force-with-lease")
    if set_upstream or not up:
        args.append("-u")
    args += [remote, f"refs/heads/{target}:refs/heads/{target}"]
    res = run_git(root, args)
    return {
        "remote": remote,
        "branch": target,
        "forced": force,
        "ahead_before": ahead,
        "override_reason": override_reason,
        "output": (res.stdout + res.stderr).strip(),
    }


def pull(
    repo: Path | str,
    *,
    remote: str = "origin",
    branch: str | None = None,
    backup: bool = True,
) -> dict[str, Any]:
    """Fetch from `remote` and merge into the current branch, backing up dirty work first."""
    root = repo_root(repo)
    guard.check_agent_write(root, "pull")
    target = branch or current_branch(root)
    bak = backup_commit(root, "pull") if backup else None
    run_git(root, ["fetch", remote])
    res = run_git(root, ["merge", "--no-edit", f"{remote}/{target}"], check=False)
    st = status(root)
    if res.returncode != 0:
        if st["conflicts"]:
            return {
                "ok": False,
                "conflicts": st["conflicts"],
                "backup": bak,
                "output": (res.stdout + res.stderr).strip(),
            }
        raise GitError(
            (res.stderr or res.stdout).strip() or "git merge failed",
            cmd=["git", "merge", "--no-edit", f"{remote}/{target}"],
            returncode=res.returncode,
            stderr=res.stderr,
        )
    return {
        "ok": True,
        "conflicts": [],
        "backup": bak,
        "output": (res.stdout + res.stderr).strip(),
    }
