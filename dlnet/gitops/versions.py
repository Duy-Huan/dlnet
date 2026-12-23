"""Version tags, non-destructive restore as a new commit, and optional GitHub release."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import github, guard
from .commit import backup_commit
from .repo import GitError, repo_root, run_git


def list_versions(repo: Path | str) -> list[dict[str, Any]]:
    """List git tags ordered by creation date (newest first)."""
    root = repo_root(repo)
    fmt = "%(refname:short)\x1f%(objectname)\x1f%(objectname:short)\x1f%(creatordate:iso-strict)\x1f%(contents:subject)"
    out = run_git(root, ["tag", "-l", "--sort=-creatordate", f"--format={fmt}"]).stdout
    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        tag, sha, short, date, msg = line.split("\x1f", 4)
        rows.append({"tag": tag, "hash": sha, "short": short, "date": date, "message": msg})
    return rows


def create_version(repo: Path | str, tag: str, message: str = "") -> dict[str, Any]:
    """Create an annotated git tag at HEAD."""
    root = repo_root(repo)
    guard.check_agent_write(root, "tag")
    name = tag.strip()
    if not name:
        raise GitError("version tag name must not be empty")
    chk = run_git(root, ["check-ref-format", "--allow-onelevel", f"refs/tags/{name}"], check=False)
    if chk.returncode != 0:
        raise GitError(f"invalid version tag name {name!r}")
    msg = message.strip() or f"Version {name}"
    run_git(root, ["tag", "-a", name, "-m", msg])
    sha = run_git(root, ["rev-parse", "HEAD"]).stdout.strip()
    return {"tag": name, "hash": sha, "short": sha[:7], "message": msg}


def restore_version(repo: Path | str, tag: str, *, backup: bool = True) -> dict[str, Any]:
    """Restore tracked files from `tag` as a NEW commit on the current branch (history preserved)."""
    root = repo_root(repo)
    guard.check_agent_write(root, "restore a version")
    chk = run_git(root, ["rev-parse", "--verify", f"refs/tags/{tag}"], check=False)
    if chk.returncode != 0:
        raise GitError(f"version tag {tag!r} does not exist")
    bak = backup_commit(root, f"restore-{tag}") if backup else None
    run_git(root, ["rm", "-rf", "--quiet", "--ignore-unmatch", "."])
    run_git(root, ["checkout", tag, "--", "."])
    run_git(root, ["commit", "--allow-empty", "-m", f"Restore version {tag}"])
    sha = run_git(root, ["rev-parse", "HEAD"]).stdout.strip()
    return {"tag": tag, "commit_hash": sha, "short": sha[:7], "backup": bak}


def release_version(
    repo: Path | str,
    tag: str,
    *,
    title: str = "",
    notes: str = "",
    push_tag: bool = True,
    remote: str = "origin",
) -> dict[str, Any]:
    """Optionally push `tag` to `remote` and create a GitHub release via `gh`."""
    root = repo_root(repo)
    guard.check_agent_write(root, "release")
    chk = run_git(root, ["rev-parse", "--verify", f"refs/tags/{tag}"], check=False)
    if chk.returncode != 0:
        raise GitError(f"version tag {tag!r} does not exist")
    refusal = guard.tag_refusal(tag)
    if push_tag and refusal:
        raise GitError(refusal)
    if push_tag:
        run_git(root, ["push", remote, f"refs/tags/{tag}:refs/tags/{tag}"])
    rel = github.create_release(root, tag, title=title or tag, notes=notes)
    return {"tag": tag, "pushed_tag": push_tag, "release": rel}
