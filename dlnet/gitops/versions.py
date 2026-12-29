"""Version tags, non-destructive restore as a new commit, and optional GitHub release."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from . import github, guard
from .commit import backup_commit
from .repo import GitError, check_ref, repo_root, run_git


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
    name = check_ref(tag.strip(), "version tag name")
    if not name:
        raise GitError("version tag name must not be empty")
    chk = run_git(root, ["check-ref-format", "--allow-onelevel", f"refs/tags/{name}"], check=False)
    if chk.returncode != 0:
        raise GitError(f"invalid version tag name {name!r}")
    msg = message.strip() or f"Version {name}"
    run_git(root, ["tag", "-a", "-m", msg, "--end-of-options", name])
    sha = run_git(root, ["rev-parse", "HEAD"]).stdout.strip()
    return {"tag": name, "hash": sha, "short": sha[:7], "message": msg}


def _restore_commit(root: Path, tag: str) -> str:
    """A commit on top of HEAD with the files of `tag`; no ref, index or file changes. It is signed
    when the user signs commits (`commit-tree` does not read that setting itself)."""
    sign = run_git(root, ["config", "--type=bool", "commit.gpgsign"], check=False).stdout.strip()
    args = ["commit-tree", *(["-S"] if sign == "true" else []), "-p", "HEAD"]
    args += ["-m", f"Restore version {tag}", f"refs/tags/{tag}^{{tree}}"]
    return run_git(root, args).stdout.strip()


def restore_version(repo: Path | str, tag: str, *, backup: bool = True) -> dict[str, Any]:
    """Restore tracked files from `tag` as a NEW commit on the current branch (history preserved).

    The commit is made first and the checkout then moves to it with a fast-forward, which git refuses
    before it writes anything when an uncommitted, untracked or ignored file is in the way: without
    a backup, too, no work is lost, whatever fails (BUG-225)."""
    root = repo_root(repo)
    guard.check_agent_write(root, "restore a version")
    check_ref(tag, "version tag name")
    chk = run_git(root, ["rev-parse", "--verify", f"refs/tags/{tag}"], check=False)
    if chk.returncode != 0:
        raise GitError(f"version tag {tag!r} does not exist")
    bak = backup_commit(root, f"restore-{tag}") if backup else None
    sha = _restore_commit(root, tag)
    move = ["merge", "--ff-only", "--no-overwrite-ignore", "--no-verify-signatures", sha]
    res = run_git(root, move, check=False)
    if res.returncode != 0:
        raise GitError(
            f"version {tag!r} was not restored and no file was changed. Commit the uncommitted "
            "work that is in the way, move it away, or restore with the safety backup (without "
            f"--no-backup). git says: {(res.stderr or res.stdout).strip()}",
            returncode=res.returncode,
            stderr=res.stderr,
        )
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
    check_ref(tag, "version tag name")
    check_ref(remote, "remote")
    chk = run_git(root, ["rev-parse", "--verify", f"refs/tags/{tag}"], check=False)
    if chk.returncode != 0:
        raise GitError(f"version tag {tag!r} does not exist")
    refusal = guard.tag_refusal(tag)
    if push_tag and refusal:
        raise GitError(refusal)
    if push_tag:
        run_git(root, ["push", "--end-of-options", remote, f"refs/tags/{tag}:refs/tags/{tag}"])
    rel = github.create_release(root, tag, title=title or tag, notes=notes)
    return {"tag": tag, "pushed_tag": push_tag, "release": rel}
