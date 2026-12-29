"""GitHub wrapper calling the user's own `gh` CLI (no tokens stored by DLNet)."""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from ..cli_util import child_env

_ACCOUNT_RE = re.compile(r"account\s+([^\s(]+)")


class GhError(RuntimeError):
    """Raised when a `gh` command fails or a safety check refuses an operation."""

    def __init__(
        self,
        message: str,
        *,
        cmd: Sequence[str] = (),
        returncode: int = 1,
        stderr: str = "",
    ) -> None:
        super().__init__(message)
        self.cmd = tuple(cmd)
        self.returncode = returncode
        self.stderr = stderr


def run_gh(
    args: Sequence[str],
    *,
    cwd: Path | str | None = None,
    check: bool = True,
) -> subprocess.CompletedProcess[str]:
    """Run `gh <args>` with `cli_util.child_env()`. DLNet never stores GitHub tokens."""
    cmd = ["gh", *args]
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd is not None else None,
            env=child_env(),
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except FileNotFoundError:
        raise GhError(
            "GitHub CLI (`gh`) is not installed or not on PATH",
            cmd=cmd,
            returncode=127,
        ) from None
    if check and res.returncode != 0:
        msg = (res.stderr or res.stdout).strip() or f"gh {' '.join(args)} failed"
        raise GhError(msg, cmd=cmd, returncode=res.returncode, stderr=res.stderr)
    return res


def auth_status(cwd: Path | str | None = None) -> dict[str, Any]:
    """Check whether the user is signed in to `gh`."""
    res = run_gh(["auth", "status"], cwd=cwd, check=False)
    combined = (res.stdout + "\n" + res.stderr).strip()
    m = _ACCOUNT_RE.search(combined)
    return {
        "authenticated": res.returncode == 0,
        "account": m.group(1) if (res.returncode == 0 and m) else None,
        "raw": combined,
    }


def repo_info(repo: Path | str) -> dict[str, Any]:
    """Inspect the linked GitHub repository via `gh repo view`."""
    fields = "nameWithOwner,visibility,isPrivate,url,forkCount,defaultBranchRef"
    out = run_gh(["repo", "view", "--json", fields], cwd=repo).stdout
    return dict(json.loads(out))


def create_repo(
    repo: Path | str,
    name: str,
    *,
    private: bool = False,
    description: str = "",
    push: bool = False,
) -> dict[str, Any]:
    """Create a GitHub repository (public by default per owner decision; `--private` available)."""
    vis_flag = "--private" if private else "--public"
    args = [
        "repo",
        "create",
        name,
        vis_flag,
        "--source",
        str(Path(repo).resolve()),
        "--remote",
        "origin",
    ]
    if description:
        args += ["--description", description]
    if push:
        args.append("--push")
    res = run_gh(args, cwd=repo)
    return {
        "name": name,
        "visibility": "private" if private else "public",
        "pushed": push,
        "output": (res.stdout + res.stderr).strip(),
    }


def check_visibility(repo: Path | str) -> dict[str, Any]:
    """Return the current GitHub repository visibility and fork count."""
    info = repo_info(repo)
    vis = str(info.get("visibility") or ("private" if info.get("isPrivate") else "public")).lower()
    return {
        "repo": info.get("nameWithOwner", ""),
        "visibility": vis,
        "is_private": bool(info.get("isPrivate", vis == "private")),
        "fork_count": int(info.get("forkCount", 0)),
        "url": info.get("url", ""),
    }


def set_visibility(
    repo: Path | str,
    visibility: str,
    *,
    confirm: bool = False,
) -> dict[str, Any]:
    """Change repository visibility; requires explicit `confirm=True` (never implicit)."""
    vis = visibility.strip().lower()
    if vis not in ("public", "private"):
        raise ValueError(f"visibility must be 'public' or 'private', got {visibility!r}")
    if not confirm:
        raise GhError(
            f"changing repository visibility to {vis!r} requires explicit confirmation (confirm=True)"
        )
    res = run_gh(
        ["repo", "edit", "--visibility", vis, "--accept-visibility-change-consequences"],
        cwd=repo,
    )
    return {"visibility": vis, "changed": True, "output": (res.stdout + res.stderr).strip()}


def delete_repo(
    name_with_owner: str,
    *,
    confirm_delete: str | None = None,
    cwd: Path | str | None = None,
) -> dict[str, Any]:
    """Delete a remote GitHub repository; requires typed confirmation matching `owner/repo`."""
    if confirm_delete != name_with_owner:
        raise GhError(f"deleting remote repository requires typed confirmation {name_with_owner!r}")
    res = run_gh(["repo", "delete", name_with_owner, "--yes"], cwd=cwd)
    return {"repo": name_with_owner, "deleted": True, "output": (res.stdout + res.stderr).strip()}


def list_issues(
    repo: Path | str,
    *,
    state: str = "open",
    limit: int = 30,
) -> list[dict[str, Any]]:
    """Read-only list of GitHub issues."""
    fields = "number,title,state,author,url,updatedAt"
    out = run_gh(
        ["issue", "list", "--state", state, "--limit", str(limit), "--json", fields],
        cwd=repo,
    ).stdout
    return list(json.loads(out or "[]"))


def list_prs(
    repo: Path | str,
    *,
    state: str = "open",
    limit: int = 30,
) -> list[dict[str, Any]]:
    """Read-only list of GitHub pull requests."""
    fields = "number,title,state,headRefName,baseRefName,author,url,updatedAt"
    out = run_gh(
        ["pr", "list", "--state", state, "--limit", str(limit), "--json", fields],
        cwd=repo,
    ).stdout
    return list(json.loads(out or "[]"))


def list_releases(repo: Path | str, *, limit: int = 20) -> list[dict[str, Any]]:
    """Read-only list of GitHub releases."""
    fields = "tagName,name,isDraft,isPrerelease,publishedAt"
    out = run_gh(
        ["release", "list", "--limit", str(limit), "--json", fields],
        cwd=repo,
    ).stdout
    return list(json.loads(out or "[]"))


def create_release(
    repo: Path | str,
    tag: str,
    *,
    title: str = "",
    notes: str = "",
) -> dict[str, Any]:
    """Create a GitHub release for `tag`."""
    if tag.startswith("-"):
        raise GhError(f"{tag!r} is not a valid tag: it must not start with '-'")
    args = ["release", "create", tag, "--title", title or tag, "--notes", notes]
    res = run_gh(args, cwd=repo)
    return {"tag": tag, "title": title or tag, "output": (res.stdout + res.stderr).strip()}
