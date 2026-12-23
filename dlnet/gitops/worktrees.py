"""Git worktrees under `<repo>/.dlnet/worktree/<name>` with 'newer edits elsewhere' detection."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from .repo import GitError, changed_files, repo_root, run_git

WORKTREE_REL = Path(".dlnet") / "worktree"
WORKTREE_IGNORE = ".dlnet/worktree/"
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")


def ensure_worktree_ignored(repo: Path | str) -> None:
    """Ensure `.dlnet/worktree/` is listed in `<repo>/.gitignore`."""
    root = repo_root(repo)
    gi = root / ".gitignore"
    text = gi.read_text(encoding="utf-8") if gi.is_file() else ""
    lines = [ln.strip() for ln in text.splitlines()]
    if WORKTREE_IGNORE not in lines:
        sep = "" if (not text or text.endswith("\n")) else "\n"
        gi.write_text(f"{text}{sep}{WORKTREE_IGNORE}\n", encoding="utf-8")


def _parse_porcelain(text: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    for block in text.strip().split("\n\n"):
        cur: dict[str, Any] = {}
        for line in block.splitlines():
            if line.startswith("worktree "):
                cur["path"] = str(Path(line.removeprefix("worktree ").strip()).resolve())
            elif line.startswith("HEAD "):
                cur["head"] = line.removeprefix("HEAD ").strip()
            elif line.startswith("branch "):
                ref = line.removeprefix("branch ").strip()
                cur["branch"] = ref.removeprefix("refs/heads/")
            elif line == "detached":
                cur["detached"] = True
        if cur:
            entries.append(cur)
    return entries


def primary_worktree(repo: Path | str) -> Path:
    """The first worktree of the repository (the one with `.git` inside), whatever `repo` is."""
    raw = run_git(repo, ["worktree", "list", "--porcelain"]).stdout
    return Path(_parse_porcelain(raw)[0]["path"])


def _latest_dirty_mtime(wt_path: Path, files: list[dict[str, str]]) -> float:
    mtimes = [
        (wt_path / f["path"]).stat().st_mtime for f in files if (wt_path / f["path"]).exists()
    ]
    return max(mtimes, default=0.0)


def list_worktrees(repo: Path | str) -> list[dict[str, Any]]:
    """List worktrees with dirty status and a 'newer edits elsewhere' notice."""
    root = repo_root(repo)
    raw = run_git(root, ["worktree", "list", "--porcelain"]).stdout
    entries = _parse_porcelain(raw)
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(entries):
        wt_path = Path(item["path"])
        files = changed_files(wt_path) if wt_path.is_dir() else []
        mtime = _latest_dirty_mtime(wt_path, files)
        rows.append(
            {
                "path": item["path"],
                "head": item.get("head", ""),
                "branch": item.get("branch", "HEAD"),
                "detached": bool(item.get("detached", False)),
                "is_main": idx == 0,
                "dirty": len(files) > 0,
                "changed_count": len(files),
                "latest_mtime": mtime,
                "newer_edits_elsewhere": False,
                "newer_worktrees": [],
            }
        )
    for row in rows:
        others = [
            o["path"]
            for o in rows
            if o["path"] != row["path"] and o["dirty"] and o["latest_mtime"] > row["latest_mtime"]
        ]
        row["newer_edits_elsewhere"] = len(others) > 0
        row["newer_worktrees"] = others
    return rows


def add_worktree(
    repo: Path | str,
    name: str,
    *,
    branch: str | None = None,
    base: str | None = None,
) -> dict[str, Any]:
    """Create a worktree at `<repo>/.dlnet/worktree/<name>` and ensure it is git-ignored."""
    if not _NAME_RE.match(name):
        raise GitError(
            f"invalid worktree name {name!r}: use letters, digits, '.', '_' or '-' (no slashes)"
        )
    root = repo_root(repo)
    ensure_worktree_ignored(root)
    wt_dir = (root / WORKTREE_REL / name).resolve()
    wt_dir.parent.mkdir(parents=True, exist_ok=True)
    target_branch = branch or name
    exists = run_git(
        root, ["show-ref", "--verify", "--quiet", f"refs/heads/{target_branch}"], check=False
    )
    if exists.returncode == 0:
        run_git(root, ["worktree", "add", str(wt_dir), target_branch])
    else:
        args = ["worktree", "add", "-b", target_branch, str(wt_dir)]
        if base:
            args.append(base)
        run_git(root, args)
    return {"name": name, "path": str(wt_dir), "branch": target_branch}


def remove_worktree(
    repo: Path | str,
    name_or_path: str,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Remove a non-main worktree by its name under `.dlnet/worktree/` or by its path."""
    root = repo_root(repo)
    wts = list_worktrees(root)
    main_path = wts[0]["path"]
    candidate = (root / WORKTREE_REL / name_or_path).resolve()
    target = str(candidate) if candidate.exists() else str(Path(name_or_path).resolve())
    if target == main_path:
        raise GitError("cannot remove the main worktree")
    args = ["worktree", "remove"]
    if force:
        args.append("--force")
    args.append(target)
    run_git(root, args)
    return {"removed": target}
