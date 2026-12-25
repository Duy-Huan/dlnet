"""Git plumbing of the merge gate: a merge without a checkout, and moving `main` safely.

`merge_tree` merges the experiment into the CURRENT main with `git merge-tree --write-tree`, which
touches no working tree and no index, and applies the one rule that goes beyond git: the rows of
`experiments/LOG.md` are united by ID (`explog.merge_text`). `commit_of` writes the merge commit as
an object (no ref moves). `advance` moves the branch with one compare-and-swap `update-ref`, so a
branch that moved meanwhile is never overwritten, and brings a checkout of that branch along with
`read-tree -m -u` (it refuses before it writes when a file is in the way). Nothing here is called
without `main_lock` held by the caller.
"""

from __future__ import annotations

import contextlib
import os
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from ..cli_util import child_env
from ..gitops.repo import GitError, git_bytes, run_git
from ..project import explog
from ..project.runinfo import LOG
from .data import link_data
from .errors import ExpError
from .paths import STATE_DIR


def git(root: Path, *args: str, check: bool = True) -> str:
    """`git <args>` in `root`; stdout stripped; `ExpError` on failure when `check`."""
    try:
        return run_git(root, list(args), check=check).stdout.strip()
    except GitError as exc:
        raise ExpError(str(exc)) from None


def rev(root: Path, ref: str) -> str | None:
    """The commit `ref` names, or None."""
    res = run_git(root, ["rev-parse", "--verify", "-q", f"{ref}^{{commit}}"], check=False)
    return res.stdout.strip() if res.returncode == 0 else None


def is_ancestor(root: Path, ancestor: str, descendant: str) -> bool:
    res = run_git(root, ["merge-base", "--is-ancestor", ancestor, descendant], check=False)
    return res.returncode == 0


def blob_text(root: Path, ref: str, path: str) -> str | None:
    """`path` as committed at `ref`, or None."""
    res = git_bytes(root, ["show", f"{ref}:{path}"], check=False)
    if res.returncode != 0:
        return None
    return res.stdout.decode("utf-8", "surrogateescape").replace("\r\n", "\n")


def _with_index(root: Path, index: Path, *args: str, text: str | None = None) -> str:
    """Run git against a private index file (the real index and working tree stay untouched)."""
    env = child_env()
    env["GIT_INDEX_FILE"] = str(index)
    env["GIT_TERMINAL_PROMPT"] = "0"
    res = subprocess.run(
        ["git", *args], cwd=str(root), env=env, input=text, capture_output=True, encoding="utf-8", errors="surrogateescape",
        check=False,
    )  # fmt: skip
    if res.returncode != 0:
        raise ExpError((res.stderr or res.stdout).strip() or f"git {' '.join(args)} failed")
    return res.stdout.strip()


def tree_with(root: Path, tree: str, files: dict[str, str]) -> str:
    """The tree `tree` with the text files `files` (`{path: content}`) added or replaced."""
    index = root / STATE_DIR / "tmp" / f"index-{os.getpid()}-{time.monotonic_ns()}"
    index.parent.mkdir(parents=True, exist_ok=True)
    try:
        _with_index(root, index, "read-tree", tree)
        for path, content in files.items():
            blob = git_hash(root, content)
            _with_index(
                root, index, "update-index", "--add", "--cacheinfo", f"100644,{blob},{path}"
            )
        return _with_index(root, index, "write-tree")
    finally:
        index.unlink(missing_ok=True)


def git_hash(root: Path, content: str) -> str:
    """Write `content` as a blob object; its id."""
    res = run_git(root, ["hash-object", "-w", "--stdin"], input_text=content)
    return res.stdout.strip()


def replace_row(text: str, exp_id: str, fields: dict[str, str]) -> str:
    """`text` (a log) with the row `exp_id` set to `fields` (a new row when it is not there)."""
    head, rows, tail = explog.split(text)
    for row in rows:
        if row["ID"] == exp_id:
            row.update(fields)
            break
    else:
        rows.append({"ID": exp_id, **fields})
    body = [explog.HEADER, explog.SEPARATOR, *(explog.render_row(r) for r in rows)]
    return "\n".join([*head, *body, *tail]) + "\n"


def merge_tree(root: Path, main_sha: str, branch_sha: str) -> dict[str, Any]:
    """Merge `branch_sha` into `main_sha` as git would, with the log merged by row.

    `{"tree": sha | None, "conflicts": [path], "notes": [text], "log": text | None}`: `tree` is
    None when anything is in conflict (`conflicts` names the files; a log whose rows collide is
    listed with the IDs); `log` is the merged log text when the log was merged by row."""
    res = run_git(root, ["merge-tree", "--write-tree", "--name-only", main_sha, branch_sha],
                  check=False)  # fmt: skip
    lines = res.stdout.split("\n")
    if res.returncode not in (0, 1) or not lines[0].strip():
        raise ExpError((res.stderr or res.stdout).strip() or "git merge-tree failed")
    tree = lines[0].strip()
    blank = lines.index("") if "" in lines else len(lines)
    conflicts = [ln for ln in lines[1:blank] if ln]
    notes: list[str] = []
    base = git(root, "merge-base", main_sha, branch_sha, check=False).splitlines()
    base_log = blob_text(root, base[0], LOG) if base else None
    ours, theirs = blob_text(root, main_sha, LOG), blob_text(root, branch_sha, LOG)
    merged_log: str | None = None
    both_changed = ours is not None and theirs is not None and ours != theirs
    both_changed = both_changed and base_log not in (ours, theirs)
    if both_changed or LOG in conflicts:
        if ours is None or theirs is None:
            conflicts = sorted({*conflicts, LOG})
            notes.append(f"{LOG} exists on one side only")
        else:
            try:
                merged_log = explog.merge_text(base_log, ours, theirs)
            except explog.LogConflict as exc:
                conflicts = sorted({*conflicts, LOG})
                notes.append(str(exc))
            except explog.LogError as exc:
                conflicts = sorted({*conflicts, LOG})
                notes.append(f"{LOG}: {exc}")
            else:
                conflicts = [c for c in conflicts if c != LOG]
                tree = tree_with(root, tree, {LOG: merged_log})
    return {"tree": None if conflicts else tree, "conflicts": conflicts, "notes": notes,
            "log": merged_log}  # fmt: skip


def commit_of(root: Path, tree: str, parents: list[str], message: str) -> str:
    """Write a commit object for `tree` (no ref moves). The author is the configured git user, or
    `DLNet <dlnet@local>` when git has none."""
    ident: list[str] = []
    for key, fallback in (("user.name", "DLNet"), ("user.email", "dlnet@local")):
        if not run_git(root, ["config", key], check=False).stdout.strip():
            ident += ["-c", f"{key}={fallback}"]
    args = [*ident, "commit-tree", tree]
    for parent in parents:
        args += ["-p", parent]
    return git(root, *args, "-m", message)


def checkout_of(root: Path, branch: str) -> Path | None:
    """The worktree where `branch` is checked out, or None."""
    from ..gitops import worktrees

    for wt in worktrees.list_worktrees(root):
        if wt["branch"] == branch:
            return Path(wt["path"])
    return None


def sync_checkout(folder: Path, old: str, new: str) -> None:
    """Bring the checkout of the branch (moved from `old` to `new`) up to date: a two-way
    `read-tree -m -u`, which keeps unrelated changes and refuses before writing when it must not."""
    git(folder, "read-tree", "-m", "-u", old, new)


def advance(root: Path, branch: str, old: str, new: str, message: str) -> None:
    """Move `refs/heads/<branch>` from `old` to `new` in one step that fails when it is no longer
    `old`, then update the checkout of the branch when there is one. When the checkout cannot be
    updated the branch is put back: it is exactly as before, or exactly after."""
    ref = f"refs/heads/{branch}"
    res = run_git(root, ["update-ref", "-m", message, ref, new, old], check=False)
    if res.returncode != 0:
        raise ExpError(
            f"{branch} moved while the gate ran ({(res.stderr or res.stdout).strip()}): "
            "nothing was changed; run it again"
        )
    folder = checkout_of(root, branch)
    if folder is None:
        return
    try:
        sync_checkout(folder, old, new)
    except BaseException:
        run_git(root, ["update-ref", "-m", "dlnet: rollback", ref, old, new], check=False)
        raise


def put_back(root: Path, branch: str, old: str, new: str) -> None:
    """Undo `advance` (used when a later step fails): the branch goes back to `old` and a checkout
    of it follows, unless it is already there."""
    ref = f"refs/heads/{branch}"
    if rev(root, ref) != new:
        return
    run_git(root, ["update-ref", "-m", "dlnet: rollback", ref, old, new], check=False)
    folder = checkout_of(root, branch)
    if folder is not None:
        run_git(folder, ["read-tree", "-m", "-u", new, old], check=False)


@contextlib.contextmanager
def scratch_checkout(root: Path, commit: str, label: str) -> Iterator[Path]:
    """A detached checkout of `commit` under `.dlnet/tmp/` with the project's data linked in; gone
    afterwards, also when the caller fails."""
    folder = root / STATE_DIR / "tmp" / f"{label}-{os.getpid()}-{time.monotonic_ns()}"
    folder.parent.mkdir(parents=True, exist_ok=True)
    git(root, "worktree", "prune")
    git(root, "worktree", "add", "--detach", str(folder), commit)
    try:
        link_data(root, folder)
        yield folder
    finally:
        run_git(root, ["worktree", "remove", "--force", str(folder)], check=False)
        shutil.rmtree(folder, ignore_errors=True)
        run_git(root, ["worktree", "prune"], check=False)
