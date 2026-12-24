"""Where things live: the layout of `.dlnet/` and the names of experiment branches.

    <project>/.dlnet/worktrees/E012          the worktree of experiment E012
    <project>/.dlnet/registry/worktrees.json the registry (see `registry.py`)
    <project>/.dlnet/locks/                  lock files (see `locks.py`)
    branch  dlnet/exp/E012-<slug>            where the experiment's commits go
    branch  dlnet/archive/E012               what `exp close` (package exp-merge-gate) leaves behind

`<project>` is always the primary worktree of the repository, whatever folder a caller gives.
"""

from __future__ import annotations

import re
import unicodedata
from pathlib import Path

from ..gitops import repo, worktrees
from ..project import explog
from .errors import ExpError

STATE_DIR = ".dlnet"
WORKTREES_REL = f"{STATE_DIR}/worktrees"
REGISTRY_REL = f"{STATE_DIR}/registry/worktrees.json"
LOCKS_REL = f"{STATE_DIR}/locks"
BRANCH_PREFIX = "dlnet/exp/"
ARCHIVE_PREFIX = "dlnet/archive/"
EXCLUDE_LINE = ".dlnet/"
_BRANCH_RE = re.compile(r"^dlnet/exp/(E\d{3,})-")
SLUG_MAX = 40


def project_root(path: Path | str) -> Path:
    """The primary worktree of the repository that contains `path` (a folder of an experiment
    worktree gives the project, not the worktree); `ExpError` when it is not a git repository."""
    folder = Path(path)
    if not folder.exists():
        raise ExpError(f"{folder} does not exist")
    if not repo.is_repo(folder):
        raise ExpError(
            f"{folder} is not a git repository: create a project with `dlnet project new --git`"
        )
    return worktrees.primary_worktree(folder)


def check_id(exp_id: str) -> str:
    """`exp_id` when it looks like `E012`; `ExpError` otherwise."""
    if not explog.ID_RE.match(exp_id or ""):
        raise ExpError(f"bad experiment ID {exp_id!r}; expected E001, E002, ...")
    return exp_id


def worktree_path(root: Path | str, exp_id: str) -> Path:
    """`<project>/.dlnet/worktrees/<exp_id>` (not necessarily existing)."""
    return Path(root) / WORKTREES_REL / exp_id


def slugify(text: str) -> str:
    """Lower-case ASCII words joined by `-`, at most 40 characters; `exp` when nothing is left."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:SLUG_MAX].strip("-")
    return slug or "exp"


def branch_name(exp_id: str, hypothesis: str) -> str:
    """`dlnet/exp/E012-<slug of the hypothesis>`."""
    return f"{BRANCH_PREFIX}{exp_id}-{slugify(hypothesis)}"


def exp_id_of_branch(branch: str) -> str | None:
    """`E012` for `dlnet/exp/E012-...`, else None."""
    match = _BRANCH_RE.match(branch or "")
    return match.group(1) if match else None


def is_experiment_branch(branch: str) -> bool:
    """True for an experiment branch or its archive: neither is ever pushed."""
    return bool(_BRANCH_RE.match(branch or "")) or (branch or "").startswith(ARCHIVE_PREFIX)


def ensure_excluded(root: Path | str, line: str = EXCLUDE_LINE) -> None:
    """List `line` (`.dlnet/`) in `<git-common-dir>/info/exclude`, so `git status` stays clean
    everywhere."""
    exclude = repo.common_git_dir(root) / "info" / "exclude"
    text = exclude.read_text(encoding="utf-8") if exclude.is_file() else ""
    if line not in (ln.strip() for ln in text.splitlines()):
        exclude.parent.mkdir(parents=True, exist_ok=True)
        sep = "" if (not text or text.endswith("\n")) else "\n"
        exclude.write_text(f"{text}{sep}{line}\n", encoding="utf-8")
