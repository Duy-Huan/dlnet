"""The data of an experiment: links to the project's own `data/`, never copies.

A project ignores the contents of `data/` (only `README.md` and `manifest.json` are committed), so
a worktree starts with no data. `link_data` makes a symbolic link for every file under the
project's `data/` that the worktree does not have, so `dlnet project check` (the manifest hashes)
and training find the same files, while `runs/` stays in the worktree. The links are ignored by git
like the data itself. `exp update` links files that appeared later and drops links that went dead.
"""

from __future__ import annotations

import os
from pathlib import Path

from .errors import ExpError

__all__ = ["ExpError", "link_data"]


def link_data(root: Path | str, worktree: Path | str) -> int:
    """Link the files of `<root>/data` into `<worktree>/data`; returns how many links were made."""
    source, target = Path(root) / "data", Path(worktree) / "data"
    made = 0
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_dir():
                continue
            rel = path.relative_to(source)
            link = target / rel
            if link.exists() or link.is_symlink():
                continue
            link.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.symlink(path.resolve(), link)
            except OSError as exc:
                raise ExpError(
                    f"cannot link data/{rel.as_posix()} into the worktree ({exc}); "
                    "on Windows enable symbolic links (developer mode)"
                ) from None
            made += 1
    if target.is_dir():
        for path in target.rglob("*"):
            if path.is_symlink() and not path.exists():
                path.unlink()
    return made
