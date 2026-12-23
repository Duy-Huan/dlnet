"""`.dlnet/registry/worktrees.json`: what `dlnet exp start` created, one entry per experiment.

    {"version": 1, "worktrees": {"E012": {id, hypothesis, branch, path, base, base_sha, agent,
        model, state, mlflow_experiment, created, synced_sha?, agents: [claim, ...]}}}

Reads need no lock (a write replaces the file in one step). Every change goes through `update`,
which holds the registry lock, so two `exp start` at the same time never lose each other's entry.
"""

from __future__ import annotations

import contextlib
import json
import os
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .errors import ExpError
from .locks import file_lock
from .paths import LOCKS_REL, REGISTRY_REL, check_id

VERSION = 1
Entries = dict[str, dict[str, Any]]


def registry_path(root: Path | str) -> Path:
    return Path(root) / REGISTRY_REL


def entries(root: Path | str) -> Entries:
    """Every entry by experiment ID (empty when nothing was started)."""
    path = registry_path(root)
    if not path.is_file():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        return dict(doc["worktrees"])
    except (ValueError, KeyError, TypeError) as exc:
        raise ExpError(f"the registry {path} is not valid JSON ({exc}): fix or remove it") from None


def require(root: Path | str, exp_id: str) -> dict[str, Any]:
    """The entry of `exp_id`; `ExpError` for a bad ID or when nothing was started under it."""
    check_id(exp_id)
    entry = entries(root).get(exp_id)
    if entry is None:
        raise ExpError(
            f"no experiment worktree {exp_id}: `dlnet exp list` shows the ones there are"
        )
    return entry


def get(root: Path | str, exp_id: str) -> dict[str, Any] | None:
    """The entry of `exp_id`, or None."""
    return entries(root).get(exp_id)


def _write(path: Path, items: Entries) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(
            json.dumps({"version": VERSION, "worktrees": items}, indent=2, sort_keys=True) + "\n"
        )
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


@contextlib.contextmanager
def locked(root: Path | str, timeout: float = 30.0) -> Iterator[None]:
    """Hold the registry lock (re-read inside it: another process may have written)."""
    with file_lock(Path(root) / LOCKS_REL / "registry.lock", timeout=timeout, what="the registry"):
        yield


def update(root: Path | str, change: Callable[[Entries], Any], *, hold: bool = True) -> Any:
    """Run `change(entries)` under the lock, then write the (mutated) entries; returns its result.

    `hold=False` is for a caller that already holds `locked(root)`."""
    path = registry_path(root)
    manager = locked(root) if hold else contextlib.nullcontext()
    with manager:
        items = entries(root)
        result = change(items)
        _write(path, items)
    return result
