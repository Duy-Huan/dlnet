"""Lock files: one writer at a time, with a timeout instead of a hang.

`file_lock` takes an exclusive `flock` on a file (a lock dies with its process, so a crash never
leaves a stale lock). `main_lock` is the one lock for changes to `main`: the merge of package
exp-merge-gate takes it; the file names the owner so a refusal can say who holds it.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from collections.abc import Iterator
from pathlib import Path

from .errors import ExpError
from .paths import LOCKS_REL, project_root

try:
    import fcntl
except ImportError:  # pragma: no cover - Windows has no fcntl
    fcntl = None  # type: ignore[assignment]

POLL = 0.05
MAIN_LOCK = "main.lock"


def _try_lock(fd: int) -> bool:
    if fcntl is None:  # pragma: no cover - Windows
        import msvcrt

        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        except OSError:
            return False
        return True
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


@contextlib.contextmanager
def file_lock(
    path: Path | str, *, timeout: float = 30.0, what: str = "a lock", owner: str = ""
) -> Iterator[None]:
    """Hold an exclusive lock on `path` (created with its folder); `ExpError` after `timeout` s.

    `owner` (a text) is written into the file while the lock is held."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(target, os.O_RDWR | os.O_CREAT, 0o644)
    deadline = time.monotonic() + timeout
    try:
        while not _try_lock(fd):
            if time.monotonic() >= deadline:
                held = _read_owner(target)
                raise ExpError(
                    f"{what} is busy ({target.name}"
                    + (f", held by: {held}" if held else "")
                    + "): try again in a moment"
                )
            time.sleep(POLL)
        if owner:
            os.ftruncate(fd, 0)
            os.write(fd, owner.encode("utf-8"))
        yield
    finally:
        os.close(fd)  # closing the descriptor releases the lock


def _read_owner(path: Path) -> str:
    try:
        raw = path.read_text(encoding="utf-8").strip()
    except OSError:  # pragma: no cover - the file was just opened
        return ""
    try:
        info = json.loads(raw)
        return f"{info['what']} (pid {info['pid']})"
    except (ValueError, KeyError, TypeError):
        return ""


def main_lock(
    path: Path | str, what: str, *, timeout: float = 60.0
) -> contextlib.AbstractContextManager[None]:
    """The exclusive lock for changes to `main` (a merge, a release of the log): hold it for the
    whole change. `what` names the change in the refusal of whoever waits (`merge E012`)."""
    owner = json.dumps({"what": what, "pid": os.getpid(), "since": time.time()})
    return file_lock(
        project_root(path) / LOCKS_REL / MAIN_LOCK, timeout=timeout, what="main", owner=owner
    )
