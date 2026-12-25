"""A lock over the threads of this process and over every DLNet process on the same workspace.

The dashboard (`dlnet ui`), the MCP server (`dlnet serve`) and a command line may look at one sweep,
study or benchmark at the same time, and each of them moves it on (`advance`). Without a common lock
two of them start the same trial (BUG-072)."""

from __future__ import annotations

import contextlib
import threading
from pathlib import Path
from types import TracebackType

from .service import ServiceError


class Busy(ServiceError):
    """Another process holds the lock for longer than the wait."""


class SharedLock:
    """Re-entrant, like `threading.RLock`; the file lock is taken by the outermost `with` and dies
    with its process, so a crash leaves nothing behind."""

    def __init__(self, path: Path, what: str, wait: float = 30.0) -> None:
        self.path, self.what, self.wait = Path(path), what, wait
        self._threads = threading.RLock()
        self._depth = 0
        self._file: contextlib.AbstractContextManager[None] | None = None

    def __enter__(self) -> None:
        from .exp.errors import ExpError  # here: dlnet.exp imports the service layer
        from .exp.locks import file_lock

        self._threads.acquire()
        try:
            if self._depth == 0:
                held = file_lock(self.path, timeout=self.wait, what=self.what)
                held.__enter__()
                self._file = held
        except ExpError as e:
            self._threads.release()
            raise Busy(str(e), error_id="E-JOB-BUSY") from None
        except BaseException:
            self._threads.release()
            raise
        self._depth += 1

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        self._depth -= 1
        try:
            if self._depth == 0 and self._file is not None:
                held, self._file = self._file, None
                held.__exit__(None, None, None)
        finally:
            self._threads.release()
