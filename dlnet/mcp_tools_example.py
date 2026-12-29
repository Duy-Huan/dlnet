"""The `dlnet_example` MCP tool handler. Mixin of `mcp_tools.Service`.

Actions: `list`, `show`, `copy`, `import`, `check`, `run`, `status`, `results`, `register`.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from . import service
from .notebook import catalog, check, runner
from .service import ServiceError


class ExampleTools:
    """`dlnet_example`: list, show, copy, import, check, run, status, results, register."""

    ws: Any
    jobs: Any
    default_wait: float
    _wait: Any
    _result: Any

    def tool_example(self, a: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
        action = str(a.get("action") or "list")
        if action == "list":
            return {
                "examples": [e.summary() for e in catalog.list_examples(workspace=self.ws.root)]
            }
        if action == "show":
            ex_id = self._need_str(a, "example")
            try:
                return catalog.show_example(ex_id, workspace=self.ws.root)
            except KeyError:
                raise ServiceError(f"unknown example {ex_id!r}", error_id="E-NOT-FOUND") from None
        if action == "copy":
            return self._example_copy(a)
        if action == "import":
            return self._example_import(a)
        if action == "check":
            folder = self.ws.path(self._need_str(a, "path"), must_exist=True)
            return check.check_example(folder)
        if action == "run":
            return self._example_run(a, progress, cancelled)
        if action == "status":
            jid = self._need_str(a, "job_id")
            job = self.jobs.get(jid)
            res = dict(self._result(job))
            self._collect_example_run(job)  # a sandbox run finished: copy its results to the folder
            return res
        if action == "results":
            folder = self.ws.path(self._need_str(a, "path"), must_exist=True)
            return runner.collect_results(folder)
        if action == "register":
            return self._example_register(a)
        raise ServiceError(f"unknown example action {action!r}", error_id="E-ARGS-INVALID")

    @staticmethod
    def _need_str(a: dict[str, Any], key: str) -> str:
        val = a.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ServiceError(f"example action requires {key!r}", error_id="E-ARGS-INVALID")
        return val.strip()

    def _example_copy(self, a: dict[str, Any]) -> dict[str, Any]:
        ex_id = self._need_str(a, "example")
        try:
            entry = catalog.get_example(ex_id)
        except KeyError:
            raise ServiceError(f"unknown example {ex_id!r}", error_id="E-NOT-FOUND") from None
        rel = str(a.get("slug") or f"examples/{entry.field}/{entry.topic}")
        dst = self.ws.path(rel)
        if dst.exists() and (not dst.is_dir() or any(dst.iterdir())):
            raise ServiceError(f"{rel} already exists and is not empty", error_id="E-EXISTS")
        dst.mkdir(parents=True, exist_ok=True)
        for fname in catalog.PACKAGED_FILES:
            src_f = entry.path / fname
            if src_f.is_file():
                shutil.copyfile(src_f, dst / fname)
        return {
            "example_id": entry.id,
            "path": dst.relative_to(self.ws.root).as_posix(),
            "files": sorted(p.name for p in dst.iterdir() if p.is_file()),
        }

    def _example_import(self, a: dict[str, Any]) -> dict[str, Any]:
        source = a.get("source")
        text = a.get("text")
        resolved: str | None = None
        if isinstance(source, str) and source.strip():
            full = self.ws.path(source.strip(), must_exist=True)
            if self.ws.private(full):  # import returns the file's text: the private guard applies (BUG-276)
                raise ServiceError(
                    f"{self.ws.rel(full)} is private (it holds the server's token)",
                    error_id="E-PATH-REFUSED",
                )
            resolved = str(full)
        try:
            return catalog.import_source(resolved, text=text if isinstance(text, str) else None)
        except (ValueError, FileNotFoundError) as exc:
            raise ServiceError(str(exc), error_id="E-ARGS-INVALID") from None

    def _example_run(self, a: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
        folder = self.ws.path(self._need_str(a, "path"), must_exist=True)
        run_dir: Path = folder
        extra: dict[str, str] = {}
        if self.ws.sandbox and not self.ws.write_protected(folder):
            # Under --sandbox the folder is client-writable: never run it in place. Identify the
            # shipped example it is a copy of and run a fresh copy the server makes in a place no
            # client can reach, so a planted importable file cannot be loaded and a file swapped
            # after this check (while the job waits in the queue) is never executed (BUG-223/274/275).
            entry = catalog.shipped_example_for(folder)
            if entry is None:
                raise ServiceError(
                    f"{self.ws.rel(folder)}: refusing to run client-modified code in sandbox mode",
                    error_id="E-PATH-REFUSED",
                )
            run_dir = Path(tempfile.mkdtemp(prefix="dlnet-example-"))
            for p in sorted(entry.path.rglob("*")):
                if p.is_file():
                    rel = p.relative_to(entry.path)
                    (run_dir / rel).parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(p, run_dir / rel)
            extra = {"example_src": str(run_dir), "example_dst": self.ws.rel(folder)}
        work = run_dir if run_dir.is_dir() else run_dir.parent  # a .ipynb path: run in its folder (BUG-233)
        timeout = int(a.get("timeout", 600))
        cmd = [*service.python(), "example", "run", str(run_dir), "--timeout", str(timeout)]
        job = self.jobs.submit(
            "example", cmd, cwd=work, out=None if extra else work,
            title=f"example run {folder.name}", extra=extra or None,
        )  # fmt: skip
        out = dict(self._wait(job, a, progress, cancelled))
        self._collect_example_run(job)
        return out

    def _collect_example_run(self, job: Any) -> None:
        """Hand the results of a sandbox example run back to the folder of the example: copy every
        file the run produced in the server-only copy into the client's folder, then remove the
        copy. Idempotent (called from `run` and `status`); a no-op for an in-place run."""
        extra = job.extra or {}
        src, dst = extra.get("example_src"), extra.get("example_dst")
        if not src or not dst or job.status not in service.FINAL:
            return
        src_p = Path(src)
        if not src_p.exists():  # already collected
            return
        dst_p = self.ws.path(dst)
        for p in sorted(src_p.rglob("*")):
            if p.is_file():
                rel = p.relative_to(src_p)
                (dst_p / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(p, dst_p / rel)
        shutil.rmtree(src_p, ignore_errors=True)

    def _example_register(self, a: dict[str, Any]) -> dict[str, Any]:
        folder = self.ws.path(self._need_str(a, "path"), must_exist=True)
        field = str(a.get("field") or "tabular")
        topic = a.get("topic")
        try:
            return catalog.register_example(
                folder, self.ws.root, field=field, topic=str(topic) if topic else None
            )
        except ValueError as exc:
            raise ServiceError(str(exc), error_id="E-ARGS-INVALID") from None
