"""The `dlnet_example` MCP tool handler. Mixin of `mcp_tools.Service`.

Actions: `list`, `show`, `copy`, `import`, `check`, `run`, `status`, `results`, `register`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from . import service
from .notebook import catalog, check, runner
from .service import ServiceError


def _shipped_hashes() -> set[str]:
    hashes: set[str] = set()
    for ex in catalog.list_examples():
        for p in ex.path.rglob("*"):
            if p.is_file() and p.suffix in (".py", ".ipynb"):
                hashes.add(hashlib.sha256(p.read_bytes()).hexdigest())
    return hashes


def _check_shipped_example(folder: Path, ws: Any) -> None:
    allowed = _shipped_hashes()
    files = [folder] if folder.is_file() else [p for p in folder.rglob("*") if p.is_file()]
    for p in files:
        if p.suffix == ".py":
            if hashlib.sha256(p.read_bytes()).hexdigest() not in allowed:
                raise ServiceError(
                    f"{ws.rel(p)}: refusing to run client-modified code in sandbox mode",
                    error_id="E-PATH-REFUSED",
                )
        elif p.suffix == ".ipynb":
            raw = p.read_bytes()
            if hashlib.sha256(raw).hexdigest() not in allowed:
                try:
                    nb = json.loads(raw.decode("utf-8"))
                    code_cells = [c for c in nb.get("cells") or [] if c.get("cell_type") == "code"]
                except (ValueError, UnicodeDecodeError):
                    code_cells = [1]
                if code_cells:
                    raise ServiceError(
                        f"{ws.rel(p)}: refusing to run client-modified notebook in sandbox mode",
                        error_id="E-PATH-REFUSED",
                    )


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
            return dict(self._result(self.jobs.get(jid)))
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
            resolved = str(self.ws.path(source.strip(), must_exist=True))
        try:
            return catalog.import_source(resolved, text=text if isinstance(text, str) else None)
        except (ValueError, FileNotFoundError) as exc:
            raise ServiceError(str(exc), error_id="E-ARGS-INVALID") from None

    def _example_run(self, a: dict[str, Any], progress: Any, cancelled: Any) -> dict[str, Any]:
        folder = self.ws.path(self._need_str(a, "path"), must_exist=True)
        if self.ws.sandbox and not self.ws.write_protected(folder):
            _check_shipped_example(folder, self.ws)
        timeout = int(a.get("timeout", 600))
        cmd = [
            *service.python(),
            "example",
            "run",
            str(folder),
            "--timeout",
            str(timeout),
        ]
        job = self.jobs.submit(
            "example", cmd, cwd=folder, out=folder, title=f"example run {folder.name}"
        )
        return dict(self._wait(job, a, progress, cancelled))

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
