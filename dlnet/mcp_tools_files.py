"""Workspace, file transfer and resource tools: info, files, read/write/fetch, export, archive,
delete. Mixin of `mcp_tools.Service`."""

from __future__ import annotations

import base64
import ipaddress
import os
import secrets
import shutil
import socket
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import envsetup, exp_service, netutil, service
from .mcp_schema import INSTRUCTIONS, RESOURCE_FILES
from .service import ServiceError


def _open(req, timeout):
    return netutil._open(req, timeout)  # looked up at call time, so a test patching netutil is seen


class FileTools:
    """Workspace, file transfer and resource tools: info, files, read/write/fetch, export, archive, delete."""

    def tool_doctor(self, a, progress, cancelled):
        from . import doctor

        return doctor.report(
            doctor.run_checks(smoke=bool(a.get("smoke")), offline=bool(a.get("offline")))
        )

    def tool_info(self, a, progress, cancelled):
        import torch

        from . import __version__, zoo
        from .zoo import families

        cuda = torch.cuda.is_available()
        return {
            "dlnet": __version__, "torch": torch.__version__,
            "gpus": envsetup.scan()["gpus"],
            "device": {"cuda": cuda, "gpu": torch.cuda.get_device_name(0) if cuda else None,
                       "mps": bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()),
                       "cpu_threads": os.cpu_count()},
            "workspace": {"root": str(self.ws.root) if not self.sandbox else "(server side)",
                          "layout": {"data/": "datasets and paper cards", "runs/": "one folder per design run",
                                     "jobs/": "job state and logs"},
                          "sandboxed": self.sandbox},
            "limits": {"max_parallel_jobs": self.max_jobs, "max_budget": self.max_budget,
                       "default_wait_seconds": self.default_wait, "write_file_bytes": service.WRITE_LIMIT,
                       "fetch_enabled": self.allow_fetch},
            "zoo": {"modules": len(zoo.OPS),
                    "families": {k: list(v[0]) for k, v in families.DOMAINS.items()}},
            "http": ({"upload": f"PUT {self.base_url}/files/data/<name>", "download": f"GET {self.base_url}/files/<path>"}
                     if self.base_url else None),
            "how_to": INSTRUCTIONS,
        }  # fmt: skip

    def tool_files(self, a, progress, cancelled):
        return self.ws.listing(
            a.get("folder") or ".", int(a.get("depth", 2)), int(a.get("limit", 300))
        )

    def tool_read_file(self, a, progress, cancelled):
        return self.ws.read_text(
            a["path"], int(a.get("offset", 0)), int(a.get("limit", 20000)), bool(a.get("tail"))
        )

    def tool_write_file(self, a, progress, cancelled):
        if (a.get("text") is None) == (a.get("base64") is None):
            raise ServiceError("give exactly one of `text` and `base64`", error_id="E-ARGS-INVALID")
        try:
            data = (
                a["text"].encode()
                if a.get("text") is not None
                else base64.b64decode(a["base64"], validate=True)
            )
        except (ValueError, AttributeError) as e:
            raise ServiceError(f"invalid content: {e}", error_id="E-ARGS-INVALID") from e
        if len(data) > service.WRITE_LIMIT:
            raise ServiceError(f"{len(data):,} bytes is over the {service.WRITE_LIMIT:,} byte limit of this tool; "
                               "send it in pieces (`offset`, `append`) or upload it over HTTP (PUT /files/data/<name>)", error_id="E-LIMIT")  # fmt: skip
        exp_service.check_file_write(self.ws.path(a["path"]))  # protect_main, by the caller
        if a.get("offset") is not None or a.get("append"):
            return self.ws.write_chunk(a["path"], data, None if a.get("offset") is None else int(a["offset"]),
                                       bool(a.get("append")), bool(a.get("overwrite")))  # fmt: skip
        return self.ws.write(a["path"], data, bool(a.get("overwrite")))

    def tool_fetch(self, a, progress, cancelled):
        if not self.allow_fetch:
            raise ServiceError("downloads are disabled on this server (start it with --allow-fetch), "
                               "or upload the file: PUT /files/data/<name>", error_id="E-FETCH-REFUSED")  # fmt: skip
        u = urllib.parse.urlsplit(a["url"])
        if u.scheme != "https" or not u.hostname:
            raise ServiceError("only https URLs are downloaded", error_id="E-FETCH-REFUSED")
        try:
            addrs = {i[4][0] for i in socket.getaddrinfo(u.hostname, u.port or 443)}
        except OSError as e:
            raise ServiceError(
                f"cannot resolve {u.hostname}: {e}", error_id="E-FETCH-REFUSED"
            ) from e
        for ip in addrs:
            if not ipaddress.ip_address(ip.split("%")[0]).is_global:
                raise ServiceError(
                    f"{u.hostname} resolves to a non-public address ({ip}); refused",
                    error_id="E-FETCH-REFUSED",
                )
        name = a.get("name") or Path(urllib.parse.unquote(u.path)).name or "download"
        if not service.NAME.match(name):
            raise ServiceError(
                "name: letters, digits, '.', '_' and '-' only", error_id="E-PATH-REFUSED"
            )
        dest = self.ws.path(f"data/{name}")
        if dest.exists() and not a.get("overwrite"):
            raise ServiceError(f"data/{name} exists; pass overwrite=true", error_id="E-EXISTS")
        cap, got = 4 * 1024**3, 0
        tmp = dest.with_name(dest.name + ".part")
        req = urllib.request.Request(a["url"], headers={"User-Agent": "dlnet-service"})
        try:
            with _open(req, 60) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 20):
                    got += len(chunk)
                    if got > cap:
                        raise ServiceError(
                            "download larger than 4 GB: refused", error_id="E-FETCH-REFUSED"
                        )
                    f.write(chunk)
                    progress(got, None, f"{got / 1e6:.0f} MB")
                    if cancelled():
                        raise ServiceError("cancelled", error_id="E-FETCH-REFUSED")
            tmp.replace(dest)
        except OSError as e:
            raise ServiceError(f"download failed: {e}", error_id="E-FETCH-REFUSED") from e
        finally:
            tmp.unlink(missing_ok=True)
        return {"path": self.ws.rel(dest), "bytes": got}

    def tool_export(self, a, progress, cancelled):
        from . import manifest

        pkg = self._package(a["package"], execute=True)
        manifest.verify(pkg)
        if not (pkg / "model.pt").exists():
            raise ServiceError(
                f"{self.ws.rel(pkg)} has no trained weights (model.pt): run dlnet_train first",
                error_id="E-PACKAGE-INVALID",
            )
        fmt = a.get("format") or "onnx"
        ext = {"onnx": ".onnx", "torchscript": ".ts", "pt2": ".pt2"}.get(fmt)
        if ext is None:
            raise ServiceError("format: onnx, torchscript or pt2", error_id="E-ARGS-INVALID")
        data = self.ws.path(a["data"], must_exist=True)
        dest = pkg / f"model{ext}"
        argv = [*service.package_python(), str(pkg / "predict.py"), "--data", str(data), "--out",
                str(self.ws.root / "jobs" / f"export-{secrets.token_hex(3)}.npy"), "--export", str(dest)]  # fmt: skip
        if a.get("device"):
            argv += ["--device", str(a["device"])]
        job = self.jobs.submit("export", argv, cwd=pkg, out=pkg, title=f"export {self.ws.rel(pkg)} ({fmt})",
                               extra={"export": self.ws.rel(dest), "format": fmt})  # fmt: skip
        return self._wait(job, a, progress, cancelled)

    def tool_delete_run(self, a, progress, cancelled):
        run = self._run_folder(a["run"])
        rel = self.ws.rel(run)
        if run.parent != self.ws.root / "runs" or not run.is_dir():
            raise ServiceError(
                f"{a['run']!r} is not a run folder of runs/ (see dlnet_files runs)",
                error_id="E-PATH-REFUSED",
            )
        for j in self.jobs.on_disk(100_000):  # also the jobs of other servers on this workspace
            if (
                j["status"] not in service.FINAL
                and j.get("out")
                and (self.ws.path(j["out"]) == run or run in self.ws.path(j["out"]).parents)
            ):
                where = "" if j["local"] else " in another server (stop it there)"
                raise ServiceError(
                    f"job {j['job_id']} ({j['status']}) still works in {rel}{where}: cancel it first (dlnet_cancel)",
                    error_id="E-JOB-BUSY",
                )
        files = [f for f in run.rglob("*") if f.is_file()]
        size = sum(f.stat().st_size for f in files)
        shutil.rmtree(run)
        return {"deleted": rel, "files": len(files), "bytes": size}

    def resource_list(self, cursor=None, page: int = 100) -> dict:
        """report.md, model.py, architecture.svg of every package and leaderboard.md of every run (MCP resources)."""
        runs = self.ws.root / "runs"
        items = []
        for r in (
            sorted((d for d in runs.iterdir() if d.is_dir()), key=lambda d: -d.stat().st_mtime)
            if runs.is_dir()
            else []
        ):
            for f in sorted(r.glob("leaderboard.md")) + sorted(r.glob("top*/*")):
                if f.name in RESOURCE_FILES and f.is_file():
                    rel = self.ws.rel(f)
                    items.append({"uri": f"dlnet://{rel}", "name": rel, "mimeType": RESOURCE_FILES[f.name],
                                  "size": f.stat().st_size})  # fmt: skip
        try:
            start = max(int(cursor or 0), 0)
        except (TypeError, ValueError) as e:
            raise ServiceError(
                f"cursor {cursor!r} is not one this server gave", error_id="E-PATH-REFUSED"
            ) from e
        items += (
            self.skill_resources()
        )  # after the runs, so a client that pages sees its runs first
        res = {"resources": items[start : start + page]}
        if start + page < len(items):
            res["nextCursor"] = str(start + page)
        return res

    def resource_read(self, uri: str) -> dict:
        if isinstance(uri, str) and uri.startswith("dlnet://skills/"):
            return self.skill_resource_read(uri)
        if not isinstance(uri, str) or not uri.startswith("dlnet://runs/"):
            raise ServiceError(
                f"unknown resource {uri!r}: dlnet://runs/<run>/... (see resources/list)",
                error_id="E-NOT-FOUND",
            )
        full = self.ws.path(urllib.parse.unquote(uri.removeprefix("dlnet://")))
        if self.ws.root / "runs" not in full.parents:
            raise ServiceError(
                f"unknown resource {uri!r}: only files of runs/ are resources",
                error_id="E-NOT-FOUND",
            )
        if full.name not in RESOURCE_FILES or not full.is_file():
            raise KeyError(uri)
        text = full.read_bytes()[: service.TEXT_LIMIT * 4].decode("utf-8", errors="replace")
        if len(text) > service.TEXT_LIMIT:
            text = (
                text[: service.TEXT_LIMIT]
                + "\n... (cut: read the rest with dlnet_read_file offset)"
            )
        return {"contents": [{"uri": uri, "mimeType": RESOURCE_FILES[full.name], "text": text}]}

    def tool_archive(self, a, progress, cancelled):
        r = self.ws.archive(a["path"])
        return {**r, **self._link(self.ws.path(r["path"]))}
