"""The dashboard's application layer: workspace, runs, jobs, models, clients and the folder browser."""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import __version__, cli_schema, cli_util, ide, mcp_clients, mcp_tools, service
from .ui_mcp import McpProcess
from .ui_state import UPLOAD_LIMIT, in_container, load_state, mcp_settings, save_state


def _noise(row: dict) -> dict:
    """The error of the validation score of a leaderboard row: what the pages show as ±."""
    return {k: row.get(k) for k in ("val_std", "val_noise", "noise_source")}


class App:
    """What the handlers share: the token, the open workspace and its Service, the MCP process."""

    def __init__(self, workspace: Path, port: int):
        self.token = secrets.token_urlsafe(24)
        self.port = port
        self.lock = threading.Lock()
        self.mcp = McpProcess()
        self._ide_started = False
        self.svc: mcp_tools.Service | None = None
        self.open(workspace, create=True)  # the first start: ./dlnet-workspace does not exist yet

    @property
    def ws(self) -> service.Workspace:
        return self.svc.ws

    def open(self, path: Path, create: bool = False) -> str:
        """Open a workspace; what the dashboard started follows: the editor of the one that is left
        stops, and a running MCP server starts again on the new one (its jobs end with it, like the
        jobs of the dashboard: the page asks first). Returns why the MCP server could not, or ""."""
        path = Path(path).expanduser().resolve()
        if not path.is_dir():
            if not create:
                raise service.ServiceError(f"{path} is not a folder", error_id="E-PATH-REFUSED")
            path.mkdir(parents=True)
        why = ""
        with self.lock:
            old = self.ws.root if self.svc is not None else path
            if self.svc is not None:
                self.svc.close()
            if self._ide_started and old != path:
                self.leave_ide(old)
            self.svc = mcp_tools.Service(str(path), max_jobs=1, default_wait=0)
            for sub in ("data", "runs", "papers"):
                (path / sub).mkdir(exist_ok=True)
            if old != path and self.mcp.running():
                try:
                    self.mcp.start(path, self.mcp.cfg)
                except (service.ServiceError, OSError) as e:
                    why = str(e)
        st = load_state()
        recent = [p for p in st.get("recent", []) if p != str(path)]
        st["recent"] = [str(path), *recent][:12]
        save_state(st)
        return why

    def runs(self) -> list[dict]:
        root = self.ws.root
        # the newest job of each folder, also one that an AI client started through the MCP server
        jobs = {j.out: j for j in reversed(self.svc.jobs.everywhere()) if j.out}
        out = []
        for d in sorted((root / "runs").glob("*")):
            if not d.is_dir() or d.name.startswith("_"):
                continue
            rel = self.ws.rel(d)
            j = jobs.get(rel)
            row = {"name": d.name, "path": rel, "modified": d.stat().st_mtime, "status": "empty"}
            if j is not None:
                row["status"], row["job_id"] = j.status, j.id
                row["command"] = j.argv
                row["started"], row["finished"] = j.started, j.finished
                if j.status in ("running", "queued"):
                    tail = self.svc.jobs.log_tail(j, 1)
                    row["progress"] = tail[0] if tail else ""
                elif j.status in ("failed", "lost", "cancelled"):
                    lines = [x for x in self.svc.jobs.log_tail(j, 8) if x.strip()]
                    row["reason"] = lines[-1][:200] if lines else ""
            board = d / "leaderboard.json"
            if board.exists():
                with contextlib.suppress(*BAD_BOARD):
                    b = json.loads(board.read_text(encoding="utf-8"))
                    t = b["top_k"][0]
                    row.update(status=row["status"] if j is not None and j.status in ("running", "queued")
                               else "done", task=b.get("task"), metric=b.get("metric"), top1=t["name"],
                               val=t.get("val_mean"), n_runs=t.get("n_runs"),
                               **_noise(t),
                               test=(t.get("test") or {}).get("score"), papers=len(b.get("papers") or []),
                               budget=(b.get("budget") or {}).get("budget"))  # fmt: skip
            out.append(row)
        return sorted(out, key=lambda r: -r["modified"])

    def run_detail(self, name: str) -> dict:
        d = self.ws.root / "runs" / name
        if not service.NAME.match(name) or not d.is_dir():
            raise service.ServiceError(f"no run {name!r}", error_id="E-NOT-FOUND")
        row = next((r for r in self.runs() if r["name"] == name), {"name": name})
        res = {"run": row, "board": None}
        if (d / "leaderboard.json").exists():
            with contextlib.suppress(*BAD_BOARD):  # cut off: the page still shows log and files
                board = json.loads((d / "leaderboard.json").read_text(encoding="utf-8"))
                # what the page reads first: without it, this is no board to show
                res["board"] = board if board["top_k"][0]["name"] else None
        if (d / "results.tex").exists():
            with contextlib.suppress(OSError, ValueError):
                res["latex"] = (d / "results.tex").read_text(encoding="utf-8")
        res["files"] = [e for e in self.ws.listing(self.ws.rel(d), 2, 400)["entries"]]
        if row.get("job_id"):
            job = next(j for j in self.svc.jobs.everywhere() if j.id == row["job_id"])
            res["log"] = self.svc.jobs.log_tail(job, 200)
        return res

    # ------------------------------------------------------------------ dashboard

    def _job(self, job_id: str) -> dict:
        """The row of one job, however old it is."""
        row = next((r for r in self.jobs(10**9) if r["job_id"] == job_id), None)
        if row is None:
            raise service.ServiceError(f"unknown job {job_id!r}", error_id="E-NOT-FOUND")
        return row

    def jobs(self, limit: int = 200) -> list[dict]:
        """Every job of the workspace: started here, by the MCP server (an AI client) or by another
        `dlnet serve` on the same folder; `origin` says which."""
        mcp_pid = self.mcp.proc.pid if self.mcp.running() else None
        rows = self.svc.jobs.on_disk(limit)
        for r in rows:
            r["origin"] = "ui" if r["local"] else "mcp" if r["owner"] == mcp_pid else "other"
        return rows

    def update_check(self, runner=None) -> dict:
        """`dlnet update --check --json`, run only when the user presses the button (never on page load).

        Answers {available, current, latest, kind, newer, command}, or {available: False, message}
        with the reason. The command prints indented JSON and ends with 0 (nothing to do) or 1 (an
        update exists); every other exit code is a failed check (BUG-031)."""
        run = runner or _run_update_check
        try:
            code, out = run([*service.python(), "update", "--check", "--json"])
        except (OSError, subprocess.SubprocessError) as e:
            return {"available": False, "message": f"could not run the check: {e}"}
        try:
            data = json.loads(out)
        except ValueError:
            data = None
        if code not in (0, 1) or not isinstance(data, dict) or "status" not in data:
            why = out.strip().splitlines()[-1:] or ["the check gave no answer"]
            return {"available": False, "message": why[0]}
        newer = data["status"] == "newer"
        # DLNet applies the update itself, or (pip, pipx, uv, container ...) prints the command to run
        command = "dlnet update --yes" if data["install"]["can_self_update"] else "dlnet update"
        return {
            "available": True,
            "current": data["current"],
            "latest": data["latest"],
            "kind": data["install"]["kind"],
            "newer": newer,
            "command": command if newer else "",
        }

    def job_log(self, job_id: str, offset: int = 0) -> dict:
        """The log of a job from byte `offset` (at most 256 KB at a time): the page follows it."""
        if not JOB_ID.match(job_id or ""):
            raise service.ServiceError(f"bad job id {job_id!r}", error_id="E-NOT-FOUND")
        row = self._job(job_id)
        f = self.ws.root / "jobs" / f"{job_id}.log"
        size = f.stat().st_size if f.exists() else 0
        offset = max(0, min(int(offset), size))
        if size - offset > LOG_CHUNK:  # far behind: jump to the last chunk
            offset = size - LOG_CHUNK
        text = ""
        if size > offset:
            with open(f, "rb") as fh:
                fh.seek(offset)
                text = fh.read(size - offset).decode("utf-8", errors="replace")
        return {"job": row, "text": text, "offset": offset, "size": size}

    def cancel(self, job_id: str) -> dict:
        row = self._job(job_id)
        if row["origin"] == "ui":
            return self.svc.call("dlnet_cancel", {"job_id": job_id})
        if row["origin"] == "mcp":
            return self.mcp.cancel(job_id)
        raise service.ServiceError(
            f"job {job_id} belongs to another DLNet process (pid {row['owner']}): stop it there",
            error_id="E-JOB-BUSY",
        )

    def command(self, name: str, values: dict) -> dict:
        """Run one CLI command (a form of the Commands page) as a job in the workspace."""
        extra = None
        if name == "plan" and isinstance(values, dict):  # the plan is read back from its file
            save = values.get("save") or f"jobs/plan-{secrets.token_hex(8)}.json"
            values, extra = {**values, "save": save}, {"plan": str(save)}
        line = cli_schema.argv(name, values)
        out = None
        if name in ("design", "unfold", "gan") and values.get("out"):
            with contextlib.suppress(service.ServiceError):
                out = self.ws.path(str(values["out"]))
        j = self.svc.jobs.submit("cli" if name not in ("design", "plan") else name,
                                 [*service.python(), *line], cwd=self.ws.root, out=out, extra=extra,
                                 title="dlnet " + " ".join(line)[:160])  # fmt: skip
        return {"job_id": j.id, "argv": ["dlnet", *line]}

    def colab_api(self, method: str, sub: str, q: dict, body: dict) -> dict:
        """The Colab card of the Lab page: status and usage, login (URL, then the pasted code), settings, stop."""
        c = self.svc.colab
        if sub in ("", "/"):
            c.start_polling()  # the balance history grows while the Lab page is used
            return c.summary(fresh=q.get("refresh") == "1")
        if sub == "/estimate":
            return c.estimate(int(q.get("trials") or 1), float(q.get("hours") or 1.0))
        if method != "POST":
            raise KeyError(sub)
        if sub == "/login":
            return c.login.start()
        if sub == "/login/code":
            return c.login.submit(str(body.get("code") or ""))
        if sub == "/login/cancel":
            c.login.cancel()
            return c.login.snapshot()
        if sub == "/logout":
            return c.logout()
        if sub == "/stop":
            return c.stop_session(str(body.get("name") or ""))
        if sub == "/settings":
            return c.set_settings(body)
        raise KeyError(sub)

    def models(self) -> list[dict]:
        """Every network a design run proposed (one row per Top-K package), best first per run."""
        rows = []
        for d in sorted((self.ws.root / "runs").glob("*/leaderboard.json")):
            run = d.parent
            if run.name.startswith("_"):
                continue
            with contextlib.suppress(*BAD_BOARD):
                b = json.loads(d.read_text(encoding="utf-8"))
                for t in b.get("top_k") or []:
                    pkg = run / t["name"]
                    svg = pkg / "architecture.svg"
                    rows.append({"run": run.name, "rank": t.get("rank"), "name": t["name"],
                                 "family": t.get("family") or (t.get("config") or {}).get("family"),
                                 "params": t.get("params"), "flops": t.get("flops"),
                                 "val": t.get("val_mean"), **_noise(t), "n_runs": t.get("n_runs"),
                                 "test": (t.get("test") or {}).get("score"), "task": b.get("task"),
                                 "metric": b.get("metric"), "package": self.ws.rel(pkg) if pkg.is_dir() else None,
                                 "diagram": self.ws.rel(svg) if svg.exists() else None,
                                 "trained": (pkg / "model.pt").exists(), "modified": d.stat().st_mtime})  # fmt: skip
        return sorted(rows, key=lambda r: (-r["modified"], r["rank"] or 0))

    def import_file(self, src: str, name: str | None, overwrite: bool = False) -> dict:
        """Copy a file of this computer (picked in the folder browser) into data/ or papers/."""
        f = Path(src).expanduser().resolve()
        if not f.is_file():  # a folder, a pipe, a device, a missing path: only regular files
            raise service.ServiceError(f"{f} is not a regular file", error_id="E-PATH-REFUSED")
        name = name or f.name
        if not service.NAME.match(name):
            raise service.ServiceError(
                f"file name {name!r}: letters, digits, . _ - only", error_id="E-PATH-REFUSED"
            )
        dest = self.ws.root / ("papers" if f.suffix.lower() in (".yaml", ".yml") else "data") / name
        if dest.exists() and not overwrite:
            raise service.ServiceError(f"{self.ws.rel(dest)} exists", error_id="E-EXISTS")
        if dest.is_dir():
            raise service.ServiceError(
                f"{self.ws.rel(dest)} is a folder", error_id="E-PATH-REFUSED"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = part_file(dest)
        try:
            with open(f, "rb") as src_f, open(tmp, "wb") as out:
                left = UPLOAD_LIMIT + 1  # counted while copying: also holds for a file that grows
                while chunk := src_f.read(min(left, 1 << 20)):
                    left -= len(chunk)
                    out.write(chunk)
                    if left <= 0:
                        raise service.ServiceError(
                            f"{f} is over the import limit of {UPLOAD_LIMIT} bytes",
                            error_id="E-LIMIT",
                        )
            tmp.replace(dest)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        return {"path": self.ws.rel(dest), "bytes": dest.stat().st_size}

    def trash(self, name: str) -> dict:
        """Move a run to runs/_trash/ (kept, hidden from the lists; delete it there by hand)."""
        d = self.ws.root / "runs" / name
        if not service.NAME.match(name) or not d.is_dir():
            raise service.ServiceError(f"no run {name!r}", error_id="E-NOT-FOUND")
        if any(r["status"] in ("running", "queued") for r in self.runs() if r["name"] == name):
            raise service.ServiceError(
                f"run {name!r} is still running: stop it first", error_id="E-JOB-BUSY"
            )
        dest = self.ws.root / "runs" / "_trash" / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
        dest.parent.mkdir(parents=True, exist_ok=True)
        d.rename(dest)
        return {"moved_to": self.ws.rel(dest)}

    def clients(self, activity: dict | None = None) -> list[dict]:
        st = self.mcp.status()
        cfg = mcp_settings()
        server = {"running": st["running"], "url": f"http://127.0.0.1:{st.get('port') or cfg['port']}/mcp",
                  "token": st.get("token") or cfg["token"]}  # fmt: skip
        return mcp_clients.status(
            server, (activity or {}).get("clients") or [], time.time(), container=in_container()
        )

    def connect(self, client: str, on: bool) -> dict:
        if client not in mcp_clients.CLIENTS:
            raise service.ServiceError(f"unknown client {client!r}", error_id="E-NOT-FOUND")
        if in_container():
            raise service.ServiceError(
                "DLNet runs in a container: the client's configuration is on your computer, "
                "use the command shown under Manual setup",
                error_id="E-SERVER-STATE",
            )
        if not on:
            return mcp_clients.disconnect(client)
        cfg = mcp_settings()
        port = self.mcp.cfg.get("port") if self.mcp.running() else cfg["port"]
        token = self.mcp.cfg.get("token") if self.mcp.running() else cfg["token"]
        return mcp_clients.connect(client, f"http://127.0.0.1:{port}/mcp", token)

    def ide_status(self) -> dict:
        return ide.status(self.ws.root)

    def ide_start(self, body: dict) -> dict:
        port = int(body.get("port") or 0)
        bind = str(body.get("bind") or ide.LOOPBACK)
        with self.lock:  # not while the workspace changes: the server would belong to neither
            res = ide.start(self.ws.root, port=port, bind=bind)
            self._ide_started = True
        return res

    def ide_stop(self) -> dict:
        with self.lock:
            self._ide_started = False
            return ide.stop(self.ws.root)

    def leave_ide(self, root: Path) -> None:
        """Stop the editor this dashboard started, on the way out of a workspace or of the program: an
        editor that cannot be stopped is named in the terminal and does not keep the rest from closing."""
        self._ide_started = False
        try:
            ide.stop(root)
        except ide.IdeError as e:
            print(f"[ui] {e}", file=sys.stderr)

    def csp(self) -> str:
        st = ide.status(self.ws.root, include_token=False)
        frame = st["origin"] if st["running"] and st.get("origin") else "'none'"
        return (
            "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
            f"script-src 'self'; connect-src 'self'; frame-src {frame}; frame-ancestors 'none'"
        )

    def overview(self) -> dict:
        runs, jobs = self.runs(), self.jobs()
        act = self.mcp.activity()
        best = [r for r in runs if r.get("top1")][:8]
        return {"workspace": str(self.ws.root), "version": __version__,
                "counts": {"runs": len(runs), "models": len(self.models()),
                           "data": sum(1 for f in (self.ws.root / "data").rglob("*") if f.is_file()),
                           "running": sum(1 for j in jobs if j["status"] == "running"),
                           "queued": sum(1 for j in jobs if j["status"] == "queued"),
                           "failed": sum(1 for j in jobs if j["status"] in ("failed", "lost"))},
                "runs": best, "jobs": jobs[:8], "mcp": self.mcp.status() | {"token": None},
                "clients": self.clients(act), "calls": (act or {}).get("calls", [])[:8]}  # fmt: skip


# what reading a leaderboard.json that was cut off, or is not one, may raise
BAD_BOARD = (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError)


def part_file(dest: Path) -> Path:
    """Where a file is written until it is whole: hidden, and one of its own for every upload."""
    return dest.with_name(f".{dest.name}.{secrets.token_hex(4)}.part")


JOB_ID = re.compile(r"^job-[0-9]{10}-[0-9a-f]{6}$")


LOG_CHUNK = 256 * 1024


def _run_update_check(argv: list[str]) -> tuple[int, str]:
    r = subprocess.run(
        argv, capture_output=True, text=True, errors="replace", timeout=60, check=False
    )
    return r.returncode, r.stdout if r.stdout.strip() else r.stderr


def reveal(path: Path) -> None:
    """Open a folder in the file manager of this computer."""
    if sys.platform == "win32":  # pragma: no cover - Windows (coverage is measured on Linux)
        os.startfile(path)
        return
    opener = "open" if sys.platform == "darwin" else "xdg-open"
    if not shutil.which(opener):
        raise service.ServiceError(
            f"no file manager found ({opener}); the folder is {path}", error_id="E-SERVER-STATE"
        )
    subprocess.Popen(
        [opener, str(path)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=cli_util.child_env(),
    )


def browse(path: str | None, files: bool = False) -> dict:
    p = Path(path).expanduser() if path else Path.home()
    p = p.resolve()
    if not p.is_dir():
        raise service.ServiceError(f"{p} is not a folder", error_id="E-PATH-REFUSED")
    dirs, found = [], []
    with contextlib.suppress(OSError):
        for c in sorted(p.iterdir(), key=lambda c: c.name.lower()):
            if c.name.startswith("."):
                continue
            with contextlib.suppress(OSError):
                if c.is_dir():
                    dirs.append(
                        {
                            "name": c.name,
                            "workspace": (c / "runs").is_dir() or (c / "data").is_dir(),
                        }
                    )
                elif files and c.suffix.lower() in IMPORTABLE:
                    found.append({"name": c.name, "bytes": c.stat().st_size})
    return {"path": str(p), "parent": str(p.parent) if p.parent != p else None, "dirs": dirs[:500],
            "files": found[:500], "home": str(Path.home()),
            "workspace": (p / "runs").is_dir() or (p / "data").is_dir()}  # fmt: skip


IMPORTABLE = (".csv", ".tsv", ".npz", ".npy", ".mat", ".yaml", ".yml", ".json")
