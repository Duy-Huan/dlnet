"""The `dlnet serve` child process the dashboard starts, stops and tests."""

from __future__ import annotations

import contextlib
import json
import os
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import __version__, ports, service
from .ui_state import in_container, lan_address, mcp_settings, public_port


class McpProcess:
    """`dlnet serve` started and stopped from the AI screen."""

    def __init__(self):
        self._lock = threading.RLock()
        self.proc: subprocess.Popen | None = None
        self.cfg: dict = {}
        self.log: Path | None = None
        self.started: float | None = None

    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def status(self) -> dict:
        lan = bool(self.cfg.get("lan"))
        port = self.cfg.get("port", ports.MCP)
        host = (lan_address() or "0.0.0.0") if lan else "127.0.0.1"
        shown = public_port(port) if in_container() else port  # the port the host reaches it on
        if in_container():
            host = "127.0.0.1"  # published on the host's loopback (or its address, with --publish)
        return {"running": self.running(), "url": f"http://{host}:{shown}/mcp",
                "local_url": f"http://127.0.0.1:{port}/mcp", "container": in_container(), **self.cfg,
                "pid": self.proc.pid if self.running() else None, "started": self.started,
                "exit_code": None if self.proc is None or self.running() else self.proc.returncode}  # fmt: skip

    def activity(self) -> dict | None:
        """The server's `GET /status`: connected clients, sessions, recent tool calls, jobs."""
        if not self.running():
            return None
        req = urllib.request.Request(f"http://127.0.0.1:{self.cfg['port']}/status",
                                     headers={"Authorization": f"Bearer {self.cfg['token']}"})  # fmt: skip
        try:
            with urllib.request.urlopen(req, timeout=2) as r:
                return json.loads(r.read())
        except (OSError, ValueError):
            return None

    def cancel(self, job_id: str) -> dict:
        """Cancel a job of the server through its own tool (the job belongs to that process)."""
        return self.call("dlnet_cancel", {"job_id": job_id})

    def call(self, tool: str, args: dict) -> dict:
        port, token = self.cfg["port"], self.cfg["token"]
        url = f"http://127.0.0.1:{port}/mcp"
        head = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                "Accept": "application/json", "MCP-Protocol-Version": "2025-11-25"}  # fmt: skip
        init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "dlnet-ui", "version": __version__}}}  # fmt: skip
        with urllib.request.urlopen(
            urllib.request.Request(url, json.dumps(init).encode(), head), timeout=10
        ) as r:
            sid = r.headers.get("Mcp-Session-Id")
        msg = {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": tool, "arguments": args},
        }
        req = urllib.request.Request(
            url, json.dumps(msg).encode(), {**head, "Mcp-Session-Id": sid or ""}
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            res = json.loads(r.read())["result"]
        if res.get("isError"):
            raise service.ServiceError(res["content"][0]["text"], error_id="E-ARGS-INVALID")
        return res["structuredContent"]

    @staticmethod
    def _port_free(port: int) -> bool:
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", port)) != 0

    def start(self, workspace: Path, cfg: dict) -> dict:
        with self._lock:
            return self._start(workspace, cfg)

    def _start(self, workspace: Path, cfg: dict) -> dict:
        self.stop()
        port = int(cfg.get("port") or ports.MCP)
        for _ in range(40):  # a server stopped a moment ago may still hold the port
            if self._port_free(port):
                break
            time.sleep(0.25)
        else:
            raise service.ServiceError(
                ports.busy_message(port, "the dashboard", "a port in the AI settings")
                or f"port {port} is used by another program: pick another port",
                error_id="E-SERVER-STATE",
            )
        token = cfg.get("token") or mcp_settings()["token"]
        lan = bool(cfg.get("lan"))
        self.cfg = {"port": port, "lan": lan, "token": token, "allow_fetch": bool(cfg.get("allow_fetch")),
                    "max_jobs": int(cfg.get("max_jobs") or 1), "max_budget": str(cfg.get("max_budget") or "12h")}  # fmt: skip
        wide = (
            lan or in_container()
        )  # in the container the published port reaches the server only if it listens on all interfaces
        argv = [*service.python(), "serve", "--workspace", str(workspace), "--port", str(port),
                "--host", "0.0.0.0" if wide else "127.0.0.1", "--max-jobs", str(self.cfg["max_jobs"]),
                "--max-budget", self.cfg["max_budget"]]  # fmt: skip
        if self.cfg["allow_fetch"]:
            argv.append("--allow-fetch")
        if lan and not in_container():  # the advertised address must pass the server's Host check
            ip = lan_address()
            if ip:
                argv += ["--allow-host", f"{ip}:{port}"]
        (workspace / "jobs").mkdir(parents=True, exist_ok=True)
        self.log = workspace / "jobs" / "mcp-server.log"
        env = {**os.environ, "DLNET_TOKEN": token, "PYTHONUNBUFFERED": "1"}
        with open(self.log, "ab") as log:
            self.proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                         env=env)  # fmt: skip
        self.started = time.time()
        for _ in range(240):  # until it answers /healthz (or exits)
            if not self.running():
                break
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1).read()
                break
            except OSError:
                time.sleep(0.25)
        if not self.running():
            raise service.ServiceError(
                "the MCP server stopped at start: " + " ".join(self.tail(3)),
                error_id="E-SERVER-STATE",
            )
        return self.status()

    def stop(self) -> None:
        with self._lock:
            if self.running():
                self.proc.terminate()
                try:
                    self.proc.wait(10)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired):
                        self.proc.wait(5)

    def tail(self, lines: int = 60) -> list[str]:
        if not self.log or not self.log.exists():
            return []
        text = self.log.read_bytes()[-32_000:].decode("utf-8", errors="replace")
        return text.splitlines()[-lines:]

    def test(self) -> dict:
        """What an AI client does first: initialize, then list the tools (MCP 2025-11-25)."""
        if not self.running():
            return {"ok": False, "error": "the server is not running"}
        port, token = self.cfg["port"], self.cfg["token"]
        url = f"http://127.0.0.1:{port}/mcp"
        head = {"Authorization": f"Bearer {token}", "Content-Type": "application/json",
                "Accept": "application/json, text/event-stream", "MCP-Protocol-Version": "2025-11-25"}  # fmt: skip
        t0 = time.time()
        for _ in range(8):  # a server that has just started may not accept connections yet
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.25)
        try:
            init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
                "protocolVersion": "2025-11-25", "capabilities": {}, "clientInfo": {"name": "dlnet-ui", "version": __version__}}}  # fmt: skip
            req = urllib.request.Request(url, json.dumps(init).encode(), head)
            with urllib.request.urlopen(req, timeout=10) as r:
                info = json.loads(r.read())["result"]
                sid = r.headers.get("Mcp-Session-Id")
            h2 = {**head, **({"Mcp-Session-Id": sid} if sid else {})}
            note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
            urllib.request.urlopen(
                urllib.request.Request(url, json.dumps(note).encode(), h2), timeout=10
            ).read()
            lst = {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
            with urllib.request.urlopen(
                urllib.request.Request(url, json.dumps(lst).encode(), h2), timeout=10
            ) as r:
                tools = json.loads(r.read())["result"]["tools"]
        except (OSError, ValueError, KeyError) as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return {"ok": True, "server": info.get("serverInfo"), "protocol": info.get("protocolVersion"),
                "tools": len(tools), "ms": round((time.time() - t0) * 1000)}  # fmt: skip
