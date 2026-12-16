"""Helpers shared by the packaging and install scripts (build_installer, test_install, test_container)."""

from __future__ import annotations

import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(cmd, check: bool = True, **kw) -> subprocess.CompletedProcess:
    """Echo a command with a `+` prefix, then run it (arguments may be paths or numbers)."""
    print("+", " ".join(map(str, cmd)), flush=True)
    return subprocess.run([str(c) for c in cmd], check=check, **kw)


def container_engine() -> str | None:
    """Path of podman (preferred) or docker, or None when neither is installed."""
    return shutil.which("podman") or shutil.which("docker")


def mcp_call(
    url: str, tool: str, args: dict, token: str | None = None, timeout: float = 60
) -> dict:
    """What an AI client does: initialize, `initialized`, then one tools/call; returns the structured result."""
    head = {"Content-Type": "application/json", "Accept": "application/json",
            "MCP-Protocol-Version": "2025-11-25"}  # fmt: skip
    if token:
        head["Authorization"] = f"Bearer {token}"

    def post(msg: dict, extra: dict | None = None):
        req = urllib.request.Request(url, json.dumps(msg).encode(), {**head, **(extra or {})})
        return urllib.request.urlopen(req, timeout=timeout)

    init = {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
        "protocolVersion": "2025-11-25", "capabilities": {},
        "clientInfo": {"name": "dlnet-install-check", "version": "0"}}}  # fmt: skip
    with post(init) as r:
        sid = {"Mcp-Session-Id": r.headers.get("Mcp-Session-Id") or ""}
        r.read()
    post({"jsonrpc": "2.0", "method": "notifications/initialized"}, sid).read()
    call = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {"name": tool, "arguments": args},
    }
    with post(call, sid) as r:
        res = json.loads(r.read())["result"]
    assert not res.get("isError"), f"{tool}: {res['content'][0]['text']}"
    return res["structuredContent"]
