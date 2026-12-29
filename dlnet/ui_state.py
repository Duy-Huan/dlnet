"""Dashboard state: the per-user state file (MCP token and settings), ports and container detection."""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import socket
import sys
import threading
from pathlib import Path

from . import ports, service

UPLOAD_LIMIT = 8 * 1024**3


def in_container() -> bool:
    """True inside the official container image (Containerfile sets DLNET_CONTAINER=1): the MCP
    server then listens on all interfaces of the container, which the host publishes on
    127.0.0.1, and the AI clients' own configuration files (on the host) are not DLNet's to edit."""
    return os.environ.get("DLNET_CONTAINER") == "1"


def public_port(port: int) -> int:
    """The host port the container's MCP `port` is published on (DLNET_MCP_PUBLIC_PORT, else the same)."""
    with contextlib.suppress(ValueError):
        return int(os.environ.get("DLNET_MCP_PUBLIC_PORT") or port)
    return port


def ui_public_port(port: int) -> int:
    """The host port the dashboard is published on, when it differs from the container's (DLNET_UI_PUBLIC_PORT)."""
    with contextlib.suppress(ValueError):
        return int(os.environ.get("DLNET_UI_PUBLIC_PORT") or port)
    return port


def state_file() -> Path:
    return Path(os.environ.get("DLNET_UI_STATE") or Path.home() / ".dlnet" / "ui.json")


def load_state() -> dict:
    try:
        return json.loads(state_file().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


_STATE_LOCK = threading.RLock()


def write_private(path: Path, text: str) -> None:
    """Replace `path` in one step, readable by this user only. The temporary file has mode 0600 from
    the first byte (no window where a token is world-readable) and a name of its own, so two writers
    never take each other's file (BUG-119, BUG-263)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            out.write(text)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def save_state(st: dict) -> None:
    """Written readable by this user only: it holds the MCP server's token."""
    with _STATE_LOCK:
        f = state_file()
        with contextlib.suppress(OSError):
            f.with_name(f.name + ".tmp").unlink()  # left by an older version
        write_private(f, json.dumps(st, indent=1))


MCP_DEFAULTS = {"port": ports.MCP, "lan": False, "max_jobs": 1, "max_budget": "12h", "allow_fetch": False,
                "autostart": False}  # fmt: skip


def mcp_defaults() -> dict:
    """In the container the server starts with the dashboard: nobody is at a terminal to start it."""
    return {**MCP_DEFAULTS, "autostart": True} if in_container() else dict(MCP_DEFAULTS)


def mcp_settings() -> dict:
    """The MCP server's settings and token, kept between starts so registered clients keep working."""
    st = load_state()
    cfg = {
        **mcp_defaults(),
        **{k: v for k, v in (st.get("mcp") or {}).items() if k in (*MCP_DEFAULTS, "token")},
    }
    if cfg["port"] == ports.LEGACY_MCP:  # v2.10.0: 8765 is LeafGit's; a chosen other port is kept
        cfg["port"] = ports.MCP
        st["mcp"] = cfg
        save_state(st)
        print(f"[dlnet] MCP port {ports.LEGACY_MCP} -> {ports.MCP} (8765 belongs to LeafGit); "
              "re-register HTTP clients with `dlnet mcp register <client>`", file=sys.stderr)  # fmt: skip
    if os.environ.get("DLNET_TOKEN") and cfg.get("token") != os.environ["DLNET_TOKEN"]:
        cfg["token"] = os.environ[
            "DLNET_TOKEN"
        ]  # a token given to `podman run -e` wins and is kept
        st["mcp"] = cfg
        save_state(st)
    if not cfg.get("token"):
        cfg["token"] = secrets.token_urlsafe(24)
        st["mcp"] = cfg
        save_state(st)
    return cfg


def save_mcp_settings(body: dict) -> dict:
    cfg = mcp_settings()
    for k, d in mcp_defaults().items():
        if k in body:
            v = body[k]
            cfg[k] = bool(v) if isinstance(d, bool) else int(v) if isinstance(d, int) else str(v)
    if not 1 <= cfg["port"] <= 65535 or not 1 <= cfg["max_jobs"] <= 64:
        raise service.ServiceError("port 1-65535, jobs at a time 1-64", error_id="E-ARGS-INVALID")
    if body.get("rotate_token"):
        if os.environ.get("DLNET_TOKEN"):
            raise service.ServiceError(
                "the token is set by DLNET_TOKEN: change it where the program is started",
                error_id="E-ARGS-INVALID",
            )
        cfg["token"] = secrets.token_urlsafe(24)
    st = load_state()
    st["mcp"] = cfg
    save_state(st)
    return cfg


def lan_address() -> str | None:
    """The address other machines of the local network reach this one at (no packet is sent)."""
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    return None
