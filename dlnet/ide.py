"""Optional local VS Code Server (`openvscode-server` or `code-server`) on loopback only.

External MIT-licensed binaries, never packaged with DLNet. `dlnet ide start|stop|status|url`
launches the server bound to 127.0.0.1 with a random per-workspace connection token stored mode
0600 in `<folder>/jobs/ide.token` (never logged, never committed). When neither binary is on
PATH, `status` returns install and Remote-SSH / Dev Containers guidance instead of failing.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import secrets
import shutil
import signal
import socket
import subprocess
import time
import urllib.parse
from pathlib import Path
from typing import Any

from . import cli_util, ports, service

SERVERS: tuple[str, ...] = ("openvscode-server", "code-server")
LOOPBACK: str = "127.0.0.1"


class IdeError(service.ServiceError):
    """Error raised when starting, stopping or querying the local IDE server."""


def install_guidance() -> dict[str, Any]:
    """Actionable install and remote-editing alternatives when no server binary is on PATH."""
    return {
        "summary": "Neither openvscode-server nor code-server was found on PATH.",
        "options": [
            {
                "name": "openvscode-server",
                "license": "MIT",
                "steps": "Download a release tarball from https://github.com/gitpod-io/openvscode-server/releases and put bin/openvscode-server on PATH.",
            },
            {
                "name": "code-server",
                "license": "MIT",
                "steps": "Install from https://github.com/coder/code-server (for example via your system package manager) so `code-server` is on PATH.",
            },
            {
                "name": "VS Code Remote - SSH",
                "license": "VS Code extension",
                "steps": "Open local VS Code, install the Remote - SSH extension, connect to this host over SSH, and open the workspace folder directly.",
            },
            {
                "name": "VS Code Dev Containers",
                "license": "VS Code extension",
                "steps": "Open the workspace folder in VS Code with Dev Containers, or run the optional loopback container profile (`podman compose --profile ide up -d` or packaging/container/dlnet-ide.container).",
            },
        ],
    }


def state_path(folder: Path) -> Path:
    return folder / "jobs" / "ide.json"


def token_path(folder: Path) -> Path:
    return folder / "jobs" / "ide.token"


def log_path(folder: Path) -> Path:
    return folder / "jobs" / "ide-server.log"


def _write_private(path: Path, text: str) -> None:
    """Atomically write `text` with mode 0600 from the first byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with contextlib.suppress(OSError):
        tmp.unlink()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as out:
        out.write(text)
    tmp.replace(path)


def detect() -> dict[str, str] | None:
    """Return the first supported IDE server binary found on PATH, or None."""
    for name in SERVERS:
        found = shutil.which(name)
        if found:
            return {"kind": name, "binary": found}
    return None


def _resolve_folder(folder: str | Path) -> Path:
    p = Path(folder).expanduser().resolve()
    if not p.is_dir():
        raise IdeError(f"{p} is not a folder", error_id="E-PATH-REFUSED")
    return p


def _check_bind(bind: str) -> str:
    if bind != LOOPBACK:
        raise IdeError(
            f"IDE server only binds to {LOOPBACK} (refused {bind!r})",
            error_id="E-ARGS-INVALID",
        )
    return bind


def _pick_port(port: int = 0) -> int:
    if port < 0 or port > 65535:
        raise IdeError(f"port must be 0..65535 (got {port})", error_id="E-ARGS-INVALID")
    if port == 0:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind((LOOPBACK, 0))
            return int(s.getsockname()[1])
    return port


def _load_state(folder: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(state_path(folder).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _reap(pid: int) -> None:
    if os.name == "posix":  # pragma: no branch - Windows (coverage is measured on Linux)
        with contextlib.suppress(ChildProcessError, OSError):
            os.waitpid(pid, os.WNOHANG)


def _is_zombie(pid: int) -> bool:
    try:
        stat_text = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
    except OSError:  # pragma: no cover - non-procfs platform
        return False
    after = stat_text.rsplit(")", 1)[-1].split()
    return bool(after and after[0] == "Z")


def _alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    _reap(pid)
    return service.pid_alive(pid) and not _is_zombie(pid)


def _is_running(st: dict[str, Any] | None) -> bool:
    return bool(st and _alive(st.get("pid")))


def _read_token(folder: Path) -> str | None:
    try:
        tok = token_path(folder).read_text(encoding="utf-8").strip()
    except OSError:
        return None
    return tok or None


def _build_url(kind: str, port: int, folder: Path, token: str) -> str:
    origin = f"http://{LOOPBACK}:{port}"
    q_folder = urllib.parse.quote(str(folder), safe="/")
    if kind == "openvscode-server":
        return f"{origin}/?tkn={urllib.parse.quote(token, safe='')}&folder={q_folder}"
    return f"{origin}/?folder={q_folder}"


def _build_argv(
    kind: str, binary: str, port: int, folder: Path, tok_file: Path
) -> tuple[list[str], dict[str, str]]:
    if kind == "openvscode-server":
        return (
            [
                binary,
                "--host",
                LOOPBACK,
                "--port",
                str(port),
                "--connection-token-file",
                str(tok_file),
                "--default-folder",
                str(folder),
            ],
            {},
        )
    return (
        [
            binary,
            "--bind-addr",
            f"{LOOPBACK}:{port}",
            "--auth",
            "password",
            "--disable-telemetry",
            str(folder),
        ],
        {"PASSWORD": tok_file.read_text(encoding="utf-8").strip()},
    )


def _port_open(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.2)
        return s.connect_ex((LOOPBACK, port)) == 0


def _terminate_pgid(pgid: int, wait_s: float = 5.0) -> None:
    """Stop the server's process group cleanly with SIGTERM, escalating to SIGKILL."""
    if os.name != "posix":  # pragma: no cover - Windows (coverage is measured on Linux)
        with contextlib.suppress(OSError):
            os.kill(pgid, signal.SIGTERM)
        return
    try:
        os.killpg(pgid, signal.SIGTERM)
    except ProcessLookupError:
        return
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if not _alive(pgid):
            return
        time.sleep(0.05)
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pgid, signal.SIGKILL)
    kill_deadline = time.monotonic() + 2.0
    while time.monotonic() < kill_deadline and _alive(pgid):
        time.sleep(0.05)


def status(folder: str | Path = ".", *, include_token: bool = True) -> dict[str, Any]:
    """Return status of the workspace's IDE server (and install guidance when no binary exists)."""
    root = _resolve_folder(folder)
    found = detect()
    st = _load_state(root)
    if _is_running(st) and st is not None:
        port = int(st["port"])
        kind = str(st["kind"])
        origin = f"http://{LOOPBACK}:{port}"
        tok = _read_token(root) or ""
        return {
            "running": True,
            "installed": found is not None,
            "kind": kind,
            "binary": st.get("binary"),
            "host": LOOPBACK,
            "port": port,
            "pid": st["pid"],
            "pgid": st.get("pgid"),
            "folder": str(root),
            "origin": origin,
            "url": _build_url(kind, port, root, tok) if include_token else None,
            "started": st.get("started"),
        }
    res: dict[str, Any] = {
        "running": False,
        "installed": found is not None,
        "kind": found["kind"] if found else None,
        "binary": found["binary"] if found else None,
        "host": LOOPBACK,
        "port": None,
        "pid": None,
        "pgid": None,
        "folder": str(root),
        "origin": None,
        "url": None,
        "started": None,
    }
    if found is None:
        res["guidance"] = install_guidance()
    return res


def start(
    folder: str | Path = ".",
    port: int = 0,
    bind: str = LOOPBACK,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Start `openvscode-server` or `code-server` on 127.0.0.1 with a 0600 connection token."""
    root = _resolve_folder(folder)
    _check_bind(bind)
    if _is_running(_load_state(root)):
        return status(root)
    found = detect()
    if found is None:
        raise IdeError(
            "neither openvscode-server nor code-server is on PATH; "
            "run `dlnet ide status` for install and Remote-SSH / Dev Containers steps",
            error_id="E-SERVER-STATE",
        )
    chosen_port = _pick_port(port)
    if port and (busy := ports.busy_message(port, "dlnet ide", "--port")):
        raise IdeError(busy, error_id="E-SERVER-STATE")
    tok_file = token_path(root)
    _write_private(tok_file, secrets.token_urlsafe(24))
    argv, extra_env = _build_argv(found["kind"], found["binary"], chosen_port, root, tok_file)
    lf = log_path(root)
    lf.parent.mkdir(parents=True, exist_ok=True)
    env = {**cli_util.child_env(), **extra_env}
    with open(lf, "ab") as log_fh:
        proc = subprocess.Popen(
            argv,
            stdout=log_fh,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            cwd=str(root),
            env=env,
            start_new_session=True,
        )
    deadline = time.monotonic() + timeout
    ready = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise IdeError(
                f"{found['kind']} exited early (code {proc.returncode})",
                error_id="E-SERVER-STATE",
            )
        if _port_open(chosen_port):
            ready = True
            break
        time.sleep(0.05)
    if not ready:
        _terminate_pgid(proc.pid)
        proc.wait()
        raise IdeError(
            f"{found['kind']} did not listen on {LOOPBACK}:{chosen_port} within {timeout:g}s",
            error_id="E-SERVER-STATE",
        )
    state = {
        "pid": proc.pid,
        "pgid": proc.pid,
        "kind": found["kind"],
        "binary": found["binary"],
        "host": LOOPBACK,
        "port": chosen_port,
        "folder": str(root),
        "started": time.time(),
    }
    _write_private(state_path(root), json.dumps(state, indent=1))
    return status(root)


def stop(folder: str | Path = ".") -> dict[str, Any]:
    """Stop the running IDE server via its process group and remove state and token files."""
    root = _resolve_folder(folder)
    st = _load_state(root)
    if _is_running(st) and st is not None:
        pgid = int(st.get("pgid") or st["pid"])
        _terminate_pgid(pgid)
    state_path(root).unlink(missing_ok=True)
    token_path(root).unlink(missing_ok=True)
    return status(root)


def url(folder: str | Path = ".") -> str:
    """Return the loopback URL (with connection token) of the running IDE server."""
    st = status(folder, include_token=True)
    if not st["running"] or not st["url"]:
        raise IdeError(
            "IDE server is not running; start it with `dlnet ide start`",
            error_id="E-SERVER-STATE",
        )
    return str(st["url"])


# ------------------------------------------------------------------ CLI


def add_parser(sub: Any) -> argparse.ArgumentParser:
    p = sub.add_parser(
        "ide",
        help="launch an optional local VS Code Server (openvscode-server or code-server) on 127.0.0.1",
    )
    p.add_argument(
        "action", choices=["start", "stop", "status", "url"], help="start | stop | status | url"
    )
    p.add_argument(
        "--folder",
        default=".",
        help="workspace or project folder to open (default: current directory)",
    )
    p.add_argument(
        "--port",
        type=int,
        default=0,
        help="start: loopback port (default: 0, pick a free port)",
    )
    p.add_argument(
        "--bind",
        default=LOOPBACK,
        help="start: bind address (must be 127.0.0.1)",
    )
    p.add_argument("--json", action="store_true", help="print JSON output")
    return p


def _print_guidance(guidance: dict[str, Any]) -> None:
    print(guidance["summary"])
    for opt in guidance["options"]:
        print(f"  - {opt['name']} ({opt['license']}): {opt['steps']}")


def run(args: argparse.Namespace) -> int:
    try:
        if args.action == "start":
            st = start(args.folder, port=args.port, bind=args.bind)
            safe = {k: v for k, v in st.items() if k != "url"}
            if args.json:
                print(json.dumps(safe, indent=1))
            else:
                print(
                    f"IDE server started ({st['kind']}) at {st['origin']} (pid {st['pid']}); "
                    "run `dlnet ide url` for the tokenized URL"
                )
            return 0
        if args.action == "stop":
            st = stop(args.folder)
            if args.json:
                print(json.dumps(st, indent=1))
            else:
                print("IDE server stopped")
            return 0
        if args.action == "url":
            u = url(args.folder)
            if args.json:
                print(json.dumps({"url": u}, indent=1))
            else:
                print(u)
            return 0
        st = status(args.folder, include_token=False)
        if args.json:
            print(json.dumps(st, indent=1))
        elif st["running"]:
            print(
                f"IDE server running ({st['kind']}) at {st['origin']} (pid {st['pid']}); "
                "run `dlnet ide url` for the tokenized URL"
            )
        elif st.get("guidance"):
            _print_guidance(st["guidance"])
        else:
            print(f"IDE server stopped ({st['kind']} available at {st['binary']})")
        return 0
    except IdeError as e:
        raise cli_util.CliError(str(e), error_id=e.error_id) from e
