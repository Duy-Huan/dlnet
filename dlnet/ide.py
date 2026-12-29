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
import sys
import time
import urllib.parse
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from . import cli_util, ports, service
from .ui_state import write_private

SERVERS: tuple[str, ...] = ("openvscode-server", "code-server")
LOOPBACK: str = "127.0.0.1"
_PROC = Path("/proc")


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


@contextlib.contextmanager
def _one_at_a_time(folder: Path) -> Iterator[None]:
    """Start and stop take turns per folder, over the threads of the dashboard and a terminal: two
    starts at once would leave a server that no state file names (BUG-263)."""
    from .exp.errors import ExpError  # here: `dlnet.exp` is not needed to parse the command line
    from .exp.locks import file_lock

    try:
        with file_lock(folder / "jobs" / "ide.lock", what="the IDE server"):
            yield
    except ExpError as e:
        raise IdeError(str(e), error_id="E-SERVER-STATE") from None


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


def _alive(pid: Any) -> bool:
    if not isinstance(pid, int) or pid <= 0:
        return False
    _reap(pid)
    return service.pid_alive(pid)


def _command_line(pid: int) -> str | None:
    """The command line of a process, from /proc or (macOS) from `ps`; None when neither can say."""
    with contextlib.suppress(OSError):
        raw = (_PROC / str(pid) / "cmdline").read_bytes()
        return raw.rstrip(b"\0").replace(b"\0", b" ").decode("utf-8", "replace")
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        out = subprocess.run(["ps", "-ww", "-o", "args=", "-p", str(pid)], capture_output=True, check=False,
                             text=True, errors="replace", timeout=5).stdout  # fmt: skip
        return out.strip() or None
    return None


def _is_ours(st: dict[str, Any] | None) -> bool | None:
    """Whether the process of a state file is the server DLNet started: False when it ended or when its
    id belongs to another program now (after a reboot, BUG-320), None when this system cannot tell."""
    pid = st.get("pid") if st else None
    if st is None or not isinstance(pid, int) or not _alive(pid):
        return False
    then, now = st.get("process_start"), service.process_start(pid)
    if then and now:
        return bool(then == now)
    # an old state file, or a system without /proc: the server runs with the arguments DLNet gave it
    line = _command_line(pid)
    if line is None:
        return None
    where = (f" --port {st.get('port')} ", f" --bind-addr {LOOPBACK}:{st.get('port')} ")
    return line.endswith(f" {st.get('folder')}") and any(w in line for w in where)


def _is_running(st: dict[str, Any] | None) -> bool:
    return _is_ours(st) is not False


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
    """Return status of the workspace's IDE server (and install guidance when no binary exists).

    `include_token` adds the two secrets, `url` (openvscode-server takes its token there) and
    `password` (code-server asks for it on its login page). Only a caller that shows them to the user
    of this machine may ask for them, and it never prints or logs them unasked."""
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
            "password": tok if include_token and kind == "code-server" else None,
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
        "password": None,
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
    with _one_at_a_time(root):
        return _start(root, port, timeout)


def _start(root: Path, port: int, timeout: float) -> dict[str, Any]:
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
    write_private(tok_file, secrets.token_urlsafe(24))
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
        "process_start": service.process_start(proc.pid),  # the id alone may name another one later
        "pgid": proc.pid,
        "kind": found["kind"],
        "binary": found["binary"],
        "host": LOOPBACK,
        "port": chosen_port,
        "folder": str(root),
        "started": time.time(),
    }
    write_private(state_path(root), json.dumps(state, indent=1))
    return status(root)


def stop(folder: str | Path = ".") -> dict[str, Any]:
    """Stop the running IDE server via its process group and remove state and token files. A process
    that is not known to be the server gets no signal."""
    root = _resolve_folder(folder)
    if (root / "jobs").is_dir():  # else no server was ever started here
        with _one_at_a_time(root):
            st = _load_state(root)
            ours = _is_ours(st)
            if ours is None and st is not None:
                raise IdeError(
                    f"cannot tell whether process {st['pid']} is still the IDE server, so it is not "
                    f"stopped: look at it, stop it yourself if it is, then delete {state_path(root)}",
                    error_id="E-SERVER-STATE",
                )
            if ours and st is not None:
                _terminate_pgid(int(st.get("pgid") or st["pid"]))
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
        action=ports.PortAction,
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
            safe = {k: v for k, v in st.items() if k not in ("url", "password")}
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
            if not u.partition("?")[2].startswith("tkn="):  # the password is never printed
                print(
                    "code-server asks for a password: it is in "
                    f"{token_path(_resolve_folder(args.folder))} (readable by you only) and on the "
                    "dashboard's Editor page",
                    file=sys.stderr,
                )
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
