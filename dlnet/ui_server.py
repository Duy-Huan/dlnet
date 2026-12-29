"""`dlnet ui`: the DLNet dashboard, on this machine only. Everything the CLI does, with buttons.

    dlnet ui                                   # opens http://127.0.0.1:8780 in the browser
    dlnet ui --workspace ~/research/hsi-paper --port 8780 --no-browser

Screens (doc/ui.md): overview, runs and run detail, models (every designed network), jobs and
their live logs, data (files, upload, import from any folder of this computer), new run (with
`dlnet plan`), commands (every CLI command as a form, drawn from the CLI's own parser:
dlnet/cli_schema.py), AI / MCP (the `dlnet serve` process, its settings and token kept between
starts, the connected clients and their tool calls, one-click registration with Claude Code,
Codex and Antigravity: dlnet/mcp_clients.py) and system (device, zoo, self-check).
Everything goes through the same tools as the MCP server (mcp_tools.Service) or through the CLI
itself, so a run started here is an ordinary `dlnet design` job and a run started in a terminal
or by an AI client shows up here.

Security: it listens on 127.0.0.1 only. The page carries a random token made at start; every API
call must send it (a page of another site cannot read it), and the Host header must be this
machine (DNS rebinding). The UI may browse folders of this computer to pick a workspace: it is a
local, single-user tool, never expose it on a network (use `dlnet serve` for remote AI clients).
"""

from __future__ import annotations

import contextlib
import json
import mimetypes
import os
import secrets
import sys
import urllib.error
import urllib.parse
import urllib.request
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import __version__, cli_util, envsetup, errors, netutil, ports, service
from .ui_app import (  # noqa: F401 - the dashboard moved to ui_* modules; names kept for callers
    IMPORTABLE,
    JOB_ID,
    LOG_CHUNK,
    App,
    _run_update_check,
    browse,
    part_file,
    reveal,
)
from .ui_mcp import McpProcess  # noqa: F401
from .ui_routes import _dispatch_api
from .ui_state import (  # noqa: F401
    MCP_DEFAULTS,
    UPLOAD_LIMIT,
    in_container,
    lan_address,
    load_state,
    mcp_defaults,
    mcp_settings,
    public_port,
    save_mcp_settings,
    save_state,
    state_file,
    ui_public_port,
)

STATIC = Path(__file__).resolve().parent / "ui"


# --- API routes: `(app, query, body) -> JSON-able dict`; POST-only routes are listed separately ---


class Handler(BaseHTTPRequestHandler):
    server_version = f"dlnet-ui/{__version__}"
    protocol_version = "HTTP/1.1"
    body_unread = False  # a POST/PUT body not read yet: an early answer must settle it (BUG-016)

    @property
    def app(self) -> App:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, fmt, *args):  # quiet: the terminal is the user's
        pass

    def _send(self, code: int, body=b"", ctype="application/json", headers=None) -> None:
        if not isinstance(body, bytes):
            body = json.dumps(body, default=str).encode()
        close = False
        if self.body_unread:
            self.body_unread = False
            close = netutil.settle_unread_body(self)
        self.send_response(code)
        if close:
            self.send_header("Connection", "close")
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)  # there is no do_HEAD: a HEAD request never gets here

    def _ports(self) -> tuple:
        """The port the page is reached on: its own, and in a container the one it is published on."""
        return (self.app.port, ui_public_port(self.app.port))

    def _host_ok(self) -> bool:
        host = (self.headers.get("Host") or "").lower()
        return any(host in (f"127.0.0.1:{p}", f"localhost:{p}") for p in self._ports())

    def _guard(self) -> bool:
        if not self._host_ok():
            self._send(403, {"error": "this interface only answers on 127.0.0.1 / localhost"})
            return False
        origin = self.headers.get("Origin")
        if origin and not any(
            origin.lower() in (f"http://127.0.0.1:{p}", f"http://localhost:{p}")
            for p in self._ports()
        ):
            self._send(403, {"error": "cross-origin request refused"})
            return False
        if not secrets.compare_digest(
            self.headers.get("X-DLNet-Token", "").encode(), self.app.token.encode()
        ):
            self._send(401, {"error": "missing or wrong UI token: reload the page"})
            return False
        return True

    def _json(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 <= n <= 2_000_000:
            raise service.ServiceError("request too large", error_id="E-LIMIT")
        raw = self.rfile.read(n) if n else b"{}"
        self.body_unread = False
        body = json.loads(raw or b"{}")
        if not isinstance(body, dict):
            raise service.ServiceError("the body must be a JSON object", error_id="E-ARGS-INVALID")
        return body

    # ------------------------------------------------------------------ static

    def _static(self, rel: str) -> None:
        if rel in ("", "index.html"):
            html = (STATIC / "index.html").read_text(encoding="utf-8")
            html = html.replace("__TOKEN__", self.app.token).replace("__VERSION__", __version__)
            return self._send(
                200,
                html.encode(),
                "text/html; charset=utf-8",
                {"Content-Security-Policy": self.app.csp()},
            )
        f = (STATIC / rel).resolve()
        if STATIC not in f.parents or not f.is_file():
            return self._send(404, {"error": "not found"})
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        return self._send(200, f.read_bytes(), ctype)

    # ------------------------------------------------------------------ verbs

    def do_GET(self):
        url = urllib.parse.urlsplit(self.path)
        if not url.path.startswith(("/api/", "/files/")):
            if not self._host_ok():
                return self._send(
                    403, {"error": "this interface only answers on 127.0.0.1 / localhost"}
                )
            return self._static(url.path.lstrip("/").removeprefix("static/"))
        if url.path.startswith("/files/"):
            return self._download(urllib.parse.unquote(url.path[len("/files/") :]), url.query)
        if not self._guard():
            return None
        q = dict(urllib.parse.parse_qsl(url.query))
        return self._api("GET", url.path, q, {})

    def do_POST(self):
        url = urllib.parse.urlsplit(self.path)
        self.body_unread = True
        if not self._guard():
            return None
        try:
            body = self._json()
        except (ValueError, service.ServiceError) as e:
            return self._send(400, {"error": str(e)})
        return self._api("POST", url.path, {}, body)

    def do_PUT(self):
        url = urllib.parse.urlsplit(self.path)
        self.body_unread = True
        if not self._guard():
            return None
        rel = (
            urllib.parse.unquote(url.path[len("/files/") :])
            if url.path.startswith("/files/")
            else ""
        )
        if not rel.startswith(("data/", "papers/")):
            return self._send(400, {"error": "upload into data/ or papers/"})
        try:
            length = self.headers.get("Content-Length") or ""
            n = int(length) if length.isdecimal() else -1
            if n < 0 or n > UPLOAD_LIMIT:
                raise service.ServiceError(
                    "Content-Length required, at most 8 GB", error_id="E-LIMIT"
                )
            dest = self.app.ws.path(rel)
            allowed = (self.app.ws.root / "data", self.app.ws.root / "papers")
            if not any(root in dest.parents for root in allowed) or self.app.ws.write_protected(
                dest
            ):
                raise service.ServiceError(
                    "upload into data/ or papers/", error_id="E-PATH-REFUSED"
                )
            if dest.exists() and self.headers.get("X-Overwrite") != "1":
                raise service.ServiceError(f"{rel} exists", error_id="E-EXISTS")
            if dest.is_dir():
                raise service.ServiceError(f"{rel} is a folder", error_id="E-PATH-REFUSED")
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = part_file(dest)
            left = n
            try:
                with open(tmp, "wb") as f:
                    while left:
                        chunk = self.rfile.read(min(left, 1 << 20))
                        if not chunk:
                            raise service.ServiceError("upload cut short", error_id="E-LIMIT")
                        f.write(chunk)
                        left -= len(chunk)
                self.body_unread = False
                tmp.replace(dest)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        except (service.ServiceError, OSError) as e:
            return self._send(400, {"error": str(e)})
        return self._send(200, {"path": rel, "bytes": n})

    def _download(self, rel: str, query: str) -> None:
        q = dict(urllib.parse.parse_qsl(query))
        # links in <img>/<a> cannot send a header: the token comes in the query
        if not self._host_ok() or not secrets.compare_digest(
            q.get("t", "").encode(), self.app.token.encode()
        ):
            return self._send(401, {"error": "missing or wrong UI token"})
        try:
            f = self.app.ws.path(rel, must_exist=True)
        except service.ServiceError as e:
            return self._send(404, {"error": str(e)})
        if not f.is_file() or self.app.ws.private(f):
            return self._send(404, {"error": "not a file"})
        ctype = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        if f.suffix in (".py", ".md", ".yaml", ".yml", ".tex", ".log", ".csv", ".tsv", ".txt",
                        ".json"):  # fmt: skip
            ctype = "text/plain; charset=utf-8"  # shown, never run, by the browser
        headers = {"Content-Security-Policy": "sandbox"}
        if q.get("download"):
            headers["Content-Disposition"] = service.attachment(f.name)
        return self._send(200, f.read_bytes(), ctype, headers)

    # ------------------------------------------------------------------ API

    def _api(self, method: str, path: str, q: dict, body: dict) -> None:
        try:
            result = _dispatch_api(self.app, method, path, q, body)
        except KeyError as e:
            return self._send(400, {"ok": False, "error": f"unknown or missing: {e}"})
        except urllib.error.URLError as e:
            return self._send(
                502, {"ok": False, "error": f"the MCP server did not answer: {e.reason}"}
            )
        except (service.ServiceError, ValueError, OSError, SystemExit) as e:
            # library code reports bad input the way the CLI does, with SystemExit(message): an
            # uncaught one would end the request thread and drop the connection without a reply
            body = {"ok": False, "error": str(e)}
            if getattr(e, "error_id", None):
                body |= {"error_id": e.error_id, "next": errors.lookup(e.error_id).next}
            return self._send(400, body)
        if result is None:
            return self._send(404, {"error": f"no endpoint {method} {path}"})
        return self._send(200, result)


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 128  # the stdlib default of 5 resets a burst of clients (BUG-017)


def make_server(workspace, port: int = ports.DASHBOARD, bind: str = "127.0.0.1") -> Server:
    srv = Server((bind, port), Handler)
    srv.app = App(Path(workspace), srv.server_address[1])  # type: ignore[attr-defined]
    return srv


def add_parser(sub):
    p = sub.add_parser(
        "ui", help="optional web interface on this machine (the CLI stays the main tool)"
    )
    p.add_argument("--workspace", help="folder with data/, runs/, papers/ (default: the last one used, "
                   "else ./dlnet-workspace)")  # fmt: skip
    p.add_argument("--port", type=int, action=ports.PortAction, default=ports.DASHBOARD)
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.add_argument("--bind", default=os.environ.get("DLNET_UI_BIND", "127.0.0.1"),
                   help="address to listen on (default 127.0.0.1; 0.0.0.0 inside a container, published "
                   "on the host with -p 127.0.0.1:8780:8780). Requests must still name 127.0.0.1 / "
                   "localhost and carry the page's token")  # fmt: skip
    return p


def auto_env(app: App) -> str | None:
    """In the container, a GPU on the host with no matching torch yet starts `dlnet env setup --auto` as a
    job (visible on the Jobs page). Off with DLNET_AUTO_ENV=0. Returns the job id."""
    if not os.environ.get("DLNET_CONTAINER") or os.environ.get("DLNET_AUTO_ENV") == "0":
        return None
    if (envsetup.env_dir() / envsetup.MARKER).exists():
        return None
    sc = envsetup.scan()
    if not sc["gpus"] or not envsetup.plan(sc)["gpu_wheel"]:
        return None
    return app.command("env", {"action": "setup", "auto": True})["job_id"]


def run(args) -> int:
    recent = load_state().get("recent") or []
    ws = args.workspace or next((p for p in recent if Path(p).is_dir()), None) or "dlnet-workspace"
    if msg := ports.busy_message(args.port, "dlnet ui"):
        print(f"[ui] {msg}", file=sys.stderr)
        return 2
    try:
        srv = make_server(ws, args.port, getattr(args, "bind", "127.0.0.1"))
    except OSError as e:
        print(f"[ui] cannot listen on {getattr(args, 'bind', '127.0.0.1')}:{args.port}: {e} (use --port)",
              file=sys.stderr)  # fmt: skip
        return 2
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    if (jid := auto_env(srv.app)) is not None:  # pragma: no cover - needs a container with a GPU
        print(f"[ui] GPU found: installing the matching PyTorch (job {jid})", file=sys.stderr)
    cfg = mcp_settings()
    if cfg.get("autostart"):
        try:
            srv.app.mcp.start(srv.app.ws.root, cfg)
            print(
                f"[ui] MCP server started on {srv.app.mcp.status()['url']} (autostart)",
                file=sys.stderr,
            )
        except (service.ServiceError, OSError) as e:
            print(f"[ui] MCP autostart failed: {e}", file=sys.stderr)
    print(
        f"[ui] DLNet {__version__} at {url}  (workspace {srv.app.ws.root}; Ctrl+C to stop)",
        file=sys.stderr,
    )
    if not args.no_browser:
        with contextlib.suppress(Exception):
            webbrowser.open(url)
    try:
        with cli_util.sigterm_as_interrupt():
            srv.serve_forever()
    except KeyboardInterrupt:
        print("[ui] stopping", file=sys.stderr)
    finally:
        if srv.app._ide_started:
            srv.app.leave_ide(srv.app.ws.root)
        srv.app.mcp.stop()
        srv.app.svc.close()
        srv.server_close()
    return 0
