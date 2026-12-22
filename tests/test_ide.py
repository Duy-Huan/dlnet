"""Tests for `dlnet/ide.py`, `dlnet ide` CLI, dashboard Editor API/CSP security, and container units."""

from __future__ import annotations

import http.client
import json
import socket
import stat
import sys
import threading
import time
from pathlib import Path

import pytest

from dlnet import cli, cli_util, service, ui_server

ROOT = Path(__file__).resolve().parents[1]

_FAKE_SERVER = """#!{python}
import http.server
import json
import os
import signal
import subprocess
import sys
import time

mode = os.environ.get("FAKE_IDE_MODE", "ok")
log_args = os.environ.get("FAKE_IDE_ARGS_LOG")
if log_args:
    with open(log_args, "w", encoding="utf-8") as fh:
        json.dump({{"argv": sys.argv[1:], "password": os.environ.get("PASSWORD")}}, fh)

if mode == "exit_early":
    sys.stderr.write("failed to boot\\n")
    sys.exit(7)

if mode == "hang_no_listen":
    time.sleep(60)
    sys.exit(0)

if mode == "ignore_term":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)

# Parse --port / --bind-addr
host, port = "127.0.0.1", 0
args = sys.argv[1:]
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])
    elif a == "--bind-addr" and i + 1 < len(args):
        host, p = args[i + 1].rsplit(":", 1)
        port = int(p)

# Optional child process to verify process-group termination
child_pid_file = os.environ.get("FAKE_IDE_CHILD_PID")
child = None
if child_pid_file:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    with open(child_pid_file, "w", encoding="utf-8") as fh:
        fh.write(str(child.pid))

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/plain")
        self.end_headers()
        self.wfile.write(b"ok")
    def log_message(self, *a):
        pass

srv = http.server.HTTPServer((host, port), H)
srv.serve_forever()
"""


def _install_fake(fake_bins, name: str) -> Path:
    exe = fake_bins.dir / name
    exe.write_text(_FAKE_SERVER.format(python=sys.executable), encoding="utf-8")
    exe.chmod(0o755)
    return exe


def _empty_path(monkeypatch, tmp_path: Path) -> None:
    empty = tmp_path / "emptybin"
    empty.mkdir(exist_ok=True)
    monkeypatch.setenv("PATH", str(empty))


def _req_full(port: int, method: str, path: str, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    data = (
        body
        if isinstance(body, bytes)
        else (json.dumps(body).encode() if body is not None else None)
    )
    c.request(method, path, data, h)
    r = c.getresponse()
    raw = r.read()
    hdrs = {k.lower(): v for k, v in r.getheaders()}
    try:
        return r.status, json.loads(raw), hdrs
    except ValueError:
        return r.status, raw, hdrs


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    srv = ui_server.make_server(tmp_path / "ws", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    yield srv, port
    srv.app.ide_stop()
    srv.shutdown()
    srv.app.svc.close()
    srv.server_close()


# ------------------------------------------------------------------ detection & guidance


def test_detect_and_status_when_missing(tmp_path, monkeypatch):
    from dlnet import ide

    _empty_path(monkeypatch, tmp_path)
    assert ide.detect() is None
    st = ide.status(tmp_path)
    assert st["running"] is False
    assert st["installed"] is False
    assert st["origin"] is None
    assert st["url"] is None
    guidance = st["guidance"]
    assert "Remote" in json.dumps(guidance) and "Dev Containers" in json.dumps(guidance)


def test_detect_prefers_openvscode_over_code_server(fake_bins, monkeypatch):
    from dlnet import ide

    monkeypatch.setenv("PATH", str(fake_bins.dir))
    _install_fake(fake_bins, "code-server")
    assert ide.detect()["kind"] == "code-server"
    _install_fake(fake_bins, "openvscode-server")
    assert ide.detect()["kind"] == "openvscode-server"


# ------------------------------------------------------------------ validation & security


def test_non_loopback_bind_and_bad_args_refused(tmp_path, fake_bins, monkeypatch):
    from dlnet import ide

    monkeypatch.setenv("PATH", str(fake_bins.dir))
    _install_fake(fake_bins, "openvscode-server")
    for bad in ("0.0.0.0", "192.168.1.10", "::", "localhost", "evil.example"):
        with pytest.raises(ide.IdeError, match="127.0.0.1"):
            ide.start(tmp_path, bind=bad)
    with pytest.raises(ide.IdeError, match="not a folder"):
        ide.status(tmp_path / "missing")
    with pytest.raises(ide.IdeError, match="port"):
        ide.start(tmp_path, port=70000)
    with pytest.raises(ide.IdeError, match="port"):
        ide.start(tmp_path, port=-1)
    with pytest.raises(ide.IdeError, match="not running"):
        ide.url(tmp_path)


def test_start_when_missing_binary_raises(tmp_path, monkeypatch):
    from dlnet import ide

    _empty_path(monkeypatch, tmp_path)
    with pytest.raises(ide.IdeError, match="openvscode-server"):
        ide.start(tmp_path)


# ------------------------------------------------------------------ lifecycle (openvscode & code-server)


def test_openvscode_start_status_url_stop_and_process_group(tmp_path, fake_bins, monkeypatch):
    from dlnet import ide

    monkeypatch.setenv("PATH", str(fake_bins.dir))
    _install_fake(fake_bins, "openvscode-server")
    args_log = tmp_path / "args.json"
    child_pid_file = tmp_path / "child.pid"
    monkeypatch.setenv("FAKE_IDE_ARGS_LOG", str(args_log))
    monkeypatch.setenv("FAKE_IDE_CHILD_PID", str(child_pid_file))

    st = ide.start(tmp_path)
    try:
        assert st["running"] is True
        assert st["kind"] == "openvscode-server"
        assert st["host"] == "127.0.0.1"
        assert isinstance(st["port"], int) and st["port"] > 0
        assert st["origin"] == f"http://127.0.0.1:{st['port']}"

        # Token & state file permissions are 0600; token is never in state JSON, argv, or log
        tok_file = ide.token_path(tmp_path)
        st_file = ide.state_path(tmp_path)
        assert stat.S_IMODE(tok_file.stat().st_mode) == 0o600
        assert stat.S_IMODE(st_file.stat().st_mode) == 0o600
        token = tok_file.read_text(encoding="utf-8").strip()
        assert len(token) >= 16
        assert token not in st_file.read_text(encoding="utf-8")
        assert token not in ide.log_path(tmp_path).read_text(encoding="utf-8")

        recorded = json.loads(args_log.read_text(encoding="utf-8"))
        assert "--host" in recorded["argv"] and "127.0.0.1" in recorded["argv"]
        assert "--connection-token-file" in recorded["argv"]
        assert token not in " ".join(recorded["argv"])

        # Idempotent start returns same pid/port
        st2 = ide.start(tmp_path)
        assert st2["pid"] == st["pid"] and st2["port"] == st["port"]

        # URL includes token and folder
        u = ide.url(tmp_path)
        assert u.startswith(f"http://127.0.0.1:{st['port']}/?tkn={token}&folder=")

        # Wait briefly for child pid file to be written
        for _ in range(40):
            if child_pid_file.exists() and child_pid_file.read_text().strip():
                break
            time.sleep(0.05)
        child_pid = int(child_pid_file.read_text().strip())
        assert service.pid_alive(child_pid)
    finally:
        stopped = ide.stop(tmp_path)

    assert stopped["running"] is False
    assert not ide.state_path(tmp_path).exists()
    assert not ide.token_path(tmp_path).exists()
    # Process group stop killed the child too
    for _ in range(40):
        if not ide._alive(child_pid):
            break
        time.sleep(0.05)
    assert not ide._alive(child_pid)
    # Stop when already stopped is a no-op
    assert ide.stop(tmp_path)["running"] is False


def test_code_server_start_with_explicit_port_and_password_env(tmp_path, fake_bins, monkeypatch):
    from dlnet import ide

    monkeypatch.setenv("PATH", str(fake_bins.dir))
    _install_fake(fake_bins, "code-server")
    args_log = tmp_path / "args.json"
    monkeypatch.setenv("FAKE_IDE_ARGS_LOG", str(args_log))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free_port = s.getsockname()[1]

    st = ide.start(tmp_path, port=free_port)
    try:
        assert st["running"] is True
        assert st["kind"] == "code-server"
        assert st["port"] == free_port
        token = ide.token_path(tmp_path).read_text(encoding="utf-8").strip()
        recorded = json.loads(args_log.read_text(encoding="utf-8"))
        assert f"127.0.0.1:{free_port}" in recorded["argv"]
        assert recorded["password"] == token
        assert token not in " ".join(recorded["argv"])
        assert ide.url(tmp_path).startswith(f"http://127.0.0.1:{free_port}/?folder=")
    finally:
        ide.stop(tmp_path)


# ------------------------------------------------------------------ error / edge paths


def test_early_exit_timeout_sigkill_and_stale_state(tmp_path, fake_bins, monkeypatch):
    from dlnet import ide

    monkeypatch.setenv("PATH", str(fake_bins.dir))
    _install_fake(fake_bins, "openvscode-server")

    # Early exit
    monkeypatch.setenv("FAKE_IDE_MODE", "exit_early")
    with pytest.raises(ide.IdeError, match="exited early"):
        ide.start(tmp_path, timeout=2.0)

    # Timeout (never listens) -> killed and raises
    monkeypatch.setenv("FAKE_IDE_MODE", "hang_no_listen")
    with pytest.raises(ide.IdeError, match="did not listen"):
        ide.start(tmp_path, timeout=0.2)

    # Ignores SIGTERM -> stop escalates to SIGKILL
    monkeypatch.setenv("FAKE_IDE_MODE", "ignore_term")
    st = ide.start(tmp_path, timeout=5.0)
    assert st["running"] is True
    ide._terminate_pgid(st["pgid"], wait_s=0.1)
    assert not ide._alive(st["pid"])
    # Terminating an already-dead pgid is safe
    ide._terminate_pgid(st["pgid"], wait_s=0.05)

    # Stale / corrupt state files
    st_file = ide.state_path(tmp_path)
    st_file.write_text("{not json", encoding="utf-8")
    assert ide.status(tmp_path)["running"] is False
    st_file.write_text("[1, 2]", encoding="utf-8")
    assert ide.status(tmp_path)["running"] is False
    st_file.write_text(json.dumps({"pid": 99999999, "port": 1234, "kind": "openvscode-server"}))
    assert ide.status(tmp_path)["running"] is False
    assert ide._alive(0) is False and ide._alive("bad") is False
    ide.token_path(tmp_path).unlink(missing_ok=True)
    assert ide._read_token(tmp_path) is None


# ------------------------------------------------------------------ CLI


def test_cli_ide_commands(tmp_path, fake_bins, monkeypatch, capsys):
    from dlnet import ide

    # Missing binary: status prints guidance and exits 0
    _empty_path(monkeypatch, tmp_path)
    assert cli.main(["ide", "status", "--folder", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Remote" in out and "Dev Containers" in out
    assert cli.main(["ide", "status", "--folder", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["installed"] is False

    # Non-loopback bind refused
    with pytest.raises(cli_util.CliError):
        cli.main(["ide", "start", "--folder", str(tmp_path), "--bind", "0.0.0.0"])
    capsys.readouterr()

    # URL when stopped raises CliError
    with pytest.raises(cli_util.CliError):
        cli.main(["ide", "url", "--folder", str(tmp_path)])
    capsys.readouterr()

    # With fake server on PATH: status when stopped shows available binary
    monkeypatch.setenv("PATH", str(fake_bins.dir))
    _install_fake(fake_bins, "openvscode-server")
    assert cli.main(["ide", "status", "--folder", str(tmp_path)]) == 0
    assert "available at" in capsys.readouterr().out

    assert cli.main(["ide", "start", "--folder", str(tmp_path)]) == 0
    start_out = capsys.readouterr()
    token = ide.token_path(tmp_path).read_text(encoding="utf-8").strip()
    assert "127.0.0.1:" in start_out.out
    assert token not in start_out.out and token not in start_out.err

    # Idempotent start --json omits the token URL
    assert cli.main(["ide", "start", "--folder", str(tmp_path), "--json"]) == 0
    start_json = json.loads(capsys.readouterr().out)
    assert (
        start_json["running"] is True
        and "url" not in start_json
        and token not in json.dumps(start_json)
    )

    assert cli.main(["ide", "status", "--folder", str(tmp_path)]) == 0
    status_out = capsys.readouterr()
    assert "running" in status_out.out and token not in status_out.out

    assert cli.main(["ide", "status", "--folder", str(tmp_path), "--json"]) == 0
    st_json = json.loads(capsys.readouterr().out)
    assert st_json["running"] is True and token not in json.dumps(st_json)

    assert cli.main(["ide", "url", "--folder", str(tmp_path)]) == 0
    url_out = capsys.readouterr().out.strip()
    assert token in url_out

    assert cli.main(["ide", "url", "--folder", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["url"] == url_out

    assert cli.main(["ide", "stop", "--folder", str(tmp_path)]) == 0
    assert "stopped" in capsys.readouterr().out

    assert cli.main(["ide", "stop", "--folder", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["running"] is False


# ------------------------------------------------------------------ Dashboard API, CSP & security


def test_dashboard_ide_api_security_and_exact_csp(ui, fake_bins, monkeypatch):
    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    monkeypatch.setenv("PATH", str(fake_bins.dir))
    _install_fake(fake_bins, "openvscode-server")

    # Token required
    assert _req_full(port, "GET", "/api/ide")[0] == 401
    assert _req_full(port, "POST", "/api/ide/start", {})[0] == 401
    assert _req_full(port, "POST", "/api/ide/stop", {})[0] == 401
    assert _req_full(port, "GET", "/api/ide", headers={"X-DLNet-Token": "wrong"})[0] == 401

    # Foreign Host and foreign Origin refused
    assert _req_full(port, "GET", "/api/ide", headers={**tok, "Host": "evil.example"})[0] == 403
    assert (
        _req_full(
            port, "POST", "/api/ide/start", {}, headers={**tok, "Origin": "http://evil.example"}
        )[0]
        == 403
    )

    # Non-loopback bind refused via API
    st, body, _ = _req_full(port, "POST", "/api/ide/start", {"bind": "0.0.0.0"}, tok)
    assert st == 400 and "127.0.0.1" in body["error"]

    # CSP exact when stopped: frame-src 'none'
    base_csp = (
        "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; "
        "script-src 'self'; connect-src 'self'; frame-src {frame}; frame-ancestors 'none'"
    )
    st, _, hdrs = _req_full(port, "GET", "/")
    assert st == 200
    assert hdrs["content-security-policy"] == base_csp.format(frame="'none'")

    # Start IDE via API -> CSP frame-src allows EXACTLY that loopback origin only
    st, started, _ = _req_full(port, "POST", "/api/ide/start", {}, tok)
    try:
        assert st == 200 and started["running"] is True
        ide_origin = started["origin"]
        assert ide_origin == f"http://127.0.0.1:{started['port']}"

        # Authorized status reports the running server
        st, status, _ = _req_full(port, "GET", "/api/ide", headers=tok)
        assert st == 200 and status["running"] is True and status["port"] == started["port"]

        st, _, hdrs = _req_full(port, "GET", "/")
        assert st == 200
        assert hdrs["content-security-policy"] == base_csp.format(frame=ide_origin)

        # Workspace PRIVATE blocks reading ide.token and ide.json via /files/ and MCP tool
        assert _req_full(port, "GET", f"/files/jobs/ide.token?t={srv.app.token}")[0] == 404
        assert _req_full(port, "GET", f"/files/jobs/ide.json?t={srv.app.token}")[0] == 404
        st, _, _ = _req_full(
            port, "POST", "/api/tool/dlnet_read_file", {"path": "jobs/ide.token"}, tok
        )
        assert st == 400
    finally:
        st, stopped, _ = _req_full(port, "POST", "/api/ide/stop", {}, tok)
        assert st == 200 and stopped["running"] is False

    # CSP reverts to frame-src 'none' after stop
    st, _, hdrs = _req_full(port, "GET", "/")
    assert st == 200
    assert hdrs["content-security-policy"] == base_csp.format(frame="'none'")


def test_ui_run_stops_ide_server_on_exit(tmp_path, fake_bins, monkeypatch):
    from dlnet import ide

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    monkeypatch.setenv("PATH", str(fake_bins.dir))
    _install_fake(fake_bins, "openvscode-server")

    def start_then_interrupt(self):
        self.app.ide_start({})
        assert ide.status(self.app.ws.root)["running"] is True
        raise KeyboardInterrupt

    monkeypatch.setattr(ui_server.Server, "serve_forever", start_then_interrupt)
    ws = tmp_path / "w"
    assert cli.main(["ui", "--workspace", str(ws), "--port", "0", "--no-browser"]) == 0
    assert ide.status(ws)["running"] is False


# ------------------------------------------------------------------ Container files


def test_compose_and_quadlet_have_optional_loopback_ide():
    compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")
    assert 'profiles: ["ide"]' in compose
    assert "127.0.0.1:${DLNET_IDE_PORT:-3000}:3000" in compose
    assert "openvscode-server" in compose
    assert "--connection-token-file" in compose

    quadlet = (ROOT / "packaging/container/dlnet-ide.container").read_text(encoding="utf-8")
    assert "PublishPort=127.0.0.1:3000:3000" in quadlet
    assert "Volume=dlnet-work.volume:" in quadlet
    assert "NoNewPrivileges=true" in quadlet
    assert "--connection-token-file" in quadlet
