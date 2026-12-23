"""`dlnet mcp --stdio` (dlnet/mcp_stdio.py) and `dlnet mcp register` (dlnet/mcp_cli.py, mcp_clients.py).

The protocol over pipes: a server thread on os.pipe() pairs for the in-process checks, and a real
`python -m dlnet mcp --stdio` child process for what only a process can show (stdout carries nothing
but protocol messages, EOF shuts the server down). Client configuration files live in a tmp HOME.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time

import pytest

from dlnet import cli, mcp_cli, mcp_clients, mcp_server, mcp_stdio, mcp_tools
from dlnet.service import ServiceError


class Pipe:
    """The client side of a stdio server running on a thread of this process."""

    def __init__(self, svc):
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        self.w = os.fdopen(w_in, "w", encoding="utf-8")
        self.r = os.fdopen(r_out, "r", encoding="utf-8")
        inp, out = os.fdopen(r_in, "r", encoding="utf-8"), os.fdopen(w_out, "w", encoding="utf-8")
        self.proto = mcp_server.Protocol(svc)
        self.thread = threading.Thread(target=self._run, args=(inp, out), daemon=True)
        self.thread.start()

    def _run(self, inp, out):
        mcp_stdio.serve(self.proto, inp, out)
        out.close()  # what the end of the process does

    def send(self, msg):
        self.w.write((msg if isinstance(msg, str) else json.dumps(msg)) + "\n")
        self.w.flush()

    def recv(self):
        line = self.r.readline()
        return json.loads(line) if line else None

    def close(self):
        self.w.close()
        self.thread.join(timeout=20)
        assert not self.thread.is_alive()


@pytest.fixture
def pipe(tmp_path):
    svc = mcp_tools.Service(tmp_path / "ws", max_jobs=1, default_wait=30)
    p = Pipe(svc)
    yield p
    p.w.close() if not p.w.closed else None
    p.thread.join(timeout=20)
    svc.close()


def rpc(mid, method, params=None):
    m = {"jsonrpc": "2.0", "id": mid, "method": method}
    if params is not None:
        m["params"] = params
    return m


def test_handshake_tools_list_and_a_tool_call_round_trip(pipe):
    pipe.send(rpc(1, "initialize", {"protocolVersion": "2025-11-25", "capabilities": {},
                                    "clientInfo": {"name": "t", "version": "0"}}))  # fmt: skip
    r = pipe.recv()
    assert r["id"] == 1 and r["result"]["serverInfo"]["name"] == "dlnet"
    assert r["result"]["protocolVersion"] == "2025-11-25"
    pipe.send({"jsonrpc": "2.0", "method": "notifications/initialized"})  # no answer
    pipe.send(rpc(2, "ping"))
    assert pipe.recv() == {"jsonrpc": "2.0", "id": 2, "result": {}}
    pipe.send(rpc(3, "tools/list"))
    names = {t["name"] for t in pipe.recv()["result"]["tools"]}
    assert {"dlnet_info", "dlnet_design", "dlnet_job"} <= names
    pipe.send(rpc(4, "tools/call", {"name": "dlnet_info", "arguments": {}}))
    r = pipe.recv()
    assert r["id"] == 4 and r["result"]["isError"] is False
    assert r["result"]["structuredContent"]["dlnet"]
    pipe.send(rpc(5, "tools/call", {"name": "dlnet_no_such", "arguments": {}}))
    assert pipe.recv()["error"]["code"] == mcp_server.INVALID_PARAMS


def test_modern_era_over_stdio(pipe):
    meta = {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}
    pipe.send(rpc(1, "server/discover"))
    assert "2026-07-28" in pipe.recv()["result"]["supportedVersions"]
    pipe.send(rpc(2, "tools/call", {"name": "dlnet_info", "arguments": {}, "_meta": meta}))
    r = pipe.recv()
    assert r["result"]["resultType"] == "complete" and r["result"]["isError"] is False


def test_bad_lines_and_batches(pipe):
    pipe.send("")  # blank lines are skipped
    pipe.send("{not json")
    assert pipe.recv()["error"]["code"] == mcp_server.PARSE_ERROR
    pipe.send("[]")
    assert pipe.recv()["error"]["code"] == mcp_server.INVALID_REQUEST
    pipe.send("42")
    assert pipe.recv()["error"]["code"] == mcp_server.INVALID_REQUEST
    pipe.send(
        [rpc(1, "ping"), {"jsonrpc": "2.0", "method": "notifications/initialized"}, rpc(2, "nope")]
    )
    batch = pipe.recv()
    assert [m["id"] for m in batch] == [1, 2] and batch[1]["error"][
        "code"
    ] == mcp_server.METHOD_NOT_FOUND
    pipe.send([{"jsonrpc": "2.0", "method": "notifications/initialized"}])  # nothing to answer
    pipe.send(rpc(9, "ping"))
    assert pipe.recv()["id"] == 9


def test_progress_notifications_precede_the_response_and_a_ping_overtakes_the_call(pipe):
    svc = pipe.proto.svc
    job = svc.jobs.submit("demo", [sys.executable, "-c",
        "import time\nfor i in range(5):\n  print('step', i, flush=True); time.sleep(0.4)"])  # fmt: skip
    pipe.send(rpc(7, "tools/call", {"name": "dlnet_job", "arguments": {"job_id": job.id, "wait": 30},
                                    "_meta": {"progressToken": "tok"}}))  # fmt: skip
    pipe.send(rpc(8, "ping"))
    msgs = [pipe.recv()]
    assert msgs[0]["id"] == 8  # served while the call is still running
    while msgs[-1].get("id") != 7:
        msgs.append(pipe.recv())
    prog = [m["params"] for m in msgs if m.get("method") == "notifications/progress"]
    assert prog and all(p["progressToken"] == "tok" for p in prog)
    values = [p["progress"] for p in prog]
    assert values == sorted(set(values))
    assert msgs[-1]["result"]["structuredContent"]["status"] == "succeeded"


def test_cancelled_notification_and_eof_end_a_waiting_call_without_a_response(pipe):
    svc = pipe.proto.svc
    job = svc.jobs.submit("demo", [sys.executable, "-c", "import time; time.sleep(60)"])
    pipe.send(
        rpc(1, "tools/call", {"name": "dlnet_job", "arguments": {"job_id": job.id, "wait": 50}})
    )
    time.sleep(0.5)
    pipe.send({"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 1}})
    pipe.send(rpc(2, "ping"))
    assert pipe.recv()["id"] == 2  # no answer for 1
    pipe.send(
        rpc(3, "tools/call", {"name": "dlnet_job", "arguments": {"job_id": job.id, "wait": 50}})
    )
    time.sleep(0.5)
    t0 = time.time()
    pipe.close()  # EOF: the call in flight is cancelled and the server returns
    assert time.time() - t0 < 15 and pipe.recv() is None
    svc.jobs.cancel(job.id)


def test_a_vanished_client_does_not_crash_the_server(tmp_path):
    svc = mcp_tools.Service(tmp_path / "ws")

    class Gone:
        def write(self, s):
            raise BrokenPipeError

        def flush(self):  # pragma: no cover - write already failed
            pass

    mcp_stdio.serve(mcp_server.Protocol(svc), iter([json.dumps(rpc(1, "ping")) + "\n"]), Gone())
    svc.close()


def _child(tmp_path, *extra, env=None):
    return subprocess.Popen(
        [sys.executable, "-m", "dlnet", "mcp", "--stdio", "--workspace", str(tmp_path / "ws"), *extra],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        env={**os.environ, **(env or {})},
    )  # fmt: skip


def test_the_process_keeps_stdout_for_the_protocol_and_exits_on_eof(tmp_path):
    p = _child(tmp_path)
    p.stdin.write(json.dumps(rpc(1, "initialize", {"protocolVersion": "2025-06-18"})) + "\n")
    p.stdin.write(json.dumps(rpc(2, "tools/call", {"name": "dlnet_info", "arguments": {}})) + "\n")
    p.stdin.flush()
    first, second = json.loads(p.stdout.readline()), json.loads(p.stdout.readline())
    assert first["id"] == 1 and second["id"] == 2 and second["result"]["isError"] is False
    p.stdin.close()  # EOF
    rest, err = p.stdout.read(), p.stderr.read()
    assert p.wait(timeout=30) == 0
    assert rest == ""  # nothing but protocol messages ever reached stdout
    assert "stdio server ready" in err and str(tmp_path / "ws") in err
    assert (tmp_path / "ws" / "data").is_dir() or (tmp_path / "ws").exists()


def test_stray_prints_and_children_cannot_corrupt_stdout(tmp_path):
    """A tool that prints, and a child process that writes to stdout and reads stdin, leave the
    protocol alone: the noise lands on stderr."""
    script = (
        "import os, sys\n"
        "from dlnet import cli, mcp_tools\n"
        "def call(self, name, a, progress=None, cancelled=None, caller=None):\n"
        "    print('NOISE')\n"
        '    os.system("echo CHILD; cat >/dev/null")\n'
        "    return {'ok': True}\n"
        "mcp_tools.Service.call = call\n"
        "sys.exit(cli.main(['mcp', '--stdio', '--workspace', sys.argv[1]]))\n"
    )
    p = subprocess.Popen([sys.executable, "-c", script, str(tmp_path / "ws")], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)  # fmt: skip
    p.stdin.write(json.dumps(rpc(1, "tools/call", {"name": "dlnet_info", "arguments": {}})) + "\n")
    p.stdin.write(json.dumps(rpc(2, "ping")) + "\n")
    p.stdin.flush()
    got = {m["id"]: m for m in (json.loads(p.stdout.readline()) for _ in range(2))}
    assert got[1]["result"]["structuredContent"] == {"ok": True} and got[2]["result"] == {}
    p.stdin.close()
    assert p.stdout.read() == "" and p.wait(timeout=30) == 0
    err = p.stderr.read()
    assert "NOISE" in err and "CHILD" in err


def test_workspace_comes_from_the_environment(tmp_path):
    p = _child(tmp_path, env={"DLNET_WORKSPACE": str(tmp_path / "envws")})
    p.stdin.close()
    # `--workspace` wins over the environment: it is given by _child
    assert p.wait(timeout=30) == 0
    q = subprocess.Popen([sys.executable, "-m", "dlnet", "mcp", "--stdio"], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                         env={**os.environ, "DLNET_WORKSPACE": str(tmp_path / "envws")}, cwd=tmp_path)  # fmt: skip
    q.stdin.close()
    err = q.stderr.read()
    assert q.wait(timeout=30) == 0 and str(tmp_path / "envws") in err


def test_stdio_cannot_be_combined_with_an_action(capsys):
    assert cli.main(["mcp", "--stdio", "list"]) == 2
    assert "cannot be combined" in capsys.readouterr().err


# --------------------------------------------------------------------------- registration


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_clients.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.delenv("DLNET_WORKSPACE", raising=False)
    return tmp_path


@pytest.mark.parametrize("client", mcp_clients.CLIENTS)
def test_stdio_entry_for_every_client(home, client):
    f = mcp_clients.config_path(client)
    f.parent.mkdir(parents=True, exist_ok=True)
    if client == "codex":
        f.write_text('model = "x"\n\n[mcp_servers.other]\ncommand = "o"\n')
    else:
        key = mcp_clients.JSON_SPEC[client]["key"]
        f.write_text(json.dumps({"keep": 1, key: {"other": {"command": "o"}}}))
    r = mcp_clients.connect_stdio(
        client, "/bin/dlnet", ["mcp", "--stdio", "--workspace", "/w"], {"A": "1"}
    )
    assert r["entry"] == {"url": None, "auth": None, "command": "/bin/dlnet",
                          "args": ["mcp", "--stdio", "--workspace", "/w"]}  # fmt: skip
    text = f.read_text()
    assert "other" in text and ("keep" in text or client == "codex")
    mcp_clients.connect_stdio(client, "/bin/dlnet", ["mcp", "--stdio"])  # replaces
    assert mcp_clients.entry(client)["args"] == ["mcp", "--stdio"]
    assert f.with_name(f.name + ".dlnet-backup").exists()
    mcp_clients.disconnect(client)
    assert mcp_clients.entry(client) is None and "other" in f.read_text()


def test_the_stdio_entry_forms_of_each_client(home):
    mcp_clients.connect_stdio("claude", "dlnet", ["mcp", "--stdio"])
    claude = json.loads(mcp_clients.config_path("claude").read_text())["mcpServers"]["dlnet"]
    assert claude == {"type": "stdio", "command": "dlnet", "args": ["mcp", "--stdio"]}
    mcp_clients.connect_stdio("vscode", "dlnet", ["mcp", "--stdio"])
    vs = json.loads(mcp_clients.config_path("vscode").read_text())["servers"]["dlnet"]
    assert vs["type"] == "stdio"
    mcp_clients.connect_stdio("cursor", "dlnet", ["mcp", "--stdio"])
    cur = json.loads(mcp_clients.config_path("cursor").read_text())["mcpServers"]["dlnet"]
    assert cur == {"command": "dlnet", "args": ["mcp", "--stdio"]}
    mcp_clients.connect_stdio("codex", "dlnet", ["mcp", "--stdio"], {"DLNET_WORKSPACE": "/w"})
    text = mcp_clients.config_path("codex").read_text()
    assert 'command = "dlnet"' in text and 'args = ["mcp", "--stdio"]' in text
    assert 'env = { DLNET_WORKSPACE = "/w" }' in text


def test_remote_entry_forms_and_claude_desktop_refuses_http(home):
    mcp_clients.connect("gemini", "http://h/mcp", "t")
    g = json.loads(mcp_clients.config_path("gemini").read_text())["mcpServers"]["dlnet"]
    assert g == {"httpUrl": "http://h/mcp", "headers": {"Authorization": "Bearer t"}}
    mcp_clients.connect("vscode", "http://h/mcp", None)
    assert json.loads(mcp_clients.config_path("vscode").read_text())["servers"]["dlnet"] == {
        "type": "http", "url": "http://h/mcp"}  # fmt: skip
    mcp_clients.connect("cursor", "http://h/mcp", "t")
    assert mcp_clients.entry("cursor") == {"url": "http://h/mcp", "auth": "Bearer t"}
    with pytest.raises(ServiceError, match="only starts local servers"):
        mcp_clients.connect("claude-desktop", "http://h/mcp", None)
    assert not mcp_clients.config_path("claude-desktop").exists()


def test_stdio_entries_are_ready_in_the_status(home):
    mcp_clients.connect_stdio("claude", "dlnet", ["mcp", "--stdio"])
    mcp_clients.connect("cursor", "http://h/mcp", None)
    rows = {
        r["client"]: r
        for r in mcp_clients.status({"running": False, "url": "u", "token": None}, [], 0)
    }
    assert rows["claude"]["state"] == "ready" and rows["claude"]["transport"] == "stdio"
    assert rows["cursor"]["state"] == "stale" and rows["cursor"]["transport"] == "http"
    assert rows["codex"]["transport"] is None


@pytest.mark.regression
def test_codex_toml_is_parsed_not_matched(home):
    f = mcp_clients.config_path("codex")
    f.parent.mkdir(parents=True)
    # a comment and a string that look like the table, an inline table, a bearer header
    f.write_text('# [mcp_servers.dlnet]\nnote = "url = \\"x\\""\n\n[mcp_servers.dlnet]\n'
                 'url = "http://u/mcp"  # remote\nhttp_headers = { "Authorization" = "Bearer z" }\n')  # fmt: skip
    assert mcp_clients.entry("codex") == {"url": "http://u/mcp", "auth": "Bearer z"}
    f.write_text('[mcp_servers.dlnet]\ncommand = "dlnet"\nargs = "oops"\n')
    assert mcp_clients.entry("codex")["args"] == []
    f.write_text('[mcp_servers]\ndlnet = "x"\n')
    assert mcp_clients.entry("codex") is None
    f.write_text('[mcp_servers]\ndlnet = { url = "http://dotted/mcp" }\n')  # not a table of its own
    assert mcp_clients.entry("codex")["url"] == "http://dotted/mcp"
    with pytest.raises(ServiceError, match="not valid TOML"):  # the edit would duplicate the key
        mcp_clients.connect_stdio("codex", "dlnet", [])
    assert "dotted" in f.read_text()
    f.write_text("[mcp_servers.dlnet\nurl = 1")  # invalid TOML: reported, never overwritten
    with pytest.raises(ServiceError, match="not valid TOML"):
        mcp_clients.connect_stdio("codex", "dlnet", [])
    assert f.read_text() == "[mcp_servers.dlnet\nurl = 1"


def test_stdio_command_prefers_the_dlnet_program(monkeypatch):
    monkeypatch.setattr(mcp_clients.shutil, "which", lambda p: "/usr/bin/dlnet")
    assert mcp_clients.stdio_command("/w") == (
        "/usr/bin/dlnet",
        ["mcp", "--stdio", "--workspace", "/w"],
    )
    monkeypatch.setattr(mcp_clients.shutil, "which", lambda p: None)
    assert mcp_clients.stdio_command() == (sys.executable, ["-m", "dlnet", "mcp", "--stdio"])


def test_register_unregister_and_list_commands(home, capsys, monkeypatch):
    monkeypatch.setattr(
        mcp_clients.shutil, "which", lambda p: "/usr/bin/dlnet" if p == "dlnet" else None
    )
    assert cli.main(["mcp", "register", "claude", "--workspace", str(home / "ws")]) == 0
    out = capsys.readouterr().out
    assert "registered" in out and "Restart" in out
    e = mcp_clients.entry("claude")
    assert e["command"] == "/usr/bin/dlnet"
    assert e["args"] == ["mcp", "--stdio", "--workspace", str(home / "ws")]
    assert cli.main(["mcp", "register", "codex"]) == 0  # default workspace: ~/dlnet-workspace
    assert mcp_clients.entry("codex")["args"][-1] == str(home / "dlnet-workspace")
    monkeypatch.setenv("DLNET_WORKSPACE", str(home / "envws"))
    assert cli.main(["mcp", "register", "cursor"]) == 0
    assert mcp_clients.entry("cursor")["args"][-1] == str(home / "envws")
    capsys.readouterr()
    assert cli.main(["mcp", "list"]) == 0
    table = capsys.readouterr().out
    assert "claude" in table and "registered (stdio)" in table
    assert cli.main(["mcp", "list", "--json"]) == 0
    rows = {r["client"]: r for r in json.loads(capsys.readouterr().out)}
    assert rows["claude"]["transport"] == "stdio" and rows["gemini"]["registered"] is False
    mcp_clients.config_path("vscode").parent.mkdir(parents=True)
    mcp_clients.config_path("vscode").write_text("{broken")
    assert cli.main(["mcp", "list"]) == 0 and "not valid JSON" in capsys.readouterr().out
    assert cli.main(["mcp", "unregister", "claude"]) == 0
    assert mcp_clients.entry("claude") is None and "removed" in capsys.readouterr().out


def test_register_over_http_and_errors(home, capsys, monkeypatch):
    monkeypatch.setenv("DLNET_TOKEN", "tok")
    assert cli.main(["mcp", "register", "gemini", "--url", "http://h:1/mcp"]) == 0
    assert mcp_clients.entry("gemini") == {"url": "http://h:1/mcp", "auth": "Bearer tok"}
    assert "remote server" in capsys.readouterr().out
    assert cli.main(["mcp", "register"]) == 2 and "name the client" in capsys.readouterr().err
    assert cli.main(["mcp", "register", "claude-desktop", "--url", "http://h/mcp"]) == 2
    assert "only starts local servers" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        cli.main(["mcp", "register", "vim"])


def test_mcp_without_action_is_still_the_http_server(monkeypatch):
    seen = []
    monkeypatch.setattr(mcp_cli.mcp_http, "run", lambda a: seen.append(a) or 0)
    assert cli.main(["mcp", "--port", "1234"]) == 0
    assert seen[0].port == 1234 and seen[0].workspace is None and seen[0].stdio is False
