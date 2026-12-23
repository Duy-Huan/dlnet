"""v2.10.0 ports-8780: one module holds the default ports, a busy port is named, 8765 migrates."""

from __future__ import annotations

import json
import socket

import pytest

from dlnet import cli, doctor, mcp_clients, ports, selfmanage, ui_server

CLIENTS = [c for c in mcp_clients.CLIENTS if c != "claude-desktop"]


@pytest.fixture
def listener():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    yield s.getsockname()[1]
    s.close()


def test_the_defaults_are_8780_and_8781_and_leafgit_keeps_8765():
    assert (ports.DASHBOARD, ports.MCP, ports.LEGACY_MCP) == (8780, 8781, 8765)
    assert ports.LEGACY_DASHBOARD == 8766
    assert doctor.PORTS == {"dashboard": 8780, "mcp": 8781}
    p = cli.build_parser()
    assert p.parse_args(["ui"]).port == 8780
    assert p.parse_args(["serve"]).port == 8781


def test_in_use_is_false_for_a_free_port_and_true_for_a_listener(listener):
    assert ports.in_use(listener)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        free = s.getsockname()[1]
    assert not ports.in_use(free)
    assert ports.busy_message(free, "the dashboard") is None


def test_busy_message_names_the_holder_and_never_falls_back(listener, monkeypatch):
    monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 4242)
    monkeypatch.setattr(selfmanage, "cmdline", lambda pid: "/usr/bin/leafgit serve --port 8765")
    msg = ports.busy_message(listener, "the MCP server", "--port")
    assert f"port {listener}" in msg and "pid 4242" in msg and "leafgit" in msg
    assert "--port" in msg and "the MCP server" in msg
    monkeypatch.setattr(selfmanage, "listener_pid", lambda p: None)
    assert "another program" in ports.busy_message(listener, "the dashboard")
    monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 7)
    monkeypatch.setattr(selfmanage, "cmdline", lambda pid: "")
    assert ports.holder(listener) == "pid 7"
    monkeypatch.setattr(selfmanage, "cmdline", lambda pid: "python3 -m leafgit serve")
    assert ports.holder(listener) == "leafgit (pid 7)"
    monkeypatch.setattr(selfmanage, "cmdline", lambda pid: "python3 server.py")
    assert ports.holder(listener) == "python3 (pid 7)"


def test_ui_and_serve_refuse_a_busy_port_and_name_the_holder(
    listener, capsys, monkeypatch, tmp_path
):
    monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 4242)
    monkeypatch.setattr(selfmanage, "cmdline", lambda pid: "leafgit serve")
    assert cli.main(["ui", "--port", str(listener), "--no-browser"]) == 2
    err = capsys.readouterr().err
    assert "pid 4242" in err and "leafgit" in err
    ws = str(tmp_path / "w")
    assert cli.main(["serve", "--port", str(listener), "--workspace", ws]) == 2
    err = capsys.readouterr().err
    assert "pid 4242" in err and "leafgit" in err


def test_doctor_names_the_holder_of_a_busy_port(listener, monkeypatch):
    monkeypatch.setattr(doctor, "PORTS", {"mcp": listener})
    monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 4242)
    monkeypatch.setattr(selfmanage, "cmdline", lambda pid: "leafgit serve")
    (c,) = doctor.check_ports()
    assert c["status"] == "warn" and "leafgit" in c["detail"] and "4242" in c["detail"]


@pytest.mark.regression
def test_a_saved_8765_becomes_8781_with_one_notice(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "ui.json"))
    monkeypatch.delenv("DLNET_TOKEN", raising=False)
    (tmp_path / "ui.json").write_text(json.dumps({"mcp": {"port": 8765, "token": "t"}}))
    cfg = ui_server.mcp_settings()
    assert cfg["port"] == 8781 and cfg["token"] == "t"
    assert capsys.readouterr().err.count("\n") == 1  # one notice line
    assert json.loads((tmp_path / "ui.json").read_text())["mcp"]["port"] == 8781
    assert ui_server.mcp_settings()["port"] == 8781 and capsys.readouterr().err == ""  # once


@pytest.mark.regression
def test_a_user_chosen_mcp_port_is_kept(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "ui.json"))
    monkeypatch.delenv("DLNET_TOKEN", raising=False)
    (tmp_path / "ui.json").write_text(json.dumps({"mcp": {"port": 9123, "token": "t"}}))
    assert ui_server.mcp_settings()["port"] == 9123 and capsys.readouterr().err == ""
    # a fresh state starts on the new default
    (tmp_path / "ui.json").unlink()
    assert ui_server.mcp_settings()["port"] == 8781


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setattr(mcp_clients.Path, "home", classmethod(lambda cls: tmp_path))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    return tmp_path


@pytest.mark.regression
@pytest.mark.parametrize("client", CLIENTS)
def test_register_moves_only_the_dlnet_entry_off_8765(home, client, capsys):
    f = mcp_clients.config_path(client)
    f.parent.mkdir(parents=True, exist_ok=True)
    if client == "codex":
        f.write_text('[mcp_servers.leafgit]\nurl = "http://127.0.0.1:8765/mcp"\n')
    else:
        key = "servers" if client == "vscode" else "mcpServers"
        f.write_text(json.dumps({key: {"leafgit": {"url": "http://127.0.0.1:8765/mcp"}}}))
    mcp_clients.connect(client, "http://127.0.0.1:8765/mcp", "tok")
    assert cli.main(["mcp", "register", client]) == 0
    assert mcp_clients.entry(client) == {"url": "http://127.0.0.1:8781/mcp", "auth": "Bearer tok"}
    text = f.read_text()
    assert "8765" in text and "leafgit" in text  # leafgit's entry untouched
    assert "8781" in capsys.readouterr().out


def test_register_leaves_other_http_urls_alone_and_defaults_to_stdio(home, capsys):
    mcp_clients.connect("claude", "http://127.0.0.1:9000/mcp", None)
    assert mcp_clients.migrate_port("claude") is None
    assert mcp_clients.entry("claude")["url"] == "http://127.0.0.1:9000/mcp"
    mcp_clients.connect("claude", "http://other-host:8765/mcp", "t")  # a remote host: not ours
    assert mcp_clients.migrate_port("claude") is None
    mcp_clients.connect("claude", "http://localhost:8765/mcp", None)
    assert mcp_clients.migrate_port("claude")["entry"]["url"] == "http://localhost:8781/mcp"
    assert cli.main(["mcp", "register", "claude", "--workspace", str(home / "ws")]) == 0
    assert "command" in mcp_clients.entry("claude")  # no 8765 entry any more: stdio
    assert mcp_clients.migrate_port("claude") is None  # a stdio entry
    assert mcp_clients.migrate_port("cursor") is None  # no entry at all
