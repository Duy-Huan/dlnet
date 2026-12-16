"""The DLNet MCP server for one chat turn (dlnet/chat/mcp_wiring.py): a throwaway per-session
configuration, never the user's global client files."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path

import pytest

from dlnet import mcp_clients
from dlnet.chat import mcp_wiring, permissions
from dlnet.chat.store import ChatError


@pytest.fixture(autouse=True)
def _fixed_server(monkeypatch):
    monkeypatch.setattr(
        mcp_clients,
        "stdio_command",
        lambda ws=None: ("/usr/bin/dlnet", ["mcp", "--stdio", "--workspace", str(ws)]),
    )


def test_claude_gets_a_strict_config_file(tmp_path):
    ws = tmp_path / "ws"
    w = mcp_wiring.prepare("claude", ws, "ask")
    assert w.wired and w.provider == "claude"
    assert w.args[0] == "--mcp-config" and w.args[2] == "--strict-mcp-config" and len(w.args) == 3
    cfg = w.args[1]
    assert json.loads(Path(cfg).read_text()) == {
        "mcpServers": {
            "dlnet": {
                "command": "/usr/bin/dlnet",
                "args": ["mcp", "--stdio", "--workspace", str(ws.resolve())],
            }
        }
    }
    assert stat.S_IMODE(os.stat(cfg).st_mode) == 0o600
    assert stat.S_IMODE(os.stat(os.path.dirname(cfg)).st_mode) == 0o700
    assert ws.resolve() not in Path(cfg).parents  # not where the agent's tools can reach
    assert w.allowed_tools == [f"mcp__dlnet__{t}" for t in permissions.tools_for("ask")]
    assert w.env["MCP_TIMEOUT"] == "60000"  # DLNet imports torch: a slow first start
    w.cleanup()
    assert not os.path.exists(cfg)
    w.cleanup()  # twice is fine


def test_claude_tools_follow_the_level(tmp_path):
    ask = mcp_wiring.prepare("claude", tmp_path, "ask")
    full = mcp_wiring.prepare("claude", tmp_path, "full")
    try:
        assert "mcp__dlnet__dlnet_delete_run" not in ask.allowed_tools
        assert "mcp__dlnet__dlnet_delete_run" in full.allowed_tools
        assert "mcp__dlnet__dlnet_design" not in ask.allowed_tools
    finally:
        ask.cleanup()
        full.cleanup()


def test_codex_gets_inline_overrides_and_only_the_allowed_tools(tmp_path):
    ws = tmp_path / "ws"
    w = mcp_wiring.prepare("codex", ws, "ask")
    assert w.wired and w.args[0] == "-c" and len(w.args) == 2
    value = w.args[1]
    assert value.startswith("mcp_servers.dlnet={command=" + json.dumps("/usr/bin/dlnet"))
    assert "args=" + json.dumps(["mcp", "--stdio", "--workspace", str(ws.resolve())]) in value
    assert "enabled_tools=" + json.dumps(permissions.tools_for("ask")) in value
    assert 'default_tools_approval_mode="approve"' in value
    assert "startup_timeout_sec=60" in value and "tool_timeout_sec=600" in value
    assert w.allowed_tools == [] and w.directory is None and w.env == {}
    w.cleanup()  # nothing to remove
    assert "dlnet_delete_run" in mcp_wiring.prepare("codex", ws, "full").args[1]


def test_agy_has_no_per_session_wiring_and_says_why(tmp_path):
    w = mcp_wiring.prepare("agy", tmp_path, "ask")
    assert not w.wired and w.args == [] and w.allowed_tools == [] and w.env == {}
    assert "dlnet mcp register antigravity" in w.note and "--settings" in w.note
    w.cleanup()


def test_nothing_is_written_to_the_users_client_files(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("CODEX_HOME", str(home / ".codex"))
    for provider in ("claude", "codex", "agy"):
        mcp_wiring.prepare(provider, tmp_path / "ws", "full").cleanup()
    assert list(home.iterdir()) == []


def test_unknown_provider_is_refused(tmp_path):
    with pytest.raises(ChatError, match="unknown provider"):
        mcp_wiring.prepare("bard", tmp_path, "ask")


def test_the_real_server_command_runs_this_workspace(tmp_path, monkeypatch):
    monkeypatch.undo()  # no fake: the command the clients get today
    w = mcp_wiring.prepare("claude", tmp_path, "ask")
    try:
        entry = json.loads(Path(w.args[1]).read_text())["mcpServers"]["dlnet"]
        assert entry["args"][-2:] == ["--workspace", str(tmp_path.resolve())]
        assert "--stdio" in entry["args"]
    finally:
        w.cleanup()


def test_a_failed_write_leaves_no_folder_behind(tmp_path, monkeypatch):
    made = []
    real = mcp_wiring.tempfile.mkdtemp

    def mk(*a, **k):
        made.append(real(*a, dir=str(tmp_path), **{x: y for x, y in k.items() if x != "dir"}))
        return made[-1]

    real_open = os.open

    def refuse(path, *a, **k):
        if str(path).endswith("mcp.json"):
            raise OSError("disk full")
        return real_open(path, *a, **k)

    monkeypatch.setattr(mcp_wiring.tempfile, "mkdtemp", mk)
    monkeypatch.setattr(os, "open", refuse)
    with pytest.raises(OSError, match="disk full"):
        mcp_wiring.prepare("claude", tmp_path / "ws", "ask")
    assert made and not os.path.exists(made[0])
