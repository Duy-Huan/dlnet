"""Chat permission levels (dlnet/chat/permissions.py): what each level lets the agent do."""

from __future__ import annotations

import itertools

import pytest

from dlnet import mcp_schema
from dlnet.chat import permissions


def _by_class(kind):
    return {t["name"] for t in mcp_schema.TOOLS if permissions.tool_class(t["name"]) == kind}


def test_levels_and_default_is_ask():
    assert permissions.LEVELS == ("ask", "approve_safe", "accept_edits", "full")
    assert permissions.DEFAULT == "ask"


@pytest.mark.parametrize("value", [None, "", "  ", "root", "FULL ", "Accept_Edits", 3])
def test_normalize_known_and_fail_closed(value):
    got = permissions.normalize(value)
    if isinstance(value, str) and value.strip().lower() in permissions.LEVELS:
        assert got == value.strip().lower()
    else:
        assert got == "ask"  # anything unknown never widens the access


def test_every_mcp_tool_is_classified_from_its_annotations():
    names = {t["name"] for t in mcp_schema.TOOLS}
    assert _by_class("read") | _by_class("write") | _by_class("destructive") == names
    read = {t["name"] for t in mcp_schema.TOOLS if t["annotations"].get("readOnlyHint")}
    assert _by_class("read") == read
    assert "dlnet_delete_run" in _by_class("destructive")
    assert "dlnet_design" in _by_class("write")


def test_unannotated_or_unknown_tool_is_destructive():
    assert permissions.tool_class("dlnet_not_a_tool") == "destructive"


def test_ask_is_read_only_dlnet_tools():
    tools = set(permissions.tools_for("ask"))
    assert tools == _by_class("read")
    assert "dlnet_info" in tools and "dlnet_design" not in tools


def test_destructive_tools_need_full():
    destructive = _by_class("destructive")
    assert destructive
    for level in ("ask", "approve_safe", "accept_edits"):
        assert not destructive & set(permissions.tools_for(level))
    assert destructive <= set(permissions.tools_for("full"))


def test_levels_widen_monotonically():
    sets = [set(permissions.tools_for(level)) for level in permissions.LEVELS]
    assert all(a <= b for a, b in itertools.pairwise(sets))
    assert set(permissions.tools_for("approve_safe")) == _by_class("read") | _by_class("write")
    assert set(permissions.tools_for("full")) == {t["name"] for t in mcp_schema.TOOLS}


def test_builtin_tools_per_level():
    assert permissions.builtin_reads("ask") is False
    assert permissions.builtin_reads("approve_safe") is True
    assert permissions.builtin_edits("approve_safe") is False
    assert permissions.builtin_edits("accept_edits") is True
    assert permissions.builtin_edits("full") is True


def test_describe_names_each_level():
    for level in permissions.LEVELS:
        assert permissions.describe(level)
    assert "read-only" in permissions.describe("ask")
    assert permissions.describe("bogus") == permissions.describe("ask")


def test_protected_paths_mirror_the_workspace_sandbox():
    from dlnet.service import Workspace

    assert set(permissions.PROTECTED_FOLDERS) == set(Workspace.WRITE_PROTECTED)
    assert ("chats" in permissions.PROTECTED_FOLDERS) and ("jobs" in permissions.PROTECTED_FOLDERS)
    assert "jobs/dashboard.json" in permissions.PRIVATE_FILES
    assert "chats/*/meta.json" in permissions.PRIVATE_FILES


def test_workspace_protects_chats_from_the_agent(tmp_path):
    from dlnet.service import ServiceError, Workspace

    ws = Workspace(tmp_path / "ws")
    chat = ws.root / "chats" / ("a" * 32)
    chat.mkdir(parents=True)
    (chat / "meta.json").write_text("{}")
    (chat / "messages.jsonl").write_text("")
    assert ws.write_protected(chat / "meta.json") is True  # the agent cannot write a chat
    assert ws.private(chat / "meta.json") is True  # nor read the session ids in meta.json
    assert ws.private(chat / "messages.jsonl") is False
    assert ws.private(ws.root / "jobs" / "dashboard.json") is True
    assert ws.private(ws.root / "chats" / "meta.json") is False  # only <uid>/meta.json
    with pytest.raises(ServiceError):
        ws.write("chats/x/notes.txt", b"hi", overwrite=True)
    open_ws = Workspace(tmp_path / "ws", sandbox=False)
    assert open_ws.write_protected(chat / "meta.json") is False
    assert open_ws.private(chat / "meta.json") is False
