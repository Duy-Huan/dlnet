"""One chat turn of the user's own claude / codex / agy CLI (dlnet/chat/runner.py): argv per
permission level, stream parsers, the background turn and its event log. The CLIs are fake scripts
on PATH replaying recorded output (tests/data/chat/); no model is called."""

from __future__ import annotations

import json
import os
import uuid

import pytest
from chat_fakes import DATA, calls, install

from dlnet.chat import mcp_wiring, permissions, runner
from dlnet.chat.store import ChatError, ChatStore

SID = "0123456789abcdef0123456789abcdef"
ASK_TOOLS = ["mcp__dlnet__dlnet_info", "mcp__dlnet__dlnet_jobs"]
CLAUDE_WIRING = mcp_wiring.Wiring(
    "claude",
    args=["--mcp-config", "/t/mcp.json", "--strict-mcp-config"],
    allowed_tools=ASK_TOOLS,
    wired=True,
)
CODEX_WIRING = mcp_wiring.Wiring("codex", args=["-c", "mcp_servers.dlnet={}"], wired=True)
NO_WIRING = mcp_wiring.Wiring("agy")
DENY = ",".join(
    [
        f"{tool}({path})"
        for path in (
            *(f"/{folder}/**" for folder in permissions.PROTECTED_FOLDERS),
            *(f"**/{name}" for name in permissions.HIDDEN_FILES),
            *(f"/{path}" for path in permissions.PRIVATE_FILES),
        )
        for tool in ("Edit", "Write")
    ]
    + [f"Read(/{path})" for path in permissions.PRIVATE_FILES]
)


def fixture_lines(name):
    return (DATA / name).read_text().splitlines()


def run_parser(parser, lines):
    events = []
    for line in lines:
        events += parser.feed(line)
    return events + parser.finish()


def cmds(provider, permission="ask", *, model=None, effort=None, known="", wiring=None):
    return runner.build_commands(
        provider,
        "PROMPT",
        session_uid=SID,
        model=model,
        permission=permission,
        effort=effort,
        native_id=known,
        wiring=wiring
        or {"claude": CLAUDE_WIRING, "codex": CODEX_WIRING, "agy": NO_WIRING}[provider],
    )


# ---------------------------------------------------------------------------------- argv: claude

CLAUDE_BASE = ["claude", "-p", "--output-format", "stream-json", "--verbose"]
CLAUDE_MCP = ["--mcp-config", "/t/mcp.json", "--strict-mcp-config"]
CLAUDE_SID = str(uuid.UUID(SID))


def test_claude_ask_allows_only_the_listed_dlnet_tools():
    assert cmds("claude", "ask")[:1] == [
        [*CLAUDE_BASE, *CLAUDE_MCP, "--tools", "", "--allowedTools", ",".join(ASK_TOOLS),
         "--session-id", CLAUDE_SID, "--", "PROMPT"]
    ]  # fmt: skip


def test_claude_approve_safe_reads_files_but_not_the_protected_folders():
    assert cmds("claude", "approve_safe")[:1] == [
        [*CLAUDE_BASE, *CLAUDE_MCP, "--tools", "Read,Grep,Glob", "--allowedTools",
         ",".join(["Read", "Grep", "Glob", *ASK_TOOLS]), "--disallowedTools", DENY,
         "--session-id", CLAUDE_SID, "--", "PROMPT"]
    ]  # fmt: skip
    assert (
        "Edit(/chats/**)" in DENY
        and "Write(/jobs/**)" in DENY
        and "Read(/jobs/dashboard.json)" in DENY
    )


def test_claude_accept_edits_adds_edit_and_write():
    assert cmds("claude", "accept_edits")[:1] == [
        [*CLAUDE_BASE, *CLAUDE_MCP, "--tools", "Read,Grep,Glob,Edit,Write", "--permission-mode",
         "acceptEdits", "--allowedTools", ",".join(["Read", "Grep", "Glob", *ASK_TOOLS]),
         "--disallowedTools", DENY, "--session-id", CLAUDE_SID, "--", "PROMPT"]
    ]  # fmt: skip


def test_claude_full_skips_every_prompt():
    assert cmds("claude", "full")[:1] == [
        [*CLAUDE_BASE, *CLAUDE_MCP, "--dangerously-skip-permissions", "--session-id", CLAUDE_SID,
         "--", "PROMPT"]
    ]  # fmt: skip


def test_claude_unknown_level_is_ask():
    assert cmds("claude", "root") == cmds("claude", "ask")


def test_claude_model_effort_and_resume_then_fresh():
    first, second = cmds("claude", "ask", model="haiku", effort="high", known="native-1")
    head = [*CLAUDE_BASE, "--model", "haiku", "--effort", "high", *CLAUDE_MCP, "--tools", "",
            "--allowedTools", ",".join(ASK_TOOLS)]  # fmt: skip
    assert first == [*head, "--resume", "native-1", "--", "PROMPT"]
    assert second == [*head, "--session-id", CLAUDE_SID, "--", "PROMPT"]


def test_claude_without_wired_tools_has_no_allow_list():
    argv = cmds("claude", "ask", wiring=mcp_wiring.Wiring("claude"))[0]
    assert (
        "--allowedTools" not in argv
        and "--mcp-config" not in argv
        and argv[-2:] == ["--", "PROMPT"]
    )


def test_model_that_looks_like_an_option_is_dropped():
    assert "--model" not in cmds("claude", model="--dangerously-skip-permissions")[0]
    assert "--model" not in cmds("codex", model="-c")[0]


def test_claude_prompt_after_double_dash_may_start_with_a_dash():
    argv = runner.build_commands("claude", "--help me", session_uid=SID, model=None, permission="ask",
                                 effort=None, native_id="", wiring=CLAUDE_WIRING)[0]  # fmt: skip
    assert argv[-2:] == ["--", "--help me"]


def test_claude_session_uid_that_is_not_a_uuid_gets_a_fresh_session():
    argv = runner.build_commands("claude", "p", session_uid="not-a-uuid", model=None, permission="full",
                                 effort=None, native_id="", wiring=CLAUDE_WIRING)  # fmt: skip
    assert argv == [[*CLAUDE_BASE, *CLAUDE_MCP, "--dangerously-skip-permissions", "--", "p"]]


# ---------------------------------------------------------------------------------- argv: codex

CODEX_HEAD = ["codex", "exec"]


def test_codex_levels_map_to_sandboxes():
    for level, flags in (
        ("ask", ["--sandbox", "read-only"]),
        ("approve_safe", ["--sandbox", "read-only"]),
        ("accept_edits", ["--sandbox", "workspace-write"]),
        ("full", ["--dangerously-bypass-approvals-and-sandbox"]),
    ):
        assert cmds("codex", level) == [
            [*CODEX_HEAD, *flags, "--skip-git-repo-check", "-c", "mcp_servers.dlnet={}", "--json",
             "--", "PROMPT"]
        ]  # fmt: skip


def test_codex_resume_sets_the_sandbox_through_config_then_falls_back_to_fresh():
    for level, flags in (
        ("ask", ["-c", 'sandbox_mode="read-only"']),
        ("accept_edits", ["-c", 'sandbox_mode="workspace-write"']),
        ("full", ["--dangerously-bypass-approvals-and-sandbox"]),
    ):
        resume, fresh = cmds("codex", level, model="gpt-x", effort="max", known="thread-1")
        eff = ["-c", 'model_reasoning_effort="xhigh"']
        assert resume == [*CODEX_HEAD, "resume", *flags, "--skip-git-repo-check", "--model", "gpt-x",
                          *eff, "-c", "mcp_servers.dlnet={}", "--json", "thread-1", "--", "PROMPT"]  # fmt: skip
        assert fresh[: len(CODEX_HEAD) + 1] != [*CODEX_HEAD, "resume"] and "resume" not in fresh
        assert fresh[-2:] == ["--", "PROMPT"] and "--model" in fresh and eff[1] in fresh


def test_codex_effort_levels():
    assert 'model_reasoning_effort="low"' in cmds("codex", effort="low")[0]
    assert 'model_reasoning_effort="xhigh"' in cmds("codex", effort="xhigh")[0]
    assert not any("model_reasoning_effort" in a for a in cmds("codex", effort="bogus")[0])


# ---------------------------------------------------------------------------------- argv: agy


def test_agy_levels_and_conversation():
    for level, flags in (
        ("ask", ["--sandbox", "--mode", "plan"]),
        ("approve_safe", ["--sandbox", "--mode", "plan"]),
        ("accept_edits", ["--mode", "accept-edits"]),
        ("full", ["--dangerously-skip-permissions", "--mode", "auto"]),
    ):
        assert cmds("agy", level) == [["agy", "-p", "PROMPT", "--output-format", "json", *flags]]
    assert cmds("agy", "ask", model="m", effort="xhigh", known="conv-1") == [
        ["agy", "-p", "PROMPT", "--output-format", "json", "--sandbox", "--mode", "plan",
         "--model", "m", "--effort", "xhigh", "--conversation", "conv-1"]
    ]  # fmt: skip


def test_unknown_provider_has_no_command():
    with pytest.raises(ChatError, match="unknown provider"):
        runner.build_commands("bard", "p", session_uid=SID, model=None, permission="ask",
                              effort=None, native_id="", wiring=NO_WIRING)  # fmt: skip


# ---------------------------------------------------------------------------------- parsers


def test_claude_stream_of_a_tool_turn():
    p = runner.ClaudeParser()
    events = run_parser(p, fixture_lines("claude_tool_turn.jsonl"))
    kinds = [e["type"] for e in events]
    assert kinds == ["usage", "tool_call", "tool_result", "text", "usage"]
    limits, call, result, text, tokens = events
    assert limits["rate_limit"]["type"] == "rate_limit_event"  # raw, for the usage panel
    assert call["name"] == "dlnet_info" and call["server"] == "dlnet" and call["input"] == {}
    assert call["id"].startswith("toolu_")
    assert result["id"] == call["id"] and result["is_error"] is False
    assert json.loads(result["output"]) == {"dlnet": "9.9.9"}
    assert text["text"] == "9.9.9"
    assert tokens["input_tokens"] == 4 and tokens["cache_read_tokens"] == 4324
    assert tokens["output_tokens"] == 45 and tokens["context_tokens"] == 2 + 82 + 4324
    assert tokens["cost_usd"] == pytest.approx(0.00107624)
    assert p.native_id == "6da7d995-4853-4ecf-b525-b8d059be7116"
    assert p.model == "claude-haiku-5-5" and p.reply == "9.9.9"
    assert not p.failed and p.errors == [] and p.tool_calls == 1


def test_claude_refused_tool_is_an_error_result():
    p = runner.ClaudeParser()
    events = run_parser(p, fixture_lines("claude_denied_tool.jsonl"))
    result = next(e for e in events if e["type"] == "tool_result")
    assert result["is_error"] is True and "permissions" in result["output"]
    call = next(e for e in events if e["type"] == "tool_call")
    assert call["name"] == "dlnet_delete_run" and call["input"] == {"run": "x"}
    assert not p.failed


def test_claude_no_conversation_is_a_failure_without_text():
    p = runner.ClaudeParser()
    assert run_parser(p, fixture_lines("claude_no_conversation.jsonl")) == []
    assert p.failed and p.reply == ""


def test_claude_builtin_tool_has_no_server_and_list_content():
    p = runner.ClaudeParser()
    lines = [
        json.dumps({"type": "assistant", "message": {"content": [
            {"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "a.csv"}}]}}),
        json.dumps({"type": "user", "message": {"content": [
            {"type": "tool_result", "tool_use_id": "t1",
             "content": [{"type": "text", "text": "a,b"}, {"type": "image"}, "tail"]}]}}),
    ]  # fmt: skip
    call, result = run_parser(p, lines)
    assert call["name"] == "Read" and call["server"] == ""
    assert result["output"] == "a,b\ntail" and result["is_error"] is False


def test_claude_mcp_server_that_failed_to_start_is_noticed():
    p = runner.ClaudeParser()
    line = json.dumps({"type": "system", "subtype": "init", "session_id": "s", "model": "m",
                       "mcp_servers": [{"name": "dlnet", "status": "failed"},
                                       {"name": "other", "status": "failed"}]})  # fmt: skip
    events = run_parser(p, [line])
    assert [e["type"] for e in events] == ["notice"]
    assert "DLNet MCP server" in events[0]["message"] and "other" not in events[0]["message"]
    ok = json.dumps(
        {
            "type": "system",
            "subtype": "init",
            "mcp_servers": [{"name": "dlnet", "status": "connected"}],
        }
    )
    assert run_parser(runner.ClaudeParser(), [ok]) == []


def test_claude_error_result_and_junk_lines():
    p = runner.ClaudeParser()
    lines = [
        "warning: not json at all",
        "[1, 2]",
        "",
        json.dumps({"hello": "no type"}),
        json.dumps({"type": "assistant", "message": {"content": ["x", {"type": "text", "text": "  "}]}}),
        json.dumps({"type": "assistant", "message": "odd"}),
        json.dumps({"type": "assistant", "message": {"content": "odd"}}),
        json.dumps({"type": "user", "message": {"content": "just text"}}),
        json.dumps({"type": "user", "message": {"content": [{"type": "text"}, "x"]}}),
        json.dumps({"type": "user", "message": "odd"}),
        json.dumps({"type": "rate_limit_event", "rate_limit_info": "odd"}),
        json.dumps({"type": "result", "is_error": True, "subtype": "error_max_turns", "result": "Reached the limit",
                    "usage": "odd"}),
    ]  # fmt: skip
    events = run_parser(p, lines)
    assert events == []  # nothing usable: no text, no tool, no rate limit info
    assert p.failed and p.errors == ["Reached the limit"] and p.raw == ["warning: not json at all"]


def test_claude_error_result_without_text_names_its_subtype():
    p = runner.ClaudeParser()
    run_parser(
        p, [json.dumps({"type": "result", "is_error": True, "subtype": "error_during_execution"})]
    )
    assert p.failed and p.errors == ["error_during_execution"]


def test_claude_reply_falls_back_to_the_text_blocks():
    p = runner.ClaudeParser()
    blocks = [
        {"type": "assistant", "message": {"content": [{"type": "text", "text": t}]}}
        for t in ("one", "two")
    ]
    run_parser(p, [json.dumps(b) for b in blocks])
    assert p.reply == "one\n\ntwo"


def test_codex_stream_of_a_tool_turn():
    p = runner.CodexParser()
    events = run_parser(p, fixture_lines("codex_mcp_turn.jsonl"))
    assert [e["type"] for e in events] == [
        "tool_call", "tool_result", "tool_call", "tool_result", "text", "usage"
    ]  # fmt: skip
    call, result, shell, shell_out, text, usage = events
    assert call["name"] == "dlnet_info" and call["server"] == "dlnet" and call["id"] == "item_0"
    assert json.loads(result["output"]) == {"dlnet": "9.9.9"} and result["is_error"] is False
    assert (
        shell["name"] == "shell"
        and shell["input"] == {"command": "ls data"}
        and shell["server"] == ""
    )
    assert shell_out["output"] == "train.csv\n" and shell_out["is_error"] is False
    assert text["text"] == "The DLNet version is 9.9.9."
    assert usage["input_tokens"] == 1200 and usage["cache_read_tokens"] == 800
    assert usage["context_tokens"] == 1200 and usage["output_tokens"] == 40
    assert p.native_id == "019f0000-0000-7000-8000-000000000001" and p.reply == text["text"]
    assert not p.failed and p.tool_calls == 2


def test_codex_auth_failure_is_recorded_not_emitted():
    p = runner.CodexParser()
    events = run_parser(p, fixture_lines("codex_auth_failure.jsonl"))
    # the errors are kept for the caller (who decides after a retry); only the CLI's own notice is shown
    assert [e["type"] for e in events] == ["notice"] and "Falling back" in events[0]["message"]
    assert p.failed and "401" in p.errors[-1] and p.native_id.startswith("01a27cb7")
    assert p.reply == ""


def test_codex_other_items():
    p = runner.CodexParser()
    lines = [
        json.dumps({"type": "item.completed", "item": {"id": "a", "type": "mcp_tool_call", "server": "dlnet",
                    "tool": "dlnet_design", "arguments": {"data": "x"}, "result": None,
                    "error": {"message": "refused"}, "status": "failed"}}),
        json.dumps({"type": "item.completed", "item": {"id": "b", "type": "command_execution",
                    "command": "false", "aggregated_output": "", "exit_code": 1, "status": "failed"}}),
        json.dumps({"type": "item.completed", "item": {"id": "c", "type": "file_change",
                    "changes": [{"path": "a.txt", "kind": "update"}], "status": "completed"}}),
        json.dumps({"type": "item.completed", "item": {"id": "d", "type": "file_change", "changes": [],
                    "status": "failed"}}),
        json.dumps({"type": "item.started", "item": {"id": "e", "type": "web_search", "query": "dlnet"}}),
        json.dumps({"type": "item.completed", "item": {"id": "e", "type": "web_search", "query": "dlnet"}}),
        json.dumps({"type": "item.completed", "item": {"id": "f", "type": "error", "message": "slow"}}),
        json.dumps({"type": "item.completed", "item": {"id": "g", "type": "todo_list", "items": []}}),
        json.dumps({"type": "item.completed", "item": {"id": "h", "type": "mcp_tool_call", "server": "x",
                    "tool": "t", "arguments": None, "result": {"content": "odd"}, "status": "completed"}}),
        json.dumps({"type": "item.completed", "item": "odd"}),
        json.dumps({"type": "thread.started", "thread_id": "-bad"}),
        json.dumps({"type": "turn.completed", "usage": {}}),
        json.dumps({"type": "turn.completed"}),
        "not json",
    ]  # fmt: skip
    events = run_parser(p, lines)
    by_id = {}
    for e in events:
        by_id.setdefault(e.get("id"), []).append(e)
    assert [e["type"] for e in by_id["a"]] == ["tool_call", "tool_result"]
    assert by_id["a"][1]["is_error"] is True and by_id["a"][1]["output"] == "refused"
    assert by_id["b"][1]["is_error"] is True
    assert by_id["c"][0]["name"] == "file_change" and "a.txt" in by_id["c"][1]["output"]
    assert by_id["d"][1]["is_error"] is True
    assert [e["type"] for e in by_id["e"]] == [
        "tool_call",
        "tool_result",
    ]  # started, then completed
    assert by_id["e"][0]["name"] == "web_search" and by_id["e"][0]["input"] == {"query": "dlnet"}
    assert [e["type"] for e in events if e["type"] == "notice"] == ["notice"]
    assert by_id["h"][0]["input"] == {} and by_id["h"][1]["output"] == "odd"
    assert p.native_id == "" and not p.failed and p.raw == ["not json"]


def test_codex_turn_failed_names_the_error():
    p = runner.CodexParser()
    run_parser(p, [json.dumps({"type": "turn.failed", "error": {"message": "context too long"}}),
                   json.dumps({"type": "turn.failed"}), json.dumps({"type": "error", "message": "boom"})])  # fmt: skip
    assert p.failed and p.errors == ["context too long", "turn failed", "boom"]


def test_agy_json_reply():
    p = runner.AgyParser()
    events = run_parser(p, (DATA / "agy_ok.json").read_text().splitlines())
    assert [e["type"] for e in events] == ["text", "usage"]
    assert events[0]["text"] == "pong"
    assert events[1]["input_tokens"] == 120 and events[1]["cache_read_tokens"] == 40
    assert events[1]["output_tokens"] == 3 and events[1]["context_tokens"] == 160
    assert (
        p.native_id == "c0ffee00-0000-4000-8000-000000000002" and p.reply == "pong" and not p.failed
    )


def test_agy_error_json_and_plain_text():
    p = runner.AgyParser()
    assert run_parser(p, (DATA / "agy_auth_error.json").read_text().splitlines()) == []
    assert p.failed and p.errors == ["authentication failed or timed out"] and p.native_id == ""
    plain = runner.AgyParser()
    events = run_parser(plain, ["just\n", "words\n"])  # an agy that ignores --output-format
    assert [e["text"] for e in events] == ["just\nwords"] and plain.reply == "just\nwords"
    assert run_parser(runner.AgyParser(), []) == []
    odd = runner.AgyParser()
    assert (
        run_parser(odd, ['{"response": 5, "usage": "x", "conversation_id": "-x"}'])[0]["text"]
        == "5"
    )
    assert odd.native_id == ""
    bare = runner.AgyParser()
    run_parser(bare, ['{"status": "ERROR"}'])
    assert bare.failed and bare.errors == ["agy reported an error"]
    arr = runner.AgyParser()
    assert run_parser(arr, ["[1]"])[0]["text"] == "[1]"


def test_parser_for_each_provider():
    assert isinstance(runner.parser_for("claude"), runner.ClaudeParser)
    assert isinstance(runner.parser_for("codex"), runner.CodexParser)
    assert isinstance(runner.parser_for("agy"), runner.AgyParser)


# ---------------------------------------------------------------------------------- classify


def test_error_kinds():
    assert runner.classify("401 Unauthorized: Missing bearer") == "auth"
    assert runner.classify("authentication failed or timed out") == "auth"
    assert runner.classify("Please log in") == "auth"
    assert runner.classify("HTTP 429 Too Many Requests") == "rate_limit"
    assert runner.classify("quota exceeded") == "rate_limit"
    assert runner.classify("something else broke") == "failed"
    assert runner.hint("auth", "codex").endswith("`codex login`.")
    assert "claude" in runner.hint("auth", "claude") and "agy" in runner.hint("auth", "agy")
    assert runner.hint("rate_limit", "claude") and runner.hint("failed", "claude") == ""


def test_terminal_only_commands_are_refused():
    for command in ("/model", "/compact opus", "/permissions", "/mcp", "/clear", "/status"):
        with pytest.raises(ChatError, match="live terminal"):
            runner.check_message(command)
    assert runner.check_message("  profile my data ") == "profile my data"
    assert runner.check_message("/leafgit-like custom command") == "/leafgit-like custom command"
    with pytest.raises(ChatError, match="empty"):
        runner.check_message("   ")


# ---------------------------------------------------------------------------------- turns


@pytest.fixture
def chat(tmp_path):
    store = ChatStore(tmp_path / "ws")
    (tmp_path / "ws").mkdir()
    return store, store.create()


def types(store, uid):
    return [e["type"] for e in store.read_events(uid)[0]]


def finish(turn):
    assert turn.wait(60), "the turn did not finish"
    return turn


def test_claude_turn_end_to_end(chat, tmp_path, monkeypatch):
    store, s = chat
    monkeypatch.setenv("DLNET_TOKEN", "secret-token")
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    turn = runner.start_turn(store, s.uid, "Call dlnet_info")
    assert turn.id and turn.events_from == 0
    finish(turn)
    events = store.read_events(s.uid)[0]
    assert [e["type"] for e in events] == [
        "start", "usage", "tool_call", "tool_result", "text", "usage", "done"
    ]  # fmt: skip
    assert all(e["turn"] == turn.id for e in events) and all("ts" in e for e in events)
    start, done = events[0], events[-1]
    assert (start["provider"], start["permission"]) == ("claude", "ask")
    assert done["status"] == "done" and done["text"] == "9.9.9" and done["exit_code"] == 0
    assert done["native_session"] == "6da7d995-4853-4ecf-b525-b8d059be7116"
    assert done["model"] == "claude-haiku-5-5"
    msgs = store.messages(s.uid)
    assert [(m["role"], m["content"]) for m in msgs] == [
        ("user", "Call dlnet_info"),
        ("assistant", "9.9.9"),
    ]
    assert msgs[1]["provider"] == "claude" and msgs[1]["model"] == "claude-haiku-5-5"
    assert msgs[1]["turn"] == turn.id
    assert store.native_session(s.uid, "claude") == done["native_session"]
    (call,) = calls(log)
    argv = call["argv"]
    assert argv[:4] == CLAUDE_BASE[1:] and "--strict-mcp-config" in argv and "--session-id" in argv
    assert argv[-2:] == ["--", "Call dlnet_info"]
    assert call["cwd"] == str((tmp_path / "ws").resolve())
    assert call["env"].get("MCP_TIMEOUT") == "60000" and "DLNET_TOKEN" not in call["env"]
    config = json.loads(call["config"][0])  # the throwaway config the CLI was given...
    assert config["mcpServers"]["dlnet"]["args"][-2:] == [
        "--workspace",
        str((tmp_path / "ws").resolve()),
    ]
    cfg_path = argv[argv.index("--mcp-config") + 1]
    assert not os.path.exists(cfg_path)  # ...is gone once the turn ended
    assert runner.active_turn(s.uid) is None


def test_second_turn_resumes_the_native_session(chat, tmp_path, monkeypatch):
    store, s = chat
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    finish(runner.start_turn(store, s.uid, "one"))
    first_end = store.read_events(s.uid)[1]
    turn2 = finish(runner.start_turn(store, s.uid, "two"))
    assert turn2.events_from == first_end
    a, b = calls(log)
    assert "--session-id" in a["argv"] and "--resume" not in a["argv"]
    assert b["argv"][b["argv"].index("--resume") + 1] == "6da7d995-4853-4ecf-b525-b8d059be7116"
    events, _ = store.read_events(s.uid, turn2.events_from)
    assert events[0]["type"] == "start" and all(e["turn"] == turn2.id for e in events)
    assert len(store.messages(s.uid)) == 4


def test_a_resume_that_finds_no_conversation_starts_a_fresh_one(chat, tmp_path, monkeypatch):
    store, s = chat
    store.set_native_session(s.uid, "claude", "gone-session")
    log = install(
        tmp_path, monkeypatch, "claude",
        {"fixture": "claude_no_conversation.jsonl", "stderr": "No conversation found with session ID: gone-session\n", "code": 1},
        {"fixture": "claude_tool_turn.jsonl"},
    )  # fmt: skip
    finish(runner.start_turn(store, s.uid, "hello"))
    first, second = calls(log)
    assert "--resume" in first["argv"] and "--session-id" in second["argv"]
    events = store.read_events(s.uid)[0]
    assert "error" not in [e["type"] for e in events] and events[-1]["status"] == "done"
    assert store.native_session(s.uid, "claude") == "6da7d995-4853-4ecf-b525-b8d059be7116"


def test_failed_resume_without_that_message_is_not_retried(chat, tmp_path, monkeypatch):
    store, s = chat
    store.set_native_session(s.uid, "claude", "x")
    log = install(tmp_path, monkeypatch, "claude", {"stderr": "boom\n", "code": 1})
    finish(runner.start_turn(store, s.uid, "hello"))
    assert len(calls(log)) == 1
    done = store.read_events(s.uid)[0][-1]
    assert done["status"] == "error"


def test_failed_turn_reports_error_then_done(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"stderr": "something exploded\n", "code": 3})
    finish(runner.start_turn(store, s.uid, "hello"))
    events = store.read_events(s.uid)[0]
    assert [e["type"] for e in events] == ["start", "error", "done"]
    assert events[1]["message"].startswith("claude failed (exit 3): ")
    assert events[1]["message"].endswith("something exploded")
    assert events[1]["kind"] == "failed"
    assert (
        events[2]["status"] == "error" and events[2]["exit_code"] == 3 and events[2]["text"] == ""
    )
    assert [m["role"] for m in store.messages(s.uid)] == ["user"]  # nothing to remember
    assert store.native_session(s.uid, "claude") == ""


def test_rate_limit_and_auth_errors_get_a_kind_and_a_hint(chat, tmp_path, monkeypatch):
    store, s = chat
    install(
        tmp_path, monkeypatch, "claude", {"stderr": "API Error: 429 rate_limit_error\n", "code": 1}
    )
    finish(runner.start_turn(store, s.uid, "x"))
    err = next(e for e in store.read_events(s.uid)[0] if e["type"] == "error")
    assert err["kind"] == "rate_limit" and "limit" in err["message"].lower()
    store.clear_events(s.uid)
    install(tmp_path, monkeypatch, "codex", {"fixture": "codex_auth_failure.jsonl", "code": 1})
    store.update(s.uid, provider="codex")
    finish(runner.start_turn(store, s.uid, "x"))
    err = next(e for e in store.read_events(s.uid)[0] if e["type"] == "error")
    assert err["kind"] == "auth" and "401" in err["message"] and "`codex login`" in err["message"]


def test_codex_turn_and_resume(chat, tmp_path, monkeypatch):
    store, s = chat
    store.update(s.uid, provider="codex", model="gpt-x", permission="approve_safe")
    log = install(tmp_path, monkeypatch, "codex", {"fixture": "codex_mcp_turn.jsonl"})
    finish(runner.start_turn(store, s.uid, "version?"))
    events = store.read_events(s.uid)[0]
    assert [e["type"] for e in events][-3:] == ["text", "usage", "done"]
    assert events[-1]["native_session"] == "019f0000-0000-7000-8000-000000000001"
    finish(runner.start_turn(store, s.uid, "again"))
    a, b = calls(log)
    assert a["argv"][:4] == ["exec", "--sandbox", "read-only", "--skip-git-repo-check"]
    assert "--model" in a["argv"] and "mcp_servers.dlnet=" in "".join(a["argv"])
    assert (
        b["argv"][:2] == ["exec", "resume"] and "019f0000-0000-7000-8000-000000000001" in b["argv"]
    )
    assert a["cwd"] == str((tmp_path / "ws").resolve())


def test_codex_resume_that_finds_no_rollout_starts_fresh(chat, tmp_path, monkeypatch):
    store, s = chat
    store.update(s.uid, provider="codex")
    store.set_native_session(s.uid, "codex", "old-thread")
    log = install(
        tmp_path, monkeypatch, "codex",
        {"lines": [json.dumps({"type": "error", "message": "no rollout found for thread id old-thread"})], "code": 1},
        {"fixture": "codex_mcp_turn.jsonl"},
    )  # fmt: skip
    finish(runner.start_turn(store, s.uid, "x"))
    assert [c["argv"][1] for c in calls(log)] == ["resume", "--sandbox"]
    assert store.read_events(s.uid)[0][-1]["status"] == "done"


def test_agy_turn(chat, tmp_path, monkeypatch):
    store, s = chat
    store.update(s.uid, provider="agy", effort="high")
    log = install(tmp_path, monkeypatch, "agy", {"fixture": "agy_ok.json"})
    finish(runner.start_turn(store, s.uid, "ping"))
    events = store.read_events(s.uid)[0]
    assert [e["type"] for e in events] == ["start", "notice", "text", "usage", "done"]
    assert "dlnet mcp register antigravity" in events[1]["message"]  # no per-session MCP for agy
    assert events[-1]["text"] == "pong"
    finish(runner.start_turn(store, s.uid, "again"))
    a, b = calls(log)
    assert a["argv"][:2] == ["-p", "ping"] and "--conversation" not in a["argv"]
    assert (
        b["argv"][b["argv"].index("--conversation") + 1] == "c0ffee00-0000-4000-8000-000000000002"
    )
    assert "--effort" in a["argv"]


def test_agy_error_json(chat, tmp_path, monkeypatch):
    store, s = chat
    store.update(s.uid, provider="agy")
    install(tmp_path, monkeypatch, "agy", {"fixture": "agy_auth_error.json", "code": 1})
    finish(runner.start_turn(store, s.uid, "ping"))
    err = next(e for e in store.read_events(s.uid)[0] if e["type"] == "error")
    assert err["kind"] == "auth" and "authentication failed" in err["message"]


def test_empty_reply_is_an_error(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"lines": [], "stderr": "warning\n"})
    finish(runner.start_turn(store, s.uid, "x"))
    err = next(e for e in store.read_events(s.uid)[0] if e["type"] == "error")
    assert "empty reply" in err["message"] and "warning" in err["message"]


def test_a_cli_that_is_not_installed(chat, tmp_path, monkeypatch):
    store, s = chat
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    finish(runner.start_turn(store, s.uid, "x"))
    events = store.read_events(s.uid)[0]
    err = events[1]
    assert err["kind"] == "missing_cli" and "'claude' is not on PATH" in err["message"]
    assert events[-1]["status"] == "error" and events[-1]["exit_code"] is None


def test_a_cli_that_cannot_start(chat, tmp_path, monkeypatch):
    store, s = chat

    def refuse(*a, **k):
        raise PermissionError("denied")

    monkeypatch.setattr(runner.subprocess, "Popen", refuse)
    finish(runner.start_turn(store, s.uid, "x"))
    err = store.read_events(s.uid)[0][1]
    assert err["kind"] == "failed" and err["message"] == "Could not start 'claude': denied"


def test_overrides_are_saved_in_the_session(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "agy", {"fixture": "agy_ok.json"})
    finish(
        runner.start_turn(
            store, s.uid, "x", provider="antigravity", model="m", permission="full", effort="low"
        )
    )
    t = store.get(s.uid)
    assert (t.provider, t.model, t.permission, t.effort) == ("agy", "m", "full", "low")


def test_preamble_and_attachments_reach_the_cli_but_not_the_message(chat, tmp_path, monkeypatch):
    store, s = chat
    rel = store.save_attachment(s.uid, "plot.png", b"png")
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    finish(runner.start_turn(store, s.uid, "look", preamble="Skill: be honest.", attachments=[rel]))
    prompt = calls(log)[0]["argv"][-1]
    assert prompt.startswith("Skill: be honest.\n\n") and "look" in prompt
    assert str(store.path(s.uid) / rel) in prompt
    msg = store.messages(s.uid)[0]
    assert msg["content"] == "look" and msg["attachments"] == [rel]
    with pytest.raises(ChatError):
        runner.start_turn(store, s.uid, "x", attachments=["../meta.json"])


def test_bad_requests_do_not_start_a_turn(chat):
    store, s = chat
    with pytest.raises(ChatError, match="live terminal"):
        runner.start_turn(store, s.uid, "/model")
    with pytest.raises(ChatError, match="empty"):
        runner.start_turn(store, s.uid, " ")
    with pytest.raises(ChatError):
        runner.start_turn(store, "0" * 32, "hi")
    assert store.messages(s.uid) == [] and store.read_events(s.uid) == ([], 0)


def test_cancel_kills_the_process_group(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"sleep": 120})
    turn = runner.start_turn(store, s.uid, "slow")
    assert turn.wait_started(30) and runner.active_turn(s.uid) is turn
    assert runner.cancel_turn(s.uid) is True
    finish(turn)
    events = store.read_events(s.uid)[0]
    assert [e["type"] for e in events] == ["start", "done"]
    assert events[-1]["status"] == "cancelled"
    assert turn.status == "cancelled" and runner.active_turn(s.uid) is None
    assert runner.cancel_turn(s.uid) is False


def test_one_turn_at_a_time_per_chat(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"sleep": 120})
    turn = runner.start_turn(store, s.uid, "slow")
    assert turn.wait_started(30)
    with pytest.raises(runner.ChatBusy, match="already answering"):
        runner.start_turn(store, s.uid, "second")
    other = store.create()  # another chat is free
    other_turn = runner.start_turn(store, other.uid, "also slow")
    assert other_turn.wait_started(30)
    runner.cancel_turn(other.uid)
    turn.cancel()
    finish(turn)
    finish(other_turn)
    assert len(store.messages(s.uid)) == 1  # the refused message was not recorded


def test_timeout_kills_the_turn(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"sleep": 120})
    finish(runner.start_turn(store, s.uid, "slow", timeout=1))
    events = store.read_events(s.uid)[0]
    assert events[1]["type"] == "error" and events[1]["kind"] == "timeout"
    assert "did not finish within 1 seconds" in events[1]["message"]
    assert events[-1]["status"] == "error"


def test_cancel_before_the_process_starts(chat, tmp_path, monkeypatch):
    store, s = chat
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    turn = runner.Turn(store, s.uid, "x", provider="claude", model="", permission="ask", effort="",
                       preamble="", attachments=[], timeout=30)  # fmt: skip
    turn.cancel()
    turn.run()
    assert calls(log) == [] and turn.status == "cancelled"
    assert store.read_events(s.uid)[0][-1]["status"] == "cancelled"


def test_default_timeout_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv("DLNET_CHAT_TIMEOUT", raising=False)
    assert runner.default_timeout() == runner.TIMEOUT
    monkeypatch.setenv("DLNET_CHAT_TIMEOUT", "90")
    assert runner.default_timeout() == 90
    monkeypatch.setenv("DLNET_CHAT_TIMEOUT", "soon")
    assert runner.default_timeout() == runner.TIMEOUT
    monkeypatch.setenv("DLNET_CHAT_TIMEOUT", "-4")
    assert runner.default_timeout() == runner.TIMEOUT


def test_read_events_from_the_returned_offset_streams_a_turn(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    turn = runner.start_turn(store, s.uid, "x")
    seen, offset = [], turn.events_from
    for _ in range(200):
        events, offset = store.read_events(s.uid, offset)
        seen += events
        if any(e["type"] == "done" for e in seen):
            break
        turn.wait(0.05)
    assert seen[0]["type"] == "start" and seen[-1]["type"] == "done"


def test_turn_survives_a_failing_parser(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})

    def boom(self, line):
        raise RuntimeError("parser bug")

    monkeypatch.setattr(runner.ClaudeParser, "feed", boom)
    finish(runner.start_turn(store, s.uid, "x"))
    events = store.read_events(s.uid)[0]
    assert events[-1]["type"] == "done" and events[-1]["status"] == "error"
    assert "parser bug" in next(e for e in events if e["type"] == "error")["message"]
    assert runner.active_turn(s.uid) is None  # the chat is not stuck busy


def test_stderr_is_bounded(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"stderr": "e" * 400_000 + "\nTAIL", "code": 1})
    finish(runner.start_turn(store, s.uid, "x"))
    err = next(e for e in store.read_events(s.uid)[0] if e["type"] == "error")
    assert err["message"].endswith("TAIL") and len(err["message"]) < 2000


def test_long_tool_output_is_cut_in_the_event_log(chat, tmp_path, monkeypatch):
    store, s = chat
    big = json.dumps({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t", "content": "z" * 100_000}]}})  # fmt: skip
    text = json.dumps(
        {"type": "assistant", "message": {"content": [{"type": "text", "text": "ok"}]}}
    )
    install(tmp_path, monkeypatch, "claude", {"lines": [big, text]})
    finish(runner.start_turn(store, s.uid, "x"))
    result = next(e for e in store.read_events(s.uid)[0] if e["type"] == "tool_result")
    assert len(result["output"]) < 25_000 and result["output"].endswith("[cut]")
    assert result["truncated"] is True


def test_process_environment_is_the_users(chat, tmp_path, monkeypatch):
    store, s = chat
    monkeypatch.setenv("DLNET_CHAT_MARKER", "1")
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    finish(runner.start_turn(store, s.uid, "x"))
    assert calls(log)[0]["env"]["DLNET_CHAT_MARKER"] == "1"


def test_codex_empty_message_and_agy_empty_response():
    p = runner.CodexParser()
    line = json.dumps(
        {"type": "item.completed", "item": {"id": "m", "type": "agent_message", "text": "  "}}
    )
    assert run_parser(p, [line]) == [] and p.reply == ""
    q = runner.AgyParser()
    assert run_parser(q, ['{"status": "SUCCESS", "response": "", "conversation_id": "c"}']) == []
    assert q.reply == "" and not q.failed and q.native_id == "c"


def test_a_turn_that_only_used_tools_is_done_without_an_answer(chat, tmp_path, monkeypatch):
    store, s = chat
    call = json.dumps({"type": "assistant", "message": {"content": [
        {"type": "tool_use", "id": "t", "name": "mcp__dlnet__dlnet_info", "input": {}}]}})  # fmt: skip
    result = json.dumps({"type": "user", "message": {"content": [
        {"type": "tool_result", "tool_use_id": "t", "content": "{}"}]}})  # fmt: skip
    install(tmp_path, monkeypatch, "claude", {"lines": [call, result]})
    finish(runner.start_turn(store, s.uid, "x"))
    events = store.read_events(s.uid)[0]
    assert [e["type"] for e in events] == ["start", "tool_call", "tool_result", "done"]
    assert events[-1]["status"] == "done" and events[-1]["text"] == ""
    assert [m["role"] for m in store.messages(s.uid)] == ["user"]  # no answer to remember
    assert store.native_session(s.uid, "claude") == ""  # none reported


def test_cancel_while_the_process_is_starting(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"sleep": 120})
    real = runner.subprocess.Popen
    holder = {}

    def popen_then_cancel(*a, **k):
        proc = real(*a, **k)
        holder["turn"].cancel()  # the user cancels before the turn has stored the process
        return proc

    monkeypatch.setattr(runner.subprocess, "Popen", popen_then_cancel)
    turn = runner.Turn(store, s.uid, "x", provider="claude", model="", permission="ask", effort="",
                       preamble="", attachments=[], timeout=60)  # fmt: skip
    holder["turn"] = turn
    turn.run()
    assert turn.status == "cancelled"
    assert store.read_events(s.uid)[0][-1]["status"] == "cancelled"


def test_cancel_all_stops_every_turn(chat, tmp_path, monkeypatch):
    store, s = chat
    install(tmp_path, monkeypatch, "claude", {"sleep": 120})
    turn = runner.start_turn(store, s.uid, "slow")
    assert turn.wait_started(30)
    runner.cancel_all()
    finish(turn)
    assert turn.status == "cancelled"
    runner.cancel_all()  # nothing left: fine


def test_a_cli_that_closes_its_output_before_it_exits_is_waited_for(chat):
    """The output ends first, the process a moment later: the turn asks again until it has the exit
    code, and only then forgets the process."""

    class Proc:
        def __init__(self):
            self.answers = [None, None, 3]

        def poll(self):
            return self.answers.pop(0)

    turn = runner.Turn(
        chat,
        "u" * 32,
        "hi",
        provider="claude",
        model="",
        permission="ask",
        effort="",
        preamble="",
        attachments=[],
        timeout=5,
    )
    proc = turn._proc = Proc()
    assert turn._reap(proc) == 3
    assert proc.answers == [] and turn._proc is None
