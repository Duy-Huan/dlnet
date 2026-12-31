"""`dlnet chat` (dlnet/chat/cli.py): one message with --message, the interactive loop without it,
--list, --json. Same store as the dashboard; the agent CLIs are the fake scripts of chat_fakes."""

from __future__ import annotations

import json
import uuid

import pytest
from chat_fakes import calls, install

from dlnet import cli
from dlnet.chat import cli as chat_cli
from dlnet.chat import runner
from dlnet.chat import store as chat_store
from dlnet.chat.store import ChatStore


@pytest.fixture
def ws(tmp_path):
    root = tmp_path / "ws"
    root.mkdir()
    return root


def chat(ws, *argv):
    return cli.main(["chat", "--workspace", str(ws), *argv])


def only_session(ws):
    (s,) = ChatStore(ws).list()
    return s


def test_the_command_is_registered_with_its_options():
    ns = cli.build_parser().parse_args(
        ["chat", "--provider", "codex", "--model", "m", "--session", "ab12", "--message", "hi",
         "--permission", "full", "--effort", "high", "--json", "--list", "--timeout", "9"]
    )  # fmt: skip
    assert (ns.provider, ns.model, ns.session, ns.message) == ("codex", "m", "ab12", "hi")
    assert (ns.permission, ns.effort, ns.json, ns.list, ns.timeout) == (
        "full",
        "high",
        True,
        True,
        9,
    )
    bare = cli.build_parser().parse_args(["chat"])
    assert (bare.provider, bare.permission, bare.message, bare.session) == (None, None, None, None)
    for bad in (["--provider", "bard"], ["--permission", "root"], ["--effort", "turbo"]):
        with pytest.raises(SystemExit):
            cli.build_parser().parse_args(["chat", *bad])


def test_the_dashboard_form_comes_from_the_parser():
    from dlnet import cli_schema

    row = next(c for c in cli_schema.commands() if c["name"] == "chat")
    dests = {o["dest"] for o in row["options"]}
    assert {
        "provider",
        "model",
        "session",
        "message",
        "permission",
        "effort",
        "json",
        "list",
    } <= dests
    line = cli_schema.argv("chat", {"provider": "claude", "message": "hi", "json": True})
    assert line[0] == "chat" and "--message=hi" in line and "--json" in line


def test_list_when_there_are_no_chats(ws, capsys):
    assert chat(ws, "--list") == 0
    assert "No chats yet" in capsys.readouterr().out
    assert chat(ws, "--list", "--json") == 0
    assert json.loads(capsys.readouterr().out) == {"sessions": []}


def test_message_prints_the_answer_and_keeps_the_chat(ws, tmp_path, monkeypatch, capsys):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    assert chat(ws, "--message", "Call dlnet_info", "--model", "haiku") == 0
    out, err = capsys.readouterr()
    assert out.strip() == "9.9.9"  # stdout is the answer alone: it can be piped
    s = only_session(ws)
    assert f"session: {s.uid}" in err and "dlnet_info" in err  # progress goes to stderr
    assert (s.provider, s.model, s.permission, s.title) == (
        "claude",
        "haiku",
        "ask",
        "Call dlnet_info",
    )
    assert "--tools" in calls(log)[0]["argv"]  # ask: no tools of the agent's own
    assert chat(ws, "--list") == 0
    listing = capsys.readouterr().out
    assert s.uid in listing and "claude" in listing and "Call dlnet_info" in listing


def test_message_json_is_one_document(ws, tmp_path, monkeypatch, capsys):
    install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    assert chat(ws, "--message", "Call dlnet_info", "--json") == 0
    raw = capsys.readouterr().out
    assert "dlnet_info" in raw and '"status": "done"' in raw  # what qa/scenarios/AGENT-004 checks
    doc = json.loads(raw)
    assert doc["session"] == only_session(ws).uid and doc["status"] == "done"
    assert doc["text"] == "9.9.9" and doc["error"] is None and doc["provider"] == "claude"
    assert [e["type"] for e in doc["events"]][:2] == ["start", "usage"]
    assert any(e["type"] == "tool_call" and e["name"] == "dlnet_info" for e in doc["events"])


def test_message_continues_a_session_by_prefix(ws, tmp_path, monkeypatch, capsys):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    assert chat(ws, "--message", "one") == 0
    s = only_session(ws)
    assert chat(ws, "--session", s.uid[:6], "--message", "two", "--permission", "full") == 0
    capsys.readouterr()
    assert len(ChatStore(ws).list()) == 1 and len(ChatStore(ws).messages(s.uid)) == 4
    assert ChatStore(ws).get(s.uid).permission == "full"
    first, second = calls(log)
    assert "--resume" in second["argv"] and "--dangerously-skip-permissions" in second["argv"]
    assert "--session-id" in first["argv"]


def test_failed_turn_exit_code_and_message(ws, tmp_path, monkeypatch, capsys):
    install(tmp_path, monkeypatch, "claude", {"stderr": "boom\n", "code": 1})
    assert chat(ws, "--message", "x") == 1
    out, err = capsys.readouterr()
    assert out == "" and "claude failed (exit 1)" in err
    assert chat(ws, "--message", "x", "--json") == 1
    doc = json.loads(capsys.readouterr().out)
    assert (
        doc["status"] == "error"
        and doc["error"]["kind"] == "failed"
        and "boom" in doc["error"]["message"]
    )


def test_missing_agent_cli(ws, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PATH", str(tmp_path / "nothing"))
    assert chat(ws, "--provider", "codex", "--message", "x") == 1
    assert "'codex' is not on PATH" in capsys.readouterr().err


def test_usage_errors_exit_2(ws, tmp_path, monkeypatch, capsys):
    install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    assert chat(ws, "--message", "x") == 0
    s = only_session(ws)
    capsys.readouterr()
    assert chat(ws, "--session", "ffffff", "--message", "x") == 2
    assert "no chat" in capsys.readouterr().err
    assert chat(ws, "--message", "   ") == 2
    assert chat(ws, "--message", "/model") == 2
    assert "live terminal" in capsys.readouterr().err
    twin = "cd" if s.uid.startswith("ab") else "ab"  # the first chat has a random id
    ids = iter([twin + "0" * 30, twin + "1" * 30])
    monkeypatch.setattr(chat_store.uuid, "uuid4", lambda: uuid.UUID(next(ids)))
    ChatStore(ws).create()
    ChatStore(ws).create()  # two chats that share a prefix: it must not pick one silently
    assert chat(ws, "--session", twin, "--message", "x") == 2
    assert "matches 2 chats" in capsys.readouterr().err
    assert chat(ws, "--session", s.uid, "--message", "x", "--model=--bad") == 2
    assert "bad model" in capsys.readouterr().err


def test_a_busy_chat_is_refused(ws, tmp_path, monkeypatch, capsys):
    install(tmp_path, monkeypatch, "claude", {"sleep": 120})
    store = ChatStore(ws)
    s = store.create()
    turn = runner.start_turn(store, s.uid, "slow")
    assert turn.wait_started(30)
    assert chat(ws, "--session", s.uid, "--message", "again") == 2
    assert "already answering" in capsys.readouterr().err
    turn.cancel()
    assert turn.wait(30)


def test_ctrl_c_cancels_the_turn(ws, tmp_path, monkeypatch, capsys):
    install(tmp_path, monkeypatch, "claude", {"sleep": 120})
    real_wait = runner.Turn.wait
    state = {"raised": False}

    def wait(self, timeout=None):
        if not state["raised"]:
            assert self.wait_started(30)
            state["raised"] = True
            raise KeyboardInterrupt
        return real_wait(self, timeout)

    monkeypatch.setattr(runner.Turn, "wait", wait)
    assert chat(ws, "--message", "slow") == 1
    err = capsys.readouterr().err
    assert "cancelled" in err
    assert ChatStore(ws).read_events(only_session(ws).uid)[0][-1]["status"] == "cancelled"


def test_text_output_shows_tools_and_notices(ws, tmp_path, monkeypatch, capsys):
    store = ChatStore(ws)
    s = store.create(provider="codex")
    install(tmp_path, monkeypatch, "codex", {"fixture": "codex_mcp_turn.jsonl"})
    assert chat(ws, "--session", s.uid, "--message", "x") == 0
    out, err = capsys.readouterr()
    assert out.strip() == "The DLNet version is 9.9.9."
    assert "dlnet_info" in err and "shell" in err
    agy = store.create(provider="agy")
    install(tmp_path, monkeypatch, "agy", {"fixture": "agy_ok.json"})
    assert chat(ws, "--session", agy.uid, "--message", "x") == 0
    assert "register antigravity" in capsys.readouterr().err  # the notice is shown


def test_tool_errors_are_marked(capsys):
    chat_cli.render({"type": "tool_result", "id": "t", "output": "nope", "is_error": True}, None)
    chat_cli.render(
        {"type": "tool_result", "id": "t", "output": "fine\nmore", "is_error": False}, None
    )
    chat_cli.render(
        {"type": "tool_call", "name": "Read", "server": "", "input": {"file_path": "a" * 500}}, None
    )
    chat_cli.render({"type": "usage", "input_tokens": 1}, None)
    chat_cli.render({"type": "error", "message": "bad"}, None)
    err = capsys.readouterr().err
    assert "tool error: nope" in err and "fine" in err and "Read(" in err and "..." in err
    assert "error: bad" in err and "usage" not in err


# ---------------------------------------------------------------------------------- interactive


def feed(monkeypatch, *lines):
    it = iter(lines)

    def fake_input(prompt=""):
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    monkeypatch.setattr("builtins.input", fake_input)


def test_the_interactive_loop(ws, tmp_path, monkeypatch, capsys):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    feed(monkeypatch, "", "hello", "/permission approve_safe", "/model haiku", "/effort high",
         "/session", "/list", "/help", "/bogus-skill do it", "/exit")  # fmt: skip
    assert chat(ws) == 0
    out = capsys.readouterr().out
    assert out.count("9.9.9") == 2  # "hello" and the custom command both reached the agent
    s = only_session(ws)
    assert (s.permission, s.model, s.effort) == ("approve_safe", "haiku", "high")
    assert s.uid in out and "/exit" in out and "ask, approve_safe" in out  # /session, /list, /help
    first, second = calls(log)
    assert "--disallowedTools" in second["argv"] and second["argv"][-1] == "/bogus-skill do it"
    assert "--disallowedTools" not in first["argv"]


def test_loop_commands_that_need_an_argument_or_are_wrong(ws, monkeypatch, capsys):
    feed(monkeypatch, "/permission", "/permission root", "/effort turbo", "/provider bard", "/model --x",
         "/model", "/clear", "/new", "/exit")  # fmt: skip
    assert chat(ws) == 0
    err = capsys.readouterr().err
    assert err.count("dlnet chat:") >= 5 and "live terminal" in err
    assert "ask, approve_safe, accept_edits, full" in err


def test_loop_ends_on_eof_and_new_starts_another_chat(ws, tmp_path, monkeypatch, capsys):
    install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    feed(monkeypatch, "one", "/new", "two")  # then EOF
    assert chat(ws, "--model", "haiku") == 0
    capsys.readouterr()
    sessions = ChatStore(ws).list()
    assert len(sessions) == 2 and {s.model for s in sessions} == {"haiku"}


def test_loop_switches_provider_and_json_lines(ws, tmp_path, monkeypatch, capsys):
    install(tmp_path, monkeypatch, "codex", {"fixture": "codex_mcp_turn.jsonl"})
    feed(monkeypatch, "/provider codex", "hi", "/exit")
    assert chat(ws, "--json") == 0
    lines = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    docs = [d for d in lines if "events" in d]
    assert len(docs) == 1 and docs[0]["provider"] == "codex" and docs[0]["status"] == "done"


def test_loop_survives_a_failed_turn_and_ctrl_c_at_the_prompt(ws, tmp_path, monkeypatch, capsys):
    install(
        tmp_path,
        monkeypatch,
        "claude",
        {"stderr": "boom\n", "code": 1},
        {"fixture": "claude_tool_turn.jsonl"},
    )
    state = iter(["bad", KeyboardInterrupt, "good", "/exit"])

    def fake_input(prompt=""):
        value = next(state)
        if value is KeyboardInterrupt:
            raise KeyboardInterrupt
        return value

    monkeypatch.setattr("builtins.input", fake_input)
    assert chat(ws) == 0
    out, err = capsys.readouterr()
    assert "claude failed" in err and out.count("9.9.9") == 1


def test_loop_can_continue_a_listed_session(ws, tmp_path, monkeypatch, capsys):
    store = ChatStore(ws)
    s = store.create(title="old work", provider="agy")
    store.add_message(s.uid, "user", "earlier question")
    store.add_message(s.uid, "assistant", "earlier answer", provider="agy")
    feed(monkeypatch)
    assert chat(ws, "--session", s.uid) == 0
    out = capsys.readouterr().out
    assert "old work" in out and "earlier answer" in out  # the loop shows where the chat stands
    assert len(store.list()) == 1


def test_a_message_carries_the_matching_dlnet_skill(ws, tmp_path, monkeypatch, capsys):
    """The turn's text starts with the skills that fit the message (dlnet.skills.context_for)."""
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    assert chat(ws, "--message", "I am new to dlnet, how do I use dlnet?") == 0
    argv = calls(log)[0]["argv"]
    sent = " ".join(argv)
    assert "DLNet skill" in sent or "dlnet-quickstart" in sent
    assert sent.rstrip().endswith("how do I use dlnet?")


def test_a_message_without_a_matching_skill_has_no_preamble(ws, tmp_path, monkeypatch, capsys):
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    assert chat(ws, "--message", "zzz qqq") == 0
    sent = " ".join(calls(log)[0]["argv"])
    assert "dlnet-quickstart" not in sent


def test_a_slow_turn_is_followed_until_it_ends(ws, tmp_path, monkeypatch, capsys):
    """The first wait(0.2) comes back unfinished: the loop reads the events and waits again."""
    install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl", "sleep": 0.7})
    assert chat(ws, "--message", "Call dlnet_info") == 0
    assert capsys.readouterr().out.strip() == "9.9.9"


def test_project_option_runs_the_agent_in_the_project_folder(ws, tmp_path, monkeypatch, capsys):
    project = tmp_path / "thesis"
    project.mkdir()
    log = install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    assert chat(ws, "--message", "hello", "--project", str(project)) == 0
    assert calls(log)[0]["cwd"] == str(project.resolve())
    # the DLNet tools still point at the workspace, not at the project
    assert str(ws.resolve()) in "".join(calls(log)[0]["config"])
    assert chat(ws, "--message", "again") == 0  # without --project: the workspace as before
    assert calls(log)[1]["cwd"] == str(ws.resolve())


def test_project_option_must_be_a_folder(ws, tmp_path, monkeypatch, capsys):
    install(tmp_path, monkeypatch, "claude", {"fixture": "claude_tool_turn.jsonl"})
    assert chat(ws, "--message", "x", "--project", str(tmp_path / "missing")) == 2
    assert "project folder not found" in capsys.readouterr().err
    assert cli.build_parser().parse_args(["chat", "--project", "p"]).project == "p"
    assert cli.build_parser().parse_args(["chat"]).project is None
