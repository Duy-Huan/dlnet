"""Chat sessions on disk (dlnet/chat/store.py): <workspace>/chats/<uid>/{meta.json, messages.jsonl,
events.jsonl, attachments/}. Plain files, no database."""

from __future__ import annotations

import json
import os
import re
import stat

import pytest

from dlnet.chat import store as chat_store
from dlnet.chat.store import ChatError, ChatNotFound, ChatStore


@pytest.fixture
def cs(tmp_path):
    return ChatStore(tmp_path / "ws")


def test_create_writes_the_session_folder(cs, tmp_path):
    s = cs.create(provider="codex", model="gpt-x", permission="approve_safe", effort="high")
    assert re.fullmatch(r"[0-9a-f]{32}", s.uid)
    folder = tmp_path / "ws" / "chats" / s.uid
    assert (folder / "meta.json").is_file()
    assert (folder / "attachments").is_dir()
    meta = json.loads((folder / "meta.json").read_text())
    assert meta["uid"] == s.uid and meta["provider"] == "codex" and meta["model"] == "gpt-x"
    assert meta["permission"] == "approve_safe" and meta["effort"] == "high"
    assert meta["title"] == "New chat" and meta["pinned"] is False and meta["native"] == {}
    assert stat.S_IMODE(os.stat(folder / "meta.json").st_mode) == 0o600
    assert cs.get(s.uid).to_dict() == s.to_dict()


def test_defaults_and_validation(cs):
    s = cs.create()
    assert (s.provider, s.permission, s.model, s.effort) == ("claude", "ask", "", "")
    assert cs.create(permission="root").permission == "ask"  # unknown level never widens access
    with pytest.raises(ChatError, match="unknown provider"):
        cs.create(provider="gemini")
    with pytest.raises(ChatError, match="effort"):
        cs.create(effort="turbo")
    assert cs.create(provider="antigravity").provider == "agy"  # alias


def test_uid_cannot_leave_the_chats_folder(cs):
    for bad in ("../x", "a/b", "", "x" * 32, "A" * 32, "0" * 31):
        with pytest.raises(ChatNotFound):
            cs.get(bad)
    with pytest.raises(ChatNotFound):
        cs.get("0" * 32)  # well formed but absent


def test_list_orders_pinned_first_then_latest(cs, monkeypatch):
    ticks = iter(f"2026-01-01T00:00:{i:02d}.000000+00:00" for i in range(60))
    monkeypatch.setattr(chat_store, "_now", lambda: next(ticks))
    a, b = cs.create(title="a"), cs.create(title="b")
    cs.create(title="c")
    assert [s.title for s in cs.list()] == ["c", "b", "a"]
    cs.pin(a.uid, True)
    assert [s.title for s in cs.list()] == ["a", "c", "b"]
    cs.rename(b.uid, "  renamed  ")  # touching a session moves it up
    assert [s.title for s in cs.list()] == ["a", "renamed", "c"]
    cs.pin(a.uid, False)
    assert cs.get(a.uid).pinned is False
    assert cs.list(limit=1)[0].title == "a"


def test_list_skips_foreign_and_broken_folders(cs, tmp_path):
    good = cs.create(title="ok")
    root = tmp_path / "ws" / "chats"
    (root / "notes.txt").write_text("x")
    (root / "not-a-uid").mkdir()
    broken = root / ("b" * 32)
    broken.mkdir()
    (broken / "meta.json").write_text("{not json")
    empty = root / ("c" * 32)
    empty.mkdir()
    assert [s.uid for s in cs.list()] == [good.uid]
    with pytest.raises(ChatNotFound):
        cs.get("b" * 32)
    assert ChatStore(tmp_path / "other").list() == []  # no chats folder yet


def test_rename_validates_and_stops_the_auto_title(cs):
    s = cs.create()
    with pytest.raises(ChatError, match="title"):
        cs.rename(s.uid, "   ")
    assert cs.rename(s.uid, "x" * 200).title == "x" * 120
    cs.add_message(s.uid, "user", "first question")
    assert cs.get(s.uid).title == "x" * 120  # a title the user chose stays


def test_first_user_message_names_the_chat(cs):
    s = cs.create()
    cs.add_message(s.uid, "user", "  Profile my data\nand design a model " + "z" * 100)
    title = cs.get(s.uid).title
    assert title.startswith("Profile my data and design a model") and len(title) <= 60
    cs.add_message(s.uid, "user", "second")
    assert cs.get(s.uid).title == title
    other = cs.create()
    cs.add_message(other.uid, "assistant", "hello")
    assert cs.get(other.uid).title == "New chat"
    blank = cs.create()
    cs.add_message(blank.uid, "user", "   ")
    assert cs.get(blank.uid).title == "New chat"


def test_update_settings(cs):
    s = cs.create()
    t = cs.update(s.uid, provider="agy", model="m1", permission="full", effort="max")
    assert (t.provider, t.model, t.permission, t.effort) == ("agy", "m1", "full", "max")
    assert cs.update(s.uid, permission="nope").permission == "ask"
    assert cs.update(s.uid, model="").model == ""
    assert cs.update(s.uid).uid == s.uid  # nothing to change
    with pytest.raises(ChatError, match="unknown provider"):
        cs.update(s.uid, provider="bard")
    with pytest.raises(ChatError, match="effort"):
        cs.update(s.uid, effort="x")
    with pytest.raises(ChatError, match="model"):
        cs.update(s.uid, model="--dangerous")  # a model name is never an option for the CLI
    assert cs.update(s.uid, effort="").effort == ""


def test_messages_roundtrip(cs):
    s = cs.create()
    m1 = cs.add_message(s.uid, "user", "hello", attachments=["attachments/a.png"])
    m2 = cs.add_message(s.uid, "assistant", "hi", provider="claude", model="haiku", turn="t1")
    assert m1["id"] == 1 and m2["id"] == 2
    got = cs.messages(s.uid)
    assert [m["role"] for m in got] == ["user", "assistant"]
    assert got[0]["attachments"] == ["attachments/a.png"] and got[0]["content"] == "hello"
    assert got[1]["provider"] == "claude" and got[1]["model"] == "haiku" and got[1]["turn"] == "t1"
    assert cs.messages(s.uid, limit=1)[0]["content"] == "hi"
    with pytest.raises(ChatError, match="role"):
        cs.add_message(s.uid, "system", "x")
    with pytest.raises(ChatNotFound):
        cs.add_message("0" * 32, "user", "x")


def test_messages_skip_a_torn_line(cs, tmp_path):
    s = cs.create()
    cs.add_message(s.uid, "user", "one")
    f = tmp_path / "ws" / "chats" / s.uid / "messages.jsonl"
    with open(f, "a", encoding="utf-8") as fh:
        fh.write("{torn\n[1]\n")
    cs.add_message(s.uid, "user", "two")
    assert [m["content"] for m in cs.messages(s.uid)] == ["one", "two"]
    assert cs.add_message(s.uid, "user", "three")["id"] == 5  # ids follow the lines


def test_last_model_is_the_latest_assistant_answer(cs):
    s = cs.create()
    assert cs.last_model(s.uid) == ("", "")
    cs.add_message(s.uid, "assistant", "a", provider="claude", model="haiku")
    cs.add_message(s.uid, "user", "q")
    assert cs.last_model(s.uid) == ("claude", "haiku")
    cs.add_message(s.uid, "assistant", "b", provider="codex", model="gpt-x")
    assert cs.last_model(s.uid) == ("codex", "gpt-x")


def test_native_ids_are_kept_per_provider(cs):
    s = cs.create()
    assert cs.native_session(s.uid, "claude") == ""
    cs.set_native_session(s.uid, "claude", "11111111-2222-4333-8444-555555555555")
    cs.set_native_session(s.uid, "codex", "thread-1")
    assert cs.native_session(s.uid, "claude").startswith("11111111")
    assert cs.native_session(s.uid, "codex") == "thread-1"
    assert cs.native_session(s.uid, "agy") == ""
    assert cs.get(s.uid).native == {
        "claude": "11111111-2222-4333-8444-555555555555",
        "codex": "thread-1",
    }
    cs.set_native_session(s.uid, "codex", "")  # forgetting an id (a resume that no longer exists)
    assert "codex" not in cs.get(s.uid).native
    with pytest.raises(ChatError, match="unknown provider"):
        cs.set_native_session(s.uid, "bard", "x")


def test_delete_removes_the_folder(cs, tmp_path):
    s = cs.create()
    cs.add_message(s.uid, "user", "x")
    cs.delete(s.uid)
    assert not (tmp_path / "ws" / "chats" / s.uid).exists()
    with pytest.raises(ChatNotFound):
        cs.delete(s.uid)


def test_fork_copies_the_conversation_but_not_the_native_sessions(cs):
    s = cs.create(
        title="base", provider="codex", model="m", permission="accept_edits", effort="low"
    )
    cs.add_message(s.uid, "user", "q")
    cs.add_message(s.uid, "assistant", "a", provider="codex", model="m")
    cs.set_native_session(s.uid, "codex", "thread-1")
    cs.pin(s.uid, True)
    f = cs.fork(s.uid)
    assert f.uid != s.uid and f.title == "base (fork)" and f.forked_from == s.uid
    assert (f.provider, f.model, f.permission, f.effort) == ("codex", "m", "accept_edits", "low")
    assert f.native == {} and f.pinned is False
    assert [m["content"] for m in cs.messages(f.uid)] == ["q", "a"]
    cs.add_message(f.uid, "user", "more")
    assert len(cs.messages(s.uid)) == 2  # the original is untouched
    assert cs.fork(s.uid, title="named").title == "named"
    with pytest.raises(ChatNotFound):
        cs.fork("0" * 32)


def test_fork_up_to_a_message(cs):
    s = cs.create()
    for text in ("q1", "a1", "q2"):
        cs.add_message(s.uid, "user", text)
    f = cs.fork(s.uid, upto=2)
    assert [m["content"] for m in cs.messages(f.uid)] == ["q1", "a1"]


def test_events_are_an_offset_log(cs):
    s = cs.create()
    events, nxt = cs.read_events(s.uid)
    assert events == [] and nxt == 0
    end1 = cs.append_event(s.uid, {"type": "text", "text": "hello \u00e9"})
    end2 = cs.append_event(s.uid, {"type": "done"})
    assert 0 < end1 < end2
    events, nxt = cs.read_events(s.uid, 0)
    assert [e["type"] for e in events] == ["text", "done"] and nxt == end2
    assert events[0]["text"] == "hello \u00e9"
    events, nxt = cs.read_events(s.uid, end1)
    assert [e["type"] for e in events] == ["done"] and nxt == end2
    assert cs.read_events(s.uid, end2) == ([], end2)
    assert cs.read_events(s.uid, 10**9) == ([], end2)  # past the end is clamped
    assert cs.read_events(s.uid, -5)[1] == end2  # negative starts at 0


def test_events_wait_for_the_whole_line(cs, tmp_path):
    s = cs.create()
    f = tmp_path / "ws" / "chats" / s.uid / "events.jsonl"
    end = cs.append_event(s.uid, {"type": "text", "text": "a"})
    with open(f, "ab") as fh:
        fh.write(b'{"type": "text", "te')  # a write in progress
    assert cs.read_events(s.uid, end) == ([], end)
    with open(f, "ab") as fh:
        fh.write(b'xt": "b"}\n{bad json}\n[3]\n')
    events, nxt = cs.read_events(s.uid, end)
    assert [e["text"] for e in events] == ["b"] and nxt == f.stat().st_size


def test_events_chunk_is_bounded(cs, monkeypatch):
    s = cs.create()
    monkeypatch.setattr(chat_store, "EVENT_CHUNK", 200)
    for i in range(10):
        cs.append_event(s.uid, {"type": "text", "text": "x" * 50, "i": i})
    seen, off = [], 0
    for _ in range(20):
        events, off2 = cs.read_events(s.uid, off)
        if not events:
            break
        seen += [e["i"] for e in events]
        off = off2
    assert seen == list(range(10))  # nothing lost, nothing repeated, in several reads


def test_a_line_longer_than_the_chunk_is_still_read(cs, monkeypatch):
    s = cs.create()
    monkeypatch.setattr(chat_store, "EVENT_CHUNK", 64)
    cs.append_event(s.uid, {"type": "text", "text": "y" * 500})
    events, nxt = cs.read_events(s.uid, 0)
    assert len(events) == 1 and events[0]["text"] == "y" * 500 and nxt > 500


def test_clear_events(cs):
    s = cs.create()
    cs.append_event(s.uid, {"type": "done"})
    cs.clear_events(s.uid)
    assert cs.read_events(s.uid) == ([], 0)


def test_attachments_keep_a_safe_name(cs, tmp_path):
    s = cs.create()
    rel = cs.save_attachment(s.uid, "../../evil name?.png", b"\x89PNG")
    assert (
        rel.startswith("attachments/") and ".." not in rel and "/" not in rel[len("attachments/") :]
    )
    folder = tmp_path / "ws" / "chats" / s.uid
    assert (folder / rel).read_bytes() == b"\x89PNG"
    again = cs.save_attachment(s.uid, "../../evil name?.png", b"two")
    assert again != rel and (folder / again).read_bytes() == b"two"  # never overwrites
    assert cs.save_attachment(s.uid, "", b"x").startswith("attachments/file")
    assert cs.attachment_path(s.uid, rel) == folder / rel
    for bad in ("../meta.json", "attachments/../meta.json", "/etc/passwd", "attachments/nope"):
        with pytest.raises(ChatError):
            cs.attachment_path(s.uid, bad)
    with pytest.raises(ChatError, match="too large"):
        cs.save_attachment(s.uid, "big.bin", b"x" * (chat_store.MAX_ATTACHMENT + 1))


def test_meta_write_is_atomic(cs, tmp_path, monkeypatch):
    s = cs.create()
    folder = tmp_path / "ws" / "chats" / s.uid
    cs.rename(s.uid, "after")
    assert sorted(p.name for p in folder.iterdir() if p.name.startswith("meta")) == ["meta.json"]
    assert json.loads((folder / "meta.json").read_text())["title"] == "after"


def test_a_torn_long_line_is_not_returned(cs, tmp_path, monkeypatch):
    s = cs.create()
    monkeypatch.setattr(chat_store, "EVENT_CHUNK", 64)
    f = tmp_path / "ws" / "chats" / s.uid / "events.jsonl"
    f.write_bytes(b'{"type": "text", "text": "' + b"y" * 300)  # no newline yet, longer than a chunk
    assert cs.read_events(s.uid, 0) == ([], 0)


def test_unreadable_message_ids_and_counts(cs, tmp_path):
    s = cs.create()
    assert cs.messages(s.uid) == []  # no messages file yet
    f = tmp_path / "ws" / "chats" / s.uid / "messages.jsonl"
    f.write_text("")
    assert cs.messages(s.uid) == []


def test_meta_that_does_not_match_its_folder_or_has_odd_fields(cs, tmp_path):
    s = cs.create()
    folder = tmp_path / "ws" / "chats" / s.uid
    meta = json.loads((folder / "meta.json").read_text())
    (folder / "meta.json").write_text(json.dumps({**meta, "uid": "not a uid"}))
    with pytest.raises(ChatNotFound):
        cs.get(s.uid)
    (folder / "meta.json").write_text(json.dumps({**meta, "native": ["x"], "future_key": 1}))
    assert cs.get(s.uid).native == {}  # unknown keys are ignored, a bad native map is reset


def test_clear_events_without_a_log_is_fine(cs):
    s = cs.create()
    cs.clear_events(s.uid)
    assert cs.read_events(s.uid) == ([], 0)
