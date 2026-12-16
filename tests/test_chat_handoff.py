"""Handoff to another provider/model and compaction, on plain session dicts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import pytest

from dlnet.chat import handoff


def msg(role: str, content: str, **kw: Any) -> dict[str, Any]:
    return {"role": role, "content": content, **kw}


def session(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "uid": "s-1",
        "title": "Tune the tabular model",
        "provider": "claude",
        "model": "claude-opus-5-5",
        "goal": "Beat the random forest on churn.csv",
        "pinned_files": ["data/churn.csv"],
        "summary": "",
        "compaction_count": 0,
        "messages": [],
    }
    base.update(kw)
    return base


def make_run(ws: Path, name: str, board: dict[str, Any] | None, mtime: int) -> None:
    run = ws / "runs" / name
    run.mkdir(parents=True)
    if board is not None:
        (run / "leaderboard.json").write_text(json.dumps(board), encoding="utf-8")
    os.utime(run, (mtime, mtime))
    if board is not None:
        os.utime(run / "leaderboard.json", (mtime, mtime))


BOARD = {
    "task": "classification",
    "metric": "accuracy",
    "verdict": {"beats_reference": True, "best_reference": "random_forest"},
    "top_k": [
        {"rank": 1, "name": "top1_mlp", "val_mean": 0.91234},
        {"rank": 2, "name": "top2_resnet", "val_mean": 0.9},
        {"rank": 3, "name": "top3_ft", "val_mean": 0.89},
        {"rank": 4, "name": "top4_x", "val_mean": 0.8},
    ],
}


def test_workspace_state_lists_runs_newest_first_and_the_latest_board(tmp_path: Path) -> None:
    make_run(tmp_path, "old", BOARD, 1000)
    make_run(tmp_path, "new", dict(BOARD, metric="f1"), 2000)
    make_run(tmp_path, "unfinished", None, 3000)
    (tmp_path / "runs" / "file.txt").write_text("x", encoding="utf-8")
    state = handoff.workspace_state(tmp_path)
    assert state["workspace"] == str(tmp_path)
    assert state["runs"] == ["unfinished", "new", "old"]
    board = state["leaderboard"]
    assert board is not None and board["run"] == "new" and board["metric"] == "f1"
    assert board["top"] == ["top1_mlp", "top2_resnet", "top3_ft"]
    assert board["top1_score"] == 0.91234
    assert board["beats_reference"] is True
    assert board["task"] == "classification"


def test_workspace_state_empty_or_unreadable(tmp_path: Path) -> None:
    assert handoff.workspace_state(tmp_path) == {
        "workspace": str(tmp_path),
        "runs": [],
        "leaderboard": None,
    }
    make_run(tmp_path, "bad", None, 5)
    (tmp_path / "runs" / "bad" / "leaderboard.json").write_text("{broken", encoding="utf-8")
    make_run(tmp_path, "weird", [1, 2], 6)  # type: ignore[arg-type]
    assert handoff.workspace_state(tmp_path)["leaderboard"] is None


def test_leaderboard_without_optional_fields(tmp_path: Path) -> None:
    make_run(tmp_path, "r", {"top_k": [{"name": "a"}, "x"], "verdict": "no"}, 1)
    board = handoff.workspace_state(tmp_path)["leaderboard"]
    assert board == {
        "run": "r",
        "task": "",
        "metric": "",
        "beats_reference": None,
        "top": ["a"],
        "top1_score": None,
    }
    make_run(tmp_path, "s", {"top_k": "none"}, 9)
    assert handoff.workspace_state(tmp_path)["leaderboard"]["top"] == []  # type: ignore[index]


def test_handoff_context_has_dlnet_state_and_last_six_turns(tmp_path: Path) -> None:
    make_run(tmp_path, "run1", BOARD, 10)
    msgs = [msg("user" if i % 2 == 0 else "assistant", f"turn {i}") for i in range(10)]
    msgs[8]["attachments"] = [{"rel_path": "data/a.png"}, {"name": "x"}, "data/b.csv"]
    s = session(messages=msgs, summary="Earlier we profiled the data.")
    text = handoff.build_handoff_context(s, tmp_path)
    assert text.startswith("# DLNet session handoff - Tune the tabular model")
    assert "`claude` (claude-opus-5-5)" in text
    assert f"Workspace: `{tmp_path}`" in text
    assert "Runs: `run1`" in text
    assert "Latest leaderboard (run1): classification, metric accuracy" in text
    assert "top1_mlp" in text and "0.9123" in text and "beats the reference: yes" in text
    assert "## Summary so far\nEarlier we profiled the data." in text
    assert "## Pinned files\n`data/churn.csv`" in text
    assert "## Goal\nBeat the random forest on churn.csv" in text
    assert "turn 3" not in text and "turn 4" in text and "turn 9" in text
    assert text.count("**user**") + text.count("**assistant**") == 6
    assert "[Attachments: @data/a.png @data/b.csv]" in text
    assert text.rstrip().endswith("Please continue from this state without repeating prior work.")


def test_handoff_context_minimal_and_after_compaction() -> None:
    bare = {"title": "t", "provider": "codex", "messages": []}
    text = handoff.build_handoff_context(bare)
    assert "`codex`" in text and "(" not in text.split("\n")[1]
    assert "## " not in text and "Workspace" not in text
    s = session(
        messages=[msg("user", "old"), msg("compaction", "S"), msg("assistant", "new")],
        summary="",
    )
    out = handoff.build_handoff_context(s)
    assert "old" not in out and "new" in out
    # beats_reference false / unknown
    ws_state: Any = {"workspace": "w", "runs": [], "leaderboard": None}
    assert "Latest leaderboard" not in handoff.render_state(ws_state)
    board = {
        "run": "r",
        "task": "",
        "metric": "m",
        "beats_reference": False,
        "top": [],
        "top1_score": None,
    }
    rendered = handoff.render_state({"workspace": "w", "runs": ["r"], "leaderboard": board})
    assert "beats the reference: no" in rendered and "top: -" in rendered
    board["beats_reference"] = None
    assert "reference" not in handoff.render_state(
        {"workspace": "w", "runs": [], "leaderboard": board}
    )


def test_fork_session_carries_the_handoff_as_first_prompt(tmp_path: Path) -> None:
    s = session(messages=[msg("user", "hello"), msg("assistant", "hi")])
    fork = handoff.fork_session(s, "codex", "gpt-6.2-sol", tmp_path)
    assert fork["provider"] == "codex" and fork["model"] == "gpt-6.2-sol"
    assert fork["title"] == "Tune the tabular model (codex)"
    assert fork["goal"] == s["goal"] and fork["pinned_files"] == ["data/churn.csv"]
    assert fork["parent_uid"] == "s-1"
    assert fork["first_prompt"] == handoff.build_handoff_context(s, tmp_path)
    assert "hello" in fork["first_prompt"]
    # a different model of the same provider is a fork too; the copy does not alias the original
    same = handoff.fork_session(s, "claude", "claude-haiku-5-5")
    assert same["title"] == "Tune the tabular model (claude-haiku-5-5)"
    same["pinned_files"].append("x")
    assert s["pinned_files"] == ["data/churn.csv"]
    with pytest.raises(ValueError, match="unknown provider"):
        handoff.fork_session(s, "gemini", "m")
    with pytest.raises(ValueError, match="model"):
        handoff.fork_session(s, "codex", "  ")
    plain = handoff.fork_session({"title": "T", "provider": "agy"}, "claude", "m")
    assert plain["parent_uid"] == "" and plain["goal"] == "" and plain["pinned_files"] == []


def test_compact_session_synthesizes_a_summary() -> None:
    s = session(
        goal="Beat RF",
        summary="Older summary.",
        compaction_count=1,
        messages=[msg("user", "u" * 300), msg("assistant", "short answer")]
        + [msg("user", f"q{i}") for i in range(6)],
    )
    out = handoff.compact_session(s, key_decisions=["use AdamW"], open_tasks=["train top1"])
    assert out["compaction_count"] == 2
    assert out["divider"] == {"role": "compaction", "content": out["summary"]}
    assert "- Goal: Beat RF" in out["summary"]
    assert "- Earlier: Older summary." in out["summary"]
    assert "- user: q5" in out["summary"] and "- user: q1" in out["summary"]
    assert "q0" not in out["summary"]
    assert "short answer" not in out["summary"]  # only the last five turns
    assert "Key decisions:\n- use AdamW" in out["summary"]
    assert out["open_tasks"] == ["train top1"]
    assert out["pinned_files"] == ["data/churn.csv"]
    long_turn = handoff.compact_session(session(messages=[msg("user", "u" * 300)]))
    assert "u" * 140 in long_turn["summary"] and "u" * 141 not in long_turn["summary"]


def test_compact_session_explicit_summary_and_lists() -> None:
    s = session(open_tasks=["a"], messages=[msg("compaction", "x"), msg("user", "m")])
    out = handoff.compact_session(
        s, summary="  Mine.  ", pinned_files=["data/z.csv"], open_tasks=[], key_decisions=[]
    )
    assert out["summary"] == "Mine."
    assert out["open_tasks"] == [] and out["pinned_files"] == ["data/z.csv"]
    assert out["compaction_count"] == 1
    kept = handoff.compact_session(s, summary="Mine.")
    assert kept["open_tasks"] == ["a"]
    assert handoff.compact_session({"title": "t"})["summary"] == "Session compacted."


def test_compact_session_with_a_model_summarizer() -> None:
    seen: list[str] = []

    def summarizer(prompt: str) -> str:
        seen.append(prompt)
        return "  Model summary.  "

    s = session(messages=[msg("user", "hello")])
    out = handoff.compact_session(s, summarizer=summarizer)
    assert out["summary"] == "Model summary."
    assert "hello" in seen[0] and "Summarize" in seen[0]

    def failing(prompt: str) -> str:
        raise RuntimeError("agent down")

    fallback = handoff.compact_session(s, summarizer=failing)
    assert "- Goal:" in fallback["summary"]
    assert handoff.compact_session(s, summarizer=lambda p: "   ")["summary"].startswith("- Goal:")


def test_active_messages_and_token_estimate() -> None:
    msgs = [msg("user", "a"), msg("compaction", "S"), msg("assistant", "b"), msg("user", "c")]
    assert [m["content"] for m in handoff.active_messages(msgs)] == ["b", "c"]
    assert handoff.active_messages([msg("user", "a")]) == [msg("user", "a")]
    s = session(summary="x" * 1000, goal="", messages=[msg("user", "y" * 1000)])
    assert handoff.estimate_context_tokens(s) == 500
    assert handoff.estimate_context_tokens({"title": "t"}) == 250  # never below the floor


# Shapes written by chat-core's ChatStore (Session.to_dict() and messages.jsonl records).
STORE_META = {
    "uid": "ab12",
    "title": "Churn",
    "provider": "codex",
    "model": "gpt-6.2-sol",
    "permission": "ask",
    "effort": "",
    "pinned": False,
    "native": {"codex": "n-1"},
    "forked_from": "",
    "auto_title": False,
    "created_at": "2026-12-16T00:00:00Z",
    "updated_at": "2026-12-16T00:01:00Z",
}


def test_session_from_store_maps_meta_and_messages() -> None:
    records = [
        {"id": 1, "role": "user", "content": "x" * 400, "attachments": ["a.png"], "ts": "t"},
        {"id": 2, "role": "assistant", "content": "ok", "attachments": None, "provider": "codex"},
    ]
    s = handoff.session_from_store(STORE_META, records)
    assert (s["uid"], s["title"], s["provider"], s["model"]) == (
        "ab12",
        "Churn",
        "codex",
        "gpt-6.2-sol",
    )
    assert s["goal"] == "x" * 300 and s["summary"] == "" and s["compaction_count"] == 0
    assert s["pinned_files"] == [] and s["open_tasks"] == []
    assert s["messages"] == [
        {"role": "user", "content": "x" * 400, "attachments": ["a.png"]},
        {"role": "assistant", "content": "ok", "attachments": []},
    ]
    # the result feeds the handoff functions directly
    assert "x" * 300 in handoff.build_handoff_context(s)
    assert handoff.fork_session(s, "claude", "m")["parent_uid"] == "ab12"


def test_session_from_store_extras_and_empty() -> None:
    extras = {
        "goal": "",
        "summary": "S",
        "pinned_files": ["data/a.csv"],
        "open_tasks": ["t"],
        "compaction_count": 2,
    }
    s = handoff.session_from_store(STORE_META, [{"role": "user", "content": "hi"}], extras)
    assert s["goal"] == "" and s["summary"] == "S" and s["compaction_count"] == 2
    assert s["pinned_files"] == ["data/a.csv"] and s["open_tasks"] == ["t"]
    bare = handoff.session_from_store({}, [])
    assert bare["uid"] == "" and bare["goal"] == "" and bare["messages"] == []
