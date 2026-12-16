"""Continue a chat session on another provider or model, and compact a long one.

The functions work on plain dicts shaped like the sessions of the chat store (`ChatSession`,
`ChatMessage`: only the fields used here), so they do not depend on how the store keeps them.

- `build_handoff_context`: the text that opens the new session: the session's goal, summary and
  pinned files, the last turns, and the DLNet state (workspace, runs, latest leaderboard).
- `fork_session`: what a new session needs to continue on another provider/model, with the
  handoff as its first prompt.
- `compact_session`: a summary of the session (written by a model when a `summarizer` is given,
  composed from the goal and the latest turns otherwise) and the divider message to store.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, TypedDict

from dlnet.chat.usage import PROVIDERS

RECENT_TURNS = 6
_COMPACT_TURNS = 5
_TURN_CHARS = 140
_MAX_RUNS = 10
_TOKEN_FLOOR = 250


class ChatMessage(TypedDict, total=False):
    role: str  # user | assistant | compaction
    content: str
    attachments: list[Any]  # paths (str) or {"rel_path": str, ...}


class ChatSession(TypedDict, total=False):
    uid: str
    title: str
    provider: str
    model: str
    goal: str
    summary: str
    pinned_files: list[str]
    open_tasks: list[str]
    compaction_count: int
    messages: list[ChatMessage]


class LeaderboardSummary(TypedDict):
    run: str
    task: str
    metric: str
    beats_reference: bool | None
    top: list[str]
    top1_score: float | None


class WorkspaceState(TypedDict):
    workspace: str
    runs: list[str]
    leaderboard: LeaderboardSummary | None


class ForkSpec(TypedDict):
    provider: str
    model: str
    title: str
    goal: str
    pinned_files: list[str]
    parent_uid: str
    first_prompt: str


class CompactResult(TypedDict):
    summary: str
    divider: ChatMessage
    compaction_count: int
    open_tasks: list[str]
    pinned_files: list[str]


_GOAL_CHARS = 300


def session_from_store(
    meta: Mapping[str, Any],
    messages: Iterable[Mapping[str, Any]],
    extras: Mapping[str, Any] | None = None,
) -> ChatSession:
    """A `ChatSession` from the chat store: `meta` is `Session.to_dict()` (meta.json), `messages`
    the records of `messages.jsonl`. The store keeps no goal, summary, pinned files, open tasks or
    compaction count; pass them in `extras` when the caller has them. Without a `goal` the first
    user message (cut to 300 characters) stands in for it."""
    extra = dict(extras or {})
    msgs: list[ChatMessage] = []
    for m in messages:
        atts = m.get("attachments")
        msgs.append(
            {
                "role": str(m.get("role") or ""),
                "content": str(m.get("content") or ""),
                "attachments": list(atts) if isinstance(atts, list) else [],
            }
        )
    first_user = next((m["content"] for m in msgs if m["role"] == "user" and m["content"]), "")
    goal = extra.get("goal")
    return {
        "uid": str(meta.get("uid") or ""),
        "title": str(meta.get("title") or ""),
        "provider": str(meta.get("provider") or ""),
        "model": str(meta.get("model") or ""),
        "goal": goal if isinstance(goal, str) else first_user[:_GOAL_CHARS],
        "summary": str(extra.get("summary") or ""),
        "pinned_files": [str(f) for f in extra.get("pinned_files") or []],
        "open_tasks": [str(t) for t in extra.get("open_tasks") or []],
        "compaction_count": int(extra.get("compaction_count") or 0),
        "messages": msgs,
    }


def _leaderboard(run: Path) -> LeaderboardSummary | None:
    try:
        board = json.loads((run / "leaderboard.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(board, dict):
        return None
    top_k = board.get("top_k")
    rows = (
        [r for r in top_k if isinstance(r, dict) and r.get("name")]
        if isinstance(top_k, list)
        else []
    )
    verdict = board.get("verdict")
    beats = verdict.get("beats_reference") if isinstance(verdict, dict) else None
    score = rows[0].get("val_mean") if rows else None
    return {
        "run": run.name,
        "task": str(board.get("task") or ""),
        "metric": str(board.get("metric") or ""),
        "beats_reference": beats if isinstance(beats, bool) else None,
        "top": [str(r["name"]) for r in rows[:3]],
        "top1_score": float(score) if isinstance(score, (int, float)) else None,
    }


def workspace_state(workspace: Path) -> WorkspaceState:
    """Run names (newest first) and the summary of the newest readable leaderboard."""
    runs_dir = Path(workspace) / "runs"
    runs = sorted(
        (d for d in runs_dir.iterdir() if d.is_dir()) if runs_dir.is_dir() else [],
        key=lambda d: (-d.stat().st_mtime, d.name),
    )
    board: LeaderboardSummary | None = None
    for run in runs:
        board = _leaderboard(run)
        if board is not None:
            break
    return {
        "workspace": str(workspace),
        "runs": [r.name for r in runs[:_MAX_RUNS]],
        "leaderboard": board,
    }


def render_state(state: WorkspaceState) -> str:
    """The DLNet state as handoff lines."""
    lines = [f"- Workspace: `{state['workspace']}`"]
    if state["runs"]:
        lines.append("- Runs: " + ", ".join(f"`{r}`" for r in state["runs"]))
    board = state["leaderboard"]
    if board is not None:
        head = ", ".join(
            p for p in (board["task"], f"metric {board['metric']}" if board["metric"] else "") if p
        )
        top = [
            f"{name} ({board['top1_score']:.4f})"
            if i == 0 and board["top1_score"] is not None
            else name
            for i, name in enumerate(board["top"])
        ]
        line = f"- Latest leaderboard ({board['run']}): {head}; top: {', '.join(top) or '-'}"
        if board["beats_reference"] is not None:
            line += "; beats the reference: " + ("yes" if board["beats_reference"] else "no")
        lines.append(line)
    return "\n".join(lines)


def active_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    """The messages after the latest compaction divider (those still in the agent's context)."""
    last = -1
    for i, m in enumerate(messages):
        if m.get("role") == "compaction":
            last = i
    return messages[last + 1 :]


def estimate_context_tokens(session: ChatSession) -> int:
    """About 4 characters per token over the summary, the goal and the active messages."""
    chars = len(session.get("summary") or "") + len(session.get("goal") or "")
    chars += sum(
        len(m.get("content") or "") for m in active_messages(session.get("messages") or [])
    )
    return max(_TOKEN_FLOOR, chars // 4)


def _attachments(message: ChatMessage) -> str:
    names: list[str] = []
    for a in message.get("attachments") or []:
        name = a.get("rel_path") if isinstance(a, dict) else a
        if isinstance(name, str) and name:
            names.append(f"@{name}")
    return f" [Attachments: {' '.join(names)}]" if names else ""


def build_handoff_context(session: ChatSession, workspace: Path | None = None) -> str:
    """The first prompt of a session that continues `session` (on any provider or model)."""
    who = f"`{session.get('provider', '')}`"
    if session.get("model"):
        who += f" ({session['model']})"
    lines = [
        f"# DLNet session handoff - {session.get('title', '')}",
        f"- Previous agent: {who}",
    ]
    if workspace is not None:
        lines.append(render_state(workspace_state(workspace)))
    if session.get("summary"):
        lines.append(f"\n## Summary so far\n{session['summary']}")
    if session.get("pinned_files"):
        lines.append("\n## Pinned files\n" + ", ".join(f"`{f}`" for f in session["pinned_files"]))
    if session.get("goal"):
        lines.append(f"\n## Goal\n{session['goal']}")
    turns = [
        m for m in active_messages(session.get("messages") or []) if m.get("role") != "compaction"
    ]
    if turns[-RECENT_TURNS:]:
        lines.append("\n## Recent turns")
        for m in turns[-RECENT_TURNS:]:
            lines.append(f"- **{m.get('role', '')}**: {m.get('content', '')}{_attachments(m)}")
    lines.append("\nPlease continue from this state without repeating prior work.")
    return "\n".join(lines)


def fork_session(
    session: ChatSession, provider: str, model: str, workspace: Path | None = None
) -> ForkSpec:
    """What the store needs to create the continuation of `session` on `provider`/`model`."""
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; use one of {', '.join(PROVIDERS)}")
    if not model.strip():
        raise ValueError("a model is required to continue a session")
    title = session.get("title", "")
    suffix = model if provider == session.get("provider") else provider
    return {
        "provider": provider,
        "model": model,
        "title": f"{title} ({suffix})",
        "goal": session.get("goal", ""),
        "pinned_files": list(session.get("pinned_files") or []),
        "parent_uid": session.get("uid", ""),
        "first_prompt": build_handoff_context(session, workspace),
    }


def _local_summary(session: ChatSession) -> str:
    parts: list[str] = []
    if session.get("goal"):
        parts.append(f"Goal: {session['goal']}")
    if session.get("summary"):
        parts.append(f"Earlier: {session['summary']}")
    turns = [
        m for m in active_messages(session.get("messages") or []) if m.get("role") != "compaction"
    ]
    for m in turns[-_COMPACT_TURNS:]:
        parts.append(f"{m.get('role', '')}: {(m.get('content') or '')[:_TURN_CHARS]}")
    return "\n".join(f"- {p}" for p in parts) or "Session compacted."


def compact_session(
    session: ChatSession,
    summary: str | None = None,
    key_decisions: list[str] | None = None,
    open_tasks: list[str] | None = None,
    pinned_files: list[str] | None = None,
    summarizer: Callable[[str], str] | None = None,
) -> CompactResult:
    """Summary and divider for a compaction. Precedence: given `summary`, then `summarizer` (a
    model call; any failure or an empty answer falls back), then a summary composed locally."""
    text = (summary or "").strip()
    if not text and summarizer is not None:
        prompt = "Summarize this DLNet chat session in a few bullet points.\n\n" + (
            build_handoff_context(session)
        )
        try:
            text = summarizer(prompt).strip()
        except Exception:  # noqa: BLE001 - any failure of the model call falls back
            text = ""
    if not text:
        text = _local_summary(session)
    if key_decisions:
        text += "\n\nKey decisions:\n" + "\n".join(f"- {d}" for d in key_decisions)
    return {
        "summary": text,
        "divider": {"role": "compaction", "content": text},
        "compaction_count": int(session.get("compaction_count") or 0) + 1,
        "open_tasks": list(
            open_tasks if open_tasks is not None else session.get("open_tasks") or []
        ),
        "pinned_files": list(
            pinned_files if pinned_files is not None else session.get("pinned_files") or []
        ),
    }
