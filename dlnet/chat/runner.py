"""One chat turn of the user's own `claude`, `codex` or `agy` CLI, in a background thread.

`start_turn()` saves the user's message, starts the CLI headless in the session workspace and returns
at once. The turn reads the CLI's output as it arrives, turns it into normalized events and appends
them to `<workspace>/chats/<uid>/events.jsonl`, which a client reads by offset
(`ChatStore.read_events`). At the end the assistant message is saved and a `done` event closes the
turn. Same ideas as LeafGit's agent runner: one native session per provider with a fallback to a
fresh one, a process group per turn so a cancel stops the helpers too, no stdin so the CLI never
waits for an answer.

Events (all carry `turn` and `ts`):

    start        provider, model, permission, effort
    notice       message                     something worth saying that is not an error
    text         text                        a block of the agent's answer
    tool_call    id, name, server, input     `server` is `dlnet` for DLNet tools, "" for the agent's own
    tool_result  id, output, is_error        `truncated: true` when the output was cut
    usage        input_tokens, cache_read_tokens, output_tokens, context_tokens[, cost_usd]
                 or `rate_limit` (claude: the raw rate_limit_info of the CLI, for the usage panel)
    error        kind, message               kind: auth, rate_limit, timeout, missing_cli, failed
    done         status (done|error|cancelled), text, provider, model, native_session, exit_code

Stream formats checked against claude 2.1.337, codex 0.172.0 and agy 1.5.24; the recorded outputs
are in tests/data/chat/.
"""

from __future__ import annotations

import atexit
import contextlib
import json
import os
import re
import signal
import subprocess
import threading
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .. import cli_util
from ..gitops import guard
from . import mcp_wiring, permissions
from .store import EFFORTS, ChatError, ChatNotFound, ChatStore, normalize_provider
from .usage import context_tokens

TIMEOUT = 1800  # seconds one turn may take (a design run behind a tool call is slow)
OUTPUT_LIMIT = 20_000  # characters of one tool result kept in the event log
STDERR_LIMIT = 200_000
# the CLI's own session is gone (claude, codex), or a fresh one is not possible under the chat's id
_OTHER_SESSION = ("No conversation found", "no rollout found", "is already in use")
_RATE_LIMIT = re.compile(
    r"\b429\b|rate[ _-]?limit|too many requests|quota exceeded|resource_exhausted", re.IGNORECASE
)
_AUTH = re.compile(
    r"\b401\b|unauthori[sz]ed|authentication|not logged in|\blog ?in\b|credentials|sign[ -]?in",
    re.IGNORECASE,
)
_INSTALL = {
    "claude": "Install Claude Code and sign in (`claude`), or pick another provider.",
    "codex": "Install the Codex CLI and sign in (`codex login`), or pick another provider.",
    "agy": "Install agy (Google Antigravity CLI) and sign in (`agy`), or pick another provider.",
}
_SIGN_IN = {
    "claude": "Sign in: run `claude` once and use /login.",
    "codex": "Sign in: run `codex login`.",
    "agy": "Sign in: run `agy` once and finish the login.",
}
# Interactive-only commands of the CLIs (seen in claude 2.1.337, codex 0.172.0, agy 1.5.26). A chat
# runs the CLI without a terminal, where they do nothing and the model only answers "not installed".
TERMINAL_COMMANDS = frozenset(
    {
        "/remote-control", "/compact", "/model", "/usage", "/status", "/context", "/effort",
        "/permissions", "/memory", "/skills", "/mcp", "/plan", "/diff", "/clear", "/help",
        "/agents", "/rc", "/review", "/cost", "/approvals",
    }
)  # fmt: skip


class ChatBusy(ChatError):
    """The chat is already answering a message."""


# ------------------------------------------------------------------------------------ helpers


def default_timeout() -> int:
    """`TIMEOUT`, or `$DLNET_CHAT_TIMEOUT` (seconds) when it is a positive number."""
    try:
        value = int(os.environ.get("DLNET_CHAT_TIMEOUT", ""))
    except ValueError:
        return TIMEOUT
    return value if value > 0 else TIMEOUT


def check_message(text: str) -> str:
    """The message to send, trimmed; refuses an empty one and a terminal-only command."""
    text = (text or "").strip()
    if not text:
        raise ChatError("A message cannot be empty.")
    command = text.split(None, 1)[0].lower()
    if command in TERMINAL_COMMANDS:
        raise ChatError(
            f"{command} only works in a live terminal session, not in this chat. "
            "Start the agent CLI in a terminal and type it there."
        )
    return text


def classify(text: str) -> str:
    """`rate_limit`, `auth` or `failed`: what an error message from a CLI is about."""
    if _RATE_LIMIT.search(text):
        return "rate_limit"
    return "auth" if _AUTH.search(text) else "failed"


def hint(kind: str, provider: str) -> str:
    """What the user can do about an error of this kind ('' when nothing specific)."""
    if kind == "auth":
        return _SIGN_IN[provider]
    if kind == "rate_limit":
        return "A usage limit was reached: wait for the window to reset, or pick another model."
    return ""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def _tokens(provider: str, usage: Any, cost: Any = None, last: Any = None) -> dict[str, Any] | None:
    """A normalized `usage` event from the token counts of a CLI, or None when it reported none.

    `last` is the usage of claude's last request: that is what the context holds now, while the
    totals of a turn add up all its requests (`usage.context_tokens`)."""
    if not isinstance(usage, dict):
        return None
    inp = int(usage.get("input_tokens") or 0)
    cache = int(
        usage.get("cache_read_input_tokens")
        or usage.get("cached_input_tokens")
        or usage.get("cache_read_tokens")
        or 0
    )
    out = int(usage.get("output_tokens") or 0)
    context = context_tokens(provider, last or usage)
    if context <= 0 and out <= 0:
        return None
    event: dict[str, Any] = {
        "type": "usage",
        "input_tokens": inp,
        "cache_read_tokens": cache,
        "output_tokens": out,
        "context_tokens": context,
    }
    if isinstance(cost, (int, float)) and not isinstance(cost, bool):
        event["cost_usd"] = cost
    return event


def _flatten(content: Any) -> str:
    """The text of a tool result: a string, or a list of text blocks and strings."""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for part in content if isinstance(content, list) else ():
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(str(part.get("text") or ""))
    return "\n".join(parts)


def _native(value: Any) -> str:
    """A session id from a CLI; one that looks like an option is never used."""
    text = value if isinstance(value, str) else ""
    return "" if text.startswith("-") else text


# ------------------------------------------------------------------------------------ parsers


class Parser(ABC):
    """Turns the output of one CLI into normalized events, line by line."""

    def __init__(self) -> None:
        self.native_id = ""  # the CLI's own session id
        self.model = ""
        self.errors: list[str] = []
        self.failed = False
        self.tool_calls = 0
        self.raw: list[str] = []  # output lines that were not JSON (the tail, for error messages)

    @property
    @abstractmethod
    def reply(self) -> str:
        """The agent's final answer."""

    @abstractmethod
    def feed(self, line: str) -> list[dict[str, Any]]:
        """Events carried by one line of the CLI's stdout."""

    def finish(self) -> list[dict[str, Any]]:
        return []

    def _json(self, line: str) -> dict[str, Any] | None:
        line = line.strip()
        if not line:
            return None
        try:
            obj = json.loads(line)
        except ValueError:
            self.raw = [*self.raw, line][-50:]
            return None
        return obj if isinstance(obj, dict) else None

    def _call(self, call_id: str, name: str, server: str, args: Any) -> dict[str, Any]:
        self.tool_calls += 1
        return {
            "type": "tool_call",
            "id": call_id,
            "name": name,
            "server": server,
            "input": args if isinstance(args, dict) else {},
        }


class ClaudeParser(Parser):
    """`claude -p --output-format stream-json --verbose`."""

    def __init__(self) -> None:
        super().__init__()
        self._chunks: list[str] = []
        self._result = ""
        self._last_usage: Any = None  # of the latest request to the model

    @property
    def reply(self) -> str:
        return self._result or "\n\n".join(self._chunks)

    def feed(self, line: str) -> list[dict[str, Any]]:
        obj = self._json(line)
        kind = obj.get("type") if obj else None
        handler = {
            "system": self._system,
            "assistant": self._assistant,
            "user": self._user,
            "rate_limit_event": self._rate_limit,
            "result": self._final,
        }.get(str(kind))
        return handler(obj) if handler and obj else []

    def _system(self, obj: dict[str, Any]) -> list[dict[str, Any]]:
        if obj.get("subtype") != "init":
            return []
        self.native_id = _native(obj.get("session_id")) or self.native_id
        self.model = str(obj.get("model") or "")
        servers = obj.get("mcp_servers")
        for server in servers if isinstance(servers, list) else ():
            if (
                isinstance(server, dict)
                and server.get("name") == mcp_wiring.SERVER
                and server.get("status") != "connected"
            ):
                return [
                    {
                        "type": "notice",
                        "message": f"The DLNet MCP server did not start (status "
                        f"{server.get('status')}): DLNet's tools are not available in this turn.",
                    }
                ]
        return []

    def _assistant(self, obj: dict[str, Any]) -> list[dict[str, Any]]:
        message = obj.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(message, dict) and isinstance(message.get("usage"), dict):
            self._last_usage = message["usage"]
        events: list[dict[str, Any]] = []
        for block in content if isinstance(content, list) else ():
            if not isinstance(block, dict):
                continue
            if block.get("type") == "text" and str(block.get("text") or "").strip():
                text = str(block["text"]).strip()
                self._chunks.append(text)
                events.append({"type": "text", "text": text})
            elif block.get("type") == "tool_use":
                full = str(block.get("name") or "")
                prefix = f"mcp__{mcp_wiring.SERVER}__"
                is_dlnet = full.startswith(prefix)
                name = full[len(prefix) :] if is_dlnet else full
                events.append(
                    self._call(
                        str(block.get("id") or ""),
                        name,
                        mcp_wiring.SERVER if is_dlnet else "",
                        block.get("input"),
                    )
                )
        return events

    def _user(self, obj: dict[str, Any]) -> list[dict[str, Any]]:
        message = obj.get("message")
        content = message.get("content") if isinstance(message, dict) else None
        return [
            {
                "type": "tool_result",
                "id": str(block.get("tool_use_id") or ""),
                "output": _flatten(block.get("content")),
                "is_error": bool(block.get("is_error")),
            }
            for block in (content if isinstance(content, list) else ())
            if isinstance(block, dict) and block.get("type") == "tool_result"
        ]

    def _rate_limit(self, obj: dict[str, Any]) -> list[dict[str, Any]]:
        if not isinstance(obj.get("rate_limit_info"), dict):
            return []
        return [{"type": "usage", "rate_limit": obj}]

    def _final(self, obj: dict[str, Any]) -> list[dict[str, Any]]:
        text = obj.get("result")
        if isinstance(text, str):
            self._result = text.strip()
        if obj.get("is_error") or str(obj.get("subtype", "")).startswith("error"):
            self.failed = True
            self.errors.append(self._result or str(obj.get("subtype") or "error"))
        found = _tokens("claude", obj.get("usage"), obj.get("total_cost_usd"), self._last_usage)
        return [found] if found else []


class CodexParser(Parser):
    """`codex exec --json` (JSONL of thread, turn and item events)."""

    def __init__(self) -> None:
        super().__init__()
        self._messages: list[str] = []
        self._seen: set[str] = set()

    @property
    def reply(self) -> str:
        return self._messages[-1] if self._messages else ""

    def feed(self, line: str) -> list[dict[str, Any]]:
        obj = self._json(line)
        kind = obj.get("type") if obj else None
        if kind == "thread.started" and obj:
            self.native_id = _native(obj.get("thread_id")) or self.native_id
        elif kind in ("item.started", "item.completed") and obj:
            item = obj.get("item")
            if isinstance(item, dict):
                return self._item(item, completed=kind == "item.completed")
        elif kind == "turn.completed" and obj:
            found = _tokens("codex", obj.get("usage"))
            return [found] if found else []
        elif kind == "turn.failed" and obj:
            self.failed = True
            error = obj.get("error")
            message = error.get("message") if isinstance(error, dict) else None
            self.errors.append(str(message or "turn failed"))
        elif kind == "error" and obj:
            self.errors.append(str(obj.get("message") or "error"))
        return []

    def _item(self, item: dict[str, Any], *, completed: bool) -> list[dict[str, Any]]:
        kind, item_id = item.get("type"), str(item.get("id") or "")
        events: list[dict[str, Any]] = []
        if kind == "agent_message" and completed:
            text = str(item.get("text") or "").strip()
            if text:
                self._messages.append(text)
                events.append({"type": "text", "text": text})
            return events
        if kind == "error":
            return [{"type": "notice", "message": str(item.get("message") or "error")}]
        calls = {"mcp_tool_call", "command_execution", "web_search", "file_change"}
        if kind not in calls or (kind == "file_change" and not completed):
            return events
        if item_id not in self._seen:
            self._seen.add(item_id)
            events.append(self._start(kind, item_id, item))
        if completed:
            events.append(self._finish_item(kind, item_id, item))
        return events

    def _start(self, kind: Any, item_id: str, item: dict[str, Any]) -> dict[str, Any]:
        if kind == "mcp_tool_call":
            return self._call(
                item_id,
                str(item.get("tool") or ""),
                str(item.get("server") or ""),
                item.get("arguments"),
            )
        if kind == "command_execution":
            return self._call(item_id, "shell", "", {"command": item.get("command")})
        if kind == "web_search":
            return self._call(item_id, "web_search", "", {"query": item.get("query")})
        return self._call(item_id, "file_change", "", {"changes": item.get("changes")})

    def _finish_item(self, kind: Any, item_id: str, item: dict[str, Any]) -> dict[str, Any]:
        output, bad = "", item.get("status") == "failed"
        if kind == "mcp_tool_call":
            result, error = item.get("result"), item.get("error")
            output = _flatten(result.get("content")) if isinstance(result, dict) else ""
            if isinstance(error, dict):
                output, bad = str(error.get("message") or ""), True
        elif kind == "command_execution":
            output = str(item.get("aggregated_output") or "")
            bad = bad or item.get("exit_code") not in (None, 0)
        elif kind == "file_change":
            changes = item.get("changes")
            output = "\n".join(
                f"{c.get('kind', '')} {c.get('path', '')}".strip()
                for c in (changes if isinstance(changes, list) else ())
                if isinstance(c, dict)
            )
        return {"type": "tool_result", "id": item_id, "output": output, "is_error": bad}


class AgyParser(Parser):
    """`agy -p --output-format json`: one JSON document (or plain text) when the turn ends."""

    def __init__(self) -> None:
        super().__init__()
        self._lines: list[str] = []
        self._reply = ""

    @property
    def reply(self) -> str:
        return self._reply

    def feed(self, line: str) -> list[dict[str, Any]]:
        self._lines.append(line)
        return []

    def finish(self) -> list[dict[str, Any]]:
        text = "".join(self._lines).strip()
        if not text:
            return []
        try:
            data = json.loads(text)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            self._reply = text  # an agy that ignored --output-format
            return [{"type": "text", "text": text}]
        self.native_id = _native(data.get("conversation_id"))
        error = str(data.get("error") or "")
        if error or str(data.get("status", "")).upper() == "ERROR":
            self.failed = True
            self.errors.append(error or "agy reported an error")
            return []
        events: list[dict[str, Any]] = []
        self._reply = str(data.get("response") or "").strip()
        if self._reply:
            events.append({"type": "text", "text": self._reply})
        found = _tokens("agy", data.get("usage"))
        return [*events, found] if found else events


def parser_for(provider: str) -> Parser:
    name = normalize_provider(provider)
    if name == "claude":
        return ClaudeParser()
    return CodexParser() if name == "codex" else AgyParser()


# ------------------------------------------------------------------------------------ argv


def deny_rules(
    root: str = "", folders: tuple[str, ...] = permissions.PROTECTED_FOLDERS
) -> list[str]:
    """claude permission rules that keep its own file tools out of what DLNet's tools already protect
    (`Workspace.write_protected` and `PRIVATE`), in the folder the CLI runs in or below `root`. A
    `Read` rule holds for Grep and Glob too, and a path without a leading `/` holds at any depth:
    `models/**` closed `src/<pkg>/models/` as well (tried with claude 2.1.358, BUG-327)."""
    top = root or "/"
    closed = [f"{top}{folder}/**" for folder in folders]
    closed += [f"{root}**/{name}" for name in permissions.HIDDEN_FILES]
    private = [f"{top}{path}" for path in permissions.PRIVATE_FILES]
    rules = [f"{tool}({path})" for path in [*closed, *private] for tool in ("Edit", "Write")]
    return [*rules, *(f"Read({path})" for path in private)]


def _workspace_rules(workspace: Path) -> list[str]:
    """The same rules for a workspace the CLI does not run in (`--project`, `--exp`): it can still
    name a file there by its full path. In `--settings` (JSON), where a path may hold a space, a
    comma or a bracket; `//` starts an absolute path, `//c/...` a Windows drive."""
    path = re.sub(r"^([A-Za-z]):", r"\1", workspace.as_posix()).lstrip("/")
    path = re.sub(r"([\\()\[\]*?{}!])", r"\\\1", path)
    return ["--settings", json.dumps({"permissions": {"deny": deny_rules(f"//{path}/")}})]


def _pick(model: str | None) -> list[str]:
    return ["--model", model] if model and not model.startswith("-") else []


def _effort(provider: str, effort: str | None) -> list[str]:
    level = (effort or "").strip().lower()
    if level not in EFFORTS:
        return []
    if provider == "codex":
        return ["-c", f'model_reasoning_effort="{level if level != "max" else "xhigh"}"']
    return ["--effort", level]


def _claude_permission(level: str, allowed: list[str], workspace: Path | None) -> list[str]:
    if level == "full":
        return ["--dangerously-skip-permissions"]
    builtin = ["Read", "Grep", "Glob"] if permissions.builtin_reads(level) else []
    if permissions.builtin_edits(level):
        flags = [
            "--tools",
            ",".join([*builtin, "Edit", "Write"]),
            "--permission-mode",
            "acceptEdits",
        ]
    else:
        flags = ["--tools", ",".join(builtin)]
    names = [*builtin, *allowed]
    if names:
        flags += ["--allowedTools", ",".join(names)]
    if builtin:
        if workspace is None:
            flags += ["--disallowedTools", ",".join(deny_rules())]
        else:  # in a project: of the folders of a workspace it has only the results of its runs
            flags += ["--disallowedTools", ",".join(deny_rules(folders=("runs",)))]
            flags += _workspace_rules(workspace)
    return flags


def _codex_permission(level: str, *, resume: bool) -> list[str]:
    if level == "full":
        return ["--dangerously-bypass-approvals-and-sandbox"]
    mode = "workspace-write" if permissions.builtin_edits(level) else "read-only"
    # `codex exec resume` has no --sandbox: the same setting goes through the config
    return ["-c", f'sandbox_mode="{mode}"'] if resume else ["--sandbox", mode]


def _agy_permission(level: str) -> list[str]:
    if level == "full":
        return ["--dangerously-skip-permissions", "--mode", "auto"]
    if permissions.builtin_edits(level):
        return ["--mode", "accept-edits"]
    return ["--sandbox", "--mode", "plan"]


def build_commands(
    provider: str,
    prompt: str,
    *,
    session_uid: str,
    model: str | None,
    permission: str,
    effort: str | None,
    native_id: str,
    wiring: mcp_wiring.Wiring,
    workspace: Path | None = None,
) -> list[list[str]]:
    """The command lines to try in order: the one that continues the CLI's own session, then (when
    that session may be gone) the one that starts a fresh one. A new claude session has the id of the
    chat; when it exists already (its first turn was killed before we read the id) it is continued.
    `workspace` is given when the CLI runs in another folder: its private files stay closed there."""
    provider = normalize_provider(provider)
    level = permissions.normalize(permission)
    pick, eff = _pick(model), _effort(provider, effort)
    if provider == "codex":
        common = ["--skip-git-repo-check", *pick, *eff, *wiring.args, "--json"]
        fresh = ["codex", "exec", *_codex_permission(level, resume=False), *common, "--", prompt]
        if not native_id:
            return [fresh]
        resume = ["codex", "exec", "resume", *_codex_permission(level, resume=True), *common,
                  native_id, "--", prompt]  # fmt: skip
        return [resume, fresh]
    if provider == "agy":
        base = [
            "agy",
            "-p",
            prompt,
            "--output-format",
            "json",
            *_agy_permission(level),
            *pick,
            *eff,
        ]
        return [[*base, "--conversation", native_id] if native_id else base]
    base = ["claude", "-p", "--output-format", "stream-json", "--verbose", *pick, *eff, *wiring.args,
            *_claude_permission(level, wiring.allowed_tools, workspace)]  # fmt: skip
    try:
        sid = ["--session-id", str(uuid.UUID(session_uid))]  # the chat uid is a UUID without dashes
    except ValueError:
        sid = []
    fresh = [*base, *sid, "--", prompt]
    if native_id:
        return [[*base, "--resume", native_id, "--", prompt], fresh]
    return [fresh, [*base, "--resume", *sid[1:], "--", prompt]] if sid else [fresh]


# ------------------------------------------------------------------------------------ the turn

_ACTIVE: dict[str, Turn] = {}
_REGISTRY = threading.Lock()


class _Tail:
    """The last STDERR_LIMIT characters of a stream, read on its own thread so a full pipe never
    stalls the CLI."""

    def __init__(self, stream: Any) -> None:
        self.text = ""
        self._thread = threading.Thread(target=self._read, args=(stream,), daemon=True)
        self._thread.start()

    def _read(self, stream: Any) -> None:
        for chunk in iter(lambda: stream.read(65536), ""):
            self.text = (self.text + chunk)[-STDERR_LIMIT:]

    def join(self) -> str:
        self._thread.join()
        return self.text.strip()


class _Outcome:
    def __init__(self) -> None:
        self.status = "done"
        self.kind = ""
        self.message = ""
        self.code: int | None = None
        self.text = ""
        self.native = ""
        self.model = ""

    def fail(self, kind: str, message: str) -> None:
        self.status, self.kind, self.message = "error", kind, message


class Turn:
    """One message and the agent's answer to it. Use `start_turn()`, not the constructor."""

    def __init__(
        self,
        store: ChatStore,
        uid: str,
        text: str,
        *,
        provider: str,
        model: str,
        permission: str,
        effort: str,
        preamble: str,
        attachments: list[str],
        timeout: int,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.id = uuid.uuid4().hex[:12]
        self.uid = uid
        self.status = "running"  # then done, error or cancelled
        self.events_from = 0  # offset of the events log where this turn's events begin
        self._store, self._text = store, text
        self._provider, self._model = provider, model
        self._permission, self._effort = permission, effort
        self._preamble, self._attachments = preamble, attachments
        self._timeout = timeout
        self._cwd = cwd  # the agent's folder: a project, or None for the workspace
        self._extra_env = dict(env or {})  # for example the experiment an agent is pinned to
        self._cancel, self._expired = threading.Event(), threading.Event()
        self._started, self._finished = threading.Event(), threading.Event()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None

    # -- control

    def wait(self, timeout: float | None = None) -> bool:
        """Block until the turn is over; False when `timeout` seconds passed first."""
        return self._finished.wait(timeout)

    def wait_started(self, timeout: float | None = None) -> bool:
        """Block until the CLI process exists (or the turn ended without one)."""
        return self._started.wait(timeout)

    def cancel(self) -> None:
        """Stop the turn: the CLI's whole process group is killed."""
        self._cancel.set()
        self._kill()

    def _kill(self) -> None:
        """Kill the process group, also when only a helper of the CLI is left in it. `_proc` is set
        until `_reap` has collected the CLI, and only then may its id go to another process: never
        poll or wait for it anywhere else."""
        with self._lock:
            if self._proc is None:
                return
            if hasattr(os, "killpg"):
                with contextlib.suppress(OSError):
                    os.killpg(self._proc.pid, signal.SIGKILL)
            else:  # pragma: no cover - Windows has no process groups
                self._proc.kill()

    def _reap(self, proc: subprocess.Popen[str]) -> int:
        """Wait for the CLI and collect it, in one step with respect to `_kill`."""
        while True:
            with self._lock:
                code = proc.poll()
                if code is not None:
                    self._proc = None
                    return code
            time.sleep(0.02)

    def _expire(self) -> None:
        self._expired.set()
        self._kill()

    # -- events

    def _emit(self, event: dict[str, Any]) -> None:
        event = {**event, "turn": self.id, "ts": _now()}
        output = event.get("output")
        if isinstance(output, str) and len(output) > OUTPUT_LIMIT:
            event["output"] = output[:OUTPUT_LIMIT] + "\n[cut]"
            event["truncated"] = True
        self._store.append_event(self.uid, event)

    def begin(self) -> None:
        """Record the message and the start of the turn (called before the thread runs)."""
        self._store.add_message(self.uid, "user", self._text, attachments=self._attachments or None)
        self.events_from = self._store.read_events(self.uid, 2**62)[1]
        self._emit(
            {
                "type": "start",
                "provider": self._provider,
                "model": self._model,
                "permission": self._permission,
                "effort": self._effort,
            }
        )
        _ACTIVE[self.uid] = self

    def start(self) -> None:
        threading.Thread(target=self.run, name=f"chat-{self.id}", daemon=True).start()

    # -- the turn itself

    def _prompt(self) -> str:
        text = f"{self._preamble}\n\n{self._text}" if self._preamble else self._text
        if self._attachments:
            files = "\n".join(f"- {self._store.path(self.uid, rel)}" for rel in self._attachments)
            text += f"\n\nAttached files:\n{files}"
        return text

    def _env(self, wiring: mcp_wiring.Wiring) -> dict[str, str]:
        env = {k: str(v) for k, v in cli_util.child_env().items()}
        env.pop("DLNET_TOKEN", None)  # the CLI has no business with the server's token
        env.update(self._extra_env)
        env[guard.AGENT_ENV] = "1"  # gitops refuses writes on main in this process (protect_main)
        env[guard.LEVEL_ENV] = permissions.normalize(self._permission)  # `exp merge` needs `full`
        env.update(wiring.env)
        return env

    def _attempt(
        self, argv: list[str], parser: Parser, env: dict[str, str], cwd: Path
    ) -> tuple[int, str]:
        kwargs: dict[str, Any] = {"start_new_session": True} if os.name == "posix" else {}
        with subprocess.Popen(
            argv, cwd=str(cwd), env=env, encoding="utf-8", errors="replace",
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **kwargs,
        ) as proc:  # fmt: skip
            with self._lock:
                self._proc = proc
            self._started.set()
            if self._cancel.is_set():  # cancelled while the process was starting
                self._kill()
            tail = _Tail(proc.stderr)
            timer = threading.Timer(self._timeout, self._expire)
            timer.daemon = True
            timer.start()
            try:
                for line in proc.stdout or ():
                    for event in parser.feed(line):
                        self._emit(event)
                for event in parser.finish():
                    self._emit(event)
            except Exception:
                self._kill()  # the lines below wait for the process: it must be gone
                raise
            finally:
                stderr = tail.join()  # a helper may still hold it: until here a cancel reaches it
                code = self._reap(proc)
                timer.cancel()
        return code, stderr

    def _execute(self, out: _Outcome) -> None:
        store, name = self._store, self._provider
        workspace = store.root.parent
        cwd = self._cwd or workspace
        wiring = mcp_wiring.prepare(name, workspace, self._permission)
        try:
            if wiring.note:
                self._emit({"type": "notice", "message": wiring.note})
            commands = build_commands(
                name, self._prompt(), session_uid=self.uid, model=self._model,
                permission=self._permission, effort=self._effort,
                native_id=store.native_session(self.uid, name), wiring=wiring,
                workspace=workspace if cwd != workspace else None,
            )  # fmt: skip
            env = self._env(wiring)
            if self._cancel.is_set():  # cancelled before the process started
                out.status = "cancelled"
                return
            attempts = iter(commands)
            argv = next(attempts)
            while True:
                parser = parser_for(name)
                try:
                    code, stderr = self._attempt(argv, parser, env, cwd)
                except FileNotFoundError:
                    out.fail("missing_cli", f"'{argv[0]}' is not on PATH. {_INSTALL[name]}")
                    return
                except OSError as exc:
                    out.fail("failed", f"Could not start '{argv[0]}': {exc}")
                    return
                seen = "\n".join([stderr, *parser.errors, *parser.raw])
                following = next(attempts, None)
                if following is None or code == 0 or not any(m in seen for m in _OTHER_SESSION):
                    break
                argv = following  # the native session is gone: start a fresh one
            out.code = code
            self._judge(out, parser, code, stderr)
        finally:
            wiring.cleanup()

    def _judge(self, out: _Outcome, parser: Parser, code: int, stderr: str) -> None:
        name = self._provider
        out.model = parser.model or self._model
        out.native = parser.native_id  # also of a turn that was stopped: the next one continues it
        if self._cancel.is_set():
            out.status = "cancelled"
        elif self._expired.is_set():
            out.fail("timeout", f"'{name}' did not finish within {self._timeout} seconds.")
        elif code != 0 or parser.failed:
            detail = parser.errors[-1] if parser.errors else "\n".join([*parser.raw[-20:], stderr])
            kind = classify(detail)
            message = f"{name} failed (exit {code}): {detail.strip()[-1500:]}"
            out.fail(kind, f"{message} {hint(kind, name)}".strip())
        elif not parser.reply and not parser.tool_calls:
            out.fail("failed", f"{name} returned an empty reply. {stderr[-1500:]}".strip())
        else:
            out.text = parser.reply

    def run(self) -> None:
        """The body of the turn thread; also callable directly (it blocks until the turn is over)."""
        out = _Outcome()
        try:
            self._execute(out)
        except Exception as exc:  # noqa: BLE001 - a bug must not leave the chat busy forever
            self._kill()
            out.fail("failed", f"{type(exc).__name__}: {exc}")
        try:
            self._close(out)
        finally:
            self._started.set()
            self._finished.set()

    def _close(self, out: _Outcome) -> None:
        deleted = (ChatNotFound, FileNotFoundError)  # the chat, while it was answering
        try:
            with contextlib.suppress(*deleted):
                self._save(out)
        finally:  # whatever happened, the chat is free again
            self.status = out.status
            with _REGISTRY:
                if _ACTIVE.get(self.uid) is self:
                    del _ACTIVE[self.uid]
        with contextlib.suppress(*deleted):
            self._emit(
                {
                    "type": "done",
                    "status": out.status,
                    "text": out.text,
                    "provider": self._provider,
                    "model": out.model,
                    "native_session": out.native,
                    "exit_code": out.code,
                }
            )

    def _save(self, out: _Outcome) -> None:
        store = self._store
        if out.status == "done" and out.text:
            store.add_message(
                self.uid,
                "assistant",
                out.text,
                provider=self._provider,
                model=out.model,
                turn=self.id,
            )
        if out.native:
            store.set_native_session(self.uid, self._provider, out.native)
        if out.status == "error":
            self._emit({"type": "error", "kind": out.kind, "message": out.message})


def start_turn(
    store: ChatStore,
    uid: str,
    text: str,
    *,
    provider: str | None = None,
    model: str | None = None,
    permission: str | None = None,
    effort: str | None = None,
    attachments: list[str] | tuple[str, ...] = (),
    preamble: str = "",
    timeout: int | None = None,
    cwd: Path | str | None = None,
    env: dict[str, str] | None = None,
) -> Turn:
    """Send `text` to the chat's agent and return at once; read the answer with
    `store.read_events(uid, turn.events_from)`.

    `provider`, `model`, `permission` and `effort`, when given, are saved in the session first.
    `preamble` (skills, a handoff summary) goes to the agent before the text and is not stored as
    part of the message. `attachments` are paths returned by `ChatStore.save_attachment`.
    `cwd`, when given, is the folder the agent CLI runs in (a research project, so it reads that
    project's `AGENTS.md`); DLNet's tools still work on the workspace. It must be an existing folder.
    With `protect_main` on (the default), a project checked out on `main` only allows the `ask` level:
    a write level raises `ChatError` (work in an experiment worktree). `env` adds variables to the
    agent's environment (`dlnet.exp.agent_env`).
    Raises `ChatError` for an empty or terminal-only message or a bad attachment, `ChatNotFound` for
    an unknown chat and `ChatBusy` when the chat is already answering.
    """
    text = check_message(text)
    stored = store.get(uid)
    folder = Path(cwd).expanduser().resolve() if cwd is not None else None
    if folder is not None and not folder.is_dir():
        raise ChatError(f"project folder not found: {folder}")
    level = permissions.normalize(permission if permission is not None else stored.permission)
    reason = guard.protected_reason(folder) if folder is not None and level != "ask" else None
    if reason:
        raise ChatError(
            f"{reason}, so an agent may only read there (permission {level!r} refused). Start an "
            "experiment worktree (`dlnet exp start`, then `dlnet chat --exp E001`), use "
            "--permission ask, or turn protect_main off in dlnet.project.yaml"
        )
    for rel in attachments:
        store.attachment_path(uid, rel)
    chosen = {"provider": provider, "model": model, "permission": permission, "effort": effort}
    with _REGISTRY:
        if uid in _ACTIVE:
            raise ChatBusy("This chat is already answering a message.")
        session = store.update(uid, **{k: v for k, v in chosen.items() if v is not None})
        turn = Turn(
            store, uid, text,
            provider=session.provider, model=session.model, permission=session.permission,
            effort=session.effort, preamble=preamble, attachments=list(attachments),
            timeout=timeout or default_timeout(), cwd=folder, env=env,
        )  # fmt: skip
        turn.begin()
    turn.start()
    return turn


def active_turn(uid: str) -> Turn | None:
    """The turn that is running in this chat, if any."""
    with _REGISTRY:
        return _ACTIVE.get(uid)


def cancel_turn(uid: str) -> bool:
    """Stop the chat's running turn; False when none is running."""
    turn = active_turn(uid)
    if turn is None:
        return False
    turn.cancel()
    return True


def cancel_all() -> None:
    """Stop every running turn (the server is shutting down: no CLI is left behind)."""
    with _REGISTRY:
        turns = list(_ACTIVE.values())
    for turn in turns:
        turn.cancel()


atexit.register(cancel_all)
