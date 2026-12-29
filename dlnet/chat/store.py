"""Chat sessions as plain files under `<workspace>/chats/<uid>/`.

    meta.json        title, provider, model, permission, effort, pinned, native session ids (mode 0600)
    messages.jsonl   one line per message: id, role (user|assistant), content, provider, model...
    events.jsonl     what a running turn reports (runner.py); read by offset, like a job log
    attachments/     files the user attached

The folder is write-protected and `meta.json` private for the agent's own DLNet tools
(`service.Workspace`). One `ChatStore` per workspace; every method takes the session uid.
Several processes (the dashboard, `dlnet chat`) may share a workspace: meta.json is replaced
atomically, messages and events are appended one line at a time.
"""

from __future__ import annotations

import builtins
import contextlib
import json
import os
import re
import shutil
import threading
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ..service import own_folder
from . import permissions

PROVIDERS: tuple[str, ...] = ("claude", "codex", "agy")
ALIASES = {"antigravity": "agy"}
EFFORTS: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")
DEFAULT_TITLE = "New chat"
EVENT_CHUNK = 256 * 1024  # bytes of the event log one read returns
MAX_ATTACHMENT = 20 * 1024 * 1024
_UID = re.compile(r"^[0-9a-f]{32}$")
_LOCK = threading.RLock()


class ChatError(Exception):
    """A request the store refuses; the message is shown to the user."""


class ChatNotFound(ChatError):
    """No such session (or attachment)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def normalize_provider(value: Any) -> str:
    """`claude`, `codex` or `agy` (`antigravity` is accepted); anything else is refused."""
    name = value.strip().lower() if isinstance(value, str) else ""
    name = ALIASES.get(name, name)
    if name not in PROVIDERS:
        raise ChatError(f"unknown provider {value!r}: one of {', '.join(PROVIDERS)}")
    return name


def normalize_effort(value: Any) -> str:
    name = value.strip().lower() if isinstance(value, str) else ""
    if name and name not in EFFORTS:
        raise ChatError(f"unknown effort {value!r}: one of {', '.join(EFFORTS)} (or empty)")
    return name


def normalize_model(value: Any) -> str:
    name = value.strip() if isinstance(value, str) else ""
    if name.startswith("-") or len(name) > 200 or any(c.isspace() or c == "\x00" for c in name):
        raise ChatError(f"bad model name {value!r}")  # it is passed to a CLI as `--model NAME`
    return name


@dataclass
class Session:
    uid: str
    title: str = DEFAULT_TITLE
    provider: str = "claude"
    model: str = ""
    permission: str = permissions.DEFAULT
    effort: str = ""
    pinned: bool = False
    native: dict[str, str] = field(default_factory=dict)  # provider -> that CLI's session id
    forked_from: str = ""
    auto_title: bool = True  # the first user message names the chat until the user renames it
    created_at: str = ""
    updated_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _session_from(raw: Any) -> Session:
    if not isinstance(raw, dict) or not _UID.match(str(raw.get("uid", ""))):
        raise ValueError("not a session")
    known = {k: raw[k] for k in Session.__dataclass_fields__ if k in raw}
    session = Session(**known)
    if not isinstance(session.native, dict):
        session.native = {}
    return session


def _clean_name(name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", Path(str(name).replace("\\", "/")).name)
    return base.lstrip(".")[:80] or "file"


class ChatStore:
    def __init__(self, workspace: str | os.PathLike[str]):
        self.root = Path(workspace).expanduser().resolve() / "chats"

    # ------------------------------------------------------------------ paths and meta

    def _dir(self, uid: str) -> Path:
        if not isinstance(uid, str) or not _UID.match(uid):
            raise ChatNotFound(f"no chat {uid!r}")
        return self.root / uid

    def path(self, uid: str, name: str = "") -> Path:
        """The folder of a session, or a file in it; the session must exist."""
        folder = self._dir(uid)
        if not (folder / "meta.json").is_file():
            raise ChatNotFound(f"no chat {uid!r}")
        return folder / name if name else folder

    def _write_meta(self, session: Session) -> None:
        folder = self._dir(session.uid)
        own_folder(self.root)
        (folder / "attachments").mkdir(parents=True, exist_ok=True, mode=0o700)
        tmp = folder / f"meta.json.{os.getpid()}.{threading.get_ident()}.tmp"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(session.to_dict(), fh, indent=2, ensure_ascii=False)
        os.replace(tmp, folder / "meta.json")

    def get(self, uid: str) -> Session:
        folder = self._dir(uid)
        try:
            return _session_from(json.loads((folder / "meta.json").read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            raise ChatNotFound(f"no chat {uid!r}") from exc

    def _change(self, uid: str, **fields: Any) -> Session:
        with _LOCK:
            session = self.get(uid)
            for key, value in fields.items():
                setattr(session, key, value)
            session.updated_at = _now()
            self._write_meta(session)
            return session

    # ------------------------------------------------------------------ sessions

    def create(
        self,
        title: str = "",
        provider: str = "claude",
        model: str = "",
        permission: str = permissions.DEFAULT,
        effort: str = "",
    ) -> Session:
        now = _now()
        session = Session(
            uid=uuid.uuid4().hex,  # claude takes it, with dashes, as its own session id
            title=title.strip()[:120] or DEFAULT_TITLE,
            provider=normalize_provider(provider),
            model=normalize_model(model),
            permission=permissions.normalize(permission),
            effort=normalize_effort(effort),
            auto_title=not title.strip(),
            created_at=now,
            updated_at=now,
        )
        with _LOCK:
            self._write_meta(session)
        return session

    def list(self, limit: int | None = None) -> builtins.list[Session]:
        """Pinned chats first, then the most recently used."""
        found: builtins.list[Session] = []
        for folder in self.root.glob("*") if self.root.is_dir() else ():
            if _UID.match(folder.name):
                with contextlib.suppress(ChatNotFound):
                    found.append(self.get(folder.name))
        found.sort(key=lambda s: s.updated_at, reverse=True)
        found.sort(key=lambda s: not s.pinned)
        return found[:limit] if limit else found

    def rename(self, uid: str, title: str) -> Session:
        title = " ".join(str(title).split())[:120]
        if not title:
            raise ChatError("a chat title cannot be empty")
        return self._change(uid, title=title, auto_title=False)

    def pin(self, uid: str, pinned: bool = True) -> Session:
        return self._change(uid, pinned=bool(pinned))

    def update(self, uid: str, **settings: Any) -> Session:
        """Change `provider`, `model`, `permission` or `effort`; unknown names are ignored. Another
        provider without a model starts with its default one: the model of the old one is not its own."""
        clean: dict[str, Any] = {}
        if "provider" in settings:
            clean["provider"] = normalize_provider(settings["provider"])
            if clean["provider"] != self.get(uid).provider:
                clean["model"] = ""
        if "model" in settings:
            clean["model"] = normalize_model(settings["model"])
        if "permission" in settings:
            clean["permission"] = permissions.normalize(settings["permission"])
        if "effort" in settings:
            clean["effort"] = normalize_effort(settings["effort"])
        return self._change(uid, **clean)

    def delete(self, uid: str) -> None:
        with _LOCK:
            folder = self.path(uid)
            shutil.rmtree(folder)

    def fork(self, uid: str, title: str = "", upto: int | None = None) -> Session:
        """A new chat with the same settings and the first `upto` messages (all by default).

        The agent CLIs' own sessions are not shared: the fork starts a native session of its own.
        """
        with _LOCK:
            src = self.get(uid)
            messages = self.messages(uid)[:upto]
            now = _now()
            new = Session(
                uid=uuid.uuid4().hex,
                title=title.strip()[:120] or f"{src.title} (fork)"[:120],
                provider=src.provider,
                model=src.model,
                permission=src.permission,
                effort=src.effort,
                forked_from=src.uid,
                auto_title=False,
                created_at=now,
                updated_at=now,
            )
            self._write_meta(new)
            for rel in {str(r) for m in messages for r in m.get("attachments") or []}:
                with contextlib.suppress(ChatError):  # already gone from the first chat
                    shutil.copy2(self.attachment_path(uid, rel), self._dir(new.uid) / rel)
            for number, message in enumerate(messages, 1):
                self._append(new.uid, "messages.jsonl", {**message, "id": number})
            return new

    def set_native_session(self, uid: str, provider: str, native_id: str) -> None:
        """Remember the id of this chat's session in one agent CLI ('' forgets it)."""
        provider = normalize_provider(provider)
        with _LOCK:
            native = dict(self.get(uid).native)
            if native_id:
                native[provider] = native_id
            else:
                native.pop(provider, None)
            session = self.get(uid)
            session.native = native
            self._write_meta(session)

    def native_session(self, uid: str, provider: str) -> str:
        return self.get(uid).native.get(normalize_provider(provider), "")

    # ------------------------------------------------------------------ messages

    def _append(self, uid: str, name: str, record: dict[str, Any]) -> int:
        line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
        with _LOCK:
            fd = os.open(self._dir(uid) / name, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
            try:
                os.write(fd, line)
                return os.fstat(fd).st_size
            finally:
                os.close(fd)

    def messages(self, uid: str, limit: int | None = None) -> builtins.list[dict[str, Any]]:
        f = self.path(uid, "messages.jsonl")
        out: builtins.list[dict[str, Any]] = []
        if f.is_file():
            # not splitlines(): a message may hold U+2028 and other characters it takes for a line end
            for line in f.read_text(encoding="utf-8", errors="replace").split("\n"):
                with contextlib.suppress(ValueError):
                    record = json.loads(line)
                    if isinstance(record, dict):
                        out.append(record)
        return out[-limit:] if limit else out

    def add_message(
        self,
        uid: str,
        role: str,
        content: str,
        *,
        provider: str = "",
        model: str = "",
        turn: str = "",
        attachments: builtins.list[str] | None = None,
    ) -> dict[str, Any]:
        if role not in ("user", "assistant"):
            raise ChatError(f"bad role {role!r}: user or assistant")
        with _LOCK:
            session = self.get(uid)
            f = self.path(uid, "messages.jsonl")
            number = (f.read_bytes().count(b"\n") if f.is_file() else 0) + 1
            message = {
                "id": number,
                "role": role,
                "content": content,
                "ts": _now(),
                "provider": provider,
                "model": model,
                "turn": turn,
                "attachments": list(attachments or []),
            }
            self._append(uid, "messages.jsonl", message)
            fields: dict[str, Any] = {}
            if role == "user" and session.auto_title and content.strip():
                fields = {"title": " ".join(content.split())[:60], "auto_title": False}
            self._change(uid, **fields)
            return message

    def last_model(self, uid: str) -> tuple[str, str]:
        """`(provider, model)` of the latest assistant message, or `("", "")`."""
        for message in reversed(self.messages(uid)):
            if message.get("role") == "assistant":
                return str(message.get("provider", "")), str(message.get("model", ""))
        return "", ""

    # ------------------------------------------------------------------ events

    def append_event(self, uid: str, event: dict[str, Any]) -> int:
        """Append one event; the return value is the offset after it."""
        return self._append(uid, "events.jsonl", event)

    def read_events(self, uid: str, after: int = 0) -> tuple[builtins.list[dict[str, Any]], int]:
        """Events from byte offset `after` (at most EVENT_CHUNK bytes) and the next offset.

        Only whole lines are returned: a line still being written waits for the next read.
        """
        f = self.path(uid, "events.jsonl")
        if not f.is_file():
            return [], 0
        size = f.stat().st_size
        after = max(0, min(int(after), size))
        with open(f, "rb") as fh:
            fh.seek(after)
            chunk = fh.read(EVENT_CHUNK)
            cut = chunk.rfind(b"\n")
            if cut < 0:
                rest = fh.readline() if len(chunk) >= EVENT_CHUNK else b""
                if not rest.endswith(b"\n"):
                    return [], after
                chunk, cut = chunk + rest, len(chunk) + len(rest) - 1
        data = chunk[: cut + 1]
        events: builtins.list[dict[str, Any]] = []
        for line in data.decode("utf-8", errors="replace").split("\n"):
            with contextlib.suppress(ValueError):
                event = json.loads(line)
                if isinstance(event, dict):
                    events.append(event)
        return events, after + len(data)

    def clear_events(self, uid: str) -> None:
        with _LOCK:
            f = self.path(uid, "events.jsonl")
            if f.is_file():
                f.write_bytes(b"")

    # ------------------------------------------------------------------ attachments

    def save_attachment(self, uid: str, name: str, data: bytes) -> str:
        """Keep a file under `attachments/`; returns its path relative to the session folder."""
        if len(data) > MAX_ATTACHMENT:
            raise ChatError(f"attachment too large (limit {MAX_ATTACHMENT // 2**20} MB)")
        folder = self.path(uid, "attachments")
        clean = _clean_name(name)
        stem, dot, ext = clean.rpartition(".")
        if not dot:
            stem, ext = clean, ""
        target, n = folder / clean, 1
        while target.exists():
            n += 1
            target = folder / (f"{stem}-{n}" + (f".{ext}" if ext else ""))
        target.write_bytes(data)
        return f"attachments/{target.name}"

    def attachment_path(self, uid: str, rel: str) -> Path:
        parts = str(rel).split("/")
        if len(parts) != 2 or parts[0] != "attachments" or parts[1] in ("", ".", ".."):
            raise ChatError(f"bad attachment path {rel!r}")
        target = self.path(uid, rel)
        if not target.is_file():
            raise ChatError(f"no attachment {rel!r}")
        return target
