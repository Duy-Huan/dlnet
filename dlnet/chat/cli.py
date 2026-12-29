"""`dlnet chat`: talk to Claude Code, Codex or agy about your data; the agent calls DLNet's tools.

    dlnet chat --message "profile data/train.csv" [--provider claude] [--json]   one message
    dlnet chat [--session UID]                                                   interactive
    dlnet chat --list [--json]                                                   the chats

The sessions are the ones of the dashboard (`<workspace>/chats/`). The agent is the CLI you already
signed in to; the default permission is `ask` (read-only DLNet tools), see doc/user-guide.md.
`--message` prints the answer on stdout (progress, tool calls and the session id on stderr);
with `--json` it prints one document with every event instead.

In the interactive loop `/permission LEVEL`, `/model NAME`, `/effort LEVEL`, `/provider NAME`,
`/new`, `/list`, `/session`, `/help` and `/exit` are the loop's own; any other `/command` goes to the
agent (a skill or custom command of the CLI), except those that only work in a terminal.
Ctrl-C while the agent is answering cancels the turn.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from .. import cli_util, exp, skills
from . import permissions, runner
from .store import (
    EFFORTS,
    PROVIDERS,
    ChatError,
    ChatStore,
    Session,
    normalize_effort,
    normalize_model,
    normalize_provider,
)

LOOP_HELP = """Type a message and press Enter. Commands of this loop:
  /permission LEVEL   {levels} (now: {permission})
  /model NAME         the model to ask for ("" for the CLI's default)
  /effort LEVEL       {efforts}
  /provider NAME      {providers}
  /new                start another chat       /session   show this chat's id
  /list               your chats               /exit      leave (Ctrl-D too)
Anything else starting with / goes to the agent. Ctrl-C stops an answer in progress."""


def add_parser(sub: Any) -> Any:
    p = sub.add_parser(
        "chat",
        help="chat with Claude Code, Codex or agy; the agent calls DLNet's MCP tools "
        "(one message with --message, a loop without it)",
    )
    p.add_argument(
        "--provider", choices=PROVIDERS, help="the agent CLI (default: the chat's, else claude)"
    )
    p.add_argument("--model", help="model to ask for (default: the CLI's own)")
    p.add_argument("--session", help="continue this chat (its id, or the first characters of it)")
    p.add_argument("--message", help="send this message, print the answer and stop")
    p.add_argument(
        "--permission",
        choices=permissions.LEVELS,
        help="ask = read-only DLNet tools (default) | approve_safe = + tools that start work | "
        "accept_edits = + file edits | full = everything, nothing is asked",
    )
    p.add_argument("--effort", choices=EFFORTS, help="reasoning effort of the agent")
    p.add_argument(
        "--project",
        help="run the agent in this project folder (it reads the project's AGENTS.md); "
        "DLNet's tools keep using --workspace",
    )
    p.add_argument(
        "--exp",
        help="pin the agent to the worktree of this experiment (E012; --project names the "
        "project, default .): its agent and model are the defaults; one writing agent per "
        "worktree, a second session is read-only",
    )
    p.add_argument("--list", action="store_true", help="list the chats and stop")
    p.add_argument("--json", action="store_true", help="print JSON (one document per message)")
    p.add_argument(
        "--timeout", type=cli_util.positive_int, help="seconds one answer may take (default 1800)"
    )
    p.add_argument(
        "--workspace", default=cli_util.workspace_default(), help=cli_util.WORKSPACE_HELP
    )
    return p


# ------------------------------------------------------------------------------------ output


def _short(text: str, width: int) -> str:
    line = " ".join(str(text).split())
    return line if len(line) <= width else line[: width - 3] + "..."


def render(event: dict[str, Any], out: TextIO | None = None) -> None:
    """One event for a person: the answer on `out` (stdout), everything else on stderr."""
    kind = event.get("type")
    if kind == "text":
        print(event["text"], file=out or sys.stdout, flush=True)
    elif kind == "tool_call":
        args = json.dumps(event.get("input") or {}, ensure_ascii=False)
        print(f"  > {event['name']}({_short(args, 120)})", file=sys.stderr, flush=True)
    elif kind == "tool_result":
        label = "tool error" if event.get("is_error") else "<"
        sep = ": " if event.get("is_error") else " "
        print(f"  {label}{sep}{_short(event.get('output', ''), 160)}", file=sys.stderr, flush=True)
    elif kind == "notice":
        print(f"note: {event['message']}", file=sys.stderr, flush=True)
    elif kind == "error":
        print(f"error: {event['message']}", file=sys.stderr, flush=True)


def _listing(sessions: list[Session]) -> str:
    return "\n".join(
        f"{s.uid}  {s.provider:<6} {s.permission:<12} {s.updated_at[:19]}  "
        f"{'* ' if s.pinned else ''}{s.title}"
        for s in sessions
    )


# ------------------------------------------------------------------------------------ one turn


def _follow(store: ChatStore, turn: runner.Turn, quiet: bool) -> list[dict[str, Any]]:
    """Show the turn's events as they come until it is over; Ctrl-C cancels it."""
    seen: list[dict[str, Any]] = []
    offset = turn.events_from
    while True:
        try:
            finished = turn.wait(0.2)
        except KeyboardInterrupt:
            runner.cancel_turn(turn.uid)
            continue
        events, offset = store.read_events(turn.uid, offset)
        for event in events:
            seen.append(event)
            render(event, sys.stderr if quiet else None)
        if finished and not events:  # one read is only a part of a long answer
            return seen


def _document(store: ChatStore, turn: runner.Turn, events: list[dict[str, Any]]) -> dict[str, Any]:
    done: dict[str, Any] = next((e for e in reversed(events) if e["type"] == "done"), {})
    errors = [e for e in events if e["type"] == "error"]
    return {
        "session": turn.uid,
        "turn": turn.id,
        "provider": done.get("provider", ""),
        "model": done.get("model", ""),
        "status": done.get("status", turn.status),
        "text": done.get("text", ""),
        "native_session": done.get("native_session", ""),
        "error": {"kind": errors[-1]["kind"], "message": errors[-1]["message"]} if errors else None,
        "events": events,
    }


def _send(
    store: ChatStore,
    uid: str,
    text: str,
    settings: dict[str, Any],
    args: Any,
    *,
    indent: int | None,
) -> int:
    """One message in an existing chat, shown as `--json` says; 0 when the answer came."""
    provider = settings.get("provider") or store.get(uid).provider
    preamble = skills.context_for(text, provider)  # the DLNet skills that fit the message, if any
    pinned = getattr(args, "exp", None)
    env: dict[str, str] | None = None
    if pinned:
        level = permissions.normalize(settings.get("permission") or store.get(uid).permission)
        settings, env = _claim(args, uid, dict(settings), level)
    try:
        turn = runner.start_turn(
            store, uid, text, timeout=args.timeout, preamble=preamble, cwd=args.project, env=env,
            **settings,
        )  # fmt: skip
        events = _follow(store, turn, args.json)
    finally:
        if pinned:
            exp.release_agent(args.project, pinned, uid)
    doc = _document(store, turn, events)
    if args.json:
        print(json.dumps(doc, indent=indent, ensure_ascii=False), flush=True)
    elif doc["status"] == "cancelled":
        print("cancelled.", file=sys.stderr)
    return 0 if doc["status"] == "done" else 1


def _claim(
    args: Any, uid: str, settings: dict[str, Any], level: str
) -> tuple[dict[str, Any], dict[str, str]]:
    """The turn's settings and environment for a chat pinned to an experiment: the claim of the
    worktree decides whether this session writes (as asked) or only reads. `level` is the permission
    the turn runs with: the one on the command line, else the one saved in the chat."""
    try:
        claim = exp.claim_agent(args.project, args.exp, session=uid)
        env = exp.agent_env(args.project, args.exp)
    except exp.ExpError as exc:
        raise ChatError(str(exc)) from None
    if claim["role"] == "reader":
        print(
            f"note: another agent writes in {args.exp}: this session is read-only",
            file=sys.stderr,
            flush=True,
        )
        settings["permission"] = "ask"
    elif level == "ask":
        print(
            f"note: the permission `ask` only reads {args.exp}; `--permission accept_edits` lets the "
            "agent edit, commit, train and validate there (never merge)",
            file=sys.stderr,
            flush=True,
        )
    return settings, env


def _pin(args: Any) -> None:
    """`--exp E012`: run in that experiment's worktree, with its agent and model as defaults."""
    try:
        info = exp.get(args.project or ".", args.exp)
    except exp.ExpError as exc:
        raise ChatError(str(exc)) from None
    if not Path(info["abs_path"]).is_dir():
        raise ChatError(
            f"the worktree folder is missing ({info['abs_path']}): `dlnet exp update {args.exp}` restores it"
        )
    args.project = info["abs_path"]
    agent = info.get("agent") or None
    if args.provider in (None, agent):  # the model belongs to the agent it was chosen for
        args.model = args.model or info.get("model") or None
    args.provider = args.provider or agent


def _resolve(store: ChatStore, ident: str) -> Session:
    """A chat by its id or by the first characters of it."""
    try:
        return store.get(ident)
    except ChatError:
        pass
    found = [s for s in store.list() if s.uid.startswith(ident.strip().lower())]
    if not found:
        raise ChatError(f"no chat matches {ident!r} (`dlnet chat --list` shows them)")
    if len(found) > 1:
        raise ChatError(f"{ident!r} matches {len(found)} chats: give more characters")
    return found[0]


def _settings(args: Any) -> dict[str, Any]:
    chosen = {
        "provider": args.provider, "model": args.model,
        "permission": args.permission, "effort": args.effort,
    }  # fmt: skip
    return {k: v for k, v in chosen.items() if v is not None}


def _message(store: ChatStore, args: Any) -> int:
    settings = _settings(args)
    if args.session:
        uid = _resolve(store, args.session).uid
    else:
        uid = store.create(**{k: v for k, v in settings.items()}).uid
    code = _send(store, uid, args.message, settings, args, indent=2)
    print(f"session: {uid}", file=sys.stderr)
    return code


# ------------------------------------------------------------------------------------ the loop


def _say(args: Any, text: str = "") -> None:
    """Loop output meant for a person: stdout, or stderr when stdout carries JSON lines."""
    print(text, file=sys.stderr if args.json else sys.stdout, flush=True)


def _command(store: ChatStore, line: str, state: dict[str, Any], args: Any) -> bool:
    """Run a command of the loop. False: it is not one (the line goes to the agent)."""
    name, _, rest = line.partition(" ")
    name, rest = name.lower(), rest.strip()
    settings: dict[str, Any] = state["settings"]
    if name == "/new":
        state["uid"] = ""
        _say(args, "New chat: it is created with your first message.")
    elif name == "/session":
        _say(args, state["uid"] or "(no chat yet: it is created with your first message)")
    elif name == "/list":
        _say(args, _listing(store.list()) or "No chats yet.")
    elif name == "/help":
        saved = store.get(state["uid"]).permission if state["uid"] else permissions.DEFAULT
        _say(
            args,
            LOOP_HELP.format(
                levels=", ".join(permissions.LEVELS),
                permission=settings.get("permission", saved),
                efforts=", ".join(EFFORTS),
                providers=", ".join(PROVIDERS),
            ),
        )
    elif name in ("/permission", "/model", "/effort", "/provider"):
        key = name[1:]
        check = {"permission": _level, "model": normalize_model, "effort": normalize_effort,
                 "provider": normalize_provider}[key]  # fmt: skip
        if not rest and key != "model":
            raise ChatError(f"{name} needs a value")
        value = check(rest)
        now = store.get(state["uid"]).provider if state["uid"] else settings.get("provider")
        if key == "provider" and value != (now or PROVIDERS[0]):
            settings["model"] = ""  # the new agent starts with its own default model
        settings[key] = value
        if state["uid"]:
            store.update(state["uid"], **{key: settings[key]})
        _say(args, f"{key}: {settings[key] or '(default)'}")
    else:
        return False
    return True


def _level(value: str) -> str:
    if value not in permissions.LEVELS:
        raise ChatError(f"unknown permission {value!r}: one of {', '.join(permissions.LEVELS)}")
    return value


def _banner(store: ChatStore, session: Session, args: Any) -> None:
    _say(args, f"Chat {session.title!r} ({session.provider}, {session.permission}) {session.uid}")
    for message in store.messages(session.uid, limit=4):
        _say(args, f"{message['role']}: {_short(message['content'], 300)}")


def _loop(store: ChatStore, args: Any) -> int:
    settings = _settings(args)
    state: dict[str, Any] = {"uid": "", "settings": settings}
    if args.session:
        session = _resolve(store, args.session)
        state["uid"] = session.uid
        _banner(store, session, args)
    _say(args, "dlnet chat: type /help for commands, /exit to leave.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            _say(args)
            return 0
        except KeyboardInterrupt:
            _say(args)
            continue
        if line in ("/exit", "/quit"):
            return 0
        try:
            if not line or (line.startswith("/") and _command(store, line, state, args)):
                continue
            runner.check_message(line)
            if not state["uid"]:
                state["uid"] = store.create(**settings).uid
            _send(store, state["uid"], line, settings, args, indent=None)
        except ChatError as exc:
            print(f"dlnet chat: {exc}", file=sys.stderr)


# ------------------------------------------------------------------------------------ entry


def run(args: Any) -> int:
    root = Path(args.workspace).expanduser()
    root.mkdir(parents=True, exist_ok=True)
    store = ChatStore(root)
    try:
        if args.exp:
            _pin(args)
        if args.list:
            sessions = store.list()
            if args.json:
                print(json.dumps({"sessions": [s.to_dict() for s in sessions]}, indent=2))
            else:
                print(_listing(sessions) or "No chats yet.")
            return 0
        if args.message is not None:
            runner.check_message(args.message)
            return _message(store, args)
        return _loop(store, args)
    except ChatError as exc:
        print(f"dlnet chat: {exc}", file=sys.stderr)
        return cli_util.EXIT_USAGE
