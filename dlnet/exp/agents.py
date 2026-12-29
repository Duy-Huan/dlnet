"""Who is working in a worktree: agent claims, processes, and the environment of a pinned agent.

One writing agent per worktree: `claim_agent` gives the first live session the role `writer` and
every other one `reader` (the chat then forces the read-only level). A claim lives as long as its
process (`pid`); `release_agent` removes it when the turn ends. `running_in` is the check "does
something run in this worktree": live claims plus every process whose working directory is inside
the worktree (read from `/proc`, so Linux only; idle shells are ignored). `blocking` is what of that
stops an action: `exp train`, `update`, `validate` and `merge` wait for a training or a script, not
for a program that only sits in the folder (`is_idle`: an agent CLI, its MCP servers, an editor, a
viewer), because the agent that asks for the action over HTTP is such a program; `exp close` waits
for those too, the folder goes away. What this command itself belongs to, or prints into (`| tail`),
never blocks it.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path
from typing import Any

from ..service import pid_alive, process_start, same_process
from . import registry
from .paths import project_root

IDLE = frozenset({
    "claude", "codex", "agy", "code", "code-server", "cursor", "vi", "vim", "nvim", "nano", "emacs",
    "less", "man",
})  # fmt: skip
# these only show something; they count as the program itself, never as a word further on
VIEWERS = frozenset({
    "tail", "top", "htop", "btop", "nvtop", "nvidia-smi", "watch", "tig", "lazygit", "ranger", "mc",
})  # fmt: skip
IDLE_DLNET = frozenset({"chat", "mcp", "serve", "ui"})  # `dlnet <word>`: a session or a server
_MCP_WORD = re.compile(r"(^|[/@_.-])mcp($|[/@_.-])")  # `lgit mcp`, `npx -y @scope/some-mcp-server`
SHELLS = frozenset({"bash", "zsh", "fish", "sh", "dash", "ksh", "tcsh", "csh", "login", "tmux"})
COMMAND_MAX = 80  # characters of a command line in a message


def _ancestors() -> set[int]:
    seen = {os.getpid()}
    pid = os.getppid()
    while pid > 1 and pid not in seen:
        seen.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
            pid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):  # pragma: no cover - no /proc (not Linux)
            break
    return seen


def _pipe(pid: int | str, fd: int) -> str:
    """`pipe:[123]` when file descriptor `fd` of a process is a pipe, else an empty text."""
    try:
        target = os.readlink(f"/proc/{pid}/fd/{fd}")
    except OSError:
        return ""
    return target if target.startswith("pipe:") else ""


def _readers(pids: list[int]) -> set[int]:
    """The programs of `pids` that this command prints into, to the end of the command line:
    `grep` and `tee` of `dlnet exp check E012 | grep ok | tee log`."""
    stdin = {pid: pipe for pid in pids if (pipe := _pipe(pid, 0))}
    found: set[int] = set()
    pipes = {_pipe("self", 1), _pipe("self", 2)} - {""}
    while pipes:
        new = {pid for pid, pipe in stdin.items() if pipe in pipes} - found
        found |= new
        pipes = {_pipe(pid, fd) for pid in new for fd in (1, 2)} - {""}
    return found


def scan_processes() -> list[dict[str, Any]]:
    """`{pid, cwd, command}` of every process we may inspect, except this one, its parents, the
    programs it prints into (`| tail`) and idle shells. Empty where there is no `/proc`."""
    skip = _ancestors()
    out: list[dict[str, Any]] = []
    for folder in Path("/proc").glob("[0-9]*"):
        pid = int(folder.name)
        if pid in skip:
            continue
        try:
            cwd = os.readlink(folder / "cwd")
            comm = (folder / "comm").read_text(encoding="utf-8").strip()
            cmd = (folder / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue  # gone meanwhile, or not ours
        if comm not in SHELLS:
            out.append({"pid": pid, "cwd": cwd, "command": cmd.strip() or comm})
    mine = _readers([p["pid"] for p in out])
    return [p for p in out if p["pid"] not in mine]


def _live(claim: dict[str, Any]) -> bool:
    """The process that made the claim still runs (not another one that got its id later)."""
    return pid_alive(claim["pid"]) and same_process(claim["pid"], claim.get("start"))


def running_in(
    path: Path | str, exp_id: str, *, procs: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """What runs in the worktree of `exp_id`: `{"kind": "agent", session, role, pid}` for a live
    claim and `{"kind": "process", pid, command}` for any other process working there. Empty for
    an unknown experiment or a missing folder."""
    root = project_root(path)
    entry = registry.get(root, exp_id)
    if entry is None:
        return []
    out: list[dict[str, Any]] = [
        {"kind": "agent", "session": c["session"], "role": c["role"], "pid": c["pid"]}
        for c in entry.get("agents", [])
        if _live(c)
    ]
    folder = str((root / entry["path"]).resolve())
    for proc in scan_processes() if procs is None else procs:
        if proc["cwd"] == folder or proc["cwd"].startswith(folder + os.sep):
            out.append({"kind": "process", "pid": proc["pid"], "command": proc["command"]})
    return out


def is_idle(command: str) -> bool:
    """True when `command` is a program that only sits in a folder: an agent CLI, an MCP server, an
    editor, a viewer (`tail -f`, `htop`), a DLNet chat or server. Read from the words up to the
    first script or long option, so an argument of a training script never counts. Of a path only the
    last part counts (a project may live in `~/mcp-lab`), but for a package name (`@scope/x-mcp`) and
    a JavaScript file (`node .../some-mcp-server/dist/index.js`), which is never a training."""
    previous = ""
    words = command.split()
    if words and words[0].rsplit("/", 1)[-1] in VIEWERS:
        return True
    for word in words:
        name = word.rsplit("/", 1)[-1]
        if word.startswith("--"):
            return False
        whole = word.startswith("@") or word.endswith((".js", ".mjs", ".cjs"))
        if (
            name in IDLE
            or _MCP_WORD.search(word if whole else name)
            or (previous == "dlnet" and name in IDLE_DLNET)
        ):
            return True
        if name.endswith(".py"):
            return False
        previous = name
    return False


def blocking(path: Path | str, exp_id: str, *, idle: bool = False) -> list[dict[str, Any]]:
    """What of `running_in` stops an action on the experiment: not the agent session this very
    command belongs to and, unless `idle`, not a program that only sits in the folder."""
    mine = _ancestors()
    return [b for b in running_in(path, exp_id)
            if not (b["pid"] in mine if b["kind"] == "agent"
                    else not idle and is_idle(b["command"]))]  # fmt: skip


def describe(busy: list[dict[str, Any]]) -> str:
    """`process pid 71: python scripts/train.py E002, agent pid 80` for a message."""
    out = []
    for b in busy:
        command = str(b.get("command", ""))
        short = command if len(command) <= COMMAND_MAX else command[: COMMAND_MAX - 3] + "..."
        out.append(f"{b['kind']} pid {b['pid']}" + (f": {short}" if short else ""))
    return ", ".join(out)


def claim_agent(
    path: Path | str, exp_id: str, *, session: str, pid: int | None = None
) -> dict[str, Any]:
    """Register an agent `session` in the worktree: `{session, pid, role, since, start}` with role
    `writer` (the first live one) or `reader`. Claiming again with the same session keeps its
    place (a reader becomes the writer once the writer is gone). `pid` defaults to this process."""
    root = project_root(path)
    registry.require(root, exp_id)
    mine = os.getpid() if pid is None else pid

    def change(items: registry.Entries) -> dict[str, Any]:
        entry = items[exp_id]
        live = [c for c in entry.get("agents", []) if _live(c) and c["session"] != session]
        writer = any(c["role"] == "writer" for c in live)
        claim = {"session": session, "pid": mine, "role": "reader" if writer else "writer",
                 "since": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "start": process_start(mine)}  # fmt: skip
        entry["agents"] = [*live, claim]
        return claim

    return dict(registry.update(root, change))


def release_agent(path: Path | str, exp_id: str, session: str) -> None:
    """Drop the claim of `session` (no error when it has none)."""
    root = project_root(path)

    def change(items: registry.Entries) -> None:
        if exp_id in items:
            items[exp_id]["agents"] = [
                c for c in items[exp_id].get("agents", []) if c["session"] != session
            ]

    registry.update(root, change)


def agent_env(path: Path | str, exp_id: str) -> dict[str, str]:
    """The environment of an agent pinned to `exp_id`: `DLNET_EXP`, `DLNET_EXP_BRANCH`,
    `DLNET_EXP_ROOT` (its worktree) and `MLFLOW_EXPERIMENT_NAME`; the runs it starts carry the
    experiment in their record and MLflow tags."""
    root = project_root(path)
    entry = registry.require(root, exp_id)
    return {
        "DLNET_EXP": exp_id,
        "DLNET_EXP_BRANCH": entry["branch"],
        "DLNET_EXP_ROOT": str((root / entry["path"]).resolve()),
        "MLFLOW_EXPERIMENT_NAME": entry["mlflow_experiment"],
    }
