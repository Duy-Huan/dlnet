"""Who is working in a worktree: agent claims, processes, and the environment of a pinned agent.

One writing agent per worktree: `claim_agent` gives the first live session the role `writer` and
every other one `reader` (the chat then forces the read-only level). A claim lives as long as its
process (`pid`); `release_agent` removes it when the turn ends. `running_in` is the check "does
something run in this worktree": live claims plus every process whose working directory is inside
the worktree (read from `/proc`, so Linux only; idle shells are ignored). `exp close` and `exp
update` refuse while it is not empty.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

from . import registry
from .paths import project_root

SHELLS = frozenset({"bash", "zsh", "fish", "sh", "dash", "ksh", "tcsh", "csh", "login", "tmux"})


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # pragma: no cover - the process exists but belongs to someone else
        return True
    return True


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


def scan_processes() -> list[dict[str, Any]]:
    """`{pid, cwd, command}` of every process we may inspect, except this one, its parents and
    idle shells. Empty where there is no `/proc`."""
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
    return out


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
        if _alive(c["pid"])
    ]
    folder = str((root / entry["path"]).resolve())
    for proc in scan_processes() if procs is None else procs:
        if proc["cwd"] == folder or proc["cwd"].startswith(folder + os.sep):
            out.append({"kind": "process", "pid": proc["pid"], "command": proc["command"]})
    return out


def claim_agent(
    path: Path | str, exp_id: str, *, session: str, pid: int | None = None
) -> dict[str, Any]:
    """Register an agent `session` in the worktree: `{session, pid, role, since}` with role
    `writer` (the first live one) or `reader`. Claiming again with the same session keeps its
    place (a reader becomes the writer once the writer is gone). `pid` defaults to this process."""
    root = project_root(path)
    registry.require(root, exp_id)
    mine = os.getpid() if pid is None else pid

    def change(items: registry.Entries) -> dict[str, Any]:
        entry = items[exp_id]
        live = [c for c in entry.get("agents", []) if _alive(c["pid"]) and c["session"] != session]
        writer = any(c["role"] == "writer" for c in live)
        claim = {"session": session, "pid": mine, "role": "reader" if writer else "writer",
                 "since": time.strftime("%Y-%m-%dT%H:%M:%S%z")}  # fmt: skip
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
