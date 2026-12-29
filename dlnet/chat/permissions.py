"""Permission levels of a chat turn: what the agent may do with DLNet's tools and its own.

Same four levels as LeafGit's chat, mapped onto DLNet's MCP tool annotations (`mcp_schema.RO` and
`RW`, `destructiveHint`). The default is `ask`: the agent can only call read-only DLNet tools.

    ask           read-only DLNet tools; none of the agent's own tools
    approve_safe  + DLNet tools that start work (design, train, predict...) and the agent's own
                  read tools (Read, Grep, Glob); a tool that is not allowed is refused, never asked
    accept_edits  + the agent's own file edits (Edit, Write)
                  codex and agy have no switch per tool: `ask` and `approve_safe` are their
                  read-only modes, `accept_edits` is the mode that edits files of the folder
    full          every DLNet tool, `destructiveHint` ones included (cancel, delete a run), and the
                  agent's own tools without limit (no permission prompts at all)

`dlnet_experiment` carries `destructiveHint` because two of its actions (`merge`, `close`) change
`main`, but its other actions (list, status, start, update, commit, train, validate) are ordinary
work in an experiment worktree: it is offered from `approve_safe` on, and the handler itself refuses
`merge` and `close` below `full` (`mcp_tools_exp`), so the level is enforced where the action
happens. `train` and `validate` run the project's own code: an agent that may edit it
(`accept_edits`) can therefore run what it wrote, as the user, in that experiment.

A headless turn cannot answer a prompt, so "not allowed" means "refused with a message the agent
sees", never a question nobody can answer. An unknown level is `ask` (it never widens access).
"""

from __future__ import annotations

from typing import Any

from .. import mcp_schema
from ..service import Workspace

LEVELS: tuple[str, ...] = ("ask", "approve_safe", "accept_edits", "full")
DEFAULT = "ask"

# folders and files the DLNet tools already keep from the agent (`Workspace` sandbox); the agent's
# own file tools get the same limits below `full`
PROTECTED_FOLDERS: tuple[str, ...] = tuple(Workspace.WRITE_PROTECTED)
PRIVATE_FILES: tuple[str, ...] = tuple("/".join(rule) for rule in Workspace.PRIVATE)
# every hidden name but the ones of `Workspace.HIDDEN_OPEN` and the worktrees of experiments
# (`.dlnet/worktrees/E012`, `.dlnet/worktree/<name>`), at any depth, as patterns of claude's
# permission rules. Tried with claude 2.1.358: they are compared without case, and a class can only
# list what it matches (`[!a]` is not "anything but a"), hence the ranges around the open names.
HIDDEN_FILES: tuple[str, ...] = (
    ".[0-9b-ce-fh-z_]*",
    ".a[0-9a-fh-z_]*",
    ".d[0-9a-km-z_]*",
    ".g[0-9a-hj-z_]*",
    ".gi[0-9a-su-z_]*",
    ".git",
    ".git[0-9b-hj-z_.-]*",
    ".dlnet/[0-9a-vx-z_]*",
)

_DESCRIPTIONS = {
    "ask": "read-only DLNet tools; the agent changes nothing",
    "approve_safe": "DLNet tools that start work (design, train, predict); reads files; deletes nothing",
    "accept_edits": "as approve_safe, and the agent may edit files in the workspace",
    "full": "every DLNet tool including cancel and delete, and every tool of the agent, unasked",
}


def normalize(value: Any) -> str:
    """A level name, trimmed and lower-cased; anything unknown is `ask`."""
    raw = value.strip().lower() if isinstance(value, str) else ""
    return raw if raw in LEVELS else DEFAULT


def _annotations() -> dict[str, dict[str, Any]]:
    return {t["name"]: t.get("annotations") or {} for t in mcp_schema.TOOLS}


ACTION_GUARDED: tuple[str, ...] = ("dlnet_experiment",)  # destructive only in some actions


def tool_class(name: str) -> str:
    """`read` (readOnlyHint), `write` (changes the workspace, destroys nothing) or `destructive`.

    A tool whose annotations do not say it is safe is destructive: new tools fail closed.
    """
    ann = _annotations().get(name)
    if ann is None:
        return "destructive"
    if name in ACTION_GUARDED:
        return "write"
    if ann.get("readOnlyHint") is True:
        return "read"
    if ann.get("destructiveHint") is False:
        return "write"
    return "destructive"


def tools_for(level: str) -> list[str]:
    """The DLNet MCP tool names (without any client prefix) a level may call."""
    level = normalize(level)
    allowed = {
        "ask": ("read",),
        "approve_safe": ("read", "write"),
        "accept_edits": ("read", "write"),
    }
    classes = allowed.get(level, ("read", "write", "destructive"))
    return [t["name"] for t in mcp_schema.TOOLS if tool_class(t["name"]) in classes]


def builtin_reads(level: str) -> bool:
    """Whether the agent's own read tools (Read, Grep, Glob) are on."""
    return normalize(level) != "ask"


def builtin_edits(level: str) -> bool:
    """Whether the agent's own edit tools (Edit, Write) are on."""
    return normalize(level) in ("accept_edits", "full")


def describe(level: str) -> str:
    return _DESCRIPTIONS[normalize(level)]
