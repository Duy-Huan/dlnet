"""Give one chat turn the DLNet MCP server, without touching the user's own client files.

The turn starts the agent CLI with a configuration made for this turn only:

    claude   `--mcp-config <temp file> --strict-mcp-config`: only DLNet's server, none of the
             servers of `~/.claude.json`; the tools it may call are `--allowedTools` (permissions.py)
    codex    `-c mcp_servers.dlnet={...}` on the command line (nothing is written); `enabled_tools`
             limits the server to the tools of the permission level
    agy      no per-session way exists (agy 1.5.24): `--settings` refuses `mcpServers` and
             `agy mcp add` writes the global ~/.gemini/config/mcp_config.json, which a chat never
             edits. The turn runs with the DLNet entry the user registered themselves
             (`dlnet mcp register antigravity`), and `Wiring.note` says so.

The server is `dlnet mcp --stdio --workspace <workspace>` (`mcp_clients.stdio_command`): no port,
no token. The temp file lives in its own 0700 folder outside the workspace and is removed by
`Wiring.cleanup()` when the turn ends.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .. import mcp_clients
from . import permissions
from .store import normalize_provider

SERVER = "dlnet"
STARTUP_SECONDS = 60  # DLNet imports torch: its first start takes a while
TOOL_SECONDS = 600  # a tool may wait for a job (`wait`), longer than the client's default minute

_AGY_NOTE = (
    "agy cannot take an MCP server for one session (`--settings` refuses mcpServers and "
    "`agy mcp add` edits ~/.gemini/config/mcp_config.json, which a chat never changes): "
    "DLNet's tools are available only if you ran `dlnet mcp register antigravity`."
)


@dataclass
class Wiring:
    provider: str
    args: list[str] = field(default_factory=list)  # flags for the CLI's argv
    allowed_tools: list[str] = field(default_factory=list)  # tool names as the CLI spells them
    env: dict[str, str] = field(default_factory=dict)  # extra environment of the CLI
    wired: bool = False  # the turn has DLNet's tools
    note: str = ""  # why not, when it does not
    directory: Path | None = None  # the throwaway folder, removed by cleanup()

    def cleanup(self) -> None:
        if self.directory is not None:
            shutil.rmtree(self.directory, ignore_errors=True)
            self.directory = None


def prepare(provider: str, workspace: str | os.PathLike[str], permission: str) -> Wiring:
    """The MCP wiring of one turn of `provider` over `workspace` at a permission level."""
    provider = normalize_provider(provider)
    level = permissions.normalize(permission)
    root = str(Path(workspace).expanduser().resolve())
    command, args = mcp_clients.stdio_command(root)
    tools = permissions.tools_for(level)
    if provider == "agy":
        return Wiring(provider, note=_AGY_NOTE)
    if provider == "codex":
        entry = (
            f"mcp_servers.{SERVER}={{command={json.dumps(command)},args={json.dumps(args)},"
            f'enabled_tools={json.dumps(tools)},default_tools_approval_mode="approve",'
            f"startup_timeout_sec={STARTUP_SECONDS},tool_timeout_sec={TOOL_SECONDS}}}"
        )
        return Wiring(provider, args=["-c", entry], wired=True)
    folder = Path(tempfile.mkdtemp(prefix="dlnet-chat-"))
    try:
        folder.chmod(0o700)
        config = folder / "mcp.json"
        fd = os.open(config, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump({"mcpServers": {SERVER: {"command": command, "args": args}}}, fh)
    except BaseException:  # the throwaway folder is not left behind
        with contextlib.suppress(OSError):
            shutil.rmtree(folder)
        raise
    return Wiring(
        provider,
        args=["--mcp-config", str(config), "--strict-mcp-config"],
        allowed_tools=[f"mcp__{SERVER}__{name}" for name in tools],
        env={"MCP_TIMEOUT": str(STARTUP_SECONDS * 1000)},
        wired=True,
        directory=folder,
    )
