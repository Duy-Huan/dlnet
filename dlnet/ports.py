"""The default TCP ports of DLNet, in one place (v2.10.0).

The dashboard (`dlnet ui`) listens on 8780 and the MCP server (`dlnet serve`) on 8781. They moved
off 8766 / 8765 because LeafGit uses 8765. Nothing here falls back to another port by itself: a busy
port is reported with the program that holds it and the user picks another with `--port`.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import socket

DASHBOARD = 8780
MCP = 8781
ALIASES = {"leafgit": ("leafgit", "lgit")}  # the names LeafGit's program goes by
LEGACY_DASHBOARD = 8766  # before v2.10.0
LEAFGIT = 8765  # LeafGit's default port (its own setting wins; DLNet never uses it)
LEGACY_MCP = 8765  # before v2.10.0; LeafGit's port, so DLNet no longer uses it


class PortAction(argparse.Action):
    """`--port`: refuses a number that is no TCP port (0 = any free one) while the line is parsed. An
    action and not a `type`, so the dashboard's form still sees an int (dlnet/cli_schema.py)."""

    def __call__(self, parser, namespace, values, option_string=None):
        if not 0 <= values <= 65535:
            raise argparse.ArgumentError(self, f"{values} is not a port: use 0 to 65535")
        setattr(namespace, self.dest, values)


def in_use(port: int) -> bool:
    """Whether something already listens on 127.0.0.1:`port` (port 0 means "any": never busy)."""
    with contextlib.closing(socket.socket()) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def holder(port: int) -> str:
    """Who holds the port: `leafgit (pid 123)`, `pid 123`, or `another program`."""
    name, pid = _name_of(port)
    if pid is None:
        return "another program"
    return f"{name} (pid {pid})" if name else f"pid {pid}"


def _name_of(port: int) -> tuple[str, int | None]:
    """The program that listens on `port` and its pid. For `python -m leafgit.cli ...` the package
    (`leafgit`) is the better name than `python` or the module (BUG-050)."""
    from . import selfmanage

    pid = selfmanage.listener_pid(port)
    if pid is None:
        return "", None
    argv = selfmanage.cmdline(pid).split()
    name = argv[0].replace("\\", "/").rsplit("/", 1)[-1] if argv else ""
    if name.startswith("python") and "-m" in argv[:-1]:
        name = argv[argv.index("-m") + 1].split(".")[0]
    return name, pid


def held_by(port: int, program: str) -> bool:
    """Whether `program` (`dlnet`, `leafgit`) is the one that listens on `port`. DLNet's own
    process (the dashboard asking about its own port) counts as `dlnet`."""
    name, pid = _name_of(port)
    if program == "dlnet" and pid == os.getpid():
        return True
    return name.lower().removesuffix(".exe") in ALIASES.get(program, (program,))


def busy_message(port: int, what: str, flag: str = "--port") -> str | None:
    """The error to show when `what` cannot use `port`, or None when the port is free."""
    if not in_use(port):
        return None
    return (
        f"port {port} is in use by {holder(port)}; {what} does not pick another port by itself: "
        f"stop that program or give {flag} <free port>"
    )
