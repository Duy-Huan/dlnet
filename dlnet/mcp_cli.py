"""`dlnet mcp`: the MCP server over stdio, and the registration of DLNet with AI clients.

    dlnet mcp --stdio [--workspace DIR]     serve MCP on stdin / stdout (dlnet/mcp_stdio.py)
    dlnet mcp register <client>             write the stdio entry into the client's configuration
    dlnet mcp unregister <client>           remove it again
    dlnet mcp list                          which clients have a DLNet entry, and of which kind
    dlnet mcp [serve options]               the same as `dlnet serve` (HTTP)

The command line a client runs is `dlnet mcp --stdio [--workspace DIR]` and the workspace may also
come from the environment variable DLNET_WORKSPACE (what launchers such as the npm package use).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from . import mcp_clients, mcp_http, ports
from .service import ServiceError

ACTIONS = ("register", "unregister", "list")


def add_parser(sub):
    p = sub.add_parser(
        "mcp",
        help="MCP server over stdio (`dlnet mcp --stdio`: no port, no token) and registration with "
        "AI clients (`dlnet mcp register claude`); without those, the same as `serve`",
    )
    p.add_argument(
        "action", nargs="?", choices=ACTIONS, help="register, unregister or list clients"
    )
    p.add_argument(
        "client", nargs="?", choices=mcp_clients.CLIENTS, help="the AI client to (un)register"
    )
    p.add_argument(
        "--stdio",
        action="store_true",
        help="serve MCP over stdin / stdout (one JSON-RPC message per line); logs go to stderr",
    )
    p.add_argument(
        "--url",
        help="register: the URL of a running `dlnet serve` (with --token / DLNET_TOKEN) instead of "
        "the stdio command",
    )
    p.add_argument("--json", action="store_true", help="list: machine-readable output")
    # no default: the workspace may come from DLNET_WORKSPACE (see the Service)
    return mcp_http.add_options(p)


def run(args) -> int:
    if args.stdio and args.action:
        print("dlnet mcp: --stdio cannot be combined with " + args.action, file=sys.stderr)
        return 2
    if args.stdio:
        from . import mcp_stdio

        return mcp_stdio.run(args)
    if args.action is None:
        return mcp_http.run(args)
    try:
        return _manage(args)
    except ServiceError as e:
        print(f"dlnet mcp: {e}", file=sys.stderr)
        return 2


def _workspace(args) -> str:
    """The workspace a registered server uses: always an absolute path, since the client starts
    DLNet from its own working directory."""
    ws = args.workspace or os.environ.get("DLNET_WORKSPACE")
    return str(Path(ws).expanduser().resolve() if ws else Path.home() / "dlnet-workspace")


def _manage(args) -> int:
    if args.action == "list":
        rows = []
        for c in mcp_clients.CLIENTS:
            try:
                e, err = mcp_clients.entry(c), None
            except (ServiceError, OSError) as x:
                e, err = None, str(x)
            kind = None if e is None else "stdio" if "command" in e else "http"
            rows.append({"client": c, "title": mcp_clients.TITLES[c], "registered": e is not None,
                         "transport": kind, "file": str(mcp_clients.config_path(c)),
                         "installed": bool(mcp_clients.program(c)), "error": err})  # fmt: skip
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                state = r["error"] or (f"registered ({r['transport']})" if r["registered"] else "-")
                print(f"{r['client']:<15} {state:<20} {r['file']}")
        return 0
    if not args.client:
        raise ServiceError(
            f"{args.action}: name the client, one of {', '.join(mcp_clients.CLIENTS)}",
            error_id="E-ARGS-INVALID",
        )
    if args.action == "unregister":
        r = mcp_clients.disconnect(args.client)
        print(f"{mcp_clients.TITLES[args.client]}: DLNet removed from {r['file']}")
        return 0
    if args.url:
        r = mcp_clients.connect(args.client, args.url, mcp_http.read_token(args))
        how = f"remote server {args.url}"
    elif moved := mcp_clients.migrate_port(args.client):
        print(f"{mcp_clients.TITLES[args.client]}: the DLNet entry moved from port "
              f"{ports.LEGACY_MCP} to {ports.MCP} in {moved['file']}; other entries are unchanged")  # fmt: skip
        print("Restart the client to load it.")
        return 0
    else:
        command, cmd_args = mcp_clients.stdio_command(_workspace(args))
        r = mcp_clients.connect_stdio(args.client, command, cmd_args)
        how = "stdio: " + " ".join([command, *cmd_args])
    print(f"{mcp_clients.TITLES[args.client]}: DLNet registered in {r['file']} ({how})")
    print("Restart the client to load it.")
    return 0
