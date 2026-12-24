"""What the INSTALLED DLNet has: its CLI commands and MCP tools, as JSON on one line.

The QA tools may know a newer DLNet than the one installed (the inventory lists every command and
tool of their own version). The runner uses this list to SKIP, with the reason, what the installed
version does not have, instead of calling it a FAIL.
"""

import argparse
import json

from dlnet import cli, mcp_schema

parser = cli.build_parser()
commands = sorted(
    name
    for act in parser._actions
    if isinstance(act, argparse._SubParsersAction)
    for name in act.choices
)
tools = sorted(t["name"] for t in mcp_schema.TOOLS)
print("CAPABILITIES " + json.dumps({"commands": commands, "tools": tools}))
