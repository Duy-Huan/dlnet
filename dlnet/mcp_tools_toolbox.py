"""The toolbox tool of the MCP server. Mixin of `mcp_tools.Service`.

`dlnet_toolbox` is read-only: it lists, searches and describes the registered domain toolbox
functions (`dlnet.toolbox`, for example `hsi.sam`) and the neural blocks of the zoo (domain `nn`, for
example `nn.se`; describing one builds a small instance to report its size). It never runs a function and needs no workspace.
"""

from __future__ import annotations

from . import toolbox
from .service import ServiceError

ACTIONS = ("list", "search", "describe")


def _brief(entry) -> dict:
    return {
        "name": entry.name,
        "domain": entry.domain,
        "summary": entry.summary,
        "citation": entry.citation,
        "topic": entry.topic,
    }


class ToolboxTools:
    """`dlnet_toolbox`: list, search or describe toolbox functions."""

    def tool_toolbox(self, a, progress, cancelled):
        action = a.get("action") or "list"
        domain = a.get("domain") or None
        if action not in ACTIONS:
            raise ServiceError(
                f"action must be one of {list(ACTIONS)}, got {action!r}", error_id="E-ARGS-INVALID"
            )
        if action == "list":
            entries = toolbox.list_entries(domain=domain)
        elif action == "search":
            if not a.get("query"):
                raise ServiceError("search needs `query`", error_id="E-ARGS-INVALID")
            entries = toolbox.search(a["query"], domain=domain)
        else:
            if not a.get("name"):
                raise ServiceError("describe needs `name`", error_id="E-ARGS-INVALID")
            try:
                entry = toolbox.get(a["name"])
            except KeyError as exc:
                raise ServiceError(str(exc.args[0]), error_id="E-NOT-FOUND") from None
            return {"function": entry.to_dict(full=True), "text": toolbox.describe(entry.name)}
        return {"functions": [_brief(e) for e in entries], "total": len(entries)}
