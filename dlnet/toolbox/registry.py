"""Registry and entry-point discovery for DLNet domain toolboxes.

Domain functions (such as ``dlnet/toolbox/hsi/``) register themselves with a name,
domain, one-line summary, and usage example. Third-party or user packages can add
more toolboxes through the ``dlnet.toolboxes`` Python entry point group.
"""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata
from typing import Any, TypeVar

ENTRY_POINT_GROUP = "dlnet.toolboxes"

F = TypeVar("F", bound=Callable[..., Any])


@dataclass(frozen=True)
class ToolboxEntry:
    """Metadata for one registered toolbox function."""

    name: str
    domain: str
    summary: str
    fn: Callable[..., Any]
    example: str = ""
    citation: str = ""
    topic: str = ""
    # entries generated from another registry (the nn domain): cheap JSON-able facts, and the
    # costly ones (a built instance, parameter count, FLOPs, the runnable example), computed on use
    meta: dict[str, Any] = field(default_factory=dict, compare=False)
    lazy: Callable[[], dict[str, Any]] | None = field(default=None, compare=False)

    @property
    def signature(self) -> str:
        """Formatted call signature including the registered name."""
        return f"{self.name}{inspect.signature(self.fn)}"

    @property
    def doc(self) -> str:
        """Cleaned docstring of the underlying function."""
        return inspect.getdoc(self.fn) or ""

    def details(self) -> dict[str, Any]:
        """The costly facts of a generated entry (empty for a hand-registered function)."""
        return self.lazy() if self.lazy is not None else {}

    def to_dict(self, *, full: bool = False) -> dict[str, Any]:
        """Serialize entry metadata for JSON output; `full` adds `details()` (builds the block)."""
        out: dict[str, Any] = {
            "name": self.name,
            "domain": self.domain,
            "summary": self.summary,
            "signature": self.signature,
            "example": self.example,
            "citation": self.citation,
            "topic": self.topic,
            "doc": self.doc,
            **self.meta,
        }
        if full:
            out.update(self.details())
        return out


class Registry:
    """In-memory registry of domain toolbox functions."""

    def __init__(self) -> None:
        self._entries: dict[str, ToolboxEntry] = {}

    def register(
        self,
        name: str,
        *,
        domain: str,
        summary: str,
        example: str = "",
        citation: str = "",
        topic: str = "",
    ) -> Callable[[F], F]:
        """Decorator that registers ``fn`` under ``name``."""
        if not name.strip() or not domain.strip() or not summary.strip():
            raise ValueError("name, domain, and summary must be non-empty strings")

        def decorator(fn: F) -> F:
            self._entries[name] = ToolboxEntry(
                name=name,
                domain=domain,
                summary=summary,
                fn=fn,
                example=example,
                citation=citation,
                topic=topic,
            )
            return fn

        return decorator

    def add(self, entry: ToolboxEntry) -> None:
        """Add a ready-made entry (used by generated domains such as nn)."""
        self._entries[entry.name] = entry

    def list_entries(self, domain: str | None = None) -> list[ToolboxEntry]:
        """Return registered entries sorted by ``(domain, name)``."""
        items = list(self._entries.values())
        if domain is not None:
            items = [e for e in items if e.domain == domain]
        return sorted(items, key=lambda e: (e.domain, e.name))

    def get(self, name: str) -> ToolboxEntry:
        """Look up an entry by full name or unique short name after ``.``."""
        if name in self._entries:
            return self._entries[name]
        suffix = f".{name}"
        matches = [e for k, e in self._entries.items() if k.endswith(suffix)]
        if len(matches) == 1:
            return matches[0]
        if len(matches) > 1:
            names = ", ".join(sorted(e.name for e in matches))
            raise KeyError(f"ambiguous toolbox function {name!r}; matches: {names}")
        raise KeyError(f"no toolbox function {name!r}")

    def search(self, text: str, *, domain: str | None = None) -> list[ToolboxEntry]:
        """Case-insensitive substring search across names, summaries, docstrings, and examples."""
        needle = text.strip().lower()
        out: list[ToolboxEntry] = []
        for entry in self.list_entries(domain=domain):
            haystack = (
                f"{entry.name}\n{entry.domain}\n{entry.summary}\n"
                f"{entry.doc}\n{entry.example}\n{entry.citation}\n"
                f"{json.dumps(entry.meta, default=str)}"
            ).lower()
            if needle in haystack:
                out.append(entry)
        return out

    def describe(self, name: str) -> str:
        """Format human-readable reference documentation for one function."""
        entry = self.get(name)
        if entry.lazy is not None:
            from .nn import describe_entry

            return describe_entry(entry)
        lines = [
            entry.signature,
            f"Domain: {entry.domain}",
            f"Summary: {entry.summary}",
        ]
        if entry.citation:
            lines.append(f"Citation: {entry.citation}")
        if entry.topic:
            lines.append(f"Example topic: {entry.topic}")
        if entry.doc:
            lines.append("")
            lines.append(entry.doc)
        if entry.example:
            lines.append("")
            lines.append("Example:")
            for line in entry.example.splitlines():
                lines.append(f"  {line}")
        return "\n".join(lines) + "\n"

    def discover(self, group: str = ENTRY_POINT_GROUP) -> int:
        """Load toolbox plugins registered under the ``dlnet.toolboxes`` entry point group."""
        count = 0
        for ep in metadata.entry_points(group=group):
            obj = ep.load()
            if callable(obj):
                params = inspect.signature(obj).parameters
                if params:
                    obj(self)
                else:
                    obj()
            count += 1
        return count

    def toolbox_md(self) -> str:
        """Render the registry as a Markdown reference document."""
        entries = self.list_entries()
        domains = sorted({e.domain for e in entries})
        lines = [
            "# DLNet Toolbox Reference",
            "",
            (
                f"{len(entries)} functions across {len(domains)} domain(s). "
                "Inspect from the CLI with `dlnet toolbox list`, `dlnet toolbox search <text>`, "
                "and `dlnet toolbox doc <name>`. "
                f"External packages can register toolboxes via the `{ENTRY_POINT_GROUP}` "
                "Python entry point group. The `nn` domain (every neural block of the module zoo, "
                "generated from its registry: `dlnet toolbox list --domain nn`) is listed in "
                "[zoo.md](zoo.md), not here."
            ),
            "",
        ]
        for dom in domains:
            lines.append(f"## `{dom}`")
            lines.append("")
            lines.append("| Function | Summary | Reference |")
            lines.append("|---|---|---|")
            for e in self.list_entries(domain=dom):
                summary = e.summary.replace("|", "\\|")
                citation = e.citation.replace("|", "\\|")
                lines.append(f"| `{e.name}` | {summary} | {citation} |")
            lines.append("")
        return "\n".join(lines) + "\n"


DEFAULT_REGISTRY = Registry()
