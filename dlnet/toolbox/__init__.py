"""DLNet domain toolboxes: classical data, analysis, I/O, and visualization functions.

Unlike ``dlnet.zoo`` (trainable neural modules), ``dlnet.toolbox`` holds plain
NumPy/SciPy domain functions with a shared registry and entry-point discovery
(group ``dlnet.toolboxes``).
"""

from __future__ import annotations

from .registry import DEFAULT_REGISTRY, ENTRY_POINT_GROUP, Registry, ToolboxEntry

_BOOTSTRAPPED = False


def _ensure_loaded() -> None:
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    _BOOTSTRAPPED = True
    from . import hsi as _hsi

    _hsi.register_hsi(DEFAULT_REGISTRY)
    DEFAULT_REGISTRY.discover(ENTRY_POINT_GROUP)


def register(
    name: str,
    *,
    domain: str,
    summary: str,
    example: str = "",
    citation: str = "",
    topic: str = "",
):
    """Register a function on the default DLNet toolbox registry."""
    return DEFAULT_REGISTRY.register(
        name,
        domain=domain,
        summary=summary,
        example=example,
        citation=citation,
        topic=topic,
    )


def list_entries(domain: str | None = None) -> list[ToolboxEntry]:
    """List registered toolbox functions, optionally filtered by domain."""
    _ensure_loaded()
    return DEFAULT_REGISTRY.list_entries(domain=domain)


def get(name: str) -> ToolboxEntry:
    """Return one registered toolbox entry by full or unique short name."""
    _ensure_loaded()
    return DEFAULT_REGISTRY.get(name)


def search(text: str, *, domain: str | None = None) -> list[ToolboxEntry]:
    """Search registered toolbox functions by keyword."""
    _ensure_loaded()
    return DEFAULT_REGISTRY.search(text, domain=domain)


def describe(name: str) -> str:
    """Return formatted reference documentation for a toolbox function."""
    _ensure_loaded()
    return DEFAULT_REGISTRY.describe(name)


def discover(group: str = ENTRY_POINT_GROUP) -> int:
    """Discover external toolboxes registered via Python entry points."""
    return DEFAULT_REGISTRY.discover(group=group)


def toolbox_md() -> str:
    """Render the full toolbox reference as Markdown."""
    _ensure_loaded()
    return DEFAULT_REGISTRY.toolbox_md()


__all__ = [
    "DEFAULT_REGISTRY",
    "ENTRY_POINT_GROUP",
    "Registry",
    "ToolboxEntry",
    "describe",
    "discover",
    "get",
    "list_entries",
    "register",
    "search",
    "toolbox_md",
]
