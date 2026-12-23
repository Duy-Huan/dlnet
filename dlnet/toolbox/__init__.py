"""DLNet domain toolboxes: classical data, analysis, I/O, and visualization functions.

Unlike ``dlnet.zoo`` (trainable neural modules), ``dlnet.toolbox`` holds plain
NumPy/SciPy domain functions with a shared registry and entry-point discovery
(group ``dlnet.toolboxes``). The ``nn`` domain is the exception: its entries are generated from the
zoo registry (``nn.py``) the first time that domain is asked for, so torch is not imported by
``dlnet toolbox list --domain hsi``.
"""

from __future__ import annotations

from .registry import DEFAULT_REGISTRY, ENTRY_POINT_GROUP, Registry, ToolboxEntry

NN_DOMAIN = "nn"
NN_PREFIX = "nn."
_BOOTSTRAPPED = False
_NN_LOADED = False


def _ensure_loaded() -> None:
    global _BOOTSTRAPPED
    if _BOOTSTRAPPED:
        return
    _BOOTSTRAPPED = True
    from . import hsi as _hsi

    _hsi.register_hsi(DEFAULT_REGISTRY)
    DEFAULT_REGISTRY.discover(ENTRY_POINT_GROUP)


def _ensure_nn() -> bool:
    """Fill the registry with the zoo ops (imports torch); True when this call did it."""
    global _NN_LOADED
    if _NN_LOADED:
        return False
    _NN_LOADED = True
    from .nn import register_nn

    register_nn(DEFAULT_REGISTRY)
    return True


def domains() -> list[str]:
    """Domain names, without loading torch: the registered ones plus `nn` (the zoo)."""
    _ensure_loaded()
    return sorted({e.domain for e in DEFAULT_REGISTRY.list_entries()} | {NN_DOMAIN})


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
    if domain in (None, NN_DOMAIN):
        _ensure_nn()
    return DEFAULT_REGISTRY.list_entries(domain=domain)


def get(name: str) -> ToolboxEntry:
    """Return one registered toolbox entry by full or unique short name."""
    _ensure_loaded()
    if name.startswith(NN_PREFIX):
        _ensure_nn()
    try:
        return DEFAULT_REGISTRY.get(name)
    except KeyError:
        if not _ensure_nn():  # a short name such as `se` may be a zoo op
            raise
        return DEFAULT_REGISTRY.get(name)


def search(text: str, *, domain: str | None = None) -> list[ToolboxEntry]:
    """Search registered toolbox functions by keyword."""
    _ensure_loaded()
    if domain in (None, NN_DOMAIN):
        _ensure_nn()
    return DEFAULT_REGISTRY.search(text, domain=domain)


def describe(name: str) -> str:
    """Return formatted reference documentation for a toolbox function."""
    return DEFAULT_REGISTRY.describe(get(name).name)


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
    "NN_DOMAIN",
    "NN_PREFIX",
    "Registry",
    "ToolboxEntry",
    "describe",
    "discover",
    "domains",
    "get",
    "list_entries",
    "register",
    "search",
    "toolbox_md",
]
