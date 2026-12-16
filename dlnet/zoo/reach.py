"""Which registered ops the search can reach, and which ops duplicate each other.

An op is reachable when the grammar can pick it by tag (`space.SWAP_TAGS`, or the `block` / `attn`
pools the sampler draws from), or when a preset or a family recipe names it. Primitive ops (tag
`primitive`) are written by `dlnet paper import` and are never picked by search, by design. The
ops in `OUTSIDE_THE_GRAMMAR` are registered but reachable only from code or hand-written specs: the
list is explicit so it can only shrink (`tests/test_zoo_reachability.py` pins it).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from . import families, presets
from .core import OPS, OpDef
from .space import SWAP_TAGS

OUTSIDE_THE_GRAMMAR = {
    "up_deconv": "used by the DCGAN generator of `dlnet gan` (gan_run.py), not by search",
    "up_bilinear": "no preset, family or grammar tag names it; usable in hand-written specs only",
    **{
        name: "needs the packed [hsi | msi] two-input state; the `--task fusion` data protocol is not built yet"
        for name in ("fuse_concat", "fuse_gated", "fuse_cross_attn", "fuse_inject", "fusion_out")
    },
}

# Input shapes the presets are offered for (the same set the preset tests sweep).
PRESET_INPUTS: dict[str, list[tuple[int, ...]]] = {
    "vec": [(16,), (300,)],
    "seq": [(16, 32)],
    "ser": [(3, 64)],
    "map": [(1, 28, 28), (3, 32, 32), (30, 9, 9)],
    "vol": [(2, 8, 8, 8)],
    "graph": [(8, 12)],
    "ids": [(5, 7)],
}
FAMILY_INPUTS: dict[str, tuple[int, ...]] = {
    "tabular": (16,), "image": (3, 32, 32), "segmentation": (3, 32, 32), "timeseries": (3, 64),
    "hsi": (30, 9, 9), "graph": (8, 12), "recsys": (5, 7), "reconstruction": (1, 16, 16),
    "hsi_sr": (8, 16, 16),
}  # fmt: skip
FAMILY_CONFIG = {
    "width": 16, "depth": 2, "dropout": 0.0, "rank": 4, "scale": 2, "spatial": "conv",
    "spectral": "cnn1d", "joint": "none", "fusion": "concat", "patch": 4, "heads": 2, "attention": "none",
}  # fmt: skip


def _collect(node, found: set[str]) -> None:
    if isinstance(node, dict):
        if "op" in node:
            found.add(node["op"])
        for v in node.values():
            _collect(v, found)
    elif isinstance(node, (list, tuple)):
        for v in node:
            _collect(v, found)


def ops_in_presets_and_families() -> set[str]:
    """Names of the ops that some preset or family recipe puts into a spec."""
    found: set[str] = set()
    for kind, shapes in PRESET_INPUTS.items():
        for dims in shapes:
            for head in ("cls", "dense"):
                for spec in presets.presets(kind, dims, head, 16).values():
                    _collect(spec, found)
    for domain, (names, recipe, _kind, _head) in families.DOMAINS.items():
        for family in cast("tuple[str, ...]", names):
            try:
                _collect(
                    cast("Callable[..., Any]", recipe)(
                        {"family": family, **FAMILY_CONFIG}, FAMILY_INPUTS[domain]
                    ),
                    found,
                )
            except (ValueError, KeyError):
                continue  # a family that does not fit this probe input
    return found & set(OPS)


def grammar_reachable(o: OpDef) -> bool:
    """The grammar can pick this op by tag (primitives never are)."""
    return "primitive" not in o.tags and bool(o.tags & (SWAP_TAGS | {"block", "attn"}))


def unreachable_ops() -> list[str]:
    """Registered ops that neither the grammar nor a preset or family can produce."""
    used = ops_in_presets_and_families()
    return sorted(
        n for n, o in OPS.items()
        if "primitive" not in o.tags and not grammar_reachable(o) and n not in used
    )  # fmt: skip


def duplicate_ops() -> list[tuple[str, ...]]:
    """Groups of ops that compute the same thing: one builder function, or equal kinds, space and source."""
    groups: dict[tuple, list[str]] = {}
    for n, o in sorted(OPS.items()):
        groups.setdefault(("fn", id(o.build)), []).append(n)
        sig = ("sig", o.kin, o.kout, repr(sorted(o.space.items())), o.source)
        groups.setdefault(sig, []).append(n)
    return sorted({tuple(v) for v in groups.values() if len(v) > 1})
