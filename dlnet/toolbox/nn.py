"""The `nn` domain of the toolbox: every op of the module zoo as an entry, generated from the registry.

`dlnet.zoo.core.OPS` is the one source of truth. An entry is made from the `OpDef` (kinds in and out,
parameter space with defaults, tags, the `source` string) plus what the catalog already knows (licence,
domains, the row of the library plan) and the cross-check status read from `THIRD_PARTY.md`
(`crosscheck.py`). Nothing is listed by hand: a new op appears as `nn.<op>` by itself, and
`tests/test_toolbox_nn.py` fails when it has no runnable example.

Importing this module imports torch and the whole zoo; `dlnet.toolbox` imports it only when the nn
domain is used, so `dlnet toolbox list --domain hsi` stays light.

The costly facts (a default instance, its parameter count and FLOPs, the example) are computed on
first use (`ToolboxEntry.details`), not when the registry is filled.
"""

from __future__ import annotations

import pprint
from functools import cache
from typing import Any

import torch

from .. import zoo
from ..zoo import catalog, cost, library
from ..zoo.core import OPS, OpDef
from . import crosscheck
from .registry import Registry, ToolboxEntry

DOMAIN = "nn"
PREFIX = "nn."
BATCH = 2  # batch of the example input
INDEX_RANGE = 4  # integer inputs of the `index` mode are drawn from [0, 4)

# Per kind, the input shapes (without the batch axis) tried in turn for the default instance: the
# first one the op accepts is used. They are the shapes the zoo sweep (`tests/test_zoo.py`) uses plus
# a few larger ones for ops with width constraints (windows, heads, frequency bins).
CANDIDATES: dict[str, tuple[tuple[int, ...], ...]] = {  # the order is the order kinds are tried
    "map": ((8, 16, 16), (16, 16, 16), (32, 16, 16), (16, 32, 32), (3, 32, 32), (10, 16, 16)),
    "seq": ((8, 32), (16, 64)),
    "vec": ((16,), (32,), (64,)),
    "ser": ((8, 32), (16, 64)),
    "vol": ((4, 8, 8, 8), (8, 8, 8, 8)),
    "graph": ((8, 12),),
    "ids": ((5, 7),),
    "nd": ((6, 8, 8),),
}
# Ops whose defaults need a specific input or argument that no generic shape provides. Not a list of
# ops: an op appears in the toolbox without an entry here, and only an op the search cannot place
# needs one (the test names it).
HINTS: dict[str, tuple[str, tuple[int, ...], dict[str, Any]]] = {
    "clamp": ("nd", (6, 8, 8), {"min": 0.0}),  # needs a bound
    "col2im": ("nd", (9, 36), {}),  # (C*kh*kw, L) for an 8 x 8 output and a 3 x 3 kernel
    "split_part": ("nd", (6, 8, 8), {"sizes": [2, 4]}),  # the sizes must add up to the axis
    "squeeze": ("nd", (1, 8, 8), {"axis": 1}),  # axis 1 (batch is axis 0) must have size 1
    "window_attention": ("nd", (14, 14, 24), {}),  # channels-last (H, W, C), 7 x 7 windows, 3 heads
    "gmf": ("seq", (2, 16), {}),  # exactly two fields (user, item)
    # the diffusion ops read a packed state: features + the 64-channel embedding of diff_time_embed
    "diff_adaln_zero": ("map", (80, 16, 16), {}),
    "diff_resblock": ("map", (80, 16, 16), {}),
    "diff_unet": ("map", (80, 16, 16), {}),
    "dit_block": ("map", (80, 16, 16), {}),
    "dit_final": ("map", (80, 16, 16), {}),
    "dit_patchify": ("map", (80, 16, 16), {}),
    "diff_time_embed": (
        "map",
        (9, 16, 16),
        {},
    ),  # [y_t | condition | gamma]: 2 * bands + 1 channels
}


def short(name: str) -> str:
    """`nn.se` -> `se`."""
    return name.removeprefix(PREFIX)


def _plain(value: Any) -> Any:
    """JSON-able copy: tuples become lists, anything unusual its repr."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if value is None or isinstance(value, bool | int | float | str):
        return value
    return repr(value)


def _summary(o: OpDef) -> str:
    """First sentence of the op's docstring; the source string when the op has none."""
    text = o.doc.strip().splitlines()[0].strip() if o.doc.strip() else ""
    text = text or o.source
    return text if len(text) <= 160 else text[:157].rsplit(" ", 1)[0] + " ..."


@cache
def _library_rows() -> dict[str, dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for row in library.PLAN:
        for op in row["ops"]:
            rows.setdefault(
                op, {"track": row["track"], "axis": row["axis"], "status": row["status"]}
            )
    return rows


def meta_of(name: str) -> dict[str, Any]:
    """The cheap, JSON-able facts of one op (no model is built)."""
    o = OPS[name]
    cc = crosscheck.status_of(name)
    return {
        "kinds_in": list(o.kin),
        "kind_out": o.kout or "same",
        "tags": sorted(o.tags),
        "zoo_domains": list(catalog.domains_of(o)),
        "parameters": [
            {"name": k, "default": _plain(v[0]), "choices": _plain(list(v))}
            for k, v in o.space.items()
        ],
        "source": o.source,
        "licence": catalog.licence_of(o.source),
        "crosscheck": dict(cc),
        "library": _library_rows().get(name),
    }


def default_instance(name: str) -> tuple[str, tuple[int, ...], dict[str, Any], dict[str, Any]]:
    """(kind, input dims, parameters, static check result) of a small instance the op accepts."""
    o = OPS[name]
    if name in HINTS:
        kind, dims, over = HINTS[name]
        tries = [(kind, dims, over)]
    else:
        order = {k: i for i, k in enumerate(CANDIDATES)}
        kinds = sorted(o.kin, key=lambda k: order.get(k, len(order)))
        tries = [(k, d, {}) for k in kinds for d in CANDIDATES.get(k, ())]
    last = "no candidate shape"
    for kind, dims, over in tries:
        try:
            info = zoo.check({"op": name, **over}, kind, dims)
        except ValueError as exc:
            last = str(exc)
            continue
        return kind, dims, {**o.defaults, **over}, info
    raise ValueError(
        f"nn.{name}: no default instance found ({last}); add a hint to "
        "dlnet/toolbox/nn.py HINTS with an input it accepts"
    )


def make_input(kind: str, dims: tuple[int, ...], mode: str = "float") -> torch.Tensor:
    """The example batch: random floats (`float`), small integer indices (`index`, for ops that look
    values up), field ids (`ids` kind) or features plus a symmetric adjacency (`graph` kind)."""
    if kind == "ids":
        return torch.stack([torch.randint(0, c, (BATCH,)) for c in dims], 1)
    if kind == "graph":
        n, width = dims
        a = (torch.rand(BATCH, n, n) < 0.4).float()
        feats = torch.randn(BATCH, n, width - n)
        return torch.cat([feats, ((a + a.transpose(1, 2)) > 0).float()], -1).requires_grad_()
    if mode == "index":
        return torch.randint(0, INDEX_RANGE, (BATCH, *dims))
    return torch.randn(BATCH, *dims, requires_grad=True)


def _input_code(kind: str, dims: tuple[int, ...], mode: str) -> str:
    if kind == "ids":
        return f"torch.stack([torch.randint(0, c, ({BATCH},)) for c in {tuple(dims)}], 1)"
    if kind == "graph":
        n, width = dims
        return (
            f"torch.cat([torch.randn({BATCH}, {n}, {width - n}),\n"
            f"           (torch.rand({BATCH}, {n}, {n}) < 0.4).float()], -1).requires_grad_()"
        )
    shape = ", ".join(map(str, dims))
    if mode == "index":
        return f"torch.randint(0, {INDEX_RANGE}, ({BATCH}, {shape}))"
    return f"torch.randn({BATCH}, {shape}, requires_grad=True)"


def example_code(name, kind, dims, params, out, mode="float", grad="real") -> str:
    """Runnable Python for one op: build, forward, backward, print the output shape.

    `grad`: `real` (sum of the output), `complex` (sum of its modulus) or `none` (the output is a
    constant: nothing to differentiate, and the example says so).
    """
    shape = (BATCH, *out)
    args = pprint.pformat(_plain(params), width=84, sort_dicts=False)
    backward = {
        "real": "y.sum().backward()\n",
        "complex": "y.abs().sum().backward()  # complex output\n",
        "none": "# the output does not depend on x or on weights: nothing to differentiate\n",
    }[grad]
    return (
        "import torch\n"
        "from dlnet.zoo.core import OPS\n\n"
        f"params = {args}\n"
        f"block = OPS[{name!r}].build({tuple(dims)}, kind={kind!r}, **params)\n"
        f"x = {_input_code(kind, dims, mode)}\n"
        "y = block(x)\n"
        f"{backward}"
        f"print(tuple(y.shape))  # {shape}\n"
    )


def vendor_code(name: str, kind: str, dims: tuple[int, ...], params: dict[str, Any]) -> str:
    """The same block after `dlnet vendor add nn.<op>`: plain PyTorch, no dlnet import."""
    args = pprint.pformat(_plain(params), width=84, sort_dicts=False)
    return (
        f"# dlnet vendor add nn.{name}\n"
        f"from lib.nn import {name}\n\n"
        f"params = {args}\n"
        f"block = {name}({tuple(dims)}, kind={kind!r}, **params)\n"
    )


def _forward(block: torch.nn.Module, kind: str, dims: tuple[int, ...]) -> tuple[str, torch.Tensor]:
    """The first input mode the block accepts and its output (float input, else index input)."""
    last: Exception | None = None
    for mode in ("float", "index"):
        try:
            return mode, block(make_input(kind, dims, mode))
        except (RuntimeError, IndexError, TypeError) as exc:
            last = exc
    raise ValueError(f"no example input runs through the block: {last}")


def _vendor_state(name: str) -> dict[str, Any]:
    from ..vendor.closure import build_closure, resolve_target
    from ..vendor.common import VendorError

    try:
        bundle = build_closure([resolve_target(f"{PREFIX}{name}")])
    except VendorError as exc:
        return {"vendorable": False, "vendor_error": str(exc)}
    return {"vendorable": True, "vendor_files": sorted(bundle.files)}


def details_of(name: str) -> dict[str, Any]:
    """Default instance, size, FLOPs, example and vendor status of one op (builds the block)."""
    kind, dims, params, _ = default_instance(name)
    block = OPS[name].build(tuple(dims), kind=kind, **params)
    mode, y = _forward(block, kind, dims)
    grad = "none" if not y.requires_grad else "complex" if y.is_complex() else "real"
    try:
        flops: int | None = int(cost.model_cost(block, dims, batch=1, kind=kind)["flops"])
    except (RuntimeError, ValueError, TypeError, IndexError, AssertionError):
        flops = None  # an op the FLOP counter cannot run: reported as not counted, never as 0
    out = tuple(int(n) for n in y.shape[1:])
    return {
        "instance": {
            "kind": kind,
            "dims": list(dims),
            "parameters": _plain(params),
            "out_dims": list(out),
        },
        "input_mode": mode,
        "n_params": int(sum(p.numel() for p in block.parameters())),
        "flops": flops,
        "example": example_code(name, kind, dims, params, out, mode, grad),
        "vendor_example": vendor_code(name, kind, dims, params),
        **_vendor_state(name),
    }


def describe_entry(entry: ToolboxEntry) -> str:
    """Reference text of one nn entry (what `dlnet toolbox doc nn.<op>` prints)."""
    m, d = entry.meta, entry.details()
    cc = m["crosscheck"]
    lines = [
        entry.signature,
        f"Domain: {entry.domain} ({', '.join(m['zoo_domains'])})",
        f"Summary: {entry.summary}",
        f"Kinds: in {', '.join(m['kinds_in'])} -> out {m['kind_out']}",
        f"Source: {m['source']}",
        f"Licence of the source: {m['licence']}",
        f"Cross-check: {cc['status']}"
        + (
            f" ({cc['evidence']}; THIRD_PARTY.md: {cc['section']})"
            if cc["section"]
            else f" ({cc['evidence']})"
        ),
    ]
    if m["library"]:
        lib = m["library"]
        lines.append(f"Library plan: {lib['status']}, {lib['track']}: {lib['axis']}")
    lines.append("Parameters (default, choices):")
    lines += [f"  {p['name']} = {p['default']!r}   {p['choices']!r}" for p in m["parameters"]] or [
        "  none"
    ]
    inst = d["instance"]
    flops = f"{d['flops']:,}" if d["flops"] is not None else "not counted"
    lines.append(
        f"Default instance: {inst['kind']} {tuple(inst['dims'])} -> output {tuple(inst['out_dims'])}; "
        f"{d['n_params']:,} parameters; forward FLOPs (batch 1) {flops}"
    )
    if entry.doc:
        lines += ["", entry.doc]
    lines += ["", "Example (runs with DLNet installed):"]
    lines += [f"  {line}" for line in d["example"].splitlines()]
    if d["vendorable"]:
        lines += ["", "Copy it into a project as plain PyTorch (no DLNet needed there):"]
        lines += [f"  {line}" for line in d["vendor_example"].splitlines()]
    else:
        lines += ["", f"Cannot be vendored: {d['vendor_error']}"]
    return "\n".join(lines) + "\n"


def entry_for(name: str) -> ToolboxEntry:
    """The toolbox entry of one op."""
    o = OPS[name]
    return ToolboxEntry(
        name=f"{PREFIX}{name}",
        domain=DOMAIN,
        summary=_summary(o),
        fn=o.build,
        citation=o.source,
        topic=", ".join(catalog.domains_of(o)),
        meta=meta_of(name),
        lazy=cache(lambda n=name: details_of(n)),
    )


def register_nn(registry: Registry) -> int:
    """Fill `registry` with one entry per zoo op; returns how many."""
    for name in sorted(OPS):
        registry.add(entry_for(name))
    return len(OPS)
