"""The variants of a design for `dlnet study ablate`: one edit of the spec each (torch only).

An ablation shows what happens in THIS network when one part is gone. It says nothing more: the
variants here are the edits, `study.py` trains and compares them. Three kinds of edit, all made
on the ArchSpec of `zoo/core.py` with the tree helpers of `zoo/space.py`:

  remove   the module leaves its sequence (or its branch of a `par`)
  replace  the plain op of the same kind and shape takes its place (never an op that is not in the
           registry): attention -> a 3x3 conv-BN-ReLU of the same width (maps, series) or a
           token-wise FFN (tokens); a block -> one conv / dense layer / FFN of the same width and
           stride; a factorised layer (tensor tag) -> the dense layer; `res` -> its body (no skip);
           `moe` -> one expert
  shrink   half the width (`out`, `dim`, `hidden`, `width`, `filters`, `rank`), one layer less
           (`depth`, `layers`, `rep.n`)

Every variant is checked with `core.check` (kinds, shapes) before anything is trained. One that
does not build is listed `not_possible` with the reason of the check, never dropped; one that
builds the same network as an earlier variant is `duplicate`; one cut by `limit` is `not_run`.
A replacement must keep the output shape of the node it replaces (else it is `not_possible`).
"""

from __future__ import annotations

from .zoo import core
from .zoo.core import OPS
from .zoo.space import WIDTH_KEYS, children, node_at, walk, with_node

SIZE_KEYS = (*WIDTH_KEYS, "rank")
DEPTH_KEYS = ("depth", "layers")
FLOOR = 4  # a width is never halved below this
ND = ("ser", "map", "vol")
FFN = {"op": "ffn", "ratio": 2, "act": "gelu", "dropout": 0.0}
PLAIN = ("conv_bn_act", "linear_act", "ffn", "act", "norm", "dropout")  # ops that are already plain


def _name(path) -> str:
    return ".".join(str(p) for p in path) or "(root)"


def _short(e: Exception) -> str:
    return f"{type(e).__name__}: {str(e)[:160]}"


def _shapes(node, path, kind, dims, out: dict):
    """Thread the shape through the tree: `out[path] = (kind in, dims in, kind out, dims out)` for
    the node at `path`; returns its output (kind, dims). A node that holds other nodes passes its
    input to them as the model does: `seq` and `encdec` chain them, `res`, `rep`, `par` and `moe`
    give each the same input."""
    chain = node["op"] in ("seq", "encdec")
    k, d = kind, dims
    for key, ch in children(node):
        items = ch if isinstance(ch, list) else [ch]
        for i, c in enumerate(items):
            p = (*path, key, i) if isinstance(ch, list) else (*path, key)
            k2, d2 = _shapes(c, p, k if chain else kind, d if chain else dims, out)
            if chain:
                k, d = k2, d2
    info = core.check(node, kind, dims)
    out[path] = (kind, dims, info["kind"], tuple(info["dims"]))
    return info["kind"], tuple(info["dims"])


def _conv(out, s=1):
    return {"op": "conv_bn_act", "out": out, "k": 3, "s": s, "act": "relu", "norm": "batch"}


def _leaf_plain(node, kin, din, dout):
    """`(new node, plain op, why)` for a leaf, or None when no rule applies to it."""
    o = OPS[node["op"]]
    if node["op"] in PLAIN:
        return None
    if "attn" in o.tags and kin in ND:
        return (
            _conv(din[0]),
            "conv_bn_act",
            (
                f"attention mixes positions or channels; a 3x3 conv-BN-ReLU of the same width "
                f"({din[0]}) keeps the shape and mixes only the neighbourhood"
            ),
        )
    if "attn" in o.tags and kin == "seq":
        return (
            FFN,
            "ffn",
            (
                "attention mixes the tokens; a token-wise FFN of the same width keeps the shape "
                "and does not mix tokens"
            ),
        )
    if "tensor" in o.tags and kin in ("vec", "seq"):
        return (
            {"op": "linear_act", "out": dout[-1], "act": "identity"},
            "linear_act",
            "the factorised layer becomes the dense layer of the same shape (same input and output)",
        )
    if "block" in o.tags and kin in ND:
        stride = 2 if tuple(dout[1:]) != tuple(din[1:]) else 1  # a stride-2 block halves the grid
        return (
            _conv(dout[0], stride),
            "conv_bn_act",
            (
                f"a plain 3x3 conv-BN-ReLU of the same width ({dout[0]}) and stride ({stride}) "
                "takes the place of the block"
            ),
        )
    if "block" in o.tags and kin == "vec":
        return (
            {"op": "linear_act", "out": dout[-1], "act": "gelu"},
            "linear_act",
            f"one dense layer of the same width ({dout[-1]}) takes the place of the block",
        )
    if "block" in o.tags and kin == "seq":
        return (
            FFN,
            "ffn",
            "a token-wise FFN of the same width: channel mixing only, no mixing between tokens",
        )
    return None


def _replacement(node, kin, din, dout):
    """`(new node, plain op or None, why)` for the `replace` edit of one node, or None."""
    if node["op"] == "res":
        return node["body"], None, "the skip connection is removed: its body runs alone"
    if node["op"] == "moe":
        e = node["experts"]
        body = e["body"] if isinstance(e, dict) else e[0]
        return body, None, "one expert instead of the mixture (same input and output shape)"
    if node["op"] in OPS:
        return _leaf_plain(node, kin, din, dout)
    return None


NO_REMOVE = {
    "stages": "a stage of an encoder-decoder cannot be taken out",
    "experts": "an expert of a mixture cannot be taken out (replace the mixture by one expert)",
}


def _removal(spec, path):
    """`(new spec, "")` or `(None, reason)` for taking the node at `path` out of its parent."""
    if not path:
        return None, "it is the whole design: nothing remains"
    if not isinstance(path[-1], int):
        return None, "it is the only module inside its parent (nothing takes its place)"
    key = path[-2]
    if key in NO_REMOVE:
        return None, NO_REMOVE[key]
    items = list(node_at(spec, path[:-2])[key])
    if len(items) < 2:
        return (
            None,
            f"it is the only module of its {'sequence' if key == 'body' else 'branch list'}",
        )
    del items[path[-1]]
    return with_node(spec, (*path[:-2], key), items), ""


def _shrinks(node):
    """`(new node, text)` for each size or depth of a node that can get smaller."""
    out = []
    for key in SIZE_KEYS:
        v = node.get(key)
        if isinstance(v, int) and v >= 2 * FLOOR:
            out.append(
                ({**node, key: max(FLOOR, v // 2)}, f"shrink {key} {v} -> {max(FLOOR, v // 2)}")
            )
    for key in DEPTH_KEYS + (("n",) if node["op"] == "rep" else ()):
        v = node.get(key)
        if isinstance(v, int) and v > 1:
            out.append(({**node, key: v - 1}, f"shrink {key} {v} -> {v - 1}"))
    return out


def variants(spec, kind, dims) -> list[dict]:
    """Every edit of `spec` for an input of this kind and shape, in the order of the spec.

    Keys: id (`v01`...), change (remove | replace | shrink), path, op, text, plain_op, why, status
    (`ok` | `not_possible` | `duplicate`), reason, spec (None unless ok), params."""
    dims = tuple(dims)
    shapes: dict = {}
    _shapes(spec, (), kind, dims, shapes)
    base = core.check(spec, kind, dims)
    seen = {core.signature(spec)}
    first: dict[str, str] = {}
    out: list[dict] = []

    def add(change, path, node, new, text, plain=None, why="", reason="", keep_shape=False):
        v = {"id": f"v{len(out) + 1:02d}", "change": change, "path": _name(path), "op": node["op"],
             "text": text, "plain_op": plain, "why": why, "status": "ok", "reason": reason,
             "spec": None, "params": None}  # fmt: skip
        out.append(v)
        if new is None:
            v["status"] = "not_possible"
            return
        try:
            info = core.check(new, kind, dims)
            if keep_shape and info["dims"] != base["dims"]:
                raise ValueError(
                    f"the output shape would change from {tuple(base['dims'])} to {tuple(info['dims'])}"
                )  # fmt: skip
        except (ValueError, RuntimeError, TypeError, NotImplementedError) as e:
            v.update(status="not_possible", reason=_short(e))
            return
        sig = core.signature(new)
        if sig in seen:
            v.update(
                status="duplicate",
                reason=f"builds the same network as {first.get(sig, 'the original')}",
            )
            return
        seen.add(sig)
        first[sig] = v["id"]
        v.update(spec=new, params=info["params"])

    for path, node in walk(spec):
        op = node["op"]
        if op == "seq" and (not path or not isinstance(path[-1], int)):
            continue  # a sequence that only groups (the design itself, the body of a `res`)
        kin, din, _, dout = shapes[path]
        new, why = _removal(spec, path)
        add("remove", path, node, new, f"remove {op} at {_name(path)}", reason=why)
        rep = _replacement(node, kin, din, dout)
        if rep:
            body, plain, why = rep
            add("replace", path, node, with_node(spec, path, body),
                f"replace {op} at {_name(path)} by {plain or 'its body'}", plain, why,
                keep_shape=True)  # fmt: skip
        for small, text in _shrinks(node):
            add(
                "shrink",
                path,
                node,
                with_node(spec, path, small),
                f"{text} ({op} at {_name(path)})",
            )
    return out


def limit(vs: list[dict], max_variants: int, only=None) -> list[dict]:
    """The variants with `status` `not_run` on those the caller does not want trained: an op not
    in `only`, or beyond the first `max_variants` that build. Nothing is removed from the list."""
    out, kept = [], 0
    for v in vs:
        if v["status"] == "ok":
            if only and v["op"] not in only:
                v = {
                    **v,
                    "status": "not_run",
                    "reason": f"{v['op']} is not in --only {','.join(only)}",
                }
            elif kept >= max_variants:
                v = {**v, "status": "not_run", "reason": f"over --max-variants {max_variants}"}
            else:
                kept += 1
        out.append(v)
    return out
