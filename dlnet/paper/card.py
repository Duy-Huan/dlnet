"""Load, validate and read a paper card (YAML) into a zoo spec."""

from __future__ import annotations

import json
import re
from pathlib import Path

from ..cli_util import CliError, ascii_letters

MERGES = (
    "concat",
    "add",
    "mul",
    "sub",
    "div",
    "maximum",
    "minimum",
    "matmul",
    "stack",
    "attention",
    "where",
    "pow2",
    "complex",
    "mha",
    "einsum",
    "linear_fn",
    "conv_fn",
    "compare",
)  # nodes with several inputs (dlnet/zoo/ops_prim.py)
TOP = {
    "paper",
    "official",
    "input",
    "head",
    "classes",
    "dropout",
    "architecture",
    "blocks",
    "training",
    "tolerance",
    "head_ref",
}
NODE = {
    "id",
    "from",
    "module",
    "repeats",
    "args",
    "ref",
    "share",
}  # ref: the layer name in the authors' model (import)


class CardError(ValueError):
    """The card is not valid; the message says where."""


def load(path) -> dict:
    """Read a card (.yaml / .yml / .json) and validate its structure."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        try:
            card = json.loads(text)
        except json.JSONDecodeError as e:
            raise CardError(
                f"{path}: not valid JSON (line {e.lineno}, column {e.colno}): {e.msg}"
            ) from e
    else:
        try:
            import yaml
        except ImportError:
            raise CliError(
                "paper cards in YAML need PyYAML: pip install pyyaml (or write the card as .json)",
                error_id="E-PAPER-NEEDS-YAML",
            ) from None
        try:
            card = yaml.safe_load(text)
        except yaml.YAMLError as e:
            mark = getattr(e, "problem_mark", None)
            where = f"line {mark.line + 1}, column {mark.column + 1}" if mark else "unknown line"
            problem = getattr(e, "problem", None) or "invalid YAML"
            raise CardError(f"{path}: not valid YAML ({where}): {problem}") from e
    if not isinstance(card, dict):
        raise CardError(f"{path}: a card is a mapping with the keys {sorted(TOP)}")
    card["_path"] = str(path)
    validate(card)
    _load_constants(card, path)
    return card


def _load_constants(card, path) -> None:
    """Large constants of `static` nodes stored next to the card (<card>.constants.npz)."""
    import numpy as np

    cache = {}
    for nodes in [card.get("architecture") or [], *(card.get("blocks") or {}).values()]:
        for n in nodes:
            if n.get("module") != "static":
                continue
            for t in (n.get("args") or {}).get("tensors", []):
                ref = t.get("npz")
                if ref is None:
                    continue
                f = Path(path).parent / ref["file"]
                if f not in cache:
                    if not f.exists():
                        raise CardError(
                            f"{f} not found: the constants of this card are stored there"
                        )
                    cache[f] = np.load(f)
                t["value"] = cache[f][ref["key"]]
                del t["npz"]


def _nodes(nodes, where, blocks):
    if not isinstance(nodes, list) or not nodes:
        raise CardError(f"{where}: a non-empty list of nodes is needed")
    seen = {"input"}
    for i, n in enumerate(nodes):
        at = f"{where}[{i}]"
        if not isinstance(n, dict) or "module" not in n:
            raise CardError(f"{at}: every node is a mapping with at least `module`")
        unknown = set(n) - NODE
        if unknown:
            raise CardError(f"{at}: unknown key(s) {sorted(unknown)}; a node has {sorted(NODE)}")
        nid = str(n.get("id", f"n{i}"))
        if nid in seen:
            raise CardError(f"{at}: id {nid!r} is used twice")
        src = n.get("from")
        for s in [] if src is None else ([src] if isinstance(src, str | int) else src):
            if str(s) not in seen:
                raise CardError(f"{at} ({nid}): `from: {s}` is not a node defined above it")
        if not isinstance(n.get("args", {}), dict):
            raise CardError(f"{at} ({nid}): `args` is a mapping of the module's parameters")
        if (
            n["module"] in MERGES
            and n["module"] not in ("mha", "einsum")
            and (src is None or isinstance(src, str | int) or len(src) < 2)
        ):
            raise CardError(f"{at} ({nid}): {n['module']} needs `from: [a, b, ...]`")
        seen.add(nid)


def validate(card: dict) -> None:
    unknown = {k for k in card if not k.startswith("_")} - TOP
    if unknown:
        raise CardError(f"unknown top-level key(s) {sorted(unknown)}; a card has {sorted(TOP)}")
    paper = card.get("paper")
    if not isinstance(paper, dict) or not paper.get("name"):
        raise CardError("`paper.name` is required")
    off = card.get("official")
    if off is not None:
        for k in ("repo", "commit", "entry"):
            if not off.get(k):
                raise CardError(
                    f"`official.{k}` is required (the authors' repository, the pinned commit, file.py:Class)"
                )
        if ":" not in off["entry"]:
            raise CardError("`official.entry` is written path/to/file.py:ClassName")
    if "architecture" not in card and off is None:
        raise CardError(
            "a card needs `architecture` (the network) or `official` (the authors' code), or both"
        )
    inp = card.get("input")
    if not isinstance(inp, dict) or "kind" not in inp or "dims" not in inp:
        raise CardError("`input: {kind: map|ser|vec|seq|..., dims: [...]}` is required")
    blocks = card.get("blocks") or {}
    for name, nodes in blocks.items():
        _nodes(nodes, f"blocks.{name}", blocks)
    if "architecture" in card:
        _nodes(card["architecture"], "architecture", blocks)


def slug(card) -> str:
    return re.sub(r"[^a-z0-9]+", "_", ascii_letters(card["paper"]["name"]).lower()).strip("_")


def level(card) -> str:
    """Fidelity level: A (authors' class), B (verified against it), C (from the paper only)."""
    fid = fidelity(card)
    if fid and fid.get("level") in ("A", "B"):
        return fid["level"]
    return "A" if "architecture" not in card else "C"


def fidelity_path(card) -> Path:
    p = Path(card["_path"])
    return p.with_name(p.stem + ".fidelity.json")


def fidelity(card) -> dict | None:
    p = fidelity_path(card)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


# -------------------------------------------------------------------------- card -> spec


def _node_spec(n, blocks, stack=()):
    module, args, reps = n["module"], dict(n.get("args") or {}), int(n.get("repeats", 1))
    if module in MERGES or module in ("param", "static"):
        body = {"op": module, **args}
    elif module in blocks:
        if module in stack:
            raise CardError(f"block {module!r} uses itself")
        nodes = [{**b, "args": _subst(b.get("args") or {}, args, module)} for b in blocks[module]]
        nodes = [{**b, "repeats": _subst(b.get("repeats", 1), args, module)} for b in nodes]
        body = _graph_spec(nodes, blocks, (*stack, module))
    else:
        body = {"op": module, **args}
    if reps > 1:
        body = {"op": "rep", "n": reps, "body": body}
    out = {k: n[k] for k in ("id", "from", "share") if k in n}
    return {**out, **body}


def _subst(value, env, block):
    """Block parameters: a string "$dim" or "$dim * 4" in a block is computed from the args the
    block is used with (numbers, names, + - * // only)."""
    import ast
    import operator

    if isinstance(value, dict):
        return {k: _subst(v, env, block) for k, v in value.items()}
    if isinstance(value, list):
        return [_subst(v, env, block) for v in value]
    if not (isinstance(value, str) and value.startswith("$")):
        return value
    ops = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
    }

    def ev(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, int | float):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise CardError(
                    f"block {block!r} uses ${n.id}, which is not in the args it is called with {sorted(env)}"
                )
            return env[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in ops:
            return ops[type(n.op)](ev(n.left), ev(n.right))
        raise CardError(
            f"block {block!r}: {value!r} is not a simple expression (numbers, names, + - * //)"
        )

    try:
        return ev(ast.parse(value.replace("$", ""), mode="eval").body)
    except SyntaxError:
        raise CardError(f"block {block!r}: cannot read {value!r}") from None


def _graph_spec(nodes, blocks, stack=()):
    return {"op": "graph", "nodes": [_node_spec(n, blocks, stack) for n in nodes]}


def to_arch(card: dict, out_dim: int | None = None) -> dict:
    """The zoo candidate of a card: {"spec", "input", "head", "out_dim", "family", ...}."""
    if "architecture" not in card:
        raise CardError(
            "this card has no `architecture` (level A: the authors' class is the network)"
        )
    tr = card.get("training") or {}
    k = out_dim or card.get("classes")
    if not k:
        raise CardError("the number of outputs is needed: `classes:` in the card or --classes")
    return {
        "family": f"paper_{slug(card)}",
        "spec": _graph_spec(card["architecture"], card.get("blocks") or {}),
        "input": {"kind": card["input"]["kind"], "dims": list(card["input"]["dims"])},
        "head": card.get("head", "cls"),
        "out_dim": int(k),
        "dropout": float(card.get("dropout", 0.0)),
        "origin": f"paper:{card['paper']['name']}",
        "lr": float(tr.get("lr", 1e-3)),
        "wd": float(tr.get("weight_decay", 1e-4)),
        "batch": int(tr.get("batch", 64)),
    }


def reported(card, key):
    for r in card["paper"].get("reported") or []:
        if key in r:
            return r[key]
    return None


def check(card: dict, out_dim: int | None = None) -> dict:
    """Static check of a card: every node's shape, the parameter count against the paper's.
    Returns {"ok", "level", "params", "reported_params", "params_diff", "nodes", "issues"}."""
    from .. import zoo
    from ..zoo import core

    res = {"name": card["paper"]["name"], "level": level(card), "issues": [], "nodes": []}
    if "architecture" not in card:
        res.update(
            ok=True,
            params=None,
            note="level A: the network is the authors' class; nothing to check statically",
        )
        return res
    try:
        arch = to_arch(card, out_dim)
        kind, dims = arch["input"]["kind"], tuple(arch["input"]["dims"])
        nodes = arch["spec"]["nodes"]
        for i, n in enumerate(nodes):  # shapes node by node: the first failing node is named
            info = core.check({"op": "graph", "nodes": nodes[: i + 1]}, kind, dims)
            res["nodes"].append(
                {"id": str(n.get("id", f"n{i}")), "kind": info["kind"], "shape": list(info["dims"])}
            )
        model = zoo.build_model(arch)
        res["params"] = zoo.count_params(model)
    except (ValueError, KeyError, TypeError) as e:
        res.update(ok=False, params=None)
        res["issues"].append(str(e))
        return res
    rp = reported(card, "params")
    res["reported_params"] = rp
    if rp:
        diff = (res["params"] - rp) / rp
        res["params_diff"] = round(diff, 4)
        tol = float(card.get("tolerance", 0.02))
        if abs(diff) > tol:
            res["issues"].append(
                f"{res['params']:,} parameters, the paper reports {rp:,} ({diff:+.1%}, tolerance {tol:.0%}): "
                "a block is probably read differently from the paper"
            )
    res["ok"] = not res["issues"]
    return res


# ----------------------------------------------------------------------- authors' code
