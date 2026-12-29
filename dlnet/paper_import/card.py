"""The card itself: draft, YAML, rebuild check and weight copy."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .. import paper
from . import tables
from .errors import ImportUnsupported
from .graph import nodes_of


def draft(
    official: dict,
    root,
    kind: str,
    dims,
    name: str,
    classes: int | None = None,
    meta: dict | None = None,
    out_path=None,
) -> str:
    """YAML text of a card drafted from the authors' model (see module docstring)."""
    card = {
        "paper": {"name": name},
        "official": official,
        "input": {"kind": kind, "dims": list(dims)},
        "_path": "draft",
    }
    model = paper._official_class(card, root)(**(official.get("init_args") or {})).eval()
    nodes, head, head_ref = nodes_of(model, classes, example_input(kind, dims))
    if out_path is not None:
        externalize_constants(nodes, out_path)
    # tied: the last layer is an earlier one called again; it stays a node and shares its weights
    tied = not head and "share" in nodes[-1] and nodes[-1].get("args", {}).get("out") == classes
    if not head and not tied:
        raise ImportUnsupported(
            "no final Linear onto `--classes` was found: give --classes, or write the head by hand"
        )
    lines = [
        f"# {name}: drafted by `dlnet paper import` from {official['repo']} @ {official['commit']}",
        f"# ({official['entry']}). A draft is a claim: `dlnet paper verify` compares it with that code.",
        "paper:",
        f"  name: {_flow(name)}",
    ]
    for k, v in (meta or {}).items():
        if v:
            lines.append(f"  {k}: {_flow(v)}")
    lines += [
        "  reported: []          # fill in from the paper: {dataset, metric, value, protocol}, {params: N}",
        "",
    ]
    lines += [
        "official:",
        f"  repo: {_flow(official['repo'])}",
        f"  commit: {_flow(official['commit'])}",
        f"  entry: {_flow(official['entry'])}",
    ]
    if official.get("init_args"):
        lines.append(f"  init_args: {_flow(official['init_args'])}")
    for k in ("method", "sys_path", "stub_modules", "input_ops", "output_ops"):
        if official.get(k):
            lines.append(f"  {k}: {_flow(official[k])}")
    lines += [
        "",
        f"input: {{kind: {kind}, dims: {list(dims)}}}",
        f"head: {'cls' if head else 'none'}",
        f"classes: {classes}",
        *([f"head_ref: {_flow(head_ref)}"] if head_ref else []),
        "",
        "architecture:",
    ]
    lines += [f"  - {_flow(n)}" for n in nodes]
    return "\n".join(lines) + "\n"


def externalize_constants(nodes, out_path) -> None:
    """Move the values of large constants (an attention mask, an index table) out of the card into
    <card>.constants.npz next to it; paper.load reads them back."""
    import numpy as np

    out_path = Path(out_path)
    side = out_path.with_name(out_path.stem + ".constants.npz")
    arrays = {}
    for n in nodes:
        if n.get("module") != "static":
            continue
        for j, t in enumerate(n["args"]["tensors"]):
            if "value" in t and np.asarray(t["value"]).size > tables.SIDECAR_MIN:
                key = f"{n['id']}_t{j}"
                arrays[key] = np.asarray(t.pop("value"))
                t["npz"] = {"file": side.name, "key": key}
    if arrays:
        np.savez_compressed(side, **arrays)


def _flow(v) -> str:
    """YAML flow style that reads back as the same value (null, floats with a dot, quoted strings)."""
    import json
    import math
    import re

    if hasattr(v, "tolist") and not isinstance(v, list | tuple):  # a numpy array or number
        v = v.tolist()
    if isinstance(v, dict):
        return "{" + ", ".join(f"{k}: {_flow(x)}" for k, x in v.items()) + "}"
    if isinstance(v, list | tuple):
        return "[" + ", ".join(_flow(x) for x in v) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if v is None:
        return "null"
    if isinstance(v, float):
        if math.isnan(v):
            return ".nan"
        if math.isinf(v):
            return ".inf" if v > 0 else "-.inf"
        r = repr(v)
        return r.replace("e", ".0e") if "e" in r and "." not in r else r  # YAML 1.1 needs the dot
    if isinstance(v, int):
        return str(v)
    s = str(v)
    plain = re.fullmatch(r"[A-Za-z_][A-Za-z0-9_./-]*", s) and s.lower() not in (
        "true",
        "false",
        "null",
        "yes",
        "no",
        "on",
        "off",
        "none",
    )
    return s if plain else json.dumps(s)


def example_input(kind: str, dims, batch: int = 2) -> torch.Tensor:
    """A random input of the card's kind (integer ids for `ids`)."""
    if kind == "ids":
        return torch.stack([torch.randint(0, int(c), (batch,)) for c in dims], 1)
    return torch.randn(batch, *[int(d) for d in dims])


def card_of(
    model: nn.Module, kind: str, dims, classes: int | None = None, name: str = "imported"
) -> dict:
    """The card (as a dict) drafted from an nn.Module instance."""
    nodes, head, head_ref = nodes_of(model, classes, example_input(kind, dims))
    card = {"paper": {"name": name}, "input": {"kind": kind, "dims": list(dims)},
            "architecture": nodes, "head": "cls" if head else "none"}  # fmt: skip
    if classes:
        card["classes"] = classes
    if head_ref:
        card["head_ref"] = head_ref
    return card


def rebuild_check(
    model: nn.Module, kind: str, dims, classes: int | None = None, tol: float = 1e-5
) -> dict:
    """Import `model`, build the card's network, copy the weights, compare outputs (in memory).

    The same test as `dlnet paper verify`, without a repository checkout: level "B" when the
    parameter counts are equal and the outputs agree within tol x max(1, |y|)."""
    from .. import zoo

    card = card_of(model, kind, dims, classes)
    arch = paper.to_arch(card, classes or 1)
    mine = zoo.build_model(arch).eval()
    res = {"nodes": len(card["architecture"]), "params_official": sum(p.numel() for p in model.parameters()),
           "params_card": sum(p.numel() for p in mine.parameters())}  # fmt: skip
    copied = copy_weights(model, mine, card)
    res.update(copied)
    if copied["unmatched_official"] or copied["unmatched_card"]:
        return {
            **res,
            "level": "C",
            "max_abs_diff": None,
            "reason": "the two networks do not hold the same tensors",
        }
    x = example_input(
        kind, dims, batch=3
    )  # another batch size than the import run: nothing may depend on it
    with torch.no_grad():
        ya, yb = model(x), mine(x)
    if ya.shape != yb.shape:
        return {
            **res,
            "level": "C",
            "max_abs_diff": None,
            "reason": f"output shapes differ: {tuple(ya.shape)} vs {tuple(yb.shape)}",
        }
    diff = float((ya - yb).abs().max())
    ok = (
        diff <= tol * max(1.0, float(ya.abs().max()))
        and res["params_official"] == res["params_card"]
    )
    return {**res, "level": "B" if ok else "C", "max_abs_diff": diff}


def _tensors(model: nn.Module, ref) -> list:
    """The tensors (parameters, then buffers, without counters) behind a layer name or a list of
    parameter / buffer names of the authors' model."""
    out = []
    for r in [ref] if isinstance(ref, str) else ref:
        try:
            sub = model.get_submodule(r)
        except AttributeError:
            sub = None
        if isinstance(sub, nn.Module):
            out += [
                (f"{r}.{k}", v)
                for k, v in sub.state_dict().items()
                if not k.endswith("num_batches_tracked")
            ]
        else:
            owner, _, attr = r.rpartition(".")
            out.append((r, getattr(model.get_submodule(owner) if owner else model, attr)))
    return out


def copy_weights(ref: nn.Module, mine: nn.Module, card: dict | None = None, ignore=()) -> dict:
    """Copy the authors' tensors into the card's network.

    Imported cards name, for every node, the layer of the authors' model it was written from
    (`ref`; `head_ref` for the classifier): each node's tensors are taken from that layer, in order,
    shapes checked. Cards written by hand fall back to the first unused tensor of the same shape,
    in order. Returns the tensors left without a partner on either side."""
    from ..zoo.core import Graph

    graph = next((m for m in mine.modules() if isinstance(m, Graph)), None)
    nodes = (card or {}).get("architecture") or []
    if (
        graph is not None
        and nodes
        and any("ref" in n for n in nodes)
        and len(graph.mods) == len(nodes)
    ):
        used, unmatched_card, sd = set(), [], {}
        pairs = [(graph.mods[i], n.get("ref")) for i, n in enumerate(nodes)]
        head = getattr(mine, "head", None)
        if card.get("head_ref") and head is not None:
            pairs.append((head, card["head_ref"]))
        for mod, r in pairs:
            mine_t = [
                (k, v) for k, v in mod.state_dict().items() if not k.endswith("num_batches_tracked")
            ]
            if not mine_t:
                continue
            if r is None:
                unmatched_card += [k for k, _ in mine_t]
                continue
            theirs = _tensors(ref, r)
            rel = {k[len(r) + 1 :]: (k, v) for k, v in theirs} if isinstance(r, str) else {}
            if rel and set(rel) == {
                k for k, _ in mine_t
            }:  # same names (a ported library layer): by name
                theirs = [rel[k] for k, _ in mine_t]

            def same(
                a, b
            ):  # a scalar parameter is written with shape [1] (a graph param needs an axis)
                return a.shape == b.shape or (a.dim() == 0 and tuple(b.shape) == (1,))

            if len(theirs) != len(mine_t) or not all(
                same(rv, v) for (_, rv), (_, v) in zip(theirs, mine_t, strict=True)
            ):
                unmatched_card += [
                    f"{r}: {[tuple(v.shape) for _, v in mine_t]} vs {[tuple(v.shape) for _, v in theirs]}"
                ]
                continue
            for (k, v), (rk, rv) in zip(mine_t, theirs, strict=True):
                sd[id(v)] = (v, rv.reshape(v.shape))
                used.add(rk)
        # every learned parameter must have a place in the card; a buffer the forward pass does not
        # read (an index table kept next to the constant actually used) is not a weight
        unmatched_official = [
            k
            for k, _ in ref.named_parameters()
            if k not in used and not k.startswith(tuple(ignore))
        ]
        if not unmatched_card and not unmatched_official:
            with torch.no_grad():
                for v, rv in sd.values():
                    v.copy_(rv)
        return {
            "unmatched_official": unmatched_official[:10],
            "unmatched_card": unmatched_card[:10],
        }
    a = {k: v for k, v in ref.state_dict().items() if not k.endswith("num_batches_tracked")}
    b = {k: v for k, v in mine.state_dict().items() if not k.endswith("num_batches_tracked")}
    free, mapping, unmatched = list(b), {}, []
    for k, v in a.items():
        hit = next((m for m in free if b[m].shape == v.shape), None)
        if hit is None:
            unmatched.append(k)
        else:
            mapping[hit] = v
            free.remove(hit)
    if not unmatched and not free:
        mine.load_state_dict({**mine.state_dict(), **mapping})
    return {"unmatched_official": unmatched[:10], "unmatched_card": free[:10]}


def to_yaml(card: dict, out_path=None) -> str:
    """YAML text of a card dict (as `card_of` returns); with `out_path`, large constants go to the
    sidecar <card>.constants.npz (externalize_constants)."""
    import copy

    card = copy.deepcopy(card)
    if out_path is not None:
        externalize_constants(card["architecture"], out_path)
    lines = ["paper:", f"  name: {_flow(card['paper']['name'])}", ""]
    if card.get("official"):
        lines += ["official:"] + [f"  {k}: {_flow(v)}" for k, v in card["official"].items()] + [""]
    lines.append(f"input: {_flow(card['input'])}")
    for k in ("head", "classes", "head_ref"):
        if card.get(k) is not None:
            lines.append(f"{k}: {_flow(card[k])}")
    lines += ["", "architecture:"] + [f"  - {_flow(n)}" for n in card["architecture"]]
    return "\n".join(lines) + "\n"
