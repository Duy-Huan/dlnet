"""Motifs: stem, stage and block patterns as units of mutation and crossover (v2.14.0).

The grammar of `space.py` changes ONE op at a time. In a large library a good network is often a
small number of ops that only work together (a stem, a stage of 2-3 blocks). A motif is that
unit, read off the spec tree of a top-level sequential body:

  stem    the first element of the body (patchify, convolution, embedding)
  stage   an element that is itself a sequence (one resolution level or token-mixing level)
  block   any other element of the body, or any element inside a stage

`Library` keeps the motifs of the networks that scored well (the winners of this run or of a
results store) with their best score and count; `mutate` replaces a motif by one of the same kind
or inserts a stage; `crossover` swaps whole stages between two parents. Every child is a spec:
the caller validates it with `core.check` like any other candidate (`space._candidate`).

Design (DLNet's own; there is no paper for it). The idea that cells/stages are the unit of
search follows NASNet-style cell spaces (Zoph et al., arXiv:1707.07012) and hierarchical
representations (Liu et al., arXiv:1711.00436); nothing here was checked against their code.
"""

from __future__ import annotations

import copy

import numpy as np

from .core import signature

KINDS = ("stem", "stage", "block")


def _is_seq(node) -> bool:
    return isinstance(node, dict) and node.get("op") == "seq" and isinstance(node.get("body"), list)


def positions(spec) -> list[tuple[tuple, str, dict]]:
    """(path, kind, node) of every motif of a spec; the path indexes the bodies from the top."""
    if not _is_seq(spec):
        return []
    out: list[tuple[tuple, str, dict]] = []
    for i, el in enumerate(spec["body"]):
        if _is_seq(el):
            out.append(((i,), "stage", el))
            out += [((i, j), "block", b) for j, b in enumerate(el["body"])]
        else:
            out.append(((i,), "stem" if i == 0 else "block", el))
    return out


def extract(spec) -> list[tuple[str, dict]]:
    return [(k, n) for _, k, n in positions(spec)]


class Library:
    """Motifs of good networks: signature -> {kind, node, score, count}."""

    def __init__(self):
        self.items: dict[str, dict] = {}

    def add_motif(self, kind: str, node: dict, score: float) -> None:
        if kind not in KINDS:
            raise ValueError(f"unknown motif kind {kind!r} (use one of {', '.join(KINDS)})")
        sig = f"{kind}:{signature(node)}"
        old = self.items.get(sig)
        if old:
            old["score"], old["count"] = max(old["score"], float(score)), old["count"] + 1
        else:
            self.items[sig] = {"sig": sig, "kind": kind, "node": copy.deepcopy(node),
                               "score": float(score), "count": 1}  # fmt: skip

    def add_spec(self, spec, score: float) -> None:
        for kind, node in extract(spec):
            self.add_motif(kind, node, score)

    def of_kind(self, kind: str) -> list[dict]:
        return sorted((m for m in self.items.values() if m["kind"] == kind),
                      key=lambda m: (m["score"], m["sig"]))  # fmt: skip

    def sample(self, kind: str, rng) -> dict | None:
        """A motif of `kind`, drawn with weight = rank by score (1 = worst): scale-free."""
        pool = self.of_kind(kind)
        if not pool:
            return None
        w = np.arange(1, len(pool) + 1, dtype=float)
        return copy.deepcopy(pool[int(rng.choice(len(pool), p=w / w.sum()))]["node"])

    def top(self, n: int) -> list[dict]:
        return sorted(self.items.values(), key=lambda m: (-m["score"], m["sig"]))[:n]

    def to_json(self) -> dict:
        return {"motifs": sorted(self.items.values(), key=lambda m: m["sig"])}

    @classmethod
    def from_json(cls, d: dict) -> Library:
        lib = cls()
        for m in d.get("motifs", []):
            lib.items[m["sig"]] = copy.deepcopy(m)
        return lib


def _put(spec, path: tuple, node):
    new = copy.deepcopy(spec)
    cur = new
    for p in path[:-1]:
        cur = cur["body"][p]
    cur["body"][path[-1]] = copy.deepcopy(node)
    return new


def mutate(spec, lib: Library, rng):
    """Replace one motif by a library motif of the same kind (`motif_replace`), or insert a stage
    after the stem (`motif_insert`). Returns (new spec, how) or None if nothing applies."""
    pos = positions(spec)
    if not pos or not lib.items:
        return None
    stages = lib.of_kind("stage")
    if stages and rng.random() < 0.3:
        node = lib.sample("stage", rng)
        at = int(rng.integers(1, len(spec["body"]) + 1))
        new = copy.deepcopy(spec)
        new["body"].insert(at, node)
        return new, "motif_insert"
    for k in rng.permutation(len(pos)):
        path, kind, old = pos[int(k)]
        node = lib.sample(kind, rng)
        if node is not None and node != old:
            return _put(spec, path, node), "motif_replace"
    return None


def crossover(a, b, rng):
    """Child = parent `a` with one of its stages replaced by a stage of `b`; None if impossible."""
    sa = [p for p, k, _ in positions(a) if k == "stage"]
    sb = [n for _, k, n in positions(b) if k == "stage"]
    if not sa or not sb:
        return None
    path = sa[int(rng.integers(len(sa)))]
    child = _put(a, path, sb[int(rng.integers(len(sb)))])
    return child if child != a else None
