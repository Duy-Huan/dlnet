"""Canonical form of a spec, tree edit distance and op overlap, for `dlnet novelty` (torch free).

Two specs that build the same computation get the same form. Every rewrite below is proved by a
test (`tests/test_novelty_form.py`) that builds both specs with the same seed, copies the weights of
one into the other and compares the outputs; a rewrite that cannot be proved that way is not made.

Rewrites that ARE made:

  nested `seq`        `seq[a, seq[b, c], d]` is `seq[a, b, c, d]`; a bare list is a `seq`; a `seq` of
                      one element is that element
  `rep` repeats       a `rep` with fresh weights (`share` false) is written out as `n` copies of its
                      body in a flat `seq`; a shared `rep` with `n` = 1 is its body
  default parameters  a parameter left out gets the default of the registered op (`OpDef.defaults`)
                      or of the combinator (`res.drop_path`, `par.merge`, `rep.share`, `moe.mode`,
                      `moe.k`, `encdec.dec|width|attention`), so "given" and "left out" agree
  `moe` shorthand     `experts: {"n": 3, "body": b}` is the list `[b, b, b]`
  `par` sum and gate  the branches of a `par` that adds them (`merge` sum) or mixes them with one
                      learned weight each (`merge` gate) are put in the order of their ops, then of
                      their parameters; addition does not care about the order and the gate weights move with them
  `graph` ids         node ids become `n0, n1, ...` by position, and every `from`, `share` and `out`
                      is written out (a missing `from` is the previous node)

Rewrites that are NOT made (so two specs that differ only so are two forms):

  - the order of the branches of a `par` that concatenates (`concat`) or gates two vectors
    (`gated`): the next layer reads the channels in another order, so the output changes (a test
    shows it); the order of the experts of a `moe`, and the order of the nodes of a `graph`
  - a shared `rep` with `n` > 1: it has `n` times fewer weights than the written-out copies
  - equal widths reached by different parameters, two ops that compute alike (`conv_bn_act` with
    `k=1` and a linear layer), the spelling of a number (`2` against `2.0`), a `res` around an
    identity: the form compares the network as written, not every network that computes alike
  - an op that is not in the registry is kept as written (its defaults are unknown)

The tree edit distance is the one of Zhang and Shasha (SIAM J. Comput. 18(6), 1989): ordered
trees, delete / insert / relabel at unit cost, written here from the paper (post-order numbering,
leftmost leaf descendants, key roots, the forest distance recurrences of section 3) and checked
against a brute-force recursion on small random trees (`tests/test_novelty_form.py`). The labels
are the op names (with the mode of a combinator: `par/sum`, `moe/topk`, `encdec/unet`,
`rep/shared`) for the structural distance, or the whole node with its parameters (`full`) for the
distance that also sees widths and kernel sizes; the two numbers are reported apart.
"""

from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

GLUE = frozenset(
    {"act", "norm", "dropout", "tokens", "pos"}
)  # as in study_motifs: not a design choice
STRUCT_DEFAULTS: dict[str, dict] = {
    "res": {"drop_path": 0.0},
    "par": {"merge": "concat"},
    "rep": {"share": False},
    "moe": {"mode": "soft", "k": 2},
    "encdec": {"dec": "unet", "width": 32, "attention": "none"},
}
CHILD_KEYS = {"seq": ("body",), "res": ("body",), "rep": ("body",), "par": ("branches",),
              "moe": ("experts",), "encdec": ("stages",), "graph": ("nodes",)}  # fmt: skip
COMBINATORS = tuple(CHILD_KEYS)


def _dump(x) -> str:
    return json.dumps(x, sort_keys=True, separators=(",", ":"), default=str)


# ---------------------------------------------------------------------------- canonical form


def canonical(spec):
    """The canonical form of a spec (a new structure; the argument is not changed)."""
    return _canon(spec)


def digest(spec) -> str:
    """Short hash of the canonical form: equal for specs that build the same computation."""
    return hashlib.sha1(_dump(canonical(spec)).encode()).hexdigest()[:12]


def _flat(items: list) -> dict:
    """A `seq` of already canonical items: nested sequences flattened, one item unwrapped."""
    body: list = []
    for c in items:
        if isinstance(c, dict) and c.get("op") == "seq":
            body += c["body"]
        else:
            body.append(c)
    return body[0] if len(body) == 1 else {"op": "seq", "body": body}


def _rest(node: dict, drop: tuple) -> dict:
    return {k: copy.deepcopy(v) for k, v in node.items() if k not in drop}


def _canon(node):
    if isinstance(node, list):
        return _flat([_canon(n) for n in node])
    op = node.get("op")
    if op == "seq":
        return _flat([_canon(n) for n in node.get("body", [])])
    if op == "rep":
        return _rep(node)
    if op in ("res", "par", "moe", "encdec"):
        return _combinator(node)
    if op == "graph":
        return _graph(node)
    return _leaf(node)


def _leaf(node: dict) -> dict:
    from .zoo.core import OPS

    o = OPS.get(str(node.get("op")))
    out = _rest(node, ())
    if o is not None:
        out = {**copy.deepcopy(o.defaults), **out}
    return dict(sorted(out.items()))


def _rep(node: dict) -> dict:
    body = _canon(node["body"])
    n = int(node["n"])
    share = bool(node.get("share", False))
    if share and n == 1:
        return body  # one module called once: the body
    if share or n < 1:
        return {
            **_rest(node, ("body", "n", "share")),
            "op": "rep",
            "n": n,
            "body": body,
            "share": share,
        }
    return _flat([copy.deepcopy(body) for _ in range(n)])


def _order(c: dict) -> tuple[str, str]:
    """The place of a branch whose order is free: by its ops first (the labels `ted` compares), then
    by its parameters. Sorted by the parameters first, two networks with the same ops in the same
    places could be put in different orders and get a structural distance above 0."""

    def labels(t: Tree) -> list:
        return [t.label, [labels(k) for k in t.kids]]

    return _dump(labels(tree(c))), _dump(c)


def _combinator(node: dict) -> dict:
    op = str(node["op"])
    key = CHILD_KEYS[op][0]
    out: dict = {**STRUCT_DEFAULTS.get(op, {}), **_rest(node, (key,)), "op": op}
    sub: Any = node.get(key)
    if op == "res":
        out["body"] = _canon(sub)
    elif op == "par":
        out["branches"] = [_canon(b) for b in sub]
        if out["merge"] in ("sum", "gate"):  # addition and one weight per branch: order is free
            out["branches"].sort(key=_order)
    elif op == "moe":
        sub = [sub["body"]] * int(sub["n"]) if isinstance(sub, dict) else sub
        out["experts"] = [_canon(e) for e in sub]
    else:  # encdec
        out["stages"] = [_canon(s) for s in sub]
    return dict(sorted(out.items()))


def _refs(value, ids: dict) -> list:
    items = [value] if isinstance(value, str | int) else list(value or [])
    return [ids.get(str(s), str(s)) for s in items]


def _graph(node: dict) -> dict:
    from .zoo.ops_prim import MERGES

    nodes = node.get("nodes", [])
    ids = {"input": "input"}
    for i, n in enumerate(nodes):
        ids[str(n.get("id", f"n{i}"))] = f"n{i}"
    out, prev = [], "input"
    for i, n in enumerate(nodes):
        nid = f"n{i}"
        body = _rest(n, ("id", "from", "share"))
        how = body.get("op")
        item = body if how in MERGES or how in ("param", "static") else _canon(body)
        item = {**item, "id": nid}
        if how != "param":  # a static node reads param / static nodes only: no `from`, a constant
            item["from"] = _refs(n.get("from", None if how == "static" else prev), ids)
        if n.get("share") is not None:
            item["share"] = ids.get(str(n["share"]), str(n["share"]))
        out.append(dict(sorted(item.items())))
        prev = nid
    last = ids.get(str(node["out"]), str(node["out"])) if "out" in node else prev
    return {**_rest(node, ("nodes", "out")), "op": "graph", "nodes": out, "out": last}


# ---------------------------------------------------------------------------- the tree


@dataclass
class Tree:
    """A node of the canonical tree: `label` (op name and mode), `full` (the node with its
    parameters, children left out), `kids`, `path` in the canonical form, `params`."""

    label: str
    full: str
    kids: list = field(default_factory=list)
    path: str = ""
    params: dict = field(default_factory=dict)

    def size(self) -> int:
        return 1 + sum(k.size() for k in self.kids)


def _label(c: dict) -> str:
    op = c.get("op", "?")
    if op == "par":
        return f"par/{c.get('merge', 'concat')}"
    if op == "moe":
        return f"moe/{c.get('mode', 'soft')}"
    if op == "encdec":
        return f"encdec/{c.get('dec', 'unet')}"
    if op == "rep":
        return "rep/shared" if c.get("share") else "rep"
    return str(op)


def tree(c, path: str = "") -> Tree:
    """The ordered tree of a canonical form."""
    op = str(c.get("op"))
    keys = CHILD_KEYS.get(op, ())
    params = {k: v for k, v in c.items() if k not in keys and k != "op"}
    t = Tree(_label(c), _dump({"op": op, **params}), [], path, params)
    for key in keys:
        sub = c.get(key)
        subs = sub if isinstance(sub, list) else [sub]
        for i, s in enumerate(subs):
            p = f"{path}.{key}" if path else key
            p = f"{p}.{i}" if isinstance(sub, list) else p
            if op == "graph":
                kid = tree({k: v for k, v in s.items() if k not in ("id", "from", "share")}, p)
                wiring = {k: s[k] for k in ("from", "share") if k in s}
                kid.full += _dump(wiring)
                kid.params = {**kid.params, **wiring}
            else:
                kid = tree(s, p)
            t.kids.append(kid)
    return t


# ---------------------------------------------------------------------------- ops and pairs


def _leaves(c) -> list[str]:
    from .zoo.core import _MERGE_NAMES

    op = str(c.get("op"))
    if op == "graph":
        out: list[str] = []
        for n in c["nodes"]:
            body = {k: v for k, v in n.items() if k not in ("id", "from", "share")}
            if body.get("op") not in _MERGE_NAMES:
                out += _leaves(body)
        return out
    keys = CHILD_KEYS.get(op)
    if keys is None:
        return [op]
    sub = c.get(keys[0])
    return [o for s in (sub if isinstance(sub, list) else [sub]) for o in _leaves(s)]


def ops(c) -> set[str]:
    """The ops of a canonical form, the glue every network has (`act`, `norm`, ...) left out."""
    return {o for o in _leaves(c) if o not in GLUE}


def pairs(c) -> set[str]:
    """`a -> b`: b follows a in the order of the form, the glue skipped (as `study motifs`)."""
    seq = [o for o in _leaves(c) if o not in GLUE]
    return {f"{a} -> {b}" for a, b in pairwise(seq)}


def overlap(a: set, b: set) -> dict:
    """The numbers of two sets, apart: shared, only in a, only in b, union and Jaccard."""
    union = len(a | b)
    return {"shared": len(a & b), "only_a": len(a - b), "only_b": len(b - a), "union": union,
            "jaccard": round(len(a & b) / union, 4) if union else 1.0}  # fmt: skip


# ---------------------------------------------------------------------------- tree edit distance


def _post(t: Tree, full: bool):
    """Post-order nodes, their labels and the post-order index of each leftmost leaf descendant."""
    nodes: list[Tree] = []
    left: list[int] = []

    def rec(n: Tree) -> int:
        first = None
        for k in n.kids:
            lk = rec(k)
            first = lk if first is None else first
        nodes.append(n)
        left.append(len(nodes) - 1 if first is None else first)
        return left[-1]

    rec(t)
    labels = [n.full if full else n.label for n in nodes]
    return nodes, labels, left


def _keyroots(left: list[int]) -> list[int]:
    seen: dict[int, int] = {}
    for i, lft in enumerate(left):
        seen[lft] = i
    return sorted(seen.values())


class _Zs:
    """Zhang-Shasha tables of two trees (unit costs)."""

    def __init__(self, a: Tree, b: Tree, full: bool):
        self.A, self.la, self.lfa = _post(a, full)
        self.B, self.lb, self.lfb = _post(b, full)
        self.td = [[0] * len(self.B) for _ in self.A]
        for i in _keyroots(self.lfa):
            for j in _keyroots(self.lfb):
                self.forest(i, j, fill=True)

    def forest(self, i: int, j: int, fill: bool = False):
        """Forest distances of the subtrees at i and j; `fill` stores the tree distances."""
        li, lj = self.lfa[i], self.lfb[j]
        m, n = i - li + 2, j - lj + 2
        fd = [[0] * n for _ in range(m)]
        for x in range(1, m):
            fd[x][0] = x
        for y in range(1, n):
            fd[0][y] = y
        for x in range(1, m):
            xi = li + x - 1
            for y in range(1, n):
                yj = lj + y - 1
                best = min(fd[x - 1][y] + 1, fd[x][y - 1] + 1)
                if self.lfa[xi] == li and self.lfb[yj] == lj:
                    fd[x][y] = min(best, fd[x - 1][y - 1] + (self.la[xi] != self.lb[yj]))
                    if fill:
                        self.td[xi][yj] = fd[x][y]
                else:
                    fd[x][y] = min(best, fd[self.lfa[xi] - li][self.lfb[yj] - lj] + self.td[xi][yj])
        return fd

    def distance(self) -> int:
        return self.td[-1][-1]

    def mapping(self, i: int, j: int, pairs_: list, gone: list, added: list) -> None:
        """Back-track the optimal edit of the subtrees at i and j: matched, removed, added nodes."""
        fd = self.forest(i, j)
        li, lj = self.lfa[i], self.lfb[j]
        x, y = i, j
        while x >= li or y >= lj:
            if x < li:
                added.append(y)
                y -= 1
                continue
            if y < lj:
                gone.append(x)
                x -= 1
                continue
            fx, fy = x - li + 1, y - lj + 1
            if fd[fx][fy] == fd[fx - 1][fy] + 1:
                gone.append(x)
                x -= 1
            elif fd[fx][fy] == fd[fx][fy - 1] + 1:
                added.append(y)
                y -= 1
            elif self.lfa[x] == li and self.lfb[y] == lj:
                pairs_.append((x, y))
                x -= 1
                y -= 1
            else:
                self.mapping(x, y, pairs_, gone, added)
                x, y = self.lfa[x] - 1, self.lfb[y] - 1


def ted(a: Tree, b: Tree, full: bool = False) -> int:
    """Tree edit distance (Zhang and Shasha 1989), unit costs; `full` compares the whole node."""
    return _Zs(a, b, full).distance()


def lower_bound(a: Tree, b: Tree) -> int:
    """A lower bound of `ted` on the op labels: the larger tree minus the labels they share."""
    count: dict[str, int] = {}
    for n in _post(a, False)[0]:
        count[n.label] = count.get(n.label, 0) + 1
    common = 0
    for n in _post(b, False)[0]:
        if count.get(n.label, 0) > 0:
            count[n.label] -= 1
            common += 1
    return max(a.size(), b.size()) - common


def _match(a: Tree, b: Tree):
    z = _Zs(a, b, False)
    pr: list = []
    gone: list = []
    added: list = []
    z.mapping(len(z.A) - 1, len(z.B) - 1, pr, gone, added)
    return z, sorted(pr), sorted(gone), sorted(added)


def script(a: Tree, b: Tree) -> tuple[int, list[tuple]]:
    """`(distance, edits)`: one edit per unit of the distance, `(kind, label in a, label in b, path)`
    with kind `replace`, `remove` (a node of `a`, path in `a`) or `add` (a node of `b`, path in `b`)."""
    z, pr, gone, added = _match(a, b)
    edits = [("replace", z.A[x].label, z.B[y].label, z.A[x].path)
             for x, y in pr if z.A[x].label != z.B[y].label]  # fmt: skip
    edits += [("remove", z.A[x].label, None, z.A[x].path) for x in gone]
    edits += [("add", None, z.B[y].label, z.B[y].path) for y in added]
    return z.distance(), edits


def param_changes(a: Tree, b: Tree) -> list[tuple]:
    """Nodes that the structural edit matches (same op) whose parameters differ:
    `(op, path in a, {parameter: (value in a, value in b)})`."""
    z, pr, _, _ = _match(a, b)
    out = []
    for x, y in pr:
        pa, pb = z.A[x].params, z.B[y].params
        if z.A[x].label == z.B[y].label and z.A[x].full != z.B[y].full:
            diff = {k: (pa.get(k), pb.get(k)) for k in sorted(set(pa) | set(pb))
                    if pa.get(k) != pb.get(k)}  # fmt: skip
            out.append((z.A[x].label, z.A[x].path, diff))
    return out
