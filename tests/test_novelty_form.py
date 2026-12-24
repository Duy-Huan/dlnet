"""Canonical form of a spec and the tree edit distance (dlnet/novelty_form.py).

A rewrite is only a rewrite when two specs that the form maps to one tree build the SAME
computation: here both are built with the same seed, the weights of one are copied into the other
and the outputs must agree. A rewrite without such a test does not belong in the form.
"""

from __future__ import annotations

import functools
import itertools
import random

import pytest
import torch

from dlnet import novelty_form as nf
from dlnet.zoo import core
from dlnet.zoo.core_blocks import Par

N = lambda op, **p: {"op": op, **p}
S = lambda *b: {"op": "seq", "body": list(b)}


def model(spec, kind, dims, out=3):
    torch.manual_seed(0)
    return core.build_model({"spec": spec, "input": {"kind": kind, "dims": list(dims)},
                             "head": "cls", "out_dim": out}).eval()  # fmt: skip


def copy_weights(a, b):
    pa, pb = list(a.parameters()), list(b.parameters())
    assert [tuple(p.shape) for p in pa] == [tuple(p.shape) for p in pb], "parameter lists differ"
    with torch.no_grad():
        for x, y in zip(pa, pb, strict=True):
            y.copy_(x)
    for x, y in zip(a.buffers(), b.buffers(), strict=True):
        y.copy_(x)


def same_output(sa, sb, kind, dims, tol=1e-6):
    """Both specs, the same weights, the same input: the same output."""
    a, b = model(sa, kind, dims), model(sb, kind, dims)
    copy_weights(a, b)
    x = torch.randn(4, *dims, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        ya, yb = a(x), b(x)
    assert torch.allclose(ya, yb, atol=tol), float((ya - yb).abs().max())


def assert_rewrite(sa, sb, kind, dims):
    assert nf.canonical(sa) == nf.canonical(sb), "the form must map them to one tree"
    same_output(sa, sb, kind, dims)


L1, L2, L3 = (N("linear_act", out=16, act="gelu"), N("linear_act", out=8, act="relu"),
              N("linear_act", out=8, act="gelu"))  # fmt: skip
V = ("vec", (12,))


# ----------------------------------------------------------------------------- the rewrites


def test_nested_seq_is_flat():
    assert_rewrite(S(L1, S(L2, L3)), S(L1, L2, L3), *V)
    assert_rewrite(S(S(L1), L2), [L1, L2], *V)  # a bare list is a seq; a seq of one is its element


def test_seq_of_one_is_its_element():
    assert_rewrite(S(L1), L1, *V)
    assert_rewrite(S(S(L1, L2)), S(L1, L2), *V)


def test_rep_is_written_out():
    assert_rewrite(N("rep", n=3, body=L3), S(L3, L3, L3), "vec", (8,))
    assert_rewrite(N("rep", n=2, body=S(N("norm", norm="layer"), L3)),
                   S(N("norm", norm="layer"), L3, N("norm", norm="layer"), L3), "vec", (8,))  # fmt: skip
    assert_rewrite(N("rep", n=1, body=L3), L3, "vec", (8,))
    assert_rewrite(S(L1, N("rep", n=2, body=L3)), S(L1, L3, L3), *V)  # inside a seq: flat again


def test_shared_rep_is_not_written_out():
    """One module called n times has n times fewer weights: it is not the same network."""
    shared, plain = N("rep", n=2, body=L3, share=True), S(L3, L3)
    assert nf.canonical(shared) != nf.canonical(plain)
    assert len(list(model(shared, "vec", (8,)).parameters())) < len(
        list(model(plain, "vec", (8,)).parameters()))  # fmt: skip


def test_shared_rep_of_one_is_its_body():
    assert_rewrite(N("rep", n=1, body=L3, share=True), L3, "vec", (8,))


def test_defaults_given_or_left_out():
    full = {**core.OPS["linear_act"].defaults}
    assert_rewrite(N("linear_act"), N("linear_act", **full), *V)
    assert_rewrite(S(N("linear_act", out=8), N("act")), S(N("linear_act", out=8, act="gelu"),
                   N("act", act="relu")), *V)  # fmt: skip
    # a parameter that differs from the default is kept
    assert nf.canonical(N("linear_act", out=9)) != nf.canonical(N("linear_act"))


def test_combinator_defaults():
    res_a = N("res", body=S(L3, L3))
    res_b = N("res", body=S(L3, L3), drop_path=0.0)
    assert_rewrite(res_a, res_b, "vec", (8,))
    par_a = N("par", branches=[L3, L3])
    assert_rewrite(par_a, N("par", branches=[L3, L3], merge="concat"), "vec", (8,))
    moe_a = N("moe", experts=[L3, L3])
    assert_rewrite(moe_a, N("moe", experts=[L3, L3], mode="soft", k=2), "vec", (8,))
    ed_a = N("encdec", stages=[N("conv_bn_act", out=8, s=2), N("conv_bn_act", out=8, s=2)])
    ed_b = N("encdec", stages=[N("conv_bn_act", out=8, s=2), N("conv_bn_act", out=8, s=2)],
             dec="unet", width=32, attention="none")  # fmt: skip
    assert_rewrite(ed_a, ed_b, "map", (3, 16, 16))


def test_moe_shorthand_is_a_list_of_experts():
    assert_rewrite(N("moe", experts={"n": 3, "body": L3}), N("moe", experts=[L3, L3, L3]),
                   "vec", (8,))  # fmt: skip


def swapped_par(merge, order):
    """A top-level par of three branches in this order; returns (spec, branch ids)."""
    bs = [N("linear_act", out=8, act="gelu"), N("linear_act", out=8, act="relu"),
          N("mlp", width=8, depth=2)]  # fmt: skip
    return N("par", branches=[bs[i] for i in order], merge=merge)


@pytest.mark.parametrize("merge", ["sum", "gate"])
def test_par_sum_and_gate_ignore_the_order_of_the_branches(merge):
    order_a, order_b = (0, 1, 2), (2, 0, 1)
    sa, sb = swapped_par(merge, order_a), swapped_par(merge, order_b)
    assert nf.canonical(sa) == nf.canonical(sb)
    a, b = model(sa, "vec", (8,)), model(sb, "vec", (8,))
    pa, pb = a.body, b.body
    assert isinstance(pa, Par) and isinstance(pb, Par)
    with torch.no_grad():
        for j, i in enumerate(order_b):  # branch j of B is branch order_a.index(i) of A
            pb.branches[j].load_state_dict(pa.branches[order_a.index(i)].state_dict())
        if merge == "gate":
            pa.w.copy_(torch.tensor([0.3, -0.2, 0.9]))
            pb.w.copy_(pa.w[[order_a.index(i) for i in order_b]])
        b.head.load_state_dict(a.head.state_dict())
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert torch.allclose(a(x), b(x), atol=1e-6)


def test_par_concat_and_gated_keep_the_order():
    """Concatenation puts the branches side by side: the next layer sees another channel order."""
    for merge, extra in (("concat", {}), ("gated", {"width": 8})):
        bs = [N("linear_act", out=8, act="gelu"), N("linear_act", out=8, act="relu")]
        a = N("par", branches=bs, merge=merge, **extra)
        b = N("par", branches=bs[::-1], merge=merge, **extra)
        assert nf.canonical(a) != nf.canonical(b)
    # the claim behind the rule: with the weights of A in B, the output of concat changes
    a, b = model(swapped_par("concat", (0, 1, 2)), "vec", (8,)), model(
        swapped_par("concat", (1, 0, 2)), "vec", (8,))  # fmt: skip
    with torch.no_grad():
        for j, i in enumerate((1, 0, 2)):
            b.body.branches[j].load_state_dict(a.body.branches[i].state_dict())
        b.head.load_state_dict(a.head.state_dict())
    x = torch.randn(5, 8, generator=torch.Generator().manual_seed(2))
    with torch.no_grad():
        assert not torch.allclose(a(x), b(x), atol=1e-4)


def test_moe_keeps_the_order_of_the_experts():
    a = N("moe", experts=[L3, N("linear_act", out=8, act="relu")])
    b = N("moe", experts=[N("linear_act", out=8, act="relu"), L3])
    assert nf.canonical(a) != nf.canonical(b)


def graph_spec(ids):
    a, b, c = ids
    return N("graph", nodes=[
        {"id": a, "op": "linear_act", "out": 8, "act": "gelu"},
        {"id": b, "op": "linear_act", "out": 8, "act": "relu", "from": a},
        {"id": c, "op": "add", "from": [a, b]},
    ])  # fmt: skip


def test_graph_node_ids_and_default_from():
    renamed = graph_spec(("x", "y", "z"))
    plain = graph_spec(("n0", "n1", "n2"))
    assert_rewrite(renamed, plain, "vec", (8,))
    explicit = N("graph", nodes=[
        {"id": "p", "op": "linear_act", "out": 8, "act": "gelu", "from": "input"},
        {"id": "q", "op": "linear_act", "out": 8, "act": "relu", "from": "p"},
        {"id": "r", "op": "add", "from": ["p", "q"]},
    ], out="r")  # fmt: skip
    assert_rewrite(explicit, plain, "vec", (8,))


def test_graph_wiring_matters():
    a = graph_spec(("a", "b", "c"))
    other = graph_spec(("a", "b", "c"))
    other["nodes"][1]["from"] = "input"
    assert nf.canonical(a) != nf.canonical(other)


def test_not_normalised_widths_and_op_names():
    """Two widths that happen to give the same shapes, or two ops with the same result, are NOT
    merged: the form compares the written network, not every network that computes alike."""
    assert nf.canonical(N("linear_act", out=8)) != nf.canonical(N("linear_act", out=16))
    assert nf.canonical(N("norm", norm="batch")) != nf.canonical(N("norm", norm="layer"))


def test_canonical_is_idempotent_and_does_not_touch_the_input():
    spec = S(L1, N("rep", n=2, body=S(L2, S(L3))), N("par", branches=[L3, L3], merge="sum"))
    before = repr(spec)
    c = nf.canonical(spec)
    assert repr(spec) == before
    assert nf.canonical(c) == c


def test_unknown_op_is_kept_as_written():
    c = nf.canonical(S(N("not_in_the_registry", a=1), L1))
    assert c["body"][0] == {"op": "not_in_the_registry", "a": 1}


def test_form_is_json_and_deterministic():
    import json

    spec = S(L1, N("rep", n=2, body=L2))
    a, b = (
        json.dumps(nf.canonical(spec), sort_keys=True),
        json.dumps(nf.canonical(spec), sort_keys=True),
    )
    assert a == b and nf.digest(spec) == nf.digest(S(L1, L2, L2))


# ----------------------------------------------------------------------------- tree + labels


def test_tree_of_a_spec():
    t = nf.tree(nf.canonical(S(L1, N("res", body=S(L2, L3)))))
    assert t.label == "seq"
    assert [c.label for c in t.kids] == ["linear_act", "res"]
    assert t.size() == 6  # seq, linear_act, res, its seq body, two layers
    assert nf.tree(nf.canonical(L1)).size() == 1
    # the label with parameters tells two widths apart, the op label does not
    a, b = (
        nf.tree(nf.canonical(N("linear_act", out=8))),
        nf.tree(nf.canonical(N("linear_act", out=9))),
    )
    assert a.label == b.label and a.full != b.full


def test_combinator_labels_carry_their_mode():
    assert nf.tree(nf.canonical(N("par", branches=[L3, L2], merge="sum"))).label == "par/sum"
    assert nf.tree(nf.canonical(N("moe", experts=[L3, L2], mode="topk", k=1))).label == "moe/topk"
    assert (
        nf.tree(nf.canonical(N("encdec", stages=[N("conv_bn_act")], dec="fpn"))).label
        == "encdec/fpn"
    )
    assert nf.tree(nf.canonical(N("rep", n=2, body=L3, share=True))).label == "rep/shared"


def test_graph_tree_has_the_nodes_in_order():
    t = nf.tree(nf.canonical(graph_spec(("a", "b", "c"))))
    assert t.label == "graph" and [c.label for c in t.kids] == ["linear_act", "linear_act", "add"]
    # the wiring is part of the full label
    assert "from" in t.kids[1].full


# ----------------------------------------------------------------------------- distance


def chain(*labels):
    return nf.Tree("seq", "seq", [nf.Tree(x, x, []) for x in labels])


def brute_force(a, b):
    """Edit distance of ordered trees by the textbook recursion on forests (exponential; small trees)."""

    def key(t):
        return (t.label, tuple(key(c) for c in t.kids))

    @functools.cache
    def forest(f1, f2):
        if not f1 and not f2:
            return 0
        if not f1:
            return sum(size(t) for t in f2)
        if not f2:
            return sum(size(t) for t in f1)
        (l1, k1), (l2, k2) = f1[-1], f2[-1]
        return min(
            forest(f1[:-1] + k1, f2) + 1,
            forest(f1, f2[:-1] + k2) + 1,
            forest(f1[:-1], f2[:-1]) + forest(k1, k2) + (0 if l1 == l2 else 1),
        )

    def size(t):
        return 1 + sum(size(c) for c in t[1])

    return forest((key(a),), (key(b),))


def random_tree(rng, n, labels="abc"):
    """A random ordered tree of n nodes."""
    nodes = [nf.Tree(rng.choice(labels), "", []) for _ in range(n)]
    for t in nodes:
        t.full = t.label
    for i in range(1, n):
        nodes[rng.randrange(i)].kids.append(nodes[i])
    return nodes[0]


def test_ted_known_values():
    assert nf.ted(chain("a", "b"), chain("a", "b")) == 0
    assert nf.ted(chain("a", "b"), chain("a", "c")) == 1  # one relabel
    assert nf.ted(chain("a", "b"), chain("a")) == 1  # one deletion
    assert nf.ted(chain("a"), chain("a", "b", "c")) == 2
    assert nf.ted(chain(), chain()) == 0
    # the example of Zhang and Shasha (1989), figure 1: f(d(a c(b)) e) and f(c(d(a b)) e), distance 2
    T = nf.Tree
    t1 = T(
        "f", "f", [T("d", "d", [T("a", "a", []), T("c", "c", [T("b", "b", [])])]), T("e", "e", [])]
    )
    t2 = T(
        "f", "f", [T("c", "c", [T("d", "d", [T("a", "a", []), T("b", "b", [])])]), T("e", "e", [])]
    )
    assert nf.ted(t1, t2) == 2


def test_ted_matches_brute_force_on_random_trees():
    rng = random.Random(7)
    for _ in range(300):
        a, b = random_tree(rng, rng.randint(1, 6)), random_tree(rng, rng.randint(1, 6))
        assert nf.ted(a, b) == brute_force(a, b), (a, b)


def test_ted_is_a_metric_on_random_trees():
    rng = random.Random(3)
    ts = [random_tree(rng, rng.randint(1, 7)) for _ in range(8)]
    for a, b, c in itertools.product(ts, repeat=3):
        assert nf.ted(a, b) == nf.ted(b, a)
        assert nf.ted(a, c) <= nf.ted(a, b) + nf.ted(b, c)
        assert (nf.ted(a, b) == 0) == (brute_force(a, b) == 0)


def test_ted_on_the_full_label_sees_parameters():
    a = nf.tree(nf.canonical(S(N("linear_act", out=8), L2)))
    b = nf.tree(nf.canonical(S(N("linear_act", out=9), L2)))
    assert nf.ted(a, b) == 0 and nf.ted(a, b, full=True) == 1


def test_lower_bound_never_exceeds_the_distance():
    rng = random.Random(11)
    for _ in range(200):
        a, b = random_tree(rng, rng.randint(1, 8)), random_tree(rng, rng.randint(1, 8))
        assert nf.lower_bound(a, b) <= nf.ted(a, b)


# ----------------------------------------------------------------------------- edit script


def test_edit_script_of_a_swapped_op():
    a = nf.tree(nf.canonical(S(L1, N("se"), L3)))
    b = nf.tree(nf.canonical(S(L1, N("eca"), L3)))
    d, edits = nf.script(a, b)
    assert d == 1 and edits == [("replace", "se", "eca", "body.1")]


def test_edit_script_matches_the_distance_on_random_trees():
    rng = random.Random(5)
    for _ in range(200):
        a, b = random_tree(rng, rng.randint(1, 7)), random_tree(rng, rng.randint(1, 7))
        d, edits = nf.script(a, b)
        assert d == nf.ted(a, b)
        assert len(edits) == d, (a, b, edits)
        kinds = {e[0] for e in edits}
        assert kinds <= {"replace", "remove", "add"}


def test_edit_script_remove_and_add():
    a = nf.tree(nf.canonical(S(L1, N("norm", norm="layer"), L3)))
    b = nf.tree(nf.canonical(S(L1, L3)))
    d, edits = nf.script(a, b)
    assert d == 1 and edits == [("remove", "norm", None, "body.1")]
    d, edits = nf.script(b, a)
    assert d == 1 and edits[0][0] == "add" and edits[0][2] == "norm"


def test_param_changes_of_matched_nodes():
    a = nf.tree(nf.canonical(S(N("linear_act", out=8), L2)))
    b = nf.tree(nf.canonical(S(N("linear_act", out=9), L2)))
    assert nf.param_changes(a, b) == [("linear_act", "body.0", {"out": (8, 9)})]
    assert nf.param_changes(a, a) == []


# ----------------------------------------------------------------------------- op sets and pairs


def test_ops_and_pairs():
    spec = S(
        N("conv_bn_act", out=8), N("act"), N("se"), N("res", body=S(N("eca"), N("norm"))), N("gap")
    )
    c = nf.canonical(spec)
    assert nf.ops(c) == {
        "conv_bn_act",
        "se",
        "eca",
        "gap",
    }  # the glue every network has is left out
    assert nf.pairs(c) == {"conv_bn_act -> se", "se -> eca", "eca -> gap"}


def test_ops_of_a_graph_and_of_combinators():
    assert nf.ops(nf.canonical(graph_spec(("a", "b", "c")))) == {"linear_act"}  # `add` is wiring
    c = nf.canonical(N("moe", experts=[L3, N("mlp", width=8)]))
    assert nf.ops(c) == {"linear_act", "mlp"}
    ed = nf.canonical(N("encdec", stages=[N("conv_bn_act", out=8, s=2)], dec="fpn"))
    assert nf.ops(ed) == {"conv_bn_act"}


def test_overlap_numbers_apart():
    o = nf.overlap({"a", "b", "c"}, {"b", "c", "d", "e"})
    assert o == {"shared": 2, "only_a": 1, "only_b": 2, "union": 5, "jaccard": 0.4}
    assert nf.overlap(set(), set())["jaccard"] == 1.0


def test_every_preset_has_a_form_and_the_same_form_twice():
    """The form is total over what the library ships: no preset or family raises."""
    from dlnet.zoo import presets, reach

    n = 0
    for kind, shapes in reach.PRESET_INPUTS.items():
        for dims in shapes:
            for head in ("cls", "dense"):
                for spec in presets.presets(kind, dims, head, 16).values():
                    c = nf.canonical(spec)
                    assert nf.canonical(c) == c
                    assert nf.tree(c).size() >= 1
                    n += 1
    assert n > 50


def test_graph_param_and_static_nodes_are_renamed_with_their_references():
    def g(p, s, y):
        return N("graph", nodes=[
            {"id": p, "op": "param", "shape": [1, 4]},
            {"id": s, "op": "static", "from": p, "tensors": [], "program": [{"op": "item", "in": [0], "index": [0]}]},
            {"id": y, "op": "mul", "from": ["input", s]},
        ])  # fmt: skip

    assert_rewrite(g("p", "s", "y"), g("n0", "n1", "n2"), "vec", (4,))
    c = nf.canonical(g("a", "b", "c"))
    assert c["nodes"][1]["from"] == ["n0"] and c["nodes"][2]["from"] == ["input", "n1"]
    # a static node with no `from` is a constant: `from` is an empty list in the form
    const = nf.canonical(
        N("graph", nodes=[{"id": "k", "op": "static", "tensors": [], "program": []}])
    )
    assert const["nodes"][0]["from"] == []


def test_a_graph_share_and_out_are_renamed():
    spec = N("graph", nodes=[
        {"id": "a", "op": "linear_act", "out": 8, "act": "gelu"},
        {"id": "b", "op": "linear_act", "out": 8, "act": "gelu", "share": "a"},
    ], out="a")  # fmt: skip
    c = nf.canonical(spec)
    assert c["nodes"][1]["share"] == "n0" and c["out"] == "n0"
