"""v2.14.0: motifs (stem, stage, block patterns) as units of mutation and crossover."""

from __future__ import annotations

import copy

import numpy as np
import pytest

from dlnet.zoo import motifs, space
from dlnet.zoo.presets import N, S

PLANTED = S(N("linear_act", out=32, act="gelu"), N("glu", out=32), N("mlp", width=32, depth=1))
DECOYS = [
    S(N("linear_act", out=16, act="relu"), N("glu", out=16)),
    S(N("mlp", width=16, depth=2), N("linear_act", out=16, act="tanh")),
    S(N("glu", out=64), N("glu", out=64), N("linear_act", out=64, act="relu")),
]


def _spec():
    return S(
        N("conv_bn_act", out=8, k=3),
        S(N("basic_block", out=8), N("se", ratio=0.25)),
        S(N("basic_block", out=16, s=2), N("basic_block", out=16)),
        N("gap"),
    )


def test_extract_kinds_follow_the_structure():
    got = [(k, n["op"]) for k, n in motifs.extract(_spec())]
    assert got[0] == ("stem", "conv_bn_act")
    assert [k for k, _ in got].count("stage") == 2
    assert ("block", "basic_block") in got and ("block", "gap") in got
    # a flat sequence has a stem and blocks, no stage
    assert [k for k, _ in motifs.extract(S(N("glu", out=4), N("glu", out=4)))] == ["stem", "block"]
    # a leaf, or a spec without a body, has nothing to extract
    assert motifs.extract(N("glu", out=4)) == []


def test_library_samples_by_kind_and_score_deterministically():
    lib = motifs.Library()
    lib.add_spec(_spec(), 0.9)
    lib.add_spec(_spec(), 0.9)  # the same motifs again: counted, not duplicated
    assert len(lib.items) == len({m["sig"] for m in lib.items.values()})
    rng = np.random.default_rng(0)
    a = [lib.sample("stage", rng)["op"] for _ in range(5)]
    assert set(a) == {"seq"}
    assert lib.sample("nothing", rng) is None
    first = lib.sample("stem", np.random.default_rng(3))
    again = lib.sample("stem", np.random.default_rng(3))
    assert first == again
    # a better score is drawn more often
    lib2 = motifs.Library()
    lib2.add_spec(S(N("glu", out=4), N("mlp", width=4, depth=1)), 0.1)
    lib2.add_spec(S(N("glu", out=4), N("linear_act", out=4, act="relu")), 0.9)
    r = np.random.default_rng(1)
    draws = [lib2.sample("block", r)["op"] for _ in range(300)]
    assert draws.count("linear_act") > draws.count("mlp")


def test_library_json_roundtrip_and_top_k():
    lib = motifs.Library()
    lib.add_spec(_spec(), 0.5)
    back = motifs.Library.from_json(lib.to_json())
    assert back.items == lib.items
    assert motifs.Library.from_json({}).items == {}
    assert len(lib.top(2)) == 2 and lib.top(2)[0]["score"] >= lib.top(2)[1]["score"]


def test_mutate_motif_replaces_a_motif_of_the_same_kind():
    lib = motifs.Library()
    lib.add_spec(S(N("conv_bn_act", out=4, k=5), S(N("se", ratio=0.5), N("se", ratio=0.5))), 1.0)
    base = _spec()
    rng = np.random.default_rng(0)
    res = motifs.mutate(base, lib, rng)
    assert res is not None
    new, how = res
    assert how.startswith("motif_")
    assert new != base and base == _spec()  # the parent is never changed in place
    assert motifs.mutate(base, motifs.Library(), rng) is None  # empty library
    assert motifs.mutate(N("glu", out=4), lib, rng) is None  # nothing to replace


def test_mutate_motif_can_insert_a_stage_and_stem_stays_first():
    lib = motifs.Library()
    lib.add_spec(S(N("conv_bn_act", out=4, k=5), PLANTED), 1.0)
    hows = set()
    for s in range(60):
        res = motifs.mutate(_spec(), lib, np.random.default_rng(s))
        if res:
            hows.add(res[1])
            assert res[0]["body"][0]["op"] == "conv_bn_act"  # the stem is still the first element
    assert {"motif_replace", "motif_insert"} <= hows


def test_crossover_swaps_a_stage_between_parents():
    a, b = _spec(), copy.deepcopy(_spec())
    b["body"][2] = S(N("se", ratio=0.5))
    child = motifs.crossover(a, b, np.random.default_rng(0))
    assert child is not None and child != a
    assert child["body"][0] == a["body"][0]
    assert motifs.crossover(a, N("glu", out=4), np.random.default_rng(0)) is None
    assert (
        motifs.crossover(S(N("glu", out=4)), S(N("glu", out=4)), np.random.default_rng(0)) is None
    )


def _contains(spec, motif):
    return any(n == motif for _, n in space.walk(spec))


def _evals_until(mut, rng_seed, cap=300):
    """Evaluations (one per child) until a child holds the planted motif; cap + 1 if never."""
    rng = np.random.default_rng(rng_seed)
    cur = space.sample("vec", (12,), rng)
    for i in range(1, cap + 1):
        res = mut(cur, rng)
        if not res:
            continue
        if _contains(res[0], PLANTED):
            return i
        cur = res[0] if rng.random() < 0.5 else cur  # a random walk, the same for both operators
    return cap + 1


def test_planted_motif_is_found_faster_by_motif_mutation_than_by_op_mutation():
    lib = motifs.Library()
    for m in [PLANTED, *DECOYS]:
        lib.add_spec(S(N("glu", out=4), m), 1.0)  # winners that carry the motifs
    seeds = range(20)
    by_motif = [_evals_until(lambda s, r: motifs.mutate(s, lib, r), k) for k in seeds]
    by_op = [_evals_until(lambda s, r: space.mutate(s, "vec", (12,), r), k) for k in seeds]
    assert max(by_motif) <= 300  # found every time
    assert np.mean(by_motif) < np.mean(by_op)
    assert np.mean(by_motif) * 3 < np.mean(by_op)  # and by a wide margin


def test_unknown_library_motif_kind_is_rejected():
    with pytest.raises(ValueError):
        motifs.Library().add_motif("tower", N("glu", out=4), 1.0)
