"""Slice 2 of the composability gate: every op is reachable by search, and no two ops are twins.

Reachable: the grammar picks it by tag, or a preset or family recipe names it. Primitive ops are
exempt (card nodes written by `paper import`). A planted op shows both gates failing.
"""

import pytest

pytest.importorskip("torch")

from dlnet.zoo import reach
from dlnet.zoo.core import OPS, OpDef


def _op(name, tags=("block",), source="DLNet", build=None):
    return OpDef(
        name, ("vec",), None, {"w": [1]}, frozenset(tags), source, build or (lambda d, k, w: None)
    )


def test_every_op_is_reachable_by_the_grammar_or_a_preset_or_family():
    assert set(reach.unreachable_ops()) == set(reach.OUTSIDE_THE_GRAMMAR)


def test_the_list_of_unreachable_ops_names_only_ops_that_are_really_unreachable():
    for name in reach.OUTSIDE_THE_GRAMMAR:
        assert name in OPS
        assert name in reach.unreachable_ops(), f"{name} became reachable: drop it from the list"


def test_an_op_with_no_grammar_tag_and_no_preset_is_reported(monkeypatch):
    monkeypatch.setitem(OPS, "planted_orphan", _op("planted_orphan", tags=("embed",)))
    assert "planted_orphan" in reach.unreachable_ops()


def test_an_op_with_a_grammar_tag_is_reachable_even_without_a_preset(monkeypatch):
    monkeypatch.setitem(OPS, "planted_tagged", _op("planted_tagged", tags=("block",)))
    assert "planted_tagged" not in reach.unreachable_ops()


def test_primitive_ops_are_exempt_from_reachability(monkeypatch):
    monkeypatch.setitem(OPS, "planted_prim", _op("planted_prim", tags=("primitive",)))
    assert "planted_prim" not in reach.unreachable_ops()


def test_presets_and_families_reach_a_large_part_of_the_registry():
    assert len(reach.ops_in_presets_and_families()) >= 100


def test_the_registry_has_no_duplicate_ops():
    assert reach.duplicate_ops() == []


def test_two_ops_sharing_one_builder_are_duplicates(monkeypatch):
    def build(dims, kind, w):
        return None

    monkeypatch.setitem(OPS, "twin_a", _op("twin_a", source="a", build=build))
    monkeypatch.setitem(OPS, "twin_b", _op("twin_b", source="b", build=build))
    assert ("twin_a", "twin_b") in reach.duplicate_ops()


def test_two_ops_with_the_same_kinds_space_and_source_are_duplicates(monkeypatch):
    monkeypatch.setitem(OPS, "twin_c", _op("twin_c", source="same/repo X"))
    monkeypatch.setitem(OPS, "twin_d", _op("twin_d", source="same/repo X"))
    assert ("twin_c", "twin_d") in reach.duplicate_ops()
