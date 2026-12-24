"""The module catalog and the composability gate (upgrade/v2.10.0.md, first slice).

A registered op must have catalog metadata (source, licence, kinds, domains) and must compose:
`zoo.check` accepts it at several scales and it chains with a neighbour on each side for every
kind it declares. A planted op shows each gate failing.
"""

import pytest

pytest.importorskip("torch")

from dlnet import zoo
from dlnet.zoo import catalog
from dlnet.zoo.core import OPS, OpDef

# ----------------------------------------------------------------------------- catalog metadata


def test_every_registered_op_has_complete_catalog_metadata():
    assert catalog.missing_metadata() == {}


def test_catalog_has_one_entry_per_op_with_known_kinds_and_licence():
    rows = catalog.entries()
    assert [r["op"] for r in rows] == sorted(OPS)
    for r in rows:
        assert set(r["kin"]) <= set(zoo.KINDS), r
        assert r["licence"], r["op"]
        assert r["domains"], r["op"]


@pytest.mark.parametrize(
    ("source", "licence"),
    [
        ("rasbt/deeplearning-models BasicBlock", "MIT"),
        ("huggingface/pytorch-image-models layers.CbamModule", "Apache-2.0"),
        ("timm.layers.BlurPool2d 1.0.31", "Apache-2.0"),
        ("torch.nn.Conv1d/2d/3d, for paper cards", catalog.PYTORCH),
        ("torchvision ShiftedWindowAttention", "BSD-3-Clause"),
        ("DLNet HSI: the spectrum of the centre pixel", catalog.ORIGINAL),
        ("GCN (Kipf & Welling, arXiv:1609.02907), from memory", catalog.ORIGINAL),
        ("thuml/TimeXer forecast_multi", catalog.NONE),
        ("NVlabs/AFNO-transformer afno/afno2d.py", "CC-BY-NC-SA-4.0"),
    ],
)
def test_licence_follows_the_repo_a_source_starts_with(source, licence):
    assert catalog.licence_of(source) == licence


def _planted(name="planted_op", source="someone/new-repo model.py", kin=("vec",)):
    return OpDef(name, kin, None, {}, frozenset({"block"}), source, lambda dims, kind: None)


def test_an_op_from_a_repo_missing_in_both_licence_tables_is_reported(monkeypatch):
    monkeypatch.setitem(OPS, "planted_op", _planted())
    assert catalog.missing_metadata() == {"planted_op": ["licence"]}


def test_an_op_without_a_source_is_reported(monkeypatch):
    monkeypatch.setitem(OPS, "planted_op", _planted(source=""))
    assert "source" in catalog.missing_metadata()["planted_op"]


def test_domains_come_from_kinds_module_and_tags():
    assert catalog.entry("conv_bn_act")["domains"][0] == "time series"
    hsi_ops = [n for n, o in OPS.items() if o.build.__module__.endswith("ops_hsi")]
    assert hsi_ops and all("hsi" in catalog.entry(n)["domains"] for n in hsi_ops)
    assert "recsys" in catalog.entry("cin")["domains"]  # tag `interaction`


def test_catalog_table_lists_every_op_with_licence_and_domains():
    md = catalog.catalog_md()
    assert md.splitlines()[0].startswith("| op | in kinds | out | tags | domains | licence |")
    assert len(md.splitlines()) == 2 + len(OPS)
    assert "| `mamba_block` |" in md


# ------------------------------------------------------------------------- composability gate

PROBE = {
    "vec": (16,), "seq": (8, 32), "map": (8, 16, 16), "ser": (8, 32), "vol": (4, 8, 8, 8),
    "graph": (8, 12), "ids": (5, 7), "nd": (6, 8, 8),
}  # fmt: skip
OVERRIDE = {
    ("gmf", "seq"): (2, 16),
    ("fca", "map"): (32, 16, 16),
    ("ffc_block", "map"): (32, 16, 16),
    # packed state of the unrolled stages: (scale^2 + 1) * bands channels (scale 2, 2 bands)
    ("sr_pg_stage", "map"): (10, 16, 16),
    ("sr_unfold_out", "map"): (10, 16, 16),
    # CST: width a multiple of 16, the 16 x 16 map tiled by the 2 x 16 / 16 x 2 windows
    ("cst_block", "map"): (32, 16, 16),
    ("cst_stage", "map"): (32, 16, 16),
    # diffusion ops read a packed state: features + the 64-channel embedding of diff_time_embed
    **{
        (n, "map"): (80, 16, 16)
        for n in (
            "diff_resblock",
            "diff_unet",
            "dit_block",
            "dit_patchify",
            "dit_final",
            "diff_adaln_zero",
        )
    },
    ("diff_time_embed", "map"): (9, 16, 16),  # [y_t | condition | gamma]: 2 * bands + 1
}
OLD_PRIMITIVES = {"conv": ("ser", "map", "vol"), "linear": ("vec", "seq"),
                  "maxpool": ("ser", "map", "vol"), "avgpool": ("ser", "map", "vol")}  # fmt: skip
GATED = [(n, k) for n, o in sorted(OPS.items()) for k in o.kin
         if "primitive" not in o.tags or k in OLD_PRIMITIVES.get(n, ())]  # fmt: skip


def _scales(name, kind):
    """The probe shape and the same shape wider: channels doubled, the feature axis for sequences
    and graphs (whose first axis is the length / node count), the cardinalities for ids."""
    base = OVERRIDE.get((name, kind), PROBE[kind])
    if name == "diff_time_embed":  # 2 * bands + 1 channels: wider means more bands, never doubled
        return [base, (17, *base[1:])]
    if kind in ("seq", "vec"):
        return [base, (*base[:-1], base[-1] * 2)]
    if kind == "graph":
        return [base, (base[0], base[1] + 8)]  # (nodes, features + nodes)
    if kind == "ids":
        return [base, tuple(c * 2 for c in base)]
    return [base, (base[0] * 2, *base[1:])]


def _ok(spec, kind, dims):
    try:
        return zoo.check(spec, kind, dims)
    except ValueError:
        return None


@pytest.mark.parametrize(("name", "kind"), GATED)
def test_op_passes_the_static_check_at_two_scales(name, kind):
    for dims in _scales(name, kind):
        assert _ok({"op": name}, kind, dims) is not None, (name, kind, dims)


def _chains(body, kind, dims):
    return _ok({"op": "seq", "body": body}, kind, dims) is not None


def _neighbours_after(kind):
    """Generic ops that read `kind`, to chain behind an op."""
    return [n for n, o in sorted(OPS.items()) if kind in o.kin and "primitive" not in o.tags]


def _neighbours_before(kind):
    """Generic ops that produce `kind` from the same kind, to chain in front of an op."""
    return [n for n, o in sorted(OPS.items()) if kind in o.kin and (o.kout or kind) == kind
            and "primitive" not in o.tags]  # fmt: skip


@pytest.mark.parametrize(("name", "kind"), GATED)
def test_op_chains_with_a_neighbour_on_each_side(name, kind):
    dims = OVERRIDE.get((name, kind), PROBE[kind])
    info = _ok({"op": name}, kind, dims)
    assert info is not None
    out_kind, out_dims = info["kind"], tuple(info["dims"])
    behind = next(
        (n for n in _neighbours_after(out_kind) if _chains([{"op": name}, {"op": n}], kind, dims)),
        None,
    )
    assert behind, f"{name} on {kind} (-> {out_kind}{out_dims}) chains with no op behind it"
    if kind == "ids":  # raw index columns are a model input: no op produces them
        return
    front = next(
        (n for n in _neighbours_before(kind) if _chains([{"op": n}, {"op": name}], kind, dims)),
        None,
    )
    assert front, f"{name} on {kind} chains with no op in front of it"


def test_an_op_that_cannot_chain_fails_the_gate(monkeypatch):
    def refuses(dims, kind, **_):
        raise ValueError("never fits")

    bad = _planted("planted_op", "DLNet", ("vec",))
    bad.build = refuses
    monkeypatch.setitem(OPS, "planted_op", bad)
    assert _ok({"op": "planted_op"}, "vec", (16,)) is None


def test_every_op_has_a_recorded_licence_none_is_not_recorded_yet():
    # the 50 ops of repositories whose licence was not recorded (v2.12.0 audit) now have one; a
    # repository without a licence file says "none", which is a fact, not a gap
    gaps = {
        n: o.source
        for n, o in OPS.items()
        if catalog.licence_of(o.source) in (None, catalog.UNRECORDED_LICENCE)
    }
    assert gaps == {}
    assert catalog.UNRECORDED == frozenset()
