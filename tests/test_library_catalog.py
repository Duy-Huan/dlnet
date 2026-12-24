"""The library catalog (doc/library-catalog.md, upgrade/v2.10.0.md scope 1, 5, 6, 7).

The catalog is the plan and the progress report of the module library: a hand-kept source table
(`dlnet/zoo/library.py: PLAN`, one row per candidate source or idea, status ported / planned /
rejected) joined with the registry (what exists per domain and kind, how much the grammar reaches).
The checks below fail on a malformed plan, on a "ported" row whose ops do not exist or whose licence
is unknown, on an op claimed by two rows (de-duplication), and on a stale generated page.
"""

from pathlib import Path

import pytest

pytest.importorskip("torch")

from dlnet.zoo import catalog, library, reach
from dlnet.zoo.core import OPS

ROOT = Path(__file__).resolve().parent.parent


def _row(**kw):
    base = {"track": "t", "candidate": "c", "repo": "owner/name", "licence": "MIT", "axis": "a",
            "status": "planned", "ops": [], "reason": "next in line"}  # fmt: skip
    return {**base, **kw}


# ------------------------------------------------------------------------------ the plan table


def test_the_shipped_plan_is_valid():
    assert library.problems(library.PLAN) == []


def test_the_plan_names_every_track_of_the_upgrade_file():
    tracks = {r["track"] for r in library.PLAN}
    assert {
        "inverse problems and unrolling", "tensor networks", "efficient sequence layers", "tabular",
        "hsi super-resolution and fusion",
    } <= tracks  # fmt: skip


@pytest.mark.parametrize(
    ("row", "fragment"),
    [
        (_row(status="done"), "status"),
        (_row(candidate=""), "candidate"),
        (_row(status="ported", ops=[]), "ports no op"),
        (_row(status="ported", ops=["no_such_op"]), "no_such_op"),
        (_row(status="planned", ops=["conv_bn_act"]), "only a ported row"),
        (_row(status="rejected", reason=""), "reason"),
        (_row(status="planned", reason=""), "reason"),
        (_row(licence=""), "licence"),
        (_row(repo="not a repo"), "repo"),
        (_row(axis=""), "axis"),
        (_row(status="ported", ops=["conv_bn_act"], licence="to check"), "licence"),
    ],
)
def test_a_malformed_row_is_reported(row, fragment):
    found = library.problems([row])
    assert found and any(fragment in p for p in found), found


def test_an_op_claimed_by_two_rows_is_reported():
    a = _row(status="ported", candidate="a", ops=["conv_bn_act"], reason="")
    b = _row(status="ported", candidate="b", ops=["conv_bn_act"], reason="")
    assert any("conv_bn_act" in p and "two rows" in p for p in library.problems([a, b]))


def test_a_paper_only_source_needs_no_repo_but_says_so():
    row = _row(
        repo="paper: Zhang and Ghanem, ISTA-Net (arXiv:1706.07929)", licence="not applicable"
    )
    assert library.problems([row]) == []


def test_every_ported_row_names_existing_ops_with_a_recorded_licence():
    for r in library.PLAN:
        if r["status"] != "ported":
            continue
        for name in r["ops"]:
            assert name in OPS, (r["candidate"], name)
            assert catalog.entry(name)["licence"] != catalog.UNRECORDED_LICENCE, name


def test_the_ops_added_for_hsi_super_resolution_are_all_in_the_plan():
    claimed = {n for r in library.PLAN if r["status"] == "ported" for n in r["ops"]}
    for name in ("swinir_rstb", "spectral_msab", "cp_conv", "spectral_subspace", "sr_pg_stage",
                 "fuse_gated", "fuse_cross_attn", "fuse_inject", "fuse_concat", "fusion_out",
                 "sr_unfold_init", "sr_unfold_out"):  # fmt: skip
        assert name in claimed, name


# ------------------------------------------------------------------------------ the metrics


def test_the_metrics_agree_with_the_registry_and_the_reachability_check():
    m = library.metrics()
    assert m["ops"] == len(OPS)
    assert sum(m["per_domain"].values()) >= len(OPS)  # an op can serve several domains
    assert set(m["per_kind"]) <= set(__import__("dlnet").zoo.KINDS)
    assert m["unreachable"] == len(reach.unreachable_ops())
    assert m["reachable_share"] == pytest.approx(1 - m["unreachable"] / len(OPS))
    assert m["with_licence"] + m["unrecorded_licence"] == len(OPS)


def test_every_domain_of_the_registry_is_in_the_domain_table():
    m = library.metrics()
    assert set(m["per_domain"]) == {d for e in catalog.entries() for d in e["domains"]}


# ------------------------------------------------------------------------------ the page


def test_the_page_lists_every_row_every_domain_and_the_metrics():
    md = library.library_md()
    assert md.startswith("# Library catalog")
    for r in library.PLAN:
        assert r["candidate"] in md
    for d in library.metrics()["per_domain"]:
        assert d in md
    assert f"{len(OPS)} ops" in md


def test_every_track_says_what_was_measured_in_a_design():
    """The page must not let a reader take "ported" for "helps": each track has its counts and the
    comparison with the existing families, or says that there is none."""
    tracks = list(dict.fromkeys(r["track"] for r in library.PLAN))
    assert list(library.EVIDENCE) == tracks
    page = library.library_md()
    for track in tracks:
        rows = [r for r in library.PLAN if r["track"] == track]
        ops = sum(len(r["ops"]) for r in rows if r["status"] == "ported")
        rejected = sum(1 for r in rows if r["status"] == "rejected")
        assert f"| {track} | {ops} | {rejected} | {library.EVIDENCE[track]} |" in page
        assert "|" not in library.EVIDENCE[track]


def test_the_generated_page_is_current():
    path = ROOT / "doc" / "library-catalog.md"
    assert path.exists(), "run python scripts/gen_docs.py"
    text = path.read_text()
    assert library.library_md() in text


# --------------------------------------------------------- ops that compute the same thing (audit)


def _build(op, kind, dims, **over):
    o = OPS[op]
    return o.build(dims, kind, **{**o.defaults, **over}).eval()


def _same(x, a, b):
    torch = pytest.importorskip("torch")
    torch.testing.assert_close(a(x), b(x), rtol=0, atol=1e-6)


@pytest.mark.parametrize("pair", range(len(library.DUPLICATES)))
def test_each_listed_duplicate_computes_what_the_table_says(pair):
    """Every claim of `library.DUPLICATES` is run: the two ways give the same numbers."""
    torch = pytest.importorskip("torch")
    d = library.DUPLICATES[pair]
    x = torch.randn(2, 8, 12, 12)
    m = ("map", (8, 12, 12))
    if d["ops"][0] == "maxpool":
        _same(
            x,
            _build("maxpool", *m, k=3, s=2, pad=1, ceil=True),
            _build("pooling", *m, mode="max", k=3, s=2, pad=1, ceil=True),
        )
    elif d["ops"][0] == "avgpool":
        _same(
            x,
            _build("avgpool", *m, k=3, s=2, pad=1, ceil=False),
            _build("pooling", *m, mode="avg", k=3, s=2, pad=1, ceil=False),
        )
    elif d["ops"][0] == "pool":
        _same(
            x,
            _build("pool", *m, mode="avg", k=2, s=2),
            _build("pooling", *m, mode="avg", k=2, s=None),
        )
    elif d["ops"][0] == "gap":
        g, a = _build("gap", *m, mode="avg"), _build("adaptive_pool", *m, mode="avg", size=1)
        _same(x, g, lambda t: a(t).flatten(1))
    elif d["ops"][0] == "up_bilinear":
        _same(
            x,
            _build("up_bilinear", *m, scale=2),
            _build("upsample", *m, scale=2, size=None, mode="bilinear", align_corners=None),
        )
    elif d["ops"][0] == "flatten":
        _same(x, _build("flatten", *m), _build("flatten_axes", *m, start=1, end=-1))
    else:
        lin = _build("linear_act", "vec", (12,), out=7, act="relu")
        plain, act = (
            _build("linear", "vec", (12,), out=7, bias=True),
            _build("activation", "vec", (7,), fn="relu"),
        )
        plain.load_state_dict(lin[0].state_dict())
        _same(torch.randn(3, 12), lin, lambda t: act(plain(t)))


def test_a_duplicate_names_registered_ops_and_a_decision():
    for d in library.DUPLICATES:
        assert d["decision"] and d["same"] and d["keep"] in d["ops"]
        assert all(o in OPS for o in d["ops"])


def test_the_page_lists_every_op_with_its_status_and_the_duplicates():
    md = library.library_md()
    for name in OPS:
        assert f"| `{name}` |" in md
    assert "## Ops that compute the same thing" in md
    assert "wraps torch" in md
