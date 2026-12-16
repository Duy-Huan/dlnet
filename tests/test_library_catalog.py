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


def test_the_generated_page_is_current():
    path = ROOT / "doc" / "library-catalog.md"
    assert path.exists(), "run python scripts/gen_docs.py"
    text = path.read_text()
    assert library.library_md() in text
