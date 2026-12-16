"""THIRD_PARTY.md records every source the zoo ports from (upgrade/v2.10.0.md, scope 6).

Each repo that has a recorded licence in `catalog.LICENCES`, and each repo of a ported row of the
library plan, must appear in THIRD_PARTY.md; a ported row with a source commit names it there too.
A planted row shows the check failing.
"""

from pathlib import Path

import pytest

pytest.importorskip("torch")

from dlnet.zoo import catalog, library

TEXT = (Path(__file__).resolve().parent.parent / "THIRD_PARTY.md").read_text()
# libraries whose licence is the one of the installed package, named by their import name
LIBRARIES = {"torch", "timm", "torchvision", "torch_geometric"}


def missing_from(text, repos):
    return sorted(r for r in repos if r.lower() not in text.lower())


def test_every_licence_table_repo_is_named_in_third_party():
    repos = [k for k in catalog.LICENCES if k not in LIBRARIES]
    assert missing_from(TEXT, repos) == []


def test_every_ported_row_is_named_with_its_commit_in_third_party():
    for r in library.PLAN:
        if r["status"] != "ported" or r["repo"].startswith("paper:"):
            continue
        assert r["repo"].lower() in TEXT.lower(), r["candidate"]
        assert r["commit"], f"{r['candidate']}: record the commit the port was read at"
        assert r["commit"][:7] in TEXT, (
            f"{r['candidate']}: commit {r['commit']} not in THIRD_PARTY.md"
        )


def test_a_ported_paper_row_names_its_ops_in_third_party():
    for r in library.PLAN:
        if r["status"] == "ported" and r["repo"].startswith("paper:"):
            assert any(f"`{o}`" in TEXT for o in r["ops"]), r["candidate"]


def test_the_check_fails_on_a_planted_repo():
    assert missing_from(TEXT, ["nobody/planted-repo"]) == ["nobody/planted-repo"]
    assert missing_from(TEXT, ["JingyunLiang/SwinIR"]) == []
