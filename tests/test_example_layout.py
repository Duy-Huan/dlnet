"""Layout, English-only, generated INDEX.md, packaged tree staleness, and tiny sample tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ROOT / "examples"
PKG_EXAMPLES = ROOT / "dlnet" / "examples_pkg"


def test_notebook_examples_have_two_level_layout_required_files_and_english_only():
    from dlnet.notebook.catalog import ALLOWED_FIELDS, NAME_RE, discover_notebook_examples
    from dlnet.notebook.check import check_example, find_vietnamese

    found = discover_notebook_examples(EXAMPLES)
    assert found, "at least one tiny runnable sample example must exist"
    for ex in found:
        rel = ex.path.relative_to(EXAMPLES)
        assert len(rel.parts) == 2, f"expected two levels <field>/<topic>, got {rel}"
        field, topic = rel.parts
        assert field in ALLOWED_FIELDS, f"unexpected field {field!r}"
        assert NAME_RE.match(topic), f"invalid topic name {topic!r}"
        for req in ("example.py", "example.ipynb", "README.md", "expected.json"):
            p = ex.path / req
            assert p.is_file(), f"{ex.id}: missing {req}"
            assert not find_vietnamese(p.read_text(encoding="utf-8")), f"{ex.id}/{req} not English"
        report = check_example(ex.path)
        assert report["ok"] is True, f"{ex.id} failed check: {report}"


def test_examples_index_and_packaged_tree_are_up_to_date():
    from dlnet.notebook.catalog import check_packaged_stale, generate_index_md

    index_path = EXAMPLES / "INDEX.md"
    assert index_path.is_file(), "examples/INDEX.md must be generated"
    assert index_path.read_text(encoding="utf-8") == generate_index_md(EXAMPLES), (
        "examples/INDEX.md is stale; run `python scripts/gen_examples.py`"
    )

    stale = check_packaged_stale(EXAMPLES, PKG_EXAMPLES)
    assert stale == [], f"dlnet/examples_pkg is stale: {stale}"

    # Verify packaged tree contains ONLY example.py, README.md, expected.json + index.json
    assert (PKG_EXAMPLES / "index.json").is_file()
    for p in PKG_EXAMPLES.rglob("*"):
        if p.is_file() and p.name != "index.json" and "__pycache__" not in p.parts:
            assert p.name in {"example.py", "README.md", "expected.json"}, f"unexpected file: {p}"


def test_tiny_sample_runs_end_to_end_and_matches_expected_ranges(tmp_path):
    pytest.importorskip("torch")
    from dlnet.notebook.runner import collect_results

    sample_dir = EXAMPLES / "tabular" / "sample_classification"
    work = tmp_path / "run_sample"
    work.mkdir()
    for name in ("example.py", "expected.json"):
        (work / name).write_text((sample_dir / name).read_text(encoding="utf-8"), encoding="utf-8")

    r = subprocess.run(
        [sys.executable, str(work / "example.py")],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert (work / "results.json").is_file()
    res = collect_results(work)
    assert res["ok"] is True, res
    data = json.loads((work / "results.json").read_text(encoding="utf-8"))
    assert data["sentence"] and data["benchmark"]["comparisons"]
