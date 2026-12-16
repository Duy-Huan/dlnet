"""doc/ stays in sync with the code (agent.md sec. 17)."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_generated_docs_are_up_to_date():
    r = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "gen_docs.py"), "--check"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stdout + r.stderr


def test_doc_links_point_to_existing_files():
    for md in (ROOT / "doc").glob("*.md"):
        for target in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", md.read_text()):
            assert (md.parent / target).exists(), f"{md.name}: broken link {target}"


def test_every_command_and_objective_is_documented():
    guide = (ROOT / "doc" / "user-guide.md").read_text()
    from dlnet.objectives import OBJECTIVES

    for o in OBJECTIVES:
        assert f"--objective {o}" in guide, o
    for cmd in ("design", "zoo", "unfold", "gan", "selfcheck", "standalone", "notebook", "paper"):
        assert f"dlnet {cmd}" in guide or f"dlnet {cmd}" in (ROOT / "doc" / "cli.md").read_text()


def test_release_bump_updates_doc_version(tmp_path):
    import shutil

    sys.path.insert(0, str(ROOT / "scripts"))
    import release

    for f in ("pyproject.toml", "CHANGELOG.md"):
        shutil.copy(ROOT / f, tmp_path / f)
    (tmp_path / "dlnet").mkdir()
    shutil.copy(ROOT / "dlnet" / "__init__.py", tmp_path / "dlnet" / "__init__.py")
    (tmp_path / "doc").mkdir()
    shutil.copy(ROOT / "doc" / "README.md", tmp_path / "doc" / "README.md")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "gen_docs.py").write_text("")  # generation is tested above
    cl = tmp_path / "CHANGELOG.md"
    cl.write_text(
        cl.read_text().replace("## [Unreleased]\n", "## [Unreleased]\n\n- something\n", 1)
    )
    release.bump("9.9.9", "2030-01-01", tmp_path)
    assert "Docs version: **9.9.9**" in (tmp_path / "doc" / "README.md").read_text()
    assert release.check(tmp_path) == []


def test_readme_module_count_matches_the_zoo():
    pytest = __import__("pytest")
    pytest.importorskip("torch")
    from dlnet import zoo

    m = re.search(r"\((\d+) module", (ROOT / "README.md").read_text())
    assert m and int(m.group(1)) == len(zoo.OPS), (
        "README.md module count is stale (agent.md sec. 17)"
    )


def test_readme_links_point_to_existing_files():
    for target in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", (ROOT / "README.md").read_text()):
        assert (ROOT / target).exists(), f"README.md: broken link {target}"


def test_docs_rule_requires_readme_and_a_hand_written_page():
    sys.path.insert(0, str(ROOT / "scripts"))
    import release

    assert release.docs_errors(["tests/x.py"]) == []
    assert len(release.docs_errors(["dlnet/core.py"])) == 2
    assert (
        len(release.docs_errors(["dlnet/core.py", "README.md", "doc/zoo.md"])) == 1
    )  # generated page
    assert release.docs_errors(["dlnet/core.py", "README.md", "doc/user-guide.md"]) == []
    # a patch release that changes only the version line of dlnet/__init__.py (2.8.1: CI files only)
    assert (
        release.docs_errors(["dlnet/__init__.py", "pyproject.toml", ".github/workflows/x.yml"])
        == []
    )
    assert len(release.docs_errors(["dlnet/__init__.py", "dlnet/core.py"])) == 2


# ---------------------------------------------------------------- architecture doc lists every module
def _unlisted_modules(doc: str, root: Path) -> list[str]:
    """Modules of dlnet/ (and the ops_*.py of dlnet/zoo/) that doc/architecture.md does not name.

    A top-level module counts as listed when a backticked token (a name, or a glob such as
    `trials*.py`) matches it; a zoo op file must be named literally, so a glob cannot hide it.
    """
    import fnmatch

    prose = re.sub(r"```.*?```", "", doc, flags=re.DOTALL)  # code fences would unpair the backticks
    tokens = [t.removeprefix("dlnet/").removesuffix(".py") for t in re.findall(r"`([^`]+)`", prose)]
    missing = []
    for f in sorted((root / "dlnet").glob("*.py")):
        if f.stem not in ("__init__", "__main__") and not any(
            fnmatch.fnmatchcase(f.stem, t) for t in tokens
        ):
            missing.append(f"dlnet/{f.name}")
    for f in sorted((root / "dlnet" / "zoo").glob("ops_*.py")):
        if f.name not in doc:
            missing.append(f"dlnet/zoo/{f.name}")
    return missing


def test_architecture_doc_lists_every_module():
    doc = (ROOT / "doc" / "architecture.md").read_text()
    assert _unlisted_modules(doc, ROOT) == []


def test_architecture_doc_check_fails_on_a_planted_gap():
    doc = (ROOT / "doc" / "architecture.md").read_text()
    gap = doc.replace("`dlnet/design_run.py`", "`dlnet/something_else.py`").replace(
        "ops_static.py", "ops_gone.py"
    )
    assert _unlisted_modules(gap, ROOT) == ["dlnet/design_run.py", "dlnet/zoo/ops_static.py"]
