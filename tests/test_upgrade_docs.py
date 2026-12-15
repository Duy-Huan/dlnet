"""upgrade/ stays consistent: template headings, status table, scenario IDs, versions."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UPGRADE = ROOT / "upgrade"
STATUSES = ("proposed", "approved", "in-progress", "done", "dropped")
HEADINGS = [
    "Goal",
    "Scope",
    "Non-goals",
    "Design",
    "Packaging",
    "Migration",
    "Test plan",
    "QA scenarios",
    "Acceptance",
]
VERSION_FILE = re.compile(r"v(\d+)\.(\d+)\.(\d+)\.md")


def _versions() -> list[Path]:
    return sorted(p for p in UPGRADE.glob("v*.md"))


def _key(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in v.split("."))


def _status(path: Path) -> str:
    m = re.search(r"^Status: (\S+)\s*$", path.read_text(), re.MULTILINE)
    assert m, f"{path.name}: no Status line"
    return m.group(1)


def _scenario_ids() -> set[str]:
    return {p.stem for p in (ROOT / "qa" / "scenarios").glob("*.md") if p.stem != "README"}


def test_there_are_version_files_and_names_are_versions():
    files = _versions()
    assert files
    for p in files:
        assert VERSION_FILE.fullmatch(p.name), p.name
        assert p.read_text().startswith(f"# {p.stem} - "), p.name


def test_every_file_has_the_template_headings_and_header_lines():
    for p in [UPGRADE / "TEMPLATE.md", *_versions()]:
        text = p.read_text()
        assert _status(p) in STATUSES, p.name
        assert re.search(r"^Depends on: .+", text, re.MULTILINE), p.name
        assert re.search(r"^Evidence: .+", text, re.MULTILINE), p.name
        found = re.findall(r"^## (.+)$", text, re.MULTILINE)
        assert found == HEADINGS, f"{p.name}: {found}"
        assert re.search(r"^- \[[ x]\] ", text.split("## Acceptance")[1], re.MULTILINE), p.name


def test_readme_table_lists_every_file_with_its_status():
    readme = (UPGRADE / "README.md").read_text()
    rows = re.findall(r"^\| \[(v[\d.]+)\]\(([^)]+)\) \|[^|]*\| (\S+) \|", readme, re.MULTILINE)
    assert {r[0] for r in rows} == {p.stem for p in _versions()}
    for name, link, status in rows:
        assert (UPGRADE / link).is_file(), link
        assert status == _status(UPGRADE / link), name
    for target in re.findall(r"\]\(([^)#:]+)(?:#[^)]*)?\)", readme):
        assert (UPGRADE / target).exists(), f"broken link {target}"


def test_depends_on_names_existing_versions():
    names = {p.stem for p in _versions()}
    for p in _versions():
        dep = re.search(r"^Depends on: (.+)$", p.read_text(), re.MULTILINE).group(1)
        for d in re.findall(r"v\d+\.\d+\.\d+", dep):
            assert d in names and d != p.stem, f"{p.name}: {d}"


def test_cited_scenario_ids_exist():
    known = _scenario_ids()
    assert known
    for p in [*_versions(), ROOT / "qa" / "CHECKLIST.md"]:
        for sid in re.findall(r"\b(?:INST|UPD|UNI|MCP|REG|AGENT)-\d{3}\b", p.read_text()):
            assert sid in known, f"{p.name}: unknown scenario {sid}"


def test_done_version_is_not_above_the_project_version():
    current = re.search(
        r'^version = "([^"]+)"', (ROOT / "pyproject.toml").read_text(), re.MULTILINE
    )
    for p in _versions():
        if _status(p) == "done":
            assert _key(p.stem[1:]) <= _key(current.group(1)), p.name


def test_upgrade_is_outside_the_container_context():
    for name in (".containerignore", ".dockerignore"):
        assert "upgrade" in (ROOT / name).read_text().split(), name
