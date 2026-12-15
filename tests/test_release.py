"""Release contract: version, CHANGELOG and notes must agree, or `release.yml` would fail or lie.

Pure Python (no torch), so it runs on every CI matrix entry.
"""

from __future__ import annotations

import importlib.util
import re
import textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.regression

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("release_script", ROOT / "scripts" / "release.py")
release = importlib.util.module_from_spec(spec)
spec.loader.exec_module(release)


def make_repo(tmp_path, pyproject="0.2.0", package="0.2.0", changelog=None):
    (tmp_path / "dlnet").mkdir()
    (tmp_path / "pyproject.toml").write_text(f'[project]\nname = "x"\nversion = "{pyproject}"\n')
    (tmp_path / "dlnet" / "__init__.py").write_text(f'__version__ = "{package}"\n')
    if changelog is None:
        changelog = textwrap.dedent(
            """\
            # Changelog

            ## [Unreleased]

            ## [0.2.0] - 2026-02-01

            ### Added
            - b

            ## [0.1.0] - 2026-01-01

            - a

            [Unreleased]: https://example.com/compare
            """
        )
    (tmp_path / "CHANGELOG.md").write_text(changelog, encoding="utf-8")
    return tmp_path


def test_the_real_repo_is_release_ready():
    assert release.check() == []
    assert release.pyproject_version() == release.package_version()


def test_real_changelog_notes_are_non_empty_and_have_no_link_footer():
    body = release.notes(release.pyproject_version())
    assert body and not re.search(r"^\[[^\]]+\]: ", body, re.MULTILINE)


def test_valid_repo_passes_and_notes_are_extracted_per_version(tmp_path):
    r = make_repo(tmp_path)
    assert release.check(r) == []
    assert release.notes("0.2.0", r) == "### Added\n- b"
    assert release.notes("0.1.0", r) == "- a"


@pytest.mark.parametrize(
    ("kwargs", "needle"),
    [
        ({"package": "0.1.9"}, "mismatch"),
        ({"pyproject": "0.2", "package": "0.2"}, "not X.Y.Z"),
        ({"pyproject": "0.3.0", "package": "0.3.0"}, "newest CHANGELOG"),  # bumped, no notes
        ({"changelog": "# C\n\n## [0.2.0] - 2026-02-01\n- b\n"}, "Unreleased"),
        ({"changelog": "# C\n\n## [Unreleased]\n\n## [0.2.0]\n- b\n"}, "needs a date"),
        ({"changelog": "# C\n\n## [Unreleased]\n\n## [0.2.0] - 2026-02-01\n\n"}, "is empty"),
        (
            {
                "changelog": "# C\n\n## [Unreleased]\n\n## [0.1.0] - 2026-01-01\n- a\n\n"
                "## [0.2.0] - 2026-02-01\n- b\n"
            },
            "newest first",
        ),
    ],
)
def test_check_rejects_inconsistent_releases(tmp_path, kwargs, needle):
    errors = release.check(make_repo(tmp_path, **kwargs))
    assert any(needle in e for e in errors), errors


def test_notes_for_unknown_version_fails_loudly(tmp_path):
    with pytest.raises(SystemExit):
        release.notes("9.9.9", make_repo(tmp_path))


def test_workflows_wire_release_after_promote():
    """promote -> release is the only automatic path (GITHUB_TOKEN merges trigger no other workflow)."""
    import yaml

    promote = yaml.safe_load((ROOT / ".github/workflows/promote.yml").read_text())
    rel = promote["jobs"]["release"]
    assert rel["needs"] == "promote" and rel["uses"].endswith("release.yml")
    assert rel["permissions"]["contents"] == "write"
    wf = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    triggers = wf.get("on", wf.get(True))
    assert {"workflow_call", "workflow_dispatch"} <= set(triggers)


def test_promote_runs_only_when_the_main_agent_dispatches_it():
    """A push to dev only runs CI; merging dev into main and releasing is the main agent's step."""
    import yaml

    promote = yaml.safe_load((ROOT / ".github/workflows/promote.yml").read_text())
    assert list(promote.get("on", promote.get(True))) == ["workflow_dispatch"]
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert "dev" in ci.get("on", ci.get(True))["push"]["branches"]


def test_release_gate_cannot_be_weakened():
    """No tag without 100 % coverage, the regression job and a green CI (agent.md 11.3)."""
    import tomllib
    import yaml

    cfg = tomllib.loads((ROOT / "pyproject.toml").read_text())
    assert cfg["tool"]["coverage"]["report"]["fail_under"] == 100
    assert "regression" in cfg["tool"]["pytest"]["ini_options"]["markers"][0]
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
    assert {"regression", "coverage", "test", "e2e", "lint"} <= set(ci["jobs"])
    assert "coverage report" in (ROOT / ".github/workflows/ci.yml").read_text()
    wf = yaml.safe_load((ROOT / ".github/workflows/release.yml").read_text())
    assert wf["jobs"]["gate"]["uses"].endswith("ci.yml")
    assert "gate" in wf["jobs"]["installers"]["needs"]
    triggers = wf.get("on", wf.get(True))
    assert triggers["workflow_call"]["inputs"]["ci_done"]["default"] is False
    promote = yaml.safe_load((ROOT / ".github/workflows/promote.yml").read_text())
    assert promote["jobs"]["release"]["with"]["ci_done"] is True
    assert promote["jobs"]["release"]["needs"] == "promote"
    assert promote["jobs"]["promote"]["needs"] == "ci"


# --- npm launcher (packaging/npm) stays on the project version ---


def _tree(tmp_path, with_npm=True):
    import shutil

    for f in ("pyproject.toml", "CHANGELOG.md"):
        shutil.copy(ROOT / f, tmp_path / f)
    (tmp_path / "dlnet").mkdir()
    shutil.copy(ROOT / "dlnet" / "__init__.py", tmp_path / "dlnet" / "__init__.py")
    if with_npm:
        (tmp_path / "packaging" / "npm").mkdir(parents=True)
        shutil.copy(ROOT / release.NPM_PACKAGE, tmp_path / release.NPM_PACKAGE)
    return tmp_path


def test_repo_npm_package_matches_pyproject_version():
    import json

    pkg = json.loads((ROOT / release.NPM_PACKAGE).read_text())
    assert pkg["name"] == "dlnet-mcp"
    assert pkg["version"] == release.pyproject_version()
    assert release.check() == []


def test_check_flags_npm_version_drift(tmp_path):
    root = _tree(tmp_path)
    assert release.check(root) == []
    p = root / release.NPM_PACKAGE
    p.write_text(p.read_text().replace(f'"{release.pyproject_version()}"', '"0.0.1"', 1))
    errs = release.check(root)
    assert any("packaging/npm/package.json='0.0.1'" in e for e in errs), errs


def test_check_skips_a_tree_without_the_npm_package(tmp_path):
    root = _tree(tmp_path, with_npm=False)
    assert release.npm_version(root) is None
    assert release.check(root) == []


def test_bump_rewrites_the_npm_version_and_keeps_the_rest(tmp_path):
    import json

    root = _tree(tmp_path)
    before = json.loads((root / release.NPM_PACKAGE).read_text())
    cl = root / "CHANGELOG.md"
    cl.write_text(cl.read_text().replace("## [Unreleased]\n", "## [Unreleased]\n\n- x\n", 1))
    release.bump("9.9.9", "2030-01-01", root)
    after = json.loads((root / release.NPM_PACKAGE).read_text())
    assert after["version"] == "9.9.9"
    assert {k: v for k, v in after.items() if k != "version"} == {
        k: v for k, v in before.items() if k != "version"
    }
    assert release.npm_version(root) == "9.9.9"
    assert release.check(root) == []


def test_npm_version_without_a_version_field_is_reported(tmp_path):
    root = _tree(tmp_path)
    (root / release.NPM_PACKAGE).write_text("{}")
    assert release.npm_version(root) == ""
    assert any("version mismatch" in e for e in release.check(root))
