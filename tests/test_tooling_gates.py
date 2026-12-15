"""The static-analysis gates (mypy, shellcheck) stay wired into CI, ci_local.py and the dev image.

Pure Python (no torch); the tools themselves run in the gates, these tests only pin the wiring and
that the mypy baseline document and the per-module overrides in pyproject.toml tell the same story.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASELINE = ROOT / "qa" / "reports" / "2.5.0" / "mypy-baseline.md"
SHELL_FILES = [
    "packaging/linux/postinst",
    "packaging/linux/prerm",
    "packaging/macos/postinstall",
    "scripts/hooks/pre-push",
    "scripts/setup_env.sh",
]


def _ci_local():
    spec = importlib.util.spec_from_file_location(
        "ci_local_script", ROOT / "scripts" / "ci_local.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _overridden_modules() -> list[str]:
    """Modules that pyproject.toml exempts from mypy (the not yet clean ones)."""
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    out: list[str] = []
    for block in re.findall(
        r"\[\[tool\.mypy\.overrides\]\](.*?)(?=^\[|\Z)", text, re.DOTALL | re.MULTILINE
    ):
        m = re.search(r"module\s*=\s*\[(.*?)\]", block, re.DOTALL)
        out += re.findall(r'"([^"]+)"', m.group(1)) if m else []
    return out


def test_mypy_is_configured_and_every_exempt_module_is_in_the_baseline():
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "[tool.mypy]" in text
    exempt = _overridden_modules()
    assert exempt, "the modules that do not pass yet must be listed so they can be tightened"
    baseline = BASELINE.read_text(encoding="utf-8")
    missing = [m for m in exempt if f"`{m}`" not in baseline]
    assert not missing, f"not in {BASELINE.name}: {missing}"
    listed = set(re.findall(r"^\| `([\w.]+)` \|", baseline, re.MULTILINE))
    assert listed == set(exempt), "the baseline table and the overrides must list the same modules"


def test_every_listed_module_exists():
    for m in _overridden_modules():
        assert (ROOT / (m.replace(".", "/") + ".py")).exists(), m


def test_mypy_and_shellcheck_run_in_ci_and_in_ci_local():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "mypy" in ci and "shellcheck" in ci
    quick = {name: " ".join(map(str, cmd)) for name, cmd in _ci_local().QUICK}
    assert any("mypy" in c for c in quick.values())
    shell = next(c for c in quick.values() if "shellcheck" in c)
    assert all(f in shell for f in SHELL_FILES)


def test_dev_image_has_the_tools():
    assert "mypy" in (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "shellcheck" in (ROOT / "Containerfile.dev").read_text(encoding="utf-8")


def test_the_shell_file_list_covers_every_tracked_shell_script():
    names = subprocess.run(
        ["git", "ls-files", "packaging", "scripts"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split()
    found = []
    for n in names:
        p = ROOT / n
        if (
            p.is_file()
            and p.read_bytes()[:2] == b"#!"
            and b"sh" in p.read_bytes().split(b"\n", 1)[0]
        ):
            found.append(n)
    if names:  # git can be briefly unavailable in a shared worktree setup
        assert sorted(found) == sorted(SHELL_FILES)
