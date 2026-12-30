"""`scripts/ci_local.py --coverage`: the local copy of the CI `coverage` job (v2.10.0 QA package).

The gate must run exactly the commands of the job in .github/workflows/ci.yml, alone or after
`--full`, and inside the Podman dev image with `--podman`. No test here starts a real podman or a
real test run: subprocess.run is replaced and `fake_bins` answers the container engine.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess as sp
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture
def ci_local():
    spec = importlib.util.spec_from_file_location("ci_local_cov", ROOT / "scripts" / "ci_local.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ci_coverage_commands() -> list[str]:
    """The shell lines of the `coverage` job's run step in ci.yml."""
    text = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    job = text.split("\n  coverage:\n", 1)[1].split("\n\n", 1)[0]
    run = job.split("run: |\n", 1)[1]
    return [line.strip() for line in run.splitlines() if line.strip()]


def _plain(cmd: list[str], py: str) -> str:
    """A gate command as the shell line of the job (the interpreter and `-m` form removed)."""
    line = " ".join(cmd).replace(f"{py} -m ", "")
    return re.sub(r"^coverage ", "coverage ", line)


def test_coverage_gates_are_the_commands_of_the_ci_job(ci_local):
    """Same commands, same order, as ci.yml (an erase of stale parallel data may come first)."""
    ci = _ci_coverage_commands()
    assert ci == [
        "coverage run -m pytest -q -p no:cacheprovider",
        "coverage combine",
        "coverage report",
    ]
    gates = [(n, c) for n, c in ci_local.COVERAGE]
    plain = [_plain(c, ci_local.PY) for _, c in gates]
    assert plain[0] == "coverage erase"  # leftover .coverage.* files would be combined too
    assert plain[1:] == ci
    assert all(c[:3] == [ci_local.PY, "-m", "coverage"] for _, c in gates)


def test_coverage_flag_alone_runs_only_the_coverage_gates(ci_local, monkeypatch):
    seen = []
    monkeypatch.setattr(ci_local, "run", lambda gates: seen.append(list(gates)) or 0)
    assert ci_local.main(["--coverage"]) == 0
    assert seen == [list(ci_local.COVERAGE)]


def test_coverage_after_full_runs_both_in_that_order(ci_local, monkeypatch):
    seen = []
    monkeypatch.setattr(ci_local, "run", lambda gates: seen.append(list(gates)) or 0)
    assert ci_local.main(["--full", "--coverage"]) == 0
    assert seen == [[*ci_local.FULL, *ci_local.COVERAGE]]
    seen.clear()
    ci_local.main(["--quick", "--coverage"])
    assert seen == [[*ci_local.QUICK, *ci_local.COVERAGE]]


def test_without_the_flag_nothing_changes(ci_local, monkeypatch):
    seen = []
    monkeypatch.setattr(ci_local, "run", lambda gates: seen.append(list(gates)) or 0)
    ci_local.main([])
    ci_local.main(["--quick"])
    ci_local.main(["--full"])
    assert seen == [ci_local.DEFAULT, ci_local.QUICK, ci_local.FULL]


def test_run_stops_reporting_ok_when_the_coverage_floor_fails(ci_local, monkeypatch, capsys):
    """`coverage report` exits 2 under the floor: the gate run is FAILED and says which gate."""

    def fake(cmd, **kw):
        bad = cmd[-1] == "report"
        return sp.CompletedProcess(cmd, 2 if bad else 0, "TOTAL 99%\n", "")

    monkeypatch.setattr(ci_local.subprocess, "run", fake)
    assert ci_local.run(ci_local.COVERAGE) == 1
    out = capsys.readouterr().out
    assert "FAILED: coverage report" in out and "TOTAL 99%" in out


def test_podman_runs_the_coverage_gate_in_the_dev_image(ci_local, fake_bins, monkeypatch, tmp_path):
    """`--podman --coverage` builds the dev image, runs ci_local.py --coverage inside it, and a
    second container is never started on the worktree while it runs."""
    wt = tmp_path / "wt"
    wt.mkdir()
    monkeypatch.setattr(ci_local, "ROOT", wt)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return sp.CompletedProcess(cmd, 0)

    monkeypatch.setattr(ci_local.subprocess, "run", fake_run)
    assert ci_local.main(["--full", "--podman", "--coverage"]) == 0
    assert [c[:2] for c in calls] == [
        ["podman", "ps"],
        ["podman", "build"],
        ["podman", "run"],
    ]  # one run, one container
    assert calls[-1][-3:] == ["scripts/ci_local.py", "--full", "--coverage"]
    assert "--podman" not in calls[-1]


def test_podman_build_failure_stops_before_any_run(ci_local, fake_bins, monkeypatch, tmp_path):
    monkeypatch.setattr(ci_local, "ROOT", tmp_path)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return sp.CompletedProcess(cmd, 1)

    monkeypatch.setattr(ci_local.subprocess, "run", fake_run)
    assert ci_local.main(["--podman", "--coverage"]) == 1
    assert [c[:2] for c in calls] == [["podman", "ps"], ["podman", "build"]]


def test_the_merge_rule_is_written_down():
    """CLAUDE.md and agent.md section 11 say: merge_ready only with --full and --coverage green."""
    for name in ("CLAUDE.md", "agent.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        assert "--full" in text and "--coverage" in text, name
        assert "merge_ready" in text and "second container" in text, name


def test_ci_checks_with_the_ruff_and_mypy_of_the_dev_image():
    """mypy 2.5.0 came out between a green local gate (2.4.1) and the CI run of the same commit, and
    turned it red. The CI setup installs the checkers with the pins of requirements-dev.txt."""
    root = Path(__file__).resolve().parents[1]
    run = yaml.safe_load((root / ".github/actions/setup-dlnet-dev/action.yml").read_text())
    script = run["runs"]["steps"][-1]["run"]
    pattern = re.search(r"grep -E '([^']+)' requirements-dev\.txt", script)[1]
    pins = [
        x for x in (root / "requirements-dev.txt").read_text().splitlines() if re.match(pattern, x)
    ]
    assert [p.split("==")[0] for p in pins] == ["ruff", "mypy", "types-PyYAML"]
    assert 'pip install -e ".[dev,design,import]" -c "$RUNNER_TEMP/checkers.txt"' in script
