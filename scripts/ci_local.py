"""Run the CI gates locally BEFORE pushing, so GitHub Actions does not find the failure first.

    python scripts/ci_local.py            # default: what fails most often, about 3 minutes
    python scripts/ci_local.py --quick    # seconds: lint, format, release + docs checks, repo-hygiene tests
    python scripts/ci_local.py --full     # everything CI runs on Linux: all tests incl. e2e (10+ min)
    python scripts/ci_local.py --install  # git pre-push hook: every `git push` runs the gates first
    python scripts/ci_local.py --podman   # run the chosen gates inside the Podman dev image (Containerfile.dev)
    python scripts/ci_local.py --coverage # the CI `coverage` job: whole suite under coverage, combine, report (floor 100%)
    python scripts/ci_local.py --full --coverage --podman   # the merge gate: both, in the dev image

Same commands as .github/workflows/ci.yml (jobs lint, regression, test, e2e, coverage). Not
reproduced locally: the macOS / Windows env-setup jobs. `--coverage` alone runs only the coverage job
(about 20 minutes); after `--full` or `--quick` it is appended to that run. A branch reports
`merge_ready` only when `--full` and `--coverage` are both green, and no second container may run on
the same worktree while a gate runs. The hook (scripts/hooks/pre-push)
runs --quick when the push only changes example data/results (examples/*/*/input|output|qc), the
default gates otherwise; `git push --no-verify` skips it and should be said out loud when used.
"""

from __future__ import annotations

import hashlib
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PY = sys.executable
PYTEST = [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider"]

SHELL_FILES = [
    "packaging/linux/postinst",
    "packaging/linux/prerm",
    "packaging/macos/postinstall",
    "scripts/hooks/pre-push",
    "scripts/setup_env.sh",
]
QUICK = [
    ("ruff check", [PY, "-m", "ruff", "check", "."]),
    ("ruff format --check", [PY, "-m", "ruff", "format", "--check", "."]),
    ("mypy", [PY, "-m", "mypy"]),
    ("shellcheck", ["shellcheck", *SHELL_FILES]),
    ("release check (versions, CHANGELOG)", [PY, "scripts/release.py", "check"]),
    ("docs rule (README.md, doc/)", [PY, "scripts/release.py", "docs"]),
    ("repo hygiene + docs tests", [*PYTEST, "tests/test_env_setup.py", "tests/test_docs.py", "tests/test_release.py", "tests/test_paper.py", "tests/test_tooling_gates.py"]),
]  # fmt: skip
DEFAULT = [*QUICK, ("regression suite", [*PYTEST, "-m", "regression"])]
FULL = [
    *QUICK,
    ("unit + regression tests", [*PYTEST, "-m", "not e2e"]),
    ("e2e", [*PYTEST, "-m", "e2e"]),
]
# the `coverage` job of ci.yml (tests/test_ci_local.py compares them); `erase` first so that
# `.coverage.*` files of an earlier run are not combined into this one
COVERAGE = [
    ("coverage erase", [PY, "-m", "coverage", "erase"]),
    ("coverage run (unit + regression + e2e)", [PY, "-m", "coverage", "run", "-m", "pytest", "-q", "-p", "no:cacheprovider"]),
    ("coverage combine", [PY, "-m", "coverage", "combine"]),
    ("coverage report", [PY, "-m", "coverage", "report"]),
]  # fmt: skip


def run(gates) -> int:
    failed = []
    for name, cmd in gates:
        t0 = time.time()
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        ok = r.returncode == 0
        print(f"[ci-local] {'ok  ' if ok else 'FAIL'} {name} ({time.time() - t0:.0f}s)", flush=True)
        if not ok:
            failed.append(name)
            print("\n".join((r.stdout + r.stderr).strip().splitlines()[-25:]), flush=True)
    print(f"[ci-local] {'ALL GATES PASSED' if not failed else 'FAILED: ' + ', '.join(failed)}")
    return 1 if failed else 0


def gate_name() -> str:
    """The container name of this worktree's gate: one name per worktree path."""
    return "dlnet-gate-" + hashlib.sha1(str(ROOT).encode()).hexdigest()[:12]


def running_gate(name: str) -> str | None:
    """`name<TAB>start time` of a live gate container of this worktree, or None."""
    fmt = "{{.Names}}\t{{.CreatedAt}}"
    ps = ["podman", "ps", "--filter", f"name=^{name}$", "--format", fmt]
    r = subprocess.run(ps, cwd=ROOT, capture_output=True, text=True, check=False)
    lines = (r.stdout or "").strip().splitlines()
    return lines[0] if lines else None


def refusal(name: str, found: str) -> str:
    started = found.split("\t", 1)[1] if "\t" in found else "unknown time"
    return (
        f"[ci-local] REFUSED: a gate container already runs on {ROOT}\n"
        f"  container: {name}, started {started}\n"
        "  a second one would relabel the tree (:Z) and kill the first with PermissionError.\n"
        f"  stop it:  podman stop {name}\n"
        f"  orphan of a killed (SIGKILL) ci_local.py:  podman rm -f {name}"
    )


def in_podman(argv) -> int:
    """Build the dev image and run these same gates in it, with the worktree bind-mounted.

    The container is named after the worktree, runs with `--init` (PID 1 forwards SIGTERM) and is
    stopped when this script ends on SIGINT, SIGTERM or an exception. A second run on the same
    worktree is refused while the first container lives."""
    name = gate_name()
    found = running_gate(name)
    if found:
        print(refusal(name, found), file=sys.stderr, flush=True)
        return 2
    inner = [a for a in argv if a != "--podman"]
    build = ["podman", "build", "-q", "-t", "dlnet-dev", "-f", "Containerfile.dev", "."]
    if subprocess.run(build, cwd=ROOT, check=False).returncode:
        return 1
    mounts = ["-v", f"{ROOT}:/src:Z"]
    git = ROOT / ".git"
    if (
        git.is_file()
    ):  # a git worktree: .git points at a directory outside the checkout; mount that too
        common = Path(git.read_text().split("gitdir:", 1)[1].strip()).parent.parent
        # `:z` (shared label): sibling worktrees run their gates at the same time on this directory
        mounts += ["-v", f"{common}:{common}:z"]
    run_cmd = [
        "podman",
        "run",
        "--rm",
        "--init",
        "--name",
        name,
        "--label",
        f"dlnet.gate={ROOT}",
        *mounts,
        "dlnet-dev",
        "python",
        "scripts/ci_local.py",
        *inner,
    ]

    def on_term(signum, frame):
        raise SystemExit(128 + signum)

    old = signal.signal(signal.SIGTERM, on_term)
    try:
        return subprocess.run(run_cmd, cwd=ROOT, check=False).returncode
    except BaseException:  # Ctrl-C, SIGTERM (SystemExit), any error: never leave the container
        subprocess.run(["podman", "stop", "-t", "10", name], cwd=ROOT, check=False)
        raise
    finally:
        signal.signal(signal.SIGTERM, old)


def main(argv) -> int:
    if "--podman" in argv:
        return in_podman(argv)
    if "--install" in argv:
        subprocess.run(["git", "config", "core.hooksPath", "scripts/hooks"], cwd=ROOT, check=True)
        print("pre-push hook installed (git config core.hooksPath scripts/hooks)")
        return 0
    chosen = QUICK if "--quick" in argv else FULL if "--full" in argv else DEFAULT
    if "--coverage" in argv:
        chosen = COVERAGE if not {"--quick", "--full"} & set(argv) else [*chosen, *COVERAGE]
    return run(chosen)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
