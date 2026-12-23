"""Shared builders of tests/test_exp_gate*.py: a research project with a baseline on main, and
experiments with runs. Real git in a temporary folder."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from dlnet import exp
from dlnet.project import explog, manifest, template

BASE = {1: 0.90, 2: 0.91, 3: 0.89}
BETTER = {1: 0.951, 2: 0.959, 3: 0.941}
TIE = {1: 0.905, 2: 0.90, 3: 0.895}
WORSE = {1: 0.80, 2: 0.82, 3: 0.78}
TEST_OK = (
    "from pathlib import Path\n\n\ndef test_marker():\n"
    "    assert not Path('FAIL').exists()\n"
)


def git(root: Path, *args: str) -> str:
    res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return res.stdout.strip()


def commit_all(root: Path, msg: str = "wip") -> str:
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", msg)
    return git(root, "rev-parse", "HEAD")


def split_sha(root: Path) -> str:
    return hashlib.sha256((root / "splits" / "splits.json").read_bytes()).hexdigest()


def write_runs(
    wt: Path, exp_id: str, values: dict[int, float], *, commit: str | None = None,
    dirty: bool = False, data: str | None = None, epochs: int = 5, split: str | None = None,
    status: str = "done", exp_name: str | None = None, branch: str = "", test: float = 0.9,
    root: Path | None = None, base_dir: Path | None = None,
) -> None:  # fmt: skip
    """`runs/<exp_id>/seed-N/run.json` for each seed (in `base_dir` when given)."""
    top = root or wt
    commit = commit or git(wt, "rev-parse", "HEAD")
    for seed, val in values.items():
        folder = (base_dir or wt / "runs" / exp_id) / f"seed-{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        info = {
            "id": exp_id, "commit": commit, "dirty": dirty, "seed": seed, "status": status,
            "exp": exp_id if exp_name is None else exp_name, "branch": branch,
            "data": manifest.digest(top) if data is None else data, "epochs": epochs,
            "split_sha256": split_sha(top) if split is None else split,
            "metrics": {"val_acc": val, "test_acc": test},
        }  # fmt: skip
        (folder / "run.json").write_text(json.dumps(info))


def make_project(tmp_path: Path) -> Path:
    """A research project: tests that pass, data + manifest, baseline E001 `done` on main with
    three seeds. HEAD is `dev` (equal to `main`), so main is not checked out."""
    root = Path(template.create_project("lab", tmp_path / "work", git=True)["path"])
    git(root, "checkout", "-q", "main")
    git(root, "rm", "-q", "-r", "tests")
    (root / "tests").mkdir()
    (root / "tests" / "test_marker.py").write_text(TEST_OK)
    (root / "a.txt").write_text("1")
    (root / "data").mkdir(exist_ok=True)
    (root / "data" / "d.csv").write_text("x,y\n1,2\n")
    manifest.write(root)
    (root / "configs" / "exp").mkdir(parents=True, exist_ok=True)
    (root / "configs" / "exp" / "E001.yaml").write_text('id: E001\nhypothesis: "baseline"\n')
    base_commit = commit_all(root, "tests, data, config")
    explog.append_row(root / "experiments" / "LOG.md", {
        "ID": "E001", "hypothesis": "baseline mlp", "config": "configs/exp/E001.yaml",
        "commit": base_commit[:12], "data": manifest.digest(root)[:12],
        "result": "val_acc=0.9000", "mlflow": "-", "status": "done",
    })  # fmt: skip
    commit_all(root, "log E001")
    write_runs(root, "E001", BASE, commit=base_commit, exp_name="", branch="main")
    git(root, "checkout", "-q", "dev")
    git(root, "merge", "-q", "--ff-only", "main")
    return root


def make_exp(
    root: Path, hypothesis: str = "wider is better", values: dict[int, float] | None = None, **kw
) -> tuple[str, Path]:
    """Start an experiment, commit a change in its worktree and write its runs there."""
    got = exp.start(root, hypothesis)
    wt = Path(got["abs_path"])
    (wt / f"{got['id'].lower()}.txt").write_text("change")
    commit_all(wt, f"work for {got['id']}")
    write_runs(wt, got["id"], BETTER if values is None else values, branch=got["branch"], **kw)
    return got["id"], wt
