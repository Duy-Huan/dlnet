"""`commit` and `train`: the work inside an experiment worktree, for a caller without a shell.

An agent of `dlnet chat --exp E012` below the permission `full` can edit files but run no command,
so the two steps between an edit and `validate` are functions of DLNet: `commit` records everything
that changed in the worktree on the experiment's branch (never anywhere else), `train` starts the
project's own `scripts/train.py E012` there, in the project's python. Neither touches `main`.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .. import gpuenv, mlflow_cli
from ..cli_util import child_env
from ..gitops import guard
from ..gitops.repo import changed_files, run_git, status
from . import gate, lifecycle, registry
from .agents import agent_env, blocking, describe
from .errors import ExpError
from .paths import project_root

SCRIPT = "scripts/train.py"
SEEDS_RE = re.compile(r"\d+(\s*,\s*\d+)*")


def _worktree(root: Path, exp_id: str) -> Path:
    """The folder of the experiment, on its own branch and with no open merge; else `ExpError`."""
    entry = registry.require(root, exp_id)
    wt = root / str(entry["path"])
    if not wt.is_dir():
        raise ExpError(
            f"the worktree folder is missing ({wt}): `dlnet exp update {exp_id}` restores it"
        )
    st = status(wt)
    if st["merging"]:
        raise ExpError(f"{exp_id} has a merge in progress: finish it first "
                       f"(dlnet git resolve --repo {wt})")  # fmt: skip
    if st["branch"] != entry["branch"]:
        raise ExpError(f"{wt} is not on its branch: `git checkout {entry['branch']}` there first")
    return wt


def commit(path: Path | str, exp_id: str, message: str) -> dict[str, Any]:
    """Commit every change of the worktree of `exp_id` (new files too, ignored ones not) on the
    experiment's branch: `{id, branch, sha, message, files}`. The subject becomes
    `exp(E012): <message>`. `ExpError` with no message, nothing to commit, an open merge, another
    branch checked out there, or a commit git refuses (a hook)."""
    root = project_root(path)
    wt = _worktree(root, exp_id)
    guard.check_agent_write(wt, "commit")
    text = " ".join(str(message or "").split())
    if not text:
        raise ExpError("a commit needs a message: say what changed and why")
    text = f"exp({exp_id}): " + re.sub(rf"^(exp\({exp_id}\)|{exp_id}):\s*", "", text)
    run_git(wt, ["add", "-A"])
    files = sorted(f["path"] for f in changed_files(wt))
    if not files:
        raise ExpError(f"{exp_id} has nothing to commit: the worktree {wt} has no change")
    res = run_git(wt, ["commit", "-q", "-m", text], check=False)
    if res.returncode != 0:
        raise ExpError(f"git refused the commit: {(res.stderr or res.stdout).strip()}")
    return {"id": exp_id, "branch": status(wt)["branch"], "message": text, "files": files,
            "sha": run_git(wt, ["rev-parse", "HEAD"]).stdout.strip()}  # fmt: skip


def _python(root: Path) -> tuple[list[str], str]:
    """The python of the project (as in step 2 of the gate). An installed DLNet that would only find
    a python on the PATH takes its own GPU environment first: that one has torch."""
    argv, source = gate.project_python(root, gate.Options())
    ready = gpuenv.ready_python() if source.endswith("on PATH") else None
    return ([str(ready)], "DLNet's GPU environment") if ready else (argv, source)


def ready_to_train(path: Path | str, exp_id: str, *, seeds: str | None = None) -> Path:
    """The worktree of `exp_id` when a training can start there now. `ExpError` when the worktree
    has uncommitted changes (a run must trace to a commit), something runs there, the project has no
    `scripts/train.py` or the seeds are not a list of numbers."""
    if seeds and not SEEDS_RE.fullmatch(seeds):
        raise ExpError(f"bad seeds {seeds!r}: whole numbers separated by commas, 1,2,3")
    root = project_root(path)
    wt = _worktree(root, exp_id)
    dirty = [f["path"] for f in status(wt)["changed"]]
    if dirty:
        raise ExpError(f"{exp_id} has uncommitted changes ({', '.join(dirty[:5])}): commit them "
                       "first, every run must trace to a commit")  # fmt: skip
    if not (wt / SCRIPT).is_file():
        raise ExpError(f"{exp_id} has no {SCRIPT}: train it in {wt} with your own command")
    busy = blocking(root, exp_id)
    if busy:
        raise ExpError(f"something runs in {wt} ({describe(busy)}): wait for it or stop it")
    return wt


def train(
    path: Path | str, exp_id: str, *, seeds: str | None = None, device: str | None = None,
    to_stderr: bool = False,
) -> dict[str, Any]:  # fmt: skip
    """Run the project's `scripts/train.py <exp_id>` in the worktree and wait for it. Its output
    goes to this process's stdout (`to_stderr`: to stderr). With an MLflow server set
    (`mlflow_cli.for_project`) every seed is recorded there. Returns `{id, ok, returncode, command,
    python_source, runs, next}`. `ExpError` for what `ready_to_train` refuses, or when the python
    cannot be started."""
    wt = ready_to_train(path, exp_id, seeds=seeds)
    root = project_root(path)
    python, source = _python(root)
    argv = [*python, SCRIPT, exp_id]
    if seeds:  # one argument per seed: `--seeds 1 2 3` is what the script reads (BUG-047)
        argv += ["--seeds", *(s.strip() for s in seeds.split(","))]
    if device:
        argv += ["--device", device]
    env = {**child_env(), **mlflow_cli.for_project(root), **agent_env(root, exp_id)}
    sys.stdout.flush()
    try:
        code = subprocess.run(argv, cwd=str(wt), env=env, check=False,
                              stdout=2 if to_stderr else None).returncode  # fmt: skip
    except OSError as exc:
        raise ExpError(f"cannot start {python[0]} ({source}): {exc}") from None
    if code == 0:
        then = (f"commit the log row (`dlnet exp commit {exp_id} \"result\"`), then "
                f"`dlnet exp validate {exp_id}`")  # fmt: skip
    else:
        then = (f"training failed (exit {code}): the lines above say why; python: {python[0]} "
                f"({source}; `test_python` in dlnet.project.yaml names another)")  # fmt: skip
    return {"id": exp_id, "ok": code == 0, "returncode": code, "command": argv,
            "python_source": source, "runs": lifecycle.runs(root, exp_id), "next": then}  # fmt: skip
