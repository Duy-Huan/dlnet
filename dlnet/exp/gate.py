"""The merge gate: `validate` (changes nothing) and the steps `merge` runs under the main lock.

Five steps, always in this order, each reported as `ok`, `failed` or `skipped` with the reason and
what to do (`report["steps"]`):

    1 tree           the experiment tree is clean, no merge is open, nothing runs there, the main
                     checkout (if any) is clean, and a merge into the CURRENT main has no conflict
                     (`git merge-tree`, no checkout; the log merges by row)
    2 tests          the project's own pytest on the merged result (a scratch checkout of the merge
                     commit that `merge` would make), not on the branch
    3 project_check  `dlnet project check` on that merged result, the shared data against
                     `data/manifest.json`, no real data file in the experiment, and an experiment
                     that does not touch the manifest or the splits
    4 verdict        E012 against the baseline, at least 3 seeds each side, `dlnet.stats`
    5 runs           every run behind the verdict: clean commit on the branch, same data version,
                     split and epochs as the baseline

Steps 2 and 3 are skipped when step 1 fails (a merge result that cannot land is not worth testing);
4 and 5 need the experiment's worktree. The report shape is documented in `report_shape()`.

`check` runs steps 1 to 3 only: what can be known before a training. It is not a validation: it
counts nothing and opens no merge.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import gpuenv
from ..cli_util import child_env, command_line
from ..gitops import guard, repo
from ..gitops import project as gitproject
from ..project import check as research_check
from ..project import explog, manifest
from ..project.runinfo import LOG
from . import lifecycle, mergetree, registry, verdict
from .agents import blocking, describe
from .errors import ExpError
from .paths import project_root

STEPS = (
    ("tree", "Tree, checkouts and a merge dry run against main"),
    ("tests", "The project's tests on the merged result"),
    ("project_check", "Project check and shared data on the merged result"),
    ("verdict", "Verdict against the baseline"),
    ("runs", "Runs behind the verdict"),
)
BEFORE_TRAINING = 3  # the steps `check` runs: they need no run
PYTEST_TIMEOUT = 3600.0
IS_WINDOWS = os.name == "nt"
ACCEPTABLE = ("tie", "below-best")
# what may change after the runs without making them stale: notes, tests, outputs
EXEMPT = ("experiments", "doc", "docs", "tests", "paper", ".agents", "runs")
METRIC_FILE = re.compile(r"metric|eval|split|score")
TAIL = 15


@dataclass
class Options:
    """What a caller may choose; every field has a safe default."""

    baseline: str | None = None
    metric: str | None = None
    mode: str | None = None
    accept: Any = ()  # a tuple of ACCEPTABLE words; a single word or None is accepted too
    reason: str | None = None
    tag: bool = False
    python: str | None = None
    test_timeout: float = PYTEST_TIMEOUT
    progress: Callable[[str], None] | None = None  # told when each step starts (a job's log)
    expect_head: str | None = None  # merge only if the experiment is still at this commit
    expect_target: str | None = None  # ... and main is still at this one (what the user allowed)

    def __post_init__(self) -> None:
        if not self.accept:
            self.accept = ()
        elif isinstance(self.accept, str):
            self.accept = (self.accept,)
        else:
            self.accept = tuple(self.accept)

    def check(self) -> None:
        for what in self.accept:
            if what not in ACCEPTABLE:
                raise ExpError(
                    f"cannot accept {what!r}: only {' and '.join(repr(a) for a in ACCEPTABLE)} "
                    "can be accepted"
                )
        if self.accept and not (self.reason or "").strip():
            raise ExpError(
                f"accepting {' and '.join(self.accept)} needs the reason: "
                f'--accept {self.accept[0]} --reason "..."'
            )
        if self.reason and not self.accept:
            raise ExpError("--reason goes with --accept tie (or below-best)")


def report_shape() -> dict[str, Any]:
    """The shape of a validate report (what the dashboard and MCP tool read), as an example.

    `ok` is True only when every step is `ok`. `scope` is `validate` (five steps) or `check` (the
    first three, before a training: no verdict). `steps` has one entry per step, in order:
    `{n, name, title, status, message, fix, details}`; `details` depends on the step (`tree`:
    `conflicts`, `problems`; `tests`: `command`, `returncode`, `tail`; `project_check`: `errors`,
    `warnings`; `runs`: `problems`; `verdict`: the verdict dict). `verdict` is the dict of
    `verdict.decide` (or None; its `verdict` is `better`, `tie`, `worse`, `too_few_seeds` or
    `seeds_differ`; `mode` says which way is better: `max` = higher), `baseline` says which one and how it was chosen, `validations` how
    often this experiment reached a verdict, `needs` what a merge must accept on purpose
    (`[{accept: tie|below-best, why}]`, empty when nothing), `notes` the caveats to show next to the numbers,
    `message` the merge commit message `merge` would use (None when there is no verdict)."""
    return {
        "id": "E012", "ok": False, "scope": "validate", "branch": "dlnet/exp/E012-x", "target": "main",
        "head": "sha", "target_tip": "sha", "metric": "val_acc", "mode": "max",
        "baseline": {"id": "E007", "source": "best_on_main", "score": 0.9, "best_id": "E007",
                     "best_score": 0.9, "unscored": []},
        "verdict": {"verdict": "better", "words": "better", "n": 3, "seeds": [1, 2, 3],
                    "mean_exp": 0.92, "mean_baseline": 0.9, "delta": 0.02, "p": 0.01,
                    "p_adj": 0.01, "noise": 0.005, "reason": "", "test": {}},
        "needs": [{"accept": "tie", "why": "tie, ...: val_acc 0.9 vs E007 0.9 (...)"}],
        "validations": 1, "accepted": ["tie"], "reason": None, "tag": None, "notes": ["..."],
        "message": "exp(E012): ... | val_acc 0.9200 vs E007 0.9000 | mlflow:-",
        "steps": [{"n": 1, "name": "tree", "title": "...", "status": "ok", "message": "",
                   "fix": "", "details": {}}],
    }  # fmt: skip


def _step(
    index: int, status: str, message: str = "", fix: str = "", **details: Any
) -> dict[str, Any]:
    name, title = STEPS[index - 1]
    return {"n": index, "name": name, "title": title, "status": status, "message": message,
            "fix": fix, "details": details}  # fmt: skip


def _say(opts: Options, index: int, last: int = len(STEPS)) -> None:
    if opts.progress is not None:
        opts.progress(f"step {index}/{last}: {STEPS[index - 1][1]} ...")


def _skipped(index: int, why: str) -> dict[str, Any]:
    return _step(index, "skipped", why)


# ------------------------------------------------------------------------------------ step 1


def _tree_problems(
    root: Path, entry: dict[str, Any], target: str, opts: Options
) -> tuple[list[str], dict[str, Any]]:
    """The problems of step 1 and what was found (`target_tip`, `head`, `merge`)."""
    exp_id = entry["id"]
    found: dict[str, Any] = {"merge": None, "target_tip": None, "head": None}
    problems: list[str] = []
    wt = root / entry["path"]
    if entry.get("state") != "active":
        problems.append(f"{exp_id} is {entry.get('state')}: only an active experiment is merged")
    tip = mergetree.rev(root, f"refs/heads/{target}")
    head = mergetree.rev(root, f"refs/heads/{entry['branch']}")
    found.update(target_tip=tip, head=head)
    if tip is None:
        problems.append(f"the branch {target!r} does not exist")
    if head is None:
        problems.append(f"the branch {entry['branch']} is gone")
    if not wt.is_dir():
        problems.append(
            f"the worktree folder {wt} is missing: `dlnet exp update {exp_id}` restores it"
        )
    elif head is not None:
        st = repo.status(wt)
        if st["detached"]:
            problems.append(f"{exp_id} is on a detached HEAD: check out {entry['branch']} there")
        if st["merging"]:
            problems.append("a merge is open in the worktree: finish it (dlnet git resolve) first")
        if st["changed"]:
            files = ", ".join(f["path"] for f in st["changed"][:5])
            problems.append(f"the experiment has uncommitted changes ({files}): commit them first")
        busy = blocking(root, exp_id)
        if busy:
            problems.append(f"something runs in the worktree ({describe(busy)}): stop it first")
    checkout = mergetree.checkout_of(root, target) if tip else None
    if checkout is not None:
        st = repo.status(checkout)
        if st["changed"] or st["merging"]:
            what = ", ".join(f["path"] for f in st["changed"][:5]) or "an open merge"
            look = command_line("git", "-C", checkout, "status")
            problems.append(
                f"{target} is checked out in {checkout} with uncommitted changes ({what}): commit "
                f"or discard them there first (`{look}`; the merge must not touch your edits)"
            )
    if opts.tag and mergetree.rev(root, f"refs/tags/exp/{exp_id}"):
        problems.append(f"the tag exp/{exp_id} exists already")
    if tip and head:
        if mergetree.git(root, "rev-list", "--count", f"{tip}..{head}") == "0":
            problems.append(
                f"nothing to merge: {entry['branch']} has no commit that {target} lacks"
            )
        merge = mergetree.merge_tree(root, tip, head)
        found["merge"] = merge
        for path in merge["conflicts"]:
            problems.append(f"conflict in {path}")
        problems.extend(merge["notes"])
    return problems, found


# ------------------------------------------------------------------------------------ steps 2, 3


def project_python(root: Path, opts: Options) -> tuple[list[str], str]:
    """`(argv, source)` of the python that runs the PROJECT's tests and its training: `--python`,
    `test_python` of `dlnet.project.yaml`, the project's `.venv`, the python that runs dlnet. An
    installed program is `dlnet` itself: there it is DLNet's GPU environment (`dlnet env setup`: it
    has torch and pytest), then `python3` or `python` on the PATH."""
    if opts.python:
        return [opts.python], "--python"
    configured = str(gitproject.read_config(root).get("test_python") or "").strip()
    if configured:
        return [configured], "test_python in dlnet.project.yaml"
    sub = ("Scripts", "python.exe") if IS_WINDOWS else ("bin", "python")
    venv = root.joinpath(".venv", *sub)
    if venv.exists():
        return [str(venv)], "the project's .venv"
    if not getattr(sys, "frozen", False):
        return [sys.executable], "the python that runs dlnet"
    ready = gpuenv.ready_python()
    if ready:
        return [ready], "DLNet's GPU environment"
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            return [found], f"{name} on PATH"
    raise ExpError("no python to run the project's tests")


def _pytest(root: Path, tmp: Path, opts: Options) -> dict[str, Any]:
    try:
        python, source = project_python(root, opts)
    except ExpError as exc:
        return {"returncode": None, "tail": [str(exc)], "timeout": False, "command": [],
                "python_source": "", "no_python": True}  # fmt: skip
    cmd = [*python, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    env = child_env()
    # (a training inside a test is not a run to record on MLflow)
    for key in ("PYTEST_ADDOPTS", "DLNET_EXP", "DLNET_EXP_BRANCH", "DLNET_EXP_ROOT",
                "MLFLOW_TRACKING_URI"):  # fmt: skip
        env.pop(key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PY_COLORS"] = "0"  # FORCE_COLOR of a CI would hide the FAILED lines read below
    # the merged sources first: an editable install of the project must not shadow them
    parts = [str(tmp / "src"), str(tmp), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(p for p in parts if p)
    out: dict[str, Any] = {"returncode": None, "tail": [], "timeout": False, "command": cmd,
                           "python_source": source, "no_python": False}  # fmt: skip
    try:
        res = subprocess.run(cmd, cwd=str(tmp), env=env, capture_output=True, text=True, errors="replace",
                             timeout=opts.test_timeout, check=False)  # fmt: skip
    except subprocess.TimeoutExpired:
        out["timeout"] = True
        return out
    except OSError as exc:
        out["tail"] = [str(exc)]
        return out
    out.update(returncode=res.returncode,
               tail=(res.stdout + res.stderr).strip().splitlines()[-TAIL:])  # fmt: skip
    return out


def _tests_step(res: dict[str, Any], timeout: float) -> dict[str, Any]:
    code = res["returncode"]
    if code == 0:
        return _step(2, "ok", "the project's tests pass on the merged result", **res)
    if res["timeout"]:
        return _step(2, "failed", f"the tests did not finish in {timeout:.0f} s",
                     "make them faster, or raise --test-timeout", **res)  # fmt: skip
    if res["no_python"]:
        return _step(2, "failed", " ".join(res["tail"]),
                     "create the project's environment (.venv with pytest in the project folder), "
                     "or name a python with --python or test_python in dlnet.project.yaml",
                     **res)  # fmt: skip
    if code is None:
        return _step(2, "failed", "pytest could not be started: " + " ".join(res["tail"]),
                     "install pytest in the python the gate uses (--python)", **res)  # fmt: skip
    if any("No module named pytest" in line for line in res["tail"]):
        python = res["command"][0]
        env = ("; `dlnet env setup` makes a GPU environment that has pytest and torch"
               if res["python_source"].endswith("on PATH") else "")  # fmt: skip
        return _step(2, "failed", f"pytest is not installed in {python} ({res['python_source']})",
                     f"{python} -m pip install pytest (or point --python / test_python at the "
                     f"project's environment{env})", **res)  # fmt: skip
    if code == 5:
        return _step(2, "failed", "the project has no tests: a gate cannot pass without them",
                     "add tests to tests/ (the template has examples)", **res)  # fmt: skip
    named = [line for line in res["tail"] if line.startswith(("FAILED ", "ERROR "))]
    return _step(2, "failed", f"pytest failed on the merged result (exit {code})"
                 + "".join(f"; {line}" for line in named[:3]),
                 "fix the tests (or the conflict between this branch and main), commit, validate again",
                 **res)  # fmt: skip


def _data_problems(root: Path, wt: Path) -> list[str]:
    """Real files, or links that leave the project's data, in the experiment's `data/`."""
    out: list[str] = []
    data = (root / "data").resolve()
    for path in sorted((wt / "data").rglob("*")):
        rel = path.relative_to(wt / "data").as_posix()
        if path.is_dir() or path.name in manifest.SKIP or path.name.startswith("."):
            continue
        if not path.is_symlink():
            out.append(
                f"data/{rel} is a real file in the experiment: main's data would not change, "
                "yours did (move it to main's data/ and list it in the manifest)"
            )
        elif data not in path.resolve().parents and path.resolve() != data:
            out.append(f"data/{rel} points outside the project's data/")
    return out


def _check_step(
    root: Path, tmp: Path, wt: Path, merge_base: str, head: str, exp_id: str
) -> dict[str, Any]:
    rep = research_check.check_all(tmp)
    # the merged result has the row as if it had landed; before the first run it names no data yet
    no_run = {"kind": "data_changed", "id": exp_id, "logged": explog.EMPTY}
    warnings = [w for w in rep["warnings"] if w != no_run]
    errors = [f"{e['kind']}: {e.get('path') or e.get('id') or ''}".strip() for e in rep["errors"]]
    problems = list(errors)
    for rel in ("data/manifest.json", "splits"):
        changed = mergetree.git(root, "diff", "--name-only", merge_base, head, "--", rel)
        if changed:
            problems.append(
                f"the experiment changes {', '.join(changed.splitlines())}: data versions and "
                "splits are not touched inside an experiment (make that change on main, then "
                "re-run the baseline)"
            )
    problems += _data_problems(root, wt)
    if problems:
        return _step(3, "failed", f"{len(problems)} problem(s): " + "; ".join(problems[:5]),
                     "fix them (`dlnet project check` shows the same list), commit, validate again",
                     errors=problems, warnings=warnings)  # fmt: skip
    return _step(3, "ok", "project check passes and the data match data/manifest.json",
                 errors=[], warnings=warnings)  # fmt: skip


# ------------------------------------------------------------------------------------ steps 4, 5


def _record_validation(root: Path, exp_id: str, v: dict[str, Any]) -> int:
    """Count one more look at this experiment (kept in the registry, never in git)."""

    def change(items: registry.Entries) -> int:
        entry = items[exp_id]
        count = int(entry.get("validations", 0)) + 1
        entry["validations"] = count
        log = entry.setdefault("validation_log", [])
        log.append({"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "verdict": v["verdict"],
                    "delta": v["delta"], "p": v["p_adj"], "n": v["n"]})  # fmt: skip
        return count

    return int(registry.update(root, change))


def _verdict_part(
    root: Path, entry: dict[str, Any], target: str, head: str | None, opts: Options
) -> dict[str, Any]:
    """Steps 4 and 5 (they need no merge): `{v, baseline, metric, mode, runs_problems, error}`."""
    exp_id = entry["id"]
    out: dict[str, Any] = {"v": None, "baseline": None, "metric": opts.metric, "mode": opts.mode,
                           "problems": [], "error": "", "row": None, "base_runs": [], "n_runs": 0,
                           "code_notes": []}  # fmt: skip
    wt = root / entry["path"]
    if not wt.is_dir() or head is None:
        out["error"] = "the experiment's worktree or branch is missing"
        return out
    runs = lifecycle.read_runs(wt / "runs" / exp_id, wt)
    out["n_runs"] = len(runs)
    text = mergetree.blob_text(root, head, LOG)
    try:
        rows = explog.split(text or "")[1] if text else []
        out["row"] = next((r for r in rows if r["ID"] == exp_id), None)
        metric, mode = verdict.pick_metric(root, runs, opts.metric, opts.mode)
        out.update(metric=metric, mode=mode)
        main_rows = lifecycle.log_rows(root, target)
        base = verdict.choose_baseline(root, main_rows, exp_id, entry["hypothesis"], metric, mode,
                                       opts.baseline)  # fmt: skip
    except (ExpError, explog.LogError) as exc:
        out["error"] = str(exc)
        return out
    base_runs = verdict.runs_of(root, base["id"])
    out.update(baseline=base, base_runs=base_runs)
    tip = mergetree.rev(root, f"refs/heads/{target}") or ""
    out["problems"] = verdict.run_problems(
        runs, base_runs, exp_id=exp_id, metric=metric,
        is_ancestor=lambda sha: mergetree.is_ancestor(root, sha, head),
        stale=lambda sha: _stale(root, sha, head, tip),
        on_main=lambda sha: bool(sha) and mergetree.is_ancestor(root, sha, tip),
    )  # fmt: skip
    out["v"] = verdict.decide(runs, base_runs, metric, mode, names=(exp_id, base["id"]))
    out["code_notes"] = _code_notes(root, runs, head, tip)
    return out


def _exempt(path: str) -> bool:
    """True for what may change after the runs: documents, tests, notes and outputs."""
    return path.split("/", 1)[0] in EXEMPT or path.endswith(".md")


def _stale(root: Path, sha: str, head: str, tip: str) -> tuple[str, str] | None:
    """`(file, short_sha)` of the first change to code, made by the experiment's OWN commits (not
    the ones that came from main) after the run's commit `sha`, or None. A conflict resolution of
    an update is the experiment's own change (`-c`)."""
    out = mergetree.git(root, "log", "-c", "--name-only", "--format=@%H", "--reverse",
                        f"{sha}..{head}", f"^{tip}")  # fmt: skip
    commit = ""
    for line in out.splitlines():
        if line.startswith("@"):
            commit = line[1:]
        elif line and not _exempt(line):
            return line, mergetree.git(root, "rev-parse", "--short", commit)
    return None


def _code_notes(root: Path, runs: list[dict[str, Any]], head: str, tip: str) -> list[str]:
    """Caveats for the merge message: code that main changed since the runs, tests that the
    experiment deleted or changed, files that may define the metric."""
    notes: list[str] = []
    changed: set[str] = set()
    shas = {
        r["commit"]
        for r in runs
        if r["commit"] and tip and mergetree.is_ancestor(root, r["commit"], head)
    }
    for sha in sorted(shas):
        ours = set(mergetree.git(root, "rev-list", f"{sha}..{head}").split())
        theirs = set(mergetree.git(root, "rev-list", f"{sha}..{tip}").split())
        if ours & theirs:
            files = mergetree.git(root, "log", "--no-walk", "--name-only", "--format=",
                                  *sorted(ours & theirs))  # fmt: skip
            changed.update(f for f in files.splitlines() if f and not _exempt(f))
    if changed:
        notes.append(
            f"main changed {', '.join(sorted(changed))} since the runs (merged in by `exp "
            "update`): the numbers were measured without those changes"
        )
    base = mergetree.git(root, "merge-base", tip, head) if tip else ""
    listing = (
        mergetree.git(root, "diff", "--name-status", base, head, "--", "tests") if base else ""
    )
    tests = [
        f"{'deleted' if line[0] == 'D' else 'changed'} {line.partition(chr(9))[2]}"
        for line in listing.splitlines()
        if line[:1] in ("D", "M")
    ]
    if tests:
        notes.append(
            f"the experiment {', '.join(tests)}: the tests that pass on the merge may be weaker "
            "than the ones on main"
        )
    names = mergetree.git(root, "diff", "--name-only", base, head).splitlines() if base else []
    metric_files = [
        f for f in names if not _exempt(f) and METRIC_FILE.search(f.rsplit("/", 1)[-1].lower())
    ]
    if metric_files:
        notes.append(
            f"{', '.join(metric_files)} changed: it may change what the metric means, so the numbers "
            "may not be comparable with the baseline's"
        )
    return notes


def _below_best(part: dict[str, Any]) -> bool:
    """True when the baseline was chosen below the best on main and the experiment does not
    beat that best result either."""
    v, base = part["v"], part["baseline"]
    if base["id"] == base["best_id"] or v["mean_exp"] is None:
        return False
    sign = 1.0 if v["mode"] == "max" else -1.0
    return bool(sign * (v["mean_exp"] - base["best_score"]) <= 0)


def _verdict_step(part: dict[str, Any], opts: Options) -> dict[str, Any]:
    v = part["v"]
    if v is None:
        return _step(4, "failed", part["error"] or "no verdict", "fix this, then validate again")
    kind = v["verdict"]
    if kind in ("too_few_seeds", "seeds_differ"):
        fix = (
            "train the missing seeds"
            if kind == "too_few_seeds"
            else "train the seeds that are missing"
        )
        return _step(4, "failed", f"{kind.replace('_', ' ')}: {v['reason']}", fix, **v)
    base = part["baseline"]
    shown = (f"{v['metric']} {v['mean_exp']:.4f} vs {base['id']} "
             f"{v['mean_baseline']:.4f} (delta {v['delta']:+.4f}, n={v['n']}"
             + (f", p={v['p_adj']:.3g}" if v["p_adj"] is not None else "")
             + f"; {verdict.mode_words(v['mode'])})")  # fmt: skip
    if kind == "tie" and "tie" not in opts.accept:
        rule = (f"to pass: p < {verdict.ALPHA} (paired t-test over the seeds, Holm-adjusted) and a "
                f"difference above the seed noise {v['noise']:.4f} (the larger standard deviation "
                "of the two sides)")  # fmt: skip
        return _step(4, "failed", f"tie, {v['reason']}: {shown}; {rule}",
                     "a tie is not a result, and few seeds hide a real gain: fix a larger number of "
                     "seeds for BOTH sides before you look again, or accept the tie on purpose: "
                     '--accept tie --reason "..."', **v)  # fmt: skip
    if kind in ("better", "tie"):
        if _below_best(part) and "below-best" not in opts.accept:
            return _step(4, "failed", f"{kind} than the chosen baseline {base['id']} but not the "
                         f"best result on main ({base['best_id']} {base['best_score']:.4f}): {shown}",
                         "compare with the best one, or accept it on purpose: "
                         '--accept below-best --reason "..."', **v)  # fmt: skip
        if kind == "tie":
            return _step(4, "ok", f"tie accepted ({opts.reason}): {shown}", **v)
        extra = f" (below-best accepted: {opts.reason})" if _below_best(part) else ""
        return _step(4, "ok", f"better{extra}: {shown}", **v)
    return _step(4, "failed", f"worse: {shown}", "a worse experiment does not merge: "
                 "`dlnet exp close` records it", **v)  # fmt: skip


def _runs_step(part: dict[str, Any], exp_id: str) -> dict[str, Any]:
    if part["n_runs"] == 0:
        return _step(5, "failed", f"{exp_id} has no runs: nothing was trained",
                     f"train it in its worktree (runs/{exp_id}/), at least 3 seeds",
                     problems=[])  # fmt: skip
    if part["baseline"] is None:
        return _step(5, "failed", part["error"] or "no baseline to compare the runs with",
                     "fix step 4 first", problems=[])  # fmt: skip
    problems = part["problems"]
    if problems:
        text = "; ".join(f"{p['run'] or 'runs'}: {p['problem']}" for p in problems[:8])
        return _step(5, "failed", f"{len(problems)} problem(s): {text}",
                     "train again from a clean commit with the same data, split and epochs as the "
                     "baseline", problems=problems)  # fmt: skip
    return _step(5, "ok", "every run is clean, on the branch, and comparable to the baseline",
                 problems=[])  # fmt: skip


# ------------------------------------------------------------------------------------ assembly


def _notes(part: dict[str, Any], count: int) -> list[str]:
    notes: list[str] = list(part["code_notes"])
    base, v = part["baseline"], part["v"]
    if base and base["source"] == "best_on_main":
        notes.append(
            f"The baseline is the best result on main ({base['id']}, {base['score']:.4f}). It was "
            "picked for being the best, so its score is optimistic: the comparison is conservative."
        )
    elif base and base["id"] == base["best_id"]:
        notes.append(
            f"The baseline was chosen ({base['source']}): {base['id']} {base['score']:.4f}, which is "
            "also the best result on main."
        )
    elif base:
        notes.append(
            f"The baseline was chosen ({base['source']}): {base['id']} {base['score']:.4f}; the best "
            f"result on main is {base['best_id']} {base['best_score']:.4f}. A claim made against a "
            "baseline that is not the best one reads 'better than that baseline', not 'better than "
            "the project's best'."
        )
    if base and base.get("unscored"):
        notes.append(
            f"Not compared, no value found: {', '.join(base['unscored'])} on main finished without a "
            "number of this metric in its log row, and its runs are not on this computer. If one of "
            "them is better, main has a better result than the baseline above."
        )
    if count > 1:
        notes.append(
            f"This is validation {count} of this experiment. Each look is another chance to pass by "
            "luck, and the p-values do not account for the earlier looks: more seeds added after a "
            "tie, or a metric changed after a miss, inflate the result. State the count with it."
        )
    if v is not None:
        notes.append(
            "The verdict is on the validation metric over the seeds of a fixed split; it cannot "
            "see the sampling noise of the validation set. Test numbers are reported, never used."
        )
    return notes


def _message(
    entry: dict[str, Any], part: dict[str, Any], count: int, opts: Options, row: Any
) -> str:
    v, base = part["v"], part["baseline"]
    link = (row or {}).get("mlflow", "-") or "-"
    if v is None or base is None or v["mean_exp"] is None or v["mean_baseline"] is None:
        numbers = f"{part['metric'] or 'metric'} n/a vs n/a"
    else:
        numbers = f"{v['metric']} {v['mean_exp']:.4f} vs {base['id']} {v['mean_baseline']:.4f}"
        if base["best_id"] != base["id"]:
            numbers += f" (best on main {base['best_id']} {base['best_score']:.4f})"
    subject = f"exp({entry['id']}): {entry['hypothesis']} | {numbers} | mlflow:{link}"
    body = [f"validated {count}x"]
    if v is not None:
        body.append(
            f"verdict {v['verdict']} (delta {v['delta']}, p {v['p_adj']}, n {v['n']}, "
            f"noise {v['noise']})"
        )
    if base is not None:
        body.append(f"baseline {base['id']} ({base['source']})")
    for what in opts.accept:
        body.append(f"{what} accepted: {opts.reason}")
    body.extend(part["code_notes"])
    return subject + "\n\n" + "\n".join(body) + "\n"


def _landing_fields(
    wt: Path, exp_id: str, row: dict[str, str], head: str, part: dict[str, Any], count: int
) -> dict[str, str]:
    """The cells the merged log row gets: commit, data, result and the status `merged`."""
    v, base = part["v"], part["baseline"]
    result = "not validated"
    if v is not None and base is not None and v["delta"] is not None:
        result = verdict.result_text(v, base, count)
    data = next((r["data"] for r in lifecycle.read_runs(wt / "runs" / exp_id, wt) if r["data"]), "")
    return {"commit": head[:12], "status": "merged", "result": result,
            "data": data[:12] or row.get("data", "-")}  # fmt: skip


def run_gate(
    path: Path | str, exp_id: str, opts: Options, *, record: bool = True, last: int = len(STEPS)
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the five steps; `(report, context)`. The context (`commit`, `target_tip`, `head`, `tree`,
    `message`, `row`, `part`) is what `merge` needs to land the experiment; nothing is changed
    except the validation counter of the registry and unreferenced git objects. `last` =
    `BEFORE_TRAINING` stops before the verdict (`check`)."""
    opts.check()
    root = project_root(path)
    entry = registry.require(root, exp_id)
    target = guard.default_branch(root)
    wt = root / entry["path"]
    problems, found = _tree_problems(root, entry, target, opts)
    head, tip = found["head"], found["target_tip"]
    part = _verdict_part(root, entry, target, head, opts)
    count = int(entry.get("validations", 0))
    v = part["v"]
    if head is not None and part["row"] is None and wt.is_dir():
        problems.append(f"no row {exp_id} in {LOG} on its branch: `dlnet exp new` writes it")
    if v is not None and v["verdict"] in ("better", "tie", "worse"):
        count = _record_validation(root, exp_id, v) if record else count + 1
    steps = [_skipped(i, "not run") for i in range(1, last + 1)]
    _say(opts, 1, last)
    ctx: dict[str, Any] = {"commit": None, "tree": None, "target_tip": tip, "head": head,
                           "part": part, "count": count, "row": None, "target": target}  # fmt: skip
    merge = found["merge"]
    row = part["row"]
    if problems:
        steps[0] = _step(1, "failed", "; ".join(problems[:6]),
                         "fix them; `dlnet exp status` shows the worktree, `dlnet exp update` "
                         f"brings {target} into the experiment", problems=problems,
                         conflicts=(merge or {}).get("conflicts", []))  # fmt: skip
    else:
        steps[0] = _step(1, "ok", f"clean, nothing runs, and a merge into {target} has no conflict",
                         problems=[], conflicts=[])  # fmt: skip
    message = _message(entry, part, count, opts, row)
    ctx["message"] = message
    if merge is not None and merge["tree"] and row is not None:
        text = mergetree.blob_text(root, merge["tree"], LOG) or ""
        fields = _landing_fields(wt, exp_id, row, head or "", part, count)
        final = mergetree.tree_with(
            root, merge["tree"], {LOG: mergetree.replace_row(text, exp_id, fields)}
        )
        ctx["tree"] = final
        ctx["commit"] = mergetree.commit_of(root, final, [tip, head], message)
    if steps[0]["status"] == "ok" and ctx["commit"]:
        base_sha = mergetree.git(root, "merge-base", tip, head)
        _say(opts, 2, last)
        with mergetree.scratch_checkout(root, ctx["commit"], f"gate-{exp_id}") as tmp:
            tests = _pytest(root, tmp, opts)
            steps[1] = _tests_step(tests, opts.test_timeout)
            if guard.in_agent_session() and tests["python_source"]:
                steps[1]["message"] += (
                    f" [tests ran with {tests['command'][0]} ({tests['python_source']})]"
                )
            _say(opts, 3, last)
            steps[2] = _check_step(root, tmp, wt, base_sha, head, exp_id)
    else:
        why = "step 1 failed: there is no merge result to test"
        steps[1], steps[2] = _skipped(2, why), _skipped(3, why)
    if last == BEFORE_TRAINING:
        return {
            "id": exp_id, "ok": all(s["status"] == "ok" for s in steps), "scope": "check",
            "branch": entry["branch"], "target": target, "head": head, "target_tip": tip,
            "verdict": None, "needs": [], "notes": [], "message": None, "steps": steps,
        }, ctx  # fmt: skip
    _say(opts, 4)
    steps[3] = _verdict_step(part, opts) if (wt.is_dir() and head) else _skipped(4, "no worktree")
    _say(opts, 5)
    steps[4] = _runs_step(part, exp_id) if (wt.is_dir() and head) else _skipped(5, "no worktree")
    ok = all(s["status"] == "ok" for s in steps)
    base = part["baseline"]
    report = {
        "id": exp_id, "ok": ok, "scope": "validate", "branch": entry["branch"], "target": target, "head": head,
        "target_tip": tip, "metric": part["metric"], "mode": part["mode"], "baseline": base,
        "verdict": v, "validations": count, "accepted": list(opts.accept), "reason": opts.reason,
        "tag": f"exp/{exp_id}" if opts.tag else None, "notes": _notes(part, count),
        "message": message if v is not None else None, "steps": steps,
    }  # fmt: skip
    report["needs"] = needs(report)
    if record:
        _record_last(root, exp_id, report)
    return report, ctx


def _record_last(root: Path, exp_id: str, report: dict[str, Any]) -> None:
    """Remember what the last validation saw: `merge_ready` compares it with the present."""
    v = report["verdict"]
    seen = {"at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "head": report["head"],
            "target_tip": report["target_tip"], "ok": report["ok"],
            "accepted": report["accepted"], "reason": report["reason"],
            "verdict": v["verdict"] if v else None, "needs": report["needs"],
            "failed": [x["name"] for x in report["steps"] if x["status"] == "failed"],
            "message": report["message"]}  # fmt: skip
    registry.update(root, lambda items: items[exp_id].update(last_validate=seen))


def needs(report: dict[str, Any]) -> list[dict[str, str]]:
    """What a merge must accept on purpose, in the words of the report: `[{accept, why}]` (empty
    when nothing is needed). `tie` for a tie, `below-best` for a result that is better than the
    chosen baseline but not than the best on main. Not offered for a verdict that cannot pass."""
    v, base = report.get("verdict"), report.get("baseline")
    step = report["steps"][3]
    if v is None or base is None or v["verdict"] not in ("better", "tie"):
        return []
    found: list[dict[str, str]] = []
    if v["verdict"] == "tie" and "tie" not in report["accepted"]:
        found.append({"accept": "tie", "why": step["message"]})
    if _below_best({"v": v, "baseline": base}) and "below-best" not in report["accepted"]:
        found.append({"accept": "below-best", "why": step["message"]})
    return found


def merge_ready(entry: dict[str, Any], head: str, target_tip: str) -> str:
    """ "" when the last validation passed on this very commit and this very main, else why not.

    A validation whose only failed step is the verdict, for a result that may pass on purpose
    (`needs`: a tie, below-best), counts: the merge asks for the accept and the reason."""
    seen = entry.get("last_validate")
    if not seen:
        return "validate first: nothing was validated yet"
    if seen["head"] != head:
        return "the experiment changed since it was validated: validate again"
    if seen["target_tip"] != target_tip:
        return "main moved since the experiment was validated: validate again"
    only_needs = bool(seen["needs"]) and seen["failed"] == ["verdict"]
    if not seen["ok"] and not only_needs:
        return "the last validation did not pass: fix it and validate again"
    return ""


def validate(path: Path | str, exp_id: str, options: Options | None = None) -> dict[str, Any]:
    """Run every step of the merge gate and report each one; changes nothing in git (a scratch
    checkout under `.dlnet/tmp/` exists while the tests run). Counts as one validation of the
    experiment (`report["validations"]`)."""
    report, _ = run_gate(path, exp_id, options or Options())
    return report


def check(path: Path | str, exp_id: str, options: Options | None = None) -> dict[str, Any]:
    """What can be known before a training: steps 1 to 3 of the gate (the tree, the project's tests
    and the project check on the merged result). Not a validation: nothing is counted or remembered."""
    report, _ = run_gate(path, exp_id, options or Options(), record=False, last=BEFORE_TRAINING)
    return report


def render(report: dict[str, Any]) -> str:
    """The report as text for a terminal."""
    marks = {"ok": "ok", "failed": "FAILED", "skipped": "skipped"}
    failed = [s for s in report["steps"] if s["status"] == "failed"]
    before = report["scope"] == "check"
    if report["ok"]:
        words = (
            f"ready to train: `dlnet exp train {report['id']}`" if before else
            f"every step passes: `dlnet exp merge {report['id']}` lands it on {report['target']}"
        )  # fmt: skip
    else:
        words = f"{len(failed)} of {len(report['steps'])} steps failed" + (
            ": fix it before training" if before else ", nothing merges"
        )
    head = f"{report['id']}: {words}"
    lines = [head]
    for s in report["steps"]:
        lines.append(f"  {s['n']} {s['name']:<13} {marks[s['status']]:<8} {s['message']}")
        if s["status"] == "failed" and s["fix"]:
            lines.append(f"    -> {s['fix']}")
    lines += [f"  note: {n}" for n in report["notes"]]
    return "\n".join(lines)
