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
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..cli_util import child_env
from ..gitops import guard, repo
from ..project import check as research_check
from ..project import explog, manifest
from ..project.runinfo import LOG
from . import lifecycle, mergetree, registry, verdict
from .agents import _ancestors, running_in
from .errors import ExpError
from .paths import project_root

STEPS = (
    ("tree", "Tree, checkouts and a merge dry run against main"),
    ("tests", "The project's tests on the merged result"),
    ("project_check", "Project check and shared data on the merged result"),
    ("verdict", "Verdict against the baseline"),
    ("runs", "Runs behind the verdict"),
)
PYTEST_TIMEOUT = 3600.0
TAIL = 15


@dataclass
class Options:
    """What a caller may choose; every field has a safe default."""

    baseline: str | None = None
    metric: str | None = None
    mode: str | None = None
    accept: str | None = None
    reason: str | None = None
    tag: bool = False
    python: str | None = None
    test_timeout: float = PYTEST_TIMEOUT

    def check(self) -> None:
        if self.accept not in (None, "tie"):
            raise ExpError(f"cannot accept {self.accept!r}: only a tie can be accepted")
        if self.accept and not (self.reason or "").strip():
            raise ExpError('accepting a tie needs the reason: --accept tie --reason "..."')
        if self.reason and not self.accept:
            raise ExpError("--reason goes with --accept tie")


def report_shape() -> dict[str, Any]:
    """The shape of a validate report (what the dashboard and MCP tool read), as an example.

    `ok` is True only when every step is `ok`. `steps` has one entry per step, in order:
    `{n, name, title, status, message, fix, details}`; `details` depends on the step (`tree`:
    `conflicts`, `problems`; `tests`: `command`, `returncode`, `tail`; `project_check`: `errors`,
    `warnings`; `runs`: `problems`; `verdict`: the verdict dict). `verdict` is the dict of
    `verdict.decide` (or None), `baseline` says which one and how it was chosen, `validations` how
    often this experiment reached a verdict, `notes` the caveats to show next to the numbers,
    `message` the merge commit message `merge` would use (None when there is no verdict)."""
    return {
        "id": "E012", "ok": False, "branch": "dlnet/exp/E012-x", "target": "main",
        "head": "sha", "target_tip": "sha", "metric": "val_acc", "mode": "max",
        "baseline": {"id": "E007", "source": "best_on_main", "score": 0.9, "best_id": "E007",
                     "best_score": 0.9},
        "verdict": {"verdict": "better", "words": "better", "n": 3, "seeds": [1, 2, 3],
                    "mean_exp": 0.92, "mean_baseline": 0.9, "delta": 0.02, "p": 0.01,
                    "p_adj": 0.01, "noise": 0.005, "reason": "", "test": {}, "problems": []},
        "validations": 1, "accepted": None, "reason": None, "tag": None, "notes": ["..."],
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


def _skipped(index: int, why: str) -> dict[str, Any]:
    return _step(index, "skipped", why)


# ------------------------------------------------------------------------------------ step 1


def _running(root: Path, exp_id: str) -> list[dict[str, Any]]:
    """What runs in the worktree, except the agent session this very command belongs to."""
    mine = _ancestors()
    return [b for b in running_in(root, exp_id) if not (b["kind"] == "agent" and b["pid"] in mine)]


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
        busy = _running(root, exp_id)
        if busy:
            what = ", ".join(f"{b['kind']} pid {b.get('pid')}" for b in busy)
            problems.append(f"something runs in the worktree ({what}): stop it first")
    checkout = mergetree.checkout_of(root, target) if tip else None
    if checkout is not None:
        st = repo.status(checkout)
        if st["changed"] or st["merging"]:
            problems.append(
                f"{target} is checked out in {checkout} with uncommitted changes or an open "
                "merge: commit or discard them first (the merge must not touch your edits)"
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


def _pytest(tmp: Path, opts: Options) -> dict[str, Any]:
    cmd = [opts.python or sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    env = child_env()
    for key in ("PYTEST_ADDOPTS", "DLNET_EXP", "DLNET_EXP_BRANCH", "DLNET_EXP_ROOT"):
        env.pop(key, None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    # the merged sources first: an editable install of the project must not shadow them
    parts = [str(tmp / "src"), str(tmp), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(p for p in parts if p)
    try:
        res = subprocess.run(cmd, cwd=str(tmp), env=env, capture_output=True, text=True,
                             timeout=opts.test_timeout, check=False)  # fmt: skip
    except subprocess.TimeoutExpired:
        return {"returncode": None, "tail": [], "timeout": True, "command": cmd}
    except OSError as exc:
        return {"returncode": None, "tail": [str(exc)], "timeout": False, "command": cmd}
    tail = (res.stdout + res.stderr).strip().splitlines()[-TAIL:]
    return {"returncode": res.returncode, "tail": tail, "timeout": False, "command": cmd}


def _tests_step(res: dict[str, Any], timeout: float) -> dict[str, Any]:
    code = res["returncode"]
    if code == 0:
        return _step(2, "ok", "the project's tests pass on the merged result", **res)
    if res["timeout"]:
        return _step(2, "failed", f"the tests did not finish in {timeout:.0f} s",
                     "make them faster, or raise --test-timeout", **res)  # fmt: skip
    if code is None:
        return _step(2, "failed", "pytest could not be started: " + " ".join(res["tail"]),
                     "install pytest in the python that runs the gate (--python)", **res)  # fmt: skip
    if code == 5:
        return _step(2, "failed", "the project has no tests: a gate cannot pass without them",
                     "add tests to tests/ (the template has examples)", **res)  # fmt: skip
    return _step(2, "failed", f"pytest failed on the merged result (exit {code})",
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


def _check_step(root: Path, tmp: Path, wt: Path, merge_base: str, head: str) -> dict[str, Any]:
    rep = research_check.check_all(tmp)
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
                     errors=problems, warnings=rep["warnings"])  # fmt: skip
    return _step(3, "ok", "project check passes and the data match data/manifest.json",
                 errors=[], warnings=rep["warnings"])  # fmt: skip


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
                           "problems": [], "error": "", "row": None, "base_runs": [], "n_runs": 0}  # fmt: skip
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
    out["problems"] = verdict.run_problems(
        runs, base_runs, exp_id=exp_id,
        is_ancestor=lambda sha: mergetree.is_ancestor(root, sha, head),
    )  # fmt: skip
    out["v"] = verdict.decide(runs, base_runs, metric, mode)
    return out


def _verdict_step(part: dict[str, Any], opts: Options) -> dict[str, Any]:
    v = part["v"]
    if v is None:
        return _step(4, "failed", part["error"] or "no verdict", "fix this, then validate again")
    kind = v["verdict"]
    if kind == "too_few_seeds":
        return _step(4, "failed", f"too few seeds: {v['reason']}", "train the missing seeds", **v)
    shown = (f"{v['metric']} {v['mean_exp']:.4f} vs {part['baseline']['id']} "
             f"{v['mean_baseline']:.4f} (delta {v['delta']:+.4f}, n={v['n']}"
             + (f", p={v['p_adj']:.3g}" if v["p_adj"] is not None else "") + ")")  # fmt: skip
    if kind == "better":
        return _step(4, "ok", f"better: {shown}", **v)
    if kind == "tie" and opts.accept == "tie":
        return _step(4, "ok", f"tie accepted ({opts.reason}): {shown}", **v)
    if kind == "tie":
        return _step(4, "failed", f"tie, {v['reason']}: {shown}",
                     'a tie is not a result; accept it on purpose: --accept tie --reason "..."',
                     **v)  # fmt: skip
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
        text = "; ".join(f"{p['run'] or 'runs'}: {p['problem']}" for p in problems[:5])
        return _step(5, "failed", f"{len(problems)} problem(s): {text}",
                     "train again from a clean commit with the same data, split and epochs as the "
                     "baseline", problems=problems)  # fmt: skip
    return _step(5, "ok", "every run is clean, on the branch, and comparable to the baseline",
                 problems=[])  # fmt: skip


# ------------------------------------------------------------------------------------ assembly


def _notes(part: dict[str, Any], count: int) -> list[str]:
    notes: list[str] = []
    base, v = part["baseline"], part["v"]
    if base and base["source"] == "best_on_main":
        notes.append(
            f"The baseline is the best result on main ({base['id']}, {base['score']:.4f}). It was "
            "picked for being the best, so its score is optimistic: the comparison is conservative."
        )
    elif base:
        notes.append(
            f"The baseline was chosen ({base['source']}): {base['id']} {base['score']:.4f}; the best "
            f"result on main is {base['best_id']} {base['best_score']:.4f}. A claim made against a "
            "baseline that is not the best one reads 'better than that baseline', not 'better than "
            "the project's best'."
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
    subject = f"exp({entry['id']}): {entry['hypothesis']} | {numbers} | mlflow:{link}"
    body = [f"validated {count}x"]
    if v is not None:
        body.append(
            f"verdict {v['verdict']} (delta {v['delta']}, p {v['p_adj']}, n {v['n']}, "
            f"noise {v['noise']})"
        )
    if base is not None:
        body.append(f"baseline {base['id']} ({base['source']})")
    if opts.accept:
        body.append(f"tie accepted: {opts.reason}")
    return subject + "\n\n" + "\n".join(body) + "\n"


def _landing_fields(
    wt: Path, exp_id: str, row: dict[str, str], head: str, part: dict[str, Any], count: int
) -> dict[str, str]:
    """The cells the merged log row gets: commit, data, result and the status `merged`."""
    v, base = part["v"], part["baseline"]
    result = "not validated"
    if v is not None and base is not None and v["delta"] is not None:
        result = verdict.result_text(v, base["id"], count)
    data = next((r["data"] for r in lifecycle.read_runs(wt / "runs" / exp_id, wt) if r["data"]), "")
    return {"commit": head[:12], "status": "merged", "result": result,
            "data": data[:12] or row.get("data", "-")}  # fmt: skip


def run_gate(
    path: Path | str, exp_id: str, opts: Options, *, record: bool = True
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the five steps; `(report, context)`. The context (`commit`, `target_tip`, `head`, `tree`,
    `message`, `row`, `part`) is what `merge` needs to land the experiment; nothing is changed
    except the validation counter of the registry and unreferenced git objects."""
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
    if v is not None and v["verdict"] in ("better", "tie", "worse"):
        count = _record_validation(root, exp_id, v) if record else count + 1
    steps = [_skipped(i, "not run") for i in range(1, 6)]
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
        with mergetree.scratch_checkout(root, ctx["commit"], f"gate-{exp_id}") as tmp:
            steps[1] = _tests_step(_pytest(tmp, opts), opts.test_timeout)
            steps[2] = _check_step(root, tmp, wt, base_sha, head)
    else:
        why = "step 1 failed: there is no merge result to test"
        steps[1], steps[2] = _skipped(2, why), _skipped(3, why)
    steps[3] = _verdict_step(part, opts) if (wt.is_dir() and head) else _skipped(4, "no worktree")
    steps[4] = _runs_step(part, exp_id) if (wt.is_dir() and head) else _skipped(5, "no worktree")
    ok = all(s["status"] == "ok" for s in steps)
    base = part["baseline"]
    report = {
        "id": exp_id, "ok": ok, "branch": entry["branch"], "target": target, "head": head,
        "target_tip": tip, "metric": part["metric"], "mode": part["mode"], "baseline": base,
        "verdict": v, "validations": count, "accepted": opts.accept, "reason": opts.reason,
        "tag": f"exp/{exp_id}" if opts.tag else None, "notes": _notes(part, count),
        "message": message if v is not None else None, "steps": steps,
    }  # fmt: skip
    return report, ctx


def validate(path: Path | str, exp_id: str, options: Options | None = None) -> dict[str, Any]:
    """Run every step of the merge gate and report each one; changes nothing in git (a scratch
    checkout under `.dlnet/tmp/` exists while the tests run). Counts as one validation of the
    experiment (`report["validations"]`)."""
    report, _ = run_gate(path, exp_id, options or Options())
    return report


def render(report: dict[str, Any]) -> str:
    """The report as text for a terminal."""
    marks = {"ok": "ok", "failed": "FAILED", "skipped": "skipped"}
    failed = [s for s in report["steps"] if s["status"] == "failed"]
    head = f"{report['id']}: " + (
        f"every step passes: `dlnet exp merge {report['id']}` lands it on {report['target']}"
        if report["ok"]
        else f"{len(failed)} of {len(report['steps'])} steps failed, nothing merges"
    )
    lines = [head]
    for s in report["steps"]:
        lines.append(f"  {s['n']} {s['name']:<13} {marks[s['status']]:<8} {s['message']}")
        if s["status"] == "failed" and s["fix"]:
            lines.append(f"    -> {s['fix']}")
    lines += [f"  note: {n}" for n in report["notes"]]
    return "\n".join(lines)
