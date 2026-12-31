"""The experiment cycle for the two interfaces that are not the command line (v2.11.0).

The MCP tool `dlnet_experiment` and the dashboard's Projects page both call this module, and it
only calls `dlnet.exp`: no rule of the cycle (the gate, the verdict, `protect_main`, who may merge)
is written here. What it adds is what a second process needs:

- `resolve_project`: a registered project (by path or name) and nothing else;
- the table of a project (`table`) and the JSON of each action;
- `submit`: a long step (`train`; `validate`, `merge`: the project's pytest runs inside) as a job of the
  workspace, with a log, a cancel button and the report in a file the job writes;
- approvals: the user's "allow this call" for a `merge` or `close` that an agent asked for. The
  agent's call over HTTP carries no permission level, so it is refused and a request is written
  next to the user's project registry (not into a workspace: the agent's and the dashboard's are
  often two folders, and no client of either can write there); every dashboard of the user shows
  it, the user allows or denies it, and the agent's next identical call goes through once. An approval is for one project, experiment, action and exact
  arguments, for the commit and the main it was asked about, and it expires (`APPROVAL_TTL`).
"""

from __future__ import annotations

import contextlib
import json
import os
import secrets
import time
from pathlib import Path
from typing import Any

from . import exp, service
from .cli_util import command_line
from .exp import locks, verdict
from .gitops import guard, project, repo
from .service import ServiceError

APPROVAL_TTL = 600.0  # seconds an allowed call stays valid
PENDING_TTL = 3600.0  # seconds a request waits for the user
APPROVALS_FILE = "exp-approvals.state"  # next to the project registry (`~/.dlnet/`)
GUARDED = ("merge", "close")  # actions that change main
LONG = ("check", "train", "validate", "merge")  # actions that run the project's code: jobs


def _fail(exc: Exception) -> ServiceError:
    return ServiceError(str(exc), error_id=getattr(exc, "error_id", "E-EXP"))


def resolve_project(raw: Any = None) -> Path:
    """The folder of a registered project: `raw` is its path or its name; with no `raw`, the only
    registered project. `ServiceError` for anything else (the page and the tool say what to do)."""
    items = project._load_registry(project.registry_path())
    if not raw:
        if len(items) == 1:
            return Path(items[0]["path"]).resolve()
        raise ServiceError(
            "name the project: " + (", ".join(i["name"] for i in items) or "none is registered "
            "(`dlnet project open <folder>`)"), error_id="E-ARGS-INVALID")  # fmt: skip
    text = str(raw).strip()
    named = sorted({str(Path(i["path"]).resolve()) for i in items if i["name"] == text})
    if len(named) > 1:
        raise ServiceError(f"{len(named)} registered projects are named {text!r}: give the path "
                           f"({', '.join(named)})", error_id="E-ARGS-INVALID")  # fmt: skip
    if named:
        return Path(named[0])
    path = Path(text).expanduser().resolve()
    if str(path) not in {str(Path(i["path"]).resolve()) for i in items}:
        raise ServiceError(f"{path} is not a registered project: open it first "
                           "(`dlnet project open <folder>`)", error_id="E-PATH-REFUSED")  # fmt: skip
    return path


def options(body: dict[str, Any]) -> exp.Options:
    """`exp.Options` from a request body (`accept` is a word or a list of words)."""
    accept = body.get("accept") or ()
    return exp.Options(
        baseline=body.get("baseline") or None, metric=body.get("metric") or None,
        mode=body.get("mode") or None, accept=[accept] if isinstance(accept, str) else accept,
        reason=body.get("reason") or None, tag=bool(body.get("tag")),
        python=body.get("python") or None, expect_head=body.get("expect_head") or None,
        expect_target=body.get("expect_target") or None,
    )  # fmt: skip


def need_id(body: dict[str, Any]) -> str:
    exp_id = str(body.get("id") or body.get("exp_id") or "").strip()
    if not exp_id:
        raise ServiceError("name the experiment (E012)", error_id="E-ARGS-INVALID")
    return exp_id


# ----------------------------------------------------------------------------------- reading


def table(path: Path | str) -> dict[str, Any]:
    """What the experiments table shows: one row per experiment (`exp.rows`), the older
    worktrees, `protect_main`, and the approvals waiting for the user."""
    root = Path(path)
    try:
        return {"project": str(root), "protect_main": exp.protect_main(root),
                "target": guard.default_branch(root), "experiments": exp.rows(root),
                "other_worktrees": exp.other_worktrees(root),
                "approvals": pending(root)}  # fmt: skip
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None


def status(path: Path | str, exp_id: str) -> dict[str, Any]:
    try:
        row = next((r for r in exp.rows(path) if r["id"] == exp_id), None)
        if row is None:
            raise exp.ExpError(f"no experiment {exp_id}: `list` shows the experiments")
        return {**exp.status(path, exp_id), "provisional": row["provisional"],
                "merge_ready": row["merge_ready"], "last_validate": row["last_validate"],
                "mlflow": row["mlflow"], "best": row["best"]}  # fmt: skip
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None


def start(path: Path | str, body: dict[str, Any]) -> dict[str, Any]:
    try:
        entry = exp.start(path, body.get("hypothesis") or None, body.get("id") or None,
                          base=body.get("base") or None, agent=body.get("agent") or None,
                          model=body.get("model") or None)  # fmt: skip
        return verdict.with_note(path, entry)
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None


def update(path: Path | str, exp_id: str) -> dict[str, Any]:
    """Merge main into the experiment. Conflicts are listed with the files and what to do; nothing
    is resolved here."""
    try:
        res = exp.update(path, exp_id)
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None
    if not res["ok"]:
        res["next"] = (
            "resolve the conflicts in the experiment's worktree "
            f"({res['path']}): open the files below, keep what is right, then "
            f"`{command_line('dlnet', 'git', 'resolve', '--repo', res['path'], '--complete')}`; nothing was resolved for you"
        )
    return res


def commit(path: Path | str, body: dict[str, Any]) -> dict[str, Any]:
    """Commit every change of the experiment's worktree on its branch."""
    try:
        return exp.commit(path, need_id(body), str(body.get("message") or ""))
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None


# ----------------------------------------------------------------------------------- jobs


def check_train(path: Path | str, body: dict[str, Any]) -> None:
    """What `exp train` would refuse at once is refused in the call, not in a job's log."""
    try:
        exp.ready_to_train(path, need_id(body), seeds=body.get("seeds") or None)
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None


def submit(
    jobs: service.Jobs, path: Path | str, action: str, body: dict[str, Any], *,
    agent_level: str | None = None, allowed: bool = False,
) -> service.Job:  # fmt: skip
    """Queue `dlnet exp <action>` for `check`, `train`, `validate` or `merge` as a job (log: the output of
    the training, or one line per gate step, the project's pytest output stays in the report; cancel
    kills it). The job writes its report to a file named in `extra["report"]`.

    Who the job runs as: a `merge` that a person asked for (`agent_level` None), or that the user
    allowed (`allowed`), runs as a person (the agent session variables are removed: the decision
    was made). Everything else an agent asks for keeps the agent session and the caller's level
    (`agent_level`, "" when unknown): `check`, `train` and `validate` run the project's own code, which an
    agent writes, so a `conftest.py` there must not be able to act as a person. A person's `validate` is
    theirs."""
    if action not in LONG:
        raise ServiceError(f"{action} is not a long step", error_id="E-ARGS-INVALID")
    exp_id = need_id(body)
    opts = options(body)
    try:
        opts.check()
    except exp.ExpError as e:
        raise _fail(e) from None
    report = jobs.ws.root / "jobs" / f"exp-{secrets.token_hex(4)}.report"
    argv = [*service.python(), "exp", action, exp_id, "--repo", str(path), "--progress",
            "--report", str(report)]  # fmt: skip
    if action == "train":
        check_train(path, body)
        opts = exp.Options()  # the options of the gate say nothing about a training
        for flag in ("seeds", "device"):
            if body.get(flag):
                argv += [f"--{flag}", str(body[flag])]
    for flag, value in (("--baseline", opts.baseline), ("--metric", opts.metric),
                        ("--mode", opts.mode), ("--reason", opts.reason),
                        ("--python", opts.python)):  # fmt: skip
        if value:
            argv += [flag, str(value)]
    for word in opts.accept:
        argv += ["--accept", word]
    if opts.tag:
        argv.append("--tag")
    for flag, value in (
        ("--expect-head", opts.expect_head),
        ("--expect-target", opts.expect_target),
    ):
        if value:
            argv += [flag, str(value)]
    if action != "train":  # a training's log is its own output; the result is in the report
        argv.append("--json")
    as_agent = agent_level is not None and not (action == "merge" and allowed)
    env = {
        guard.AGENT_ENV: "1" if as_agent else "",
        guard.LEVEL_ENV: (agent_level or "") if as_agent else "",
    }
    return jobs.submit(
        f"exp-{action}",
        argv,
        cwd=Path(path),
        title=f"exp {action} {exp_id}",
        extra={
            "project": str(path),
            "exp": exp_id,
            "action": action,
            "report": str(report),
            "allowed": allowed,
        },
        env=env,
    )


def report_of(job: service.Job) -> dict[str, Any] | None:
    """The report a finished validate or merge job wrote, or None (cancelled, crashed)."""
    file = job.extra.get("report")
    if not file:
        return None
    try:
        data = json.loads(Path(file).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def validate_now(path: Path | str, body: dict[str, Any]) -> dict[str, Any]:
    """`validate` in this process (for a caller that waits; the project's pytest runs inside)."""
    try:
        return exp.validate(path, need_id(body), options(body))
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None


def check_merge_ready(path: Path | str, exp_id: str) -> None:
    """The dashboard's rule: merge only after a passing validate of this commit and this main."""
    row = next((r for r in exp.rows(path) if r["id"] == exp_id), None)
    if row is None:
        raise ServiceError(f"no experiment {exp_id}", error_id="E-EXP")
    if row["merge_ready"]:
        raise ServiceError(row["merge_ready"], error_id="E-EXP")


def close(path: Path | str, body: dict[str, Any], *, level: str | None = None) -> dict[str, Any]:
    """Close an experiment. `level` is the permission the caller has been given for this call (an
    agent the user allowed passes "full"; a person passes nothing)."""
    reason = str(body.get("reason") or "").strip()
    if not reason:
        raise ServiceError("closing an experiment needs the reason", error_id="E-ARGS-INVALID")
    try:
        return exp.close(
            path, need_id(body), reason, delete_branch=bool(body.get("delete_branch")),
            discard_runs=bool(body.get("discard_runs")),
            discard_uncommitted=bool(body.get("discard_uncommitted")),
            via_agent=level is not None, level=level,
        )  # fmt: skip
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None


# ----------------------------------------------------------------------------------- approvals


def _file() -> Path:
    return project.registry_path().parent / APPROVALS_FILE


def _load(path: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [d for d in data if isinstance(d, dict)] if isinstance(data, list) else []


@contextlib.contextmanager
def _changing() -> Any:
    """Read, let the caller change, and write the approvals under a lock (two processes: the
    dashboard and the MCP server)."""
    path = _file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with locks.file_lock(path.with_suffix(".lock"), what="the approvals"):
        items = _load(path)
        now = time.time()
        items[:] = [
            i for i in items
            if now - float(i.get("created", 0)) < PENDING_TTL
            and not (i.get("status") == "allowed" and now > float(i.get("until", 0)))
        ]  # fmt: skip
        yield items
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(items, indent=1), encoding="utf-8")
        os.replace(tmp, path)


def _subject(
    project_path: Path | str, exp_id: str, action: str, args: dict[str, Any]
) -> dict[str, Any]:
    """What an approval is for: the call and the state it was asked about."""
    root = exp.project_root(project_path)
    st = exp.status(root, exp_id)
    target = guard.default_branch(root)
    tip = repo.run_git(root, ["rev-parse", "--verify", "-q", f"refs/heads/{target}"],
                       check=False).stdout.strip()  # fmt: skip
    return {"project": str(root), "exp": exp_id, "action": action, "args": args,
            "head": st["head"], "target_tip": tip,
            "hypothesis": st["hypothesis"]}  # fmt: skip


def _same(item: dict[str, Any], subject: dict[str, Any]) -> bool:
    return all(item.get(k) == subject[k] for k in
               ("project", "exp", "action", "args", "head", "target_tip"))  # fmt: skip


def request_approval(
    project_path: Path | str, exp_id: str, action: str, args: dict[str, Any]
) -> dict[str, Any]:
    """Ask the user to allow this call (once; the same call asked again is the same request)."""
    try:
        subject = _subject(project_path, exp_id, action, args)
    except (exp.ExpError, repo.GitError) as e:
        raise _fail(e) from None
    with _changing() as items:
        for item in items:
            if _same(item, subject) and item.get("status") in ("pending", "allowed"):
                return dict(item)
        item = {"id": secrets.token_hex(4), "status": "pending", "created": time.time(), **subject}
        items.append(item)
        return dict(item)


def pending(project_path: Path | str) -> list[dict[str, Any]]:
    """Requests of agents waiting for the user, for the dashboard."""
    here = str(Path(project_path).resolve())
    return [i for i in _load(_file()) if i.get("status") == "pending" and i.get("project") == here]


def decide(approval_id: str, allow: bool) -> dict[str, Any]:
    """The user's answer: allowed (valid for `APPROVAL_TTL` seconds) or denied (removed)."""
    with _changing() as items:
        item = next((i for i in items if i.get("id") == approval_id), None)
        if item is None:
            raise ServiceError("that request is gone (it expired or was answered)",
                               error_id="E-NOT-FOUND")  # fmt: skip
        if not allow:
            items.remove(item)
            return {**item, "status": "denied"}
        item.update(status="allowed", until=time.time() + APPROVAL_TTL)
        return dict(item)


def consume(
    project_path: Path | str, exp_id: str, action: str, args: dict[str, Any]
) -> dict[str, Any] | None:
    """The allowed approval of exactly this call on exactly this state, once (it is removed), else
    None. Its `head` and `target_tip` are what the user saw: the merge job must find them again."""
    try:
        subject = _subject(project_path, exp_id, action, args)
    except (exp.ExpError, repo.GitError):
        return None
    with _changing() as items:
        for item in items:
            if item.get("status") == "allowed" and _same(item, subject):
                items.remove(item)
                return dict(item)
    return None


# ----------------------------------------------------------------------------------- files


def check_file_write(target: Path | str) -> None:
    """Refuse an agent's write of `target` into a registered project that is checked out on its
    protected branch (`protect_main`). A person, and any file outside a registered project (the
    workspace's data/ folder), is not affected: the check is `guard.check_agent_write`, which
    looks at the caller."""
    if not guard.in_agent_session():
        return
    full = Path(target).resolve()
    for item in project._load_registry(project.registry_path()):
        root = Path(item["path"]).resolve()
        if root == full or root in full.parents:
            folder = full.parent
            while not folder.exists():
                folder = folder.parent
            try:
                guard.check_agent_write(folder, "write a file")
            except repo.GitError as e:
                raise ServiceError(str(e), error_id="E-GITOPS") from None
            return


def job_view(job: service.Job) -> dict[str, Any]:
    """What a page needs of a validate or merge job: the id, the state and, once it has ended, the
    report (the steps, with the reason and the fix of each)."""
    final = job.status in service.FINAL
    return {"job_id": job.id, "status": job.status, "action": job.extra.get("action"),
            "exp": job.extra.get("exp"), "final": final,
            "report": report_of(job) if final else None}  # fmt: skip
