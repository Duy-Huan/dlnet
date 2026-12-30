"""The first run of the dashboard: the same three steps as `dlnet start`, as endpoints.

`dlnet start` (dlnet/start.py) owns the logic (the checks, the proposal, the sample list, the data
description, the design command line); this module only wires it to a workspace and its job
queue, so the page and the command cannot drift. Errors carry an id of the error catalogue."""

from __future__ import annotations

import threading
from pathlib import Path

from . import service, start, understood

FIRST_RUN = "first_run"  # the `extra` key of the design job this module submits
_ACTIVE = ("queued", "running")
_ONE_RUN = threading.Lock()  # a double click: the second request sees the job of the first


def checks() -> dict:
    """Step 1: the `dlnet doctor` report (offline), the verdict of `dlnet start` and what blocks."""
    from . import doctor

    found = start.health()
    return doctor.report(found) | {
        "verdict": start.health_verdict(found),
        "blocking": [c["name"] for c in start.failed_checks(found)],
    }


def samples() -> dict:
    """Step 2, the built-in choice: every sample with its description, and what each would run."""
    return {"samples": start.sample_catalog(), "proposal": start.proposal(True)}


def _plan(ws, body: dict):
    """(path, target, what, plugin, sample?) of the data in `body`: `{"sample": name}` or
    `{"data": a file of the workspace, "target": column}`. Own data is checked like `design`."""
    from . import samples as built_in

    if body.get("data"):
        path = ws.path(str(body["data"]), must_exist=True)
        return (*start.resolve_data(str(path), body.get("target") or None, "", ws.root), False)
    name = str(body.get("sample") or "")
    if name not in built_in.SAMPLES:
        raise service.ServiceError(
            f"{name!r} is not a built-in sample; use one of: {', '.join(sorted(built_in.SAMPLES))}",
            error_id="E-SAMPLE-UNKNOWN",
        )
    return (*start.resolve_data(None, None, name, ws.root / "data" / "first-run"), True)


def profile(app, body: dict) -> dict:
    """Step 2, the chosen data: its plugin, what it is and means (the words of `dlnet start`), and the
    proposed run (step 3). `understood` is None for data too large to read while the page waits."""
    path, target, what, plugin, sample = _plan(app.ws, body)
    f = start.look(path, target, app.ws.root)
    meaning = [{"title": t, "text": f[k]} for k, t in understood.ROWS] if f else []
    return {"data": app.ws.rel(path), "target": target, "what": what, "plugin": plugin,
            "sample": sample, "note": start.PLUGIN_NOTE, "meaning": meaning, "understood": f,
            "proposal": start.proposal(sample, body.get("budget") or None)}  # fmt: skip


def run(app, body: dict) -> dict:
    """Step 3: submit the design of `start` as an ordinary job (its log is on the Jobs page).
    Refused, with the fix, while a check fails; a warning never stops it."""
    with _ONE_RUN:
        return _run(app, body)


def _run(app, body: dict) -> dict:
    from .cli_util import parse_budget_mode

    busy = _latest(app)
    if busy is not None and busy.status in _ACTIVE:  # another tab, or a reload: one at a time
        raise service.ServiceError(
            f"a first run is already {busy.status}: job {busy.id}", error_id="E-FIRST-RUN-BUSY"
        )
    found = start.health()
    if start.failed_checks(found):
        names = ", ".join(c["name"] for c in start.failed_checks(found))
        raise service.ServiceError(f"a check failed: {names}", error_id="E-CHECKS-FAILED")
    if body.get("budget"):
        parse_budget_mode(str(body["budget"]))
    ws = app.ws
    path, target, _what, plugin, sample = _plan(ws, body)
    plan = start.proposal(sample, body.get("budget") or None)
    out = ws.run_dir(None, prefix="first-run")
    try:
        argv = [*service.python(), *start.design_argv(plan, path, target, out)]
        job = app.svc.jobs.submit("design", argv, cwd=ws.root, out=out, extra={FIRST_RUN: True},
                                  title=f"first run: {plugin} ({plan['budget']})")  # fmt: skip
    except BaseException:  # the name was reserved but no job owns it
        ws.release_run(out)
        raise
    return {"job_id": job.id, "run": out.name, "plugin": plugin, "proposal": plan}


def _latest(app):
    """The newest first-run job of this workspace (any tab, any earlier page load), or None."""
    mine = [j for j in app.svc.jobs.jobs.values() if j.extra.get(FIRST_RUN)]
    return max(mine, key=lambda x: x.created, default=None)


def state(app) -> dict:
    """Whether the First run card is wanted: no run in the workspace yet, or the first run is
    still going, or failed while nothing else ranked (so its state and its fix stay in view). `job` is that first run."""
    jobs = app.svc.jobs
    j = _latest(app)
    job = None
    if j is not None:
        job = {"id": j.id, "status": j.status, "run": Path(j.out).name if j.out else None}
        if j.status in ("failed", "lost", "cancelled"):
            lines = [x for x in jobs.log_tail(j, 8) if x.strip()]
            job["reason"] = lines[-1][:200] if lines else ""
    runs = app.runs()
    status = job["status"] if job else None
    active = status in _ACTIVE
    failed = status in ("failed", "lost", "cancelled") and not any(r.get("top1") for r in runs)
    return {"has_runs": bool(runs), "job": job, "visible": not runs or active or failed}
