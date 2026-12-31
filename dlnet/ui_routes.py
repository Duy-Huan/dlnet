"""The JSON API of the dashboard: route tables from path to handler."""

from __future__ import annotations

import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from . import (
    __version__,
    cli_schema,
    exp_service,
    mcp_tools,
    start_flow,
    ui_examples,
    ui_paper,
    ui_tasks,
    ui_toolbox,
    ui_view,
)
from . import projects_service as ps
from .ui_app import browse, reveal
from .ui_state import load_state, mcp_settings, save_mcp_settings

_POLLED_TOOLS = ("dlnet_design", "dlnet_plan", "dlnet_job", "dlnet_paper", "dlnet_train")


def _api_state(app, q, body):
    st = load_state()
    return {"version": __version__, "workspace": str(app.ws.root),
            "recent": [p for p in st.get("recent", []) if Path(p).is_dir()],
            "mcp": app.mcp.status(),
            "jobs_running": sum(1 for j in app.jobs() if j.get("status") in ("running", "queued"))}  # fmt: skip


def _api_reveal(app, q, body):
    reveal(app.ws.path(str(body.get("path") or "."), must_exist=True))
    return {"ok": True}


def _api_mcp(app, q, body):
    act = app.mcp.activity()
    return {**app.mcp.status(), "log": app.mcp.tail(), "settings": mcp_settings(),
            "activity": act, "clients": app.clients(act)}  # fmt: skip


def _api_mcp_stop(app, q, body):
    app.mcp.stop()
    return app.mcp.status()


def _api_workspace(app, q, body):
    why = app.open(Path(body["path"]), bool(body.get("create")))
    return {"workspace": str(app.ws.root), "mcp_error": why}


def _api_doctor(app, q, body):
    from . import doctor

    return doctor.report(doctor.run_checks(smoke=False, offline=q.get("offline") == "1"))


def _api_table(app, q, body):
    """The columns of a table, and what the first rows hold in one of them, read like a design reads
    the file: the page had its own reader, which saw other columns (quotes, a long header)."""
    from . import cli_tools, core

    path = app.ws.path(q.get("path", ""), must_exist=True)
    if path.suffix.lower() not in (
        ".csv",
        ".tsv",
        ".xlsx",
        ".xlsm",
        ".parquet",
        ".pq",
    ) or app.ws.private(path):
        raise ValueError(f"{path.name} is not a table (.csv, .tsv, .xlsx, .parquet)")
    if path.suffix.lower() in (".xlsx", ".xlsm", ".parquet", ".pq"):
        from .importers import tables

        columns, df = tables.read_table_preview(path, nrows=200)
        out: dict[str, Any] = {"columns": columns}
        if q.get("column") in columns:
            cells = df[q["column"]].dropna().astype(str)
            found = list(dict.fromkeys(cells))
            out["sample"] = {"rows": len(cells), "distinct": len(found), "sample": found[:5]}
        return out
    columns = cli_tools._csv_columns(path)
    out: dict[str, Any] = {"columns": columns}
    if q.get("column") in columns:
        name = q["column"]
        cells = core.read_table(path, nrows=200, dtype={name: str})[name].dropna()
        found = list(dict.fromkeys(cells))
        out["sample"] = {"rows": len(cells), "distinct": len(found), "sample": found[:5]}
    return out


_GET_ROUTES = {
    "/api/doctor": _api_doctor,
    "/api/table": _api_table,
    "/api/state": _api_state,
    "/api/start": lambda app, q, body: start_flow.state(app),
    "/api/start/checks": lambda app, q, body: start_flow.checks(),
    "/api/start/samples": lambda app, q, body: start_flow.samples(),
    "/api/browse": lambda app, q, body: browse(q.get("path"), bool(q.get("files"))),
    "/api/overview": lambda app, q, body: app.overview(),
    "/api/jobs": lambda app, q, body: {"jobs": app.jobs()},
    "/api/job/log": lambda app, q, body: app.job_log(q.get("id", ""), int(q.get("offset") or 0)),
    "/api/models": lambda app, q, body: {"models": app.models()},
    "/api/commands": lambda app, q, body: {"commands": cli_schema.commands()},
    "/api/clients": lambda app, q, body: {"clients": app.clients(app.mcp.activity())},
    "/api/runs": lambda app, q, body: {"runs": app.runs()},
    "/api/tools": lambda app, q, body: {
        "tools": [{"name": t["name"], "title": t.get("title")} for t in mcp_tools.TOOLS]
    },
    "/api/mcp": _api_mcp,
    "/api/ide": lambda app, q, body: app.ide_status(),
    "/api/examples": lambda app, q, body: ui_examples.gallery(app),
    "/api/examples/show": lambda app, q, body: ui_examples.show(app, q),
    "/api/examples/results": lambda app, q, body: ui_examples.results(app, q),
    "/api/toolbox": lambda app, q, body: ui_toolbox.catalog(q.get("domain", ""), q.get("q", "")),
    "/api/toolbox/fn": lambda app, q, body: ui_toolbox.detail(q.get("name", "")),
    "/api/toolbox/preview": lambda app, q, body: ui_toolbox.preview(q.get("name", "")),
    "/api/toolbox/run_plot": lambda app, q, body: ui_toolbox.run_plot(
        app.ws.root, q.get("run", ""), q.get("name", "")
    ),
    "/api/view": lambda app, q, body: ui_view.about(app.ws, q),
    "/api/view/pictures": lambda app, q, body: ui_view.pictures(app.ws, q),
    "/api/view/pixel": lambda app, q, body: ui_view.pixel(app.ws, q),
    "/api/view/figure": lambda app, q, body: ui_view.figure(app.ws, q),
}  # fmt: skip


_POST_ROUTES = {
    "/api/start/profile": lambda app, q, body: start_flow.profile(app, body),
    "/api/start/run": lambda app, q, body: start_flow.run(app, body),
    "/api/job/cancel": lambda app, q, body: app.cancel(str(body["id"])),
    "/api/command": lambda app, q, body: app.command(str(body["command"]), body.get("values") or {}),
    "/api/import": lambda app, q, body: app.import_file(
        str(body["src"]), body.get("name"), bool(body.get("overwrite"))
    ),
    "/api/update/check": lambda app, q, body: app.update_check(),
    "/api/reveal": _api_reveal,
    "/api/run/trash": lambda app, q, body: app.trash(str(body["name"])),
    "/api/clients/connect": lambda app, q, body: app.connect(
        str(body["client"]), body.get("on", True) is not False
    ),
    "/api/mcp/settings": lambda app, q, body: {
        k: v for k, v in save_mcp_settings(body).items() if k != "token"
    },
    "/api/workspace": _api_workspace,
    "/api/mcp/start": lambda app, q, body: app.mcp.start(app.ws.root, save_mcp_settings(body)),
    "/api/mcp/stop": _api_mcp_stop,
    "/api/mcp/test": lambda app, q, body: app.mcp.test(),
    "/api/ide/start": lambda app, q, body: app.ide_start(body),
    "/api/ide/stop": lambda app, q, body: app.ide_stop(),
    "/api/examples/open": lambda app, q, body: ui_examples.open_example(app, body),
    "/api/examples/run": lambda app, q, body: ui_examples.run(app, body),
    "/api/examples/run_all": lambda app, q, body: ui_examples.run_all(app, body),
    # New design: what to do with a file, and where the score of the run will come from
    "/api/task/choices": lambda app, q, body: ui_tasks.question(app, body),
    "/api/task/parts": lambda app, q, body: ui_tasks.parts(app, body),
}  # fmt: skip


# The Projects pages (dlnet/projects_service.py). Mutating routes are POST only; there is no route
# for a force push or for deleting a remote repository or branch.
_PROJECT_GET = {
    "/api/projects": lambda app, q, body: ps.list_projects(),
    "/api/projects/git": lambda app, q, body: ps.git_state(q.get("path"), int(q.get("limit") or 40)),
    "/api/projects/diff": lambda app, q, body: ps.diff_of(q.get("path"), q.get("file"), q.get("rev")),
    "/api/projects/worktrees": lambda app, q, body: ps.worktrees(q.get("path")),
    "/api/projects/conflicts": lambda app, q, body: ps.conflicts(q.get("path")),
    "/api/projects/github": lambda app, q, body: ps.github(q.get("path")),
    "/api/projects/health": lambda app, q, body: ps.health(q.get("path")),
}  # fmt: skip

_PROJECT_POST = {
    "/api/projects/new": lambda app, q, body: ps.new_project(body),
    "/api/projects/open": lambda app, q, body: ps.open_project(body),
    "/api/projects/commit": lambda app, q, body: ps.commit(body),
    "/api/projects/push": lambda app, q, body: ps.push(body),
    "/api/projects/pull": lambda app, q, body: ps.pull(body),
    "/api/projects/revert": lambda app, q, body: ps.revert(body),
    "/api/projects/resolve": lambda app, q, body: ps.resolve(body),
    "/api/projects/branch": lambda app, q, body: ps.branch(body),
    "/api/projects/stash": lambda app, q, body: ps.stash(body),
    "/api/projects/version": lambda app, q, body: ps.version(body),
    "/api/projects/worktree": lambda app, q, body: ps.worktree(body),
    "/api/projects/visibility": lambda app, q, body: ps.visibility(body),
}  # fmt: skip


def _exp_path(q: dict, body: dict) -> Any:
    return ps.project_path(q.get("path") or body.get("path"))


def _exp_job(app, q, body):
    """validate / merge: a job of the workspace (log, cancel); merge only after a passing validate
    of this commit and this main. The dashboard is the user: nobody else is asked."""
    action = str(body.get("action") or "")
    path = _exp_path(q, body)
    if action == "merge":
        exp_service.check_merge_ready(path, exp_service.need_id(body))
    job = exp_service.submit(app.svc.jobs, path, action, body)
    return exp_service.job_view(job)


def _exp_approve(app, q, body):
    return exp_service.decide(str(body.get("id") or ""), body.get("allow") is True)


_PROJECT_GET |= {
    "/api/projects/exp": lambda app, q, body: exp_service.table(_exp_path(q, body)),
    "/api/projects/exp/status": lambda app, q, body: exp_service.status(
        _exp_path(q, body), q.get("id", "")),
    "/api/projects/exp/job": lambda app, q, body: exp_service.job_view(
        app.svc.jobs.get(q.get("job", ""))),
}  # fmt: skip
_PROJECT_POST |= {
    "/api/projects/exp/start": lambda app, q, body: exp_service.start(_exp_path(q, body), body),
    "/api/projects/exp/update": lambda app, q, body: exp_service.update(
        _exp_path(q, body), exp_service.need_id(body)),
    "/api/projects/exp/run": _exp_job,
    "/api/projects/exp/close": lambda app, q, body: exp_service.close(_exp_path(q, body), body),
    "/api/projects/exp/approval": _exp_approve,
}  # fmt: skip
# Results > Paper (dlnet/ui_paper.py)
_GET_ROUTES |= {
    "/api/paper": lambda app, q, body: ui_paper.listing(app),
    "/api/paper/show": lambda app, q, body: ui_paper.show(app, q),
    "/api/paper/figure": lambda app, q, body: ui_paper.figure(app, q),
    "/api/paper/project": lambda app, q, body: ui_paper.project_table(q),
}  # fmt: skip
_GET_ROUTES |= _PROJECT_GET
_POST_ROUTES |= _PROJECT_POST


def _dispatch_api(app, method: str, path: str, q: dict, body: dict) -> dict | None:
    """The JSON answer of one API request, or None when no endpoint matches (-> 404)."""
    route = _GET_ROUTES.get(path) or (_POST_ROUTES.get(path) if method == "POST" else None)
    if route:
        return route(app, q, body)
    if path.startswith("/api/run/"):
        return app.run_detail(urllib.parse.unquote(path[len("/api/run/") :]))
    if path.startswith("/api/tool/") and method == "POST":
        name = path[len("/api/tool/") :]
        if name in _POLLED_TOOLS:
            body.setdefault("wait", 0)  # the page polls; a request never blocks
        return {"ok": True, "result": app.svc.call(name, body)}
    if path.startswith("/api/lab/colab"):
        return app.colab_api(method, path[len("/api/lab/colab") :], q, body)
    return None
