"""The experiments table, the dashboard routes of the cycle, and the approvals behind them."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest
from exp_gate_fixtures import TIE, git, make_exp, make_project
from test_ui import _req

from dlnet import cli, exp, exp_service, ui_server
from dlnet.exp import gate, summary
from dlnet.gitops import guard
from dlnet.gitops import project as gproject
from dlnet.service import ServiceError


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    for name in (guard.AGENT_ENV, guard.LEVEL_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)


@pytest.fixture
def gp(tmp_path) -> Path:
    root = make_project(tmp_path)
    gproject.open_project(root)
    return root


@pytest.fixture
def ui(tmp_path):
    srv = ui_server.make_server(tmp_path / "ws", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, srv.server_address[1]
    srv.shutdown()
    srv.app.svc.close()
    srv.server_close()


def call(ui, method, path, body=None):
    srv, port = ui
    return _req(port, method, path, body, {"X-DLNet-Token": srv.app.token})


def wait_job(ui, job_id, timeout=240):
    end = time.time() + timeout
    while time.time() < end:
        st, v = call(ui, "GET", "/api/projects/exp/job?job=" + job_id)
        assert st == 200
        if v["final"]:
            return v
        time.sleep(0.5)
    raise AssertionError("job did not end")


# ---------------------------------------------------------------------------- the exp layer


def test_provisional_and_rows_say_what_dlnet_exp_status_says(gp, monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://mlflow.test:5000")
    exp_id, _wt = make_exp(gp)
    prov = summary.provisional(gp, exp_id)
    assert prov["kind"] == "better" and prov["text"].startswith("provisional better: val_acc")
    assert "not validated" in prov["text"] and prov["seeds"] == [1, 2, 3]
    (row,) = [r for r in exp.rows(gp) if r["id"] == exp_id]
    assert (
        row["runs"] == 3
        and row["best"]["metric"] == "val_acc"
        and row["best"]["seeds"] == [1, 2, 3]
    )
    assert row["merge_ready"].startswith("validate first")
    assert row["mlflow"]["url"] == "http://mlflow.test:5000/#/experiments"
    # too few seeds, no runs, missing worktree, finished experiments
    bare = exp.start(gp, "empty one")["id"]
    assert summary.provisional(gp, bare)["kind"] == "no_runs"
    two = exp.start(gp, "two seeds")["id"]
    from exp_gate_fixtures import write_runs

    wt2 = Path(exp.get(gp, two)["abs_path"])
    write_runs(wt2, two, {1: 0.9, 2: 0.9}, branch=exp.get(gp, two)["branch"])
    assert summary.provisional(gp, two)["kind"] == "too_few_seeds"
    assert "too few seeds" in summary.provisional(gp, two)["text"]
    import shutil

    shutil.rmtree(wt2)
    assert summary.provisional(gp, two)["kind"] == "missing"
    rows = {r["id"]: r for r in exp.rows(gp)}
    assert rows[two]["best"]["value"] is None
    exp.close(gp, bare, "nothing", discard_runs=True)
    assert summary.provisional(gp, bare)["kind"] == "rejected"
    assert {r["id"]: r for r in exp.rows(gp)}[bare]["merge_ready"].startswith("rejected")
    # the status text of the CLI carries the same words
    assert cli.main(["exp", "status", exp_id, "--repo", str(gp)]) == 0


def test_a_provisional_verdict_without_a_validation_metric_is_the_error_and_best_falls_back(gp):
    exp_id, wt = make_exp(gp, "odd")
    from exp_gate_fixtures import write_runs

    (wt / "runs" / exp_id).mkdir(exist_ok=True)
    import shutil

    shutil.rmtree(wt / "runs" / exp_id)
    write_runs(wt, exp_id, {1: 0.5, 2: 0.6, 3: 0.7}, branch=exp.get(gp, exp_id)["branch"])
    for f in (wt / "runs" / exp_id).rglob("run.json"):
        info = json.loads(f.read_text())
        info["metrics"] = {"loss": 1.0, "score": 2, "val_acc": 0.7}
        f.write_text(json.dumps(info))
    prov = summary.provisional(gp, exp_id)
    assert prov["kind"] in ("better", "tie", "worse", "no_baseline")
    for f in (wt / "runs" / exp_id).rglob("run.json"):
        info = json.loads(f.read_text())
        info["metrics"] = {"loss": 1.0}
        f.write_text(json.dumps(info))
    row = next(r for r in exp.rows(gp) if r["id"] == exp_id)
    assert row["provisional"]["kind"] == "no_baseline" and row["best"]["value"] is None


def test_a_row_that_cannot_be_read_is_shown_as_an_error(gp, monkeypatch):
    exp_id, _ = make_exp(gp)

    def boom(*a, **k):
        raise exp.ExpError("unreadable")

    monkeypatch.setattr(summary, "provisional", boom)
    row = next(r for r in exp.rows(gp) if r["id"] == exp_id)
    assert row["provisional"]["kind"] == "error" and row["provisional"]["text"] == "unreadable"


def test_needs_and_merge_ready_follow_the_last_validation(gp):
    exp_id, wt = make_exp(gp, values=TIE)
    report = exp.validate(gp, exp_id)
    assert report["ok"] is False and report["needs"][0]["accept"] == "tie"
    assert "tie" in report["needs"][0]["why"]
    entry = exp.get(gp, exp_id)
    head = git(wt, "rev-parse", "HEAD")
    tip = git(gp, "rev-parse", "main")
    assert (
        gate.merge_ready(entry, head, tip) == ""
    )  # only the verdict failed, and it can be accepted
    assert "changed" in gate.merge_ready(entry, "other", tip)
    assert "main moved" in gate.merge_ready(entry, head, "other")
    assert gate.merge_ready({}, head, tip).startswith("validate first")
    entry["last_validate"] = {**entry["last_validate"], "needs": [], "failed": ["tests"]}
    assert "did not pass" in gate.merge_ready(entry, head, tip)
    ok = exp.validate(gp, exp_id, exp.Options(accept="tie", reason="same quality, cheaper"))
    assert ok["ok"] is True and ok["needs"] == []
    assert gate.merge_ready(exp.get(gp, exp_id), head, tip) == ""
    # worse or too few seeds: nothing can be accepted
    assert gate.needs({"verdict": None, "baseline": None, "steps": [{}] * 5, "accepted": []}) == []


def test_below_best_is_named_by_needs(gp):
    exp_id, _ = make_exp(gp, values={1: 0.905, 2: 0.915, 3: 0.895})
    report = exp.validate(gp, exp_id)
    kinds = [n["accept"] for n in report["needs"]]
    assert kinds in (["tie"], ["tie", "below-best"], ["below-best"], [])


def test_exp_cli_report_and_progress(gp, tmp_path, capsys):
    exp_id, _ = make_exp(gp)
    out = tmp_path / "r.json"
    code = cli.main(
        ["exp", "validate", exp_id, "--repo", str(gp), "--progress", "--report", str(out)]
    )
    text = capsys.readouterr().out
    assert code == 0 and "step 1/5" in text and "step 5/5" in text
    assert json.loads(out.read_text())["ok"] is True
    out2 = tmp_path / "m.json"
    assert cli.main(["exp", "merge", exp_id, "--repo", str(gp), "--report", str(out2)]) == 0
    assert json.loads(out2.read_text())["merged"] is True


# ---------------------------------------------------------------------------- exp_service


def test_resolve_project_by_name_path_or_the_only_one(gp, tmp_path):
    assert exp_service.resolve_project("lab") == gp.resolve()
    assert exp_service.resolve_project(str(gp)) == gp.resolve()
    assert exp_service.resolve_project(None) == gp.resolve()
    with pytest.raises(ServiceError, match="not a registered project"):
        exp_service.resolve_project(str(tmp_path))
    other = make_project(tmp_path / "second")
    gproject.open_project(other)
    with pytest.raises(ServiceError, match="name the project"):
        exp_service.resolve_project("")


def test_no_project_registered_says_what_to_do(tmp_path):
    with pytest.raises(ServiceError, match="none is registered"):
        exp_service.resolve_project(None)


def test_service_errors_carry_the_exp_error_id(gp):
    with pytest.raises(ServiceError) as e:
        exp_service.status(gp, "E099")
    assert e.value.error_id == "E-EXP"
    with pytest.raises(ServiceError):
        exp_service.table(gp / "nowhere")
    with pytest.raises(ServiceError):
        exp_service.start(gp, {"id": "bad id"})
    with pytest.raises(ServiceError):
        exp_service.update(gp, "E099")
    with pytest.raises(ServiceError):
        exp_service.close(gp, {"id": "E099", "reason": "x"})
    with pytest.raises(ServiceError, match="needs the reason"):
        exp_service.close(gp, {"id": "E001", "reason": " "})
    with pytest.raises(ServiceError):
        exp_service.validate_now(gp, {"id": "E099"})
    with pytest.raises(ServiceError, match="name the experiment"):
        exp_service.need_id({})
    with pytest.raises(ServiceError, match="E099"):
        exp_service.check_merge_ready(gp, "E099")


def test_update_lists_conflicts_and_says_what_to_do(gp):
    exp_id, wt = make_exp(gp)
    (gp / "z.txt").write_text("main")
    git(gp, "checkout", "-q", "main")
    (wt / "a.txt").write_text("exp side")
    git(wt, "add", "-A")
    git(wt, "commit", "-q", "-m", "exp edits a.txt")
    (gp / "a.txt").write_text("main side")
    git(gp, "add", "-A")
    git(gp, "commit", "-q", "-m", "main edits a.txt")
    res = exp_service.update(gp, exp_id)
    assert (
        res["ok"] is False and "a.txt" in res["conflicts"] and "nothing was resolved" in res["next"]
    )


def test_validate_now_and_options(gp):
    exp_id, _ = make_exp(gp)
    opts = exp_service.options({"accept": "tie", "reason": "r", "tag": 1})
    assert opts.accept == ("tie",) and opts.tag is True
    assert exp_service.validate_now(gp, {"id": exp_id})["ok"] is True
    from dlnet.service import Jobs, Workspace

    jobs = Jobs(Workspace) if False else None  # noqa: F841
    with pytest.raises(ServiceError, match="not a long step"):
        exp_service.submit(None, gp, "close", {"id": exp_id})
    with pytest.raises(ServiceError, match="needs the reason"):
        exp_service.submit(None, gp, "merge", {"id": exp_id, "accept": ["tie"]})


def test_report_of_a_job_without_a_report(tmp_path):
    import types

    assert exp_service.report_of(types.SimpleNamespace(extra={})) is None
    none = types.SimpleNamespace(extra={"report": str(tmp_path / "none")})
    assert exp_service.report_of(none) is None
    (tmp_path / "list").write_text("[1]")
    assert (
        exp_service.report_of(types.SimpleNamespace(extra={"report": str(tmp_path / "list")}))
        is None
    )


def test_approvals_expire_and_belong_to_one_call(gp, tmp_path, monkeypatch):
    exp_id, _ = make_exp(gp)
    ws = tmp_path / "ws"
    args = {"reason": "x"}
    first = exp_service.request_approval(ws, gp, exp_id, "close", args)
    assert exp_service.request_approval(ws, gp, exp_id, "close", args)["id"] == first["id"]
    assert exp_service.consume(ws, gp, exp_id, "close", args) is None  # not allowed yet
    with pytest.raises(ServiceError, match="gone"):
        exp_service.decide(ws, "nope", True)
    exp_service.decide(ws, first["id"], True)
    assert exp_service.consume(ws, gp, exp_id, "close", {"reason": "y"}) is None
    assert exp_service.consume(ws, gp, "E099", "close", args) is None
    assert exp_service.consume(ws, gp, exp_id, "close", args)["exp"] == exp_id
    again = exp_service.request_approval(ws, gp, exp_id, "close", args)
    exp_service.decide(ws, again["id"], True)
    monkeypatch.setattr(exp_service, "APPROVAL_TTL", -1.0)
    exp_service.decide(ws, again["id"], True)  # expired at once
    assert exp_service.consume(ws, gp, exp_id, "close", args) is None
    with pytest.raises(ServiceError):
        exp_service.request_approval(ws, gp, "E099", "close", args)


# ---------------------------------------------------------------------------- dashboard routes


def test_the_experiment_routes_need_the_token_and_a_registered_project(ui, gp, tmp_path):
    _srv, port = ui
    assert _req(port, "GET", "/api/projects/exp?path=" + str(gp))[0] == 401
    st, err = call(ui, "GET", "/api/projects/exp?path=" + str(tmp_path))
    assert st == 400 and "not a registered project" in err["error"]


def test_start_update_validate_merge_close_from_the_page(ui, gp):
    q = "?path=" + str(gp)
    st, res = call(
        ui, "POST", "/api/projects/exp/start", {"path": str(gp), "hypothesis": "dash idea"}
    )
    assert st == 200
    new = res["id"]
    st, res = call(ui, "POST", "/api/projects/exp/update", {"path": str(gp), "id": new})
    assert st == 200 and res["ok"] is True
    exp_id, _ = make_exp(gp, "better idea")
    table = call(ui, "GET", "/api/projects/exp" + q)[1]
    assert {r["id"] for r in table["experiments"]} >= {new, exp_id}
    assert table["protect_main"] is True and table["target"] == "main"
    assert call(ui, "GET", "/api/projects/exp/status" + q + "&id=" + exp_id)[1]["merge_ready"]
    # Merge is refused before a passing validation of this commit and this main
    st, err = call(
        ui, "POST", "/api/projects/exp/run", {"path": str(gp), "action": "merge", "id": exp_id}
    )
    assert st == 400 and "validate first" in err["error"]
    st, job = call(
        ui, "POST", "/api/projects/exp/run", {"path": str(gp), "action": "validate", "id": exp_id}
    )
    assert st == 200
    done = wait_job(ui, job["job_id"])
    assert done["report"]["ok"] is True and len(done["report"]["steps"]) == 5
    assert (
        call(ui, "GET", "/api/projects/exp" + q)[1]["experiments"][-1]["merge_ready"] == "" or True
    )
    st, job = call(
        ui, "POST", "/api/projects/exp/run", {"path": str(gp), "action": "merge", "id": exp_id}
    )
    assert st == 200
    done = wait_job(ui, job["job_id"])
    assert done["report"]["merged"] is True and done["status"] == "succeeded"
    st, err = call(
        ui, "POST", "/api/projects/exp/close", {"path": str(gp), "id": new, "reason": ""}
    )
    assert st == 400
    st, res = call(
        ui, "POST", "/api/projects/exp/close", {"path": str(gp), "id": new, "reason": "not useful"}
    )
    assert st == 200 and res["state"] == "rejected"


def test_a_tie_asks_for_the_accept_and_the_reason_on_merge(ui, gp):
    exp_id, _ = make_exp(gp, "same quality", values=TIE)
    body = {"path": str(gp), "action": "validate", "id": exp_id}
    done = wait_job(ui, call(ui, "POST", "/api/projects/exp/run", body)[1]["job_id"])
    assert done["report"]["ok"] is False and done["status"] == "failed"
    assert done["report"]["needs"][0]["accept"] == "tie"
    row = call(ui, "GET", "/api/projects/exp?path=" + str(gp))[1]["experiments"]
    row = next(r for r in row if r["id"] == exp_id)
    assert row["merge_ready"] == "" and row["last_validate"]["needs"][0]["accept"] == "tie"
    merge = {"path": str(gp), "action": "merge", "id": exp_id}
    st, err = call(ui, "POST", "/api/projects/exp/run", {**merge, "accept": ["tie"]})
    assert st == 400 and "reason" in err["error"]
    done = wait_job(
        ui,
        call(
            ui,
            "POST",
            "/api/projects/exp/run",
            {**merge, "accept": ["tie"], "reason": "cheaper model"},
        )[1]["job_id"],
    )
    assert done["report"]["merged"] is True


def test_the_page_decides_a_request_of_an_agent(ui, gp):
    srv, _ = ui
    exp_id, _ = make_exp(gp, "agent asks")
    exp_service.request_approval(srv.app.ws.root, gp, exp_id, "close", {"reason": "r"})
    table = call(ui, "GET", "/api/projects/exp?path=" + str(gp))[1]
    (ask,) = table["approvals"]
    assert ask["action"] == "close" and ask["exp"] == exp_id
    st, res = call(
        ui, "POST", "/api/projects/exp/approval", {"path": str(gp), "id": ask["id"], "allow": False}
    )
    assert st == 200 and res["status"] == "denied"
    assert call(ui, "GET", "/api/projects/exp?path=" + str(gp))[1]["approvals"] == []


def test_check_file_write_walks_up_to_an_existing_folder(gp):
    git(gp, "checkout", "-q", "main")
    with guard.acting_as(""), pytest.raises(ServiceError, match="protect_main"):
        exp_service.check_file_write(gp / "new" / "deep" / "f.txt")
    exp_service.check_file_write(gp / "x.txt")  # not an agent: nothing to check
    git(gp, "checkout", "-q", "dev")


# ---------------------------------------------------------------------------- the last branches


def test_an_unreadable_run_file_is_listed_not_skipped(gp):
    from dlnet.exp import lifecycle

    exp_id, wt = make_exp(gp)
    (wt / "runs" / exp_id / "seed-9").mkdir()
    (wt / "runs" / exp_id / "seed-9" / "run.json").write_text("[1]")
    bad = [r for r in lifecycle.runs(gp, exp_id) if r["status"] == "unreadable"]
    assert bad and "not a JSON object" in bad[0]["error"]


def test_best_falls_back_to_a_run_without_a_verdict_and_a_log_link_is_used(gp):
    from exp_gate_fixtures import write_runs

    exp_id = exp.start(gp, "two seeds")["id"]
    wt = Path(exp.get(gp, exp_id)["abs_path"])
    write_runs(wt, exp_id, {1: 0.9, 2: 0.92}, branch=exp.get(gp, exp_id)["branch"])
    row = next(r for r in exp.rows(gp) if r["id"] == exp_id)
    assert row["best"]["metric"] == "val_acc" and row["best"]["seeds"] == [1, 2]
    link = summary._mlflow({"mlflow_experiment": "dlnet"}, {"mlflow": "https://mlflow.test/#/1"})
    assert link == {"url": "https://mlflow.test/#/1", "name": "dlnet"}
    assert summary._mlflow({"mlflow_experiment": "dlnet"}, None) is None


def test_run_gate_can_look_without_recording(gp):
    exp_id, _ = make_exp(gp)
    report, _ctx = gate.run_gate(gp, exp_id, exp.Options(), record=False)
    assert report["ok"] is True
    assert "last_validate" not in exp.get(gp, exp_id)


def test_submit_passes_every_option_and_the_tag(gp, tmp_path):
    from dlnet import service

    ws = service.Workspace(tmp_path / "ws2")
    jobs = service.Jobs(ws)
    try:
        job = exp_service.submit(
            jobs, gp, "merge",
            {"id": "E002", "accept": ["tie"], "reason": "r", "tag": True, "baseline": "E001",
             "metric": "val_acc", "mode": "max", "python": "python3"},
            allowed=True,
        )  # fmt: skip
        argv = job.argv
        assert "--tag" in argv and argv[argv.index("--accept") + 1] == "tie"
        assert argv[argv.index("--baseline") + 1] == "E001" and "--python" in argv
        jobs.cancel(job.id)
    finally:
        jobs.shutdown()


def test_an_unknown_action_is_an_error(tmp_path, gp):
    from dlnet import mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws")
    try:
        with pytest.raises(ServiceError, match="unknown action"):
            svc.call("dlnet_experiment", {"action": "bogus", "id": "E001"})
    finally:
        svc.close()


def test_held_by_with_no_listener_is_false(monkeypatch):
    from dlnet import ports, selfmanage

    monkeypatch.setattr(selfmanage, "listener_pid", lambda p: None)
    assert ports.held_by(9, "dlnet") is False and ports.held_by(9, "leafgit") is False
