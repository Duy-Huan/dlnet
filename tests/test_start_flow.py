"""The First run card of the dashboard (dlnet/start_flow.py): the endpoints it calls and that they
use the same functions as `dlnet start`."""

from __future__ import annotations

import http.client
import json
import sys
import threading
import time

import pytest

from dlnet import errors, samples, service, start, ui_server


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    srv = ui_server.make_server(tmp_path / "ws", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, srv.server_address[1]
    srv.shutdown()
    srv.app.svc.close()
    srv.server_close()


def call(ui, method, path, body=None):
    srv, port = ui
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request(method, path, json.dumps(body).encode() if body is not None else None,
              {"Host": f"127.0.0.1:{port}", "X-DLNet-Token": srv.app.token})  # fmt: skip
    r = c.getresponse()
    return r.status, json.loads(r.read())


def fake_design(monkeypatch, code="print('designed')"):
    """The job runs `python -c CODE design ...`: instant, and the argv is kept for the asserts."""
    monkeypatch.setattr(service, "python", lambda: [sys.executable, "-c", code])


def wait_final(ui, job_id):
    jobs = ui[0].app.svc.jobs
    for _ in range(200):
        if jobs.get(job_id).status in service.FINAL:
            return jobs.get(job_id)
        time.sleep(0.05)
    raise AssertionError("job did not end")


def test_checks_are_the_doctor_report_with_the_verdict_of_start(ui):
    st, r = call(ui, "GET", "/api/start/checks")
    assert st == 200 and r["checks"] and r["verdict"] in ("ok", "ok, with warnings", "failed")
    assert r["blocking"] == [c["name"] for c in r["checks"] if c["status"] == "fail"]


def test_a_failed_check_is_listed_as_blocking_and_a_warning_is_not(ui, monkeypatch):
    checks = [{"name": "a", "status": "fail", "detail": "d", "fix": "do x"},
              {"name": "b", "status": "warn", "detail": "d", "fix": "f"}]  # fmt: skip
    monkeypatch.setattr(start, "health", lambda: checks)
    r = call(ui, "GET", "/api/start/checks")[1]
    assert (r["ok"], r["blocking"], r["verdict"]) == (False, ["a"], "failed")
    assert r["checks"][0]["fix"] == "do x"
    monkeypatch.setattr(start, "health", lambda: checks[1:])
    r = call(ui, "GET", "/api/start/checks")[1]
    assert (r["ok"], r["blocking"], r["verdict"]) == (True, [], "ok, with warnings")


def test_samples_are_the_ones_of_start_sample_with_its_proposal(ui):
    r = call(ui, "GET", "/api/start/samples")[1]
    assert [s["plugin"] for s in r["samples"]] == sorted(samples.SAMPLES)
    assert r["proposal"] == start.proposal(True)


def test_profile_of_a_sample_names_plugin_meaning_and_budget(ui):
    st, r = call(ui, "POST", "/api/start/profile", {"sample": "image_classification"})
    assert st == 200 and r["plugin"] == "image_classification" and r["sample"] is True
    assert r["data"].startswith("data/first-run/") and (ui[0].app.ws.root / r["data"]).is_file()
    assert [m["title"] for m in r["meaning"]] == [
        "the data",
        "to learn",
        "judged by",
        "kept unseen",
    ]
    assert r["meaning"][1]["text"].startswith("predict one of 2 classes: 0 (")
    assert r["note"] == start.PLUGIN_NOTE and r["proposal"]["budget"] == "1m"
    assert r["what"].startswith("built-in sample:")


def test_profile_of_a_workspace_file_needs_a_target_for_a_csv(ui):
    ws = ui[0].app.ws.root
    csv = samples.make("tabular", ws / "data").path
    rel = csv.relative_to(ws).as_posix()
    st, r = call(ui, "POST", "/api/start/profile", {"data": rel})
    assert st == 400 and r["error_id"] == "E-TARGET-MISSING" and r["next"]
    st, r = call(ui, "POST", "/api/start/profile", {"data": rel, "target": "y", "budget": "3m"})
    assert (st, r["plugin"], r["sample"], r["target"]) == (200, "tabular", False, "y")
    assert r["proposal"]["budget"] == "3m" and r["proposal"]["search"] == []
    st, r = call(ui, "POST", "/api/start/profile", {"data": "../../etc/passwd"})
    assert st == 400 and r["error_id"] == "E-PATH-REFUSED"


def test_large_data_are_not_read_while_the_page_waits(ui, monkeypatch):
    from dlnet import importers

    monkeypatch.setattr(importers, "SYNC_MAX_BYTES", 10)
    st, r = call(ui, "POST", "/api/start/profile", {"sample": "tabular"})
    assert st == 200 and r["meaning"] == [] and r["understood"] is None and r["plugin"] == "tabular"


def test_unknown_sample_comes_from_the_catalogue(ui):
    st, r = call(ui, "POST", "/api/start/profile", {"sample": "nope"})
    assert st == 400 and r["error_id"] == "E-SAMPLE-UNKNOWN"
    assert r["next"] == errors.lookup("E-SAMPLE-UNKNOWN").next and "tabular" in r["error"]
    st, r = call(ui, "POST", "/api/start/profile", {})
    assert r["error_id"] == "E-SAMPLE-UNKNOWN"


def test_run_is_refused_while_a_check_fails_and_starts_no_job(ui, monkeypatch):
    monkeypatch.setattr(start, "health", lambda: [{"name": "torch", "status": "fail",
                                                   "detail": "d", "fix": "f"}])  # fmt: skip
    st, r = call(ui, "POST", "/api/start/run", {"sample": "tabular"})
    assert st == 400 and r["error_id"] == "E-CHECKS-FAILED" and "torch" in r["error"]
    assert not ui[0].app.svc.jobs.jobs


def test_run_rejects_a_bad_budget_before_any_job(ui, monkeypatch):
    monkeypatch.setattr(start, "health", list)
    st, r = call(ui, "POST", "/api/start/run", {"sample": "tabular", "budget": "soon"})
    assert st == 400 and r["error_id"] and not ui[0].app.svc.jobs.jobs


def test_a_run_whose_job_cannot_be_made_gives_its_name_back(ui, monkeypatch):
    monkeypatch.setattr(start, "health", list)

    def refuse(*_a, **_k):
        raise service.ServiceError("the queue is full", error_id="E-EXISTS")

    monkeypatch.setattr(ui[0].app.svc.jobs, "submit", refuse)
    st, r = call(ui, "POST", "/api/start/run", {"sample": "tabular"})
    assert st == 400 and "the queue is full" in r["error"]
    assert not list((ui[0].app.ws.root / "runs").glob(".*.lock"))  # nothing keeps the name


def test_run_submits_the_design_of_start_as_an_ordinary_job(ui, monkeypatch):
    monkeypatch.setattr(start, "health", list)
    fake_design(monkeypatch)
    st, r = call(ui, "POST", "/api/start/run", {"sample": "tabular"})
    assert st == 200 and r["plugin"] == "tabular" and r["run"].startswith("first-run-")
    job = wait_final(ui, r["job_id"])
    plan = start.proposal(True)
    assert job.kind == "design" and job.out == f"runs/{r['run']}" and job.status == "succeeded"
    args = job.argv[3:]  # after: python -c CODE
    assert args[0] == "design" and args[args.index("--data") + 1].endswith(".csv")
    assert args[args.index("--budget") + 1] == plan["budget"]
    assert args[args.index("--topk") + 1] == str(plan["topk"])
    assert args[args.index("--target") + 1] == "y" and "--per-family" in args
    assert args[args.index("--out") + 1].endswith(f"runs/{r['run']}")
    assert any(
        r["job_id"] in (j.get("id"), j.get("job_id"))
        for j in call(ui, "GET", "/api/jobs")[1]["jobs"]
    )


def test_state_follows_the_first_run_and_the_card_leaves_when_a_run_ranks(ui, monkeypatch):
    app = ui[0].app
    assert call(ui, "GET", "/api/start")[1] == {"has_runs": False, "job": None, "visible": True}
    monkeypatch.setattr(start, "health", list)
    fake_design(monkeypatch, "import sys; print('boom: no torch'); sys.exit(3)")
    r = call(ui, "POST", "/api/start/run", {"sample": "tabular"})[1]
    wait_final(ui, r["job_id"])
    s = call(ui, "GET", "/api/start")[1]
    assert s["job"]["status"] == "failed" and s["job"]["run"] == r["run"]
    assert "boom" in s["job"]["reason"] and s["visible"] is True  # the failure and its reason stay
    board = app.ws.root / "runs" / "ok"
    board.mkdir(parents=True)
    (board / "leaderboard.json").write_text(json.dumps({"top_k": [{"name": "m"}]}))
    s = call(ui, "GET", "/api/start")[1]
    assert s["has_runs"] is True and s["visible"] is False  # a ranked run exists: no card


def test_state_of_a_running_first_run_and_of_a_finished_one(ui, monkeypatch):
    monkeypatch.setattr(start, "health", list)
    fake_design(monkeypatch, "import time; print('go', flush=True); time.sleep(30)")
    r = call(ui, "POST", "/api/start/run", {"sample": "tabular"})[1]
    s = call(ui, "GET", "/api/start")[1]
    assert s["job"]["status"] in ("queued", "running") and s["visible"] is True
    call(ui, "POST", "/api/tool/dlnet_cancel", {"job_id": r["job_id"]})
    s = call(ui, "GET", "/api/start")[1]
    assert s["job"]["status"] == "cancelled" and "reason" in s["job"]
    fake_design(monkeypatch)
    r2 = call(ui, "POST", "/api/start/run", {"sample": "tabular"})[1]
    wait_final(ui, r2["job_id"])
    (ui[0].app.ws.root / "runs" / r2["run"]).mkdir(parents=True, exist_ok=True)  # design makes it
    s = call(ui, "GET", "/api/start")[1]
    assert s["job"]["id"] == r2["job_id"] and s["job"]["status"] == "succeeded"
    assert s["visible"] is False  # finished: the page itself opens the results


def test_a_second_first_run_is_refused_while_one_is_queued_or_running(ui, monkeypatch):
    monkeypatch.setattr(start, "health", list)
    fake_design(monkeypatch, "import time; time.sleep(30)")
    first = call(ui, "POST", "/api/start/run", {"sample": "tabular"})[1]
    st, r = call(ui, "POST", "/api/start/run", {"sample": "image_classification"})  # a second tab
    assert st == 400 and r["error_id"] == "E-FIRST-RUN-BUSY" and first["job_id"] in r["error"]
    assert r["next"] == errors.lookup("E-FIRST-RUN-BUSY").next
    assert len(ui[0].app.svc.jobs.jobs) == 1  # no second job, no second run folder
    call(ui, "POST", "/api/tool/dlnet_cancel", {"job_id": first["job_id"]})
    wait_final(ui, first["job_id"])
    again = call(ui, "POST", "/api/start/run", {"sample": "tabular"})
    assert again[0] == 200  # an ended first run (cancelled here) does not block a new one
    call(ui, "POST", "/api/tool/dlnet_cancel", {"job_id": again[1]["job_id"]})
