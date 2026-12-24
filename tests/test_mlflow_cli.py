"""`dlnet mlflow` and where the settings go (v2.10.0 mlflow-track): the settings file, status, sync, the
design record, the jobs' environment, the trial page link, the MCP tool and a Colab trial synced afterwards."""

# ruff: noqa: F811  (fixtures imported from test_trials / test_colab are used by name)

from __future__ import annotations

import json
import stat
import subprocess
from pathlib import Path

import pytest
from test_colab import _login, fake  # noqa: F401
from test_trials import HP, _wait, ws  # noqa: F401

from dlnet import cli, colab, errors, mcp_schema, mcp_tools, mlflow_cli, mlflow_log, service, trials
from dlnet.service import ServiceError


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in ("MLFLOW_TRACKING_URI", "MLFLOW_EXPERIMENT_NAME", "MLFLOW_TRACKING_TOKEN", "MLFLOW_TRACKING_USERNAME",
              "MLFLOW_TRACKING_PASSWORD", "DLNET_MLFLOW_MODEL", "DLNET_WORKSPACE"):  # fmt: skip
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("DLNET_GIT_SHA", "abc1234")
    mlflow_log._TRACKERS.clear()


def trial(root: Path, tid: str, status="succeeded", epochs=2, final=True, name="top1_mlp") -> Path:
    d = root / "trials" / tid
    d.mkdir(parents=True)
    (d / "trial.json").write_text(json.dumps({"id": tid, "status": status, "name": name}))
    lines = [
        {"epoch": e, "train_loss": 1 / e, "val": e / 10, "lr": 0.1} for e in range(1, epochs + 1)
    ]
    if final:
        lines.append({"final": True, "val": {"score": 0.8}, "test": {"score": 0.7}, "params": 5})
    (d / "metrics.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))
    return d


def setup(tmp_path, server, **kw):
    return mlflow_cli.configure(tmp_path, {"uri": server.url, **kw})


# --------------------------------------------------------------------------- the settings file


def test_set_writes_a_private_file_and_merges_later_calls(tmp_path, fake_mlflow):
    s = setup(tmp_path, fake_mlflow, experiment="phd", token="t0k")
    assert s["enabled"] and s["uri"] == fake_mlflow.url
    f = tmp_path / "mlflow.json"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    mlflow_cli.configure(tmp_path, {"model": True})  # only what is given changes
    assert mlflow_cli.load(tmp_path) | {} == {**s, "model": True}
    assert mlflow_cli.env(tmp_path) == {"MLFLOW_TRACKING_URI": fake_mlflow.url, "MLFLOW_EXPERIMENT_NAME": "phd",
                                        "MLFLOW_TRACKING_TOKEN": "t0k", "DLNET_MLFLOW_MODEL": "1"}  # fmt: skip
    mlflow_cli.configure(tmp_path, {"username": "u", "password": "p"})  # one way to sign in
    assert "token" not in mlflow_cli.load(tmp_path)
    mlflow_cli.configure(tmp_path, {"token": "again"})
    assert "username" not in mlflow_cli.load(tmp_path) and "password" not in mlflow_cli.load(
        tmp_path
    )
    assert stat.S_IMODE(f.stat().st_mode) == 0o600


def test_set_needs_an_http_address(tmp_path):
    with pytest.raises(ServiceError) as e:
        mlflow_cli.configure(tmp_path, {"experiment": "x"})
    assert e.value.error_id == "E-OPTION-VALUE"
    with pytest.raises(ServiceError):
        mlflow_cli.configure(tmp_path, {"uri": "/var/mlruns"})


def test_unreadable_settings_mean_not_set(tmp_path):
    assert mlflow_cli.load(tmp_path) == {} and mlflow_cli.env(tmp_path) == {}
    (tmp_path / "mlflow.json").write_text("[1]")
    assert mlflow_cli.load(tmp_path) == {}
    (tmp_path / "mlflow.json").write_text("not json")
    assert mlflow_cli.load(tmp_path) == {}


def test_environment_overrides_the_file_and_off_stops_the_jobs_only(
    tmp_path, fake_mlflow, monkeypatch
):
    setup(tmp_path, fake_mlflow, experiment="a")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "b")
    assert mlflow_cli.effective(tmp_path)["MLFLOW_EXPERIMENT_NAME"] == "b"
    monkeypatch.delenv("MLFLOW_EXPERIMENT_NAME")
    mlflow_cli.save(tmp_path, {**mlflow_cli.load(tmp_path), "enabled": False})
    assert mlflow_cli.env(tmp_path) == {} and mlflow_cli.effective(tmp_path) == {}
    assert (
        mlflow_cli.public(tmp_path)["switched_off"] is True
        and mlflow_cli.public(tmp_path)["uri"] == fake_mlflow.url
    )


def test_a_project_folder_has_its_own_settings_and_git_never_sees_them(
    tmp_path, fake_mlflow, monkeypatch
):
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))
    proj = tmp_path / "proj"
    proj.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=proj, check=True)
    assert mlflow_cli.for_project(proj) == {}
    mlflow_cli.configure(tmp_path / "ws", {"uri": "http://workspace:5000"})  # not a git checkout
    assert mlflow_cli.for_project(proj)["MLFLOW_TRACKING_URI"] == "http://workspace:5000"
    mlflow_cli.configure(proj, {"uri": fake_mlflow.url, "token": "s3cret"})
    assert mlflow_cli.for_project(proj)["MLFLOW_TRACKING_TOKEN"] == "s3cret"
    status = ["git", "status", "--porcelain", "--untracked-files=all"]
    assert subprocess.run(status, cwd=proj, capture_output=True, text=True, check=True).stdout == ""
    mlflow_cli.save(proj, {**mlflow_cli.load(proj), "enabled": False})  # `dlnet mlflow off` there
    assert mlflow_cli.for_project(proj) == {}


def test_public_never_shows_a_secret(tmp_path, fake_mlflow):
    setup(tmp_path, fake_mlflow, username="u", password="hunter2")
    p = mlflow_cli.public(tmp_path)
    assert p["auth"] == "password" and "hunter2" not in json.dumps(p)
    setup(tmp_path, fake_mlflow, token="sekret")
    assert mlflow_cli.public(tmp_path)["auth"] == "token" and "sekret" not in json.dumps(
        mlflow_cli.public(tmp_path)
    )
    assert mlflow_cli.public(tmp_path / "other") == {"enabled": False, "switched_off": False, "uri": None,
                                                     "experiment": None, "auth": None, "model": False}  # fmt: skip


def test_the_settings_file_is_private_in_the_sandbox(tmp_path):
    ws = service.Workspace(tmp_path)
    assert ws.private(tmp_path / "mlflow.json")
    assert not ws.private(tmp_path / "trials" / "mlflow.json")


# --------------------------------------------------------------------------- status


def test_status_checks_the_server(tmp_path, fake_mlflow):
    assert mlflow_cli.status(tmp_path)["reachable"] is None  # nothing set: nothing to ask
    setup(tmp_path, fake_mlflow)
    assert mlflow_cli.status(tmp_path)["reachable"] is True
    assert mlflow_cli.status(tmp_path, check=False)["reachable"] is None
    fake_mlflow.auth = "Bearer x"
    s = mlflow_cli.status(tmp_path)
    assert s["reachable"] is False and s["error_id"] == "E-MLFLOW-AUTH"
    fake_mlflow.auth, fake_mlflow.fail = None, 500
    assert (
        mlflow_cli.status(tmp_path)["error_id"] is None
    )  # a server error has no catalogue id of its own
    fake_mlflow.stop()
    assert mlflow_cli.status(tmp_path)["error_id"] == "E-MLFLOW-UNREACHABLE"


def test_the_two_error_ids_are_in_the_catalogue():
    for eid in ("E-MLFLOW-UNREACHABLE", "E-MLFLOW-AUTH"):
        assert errors.CATALOG[eid].next


def test_the_command_set_status_off(tmp_path, fake_mlflow, capsys):
    ws = str(tmp_path)
    assert cli.main(["mlflow", "status", "--workspace", ws]) == 0
    assert "not set" in capsys.readouterr().out
    assert cli.main(["mlflow", "set", "--workspace", ws, "--uri", fake_mlflow.url, "--experiment", "phd",
                     "--username", "me", "--password", "pw", "--model"]) == 0  # fmt: skip
    out = capsys.readouterr().out
    assert (
        f"MLflow on: {fake_mlflow.url}, experiment phd, sign-in by password, weights uploaded"
        in out
    )
    assert "the server answers" in out and "pw" not in out
    assert cli.main(["mlflow", "status", "--workspace", ws, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["reachable"] is True
    assert cli.main(["mlflow", "off", "--workspace", ws]) == 0
    assert "MLflow off" in capsys.readouterr().out and mlflow_cli.env(tmp_path) == {}
    assert (
        cli.main(["mlflow", "off", "--workspace", str(tmp_path / "never")]) == 0
    )  # nothing to switch off
    capsys.readouterr()
    cli.main(["mlflow", "set", "--workspace", ws, "--uri", fake_mlflow.url, "--no-model"])
    assert mlflow_cli.load(tmp_path)["model"] is False
    fake_mlflow.stop()
    assert (
        cli.main(["mlflow", "status", "--workspace", ws]) == 1
    )  # configured but the server does not answer
    assert "[E-MLFLOW-UNREACHABLE]" in capsys.readouterr().out


def test_status_text_names_an_auth_failure(tmp_path, fake_mlflow, capsys):
    setup(tmp_path, fake_mlflow, token="bad")
    fake_mlflow.auth = "Bearer good"
    assert cli.main(["mlflow", "status", "--workspace", str(tmp_path)]) == 1
    assert "[E-MLFLOW-AUTH]" in capsys.readouterr().out
    s = mlflow_cli.status(tmp_path)
    s["error_id"] = None
    assert "[E-MLFLOW-UNREACHABLE]" in mlflow_cli.text({**s, "reachable": False, "error": "boom"})


# --------------------------------------------------------------------------- sync


def test_sync_records_finished_trials_once(tmp_path, fake_mlflow):
    setup(tmp_path, fake_mlflow, experiment="phd")
    trial(tmp_path, "tr-1")
    trial(tmp_path, "tr-2", status="running")
    trial(tmp_path, "tr-3", status="failed", final=False)
    trial(tmp_path, "tr-4", status="cancelled", final=False, epochs=1)
    trial(
        tmp_path, "tr-5", status="lost", final=False, epochs=0
    )  # nothing recorded: no run to close
    (trial(tmp_path, "tr-6") / "metrics.jsonl").unlink()
    (tmp_path / "trials" / "tr-7").mkdir()  # not a trial
    (trial(tmp_path, "tr-8") / "metrics.jsonl").write_text('garbage\n{"epoch": 1, "val": 0.5}\n')
    out = mlflow_cli.sync(tmp_path)
    assert [r["trial"] for r in out["synced"]] == ["tr-1", "tr-3", "tr-4", "tr-5", "tr-8"]
    assert {r["trial"]: r["reason"] for r in out["skipped"]} == {
        "tr-2": "status running",
        "tr-6": "no metrics.jsonl",
    }
    one = fake_mlflow.runs[out["synced"][0]["run_id"]]
    assert one["status"] == "FINISHED" and one["tags"]["dlnet.package"] == "top1_mlp" and one["tags"]["dlnet.trial_id"] == "tr-1"  # fmt: skip
    assert fake_mlflow.metric(out["synced"][0]["run_id"], "val") == [(1, 0.1), (2, 0.2)]
    assert fake_mlflow.metric(out["synced"][0]["run_id"], "test_score") == [(2, 0.7)]
    assert fake_mlflow.runs[out["synced"][1]["run_id"]]["status"] == "FAILED"
    assert fake_mlflow.runs[out["synced"][2]["run_id"]]["status"] == "KILLED"
    assert out["synced"][4]["last_step"] == 1 and out["synced"][4]["finished"] is False
    assert out["synced"][0]["url"].endswith(out["synced"][0]["run_id"])
    n_runs, n_metrics = (
        len(fake_mlflow.runs),
        sum(len(r["metrics"]) for r in fake_mlflow.runs.values()),
    )
    again = mlflow_cli.sync(tmp_path)  # idempotent: nothing is recorded twice
    assert (
        len(fake_mlflow.runs) == n_runs
        and sum(len(r["metrics"]) for r in fake_mlflow.runs.values()) == n_metrics
    )
    assert [r["run_id"] for r in again["synced"][:3]] == [r["run_id"] for r in out["synced"][:3]]


def test_sync_continues_a_run_that_stopped_halfway(tmp_path, fake_mlflow):
    setup(tmp_path, fake_mlflow)
    d = trial(tmp_path, "tr-1", epochs=3, final=False)
    first = mlflow_cli.sync(tmp_path)
    assert first["synced"][0]["last_step"] == 3 and first["synced"][0]["finished"] is False
    rows = d.joinpath("metrics.jsonl").read_text()
    d.joinpath("metrics.jsonl").write_text(rows + json.dumps({"epoch": 4, "val": 0.4}) + "\n"
                                           + json.dumps({"final": True, "val": {"score": 1}}) + "\n")  # fmt: skip
    second = mlflow_cli.sync(tmp_path, ["tr-1"])
    rid = second["synced"][0]["run_id"]
    assert rid == first["synced"][0]["run_id"] and list(fake_mlflow.runs) == [rid]
    assert [s for s, _ in fake_mlflow.metric(rid, "val")] == [1, 2, 3, 4] and fake_mlflow.runs[rid]["status"] == "FINISHED"  # fmt: skip


def test_sync_given_ids_only_and_unknown_ids(tmp_path, fake_mlflow):
    setup(tmp_path, fake_mlflow)
    trial(tmp_path, "tr-1")
    trial(tmp_path, "tr-2")
    assert [r["trial"] for r in mlflow_cli.sync(tmp_path, ["tr-2"])["synced"]] == ["tr-2"]
    with pytest.raises(ServiceError) as e:
        mlflow_cli.sync(tmp_path, ["tr-9"])
    assert e.value.error_id == "E-NOT-FOUND"


def test_sync_errors_have_catalogue_ids(tmp_path, fake_mlflow):
    with pytest.raises(ServiceError) as e:
        mlflow_cli.sync(tmp_path)
    assert e.value.error_id == "E-ARGS-INVALID" and "no MLflow server" in str(e.value)
    setup(tmp_path, fake_mlflow, token="x")
    trial(tmp_path, "tr-1")
    fake_mlflow.auth = "Bearer right"
    with pytest.raises(ServiceError) as e:
        mlflow_cli.sync(tmp_path)
    assert e.value.error_id == "E-MLFLOW-AUTH"
    fake_mlflow.auth, fake_mlflow.fail = None, 500
    with pytest.raises(ServiceError) as e:
        mlflow_cli.sync(tmp_path)
    assert e.value.error_id == "E-MLFLOW-UNREACHABLE"
    fake_mlflow.stop()
    with pytest.raises(ServiceError) as e:
        mlflow_cli.sync(tmp_path)
    assert e.value.error_id == "E-MLFLOW-UNREACHABLE"


def test_sync_that_loses_the_server_halfway_says_so(tmp_path, fake_mlflow, monkeypatch):
    setup(tmp_path, fake_mlflow)
    trial(tmp_path, "tr-1")
    real = mlflow_log.log_batch

    def flaky(cfg, run_id, metrics=(), params=(), tags=()):
        if metrics:
            raise mlflow_log.MlflowError("auth", "refused")
        return real(cfg, run_id, metrics, params, tags)

    monkeypatch.setattr(mlflow_log, "log_batch", flaky)
    with pytest.raises(ServiceError) as e:
        mlflow_cli.sync(tmp_path)
    assert e.value.error_id == "E-MLFLOW-AUTH"


def test_the_sync_command_prints_what_it_did(tmp_path, fake_mlflow, capsys):
    ws = str(tmp_path)
    setup(tmp_path, fake_mlflow)
    assert cli.main(["mlflow", "sync", "--workspace", ws]) == 0
    assert "nothing to record" in capsys.readouterr().out
    trial(tmp_path, "tr-1")
    trial(tmp_path, "tr-2", status="running")
    assert cli.main(["mlflow", "sync", "--workspace", ws]) == 0
    out = capsys.readouterr().out
    assert (
        "tr-1: run run001 at epoch 2, finished" in out and "tr-2: skipped (status running)" in out
    )
    assert cli.main(["mlflow", "sync", "tr-1", "--workspace", ws, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["synced"][0]["trial"] == "tr-1"


def test_sync_quietly_after_colab(tmp_path, fake_mlflow):
    assert mlflow_cli.sync_quietly(tmp_path, trial(tmp_path, "tr-1"), "n") is None  # MLflow not set
    setup(tmp_path, fake_mlflow)
    line = mlflow_cli.sync_quietly(tmp_path, tmp_path / "trials" / "tr-1", "n")
    assert line == "MLflow: recorded tr-1 as run run001"
    bad = trial(tmp_path, "tr-2", final=False)
    assert mlflow_cli.sync_quietly(tmp_path, bad, "n", "FAILED").endswith("run002")
    assert fake_mlflow.runs["run002"]["status"] == "FAILED"
    fake_mlflow.stop()
    line = mlflow_cli.sync_quietly(tmp_path, trial(tmp_path, "tr-3"), "n")
    assert line.startswith("MLflow: not recorded") and "dlnet mlflow sync" in line


# --------------------------------------------------------------------------- dlnet design


def leaderboard(out: Path):
    out.mkdir(parents=True)
    (out / "leaderboard.json").write_text(json.dumps({
        "task": "classification", "metric": "accuracy",
        "top_k": [{"rank": 1, "name": "top1_cnn", "roles": ["top1", "most-stable"], "params": 72954, "epochs": 30,
                   "val_mean": 0.61, "val_std": 0.006, "test": {"accuracy": 0.62, "score": 0.62}},
                  {"rank": 2, "name": "top2_mlp", "val_mean": 0.5, "test": {}}]}))  # fmt: skip


def test_a_design_is_recorded_as_a_parent_run_and_one_child_per_top_k(tmp_path, fake_mlflow):
    out = tmp_path / "runs" / "d1"
    leaderboard(out)
    assert mlflow_cli.record_design(out, tmp_path) is None  # MLflow not set
    setup(tmp_path, fake_mlflow, experiment="phd")
    rec = mlflow_cli.record_design(out, tmp_path)
    assert rec["parent"] == "run001" and rec["children"] == ["run002", "run003"]
    assert rec["url"] == f"{fake_mlflow.url}/#/experiments/1/runs/run001"
    parent, child = fake_mlflow.runs["run001"], fake_mlflow.runs["run002"]
    assert parent["status"] == "FINISHED" and parent["params"] == {
        "task": "classification",
        "metric": "accuracy",
    }
    assert parent["tags"]["dlnet.kind"] == "design" and parent["name"] == "design d1"
    assert (
        child["tags"]["mlflow.parentRunId"] == "run001"
        and child["tags"]["dlnet.package"] == "top1_cnn"
    )
    assert child["params"] == {
        "rank": "1",
        "epochs": "30",
        "params": "72954",
        "roles": "top1,most-stable",
    }
    assert fake_mlflow.metric("run002", "val_mean") == [(0, 0.61)] and fake_mlflow.metric("run002", "test_accuracy") == [(0, 0.62)]  # fmt: skip
    assert fake_mlflow.runs["run003"]["params"] == {"rank": "2"} and child["status"] == "FINISHED"


def test_a_design_that_cannot_be_recorded_is_one_warning(
    tmp_path, fake_mlflow, capsys, monkeypatch
):
    out = tmp_path / "d"
    leaderboard(out)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake_mlflow.url)
    monkeypatch.setattr(mlflow_log, "git_sha", lambda folder: None)
    assert mlflow_cli.record_design(out, tmp_path)["parent"] == "run001"
    assert "mlflow.source.git.commit" not in fake_mlflow.runs["run001"]["tags"]
    fake_mlflow.stop()
    assert mlflow_cli.record_design(out, tmp_path) is None
    assert mlflow_cli.record_design(tmp_path / "no-such-design", tmp_path) is None
    assert capsys.readouterr().err.count("the design was not recorded on MLflow") == 2


def test_record_design_reads_the_workspace_of_the_environment(tmp_path, fake_mlflow, monkeypatch):
    out = tmp_path / "d"
    leaderboard(out)
    setup(tmp_path, fake_mlflow)
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path))
    assert mlflow_cli.record_design(out)["parent"] == "run001"


# --------------------------------------------------------------------------- jobs, MCP, a real trial


def test_jobs_get_the_workspace_settings_and_an_explicit_variable_wins(
    tmp_path, fake_mlflow, monkeypatch
):
    import sys

    wsp = service.Workspace(tmp_path)
    setup(tmp_path, fake_mlflow, experiment="from-file", token="tk")
    jobs = service.Jobs(wsp, 1)
    code = "import os, json; print(json.dumps({k: v for k, v in os.environ.items() if k.startswith('MLFLOW_')}))"
    try:
        j = jobs.submit("cli", [sys.executable, "-c", code])
        _wait_job(jobs, j)
        got = json.loads(jobs.log_path(j).read_text().strip().splitlines()[-1])
        assert got == {"MLFLOW_TRACKING_URI": fake_mlflow.url, "MLFLOW_EXPERIMENT_NAME": "from-file",
                       "MLFLOW_TRACKING_TOKEN": "tk"}  # fmt: skip
        monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "explicit")
        j = jobs.submit("cli", [sys.executable, "-c", code])
        _wait_job(jobs, j)
        assert (
            json.loads(jobs.log_path(j).read_text().strip().splitlines()[-1])[
                "MLFLOW_EXPERIMENT_NAME"
            ]
            == "explicit"
        )
    finally:
        jobs.shutdown()


def _wait_job(jobs, j, timeout=60):
    import time

    end = time.time() + timeout
    while time.time() < end:
        if j.status in service.FINAL:
            return
        time.sleep(0.05)
    raise AssertionError("job did not end")


def test_the_mcp_tool_reports_and_syncs(tmp_path, fake_mlflow):
    schema = {t["name"]: t for t in mcp_schema.TOOLS}["dlnet_mlflow"]
    assert schema["inputSchema"]["properties"]["action"]["enum"] == ["status", "sync"]
    svc = mcp_tools.Service(tmp_path)
    try:
        assert svc.call("dlnet_mlflow", {})["enabled"] is False
        setup(tmp_path, fake_mlflow)
        trial(tmp_path, "tr-1")
        assert svc.call("dlnet_mlflow", {"action": "status"})["reachable"] is True
        out = svc.call("dlnet_mlflow", {"action": "sync", "trials": ["tr-1"]})
        assert out["synced"][0]["run_id"] == "run001"
        fake_mlflow.stop()
        with pytest.raises(ServiceError) as e:
            svc.call("dlnet_mlflow", {"action": "sync"})
        assert e.value.error_id == "E-MLFLOW-UNREACHABLE"
    finally:
        svc.close()


@pytest.fixture
def lab(ws):
    root, pkg = ws
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 2)
    yield root, pkg, wsp, jobs
    jobs.shutdown()
    (root / "mlflow.json").unlink(missing_ok=True)


def test_a_real_trial_is_recorded_on_the_server_with_a_link_and_survives_a_dead_server(
    lab, fake_mlflow, capfd
):
    root, pkg, wsp, jobs = lab
    setup(root, fake_mlflow, experiment="e2e")
    t = trials.Trials(wsp, jobs)
    g = t.start(pkg, "data/t.csv", {**HP, "epochs": 3}, title="recorded")
    done = _wait(t, g["id"])
    assert done["status"] == "succeeded"
    run = fake_mlflow.runs["run001"]
    assert run["status"] == "FINISHED" and run["tags"]["dlnet.trial_id"] == g["id"]
    assert run["tags"]["dlnet.package"] == pkg.rsplit("/", 1)[1]
    assert [s for s, _ in fake_mlflow.metric("run001", "val")] == [1, 2, 3]
    assert fake_mlflow.metric("run001", "val_score") and fake_mlflow.metric("run001", "test_score")
    assert run["params"]  # the package's config.yaml
    names = sorted(k.rsplit("/", 1)[1] for k in fake_mlflow.artifacts)
    assert names == ["config.yaml", "metrics.jsonl"] or names == [
        "config.yaml",
        "metrics.jsonl",
        "report.md",
    ]
    assert done["mlflow_url"] == f"{fake_mlflow.url}/#/experiments/1/runs/run001"
    fake_mlflow.stop()  # the server goes away: the next training finishes anyway
    g2 = t.start(pkg, "data/t.csv", {**HP, "epochs": 2}, title="dead server")
    assert _wait(t, g2["id"])["status"] == "succeeded"
    assert (
        "MLflow tracking is off for this run"
        in jobs.log_path(jobs.jobs[t.get(g2["id"])["job_id"]]).read_text()
    )
    assert t.get(g2["id"])["mlflow_url"] is None
    capfd.readouterr()


def test_sync_completes_a_trial_trained_while_the_server_was_down(lab, fake_mlflow):
    root, pkg, wsp, jobs = lab
    t = trials.Trials(wsp, jobs)
    g = t.start(pkg, "data/t.csv", {**HP, "epochs": 2}, title="before mlflow")  # MLflow not set yet
    assert _wait(t, g["id"])["status"] == "succeeded"
    setup(root, fake_mlflow)
    out = mlflow_cli.sync(root, [g["id"]])
    rid = out["synced"][0]["run_id"]
    assert fake_mlflow.runs[rid]["status"] == "FINISHED" and [
        s for s, _ in fake_mlflow.metric(rid, "val")
    ] == [1, 2]
    assert t.get(g["id"])["mlflow_url"] == out["synced"][0]["url"]


def test_an_old_package_gets_the_current_core_and_mlflow_log(lab):
    from dlnet import manifest

    root, pkg, wsp, jobs = lab
    p = root / pkg
    saved = {n: (p / n).read_bytes() for n in ("core.py", "mlflow_log.py")}
    try:
        (p / "core.py").write_text("# a core.py from before MLflow tracking\nDLNET_TRACK = 1\n")
        (p / "mlflow_log.py").unlink()
        manifest.seal(p)
        t = trials.Trials(wsp, jobs)
        g = t.start(pkg, "data/t.csv", {**HP, "epochs": 1})
        copy = t.path(g["id"]) / "package"
        assert "mlflow_log" in (copy / "core.py").read_text() and (copy / "mlflow_log.py").exists()
        assert _wait(t, g["id"])["status"] == "succeeded"
        (p / "core.py").write_bytes(saved["core.py"])  # exported by 2.10 or 2.11 (BUG-042)
        (p / "mlflow_log.py").write_text("# records nothing on a real server\n")
        manifest.seal(p)
        g = t.start(pkg, "data/t.csv", {**HP, "epochs": 1})
        copy = t.path(g["id"]) / "package"
        assert (copy / "mlflow_log.py").read_bytes() == saved["mlflow_log.py"]
        assert (copy / "core.py").read_bytes() == saved["core.py"]
        assert _wait(t, g["id"])["status"] == "succeeded"
    finally:
        for n, b in saved.items():
            (p / n).write_bytes(b)
        manifest.seal(p)


def test_a_colab_trial_is_recorded_from_this_side_afterwards(lab, fake, fake_mlflow):
    root, pkg, wsp, jobs = lab
    _login(fake)
    setup(root, fake_mlflow)
    t = trials.Trials(wsp, jobs, colab.ColabService(root))
    g = t.start(pkg, "data/t.csv", {**HP, "epochs": 1}, "colab")
    done = _wait(t, g["id"], 300)
    assert done["status"] == "succeeded"
    run = fake_mlflow.runs[
        "run001"
    ]  # one run: the remote machine could not reach the server itself
    assert run["status"] == "FINISHED" and run["tags"]["dlnet.trial_id"] == g["id"]
    assert fake_mlflow.metric("run001", "val_score")
    log = jobs.log_path(jobs.jobs[done["job_id"]]).read_text()
    assert f"[colab] MLflow: recorded {g['id']} as run run001" in log


def test_dlnet_design_records_itself_and_exports_mlflow_log_with_every_package(
    tabular_csv, tmp_path, fake_mlflow, monkeypatch, capsys
):
    from test_cli_flows import FAST

    monkeypatch.setenv("MLFLOW_TRACKING_URI", fake_mlflow.url)
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "designs")
    out = tmp_path / "d"
    assert (
        cli.main(["design", "--data", str(tabular_csv), "--target", "y", "--out", str(out), *FAST])
        == 0
    )
    assert "[mlflow] recorded the design" in capsys.readouterr().err
    assert fake_mlflow.experiments == {"designs": "1"}
    parent = fake_mlflow.runs["run001"]
    board = json.loads((out / "leaderboard.json").read_text())
    assert parent["tags"]["dlnet.kind"] == "design" and len(fake_mlflow.runs) == 1 + len(
        board["top_k"]
    )
    assert all(
        r["tags"]["mlflow.parentRunId"] == "run001"
        for k, r in fake_mlflow.runs.items()
        if k != "run001"
    )
    pkg = next(d for d in out.iterdir() if (d / "train.py").exists())
    assert (pkg / "mlflow_log.py").read_bytes() == Path(mlflow_log.__file__).read_bytes()
