"""The v2.10.0 QA support scripts: journeys (`journey.py`), the scripted MLflow server, the port
holder and the extra row operations. They run inside an installed product, so the tests exercise
their pure parts and their `--dry-run` mode (no podman, no product run).
"""

from __future__ import annotations

import importlib
import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SUPPORT = ROOT / "qa" / "matrix" / "support"


def _mod(name):
    if str(SUPPORT) not in sys.path:
        sys.path.insert(0, str(SUPPORT))
    return importlib.import_module(name)


@pytest.fixture(scope="module")
def journey():
    return _mod("journey")


# ------------------------------------------------------------------ journey.py


def test_every_journey_has_a_title_steps_and_a_plan_per_valid_entry(journey):
    for jid, j in journey.JOURNEYS.items():
        assert j.title and j.steps, jid
        for entry in journey.valid_entries(jid):
            plan = journey.plan(jid, entry)
            assert len(plan) == len(j.steps) and all(isinstance(line, str) for line in plan)
            assert plan[0].startswith("1. ")


def test_a_step_without_a_form_for_an_entry_makes_the_entry_invalid(journey):
    assert journey.valid_entries("J5") == ["mcp-stdio", "mcp-http"]  # the agent journey
    assert "mcp-stdio" not in journey.valid_entries("J2")  # git / vendor have no MCP tool
    assert set(journey.valid_entries("J1")) == {"cli", "ui", "mcp-stdio", "mcp-http"}
    with pytest.raises(ValueError, match="no step form"):
        journey.plan("J2", "mcp-stdio")
    with pytest.raises(ValueError, match="unknown journey"):
        journey.plan("J99", "cli")


def test_command_steps_build_the_cli_line_the_dashboard_would_run(journey):
    """The same `values` feed the CLI (cli_schema.argv) and the dashboard (/api/command): both
    must be accepted by the real parser, so a renamed option fails here and not in the target."""
    from dlnet import cli_schema

    seen = 0
    for jid, j in journey.JOURNEYS.items():
        for st in j.steps:
            if st.command:
                argv = cli_schema.argv(st.command, st.values)
                assert argv[0] == st.command or st.command in argv, (jid, st.name)
                seen += 1
    assert seen >= 10


def test_every_tool_step_names_a_real_mcp_tool_and_its_arguments(journey):
    from dlnet import mcp_schema

    tools = {t["name"]: t for t in mcp_schema.TOOLS}
    for jid, j in journey.JOURNEYS.items():
        for st in j.steps:
            if st.tool:
                assert st.tool in tools, (jid, st.name)
                props = tools[st.tool]["inputSchema"]["properties"]
                assert set(st.args) <= set(props), (jid, st.name, set(st.args) - set(props))


def test_dry_run_prints_the_plan_and_touches_nothing(journey, tmp_path):
    out = subprocess.run(
        [sys.executable, str(SUPPORT / "journey.py"), "J3", "ui", "--dry-run"],
        capture_output=True, text=True, cwd=tmp_path, check=False,
    )  # fmt: skip
    assert out.returncode == 0, out.stderr
    assert "JOURNEY_J3_UI DRY" in out.stdout and "SIGKILL" in out.stdout
    assert list(tmp_path.iterdir()) == []
    bad = subprocess.run(
        [sys.executable, str(SUPPORT / "journey.py"), "J2", "mcp-http", "--dry-run"],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert bad.returncode == 2 and "no step form" in bad.stderr


def test_the_agent_journey_without_a_signed_in_cli_is_not_run(journey, monkeypatch):
    monkeypatch.setattr(journey.shutil, "which", lambda name: None)
    assert journey.signed_in_agent_cli() is None
    assert journey.NOT_RUN_RC == 78


def test_ports_of_the_neighbour_journey_are_the_documented_ones(journey):
    from dlnet import ports

    assert (journey.LEAFGIT, journey.UI_PORT, journey.MCP_PORT) == (
        ports.LEGACY_MCP,
        ports.DASHBOARD,
        ports.MCP,
    )


# ------------------------------------------------------------------ fake_mlflow.py


def _get(url, body=None, headers=None):
    req = urllib.request.Request(
        url, data=None if body is None else json.dumps(body).encode(), headers=headers or {}
    )
    try:
        with urllib.request.urlopen(req, timeout=5) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")


def test_fake_mlflow_records_runs_metrics_params_and_artifacts():
    fm = _mod("fake_mlflow")
    srv = fm.Server()
    try:
        base = srv.url
        _, exp = _get(base + "/api/2.0/mlflow/experiments/create", {"name": "qa"})
        st, run = _get(
            base + "/api/2.0/mlflow/runs/create",
            {"experiment_id": exp["experiment_id"], "run_name": "t1", "tags": []},
        )
        rid = run["run"]["info"]["run_id"]
        metric = {"key": "val", "value": 0.5, "step": 1, "timestamp": 1}
        _get(
            base + "/api/2.0/mlflow/runs/log-batch",
            {
                "run_id": rid,
                "metrics": [metric],
                "params": [{"key": "lr", "value": "0.1"}],
                "tags": [],
            },
        )
        req = urllib.request.Request(
            base + "/api/2.0/mlflow-artifacts/artifacts/1/x/model.py",
            data=b"print(1)",
            method="PUT",
        )
        urllib.request.urlopen(req, timeout=5).read()
        state = _get(base + "/_qa/state")[1]
        assert st == 200 and state["runs"][rid]["params"] == {"lr": "0.1"}
        assert state["runs"][rid]["metrics"][0]["step"] == 1
        assert state["artifacts"] == ["1/x/model.py"]
        assert (
            _get(base + "/api/2.0/mlflow/runs/update", {"run_id": rid, "status": "FINISHED"})[0]
            == 200
        )
        assert (
            _get(base + "/api/2.0/mlflow/runs/update", {"run_id": "nope", "status": "x"})[0] == 404
        )
        assert _get(base + "/api/2.0/mlflow/nothing", {})[0] == 404
        assert _get(base + "/api/2.0/mlflow/experiments/get-by-name?experiment_name=zz")[0] == 404
        assert _get(base + "/api/2.0/mlflow/experiments/get-by-name?experiment_name=qa")[0] == 200
        assert _get(base + "/api/2.0/mlflow/experiments/search", {})[1]["experiments"]
    finally:
        srv.stop()
    with pytest.raises(OSError):  # stopped mid-run: the next request is refused
        urllib.request.urlopen(srv.url + "/_qa/state", timeout=2)


def test_fake_mlflow_main_serves_until_terminated(tmp_path):
    port = _free_port()
    proc = subprocess.Popen(
        [sys.executable, str(SUPPORT / "fake_mlflow.py"), "--port", str(port), "--state", str(tmp_path / "s.json")],
        stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert f"fake-mlflow {port}" in proc.stdout.readline()
        assert _get(f"http://127.0.0.1:{port}/_qa/state")[0] == 200
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    assert json.loads((tmp_path / "s.json").read_text())["runs"] == {}


def test_fake_mlflow_keeps_its_records_across_a_restart(tmp_path):
    """J9 stops the server mid-run and starts it again on the same port: the run must still be there."""
    state = str(tmp_path / "s.json")
    port = _free_port()
    argv = [sys.executable, str(SUPPORT / "fake_mlflow.py"), "--port", str(port), "--state", state]
    for round_ in (1, 2):
        proc = subprocess.Popen(argv, stdout=subprocess.PIPE, text=True)
        try:
            proc.stdout.readline()
            base = f"http://127.0.0.1:{port}"
            if round_ == 1:
                _get(base + "/api/2.0/mlflow/experiments/create", {"name": "qa"})
                _get(base + "/api/2.0/mlflow/runs/create", {"experiment_id": "1", "tags": []})
                _get(base + "/api/2.0/mlflow-artifacts/artifacts/a", None)
            else:
                got = _get(base + "/_qa/state")[1]
                assert got["experiments"] == {"qa": "1"} and "run001" in got["runs"]
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# ------------------------------------------------------------------ port_holder.py


def test_port_holder_listens_under_a_name_the_holder_message_reports():
    from dlnet import ports

    port = _free_port()
    proc = subprocess.Popen(
        [_mod("port_holder").NAME, str(SUPPORT / "port_holder.py"), str(port)],
        executable=sys.executable, stdout=subprocess.PIPE, text=True,
    )  # fmt: skip
    try:
        assert proc.stdout.readline().startswith("holding")
        assert ports.in_use(port)
        for _ in range(
            40
        ):  # more connects than any backlog: a holder that never accepted would hang here
            with socket.create_connection(("127.0.0.1", port), timeout=3):
                pass
        msg = ports.busy_message(port, "dlnet serve")
        assert msg and "in use by" in msg
        assert _mod("port_holder").NAME in msg or "pid" in msg
    finally:
        proc.terminate()
        proc.wait(timeout=10)
    time.sleep(0.1)
    assert not ports.in_use(port)


# ------------------------------------------------------------------ row_extra.py


def test_row_extra_shims_hide_only_the_named_programs(tmp_path):
    rx = _mod("row_extra")
    shim = rx.path_without(["gh"], tmp_path / "bin", path="/usr/bin:/bin")
    names = {p.name for p in (tmp_path / "bin").iterdir()}
    assert "gh" not in names and ("sh" in names or "ls" in names)
    assert str(tmp_path / "bin") == shim


def test_row_extra_fake_gh_answers_not_signed_in(tmp_path):
    rx = _mod("row_extra")
    rx.fake_gh(tmp_path / "bin", signed_in=False)
    out = subprocess.run(
        ["sh", str(tmp_path / "bin" / "gh"), "auth", "status"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 1 and "not logged" in (out.stdout + out.stderr).lower()


def test_row_extra_conflict_repo_is_in_a_merge_conflict(tmp_path):
    rx = _mod("row_extra")
    repo = tmp_path / "repo"
    rx.make_conflict(repo)
    st = subprocess.run(
        ["git", "-C", str(repo), "status", "--porcelain"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "UU" in st.stdout


def test_row_extra_shadow_nbclient_makes_the_import_fail(tmp_path):
    rx = _mod("row_extra")
    rx.shadow_missing(tmp_path / "shadow", ["nbclient", "nbformat"])
    out = subprocess.run(
        [sys.executable, "-c", "import nbclient"],
        env={"PYTHONPATH": str(tmp_path / "shadow"), "PATH": "/usr/bin"},
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert out.returncode != 0 and "ModuleNotFoundError" in out.stderr


# ------------------------------------------------------------------ journey helpers on a fake workspace


class _Ws:
    def __init__(self, ws):
        self.ws = ws
        self.call = None
        self.entry = "cli"


def test_metric_rows_count_epochs_not_the_closing_row(journey, tmp_path):
    d = tmp_path / "trials" / "tr-1"
    d.mkdir(parents=True)
    rows = [
        {"epoch": 1, "val": {"acc": 0.5}},
        {"epoch": 2, "val": {"acc": 0.75}},
        {"final": True, "val_acc": 0.75},
    ]
    (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    c = _Ws(tmp_path)
    assert journey.epochs_done(c, "tr-1") == 2 and journey.epochs_done(c, "tr-9") == 0
    score, epoch_rows = journey.final_score(c, "tr-1")
    assert score == 0.75 and len(epoch_rows) == 2
    assert (
        journey.number(0.5) == 0.5
        and journey.number({"a": "x"}) is None
        and journey.number(None) is None
    )
    assert journey.final_score(_Ws(tmp_path / "none"), "tr-1") == (None, [])


def test_leaderboard_check_reads_top_k(journey, tmp_path):
    run = tmp_path / "runs" / "r"
    run.mkdir(parents=True)
    c = _Ws(tmp_path)
    assert journey.ws_run_exists(c, "runs/r") is False
    (run / "leaderboard.json").write_text(json.dumps({"top_k": [{"rank": 1}]}))
    assert journey.ws_run_exists(c, "runs/r") is True
    assert journey.ws_run_exists(c, "runs/r", minimum=2) is False


def test_trial_status_and_ids_follow_the_trial_folders(journey, tmp_path):
    d = tmp_path / "trials" / "tr-1"
    d.mkdir(parents=True)
    c = _Ws(tmp_path)
    assert journey.trial_ids(c) == ["tr-1"] and journey.trial_status(c, "tr-1") == "missing"
    (d / "trial.json").write_text(json.dumps({"status": "succeeded"}))
    assert journey.trial_status(c, "tr-1") == "succeeded"
    assert journey.wait_trial(c, "tr-1", seconds=2) == "succeeded"
    assert journey.wait_trial(c, "tr-9", seconds=0.1) == "timeout"
