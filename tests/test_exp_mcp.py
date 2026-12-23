"""`dlnet_experiment` and the rule "decide by the caller, not by the server's environment".

Every tool that can write to a project is exercised over HTTP (a real server, a bearer token: the
caller has no permission level) and over stdio (the level comes from the chat turn's environment).
The server process itself carries no agent variable in HTTP; some tests give it `full` on purpose
to show that its environment does not decide.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import pytest
from exp_gate_fixtures import TIE, git, make_exp, make_project
from test_mcp_http import TOKEN, Client

from dlnet import exp, exp_service, mcp_http, mcp_server, mcp_stdio, mcp_tools
from dlnet.exp.cli import ACTIONS
from dlnet.gitops import guard
from dlnet.gitops import project as gproject


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))
    for name in (guard.AGENT_ENV, guard.LEVEL_ENV):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def gp(tmp_path) -> Path:
    root = make_project(tmp_path)
    gproject.open_project(root)
    return root


class Http:
    """A tool call over a real HTTP server."""

    name = "http"

    def __init__(self, svc):
        cfg = mcp_http.Config(port=0, token=TOKEN, quiet=True)
        self.httpd = mcp_http.make_server(svc, cfg)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.client = Client(self.httpd)
        self.client.initialize()

    def call(self, name, args=None):
        res, body = self.client.call(name, args)
        return res["isError"], body

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class Stdio:
    """A tool call over the stdio transport (pipes), as the agent's client would make it."""

    name = "stdio"

    def __init__(self, svc):
        r_in, w_in = os.pipe()
        r_out, w_out = os.pipe()
        self.w = os.fdopen(w_in, "w", encoding="utf-8")
        self.r = os.fdopen(r_out, "r", encoding="utf-8")
        inp, out = os.fdopen(r_in, "r", encoding="utf-8"), os.fdopen(w_out, "w", encoding="utf-8")
        self.thread = threading.Thread(
            target=lambda: (mcp_stdio.serve(mcp_server.Protocol(svc, via="stdio"), inp, out),
                            out.close()),
            daemon=True,
        )  # fmt: skip
        self.thread.start()
        self.n = 0

    def call(self, name, args=None):
        self.n += 1
        msg = {"jsonrpc": "2.0", "id": self.n, "method": "tools/call",
               "params": {"name": name, "arguments": args or {}}}  # fmt: skip
        self.w.write(json.dumps(msg) + "\n")
        self.w.flush()
        res = json.loads(self.r.readline())["result"]
        text = res["content"][0]["text"]
        return res["isError"], (text if res["isError"] else json.loads(text))

    def close(self):
        self.w.close()
        self.thread.join(timeout=20)


@pytest.fixture(params=[Http, Stdio], ids=["http", "stdio"])
def wire(request, tmp_path):
    svc = mcp_tools.Service(tmp_path / "ws", default_wait=120)
    conn = request.param(svc)
    yield conn, svc
    conn.close()
    svc.close()


def _main_tip(root):
    return git(root, "rev-parse", "main")


def test_the_tool_is_declared_with_destructive_hint_and_every_action():
    tool = next(t for t in mcp_tools.TOOLS if t["name"] == "dlnet_experiment")
    assert tool["annotations"]["destructiveHint"] is True
    assert set(tool["inputSchema"]["properties"]["action"]["enum"]) == set(ACTIONS)


def test_list_start_status_update_work_for_any_caller(wire, gp):
    conn, _ = wire
    err, out = conn.call("dlnet_experiment", {"action": "start", "hypothesis": "wider is better"})
    assert not err and out["id"] == "E002" and Path(out["abs_path"]).is_dir()
    err, out = conn.call("dlnet_experiment", {"action": "list"})
    row = out["experiments"][0]
    assert not err and row["id"] == "E002" and row["provisional"]["kind"] == "no_runs"
    assert "merge" in row["merge_ready"] or "validate" in row["merge_ready"]
    err, out = conn.call("dlnet_experiment", {"action": "status", "id": "E002"})
    assert not err and out["provisional"]["text"].startswith("no runs yet")
    err, out = conn.call("dlnet_experiment", {"action": "update", "id": "E002"})
    assert not err and out["ok"] is True
    err, text = conn.call("dlnet_experiment", {"action": "status"})
    assert err and "needs `id`" in text
    err, text = conn.call("dlnet_experiment", {"action": "list", "project": "/nowhere"})
    assert err and "not a registered project" in text


def test_merge_over_the_wire_is_refused_then_allowed_by_the_user_once(wire, gp, monkeypatch):
    conn, svc = wire
    if conn.name == "http":  # the server process's own environment must not decide
        monkeypatch.setenv(guard.LEVEL_ENV, "full")
    exp_id, _ = make_exp(gp)
    tip = _main_tip(gp)
    args = {"action": "merge", "id": exp_id}
    err, text = conn.call("dlnet_experiment", args)
    assert err and "cannot merge an experiment" in text and "dashboard" in text
    assert _main_tip(gp) == tip
    waiting = exp_service.pending(gp, svc.ws.root)
    assert [w["action"] for w in waiting] == ["merge"]
    err, _again = conn.call("dlnet_experiment", args)  # asking again is the same request
    assert err and len(exp_service.pending(gp, svc.ws.root)) == 1
    # a different call (accept tie) is not what the user allowed
    exp_service.decide(svc.ws.root, waiting[0]["id"], True)
    err, text = conn.call("dlnet_experiment", {**args, "accept": ["tie"], "reason": "x"})
    assert err and _main_tip(gp) == tip
    err, out = conn.call("dlnet_experiment", args)  # the allowed call goes through
    assert not err and out["report"]["merged"] is True, out
    assert _main_tip(gp) != tip
    assert [w["args"]["accept"] for w in exp_service.pending(gp, svc.ws.root)] == [["tie"]]
    err, text = conn.call("dlnet_experiment", args)  # an approval is used once
    assert err


def test_a_denied_request_stays_denied_and_close_works_the_same_way(wire, gp):
    conn, svc = wire
    exp_id, _ = make_exp(gp, "worse idea")
    err, text = conn.call("dlnet_experiment", {"action": "close", "id": exp_id, "reason": "no"})
    assert err and "cannot close an experiment" in text
    (item,) = exp_service.pending(gp, svc.ws.root)
    exp_service.decide(svc.ws.root, item["id"], False)
    assert exp.get(gp, exp_id)["state"] == "active"
    err, text = conn.call("dlnet_experiment", {"action": "close", "id": exp_id, "reason": "no"})
    assert err
    (item,) = exp_service.pending(gp, svc.ws.root)
    exp_service.decide(svc.ws.root, item["id"], True)
    err, out = conn.call("dlnet_experiment", {"action": "close", "id": exp_id, "reason": "no"})
    assert not err and out["state"] == "rejected"
    assert exp.get(gp, exp_id)["state"] == "rejected"


def test_validate_over_the_wire_reports_the_steps_and_changes_nothing(wire, gp):
    conn, _ = wire
    exp_id, _wt = make_exp(gp, values=TIE)
    tip = _main_tip(gp)
    err, out = conn.call("dlnet_experiment", {"action": "validate", "id": exp_id})
    assert not err or out["report"]  # a failing gate is a job that failed, with its report
    report = out["report"]
    assert report["ok"] is False and next(s["name"] for s in report["steps"]) == "tree"
    assert report["needs"][0]["accept"] == "tie"
    assert _main_tip(gp) == tip


def test_stdio_with_level_full_merges_and_other_levels_do_not(gp, tmp_path, monkeypatch):
    exp_id, _ = make_exp(gp)
    tip = _main_tip(gp)
    svc = mcp_tools.Service(tmp_path / "ws", default_wait=120)
    conn = Stdio(svc)
    try:
        for level in ("", "ask", "approve_safe", "accept_edits"):
            monkeypatch.setenv(guard.LEVEL_ENV, level)
            err, text = conn.call("dlnet_experiment", {"action": "merge", "id": exp_id})
            assert err and "E-CONFIRM" in text or "dashboard" in text
        assert _main_tip(gp) == tip
        monkeypatch.setenv(guard.LEVEL_ENV, "full")
        err, out = conn.call("dlnet_experiment", {"action": "merge", "id": exp_id})
        assert not err and out["report"]["merged"] is True, out
    finally:
        conn.close()
        svc.close()


def test_the_dashboard_style_call_without_a_caller_is_a_person(gp, tmp_path):
    """`Service.call` without a caller (the dashboard's /api/tool route, tests) is not an agent."""
    exp_id, _ = make_exp(gp, "idea")
    svc = mcp_tools.Service(tmp_path / "ws", default_wait=120)
    try:
        out = svc.call("dlnet_experiment", {"action": "close", "id": exp_id, "reason": "mine"})
        assert out["state"] == "rejected"
    finally:
        svc.close()


# ---------------------------------------------------------------- the other writers of a project


@pytest.mark.parametrize("transport", [Http, Stdio], ids=["http", "stdio"])
def test_write_file_into_a_protected_project_is_refused_for_an_agent_only(transport, gp):
    """A workspace that is a project folder on main: the file would land in the checkout."""
    git(gp, "checkout", "-q", "main")
    svc = mcp_tools.Service(gp, default_wait=30)
    conn = transport(svc)
    try:
        err, text = conn.call("dlnet_write_file", {"path": "notes.txt", "text": "x"})
        assert err and "protect_main" in text
        assert not (gp / "notes.txt").exists()
        git(gp, "checkout", "-q", "dev")  # not on the protected branch: allowed
        err, _out = conn.call("dlnet_write_file", {"path": "notes.txt", "text": "x"})
        assert not err and (gp / "notes.txt").exists()
        git(gp, "checkout", "-q", "main")
        with guard.acting_as(None):  # a person is not refused
            exp_service.check_file_write(gp / "more.txt")
    finally:
        conn.close()
        svc.close()


def test_a_file_outside_every_project_is_not_checked(tmp_path):
    with guard.acting_as(""):
        exp_service.check_file_write(tmp_path / "free" / "data.csv")


def test_every_gitops_writer_decides_by_the_caller(gp):
    """commit, pull, push, tag, project config: refused inside `acting_as` an agent on main, with
    an environment that has no agent variable at all."""
    from dlnet.gitops import commit as gcommit
    from dlnet.gitops import versions
    from dlnet.gitops.repo import GitError

    git(gp, "checkout", "-q", "main")
    (gp / "z.txt").write_text("z")
    with guard.acting_as(""):
        for call in (
            lambda: gcommit.commit(gp, "msg", all_files=True),
            lambda: gcommit.pull(gp),
            lambda: gcommit.push(gp, branch="main"),
            lambda: versions.create_version(gp, "v0.0.1"),
            lambda: gproject.update_config(gp, {"protect_main": False}),
        ):
            with pytest.raises(GitError, match="agent cannot|protect_main"):
                call()
    assert guard.in_agent_session() is False
    gcommit.commit(gp, "a person commits", all_files=True)
