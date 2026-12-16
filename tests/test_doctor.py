"""`dlnet doctor` (dlnet/doctor.py): one implementation behind the CLI, the MCP tool `dlnet_doctor`
and the dashboard first-run panel. Each check is shown failing on a planted fault, and passing."""

from __future__ import annotations

import json
import socket
import ssl
import sys
import urllib.error

import pytest

from dlnet import cli, doctor, envsetup, mcp_tools, netutil, selfmanage


@pytest.fixture(autouse=True)
def _isolated(monkeypatch, tmp_path):
    """No network, no real workspace: the checks read only what each test plants."""
    monkeypatch.setenv("DLNET_WORKSPACE", str(tmp_path / "ws"))
    monkeypatch.setattr(
        selfmanage, "latest_release", lambda kind: {"version": "9.9.9", "source": "t", "assets": {}}
    )


def by_id(checks):
    return {c["id"]: c for c in checks}


def one(check_fn, **kw):
    (c,) = check_fn(**kw)
    return c


def test_every_check_has_id_name_status_detail_and_a_fix_unless_ok():
    cs = doctor.run_checks(smoke=False)
    ids = [c["id"] for c in cs]
    assert len(ids) == len(set(ids)) >= 10
    for c in cs:
        assert set(c) == {"id", "name", "status", "detail", "fix"}
        assert c["status"] in ("ok", "warn", "fail")
        assert c["status"] == "ok" or c["fix"], f"{c['id']} is {c['status']} without a fix"


def test_python_too_old_fails(monkeypatch):
    assert one(doctor.check_python)["status"] == "ok"
    monkeypatch.setattr(sys, "version_info", (3, 8, 0, "final", 0))
    c = one(doctor.check_python)
    assert c["status"] == "fail" and "3.10" in c["fix"]


def test_install_kind_unknown_warns(monkeypatch):
    mk = lambda kind: lambda via=None: selfmanage.Install(kind, "/p", "t", False)
    monkeypatch.setattr(selfmanage, "detect_install", mk("rpm"))
    c = one(doctor.check_install)
    assert c["status"] == "ok" and "rpm" in c["detail"]
    monkeypatch.setattr(selfmanage, "detect_install", mk("unknown"))
    c = one(doctor.check_install)
    assert c["status"] == "warn" and c["fix"]


def test_missing_ca_store_fails_with_the_bug_001_fix(monkeypatch):
    class Store:
        def cert_store_stats(self):
            return {"x509_ca": 5}

    monkeypatch.setattr(netutil, "tls_context", Store)
    assert one(doctor.check_ca_store)["status"] == "ok"
    bare = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)  # trusts nothing
    monkeypatch.setattr(netutil, "tls_context", lambda: bare)
    c = one(doctor.check_ca_store)
    assert c["status"] == "fail" and "SSL_CERT_FILE" in c["fix"]


def test_update_reachability_tells_a_ca_problem_from_being_offline(monkeypatch):
    c = one(doctor.check_update)
    assert c["status"] == "ok" and "9.9.9" in c["detail"]

    def cert(kind):
        raise urllib.error.URLError(
            ssl.SSLCertVerificationError("unable to get local issuer certificate")
        )

    monkeypatch.setattr(selfmanage, "latest_release", cert)
    c = one(doctor.check_update)
    assert c["status"] == "fail" and "SSL_CERT_FILE" in c["fix"]

    def offline(kind):
        raise urllib.error.URLError("Name or service not known")

    monkeypatch.setattr(selfmanage, "latest_release", offline)
    c = one(doctor.check_update)
    assert c["status"] == "warn" and "offline" in c["detail"].lower()

    def odd(kind):
        raise selfmanage.SelfManageError("no stable release")

    monkeypatch.setattr(selfmanage, "latest_release", odd)
    assert one(doctor.check_update)["status"] == "warn"


def test_offline_flag_skips_the_network_check():
    ids = [c["id"] for c in doctor.run_checks(smoke=False, offline=True)]
    assert "update" not in ids and "ca_store" in ids
    assert "update" in [c["id"] for c in doctor.run_checks(smoke=False)]


def test_missing_torch_build_fails(monkeypatch):
    monkeypatch.setattr(doctor, "_torch_version", lambda: "2.5.0")
    assert one(doctor.check_torch)["status"] == "ok"
    monkeypatch.setattr(doctor, "_torch_version", lambda: None)
    c = one(doctor.check_torch)
    assert c["status"] == "fail" and "dlnet env setup" in c["fix"]


def test_gpu_that_torch_cannot_use_warns(monkeypatch):
    sc = envsetup.scan()
    monkeypatch.setattr(envsetup, "scan", lambda: {**sc, "kind": "cuda"})
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)
    c = one(doctor.check_device)
    assert c["status"] == "warn" and "dlnet env setup" in c["fix"]
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    assert one(doctor.check_device)["status"] == "ok"
    monkeypatch.setattr(envsetup, "scan", lambda: {**sc, "kind": "cpu"})
    assert one(doctor.check_device)["status"] == "ok"


def test_unwritable_workspace_fails(monkeypatch, tmp_path):
    assert one(doctor.check_workspace)["status"] == "ok"
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setenv(
        "DLNET_WORKSPACE", str(blocker / "ws")
    )  # a folder cannot be made under a file
    c = one(doctor.check_workspace)
    assert c["status"] == "fail" and "DLNET_WORKSPACE" in c["fix"]


@pytest.mark.parametrize(("free_mb", "status"), [(50, "fail"), (900, "warn"), (50_000, "ok")])
def test_low_disk_space_is_flagged(monkeypatch, free_mb, status):
    usage = type("U", (), {"free": free_mb * 1024**2, "total": 10**12, "used": 0})
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda p: usage)
    c = one(doctor.check_disk)
    assert c["status"] == status and (status == "ok" or c["fix"])


def test_a_busy_port_warns_and_names_the_owner(monkeypatch):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen()
    busy = s.getsockname()[1]
    try:
        monkeypatch.setattr(doctor, "PORTS", {"dashboard": busy})
        monkeypatch.setattr(selfmanage, "listener_pid", lambda p: 4242)
        c = one(doctor.check_ports)
        assert c["status"] == "warn" and "4242" in c["detail"] and "--port" in c["fix"]
    finally:
        s.close()
    assert one(doctor.check_ports)["status"] == "ok"  # the port is free again


def test_agent_clis_on_path(monkeypatch):
    monkeypatch.setattr(
        doctor.shutil, "which", lambda t: f"/usr/bin/{t}" if t == "claude" else None
    )
    cs = by_id(doctor.check_agents())
    assert cs["agent_claude"]["status"] == "ok" and cs["agent_codex"]["status"] == "warn"
    assert "codex" in cs["agent_codex"]["fix"]


def test_smoke_check_reports_a_failed_design(monkeypatch):
    monkeypatch.setattr(cli, "main", lambda argv: 5)
    c = doctor.check_smoke()
    assert c["id"] == "smoke" and c["status"] == "fail" and "exit 5" in c["detail"]


def test_report_is_ok_unless_a_check_failed():
    ok = {"id": "a", "name": "a", "status": "warn", "detail": "", "fix": "f"}
    bad = {**ok, "id": "b", "status": "fail"}
    assert doctor.report([ok])["ok"] is True
    r = doctor.report([ok, bad])
    assert r["ok"] is False and r["version"] and json.dumps(r)


def test_cli_doctor_json_and_exit_code(capsys, monkeypatch):
    monkeypatch.setattr(doctor, "_torch_version", lambda: None)
    rc = cli.main(["doctor", "--json", "--no-smoke", "--offline"])
    d = json.loads(capsys.readouterr().out)
    assert rc == 1 and d["ok"] is False
    assert by_id(d["checks"])["torch"]["status"] == "fail"
    assert "update" not in by_id(d["checks"])


def test_mcp_tool_returns_the_same_report(tmp_path, monkeypatch):
    marker = {"id": "x", "name": "x", "status": "ok", "detail": "d", "fix": ""}
    monkeypatch.setattr(doctor, "run_checks", lambda smoke=False, offline=False: [marker])
    svc = mcp_tools.Service(tmp_path / "w")
    try:
        r = svc.call("dlnet_doctor", {})
    finally:
        svc.close()
    assert r["ok"] is True and r["checks"] == [marker]


def test_dashboard_endpoint_serves_the_same_report(tmp_path, monkeypatch):
    from dlnet import ui_routes

    seen = {}

    def fake(smoke=False, offline=False):
        seen.update(smoke=smoke, offline=offline)
        return [{"id": "x", "name": "x", "status": "warn", "detail": "d", "fix": "do it"}]

    monkeypatch.setattr(doctor, "run_checks", fake)
    r = ui_routes._dispatch_api(None, "GET", "/api/doctor", {"offline": "1"}, {})
    assert (
        r["ok"] is True
        and r["checks"][0]["fix"] == "do it"
        and seen == {"smoke": False, "offline": True}
    )
    ui_routes._dispatch_api(None, "GET", "/api/doctor", {}, {})
    assert seen["offline"] is False
