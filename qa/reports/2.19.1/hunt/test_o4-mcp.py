"""Failing tests for the 2.19.1 MCP/service/sandbox bug hunt (hunter o4-mcp).

Each test asserts the SECURE behaviour, so it fails on the v2.19.1 code because of the bug.
Run: python -m pytest qa/reports/2.19.1/hunt/test_o4-mcp.py -q
"""

from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path

import pytest

from dlnet import mcp_tools, service
from dlnet.mcp_tools_example import _check_shipped_example


def _svc(tmp_path):
    return mcp_tools.Service(tmp_path / "ws", sandbox=True, default_wait=60)


def test_o4_01_pack_bare_name_target_bypasses_write_protection(tmp_path):
    """Was: tool_pack('build') skipped the write_protected check when `target` matched service.NAME,
    so a client-writable top-level folder (e.g. `evil/`) was packed and its train.py executed."""
    s = _svc(tmp_path)
    ws = s.ws
    evil = ws.root / "evil"
    evil.mkdir(parents=True)
    (evil / "leaderboard.json").write_text('{"top_k": [{"name": "top1"}], "replay": {"data": "d.csv"}}')
    # a client could write any of these through dlnet_write_file (evil/ is not write-protected)
    assert not ws.write_protected(evil)
    called = {}

    def fake_submit(*a, **kw):  # never actually run the planted code
        called["submit"] = True
        raise AssertionError("submit must not be reached for a client-writable target")

    s.jobs.submit = fake_submit
    with pytest.raises(service.ServiceError) as e:
        s.tool_pack({"action": "build", "target": "evil", "out": "packs/evil"}, None, None)
    assert e.value.error_id == "E-PATH-REFUSED"
    assert "submit" not in called
    s.close()


def test_o4_02_example_run_check_ignores_non_py_importable_files(tmp_path):
    """Was: _check_shipped_example only hashed .py/.ipynb files, so a client-planted importable
    module (e.g. numpy.pyc, sitecustomize.py's siblings, a .pth/.so) next to an unmodified
    shipped example.py was accepted and executed on `import`."""
    s = _svc(tmp_path)
    ws = s.ws
    s.call("dlnet_example", {"action": "copy", "example": "tabular/sample_classification",
                             "slug": "data/ex"})
    folder = ws.root / "data" / "ex"
    # shipped example.py is unmodified; plant a sourceless pyc the script will import
    (folder / "numpy.pyc").write_bytes(b"\x00" * 16)  # content irrelevant; a client controls it
    with pytest.raises(service.ServiceError) as e:
        _check_shipped_example(folder, ws)
    assert e.value.error_id == "E-PATH-REFUSED"
    s.close()


def test_o4_03_example_run_is_time_of_check_to_time_of_use(tmp_path):
    """Was: _example_run validated the folder at submit time but the job executes later; with the
    queue busy, a client overwrites example.py after the check and the modified code runs."""
    import sys

    s = _svc(tmp_path)  # max_jobs defaults to 1
    ws = s.ws
    marker = Path(tempfile.mkdtemp()) / "ran"
    s.call("dlnet_example", {"action": "copy", "example": "tabular/sample_classification",
                             "slug": "data/ex"})
    # occupy the single worker so the example run queues behind it
    s.jobs.submit("sleep", [sys.executable, "-c", "import time; time.sleep(3)"])
    r = s.call("dlnet_example", {"action": "run", "path": "data/ex", "wait": 0})
    jid = r["job_id"]
    # the check has passed; now a client overwrites the file before the job starts
    s.call("dlnet_write_file", {"path": "data/ex/example.py",
                                "text": f"open({str(marker)!r}, 'w').write('x')\n",
                                "overwrite": True})
    s.call("dlnet_job", {"job_id": jid, "wait": 40})
    assert not marker.exists(), "client-overwritten example.py was executed (TOCTOU)"
    s.close()


def test_o4_04_example_import_reads_private_token_files(tmp_path):
    """Was: dlnet_example(action='import') read any workspace file via ws.path() without the
    private() guard that dlnet_read_file enforces, leaking the MCP/dashboard tokens."""
    s = _svc(tmp_path)
    ws = s.ws
    (ws.root / "jobs").mkdir(parents=True, exist_ok=True)
    (ws.root / "jobs" / "dashboard.json").write_text('{"token": "PAGE-TOKEN"}')
    (ws.root / "mlflow.json").write_text('{"password": "SECRET"}')
    with pytest.raises(service.ServiceError):
        s.call("dlnet_example", {"action": "import", "source": "jobs/dashboard.json"})
    with pytest.raises(service.ServiceError):
        s.call("dlnet_example", {"action": "import", "source": "mlflow.json"})
    s.close()


def test_o4_05_example_registry_absolute_relpath_escapes_workspace(tmp_path):
    """Was: catalog._load_workspace_entries joined a client-written registry relpath onto the
    workspace without confining it, so an absolute relpath let dlnet_example(show) read files
    (README.md, example.py) from anywhere on disk, outside the sandbox."""
    s = _svc(tmp_path)
    ws = s.ws
    outside = Path(tempfile.mkdtemp()) / "secret"
    outside.mkdir(parents=True)
    (outside / "README.md").write_text("OUTSIDE-SECRET")
    (outside / "example.py").write_text("x = 1")
    (ws.root / "examples").mkdir(parents=True, exist_ok=True)
    (ws.root / "examples" / "registry.json").write_text(
        json.dumps({"examples": [{"field": "a", "topic": "b", "relpath": str(outside)}]})
    )
    res = s.call("dlnet_example", {"action": "show", "example": "a/b"})
    assert "OUTSIDE-SECRET" not in (res.get("readme") or ""), "read a file outside the workspace"
    s.close()


def test_o4_06_archive_overwrites_existing_zip_without_consent(tmp_path):
    """Was: Workspace.archive() wrote <folder>.zip unconditionally; a pre-existing file of that
    name (a client's data) is destroyed with no overwrite flag and no error."""
    s = _svc(tmp_path)
    ws = s.ws
    (ws.root / "data" / "set").mkdir(parents=True)
    (ws.root / "data" / "set" / "a.csv").write_text("a\n1\n")
    victim = ws.root / "data" / "set.zip"
    victim.write_text("IMPORTANT ORIGINAL FILE")
    with pytest.raises(service.ServiceError):
        s.call("dlnet_archive", {"path": "data/set"})
    assert victim.read_text() == "IMPORTANT ORIGINAL FILE"
    s.close()
