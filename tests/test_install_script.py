"""scripts/test_install.py `use()` and scripts/_common.py `mcp_call` (v2.9.0 item 9): the check a CI
runner makes after installing a package, run here against `python -m dlnet` so it is tested too:
--version, selfcheck, start the server, call the MCP, check for an update, (the installer removes)."""

from __future__ import annotations

import importlib.util
import stat
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(ROOT / "scripts"))
    return mod


@pytest.fixture
def server(tmp_path):
    from dlnet import mcp_http, mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=10)
    httpd = mcp_http.make_server(svc, mcp_http.Config(port=0, token="tok", quiet=True))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/mcp"
    httpd.shutdown()
    httpd.server_close()
    svc.close()


def test_mcp_call_makes_the_handshake_and_returns_the_structured_result(server):
    common = _load("_common")
    from dlnet import __version__

    info = common.mcp_call(server, "dlnet_info", {}, token="tok")
    assert info["dlnet"] == __version__


def test_mcp_call_reports_a_refused_call(server):
    common = _load("_common")
    with pytest.raises(AssertionError, match="dlnet_read_file"):
        common.mcp_call(server, "dlnet_read_file", {"path": "../x"}, token="tok")


@pytest.mark.e2e
def test_use_starts_the_server_calls_the_mcp_and_checks_for_updates(tmp_path, monkeypatch):
    from dlnet import __version__

    wrapper = tmp_path / "dlnet"
    wrapper.write_text(f'#!/bin/sh\nexec "{sys.executable}" -m dlnet "$@"\n')
    wrapper.chmod(wrapper.stat().st_mode | stat.S_IEXEC)
    monkeypatch.chdir(tmp_path)
    install = _load("test_install")
    steps = install.use(wrapper, __version__)
    assert steps == ["--version", "selfcheck", "serve", "mcp", "update --check"]
