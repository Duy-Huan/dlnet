"""Graceful degradation (v2.9.0 item 6): an unreachable network, a missing agent CLI, a missing GPU
or a failing optional piece never stops the core (design, export, MCP); it is reported, not raised."""

from __future__ import annotations

import json
import urllib.error

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")

from mcp_fixtures import svc  # noqa: F401  (fixture used by name)

from dlnet import cli
from dlnet.cli_util import CliError


@pytest.fixture
def table(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 4))
    df = pd.DataFrame(X, columns=list("abcd"))
    df["y"] = (X[:, 0] > 0).astype(int)
    df.to_csv(tmp_path / "t.csv", index=False)
    return tmp_path / "t.csv"


def _design(table, out, *extra):
    return cli.main(["design", "--data", str(table), "--target", "y", "--budget", "20ep",
                     "--topk", "1", "--zoo", "1", "--per-family", "1", "--evolve", "0",
                     "--no-proxies", "--threads", "1", "--out", str(out), *extra])  # fmt: skip


def _finished(out):
    board = json.loads((out / "leaderboard.json").read_text())
    assert board["top_k"] and (out / "leaderboard.md").exists()


def test_design_finishes_when_the_advisor_cli_is_not_installed(table, tmp_path, capsys):
    out = tmp_path / "o"
    assert _design(table, out, "--advisor", "claude") == 0  # no `claude` on this machine
    _finished(out)
    assert "[advisor] skipped" in capsys.readouterr().err


def test_design_finishes_when_the_advisor_cli_fails(table, tmp_path, capsys, fake_bins):
    fake_bins.script("claude", stderr="quota exceeded", code=1)
    out = tmp_path / "o"
    assert _design(table, out, "--advisor", "claude") == 0
    _finished(out)
    assert fake_bins.calls("claude") and "[advisor] skipped" in capsys.readouterr().err


def test_design_finishes_when_the_advisor_answers_nonsense(table, tmp_path, fake_bins, capsys):
    fake_bins.script("claude", stdout="I cannot help with that")
    out = tmp_path / "o"
    assert _design(table, out, "--advisor", "claude") == 0
    _finished(out)


def test_design_finishes_when_the_notebook_cannot_be_written(table, tmp_path, monkeypatch, capsys):
    from dlnet import notebook

    def broken(*a, **k):
        raise ImportError("No module named 'matplotlib'")

    monkeypatch.setattr(notebook, "write", broken)
    out = tmp_path / "o"
    assert _design(table, out) == 0
    _finished(out)
    assert not (out / "baselines.ipynb").exists()
    assert "[notebook] not written" in capsys.readouterr().err


def test_a_missing_gpu_is_a_clear_refusal_for_cuda_and_not_one_for_auto(
    table, tmp_path, monkeypatch, capsys
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(CliError, match="no CUDA GPU"):
        _design(table, tmp_path / "bad", "--device", "cuda")
    assert not (tmp_path / "bad").exists()  # refused before anything was written
    out = tmp_path / "auto"
    assert _design(table, out, "--device", "auto") == 0  # falls back to the CPU
    _finished(out)


def test_update_check_without_a_network_reports_and_does_not_crash(monkeypatch, capsys):
    from dlnet import netutil

    def down(url, *a, **k):
        raise urllib.error.URLError("Network is unreachable")

    monkeypatch.setattr(netutil, "get_json", down)
    assert cli.main(["update", "--check"]) != 0
    err = capsys.readouterr().err
    assert "Network is unreachable" in err and "Traceback" not in err


def test_the_mcp_service_keeps_working_after_a_download_that_cannot_resolve(
    tmp_path,
    monkeypatch,
    svc,  # noqa: F811
):
    from dlnet import mcp_tools, mcp_tools_files

    s = mcp_tools.Service(tmp_path / "fetching", allow_fetch=True)

    def no_dns(host, port):
        raise OSError("Temporary failure in name resolution")

    monkeypatch.setattr(mcp_tools_files.socket, "getaddrinfo", no_dns)
    with pytest.raises(mcp_tools.ServiceError, match="cannot resolve"):
        s.tool_fetch({"url": "https://example.org/a.npz"}, lambda *a: None, lambda: False)
    assert s.tool_info({}, lambda *a: None, lambda: False)  # the service itself is fine
    s.close()
