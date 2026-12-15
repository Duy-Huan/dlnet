"""The error catalog (dlnet/errors.py): every user-facing error has an id, a cause and a next step,
shared by the CLI, the dashboard and the MCP server. `CliError` / `ServiceError` are the seam."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from dlnet import cli, errors, mcp_server, mcp_tools, service
from dlnet.cli_util import CliError

PKG = Path(errors.__file__).parent


def _raise_sites(name: str):
    """(file, line, error_id keyword or None) of every `name(...)` call in the package."""
    for f in sorted(PKG.rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name:
                kw = {k.arg: k.value for k in n.keywords}
                v = kw.get("error_id")
                yield f.name, n.lineno, v.value if isinstance(v, ast.Constant) else None


def test_every_catalog_entry_has_a_cause_and_a_next_step():
    assert errors.CATALOG
    for eid, e in errors.CATALOG.items():
        assert eid.startswith("E-") and eid == eid.upper(), eid
        assert e.cause.strip() and e.next.strip(), f"{eid} has no cause or no next step"


def test_every_cli_error_site_names_a_catalogued_id():
    sites = list(_raise_sites("CliError"))
    assert len(sites) >= 15
    missing = [(f, ln) for f, ln, eid in sites if eid not in errors.CATALOG]
    assert not missing, f"CliError without a catalogued error_id: {missing}"


def test_service_error_ids_are_catalogued():
    bad = [(f, ln, e) for f, ln, e in _raise_sites("ServiceError") if e and e not in errors.CATALOG]
    assert not bad, bad


def test_every_catalog_id_is_used_somewhere():
    text = "\n".join(
        f.read_text(encoding="utf-8") for f in PKG.rglob("*.py") if f.name != "errors.py"
    )
    unused = [eid for eid in errors.CATALOG if f'"{eid}"' not in text]
    assert not unused, f"catalog entries nobody raises: {unused}"


def test_an_unknown_id_fails_at_construction_so_typos_cannot_ship():
    with pytest.raises(KeyError):
        CliError("x", error_id="E-NOPE")
    with pytest.raises(KeyError):
        service.ServiceError("x", error_id="E-NOPE")


def test_cli_prints_the_next_step_after_the_message(capsys):
    with pytest.raises(CliError):
        cli.main(["design", "--data", "no-such-file.csv"])
    err = capsys.readouterr().err
    assert "file not found" in err and "next:" in err and "[E-DATA-MISSING]" in err


def test_a_plain_cli_error_still_prints_only_its_message(capsys):
    def boom(argv=None):
        raise CliError("plain", 2)

    cli._main, saved = boom, cli._main
    try:
        with pytest.raises(CliError):
            cli.main([])
    finally:
        cli._main = saved
    assert "next:" not in capsys.readouterr().err


def test_mcp_tool_error_carries_the_next_step(tmp_path):
    svc = mcp_tools.Service(tmp_path / "ws")
    try:
        proto = mcp_server.Protocol(svc)
        r = proto.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                          "params": {"name": "dlnet_design", "arguments": {"data": "d.csv", "budget": "soon"}}})  # fmt: skip
    finally:
        svc.close()
    res = r["result"]
    assert res["isError"]
    assert "next:" in res["content"][0]["text"] and "[E-BUDGET-BAD]" in res["content"][0]["text"]


def test_errors_describe_is_json_ready():
    d = errors.describe("E-BUDGET-BAD")
    assert set(d) == {"id", "cause", "next"} and json.dumps(d)
