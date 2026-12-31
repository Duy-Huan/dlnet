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
FORWARDED = "forwarded"  # `CliError(..., error_id=e.error_id)`: the id the caught error names


def _raise_sites(name: str):
    """(file, line, error_id keyword or None) of every `name(...)` call in the package. An id taken
    over from a caught error is FORWARDED: `test_every_service_error_site_names_an_id` covers it."""
    for f in sorted(PKG.rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(n, ast.Call) and getattr(n.func, "id", None) == name:
                kw = {k.arg: k.value for k in n.keywords}
                v = kw.get("error_id")
                eid = v.value if isinstance(v, ast.Constant) else None
                if isinstance(v, ast.Attribute) and v.attr == "error_id":
                    eid = FORWARDED
                yield f.name, n.lineno, eid


def test_every_catalog_entry_has_a_cause_and_a_next_step():
    assert errors.CATALOG
    for eid, e in errors.CATALOG.items():
        assert eid.startswith("E-") and eid == eid.upper(), eid
        assert e.cause.strip() and e.next.strip(), f"{eid} has no cause or no next step"


def test_every_cli_error_site_names_a_catalogued_id():
    sites = list(_raise_sites("CliError"))
    assert len(sites) >= 15
    missing = [(f, ln) for f, ln, eid in sites if eid not in (*errors.CATALOG, FORWARDED)]
    assert not missing, f"CliError without a catalogued error_id: {missing}"


SELF_CONTAINED = {
    "core.py",
    "inference.py",
    "unfold.py",
    "array_data.py",
    "gan_data.py",
    "hsi_data.py",
    "hsi_sr_data.py",
}


def test_every_service_error_site_names_an_id():
    """ServiceError(...) and service.ServiceError(...) alike: a person always gets a next step."""
    missing = []
    for f in sorted(PKG.rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if not isinstance(n, ast.Call):
                continue
            fn = n.func
            is_service_error = "ServiceError" in (
                getattr(fn, "id", None),
                getattr(fn, "attr", None),
            )
            if is_service_error and not any(k.arg == "error_id" for k in n.keywords):
                missing.append((f.name, n.lineno))
    assert not missing, f"ServiceError without error_id: {missing}"


def test_a_bare_message_system_exit_lives_only_in_modules_that_ship_inside_packages():
    """core.py, inference.py and the data loaders are copied into every exported package and may
    not import dlnet.cli_util; the CLI turns their SystemExit(message) into E-INPUT-INVALID.
    A number is an exit code, not a message."""
    bad = []
    for f in sorted(PKG.rglob("*.py")):
        for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if (isinstance(n, ast.Call) and getattr(n.func, "id", None) == "SystemExit" and n.args
                    and not isinstance(n.args[0], ast.Call) and f.name not in SELF_CONTAINED
                    and not isinstance(getattr(n.args[0], "value", None), int)):  # fmt: skip
                bad.append((f.name, n.lineno))
    assert not bad, f"use CliError(message, error_id=...) instead of SystemExit(message): {bad}"


def test_the_cli_gives_a_next_step_to_the_messages_of_the_self_contained_modules(
    monkeypatch, capsys
):
    def loader(argv=None):
        raise SystemExit("x.npz: X (4, 8, 8) and y (3,) must have one row per sample")

    monkeypatch.setattr(cli, "_main", loader)
    with pytest.raises(CliError) as e:
        cli.main(["design", "--data", "x.npz"])
    err = capsys.readouterr().err
    assert e.value.code == 2 and "one row per sample" in err and "[E-INPUT-INVALID]" in err

    monkeypatch.setattr(cli, "_main", lambda argv=None: (_ for _ in ()).throw(SystemExit(3)))
    with pytest.raises(SystemExit) as e2:  # a numeric exit code passes through untouched
        cli.main(["design"])
    assert e2.value.code == 3


def test_service_error_ids_are_catalogued():
    known = (*errors.CATALOG, FORWARDED)  # the id of a CliError: the test above covers its site
    bad = [(f, ln, e) for f, ln, e in _raise_sites("ServiceError") if e and e not in known]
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
