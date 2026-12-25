"""Tests for `dlnet example` CLI (dlnet/example_cli.py) and `dlnet_example` MCP tool
(dlnet/mcp_tools_example.py). Written test-first.
"""

from __future__ import annotations

import json
import types
from pathlib import Path

import pytest

from dlnet import cli, mcp_schema, mcp_tools
from dlnet.cli_util import CliError
from dlnet.service import ServiceError


def _run_cli(capsys, *argv):
    rc = cli.main(list(argv))
    out, err = capsys.readouterr()
    return rc, out, err


# ---------------------------------------------------------------------------- CLI


def test_cli_example_list_and_show(capsys):
    rc, out, _ = _run_cli(capsys, "example", "list")
    assert rc == 0 and "tabular/sample_classification" in out

    rc, out, _ = _run_cli(capsys, "example", "list", "--json")
    assert rc == 0
    rows = json.loads(out)
    assert any(r["id"] == "tabular/sample_classification" for r in rows)

    rc, out, _ = _run_cli(capsys, "example", "show", "tabular/sample_classification")
    assert rc == 0 and "Tabular Sample Classification" in out

    rc, out, _ = _run_cli(capsys, "example", "show", "tabular/sample_classification", "--json")
    assert rc == 0
    data = json.loads(out)
    assert data["example"]["id"] == "tabular/sample_classification"

    with pytest.raises(CliError) as e:
        cli.main(["example", "show"])
    assert e.value.error_id == "E-ARGS-INVALID"

    with pytest.raises(CliError) as e2:
        cli.main(["example", "show", "tabular/does_not_exist"])
    assert e2.value.error_id == "E-NOT-FOUND"


def test_cli_example_open_and_gitops_errors(tmp_path, capsys, monkeypatch, fake_bins):
    dest = tmp_path / "ext_project"
    rc, out, _ = _run_cli(
        capsys,
        "example",
        "open",
        "tabular/sample_classification",
        "--to",
        str(dest),
        "--json",
    )
    assert rc == 0
    info = json.loads(out)
    assert Path(info["dest"]) == dest.resolve()
    assert (dest / "AGENTS.md").is_file() and (dest / "dlnet.project.yaml").is_file()

    # Non-JSON output
    dest2 = tmp_path / "ext_project_2"
    rc2, out2, _ = _run_cli(
        capsys,
        "example",
        "open",
        "tabular/sample_classification",
        "--to",
        str(dest2),
        "--private",
    )
    assert rc2 == 0 and str(dest2.resolve()) in out2

    # Refuses existing non-empty destination
    with pytest.raises(CliError) as e_exists:
        cli.main(["example", "open", "tabular/sample_classification", "--to", str(dest)])
    assert e_exists.value.error_id == "E-EXISTS"

    # Refuses destination inside DLNet repo
    repo_sub = Path(__file__).resolve().parent.parent / "tmp_bad_open"
    with pytest.raises(CliError) as e_ref:
        cli.main(["example", "open", "tabular/sample_classification", "--to", str(repo_sub)])
    assert e_ref.value.error_id == "E-PATH-REFUSED"

    # Unknown example on open -> E-NOT-FOUND
    with pytest.raises(CliError) as e_nf:
        cli.main(["example", "open", "tabular/no_such_example", "--to", str(tmp_path / "x")])
    assert e_nf.value.error_id == "E-NOT-FOUND"

    # a failing gh (not signed in, name taken...) is reported with the E-GITOPS id, not a traceback
    fake_bins.script("gh", code=1, stderr="not logged in", args=["repo", "create"])
    dest4 = tmp_path / "ext_project_gh"
    with pytest.raises(CliError) as e_gh:
        cli.main(
            [
                "example",
                "open",
                "tabular/sample_classification",
                "--to",
                str(dest4),
                "--github",
                "create",
                "--public",
            ]
        )
    assert e_gh.value.error_id == "E-GITOPS"


def test_cli_example_data_check_and_run(tmp_path, capsys, monkeypatch):
    # data
    data_out = tmp_path / "sample_data"
    rc, out, _ = _run_cli(
        capsys, "example", "data", "tabular/sample_classification", "--to", str(data_out), "--json"
    )
    assert rc == 0 and json.loads(out)["ok"] is True

    rc_plain, out_plain, _ = _run_cli(
        capsys, "example", "data", "tabular/sample_classification", "--to", str(data_out)
    )
    assert rc_plain == 0 and "sample_tabular.csv" in out_plain

    with pytest.raises(CliError) as e_d:
        cli.main(["example", "data", "tabular/missing"])
    assert e_d.value.error_id == "E-NOT-FOUND"

    # check on opened project (passes)
    proj = tmp_path / "proj_check"
    _run_cli(capsys, "example", "open", "tabular/sample_classification", "--to", str(proj))
    rc_ok, out_ok, _ = _run_cli(capsys, "example", "check", str(proj), "--json")
    assert rc_ok == 0 and json.loads(out_ok)["ok"] is True

    rc_ok2, out_ok2, _ = _run_cli(capsys, "example", "check", str(proj))
    assert rc_ok2 == 0 and "OK" in out_ok2

    # check on broken folder (returns 1)
    bad = tmp_path / "bad_check"
    bad.mkdir()
    rc_bad, out_bad, _ = _run_cli(capsys, "example", "check", str(bad))
    assert rc_bad == 1 and "FAILED" in out_bad

    # run: missing notebook extra raises E-NOTEBOOK-EXTRA
    from dlnet.notebook import runner as nb_runner
    from dlnet.notebook.sync import MissingNotebookExtra

    monkeypatch.setattr(
        nb_runner,
        "run_notebook",
        lambda *a, **k: (_ for _ in ()).throw(MissingNotebookExtra("install dlnet[notebook]")),
    )
    alone = tmp_path / "alone" / "example.ipynb"  # no example.py next to it
    alone.parent.mkdir()
    alone.write_text('{"nbformat": 4, "cells": []}', encoding="utf-8")
    with pytest.raises(CliError) as e_nb:
        cli.main(["example", "run", str(alone)])
    assert e_nb.value.error_id == "E-NOTEBOOK-EXTRA"

    # run: fake success and fake failure
    (proj / "example.ipynb").write_text('{"nbformat": 4, "cells": []}', encoding="utf-8")
    monkeypatch.setattr(
        nb_runner,
        "run_notebook",
        lambda p, **k: {
            "ok": True,
            "notebook": str(p),
            "duration_s": 0.1,
            "cells_executed": 2,
            "error": None,
        },
    )
    rc_run, out_run, _ = _run_cli(capsys, "example", "run", str(proj), "--json")
    assert rc_run == 0 and json.loads(out_run)["ok"] is True

    rc_run2, out_run2, _ = _run_cli(capsys, "example", "run", str(proj))
    assert rc_run2 == 0 and "OK" in out_run2

    monkeypatch.setattr(
        nb_runner,
        "run_notebook",
        lambda p, **k: {
            "ok": False,
            "notebook": str(p),
            "duration_s": 0.1,
            "cells_executed": 0,
            "error": "boom",
        },
    )
    rc_fail, out_fail, _ = _run_cli(capsys, "example", "run", str(proj))
    assert rc_fail == 1 and "boom" in out_fail


# ---------------------------------------------------------------------------- MCP tool


def test_mcp_dlnet_example_schema_and_all_actions(tmp_path, monkeypatch):
    names = {t["name"] for t in mcp_schema.TOOLS}
    assert "dlnet_example" in names
    assert "dlnet_example" in mcp_schema.OUTPUTS

    svc = mcp_tools.Service(workspace=tmp_path / "ws")
    try:
        # list
        listed = svc.call("dlnet_example", {"action": "list"})
        assert any(e["id"] == "tabular/sample_classification" for e in listed["examples"])

        # show
        shown = svc.call(
            "dlnet_example", {"action": "show", "example": "tabular/sample_classification"}
        )
        assert shown["example"]["id"] == "tabular/sample_classification" and shown["script"]

        with pytest.raises(ServiceError) as e_nf:
            svc.call("dlnet_example", {"action": "show", "example": "tabular/nope"})
        assert e_nf.value.error_id == "E-NOT-FOUND"

        # copy built-in into workspace
        copied = svc.call(
            "dlnet_example", {"action": "copy", "example": "tabular/sample_classification"}
        )
        assert copied["example_id"] == "tabular/sample_classification"
        ws_ex = svc.ws.root / copied["path"]
        assert (ws_ex / "example.py").is_file()

        # copy again refuses existing
        with pytest.raises(ServiceError) as e_ex:
            svc.call(
                "dlnet_example", {"action": "copy", "example": "tabular/sample_classification"}
            )
        assert e_ex.value.error_id == "E-EXISTS"

        # import (inline text and workspace file)
        imp_t = svc.call("dlnet_example", {"action": "import", "text": "x = 1;"})
        assert imp_t["kind"] == "text" and "x = 1;" in imp_t["text"]
        src_m = svc.ws.root / "data" / "demo.m"
        src_m.write_text("%% Demo\na = 2;\n", encoding="utf-8")
        imp_f = svc.call("dlnet_example", {"action": "import", "source": "data/demo.m"})
        assert imp_f["kind"] == "m" and "a = 2;" in imp_f["text"]

        # check
        chk = svc.call("dlnet_example", {"action": "check", "path": copied["path"]})
        assert chk["ok"] is True

        # register
        reg = svc.call(
            "dlnet_example",
            {"action": "register", "path": copied["path"], "field": "tabular", "topic": "my_copy"},
        )
        assert reg["registered"] is True and reg["id"] == "tabular/my_copy"
        listed2 = svc.call("dlnet_example", {"action": "list"})
        assert any(e["id"] == "tabular/my_copy" for e in listed2["examples"])

        # results (missing, then present)
        res0 = svc.call("dlnet_example", {"action": "results", "path": copied["path"]})
        assert res0["ok"] is False
        (ws_ex / "results.json").write_text(
            json.dumps({"metrics": {"accuracy": 0.9}, "sentence": "Good."}), encoding="utf-8"
        )
        res1 = svc.call("dlnet_example", {"action": "results", "path": copied["path"]})
        assert res1["ok"] is True and res1["summary"] == "Good."

        # run + status (mock jobs.submit / _wait / _result / jobs.get so no subprocess/nbclient needed)
        fake_job = {
            "job_id": "job-ex-1",
            "kind": "example",
            "title": "example run",
            "status": "succeeded",
            "ok": True,
            "out": copied["path"],
            "run_seconds": 0.2,
            "log": "",
            "log_tail": [],
            "error": None,
        }
        monkeypatch.setattr(
            svc.jobs, "submit", lambda *a, **k: types.SimpleNamespace(id="job-ex-1")
        )
        monkeypatch.setattr(svc, "_wait", lambda job, *a, **k: dict(fake_job))
        monkeypatch.setattr(svc.jobs, "get", lambda jid: types.SimpleNamespace(id=jid))
        monkeypatch.setattr(svc, "_result", lambda job, *a, **k: dict(fake_job))

        run_out = svc.call("dlnet_example", {"action": "run", "path": copied["path"], "wait": 1})
        assert run_out["job_id"] == "job-ex-1" and run_out["ok"] is True

        st_out = svc.call("dlnet_example", {"action": "status", "job_id": "job-ex-1"})
        assert st_out["job_id"] == "job-ex-1" and st_out["status"] == "succeeded"

        # Invalid/missing arguments and error paths
        with pytest.raises(ServiceError) as e_bad:
            svc.call("dlnet_example", {"action": "status"})
        assert e_bad.value.error_id == "E-ARGS-INVALID"

        with pytest.raises(ServiceError) as e_unk:
            svc.call("dlnet_example", {"action": "bogus"})
        assert e_unk.value.error_id == "E-ARGS-INVALID"

        with pytest.raises(ServiceError) as e_copy_nf:
            svc.call("dlnet_example", {"action": "copy", "example": "tabular/nope"})
        assert e_copy_nf.value.error_id == "E-NOT-FOUND"

        with pytest.raises(ServiceError) as e_imp:
            svc.call("dlnet_example", {"action": "import"})
        assert e_imp.value.error_id == "E-ARGS-INVALID"

        bad_ex = svc.ws.root / "examples" / "broken"
        bad_ex.mkdir(parents=True)
        with pytest.raises(ServiceError) as e_reg:
            svc.call("dlnet_example", {"action": "register", "path": "examples/broken"})
        assert e_reg.value.error_id == "E-ARGS-INVALID"

        # Copy with a partial packaged example (missing README.md) hits the missing-file branch
        from dlnet.notebook import catalog as nb_catalog

        partial_dir = tmp_path / "partial_pkg"
        partial_dir.mkdir()
        (partial_dir / "example.py").write_text("# %%\n", encoding="utf-8")
        monkeypatch.setattr(
            nb_catalog,
            "get_example",
            lambda eid: nb_catalog.ExampleEntry("tabular", "partial", partial_dir, "builtin", {}),
        )
        cp_part = svc.call("dlnet_example", {"action": "copy", "example": "tabular/partial"})
        assert cp_part["files"] == ["example.py"]
    finally:
        svc.close()


# ----------------------------------------------------------------------------- open --jupyter
def _open_jupyter(capsys, dest, *extra):
    return _run_cli(
        capsys,
        "example",
        "open",
        "tabular/sample_classification",
        "--to",
        str(dest),
        "--jupyter",
        *extra,
    )


def test_example_open_jupyter_starts_lab_in_the_lab_folder(tmp_path, capsys, fake_bins):
    dest = tmp_path / "lab"
    rc, out, err = _open_jupyter(capsys, dest, "--no-browser", "--port", "8899")
    assert rc == 0 and "opened" in out
    (argv,) = fake_bins.calls("jupyter")
    assert argv[0] == "lab"
    assert f"--ServerApp.root_dir={dest.resolve()}" in argv
    assert "--ip=127.0.0.1" in argv and "--port=8899" in argv and "--no-browser" in argv
    assert fake_bins.cwds("jupyter") == [str(dest.resolve())]
    assert "warning" not in err.lower()


def test_example_open_jupyter_defaults_are_loopback_and_browser(tmp_path, capsys, fake_bins):
    _open_jupyter(capsys, tmp_path / "lab")
    (argv,) = fake_bins.calls("jupyter")
    assert "--ip=127.0.0.1" in argv
    assert not any(a.startswith("--port") or a == "--no-browser" for a in argv)


def test_example_open_jupyter_non_loopback_ip_warns(tmp_path, capsys, fake_bins):
    rc, _, err = _open_jupyter(capsys, tmp_path / "lab", "--ip", "0.0.0.0")
    assert rc == 0 and "--ip=0.0.0.0" in fake_bins.calls("jupyter")[0]
    assert "warning" in err.lower() and "0.0.0.0" in err
    _open_jupyter(capsys, tmp_path / "lab2", "--ip", "localhost")
    assert "--ip=localhost" in fake_bins.calls("jupyter")[1]


def test_example_open_jupyter_exit_code_is_passed_on(tmp_path, capsys, fake_bins):
    fake_bins.script("jupyter", code=3)
    rc, _, _ = _open_jupyter(capsys, tmp_path / "lab")
    assert rc == 3


def test_example_open_jupyter_json_prints_result_first(tmp_path, capsys, fake_bins):
    rc, out, _ = _open_jupyter(capsys, tmp_path / "lab", "--json")
    assert rc == 0 and json.loads(out)["example_id"] == "tabular/sample_classification"


def test_example_open_jupyter_missing_names_the_extra(tmp_path, capsys, monkeypatch):
    import importlib.util

    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    with pytest.raises(CliError) as e:
        cli.main(
            [
                "example",
                "open",
                "tabular/sample_classification",
                "--to",
                str(tmp_path / "l"),
                "--jupyter",
            ]
        )
    assert e.value.error_id == "E-JUPYTER-MISSING"
    assert "pip install jupyterlab" in str(e.value)


def test_example_open_jupyter_falls_back_to_python_module(tmp_path, capsys, monkeypatch):
    import importlib.util
    import subprocess

    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    seen = {}

    def fake_call(cmd, cwd=None):
        seen["cmd"], seen["cwd"] = cmd, cwd
        return 0

    monkeypatch.setattr(subprocess, "call", fake_call)
    rc, _, _ = _open_jupyter(capsys, tmp_path / "lab")
    assert rc == 0 and seen["cmd"][1:3] == ["-m", "jupyterlab"]
    assert seen["cwd"] == str((tmp_path / "lab").resolve())


def test_example_open_jupyter_ctrl_c_is_clean(tmp_path, capsys, monkeypatch, fake_bins):
    import subprocess

    def boom(cmd, cwd=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess, "call", boom)
    rc, _, _ = _open_jupyter(capsys, tmp_path / "lab")
    assert rc == 130


def test_example_jupyter_flags_need_jupyter(tmp_path, capsys):
    with pytest.raises(CliError) as e:
        cli.main(
            [
                "example",
                "open",
                "tabular/sample_classification",
                "--to",
                str(tmp_path / "l"),
                "--no-browser",
            ]
        )
    assert e.value.error_id == "E-ARGS-INVALID"


def test_mcp_example_tool_has_no_open_action(tmp_path, monkeypatch):
    """A server process must not spawn an interactive server: MCP has `copy`, not `open --jupyter`."""
    from dlnet import mcp_tools
    from dlnet.mcp_tools import ServiceError

    svc = mcp_tools.Service(workspace=tmp_path / "ws")
    with pytest.raises(ServiceError) as e:
        svc.call("dlnet_example", {"action": "open", "example": "tabular/sample_classification"})
    assert e.value.error_id == "E-ARGS-INVALID"
