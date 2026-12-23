"""Dashboard Examples (`/api/examples/*`): gallery, open into a folder, run, run all, results."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
import test_ui

from dlnet import example_runall, ui_examples
from dlnet.gitops import GhError, GitError
from dlnet.service import ServiceError

ui = test_ui.ui  # the dashboard server fixture of test_ui.py
_req = test_ui._req


def _tok(srv):
    return {"X-DLNet-Token": srv.app.token}


def _open(srv, port, dest, **extra):
    return _req(
        port, "POST", "/api/examples/open",
        {"id": "tabular/sample_classification", "dest": str(dest), **extra}, _tok(srv),
    )  # fmt: skip


def _fake_example(folder: Path, code: str = "") -> None:
    """Replace the copied example.py by a tiny script (the real one trains networks)."""
    body = code or (
        "import json\n"
        "json.dump({'metrics': {'accuracy': 0.9}, 'sentence': 'ok', 'benchmark': {"
        "'metric': 'accuracy', 'n_seeds': 3, 'designed_mean': 0.9, 'designed_std': 0.01, "
        "'comparisons': [{'baseline': 'logreg', 'baseline_mean': 0.8, 'diff': 0.1, 'p_adj': 0.01, "
        "'verdict': 'better'}]}}, open('results.json', 'w'))\n"
    )
    (folder / "example.py").write_text(body, encoding="utf-8")


def test_gallery_lists_builtin_examples_with_fields(ui):
    srv, port = ui
    st, body = _req(port, "GET", "/api/examples", None, _tok(srv))
    assert st == 200
    ids = [e["id"] for e in body["builtin"]]
    assert "tabular/sample_classification" in ids
    assert body["fields"] == sorted({e["field"] for e in body["builtin"]})
    assert body["mine"] == []
    card = body["builtin"][0]
    assert {"title", "task", "data_source", "runtime_cpu", "field"} <= set(card)


def test_show_returns_readme_and_unknown_is_404(ui):
    srv, port = ui
    st, body = _req(
        port, "GET", "/api/examples/show?id=tabular/sample_classification", None, _tok(srv)
    )
    assert st == 200 and body["example"]["id"] == "tabular/sample_classification" and body["readme"]
    st, body = _req(port, "GET", "/api/examples/show?id=nope/none", None, _tok(srv))
    assert st == 400 and body["error_id"] == "E-NOT-FOUND"
    st, body = _req(port, "GET", "/api/examples/show", None, _tok(srv))
    assert st == 400 and body["error_id"] == "E-ARGS-INVALID"


def test_open_copies_and_registers_in_my_examples(ui, tmp_path):
    srv, port = ui
    dest = tmp_path / "proj"
    st, res = _open(srv, port, dest, name="proj", git=False, github="none")
    assert st == 200, res
    assert res["dest"] == str(dest.resolve()) and (dest / "example.py").is_file()
    assert res["git"] is None and res["github"] is None
    st, body = _req(port, "GET", "/api/examples", None, _tok(srv))
    mine = body["mine"]
    assert [m["dest"] for m in mine] == [str(dest.resolve())]
    assert mine[0]["id"] == "tabular/sample_classification" and mine[0]["has_results"] is False
    # opening a second time into the same (now non-empty) folder is refused, the list stays at one
    st, err = _open(srv, port, dest)
    assert st == 400 and err["error_id"] == "E-EXISTS"
    # the same folder again after deletion: the registry does not duplicate it
    st, body = _req(port, "GET", "/api/examples", None, _tok(srv))
    assert len(body["mine"]) == 1


def test_open_reopen_same_folder_replaces_entry(ui, tmp_path):
    srv, port = ui
    dest = tmp_path / "p"
    assert _open(srv, port, dest)[0] == 200
    import shutil

    shutil.rmtree(dest)
    dest.mkdir()
    assert _open(srv, port, dest)[0] == 200
    assert len(_req(port, "GET", "/api/examples", None, _tok(srv))[1]["mine"]) == 1


def test_open_refuses_bad_input(ui, tmp_path):
    srv, port = ui
    assert (
        _req(port, "POST", "/api/examples/open", {"dest": str(tmp_path / "a")}, _tok(srv))[0] == 400
    )
    st, b = _req(
        port, "POST", "/api/examples/open", {"id": "tabular/sample_classification"}, _tok(srv)
    )
    assert st == 400 and b["error_id"] == "E-ARGS-INVALID"
    st, b = _req(
        port, "POST", "/api/examples/open", {"id": "x/y", "dest": str(tmp_path / "a")}, _tok(srv)
    )
    assert st == 400 and b["error_id"] == "E-NOT-FOUND"
    # inside the dashboard workspace
    st, b = _open(srv, port, srv.app.ws.root / "inside")
    assert st == 400 and b["error_id"] == "E-PATH-REFUSED"
    st, b = _open(srv, port, tmp_path / "b", visibility="secret")
    assert st == 400 and b["error_id"] == "E-ARGS-INVALID"
    st, b = _open(srv, port, tmp_path / "c", github="not a target")
    assert st == 400 and b["error_id"] == "E-ARGS-INVALID"


def test_open_with_git_and_github_goes_through_gitops(ui, tmp_path, monkeypatch):
    srv, port = ui
    calls = []
    from dlnet.notebook import gitops_bridge

    monkeypatch.setattr(
        gitops_bridge,
        "init_project_repo",
        lambda d: calls.append(("git", d.name)) or {"initialized": True},
    )
    monkeypatch.setattr(
        gitops_bridge, "setup_github",
        lambda d, target, visibility="public": calls.append(("gh", target, visibility)) or {"name": target},
    )  # fmt: skip
    st, res = _open(srv, port, tmp_path / "g1", git=True)
    assert st == 200 and res["git"] == {"initialized": True} and res["github"] is None
    st, res = _open(srv, port, tmp_path / "g2", github="create", visibility="private")
    assert st == 200 and res["github"] == {"name": "create"}
    assert calls == [("git", "g1"), ("git", "g2"), ("gh", "create", "private")]
    # public is the default visibility
    _open(srv, port, tmp_path / "g3", github="me/repo")
    assert calls[-1] == ("gh", "me/repo", "public")


@pytest.mark.parametrize("exc", [GitError("boom"), GhError("no gh")])
def test_open_gitops_failure_is_a_clean_error(ui, tmp_path, monkeypatch, exc):
    srv, port = ui
    from dlnet.notebook import gitops_bridge

    def fail(*a, **k):
        raise exc

    monkeypatch.setattr(gitops_bridge, "init_project_repo", fail)
    st, b = _open(srv, port, tmp_path / "x", git=True)
    assert st == 400
    assert b["error_id"] == "E-GITOPS"


def test_run_starts_a_job_in_the_folder_and_results_show_the_table(ui, tmp_path):
    srv, port = ui
    dest = tmp_path / "run1"
    _open(srv, port, dest)
    _fake_example(dest)
    st, res = _req(port, "POST", "/api/examples/run", {"path": str(dest)}, _tok(srv))
    assert st == 200 and res["job_id"]
    _wait(srv, res["job_id"])
    st, body = _req(port, "GET", "/api/examples/results?path=" + str(dest), None, _tok(srv))
    assert st == 200 and body["ok"] is True
    assert body["rows"] == [
        {
            "baseline": "logreg",
            "baseline_mean": 0.8,
            "diff": 0.1,
            "p_adj": 0.01,
            "verdict": "better",
        }
    ]
    assert body["benchmark"]["metric"] == "accuracy" and body["summary"] == "ok"
    mine = _req(port, "GET", "/api/examples", None, _tok(srv))[1]["mine"]
    assert mine[0]["has_results"] is True


def _wait(srv, job_id, tries=200):
    import time

    for _ in range(tries):
        row = next(j for j in srv.app.jobs() if j["job_id"] == job_id)
        if row["status"] not in ("queued", "running"):
            return row
        time.sleep(0.1)
    raise AssertionError("job did not finish")  # pragma: no cover


def test_run_and_results_only_for_opened_folders(ui, tmp_path):
    srv, port = ui
    for route in ("/api/examples/run",):
        st, b = _req(port, "POST", route, {"path": str(tmp_path)}, _tok(srv))
        assert st == 400 and b["error_id"] == "E-PATH-REFUSED"
        assert _req(port, "POST", route, {}, _tok(srv))[1]["error_id"] == "E-ARGS-INVALID"
    st, b = _req(port, "GET", "/api/examples/results?path=" + str(tmp_path), None, _tok(srv))
    assert st == 400 and b["error_id"] == "E-PATH-REFUSED"
    dest = tmp_path / "gone"
    _open(srv, port, dest)
    import shutil

    shutil.rmtree(dest)  # a folder removed since: no longer listed, no longer runnable
    assert _req(port, "GET", "/api/examples", None, _tok(srv))[1]["mine"] == []
    assert _req(port, "POST", "/api/examples/run", {"path": str(dest)}, _tok(srv))[0] == 400


def test_results_without_a_run_and_without_benchmark(ui, tmp_path):
    srv, port = ui
    dest = tmp_path / "r"
    _open(srv, port, dest)
    st, body = _req(port, "GET", "/api/examples/results?path=" + str(dest), None, _tok(srv))
    assert st == 200 and body["ok"] is False and body["rows"] == [] and body["benchmark"] is None
    (dest / "results.json").write_text(json.dumps({"metrics": {"accuracy": 0.7}}), encoding="utf-8")
    body = _req(port, "GET", "/api/examples/results?path=" + str(dest), None, _tok(srv))[1]
    assert body["rows"] == [] and body["benchmark"] is None and body["checks"]


def test_run_all_is_one_job_over_every_runnable_folder(ui, tmp_path):
    srv, port = ui
    st, b = _req(port, "POST", "/api/examples/run_all", {}, _tok(srv))
    assert st == 400 and b["error_id"] == "E-ARGS-INVALID"  # nothing opened yet
    folders = []
    for name in ("a", "b"):
        d = tmp_path / name
        _open(srv, port, d)
        _fake_example(d)
        folders.append(d)
    st, res = _req(port, "POST", "/api/examples/run_all", {}, _tok(srv))
    assert st == 200 and res["count"] == 2
    row = _wait(srv, res["job_id"])
    assert row["status"] == "succeeded"
    log = (srv.app.ws.root / "jobs" / f"{res['job_id']}.log").read_text()
    assert "2/2 examples passed" in log
    assert all((d / "results.json").is_file() for d in folders)


def test_run_all_script_is_kept_when_current_and_replaced_when_stale(ui):
    app = ui[0].app
    path = ui_examples._runner_script(app)
    os.utime(path, (1, 1))
    assert ui_examples._runner_script(app) == path
    # a second Run all does not rewrite the file a running job may be reading
    assert path.stat().st_mtime == 1
    path.write_text("from an older version\n", encoding="utf-8")
    assert ui_examples._runner_script(app).read_text(encoding="utf-8") == ui_examples._RUNNER


def test_runall_main_reports_failures_and_missing_scripts(tmp_path, capsys):
    ok, bad, missing = tmp_path / "ok", tmp_path / "bad", tmp_path / "none"
    for d in (ok, bad, missing):
        d.mkdir()
    _fake_example(ok, "print('fine')\n")
    _fake_example(bad, "import sys\nsys.exit(3)\n")
    code = example_runall.main([str(ok), str(bad), str(missing)])
    out = capsys.readouterr().out
    assert code == 1
    assert "1/3 examples passed" in out and "missing example.py" in out and "FAILED" in out
    assert example_runall.main([str(ok)]) == 0


def test_python_executable_is_used_for_jobs(ui, tmp_path):
    srv, port = ui
    d = tmp_path / "py"
    _open(srv, port, d)
    _fake_example(d, "import sys\nprint(sys.executable)\n")
    res = _req(port, "POST", "/api/examples/run", {"path": str(d)}, _tok(srv))[1]
    _wait(srv, res["job_id"])
    log = (srv.app.ws.root / "jobs" / f"{res['job_id']}.log").read_text()
    assert Path(log.strip().splitlines()[-1]).name == Path(sys.executable).name


def test_registry_ignores_a_corrupt_file(ui, tmp_path):
    srv, port = ui
    reg = srv.app.ws.root / "examples" / "opened.json"
    reg.parent.mkdir(parents=True, exist_ok=True)
    reg.write_text("{not json", encoding="utf-8")
    assert _req(port, "GET", "/api/examples", None, _tok(srv))[1]["mine"] == []
    assert _open(srv, port, tmp_path / "ok")[0] == 200  # and it is rewritten
    assert len(_req(port, "GET", "/api/examples", None, _tok(srv))[1]["mine"]) == 1


def test_workspace_registered_examples_are_in_my_examples(ui):
    srv, port = ui
    from dlnet.notebook import catalog

    folder = srv.app.ws.root / "examples" / "tabular" / "mine"
    folder.mkdir(parents=True)
    src = catalog.pkg_examples_dir() / "tabular" / "sample_classification"
    for f in catalog.PACKAGED_FILES:
        (folder / f).write_bytes((src / f).read_bytes())
    catalog.register_example(folder, srv.app.ws.root, field="tabular", topic="mine")
    mine = _req(port, "GET", "/api/examples", None, _tok(srv))[1]["mine"]
    assert [m["id"] for m in mine] == ["tabular/mine"] and mine[0]["source"] == "workspace"


def test_service_error_type_is_used(ui):
    with pytest.raises(ServiceError):
        ui_examples.resolve_folder(ui[0].app, "/definitely/not/opened")


def test_another_path_is_refused_even_when_some_folder_is_opened(ui, tmp_path):
    srv, port = ui
    _open(srv, port, tmp_path / "one")
    st, b = _req(port, "POST", "/api/examples/run", {"path": str(tmp_path / "two")}, _tok(srv))
    assert st == 400 and b["error_id"] == "E-PATH-REFUSED"


# ----------------------------------------------------------------------------- the page (ui/js)

UI = Path(__file__).resolve().parent.parent / "dlnet" / "ui"


def _page() -> str:
    return (UI / "js" / "pages" / "examples.js").read_text(encoding="utf-8")


def test_examples_page_is_routed_and_replaces_the_placeholder():
    router = (UI / "js" / "router.js").read_text(encoding="utf-8")
    assert '"examples": { view: viewExamples,' in router
    assert 'from "./pages/examples.js"' in router
    en = json.loads((UI / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert not [k for k in en if k.startswith("coming.")]


def test_examples_page_uses_every_route_and_the_open_dialog_options():
    js = _page()
    for route in ("/api/examples\"", "/api/examples/show", "/api/examples/open",
                  "/api/examples/run\"", "/api/examples/run_all", "/api/examples/results"):  # fmt: skip
        assert route in js or route.rstrip('"') in js, route
    for needle in ('"ex-git"', '"ex-github"', 'vis("private")', 'v === "public"', "pickPath(\"folder\")",
                   "/api/job/log?id=", "TextEncoder", "editorHref", "#/editor?folder="):  # fmt: skip
        assert needle in js, needle
    assert "fieldName" in js and "data.fields.map" in js  # grouped by field
    assert 'role: "tablist"' in js and 'role: "tab"' in js and "aria-selected" in js


def test_editor_page_opens_the_folder_of_an_example():
    js = (UI / "js" / "pages" / "editor.js").read_text(encoding="utf-8")
    assert "params.folder" in js and 'searchParams.set("folder"' in js


def test_examples_css_has_the_gallery_grid():
    css = (UI / "app.css").read_text(encoding="utf-8")
    assert ".ex-grid {" in css and ".ex-card {" in css


def test_open_dialog_shows_the_jupyter_command_as_text_and_the_server_never_starts_jupyter():
    js = _page()
    assert '"--jupyter"' in js and "examples.jupyter_hint" in js and "copy(cmd.textContent)" in js
    en = json.loads((UI / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert "never starts Jupyter" in en["examples.jupyter_hint"]
    server = Path(ui_examples.__file__).read_text(encoding="utf-8").lower()
    assert "jupyter" not in server  # no route, no job, no subprocess for it
