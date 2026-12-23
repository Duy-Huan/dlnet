"""The /api/projects/* routes of the dashboard and the structure of the Projects pages."""

from __future__ import annotations

import re
import threading
from pathlib import Path

import pytest
from test_ui import UI, _dicts, _req

from dlnet import ui_server

PAGES = ("projects", "projects/new", "projects/git", "projects/worktrees", "projects/github",
         "projects/health")  # fmt: skip


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    srv = ui_server.make_server(tmp_path / "ws", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield srv, srv.server_address[1]
    srv.shutdown()
    srv.app.svc.close()
    srv.server_close()


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))


def call(ui, method, path, body=None, token=True):
    srv, port = ui
    hdr = {"X-DLNet-Token": srv.app.token} if token else {}
    return _req(port, method, path, body, hdr)


def test_routes_need_the_token_and_the_right_method(ui):
    assert call(ui, "GET", "/api/projects", token=False)[0] == 401
    assert call(ui, "POST", "/api/projects/new", {}, token=False)[0] == 401
    for path in (
        "/api/projects/new",
        "/api/projects/commit",
        "/api/projects/revert",
        "/api/projects/visibility",
    ):
        assert call(ui, "GET", path)[0] == 404  # a mutating route is POST only
    assert call(ui, "GET", "/api/projects")[1] == {"projects": []}


def test_the_whole_flow_over_http(ui, tmp_path):
    st, res = call(ui, "POST", "/api/projects/new", {"name": "demo", "folder": str(tmp_path)})
    assert st == 200
    path = res["project"]["path"]
    q = "?path=" + path
    assert call(ui, "GET", "/api/projects")[1]["projects"][0]["name"] == "demo"
    (Path(path) / "n.txt").write_text("x\n")
    (Path(path) / "README.md").write_text("changed\n")
    git = call(ui, "GET", "/api/projects/git" + q)[1]
    assert git["uncommitted"] == 2 and git["branch"] == "dev"
    assert git["log"][0]["col"] == 0
    d = call(ui, "GET", "/api/projects/diff" + q + "&file=n.txt")[1]
    assert d["untracked"]
    rev = git["log"][0]["hash"]
    assert call(ui, "GET", "/api/projects/diff" + q + "&rev=" + rev)[1]["files"]
    st, res = call(
        ui, "POST", "/api/projects/commit", {"path": path, "message": "n", "files": ["n.txt"]}
    )
    assert st == 200 and res["commit"]["files"] == ["n.txt"]
    st, err = call(ui, "POST", "/api/projects/commit", {"path": path, "message": "n", "files": []})
    assert st == 400 and "select" in err["error"] and err["error_id"] == "E-ARGS-INVALID"
    assert call(ui, "GET", "/api/projects/conflicts" + q)[1] == {"merging": False, "files": []}
    assert call(ui, "GET", "/api/projects/worktrees" + q)[1]["worktrees"]
    assert call(ui, "GET", "/api/projects/health" + q)[1]["check"]["ok"]
    assert call(ui, "GET", "/api/projects/github" + q)[1]["linked"] is False
    for route, body in (("branch", {"op": "create", "name": "exp"}), ("stash", {"op": "save"}),
                        ("version", {"op": "create", "tag": "v1"}),
                        ("worktree", {"op": "add", "name": "w1"}),
                        ("resolve", {"complete": True}), ("pull", {}), ("push", {"force": True}),
                        ("revert", {"file": "README.md"}), ("visibility", {"visibility": "public"}),
                        ("open", {"path": path})):  # fmt: skip
        st, r = call(ui, "POST", "/api/projects/" + route, {"path": path, **body})
        assert st in (200, 400), (route, r)
    assert call(ui, "GET", "/api/projects/git?path=/etc")[0] == 400  # not registered
    assert call(ui, "GET", "/api/projects/diff" + q)[0] == 400  # no file or commit


def test_a_force_push_is_never_sent(ui, tmp_path, monkeypatch):
    seen = []
    from dlnet import projects_service as ps

    real = ps.gcommit.push
    monkeypatch.setattr(ps.gcommit, "push", lambda *a, **k: seen.append(k) or real(*a, **k))
    _st, res = call(ui, "POST", "/api/projects/new", {"name": "p", "folder": str(tmp_path)})
    path = res["project"]["path"]
    call(
        ui,
        "POST",
        "/api/projects/push",
        {"path": path, "force": True, "confirm_force": "force-push:dev"},
    )
    assert seen and "force" not in seen[0] and "confirm_force" not in seen[0]


# ------------------------------------------------------------------ page structure


def _mods():
    return {
        p.relative_to(UI / "js").as_posix(): p.read_text(encoding="utf-8")
        for p in (UI / "js").rglob("*.js")
    }


def test_project_routes_and_pages_exist():
    router = _mods()["router.js"]
    for key in PAGES:
        assert f'"{key}": {{' in router, key
    assert '"projects": { view: viewComing' not in router  # the placeholder is gone
    for f in (
        "projects.js",
        "project_new.js",
        "project_git.js",
        "project_more.js",
        "project_common.js",
    ):
        assert f"pages/{f}" in _mods()


def test_dangerous_buttons_ask_for_typed_confirmations():
    js = "\n".join(v for k, v in _mods().items() if k.startswith("pages/project"))
    assert "confirm_visibility" in js and "confirm_name" in js
    assert not re.search(
        r"confirm_force|force-push|delete-remote|repo/delete|/api/projects/push\W[^\n]*force", js
    )  # no force push / remote delete
    for words in ("projects.vis_confirm", "git.revert_confirm"):
        assert f't("{words}"' in js
    assert "visibility" in _dicts()["en"]["projects.vis_confirm"].lower()
