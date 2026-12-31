"""Web UI (`dlnet ui`): the UI is English only, every text of the page comes from i18n/en.json, and
the local server refuses what it must (other hosts, other origins, no token, paths outside the
workspace)."""

from __future__ import annotations

import http.client
import json
import re
import threading
from pathlib import Path

import pytest

from dlnet import ui_app, ui_server

UI = Path(__file__).resolve().parent.parent / "dlnet" / "ui"
# keys built at run time in ui/js/**: "<prefix>" + value; every key with the prefix counts as used
DYNAMIC = (
    "exp.state.",
    "exp.step.",
    "kind.",
    "status.",
    "theme.",
    "tool.",
    "verdict.",
    "origin.",
    "paper.state.",
    "client.state.",
    "client.help.",
    "jobs.filter.",
    "lab.filter.",
    "colab.alert.",
    "cmd.where.",
    "models.sort.",
    "plan.status.",
    "plan.warn.",
    "new.err.",
    "new.target_why.",
    "new.task.",
    "toolbox.domain.",
)


def _js() -> str:
    """Every module of the dashboard (ui/js/**), concatenated: a key used in any of them counts."""
    return "\n".join(f.read_text(encoding="utf-8") for f in sorted((UI / "js").rglob("*.js")))


def _dicts():
    return {"en": json.loads((UI / "i18n" / "en.json").read_text(encoding="utf-8"))}


def test_every_text_is_present_and_not_empty():
    for k, v in _dicts()["en"].items():
        assert isinstance(v, str) and v.strip(), f"en.{k} is empty"


def test_every_key_used_exists_and_every_key_is_used():
    d = _dicts()["en"]
    js = _js()
    html = (UI / "index.html").read_text(encoding="utf-8")
    used = set(re.findall(r'\bt\("([a-z_.0-9]+)"', js)) | set(
        re.findall(r'data-i18n="([a-z_.0-9]+)"', html)
    )
    used -= {u for u in used if u.endswith(".")}  # the dynamic prefixes themselves
    missing = sorted(used - set(d))
    assert not missing, f"keys used but not in the dictionaries: {missing}"
    unused = sorted(k for k in d if k not in used and not k.startswith(DYNAMIC))
    assert not unused, f"keys in the dictionaries but never used: {unused}"
    for prefix in DYNAMIC:
        assert f'"{prefix}"' in js or f"'{prefix}'" in js, (
            f"dynamic prefix {prefix} not used in ui/js"
        )


def test_dynamic_keys_cover_every_value():
    from dlnet import mcp_tools, plugins

    d = _dicts()["en"]
    assert {f"tool.{t['name']}" for t in mcp_tools.TOOLS} <= set(d)
    assert {f"kind.{n}" for n in plugins._registry()} <= set(d)
    from dlnet.service import FINAL

    assert {f"status.{s}" for s in (*FINAL, "queued", "running", "empty", "done")} <= set(d)


VIETNAMESE = re.compile(
    "[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.IGNORECASE
)


def test_the_ui_has_no_vietnamese():
    for f in UI.rglob("*"):
        if f.is_file() and f.suffix in {".js", ".html", ".css", ".json", ".svg"}:
            assert not VIETNAMESE.search(f.read_text(encoding="utf-8")), f"Vietnamese in {f}"


def test_both_themes_define_every_colour_token():
    css = (UI / "app.css").read_text(encoding="utf-8")
    light = set(re.findall(r"(--[a-z-]+):", css.split("@media")[0]))
    dark_media = css.split("@media (prefers-color-scheme: dark)")[1].split("}\n}")[0]
    dark_attr = css.split(':root[data-theme="dark"]')[1].split("}")[0]
    for block in (dark_media, dark_attr):
        assert light == set(re.findall(r"(--[a-z-]+):", block))


# ----------------------------------------------------------------------------- the server


@pytest.fixture
def ui(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    srv = ui_server.make_server(tmp_path / "ws", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    port = srv.server_address[1]
    yield srv, port
    srv.shutdown()
    srv.app.svc.close()
    srv.server_close()


def _req(port, method, path, body=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Host": f"127.0.0.1:{port}", **(headers or {})}
    data = (
        body
        if isinstance(body, bytes)
        else (json.dumps(body).encode() if body is not None else None)
    )
    c.request(method, path, data, h)
    r = c.getresponse()
    raw = r.read()
    try:
        return r.status, json.loads(raw)
    except ValueError:
        return r.status, raw


def test_page_carries_a_token_and_the_api_requires_it(ui):
    srv, port = ui
    st, page = _req(port, "GET", "/")
    assert st == 200 and srv.app.token.encode() in page
    assert _req(port, "GET", "/api/state")[0] == 401
    assert _req(port, "GET", "/api/state", headers={"X-DLNet-Token": "wrong"})[0] == 401
    st, s = _req(port, "GET", "/api/state", headers={"X-DLNet-Token": srv.app.token})
    assert st == 200 and s["workspace"].endswith("ws") and s["mcp"]["running"] is False


def test_other_hosts_and_origins_are_refused(ui):
    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    assert _req(port, "GET", "/", headers={"Host": "evil.example:80"})[0] == 403  # DNS rebinding
    assert _req(port, "GET", "/api/state", headers={**tok, "Host": "evil.example"})[0] == 403
    assert (
        _req(port, "POST", "/api/tool/dlnet_files", {}, {**tok, "Origin": "http://evil.example"})[0]
        == 403
    )
    assert (
        _req(port, "GET", "/api/state", headers={**tok, "Origin": f"http://localhost:{port}"})[0]
        == 200
    )


def test_static_files_and_no_escape(ui):
    _, port = ui
    for page in ("js/main.js", "js/core.js", "js/router.js", "js/pages/home.js"):
        st, body = _req(port, "GET", "/static/" + page)
        assert st == 200 and (b"export" in body or b"import" in body), page
    assert _req(port, "GET", "/static/app.js")[0] == 404  # the single-file app is gone
    assert _req(port, "GET", "/static/i18n/en.json")[0] == 200
    assert _req(port, "GET", "/static/../ui_server.py")[0] == 404


def test_workspace_files_tools_upload_download(ui, tmp_path):
    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    # upload into data/ only
    st, r = _req(port, "PUT", "/files/data/x.csv", b"a,b\n1,2\n", tok)
    assert st == 200 and r["bytes"] == 8
    assert _req(port, "PUT", "/files/data/x.csv", b"again", tok)[0] == 400  # exists
    assert _req(port, "PUT", "/files/runs/x.csv", b"a", tok)[0] == 400
    assert _req(port, "PUT", "/files/data/y.csv", b"a")[0] == 401
    # tools are the MCP tools
    st, r = _req(port, "POST", "/api/tool/dlnet_files", {}, tok)
    assert st == 200 and any(e["path"] == "data/x.csv" for e in r["result"]["entries"])
    st, r = _req(port, "POST", "/api/tool/dlnet_read_file", {"path": "../../etc/passwd"}, tok)
    assert st == 400
    st, r = _req(port, "POST", "/api/tool/dlnet_nope", {}, tok)
    assert st == 400
    # downloads: token in the query (img / a links), shown as text, never run
    st, raw = _req(port, "GET", f"/files/data/x.csv?t={srv.app.token}")
    assert st == 200 and raw == b"a,b\n1,2\n"
    assert _req(port, "GET", "/files/data/x.csv")[0] == 401
    assert _req(port, "GET", f"/files/../secret?t={srv.app.token}")[0] == 404


def test_runs_listing_and_detail(ui):
    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    run = srv.app.ws.root / "runs" / "demo"
    run.mkdir(parents=True)
    board = {"task": "classification", "metric": "accuracy", "verdict": {"beats_reference": True},
             "top_k": [{"rank": 1, "name": "top1_cnn", "params": 1000, "val_mean": 0.9, "val_std": 0.01,
                        "n_runs": 3, "test": {"score": 0.88}, "test_std": 0.01}],
             "reference": [{"name": "logreg", "val": 0.7, "test": {"score": 0.69}}], "budget": {"budget": "10m"},
             "papers": []}  # fmt: skip
    (run / "leaderboard.json").write_text(json.dumps(board))
    st, r = _req(port, "GET", "/api/runs", headers=tok)
    assert st == 200 and r["runs"][0]["name"] == "demo" and r["runs"][0]["status"] == "done"
    assert r["runs"][0]["val"] == 0.9 and r["runs"][0]["test"] == 0.88
    st, d = _req(port, "GET", "/api/run/demo", headers=tok)
    assert st == 200 and d["board"]["top_k"][0]["name"] == "top1_cnn"
    assert _req(port, "GET", "/api/run/..%2F..", headers=tok)[0] == 400


def test_browse_and_switch_workspace(ui, tmp_path):
    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    (tmp_path / "other" / "runs").mkdir(parents=True)
    st, b = _req(port, "GET", f"/api/browse?path={tmp_path}", headers=tok)
    assert st == 200 and any(d["name"] == "other" and d["workspace"] for d in b["dirs"])
    st, r = _req(port, "POST", "/api/workspace", {"path": str(tmp_path / "other")}, tok)
    assert st == 200 and r["workspace"] == str((tmp_path / "other").resolve())
    assert (tmp_path / "other" / "data").is_dir() and (tmp_path / "other" / "papers").is_dir()
    assert _req(port, "POST", "/api/workspace", {"path": str(tmp_path / "missing")}, tok)[0] == 400
    st, r = _req(
        port, "POST", "/api/workspace", {"path": str(tmp_path / "new"), "create": True}, tok
    )
    assert st == 200 and (tmp_path / "new" / "runs").is_dir()
    st, s = _req(port, "GET", "/api/state", headers=tok)
    assert s["recent"][0] == str((tmp_path / "new").resolve())


def test_mcp_server_start_test_stop(ui):
    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        mport = s.getsockname()[1]
    st, r = _req(port, "POST", "/api/mcp/start", {"port": mport}, tok)
    try:
        assert (
            st == 200
            and r["running"]
            and r["token"]
            and r["url"] == f"http://127.0.0.1:{mport}/mcp"
        )
        st, t = _req(port, "POST", "/api/mcp/test", {}, tok)
        assert st == 200 and t["ok"] and t["tools"] >= 20, t
        st, s = _req(port, "GET", "/api/mcp", headers=tok)
        assert s["running"] and any("POST /mcp" in line for line in s["log"])
    finally:
        _req(port, "POST", "/api/mcp/stop", {}, tok)
    st, s = _req(port, "GET", "/api/mcp", headers=tok)
    assert not s["running"]
    assert _req(port, "POST", "/api/mcp/test", {}, tok)[1]["ok"] is False


def _tokens(block):
    return dict(re.findall(r"(--[a-z-]+):\s*(#[0-9A-Fa-f]{6})", block))


def _contrast(a, b):
    def lum(h):
        c = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    hi, lo = sorted((lum(a), lum(b)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_text_contrast_is_at_least_4_5_in_both_themes():
    """WCAG 2.1 AA for normal text, for every text colour on every background it is used on."""
    css = (UI / "app.css").read_text(encoding="utf-8")
    themes = {"light": _tokens(css.split("@media")[0]),
              "dark": _tokens(css.split(':root[data-theme="dark"]')[1].split("}")[0])}  # fmt: skip
    pairs = [("text", "bg"), ("text", "surface"), ("text", "sunken"), ("text", "accent-soft"),
             ("muted", "bg"), ("muted", "surface"), ("muted", "sunken"), ("accent", "bg"),
             ("accent", "surface"), ("accent", "accent-soft"), ("ok", "surface"), ("warn", "bg"),
             ("warn", "surface"), ("bad", "bg"), ("bad", "surface"), ("invert-text", "invert-bg")]  # fmt: skip
    for name, tok in themes.items():
        for fg, bg in pairs:
            r = _contrast(tok["--" + fg], tok["--" + bg])
            assert r >= 4.5, f"{name}: --{fg} on --{bg} is {r:.2f}:1"


# ----------------------------------------------------------------------------- the five sections


def _modules():
    return {
        f.relative_to(UI / "js").as_posix(): f.read_text(encoding="utf-8")
        for f in (UI / "js").rglob("*.js")
    }


def test_modules_import_only_files_that_exist_and_names_they_export():
    mods = _modules()
    assert {"main.js", "core.js", "api.js", "components.js", "router.js"} <= set(mods)
    exports = {
        k: set(re.findall(r"^export (?:async )?(?:function|const|class) (\w+)", v, re.MULTILINE))
        for k, v in mods.items()
    }
    for name, src in mods.items():
        for names, target in re.findall(r'^import \{([^}]*)\} from "([^"]+)";', src, re.MULTILINE):
            dest = ((UI / "js" / name).parent / target).resolve().relative_to((UI / "js").resolve())
            assert dest.as_posix() in mods, f"{name} imports {target}, which does not exist"
            wanted = {n.strip() for n in names.split(",") if n.strip()}
            assert wanted <= exports[dest.as_posix()], (
                f"{name}: {sorted(wanted - exports[dest.as_posix()])} not exported by {target}"
            )


def test_one_file_per_page_and_no_inline_app():
    pages = {k for k in _modules() if k.startswith("pages/")}
    assert {"pages/home.js", "pages/toolbox.js", "pages/examples.js", "pages/settings.js", "pages/runs.js", "pages/run.js", "pages/models.js", "pages/model.js", "pages/benchmarks.js",
            "pages/lab.js", "pages/jobs.js", "pages/files.js", "pages/connect.js",
            "pages/system.js", "pages/new.js", "pages/workspace.js"} <= pages  # fmt: skip
    assert not (UI / "app.js").exists()
    html = (UI / "index.html").read_text(encoding="utf-8")
    assert '<script type="module" src="/static/js/main.js">' in html


SECTIONS = ["home", "projects", "editor", "toolbox", "examples", "results"]
NEW_ROUTES = ("home", "home/new", "projects", "projects/new", "projects/git", "projects/experiments", "projects/worktrees",
              "projects/github", "projects/health", "projects/files", "editor", "toolbox", "toolbox/trials",
              "toolbox/jobs", "toolbox/commands", "examples", "results", "results/run", "results/models",
              "results/model", "results/benchmarks", "results/benchmark", "results/paper", "settings", "settings/ai", "settings/system", "settings/workspace")  # fmt: skip
OLD_TO_NEW = {"start": "home", "start/new": "home/new", "start/workspace": "settings/workspace",
              "designs": "results", "designs/run": "results/run", "designs/models": "results/models",
              "designs/model": "results/model", "lab": "toolbox/trials", "lab/jobs": "toolbox/jobs",
              "lab/commands": "toolbox/commands", "files": "projects/files", "connect": "settings/ai",
              "connect/system": "settings/system", "overview": "home", "workspace": "settings/workspace",
              "new": "home/new", "runs": "results", "run": "results/run", "models": "results/models",
              "model": "results/model", "jobs": "toolbox/jobs", "commands": "toolbox/commands",
              "ai": "settings/ai", "system": "settings/system"}  # fmt: skip


def test_top_bar_has_six_sections_chat_jobs_and_settings():
    html = (UI / "index.html").read_text(encoding="utf-8")
    assert re.findall(r'<a data-nav="(\w+)" href="#/(\w+)"', html) == [(s, s) for s in SECTIONS]
    assert 'data-nav="settings" href="#/settings"' in html
    for ident in ("chat-toggle", "jobs-toggle", "jobs-pop", "chat-dock", "jobs-badge", "mcp-dot"):
        assert f'id="{ident}"' in html, ident
    assert 'aria-expanded="false"' in html and 'aria-controls="chat-dock"' in html
    assert "side-nav" not in html  # the left sidebar is gone
    mods = _modules()
    for i, name in enumerate(SECTIONS, 1):  # every section has an icon and a keyboard shortcut
        assert f'"{name}"' in mods["main.js"] and f'aria-keyshortcuts="Alt+{i}"' in html
        assert re.search(rf"^  {name}: \[", mods["core.js"], re.MULTILINE), name
    assert "altKey" in mods["main.js"]
    d = _dicts()["en"]
    for k in (
        "home",
        "projects",
        "editor",
        "toolbox",
        "examples",
        "results",
        "chat",
        "jobs",
        "settings",
    ):
        assert f"nav.{k}" in d


def test_every_new_route_exists_and_old_hashes_redirect():
    router = _modules()["router.js"]
    for key in NEW_ROUTES:
        assert f'"{key}": {{' in router, key
    for old, new in OLD_TO_NEW.items():
        assert f'"{old}": "{new}"' in router or f'{old}: "{new}"' in router, old
    assert "notFound" in router and "notfound.title" in router  # an unknown route is a real page
    for old in ("start", "designs", "lab", "files", "connect"):
        assert f'"{old}": {{' not in router  # the old keys are redirects only, never routes


def test_every_redirect_lands_on_a_route_that_exists():
    router = _modules()["router.js"]
    table = router.split("export const REDIRECTS = {")[1].split("\n};")[0]
    redirects = dict(re.findall(r'"?([\w/]+)"?: "([\w/]+)"', table))
    assert redirects == OLD_TO_NEW
    routes = set(re.findall(r'^  "([\w/]+)": \{ view:', router, re.MULTILINE))
    assert routes == set(NEW_ROUTES)
    assert set(redirects.values()) <= routes
    assert not set(redirects) & routes  # an old key never shadows a live route


def test_toolbox_and_examples_are_real_pages_and_no_placeholder_is_left():
    router = _modules()["router.js"]
    assert '"toolbox": { view: viewToolbox,' in router
    assert '"examples": { view: viewExamples,' in router
    assert '"editor": { view: viewEditor,' in router  # the Editor is real: dlnet ide
    assert '"projects": { view: viewProjects,' in router  # Projects is real (v2.10.0)
    assert "viewComing" not in router and "pages/coming.js" not in _modules()
    en = _dicts()["en"]
    assert not [k for k in en if k.startswith("coming.")]


def test_settings_holds_connect_system_theme_and_workspace():
    router = _modules()["router.js"]
    for key, view in (("settings", "viewSettings"), ("settings/ai", "viewConnect"),
                      ("settings/system", "viewSystem"), ("settings/workspace", "viewWorkspace")):  # fmt: skip
        assert re.search(rf'"{key}": \{{ view: {view},', router), key
    settings = _modules()["pages/settings.js"]
    assert "setTheme" in settings and "aria-pressed" in settings and "state.workspace" in settings
    assert (
        "doctor" in _modules()["pages/system.js"]
    )  # the health check moved here from the old Start


def test_home_wires_the_design_capability():
    home = _modules()["pages/home.js"]
    assert 'tool("dlnet_design"' in home and "#/home/new" in home and "uploadFiles" in home
    assert 'api("GET", "/api/runs")' in home  # the recent runs
    run = _modules()["pages/run.js"]
    for tab in ("diagram", "curves", "confusion", "report", "code"):
        assert f'"{tab}"' in run
    assert 'role: "tablist"' in run and "ArrowRight" in run and '"verdict' in run


def test_jobs_popover_and_chat_dock_are_wired():
    mods = _modules()
    assert "Escape" in mods["jobs_popover.js"] and "aria-expanded" in mods["jobs_popover.js"]
    assert '"/api/jobs"' in mods["jobs_popover.js"]
    assert 'id: "chat-body"' in mods["chat_dock.js"] and "chat.empty" in mods["chat_dock.js"]
    assert "initJobsPopover" in mods["main.js"] and "initChatDock" in mods["main.js"]


def test_accessibility_hooks_are_in_place():
    html = (UI / "index.html").read_text(encoding="utf-8")
    assert 'id="skip"' in html and 'tabindex="-1"' in html and 'aria-live="polite"' in html
    assert 'id="banner"' in html and 'role="alert"' in html
    comp = _modules()["components.js"]
    for needle in ('role: "dialog"', '"aria-modal"', '"Escape"', '"Tab"', "opener.focus"):
        assert needle in comp, f"modal: {needle}"
    router = _modules()["router.js"]
    assert "main.focus(" in router and "announce(" in router and "document.title" in router
    core = _modules()["core.js"]
    assert 'class: "glyph"' in core and "aria-hidden" in core  # a status is text + icon, not colour
    assert (
        'role: "log"' in _modules()["pages/jobs.js"] and "aria-live" in _modules()["pages/jobs.js"]
    )
    api = _modules()["api.js"]
    assert (
        "401" in api and "error.expired" in api and "error.offline" in api and "error.server" in api
    )
    css = (UI / "app.css").read_text(encoding="utf-8")
    assert "max-width: 640px" in css and "attr(data-label)" in css and ".sr-only" in css


def test_connect_page_shows_every_way_to_register_dlnet():
    src = _modules()["pages/connect.js"]
    for cmd in (
        "npx -y @winxkin/dlnet",
        "dlnet mcp --stdio",
        "podman run",
        "Authorization: Bearer",
    ):
        assert cmd in src, cmd
    d = _dicts()["en"]
    # @winxkin/dlnet is on npm since 2.7.0: the npx line no longer says it may be unpublished
    assert "connect.not_published" not in d and "@winxkin/dlnet" in d["connect.stdio_npx_note"]
    assert "not be published" not in d["connect.stdio_npx_note"]


def test_plan_codes_have_translations():
    """Warnings and paper statuses of `dlnet plan` reach the page as codes the UI translates."""
    src = (Path(__file__).resolve().parent.parent / "dlnet" / "plan.py").read_text(encoding="utf-8")
    d = _dicts()
    warns = set(re.findall(r'_warn\(\s*"(\w+)"', src))
    codes = set(re.findall(r'row\["code"\][^=]*= "(\w+)"', src)) | {"ok"}
    assert warns >= {"few_candidates", "untimed", "papers_skipped"} and codes >= {
        "ok",
        "level_a",
        "input",
        "fail",
    }
    assert {f"plan.warn.{w}" for w in warns} <= set(d["en"])
    assert {f"plan.status.{c}" for c in codes} <= set(d["en"])


def test_run_in_progress_shows_job_log_and_can_be_stopped(ui):
    import sys
    import time

    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    out = srv.app.ws.root / "runs" / "live"
    out.mkdir(parents=True)
    argv = [sys.executable, "-c", "import time; print('[search] rung 1', flush=True); time.sleep(60)",
            "design", "--data", "data/x.npz", "--budget", "5m"]  # fmt: skip
    job = srv.app.svc.jobs.submit("design", argv, out=out, title="design x")
    for _ in range(100):
        if srv.app.svc.jobs.log_tail(job, 1):
            break
        time.sleep(0.1)
    st, r = _req(port, "GET", "/api/runs", headers=tok)
    row = next(x for x in r["runs"] if x["name"] == "live")
    assert row["status"] == "running" and row["job_id"] == job.id and "rung 1" in row["progress"]
    assert row["command"][-4:] == ["--data", "data/x.npz", "--budget", "5m"]
    st, d = _req(port, "GET", "/api/run/live", headers=tok)
    assert st == 200 and d["board"] is None and any("rung 1" in line for line in d["log"])
    st, c = _req(port, "POST", "/api/tool/dlnet_cancel", {"job_id": job.id}, tok)
    assert st == 200 and c["result"]["status"] == "cancelled"
    assert _req(port, "GET", "/api/nothing", headers=tok)[0] == 404


def test_bad_state_file_and_requests(ui, tmp_path, monkeypatch):
    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    ui_server.state_file().write_text("{not json")
    assert ui_server.load_state() == {}
    st, s = _req(port, "GET", "/api/state", headers=tok)
    assert st == 200 and s["recent"] == []
    assert _req(port, "POST", "/api/workspace", b"[1, 2]", tok)[0] == 400  # not an object
    assert _req(port, "POST", "/api/workspace", b"{bad", tok)[0] == 400
    assert _req(port, "GET", f"/api/browse?path={tmp_path / 'nope'}", headers=tok)[0] == 400
    assert _req(port, "PUT", "/files/data/z.bin", b"", {**tok, "Content-Length": "-1"})[0] == 400


def test_ui_command_starts_and_stops(tmp_path, monkeypatch, capsys):
    from dlnet import cli

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    opened = []
    monkeypatch.setattr(ui_server.webbrowser, "open", opened.append)

    def stop(self):
        raise KeyboardInterrupt

    monkeypatch.setattr(ui_server.Server, "serve_forever", stop)
    assert cli.main(["ui", "--workspace", str(tmp_path / "w"), "--port", "0"]) == 0
    err = capsys.readouterr().err
    assert (
        "[ui] DLNet" in err
        and "stopping" in err
        and opened
        and opened[0].startswith("http://127.0.0.1:")
    )
    # the next start opens the last workspace; a port in use is reported, not a traceback
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        assert cli.main(["ui", "--port", str(busy), "--no-browser"]) == 2
    assert "is in use by" in capsys.readouterr().err
    # an address this machine does not have: the bind itself fails
    assert cli.main(["ui", "--bind", "203.0.113.9", "--port", "0", "--no-browser"]) == 2
    assert "cannot listen" in capsys.readouterr().err
    assert ui_server.load_state()["recent"][0] == str((tmp_path / "w").resolve())


def test_failed_run_row_carries_reason_and_times(ui):
    import sys
    import time

    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    out = srv.app.ws.root / "runs" / "broken"
    out.mkdir(parents=True)
    argv = [sys.executable, "-c", "print('start'); raise SystemExit('no usable target column')",
            "design", "--data", "data/x.csv"]  # fmt: skip
    job = srv.app.svc.jobs.submit("design", argv, out=out, title="design x")
    for _ in range(100):
        if srv.app.svc.jobs.get(job.id).status == "failed":
            break
        time.sleep(0.1)
    _, r = _req(port, "GET", "/api/runs", headers=tok)
    row = next(x for x in r["runs"] if x["name"] == "broken")
    assert row["status"] == "failed" and "no usable target column" in row["reason"]
    assert row["started"] and row["finished"]


def test_journey_modules_are_wired():
    mods = _modules()
    assert "dlnet_explain" in mods["pages/run.js"] and "dlnet_compare" in mods["compare.js"]
    assert "picker" in mods["pages/models.js"] and "picker" in mods["pages/run.js"]
    assert "input,label" in mods["components.js"]  # a checkbox never triggers row navigation
    assert "parseCommand" in mods["pages/new.js"] and "BUDGET_RE" in mods["pages/new.js"]


# ----------------------------------------------------------------------------- polish


def test_every_command_has_a_renderable_form_or_a_where_hint():
    """The Commands page builds a form from cli_schema for each subcommand. A new CLI command (update,
    quickstart, doctor, info, completion ...) must give the form what it needs, or the page breaks."""
    from dlnet import cli_schema

    d = _dicts()["en"]
    kinds = {"bool", "yesno", "int", "float", "list", "str"}
    cmds = cli_schema.commands()
    assert {"design", "plan"} <= {c["name"] for c in cmds}
    for c in cmds:
        assert c["name"] and "help" in c
        if "managed" in c:
            assert f"cmd.where.{c['name']}" in d, f"managed command {c['name']} needs cmd.where.*"
            continue
        for o in c["options"]:
            assert o["dest"] and o["kind"] in kinds, (c["name"], o)
            assert o["positional"] or o["flag"].startswith("-")
            if o["choices"]:
                assert all(isinstance(x, str) for x in o["choices"])
        required = [o for o in c["options"] if o["required"]]
        if not required:  # an empty form must turn into a valid command line
            assert isinstance(cli_schema.argv(c["name"], {}), list)


def test_update_check_runs_the_command_and_degrades(ui):
    """What the command really prints is in test_regression.py (test_bug_031_*)."""
    srv, _ = ui
    app = srv.app
    seen = []
    assert app.update_check(lambda argv: seen.append(argv) or (2, ""))["available"] is False
    assert seen[0][-3:] == ["update", "--check", "--json"]
    for bad in [
        (2, ""),
        (0, ""),
        (0, "not json"),
        (0, "[1]"),
        (0, '{"x": 1}'),
        (2, '{"status": 1}'),
    ]:
        r = app.update_check(lambda argv, bad=bad: bad)
        assert r["available"] is False and r["message"]

    def boom(argv):
        raise OSError("no python")

    assert "no python" in app.update_check(boom)["message"]


def test_update_check_endpoint_only_answers_a_post(ui, monkeypatch):
    srv, port = ui
    tok = {"X-DLNet-Token": srv.app.token}
    monkeypatch.setattr(ui_app, "_run_update_check", lambda argv: (2, ""))
    st, r = _req(port, "POST", "/api/update/check", {}, tok)
    assert st == 200 and r["available"] is False
    assert _req(port, "GET", "/api/update/check", headers=tok)[0] == 404
    assert _req(port, "POST", "/api/update/check", {})[0] == 401


def test_run_update_check_runs_a_subprocess():
    import sys

    code, out = ui_server._run_update_check([sys.executable, "-c", "print('hi')"])
    assert code == 0 and out.strip() == "hi"


def test_state_carries_the_running_job_count(ui):
    srv, port = ui
    _, s = _req(port, "GET", "/api/state", headers={"X-DLNet-Token": srv.app.token})
    assert s["jobs_running"] == 0


def test_pages_use_no_inline_styles_and_chart_colours_follow_the_theme():
    js = _js()
    assert not re.findall(r'style["\']?\s*[:=]\s*"(?!--min)', js), "inline style in ui/js"
    assert "#1F5FD1" not in (UI / "js" / "charts.js").read_text(encoding="utf-8")
    css = (UI / "app.css").read_text(encoding="utf-8")
    for i in range(1, 7):
        assert css.count(f"--c{i}:") == 3  # light, dark (auto) and dark (manual)
        assert f".swatch-{i - 1} " in css


def test_polling_is_idle_aware_and_tables_are_capped():
    mods = _modules()
    assert mods["chrome.js"].count('api("GET"') == 2 and "/api/jobs" not in mods["chrome.js"]
    assert "everyWhenBusy" in mods["core.js"] and "clearTimers" in mods["router.js"]
    for page in ("lab", "jobs", "connect"):
        assert "everyWhenBusy" in mods[f"pages/{page}.js"], page
    assert "ROW_CAP = 200" in mods["components.js"]
    for page in ("runs", "models"):
        assert "moreRow" in mods[f"pages/{page}.js"]
    assert 'class: "skeleton"' in mods["router.js"]


def test_icons_are_not_duplicated():
    from collections import Counter

    src = (UI / "js" / "core.js").read_text(encoding="utf-8")
    body = src.split("export const ICONS = {")[1].split("\n};")[0]
    shapes = Counter(re.sub(r"^\s*\w+:", "", ln) for ln in body.splitlines() if ln.strip())
    assert max(shapes.values()) == 1


def test_first_run_card_is_wired_to_the_start_endpoints_and_is_accessible():
    card = _modules()["pages/first_run.js"]
    for ep in (
        "/api/start",
        "/api/start/checks",
        "/api/start/samples",
        "/api/start/profile",
        "/api/start/run",
    ):
        assert f'"{ep}"' in card, ep
    assert "firstRunCard" in _modules()["pages/home.js"]  # the card is on Home
    assert "reopenFirstRun" in _modules()["pages/system.js"]  # System shows it again
    assert 'role: "status"' in card and "aria-live" in card and 'role: "alert"' in card
    assert "firstrun.state.todo" in card and "results.focus()" in card  # state as text; focus moves
    assert 'type: "button"' in card and "onclick" in card


def test_first_run_card_resumes_a_job_after_a_reload_and_guides_an_empty_file_list():
    card = _modules()["pages/first_run.js"]
    assert "st.job" in card  # the job of /api/start is read on load
    for status in ('"queued"', '"running"', '"failed"', '"lost"', '"cancelled"', '"succeeded"'):
        assert status in card, status
    assert (
        "watch(" in card and card.count("watch(") >= 2
    )  # one polling loop for a new and a resumed job
    assert "firstrun.no_files" in card and "firstrun.upload_link" in card
    assert "fileSel.disabled" in card  # no file: nothing to pick, the hint says where to upload


def test_first_run_card_offers_cubes_and_folders_of_pictures_and_recordings():
    from dlnet.importers import audio, images

    card = _modules()["pages/first_run.js"]
    assert "userFiles().then(readable)" in card
    offered = re.search(r"const FOLDER_EXT = (\[.*?\]);", card).group(1)
    assert set(json.loads(offered)) <= images._PLAIN_IMAGE_EXTS | audio.WAV_EXTS
    assert ".tif" in re.search(r"const CUBE_EXT = (\[.*?\]);", card).group(1)
