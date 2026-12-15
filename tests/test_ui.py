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

from dlnet import ui_server

UI = Path(__file__).resolve().parent.parent / "dlnet" / "ui"
# keys built at run time in ui/js/**: "<prefix>" + value; every key with the prefix counts as used
DYNAMIC = (
    "kind.",
    "status.",
    "theme.",
    "tool.",
    "verdict.",
    "origin.",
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
    for page in ("js/main.js", "js/core.js", "js/router.js", "js/pages/start.js"):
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
    assert {"pages/start.js", "pages/runs.js", "pages/run.js", "pages/models.js", "pages/model.js",
            "pages/lab.js", "pages/jobs.js", "pages/files.js", "pages/connect.js",
            "pages/system.js", "pages/new.js", "pages/workspace.js"} <= pages  # fmt: skip
    assert not (UI / "app.js").exists()
    html = (UI / "index.html").read_text(encoding="utf-8")
    assert '<script type="module" src="/static/js/main.js">' in html


def test_navigation_has_five_sections_and_old_hashes_redirect():
    html = (UI / "index.html").read_text(encoding="utf-8")
    assert re.findall(r'data-nav="(\w+)"', html) == ["start", "designs", "lab", "files", "connect"]
    router = _modules()["router.js"]
    for old, new in {"overview": "start", "runs": "designs", "run": "designs/run", "models": "designs/models",
                     "model": "designs/model", "jobs": "lab/jobs", "commands": "lab/commands",
                     "ai": "connect", "system": "connect/system", "new": "start/new",
                     "workspace": "start/workspace"}.items():  # fmt: skip
        assert f'{old}: "{new}"' in router or f'"{old}": "{new}"' in router, old
    for key in ("start", "start/new", "designs", "designs/run", "designs/models", "designs/model", "lab",
                "lab/jobs", "lab/commands", "files", "connect", "connect/system"):  # fmt: skip
        assert f'"{key}": {{' in router, key
    assert "notFound" in router and "notfound.title" in router  # an unknown route is a real page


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
    for cmd in ("npx -y dlnet-mcp", "dlnet mcp --stdio", "podman run", "Authorization: Bearer"):
        assert cmd in src, cmd
    d = _dicts()["en"]
    assert (
        "published" in d["connect.not_published"]
    )  # the npx line is labelled as maybe not published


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
