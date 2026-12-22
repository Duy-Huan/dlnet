"""Dashboard Toolbox page: the read-only /api/toolbox/* routes, the SVG sanitiser, the sample data of
every plot, and the wiring of the page (tree, search, detail, copy as code, live preview)."""
# ruff: noqa: F811

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from test_ui import _req, ui  # noqa: F401  (fixture used by name)

from dlnet import toolbox, ui_toolbox
from dlnet.toolbox import plot

UI = Path(__file__).resolve().parent.parent / "dlnet" / "ui"
DIRTY = (
    '<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" '
    'viewBox="0 0 10 10" onload="alert(1)">'
    "<title>t</title><style>svg{color:red}</style><script>alert(1)</script>"
    "<foreignObject><div>x</div></foreignObject>"
    '<a xlink:href="javascript:alert(1)"><text x="1" y="2" onclick="x()">hi</text></a>'
    '<use href="#ok"/><use href="http://evil/x.svg#a"/>'
    '<rect width="3" height="3" fill="var(--dlnet-bg)" style="fill:url(http://evil/)"/>'
    '<image href="data:image/png;base64,AAAA"/>'
    "</svg>"
)


def _get(ui, path):
    srv, port = ui
    return _req(port, "GET", path, headers={"X-DLNet-Token": srv.app.token})


# ----------------------------------------------------------------------------- sanitiser


def test_sanitiser_removes_scripts_handlers_styles_and_external_references():
    out = ui_toolbox.sanitize_svg(DIRTY)
    low = out.lower()
    for bad in ("<script", "onload", "onclick", "javascript", "foreignobject", "<style", "evil",
                "<image", "alert"):  # fmt: skip
        assert bad not in low, bad
    assert 'href="#ok"' in out and "<rect" in out and "var(--dlnet-bg)" in out
    assert "<text" in out and "hi" in out and out.startswith("<svg")


def test_sanitiser_refuses_what_is_not_svg():
    for bad in ("<html><body/></html>", "not xml at all", ""):
        with pytest.raises(ValueError):
            ui_toolbox.sanitize_svg(bad)


def test_sanitiser_keeps_every_real_plot_intact():
    for name in ui_toolbox.PLOT_NAMES:
        fig = ui_toolbox.sample_figure(name)
        out = ui_toolbox.sanitize_svg(fig.svg)
        assert "<script" not in out and "<style" not in out and "onload" not in out
        assert out.count("<") > 10, name


# ----------------------------------------------------------------------------- catalog


def test_every_plot_has_sample_data_an_example_and_a_figure():
    assert set(ui_toolbox.PLOT_NAMES) == set(plot.PLOTS)
    for name in ui_toolbox.PLOT_NAMES:
        fig = ui_toolbox.sample_figure(name)
        assert fig.svg.startswith("<svg") and fig.caption
        code = ui_toolbox.plot_example(name)
        ns: dict = {}
        exec(compile(code, name, "exec"), ns)  # noqa: S102 - the copied code runs as it is
        assert ns["fig"].svg == fig.svg
        assert f"from dlnet.toolbox.plot import {name}" in code


def test_catalog_lists_hsi_and_plot_domains(ui):
    st, r = _get(ui, "/api/toolbox")
    assert st == 200
    doms = {d["name"]: d["count"] for d in r["domains"]}
    assert doms["plot"] == len(plot.PLOTS) and doms["hsi"] == len(toolbox.list_entries("hsi"))
    assert r["total"] == len(r["functions"]) == sum(doms.values())
    plots = [f for f in r["functions"] if f["domain"] == "plot"]
    assert {f["name"] for f in plots} == {f"plot.{n}" for n in plot.PLOTS}
    assert all(f["summary"] and f["preview"] for f in plots)
    assert not any(f["preview"] for f in r["functions"] if f["domain"] == "hsi")


def test_catalog_filters_by_domain_and_search(ui):
    st, r = _get(ui, "/api/toolbox?domain=plot")
    assert st == 200 and {f["domain"] for f in r["functions"]} == {"plot"}
    assert [d["name"] for d in r["domains"]] == ["hsi", "plot"]  # counts stay for the whole tree
    st, r = _get(ui, "/api/toolbox?q=confusion")
    assert [f["name"] for f in r["functions"]] == ["plot.confusion_matrix"]
    st, r = _get(ui, "/api/toolbox?q=" + toolbox.list_entries("hsi")[0].name.split(".")[-1])
    assert r["total"] >= 1 and any(f["domain"] == "hsi" for f in r["functions"])
    st, r = _get(ui, "/api/toolbox?q=zzzz-nothing-matches")
    assert st == 200 and r["functions"] == [] and r["total"] == 0


def test_detail_of_a_registry_function(ui):
    entry = toolbox.list_entries("hsi")[0]
    st, r = _get(ui, "/api/toolbox/fn?name=" + entry.name)
    assert st == 200
    f = r["function"]
    assert f["name"] == entry.name and f["domain"] == "hsi" and f["preview"] is False
    assert f["signature"] == entry.signature and f["doc"] == entry.doc
    assert f["example"] == entry.example and f["citation"] == entry.citation


def test_detail_of_a_plot_function_has_citation_docstring_and_example(ui):
    st, r = _get(ui, "/api/toolbox/fn?name=plot.cd_diagram")
    f = r["function"]
    assert st == 200 and f["domain"] == "plot" and f["preview"] is True
    assert f["signature"].startswith("cd_diagram(") and "Nemenyi" in f["doc"]
    assert "Demsar" in f["citation"] or "Dem" in f["citation"]
    assert "fig = cd_diagram(" in f["example"] and f["summary"]
    st, r = _get(ui, "/api/toolbox/fn?name=plot.roc_curve")
    assert "Fawcett" in r["function"]["citation"]
    st, r = _get(ui, "/api/toolbox/fn?name=plot.ranking_bars")
    assert r["function"]["citation"] == ""  # nothing is invented where the code names no paper


def test_unknown_or_missing_names_are_refused(ui):
    for q in ("name=nope.nothing", "name=plot.nothing", "name=", ""):
        st, r = _get(ui, "/api/toolbox/fn?" + q)
        assert st in (400, 404) and "error" in r, q
        st, r = _get(ui, "/api/toolbox/preview?" + q)
        assert st in (400, 404) and "error" in r, q


def test_a_unique_short_name_of_a_registry_function_resolves(ui):
    name = toolbox.list_entries("hsi")[0].name.split(".")[-1]
    st, r = _get(ui, "/api/toolbox/fn?name=" + name)
    assert st == 200 and r["function"]["name"].endswith(name)


# ----------------------------------------------------------------------------- preview


def test_preview_of_every_plot_is_a_clean_svg_with_a_caption(ui):
    for name in plot.PLOTS:
        st, r = _get(ui, f"/api/toolbox/preview?name=plot.{name}")
        assert st == 200, name
        assert r["name"] == f"plot.{name}" and r["caption"]
        assert (
            r["svg"].startswith("<svg") and "<script" not in r["svg"] and "<style" not in r["svg"]
        )


def test_preview_is_only_for_plot_functions(ui):
    entry = toolbox.list_entries("hsi")[0]
    st, r = _get(ui, "/api/toolbox/preview?name=" + entry.name)
    assert st in (400, 404) and "error" in r


def test_preview_accepts_the_short_plot_name(ui):
    st, r = _get(ui, "/api/toolbox/preview?name=confusion_matrix")
    assert st == 200 and r["name"] == "plot.confusion_matrix"


# ----------------------------------------------------------------------------- results tabs


def _make_run(srv, name="demo"):
    run = srv.app.ws.root / "runs" / name
    run.mkdir(parents=True)
    board = {"task": "classification", "metric": "accuracy", "verdict": {"beats_reference": True},
             "top_k": [{"rank": 1, "name": "top1_cnn", "params": 1000, "val_mean": 0.9, "val_std": 0.01,
                        "n_runs": 3, "test": {"score": 0.88}, "test_std": 0.01},
                       {"rank": 2, "name": "top2_mlp", "params": 800, "val_mean": 0.85, "val_std": 0.02,
                        "n_runs": 3, "test": {"score": 0.83}, "test_std": 0.02}],
             "reference": [{"name": "logreg", "val": 0.7, "test": {"score": 0.69}}], "papers": []}  # fmt: skip
    (run / "leaderboard.json").write_text(json.dumps(board))
    return run


def test_run_plot_renders_ranking_bars_from_a_run(ui):
    srv, _ = ui
    _make_run(srv)
    st, r = _get(ui, "/api/toolbox/run_plot?run=demo&name=ranking_bars")
    assert st == 200 and "top1_cnn" in r["svg"] and r["caption"]
    assert "<script" not in r["svg"] and "<style" not in r["svg"]


def test_run_plot_confusion_uses_the_stored_matrix_when_there_is_one(ui):
    srv, _ = ui
    run = _make_run(srv)
    st, r = _get(ui, "/api/toolbox/run_plot?run=demo&name=confusion_matrix")
    assert st == 200 and r["svg"] is None and r["missing"] == "confusion.json"
    (run / "confusion.json").write_text(
        json.dumps({"y_true": [0, 1, 1, 0], "y_pred": [0, 1, 0, 0], "labels": ["a", "b"]})
    )
    st, r = _get(ui, "/api/toolbox/run_plot?run=demo&name=confusion_matrix")
    assert st == 200 and r["missing"] is None and ">a<" in r["svg"] and r["caption"]


def test_run_plot_refuses_bad_input(ui):
    srv, _ = ui
    _make_run(srv)
    for q in ("run=nope&name=ranking_bars", "run=..%2F..&name=ranking_bars", "run=demo&name=roc_curve",
              "run=demo&name=", "run=&name=ranking_bars"):  # fmt: skip
        st, r = _get(ui, "/api/toolbox/run_plot?" + q)
        assert st in (400, 404) and "error" in r, q


def test_run_plot_with_a_broken_confusion_file_is_a_clean_error(ui):
    srv, _ = ui
    run = _make_run(srv)
    (run / "confusion.json").write_text('{"y_true": [0]}')
    st, r = _get(ui, "/api/toolbox/run_plot?run=demo&name=confusion_matrix")
    assert st in (400, 404) and "confusion.json" in r["error"]
    (run / "confusion.json").write_text("not json")
    assert _get(ui, "/api/toolbox/run_plot?run=demo&name=confusion_matrix")[0] in (400, 404)


def test_run_plot_without_a_leaderboard_is_a_clean_error(ui):
    srv, _ = ui
    (srv.app.ws.root / "runs" / "empty").mkdir(parents=True)
    st, r = _get(ui, "/api/toolbox/run_plot?run=empty&name=ranking_bars")
    assert st in (400, 404) and "leaderboard" in r["error"]


def test_routes_need_the_token(ui):
    _, port = ui
    for p in ("/api/toolbox", "/api/toolbox/fn?name=plot.cd_diagram", "/api/toolbox/preview?name=roc_curve",
              "/api/toolbox/run_plot?run=demo&name=ranking_bars"):  # fmt: skip
        assert _req(port, "GET", p)[0] == 401


# ----------------------------------------------------------------------------- the page


def _js(name):
    return (UI / "js" / name).read_text(encoding="utf-8")


def test_toolbox_page_replaces_the_placeholder_and_keeps_the_other_tabs():
    router = _js("router.js")
    assert re.search(r'"toolbox": \{ view: viewToolbox,', router)
    assert 'viewComing("toolbox")' not in router
    for tab in ("toolbox/trials", "toolbox/jobs", "toolbox/commands"):
        assert f'"{tab}": {{' in router and f'key: "{tab}"' in router
    assert 'key: "toolbox", href: "#/toolbox"' in router
    assert "toolbox: () =>" not in _js("pages/coming.js")


def test_toolbox_page_wires_tree_search_detail_copy_and_preview():
    src = _js("pages/toolbox.js")
    for needle in ("/api/toolbox", "/api/toolbox/fn", "/api/toolbox/preview", 'role: "tree"',
                   'role: "treeitem"', "aria-expanded", 'type: "search"', "copy(", "plotFigure"):  # fmt: skip
        assert needle in src, needle
    assert "ArrowDown" in src and "ArrowUp" in src  # the tree is keyboard reachable


def test_results_run_page_reuses_the_plot_functions():
    src = _js("pages/run.js")
    assert "/api/toolbox/run_plot" in src and "plotFigure" in src
    for key in ("diagram", "curves", "confusion", "report", "code"):  # nothing regressed
        assert f'["{key}", t("run.tab.{key}")' in src
    assert '"ranking"' in src and "run.tab.ranking" in src


def test_plot_preview_css_defines_theme_aware_chart_variables():
    css = (UI / "app.css").read_text(encoding="utf-8")
    block = css.split(".plot-preview", 1)[1]
    for var in ("--dlnet-bg", "--dlnet-fg", "--dlnet-muted", "--dlnet-grid", "--dlnet-axis",
                "--dlnet-band", "--dlnet-panel", "--dlnet-font"):  # fmt: skip
        assert var in block, var
    for cls in (".title", ".axis-label", ".tick", ".label", ".muted", ".grid", ".axis"):
        assert f".plot-preview {cls}" in css, cls


def test_plot_figures_are_parsed_never_assigned_as_html():
    comp = _js("components.js")
    body = comp.split("export function plotFigure", 1)[1]
    assert "DOMParser" in body and "importNode" in body and "innerHTML" not in body
    assert "innerHTML" not in "".join(p.read_text() for p in (UI / "js").rglob("*.js"))
