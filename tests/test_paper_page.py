"""Results > Paper: the table, LaTeX, CSV, caption, figure and commands of a suite or a benchmark
(`benchmark_suite_paper.py`, `benchmark_suite_source.py`, `toolbox/plot/scenes.py`), the endpoints
(`ui_paper.py`) and the page (`ui/js/pages/paper.js`)."""

from __future__ import annotations

import base64
import csv
import io
import json
import os
import re
import types

import numpy as np
import pytest
import test_claims as made
import test_ui as _test_ui
import yaml

from dlnet import benchmark, cli, service, trials, ui_paper, ui_routes
from dlnet import benchmark_suite as bsu
from dlnet import benchmark_suite_paper as paper
from dlnet import benchmark_suite_source as source
from dlnet import benchmark_suite_stats as suite_stats
from dlnet import benchmark_suite_view as view
from dlnet.benchmark_model import sha256
from dlnet.gitops import project
from dlnet.service import ServiceError
from dlnet.toolbox.plot.scenes import scene_differences

NET = """import torch
from torch.nn import functional as F
class Net(torch.nn.Module):
    def __init__(self, in_dim, out_dim, scale=2, width=4):
        super().__init__()
        self.scale = scale
        self.f = torch.nn.Conv2d(in_dim, out_dim, 3, padding=1)
    def forward(self, x):
        return self.f(F.interpolate(x, scale_factor=self.scale, mode="bicubic"))
"""
DOC = {
    "name": "tiny", "plugin": "hsi_sr",
    "scenes": [{"name": n, "file": f"data/{n}.npz", "cube_key": "hr"} for n in "ab"],
    "conditions": {"x2": {"sr_patch": 16, "scale": 2}, "x4": {"sr_patch": 16, "degrade": "gauss", "noise_snr": 25}},
    "models": [{"file": "models/net.py:Net", "args": {"width": 4}}],
    "baselines": [{"family": "edsr", "width": 8, "depth": 1}],
    "epochs": 1, "seeds": 3, "lr": [0.001], "device": "cpu", "amp": "off",
}  # fmt: skip


def suite(n=2, scores=None, **kw):
    """A made-up suite of `n` scenes; the gap to edsr grows with the scene."""
    cells = [made.cell(f"s{i}", c, scores or {"net.py:Net": 33.0, "edsr": 32.5 - i / 10, "bicubic": 28.0})
             for i in range(n) for c in made.CONDITIONS]  # fmt: skip
    g = made.suite(kw.pop("cells", cells), plugin="hsi_sr", seeds=3, **kw)
    for c in g["cells"]:
        c["result"]["data_sha256"] = {"data": "abc"}
    return g


# ------------------------------------------------------------------ the table


def test_the_table_starts_with_test_and_the_metric_that_decides():
    g = suite()
    sel = paper.select(g)
    assert sel == {"part": "test", "methods": ["net.py:Net", "edsr", "bicubic"], "metrics": ["psnr"], "conditions": ["x2", "x4"]}  # fmt: skip
    t = paper.table(g, sel)
    assert t["heads"] == [[("s0", 1), ("s1", 1)]] and [b["title"] for b in t["blocks"]] == ["x2", "x4"]  # fmt: skip
    rows = t["blocks"][0]["rows"]
    assert rows[0] == {"name": "net.py:Net", "kind": "yours", "cells": [{"text": "33.00 ± 0.10", "place": 0}] * 2}  # fmt: skip
    assert rows[1]["cells"][1] == {"text": "32.40 ± 0.10", "place": 1}
    assert rows[2]["cells"][0]["place"] is None and t["hidden"] == []


def test_methods_in_the_order_asked_and_a_good_one_left_out_is_named():
    g = suite()
    sel = paper.select(
        g, methods=["bicubic", "edsr", "bicubic"], metrics=["sam", "psnr"], part="val"
    )
    assert sel["methods"] == ["bicubic", "edsr"] and sel["metrics"] == ["psnr", "sam"]
    t = paper.table(g, sel)
    assert t["hidden"] == ["net.py:Net"] and t["blocks"][0]["title"] == "x2, PSNR ↑"
    assert [r["cells"][0]["place"] for r in t["blocks"][1]["rows"]] == [
        1,
        0,
    ]  # SAM: lower is better
    assert "% left out, and among the two best somewhere: net.py:Net" in paper.latex_text(g, sel)
    said = paper.caption(g, sel)
    assert said.startswith("Validation scores on s0, s1: PSNR (dB, higher is better), SAM (degrees, lower is better).")  # fmt: skip
    assert "so they are a little optimistic" in said


@pytest.mark.parametrize(
    ("asked", "says"),
    [
        ({"part": "train"}, "test or val"),
        ({"metrics": ["fid"]}, "no metric 'fid' in this table. It has: psnr, sam"),
        ({"conditions": ["x9"]}, "no condition 'x9'"),
        ({"methods": ["mst"]}, "no method 'mst'"),
    ],
)
def test_a_choice_the_suite_does_not_have_says_what_it_has(asked, says):
    with pytest.raises(ServiceError, match=re.escape(says)) as e:
        paper.select(suite(), **asked)
    assert e.value.error_id == "E-ARGS-INVALID"


def test_one_scene_has_its_conditions_and_metrics_as_columns():
    g = suite(1)
    t = paper.table(g, paper.select(g, metrics=["psnr", "sam"]))
    assert t["heads"] == [[("x2", 2), ("x4", 2)], [("PSNR ↑", 1), ("SAM ↓", 1)] * 2]
    tex = paper.latex_text(g, paper.select(g, metrics=["psnr", "sam"]))
    assert r" & \multicolumn{2}{c}{x2} & \multicolumn{2}{c}{x4} \\" in tex
    assert r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}" in tex and r"\footnotesize" in tex
    head = paper.csv_text(g, paper.select(g, metrics=["psnr", "sam"])).splitlines()[0]
    assert head.startswith('condition,metric,method,"x2, PSNR","x2, PSNR sd","x2, SAM"')
    one = paper.table(g, paper.select(g, conditions=["x4"]))
    assert one["heads"] == [[("s0", 1)]] and one["blocks"][0]["title"] == ""
    many = [made.cell("s0", f"c{i}") for i in range(7)]  # too wide for a page: a block for each
    g = suite(cells=many, conditions={f"c{i}": {} for i in range(7)})
    t = paper.table(g, paper.select(g))
    assert len(t["blocks"]) == 7 and t["blocks"][6]["title"] == "c6"


def test_latex_and_csv_hold_exactly_the_table_of_the_page():
    g = suite(2, {"net.py:Net": 33.0, "edsr_50%": 33.5, "bicubic": 28.0})
    g["cells"][0]["result"]["methods"][2]["test"] = {}  # one score is missing
    sel = paper.select(g)
    t, tex = paper.table(g, sel), paper.latex_text(g, sel)
    assert (
        r"edsr\_50\%" in tex and r"\textbf{33.50 $\pm$ 0.10}" in tex and r"\underline{33.00" in tex
    )
    assert tex.count(r"\begin{table") == tex.count(r"\end{table") == 1 and "resizebox" not in tex
    assert r"bicubic & -- & 28.00" in tex and r"\caption{Test scores on s0, s1: PSNR (dB" in tex
    body = [ln for ln in tex.splitlines() if ln.count("&") == 2 and "Method" not in ln]
    assert len(body) == sum(len(b["rows"]) for b in t["blocks"])
    rows = list(csv.DictReader(io.StringIO(paper.csv_text(g, sel))))
    assert rows[0] == {"condition": "x2", "metric": "PSNR", "method": "net.py:Net", "s0": "33.00", "s0 sd": "0.10", "s1": "33.00", "s1 sd": "0.10"}  # fmt: skip
    assert rows[2]["s0"] == "" and len(rows) == 6
    # five scenes fit between margins of one inch and in a two-column journal, compiled with pdflatex
    for n, font in ((3, ""), (4, r"\footnotesize"), (5, r"\scriptsize")):
        text = paper.latex_text(suite(n), paper.select(suite(n)))
        assert font in text and ("size" in text) == bool(font)


def test_the_caption_says_how_the_networks_were_trained():
    g = suite(conditions={"x2": {}, "x4": {"scale": 4, "ms": True, "off": False}})
    said = paper.caption(g, paper.select(g))
    assert "Conditions: x2 (scale 2); x4 (scale 4, ms)." in said  # the default scale is said, too
    assert "50 epochs, mean ± standard deviation over 3 seeds" in said
    assert "The epoch and the learning rate were chosen on validation; test took no part." in said
    assert "Bold: the best of the methods shown" in said
    plain = suite(1, conditions={"x2": {}, "x4": {}}, lr="recipe")
    plain["spec"]["plugin"] = "hsi"
    said = paper.caption(plain, paper.select(plain, conditions=["x2"]))
    plain["spec"]["conditions"] = {"x2": {}, "": {}}
    assert "Condition" not in paper.caption(plain, {**paper.select(plain), "conditions": [""]})
    assert "Condition: x2." in said and "The epoch was chosen on validation" in said


# ------------------------------------------------------------------ the figure


def test_the_interval_is_the_one_of_the_signed_rank_test():
    """Hollander and Wolfe (1999), example 3.1 to 3.3: the depression scale of nine patients."""
    x = np.array([1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30])
    y = np.array([0.878, 0.647, 0.598, 2.05, 1.06, 1.29, 1.06, 3.14, 1.29])
    got = suite_stats.interval(y - x)
    assert got["estimate"] == pytest.approx(-0.46, abs=5e-4)
    assert (got["low"], got["high"]) == pytest.approx((-0.786, -0.010), abs=5e-4)
    assert got["level"] == pytest.approx(0.961, abs=5e-4) and got["n"] == 9
    six = suite_stats.interval([1, 2, 3, 4, 5, 6])
    assert (six["low"], six["high"], six["level"]) == (1, 6, 1 - 2 / 64)
    five = suite_stats.interval([1, 2, 3, 4, 5])
    assert five["estimate"] == 3 and five["low"] is five["high"] is five["level"] is None


def test_interval_and_test_never_contradict():
    rng = np.random.default_rng(0)
    for n in (6, 7, 9, 12):
        for _ in range(40):
            d = rng.normal(0.6, 1, n)
            res = suite_stats.interval(d)
            assert (res["low"] > 0 or res["high"] < 0) == (suite_stats.wilcoxon(d)["p"] <= 0.05)


def test_the_figure_has_a_mark_per_cell_and_a_line_from_six_scenes_on():
    g = suite(6)
    fig = paper.figure(g, paper.select(g))
    rows = fig.data()["rows"]
    assert [r["name"] for r in rows] == ["edsr", "bicubic"] and len(rows[0]["marks"]) == 12
    assert rows[0]["marks"][0]["diff"] == pytest.approx(0.5) and rows[0]["marks"][0]["sure"]
    assert rows[0]["low"] == pytest.approx(0.5) and rows[0]["high"] == pytest.approx(1.0)
    assert "(96.9%)" in fig.caption and "No interval" not in fig.caption and "+0.75 [+0.50, +1.00]" in fig.svg  # fmt: skip
    few = suite(5)
    fig = paper.figure(few, paper.select(few))
    assert fig.data()["rows"][0]["low"] is None and "fewer than 6 scenes" in fig.caption
    assert "ahead in 10 of 10" in fig.svg
    sam = paper.figure(few, paper.select(few, metrics=["sam"]))  # no paired record of this score
    assert all(m["sure"] is None for r in sam.data()["rows"] for m in r["marks"])
    assert "Filled" not in sam.caption and "ahead in 10 of 10" in sam.svg  # lower is better


def test_the_figure_draws_only_the_best_classical_method_and_what_has_a_pair():
    g = suite(2, {"net.py:Net": 33.0, "edsr": 32.0, "bicubic": 28.0})
    for c in g["cells"]:
        c["result"]["methods"].append(made.method("nearest", 20.0, "reference"))
    g = {**g, **bsu.summary(g["cells"])}
    g["cells"][0]["result"]["methods"][1]["test"] = {}
    for c in g["cells"][1:]:
        c["result"]["methods"][1]["versus"]["test"] = None
    rows = paper.figure(g, paper.select(g)).data()["rows"]
    assert [r["name"] for r in rows] == ["edsr", "bicubic"]
    assert len(rows[0]["marks"]) == 3 and all(m["sure"] is None for m in rows[0]["marks"])
    one = paper.figure(g, paper.select(g, conditions=["x4"])).data()["rows"]
    assert {m["condition"] for m in one[0]["marks"]} == {"x4"}
    late = {**g["cells"][0], "scene": "s9", "result": None}  # a cell without a result has no mark
    assert paper.figure({**g, "cells": [*g["cells"], late]}, paper.select(g)) is not None
    assert paper.figure(g, paper.select(g, methods=["net.py:Net"])) is None
    for c in g["cells"]:
        c["result"]["methods"][1]["test"] = {}
    assert [r["name"] for r in paper.figure(g, paper.select(g)).data()["rows"]] == ["bicubic"]


def _mark(diff, scene="a", condition="x2", **kw):
    return {"scene": scene, "condition": condition, "diff": diff, "sure": None, **kw}


def test_one_scene_shows_the_interval_over_its_samples():
    row = {"name": "edsr", "marks": [_mark(-0.4, sure=True, low=-0.6, high=-0.2)]}
    fig = scene_differences([row], own="Net", metric="PSNR", unit="dB")
    assert "−0.40 [−0.60, −0.20]" in fig.svg and "says nothing about other scenes" in fig.caption
    assert "difference in PSNR (dB)" in fig.svg
    two = {"name": "edsr", "marks": [*row["marks"], _mark(0.4, condition="x4")]}
    assert "ahead in 1 of 2" in scene_differences([two], own="Net", metric="PSNR").svg
    with pytest.raises(ValueError, match="at least one method"):
        scene_differences([], own="Net", metric="PSNR")


def test_every_condition_has_a_shape_of_its_own_and_a_long_legend_is_wrapped():
    names = [f"a-condition-with-a-long-name-{i}" for i in range(6)]
    marks = [_mark(i - 2.0, s, n, sure=s == "a") for i, n in enumerate(names) for s in "ab"]
    fig = scene_differences([{"name": "edsr", "marks": marks}], own="Net", metric="SAM", higher_is_better=False)  # fmt: skip
    assert fig.svg.count("<circle") and fig.svg.count("<polyline") > 4 and "Net better" in fig.svg
    lines = {re.search(r'y="([\d.]+)"', t)[1] for t in re.findall(r"<text[^>]*>a-condition[^<]*", fig.svg)}  # fmt: skip
    assert len(lines) >= 2
    assert fig.to_bytes("pdf").startswith(b"%PDF")
    same = scene_differences([{"name": "x", "marks": [_mark(0.0)]}], own="Net", metric="PSNR")
    assert "ahead in 0 of 1" in same.svg


# ------------------------------------------------------------------ where the numbers come from


class Space:
    """A workspace, what the endpoints see of it, and a suite whose cells have made-up results."""

    def __init__(self, root):
        self.ws = service.Workspace(root)
        self.jobs = service.Jobs(self.ws, 1)
        self.bench = benchmark.Benchmarks(trials.Trials(self.ws, self.jobs, any_folder=True))
        self.suites = bsu.Suites(self.bench)
        self.app = types.SimpleNamespace(
            ws=self.ws, svc=types.SimpleNamespace(benchmarks=self.bench)
        )
        self.root = root

    def freeze(self, doc=DOC, finished=True):
        (self.root / "data").mkdir(exist_ok=True)
        (self.root / "models").mkdir(exist_ok=True)
        (self.root / "models" / "net.py").write_text(NET)
        for i, n in enumerate("ab"):
            cube = np.random.default_rng(i).random((96, 64, 4), np.float32)
            np.savez(self.root / "data" / f"{n}.npz", hr=cube)
        (self.root / "tiny.yaml").write_text(yaml.safe_dump(doc, sort_keys=False))
        self.suites.freeze("tiny.yaml")
        if finished:
            self.finish()
        return self

    def finish(self):
        folder = self.bench.dir / "tiny"
        state = json.loads((folder / bsu.STATE).read_text())
        for scene in "ab":
            for condition in ("x2", "x4"):
                c = made.cell(scene, condition)["result"]
                name = f"{scene}.{condition}"
                c["about"] |= {"n": [9, 3, 3], "shape": [96, 64, 4]}
                c["about"]["made_of"] = {
                    "data": {"data": sha256(self.root / "data" / f"{scene}.npz")}
                }
                (folder / "cells" / name).mkdir(parents=True, exist_ok=True)
                (folder / "cells" / name / bsu.RESULT).write_text(json.dumps(c))
                state["cells"][name].update(status="done", benchmark=f"tiny.{name}")
        (folder / bsu.STATE).write_text(json.dumps(state))
        own = {"kind": "yours", "name": "net.py:Net", "user": {"files": {"net.py": sha256(self.root / "models" / "net.py")}}}  # fmt: skip
        (self.bench.dir / "tiny.a.x2").mkdir(exist_ok=True)
        (self.bench.dir / "tiny.a.x2" / "state.json").write_text(json.dumps({"nets": [own], "items": [], "package": "p", "data": "d", "seeds": [0], "epochs": 1, "status": "done", "id": "tiny.a.x2", "created": 1, "error": None}))  # fmt: skip


@pytest.fixture
def space(tmp_path):
    s = Space(tmp_path)
    yield s
    s.jobs.shutdown()


def test_a_scene_or_a_network_that_changed_is_found(space, monkeypatch):
    space.freeze()
    today = lambda: space.suites.get("tiny")["today"]
    assert today() == {"scene a": "same", "scene b": "same", "network models/net.py:Net": "same"}
    np.savez(space.root / "data" / "a.npz", hr=np.zeros((4, 4, 4)))
    (space.root / "data" / "b.npz").unlink()
    (space.root / "models" / "net.py").write_text(NET + "# edited\n")
    assert today() == {"scene a": "changed", "scene b": "missing", "network models/net.py:Net": "changed"}  # fmt: skip
    (space.root / "models" / "net.py").unlink()
    assert today()["network models/net.py:Net"] == "missing"
    assert source._now(space.ws, "../../etc/passwd") is None and source._now(space.ws, None) is None


def test_the_hash_of_a_file_is_read_once_until_it_is_written(tmp_path, monkeypatch):
    reads = []
    monkeypatch.setattr(source, "sha256_file", lambda p: reads.append(p) or str(len(reads)))
    f = tmp_path / "scene.mat"
    f.write_text("a")
    assert source.sha(f) == source.sha(f) == "1"
    f.write_text("other")
    assert source.sha(f) == "2"
    os.unlink(f)
    assert source.sha(f) is None


def test_the_commands_that_make_the_table_again(tmp_path):
    assert source.suite_commands("my", ".json") == ["dlnet benchmark suite check my.json", "dlnet benchmark suite run my.json", "dlnet benchmark suite export my"]  # fmt: skip
    (tmp_path / "runs" / "d").mkdir(parents=True)
    (tmp_path / "runs" / "d" / "leaderboard.json").write_text("{}")
    yours = {"kind": "yours", "name": "net.py:Net", "args": {"width": 8}, "lr_how": "searched", "lr": 1e-3}  # fmt: skip
    base = lambda src: {"kind": "baseline", "name": "x", "source": src, "lr_how": "searched"}
    state = {"id": "one two", "reference": {"package": "runs/d/top1"}, "data": "data/my scene.mat", "seeds": [0, 1, 2],
             "hparams": {"epochs": 50, "cube_key": "hr"}, "grid": [1e-4, 1e-3],
             "nets": [yours, base("runs/d/top1"), base("runs/d/top2"), base("other/pkg"), {"kind": "reference", "name": "svm", "lr_how": None}]}  # fmt: skip
    line = source.benchmark_commands(state, tmp_path)
    assert line == [
"dlnet benchmark --model models/net.py:Net --model-arg Net:width=8 --against runs/d --against other/pkg "
+ "--data 'data/my scene.mat' --seeds 3 --epochs 50 --cube-key hr --lr-grid 0.0001,0.001 --run-name 'one two'"]  # fmt: skip
    yours |= {"lr_how": "fixed by --lr"}
    assert "--lr 0.001 --lr-grid" in source.benchmark_commands(state, tmp_path)[0]
    yours |= {"lr_how": "recipe of the run"}
    line = source.benchmark_commands({**state, "sr_base": {"kind": "ibp"}}, tmp_path)[0]
    assert "--no-tune --sr-base ibp" in line and "--lr-grid" not in line
    assert "--sr-base bicubic" in source.benchmark_commands({**state, "sr_base": None}, tmp_path)[0]
    cell = {**state, "reference": {"package": "benchmarks/s/cells/a.x2/edsr"}}
    assert source.benchmark_commands(cell, tmp_path) == source.suite_commands("s")


@pytest.mark.e2e
def test_the_page_of_one_real_benchmark(space, capsys):
    """Two short trainings per network, then the page of the cell alone, read from what DLNet wrote."""
    doc = {
        **DOC,
        "scenes": DOC["scenes"][:1],
        "conditions": {"x2": DOC["conditions"]["x2"]},
        "seeds": 2,
    }
    space.freeze(doc, finished=False)
    space.bench.poll = 0.2
    g = space.suites.run("tiny.yaml", 2)
    assert g["done"] == 1, g["cells"][0]["error"]
    page = ui_paper.show(space.app, {"name": "tiny.a.x2"})
    whole = ui_paper.show(space.app, {"name": "tiny"})
    assert not page["suite"] and whole["suite"]
    names = [r["name"] for r in page["table"]["blocks"][0]["rows"]]
    assert names[:2] == ["net.py:Net", "edsr"] and "bicubic_interpolation" in names
    cells = lambda p: {r["name"]: r["cells"][0]["text"] for r in p["table"]["blocks"][0]["rows"]}
    assert cells(page) == cells(whole)  # the same numbers from both sides
    assert page["choices"]["metrics"] == whole["choices"]["metrics"] and "sam" in page["choices"]["metrics"]  # fmt: skip
    assert page["repeat"]["commands"] == source.suite_commands("tiny") and page["repeat"]["file"] is None  # fmt: skip
    assert page["caption"].count("scale 2") == 1 and page["repeat"]["made"][0]["device"] == "cpu"
    found = {r["id"]: r for r in page["claims"]}
    assert found["seeds"]["state"] == "open" and found["files"]["state"] == "ok"
    assert "dlnet benchmark suite --template" in found["scenes"]["next"]
    kept = paper._finished(space.bench, "tiny.a.x2")["analysis"]["table"]
    (space.bench.dir / "tiny.a.x2" / "benchmark.json").unlink()  # then it is computed
    again = paper._finished(space.bench, "tiny.a.x2")["analysis"]["table"]
    assert [r["val"] for r in kept] == [pytest.approx(r["val"], nan_ok=True) for r in again]
    # results of another run at the same place are not taken, and without the run the score that decides is there
    kept = space.root / "benchmarks/tiny/cells/a.x2/reference/results.json"
    other = json.loads(kept.read_text())
    for r in other:
        r["te"]["score"] = r["te"]["psnr"] = 1.0
    kept.write_text(json.dumps(other))
    text = cells(ui_paper.show(space.app, {"name": "tiny.a.x2"}))["bicubic_interpolation"]
    assert text == cells(whole)["bicubic_interpolation"]
    kept.unlink()
    assert cells(ui_paper.show(space.app, {"name": "tiny.a.x2"}))["bicubic_interpolation"] == text
    assert cli.main(["benchmark", "suite", "export", "tiny", "--workspace", str(space.root)]) == 0
    out = capsys.readouterr().out
    assert "suite.tex" in out and "Before you write the claim" in out and "- OPEN: 1 scene" in out
    assert "## Before you write the claim" in (space.bench.dir / "tiny/export/suite.md").read_text()


# ------------------------------------------------------------------ the endpoints


def test_the_list_has_suites_benchmarks_of_their_own_and_projects(space, monkeypatch, tmp_path):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    assert ui_paper.listing(space.app) == {"suites": [], "benchmarks": [], "projects": []}
    space.freeze()
    rows = [{"id": "tiny.a.x2"}, {"id": "tinyother"}]
    monkeypatch.setattr(space.bench, "listing", lambda: rows)
    thesis = tmp_path / "thesis"
    (thesis / "paper" / "tables").mkdir(parents=True)
    registry = [{"name": "thesis", "path": str(thesis)}, {"name": "gone", "path": "/nowhere"}]
    project.registry_path().write_text(json.dumps(registry))
    got = ui_paper.listing(space.app)
    assert [s["id"] for s in got["suites"]] == ["tiny"] and got["benchmarks"] == rows[1:]
    assert got["projects"] == []
    (thesis / "paper" / "tables" / "results.csv").write_text("method\n")
    assert ui_paper.listing(space.app)["projects"] == registry[:1]


def test_the_page_of_a_suite_is_what_was_chosen(space):
    space.freeze()
    page = ui_paper.show(space.app, {"name": "tiny"})
    assert page["selected"]["part"] == "test" and page["done"] == page["total"] == 4
    assert page["repeat"]["name"] == "tiny.yaml" and "plugin: hsi_sr" in page["repeat"]["file"]
    assert page["repeat"]["made"][0]["versions"] == "dlnet 2.22.0, torch 2.9"
    assert len(page["cells"]) == 4 and page["cells"][0] == {
        "cell": "a.x2",
        "benchmark": "tiny.a.x2",
    }
    assert page["figure"]["svg"].startswith("<svg") and "<style" not in page["figure"]["svg"]
    q = {"name": "tiny", "metrics": '["sam"]', "methods": '["bicubic"]', "part": "val", "conditions": '["x4"]'}  # fmt: skip
    page = ui_paper.show(space.app, q)
    assert page["selected"] == {"part": "val", "methods": ["bicubic"], "metrics": ["sam"], "conditions": ["x4"]}  # fmt: skip
    assert page["latex"] == paper.latex_text(space.suites.get("tiny"), page["selected"])
    json.dumps(page, allow_nan=False)
    assert "## Before you write the claim" in view.markdown(space.suites.get("tiny"))
    assert view.page(space.suites.get("tiny"))["claims"]


def test_a_suite_without_a_finished_cell_has_no_table_yet(space):
    space.freeze(finished=False)
    page = ui_paper.show(space.app, {"name": "tiny"})
    assert page["table"] is None and page["claims"][0]["id"] == "cells" and page["repeat"]["commands"]  # fmt: skip
    with pytest.raises(ServiceError, match="nothing to draw yet"):
        ui_paper.figure(space.app, {"name": "tiny", "format": "pdf"})


def test_the_figure_is_handed_over_as_a_file(space):
    space.freeze()
    pdf = ui_paper.figure(space.app, {"name": "tiny", "format": "pdf"})
    assert base64.b64decode(pdf["data"]).startswith(b"%PDF") and pdf["file"] == "tiny-psnr-test.pdf"
    svg = ui_paper.figure(space.app, {"name": "tiny", "format": "svg", "metrics": '["sam"]'})
    assert svg["type"] == "image/svg+xml" and b"<style>" in base64.b64decode(svg["data"])
    with pytest.raises(ServiceError, match="nothing to draw"):
        ui_paper.figure(space.app, {"name": "tiny", "format": "svg", "methods": '["net.py:Net"]'})


@pytest.mark.parametrize(
    ("q", "code"),
    [
        ({"name": "nope"}, "E-NOT-FOUND"),
        ({"name": "../../etc"}, "E-PATH-REFUSED"),
        ({}, "E-PATH-REFUSED"),
        ({"name": "tiny", "metrics": "psnr"}, "E-ARGS-INVALID"),
        ({"name": "tiny", "metrics": "[1]"}, "E-ARGS-INVALID"),
        ({"name": "tiny", "methods": '["x"]'}, "E-ARGS-INVALID"),
        ({"name": "tiny", "format": "png"}, "E-ARGS-INVALID"),
    ],
)
def test_what_an_address_may_not_ask_for(space, q, code):
    space.freeze()
    call = ui_paper.figure if "format" in q else ui_paper.show
    with pytest.raises(ServiceError) as e:
        call(space.app, q)
    assert e.value.error_id == code


def test_the_table_of_a_thesis_project(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    root = tmp_path / "thesis"
    tables = root / "paper" / "tables"
    tables.mkdir(parents=True)
    project.registry_path().write_text(json.dumps([{"name": "thesis", "path": str(root)}]))
    ask = lambda path=root: ui_routes._GET_ROUTES["/api/paper/project"](
        None, {"path": str(path)}, None
    )
    with pytest.raises(ServiceError, match=r"make_figures.py") as e:
        ask()
    assert e.value.error_id == "E-FILE-MISSING"
    (tables / "results.csv").write_text(
        "scene,method,psnr,p_bicubic,commit,protocol\ns,bicubic,29.8779423,,ab,Split: x\ns,E001,30.5,0.00001234567,ab,Split: x\ns,E002\n"
    )
    got = ask()
    assert got["columns"] == ["method", "scene", "psnr", "p_bicubic"] and got["latex"] is None
    assert got["rows"] == [["bicubic", "s", "29.8779", ""], ["E001", "s", "30.5", "1.235e-05"], ["E002", "s", "", ""]]  # fmt: skip
    assert got["protocol"] == ["Split: x"]
    (tables / "results.tex").write_text("% table")
    assert ask()["latex"] == "% table"
    (tables / "results.csv").write_text("scene,method\n")
    assert ask()["rows"] == [] and ask()["columns"] == []
    with pytest.raises(ServiceError, match="not a registered project"):
        ask(tmp_path)
    monkeypatch.setattr(ui_paper, "LIMIT", 3)
    with pytest.raises(ServiceError) as e:
        ask()
    assert e.value.error_id == "E-LIMIT"
    (tables / "results.tex").unlink()
    (tables / "results.tex").symlink_to("/etc/hostname")
    with pytest.raises(ServiceError) as e:
        ask()
    assert e.value.error_id == "E-PATH-REFUSED"


def test_the_routes_of_the_page_answer(space, monkeypatch, tmp_path):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "projects.json"))
    space.freeze()
    get = ui_routes._GET_ROUTES
    assert get["/api/paper"](space.app, {}, None)["suites"][0]["id"] == "tiny"
    assert get["/api/paper/show"](space.app, {"name": "tiny"}, None)["id"] == "tiny"
    assert get["/api/paper/figure"](space.app, {"name": "tiny", "format": "svg"}, None)["data"]


# ------------------------------------------------------------------ the page


def test_the_page_draws_and_never_decides():
    mods = _test_ui._modules()
    page = mods["pages/paper.js"]
    for word in ("textbf", "booktabs}", "Math.max", "Math.min", ".sort(", "innerHTML", "style:"):
        assert word not in page, word  # no LaTeX, no score and no order of its own
    assert (
        'c.place === 0 ? "b" : "u"' in page and 't("paper.best")' in page
    )  # the mark in words, too
    assert "copy(latex)" in page and "copy(csv)" in page and "copy(commands)" in page
    for name in ("toggle", "move", "query"):
        assert f"export function {name}(" in page
    states = re.search(r"STATE_GLYPH = \{(.*?)\}", page)[1]
    assert {s.split(":")[0].strip() for s in states.split(",")} == {"against", "open", "ok"}
    assert '"#/results/paper/" + encodeURIComponent(name)' in mods["pages/benchmarks.js"]
    css = (_test_ui.UI / "app.css").read_text(encoding="utf-8")
    assert "position: sticky" in css.split("Results > Paper")[1]
