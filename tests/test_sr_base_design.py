"""`--sr-base` end to end: the packages of a design, `dlnet benchmark` and a suite with both starts, the
MCP tools and the project template. The network itself: tests/test_sr_base.py."""

from __future__ import annotations

import json
import subprocess
import sys

import mcp_fixtures
import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from test_benchmark_suite import _doc, make, scenes  # noqa: F401  (fixtures)
from test_hsi_sr_protocol import _file, args, scene
from test_sr_base import network

from dlnet import benchmark_model as bm
from dlnet import benchmark_suite_baselines as bsb
from dlnet import benchmark_suite_spec as spec_
from dlnet import cli, export, plugins, sr_start, standalone
from dlnet import hsi_sr_data as D
from dlnet.cli_util import CliError
from dlnet.service import ServiceError
from dlnet.zoo import core as zoo_core

svc = mcp_fixtures.svc


def run(argv, cwd):
    return subprocess.run(
        [sys.executable, *argv], cwd=cwd, capture_output=True, text=True, check=False
    )


def prepared(tmp_path, **kw):
    p = plugins.get_plugin("hsi_sr")
    return p, p.prepare(args(_file(tmp_path), **{"degrade": "gauss", **kw}))


def package(tmp_path, base, family="edsr"):
    p, d = prepared(tmp_path)
    b = {"name": family, "family": family, "width": 8, "depth": 1, "lr": 1e-3, "batch": 8, "wd": 0.0,
         "dropout": 0.0, "source": "x", "note": "", **({"base": base} if base else {})}  # fmt: skip
    out = tmp_path / f"pkg-{family}-{base}"
    bsb.write(out, b, p, d, 0, 1)
    return p, d, out


# ------------------------------------------------------------------------------- packages


@pytest.mark.e2e
def test_a_design_exports_networks_that_start_from_back_projection(tmp_path):
    f, out = _file(tmp_path), tmp_path / "out"
    assert cli.main(["design", "--plugin", "hsi_sr", "--data", str(f), "--budget", "8ep", "--topk", "1", "--sr-patch", "16",
                     "--per-family", "1", "--zoo", "0", "--evolve", "0", "--degrade", "gauss", "--sr-base", "back-projection",
                     "--out", str(out)]) == 0  # fmt: skip
    pkg = next(out.glob("top1_*"))
    cfg = json.loads((pkg / "config.yaml").read_text())
    n = cfg["arch"]["base"]["steps"]
    assert pkg.name.endswith("-ibp") and n > 0
    board = json.loads((out / "leaderboard.json").read_text())
    assert board["top_k"][0]["name"] == pkg.name
    assert board["top_k"][0]["start"] == {"kind": "back-projection", "iterations": n}
    assert board["replay"]["sr_base"] == "back-projection"
    md, report = (out / "leaderboard.md").read_text(), (pkg / "report.md").read_text()
    assert "`-ibp`" in md and f"{n} iteration" in md and f"{n} iteration" in report
    prof = json.loads((out / "profile.json").read_text())
    assert prof["sr_base"]["iterations"] == n
    # the package alone: its tests, train.py, predict.py
    assert "conditions" in cfg["data"] and not any(
        "back-proj" in x for x in cfg["data"]["conditions"]
    )
    r = run(["-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], pkg)
    assert r.returncode == 0, r.stdout[-800:]
    r = run(["train.py", "--data", str(f), "--epochs", "1", "--device", "cpu"], pkg)
    assert r.returncode == 0, r.stderr[-800:]
    np.save(tmp_path / "low.npy", scene()[::2, ::2])
    r = run(["predict.py", "--data", str(tmp_path / "low.npy"), "--out", str(tmp_path / "sr.npy"),
             "--export", str(tmp_path / "m.pt2")], pkg)  # fmt: skip
    assert r.returncode == 0, r.stderr[-800:]
    assert np.load(tmp_path / "sr.npy").shape == scene().shape and (tmp_path / "m.pt2").exists()


def test_a_package_with_the_zoo_beside_it_finds_the_start(tmp_path, monkeypatch):
    """A network whose source cannot be written as one file keeps model.py + zoo/."""
    _, d, out = package(tmp_path, "back-projection", "unfold")
    assert (out / "zoo").is_dir() and (out / "sr_base.py").exists()
    r = run(["-c", ("import json, torch; from model import build_model; c = json.load(open('config.yaml'))\n"
             "m = build_model(c['arch'], c['in_dim'], c['out_dim']); print(type(m.head.base).__module__, m.head.base.steps)")], out)  # fmt: skip
    steps = plugins.get_plugin("hsi_sr").back_projection_steps(d)
    assert r.stdout.split() == ["sr_base", str(steps)], r.stderr[-500:]
    assert not (package(tmp_path, None, "unfold")[2] / "sr_base.py").exists()


def test_the_leaderboard_says_nothing_of_a_start_nobody_has(tmp_path):
    _, d = prepared(tmp_path)
    assert export.start_md([{"cfg": network(d)}]) == [] and export.start_row(network(d)) == {}


# ------------------------------------------------------------------------------- benchmark

BASE_NET = """
import torch
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim, scale, base):
        super().__init__()
        self.base, self.c = base, nn.Conv2d(in_dim, out_dim * scale**2, 1)
        self.up = nn.PixelShuffle(scale)
    def forward(self, x):
        return self.base(x) + 0 * self.up(self.c(x))
class Width(nn.Module):
    def __init__(self, in_dim, out_dim, scale, base=8):
        super().__init__()
        assert base == 8
        self.c = nn.Sequential(nn.Conv2d(in_dim, base, 1), nn.Conv2d(base, out_dim * scale**2, 1), nn.PixelShuffle(scale))
    def forward(self, x):
        return self.c(x)
"""
START = ("import json, torch; from model import build_model; c = json.load(open('config.yaml'))\n"
         "m = build_model(c['arch'], c['in_dim'], c['out_dim'])\n"
         "torch.save(m.eval()(torch.load('x.pt')).detach(), 'y.pt')")  # fmt: skip


def output(pkg, x):
    torch.save(x, pkg / "x.pt")
    r = run(["-c", START], pkg)
    assert r.returncode == 0, r.stderr[-800:]
    return torch.load(pkg / "y.pt")


def test_a_network_of_the_user_gets_the_image_to_start_from(tmp_path):
    _, d, src = package(tmp_path, "back-projection")
    net = tmp_path / "net.py"
    net.write_text(BASE_NET)
    x, scale = d["Xte"], d["scale"]
    steps = json.loads((src / "config.yaml").read_text())["arch"]["base"]["steps"]
    want = zoo_core.start(sr_start.base(d, steps), f"sr{scale}")(x)
    bm.make_package(src, tmp_path / "a", net, "Net", {}, "Net")  # as the first baseline
    assert torch.equal(output(tmp_path / "a", x), want)
    bm.make_package(src, tmp_path / "b", net, "Net", {}, "Net", base={})
    assert torch.equal(output(tmp_path / "b", x), D.upsample(x, scale))
    bm.make_package(src, tmp_path / "c", net, "Width", {}, "Width")  # `base` is a number of theirs
    assert output(tmp_path / "c", x).shape == want.shape
    (tmp_path / "t.py").write_text(bm.template("hsi-sr"))
    bm.make_package(src, tmp_path / "d", tmp_path / "t.py", "Net", {}, "Net")
    assert torch.equal(output(tmp_path / "d", x), want)
    alone = standalone.load(bm.template("hsi-sr"), "user_template").Net(6, 6, scale)
    assert torch.equal(alone(x).detach(), D.upsample(x, scale))
    assert "sr_base" in bm.reserved_names(src) and "base(x)" in bm.INTERFACE


def test_a_benchmark_can_set_the_start_of_every_network(tmp_path):
    _, d, src = package(tmp_path, None)
    base = sr_start.base(d, 3)
    bm.make_baseline_package(src, tmp_path / "ibp", base)
    cfg = json.loads((tmp_path / "ibp" / "config.yaml").read_text())
    assert cfg["arch"]["base"] == base
    assert torch.equal(output(tmp_path / "ibp", d["Xte"]), zoo_core.start(base, "sr2")(d["Xte"]))
    bm.make_baseline_package(tmp_path / "ibp", tmp_path / "back", {})
    assert "base" not in json.loads((tmp_path / "back" / "config.yaml").read_text())["arch"]
    assert torch.equal(output(tmp_path / "back", d["Xte"]), D.upsample(d["Xte"], 2))
    bm.make_baseline_package(src, tmp_path / "same")
    assert (tmp_path / "same" / "model.py").read_text() == (src / "model.py").read_text()
    assert sr_start.renamed("top1_edsr", base) == "top1_edsr-ibp"
    assert sr_start.renamed("top1_edsr-ibp", {}) == "top1_edsr"
    assert sr_start.renamed("top1_edsr-ibp", None) == "top1_edsr-ibp"


def test_the_start_of_a_benchmark_comes_from_the_package_or_from_validation(tmp_path, monkeypatch):
    p, d, plain = package(tmp_path, None)
    cfg = json.loads((plain / "config.yaml").read_text())
    data = tmp_path / "scene.npz"
    path = next(x for x in tmp_path.glob("*.np*"))
    want = sr_start.base(d, p.back_projection_steps(d))
    assert sr_start.of_benchmark([cfg], path, "back-projection", {}) == want
    assert sr_start.of_benchmark([cfg], path, "bicubic", {}) == {}
    assert sr_start.of_benchmark([cfg], path, None, {}) is None
    made = {**cfg, "arch": {**cfg["arch"], "base": {**want, "steps": 7}}}
    assert (
        sr_start.of_benchmark([cfg, made], data, "back-projection", {})["steps"] == 7
    )  # not read again
    with pytest.raises(ServiceError, match="does not search"):
        sr_start.of_benchmark([cfg], path, "both", {})
    fusion = {**cfg, "data": {**cfg["data"], "task": "fusion"}}
    sharp = {**cfg, "plugin": "image_restoration", "data": {**cfg["data"], "scale": 1}}
    real = {**cfg, "plugin": "image_restoration", "data": {**cfg["data"], "task": "real_pairs"}}
    for other in (fusion, sharp, {**cfg, "plugin": "tabular", "data": {}}, real):
        with pytest.raises(ServiceError, match="super-resolution"):
            sr_start.of_benchmark([other], path, "back-projection", {})


def test_a_restoration_benchmark_chooses_the_iterations_of_its_reference(tmp_path):
    from test_sr_base import restore

    rng = np.random.default_rng(0)
    X = np.kron(rng.integers(30, 220, (10, 8, 8, 3)), np.ones((1, 4, 4, 1))).astype(np.uint8)
    np.savez(tmp_path / "p.npz", X=X)
    p, d = restore(tmp_path / "p.npz")
    cfg = {"plugin": p.name, "data": p.data_config(d), "split_seed": 0, "arch": {}}
    base = sr_start.of_benchmark([cfg], tmp_path / "p.npz", "back-projection", {})
    assert base == sr_start.base(d, p.back_projection_steps(d))


@pytest.mark.e2e
def test_the_benchmark_command_takes_the_start(make, capsys):  # noqa: F811
    s = make()
    p = plugins.get_plugin("hsi_sr")
    d = p.prepare(args(s.root / "data" / "a.npz", degrade="gauss"))
    b = bsb.settings("hsi_sr", False, [{"family": "edsr", "width": 8, "depth": 1}])[0]
    bsb.write(s.root / "runs" / "top1_edsr", b, p, d, 0, 1)
    argv = ["benchmark", "--workspace", str(s.root), "--model", "models/net.py:Net", "--against", "runs/top1_edsr", "--data",
            "data/a.npz", "--seeds", "3", "--epochs", "1", "--lr-grid", "0.001", "--device", "cpu", "--jobs", "3"]  # fmt: skip
    assert cli.main([*argv, "--sr-base", "both"]) == 2
    assert "does not search" in capsys.readouterr().err
    assert cli.main(["benchmark", "check", *argv[1:], "--sr-base", "back-projection"]) == 0
    capsys.readouterr()
    assert cli.main([*argv, "--sr-base", "back-projection", "--json"]) == 0
    g = json.loads(capsys.readouterr().out)
    assert [n["name"] for n in g["nets"]] == ["net.py:Net", "top1_edsr-ibp"]
    steps = {
        json.loads((s.root / n["package"] / "config.yaml").read_text())["arch"]["base"]["steps"]
        for n in g["nets"]
    }
    assert steps == {p.back_projection_steps(d)}
    md = (s.root / "benchmarks" / g["id"] / "benchmark.md").read_text()
    assert "Start:" in md and "back-projection" in md


# ----------------------------------------------------------------------------------- suite


def test_a_baseline_entry_can_name_its_start():
    rows = bsb.settings("hsi_sr", False, ["edsr", {"family": "edsr", "base": "back-projection"}])
    assert [r["name"] for r in rows] == ["edsr", "edsr-ibp"] and "base" not in rows[0]
    assert "back-projection" in rows[1]["note"]
    for plugin, fusion, row, say in (
        ("hsi_sr", False, {"family": "edsr", "base": "both"}, "does not search"),
        ("hsi_sr", False, {"family": "edsr", "base": "nearest"}, "bicubic or back-projection"),
        ("hsi_sr", True, {"family": "fusion_concat", "base": "back-projection"}, "fusion"),
        ("hsi", False, {"family": "ssrn", "base": "back-projection"}, "super-resolution"),
    ):
        with pytest.raises(ServiceError, match=say):
            bsb.settings(plugin, fusion, [row])
    for where in ("conditions", "scenes"):
        doc = _doc()
        if where == "conditions":
            doc["conditions"]["x2"]["sr_base"] = "both"
        else:
            doc["scenes"][0]["options"] = {"sr_base": "both"}
        with pytest.raises(ServiceError, match="does not search"):
            spec_.check(doc)


@pytest.mark.e2e
def test_a_suite_shows_both_starts_on_the_same_cells(make, capsys):  # noqa: F811
    s = make()
    small = {"family": "edsr", "width": 8, "depth": 1}
    doc = _doc(
        scenes=_doc()["scenes"][:1],
        conditions={"g": {"scale": 2, "sr_patch": 16, "degrade": "gauss"},
                    "g-ibp": {"scale": 2, "sr_patch": 16, "degrade": "gauss", "sr_base": "back-projection"}},
        baselines=[small, {**small, "base": "back-projection"}, {**small, "name": "fix", "base": "bicubic"}],
    )  # fmt: skip
    f = s.write(doc)
    res = s.suites.check(s.suites.load(f))
    assert not res["problems"]
    g = s.suites.run(f, 3)
    assert [c["status"] for c in g["cells"]] == ["done", "done"], g
    base = {}
    for cell in ("a.g", "a.g-ibp"):
        for net in (s.root / "benchmarks" / f"tiny.{cell}" / "nets").iterdir():
            cfg = json.loads((net / "config.yaml").read_text())
            base[cell, net.name] = bool(cfg["arch"].get("base"))
    assert base == {
        ("a.g", "original"): False, ("a.g", "b1"): False, ("a.g", "b2"): True, ("a.g", "b3"): False,
        ("a.g-ibp", "original"): True, ("a.g-ibp", "b1"): True, ("a.g-ibp", "b2"): True, ("a.g-ibp", "b3"): False,
    }  # fmt: skip
    about = json.loads((s.root / "benchmarks" / "tiny" / "cells" / "a.g" / "cell.json").read_text())
    line = next(x for x in about["protocol"] if "back-projection" in x)
    assert line.startswith("Start of the networks: edsr-ibp ")
    assert "edsr-ibp" in "\n".join(s.suites.export("tiny")["files"]) or "edsr-ibp" in json.dumps(g)


# --------------------------------------------------------------------------- MCP and dashboard


def test_the_mcp_tools_and_the_form_have_the_option(svc):
    from dlnet import cli_schema
    from dlnet.mcp_schema import DATA_ARGS, TOOLS

    assert DATA_ARGS["sr_base"]["enum"] == list(sr_start.CHOICES)
    folder = svc.ws.root / "data"
    folder.mkdir(exist_ok=True)
    np.savez(folder / "s.npz", hr=scene())
    a = {
        "data": "data/s.npz",
        "plugin": "hsi_sr",
        "sr_patch": 16,
        "degrade": "gauss",
        "sr_base": "both",
    }
    assert svc.call("dlnet_profile", a)["profile"]["sr_base"]["choice"] == "both"
    assert "--sr-base=both" in svc._design_argv(a, "design", svc.ws.root / "out")
    tool = next(t for t in TOOLS if t["name"] == "dlnet_benchmark")
    assert tool["inputSchema"]["properties"]["sr_base"]["enum"] == ["bicubic", "back-projection"]
    form = next(c for c in cli_schema.commands() if c["name"] == "design")
    assert "--sr-base" in json.dumps(form)


def test_mcp_passes_the_start_to_a_benchmark(svc, monkeypatch):
    seen = []
    from dlnet import benchmark

    folder = svc.ws.root / "models"
    folder.mkdir(exist_ok=True)
    (folder / "n.py").write_text(bm.template("hsi-sr"))
    (svc.ws.root / "runs").mkdir(exist_ok=True)
    (svc.ws.root / "runs" / "x").mkdir()
    for name in ("start", "check"):
        monkeypatch.setattr(
            benchmark.Benchmarks, name, lambda self, *a, **kw: seen.append(kw["sr_base"]) or {}
        )
    a = {
        "model": ["models/n.py:Net"],
        "against": ["runs/x"],
        "data": "data/s.npz",
        "sr_base": "back-projection",
    }
    for action in ("start", "check"):
        svc.tool_benchmark({**a, "action": action}, None, None)
    assert seen == ["back-projection", "back-projection"]


# --------------------------------------------------------------- the same steps without a subprocess


def test_the_wrapper_makes_the_image_of_the_config(tmp_path, monkeypatch):
    import inspect

    from dlnet import benchmark_wrapper as bw

    monkeypatch.setattr(bw, "HERE", tmp_path)
    monkeypatch.setattr(bw, "_user", lambda: {"args": {}, "callable": "Net", "file": "n.py"})
    monkeypatch.syspath_prepend(str(tmp_path))
    base = {"kind": "back-projection", "steps": 2, "degradation": "gauss", "blur": {"sigma": 1.0}}

    def given(arch, default=inspect.Parameter.empty):
        (tmp_path / "config.yaml").write_text(json.dumps({"data": {"scale": 2}, "arch": arch}))

        class Net:
            def __init__(self, in_dim, out_dim, base=default):
                pass

        if default is inspect.Parameter.empty:
            Net.__init__.__defaults__ = None
        return bw._arguments(Net, 3, 3, (3, 8, 8))[1]

    assert "base" not in given({"base": base}, None)  # not a package of super-resolution
    (tmp_path / "sr_base.py").write_text(standalone.start_source())
    x = torch.rand(2, 3, 8, 8)
    try:
        assert torch.equal(given({"base": base})["base"](x), zoo_core.start(base, "sr2")(x))
        assert torch.equal(given({}, None)["base"](x), D.upsample(x, 2))
        assert "base" not in given({"base": base}, 8)  # an argument of your own
    finally:
        sys.modules.pop("sr_base", None)


def test_the_networks_of_a_condition_with_a_start_are_named(tmp_path):
    from dlnet.benchmark_suite import Suites

    p, d = prepared(tmp_path, sr_base="back-projection")
    spec = {"baselines": [{"name": "a"}, {"name": "b", "base": "bicubic"}]}
    about, lines = Suites._starts(spec, p, d)
    assert about["base"]["steps"] == p.back_projection_steps(d)
    assert lines[-1].startswith("Start of the networks: a, your networks that take `base` add")
    assert lines[:-1] == d["conditions"]


def test_a_blur_that_does_not_fit_the_tile_is_explained(tmp_path, monkeypatch):
    p = plugins.get_plugin("hsi_sr")

    def wide(self, data):
        raise ValueError("the blur kernel is too wide")

    monkeypatch.setattr(type(p), "back_projection_steps", wide)
    with pytest.raises(CliError, match="hsi_sr: the blur kernel is too wide"):
        prepared(tmp_path, sr_base="back-projection")


def test_only_super_resolution_has_a_number_of_iterations():
    with pytest.raises(NotImplementedError):
        plugins.get_plugin("tabular").back_projection_steps({})
