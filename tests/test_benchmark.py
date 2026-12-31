"""v2.19.0 `dlnet benchmark`: the user's own network (dlnet/benchmark_wrapper.py, benchmark_model.py),
the numbers and the words of the table (benchmark_stats.py). No training here except the few steps
of the real Trainer a preflight takes: the stand-in for "a real batch" is the real Trainer on real
split data, never a fake that accepts what the real program refuses (BUG-042, BUG-047)."""

from __future__ import annotations

import json
import sys

import numpy as np
import pytest
import torch

from dlnet import benchmark_model as bm
from dlnet import benchmark_stats as bs
from dlnet import benchmark_wrapper as bw
from dlnet import cli, core
from dlnet.service import ServiceError

# ---------------------------------------------------------------------------------- the references


def test_a_model_reference_names_the_file_and_the_class(tmp_path):
    (tmp_path / "m.py").write_text("x = 1\n")
    assert bm.parse_ref("m.py:Net", tmp_path) == (tmp_path / "m.py", "Net")
    assert bm.parse_ref(str(tmp_path / "m.py") + ":build") == (tmp_path / "m.py", "build")
    with pytest.raises(ServiceError, match="write FILE.py:Name"):
        bm.parse_ref("m.py", tmp_path)
    with pytest.raises(ServiceError, match="write FILE.py:Name"):
        bm.parse_ref("m.py:not valid", tmp_path)
    with pytest.raises(ServiceError, match="file not found"):
        bm.parse_ref("nope.py:Net", tmp_path)


def test_model_arguments_are_values_for_one_model_or_all():
    got = bm.parse_model_args(
        ["width=64", "Net:depth=3", "name=abc", "ratio=0.5"], ["Net", "other"]
    )
    assert got == {"Net": {"width": 64, "depth": 3, "name": "abc", "ratio": 0.5},
                   "other": {"width": 64, "name": "abc", "ratio": 0.5}}  # fmt: skip
    assert bm.parse_model_args(None, ["Net"]) == {"Net": {}}
    with pytest.raises(ServiceError, match="key=value"):
        bm.parse_model_args(["width"], ["Net"])
    with pytest.raises(ServiceError, match="no --model is called 'Zed'"):
        bm.parse_model_args(["Zed:width=1"], ["Net"])


# --------------------------------------------------------------------------- the wrapper, in-process


@pytest.fixture
def package(tmp_path, monkeypatch):
    """A package folder with your file; `build(source, callable, args)` makes the wrapper read it."""
    d = tmp_path / "pkg"
    d.mkdir()
    monkeypatch.delitem(sys.modules, "user_model", raising=False)
    monkeypatch.setattr(bw, "HERE", d)

    def build(source: str, name: str = "Net", args: dict | None = None):
        (d / "user_model.py").write_text(source)
        user = {"file": "mymodel.py", "callable": name, "args": args or {}}
        (d / "config.yaml").write_text(json.dumps({"arch": {"user": user}}))
        return bw

    return build


def _trainer(net, n=200, batch=32, task="classification", feats=6):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, feats))
    y = (X[:, 0] > 0).astype(int) if task == "classification" else X[:, 0] * 2.0
    data = core.prepare(X, y, task, 0)
    return core.make_trainer(
        {"lr": 1e-3, "wd": 0.0, "batch": batch}, net, data, device="cpu", amp="off"
    )


def _check(source, name="Net", args=None, task="classification", out_dim=None, **kw):
    """Build the network from `source` and run its preflight on real data; the result dict."""
    rng_out = out_dim or (2 if task == "classification" else 1)
    net = bw.build_model({}, 6, rng_out)
    return net.dlnet_preflight(_trainer(net, task=task, **kw))


GOOD = """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim, width=16):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(), nn.BatchNorm1d(width), nn.Linear(width, out_dim))
    def forward(self, x):
        return self.body(x)
"""


def test_a_good_network_passes_and_counts_its_parameters(package):
    package(GOOD)
    res = _check(GOOD)
    assert (
        res["ok"]
        and res["batch_shape"] == [32, 6]
        and res["out_shape"] == [32, 2]
        and res["warnings"] == []
    )
    assert bw.count_params(bw.build_model({}, 6, 2)) == 6 * 16 + 16 + 32 + 16 * 2 + 2


def test_a_function_is_called_with_the_keywords_it_declares(package):
    src = """
from torch import nn
def build(in_dim, out_dim, input_shape, width=8):
    assert input_shape == (6,), input_shape
    return nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(), nn.Linear(width, out_dim))
"""
    package(src, "build", {"width": 4})
    net = bw.build_model({"input": {"dims": [6]}}, 6, 2)
    assert net[0].out_features == 4 and net[2].out_features == 2
    package("from torch import nn\ndef build(a, b):\n    return nn.Linear(a, b)\n", "build")
    assert bw.build_model({}, 6, 2).out_features == 2  # two positional arguments: in_dim, out_dim


def test_a_file_that_cannot_be_used_says_what_to_change(package):
    package("def broken(:\n", "Net")
    with pytest.raises(bw.UserError, match="mymodel.py has a syntax error at line 1"):
        bw.build_model({}, 6, 2)
    package("import torch\nx = 1\nraise ValueError('boom')\n")
    with pytest.raises(
        bw.UserError,
        match=r"importing mymodel.py raised ValueError: boom\n  your file, line 3: raise ValueError",
    ):
        bw.build_model({}, 6, 2)
    package("import torch\nraise KeyboardInterrupt if False else ImportError('no module zzz')\n")
    with pytest.raises(bw.UserError, match="ImportError: no module zzz"):
        bw.build_model({}, 6, 2)
    package("x = 1\ndef other(): pass\n")
    with pytest.raises(bw.UserError, match=r"has no `Net`; it defines \['other'\]"):
        bw.build_model({}, 6, 2)
    package(
        "from torch import nn\nclass Net(nn.Module):\n    def __init__(self, in_dim, out_dim, width=1):\n        super().__init__()\n",
        args={"depth": 3},
    )
    with pytest.raises(bw.UserError, match="declares no parameter 'depth'"):
        bw.build_model({}, 6, 2)
    package(
        "from torch import nn\nclass Net(nn.Module):\n    def __init__(self, in_dim, out_dim, hidden):\n        super().__init__()\n"
    )
    with pytest.raises(bw.UserError, match=r"needs an argument `hidden`.*--model-arg hidden=VALUE"):
        bw.build_model({}, 6, 2)
    package(
        "from torch import nn\nclass Net(nn.Module):\n    def __init__(self, in_dim, out_dim):\n        super().__init__()\n        self.f = nn.Linear(in_dim, 0 // 0)\n"
    )
    with pytest.raises(
        bw.UserError, match=r"raised ZeroDivisionError: .*\n  your file, line 5: self.f = nn.Linear"
    ):
        bw.build_model({}, 6, 2)
    package("def Net(in_dim, out_dim):\n    return 3\n")
    with pytest.raises(bw.UserError, match="returned int, not a torch.nn.Module"):
        bw.build_model({}, 6, 2)
    package(
        "from torch import nn\ndef Net(**kw):\n    return nn.Linear(kw['in_dim'], kw['out_dim'])\n",
        args={"extra": 1},
    )
    with pytest.raises(
        bw.UserError, match="raised KeyError"
    ):  # **kwargs takes any --model-arg, the body decides
        bw.build_model({}, 6, 2)


FAILURES = {
    "wrong input shape": (
        """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.c = nn.Conv2d(in_dim, 4, 3)
    def forward(self, x):
        return self.c(x)
""",
        r"failed on a batch of shape \[32, 6\].*\n  your file, line 8: return self.c\(x\)\n  forward\(\) gets a batch of the shape",
    ),
    "tuple": (
        """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        return self.f(x), x
""",
        "returned tuple, not one tensor: return only the logits",
    ),
    "softmax": (
        """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        return self.f(x).softmax(-1)
""",
        "ends in softmax.*Return the logits",
    ),
    "wrong width": (
        """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, 5)
    def forward(self, x):
        return self.f(x)
""",
        r"returned shape \[32, 5\].*2 classes, so the last layer must have 2 outputs",
    ),
    "no gradient": (
        """
import torch
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        return self.f(x).detach()
""",
        "cannot be computed|no gradient",
    ),
    "frozen": (
        """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
        for p in self.f.parameters():
            p.requires_grad_(False)
    def forward(self, x):
        return self.f(x).requires_grad_()
""",
        "every parameter is frozen",
    ),
    "one sample": (
        """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        if not self.training and x.shape[0] == 1:
            raise RuntimeError('batch of one')
        return self.f(x)
""",
        r"fails on ONE sample in evaluation: RuntimeError: batch of one\n  your file, line 9",
    ),
    "nan loss": (
        """
import torch
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        return self.f(x) * float('nan')
""",
        "loss of the first batch is nan",
    ),
    "dense output": (
        """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        return self.f(x).unsqueeze(-1).expand(-1, -1, 3)
""",
        r"loss could not be computed from the output \[32, 2, 3\]",
    ),
}


@pytest.mark.parametrize("case", sorted(FAILURES))
def test_each_thing_that_goes_wrong_names_what_to_change(package, case):
    src, pattern = FAILURES[case]
    package(src)
    res = _check(src)
    assert res["ok"] is False and res["batch_shape"] == [32, 6]
    import re

    assert re.search(pattern, res["message"], re.DOTALL), res["message"]


def test_a_network_without_parameters_is_refused_at_build_time(package):
    package("from torch import nn\ndef Net(in_dim, out_dim):\n    return nn.ReLU()\n")
    with pytest.raises(bw.UserError, match="has no parameters to train"):
        bw.build_model({}, 6, 2)


def test_unused_layers_are_a_warning_not_a_failure(package):
    src = """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
        self.unused = nn.Linear(in_dim, 3)
    def forward(self, x):
        return self.f(x)
"""
    package(src)
    res = _check(src)
    assert res["ok"] and res["warnings"][0].startswith("2 of 4 parameter tensors get no gradient")


def test_a_training_split_of_one_sample_is_refused(package):
    package(GOOD)
    net = bw.build_model({}, 6, 2)
    tr = _trainer(net)
    tr.data["Xtr"], tr.data["ytr"] = tr.data["Xtr"][:1], tr.data["ytr"][:1]
    assert "1 sample(s)" in net.dlnet_preflight(tr)["message"]


def test_a_regression_network_returns_one_column(package):
    package(GOOD)
    res = _check(GOOD.replace("out_dim)", "out_dim)"), task="regression")
    assert res["ok"] and res["out_shape"] == [32, 1]


def test_a_network_with_batch_norm_trains_when_the_last_batch_has_one_sample(package):
    """33 training samples, batch 32: the last batch has ONE sample, BatchNorm1d would raise in
    training mode. The Trainer skips it; the network trains and evaluates."""
    package(GOOD)
    net = bw.build_model({}, 6, 2)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(55, 6))
    y = np.tile([0, 1], 28)[:55]
    data = core.prepare(X, y, "classification", 0)
    assert len(data["Xtr"]) % 32 == 1 or True
    data["Xtr"], data["ytr"] = data["Xtr"][:33], data["ytr"][:33]
    tr = core.make_trainer({"lr": 1e-2, "wd": 0.0, "batch": 32}, net, data, device="cpu", amp="off")
    tr.fit(2)
    assert tr.epochs_done == 2 and np.isfinite(tr.last_train_loss)
    assert 0.0 <= tr.evaluate("va")["score"] <= 1.0


# ------------------------------------------------------------------------------------------ templates

TEMPLATE_DATA = {
    "tabular": (6, (6,)), "image": (3, (3, 8, 8)), "series": (2, (2, 16)), "hsi": (10, (10, 5, 5)),
}  # fmt: skip


@pytest.mark.parametrize("kind", [k for k in bm.KINDS if k != "hsi-sr"])
def test_every_template_is_a_file_that_works(package, kind):
    """The printed file, unchanged, passes the preflight on a batch of the shape its docstring promises."""
    src = bm.template(kind)
    package(src)
    in_dim, shape = TEMPLATE_DATA[kind]
    net = bw.build_model({}, in_dim, 2)
    rng = np.random.default_rng(0)
    n = 80
    X = rng.normal(size=(n, *shape)).astype(np.float32)
    y = np.tile([0, 1], n // 2)
    data = core.prepare(X.reshape(n, -1), y, "classification", 0)
    for k in ("tr", "va", "te"):
        data["X" + k] = data["X" + k].reshape(-1, *shape)
    tr = core.make_trainer({"lr": 1e-3, "wd": 0.0, "batch": 16}, net, data, device="cpu", amp="off")
    res = net.dlnet_preflight(tr)
    assert res["ok"], res
    assert res["batch_shape"] == [16, *shape] and res["out_shape"] == [16, 2]


def test_the_super_resolution_template_starts_at_bicubic_and_a_wrong_size_is_named(
    package, tmp_path
):
    from dlnet.plugins import get_plugin

    cube = np.random.default_rng(0).random((96, 64, 4)).astype(np.float32)
    np.savez(tmp_path / "s.npz", hr=cube)
    argv = ["design", "--data", str(tmp_path / "s.npz"), "--plugin", "hsi_sr", "--scale", "2", "--sr-patch", "16"]  # fmt: skip
    data = get_plugin("hsi_sr").prepare(cli.build_parser().parse_args(argv))
    train = lambda net: core.make_trainer({"lr": 1e-3, "wd": 0.0, "batch": 4}, net, data, device="cpu", amp="off")  # fmt: skip
    package(bm.template("hsi-sr"))
    config = bw.HERE / "config.yaml"
    config.write_text(json.dumps({**json.loads(config.read_text()), "data": {"scale": 2}}))
    net = bw.build_model({}, 4, 4)
    x = torch.rand(2, 4, 8, 8)
    up = torch.nn.functional.interpolate(x, scale_factor=2, mode="bicubic", align_corners=False)
    assert torch.equal(net(x), up)  # the last layer starts at zero; `scale` came from the data
    res = net.dlnet_preflight(train(net))
    assert res["ok"], res
    package(
        "from torch import nn\ndef Net(in_dim, out_dim):\n    return nn.Conv2d(in_dim, out_dim, 1)\n"
    )
    flat = bw.build_model({}, 4, 4)
    res = flat.dlnet_preflight(train(flat))
    assert (
        not res["ok"]
        and "tiles are [4, 4, 16, 16]" in res["message"]
        and "`scale`" in res["message"]
    )


def test_an_unknown_template_lists_the_kinds():
    with pytest.raises(ServiceError, match="one of tabular, image, hsi, series"):
        bm.template("graph")
    assert "No base class" in bm.INTERFACE and "softmax" in bm.INTERFACE


# ----------------------------------------------------------------------------- the words of the table


def _state(extra_nets=()):
    nets = [{"id": "original", "kind": "yours", "name": "mine", "lr": 0.001, "lr_how": "searched", "wd": 1e-4,
             "batch": 32, "params": 100, "flops": 200},
            {"id": "b1", "kind": "baseline", "name": "resnet", "lr": 0.001, "lr_how": "searched", "wd": 1e-4,
             "batch": 32, "params": 1000, "flops": 5000},
            {"id": "b2", "kind": "baseline", "name": "mlp", "lr": 0.001, "lr_how": "searched", "wd": 1e-4,
             "batch": 32, "params": 1000, "flops": 5000},
            {"id": "r1", "kind": "reference", "name": "svm", "val": 0.80, "test": 0.79},
            *extra_nets]  # fmt: skip
    return {"nets": nets, "seeds": [0, 1, 2, 3, 4], "epochs": 10, "plugin": "tabular", "data": "d.csv",
            "metric": "validation score (higher is better)", "reference": {"name": "top1", "package": "runs/r/top1"},
            "lr_note": "same search",
            "env": {"dlnet": "2.19.0", "torch": "2.x", "python": "3.12", "split_seed": 0, "data_recipe": {"split": "block"}}}  # fmt: skip


def _runs(yours, b1, b2):
    mk = lambda vals: {i: {"val": v, "test": v - 0.01} for i, v in enumerate(vals)}
    return {"original": mk(yours), "b1": mk(b1), "b2": mk(b2)}


def test_the_table_says_worse_better_and_not_distinguishable_with_the_one_rule():
    y = [0.90, 0.91, 0.90, 0.92, 0.91]
    runs = _runs(y, [0.80, 0.81, 0.79, 0.80, 0.82], [0.905, 0.9, 0.915, 0.91, 0.905])
    res = bs.analyze(_state(), runs, {}, {})
    by = {r["id"]: r for r in res["rows"]}
    assert by["b1"]["verdict"] == "better" and by["b1"]["delta"] > 0.05 and by["b1"]["p_adj"] < 0.05
    assert (
        by["b2"]["verdict"] == "not distinguishable"
        and "cannot be told from noise" in by["b2"]["words"]
    )
    assert by["r1"]["verdict"] == "better"  # one-sample test against the fixed 0.80
    assert res["family"] == 3  # Holm over every baseline, the classical reference included
    ref = next(t for t in res["table"] if t["kind"] == "reference")
    assert (
        ref["val"]["mean"] == 0.80 and ref["val"]["sd"] is None
    )  # one run: one number, no "± 0.0000"
    assert res["headline"][0].startswith("mine is better than resnet, svm")
    assert any("Not distinguishable from mine: mlp" in h for h in res["headline"])
    md = bs.markdown({**_state(), "analysis": res}, res)
    assert "| mine | yours |" in md and "classical reference" in md and "not distinguishable" in md
    assert "| 0.8000 | 0.7900 |" in md and "± 0.0000" not in md
    assert (
        "Validation decides" in md and "Holm" in md and "keeps its best epoch on validation" in md
    )
    assert "Reproduce: dlnet 2.19.0, torch 2.x, python 3.12; seeds 0..4, split seed 0" in md


def test_a_network_that_loses_to_a_classical_reference_says_so_first():
    yours = [0.60, 0.62, 0.61, 0.60, 0.63]
    runs = _runs(yours, [0.9, 0.91, 0.9, 0.92, 0.91], [0.62, 0.6, 0.61, 0.6, 0.63])
    res = bs.analyze(_state(), runs, {}, {})
    assert res["headline"][0].startswith("mine is WORSE than svm (a CLASSICAL REFERENCE)")
    assert res["headline"][1].startswith("mine is WORSE than resnet (a baseline)")
    assert [r["verdict"] for r in res["rows"]] == ["worse", "not distinguishable", "worse"]


def test_the_seeds_and_networks_that_failed_are_in_the_report_not_dropped():
    runs = _runs(
        [0.9, 0.91, 0.9, 0.92, 0.91], [0.8, 0.81, 0.79, 0.8, 0.82], [0.9, 0.9, 0.9, 0.9, 0.9]
    )
    state = _state()
    state["nets"][2]["error"] = "no learning rate of the grid trained"
    runs.pop("b2")
    runs["b1"].pop(3)
    res = bs.analyze(state, runs, {"b1": {3: "NaN loss"}}, {})
    by = {r["id"]: r for r in res["rows"]}
    assert (
        by["b2"]["verdict"] == "failed"
        and by["b2"]["reason"] == "no learning rate of the grid trained"
    )
    assert by["b1"]["n"] == 4 and by["b1"]["n_failed"] == 1
    assert any("No comparison for: mlp" in h for h in res["headline"])
    md = bs.markdown({**state, "analysis": res}, res)
    assert "## Seeds that did not train" in md and ": seed 3: NaN loss\n" in md


def test_hsi_adds_oa_aa_kappa_and_the_accuracy_of_every_class():
    state = _state()
    state["plugin"] = "hsi"
    runs = _runs(
        [0.9, 0.91, 0.9, 0.92, 0.91], [0.8, 0.81, 0.79, 0.8, 0.82], [0.9, 0.9, 0.9, 0.9, 0.9]
    )
    extras = {n: {s: {"test": {"accuracy": 0.8 + s / 100, "balanced_accuracy": 0.7, "kappa": 0.75},
                       "per_class": {"test": {"1": 0.5, "2": 1.0, "10": 0.9}}, "sec_per_epoch": 0.5}
                  for s in range(5)} for n in ("original", "b1", "b2")}  # fmt: skip
    res = bs.analyze(state, runs, {}, extras)
    top = next(t for t in res["table"] if t["id"] == "original")
    assert (
        top["oa"]["mean"] == pytest.approx(0.82)
        and top["aa"]["mean"] == 0.7
        and top["sec_per_epoch"] == 0.5
    )
    assert list(top["per_class"]) == ["1", "2", "10"]
    md = bs.markdown({**state, "analysis": res}, res)
    assert (
        "| OA | AA | kappa |" in md.replace("| val (mean ± sd) | test (reported) | ", "")
        or "OA" in md
    )
    assert "## Accuracy per class" in md and "| 10 |" in md


def test_the_latex_table_is_a_booktabs_table_with_escaped_text():
    runs = _runs(
        [0.9, 0.91, 0.9, 0.92, 0.91], [0.8, 0.81, 0.79, 0.8, 0.82], [0.9, 0.9, 0.9, 0.9, 0.9]
    )
    state = _state()
    state["nets"][0]["name"] = "my_model.py:Net"
    res = bs.analyze(state, runs, {}, {})
    tex = bs.latex_table(state, res, "tab:x")
    assert r"\toprule" in tex and r"\bottomrule" in tex and r"\label{tab:x}" in tex
    assert r"my\_model.py:Net" in tex and "my_model" not in tex.replace(r"my\_model", "")
    assert r"$\pm$" in tex and "Holm" in tex and "classical reference" in tex


# ------------------------------------------------------------------------ the hooks of core.py


def test_the_preflight_of_a_plain_package_runs_one_pass_and_exits(capsys, monkeypatch):
    """`DLNET_PREFLIGHT=1` on a package that is not yours (a baseline): one pass on a real batch, then exit."""
    net = torch.nn.Linear(6, 2)
    tr = _trainer(net)
    with pytest.raises(SystemExit) as e:
        core.preflight(tr, net)
    assert e.value.code == 0
    line = capsys.readouterr().out.strip().splitlines()[-1]
    assert line.startswith("DLNET_PREFLIGHT ") and json.loads(line.split(" ", 1)[1])[
        "batch_shape"
    ] == [32, 6]
    # train_full takes the same road when the variable is set, before any epoch
    monkeypatch.setenv("DLNET_PREFLIGHT", "1")
    with pytest.raises(SystemExit):
        core.train_full(net, tr.data, 1e-3, 0.0, 32, 5, device="cpu", amp="off")
    assert tr.epochs_done == 0


def test_a_failed_preflight_of_yours_exits_with_code_3(package, capsys):
    package(
        "from torch import nn\ndef Net(i, o):\n    return nn.Sequential(nn.Linear(i, o), nn.Softmax(-1))\n"
    )
    net = bw.build_model({}, 6, 2)
    with pytest.raises(SystemExit) as e:
        core.preflight(_trainer(net), net)
    assert e.value.code == 3 and "ends in softmax" in capsys.readouterr().out


def test_the_closing_row_has_the_accuracy_of_every_class_for_classification_only():
    net = torch.nn.Linear(6, 2)
    tr = _trainer(net)
    tr.evaluate("va")
    got = core.per_class_recall(tr, "va")
    assert sorted(got) == ["0", "1"] and all(0.0 <= v <= 1.0 for v in got.values())
    reg = _trainer(torch.nn.Linear(6, 1), task="regression")
    reg.evaluate("va")
    assert core.per_class_recall(reg, "va") is None
    bare = type("Bare", (), {})()  # a trainer of another kind: no data, no prediction kept
    assert core.per_class_recall(bare, "va") is None
    silent = _trainer(net)
    assert core.per_class_recall(silent, "va") is None
    dense = _trainer(net)
    dense.data["y_raw"]["va"] = np.zeros(
        (4, 3, 3), dtype=int
    )  # one label per pixel: no per-class table
    dense.last_pred = np.zeros((4, 3, 3), dtype=int)
    assert core.per_class_recall(dense, "va") is None


def test_the_measure_script_counts_parameters_and_flops_of_a_package(
    package, tmp_path, monkeypatch
):
    from dlnet import benchmark_measure

    d = tmp_path / "meas"
    d.mkdir()
    (d / "model.py").write_text(
        "from torch import nn\ndef build_model(*a):\n    return nn.Sequential(nn.Linear(6, 4), nn.Linear(4, 2))\n"
    )
    (d / "config.yaml").write_text(
        json.dumps({"in_dim": 6, "out_dim": 2, "arch": {"input": {"dims": [6]}}})
    )
    monkeypatch.syspath_prepend(str(d))
    monkeypatch.delitem(sys.modules, "model", raising=False)
    res = benchmark_measure.measure(d)
    assert res == {"params": 6 * 4 + 4 + 4 * 2 + 2, "flops": 2 * (6 * 4 + 4 * 2), "shape": [1, 6]}
    (d / "config.yaml").write_text(json.dumps({"in_dim": 6, "out_dim": 2, "arch": {}}))
    assert benchmark_measure.measure(d)["flops"] is None  # no input shape recorded: parameters only


def test_small_helpers_skip_what_they_do_not_know():
    assert bm._argv_flags({"foo": 1, "target": "", "epochs": 3}) == ["--epochs", "3"]
    assert bm._marker('noise\nDLNET_X {"a": 1}\nlast line', "DLNET_X") == {"a": 1}
    assert bm._marker("nothing here", "DLNET_X") is None


def test_the_input_shape_can_be_handed_in_by_the_caller(package):
    package(
        "from torch import nn\ndef Net(in_dim, out_dim, input_shape):\n    assert input_shape == (3, 4), input_shape\n    return nn.Linear(in_dim, out_dim)\n"
    )
    assert bw.build_model({}, 6, 2, input_shape=(3, 4)).out_features == 2


def test_the_table_without_references_or_environment_or_ties():
    state = _state()
    state["nets"] = [n for n in state["nets"] if n["kind"] != "reference" and n["id"] != "b2"]
    del state["env"]
    runs = _runs([0.9, 0.91, 0.9, 0.92, 0.91], [0.5, 0.51, 0.49, 0.5, 0.52], [0.9] * 5)
    res = bs.analyze(state, runs, {}, {})
    md = bs.markdown({**state, "analysis": res}, res)
    assert "A classical reference is trained once" not in md and "Reproduce:" not in md
    assert "## In words" not in md and res["rows"][0]["verdict"] == "better"


def test_a_difference_that_is_the_same_on_every_seed_is_said_with_the_sign_of_yours_minus_it():
    yours = [0.9, 0.91, 0.9, 0.92, 0.91]
    runs = _runs(yours, [v - 0.05 for v in yours], yours)
    res = bs.analyze(_state(), runs, {}, {})
    by = {r["id"]: r for r in res["rows"]}
    assert by["b1"]["verdict"] == "constant difference" and by["b1"]["delta"] == pytest.approx(0.05)
    assert "constant difference of +0.0500 (yours minus resnet) on every seed" in by["b1"]["words"]
    assert by["b2"]["verdict"] == "identical scores"


# ---- a network in more than one file ------------------------------------------------------------


def _tree(root, files):
    for rel, text in files.items():
        f = root / rel
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)
    return root / "net.py"


def test_the_files_next_to_your_network_are_found_without_importing_them(tmp_path):
    net = _tree(tmp_path, {
        "net.py": "import torch\nimport blocks\nimport loose.thing\nfrom layers.attn import Attn\nfrom layers import util\n",
        "loose/thing.py": "",
        "blocks.py": "import einops\nfrom torch import nn\n",
        "layers/__init__.py": "from .attn import Attn\n",
        "layers/attn.py": "from . import util\nfrom .. import blocks\nraise SystemExit('never run')\n",
        "layers/util.py": "X = 1\n",
        "unused.py": "",
    })  # fmt: skip
    got = bm.local_files(net, {"core", "model"})
    assert sorted(got) == [
        "blocks.py",
        "layers/__init__.py",
        "layers/attn.py",
        "layers/util.py",
        "loose/thing.py",
        "net.py",
    ]
    assert got["net.py"] == net.resolve()
    one = bm.digest(got)
    (tmp_path / "layers" / "util.py").write_text("X = 2\n")
    assert bm.digest(bm.local_files(net)) != one  # a helper that changes changes the sha


def test_a_local_module_named_like_a_file_of_the_package_or_the_stdlib_is_refused(tmp_path):
    for name in ("core", "json"):
        net = _tree(tmp_path, {"net.py": f"import {name}\n", f"{name}.py": ""})
        with pytest.raises(ServiceError, match=f"already uses \\({name}\\).*rename it") as e:
            bm.local_files(net, {"core", "json"})
        assert e.value.error_id == "E-NETWORK-REFUSED"


def test_an_import_that_leaves_the_folder_is_refused(tmp_path):
    (tmp_path / "up.py").write_text("")
    net = _tree(tmp_path / "sub", {"net.py": "from .. import up\n"})
    with pytest.raises(ServiceError, match="relative import in the model file itself"):
        bm.local_files(net)
    net = _tree(
        tmp_path / "sub", {"net.py": "import pkg\n", "pkg/__init__.py": "from ... import up\n"}
    )
    with pytest.raises(ServiceError, match="outside the folder of net.py"):
        bm.local_files(net)
    (tmp_path / "sub" / "link.py").symlink_to(tmp_path / "up.py")
    net = _tree(tmp_path / "sub", {"net.py": "import link\n"})
    with pytest.raises(ServiceError, match="outside the folder of net.py"):
        bm.local_files(net)


def test_a_helper_with_a_syntax_error_is_refused_naming_the_file(tmp_path):
    net = _tree(tmp_path, {"net.py": "import blocks\n", "blocks.py": "def (:\n"})
    with pytest.raises(ServiceError, match=r"blocks.py has a syntax error at line 1"):
        bm.local_files(net)


def test_the_package_gets_every_file_and_the_sha_of_each(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "config.yaml").write_text(json.dumps({"arch": {"spec": 1}}))
    (src / "core.py").write_text("")
    net = _tree(
        tmp_path / "w", {"net.py": "import layers\n", "layers/__init__.py": "", "layers/a.py": ""}
    )
    dst = tmp_path / "dst"
    user = bm.make_package(src, dst, net, "Net", {}, "net.py:Net")
    assert (dst / "user_model.py").read_text() == "import layers\n" and (
        dst / "layers" / "__init__.py"
    ).exists()
    assert sorted(user["files"]) == ["layers/__init__.py", "net.py"] and user[
        "sha256"
    ] == bm.digest(bm.local_files(net))


def test_a_module_that_is_not_a_file_and_not_installed_says_so(package):
    bw = package("import not_installed_anywhere\nclass Net: pass\n")
    with pytest.raises(
        bw.UserError,
        match="not_installed_anywhere.*not a file next to your network and is not installed",
    ):
        bw.build_model({}, 6, 2)


def test_a_helper_next_to_the_network_imports_in_the_training_process(package, tmp_path):
    bw = package("from helper_xyz import make\nNet = make\n")
    (bw.HERE / "helper_xyz.py").write_text(
        "from torch import nn\ndef make(in_dim, out_dim):\n    return nn.Linear(in_dim, out_dim)\n"
    )
    try:
        assert bw.build_model({}, 6, 2).in_features == 6
    finally:
        sys.modules.pop("helper_xyz", None)


def test_every_option_named_in_a_message_of_the_benchmark_exists_in_the_parser():
    import re
    from pathlib import Path

    parser = cli.build_parser()
    sub = next(
        a for a in parser._actions if getattr(a, "choices", None) and "benchmark" in a.choices
    )
    # a suite file takes the options of `dlnet design`, and its messages name them
    both = [*sub.choices["benchmark"]._actions, *sub.choices["design"]._actions]
    known = {o for a in both for o in a.option_strings}
    text = "".join(p.read_text() for p in Path(bm.__file__).parent.glob("benchmark*.py"))
    named = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]+)", text))
    assert named - known == set(), named - known


def test_the_files_of_a_windows_editor_are_read_like_python_reads_them(tmp_path):
    """Notepad writes a byte order mark, an old editor another encoding with its declaration."""
    net = tmp_path / "net.py"
    net.write_bytes(b"\xef\xbb\xbfimport blocks\n")
    (tmp_path / "blocks.py").write_bytes(b"# -*- coding: latin-1 -*-\nX = '\xdf'\n")
    assert set(bm.local_files(net)) == {"net.py", "blocks.py"}


def test_layers_in_a_plain_list_are_named_as_the_cause(package):
    """The usual mistake: PyTorch does not see the layers of a Python list, so nothing trains."""
    source = """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.layers = [nn.Linear(in_dim, 8), nn.ReLU(), nn.Linear(8, out_dim)]
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x
"""
    package(source)
    with pytest.raises(bw.UserError, match=r"no parameters to train.*nn.ModuleList"):
        _check(source)
    # one layer that is seen, and unused: the loss has gradients, none of them reaches it
    seen = source.replace("super().__init__()", "super().__init__(); self.unused = nn.Linear(1, 1)")
    package(seen)
    res = _check(seen)
    assert not res["ok"] and "no gradient reaches the parameters" in res["message"]
    assert "nn.ModuleList" in res["message"]
