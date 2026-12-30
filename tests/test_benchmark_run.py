"""v2.19.0 `dlnet benchmark`: real trainings (dlnet/benchmark.py on trials.py): the scheduler, the
learning-rate stage, resume, a changed file, the CLI and the MCP tool. CPU, tiny data, a few seconds
each. Every training is a real `train.py` of a real package (nothing is faked)."""

from __future__ import annotations

import json
import shutil
import subprocess
import time

import pytest
from test_trials import ws  # noqa: F401  (a workspace with one designed tabular package)

from dlnet import benchmark, benchmark_cli, benchmark_model, cli, service, trials
from dlnet.service import ServiceError

NET = """
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim, width=16):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(in_dim, width), nn.ReLU(), nn.BatchNorm1d(width), nn.Linear(width, out_dim))
    def forward(self, x):
        return self.body(x)
"""
HP = {"target": "y", "epochs": 2, "device": "cpu", "amp": "off"}
GRID = (0.001, 0.003)


@pytest.fixture
def bench(ws):  # noqa: F811
    root, pkg = ws
    (root / "mymodel.py").write_text(NET)
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 3)
    b = benchmark.Benchmarks(trials.Trials(wsp, jobs))
    b.poll = 0.2
    yield b, root, pkg
    jobs.shutdown()


def _wait(b, name, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        g = b.get(name)
        if g["status"] != "running":
            return g
        time.sleep(0.3)
    raise AssertionError("benchmark did not end")


def _start(b, **kw):
    args = {"models": ["mymodel.py:Net"], "against": ["runs/r"], "data": "data/t.csv", "hparams": HP, "seeds": 3,
            "grid": GRID, "slots": 3, **kw}  # fmt: skip
    return b.start(**args)


def test_a_benchmark_trains_every_network_and_writes_the_table(bench):
    b, root, _pkg = bench
    g = _start(b, name="full")
    g = _wait(b, "full")
    assert g["status"] == "done", g["error"]
    res = g["analysis"]
    names = [t["name"] for t in res["table"]]
    assert names[0] == "mymodel.py:Net" and "top1" in names[1] or len(names) >= 3
    kinds = [t["kind"] for t in res["table"]]
    assert kinds[0] == "yours" and "baseline" in kinds and "reference" in kinds
    yours = res["table"][0]
    assert yours["lr"] in GRID and yours["lr_how"].startswith("searched in 0.001, 0.003")
    assert (
        set(yours["tune"]) == {"0.001", "0.003"} and yours["val"]["n"] == 3 and yours["params"] > 0
    )
    assert yours["flops"] and yours["sec_per_epoch"] > 0 and yours["oa"]["mean"] is not None
    assert len(yours["per_class"]) == 2  # per-class accuracy of the test split
    # every network was trained with the SAME seeds and epochs: 2 networks x (2 lr + 3 seeds) trainings
    n_nets = sum(t["kind"] != "reference" for t in res["table"])
    assert len(list((root / "trials").glob("tr-*"))) >= n_nets * 5
    assert {r["verdict"] for r in res["rows"]} <= {
        "better",
        "worse",
        "not distinguishable",
        "too few seeds",
    }
    # files
    d = root / "benchmarks" / "full"
    assert json.loads((d / "benchmark.json").read_text())["analysis"]["family"] == res["family"]
    assert (
        "## Table" in (d / "benchmark.md").read_text()
        and r"\toprule" in (d / "benchmark.tex").read_text()
    )
    # the trial folder of yours keeps the file and its sha256, like every other trial
    t = next(
        x for x in b.trials.listing() if "mymodel.py:Net" in x["title"] and "eval" in x["title"]
    )
    folder = root / "trials" / t["id"] / "package"
    cfg = json.loads((folder / "config.yaml").read_text())
    assert (folder / "user_model.py").read_text() == NET
    assert cfg["arch"]["user"]["files"] == {
        "mymodel.py": benchmark_model.sha256(root / "mymodel.py")
    }
    assert (root / "trials" / t["id"] / "metrics.jsonl").exists()
    # the same command goes on from the saved benchmark: nothing is trained again
    n = len(list((root / "trials").glob("tr-*")))
    again = _start(b, name="full")
    assert again["status"] == "done" and len(list((root / "trials").glob("tr-*"))) == n
    assert any(r["id"] == "full" for r in b.listing())
    assert b.export("full")["tex"].endswith("benchmark.tex")


def test_a_changed_file_is_reported_and_never_mixed_with_the_old_results(bench):
    b, root, _pkg = bench
    _start(b, name="chg", driver=False)
    old = (root / "mymodel.py").read_text()
    with pytest.raises(ServiceError, match="made with other settings"):  # same name, other settings
        _start(b, name="chg", seeds=4)
    (root / "mymodel.py").write_text(old + "\n# one more comment\n")
    with pytest.raises(
        ServiceError,
        match=r"mymodel.py \(changed\).*changed since this benchmark started.*never mixed.*--run-name",
    ) as e:
        _start(b, name="chg")
    assert e.value.error_id == "E-EXISTS"
    assert b.get("chg")["nets"][0]["sha256"] != benchmark_model.sha256(root / "mymodel.py")
    # the default name comes from the settings only, so the changed file meets the old folder, too
    _start(b, driver=False)
    (root / "mymodel.py").write_text(old)
    with pytest.raises(ServiceError, match="changed since"):
        _start(b)  # an edit after the start (here: back to the old text) is a change of the file
    b.cancel("chg")


def test_a_fixed_learning_rate_is_said_to_be_one_sided_and_a_stopped_benchmark_goes_on(bench):
    b, _root, _pkg = bench
    g = _start(b, lr=0.002, name="fixed", driver=False)
    assert (
        g["progress"]["total"] == len(g["items"])
        and g["progress"]["decided"] <= g["progress"]["total"]
    )
    yours, base = g["nets"][0], g["nets"][1]
    assert yours["lr"] == 0.002 and yours["lr_how"] == "fixed (--lr)" and base["lr"] is None
    assert (
        g["lr_note"].startswith("ONE-SIDED: yours was fixed at 0.002")
        and "baselines were searched" in g["lr_note"]
    )
    assert {it["phase"] for it in g["items"] if it["variant"] == "original"} == {"eval"}
    c = b.cancel("fixed")
    assert c["status"] == "cancelled"
    assert b.cancel("fixed")["status"] == "cancelled"  # a finished benchmark is left alone
    g = _wait(b, _start(b, lr=0.002, name="fixed")["id"])  # asked again on purpose: it goes on
    assert g["status"] == "done" and g["analysis"]["table"][0]["lr"] == 0.002


def test_without_a_search_every_network_keeps_the_rate_of_its_recipe(bench):
    b, root, pkg = bench
    g = _start(b, tune=False, name="notune")
    arch = json.loads((root / pkg / "config.yaml").read_text())["arch"]
    assert g["nets"][0]["lr"] == arch["lr"] and g["nets"][1]["lr"] == arch["lr"]
    assert g["nets"][0]["lr_how"].startswith("recipe of") and g["lr_note"].startswith(
        "no learning-rate search"
    )
    g = _wait(b, "notune")
    assert g["status"] == "done" and all(it["phase"] == "eval" for it in g["items"])


@pytest.mark.parametrize(("lr", "mine", "how"), [(None, 0.003, "the only rate given"), (0.001, 0.001, "fixed (--lr)")])  # fmt: skip
def test_one_rate_is_no_search_and_trains_nothing_to_choose_it(bench, lr, mine, how):
    b, _root, _pkg = bench
    g = _start(b, grid=(0.003,), lr=lr, name=f"one-{mine:g}", driver=False)
    assert [n["lr"] for n in g["nets"][:2]] == [mine, 0.003]
    assert [n["lr_how"] for n in g["nets"][:2]] == [how, "the only rate given"]
    assert len(g["items"]) == 6 and {it["phase"] for it in g["items"]} == {"eval"}
    assert g["lr_note"] == (f"no learning-rate search: yours was trained at {mine:g} and every baseline at 0.003, "
                            "the rates given.")  # fmt: skip
    b.cancel(g["id"])


def test_a_stopped_benchmark_goes_on_where_it_was_in_a_new_process(ws):  # noqa: F811
    """The process ends while trainings run (here: its job queue is shut down); a new process given the
    same command finishes the benchmark without training a finished trial again."""
    root, _pkg = ws
    (root / "mymodel.py").write_text(NET)
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 3)
    first = benchmark.Benchmarks(trials.Trials(wsp, jobs))
    g = _start(first, name="power", driver=False)
    end = time.time() + 120
    while time.time() < end and not any(
        t["status"] == "succeeded" for t in first.trials.listing() if "power" in t["title"]
    ):
        first.advance("power")
        time.sleep(0.3)
    jobs.shutdown()
    done_before = {
        t["id"]
        for t in first.trials.listing()
        if "power" in t["title"] and t["status"] == "succeeded"
    }
    assert done_before and g["status"] == "running"
    jobs2 = service.Jobs(wsp, 3)
    try:
        second = benchmark.Benchmarks(trials.Trials(wsp, jobs2))
        second.poll = 0.2
        _start(second, name="power")
        g = _wait(second, "power")
        assert g["status"] == "done", g["error"]
        assert done_before <= {
            t["id"] for t in second.trials.listing() if t["status"] == "succeeded"
        }
        titles = [
            t["title"]
            for t in second.trials.listing()
            if "power" in t["title"] and t["status"] == "succeeded"
        ]
        assert len(titles) == len(set(titles))  # no (network, phase, seed, lr) trained twice
    finally:
        jobs2.shutdown()


def test_a_baseline_that_cannot_start_is_listed_failed_and_the_rest_goes_on(bench, monkeypatch):
    b, _root, _pkg = bench
    real = b.trials.start

    def start(package, *a, **k):
        if package.endswith(
            "/nets/b1"
        ):  # what a package edited after the export looks like to the trials
            raise ServiceError(
                "b1 does not match its export manifest (train.py was modified)",
                error_id="E-PACKAGE-INVALID",
            )
        return real(package, *a, **k)

    monkeypatch.setattr(b.trials, "start", start)
    _start(b, name="tamper")
    g = _wait(b, "tamper")
    assert g["status"] == "done"
    base = next(t for t in g["analysis"]["table"] if t["kind"] == "baseline")
    assert "no learning rate of the grid trained" in base["error"]
    row = next(r for r in g["analysis"]["rows"] if r["id"] == "b1")
    assert row["verdict"] == "failed"
    assert g["analysis"]["table"][0]["val"]["n"] == 3  # yours trained anyway


COUNTING = """
from torch import nn
calls = [0]
class Net(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.f = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        calls[0] += 1
        if calls[0] > 3:
            raise RuntimeError('my own bug at step %d' % calls[0])
        return self.f(x)
"""


def test_a_network_that_breaks_during_training_fails_the_benchmark_with_its_own_words(bench):
    """The preflight passes (it needs three forward passes); the bug shows later, in training: two
    epochs are at least four passes, whatever batch size the design of the fixture chose."""
    b, root, _pkg = bench
    (root / "mymodel.py").write_text(COUNTING)
    _start(b, name="breaks")
    g = _wait(b, "breaks")
    assert g["status"] == "failed" and "your network did not train" in g["error"]
    assert "nothing to compare" in g["error"]


def test_a_baseline_that_is_not_yours_to_fix_is_not_a_reason_to_stop(bench):
    b, _root, pkg = bench
    g = _start(
        b, name="plain", against=[pkg], driver=False
    )  # a package, no run folder: no classical references
    assert [n["kind"] for n in g["nets"]] == ["yours", "baseline"]
    b.cancel("plain")


def test_what_cannot_be_benchmarked_is_refused_before_anything_trains(bench):
    b, root, pkg = bench
    with pytest.raises(ServiceError, match="at least 3 seeds"):
        _start(b, seeds=2)
    with pytest.raises(ServiceError, match=r"--model FILE.py:Name is needed"):
        _start(b, models=[])
    with pytest.raises(ServiceError, match="--against needs a run folder"):
        _start(b, against=[])
    with pytest.raises(ServiceError, match="more than the limit of 400"):
        _start(b, seeds=300)
    with pytest.raises(ServiceError, match="1-100 characters"):
        _start(b, name="bad name!")
    with pytest.raises(ServiceError, match="file not found"):
        _start(b, models=["nope.py:Net"])
    (root / "empty").mkdir()
    with pytest.raises(ServiceError, match="empty is not a package"):
        _start(b, against=["empty"])
    (root / "runs" / "norun").mkdir()
    (root / "runs" / "norun" / "leaderboard.json").write_text('{"top_k": []}')
    with pytest.raises(ServiceError, match="holds no package"):
        _start(b, against=["runs/norun"])
    (root / "runs" / "r" / "junk").mkdir()
    (root / "bare.json").write_text("{}")
    with pytest.raises(ServiceError, match="not a package"):
        _start(b, against=["runs/r/junk"])
    # a second package of another data recipe is refused: one split, one preprocessing for everyone
    other = root / "runs" / "other"
    shutil.copytree(root / pkg, other)
    cfg = json.loads((other / "config.yaml").read_text())
    cfg["split_seed"] = 99
    (other / "config.yaml").write_text(json.dumps(cfg))
    with pytest.raises(ServiceError, match=r"another data recipe \(split_seed: 99 against 0\)"):
        _start(b, against=[pkg, "runs/other"])
    assert not (root / "benchmarks" / "never").exists()


def test_the_preflight_names_what_to_change_before_a_folder_is_made(bench):
    b, root, _pkg = bench
    bad = {
        "wrong shape": ("from torch import nn\ndef Net(in_dim, out_dim):\n    return nn.Sequential(nn.Unflatten(1, (1, 6)), nn.Conv2d(1, 2, 3))\n",
                        r"failed on a batch of shape \[128, 6\]|failed on a batch of shape \[\d+, 6\]"),
        "import": ("import torch\nraise ValueError('boom')\n", r"importing mymodel.py raised ValueError: boom\n  your file, line 2"),
        "tuple": ("from torch import nn\nclass Net(nn.Module):\n    def __init__(self, i, o):\n        super().__init__()\n        self.f = nn.Linear(i, o)\n    def forward(self, x):\n        return self.f(x), 1\n",
                  "returned tuple, not one tensor"),
        "softmax": ("from torch import nn\nclass Net(nn.Module):\n    def __init__(self, i, o):\n        super().__init__()\n        self.f = nn.Linear(i, o)\n    def forward(self, x):\n        return self.f(x).softmax(-1)\n",
                    "ends in softmax"),
    }  # fmt: skip
    import re

    for what, (src, pattern) in bad.items():
        (root / "mymodel.py").write_text(src)
        with pytest.raises(ServiceError) as e:
            _start(b, name="never")
        assert re.search(pattern, str(e.value), re.DOTALL), (what, str(e.value))
        assert e.value.error_id == "E-NETWORK-REFUSED"
    assert not (root / "benchmarks" / "never").exists()
    (root / "mymodel.py").write_text(NET)
    ok = b.check(["mymodel.py:Net"], ["runs/r"], "data/t.csv", HP, ["width=8"])
    assert ok[0]["ok"] and ok[0]["batch_shape"][1] == 6 and ok[0]["model"] == "mymodel.py:Net"


def test_the_preflight_of_the_subprocess_reports_timeouts_and_silence(bench, monkeypatch):
    b, root, pkg = bench
    real = benchmark_model._run

    def hang(argv, cwd, env, timeout):
        raise subprocess.TimeoutExpired(argv, timeout)

    monkeypatch.setattr(benchmark_model, "_run", hang)
    with pytest.raises(ServiceError, match="did not finish in 900 s"):
        b.check(["mymodel.py:Net"], ["runs/r"], "data/t.csv", HP)
    monkeypatch.setattr(
        benchmark_model,
        "_run",
        lambda *a, **k: subprocess.CompletedProcess(
            a, 1, "", "Traceback...\nValueError: the data has no column y\n"
        ),
    )
    with pytest.raises(
        ServiceError, match="(?s)could not be built or the data not loaded.*no column y"
    ):
        b.check(["mymodel.py:Net"], ["runs/r"], "data/t.csv", HP)
    monkeypatch.setattr(benchmark_model, "_run", real)
    monkeypatch.setattr(
        benchmark_model, "measure", lambda *a: (_ for _ in ()).throw(ServiceError("x"))
    )
    with pytest.raises(ServiceError):
        _start(b, name="nomeasure")
    monkeypatch.undo()
    real_measure = benchmark_model.measure
    monkeypatch.setattr(
        benchmark_model, "_run", lambda *a, **k: subprocess.CompletedProcess(a, 1, "", "boom")
    )
    with pytest.raises(ServiceError, match="could not be measured:\nboom"):
        real_measure(root / pkg)


def test_the_ground_truth_file_is_a_full_path_for_the_scripts_and_a_relative_one_in_the_state(
    bench, monkeypatch
):
    b, root, _pkg = bench
    (root / "data" / "gt.mat").write_bytes(b"x")
    assert b._absolute({"target": "y"}) == {"target": "y"}
    assert b._absolute({"gt": "data/gt.mat"})["gt"] == str(root / "data" / "gt.mat")
    seen = []
    monkeypatch.setattr(
        benchmark_model, "preflight", lambda pkg, data, hp, **k: seen.append(hp) or {"ok": True}
    )
    g = _start(b, name="gt", hparams={**HP, "gt": "data/gt.mat"}, driver=False)
    assert seen[0]["gt"] == str(root / "data" / "gt.mat") and g["hparams"]["gt"] == "data/gt.mat"
    b.cancel("gt")


def test_the_rates_are_chosen_on_validation_with_ties_going_to_the_smaller(bench):
    b, _root, _pkg = bench
    s = {"grid": [0.001, 0.003], "seeds": [0, 1, 2], "items": [], "nets": [
        {"id": "original", "kind": "yours", "lr": None, "name": "n"}]}  # fmt: skip
    s["items"] = [{"variant": "original", "seed": 1000, "phase": "tune", "lr": g, "trial": None, "error": "x", "attempts": 0}
                  for g in (0.001, 0.003)]  # fmt: skip
    b._settle(s)
    assert s["nets"][0]["error"].startswith("no learning rate") and s["status"] == "failed"
    assert "your network did not train" in s["error"]


# ------------------------------------------------------------------------------------------ the CLI


def _cli(root, *argv):
    args = cli.build_parser().parse_args(["benchmark", *argv, "--workspace", str(root)])
    return benchmark_cli.run(args)


def test_the_cli_prints_a_template_checks_runs_shows_and_lists(ws, capsys):  # noqa: F811
    root, _pkg = ws
    (root / "mymodel.py").write_text(NET)
    assert _cli(root, "--template", "hsi") == 0
    out = capsys.readouterr().out
    assert (
        out.startswith("# Your file is plain PyTorch")
        and "class Net(nn.Module)" in out
        and "Conv3d" in out
    )
    common = [
        "--model",
        "mymodel.py:Net",
        "--against",
        "runs/r",
        "--data",
        "data/t.csv",
        "--target",
        "y",
    ]
    assert _cli(root, "check", *common, "--device", "cpu") == 0
    assert "mymodel.py:Net: ok, batch [" in capsys.readouterr().out
    assert _cli(root, "list") == 0
    capsys.readouterr()
    assert (
        _cli(
            root,
            *common,
            "--epochs",
            "2",
            "--seeds",
            "3",
            "--lr-grid",
            "0.001,0.003",
            "--device",
            "cpu",
            "--amp",
            "off",
            "--jobs",
            "3",
            "--run-name",
            "cli1",
            "--json",
        )
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "done" and out["files"]["md"].endswith("benchmark.md")
    assert (
        _cli(root, "show", "cli1") == 0
        and "## Paired differences to mymodel.py:Net" in capsys.readouterr().out
    )
    assert _cli(root, "export", "cli1") == 0 and capsys.readouterr().out.strip().endswith(
        "benchmark.tex"
    )
    assert _cli(root, "cancel", "cli1") == 0 and "cli1: done" in capsys.readouterr().out
    assert _cli(root, "list") == 0 and "cli1" in capsys.readouterr().out
    assert _cli(root, "list", "--json") == 0 and any(
        r["id"] == "cli1" for r in json.loads(capsys.readouterr().out)["benchmarks"]
    )
    assert (
        _cli(root, "check", *common, "--json") == 0
        and json.loads(capsys.readouterr().out)["checks"][0]["ok"]
    )
    # the same command again prints the finished table without training
    assert (
        _cli(
            root,
            *common,
            "--epochs",
            "2",
            "--seeds",
            "3",
            "--lr-grid",
            "0.001,0.003",
            "--device",
            "cpu",
            "--amp",
            "off",
            "--run-name",
            "cli1",
        )
        == 0
    )
    assert "files: benchmarks/cli1/benchmark.json" in capsys.readouterr().out


def test_the_cli_says_what_is_missing_or_wrong(ws, capsys):  # noqa: F811
    root, _pkg = ws
    assert _cli(root, "--model", "x.py:N") == 2 and "needs --against" in capsys.readouterr().err
    assert (
        _cli(root, "check", "--against", "runs/r", "--data", "data/t.csv") == 2
        and "needs --model" in capsys.readouterr().err
    )
    assert _cli(root, "show") == 2 and "needs the benchmark name" in capsys.readouterr().err
    assert _cli(root, "show", "nope") == 2 and "unknown benchmark 'nope'" in capsys.readouterr().err
    full = ["--model", "x.py:N", "--against", "runs/r", "--data", "data/t.csv"]
    assert (
        _cli(root, *full, "--lr-grid", "a,b") == 2
        and "numbers separated by commas" in capsys.readouterr().err
    )
    assert _cli(root, *full, "--lr-grid", "0") == 2 and "above 0" in capsys.readouterr().err


def test_ctrl_c_stops_the_benchmark_and_the_same_command_goes_on(ws, capsys, monkeypatch):  # noqa: F811
    root, _pkg = ws
    (root / "mymodel.py").write_text(NET)
    monkeypatch.setattr(
        benchmark_cli, "_follow", lambda *a, **k: (_ for _ in ()).throw(KeyboardInterrupt())
    )
    argv = [
        "--model",
        "mymodel.py:Net",
        "--against",
        "runs/r",
        "--data",
        "data/t.csv",
        "--target",
        "y",
        "--run-name",
        "ctrlc",
        "--epochs",
        "2",
        "--device",
        "cpu",
        "--amp",
        "off",
    ]
    assert _cli(root, *argv) == 130
    assert "run the same command again to go on (ctrlc)" in capsys.readouterr().err
    assert (
        json.loads((root / "benchmarks" / "ctrlc" / "state.json").read_text())["status"]
        == "cancelled"
    )


def test_following_prints_progress_until_the_end(bench, capsys):
    b, _root, _pkg = bench
    g = _start(b, name="follow", tune=False)
    g = benchmark_cli._follow(b, "follow", __import__("sys").stderr)
    assert g["status"] == "done" and "trainings decided" in capsys.readouterr().err
    _start(b, name="cmdfail", models=["mymodel.py:Net"], driver=False)
    b._stop("cmdfail", "failed", "x")
    assert b.get("cmdfail")["status"] == "failed"


# ------------------------------------------------------------------------------------------ MCP


def test_the_mcp_tool_checks_starts_shows_and_refuses(ws):  # noqa: F811
    from dlnet import mcp_tools

    root, _pkg = ws
    (root / "mymodel.py").write_text(NET)
    (root / "models").mkdir(exist_ok=True)
    (root / "models" / "mymodel.py").write_text(NET)
    svc = mcp_tools.Service(root)
    base = {
        "model": ["models/mymodel.py:Net"],
        "against": ["runs/r"],
        "data": "data/t.csv",
        "target": "y",
        "epochs": 2,
    }
    try:
        assert isinstance(svc.call("dlnet_benchmark", {})["benchmarks"], list)
        assert svc.call("dlnet_benchmark", {"action": "template", "kind": "image"})[
            "file"
        ].startswith("# Your file")
        with pytest.raises(
            ServiceError, match="must be in models/"
        ) as e:  # a file a client could have written
            svc.call("dlnet_benchmark", {"action": "check", **base, "model": ["mymodel.py:Net"]})
        assert e.value.error_id == "E-PATH-REFUSED"
        chk = svc.call("dlnet_benchmark", {"action": "check", **base})
        assert chk["checks"][0]["ok"]
        for act, miss in (("check", "model"), ("start", "against"), ("show", "benchmark")):
            with pytest.raises(ServiceError, match="needs"):
                svc.call(
                    "dlnet_benchmark",
                    {
                        "action": act,
                        **({"model": ["models/mymodel.py:N"]} if act == "start" else {}),
                    },
                )
        with pytest.raises(ServiceError, match="over this server's limit"):
            svc.call("dlnet_benchmark", {"action": "start", **base, "epochs": 99999999})
        with pytest.raises(ServiceError, match="template needs `kind`"):
            svc.call("dlnet_benchmark", {"action": "template"})
        g = svc.call(
            "dlnet_benchmark",
            {"action": "start", **base, "seeds": 3, "lr_grid": [0.001], "name": "mcp-b"},
        )
        end = time.time() + 300
        while (
            time.time() < end
            and svc.call("dlnet_benchmark", {"action": "show", "benchmark": g["id"]})["status"]
            == "running"
        ):
            time.sleep(0.5)
        shown = svc.call("dlnet_benchmark", {"action": "show", "benchmark": g["id"]})
        assert shown["status"] == "done" and "Validation decides" in shown["markdown"]
        assert svc.call("dlnet_benchmark", {"action": "export", "benchmark": g["id"]})[
            "tex"
        ].endswith("benchmark.tex")
        assert (
            svc.call("dlnet_benchmark", {"action": "cancel", "benchmark": g["id"]})["status"]
            == "done"
        )
    finally:
        svc.close()


def test_a_leaderboard_with_odd_reference_rows_and_two_equal_packages(bench):
    b, root, pkg = bench
    run = root / "runs" / "odd"
    run.mkdir(exist_ok=True)
    for i in (1, 2):
        shutil.copytree(root / pkg, run / f"top{i}", dirs_exist_ok=True)
    board = {"top_k": [{"name": "top1"}, {"name": "top2"}],
             "reference": [{"name": "a", "val": 0.5, "test": 0.4}, {"name": "a", "val": 0.6, "test": {"score": 0.3}},
                           {"name": "b", "val": None}, {"name": "c", "val": 0.7, "test": {"score": 0.6}}]}  # fmt: skip
    (run / "leaderboard.json").write_text(json.dumps(board))
    pkgs, classical = b.baselines(["runs/odd"])
    assert [p.name for p, _ in pkgs] == ["top1", "top2"]
    assert classical == [
        {"name": "a", "val": 0.5, "test": 0.4},
        {"name": "c", "val": 0.7, "test": 0.6},
    ]


def test_a_benchmark_name_must_be_a_name(bench):
    b, _root, _pkg = bench
    with pytest.raises(ServiceError, match="is not a benchmark name"):
        b.get("../x")


def test_the_cli_exits_1_and_says_why_when_your_network_does_not_train(ws, capsys):  # noqa: F811
    root, _pkg = ws
    (root / "mymodel.py").write_text(COUNTING)
    argv = ["--model", "mymodel.py:Net", "--against", "runs/r", "--data", "data/t.csv", "--target", "y", "--epochs", "2",
            "--device", "cpu", "--amp", "off", "--lr-grid", "0.001", "--run-name", "cli-fail", "--jobs", "2"]  # fmt: skip
    assert _cli(root, *argv) == 1
    assert "your network did not train" in capsys.readouterr().err


def test_a_changed_helper_file_is_named_and_a_two_file_network_trains(bench):
    b, root, _pkg = bench
    (root / "mymodel.py").write_text("from body import Net\n")
    (root / "body.py").write_text(NET)
    g = _start(b, name="two", driver=False)
    assert sorted(g["nets"][0]["user"]["files"]) == ["body.py", "mymodel.py"]
    (root / "body.py").write_text(NET + "\n# edited\n")
    with pytest.raises(ServiceError, match=r"body.py \(changed\).*--run-name") as e:
        _start(b, name="two")
    assert e.value.error_id == "E-EXISTS"
    (root / "body.py").unlink()
    (root / "other.py").write_text("")
    (root / "mymodel.py").write_text("from other import Net\n")
    with pytest.raises(ServiceError, match=r"other.py \(new\).*body.py \(removed\)"):
        _start(b, name="two")
    b.cancel("two")


def test_a_sandboxed_server_wants_every_file_of_your_network_in_models(ws, monkeypatch):  # noqa: F811
    from dlnet import mcp_tools

    root, _pkg = ws
    (root / "models").mkdir(exist_ok=True)
    (root / "models" / "two.py").write_text("from helper_two import Net\n")
    (root / "models" / "helper_two.py").write_text(NET)
    svc = mcp_tools.Service(root)
    try:
        base = {"action": "check", "model": ["models/two.py:Net"], "against": ["runs/r"], "data": "data/t.csv",
                "target": "y", "epochs": 2}  # fmt: skip
        assert svc.call("dlnet_benchmark", base)["checks"][0]["ok"]
        real = svc.ws.write_protected
        monkeypatch.setattr(
            svc.ws, "write_protected", lambda p: p.name != "helper_two.py" and real(p)
        )
        with pytest.raises(
            ServiceError, match=r"models/helper_two.py: .*files, so they must be in models/"
        ):
            svc.call("dlnet_benchmark", base)
    finally:
        svc.close()
