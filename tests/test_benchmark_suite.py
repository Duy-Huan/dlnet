"""v2.20.0 `dlnet benchmark suite`: many scenes and conditions in one table (dlnet/benchmark_suite*.py).
The trainings are real (`train.py` of real packages) on tiny synthetic scenes, CPU, one epoch."""

from __future__ import annotations

import csv
import io
import json
import re
import shutil
import subprocess
import time
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")

from dlnet import benchmark, benchmark_cli, cli, service, trials
from dlnet import benchmark_model as bm
from dlnet import benchmark_step_time as bst
from dlnet import benchmark_suite as bsu
from dlnet import benchmark_suite_baselines as bsb
from dlnet import benchmark_suite_spec as spec_
from dlnet import benchmark_suite_view as view
from dlnet.service import ServiceError

NET = bm.template("hsi-sr")
FUSSY = """
from torch import nn
from torch.nn import functional as F
class Net(nn.Module):
    def __init__(self, in_dim, out_dim, scale):
        super().__init__()
        if scale == 4:
            raise ValueError("no factor 4 here")
        self.scale, self.c = scale, nn.Conv2d(in_dim, out_dim, 1)
    def forward(self, x):
        return F.interpolate(self.c(x), scale_factor=self.scale)
"""


def _scene(seed, h=96, w=64, bands=4):
    rng = np.random.default_rng(seed)
    low = torch.from_numpy(rng.random((1, bands, h // 4, w // 4), dtype=np.float32))
    up = torch.nn.functional.interpolate(low, size=(h, w), mode="bicubic")[0].numpy()
    return (1000 * (up + 0.02 * rng.random((bands, h, w)))).transpose(1, 2, 0).astype(np.float32)


@pytest.fixture(scope="module")
def scenes(tmp_path_factory):
    d = tmp_path_factory.mktemp("scenes")
    for i, n in enumerate("ab"):
        np.savez(d / f"{n}.npz", hr=_scene(i))
    return d


def _doc(**kw):
    doc = {
        "name": "tiny", "plugin": "hsi_sr",
        "scenes": [{"name": n, "file": f"data/{n}.npz", "cube_key": "hr"} for n in "ab"],
        "conditions": {"x2": {"scale": 2, "sr_patch": 16}, "x2-noisy": {"scale": 2, "sr_patch": 16, "degrade": "gauss", "noise_snr": 25}},
        "models": [{"file": "models/net.py:Net", "args": {"width": 8}}],
        "baselines": [{"family": "edsr", "width": 8, "depth": 1}],
        "epochs": 1, "seeds": 2, "lr": [0.001], "device": "cpu", "amp": "off",
    }  # fmt: skip
    return {**doc, **kw}


class Space:
    """A workspace with the scenes, your network and a suite file."""

    def __init__(self, root, jobs=3):
        self.root = root
        self.ws = service.Workspace(root)
        self.jobs = service.Jobs(self.ws, jobs)
        self.bench = benchmark.Benchmarks(trials.Trials(self.ws, self.jobs, any_folder=True))
        self.bench.poll = 0.2
        self.said: list[str] = []
        self.suites = bsu.Suites(self.bench, self.said.append)

    def write(self, doc, name="suite.yaml"):
        text = json.dumps(doc) if name.endswith(".json") else yaml.safe_dump(doc, sort_keys=False)
        (self.root / name).write_text(text, encoding="utf-8")
        return name

    def trials(self):
        return sorted(p.name for p in (self.root / "trials").glob("tr-*"))


@pytest.fixture
def make(tmp_path, scenes):
    made = []

    def build(net=NET):
        shutil.copytree(scenes, tmp_path / "data", dirs_exist_ok=True)
        (tmp_path / "models").mkdir(exist_ok=True)
        (tmp_path / "models" / "net.py").write_text(net, encoding="utf-8")
        made.append(Space(tmp_path))
        return made[-1]

    yield build
    for s in made:
        s.jobs.shutdown()


# --------------------------------------------------------------------------------- end to end


@pytest.mark.e2e
def test_a_suite_runs_stops_goes_on_and_equals_the_single_benchmarks(make, monkeypatch, capsys):
    s = make()
    file = s.write(_doc())
    plain, calls = s.bench.get, []

    def interrupted(name, *a, **kw):  # Ctrl-C while the second cell trains
        calls.append(name)
        if name == "tiny.a.x2-noisy" and s.trials():
            raise KeyboardInterrupt
        return plain(name, *a, **kw)

    monkeypatch.setattr(s.bench, "get", interrupted)
    # the call inside `start` and `cancel` comes first: only the loop of `_follow` is interrupted
    real_start, real_cancel = s.bench.start, s.bench.cancel

    def quiet(call):
        def f(*a, **kw):
            monkeypatch.setattr(s.bench, "get", plain)
            try:
                return call(*a, **kw)
            finally:
                monkeypatch.setattr(s.bench, "get", interrupted)

        return f

    monkeypatch.setattr(s.bench, "start", quiet(real_start))
    monkeypatch.setattr(s.bench, "cancel", quiet(real_cancel))
    with pytest.raises(KeyboardInterrupt):
        s.suites.run(file, 3)
    monkeypatch.undo()
    g = s.suites.get("tiny")
    assert [c["status"] for c in g["cells"]] == ["done", "waiting", "waiting", "waiting"]
    text = view.markdown(g)
    assert "1 of 4 cells are finished" in text and "a.x2-noisy: waiting" in text
    first = {t["id"] for t in s.bench.trials.listing(200) if t["title"].startswith("tiny.a.x2 ")}
    assert len(first) == 4  # 2 networks x 2 seeds: one learning rate is no search

    s.jobs.shutdown()  # a new process
    s = make()
    g = s.suites.run(file, 3)
    assert [c["status"] for c in g["cells"]] == ["done"] * 4, [c["error"] for c in g["cells"]]
    again = {t["id"] for t in s.bench.trials.listing(200) if t["title"].startswith("tiny.a.x2 ")}
    assert again == first and any("done before" in line for line in s.said)

    # a cell is an ordinary benchmark: a single one with the same settings has the same numbers
    cell = "benchmarks/tiny/cells/b.x2-noisy"
    s.bench.start(["models/net.py:Net"], [cell], "data/b.npz",
                  {"epochs": 1, "device": "cpu", "amp": "off", "cube_key": "hr"}, 2, ["width=8"], None, True,
                  [0.001], "alone", 3, driver=False, min_seeds=2)  # fmt: skip
    while s.bench.get("alone")["status"] == "running":
        pass
    alone = {t["name"]: t for t in s.bench.get("alone")["analysis"]["table"]}
    mine = g["cells"][3]["result"]["methods"]
    assert [m["name"] for m in mine][:2] == ["net.py:Net", "edsr"]
    assert {m["name"] for m in mine} >= {"bicubic_interpolation", "iterative_back_projection"}
    for m in mine:
        for part in ("val", "test"):
            assert m[part]["score"]["mean"] == pytest.approx(
                alone[m["name"]][part]["mean"], abs=1e-6
            )
            assert m[part]["psnr"]["mean"] == m[part]["score"]["mean"]
        assert set(m["test"]) >= {"psnr", "ssim", "sam", "ergas", "uiqi"}

    # the report: two seeds and two scenes say so instead of a verdict or a p value
    text = view.markdown(g)
    assert (
        "No test over the scenes is possible: 2 scenes" in text
        and "Two seeds give a spread" in text
    )
    assert "p =" not in text and "nan" not in text
    assert "## PSNR (dB), higher is better: validation, decides" in text
    assert "## SAM (degrees), lower is better: test, reported only" in text and "**" in text
    assert g["versus"]["edsr"]["not_judged"] == 4 and g["val"]["scenes"] == ["a", "b"]
    assert "## Does the order depend on the condition?" in text
    by_scene = view.markdown(g, "scene")
    assert "## a: test scores, reported only; the columns (val) decide" in by_scene

    out = s.suites.export("tiny")
    folder = s.root / out["folder"]
    assert {f.name for f in folder.iterdir()} == {"suite.md", "suite.csv", "suite.tex", "results.json", "provenance.json", "suite_file.yaml"}  # fmt: skip
    rows = list(csv.DictReader(io.StringIO((folder / "suite.csv").read_text())))
    row = next(r for r in rows if (r["scene"], r["condition"], r["method"], r["part"], r["metric"]) == ("b", "x2-noisy", "edsr", "test", "psnr"))  # fmt: skip
    assert float(row["mean"]) == pytest.approx(alone["edsr"]["test"]["mean"], abs=1e-6) and row["n"] == "2"  # fmt: skip
    tex = (folder / "suite.tex").read_text()
    assert (
        tex.count(r"\begin{table*}") == tex.count(r"\end{table*}") == 1 + 5 + 1
        and r"\textbf{" in tex
    )
    assert all(line.count("&") == tex.splitlines()[8].count("&") for line in tex.splitlines()[8:12] if "&" in line)  # fmt: skip
    prov = json.loads((folder / "provenance.json").read_text())
    assert prov["your_files"]["net.py:Net"]["files"] == {
        "net.py": bm.sha256(s.root / "models" / "net.py")
    }
    assert prov["cells"]["a.x2"]["data_sha256"]["data"] == bm.sha256(s.root / "data" / "a.npz")
    assert prov["cells"]["a.x2"]["env"]["dlnet"] and prov["cells"]["a.x2"]["device"] == "cpu"

    # nothing is trained twice, and a changed suite, network or scene is refused
    n = s.trials()
    assert s.suites.run(file, 3)["done"] == 4 and s.trials() == n
    with pytest.raises(
        ServiceError, match=r"the settings of a.x2.*never mixed.*another `name`"
    ) as e:
        s.suites.run(s.write(_doc(epochs=2), "changed.yaml"))
    assert e.value.error_id == "E-EXISTS"
    (s.root / "models" / "net.py").write_text(NET + "\n# edited\n")
    with pytest.raises(ServiceError, match=r"the network models/net.py:Net changed"):
        s.suites.run(file)
    (s.root / "models" / "net.py").write_text(NET)
    np.savez(s.root / "data" / "b.npz", hr=_scene(9))
    with pytest.raises(ServiceError, match="scene b changed"):
        s.suites.run(file)
    rows = s.suites.listing()
    assert rows[0]["id"] == "tiny" and rows[0]["done"] == rows[0]["total"] == 4
    assert "tiny" not in {r["id"] for r in s.bench.listing()}

    # the command line reads the same suite
    ws = ["--workspace", str(s.root)]
    assert cli.main(["benchmark", "suite", "show", "tiny", *ws]) == 0
    assert "# Benchmark suite tiny: 2 scene(s) x 2 condition(s)" in capsys.readouterr().out
    # by the file that `suite run` was given
    assert cli.main(["benchmark", "suite", "show", file, *ws]) == 0
    assert "# Benchmark suite tiny: 2 scene(s) x 2 condition(s)" in capsys.readouterr().out
    assert cli.main(["benchmark", "suite", "export", "tiny", "--tables", "scene", *ws]) == 0
    assert "suite.tex" in capsys.readouterr().out
    assert cli.main(["benchmark", "suite", "list", *ws]) == 0
    assert "4/4 cells done" in capsys.readouterr().out


@pytest.mark.e2e
def test_a_network_that_fails_in_one_cell_does_not_stop_the_others(make, capsys):
    s = make(FUSSY)
    doc = _doc(name="fussy", scenes=[_doc()["scenes"][0]], models=["models/net.py:Net"],
               conditions={"x4": {"scale": 4, "sr_patch": 16}, "x2": {"scale": 2, "sr_patch": 16}})  # fmt: skip
    file = s.write(doc)
    res = s.suites.check(s.suites.load(file))
    assert len(res["problems"]) == 1 and "a.x4: net.py:Net" in res["problems"][0] and "no factor 4" in res["problems"][0]  # fmt: skip
    ok = next(c for c in res["cells"] if c["cell"] == "a.x2")
    assert [n["error"] for n in ok["nets"]] == [None, None]
    assert all(
        n["step_s"] > 0 and n["steps"] >= 1 and n["seconds"] > n["epoch_s"] for n in ok["nets"]
    )
    text = view.check_text(res)
    assert "ERROR: net.py:Net" in text and "ms/step" in text and "1 problem(s)" in text
    assert not (s.root / "trials").exists() or not s.trials()
    assert not (s.root / "benchmarks" / "fussy").exists()  # a check leaves nothing

    # a killed process (no goodbye) leaves a suite that says so and goes on
    argv = [
        *service.python(),
        "benchmark",
        "suite",
        "run",
        file,
        "--jobs",
        "3",
        "--workspace",
        str(s.root),
    ]
    p = subprocess.Popen(argv, cwd=s.root, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    until = time.time() + 120
    while not s.trials() and time.time() < until:
        time.sleep(0.1)
    if s.trials():
        assert s.suites.get("fussy")["cells"][1]["status"] == "running"
    p.kill()
    p.wait()
    g = s.suites.get("fussy")
    assert g["cells"][1]["status"] == "waiting" and "was stopped" in g["cells"][1]["error"]

    code = cli.main(["benchmark", "suite", "run", file, "--jobs", "3", "--workspace", str(s.root)])
    said = capsys.readouterr()
    assert code == 1 and "not finished: a.x4" in said.err
    g = s.suites.get("fussy")
    assert [c["status"] for c in g["cells"]] == ["failed", "done"]
    assert "no factor 4" in g["cells"][0]["error"] and "a.x4: failed" in said.out
    assert g["val"]["scenes"] == [] and "Not in the ranks (a score is missing): a" in said.out


# ------------------------------------------------------------------------------- the suite file


@pytest.mark.parametrize("kind", ["hsi-sr", "hsi"])
def test_the_printed_suite_is_a_valid_one(kind, tmp_path, capsys):
    assert cli.main(["benchmark", "suite", "--template", kind]) == 0
    (tmp_path / "s.yaml").write_text(capsys.readouterr().out)
    s = spec_.load(tmp_path / "s.yaml")
    assert len(s["scenes"]) == 3 and len(s["conditions"]) == 2 and s["seeds"] == 5
    assert [x["name"] for x in s["scenes"] if x.get("dtype") == "int16"] == ["KSC"]
    assert cli.main(["benchmark", "suite", "--template", "tabular"]) == 2
    assert "one of hsi-sr, hsi" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("change", "says"),
    [
        ({"epoch": 3}, r"no option 'epoch' \(did you mean 'epochs'\?\)"),
        ({"plugin": "tabular"}, "one of hsi_sr, hsi"),
        ({"scenes": []}, "scenes: a list with at least one entry"),
        ({"scenes": ["a.npz"]}, "a scene is"),
        ({"scenes": [{"file": "a.npz", "key": "hr"}]}, "scene 'a' has no option 'key'"),
        ({"scenes": [{"file": "a.npz", "gt": "g.npy"}]}, "are for classification"),
        ({"scenes": [{"file": "a.npz", "dtype": "int8"}]}, "only int16"),
        ({"scenes": [{"file": "a.npz"}, {"file": "b/a.npz"}]}, "two scenes are called 'a'"),
        ({"scenes": [{"file": "a.npz", "name": "a b"}]}, "it names a folder"),
        ({"conditions": {}}, "conditions: at least one"),
        ({"conditions": {"x": "scale 4"}}, "write options as"),
        ({"conditions": {"x": {"scales": 4}}}, r"no option 'scales' \(did you mean 'scale'\?\). It takes: .*degrade"),
        ({"conditions": {"x": {"degrade": "blurry"}}}, "condition 'x': .*invalid choice"),
        ({"conditions": {"x": {"cube_key": "hr"}}}, "no option 'cube_key'"),
        ({"conditions": {"x": {}, "y": {"task": "fusion"}}}, "give fusion its own suite"),
        ({"models": None}, "models: a list"),
        ({"models": [3]}, "a model is FILE.py:Name"),
        ({"models": [{"file": "a.py:N", "args": [1]}]}, "args are"),
        ({"models": ["a.py:N", "b.py:N"]}, "two networks are called 'N'"),
        ({"baselines": ["resnet"]}, "'resnet' is not one of srcnn"),
        ({"baselines": [7]}, "7 is not one of"),
        ({"baselines": [{"family": "edsr", "wide": 3}]}, "no setting 'wide'"),
        ({"baselines": [{"family": "edsr", "width": 1.5}]}, "width 1.5 is not a whole number"),
        ({"baselines": [{"family": "edsr", "lr": "x"}]}, "lr 'x' is not a number"),
        ({"baselines": ["edsr", "edsr"]}, "used twice"),
        ({"seeds": 1}, "seeds: 1 is not a whole number of 2 or more"),
        ({"epochs": "many"}, "epochs: 'many'"),
        ({"epochs": True}, "epochs: True"),
        ({"lr": "fast"}, "or `recipe`"),
        ({"lr": [0]}, "rates above 0"),
        ({"name": "../x"}, "suite '../x'"),
        ({"name": "n" * 98}, "cell"),
    ],
)  # fmt: skip
def test_a_mistake_in_the_file_is_refused_with_what_to_write(change, says):
    with pytest.raises(ServiceError, match=f"(?s){says}"):
        spec_.check(_doc(**change))


def test_the_file_is_read_from_yaml_and_json_and_a_broken_one_is_named(tmp_path):
    doc = _doc(lr=0.002, amp=False, wd=1e-4, batch=4, seeds=3)
    del doc["name"]
    (tmp_path / "my suite.json").write_text(json.dumps(doc))
    s = spec_.load(tmp_path / "my suite.json")
    assert s["name"] == "my-suite" and s["lr"] == [0.002] and s["amp"] == "off" and s["batch"] == 4
    (tmp_path / "y.yaml").write_text(yaml.safe_dump({**doc, "lr": ["1e-3", "3e-3"]}))
    assert spec_.load(tmp_path / "y.yaml")["lr"] == [0.001, 0.003]
    assert spec_.check(_doc(lr="recipe"))["lr"] == "recipe"
    assert spec_.check(_doc(lr=None))["lr"] == list(benchmark.LR_GRID)
    for name, text, says in (("a.yaml", "a: [1", "not valid YAML"), ("b.json", "{", "not valid JSON"), ("c.yaml", "- 1", "not a suite")):  # fmt: skip
        (tmp_path / name).write_text(text)
        with pytest.raises(ServiceError, match=says):
            spec_.load(tmp_path / name)
    with pytest.raises(ServiceError, match="cannot be read"):
        spec_.load(tmp_path / "none.yaml")


def test_options_of_a_scene_go_first_and_files_are_taken_from_the_workspace(tmp_path):
    ws = service.Workspace(tmp_path)
    (tmp_path / "w.txt").write_text("1")
    s = spec_.check(_doc(
        conditions={"x": {"scale": 2, "sr_patch": 32, "keep_invalid": True, "test_region": [0, 0, 16, 16], "task": "fusion",
                          "msi_response": "ikonos4", "wavelengths": "w.txt", "noise-snr": -3}},
        scenes=[{"file": "a.npz", "options": {"sr_patch": 16, "keep_invalid": False}}], baselines=["fusion_concat"]))  # fmt: skip
    a = spec_.arguments(s, s["scenes"][0], "x", tmp_path / "a.npz", ws)
    assert a.sr_patch == 16 and a.keep_invalid is False and a.test_region == "0,0,16,16"
    assert (
        a.noise_snr == -3
        and a.msi_response == "ikonos4"
        and a.wavelengths == str(tmp_path / "w.txt")
    )
    assert a.seed == 0 and a.task == "fusion" and a.data.endswith("a.npz")
    (tmp_path / "g.npy").write_text("1")
    h = {"file": "a.npz", "gt": "g.npy", "gt_key": "k"}
    s = spec_.check(_doc(plugin="hsi", scenes=[h], conditions={"x": None}, baselines=["ssrn"]))
    a = spec_.arguments(s, s["scenes"][0], "x", tmp_path / "a.npz", ws)
    assert a.gt == str(tmp_path / "g.npy") and a.gt_key == "k" and a.patch == 9


# ------------------------------------------------------------------------------- the baselines


@pytest.mark.parametrize("family", [*bsb.SR, *bsb.FUSION, *bsb.HSI])
def test_every_baseline_builds_with_its_settings(family):
    plugin = "hsi" if family in bsb.HSI else "hsi_sr"
    fusion = family in bsb.FUSION
    b = bsb.settings(plugin, fusion, [family])[0]
    if plugin == "hsi":
        data = {"in_dim": 30, "patch": 9, "out_dim": 5}
    else:
        data = {"shape": (12, 8, 8) if not fusion else (14, 32, 32), "scale": 4, "out_dim": 12 if not fusion else 10,
                "info": {"task": "fusion" if fusion else "super_resolution", "msi_bands": 4}}  # fmt: skip
    cfg = bsb.config(b, plugin, data)
    assert cfg["params"] > 0 and cfg["width"] == b["width"] and b["source"]


def test_a_baseline_that_does_not_fit_the_data_says_which():
    b = bsb.settings("hsi", False, ["hybridsn"])[0]
    with pytest.raises(ServiceError, match="baseline hybridsn cannot be built.*patch >= 7"):
        bsb.config(b, "hsi", {"in_dim": 30, "patch": 5, "out_dim": 5})
    two = bsb.settings(
        "hsi_sr", False, [{"family": "fcnn3d"}, {"family": "fcnn3d", "name": "small", "width": 8}]
    )
    assert [x["name"] for x in two] == ["fcnn3d", "small"] and two[1]["note"].endswith("; width set in the suite file")  # fmt: skip


# ------------------------------------------------------------------------------- scenes


def test_a_scene_of_wrapped_numbers_is_read_as_signed(tmp_path):
    cube = np.full((4, 4, 3), 100, np.uint16)
    cube[0, 0, 0] = 65535
    np.savez(tmp_path / "k.npz", cube=cube, gt=np.ones((4, 4), np.uint8))
    bsu.signed(tmp_path / "k.npz", None, tmp_path / "out" / "k.npz")
    with np.load(tmp_path / "out" / "k.npz") as z:
        assert (
            z["cube"].dtype == np.int16 and z["cube"][0, 0, 0] == -1 and z["cube"][1, 1, 1] == 100
        )
        assert z["gt"].dtype == np.uint8
    with pytest.raises(ValueError, match="name the cube with cube_key"):
        bsu.signed(tmp_path / "k.npz", "nope", tmp_path / "x.npz")
    np.savez(tmp_path / "f.npz", cube=cube.astype(np.float32))
    with pytest.raises(ValueError, match="holds float32: leave dtype out"):
        bsu.signed(tmp_path / "f.npz", "cube", tmp_path / "x.npz")


def test_the_signed_copy_is_made_once_and_again_when_the_file_changes(make):
    s = make()
    cube = (_scene(3) * 10).astype(np.uint16)
    np.savez(s.root / "data" / "k.npz", hr=cube)
    scene = {"name": "k", "file": "data/k.npz", "dtype": "int16"}
    out = s.suites._data(scene, s.root / "x")
    assert out == s.root / "x" / "scenes" / "k.npz"
    before = out.stat().st_mtime_ns
    assert s.suites._data(scene, s.root / "x").stat().st_mtime_ns == before
    np.savez(s.root / "data" / "k.npz", hr=cube + 1)
    assert s.suites._data(scene, s.root / "x").stat().st_mtime_ns != before


# ------------------------------------------------------------------------------- one timed step


def test_the_step_is_a_real_one_and_the_data_come_back():
    X = torch.randn(10, 3)
    seen = []

    class Trainer:
        batch = 4
        data = {"Xtr": X, "ytr": X[:, 0], "_on_device": {}}  # noqa: RUF012

        def fit(self, n):
            seen.append((n, len(self.data["Xtr"]), "_on_device" in self.data))

        def evaluate(self, split):
            seen.append(split)

    tr = Trainer()
    res = bst.measure(tr)
    assert seen == [(1, 4, False)] * bst.MAX_STEPS + ["va"] and tr.data["Xtr"] is X
    assert res["steps"] == 3 and res["step_s"] >= 0 and res["eval_s"] >= 0


def test_the_measurement_follows_a_good_preflight_only(capsys, monkeypatch):
    monkeypatch.setattr(bst, "measure", lambda tr: {"steps": 1})

    def ends(code):
        def preflight(tr, model):
            raise SystemExit(code)

        return types.SimpleNamespace(preflight=preflight)

    with pytest.raises(SystemExit) as e:
        bst.timed(ends(3), 0.0)(None, None)
    assert e.value.code == 3 and "DLNET_STEP" not in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        bst.timed(ends(0), 0.0)(None, None)
    assert (
        e.value.code == 0
        and json.loads(capsys.readouterr().out.split("DLNET_STEP ")[1])["steps"] == 1
    )


# ------------------------------------------------------------------------------- the words


def test_every_action_says_what_it_needs(tmp_path, capsys):
    ws = ["--workspace", str(tmp_path)]
    for argv, says in ((["suite"], "check FILE, run FILE"), (["suite", "go"], "suite go"), (["suite", "run"], "needs the suite file"),
                       (["suite", "show"], "name of the suite"), (["suite", "show", "x"], "unknown suite 'x'"),
                       (["suite", "run", "no.yaml"], "no such file")):  # fmt: skip
        assert cli.main(["benchmark", *argv, *ws]) == 2
        assert says in capsys.readouterr().err
    assert (
        cli.main(["benchmark", "suite", "list", *ws]) == 0
        and "no suites yet" in capsys.readouterr().out
    )
    assert benchmark_cli.SUITE_ACTIONS == ("check", "run", "show", "export", "list")


def test_durations():
    assert [view.duration(x) for x in (5, 600, 7200)] == ["5 s", "10 min", "2.0 h"]
    assert re.match(r"\d", view.duration(0))


# ------------------------------------------------------------------------------- MCP and the dashboard


def test_the_mcp_tool_and_the_page_of_a_suite(make):
    """Check through the tool is a job of the server; show answers what the dashboard draws."""
    from dlnet import mcp_tools

    s = make()
    doc = _doc(scenes=[_doc()["scenes"][0]], conditions={"x2": {"scale": 2, "sr_patch": 16}})
    file = s.write(doc)
    svc = mcp_tools.Service(s.root)
    call = lambda act, **kw: svc.call("dlnet_benchmark", {"action": act, **kw})
    try:
        assert "plugin: hsi_sr" in call("suite_template")["file"]
        assert "plugin: hsi\n" in call("suite_template", kind="hsi")["file"]
        assert "PixelShuffle" in call("template", kind="hsi-sr")["file"]
        for act, says in (
            ("suite_check", "the suite file"),
            ("suite_show", "the name of the suite"),
        ):
            with pytest.raises(ServiceError, match=f"{act} needs `suite` .{says}"):
                call(act)
        with pytest.raises(ServiceError, match="over this server's limit"):
            call("suite_run", suite=s.write(_doc(epochs=10**8), "long.yaml"))
        job = call("suite_check", suite=file, wait=120)
        assert job["ok"], job
        assert not s.trials()

        # what a client could have written itself is not run by a job of the server
        shutil.copyfile(s.root / "models" / "net.py", s.root / "mine.py")
        job = call(
            "suite_run", suite=s.write({**doc, "models": ["mine.py:Net"]}, "own.yaml"), wait=120
        )
        assert job["ok"] is False and "must be in models/" in "\n".join(job["log_tail"])

        s.suites.freeze(file)  # known, nothing trained
        assert [x["id"] for x in call("list")["suites"]] == ["tiny"]
        page = call("suite_show", suite="tiny")
        assert page["headline"] == ["No cell is finished yet."] and page["tables"] == []
        assert page["cells"] == [{"cell": "a.x2", "scene": "a", "condition": "x2", "status": "waiting", "error": None, "benchmark": None}]  # fmt: skip
        assert page["versus"]["columns"][0] == "method" and "a.x2: waiting" in page["markdown"]
        files = call("suite_export", suite="tiny", tables="scene")["files"]
        assert (
            "no cell is finished"
            in (s.root / next(f for f in files if f.endswith(".tex"))).read_text()
        )
    finally:
        svc.close()


def test_a_package_a_client_could_have_written_is_not_run_by_a_job(make):
    s = make()
    (s.root / "pkgs").mkdir()
    s.bench.trials.any_folder = False  # as in a job of the server
    with pytest.raises(ServiceError, match="write-protected folder") as e:
        s.suites.check(spec_.check(_doc(scenes=[{**_doc()["scenes"][0], "against": ["pkgs"]}])))
    assert e.value.error_id == "E-PATH-REFUSED"


# ------------------------------------------------------------------------------- classification

ODD = """
import os
import torch
from torch import nn
class Net(nn.Module):
    def __init__(self, in_dim, out_dim, patch=3):
        super().__init__()
        self.f = nn.Sequential(nn.Flatten(), nn.Linear(in_dim * patch**2, out_dim))
    def forward(self, x):
        return self.f(x)
class Odd(Net):
    def __init__(self, in_dim, out_dim):
        if torch.initial_seed() == 1 and not os.environ.get("DLNET_PREFLIGHT"):
            raise RuntimeError("seed 1 is odd")
        super().__init__(in_dim, out_dim)
"""


@pytest.mark.e2e
def test_a_classification_suite_with_signed_numbers_and_a_design_of_the_scene(make):
    s = make(ODD)
    rng = np.random.default_rng(0)
    gt = np.repeat(np.repeat(np.arange(100).reshape(10, 10) % 3 + 1, 5, 0), 5, 1).astype(np.uint8)
    cube = (100 * gt[..., None] + rng.integers(-140, 60, (50, 50, 6))).astype(np.int16)
    np.savez(s.root / "data" / "k.npz", cube=cube.astype(np.uint16))
    np.savez(s.root / "data" / "g.npz", gt=gt)
    scene = {
        "name": "k",
        "file": "data/k.npz",
        "cube_key": "cube",
        "gt": "data/g.npz",
        "gt_key": "gt",
        "dtype": "int16",
    }
    doc = _doc(
        name="cls",
        plugin="hsi",
        scenes=[scene],
        conditions={
            "p3": {"split": "pixel", "patch": 3, "pca": 0},
            "p1": {"split": "pixel", "patch": 1, "pca": 0},
        },
        models=["models/net.py:Net", "models/net.py:Odd"],
        baselines=[{"family": "cnn1d", "width": 8, "depth": 1}],
        lr="recipe",
    )
    spec = spec_.check(doc)
    # a design of this scene: a package of the same data recipe as the first condition
    path = s.suites._data(spec["scenes"][0], s.root / "x")
    s.suites._build(
        {**spec, "baselines": [{**spec["baselines"][0], "name": "mine"}]},
        spec["scenes"][0],
        "p3",
        path,
        s.root / "runs" / "d",
        True,
    )
    doc["scenes"][0]["against"] = "runs/d"

    res = s.suites.check(spec_.check(doc))
    nets = {c["cell"]: [n["name"] for n in c["nets"]] for c in res["cells"]}
    assert nets == {
        "k.p3": ["net.py:Net", "net.py:Odd", "cnn1d", "mine"],
        "k.p1": ["net.py:Net", "net.py:Odd", "cnn1d"],
    }
    assert all(n["trainings"] == 2 for c in res["cells"] for n in c["nets"])  # no search
    # Net takes patches of 3: a network that does not fit a cell is named there
    assert [p.split(":")[0] for p in res["problems"]] == ["k.p1", "k.p1"]

    del doc["conditions"]["p1"]
    g = s.suites.run(s.write(doc), 3)
    cell = g["cells"][0]
    assert (
        cell["status"] == "incomplete"
        and "net.py:Odd: " in cell["error"]
        and "tries them again" in cell["error"]
    )
    m = {x["name"]: x for x in cell["result"]["methods"]}
    assert m["net.py:Net"]["complete"] and m["mine"]["complete"] and not m["net.py:Odd"]["complete"]
    assert set(m["net.py:Net"]["test"]) >= {"accuracy", "balanced_accuracy", "kappa"}
    assert not [w for w in cell["result"]["about"]["warnings"] if "int16" in w]  # read as signed
    text = view.markdown(g)
    assert (
        "OA, higher is better" in text
        and "Kappa" in text
        and "you cannot cite" in text
        and "no search" in text
    )
    row = next(x for x in text.splitlines() if x.startswith("| net.py:Odd |"))
    assert row.endswith("| - |")

    # an `against` made for no condition of the suite is a problem to fix, not a silent absence
    doc["conditions"] = {"p1": {"split": "pixel", "patch": 1, "pca": 0}}
    doc["models"] = [{"file": "models/net.py:Net", "args": {"patch": 1}}]
    res = s.suites.check(spec_.check({**doc, "name": "other"}))
    assert (
        len(res["problems"]) == 1
        and "runs/d was designed on none of the conditions" in res["problems"][0]
    )


# ------------------------------------------------------------------------------- the report


def _cell(scene, condition, scores, outcome="win", failed=()):
    """A finished cell with made-up scores; the first method is yours."""
    out = []
    for i, (name, x) in enumerate(scores.items()):
        one = {
            "score": {"mean": x, "sd": 0.1, "n": 3},
            "psnr": {"mean": x, "sd": 0.1, "n": 3},
            "sam": {"mean": -x, "sd": None, "n": 1},
        }
        iv = (
            {"diff": 1.0, "low": 0.5, "high": 1.5}
            if outcome
            else {"diff": 1.0, "low": None, "high": None}
        )
        out.append(
            {
                "name": name,
                "kind": "yours" if i == 0 else "baseline",
                "complete": name not in failed,
                "seeds": [0, 1, 2],
                "val": one,
                "test": one,
                "versus": {
                    "outcome": outcome,
                    "why": None if outcome else "no record per sample",
                    "val": iv,
                    "test": None,
                }
                if i
                else None,
            }
        )
    about = {"primary": "psnr", "n": [9, 3, 3], "protocol": ["Split: x"], "warnings": ["small"]}
    return {
        "cell": f"{scene}.{condition}",
        "scene": scene,
        "condition": condition,
        "status": "done",
        "error": None,
        "benchmark": f"s.{scene}.{condition}",
        "result": {"methods": out, "about": about},
    }


def _report(cells):
    spec = spec_.check(_doc())
    return {"id": "s", "spec": spec, "cells": cells, **bsu.summary(cells)}


def test_the_report_over_six_scenes_has_the_tests_and_over_five_none():
    rng = np.random.default_rng(0)
    make_cells = lambda n: [_cell(f"s{i}", c, {"Net": 30 + 1.5 + 0.1 * i, "edsr": 30 + rng.random(), "mst": 29 + rng.random() / 2})
                            for i in range(n) for c in ("x2", "x4")]  # fmt: skip
    g = _report(make_cells(6))
    text = view.markdown(g)
    assert (
        g["val"]["friedman"]["scenes"] == 6
    )  # not 12: the conditions of a scene are one observation
    assert "Friedman test with the Iman-Davenport correction over 6 scenes and 3 methods" in text
    assert (
        "Against edsr: Wilcoxon signed-rank, R+ = 21, R- = 0, p = 0.0312, Holm p = 0.0625" in text
    )
    assert (
        "On the test scores, reported only" in text
        and "mean rank 1.00 of 3 methods on validation (the best)" in text
    )
    assert g["versus"]["edsr"]["wins"] == 12 and "SAM (degrees), lower is better" in text
    assert r"R+ = 21" in view.latex_text(g)
    five = _report(make_cells(5))
    assert five["val"]["friedman"] is None and " p = " not in view.markdown(five)


def test_the_report_says_first_who_loses_what_is_missing_and_what_is_not_judged():
    lost = [_cell("a", "x2", {"Net": 28.0, "edsr": 30.0}, "loss")]
    text = view.markdown(_report(lost))
    assert (
        "(the best is edsr with 1.00)" in text
        and "Net loses to edsr at least as often as it wins." in text
    )
    assert "Does the order depend" not in text  # one condition
    open_ = _report(
        [
            _cell("a", "x2", {"Net": 28.0, "edsr": 30.0}, None),
            _cell("b", "x2", {"Net": 28.0, "edsr": 30.0}, None, failed=("edsr",)),
        ]
    )
    text = view.markdown(open_)
    assert "Not judged: no record per sample." in text and "| +1.00 |" in text
    assert "Not in the ranks (a score is missing): b." in text
    none = _report([_cell("a", "x2", {"Net": 28.0, "edsr": 30.0}, failed=("edsr",))])
    assert view.headline(none)[0].startswith("No ") or "scene" in view.headline(none)[0]


@pytest.mark.parametrize(
    ("side", "verdict", "outcome", "why"),
    [
        ("better", "better", "win", None), ("worse", "worse", "loss", None), ("unclear", "not distinguishable", "tie", None),
        ("no record", "better", None, "no record per sample"), ("too few units", "better", None, "too few independent samples"),
        ("better", "too few seeds", None, "too few seeds"),
    ],
)  # fmt: skip
def test_a_win_needs_the_verdict_and_an_interval(monkeypatch, side, verdict, outcome, why):
    from dlnet import paired

    monkeypatch.setattr(paired, "side", lambda r: side)
    row = {"verdict": verdict, "val_interval": {}, "test_interval": None, "p_adj": 0.01}
    got = bsu._versus(row)
    assert (got["outcome"], got["why"]) == (outcome, why)
    assert bsu._versus(None) is None


def test_a_metric_that_is_missing_or_not_finite_in_a_seed_has_no_mean():
    got = bsu._spreads(
        [{"score": 1.0, "psnr": 1.0, "sam": float("nan")}, {"score": 3.0, "psnr": 3.0, "sam": 1.0}]
    )
    assert got["psnr"]["mean"] == 2.0 and "sam" not in got and got["score"]["n"] == 2
    assert bsu._spreads([])["score"]["n"] == 0


def test_a_check_names_a_scene_that_cannot_be_read(make):
    s = make()
    doc = _doc(
        scenes=[{"file": "data/a.npz", "cube_key": "nope"}],
        conditions={"x2": {"scale": 2, "sr_patch": 16}},
    )
    res = s.suites.check(spec_.check(doc))
    assert res["cells"][0]["nets"] == [] and "nope" in res["problems"][0]
    assert "  ERROR: " in view.check_text(res)


def test_one_training_at_a_time_on_a_gpu_and_a_cancelled_cell_is_failed(make, monkeypatch):
    s = make()
    file = s.write(
        _doc(scenes=[_doc()["scenes"][0]], conditions={"x2": {"scale": 2, "sr_patch": 16}})
    )
    monkeypatch.setattr(bsu.core, "pick_device", lambda d: types.SimpleNamespace(type="cuda"))
    slots = []

    def start(*a, **kw):
        slots.append(a[10])
        return {"id": a[9], "status": "cancelled", "error": None, "progress": None}

    monkeypatch.setattr(s.bench, "start", start)
    monkeypatch.setattr(s.bench, "export", lambda name: None)
    g = s.suites.run(file, 4)
    assert slots == [1] and any("they share the GPU" in x for x in s.said)
    assert (
        g["cells"][0]["status"] == "failed" and "tiny.a.x2 was cancelled" in g["cells"][0]["error"]
    )


def test_a_suite_does_not_take_the_name_of_a_benchmark_and_strange_folders_are_left_out(make):
    s = make()
    (s.root / "benchmarks" / "tiny").mkdir(parents=True)
    (s.root / "benchmarks" / "tiny" / "state.json").write_text("{}")
    with pytest.raises(ServiceError, match="name of a benchmark already"):
        s.suites.freeze(s.write(_doc()))
    (s.root / "benchmarks" / "copy").mkdir()
    (s.root / "benchmarks" / "copy" / "suite.json").write_text('{"id": "another"}')
    assert s.suites.listing() == []


def test_a_step_that_fails_after_a_good_first_batch_is_named(make, monkeypatch, tmp_path):
    out = 'DLNET_PREFLIGHT {"ok": true}\n'
    monkeypatch.setattr(
        bm,
        "_run",
        lambda *a: types.SimpleNamespace(
            stdout=out, stderr="RuntimeError: out of memory", returncode=1
        ),
    )
    (tmp_path / "pkg").mkdir()
    with pytest.raises(
        ServiceError, match="(?s)net: the first training step failed.*out of memory"
    ):
        bm.preflight(tmp_path / "pkg", tmp_path / "d.npz", {}, name="net", timed=True)


def test_ctrl_c_says_how_to_go_on(tmp_path, monkeypatch, capsys):
    def run(self, file, jobs):
        raise KeyboardInterrupt

    monkeypatch.setattr(bsu.Suites, "run", run)
    assert cli.main(["benchmark", "suite", "run", "s.yaml", "--workspace", str(tmp_path)]) == 130
    assert "run the same command again" in capsys.readouterr().err
