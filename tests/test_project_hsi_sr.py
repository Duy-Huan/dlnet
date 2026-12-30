"""`dlnet project new --template hsi-sr`: a thesis project on hyperspectral super-resolution."""

from __future__ import annotations

import ast
import csv
import hashlib
import importlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from dlnet import cli, core, hsi_sr_ref, plugins
from dlnet import projects_service as ps
from dlnet.cli_util import CliError
from dlnet.project import check, explog, manifest, skeleton, skeleton_hsi_sr, template
from dlnet.service import ServiceError

REPO = Path(__file__).resolve().parent.parent
# What `dlnet project new` (template `research`) wrote before the template `hsi-sr` existed. A
# deliberate change of the research template changes this number: replace it in that commit.
RESEARCH_SHA256 = "368d3ccff0ca85e4f0215371dfddf9c63423a3c982857431075cee6c9ea0af8f"


def git(root: Path, *args: str) -> str:
    res = subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True)
    return res.stdout


@pytest.fixture(autouse=True)
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_PROJECTS_FILE", str(tmp_path / "registry.json"))


def scene(rows=160, cols=48, bands=5, seed=0) -> np.ndarray:
    """A smooth random scene in uint16-like numbers."""
    rng = np.random.default_rng(seed)
    low = torch.from_numpy(rng.random((1, bands, rows // 8 + 1, cols // 8 + 1), dtype=np.float32))
    x = torch.nn.functional.interpolate(low, size=(rows, cols), mode="bicubic")[0]
    noise = rng.normal(0, 0.02, size=(rows, cols, bands))
    return (1000 + 3000 * (x.permute(1, 2, 0).numpy() + noise)).astype(np.float32)


@pytest.fixture
def cube_file(tmp_path) -> Path:
    path = tmp_path / "in" / "My Scene.npz"
    path.parent.mkdir()
    np.savez(path, cube=scene(), other=np.zeros((3, 3, 3)))
    return path


@pytest.fixture
def load_pkg(monkeypatch):
    """Import the package of a generated project; forgotten again after the test."""
    names: list[str] = []

    def load(root: Path, pkg: str) -> SimpleNamespace:
        monkeypatch.syspath_prepend(str(root / "src"))
        names.append(pkg)
        subs = ("data", "split", "metrics", "models", "losses", "training", "figures", "cli")
        return SimpleNamespace(**{s: importlib.import_module(f"{pkg}.{s}") for s in subs})

    yield load
    for name in [m for m in sys.modules if m.split(".")[0] in names]:
        del sys.modules[name]


# ----------------------------------------------------------------------- the research template


def test_the_research_template_is_unchanged_byte_for_byte(tmp_path):
    files = skeleton.files("demo", "Demo", "0")
    text = json.dumps([files, skeleton.GITIGNORE_EXTRA, skeleton.GITKEEP_DIRS], sort_keys=True)
    assert hashlib.sha256(text.encode()).hexdigest() == RESEARCH_SHA256
    root = Path(template.create_project("demo", tmp_path)["path"])
    for rel, want in skeleton.files("demo", "demo", template.__version__).items():
        assert (root / rel).read_text() == want, rel
    have = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    lib = {f"src/demo/lib/{m}.py" for m in template.LIB_MODULES}
    keep = {f"{d}/.gitkeep" for d in skeleton.GITKEEP_DIRS}
    rest = {"experiments/LOG.md", "requirements.lock", ".gitignore", ".gitattributes", "CLAUDE.md",
            "dlnet.project.yaml"}  # fmt: skip
    assert have == set(files) | lib | keep | rest
    assert "scipy" not in (root / "requirements.lock").read_text()


def test_the_installed_package_has_every_file_of_the_template():
    line = next(ln for ln in (REPO / "pyproject.toml").read_text().splitlines()
                if ln.startswith("dlnet = ["))  # fmt: skip
    shipped = {p for glob in ast.literal_eval(line[8:]) for p in (REPO / "dlnet").glob(glob)}
    files = {p for p in skeleton_hsi_sr.FILES.rglob("*") if p.is_file() and p.suffix != ".pyc"}
    assert len(files) > 15 and files <= shipped


# ------------------------------------------------------------------------------------ creating


def test_a_project_without_data_has_a_scene_marked_synthetic(tmp_path, load_pkg):
    res = template.create_project("thesis", tmp_path, git=True, template="hsi-sr")
    root = Path(res["path"])
    assert res["template"] == "hsi-sr" and "SYNTHETIC" in res["data"]
    split = json.loads((root / "splits" / "splits.json").read_text())
    assert split["kind"] == "hsi_sr" and split["scale"] == 4
    assert split["scenes"]["synthetic"]["file"] is None
    assert manifest.load(root) == {}
    assert explog.read_rows(root / "experiments" / "LOG.md")[0]["ID"] == "E001"
    assert (root / "configs" / "exp" / "E001.yaml").is_file()
    assert "make_split.py --scene" in (root / "README.md").read_text()
    assert "make_split.py --scene" in (root / "AGENTS.md").read_text()
    related = (root / "paper" / "related.md").read_text()
    for word in ("method", "year", "scenes", "scale", "degradation", "split", "PSNR", "link"):
        assert word in related
    for name in ("hsi_sr_data", "hsi_sr_ref"):
        copy = root / "src" / "thesis" / "lib" / f"{name}.py"
        assert copy.read_text() == (REPO / "dlnet" / f"{name}.py").read_text()
    assert "scipy" in (root / "pyproject.toml").read_text()
    assert "scipy==" in (root / "requirements.lock").read_text()
    assert not list(root.rglob("__pycache__"))
    assert not [m for m in sys.modules if m.startswith(template.ALIAS)]
    assert check.check_all(root)["errors"] == []
    assert git(root, "status", "--porcelain") == ""
    p = load_pkg(root, "thesis")
    a, b = (p.data.synthetic_scene(64, 48, 6, seed=1) for _ in range(2))
    assert a.shape == (64, 48, 6) and np.array_equal(a, b)


def test_the_scene_is_copied_listed_and_not_in_git(tmp_path, cube_file):
    res = template.create_project("thesis", tmp_path / "w", git=True, template="hsi-sr",
                                  data=cube_file, cube_key="cube", scale=2)  # fmt: skip
    root = Path(res["path"])
    name = "My Scene.npz"
    assert "copied" in res["data"] and name in res["data"]
    assert (root / "data" / name).read_bytes() == cube_file.read_bytes()
    listed = manifest.load(root)
    assert listed[name]["sha256"] == manifest.sha256_file(cube_file)
    assert name not in git(root, "ls-files")
    split = json.loads((root / "splits" / "splits.json").read_text())
    assert list(split["scenes"]) == ["my_scene"]
    spec = split["scenes"]["my_scene"]
    assert spec["cube_key"] == "cube" and spec["shape"] == [160, 48, 5] and split["scale"] == 2
    assert "scenes: [my_scene]" in (root / "configs" / "base.yaml").read_text()
    assert check.check_all(root)["errors"] == []


@pytest.mark.parametrize("scale, patch", [(2, 32), (3, 33), (8, 32), (16, 64)])
def test_the_default_tile_fits_the_scale(tmp_path, scale, patch):
    np.save(tmp_path / "s.npy", scene(400, 64, 3))
    res = template.create_project("t", tmp_path / "w", template="hsi-sr", data=tmp_path / "s.npy",
                                  scale=scale)  # fmt: skip
    split = json.loads((Path(res["path"]) / "splits" / "splits.json").read_text())
    assert (split["scale"], split["patch"]) == (scale, patch)


@pytest.mark.parametrize(
    "make, match",
    [
        (lambda p: {"data": p / "nothing.mat"}, "no file"),
        (lambda p: {"data": p / "two.npz"}, "cube-key"),
        (lambda p: {"data": p / "small.npy"}, "no room"),
        (lambda p: {"data": p / "ok.npy", "scale": 1}, "at least 2"),
        (lambda p: {"cube_key": "x"}, "--data"),
        (lambda p: {"data": p / "ok.npy", "template": "research"}, "hsi-sr"),
        (lambda p: {"template": "nope"}, "unknown template"),
    ],
)
def test_a_refused_project_leaves_nothing_behind(tmp_path, make, match):
    np.savez(tmp_path / "two.npz", a=scene(), b=scene())
    np.save(tmp_path / "small.npy", scene(40, 40))
    np.save(tmp_path / "ok.npy", scene(160, 48))
    (tmp_path / "empty").mkdir()  # an empty folder that was there stays
    with pytest.raises(ValueError, match=match):
        template.create_project("empty", tmp_path, **{"template": "hsi-sr", **make(tmp_path)})
    assert list((tmp_path / "empty").iterdir()) == []
    with pytest.raises(ValueError, match=match):
        template.create_project("new", tmp_path, **{"template": "hsi-sr", **make(tmp_path)})
    assert not (tmp_path / "new").exists() and not (tmp_path / "registry.json").exists()


def test_cli_creates_the_project_and_says_what_it_did(tmp_path, cube_file, capsys):
    argv = ["project", "new", "thesis", "--dest", str(tmp_path / "w"), "--template", "hsi-sr"]
    assert cli.main([*argv, "--data", str(cube_file), "--cube-key", "cube", "--scale", "2"]) == 0
    out = capsys.readouterr().out
    assert "copied" in out and "scripts/train.py E001" in out
    for other in (["x", "--scale", "2"], ["b", "--template", "bare", "--data", "x"]):
        with pytest.raises(CliError, match="--template hsi-sr"):
            cli.main(["project", "new", *other, "--dest", str(tmp_path / "w")])


def test_the_metrics_are_the_code_of_dlnet(tmp_path, load_pkg):
    root = Path(template.create_project("thesis", tmp_path, template="hsi-sr")["path"])
    p = load_pkg(root, "thesis")
    rng = np.random.default_rng(0)
    t = rng.random((3, 4, 16, 16), dtype=np.float32)
    e = np.clip(t + rng.normal(0, 0.05, t.shape), 0, 1).astype(np.float32)
    want = core.sr_metrics(t, e, 2)
    got = p.metrics.scores(t, e, 2)
    assert got == {k: want[k] for k in ("psnr", "ssim", "sam", "ergas")}


def test_the_extracted_source_brings_what_it_uses(tmp_path):
    source = tmp_path / "mod.py"
    source.write_text(
        "import math\nfrom os import path as p, sep\nA = C = 2\nB: int = 3\nUNUSED = 1\n\n\n"
        "def _deep(x):\n    return math.sqrt(x) * A * B * C / 2\n\n\ndef top(x):\n    return _deep(x), sep\n\n\n"
        "def other():\n    return p\n"
    )
    text = skeleton_hsi_sr.extract(source, ("top",))
    space: dict = {}
    exec(text, space)  # noqa: S102
    assert space["top"](4) == (12.0, os.sep)
    assert "UNUSED" not in text and "other" not in text and "path as p" not in text


# ---------------------------------------------------------------- the same numbers as DLNet


@pytest.mark.parametrize("change", [{}, {"degrade": "gauss", "noise_snr": 30.0, "place": 1}])
def test_the_references_equal_those_of_dlnet(tmp_path, cube_file, load_pkg, change):
    root = Path(template.create_project("thesis", tmp_path / "w", template="hsi-sr",
                                        data=cube_file, cube_key="cube", scale=2)["path"])  # fmt: skip
    p = load_pkg(root, "thesis")
    if change:
        p.split.make_split(root, **change)
    plugin = plugins.get_plugin("hsi_sr")
    opts = {"degrade": "bicubic", "noise_snr": None, "place": 0, **change}
    args = SimpleNamespace(data=str(cube_file), cube_key="cube", scale=2, sr_patch=32, seed=0,
                           degrade=opts["degrade"], noise_snr=opts["noise_snr"],
                           region_place=opts["place"])  # fmt: skip
    data = plugin.prepare(args)
    bicubic = next(r for r in plugin.reference(data) if r["name"] == "bicubic_interpolation")
    ibp = hsi_sr_ref.iterative_back_projection(data, core.sr_metrics)
    cfg = {"data": {"dir": "data", "splits": "splits/splits.json", "scenes": ["my_scene"]}}
    s = p.data.load_scenes(root, cfg, ("tr", "va", "te"))["my_scene"]
    for part in ("tr", "va", "te"):
        assert torch.equal(s.x[part], data["X" + part]) and torch.equal(s.y[part], data["y" + part])
    refs = p.training.references(s, ("va", "te"))
    for name, want in (("bicubic", bicubic), ("back_projection", ibp)):
        for part in ("va", "te"):
            for key in ("psnr", "ssim", "sam", "ergas"):
                assert refs[name]["scores"][part][key] == pytest.approx(want[part][key], abs=1e-4)
    assert refs["back_projection"]["iterations"] == ibp["iterations"]


def test_a_network_that_starts_from_back_projection(tmp_path, cube_file, load_pkg):
    """The iterations are those of the reference, the images are made once and turned with their tiles."""
    root = Path(template.create_project("thesis", tmp_path / "w", template="hsi-sr",
                                        data=cube_file, cube_key="cube", scale=2)["path"])  # fmt: skip
    p = load_pkg(root, "thesis")
    p.split.make_split(root, degrade="gauss")
    data = {"dir": "data", "splits": "splits/splits.json", "scenes": ["my_scene"]}
    s = p.data.load_scenes(root, {"data": data}, ("tr", "va"))["my_scene"]
    ref = p.training.references(s, ("va",))["back_projection"]

    def trainer(base, epochs, **train):
        model = {"name": "small_edsr", "small_edsr": {"width": 8, "blocks": 1, "base": base}}
        t = {"epochs": epochs, "batch_size": 16, "lr": 0.001, "loss": "l1", **train}
        return p.training.Trainer(s, {"seed": 1, "model": model, "train": t}, torch.device("cpu"))

    new = trainer("back_projection", 1)
    assert int(new.model.start.steps) == ref["iterations"] > 0
    assert np.array_equal(new.estimate("va"), ref["estimates"]["va"])  # untrained: the reference
    seen, forward = [], new.model.forward
    new.model.forward = lambda x, start=None: seen.append((x, start)) or forward(x, start)
    new.epoch()
    for x, start in seen:
        assert (start - new.model.start(x)).abs().max() < 1e-4  # a turned tile, its turned image
    assert trainer("bicubic", 1).starts is None
    assert trainer("back_projection", 0).starts is None


@pytest.mark.parametrize("blur", ["aniso-gauss", "motion"])
def test_a_blur_with_a_direction_is_not_turned(tmp_path, cube_file, load_pkg, blur):
    root = Path(template.create_project("thesis", tmp_path / "w", template="hsi-sr",
                                        data=cube_file, cube_key="cube", scale=2)["path"])  # fmt: skip
    p = load_pkg(root, "thesis")
    p.split.make_split(root, degrade=blur)
    data = {"dir": "data", "splits": "splits/splits.json", "scenes": ["my_scene"]}
    s = p.data.load_scenes(root, {"data": data}, ("tr", "va"))["my_scene"]
    cfg = {"seed": 1, "model": {"name": "small_edsr"},
           "train": {"epochs": 1, "batch_size": 16, "lr": 0.001, "loss": "l1"}}  # fmt: skip
    assert not p.training.Trainer(s, cfg, torch.device("cpu")).augment


def test_the_test_region_never_reaches_training(tmp_path, cube_file, load_pkg):
    root = Path(template.create_project("thesis", tmp_path / "w", template="hsi-sr",
                                        data=cube_file, cube_key="cube", scale=2)["path"])  # fmt: skip
    p = load_pkg(root, "thesis")
    cfg = {"data": {"dir": "data", "splits": "splits/splits.json", "scenes": ["my_scene"]}}
    before = p.data.load_scenes(root, cfg, ("tr", "va"))["my_scene"]
    assert set(before.x) == set(before.y) == {"tr", "va"}  # nothing to look at by accident
    r, c, h, w = json.loads((root / "splits" / "splits.json").read_text())["scenes"]["my_scene"][
        "test_region"]  # fmt: skip
    cube = scene()
    cube[r : r + h, c : c + w] = cube[r : r + h, c : c + w][::-1] * 1.7 + 50
    np.savez(root / "data" / "My Scene.npz", cube=cube)
    after = p.data.load_scenes(root, cfg, ("tr", "va"))["my_scene"]
    for part in ("tr", "va"):
        assert torch.equal(before.x[part], after.x[part])
        assert torch.equal(before.y[part], after.y[part])
    assert (before.lo, before.hi) == (after.lo, after.hi)
    a, b = (p.training.references(s, ("va",)) for s in (before, after))
    assert a["bicubic"]["scores"] == b["bicubic"]["scores"]
    assert a["back_projection"]["scores"] == b["back_projection"]["scores"]


# -------------------------------------------------------------------------- the split of a project


def test_several_scenes_and_places(tmp_path, cube_file, load_pkg):
    root = Path(template.create_project("thesis", tmp_path / "w", template="hsi-sr",
                                        data=cube_file, cube_key="cube", scale=2)["path"])  # fmt: skip
    p = load_pkg(root, "thesis")
    np.save(tmp_path / "second.npy", scene(48, 160, 7, seed=3))  # another size, other bands
    first = json.loads((root / "splits" / "splits.json").read_text())
    p.split.make_split(root, scene=tmp_path / "second.npy", name="b2")
    both = json.loads((root / "splits" / "splits.json").read_text())
    assert list(both["scenes"]) == ["my_scene", "b2"]
    assert both["scenes"]["my_scene"] == first["scenes"]["my_scene"]
    assert "scenes: [my_scene, b2]" in (root / "configs" / "base.yaml").read_text()
    assert set(manifest.load(root)) == {"My Scene.npz", "second.npy"}
    cfg = {"data": {"dir": "data", "splits": "splits/splits.json", "scenes": ["my_scene"]}}
    with pytest.raises(ValueError, match="b2"):  # numbers of other scenes are another protocol
        p.data.load_scenes(root, cfg, ("va",))
    lines = p.split.make_split(root, place=1, out="splits/place-1.json")
    assert any("splits: splits/place-1.json" in line for line in lines)
    other = json.loads((root / "splits" / "place-1.json").read_text())
    assert other["scenes"]["b2"]["test_region"] == both["scenes"]["b2"]["val_region"]
    assert json.loads((root / "splits" / "splits.json").read_text()) == both


def test_own_regions_are_kept_and_checked(tmp_path, cube_file, load_pkg):
    root = Path(template.create_project("thesis", tmp_path / "w", template="hsi-sr",
                                        data=cube_file, cube_key="cube", scale=2)["path"])  # fmt: skip
    p = load_pkg(root, "thesis")
    np.save(tmp_path / "second.npy", scene(176, 48, 5, seed=3))
    p.split.make_split(root, scene=tmp_path / "second.npy")
    with pytest.raises(ValueError, match="--name"):
        p.split.make_split(root, test_region="0,0,32,32")
    p.split.make_split(root, name="second", test_region="8,0,32,32")
    p.split.make_split(root, degrade="gauss")  # a new protocol keeps your regions
    split = json.loads((root / "splits" / "splits.json").read_text())
    assert split["scenes"]["second"]["test_region"] == [8, 0, 32, 32]
    assert split["degradation"] == "gauss" and split["blur"]["sigma"] == 1.0
    p.split.make_split(root, degrade="bicubic")  # the options of the old kernel go with it
    assert json.loads((root / "splits" / "splits.json").read_text())["blur"] is None
    with pytest.raises(ValueError, match="no scene"):
        p.split.make_split(root, name="third", test_region="8,0,32,32")
    taken = tmp_path / "again" / "second.npy"
    taken.parent.mkdir()
    np.save(taken, scene(176, 48, 5, seed=4))
    with pytest.raises(ValueError, match="another file"):
        p.split.make_split(root, scene=taken)


def test_a_missing_scene_and_a_changed_shape_are_explained(tmp_path, cube_file, load_pkg):
    root = Path(template.create_project("thesis", tmp_path / "w", template="hsi-sr",
                                        data=cube_file, cube_key="cube", scale=2)["path"])  # fmt: skip
    p = load_pkg(root, "thesis")
    cfg = {"data": {"dir": "data", "splits": "splits/splits.json", "scenes": ["my_scene"]}}
    np.savez(root / "data" / "My Scene.npz", cube=scene(64, 64))
    with pytest.raises(ValueError, match="160 x 48 x 5"):
        p.data.load_scenes(root, cfg, ("va",))
    (root / "data" / "My Scene.npz").unlink()
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        p.data.load_scenes(root, cfg, ("va",))


@pytest.mark.parametrize(
    "spoil",
    [
        lambda s: s.pop("scenes"),
        lambda s: s.update(scenes={}),
        lambda s: s.update(scale="4"),
        lambda s: s["scenes"]["synthetic"].update(test_region=[1, 2, 3]),
        lambda s: s["scenes"]["synthetic"].pop("val_region"),
    ],
)
def test_project_check_reads_the_protocol(tmp_path, spoil):
    root = Path(template.create_project("t", tmp_path, git=True, template="hsi-sr")["path"])
    path = root / "splits" / "splits.json"
    split = json.loads(path.read_text())
    spoil(split)
    path.write_text(json.dumps(split))
    git(root, "commit", "-qam", "spoiled")
    assert [e["kind"] for e in check.check_research(root)["errors"]] == ["splits_invalid"]


# ------------------------------------------------------------------------------- the dashboard


def test_the_wizard_creates_the_real_template(tmp_path, cube_file):
    body = {"name": "phd", "folder": str(tmp_path / "w"), "template": "hsi-sr",
            "data": str(cube_file), "cube_key": "cube", "scale": "2"}  # fmt: skip
    res = ps.new_project(body)
    root = Path(res["project"]["path"])
    assert res["project"]["branch"] == "dev" and "copied" in res["project"]["data"]
    assert (root / "src" / "phd" / "training.py").is_file()
    assert git(root, "status", "--porcelain") == ""
    bare = ps.new_project({"name": "nogit", "folder": str(tmp_path / "w"), "template": "hsi-sr",
                           "git": False, "scale": ""})  # fmt: skip
    assert bare["project"]["branch"] == "" and "SYNTHETIC" in bare["project"]["data"]


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"data": "/nowhere/x.mat"}, "no file"),
        ({"scale": "four"}, "whole number"),
        ({"template": "empty", "data": "x.mat"}, "super-resolution"),
    ],
)
def test_the_wizard_explains_a_refusal(tmp_path, extra, match):
    body = {"name": "phd", "folder": str(tmp_path / "w"), "template": "hsi-sr", **extra}
    with pytest.raises(ServiceError, match=match):
        ps.new_project(body)
    assert not (tmp_path / "w" / "phd").exists()


# ---------------------------------------------------------------------------------- end to end


def run(root: Path, *args: str, ok: bool = True) -> str:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    res = subprocess.run([sys.executable, *args], cwd=root, capture_output=True, text=True,
                         check=False, env={**env, "PYTHONDONTWRITEBYTECODE": "1"})  # fmt: skip
    assert (res.returncode == 0) is ok, (res.stdout + res.stderr)[-3000:]
    return res.stdout + res.stderr


@pytest.fixture
def pavia(tmp_path) -> tuple[Path, Path]:
    """A project on a cut of PaviaU that trains two epochs, on `main`, committed: (scene, project)."""
    from scipy.io import loadmat, savemat

    full = loadmat(REPO / "examples/hsi/pavia_university/input/PaviaU.mat")["paviaU"]
    mat = tmp_path / "pavia_cut.mat"
    savemat(mat, {"cube": full[200:360, 100:260, 10:30], "gt": np.zeros((160, 160))})
    argv = ["project", "new", "thesis", "--dest", str(tmp_path / "w"), "--git"]
    assert cli.main([*argv, "--template", "hsi-sr", "--data", str(mat), "--cube-key", "cube"]) == 0
    root = tmp_path / "w" / "thesis"
    git(root, "switch", "-q", "main")
    cfg = root / "configs" / "base.yaml"
    text = cfg.read_text().replace("epochs: 100", "epochs: 2").replace("width: 64", "width: 16")
    cfg.write_text(text)
    assert "epochs: 2" in text and "width: 16" in text
    git(root, "commit", "-qam", "two epochs")
    return mat, root


@pytest.mark.e2e
def test_from_an_empty_folder_to_the_first_table(tmp_path, pavia, capsys):
    mat, root = pavia
    run(root, "scripts/train.py", "E001", "--seeds", "1", "2", "--device", "cpu")
    out = run(root, "scripts/eval.py", "E001", "--seeds", "1", "2", "--device", "cpu")
    assert "test_psnr" in out and "(2 seeds)" in out
    run(root, "scripts/make_figures.py")
    row = explog.read_rows(root / "experiments" / "LOG.md")[0]
    assert row["status"] == "done" and "val_psnr=" in row["result"]
    # the table: both classical methods and the experiment, mean and standard deviation
    rows = list(csv.DictReader((root / "paper" / "tables" / "results.csv").open()))
    assert [r["method"] for r in rows] == ["bicubic", "back_projection", "E001"]
    assert rows[2]["seeds"] == "2" and float(rows[2]["psnr_sd"]) >= 0 and rows[0]["psnr_sd"] == ""
    tiles = int(rows[2]["tiles"])
    assert 0 <= int(rows[2]["better_than_back_projection_on"]) <= tiles
    tex = (root / "paper" / "tables" / "results.tex").read_text()
    assert "\\pm" in tex and "E001" in tex and "Split: fixed regions" in tex
    figures = {f.name for f in (root / "paper" / "figures").glob("*.svg")}
    tile = {f"E001_pavia_cut_{k}.svg" for k in ("tile", "spectrum", "band_error")}
    assert figures == {"learning_curves.svg", *tile}
    # the numbers of `dlnet design` with the same settings
    capsys.readouterr()
    assert cli.main(["design", "--plugin", "hsi_sr", "--data", str(mat), "--cube-key", "cube",
                     "--scale", "4", "--budget", "5s", "--zoo", "0", "--per-family", "1", "--out", str(tmp_path / "run")]) == 0  # fmt: skip
    design = json.loads((tmp_path / "run" / "reference" / "results.json").read_text())
    want = next(r for r in design if r["name"] == "bicubic_interpolation")["te"]["psnr"]
    assert float(rows[0]["psnr"]) == pytest.approx(want, abs=1e-4)
    # one file per seed with what the network did on every tile
    with np.load(root / "runs" / "E001" / "seed-1" / "pavia_cut" / "samples.npz") as z:
        assert z["te.se"].shape == (tiles, 20) and str(z["te.kind"]) == "psnr"
        mse = z["te.se"].astype(np.float64).mean(0)
        info = json.loads((root / "runs" / "E001" / "seed-1" / "run.json").read_text())
        pooled = float((10 * np.log10(1 / mse)).mean())
        assert pooled == pytest.approx(info["metrics"]["test_psnr"], abs=1e-4)
        assert {"va.se", "te.truth", "te.units", "te.unit", "te.ssim", "te.sam"} <= set(z.files)
    # the project's own tests, without DLNet: only its src is on the path
    blocked = (
        "import sys; sys.modules['dlnet'] = None; import pytest; sys.exit(pytest.main(['-q']))"
    )
    assert " passed" in run(root, "-c", blocked)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "E001: result")
    assert cli.main(["project", "check", "--repo", str(root)]) == 0


@pytest.mark.e2e
def test_the_gate_compares_experiments_of_one_protocol_only(pavia, capsys):
    _, root = pavia
    run(root, "scripts/train.py", "E001", "--device", "cpu")
    git(root, "commit", "-qam", "E001: result")
    assert cli.main(["exp", "start", "a wider network helps", "--repo", str(root)]) == 0
    wt = root / ".dlnet" / "worktrees" / "E002"
    with open(wt / "configs" / "exp" / "E002.yaml", "a") as f:
        f.write("model: {small_edsr: {width: 24}}\n")
    git(wt, "commit", "-qam", "E002: wider")
    run(wt, "scripts/train.py", "E002", "--device", "cpu")
    git(wt, "commit", "-qam", "E002: result")
    capsys.readouterr()
    cli.main(["exp", "validate", "E002", "--repo", str(root), "--json"])
    rep = json.loads(capsys.readouterr().out)
    steps = {s["name"]: s for s in rep["steps"]}
    assert rep["metric"] == "val_psnr" and rep["mode"] == "max" and rep["baseline"]["id"] == "E001"
    for name in ("tree", "tests", "project_check", "runs"):
        assert steps[name]["status"] == "ok", steps[name]
    run(wt, "scripts/make_split.py", "--degrade", "gauss")
    git(wt, "commit", "-qam", "another blur")
    run(wt, "scripts/train.py", "E002", "--device", "cpu")
    git(wt, "commit", "-qam", "E002: result with another blur")
    capsys.readouterr()
    assert cli.main(["exp", "validate", "E002", "--repo", str(root), "--json"]) != 0
    text = capsys.readouterr().out
    assert "the split of E002 differs from the baseline's" in text
