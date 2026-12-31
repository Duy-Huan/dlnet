"""dlnet/view.py: the pictures a design keeps in `view/`, and how they are read again."""

import json
import shutil

import numpy as np
import pytest
from test_view_keep import build, classes_data, labels, scene

from dlnet import cli, core, hsi_data, search, view, view_keep

SMALL = ["--rungs", "1,2", "--zoo", "0", "--per-family", "1", "--topk", "2", "--no-proxies", "--no-builtin-meta"]  # fmt: skip


def design(out, data, *more, budget="60ep"):
    assert (
        cli.main(["design", "--data", str(data), "-o", str(out), "-b", budget, *SMALL, *more]) == 0
    )
    return json.loads((out / "leaderboard.json").read_text())


def sr(out, data, *more, **kw):
    return design(out, data, "--plugin", "hsi_sr", "--scale", "4", "--sr-patch", "16", *more, **kw)


@pytest.fixture(scope="module")
def sr_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("sr")
    np.savez(
        d / "cube.npz", cube=scene(160, 64), wavelengths=np.array([450.0, 550.0, 660.0, 800.0])
    )
    sr(d / "run", d / "cube.npz")
    return d


@pytest.fixture(scope="module")
def cls_run(tmp_path_factory):
    d = tmp_path_factory.mktemp("cls")
    gt = labels()
    cube = np.random.default_rng(0).normal(size=(*gt.shape, 6)).astype(np.float32) + gt[..., None]
    np.savez(
        d / "scene.npz", cube=cube, gt=gt, class_names=np.array(["Trees", "Grass", "Soil", "Water"])
    )
    design(d / "run", d / "scene.npz", "--plugin", "hsi", "--split", "pixel", "--patch", "3")
    return d


# 8192 numbers of float16 at 31 dB: the rounding errors of truth and prediction (1.4e-4 each) move the PSNR by
# about 5e-4 dB; a region of PaviaU (4 million numbers) by less than 1e-4
FLOAT16_DB = 3e-3


def values_of(folder, name):
    with np.load(folder / "view" / f"{name}.npz") as z:
        return z["values"]


def without_times(board: dict) -> dict:
    """What a repeated run must give again: everything but seconds, paths and the options."""
    board = json.loads(json.dumps(board))
    for key in ("budget", "replay", "replay_info"):
        board.pop(key)

    def tidy(x):
        if isinstance(x, dict):
            return {k: tidy(v) for k, v in x.items() if "seconds" not in k}
        return [tidy(v) for v in x] if isinstance(x, list) else x

    return tidy(board)


# ------------------------------------------------------------------------------ writing


def test_a_design_keeps_truth_top_k_and_references_with_the_scores_of_seed_0(sr_run):
    out = sr_run / "run"
    board = json.loads((out / "leaderboard.json").read_text())
    doc = json.loads((out / "view" / "view.json").read_text())
    ids = [p["id"] for p in doc["pictures"]]
    assert ids == ["truth", "top1", "top2", "ref1", "ref2", "ref3", "ref4"]
    names = [r["name"] for r in (*board["top_k"], *board["reference"])]
    assert [p["name"] for p in doc["pictures"][1:]] == names
    assert doc["wavelengths"] == [450.0, 550.0, 660.0, 800.0]
    assert doc["pictures"][ids.index(doc["input"])]["name"] == "bicubic_interpolation"
    truth = values_of(out, "truth").astype(np.float64)
    for p, row in zip(doc["pictures"][1:3], board["top_k"], strict=True):
        again = core.sr_errors(truth, values_of(out, p["id"]).astype(np.float64), 4)
        assert row["runs"]["run"][0] == 0
        assert again["psnr"] == pytest.approx(row["runs"]["test"][0], abs=FLOAT16_DB)
        assert p["scores"]["psnr"] == pytest.approx(row["runs"]["test"][0], abs=1e-4)
    for p, row in zip(doc["pictures"][3:], board["reference"], strict=True):
        again = core.sr_errors(truth, values_of(out, p["id"]).astype(np.float64), 4)
        assert again["psnr"] == pytest.approx(row["test"]["psnr"], abs=FLOAT16_DB)
        assert again["sam"] == pytest.approx(row["test"]["sam"], abs=5e-3)
    assert (
        "pictures" not in json.dumps(board)
        and "pred" not in (out / "reference" / "results.json").read_text()
    )


def test_a_classification_keeps_the_classes_and_the_accuracy_of_every_class(cls_run):
    out = cls_run / "run"
    board = json.loads((out / "leaderboard.json").read_text())
    doc = json.loads((out / "view" / "view.json").read_text())
    truth = values_of(out, "truth")
    assert [c["name"] for c in doc["classes"]] == ["Trees", "Grass", "Soil", "Water"]
    for p, row in zip(doc["pictures"][1:], (*board["top_k"], *board["reference"]), strict=True):
        got = values_of(out, p["id"])
        first = row["runs"]["test"][0] if "runs" in row else row["test"]["score"]
        assert np.mean(got == truth) == pytest.approx(
            first, abs=1e-5
        )  # the leaderboard has five digits
        assert len(p["per_class"]) == 4
        assert p["per_class_runs"] == (row["n_runs"] if "runs" in row else 1)
        if p["per_class_runs"] == 1:
            assert p["per_class"][0]["mean"] == pytest.approx(np.mean(got[truth == 0] == 0))
            assert p["per_class"][0]["std"] is None
    config = json.loads((out / board["top_k"][0]["name"] / "config.yaml").read_text())
    assert config["data"]["class_names"]["2"] == "Grass"


def test_the_pictures_change_no_score_and_no_choice(sr_run, tmp_path):
    before = json.loads((sr_run / "run" / "leaderboard.json").read_text())
    after = sr(tmp_path / "none", sr_run / "cube.npz", "--view-mb", "0")
    assert not (tmp_path / "none" / "view").exists()
    assert without_times(before) == without_times(after)


def test_a_repeated_command_gives_the_same_pictures(sr_run, tmp_path):
    out = tmp_path / "run"
    shutil.copytree(sr_run / "run", out)
    sr(out, sr_run / "cube.npz")
    for f in sorted((sr_run / "run" / "view").iterdir()):
        if f.suffix == ".npz":
            assert (values_of(out, f.stem) == values_of(sr_run / "run", f.stem)).all()
    sr(out, sr_run / "cube.npz", "--view-mb", "0")
    assert not (out / "view").exists()


def test_a_new_run_removes_its_old_pictures_and_no_other_file(sr_run, tmp_path):
    out = tmp_path / "run"
    shutil.copytree(sr_run / "run", out)
    (out / "view" / "notes.txt").write_text("mine")
    sr(out, sr_run / "cube.npz", "--view-mb", "0")
    assert [p.name for p in (out / "view").iterdir()] == ["notes.txt"]


def test_a_picture_that_cannot_be_written_does_not_end_the_design(
    monkeypatch, sr_run, tmp_path, capsys
):
    monkeypatch.setattr(view_keep, "_save", lambda *a, **k: 1 / 0)
    sr(tmp_path / "run", sr_run / "cube.npz")
    assert "[view] the pictures were not kept" in capsys.readouterr().err
    assert not (tmp_path / "run" / "view" / "view.json").exists()


def test_a_run_without_a_first_seed_is_named_as_left_out(tmp_path):
    d = build()
    v = view_keep.of(d, 25.0)
    d["view"] = v
    v.references = []
    r = {"picture": None, "samples": [None], "runs": {"run": [1]}}
    view.write(tmp_path, d, [r], [{"name": "top1_net"}])
    doc = json.loads((tmp_path / "view" / "view.json").read_text())
    assert doc["left_out"][0]["name"] == "top1_net" and doc["input"] is None
    cached = {"picture": None, "samples": [None], "runs": {"run": [0]}}
    view.write(tmp_path, d, [cached], [{"name": "top1_net"}])
    doc = json.loads((tmp_path / "view" / "view.json").read_text())
    assert "--no-cache" in doc["left_out"][0]["reason"]


def test_the_accuracy_of_a_class_only_counts_runs_with_the_same_test_pixels():
    y = np.array([0, 0, 1, 1])
    one, two = (core.sample_stats(y, p, "accuracy") for p in ([0, 1, 1, 1], [0, 0, 1, 0]))
    other = core.sample_stats(y[::-1], [0, 0, 0, 0], "accuracy")
    rows, n = view.per_class([one, other, two, None], 3)
    assert (
        n == 2 and rows[0] == {"mean": 0.75, "std": 0.25} and rows[2] == {"mean": None, "std": None}
    )
    assert view.per_class([None, one], 2) == (None, 0)
    assert view.per_class([], 2) == (None, 0)


# ------------------------------------------------------------------------------ the search


class Fake:
    """A trainer that predicts the truth plus its seed."""

    seconds, epochs_done = 1.0, 1

    def __init__(self, data, seed):
        self.data, self.seed, self.last_pred = data, seed, None

    def fit(self, epochs):
        pass

    def evaluate(self, split):
        y = self.data["y_raw"][split]
        self.last_pred = y + 0.001 * (self.seed + 1)
        return core.sr_metrics(y, self.last_pred, 4)


@pytest.fixture
def fold():
    d = build(scene(160, 64), patch=16)
    d["view"] = view_keep.of(d, 25.0)
    return d


def test_only_seed_0_keeps_a_picture_and_no_trainer_keeps_its_prediction(
    fold, monkeypatch, tmp_path
):
    made = []
    monkeypatch.setattr(
        search, "_new_trainer", lambda cfg, f, i, b: made.append(Fake(f, i)) or made[-1]
    )
    pictures: list = []
    cache = search.RunCache(tmp_path / "cache.json")
    search.eval_runs({"a": 1}, [fold], None, 1, 3, 1e18, cache=cache, pictures=pictures)
    want = fold["view"].keep(fold["y_raw"]["te"] + 0.001)
    assert len(made) == 3 and all(t.last_pred is None for t in made)
    assert (pictures[0]["values"] == want).all() and pictures[0]["scores"]["psnr"] == pytest.approx(
        60, abs=0.1
    )
    again: list = []  # a repeated command: from the cache
    cache = search.RunCache(tmp_path / "cache.json")
    search.eval_runs({"a": 1}, [fold], None, 1, 3, 1e18, cache=cache, pictures=again)
    assert len(made) == 3 and (again[0]["values"] == want).all()
    assert again[0]["scores"] == pictures[0]["scores"]
    cache.keep_pictures([])
    none: list = []
    search.eval_runs({"a": 1}, [fold], None, 1, 3, 1e18, cache=cache, pictures=none)
    assert none == [None]
    assert search.summarize([1.0], [{"score": 1.0}], pictures=none)["picture"] is None
    assert "picture" not in search.summarize([1.0], [{"score": 1.0}])


def test_the_cached_picture_of_another_part_is_not_used(fold, tmp_path):
    cache = search.RunCache(tmp_path / "cache.json")
    whole, small = fold["view"], view_keep.of(fold, 0.02)
    cache.put_picture("k", whole, whole.keep(fold["y_raw"]["te"]))
    assert cache.picture("k", whole) is not None and cache.picture("k", small) is None
    next(cache.folder.glob("k.*.view.npz")).write_bytes(b"broken")
    assert cache.picture("k", whole) is None
    cache.put_picture("j", whole, whole.keep(fold["y_raw"]["te"]))
    cache.keep_pictures(["j"])
    assert [p.name[0] for p in cache.folder.glob("*.view.npz")] == ["j"]


# ------------------------------------------------------------------------ names and wavelengths


def test_wavelengths_are_read_from_the_data_file_or_the_option(tmp_path):
    from scipy.io import savemat

    from dlnet import hsi_sr_data as D

    wl = np.array([400.0, 500.0, 600.0])
    np.savez(tmp_path / "a.npz", cube=np.zeros((2, 2, 3)), wavelength=wl)
    savemat(tmp_path / "b.mat", {"cube": np.zeros((2, 2, 3)), "wavelengths": wl})
    savemat(tmp_path / "c.mat", {"cube": np.zeros((2, 2, 3))})
    np.save(tmp_path / "d.npy", np.zeros((2, 2, 3)))
    (tmp_path / "w.csv").write_text("400,500,600")
    assert D.known_wavelengths(tmp_path / "a.npz", 3) == [400, 500, 600]
    assert D.known_wavelengths(tmp_path / "b.mat", 3) == [400, 500, 600]
    assert D.known_wavelengths(tmp_path / "c.mat", 3) is None
    assert D.known_wavelengths(tmp_path / "d.npy", 3) is None
    assert D.known_wavelengths(tmp_path / "c.mat", 3, tmp_path / "w.csv") == [400, 500, 600]
    assert D.known_wavelengths(tmp_path / "a.npz", 4) is None  # not one per band
    assert D.known_wavelengths(tmp_path / "missing.mat", 3) is None


def test_class_names_come_from_the_file_of_the_truth_or_of_the_cube(tmp_path):
    from scipy.io import savemat

    names = np.array(["Trees", "Grass"], dtype=object)
    savemat(tmp_path / "gt.mat", {"gt": np.ones((2, 2)), "class_names": names})
    np.savez(
        tmp_path / "c.npz", cube=np.zeros((2, 2, 3)), label_names=np.array(["none", "a ", "b"])
    )
    np.savez(tmp_path / "n.npz", cube=np.zeros((2, 2, 3)), class_names=np.array(["a"]))
    np.save(tmp_path / "x.npy", np.zeros((2, 2, 3)))
    assert hsi_data.class_names([1, 2], tmp_path / "x.npy", tmp_path / "gt.mat") == {
        "1": "Trees",
        "2": "Grass",
    }
    assert hsi_data.class_names([1, 2], tmp_path / "c.npz") == {
        "1": "a",
        "2": "b",
    }  # 0 has a name too
    assert hsi_data.class_names([1, 2], tmp_path / "n.npz") is None  # not one per class
    assert hsi_data.class_names([1, 2], tmp_path / "x.npy") is None


def test_a_package_gives_the_names_of_its_classes_to_its_training():
    d = classes_data()
    d["class_names"] = {"1": "Trees"}
    assert view_keep.of(d, 25.0).about()["classes"][0]["name"] == "Trees"


# ------------------------------------------------------------------------------ dlnet pack


@pytest.mark.parametrize("more, kept", [((), False), (("--with-data",), True)])
def test_a_pack_has_the_pictures_only_together_with_the_data(sr_run, tmp_path, more, kept):
    """The truth is a part of the data, and a pack without --with-data promises that there are none in it."""
    out = tmp_path / "pack"
    data = str(sr_run / "cube.npz")
    assert cli.main(["pack", str(sr_run / "run"), "--out", str(out), "--data", data, *more]) == 0
    assert (out / "run" / "leaderboard.json").exists()
    assert (out / "run" / "view" / "truth.npz").exists() is kept
    assert (sr_run / "run" / "view" / "truth.npz").exists()


# ------------------------------------------------------------------------------ a suite of benchmarks

from test_benchmark_suite import _doc, make, scenes  # noqa: F401


@pytest.mark.e2e
def test_a_cell_of_a_suite_keeps_the_truth_and_the_classical_methods_once(make):  # noqa: F811
    s = make()
    doc = _doc()
    doc.update(scenes=doc["scenes"][:1], conditions={"x2": doc["conditions"]["x2"]})
    g = s.suites.run(s.write(doc), 3)
    assert [c["status"] for c in g["cells"]] == ["done"], [c["error"] for c in g["cells"]]
    cell = s.root / "benchmarks" / "tiny" / "cells" / "a.x2"
    kinds = [p["kind"] for p in json.loads((cell / "view" / "view.json").read_text())["pictures"]]
    assert kinds[0] == "truth" and set(kinds[1:]) == {"reference"}
    shown = view.of_benchmark(s.root, "tiny.a.x2")
    assert shown["left_out"] == []
    names = [p["name"] for p in shown["pictures"]]
    assert names[:3] == ["truth", "net.py:Net", "edsr"] and "iterative_back_projection" in names[3:]
    # only the training with seed 0 kept its picture, without the truth
    kept = {p.parent.parent.name: p.name for p in (s.root / "trials").glob("*/view/*.npz")}
    assert len(kept) == 2 and set(kept.values()) == {"net.npz"}, kept
    # the key of a cell is the same with and without pictures: a finished suite trains nothing again
    n = s.trials()
    shutil.rmtree(cell / "view")
    assert s.suites.run("suite.yaml", 3)["done"] == 1 and s.trials() == n
    left = [p["name"] for p in view.of_benchmark(s.root, "tiny.a.x2")["pictures"]]
    assert left == [
        "truth",
        "net.py:Net",
        "edsr",
        "bicubic_interpolation",
    ]  # the last one is the input


@pytest.mark.e2e
def test_a_check_of_a_suite_keeps_no_pictures(make, monkeypatch):  # noqa: F811
    s = make()
    monkeypatch.setattr(view, "write", lambda *a: pytest.fail("a check keeps nothing"))
    from dlnet import benchmark_suite_spec as spec_

    doc = _doc()
    doc.update(scenes=doc["scenes"][:1], conditions={"x2": doc["conditions"]["x2"]})
    assert s.suites.check(spec_.check(doc))["problems"] == []
