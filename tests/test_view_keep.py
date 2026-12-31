"""dlnet/view_keep.py: which part of a test region is kept, and that the kept numbers are the prediction."""

import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from dlnet import cli, core, hsi_data, plugins, view_keep
from dlnet import hsi_sr_data as D
from dlnet import restoration_data as R
from dlnet.design_run import prepare_data


def scene(h=320, w=96, bands=4, seed=0):
    """A smooth cube with some texture: values a sensor could give."""
    rng = np.random.default_rng(seed)
    r, c = np.mgrid[0:h, 0:w] / 24
    base = np.stack([np.sin(r + b) * np.cos(c - b / 2) for b in range(bands)], -1)
    return (1000 + 300 * base + 40 * rng.standard_normal((h, w, bands))).astype(np.float32)


def build(cube=None, **kw):
    cube = scene() if cube is None else cube
    kw = {"scale": 4, "patch": 32, "split": "region", "keep_invalid": True, **kw}
    return D.build(cube if cube.ndim == 4 else cube[None], **kw)


def labels(h=60, w=50, k=4):
    r, c = np.mgrid[0:h, 0:w]
    gt = (r // 10 * 7 + c // 10 * 3) % k + 1
    gt[::7] = 0
    return gt


def classes_data(**kw):
    gt = labels()
    cube = np.random.default_rng(0).normal(size=(*gt.shape, 6)).astype(np.float32) + gt[..., None]
    return hsi_data.build(cube, gt, split="pixel", patch=3, pca=3, frac=(0.2, 0.2, 0.6), **kw)


def bicubic(d):
    return D.blocks(d, "te", D.upsample(D.inputs(d, "te"), d["scale"]))


def read(folder):
    doc = json.loads((folder / "view.json").read_text())
    values = {}
    for p in doc["pictures"]:
        with np.load(folder / p["file"]) as z:
            values[p["id"]] = z["values"]
    return doc, values


# ------------------------------------------------------------------------------ which blocks


def test_a_region_that_fits_is_kept_whole_and_the_scores_are_those_of_the_prediction(tmp_path):
    d = build()
    view = view_keep.of(d, 25.0)
    up = bicubic(d)
    full = core.sr_metrics(d["y_raw"]["te"], up, 4)
    view.write(
        tmp_path / "view",
        [view.truth(), view.row("ref1", "bicubic", "reference", view.keep(up), full)],
    )
    doc, values = read(tmp_path / "view")
    assert (doc["kind"], doc["scale"], doc["bands"], doc["cut"]) == ("cube", 4, 4, False)
    assert values["ref1"].dtype == np.float16 and values["ref1"].shape == up.shape
    again = core.sr_errors(values["truth"].astype(np.float64), values["ref1"].astype(np.float64), 4)
    assert again["psnr"] == pytest.approx(full["psnr"], abs=1e-3)
    assert again["sam"] == pytest.approx(full["sam"], abs=2e-3)
    ref = doc["pictures"][1]
    assert ref["scores"]["psnr"] == full["psnr"] and ref["images"][0]["psnr"] == full["psnr"]
    r, c, h, w = d["info"]["regions"]["test"]
    assert doc["images"] == [
        {"scene": 0, "region": [r, c, h, w], "row": r, "col": c, "height": h, "width": w}
    ]
    assert len(doc["blocks"]) == len(up) and doc["blocks"][0] == [0, 0, 0]


def test_a_larger_region_is_cut_to_whole_blocks_of_its_middle(tmp_path):
    d = build(scene(320, 192))
    n, c, h, w = d["y_raw"]["te"].shape
    room = 8 * n * c * h * w * 2 / 2 / 1e6 * view_keep.PACKED  # half of the region for each picture
    view = view_keep.of(d, room)
    assert view.cut and 0 < len(view.rows) <= n // 2
    up = bicubic(d)
    row = view.row(
        "top1", "net", "network", view.keep(up), core.sr_metrics(d["y_raw"]["te"], up, 4)
    )
    view.write(tmp_path / "v", [view.truth(), row])
    doc, values = read(tmp_path / "v")
    image = doc["images"][0]
    assert doc["cut"] and image["height"] * image["width"] < image["region"][2] * image["region"][3]
    lines, cols = (doc["images"][0][k] for k in ("height", "width"))
    middle = (
        image["row"] - image["region"][0] + lines / 2,
        image["col"] - image["region"][1] + cols / 2,
    )
    assert (
        abs(middle[0] - image["region"][2] / 2) <= h
        and abs(middle[1] - image["region"][3] / 2) <= w
    )
    part = core.sr_errors(values["truth"].astype(float), values["top1"].astype(float), 4)
    assert doc["pictures"][1]["images"][0]["psnr"] == pytest.approx(part["psnr"], abs=1e-9)
    assert doc["pictures"][1]["scores"]["psnr"] != pytest.approx(part["psnr"], abs=1e-9)


def test_one_block_that_is_too_large_is_cut_inside():
    d = build(scene(320, 192, bands=8), patch=64)
    c, h, w = d["y_raw"]["te"].shape[1:]
    view = view_keep.of(d, 8 * c * 30 * 30 * 2 / 1e6 * view_keep.PACKED)
    kept = view.keep(d["y_raw"]["te"])
    assert view.cut and len(view.rows) == 1 and kept.shape[2] * kept.shape[3] <= 900
    row = int(view.rows[0])
    a, b = (h - kept.shape[2]) // 2, (w - kept.shape[3]) // 2
    want = d["y_raw"]["te"][row, :, a : a + kept.shape[2], b : b + kept.shape[3]]
    assert np.allclose(kept[0], want, atol=1e-3)
    assert view.images[0]["row"] == d["tile_at"]["te"][row, 1] + a


def test_many_scenes_give_a_few_images_and_the_document_says_of_how_many():
    cubes = np.stack([scene(64, 64, seed=s) for s in range(20)])
    d = build(cubes, split="cube")
    c, _, _ = d["y_raw"]["te"].shape[1:]
    view = view_keep.of(d, 8.1 * 2 * c * 64 * 64 * 2 / 1e6 * view_keep.PACKED)
    assert len(view.images) == 2 and view.scenes == 4 and view.cut
    assert len(view_keep.of(d, 25.0).images) == 4


def test_tiles_dealt_at_random_keep_the_window_with_the_most_of_them():
    d = build(split="tile")
    whole = view_keep.of(d, 25.0)
    assert not whole.cut and len(whole.rows) == len(d["y_raw"]["te"])
    c, h, w = d["y_raw"]["te"].shape[1:]
    one = view_keep.of(d, 8 * c * h * w * 2 / 1e6 * view_keep.PACKED)
    assert len(one.rows) == 1


def test_the_window_in_the_middle_has_the_most_blocks_that_fit():
    cells = np.zeros((5, 5), dtype=bool)
    cells[[0, 0, 4, 4], [0, 4, 0, 4]] = True
    assert view_keep._window(cells, 1, (32, 32)) == (0, 0, 4, 4)
    assert view_keep._window(cells, 4, (32, 32)) == (0, 0, 5, 5)
    full = np.ones((4, 10), dtype=bool)
    assert view_keep._window(full, 16, (32, 32)) == (0, 3, 4, 4)


def test_the_same_part_whatever_the_seed_of_the_training_is():
    a, b = (view_keep.of(build(seed=s), 0.05) for s in (0, 1))
    assert a.blocks == b.blocks and a.digest == b.digest


# ------------------------------------------------------------------------- other kinds of data


def test_a_classification_keeps_every_test_pixel(tmp_path):
    d = classes_data()
    view = view_keep.of(d, 25.0)
    pred = d["y_raw"]["te"].copy()
    pred[:9] = (pred[:9] + 1) % 4
    full = core.compute_metrics(d["y_raw"]["te"], pred, "classification", "accuracy")
    view.write(tmp_path, [view.truth(), view.row("top1", "net", "network", view.keep(pred), full)])
    doc, values = read(tmp_path)
    assert doc["kind"] == "classes" and doc["shape"] == [60, 50] and not doc["cut"]
    assert (values["top1"] == pred).all()
    assert np.mean(values["top1"] == values["truth"]) == pytest.approx(full["accuracy"])
    with np.load(tmp_path / "truth.npz") as z:
        assert (z["at"] @ [50, 1] == d["split"]["test"]).all()
    assert [c["class"] for c in doc["classes"]] == [1, 2, 3, 4]
    assert sum(c["test"] for c in doc["classes"]) == len(pred)


def test_restored_images_use_the_metrics_of_restoration(tmp_path):
    clean = np.stack([scene(48, 48, 3, seed=s) for s in range(10)])
    d = R.build(clean, None, task="denoising", patch=16, seed=0, noise="white", noise_sigma=25.0)
    view = view_keep.of(d, 25.0)
    pred = d["Xte"].numpy()
    full = R.metrics(d["y_raw"]["te"], pred, 1)
    row = view.row("ref1", "degraded_input", "reference", view.keep(pred), full)
    assert len(row["images"]) == len(view.images) == len(d["y_raw"]["te"])
    assert np.mean([i["psnr"] for i in row["images"]]) == pytest.approx(full["psnr"], abs=1e-3)
    given = view.input(d)
    assert np.allclose(given["values"], view.keep(pred)) and given["name"] == "degraded_input"


def test_the_input_of_super_resolution_is_its_bicubic_enlargement():
    d = build()
    view = view_keep.of(d, 25.0)
    row = view.input(d)
    assert (row["values"] == view.keep(bicubic(d))).all() and row["name"] == "bicubic_interpolation"
    assert row["scores"]["psnr"] == pytest.approx(
        core.sr_metrics(d["y_raw"]["te"], bicubic(d), 4)["psnr"]
    )


def test_an_old_data_module_without_regions_still_gives_its_input(monkeypatch):
    d = build(split="tile")
    want = bicubic(d)
    monkeypatch.delattr(D, "inputs")
    monkeypatch.delattr(D, "blocks")
    view = view_keep.of(d, 25.0)
    assert (view.input(d)["values"] == view.keep(want)).all()


def test_no_pictures_of_other_data_and_none_when_switched_off():
    X = np.random.default_rng(0).normal(size=(60, 5)).astype(np.float32)
    d = core.prepare(X, (X[:, 0] > 0).astype(int), "classification")
    assert view_keep.of(d, 25.0) is None
    assert view_keep.of(build(), 0) is None


@pytest.mark.parametrize(("text", "mb"), [(None, 25.0), ("", 25.0), ("4.5", 4.5), ("0", 0.0), ("x", 25.0), ("-1", 25.0)])  # fmt: skip
def test_the_limit_comes_from_the_environment(monkeypatch, text, mb):
    monkeypatch.delenv("DLNET_VIEW_MB", raising=False)
    if text is not None:
        monkeypatch.setenv("DLNET_VIEW_MB", text)
    assert view_keep.limit() == mb


def test_values_out_of_the_range_of_float16_stay_finite():
    d = build()
    view = view_keep.of(d, 25.0)
    assert np.isfinite(view.keep(np.full_like(d["y_raw"]["te"], 1e9))).all()


# ----------------------------------------------------------------------------- a training


class Net(torch.nn.Module):
    def __init__(self, bands):
        super().__init__()
        self.mix = torch.nn.Conv2d(bands, bands, 1)

    def forward(self, x):
        return D.upsample(self.mix(x), 4)


def trainer(d):
    torch.manual_seed(0)
    return core.Trainer(Net(d["out_dim"]), d, 1e-3, 0.0, 16, device="cpu")


def test_a_tracked_training_keeps_its_picture_with_truth_and_input(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_TRACK", str(tmp_path))
    d = build()
    tr = trainer(d)
    core.report_final(tr)
    doc, values = read(tmp_path / "view")
    assert [p["id"] for p in doc["pictures"]] == ["truth", "input", "net"]
    test = json.loads((tmp_path / "result.json").read_text())["test"]
    again = core.sr_errors(values["truth"].astype(float), values["net"].astype(float), 4)
    assert again["psnr"] == pytest.approx(test["psnr"], abs=1e-3)


def test_a_training_of_a_benchmark_shares_the_truth_and_the_input(tmp_path, monkeypatch):
    shared = tmp_path / "shared"
    monkeypatch.setenv("DLNET_VIEW_SHARED", str(shared))
    d = build()
    for name in ("a", "b"):
        monkeypatch.setenv("DLNET_TRACK", str(tmp_path / name))
        (tmp_path / name).mkdir()
        core.report_final(trainer(d))
        doc, _ = read(tmp_path / name / "view")
        assert [p["id"] for p in doc["pictures"]] == ["net"]
        if name == "a":
            before = (shared / "truth.npz").stat().st_mtime_ns
    doc, _ = read(shared)
    assert [p["id"] for p in doc["pictures"]] == ["truth", "input"]
    assert (shared / "truth.npz").stat().st_mtime_ns == before


def test_a_picture_that_cannot_be_written_does_not_end_the_training(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("DLNET_TRACK", str(tmp_path))
    (tmp_path / "view").write_text("a file, not a folder")
    core.report_final(trainer(build()))
    assert "pictures were not kept" in capsys.readouterr().out
    assert (tmp_path / "result.json").exists()


def test_a_training_that_diverged_or_is_switched_off_keeps_none(tmp_path, monkeypatch):
    monkeypatch.setenv("DLNET_TRACK", str(tmp_path))
    tr = trainer(build())
    with torch.no_grad():
        tr.model.mix.weight.fill_(float("nan"))
    core.report_final(tr)
    assert not (tmp_path / "view").exists()
    monkeypatch.setenv("DLNET_VIEW_MB", "0")
    core.report_final(trainer(build()))
    assert not (tmp_path / "view").exists()


def test_the_files_of_a_package_write_the_view_without_dlnet(tmp_path):
    """core.py, view_keep.py and the data module next to each other, as in an exported package."""
    from pathlib import Path

    here = Path(core.__file__).parent
    for name in ("core.py", "view_keep.py", "hsi_sr_data.py"):
        (tmp_path / name).write_text((here / name).read_text(encoding="utf-8"), encoding="utf-8")
    np.save(tmp_path / "cube.npy", scene())
    (tmp_path / "go.py").write_text(
        "import numpy as np, torch, core, hsi_sr_data as D\n"
        "d = D.build(np.load('cube.npy')[None], scale=4, patch=32, split='region')\n"
        "class N(torch.nn.Module):\n"
        "    def __init__(s): super().__init__(); s.a = torch.nn.Parameter(torch.ones(1))\n"
        "    def forward(s, x): return D.upsample(x * s.a, 4)\n"
        "core.report_final(core.Trainer(N(), d, 1e-3, 0.0, 16, device='cpu'))\n"
    )
    import os

    env = {**os.environ, "DLNET_TRACK": str(tmp_path), "PYTHONPATH": ""}
    subprocess.run([sys.executable, "go.py"], cwd=tmp_path, env=env, check=True)
    _, values = read(tmp_path / "view")
    assert np.allclose(values["net"], values["input"], atol=2e-3)


def test_numbers_that_json_does_not_know_become_plain_or_null():
    assert view_keep._plain({1: np.float32(0.5), "a": (float("nan"), np.int64(3))}) == {
        "1": 0.5,
        "a": [None, 3],
    }


@pytest.mark.parametrize("text", ["much", "-1", "nan", "inf"])
def test_a_view_mb_that_is_no_size_is_refused(text, capsys):
    with pytest.raises(SystemExit):
        cli.main(["design", "--data", "x.npz", "--view-mb", text])
    assert "--view-mb" in capsys.readouterr().err


def test_class_names_are_optional(tmp_path):
    """A file that cannot be read for its names, and a scene that has none."""
    (tmp_path / "bad.mat").write_bytes(b"no")
    (tmp_path / "bad.npz").write_bytes(b"no")
    assert hsi_data.class_names([1, 2], tmp_path / "bad.mat", tmp_path / "bad.npz") is None
    assert D.known_wavelengths(tmp_path / "bad.mat", 4) is None
    assert D.known_wavelengths(tmp_path / "bad.npz", 4) is None
    gt = labels()
    np.savez(tmp_path / "s.npz", cube=np.random.default_rng(0).random((*gt.shape, 4)), gt=gt)
    args = cli.build_parser().parse_args(
        [
            "design",
            "--data",
            str(tmp_path / "s.npz"),
            "--plugin",
            "hsi",
            "--split",
            "pixel",
            "--patch",
            "1",
        ]
    )
    d = prepare_data(plugins.get_plugin("hsi"), args)
    assert d["class_names"] is None and "class_names" not in d["keys"]
