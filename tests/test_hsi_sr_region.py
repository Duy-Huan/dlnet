"""Regions and whole cubes are restored in one piece (BUG-349): windows, invalid pixels, every method, packages."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from dlnet import (
    benchmark_suite_baselines,
    core,
    diffusion,
    inference,
    plugins,
    search,
)
from dlnet import hsi_sr_data as D
from dlnet import restoration_data as R
from dlnet.zoo import families


def scene(h=320, w=96, bands=4, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w]
    waves = np.stack([np.sin(xx / a + yy / b) for a, b in ((3.1, 5.3), (4.7, 2.9), (7.3, 6.1))])
    cube = np.einsum("khw,kb->hwb", waves, rng.random((3, bands))) + 0.05 * rng.random(
        (h, w, bands)
    )
    return (cube - cube.min()).astype(np.float32)


def build(cube=None, **kw):
    cube = scene() if cube is None else cube
    return D.build(cube if cube.ndim == 4 else cube[None],
                   **{"scale": 4, "patch": 32, "split": "region", "keep_invalid": False, **kw})  # fmt: skip


# ------------------------------------------------------------------------------ windows


@pytest.mark.parametrize(("n", "t"), [(8, 8), (24, 8), (21, 8), (17, 5), (9, 4), (100, 32)])
def test_every_pixel_comes_from_one_window_and_lies_a_quarter_inside(n, t):
    parts = D._kept(n, t)
    assert [i for _, a, b in parts for i in range(a, b)] == list(range(n))
    for start, a, b in parts:
        assert a == 0 or a - start >= t // 4
        assert b == n or start + t - b >= t // 4


@pytest.mark.parametrize(("size", "tile", "scale", "sides"), [
    ((32, 80), (8, 8), 4, [(32, 80), (8, 8)]),  # fits: one piece
    ((8, 8), (8, 8), 4, [(8, 8)]),
    ((70, 70), (8, 8), 4, [(64, 64), (8, 8)]),  # too large: whole training tiles
    ((40, 1000), (8, 8), 4, [(40, 96), (8, 8)]),  # a strip gets longer windows
    ((1000, 40), (8, 8), 4, [(96, 40), (8, 8)]),
    ((600, 600), (512, 512), 1, [(512, 512)]),  # a tile above the limit stays possible
])  # fmt: skip
def test_the_windows_that_are_tried(size, tile, scale, sides):
    assert D._sides(size, tile, scale) == sides
    assert all(h * w * scale**2 <= max(D.WINDOW, 512 * 512) for h, w in sides)


def test_an_error_at_the_training_size_is_not_hidden():
    def broken(windows):
        raise RuntimeError(f"size {tuple(windows.x.shape[2:])}")

    with pytest.raises(RuntimeError, match=r"size \(8, 8\)"):
        D.restore(torch.zeros(1, 2, 24, 24), (8, 8), 4, broken)


def test_a_region_says_how_it_was_restored_and_what_that_costs():
    region = build()["whole"]["te"]  # 16 x 24 low-resolution pixels, 6 tiles of 8 x 8
    assert region.text((16, 24)) == "in one piece" and region.work((16, 24)) == 6
    assert "8 x 8 input pixels (its training tile)" in region.text((8, 8))
    assert region.work((8, 8)) == 3 * 5
    assert "16 x 16 input pixels (large windows)" in region.text((16, 16))


# ------------------------------------------------------------------------- what is in a region


@pytest.mark.parametrize("task", ["super_resolution", "fusion"])
def test_the_blocks_of_a_region_are_the_tiles_and_nothing_outside_is_read(task):
    """The tiles of `Xte` are cut out of the region; noise is the same field."""
    kw = {"task": task, "noise_snr": 30.0, "degradation": "gauss"}
    d = build(np.stack([scene(seed=s) for s in range(2)]), **kw)
    for part, name in (("va", "val"), ("te", "test")):
        region, (_, _, h, w) = d["whole"][part], d["info"]["regions"][name]
        s = 1 if task == "fusion" else 4
        assert region.images.shape == (2, d["in_dim"], h // s, w // s)
        assert region.low.shape == (2, 4, h // 4, w // 4)
        tiles = d["Xlr"][part] if task == "fusion" else d["X" + part]
        cut = D.Region(region.low, (8, 8), 1, region.at // [1, 4, 4], (8, 8)).cut(region.low)
        assert torch.equal(cut, tiles)
        if task == "fusion":  # the MSI needs no neighbours
            assert torch.allclose(region.cut(region.images)[:, 4:], d["X" + part][:, 4:], atol=1e-6)


def test_a_whole_cube_is_restored_in_one_piece():
    cubes = np.stack([scene(70, 64, seed=s) for s in range(5)])
    d = build(cubes, split="cube", noise_snr=30.0)
    assert d["whole"]["te"].images.shape == (1, 4, 16, 16) and len(d["yte"]) == 4
    assert "in one piece" in d["protocol"][0] and "of the whole scene" in d["protocol"][1]
    rows = plugins.get_plugin("hsi_sr").reference(d)
    up = D.upsample(d["whole"]["te"].images, 4)
    want = core.sr_metrics(d["y_raw"]["te"], d["whole"]["te"].cut(up).numpy(), 4)["psnr"]
    got = next(r for r in rows if r["name"] == "bicubic_interpolation")["te"]["psnr"]
    assert got == pytest.approx(want)
    old = D.build(cubes, scale=4, patch=32)  # a config of 2.19
    assert "whole" not in old and "restored one by one" in old["protocol"][0]


def test_random_tiles_have_no_neighbours_and_the_protocol_says_so():
    d = build(split="tile")
    assert "whole" not in d and "restored alone" in d["protocol"][0]
    assert D.inputs(d, "te") is d["Xte"]
    f = build(split="tile", task="fusion")
    assert D.inputs(f, "te") is f["Xlr"]["te"]
    assert len(plugins.get_plugin("hsi_sr").reference(f)) == 4


# ------------------------------------------------------------------------------ invalid values


def test_invalid_pixels_get_the_nearest_valid_spectrum():
    img = np.arange(2 * 4 * 5, dtype=np.float32).reshape(2, 4, 5)
    was, bad = img.copy(), np.zeros((4, 5), dtype=bool)
    bad[1, 1:3] = bad[3] = True
    img[:, bad] = np.nan
    D.fill_invalid(img, bad)
    assert np.array_equal(img[:, 1], was[:, 1][:, [0, 0, 3, 3, 4]])
    assert np.array_equal(img[:, 3], was[:, 2]) and np.array_equal(img[:, 0], was[:, 0])
    D.fill_invalid(img, np.ones((4, 5), dtype=bool))
    assert not img.any()


@pytest.mark.parametrize("task", ["super_resolution", "fusion"])
def test_left_out_blocks_stay_left_out_and_do_not_disturb_their_neighbours(task):
    cube = scene()
    broken = cube.copy()
    broken[40, 40] = 65535.0  # in the middle tile of the second row of the test region
    d, clean = build(broken, task=task), build(cube, task=task)
    assert len(clean["yte"]) == 6 and len(d["yte"]) == 5
    assert len(d["whole"]["te"].at) == len(d["units"]["te"]) == 5
    assert float(d["whole"]["te"].images.max()) < 1.5  # the fill value is not in the input
    rows = plugins.get_plugin("hsi_sr").reference(d)
    kept = [0, 1, 2, 3, 5]
    up = D.blocks(clean, "te", D.upsample(D.inputs(clean, "te"), 4))[kept]
    want = core.sr_metrics(clean["y_raw"]["te"][kept], up, 4)["psnr"]
    got = next(r for r in rows if r["name"] == "bicubic_interpolation")["te"]["psnr"]
    assert got == pytest.approx(want, abs=0.05)


def test_the_middle_of_a_region_chooses_a_parameter():
    d = R.build(scene(640, 480)[None], task="denoising", patch=32, split="region")
    region = d["whole"]["va"]  # 128 x 480 pixels
    small, rows = region.middle(8, 128)
    assert small.images.shape == (1, 4, 128, 128) and len(rows) == 16
    assert torch.equal(small.cut(small.images), d["Xva"][rows])
    region.at = region.at[:1]  # everything in the middle was left out
    same, rows = region.middle(8, 128)
    assert same is region and list(rows) == [0]


# ------------------------------------------------------------------------------------ networks


def test_a_network_that_starts_from_back_projection_keeps_the_images_of_its_windows(
    monkeypatch, capsys
):
    d = build(degradation="gauss")
    p, seen = plugins.get_plugin("hsi_sr"), []
    cfg = {"family": "edsr", "width": 8, "depth": 1, "dropout": 0.0, "scale": 4, "lr": 1e-3, "wd": 0.0, "batch": 8}  # fmt: skip
    families.complete(cfg, "hsi_sr", d["shape"], d["out_dim"])
    cfg["base"] = {"kind": "back-projection", "steps": 3, "degradation": "gauss", "blur": d["preprocess"]["blur"]}  # fmt: skip
    tr = search._new_trainer(cfg, d, 0, p.build_model)
    real = tr.start.image
    tr.start.image = lambda x: seen.append(tuple(x.shape)) or real(x)
    a = tr.evaluate("te")
    assert tr.evaluate("te") == a and seen == [(1, 4, 16, 24)]  # made once
    row = p._back_projection(d)
    assert tr.scored == "in one piece" and row["iterations"] >= 0
    monkeypatch.delenv("DLNET_TRACK", raising=False)
    core.report_final(tr)  # the last lines of train.py
    assert "restores a validation or test image in one piece" in capsys.readouterr().out


@pytest.mark.parametrize("mode", ["work", "time"])
@pytest.mark.parametrize("family", ["ddpm_resnet", "dit_sr"])
def test_a_diffusion_network_is_scored_on_the_region_and_its_cost_counts_the_windows(
    mode, family, monkeypatch
):
    d = build()
    cfg = {"family": family, "width": 16, "depth": 1, "dropout": 0.0, "scale": 4,
           "diffusion": {"steps": 2}, "lr": 1e-3, "wd": 0.0, "batch": 8}  # fmt: skip
    cfg |= {"patch": 4, "heads": 2} if family == "dit_sr" else {}
    families.complete(cfg, "hsi_diffusion", (9, 32, 32), 4)
    monkeypatch.setattr(diffusion, "_mode", lambda: mode)
    tr = search._new_trainer(cfg, d, 0, plugins.get_plugin("hsi_sr").build_model)
    cost, tiles = tr.eval_cost("te"), 15 if family == "dit_sr" else 6
    if mode == "work":
        assert cost == pytest.approx(2 * tiles / (3 * len(d["Xtr"])))
    else:
        assert cost > 0 and tr.eval_cost("te") == cost
    m = tr.evaluate("te")
    assert tr.side == ((8, 8) if family == "dit_sr" else (16, 24)) and math.isfinite(m["psnr"])
    assert tr.last_pred.shape == d["y_raw"]["te"].shape and tr.scored
    alone = {k: v for k, v in d.items() if k != "whole"}
    tr = search._new_trainer(cfg, alone, 0, plugins.get_plugin("hsi_sr").build_model)
    assert tr.eval_cost("te") > 0 and math.isfinite(tr.evaluate("te")["psnr"]) and tr.scored is None


# ------------------------------------------------------------------------------------- packages


def _package(tmp_path, plugin, d, cfg):
    p = plugins.get_plugin(plugin)
    model = p.build_model(cfg, d["in_dim"], d["out_dim"])
    with torch.no_grad():  # not the untrained start: borders matter
        for w in model.parameters():
            w.add_(0.02 * torch.randn(w.shape, generator=torch.Generator().manual_seed(1)))
    tr = core.make_trainer(cfg, model, d, 0)
    core.save_artifacts(model, d, tmp_path)
    meta = json.loads((tmp_path / "preprocess.json").read_text())
    return tr, model.eval(), meta


@pytest.mark.parametrize("task", ["super_resolution", "fusion"])
@pytest.mark.parametrize("own_tile", [False, True])
def test_the_test_score_is_the_score_of_what_predict_gives(tmp_path, monkeypatch, task, own_tile):
    d = build(task=task, degradation="gauss")
    fusion = task == "fusion"
    cfg = {"family": "fusion_concat" if fusion else "edsr", "width": 16, "depth": 1, "dropout": 0.0,
           "scale": 4, "lr": 1e-3, "wd": 0.0, "batch": 8, **({"msi": 4} if fusion else {})}  # fmt: skip
    families.complete(cfg, "hsi_fusion" if fusion else "hsi_sr", d["shape"], d["out_dim"])
    tr, model, meta = _package(tmp_path, "hsi_sr", d, cfg)
    if own_tile:
        side = tuple(d["shape"][1:])

        def only(_, args):
            if args[0].shape[2:] != side:
                raise RuntimeError("one size only")

        model.register_forward_pre_hook(only)
    score = tr.evaluate("te")["psnr"]
    assert ("its training tile" in tr.scored) == own_tile
    pre, region = d["preprocess"], d["whole"]["te"]
    raw = lambda x: (x[0].permute(1, 2, 0).numpy() * pre["hi"] + pre["lo"]).astype(np.float32)
    np.save(tmp_path / "low.npy", raw(region.low))
    files = {"path": str(tmp_path / "low.npy")}
    if fusion:
        r = np.asarray(pre["response"], np.float32)
        msi = region.images[0, 4:].permute(1, 2, 0).numpy() * pre["hi"] + pre["lo"] * r.sum(1)
        np.save(tmp_path / "msi.npy", msi.astype(np.float32))
        files["msi"] = str(tmp_path / "msi.npy")
    monkeypatch.syspath_prepend(str(D.__file__).rsplit("/", 1)[0])  # the package's flat imports
    X = inference.prepare_input(meta, {"data": {}}, **files)
    out = inference.predict(model, meta, X)
    t = torch.from_numpy((out - pre["lo"]) / pre["hi"]).permute(2, 0, 1)[None]
    again = core.sr_metrics(d["y_raw"]["te"], region.cut(t).numpy(), 4)["psnr"]
    assert again == pytest.approx(score, abs=1e-3)


def test_a_network_that_fails_on_its_own_size_is_reported_by_predict():
    class Bad(torch.nn.Module):
        def forward(self, x):
            raise RuntimeError("broken layer")

    pre = {"lo": 0.0, "hi": 1.0, "scale": 2, "tile": 4, "bands": 3}
    X = D.Tiles(np.zeros((8, 8, 3), np.float32), pre)
    with pytest.raises(SystemExit, match=r"training size \(3, 4, 4\).*broken layer"):
        inference.predict(Bad(), {"task": "super_resolution"}, X)


def test_train_py_of_a_package_scores_the_region(tmp_path):
    np.savez(tmp_path / "c.npz", hr=scene())
    p = plugins.get_plugin("hsi_sr")
    d = p.prepare(types.SimpleNamespace(data=str(tmp_path / "c.npz"), cube_key=None, scale=4, sr_patch=32,
                                        degrade="bicubic", seed=0))  # fmt: skip
    pkg = tmp_path / "pkg"
    net = {"name": "edsr", "family": "edsr", "width": 8, "depth": 1, "lr": 1e-3, "batch": 16, "wd": 0.0,
           "dropout": 0.0, "source": "x", "note": ""}  # fmt: skip
    benchmark_suite_baselines.write(pkg, net, p, d, 0, 1)
    res = subprocess.run([sys.executable, "train.py", "--data", str(tmp_path / "c.npz"), "--epochs", "1",
                          "--device", "cpu"], check=False, cwd=pkg, capture_output=True, text=True, timeout=300)  # fmt: skip
    assert res.returncode == 0, res.stderr
    assert "scored: the network restores a validation or test image in one piece" in res.stdout
    want = float(re.search(r"test: \{'psnr': ([\d.]+)", res.stdout).group(1))
    region, pre = d["whole"]["te"], d["preprocess"]
    low = region.images[0].permute(1, 2, 0).numpy() * pre["hi"] + pre["lo"]
    np.save(tmp_path / "low.npy", low.astype(np.float32))
    res = subprocess.run([sys.executable, "predict.py", "--data", str(tmp_path / "low.npy"), "--out",
                          str(tmp_path / "sr.npy")], check=False, cwd=pkg, capture_output=True, text=True, timeout=300)  # fmt: skip
    assert res.returncode == 0, res.stderr
    sr = torch.from_numpy((np.load(tmp_path / "sr.npy") - pre["lo"]) / pre["hi"])
    found = region.cut(sr.permute(2, 0, 1)[None]).numpy()
    assert core.sr_metrics(d["y_raw"]["te"], found, 4)["psnr"] == pytest.approx(want, abs=1e-2)
