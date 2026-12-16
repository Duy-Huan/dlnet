"""Pointset plugin (v2.8.0 Tier 2): unordered sets of points (point clouds), split by OBJECT, models
that do not depend on the order of the points."""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import array_data, cli, core, inference, plugins
from dlnet.zoo import families


def _clouds(n_obj=24, per=3, p=32, d=3, seed=0):
    rng = np.random.default_rng(seed)
    obj = np.repeat(np.arange(n_obj), per)
    y = (obj % 2).astype(np.int64)
    scale = np.where(y == 1, 2.0, 1.0)[:, None, None]
    pts = (rng.normal(size=(len(y), p, d)) * scale).astype(np.float32)
    return pts, y, obj


def _file(tmp_path, object_ids=True, name="p.npz", **kw):
    pts, y, obj = _clouds(**kw)
    arrays = {"points": pts, "y": y}
    if object_ids:
        arrays["object"] = obj
    np.savez(tmp_path / name, **arrays)
    return tmp_path / name, pts, y, obj


def _args(path, **extra):
    argv = ["design", "--data", str(path), "--plugin", "pointset"]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return cli.build_parser().parse_args(argv)


def test_prepare_gives_standardised_sets_of_points_split_by_object(tmp_path):
    path, _, _, obj = _file(tmp_path)
    d = plugins.get_plugin("pointset").prepare(_args(path))
    assert d["kind"] == "pointset" and d["shape"] == [32, 3] and d["Xtr"].shape[1:] == (32, 3)
    assert d["task"] == "classification" and d["preprocess"]["layout"] == "points"
    assert abs(float(d["Xtr"].mean())) < 0.2  # standardised with training statistics
    sets = [set(d["groups"][k]) for k in ("tr", "va", "te")]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    assert sum(len(s) for s in sets) == len(set(obj))


def test_without_an_object_array_each_set_is_its_own_object_and_it_is_said(tmp_path):
    path, *_ = _file(tmp_path, object_ids=False)
    d = plugins.get_plugin("pointset").prepare(_args(path))
    assert any("object" in w for w in d["warnings"])


def test_router_claims_point_files_only(tmp_path):
    path, *_ = _file(tmp_path)
    assert plugins.route(str(path)).name == "pointset"
    img = tmp_path / "i.npz"
    np.savez(img, X=np.zeros((5, 4, 4)), y=np.arange(5))
    plugin = plugins.get_plugin("pointset")
    assert plugin.detect(str(img)) == 0.0
    flat = tmp_path / "f.npz"
    np.savez(flat, points=np.zeros((5, 4)), y=np.arange(5))  # (N, D): not a set of points
    assert plugin.detect(str(flat)) == 0.0
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"x")
    assert plugin.detect(str(bad)) == 0.0
    assert plugin.detect(str(tmp_path / "x.csv")) == 0.0


@pytest.mark.parametrize("family", families.POINTSET)
def test_every_pointset_family_gives_the_same_output_for_any_order_of_the_points(tmp_path, family):
    path, *_ = _file(tmp_path)
    plugin = plugins.get_plugin("pointset")
    d = plugin.prepare(_args(path))
    cfg = {"family": family, "width": 16, "depth": 2, "dropout": 0.0}
    families.complete(cfg, "pointset", d["shape"], d["out_dim"])
    model = plugin.build_model(cfg, d["in_dim"], d["out_dim"]).eval()
    x = d["Xtr"][:6]
    perm = torch.randperm(x.shape[1], generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.allclose(model(x), model(x[:, perm]), atol=1e-4), family
    model.train()
    out = model(x)
    assert out.shape == (6, 2)
    out.sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_the_classical_baselines_read_order_free_statistics(tmp_path):
    pts, y, obj = _clouds()
    shuffled = pts.copy()
    rng = np.random.default_rng(3)
    for i in range(len(shuffled)):
        shuffled[i] = shuffled[i][rng.permutation(shuffled.shape[1])]
    a = array_data.build_points(pts, y, "classification", seed=0, groups=obj)
    b = array_data.build_points(shuffled, y, "classification", seed=0, groups=obj)
    for k in ("tr", "va", "te"):
        assert np.allclose(a["Xnp"][k], b["Xnp"][k], atol=1e-5)
    assert a["Xnp"]["tr"].shape[1] == 4 * pts.shape[2]  # mean, std, min, max of each coordinate
    rows = plugins.get_plugin("pointset").reference(a)
    assert {r["name"] for r in rows} >= {"logistic_regression", "random_forest"}


def test_a_trained_set_model_reads_the_spread_and_predicts_a_new_file(tmp_path, monkeypatch):
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    for name in ("array_data.py", "core.py"):
        shutil.copy(Path(array_data.__file__).parent / name, pkg / name)
    monkeypatch.syspath_prepend(str(pkg))
    path, *_ = _file(tmp_path)
    plugin = plugins.get_plugin("pointset")
    d = plugin.prepare(_args(path))
    cfg = plugin.generate(plugin.profile(d), 1, 0)[0]
    model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
    tr = core.Trainer(model, d, lr=3e-3, wd=1e-4, batch=16, seed=0)
    tr.fit(40)
    assert tr.evaluate("va")["accuracy"] > 0.8
    meta = {"task": "classification", "classes": d["classes"], "preprocess": d["preprocess"]}
    x = inference.prepare_input(
        {"preprocess": d["preprocess"]}, {"data": plugin.data_config(d)}, str(path)
    )
    assert x.shape == (72, 32, 3) and inference.predict(model, meta, x).shape == (72,)


def test_bad_point_arrays_are_named():
    y = np.arange(9) % 2
    with pytest.raises(SystemExit, match=r"\(N, P, D\)"):
        array_data.build_points(np.zeros((9, 4)), y, "classification")
    with pytest.raises(SystemExit, match="NaN"):
        bad = np.zeros((9, 4, 3))
        bad[0, 0, 0] = np.nan
        array_data.build_points(bad, y, "classification")
    with pytest.raises(ValueError, match="too few"):
        array_data.build_points(np.zeros((2, 4, 3)), np.array([0, 1]), "classification")


def test_options_are_shared_and_the_zoo_sees_a_sequence(tmp_path):
    path, *_ = _file(tmp_path)
    plugin = plugins.get_plugin("pointset")
    d = plugin.prepare(_args(path))
    assert plugin.zoo_input(d) == ("seq", (32, 3), "cls")
    assert plugin.data_config(d)["x_key"] == "points"
    with pytest.raises(ValueError, match="unknown pointset family"):
        families.pointset({"family": "nope", "width": 8, "depth": 1, "dropout": 0.0}, (32, 3))


def test_inference_names_a_point_file_of_the_wrong_shape(tmp_path):
    """The exported model reads (N, P, D) sets: another rank or width is refused with the shape."""
    pre = {"type": "channels", "layout": "points", "mean": [0.0, 0.0, 0.0], "std": [1.0, 1.0, 1.0]}
    for name, arr in (("flat.npz", np.zeros((5, 3))), ("narrow.npz", np.zeros((5, 4, 2)))):
        np.savez(tmp_path / name, points=arr)
        with pytest.raises(SystemExit, match=r"points must be \(N, P, 3\)"):
            inference.prepare_input({"preprocess": pre}, {}, str(tmp_path / name))
