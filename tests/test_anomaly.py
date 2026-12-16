"""Anomaly detection (v2.8.0 Tier 1): an autoencoder trained on NORMAL images only, scored by how
badly it reconstructs held-out images; metric AUROC against the 0/1 `anomaly` labels."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import array_data, cli, core, inference, plugins


def _file(tmp_path, n=120, anomaly=True, name="an.npz", rate=0.25):
    rng = np.random.default_rng(0)
    lab = (rng.random(n) < rate).astype(np.int64)
    lab[:6] = 1  # at least a few anomalies in every split after a stratified split
    X = (
        rng.normal(scale=0.3, size=(n, 8, 8)).astype(np.float32)
        + np.linspace(0, 1, 8)[None, None, :]
    )
    X[lab == 1, 2:6, 2:6] += 2.0  # a bright patch no normal image has
    arrays = {"X": X}
    if anomaly:
        arrays["anomaly"] = lab
    np.savez(tmp_path / name, **arrays)
    return tmp_path / name, lab


def _args(path, **extra):
    argv = ["design", "--data", str(path), "--plugin", "anomaly"]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return cli.build_parser().parse_args(argv)


def test_training_images_are_normal_only_and_evaluation_images_carry_both_classes(tmp_path):
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("anomaly").prepare(_args(path))
    assert d["task"] == "anomaly" and d["primary"] == "auroc" and d["kind"] == "reconstruction"
    assert d["y_raw"]["tr"].sum() == 0 and len(d["Xtr"]) == len(d["ytr"])
    for sp in ("va", "te"):
        assert set(np.unique(d["y_raw"][sp])) == {0, 1}, sp
    assert any("anomalies in the training split" in w for w in d["warnings"])  # dropped, said so


def test_every_normal_training_image_is_its_own_target(tmp_path):
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("anomaly").prepare(_args(path))
    assert torch.equal(d["Xtr"], d["ytr"])


def test_statistics_come_from_normal_training_images_only(tmp_path):
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("anomaly").prepare(_args(path))
    assert np.allclose(d["Xtr"].numpy().mean((0, 2, 3)), 0.0, atol=1e-4)


def test_the_router_needs_the_anomaly_array(tmp_path):
    path, _ = _file(tmp_path)
    assert plugins.route(str(path)).name == "anomaly"
    plain, _ = _file(tmp_path, anomaly=False, name="plain.npz")
    assert plugins.route(str(plain)).name == "image_reconstruction"


def test_a_file_without_anomalies_or_without_normals_is_refused(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8, 8)).astype(np.float32)
    for name, lab in (("none", np.zeros(40, int)), ("all", np.ones(40, int))):
        np.savez(tmp_path / f"{name}.npz", X=X, anomaly=lab)
        with pytest.raises(SystemExit, match="both normal and anomalous"):
            plugins.get_plugin("anomaly").prepare(_args(tmp_path / f"{name}.npz"))
    np.savez(tmp_path / "bad.npz", X=X, anomaly=np.arange(40))
    with pytest.raises(SystemExit, match="0/1"):
        plugins.get_plugin("anomaly").prepare(_args(tmp_path / "bad.npz"))


def test_metrics_are_auroc_and_average_precision_of_the_scores():
    y = np.array([0, 0, 0, 1, 1])
    perfect = core.compute_metrics(y, np.array([0.1, 0.2, 0.3, 0.8, 0.9]), "anomaly", "auroc")
    assert perfect["auroc"] == 1.0 and perfect["average_precision"] == 1.0
    assert perfect["score"] == 1.0
    worst = core.compute_metrics(y, np.array([0.9, 0.8, 0.7, 0.2, 0.1]), "anomaly", "auroc")
    assert worst["auroc"] == 0.0
    tied = core.compute_metrics(y, np.ones(5), "anomaly", "auroc")
    assert tied["auroc"] == 0.5  # equal scores carry no information


def test_a_trained_autoencoder_scores_anomalies_above_normals(tmp_path):
    path, _ = _file(tmp_path)
    plugin = plugins.get_plugin("anomaly")
    d = plugin.prepare(_args(path))
    cfg = plugin.generate(plugin.profile(d), 1, 0)[0]
    model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
    tr = core.Trainer(model, d, lr=3e-3, wd=1e-4, batch=32, seed=0)
    tr.fit(25)
    m = tr.evaluate("va")
    assert m["auroc"] > 0.8, m
    meta = {"task": "anomaly", "preprocess": d["preprocess"]}
    scores = inference.predict(model, meta, d["Xte"])
    assert scores.shape == (len(d["Xte"]),) and (scores >= 0).all()


def test_references_are_isolation_forest_and_pca_fit_on_normals(tmp_path):
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("anomaly").prepare(_args(path))
    rows = plugins.get_plugin("anomaly").reference(d)
    assert {r["name"] for r in rows} == {"isolation_forest", "pca_residual"}
    assert all(0.0 <= r["va"]["auroc"] <= 1.0 for r in rows)


def test_the_proxy_loss_of_anomaly_is_reconstruction_mse():
    from dlnet import proxies

    x = torch.ones(2, 1, 4, 4)
    assert float(proxies._loss(torch.zeros_like(x), x, "anomaly")) == 1.0
    assert isinstance(core.loss_for("anomaly"), torch.nn.MSELoss)


def test_split_keeps_each_class_in_every_evaluation_split():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 1, 4, 4)).astype(np.float32)
    lab = np.array([1] * 12 + [0] * 48)
    d = array_data.build_anomaly(X.transpose(0, 2, 3, 1), lab, seed=3)
    assert set(np.unique(d["y_raw"]["va"])) == {0, 1} and set(np.unique(d["y_raw"]["te"])) == {0, 1}


def test_non_finite_images_are_refused():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(40, 8, 8)).astype(np.float32)
    X[0, 0, 0] = np.nan
    with pytest.raises(SystemExit, match="NaN"):
        array_data.build_anomaly(X, np.array([1] * 10 + [0] * 30))


def test_three_of_each_class_are_enough_for_both_classes_in_every_split():
    """The guard `3 of each` is what makes the stratified split safe: no extra emptiness check."""
    X = np.random.default_rng(0).normal(size=(6, 8, 8)).astype(np.float32)
    for seed in range(20):
        d = array_data.build_anomaly(X, np.array([1, 1, 1, 0, 0, 0]), seed=seed)
        assert len(d["Xtr"]) >= 1 and d["warnings"]
        for sp in ("va", "te"):
            assert set(np.unique(d["y_raw"][sp])) == {0, 1}


def test_a_broken_npz_is_not_claimed_by_the_anomaly_plugin(tmp_path):
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    assert plugins.get_plugin("anomaly").detect(str(bad)) == 0.0
    assert plugins.get_plugin("anomaly").detect(str(tmp_path / "x.csv")) == 0.0
