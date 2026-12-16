"""Several targets per sample: multi-output regression (and, next, multi-label) on tabular, image and series data."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pd = pytest.importorskip("pandas")

from dlnet import array_data, cli, core, plugins, reference


def _args(path, plugin, **extra):
    argv = ["design", "--data", str(path), "--plugin", plugin]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return cli.build_parser().parse_args(argv)


@pytest.fixture
def two_targets_csv(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(150, 4))
    df = pd.DataFrame(X, columns=list("abcd"))
    df["y1"] = X[:, 0] + X[:, 1]
    df["y2"] = 10 * X[:, 2]
    df.to_csv(tmp_path / "t.csv", index=False)
    return tmp_path / "t.csv"


def test_csv_with_two_target_columns_is_a_multi_output_regression(two_targets_csv):
    d = plugins.get_plugin("tabular").prepare(_args(two_targets_csv, "tabular", target="y1,y2"))
    assert d["task"] == "regression" and d["out_dim"] == 2 and d["in_dim"] == 4
    assert d["y_raw"]["tr"].shape[1] == 2 and d["ytr"].shape[1] == 2
    assert d["preprocess"]["columns"] == list("abcd")  # neither target leaks into the features


def test_predict_features_drop_every_target_column(two_targets_csv):
    X = core.load_features(str(two_targets_csv), list("abcd"), "y1,y2")
    assert X.shape == (150, 4)


def test_a_missing_target_column_is_named(two_targets_csv):
    with pytest.raises(SystemExit, match="y3"):
        core.load_csv(str(two_targets_csv), "y1,y3")


def test_r2_of_several_outputs_is_the_mean_of_each_output_not_a_pooled_value():
    rng = np.random.default_rng(1)
    y = np.stack([rng.normal(size=200), 100 + rng.normal(size=200)], 1)  # very different levels
    pred = y + np.stack([rng.normal(size=200), 0.0 * y[:, 0]], 1)  # output 1 wrong, output 2 exact
    m = core.compute_metrics(y, pred, "regression", "neg_rmse")
    assert m["r2"] == pytest.approx((np.mean([1 - 1.0, 1.0])), abs=0.2)  # about 0.5, not 0.99999
    assert m["r2"] < 0.7


@pytest.mark.parametrize("kind", ["image", "timeseries"])
def test_array_targets_of_two_columns_give_two_outputs(tmp_path, kind):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8, 8) if kind == "image" else (60, 16, 2)).astype(np.float32)
    y = rng.normal(size=(60, 2)).astype(np.float32)
    np.savez(tmp_path / "a.npz", X=X, y=y)
    name = "image_classification" if kind == "image" else "timeseries"
    d = plugins.get_plugin(name).prepare(_args(tmp_path / "a.npz", name))
    assert d["task"] == "regression" and d["out_dim"] == 2 and d["ytr"].dim() == 2


def test_a_single_column_target_matrix_is_the_same_as_a_vector(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8, 8)).astype(np.float32)
    y = rng.normal(size=60).astype(np.float32)
    np.savez(tmp_path / "v.npz", X=X, y=y)
    np.savez(tmp_path / "m.npz", X=X, y=y[:, None])
    a = array_data.load(str(tmp_path / "v.npz"))[1]
    b = array_data.load(str(tmp_path / "m.npz"))[1]
    assert a.shape == b.shape == (60,)


def test_reference_skips_the_model_that_cannot_predict_several_outputs(two_targets_csv):
    d = plugins.get_plugin("tabular").prepare(_args(two_targets_csv, "tabular", target="y1,y2"))
    names = {r["name"] for r in reference.run_reference(d)}
    assert names == {"ridge", "random_forest"}


def test_generated_tabular_candidates_have_one_output_per_target(two_targets_csv):
    plugin = plugins.get_plugin("tabular")
    d = plugin.prepare(_args(two_targets_csv, "tabular", target="y1,y2"))
    prof = plugin.profile(d)
    assert prof["out_dim"] == 2
    cfg = plugin.generate(prof, 1, 0)[0]
    model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
    assert model(d["Xtr"][:3]).shape[-1] == 2 and cfg["out_dim"] == 2


# ------------------------------------------------------------------------------ multi-label


@pytest.fixture
def labels_csv(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 4))
    df = pd.DataFrame(X, columns=list("abcd"))
    df["l1"] = (X[:, 0] > 0).astype(int)
    df["l2"] = (X[:, 1] > 0.3).astype(int)
    df["l3"] = ((X[:, 2] + X[:, 3]) > 0).astype(int)
    df.to_csv(tmp_path / "m.csv", index=False)
    return tmp_path / "m.csv"


def test_several_binary_columns_are_a_multilabel_task(labels_csv):
    d = plugins.get_plugin("tabular").prepare(_args(labels_csv, "tabular", target="l1,l2,l3"))
    assert d["task"] == "multilabel" and d["out_dim"] == 3 and d["primary"] == "f1_macro"
    assert d["ytr"].dtype == torch.float32 and d["ytr"].shape[1] == 3
    assert set(np.unique(d["y_raw"]["tr"])) == {0, 1}


def test_multilabel_can_be_asked_for_by_name(labels_csv):
    args = _args(labels_csv, "tabular", target="l1,l2", task="multilabel")
    assert plugins.get_plugin("tabular").prepare(args)["task"] == "multilabel"


def test_multilabel_metrics_score_each_label_and_the_exact_match():
    y = np.array([[1, 0], [0, 1], [1, 1], [0, 0]])
    p = np.array([[1, 0], [0, 1], [1, 0], [0, 0]])
    m = core.compute_metrics(y, p, "multilabel", "f1_macro")
    assert m["subset_accuracy"] == 0.75 and m["hamming_accuracy"] == 0.875
    assert m["f1_macro"] == pytest.approx((1.0 + 2 / 3) / 2) and m["score"] == m["f1_macro"]
    assert core.compute_metrics(y, 1 - y, "multilabel", "f1_macro")["f1_macro"] == 0.0


def test_the_loss_of_multilabel_is_binary_cross_entropy_with_logits():
    assert isinstance(core.loss_for("multilabel"), torch.nn.BCEWithLogitsLoss)


def test_a_multilabel_model_trains_and_predicts_indicator_rows(labels_csv):
    plugin = plugins.get_plugin("tabular")
    d = plugin.prepare(_args(labels_csv, "tabular", target="l1,l2,l3"))
    cfg = plugin.generate(plugin.profile(d), 1, 0)[0]
    model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
    tr = core.Trainer(model, d, lr=3e-3, wd=1e-4, batch=64, seed=0)
    tr.fit(30)
    m = tr.evaluate("va")
    assert m["f1_macro"] > 0.7, m
    from dlnet import inference

    out = inference.predict(model, {"task": "multilabel", "classes": d["classes"]}, d["Xte"])
    assert out.shape == (len(d["Xte"]), 3) and set(np.unique(out)) <= {0, 1}


def test_reference_models_fit_every_label(labels_csv):
    d = plugins.get_plugin("tabular").prepare(_args(labels_csv, "tabular", target="l1,l2,l3"))
    rows = reference.run_reference(d)
    assert {r["name"] for r in rows} == {"logistic_regression", "random_forest"}
    assert all("f1_macro" in r["va"] for r in rows)


def test_array_targets_of_binary_columns_are_multilabel(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8, 8)).astype(np.float32)
    y = (rng.random((60, 3)) > 0.5).astype(np.int64)
    np.savez(tmp_path / "a.npz", X=X, y=y)
    d = plugins.get_plugin("image_classification").prepare(
        _args(tmp_path / "a.npz", "image_classification")
    )
    assert d["task"] == "multilabel" and d["out_dim"] == 3 and d["ytr"].dtype == torch.float32


def test_the_multilabel_proxy_loss_is_binary_cross_entropy():
    from dlnet import proxies

    out, y = torch.zeros(4, 3), torch.ones(4, 3)
    assert float(proxies._loss(out, y, "multilabel")) == pytest.approx(float(np.log(2)))


# --------------------------------------------------------------------------- image regression


def test_images_with_a_real_valued_target_are_a_regression_scored_by_rmse(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 8, 8)).astype(np.float32)
    y = (X.mean((1, 2)) * 4).astype(np.float32)
    np.savez(tmp_path / "r.npz", X=X, y=y)
    plugin = plugins.get_plugin("image_classification")
    d = plugin.prepare(_args(tmp_path / "r.npz", "image_classification"))
    assert d["task"] == "regression" and d["out_dim"] == 1 and d["primary"] == "neg_rmse"
    assert d["ytr"].dtype == torch.float32 and d["ytr"].dim() == 1
    cfg = plugin.generate(plugin.profile(d), 1, 0)[0]
    model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
    tr = core.Trainer(model, d, lr=3e-3, wd=1e-4, batch=32, seed=0)
    tr.fit(25)
    m = tr.evaluate("va")
    assert m["r2"] > 0.3 and "rmse" in m, m  # learns something: the mean intensity


def test_image_regression_references_are_regressors_and_noise_is_relative(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8, 8)).astype(np.float32)
    np.savez(tmp_path / "r.npz", X=X, y=X.mean((1, 2)))
    d = plugins.get_plugin("image_classification").prepare(
        _args(tmp_path / "r.npz", "image_classification")
    )
    assert {r["name"] for r in reference.run_reference(d)} == {
        "ridge", "random_forest", "hist_gradient_boosting"
    }  # fmt: skip


def test_whole_number_image_targets_can_be_forced_to_regression(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(60, 8, 8)).astype(np.float32)
    np.savez(tmp_path / "c.npz", X=X, y=rng.integers(0, 4, 60))  # counts, not classes
    plugin = plugins.get_plugin("image_classification")
    assert plugin.prepare(_args(tmp_path / "c.npz", "image_classification"))["task"] == (
        "classification"
    )
    d = plugin.prepare(_args(tmp_path / "c.npz", "image_classification", task="regression"))
    assert d["task"] == "regression" and d["out_dim"] == 1
