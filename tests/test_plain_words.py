"""Tasks, metrics and samples in plain words (dlnet/plain_words.py, dlnet/understood.py): complete, and true
for the sample data of every plugin."""

from __future__ import annotations

import pytest

from dlnet import cli, objectives, plugins, samples, understood
from dlnet import plain_words as W


def test_every_task_and_every_plugin_has_its_words():
    named = {t for p in plugins._registry().values() for t in p.tasks} | {"real_pairs"}
    assert named <= set(W.TASKS), named - set(W.TASKS)
    assert set(W.SAMPLES) == set(plugins._registry())


def test_every_metric_a_run_can_be_ranked_by_has_its_words():
    assert set(objectives.BOUNDED) | {"neg_rmse", "neg_mse", "psnr"} <= set(W.METRICS)
    assert (
        W.metric("neg_new").error and W.metric("new").name == "new"
    )  # nothing breaks before it has words


def test_errors_are_positive_numbers_with_three_digits():
    assert (
        W.shown("neg_rmse", -9.7098) == "9.71" and W.metric("neg_rmse").better == "lower is better"
    )
    assert W.shown("accuracy", 0.91666) == "91.7 %" and W.shown("psnr", 29.4567) == "29.5 dB"
    assert [W.digits3(v) for v in (0, 0.012345, 104.49, 1234567.0, 3e-9, -2.5)] == [
        "0", "0.0123", "104", "1,230,000", "3e-09", "-2.5"]  # fmt: skip
    assert W.shown("neg_mse", -0.0) == "0"


def test_several():
    assert W.several(1, "picture") == "1 picture" and W.several(2000, "row") == "2,000 rows"
    assert W.several(3, "series") == "3 series" and W.several(2, "entry") == "2 entries"


def looked_at(name, tmp_path, *more):
    s = samples.make(name, tmp_path)
    argv = ["design", "--data", str(s.path), *(["--target", s.target] if s.target else []), *more]
    args = cli.build_parser().parse_args(argv)
    p = plugins.route(str(s.path))
    data = p.prepare(args)
    return understood.facts(p, data, p.profile(data), s.target, 6), data


EXPECTED = {
    "tabular": ("240 rows (6 columns to learn from)", "predict `y`, one of 2 classes: 0", "50 rows, drawn at random"),
    "image_classification": ("160 pictures (12 x 12 pixels, grey)", "predict one of 2 classes", "34 whole pictures"),
    "image_segmentation": ("60 pictures", "give every pixel one of 2 classes: 0, 1", "12 whole pictures"),
    "image_reconstruction": ("120 pictures", "short code", "24 whole pictures"),
    "image_restoration": ("12 pictures (32 x 32 pixels, grey)", "clean ones of the same name", "2 whole pictures"),
    "hsi": ("2,304 labelled pixels (30 bands)", "one of 4 classes: 1, 2, 3, 4", "in other places of the scene"),
    "hsi_sr": ("10 cubes (32 x 32 pixels, 8 bands)", "make a small image larger", "2 whole cubes"),
    "timeseries": ("160 series (32 values on 2 channels)", "one of 2 classes", "34 whole series"),
    "audio": ("160 samples (64 values)", "one of 2 classes", "8 whole recordings (32 samples)"),
    "volume": ("80 volumes (8 x 8 x 8 points)", "one of 2 classes", "whole subject"),
    "forecasting": ("600 time steps", "predict the next 12 time steps of the series from the last 48", "the end of the series"),
    "anomaly": ("174 samples", "tell unusual samples", "42 whole samples"),
    "text": ("160 texts", "one of 2 classes", "text"),
    "pointset": ("120 samples", "one of 2 classes", "6 whole objects (24 samples)"),
    "video": ("96 clips", "one of 2 classes", "whole video"),
    "graph": ("80 graphs", "one of 2 classes", "18 whole graphs"),
    "recsys": ("400 ratings", "one of 2 classes: 0", "80 whole ratings"),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(samples.SAMPLES))
def test_what_is_said_of_the_sample_of_every_plugin(name, tmp_path):
    f, data = looked_at(name, tmp_path)
    for key, words in zip(("data", "learns", "unseen"), EXPECTED[name], strict=True):
        assert words in f[key], (key, f[key])
    assert data["primary"] in W.METRICS and f["judged"].endswith("er is better")
    assert f["n_train"] == len(data["ytr"]) and len(understood.lines(f)) == 4


def prepared(tmp_path, plugin, arrays, *more):
    import numpy as np

    np.savez(tmp_path / "d.npz", **arrays)
    p = plugins.get_plugin(plugin)
    args = cli.build_parser().parse_args(["design", "--data", str(tmp_path / "d.npz"), *more])
    data = p.prepare(args)
    return understood.facts(p, data, p.profile(data))


def test_the_other_ways_a_split_is_made(tmp_path):
    import numpy as np

    g = np.random.default_rng(0)
    f = prepared(tmp_path, "hsi_sr", {"hr": g.random((96, 96, 8), np.float32)})
    assert "tiles of the cube" in f["unseen"] and "optimistic" in f["unseen"]
    f = prepared(tmp_path, "image_restoration", {"X": g.integers(0, 255, (2, 160, 160, 3), np.uint8)}, "--task", "denoising")  # fmt: skip
    assert f["unseen"].startswith("one region of every picture")
    f = prepared(tmp_path, "image_restoration", {"X": g.random((1, 160, 160, 8), np.float32)}, "--task", "denoising")  # fmt: skip
    assert f["data"] == "1 cube (160 x 160 pixels, 8 bands)"
    X = g.normal(size=(120, 40, 1)).astype(np.float32)
    f = prepared(tmp_path, "timeseries", {"X": X, "y": g.normal(size=120), "patient": np.arange(120) // 4},
                 "--group-key", "patient")  # fmt: skip
    assert "whole patients (" in f["unseen"] and f["learns"].startswith("predict the number that belongs to every series")  # fmt: skip
    assert "the values" in f["judged"]
    f = prepared(tmp_path, "timeseries", {"X": X, "y": g.integers(0, 2, (120, 3))})
    assert f["learns"] == "say for each of 3 labels whether it applies to a series"
    f = prepared(tmp_path, "timeseries", {"X": X, "y": np.arange(120) % 12})
    assert f["learns"].endswith("6, 7, ... (4 more) (10 series each)")


def test_pixels_split_at_random_are_called_optimistic(tmp_path):
    f, _ = looked_at("hsi", tmp_path, "--split", "pixel")
    assert "optimistic" in f["unseen"]


def test_the_leaderboard_says_what_its_metric_means(tmp_path):
    from dlnet import export

    text = "\n".join(export._metric_md("neg_rmse"))
    assert "typical error" in text and "-2 is an error of 2" in text
    assert "minus" not in "\n".join(export._metric_md("accuracy"))
