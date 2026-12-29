"""Failing tests of the bug hunt on DLNet 2.19.1, area data loading / splits / plugins (o2-data).

Every test is red on v2.19.1 because of the bug its docstring names (see o2-data.md)."""

from __future__ import annotations

import json
import sys
import warnings

import numpy as np
import pytest
import torch

from dlnet import array_data, core, hsi_data, hsi_sr_data, inference, plugins, problem_spec, zoo
from dlnet.cli import build_parser
from dlnet.cli_util import CliError
from dlnet.design_run import _build_folds, prepare_data
from dlnet.search import sampling_noise

REFUSED = (CliError, SystemExit)  # a message for the user, not a traceback


@pytest.fixture
def rng():
    return np.random.default_rng(0)


def _args(path, *argv):
    return build_parser().parse_args(["design", "--data", str(path), *argv])


def _load(path, *argv, plugin="auto"):
    """The data as `dlnet design` loads it."""
    args = _args(path, *argv)
    p = plugins.route(str(path)) if plugin == "auto" else plugins.get_plugin(plugin)
    return p, prepare_data(p, args)


def _npz(tmp_path, **arrays):
    path = tmp_path / "data.npz"
    np.savez(path, **arrays)
    return path


def test_o2_data_01_forecast_scales_every_channel_target(rng):
    """Was: one mean and std for the targets of all channels, so a pressure near 100000 next to a
    temperature left both targets of the network constant."""
    t = np.arange(1200)
    wave = [5 * np.sin(t / 4) + rng.normal(size=1200), 5 * np.cos(t / 4) + rng.normal(size=1200)]
    d = array_data.build_forecast(np.stack([wave[0], wave[1] + 1e5], 1), 24, 6)
    assert d["ytr"].std(0).min() > 0.5  # 7e-05 on 2.19.1; the inputs have a std of 1


def test_o2_data_02_points_keep_their_shape_in_map_coordinates(rng):
    """Was: points were cast to float32 before they were centred and averaged in float32."""
    pts = rng.uniform(-5, 5, (200, 128, 3))
    y = np.arange(200) % 2
    near = array_data.build_points(pts, y, "classification")
    far = array_data.build_points(pts + [500_000, 4_600_000, 100], y, "classification")
    assert np.allclose(far["preprocess"]["std"], near["preprocess"]["std"], rtol=0.05)
    assert torch.allclose(far["Xtr"], near["Xtr"], atol=0.05)


def test_o2_data_03_group_key_is_never_ignored(tmp_path, rng):
    """Was: `--group-key patient` on images was accepted and ignored: patients straddle the split."""
    who = np.repeat(np.arange(30), 4)
    X = rng.normal(size=(120, 8, 8))
    X[:, 0, 0] = who  # one pixel carries the patient, to read the split back
    path = _npz(tmp_path, X=X, y=who % 2, patient=who)
    try:
        _, d = _load(path, "--group-key", "patient")
    except REFUSED:
        return  # refusing the option is as good as honouring it
    seen = {k: {round(float(v), 4) for v in d["X" + k][:, 0, 0, 0]} for k in ("tr", "te")}
    assert not seen["tr"] & seen["te"]


def test_o2_data_04_gauss_degradation_stays_registered():
    """Was: for an even scale the kept pixel lies half a pixel off the centre of its block, so every
    interpolation reference is compared with a shifted image."""
    ramp = torch.arange(72.0).expand(1, 1, 72, 72).contiguous()
    for mode in ("bicubic", "gauss"):
        for scale in (2, 3, 4):
            up = hsi_sr_data.upsample(hsi_sr_data.degrade(ramp, scale, mode), scale, "bicubic")
            shift = (up - ramp)[..., 20:-20, 20:-20].mean().item()
            assert abs(shift) < 0.05, f"{mode} x{scale}: shifted by {shift:.2f} pixels"


def test_o2_data_05_graph_file_without_adjacency_is_refused(tmp_path, rng):
    """Was: without an array `A` the last N node features were taken for the adjacency matrix."""
    y = np.arange(60) % 2
    path = _npz(tmp_path, X=rng.normal(size=(60, 6, 16)), adj=np.ones((60, 6, 6)), y=y)
    with pytest.raises(REFUSED):
        _load(path, plugin="graph")


def test_o2_data_06_y_key_is_not_dropped_by_the_router(tmp_path, rng):
    """Was: `--y-key labels` on a file with X and labels trained an autoencoder without the labels."""
    path = _npz(tmp_path, X=rng.normal(size=(60, 8, 8)), labels=np.arange(60) % 2)
    args = _args(path, "--y-key", "labels")
    try:
        d = prepare_data(plugins.route(args.data), args)
    except REFUSED:
        return
    assert d["task"] == "classification"


@pytest.mark.parametrize(
    ("name", "key", "group", "shape"),
    [("audio", "wave", "recording", (60, 1, 400)), ("pointset", "points", "object", (60, 3, 256))],
)
def test_o2_data_07_channels_first_note_for_every_kind(tmp_path, rng, name, key, group, shape):
    """Was: the question of BUG-093 never came for audio (N, C, T) and point sets (N, D, P)."""
    path = _npz(
        tmp_path, **{key: rng.normal(size=shape), "y": np.arange(60) % 2, group: np.arange(60)}
    )
    _, d = _load(path)
    assert any("transpose" in w for w in d.get("warnings", []))


def test_o2_data_08_statistics_of_a_long_series_are_exact(rng):
    """Was: the mean of a float32 (T, C) array is a running float32 sum: std 104 instead of 100 at
    200000 rows, 391 at a million (the same in core.prepare for tables)."""
    s = 101_325 + 100 * rng.normal(size=(400_000, 2))
    mean, std = s[:240_000].mean(0), s[:240_000].std(0)
    pre = array_data.build_forecast(s, 4, 2)["preprocess"]
    assert np.allclose(pre["std"], std, rtol=0.01)
    assert (np.abs(pre["mean"] - mean) < 0.02 * std).all()


def test_o2_data_09_metric_does_not_depend_on_the_class_code(rng):
    """Was: a class that is not in training counted only when its code was not the last one."""
    X = rng.normal(size=(100, 8, 8))
    last, middle = np.repeat([0, 1, 2], [60, 39, 1]), np.repeat([0, 2, 1], [60, 39, 1])
    primary = [array_data.build(X, y, "image", "classification")["primary"] for y in (last, middle)]
    assert primary[0] == primary[1]


def test_o2_data_10_byte_string_labels_can_be_saved(tmp_path, rng):
    """Was: the exported train.py trained, then died in json.dumps and left no preprocess.json."""
    y = np.array([b"cat", b"dog"])[np.arange(60) % 2]
    _, d = _load(_npz(tmp_path, X=rng.normal(size=(60, 8, 8)), y=y))
    core.save_artifacts(torch.nn.Linear(1, 1), d, tmp_path)
    assert json.loads((tmp_path / "preprocess.json").read_text())["classes"] == ["cat", "dog"]


def test_o2_data_11_text_model_runs_on_every_cv_split(tmp_path):
    """Was: every split has its own vocabulary size, and the network of the first one was run on the
    others: IndexError, the run counts as failed."""
    rng, n = np.random.default_rng(0), 120
    y = np.arange(n) % 2
    text = [" ".join(rng.choice(list("abcdefghij" if v else "klmnopqrst"), 5)) for v in y]
    text = [s + (chr(200 + i) if i % 3 == 0 else "") for i, s in enumerate(text)]
    path = _npz(tmp_path, text=np.array(text), y=y, document=np.arange(n) // 2)
    for seed in range(6):
        argv = ("--max-len", "16", "--seed", str(seed), "--cv-splits", "3")
        p, d = _load(path, *argv)
        folds, _ = _build_folds(p, _args(path, *argv), d, 3)
        cfg = p.generate(p.profile(d), 1, 0)[0]
        for f in folds:
            zoo.build_model(cfg, d["in_dim"], d["out_dim"])(f["Xtr"])


def test_o2_data_12_hsi_package_remembers_the_cube(tmp_path, rng, monkeypatch):
    """Was: config.yaml of an hsi package has no cube_key, and predict.py has no option for it."""
    monkeypatch.setitem(sys.modules, "hsi_data", hsi_data)  # it sits next to inference.py there
    gt = 1 + (np.add.outer(np.arange(24), np.arange(24)) // 4) % 3
    cube = rng.normal(size=(24, 24, 6)) + gt[..., None]
    path = _npz(tmp_path, cube=cube, raw=2 * cube, gt=gt)
    p, d = _load(path, "--cube-key", "raw", "--patch", "1")
    meta = json.loads(json.dumps(core._plain({"preprocess": d["preprocess"]})))
    store = inference.prepare_input(meta, {"data": p.data_config(d)}, str(path))
    assert len(store) == gt.size


@pytest.mark.parametrize("case", ["nan", "short_classification", "short_regression"])
def test_o2_data_13_bad_group_ids_are_refused(tmp_path, rng, case):
    """Was: NaN ids or a list of another length gave an IndexError traceback; in a regression the
    samples without an id were left out without a word."""
    n = 120
    y = rng.normal(size=n) if "regression" in case else np.arange(n) // 4 % 2
    who = np.arange(n) // 4 * 1.0
    who = np.where(who == 0, np.nan, who) if case == "nan" else who[:60]
    path = _npz(tmp_path, wave=rng.normal(size=(n, 64)), y=y, recording=who)
    with pytest.raises(REFUSED):
        _load(path)


def test_o2_data_14_complex_input_is_not_halved(tmp_path, rng):
    """Was: the imaginary part of complex signals (IQ, MRI) was thrown away."""
    X = rng.normal(size=(60, 32)) + 1j * rng.normal(size=(60, 32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            _, d = _load(_npz(tmp_path, X=X, y=np.arange(60) % 2), plugin="timeseries")
        except REFUSED:
            return
    assert d["in_dim"] == 2  # real and imaginary part


@pytest.mark.parametrize(
    ("task", "columns"), [("classification", 2), ("multilabel", 1), ("fusion", 1)]
)
def test_o2_data_15_task_that_does_not_fit_y_is_a_message(tmp_path, rng, task, columns):
    """Was: `--task` with a target of another shape ended in an IndexError or TypeError traceback."""
    y = np.arange(60) % 2
    path = _npz(tmp_path, X=rng.normal(size=(60, 8, 8)), y=np.eye(2)[y] if columns == 2 else y)
    with pytest.raises(REFUSED):
        _load(path, "--task", task)


@pytest.mark.parametrize(
    "argv",
    [("--frac", "0.6"), ("--split", "block", "--block-size", "0"), ("--pca", "-5"),
     ("--lookback", "0"), ("--horizon", "0")],
    ids=lambda a: "".join(a),
)  # fmt: skip
def test_o2_data_16_impossible_option_values_are_refused(tmp_path, rng, argv):
    """Was: a traceback (--frac, --block-size), or another value used in silence (--pca -5 = one
    component, --lookback 0 = 48, --horizon 0 = 12)."""
    if argv[0] in ("--lookback", "--horizon"):
        path = _npz(tmp_path, series=rng.normal(size=1500))
    else:
        gt = 1 + (np.add.outer(np.arange(48), np.arange(48)) // 6) % 4
        path = _npz(tmp_path, cube=rng.normal(size=(48, 48, 12)) + gt[..., None], gt=gt)
        argv = (*argv, "--patch", "5")
    with pytest.raises(REFUSED):
        _load(path, *argv)


@pytest.mark.parametrize(
    ("mask", "says"),
    [(np.ones((60, 8, 8), int), "class"), (-np.ones((60, 8, 8), int), "label"),
     (np.zeros((60, 8, 8, 1), int), r"\(N, H, W\)")],
    ids=["one_class", "all_ignored", "trailing_axis"],
)  # fmt: skip
def test_o2_data_17_unusable_masks_get_a_true_message(tmp_path, rng, mask, says):
    """Was: a scikit-learn traceback, `zero-size array to reduction operation`, and "must have one row
    per sample" for masks that have one."""
    path = _npz(tmp_path, X=rng.normal(size=(60, 8, 8, 1)), y=mask)
    with pytest.raises(REFUSED, match=says):
        _load(path)


@pytest.mark.parametrize("metric", ["f1_macro", "auroc"])
def test_o2_data_18_problem_spec_uses_the_noise_formula_of_the_ranking(metric):
    """Was: BUG-109 gave the ranking a formula for these metrics; the profile still says there is none."""
    want = round(sampling_noise(0.5, metric, 50), 5)
    assert problem_spec._noise(metric, 50)["val_sampling_noise"] == want


def test_o2_data_19_guessed_task_is_questioned_for_every_kind(tmp_path, rng):
    """Was: 25 species codes were fitted as a regression, with the warning only for images and series."""
    y = 10 * (np.arange(100) % 25) + 1
    path = _npz(tmp_path, wave=rng.normal(size=(100, 64)), y=y, recording=np.arange(100))
    _, d = _load(path)
    assert d["task"] == "regression"
    assert any("--task classification" in w for w in d.get("warnings", []))
