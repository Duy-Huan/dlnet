"""Forecasting plugin: windows of one long series, split IN TIME ORDER with a gap, scored against persistence."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import array_data, cli, inference, plugins


def _series(t=300, c=2, seed=0):
    rng = np.random.default_rng(seed)
    tt = np.arange(t)[:, None]
    return (np.sin(0.3 * tt + np.arange(c)[None, :]) + 0.1 * rng.normal(size=(t, c))).astype(
        np.float32
    )


def _args(path, lookback=16, horizon=4):
    return cli.build_parser().parse_args(
        ["design", "--data", str(path), "--plugin", "forecasting", "--lookback", str(lookback),
         "--horizon", str(horizon)]
    )  # fmt: skip


def test_windows_are_the_lookback_and_the_next_horizon_of_the_series():
    s = np.arange(60, dtype=np.float32)[:, None] * np.array([[1.0, -2.0]], np.float32)
    d = array_data.build_forecast(s, lookback=5, horizon=3)
    lo = d["info"]["segments"]["tr"][0]
    assert d["shape"] == [2, 5] and d["out_dim"] == 6 and d["in_dim"] == 2
    raw_first = d["y_raw"]["tr"][0].reshape(3, 2)  # the 3 steps after the first window
    assert np.allclose(raw_first, s[lo + 5 : lo + 8])
    x0 = d["Xtr"][0].numpy().T * d["preprocess"]["std"] + d["preprocess"]["mean"]
    assert np.allclose(x0, s[lo : lo + 5], atol=1e-4)


def test_split_is_in_time_order_with_a_gap_and_no_sample_is_shared():
    d = array_data.build_forecast(_series(), lookback=16, horizon=4)
    seg = d["info"]["segments"]
    assert seg["tr"][1] + 4 <= seg["va"][0] and seg["va"][1] + 4 <= seg["te"][0]  # gap = horizon
    assert seg["tr"][0] == 0 and seg["te"][1] == 300
    assert d["task"] == "regression" and d["primary"] == "neg_rmse" and d["kind"] == "forecast"
    for k in ("tr", "va", "te"):
        assert len(d["X" + k]) == len(d["y" + k]) > 0


def test_statistics_come_from_the_training_segment_only():
    s = _series()
    s[200:] += 50.0  # a level shift in the validation / test period must not move the scaling
    d = array_data.build_forecast(s, lookback=16, horizon=4)
    hi = d["info"]["segments"]["tr"][1]
    assert np.allclose(d["preprocess"]["mean"], s[:hi].mean(0), atol=1e-5)
    assert float(d["Xte"].mean()) > 5  # the shifted test period stands out instead of being hidden


def test_a_series_too_short_for_three_segments_is_refused():
    with pytest.raises(SystemExit, match="too short"):
        array_data.build_forecast(_series(40), lookback=16, horizon=4)


def test_persistence_is_in_the_reference_and_exact_on_a_constant_series(tmp_path):
    s = np.full((300, 2), 3.0, np.float32)
    np.savez(tmp_path / "c.npz", series=s)
    plugin = plugins.get_plugin("forecasting")
    d = plugin.prepare(_args(tmp_path / "c.npz"))
    ref = {r["name"]: r for r in plugin.reference(d)}
    assert {"persistence", "ridge", "random_forest"} <= set(ref)
    assert ref["persistence"]["te"]["rmse"] == pytest.approx(0.0, abs=1e-5)


def test_router_and_data_config_and_predict_input_is_the_last_window(tmp_path):
    s = _series()
    np.savez(tmp_path / "f.npz", series=s)
    assert plugins.route(str(tmp_path / "f.npz")).name == "forecasting"
    plugin = plugins.get_plugin("forecasting")
    d = plugin.prepare(_args(tmp_path / "f.npz"))
    assert plugin.data_config(d)["lookback"] == 16 and plugin.data_config(d)["horizon"] == 4
    meta = {"preprocess": d["preprocess"]}
    x = inference.prepare_input(meta, {"data": {"x_key": "series"}}, str(tmp_path / "f.npz"))
    assert x.shape == (1, 2, 16)
    back = x[0].numpy().T * d["preprocess"]["std"] + d["preprocess"]["mean"]
    assert np.allclose(back, s[-16:], atol=1e-4)  # the forecast starts after the newest sample


def test_a_one_dimensional_series_is_one_channel(tmp_path):
    np.savez(tmp_path / "one.npz", series=_series()[:, 0])
    d = plugins.get_plugin("forecasting").prepare(_args(tmp_path / "one.npz"))
    assert d["shape"] == [1, 16] and d["out_dim"] == 4


def test_a_non_finite_series_is_refused():
    s = _series().copy()
    s[3, 0] = np.nan
    with pytest.raises(SystemExit, match="finite"):
        array_data.build_forecast(s, 16, 4, 0)


def test_predict_input_shorter_than_the_lookback_is_refused(tmp_path):
    d = plugins.get_plugin("forecasting").prepare(_args(_write(tmp_path)))
    np.savez(tmp_path / "short.npz", series=_series()[:5])
    with pytest.raises(SystemExit, match="looks back"):
        inference.prepare_input(
            {"preprocess": d["preprocess"]},
            {"data": {"x_key": "series"}},
            str(tmp_path / "short.npz"),
        )


def test_a_broken_npz_is_not_claimed_and_repeated_options_are_tolerated(tmp_path):
    import argparse

    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not a zip")
    plugin = plugins.get_plugin("forecasting")
    assert plugin.detect(str(bad)) == 0.0
    parser = argparse.ArgumentParser()
    parser.add_argument("--lookback", type=int)
    plugin.add_arguments(parser)  # --lookback already exists: skipped, not an error
    assert parser.parse_args(["--horizon", "3"]).horizon == 3


def _write(tmp_path):
    np.savez(tmp_path / "f.npz", series=_series())
    return tmp_path / "f.npz"
