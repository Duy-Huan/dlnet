"""Audio plugin: waveform windows split by RECORDING, so windows of one recording never straddle splits."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import array_data, cli, plugins


def _file(tmp_path, n_rec=12, per=8, t=64, recording=True, name="a.npz"):
    rng = np.random.default_rng(0)
    rec = np.repeat(np.arange(n_rec), per)
    y = (rec % 2).astype(int)
    tt = np.arange(t)[None, :]
    wave = np.sin(np.where(y, 0.9, 0.3)[:, None] * tt + rng.uniform(0, 6.28, (len(y), 1)))
    wave = (wave + rng.normal(scale=0.3, size=wave.shape)).astype(np.float32)
    arrays = {"wave": wave, "y": y, "sr": np.array(8000)}
    if recording:
        arrays["recording"] = rec
    np.savez(tmp_path / name, **arrays)
    return tmp_path / name, rec


def _args(path, **extra):
    argv = ["design", "--data", str(path), "--plugin", "audio"]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return cli.build_parser().parse_args(argv)


def test_load_groups_reads_the_recording_array_or_none(tmp_path):
    path, rec = _file(tmp_path)
    assert np.array_equal(array_data.load_groups(str(path), "recording"), rec)
    assert array_data.load_groups(str(path), None) is None
    with pytest.raises(SystemExit, match="nope"):
        array_data.load_groups(str(path), "nope")


def test_every_recording_stays_whole_in_one_split(tmp_path):
    path, rec = _file(tmp_path)
    d = plugins.get_plugin("audio").prepare(_args(path))
    where = {}
    for part in ("tr", "va", "te"):
        for g in np.unique(d["groups"][part]):
            assert g not in where, f"recording {g} is in {where[g]} and {part}"
            where[g] = part
    assert sorted(where) == sorted(set(rec)) and set(where.values()) == {"tr", "va", "te"}
    n = sum(len(d["y" + k]) for k in ("tr", "va", "te"))
    assert n == len(rec)
    assert d["kind"] == "audio" and d["shape"] == [1, 64] and d["in_dim"] == 1


def test_rebuilding_with_build_any_gives_the_same_split_as_prepare(tmp_path):
    """The exported train.py rebuilds the data from the file and the config only."""
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("audio").prepare(_args(path))
    X, y = array_data.load(str(path), "wave", "y")
    g = array_data.load_groups(str(path), "recording")
    again = array_data.build_any(X, y, "audio", d["task"], seed=0, groups=g)
    assert torch.equal(again["Xtr"], d["Xtr"]) and torch.equal(again["yte"], d["yte"])


def test_without_a_recording_array_each_window_is_its_own_recording_and_it_says_so(tmp_path):
    path, _ = _file(tmp_path, recording=False)
    d = plugins.get_plugin("audio").prepare(_args(path))
    assert any("recording" in w and "own recording" in w for w in d["warnings"])


def test_fewer_than_three_recordings_cannot_be_split(tmp_path):
    path, _ = _file(tmp_path, n_rec=2)
    with pytest.raises(SystemExit, match="at least 3 recordings"):
        plugins.get_plugin("audio").prepare(_args(path))


def test_router_tells_audio_from_a_plain_time_series_file(tmp_path):
    path, _ = _file(tmp_path)
    w = np.load(path)
    np.savez(tmp_path / "ts.npz", X=w["wave"][:, :, None], y=w["y"])
    assert plugins.route(str(path)).name == "audio"
    assert plugins.route(str(tmp_path / "ts.npz")).name == "timeseries"
    assert (
        plugins.get_plugin("audio").data_config(plugins.get_plugin("audio").prepare(_args(path)))[
            "group_key"
        ]
        == "recording"
    )


def test_an_explicit_group_key_that_is_missing_is_an_error_and_a_custom_one_works(tmp_path):
    path, rec = _file(tmp_path)
    with pytest.raises(SystemExit, match="clip"):
        plugins.get_plugin("audio").prepare(_args(path, group_key="clip"))
    w = dict(np.load(path))
    np.savez(
        tmp_path / "b.npz", **{**{k: v for k, v in w.items() if k != "recording"}, "clip": rec}
    )
    d = plugins.get_plugin("audio").prepare(_args(tmp_path / "b.npz", group_key="clip"))
    assert d["keys"]["group_key"] == "clip" and "warnings" in d and not d["warnings"]
    assert plugins.get_plugin("audio").profile(d)["n_recordings"] == 12
