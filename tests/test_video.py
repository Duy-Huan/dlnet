"""Video plugin (v2.8.0 Tier 2): clips (T frames) split by VIDEO, read as a volume over time."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import array_data, cli, core, inference, plugins


def _clips(n_vid=12, per=6, t=6, size=8, channels=False, seed=0):
    rng = np.random.default_rng(seed)
    vid = np.repeat(np.arange(n_vid), per)
    y = (vid % 2).astype(np.int64)
    shape = (len(y), t, size, size, *((2,) if channels else ()))
    clip = rng.normal(scale=0.4, size=shape).astype(np.float32)
    for i in np.flatnonzero(y):  # class 1: a patch that moves across the frames
        for f in range(t):
            clip[i, f, f : f + 3, 2:5] += 2.0
    return clip, y, vid


def _file(tmp_path, video=True, name="v.npz", **kw):
    clip, y, vid = _clips(**kw)
    arrays = {"clip": clip, "y": y}
    if video:
        arrays["video"] = vid
    np.savez(tmp_path / name, **arrays)
    return tmp_path / name, vid


def _args(path, **extra):
    argv = ["design", "--data", str(path), "--plugin", "video"]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return cli.build_parser().parse_args(argv)


def test_every_video_stays_whole_in_one_split_and_frames_become_a_depth_axis(tmp_path):
    path, vid = _file(tmp_path)
    d = plugins.get_plugin("video").prepare(_args(path))
    where = {}
    for part in ("tr", "va", "te"):
        for g in np.unique(d["groups"][part]):
            assert g not in where
            where[g] = part
    assert sorted(where) == sorted(set(vid)) and set(where.values()) == {"tr", "va", "te"}
    assert d["kind"] == "video" and d["shape"] == [1, 6, 8, 8] and d["Xtr"].dim() == 5
    assert d["preprocess"]["layout"] == "volume"  # the same (N, C, T, H, W) layout and statistics


def test_colour_clips_keep_their_channels(tmp_path):
    path, _ = _file(tmp_path, channels=True)
    d = plugins.get_plugin("video").prepare(_args(path))
    assert d["shape"] == [2, 6, 8, 8] and d["in_dim"] == 2


def test_without_a_video_array_each_clip_is_its_own_video_and_it_is_said(tmp_path):
    path, _ = _file(tmp_path, video=False)
    d = plugins.get_plugin("video").prepare(_args(path))
    assert any("video" in w and "own video" in w for w in d["warnings"])
    np.savez(tmp_path / "flat.npz", clip=np.zeros((9, 8, 8), np.float32), y=np.arange(9) % 2)
    with pytest.raises(SystemExit, match=r"\(N, D, H, W\)"):
        plugins.get_plugin("video").prepare(_args(tmp_path / "flat.npz"))


def test_the_router_tells_clips_from_volumes(tmp_path):
    path, _ = _file(tmp_path)
    assert plugins.route(str(path)).name == "video"
    vol = tmp_path / "vol.npz"
    np.savez(vol, vol=np.zeros((5, 4, 4, 4), np.float32), y=np.arange(5))
    assert plugins.get_plugin("video").detect(str(vol)) == 0.0
    assert plugins.get_plugin("volume").detect(str(path)) == 0.0
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"x")
    assert plugins.get_plugin("video").detect(str(bad)) == 0.0


def test_the_exported_rebuild_and_predict_input_match(tmp_path):
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("video").prepare(_args(path))
    X, y = array_data.load(str(path), "clip", "y")
    g = array_data.load_groups(str(path), "video")
    again = array_data.build_any(X, y, "video", d["task"], seed=0, groups=g)
    assert torch.equal(again["Xtr"], d["Xtr"])
    x = inference.prepare_input(
        {"preprocess": d["preprocess"]},
        {"data": plugins.get_plugin("video").data_config(d)},
        str(path),
    )
    assert x.shape == (72, 1, 6, 8, 8)


def test_a_3d_model_learns_the_moving_patch(tmp_path):
    path, _ = _file(tmp_path)
    plugin = plugins.get_plugin("video")
    d = plugin.prepare(_args(path))
    cfg = plugin.generate(plugin.profile(d), 1, 0)[0]
    model = plugin.build_model(cfg, d["in_dim"], d["out_dim"])
    tr = core.Trainer(model, d, lr=3e-3, wd=1e-4, batch=16, seed=0)
    tr.fit(20)
    assert tr.evaluate("va")["accuracy"] > 0.7
    assert plugin.zoo_input(d)[0] == "vol"


def test_no_flip_or_shift_augmentation_touches_the_time_axis(tmp_path):
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("video").prepare(_args(path))
    model = plugins.get_plugin("video").build_model(
        plugins.get_plugin("video").generate(plugins.get_plugin("video").profile(d), 1, 0)[0],
        d["in_dim"],
        d["out_dim"],
    )
    assert core.Trainer(model, d, lr=1e-3, wd=0.0, batch=8, seed=0).augment is False
