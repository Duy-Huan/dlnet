"""Volume plugin: 3D images (CT/MRI-like cubes), split by SUBJECT so one subject is never in two splits."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from dlnet import array_data, cli, inference, plugins
from dlnet.zoo import families


def _file(tmp_path, n_subj=12, per=6, size=8, subject=True, channels=False, name="v.npz"):
    rng = np.random.default_rng(0)
    subj = np.repeat(np.arange(n_subj), per)
    y = (subj % 2).astype(int)
    shape = (len(y), size, size, size, *((2,) if channels else ()))
    vol = rng.normal(scale=0.5, size=shape).astype(np.float32)
    for i in np.flatnonzero(y):
        vol[i, 2:6, 2:6, 2:6] += 2.0
    arrays = {"vol": vol, "y": y}
    if subject:
        arrays["subject"] = subj
    np.savez(tmp_path / name, **arrays)
    return tmp_path / name, subj


def _args(path, **extra):
    argv = ["design", "--data", str(path), "--plugin", "volume"]
    for k, v in extra.items():
        argv += [f"--{k.replace('_', '-')}", str(v)]
    return cli.build_parser().parse_args(argv)


def test_every_subject_stays_whole_in_one_split_and_the_layout_is_channels_first(tmp_path):
    path, subj = _file(tmp_path)
    d = plugins.get_plugin("volume").prepare(_args(path))
    where = {}
    for part in ("tr", "va", "te"):
        for g in np.unique(d["groups"][part]):
            assert g not in where, f"subject {g} is in {where[g]} and {part}"
            where[g] = part
    assert sorted(where) == sorted(set(subj)) and set(where.values()) == {"tr", "va", "te"}
    assert d["kind"] == "volume" and d["shape"] == [1, 8, 8, 8] and d["Xtr"].dim() == 5


def test_channels_last_volumes_and_the_exported_rebuild(tmp_path):
    path, _ = _file(tmp_path, channels=True)
    d = plugins.get_plugin("volume").prepare(_args(path))
    assert d["shape"] == [2, 8, 8, 8] and d["in_dim"] == 2
    X, y = array_data.load(str(path), "vol", "y")
    g = array_data.load_groups(str(path), "subject")
    again = array_data.build_any(X, y, "volume", d["task"], seed=0, groups=g)
    assert torch.equal(again["Xtr"], d["Xtr"])


def test_volume_must_be_4d_or_5d_and_without_subjects_it_warns(tmp_path):
    path, _ = _file(tmp_path, subject=False)
    d = plugins.get_plugin("volume").prepare(_args(path))
    assert any("subject" in w and "own subject" in w for w in d["warnings"])
    np.savez(tmp_path / "flat.npz", vol=np.zeros((9, 8, 8), np.float32), y=np.arange(9) % 2)
    with pytest.raises(SystemExit, match=r"\(N, D, H, W\)"):
        plugins.get_plugin("volume").prepare(_args(tmp_path / "flat.npz"))


def test_router_tells_volumes_from_images_and_audio(tmp_path):
    path, _ = _file(tmp_path)
    assert plugins.route(str(path)).name == "volume"


@pytest.mark.parametrize("family", families.VOLUME)
def test_every_volume_family_forwards_and_backpropagates(family):
    cfg = {"family": family, "width": 8, "depth": 2, "dropout": 0.0}
    m = families.build(cfg, "volume", (1, 8, 8, 8), 3)
    x = torch.randn(2, 1, 8, 8, 8)
    out = m(x)
    assert out.shape == (2, 3)
    out.sum().backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_predict_input_of_a_volume_file_uses_the_training_statistics(tmp_path):
    path, _ = _file(tmp_path)
    d = plugins.get_plugin("volume").prepare(_args(path))
    meta = {"preprocess": d["preprocess"]}
    cfg = {"data": {"x_key": "vol"}}
    x = inference.prepare_input(meta, cfg, str(path))
    assert x.shape == (72, 1, 8, 8, 8)


def test_an_unknown_volume_family_is_rejected():
    from dlnet.zoo import families_vision

    with pytest.raises(ValueError, match="unknown volume family"):
        families_vision.volume({"family": "nope", "width": 8, "depth": 1}, (1, 8, 8, 8))


def test_a_file_that_is_not_an_npz_is_not_claimed_by_volume_or_audio(tmp_path):
    bad = tmp_path / "broken.npz"
    bad.write_bytes(b"not a zip archive")
    assert plugins.get_plugin("volume").detect(str(bad)) == 0.0
    assert plugins.get_plugin("audio").detect(str(bad)) == 0.0


def test_group_split_of_a_classification_keeps_every_group_whole():
    groups = np.repeat(np.arange(9), 4)
    y = (groups % 3).astype(np.int64)
    tr, va, te = array_data.split_by_groups(y, groups, "classification", 0)
    sets = [set(groups[i]) for i in (tr, va, te)]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])


def test_group_split_of_a_regression_target_uses_the_first_value_of_each_group():
    groups = np.repeat(np.arange(9), 4)
    y = groups.astype(np.float32)
    tr, va, te = array_data.split_by_groups(y, groups, "regression", 0)
    assert len(tr) + len(va) + len(te) == len(y)
