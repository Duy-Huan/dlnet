"""HSI-MSI fusion data protocol (dlnet/hsi_sr_data.py, `--task fusion`).

The cube is the ground truth. The MSI is simulated from it with a spectral response R (m x bands):
msi = R x, on the high-resolution grid; the low-resolution cube is simulated as in single-image
super-resolution (Wald protocol). Honest-evaluation rules (skills/evaluate-honestly): the split is by
whole cube (tiles when fewer than 5 cubes, with a warning), the scaling constants come from the
training part only, nothing of a validation / test tile reaches training, and the data are
deterministic for one seed.
"""

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("scipy")

import torch

from dlnet import hsi_sr_data as D


def _cubes(n=6, side=32, bands=8, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:side, 0:side] / side
    pats = np.stack(
        [np.sin(5 * xx * (k + 1) + 2 * yy) * np.cos(3 * yy * (k + 1)) for k in range(3)]
    )
    return np.stack(
        [
            (
                np.einsum("khw,kb->hwb", pats, rng.random((3, bands)))
                + 0.05 * rng.random((side, side, bands))
            ).astype(np.float32)
            for _ in range(n)
        ]
    )


def _fusion(cubes=None, **kw):
    kw = {"scale": 2, "patch": 16, "seed": 0, "task": "fusion", "msi_bands": 4, **kw}
    return D.build(_cubes() if cubes is None else cubes, **kw)


def test_the_default_response_has_orthonormal_rows_over_contiguous_band_groups():
    r = D.spectral_response(4, 8)
    assert r.shape == (4, 8) and r.dtype == np.float32
    np.testing.assert_allclose(r @ r.T, np.eye(4), atol=1e-6)
    assert np.count_nonzero(r[0]) == 2 and np.count_nonzero(r[:, 0]) == 1


def test_the_zoo_default_response_is_the_same_matrix():
    from dlnet.zoo import ops_hsisr_fusion as FU

    np.testing.assert_allclose(D.spectral_response(4, 8), FU.default_response(4, 8).numpy())
    np.testing.assert_allclose(D.spectral_response(3, 10), FU.default_response(3, 10).numpy())


def test_a_response_file_is_read_and_checked(tmp_path):
    r = np.random.default_rng(0).random((3, 8)).astype(np.float32)
    np.save(tmp_path / "r.npy", r)
    np.savez(tmp_path / "r.npz", response=r)
    np.testing.assert_allclose(D.spectral_response(3, 8, str(tmp_path / "r.npy")), r)
    np.testing.assert_allclose(D.spectral_response(3, 8, str(tmp_path / "r.npz")), r)
    with pytest.raises(ValueError, match="response"):
        D.spectral_response(4, 8, str(tmp_path / "r.npy"))  # (3, 8) is not (4, 8)
    np.save(tmp_path / "bad.npy", np.full((3, 8), np.nan, np.float32))
    with pytest.raises(ValueError, match="NaN"):
        D.spectral_response(3, 8, str(tmp_path / "bad.npy"))


def test_the_msi_is_the_response_applied_to_the_ground_truth_cube():
    d = _fusion()
    r = torch.from_numpy(D.spectral_response(4, 8))
    for k in ("tr", "va", "te"):
        x, y = d["X" + k], d["y" + k]
        assert x.shape[1:] == (12, 16, 16) and y.shape[1:] == (8, 16, 16)
        torch.testing.assert_close(x[:, 8:], torch.einsum("mc,nchw->nmhw", r, y), atol=1e-6, rtol=0)


def test_the_hsi_part_of_the_input_is_the_bicubic_upsampled_low_resolution_cube():
    d = _fusion()
    lr = D.degrade(d["ytr"], 2, "bicubic")
    torch.testing.assert_close(d["Xtr"][:, :8], D.upsample(lr, 2, "bicubic"), atol=1e-6, rtol=0)
    torch.testing.assert_close(d["Xlr"]["tr"], lr)


def test_the_data_dict_describes_a_super_resolution_task_with_a_packed_input():
    d = _fusion()
    assert d["task"] == "super_resolution" and d["kind"] == "hsi_sr"
    assert d["shape"] == [12, 16, 16] and d["in_dim"] == 12 and d["out_dim"] == 8
    pre = d["preprocess"]
    assert pre["fusion"] and pre["msi_bands"] == 4 and np.asarray(pre["response"]).shape == (4, 8)
    assert d["info"]["task"] == "fusion" and d["info"]["split_by"] == "cube"


def test_the_split_is_by_cube_and_nothing_of_evaluation_reaches_training():
    cubes = _cubes()
    d = _fusion(cubes)
    rows = lambda t: {r.tobytes() for r in np.ascontiguousarray(t.numpy()).reshape(len(t), -1)}
    assert not rows(d["ytr"]) & rows(d["yva"]) and not rows(d["ytr"]) & rows(d["yte"])
    assert not rows(d["Xtr"]) & rows(d["Xva"]) and not rows(d["Xtr"]) & rows(d["Xte"])
    assert d["info"]["n_train"] + d["info"]["n_val"] + d["info"]["n_test"] == 6 * 4


def test_the_scaling_constants_come_from_the_training_part_only():
    cubes = _cubes()
    d = _fusion(cubes)
    assert abs(float(d["ytr"].max()) - 1.0) < 1e-6  # the training maximum maps to 1
    # an evaluation cube far above the training range is NOT squeezed into [0, 1]
    scaled = cubes.copy()
    perm = np.random.default_rng(0).permutation(len(cubes))
    scaled[perm[-1]] *= 50.0  # the last cube of the permutation is a test cube (60/20/20 of 6)
    e = _fusion(scaled)
    assert e["preprocess"]["hi"] == d["preprocess"]["hi"]
    assert float(e["yte"].max()) > 2.0


def test_the_data_are_deterministic_for_one_seed_and_change_with_another():
    a, b, c = _fusion(seed=0), _fusion(seed=0), _fusion(seed=1)
    assert torch.equal(a["Xtr"], b["Xtr"]) and torch.equal(a["yte"], b["yte"])
    assert not torch.equal(a["ytr"], c["ytr"]) or len(a["ytr"]) != len(c["ytr"])


def test_fewer_than_five_cubes_split_the_tiles_of_the_scene():
    d = _fusion(_cubes(2))
    assert d["info"]["split_by"] == "tile"


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"msi_bands": 0}, "msi"),
        ({"msi_bands": 9}, "msi"),  # more MSI channels than bands
        ({"task": "colourise"}, "task"),
        ({"response": np.ones((3, 8), np.float32)}, "response"),  # (3, 8) is not (4, 8)
    ],
)
def test_fusion_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        _fusion(**kw)


def test_a_response_array_replaces_the_default():
    r = np.random.default_rng(1).random((4, 8)).astype(np.float32)
    d = _fusion(response=r)
    np.testing.assert_allclose(np.asarray(d["preprocess"]["response"]), r, atol=1e-7)
    torch.testing.assert_close(
        d["Xtr"][:, 8:],
        torch.einsum("mc,nchw->nmhw", torch.from_numpy(r), d["ytr"]),
        atol=1e-6,
        rtol=0,
    )


def test_an_msi_file_is_one_cube(tmp_path):
    np.savez(tmp_path / "m.npz", msi=np.zeros((8, 8, 4), np.float32))
    assert D.load_msi(str(tmp_path / "m.npz")).shape == (8, 8, 4)
    np.savez(tmp_path / "two.npz", msi=np.zeros((2, 8, 8, 4), np.float32))
    with pytest.raises(ValueError, match="one"):
        D.load_msi(str(tmp_path / "two.npz"))


def test_fusion_tiles_stitch_the_input_hsi_back_into_the_upsampled_cube():
    d = _fusion()
    pre = d["preprocess"]
    lr = np.random.default_rng(2).random((10, 12, 8)).astype(np.float32)
    msi = np.random.default_rng(3).random((20, 24, 4)).astype(np.float32)
    t = D.FusionTiles(lr, msi, pre)
    assert t[0].shape == (12, 16, 16) and len(t) == len(t.tiles)
    out = t.tiles[:, :8]  # an identity "network": the packed HSI part
    sr = t.stitch(out)
    assert sr.shape == (20, 24, 8)
    expect = (
        D.upsample(
            torch.from_numpy((lr - pre["lo"]) / pre["hi"]).permute(2, 0, 1)[None], 2, "bicubic"
        )[0]
        .permute(1, 2, 0)
        .numpy()
        * pre["hi"]
        + pre["lo"]
    )
    np.testing.assert_allclose(sr, expect, atol=1e-4)


def test_a_new_msi_is_scaled_like_the_training_msi():
    """The simulated MSI of the scaled cube equals the scaled MSI of the raw cube:
    (R x - lo R 1) / hi = R (x - lo) / hi."""
    d = _fusion()
    pre = d["preprocess"]
    r = np.asarray(pre["response"], dtype=np.float64)
    raw = np.random.default_rng(4).random((20, 24, 8))
    msi_raw = np.einsum("mc,hwc->hwm", r, raw)
    t = D.FusionTiles(raw[::2, ::2].astype(np.float32), msi_raw.astype(np.float32), pre)
    hr_scaled = (raw - pre["lo"]) / pre["hi"]
    expect = np.einsum("mc,hwc->mhw", r, hr_scaled)
    got = t.tiles[0, 8:].numpy()
    np.testing.assert_allclose(got, expect[:, : got.shape[1], : got.shape[2]], atol=1e-4)


def test_a_new_input_of_the_wrong_shape_is_refused():
    d = _fusion()
    pre = d["preprocess"]
    with pytest.raises(ValueError, match="bands"):
        D.FusionTiles(np.zeros((10, 12, 7), np.float32), np.zeros((20, 24, 4), np.float32), pre)
    with pytest.raises(ValueError, match="MSI"):
        D.FusionTiles(np.zeros((10, 12, 8), np.float32), np.zeros((20, 24, 3), np.float32), pre)
    with pytest.raises(ValueError, match="grid"):
        D.FusionTiles(np.zeros((10, 12, 8), np.float32), np.zeros((21, 24, 4), np.float32), pre)
