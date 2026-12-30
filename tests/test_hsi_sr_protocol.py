"""The super-resolution protocol for papers (`dlnet/hsi_sr_data.py`, v2.20.0): fixed regions, blur
kernels, noise, spectral responses, invalid values, and the back-projection reference.

Independent references: scipy.special (Bessel functions), scipy.integrate and scipy.ndimage."""

import itertools
import math
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from dlnet import core, hsi_sr_data, hsi_sr_ref, inference, plugins
from dlnet import hsi_sr_data as D

# `motion` has a length instead of a sigma: its closed forms are in tests/test_restoration.py
KERNELS = [m for m in D.DEGRADATIONS if m not in ("bicubic", "motion")]
PAPER = {"split": "region", "keep_invalid": False}


def scene(h=96, w=64, bands=6, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    pats = np.stack(
        [np.sin(9 * xx * (k + 1) + 2 * yy) * np.cos(7 * yy * (k + 1)) for k in range(3)]
    )
    cube = np.einsum("khw,kb->hwb", pats, rng.random((3, bands))) + 0.1 * rng.random((h, w, bands))
    return (100 * (cube - cube.min())).astype(np.float32)


def build(cube=None, **kw):
    cube = scene() if cube is None else cube
    return D.build(
        cube if cube.ndim == 4 else cube[None], **{"scale": 2, "patch": 16, **PAPER, **kw}
    )


def args(path, **kw):
    a = {
        "data": str(path),
        "cube_key": None,
        "scale": 2,
        "sr_patch": 16,
        "degrade": "bicubic",
        "seed": 0,
    }
    return types.SimpleNamespace(**{**a, **kw})


# ------------------------------------------------------------------------------ regions


def test_one_scene_has_fixed_test_and_validation_strips_with_training_between():
    d = build(scene(96, 64))
    i = d["info"]
    assert i["split_by"] == "region" and i["margin"] == 4  # bicubic reaches 1.5 x scale = 3 pixels
    assert i["regions"] == {
        "test": [0, 0, 16, 64],
        "val": [80, 0, 16, 64],
    }  # 20 % of 6 tiles, whole tiles
    assert (i["n_val"], i["n_test"]) == (4, 4) and i["stride"] == 8
    rows = d["tile_at"]["tr"][:, 1]
    assert rows.min() >= 16 + 4 and rows.max() + 16 <= 80 - 4
    assert len(set(map(tuple, d["tile_at"]["tr"]))) == i["n_train"] == 6 * 7
    assert d["split"]["unit"] == "region tile"
    assert np.array_equal(d["split"]["test"], [0, 16, 32, 48])  # pixel number of the first pixel
    assert np.array_equal(d["units"]["va"], np.arange(4)) and d["units"]["te"].dtype == np.int64


def test_the_targets_are_the_pixels_at_the_stated_positions():
    c = scene()
    d = build(c)
    pre = d["preprocess"]
    for part in ("tr", "va", "te"):
        for t, (_, r, col) in zip(d["y" + part], d["tile_at"][part], strict=True):
            want = (c[r : r + 16, col : col + 16] - pre["lo"]) / pre["hi"]
            np.testing.assert_allclose(t.permute(1, 2, 0).numpy(), want, atol=1e-6)


def test_the_seed_does_not_move_the_regions_and_the_place_does():
    a, b = build(seed=0, noise_snr=30.0), build(seed=7, noise_snr=30.0)
    for k in ("Xtr", "Xva", "Xte", "yte"):
        assert torch.equal(a[k], b[k])
    seen = [build(place=p)["info"]["regions"]["test"] for p in range(4)]
    assert seen == [[0, 0, 16, 64], [80, 0, 16, 64], [0, 0, 96, 16], [0, 48, 96, 16]]
    wide = build(scene(64, 96))["info"]["regions"]  # along the longer side
    assert wide == {"test": [0, 0, 64, 16], "val": [0, 80, 64, 16]}
    with pytest.raises(ValueError, match="--region-place"):
        build(place=4)


def test_regions_can_be_given():
    d = build(test_region=[32, 8, 20, 32], val_region=[0, 0, 16, 64])
    i = d["info"]
    assert i["regions"] == {"test": [32, 8, 16, 32], "val": [0, 0, 16, 64]}  # whole tiles only
    d = build(test_region=[0, 0, 16, 16])  # the validation strip that keeps the margin
    assert d["info"]["regions"]["val"] == [80, 0, 16, 64]
    d = build(val_region=[0, 0, 16, 16])
    assert d["info"]["regions"]["test"] == [80, 0, 16, 64]


@pytest.mark.parametrize(("kw", "match"), [
    ({"test_region": [1, 0, 16, 16]}, "multiple of the scale 2.*0,0,16,16"),
    ({"test_region": [90, 0, 16, 16]}, "outside the scene"),
    ({"test_region": [0, 0, 8, 16]}, "smaller than one tile"),
    ({"test_region": [0, 0, 16]}, "row,col,height,width"),
    ({"test_region": [0, 0, 16, 64], "val_region": [16, 0, 16, 64]}, "margin"),
    ({"test_region": [8, 8, 80, 48]}, "--val-region"),
    ({"val_region": [8, 8, 80, 48]}, "--test-region"),
    ({"test_region": [0, 0, 80, 64], "val_region": [84, 0, 12, 64], "patch": 8}, "no training patch"),
    ({"patch": 32}, "--sr-split tile"),
    ({"stride": 3}, "--sr-stride"),
    ({"stride": -2}, "--sr-stride"),
    ({"split": "tile", "stride": 8}, "--sr-stride"),
    ({"split": "tile", "test_region": [0, 0, 16, 16]}, "--sr-split region"),
    ({"split": "cube", "place": 1}, "--sr-split region"),
    ({"split": "cube"}, "too few cubes"),
    ({"split": "halves"}, "unknown split"),
])  # fmt: skip
def test_region_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        build(**kw)


def test_auto_takes_cubes_when_there_are_enough_and_regions_otherwise():
    few, many = (
        np.stack([scene(seed=s) for s in range(2)]),
        np.stack([scene(seed=s) for s in range(5)]),
    )
    d = build(few, split="auto")
    assert d["info"]["split_by"] == "region" and d["info"]["n_test"] == 8
    assert np.array_equal(np.unique(d["tile_at"]["te"][:, 0]), [0, 1])
    assert np.array_equal(d["units"]["te"], np.arange(8))
    d = build(many, split="auto")
    assert d["info"]["split_by"] == "cube"
    assert set(d["units"]["te"]) == set(d["split"]["test"])  # the cluster is the cube
    old = D.build(many, scale=2, patch=16)
    assert torch.equal(d["yte"], old["yte"]) and torch.equal(d["ytr"], old["ytr"])
    # the whole cube is made small, not every tile alone: other values at the borders of the tiles only
    assert torch.equal(d["Xte"][..., 2:-2, 2:-2], old["Xte"][..., 2:-2, 2:-2])
    assert not torch.equal(d["Xte"], old["Xte"]) and "whole" not in old
    over = build(many, split="cube", stride=8)
    assert over["info"]["n_train"] == 3 * 11 * 7 and over["info"]["n_test"] == old["info"]["n_test"]


def test_auto_falls_back_to_tiles_in_a_scene_without_room_for_regions():
    small = scene(32, 32)
    d = build(small, split="auto")
    assert d["info"]["split_by"] == "tile" and "at random with the seed" in d["protocol"][0]
    for kw in ({"split": "region"}, {"split": "auto", "place": 1}, {"split": "auto", "stride": 8}):
        with pytest.raises(ValueError, match="no room"):
            build(small, **kw)


def test_tile_split_repeats_the_data_of_2_19():
    """Digests of what 2.19.2 made, so an old number can be repeated."""
    c = scene(64, 64)[None]
    d = D.build(c, scale=2, patch=16, seed=3, split="tile", keep_invalid=False)
    order = np.random.default_rng(3).permutation(16)
    allt = D.tiles(c[0], 16)
    hi = allt[order[:10]].max()
    np.testing.assert_array_equal(d["yte"].numpy(), (allt[order[13:]] / hi).astype(np.float32))
    assert torch.equal(d["Xte"], D.degrade(d["yte"], 2))
    assert np.array_equal(d["units"]["te"], np.arange(3))
    assert np.array_equal(
        d["tile_at"]["te"][:, 1] // 16 * 4 + d["tile_at"]["te"][:, 2] // 16, order[13:]
    )


@pytest.mark.parametrize("task", ["super_resolution", "fusion"])
@pytest.mark.parametrize("mode", D.DEGRADATIONS)
@pytest.mark.parametrize("scale", [2, 3])
def test_no_pixel_of_the_test_region_reaches_training(task, mode, scale):
    """Change every pixel of the test region (then of the validation region): nothing of training
    changes, input, target, scale, noise level or the values found invalid, at the full blur support."""
    c = scene(180, 48)
    kw = {"scale": scale, "patch": 12, "degradation": mode, "task": task, "noise_snr": 25.0}
    if task == "fusion":
        kw["msi_noise_snr"] = 30.0
    a = build(c, **kw)
    for part, value, more in (
        ("test", 200.0, {}),
        ("val", -150.0, {}),
        ("test", 1e5, {"keep_invalid": True}),
    ):
        r, col, h, w = a["info"]["regions"][part]
        e = c.copy()
        e[r : r + h, col : col + w] = value + scene(h, w, 6, 9)
        b = build(e, **kw, **more)
        assert a["preprocess"] == b["preprocess"]
        assert torch.equal(a["Xtr"], b["Xtr"]) and torch.equal(a["ytr"], b["ytr"])
        own = "Xte" if part == "test" else "Xva"
        assert a[own].shape != b[own].shape or not torch.equal(a[own], b[own])
    # and no training target pixel is inside the blur support of an evaluation tile
    m = a["info"]["margin"]
    for part in ("va", "te"):
        for _, r, col in a["tile_at"][part]:
            t = a["tile_at"]["tr"]
            hit = (
                (t[:, 1] < r + 12 + m)
                & (t[:, 1] + 12 > r - m)
                & (t[:, 2] < col + 12 + m)
                & (t[:, 2] + 12 > col - m)
            )
            assert not hit.any()


def test_the_margin_covers_the_whole_support_of_the_kernel():
    """A wide kernel: the low-resolution pixels next to the margin do not see the region."""
    for mode, size in (("moffat", 20), ("bicubic", None)):
        d = build(scene(180, 64), degradation=mode, blur={"size": size} if size else None)
        r = (20 - 2) // 2 if size else 3
        assert r <= d["info"]["margin"] < r + 2
        x = torch.zeros(1, 1, 40, 40)
        x[..., :20, :] = 1.0
        y = D.degrade(x, 2, mode, {"size": size} if size else None)
        first = d["info"]["margin"] // 2
        assert (y[..., 10 + first :, :] == 0).all()  # beyond the margin: nothing arrives


# ------------------------------------------------------------------------------ kernels


def _distances(size):
    t = np.arange(size) - (size - 1) / 2
    return np.hypot(t[:, None], t[None, :]), t


def _closed(mode, r, t, sigma):
    """The published formulas with scipy; every width is the full width at half maximum of a
    Gaussian with this sigma."""
    from scipy.integrate import quad
    from scipy.special import j0, j1

    w = 2 * math.sqrt(2 * math.log(2)) * sigma
    if mode == "gauss":
        return np.exp(-(r**2) / (2 * sigma**2))
    if mode == "moffat":
        a = w / (2 * math.sqrt(2 ** (1 / 4.765) - 1))
        return (1 + (r / a) ** 2) ** -4.765
    if mode == "lorentzian2":
        return (1 + (r / (w / (2 * math.sqrt(math.sqrt(2) - 1)))) ** 2) ** -2.0
    if mode == "airy":
        x = np.maximum(2 * 1.61633995 * r / w, 1e-9)
        return (2 * j1(x) / x) ** 2
    if mode == "sinc":
        a = w / 1.2067091288
        return np.sinc(t[:, None] / a) * np.sinc(t[None, :] / a)
    if mode == "parabolic":
        return np.maximum(0, 1 - (r / (w / math.sqrt(2))) ** 2)
    f0 = 0.975865 / w  # Kolmogorov: the Hankel transform of exp(-3.44 (f / f0)^(5/3)), Fried 1966
    one = {
        v: quad(lambda f, v=v: f * math.exp(-3.44 * (f / f0) ** (5 / 3)) * j0(2 * math.pi * f * v),
                0, 4.5 * f0, limit=400)[0]
        for v in np.unique(r)
    }  # fmt: skip
    return np.vectorize(one.get)(r)


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
@pytest.mark.parametrize("mode", [m for m in KERNELS if m != "aniso-gauss"])
def test_a_kernel_is_its_formula_with_energy_one_and_centred(mode, scale):
    k = D.blur_kernel(mode, scale).double().numpy()
    n = len(k)
    assert n % 2 == scale % 2 and k.shape == (n, n)
    assert k.sum() == pytest.approx(1.0, abs=1e-6)
    r, t = _distances(n)
    want = _closed(mode, r, t, scale / 2)
    np.testing.assert_allclose(k, want / want.sum(), atol=2e-5 * k.max(), rtol=0)
    assert abs((k.sum(1) * t).sum()) < 1e-6 and abs((k.sum(0) * t).sum()) < 1e-6


@pytest.mark.parametrize("mode", [m for m in KERNELS if m not in ("aniso-gauss", "gauss")])
def test_every_kernel_has_the_width_that_is_asked(mode):
    """Half the peak at half of 2.3548 sigma: read from a finely sampled kernel."""
    k = D.blur_kernel(mode, 3, sigma=40.0, size=141).numpy()
    row = k[70] / k[70, 70]
    assert np.interp(-0.5, -row[70:], np.arange(71)) == pytest.approx(2.354820 * 40 / 2, rel=2e-3)


def test_the_anisotropic_gaussian_has_the_covariance_that_is_asked():
    k = D.blur_kernel("aniso-gauss", 3, sigma=4.0, sigma2=2.0, angle=30.0, size=61).double().numpy()
    t = np.arange(61) - 30.0
    a = math.radians(30)  # counted from the columns towards the rows
    u, v = np.array([math.sin(a), math.cos(a)]), np.array([math.cos(a), -math.sin(a)])
    rc = np.stack(np.meshgrid(t, t, indexing="ij"))
    cov = np.einsum("ihw,jhw,hw->ij", rc, rc, k)
    np.testing.assert_allclose(cov, 16 * np.outer(u, u) + 4 * np.outer(v, v), atol=1e-2)
    assert k.sum() == pytest.approx(1.0, abs=1e-6)
    d = D.blur_params("aniso-gauss", 4, {})
    assert (d["sigma"], d["sigma2"], d["angle"]) == (2.0, 1.0, 45.0)


@pytest.mark.parametrize("scale", [2, 3, 4, 8])
@pytest.mark.parametrize("mode", D.DEGRADATIONS)
def test_every_degradation_is_registered_with_the_centre_of_the_block(mode, scale):
    n = 12 * scale
    for axis in (0, 1):
        ramp = np.moveaxis(np.tile(np.arange(float(n)), (n, 1)), 1, axis).astype(np.float32)
        low = D.degrade(torch.from_numpy(ramp)[None, None].contiguous(), scale, mode)[0, 0]
        low = low.numpy() if axis == 1 else low.numpy().T
        want = np.arange(12) * scale + (scale - 1) / 2
        np.testing.assert_allclose(low[4:8, 4:8], np.tile(want[4:8], (4, 1)), atol=2e-3)


def test_degrade_is_a_convolution_at_the_block_centres():
    from scipy.ndimage import correlate

    x = np.random.default_rng(0).random((40, 40))
    for scale in (4, 5):
        k = D.blur_kernel("aniso-gauss", scale, sigma=2.0).double().numpy()
        n = len(k)
        full = correlate(
            x, np.pad(k, ((1 - n % 2, 0),) * 2), mode="mirror"
        )  # numpy's name of `reflect`
        got = D.degrade(torch.from_numpy(x)[None, None], scale, "aniso-gauss", {"sigma": 2.0})[0, 0]
        at = np.arange(scale // 2 - 1 + scale % 2, 40, scale)
        np.testing.assert_allclose(got.numpy(), full[np.ix_(at, at)], atol=1e-6)


def test_a_kernel_smaller_than_the_block_sees_only_its_centre():
    x = torch.arange(64.0).reshape(1, 1, 8, 8)
    y = D.degrade(x, 4, "gauss", {"size": 2, "sigma": 5.0})
    assert y[0, 0, 0, 0] == pytest.approx(x[0, 0, 1:3, 1:3].mean().item(), abs=1e-5)


@pytest.mark.parametrize(("mode", "blur", "match"), [
    ("bicubic", {"sigma": 1.0}, "bicubic"),
    ("moffat", {"sigma": 0.0}, "--blur-sigma"),
    ("moffat", {"sigma": math.nan}, "--blur-sigma"),
    ("moffat", {"size": 9}, "--blur-size 9.*8 or 10"),
    ("moffat", {"size": 0}, "--blur-size"),
    ("moffat", {"sigma2": 1.0}, "aniso-gauss"),
    ("gauss", {"angle": 1.0}, "aniso-gauss"),
    ("aniso-gauss", {"sigma2": -1.0}, "--blur-sigma2"),
    ("gauss", {"width": 1.0}, "unknown blur option"),
])  # fmt: skip
def test_blur_refusals(mode, blur, match):
    with pytest.raises(ValueError, match=match):
        D.blur_params(mode, 2, blur)


def test_a_kernel_wider_than_a_tile_is_refused_when_tiles_are_degraded_alone():
    with pytest.raises(ValueError, match="--blur-size"):
        D.build(scene(64, 64)[None], scale=2, patch=16, degradation="moffat", blur={"size": 40})
    with pytest.raises(ValueError, match="--blur-size"):
        build(scene(180, 16), degradation="moffat", blur={"size": 40})  # wider than the scene


@pytest.mark.parametrize("scale", [8, 16, 32])
def test_large_scales(scale):
    d = build(scene(6 * 4 * scale, 4 * scale, 2), scale=scale, patch=4 * scale)
    assert d["Xte"].shape[1:] == (2, 4, 4)
    with pytest.raises(ValueError, match=f"--sr-patch {4 * scale}"):
        build(scene(512, 64, 2), scale=scale, patch=2 * scale)


# ------------------------------------------------------------------------------ noise


def test_noise_has_the_asked_snr_per_band():
    c = scene(400, 128, 4) * np.array([1.0, 10.0, 0.1, 3.0], np.float32)
    clean = build(c, task="fusion", stride=16)
    noisy = build(c, task="fusion", stride=16, noise_snr=20.0, msi_noise_snr=35.0)
    pre = clean["preprocess"]
    raw = lambda x, shift: x * pre["hi"] + shift
    for got, ref, shift, asked in (
        (noisy["Xlr"]["tr"], clean["Xlr"]["tr"], pre["lo"], 20.0),
        (noisy["Xtr"][:, 4:], clean["Xtr"][:, 4:], 0.0, 35.0),
    ):
        noise = (got - ref) * pre["hi"]
        snr = 10 * torch.log10(
            raw(ref, shift).square().mean((0, 2, 3)) / noise.square().mean((0, 2, 3))
        )
        assert torch.allclose(snr, torch.tensor(asked), atol=0.2), snr
        assert abs(noise.mean()) < 0.05 * noise.std()
    assert torch.equal(noisy["ytr"], clean["ytr"])  # the target stays clean
    assert noisy["info"]["noise"]["lr_snr"] == 20.0
    # one noise field per image: patches that overlap see the same noise
    d = build(c, noise_snr=20.0)
    at = {tuple(p): i for i, p in enumerate(d["tile_at"]["tr"])}
    (a, r, col), i = next(iter(at.items()))
    j = at[(a, r, col + 8)]
    assert torch.equal(d["Xtr"][i][:, :, 4:], d["Xtr"][j][:, :, :4])


def test_noise_repeats_and_changes_with_the_place_and_works_for_every_split():
    cubes = np.stack([scene(48, 32, 4, s) for s in range(5)])
    for split in ("tile", "cube"):
        a = build(cubes, split=split, noise_snr=25.0)
        b = build(cubes, split=split, noise_snr=25.0)
        assert torch.equal(a["Xtr"], b["Xtr"]) and torch.equal(a["Xte"], b["Xte"])
        assert not torch.equal(a["Xte"], build(cubes, split=split)["Xte"])
        f = build(cubes, split=split, task="fusion", msi_noise_snr=25.0)
        assert not torch.equal(f["Xte"], build(cubes, split=split, task="fusion")["Xte"])


@pytest.mark.parametrize(("kw", "match"), [
    ({"noise_snr": math.nan}, "--noise-snr"),
    ({"msi_noise_snr": 30.0}, "--task fusion"),
    ({"task": "fusion", "msi_noise_snr": math.inf}, "--msi-noise-snr"),
])  # fmt: skip
def test_noise_refusals(kw, match):
    with pytest.raises(ValueError, match=match):
        build(**kw)


# ------------------------------------------------------------------------------ spectral responses


def test_sensor_responses_follow_the_published_band_edges():
    wl = np.arange(380.0, 2501.0, 5.0)
    for name, m in (("ikonos3", 3), ("ikonos4", 4), ("worldview2", 8), ("worldview3", 16)):
        r = D.sensor_response(name, wl)
        assert r.shape == (m, len(wl)) and r.dtype == np.float32 and (r >= 0).all()
        np.testing.assert_allclose(
            r.sum(1), 1.0, atol=1e-6
        )  # the MSI of a flat spectrum is the spectrum
        for row, (lo, hi) in zip(r, D.SENSORS[name], strict=True):
            peak = row.max()
            assert row[(wl > lo + 0.3 * (hi - lo)) & (wl < hi - 0.3 * (hi - lo))].min() > 0.9 * peak
            for edge in (lo, hi):  # half of the peak at the published edge
                assert np.interp(edge, wl, row / peak) == pytest.approx(0.5, abs=0.06)
            assert (
                row[(wl < lo - 0.5 * (hi - lo)) | (wl > hi + 0.5 * (hi - lo))].max(initial=0)
                < 0.01 * peak
            )
    np.testing.assert_array_equal(
        D.sensor_response("ikonos4", wl / 1000), D.sensor_response("ikonos4", wl)
    )


def test_a_sensor_response_needs_wavelengths_that_cover_it():
    with pytest.raises(ValueError, match="wavelengths.*--wavelengths"):
        D.sensor_response("ikonos4", None)
    with pytest.raises(ValueError, match=r"worldview3.*1195.*400 to 900"):
        D.sensor_response("worldview3", np.linspace(400, 900, 100))
    with pytest.raises(ValueError, match="NaN"):
        D.sensor_response("ikonos3", np.array([np.nan, 500.0]))


def test_wavelengths_come_from_a_file_or_the_data_file(tmp_path):
    wl = np.linspace(430, 860, 6)
    np.save(tmp_path / "w.npy", wl)
    np.savez(tmp_path / "w.npz", other=np.zeros(3), wavelengths=wl[None])
    (tmp_path / "w.txt").write_text("nm\n" + "\n".join(map(str, wl)), encoding="utf-8")
    (tmp_path / "w.csv").write_text(",".join(map(str, wl)), encoding="utf-8")
    for f in ("w.npy", "w.npz", "w.txt", "w.csv"):
        np.testing.assert_allclose(D.load_wavelengths(str(tmp_path / f), 6), wl)
    with pytest.raises(ValueError, match="6 numbers.*7 bands"):
        D.load_wavelengths(str(tmp_path / "w.npy"), 7)
    with pytest.raises(ValueError, match="no numbers"):
        (tmp_path / "e.txt").write_text("nothing here", encoding="utf-8")
        D.load_wavelengths(str(tmp_path / "e.txt"), 6)
    np.savez(tmp_path / "two.npz", a=wl, b=wl)
    with pytest.raises(ValueError, match="name the array `wavelengths`"):
        D.load_wavelengths(str(tmp_path / "two.npz"), 6)
    np.savez(tmp_path / "s.npz", hr=scene(), wavelengths=wl)
    np.savez(tmp_path / "no.npz", hr=scene())
    np.save(tmp_path / "s.npy", scene())
    np.testing.assert_allclose(D.data_wavelengths(str(tmp_path / "s.npz"), 6), wl)
    assert D.data_wavelengths(str(tmp_path / "no.npz"), 6) is None
    assert D.data_wavelengths(str(tmp_path / "s.npy"), 6) is None


# ------------------------------------------------------------------------------ invalid values


def test_a_clean_scene_gives_the_same_numbers_with_and_without_the_check():
    for split in ("region", "tile"):
        a, b = build(split=split), build(split=split, keep_invalid=True)
        assert a["preprocess"] == b["preprocess"] and a["info"]["invalid"] is None
        for k in ("Xtr", "ytr", "Xva", "Xte", "yte"):
            assert torch.equal(a[k], b[k])


@pytest.mark.parametrize("bad", [np.nan, np.inf, 65535.0, -9999.0, 1e6])
@pytest.mark.parametrize("split", ["region", "tile"])
def test_invalid_values_do_not_set_the_scale_and_leave_the_evaluation(bad, split):
    c = scene(96, 64)
    clean = build(c, split=split)
    e = c.copy()
    r, col = clean["tile_at"]["te"][1][1:]
    e[r + 3, col + 3, 2] = bad  # one test tile
    r, col = clean["tile_at"]["tr"][0][1:]
    e[r + 5, col + 5, 1] = bad  # and training
    d = build(e, split=split)
    assert 0 < d["preprocess"]["hi"] <= clean["preprocess"]["hi"]
    assert float(d["ytr"].max()) == pytest.approx(1.0) and float(d["yte"].min()) >= -0.01
    found = d["info"]["invalid"]
    assert found["values"] == 2 and found["pixels"] == 2
    assert (
        d["info"]["n_train"] < clean["info"]["n_train"]
        and d["info"]["n_test"] < clean["info"]["n_test"]
    )
    assert found["tiles_left_out"]["te"] == clean["info"]["n_test"] - d["info"]["n_test"]
    assert len(d["units"]["te"]) == len(d["yte"]) == len(d["tile_at"]["te"])
    assert all(torch.isfinite(d[k]).all() for k in ("Xtr", "Xva", "Xte", "yte"))


def test_neighbours_whose_input_would_see_an_invalid_pixel_are_left_out_too():
    c = scene(96, 64)
    c[0, 15, 0] = (
        65535.0  # the last column of the first test tile; the blur of the second reaches it
    )
    d = build(c)
    assert d["tile_at"]["te"][:, 2].tolist() == [32, 48]


def test_the_pixels_without_data_and_the_limits_that_are_found():
    c = scene(96, 64)
    c[40:44, 10:20] = 0.0  # a pixel whose bands are all equal holds no spectrum
    f = build(c)["info"]["invalid"]
    assert f["pixels"] == 40 and "same value in every band" in f["text"]
    c = scene(96, 64)
    c[c > np.quantile(c, 0.999)] = 65533.0
    c[50, 50, 0] = 65535.0
    f = build(c)["info"]["invalid"]
    assert f["above"] == 65533 and "65533 and more" in f["text"]
    c = scene(96, 64)
    c[50, 50, 0], c[60, 50, 0] = -5000.0, -4000.0
    f = build(c)["info"]["invalid"]
    assert f["below"] == -4000 and f["values"] == 2 and "-4000 and less" in f["text"]


def test_values_that_belong_to_the_data_are_not_called_invalid():
    full = np.random.default_rng(0).integers(0, 65536, (96, 64, 4)).astype(np.float32)
    assert build(full)["info"]["invalid"] is None  # 65535 is the top of a full range
    sparse = (np.random.default_rng(0).random((96, 64, 4)) > 0.995).astype(np.float32)
    sparse[..., 0] += 0.5  # two levels: a gap says nothing
    assert build(sparse)["info"]["invalid"] is None
    small = build(scene(96, 64), test_region=[0, 0, 16, 16])
    assert small["info"]["invalid"] is None


def test_a_few_values_have_no_limits_but_fill_values_are_found():
    assert D._limits(np.array([1.0, 2.0, 3.0, 1e6])) == {}
    assert D._limits(np.array([1.0, 2.0, 3.0, -9999.0])) == {"codes": [-9999.0]}


def test_valid_max_and_keep_invalid():
    c = scene(96, 64)
    top = float(np.quantile(c, 0.9999))
    d = build(c, valid_max=top)
    assert d["info"]["invalid"]["values"] == int((c > top).sum()) and d["preprocess"]["hi"] <= top
    c[40, 30, 1], c[60, 30, 1] = 65535.0, 5000.0
    both = build(c, valid_max=60000.0)["info"]["invalid"]
    assert both["above"] == 5000.0 and both["values"] == 2
    kept = build(c, keep_invalid=True)
    assert kept["preprocess"]["hi"] == 65535.0 and kept["info"]["invalid"] is None
    with pytest.raises(ValueError, match="--valid-max"):
        build(c, keep_invalid=True, valid_max=1.0)
    with pytest.raises(ValueError, match="--valid-max"):
        build(c, valid_max=math.nan)
    with pytest.raises(ValueError, match="--valid-max.*every value"):
        build(c, valid_max=-1.0)
    c[41, 30, 1] = np.nan
    with pytest.raises(ValueError, match="NaN.*--keep-invalid"):
        build(c, keep_invalid=True)


def test_too_many_invalid_tiles_are_refused_with_the_reason():
    c = np.round(scene(96, 64))
    c[::8, ::8, 3] = 65530.0  # small negative numbers stored as unsigned integers
    with pytest.raises(ValueError, match=r"no test tile.*band.*3.*int16.*--keep-invalid"):
        build(c)
    c[::8, ::8, 3] = 1e6
    with pytest.raises(ValueError, match="no test tile") as e:
        build(c)
    assert "int16" not in str(e.value)
    c = scene(96, 64)
    c[24:72:8, ::8] = np.nan
    with pytest.raises(ValueError, match="no training tile"):
        build(c)


# ------------------------------------------------------------------------------ plugin, package, tools


def _file(tmp_path, **kw):
    np.savez(tmp_path / "s.npz", hr=scene(), **kw)
    return tmp_path / "s.npz"


def _same(a, b):
    assert all(torch.equal(a[k], b[k]) for k in ("Xtr", "ytr", "Xva", "yva", "Xte", "yte"))
    assert a["preprocess"] == b["preprocess"]


def test_the_conditions_are_in_the_profile_and_the_config_and_train_py_repeats_them(tmp_path):
    import json

    c = scene()
    c[50, 30, 2] = 65535.0
    np.savez(tmp_path / "s.npz", hr=c)
    p = plugins.get_plugin("hsi_sr")
    a = args(tmp_path / "s.npz", degrade="moffat", blur_sigma=1.5, blur_size=8, noise_snr=30.0,
             region_place=1, sr_stride=4)  # fmt: skip
    d = p.prepare(a)
    cfg = json.loads(json.dumps(p.data_config(d)))
    _same(d, D.from_config(a.data, None, cfg, seed=0))
    text = " ".join(d["protocol"])
    for word in (
        "80,0,16,64",
        "0,0,16,64",
        "margin",
        "moffat",
        "sigma 1.5",
        "8 x 8",
        "30 dB",
        "65535",
        "stride 4",
    ):
        assert word in text, word
    assert cfg["conditions"] == d["protocol"] == p.profile(d)["protocol"]
    assert p.profile(d)["split_by"] == "region" and any("SAME scene" in w for w in d["warnings"])
    # one network parameter budget per independent tile: overlapping patches are not new data
    assert (
        p.profile(d)["max_params"]
        == p.profile(p.prepare(args(tmp_path / "s.npz", sr_stride=16)))["max_params"]
    )


def test_a_scene_that_loses_most_tiles_is_said_to_say_little(tmp_path):
    c = scene()
    c[2, ::16, 0] = 65535.0  # every tile of the test region but the last
    c[2, 48, 0] = c[40, 40, 1]
    np.savez(tmp_path / "s.npz", hr=c)
    d = plugins.get_plugin("hsi_sr").prepare(args(tmp_path / "s.npz"))
    assert d["info"]["n_test"] < d["info"]["invalid"]["tiles_left_out"]["te"]
    assert any("say little" in w for w in d["warnings"])


def test_a_config_of_2_19_gives_the_old_tile_split(tmp_path):
    f = _file(tmp_path)
    old = {"scale": 2, "patch": 16, "degradation": "gauss", "cube_key": None, "task": "fusion",
           "msi_bands": 2, "response": D.spectral_response(2, 6).tolist()}  # fmt: skip
    d = D.from_config(str(f), None, old, seed=5)
    assert d["info"]["split_by"] == "tile" and d["info"]["invalid"] is None
    _same(d, D.build(D.load(str(f)), 2, 16, 5, "gauss", "fusion", 2, D.spectral_response(2, 6)))
    np.savez(tmp_path / "nan.npz", hr=np.full((64, 64, 3), np.nan))
    with pytest.raises(ValueError, match="NaN"):
        D.from_config(str(tmp_path / "nan.npz"), None, old, seed=0)


def test_a_sensor_name_works_from_the_command_line(tmp_path):
    p = plugins.get_plugin("hsi_sr")
    f = _file(tmp_path, wavelengths=np.linspace(430, 870, 6))
    fusion = {"task": "fusion", "msi_bands": 4}
    with pytest.raises(SystemExit, match=r"IKONOS|ikonos4"):
        p.prepare(args(f, **fusion, msi_response="worldview3"))
    d = p.prepare(args(f, **fusion, msi_response="ikonos3"))
    assert d["shape"][0] == 9 and "ikonos3" in " ".join(d["protocol"])
    wl = np.linspace(450, 800, 6)
    np.save(tmp_path / "w.npy", wl)
    d = p.prepare(args(f, **fusion, msi_response="ikonos4", wavelengths=str(tmp_path / "w.npy")))
    np.testing.assert_allclose(d["preprocess"]["response"], D.sensor_response("ikonos4", wl))
    _same(d, D.from_config(str(f), None, p.data_config(d), seed=0))
    for kw, match in (
        ({"msi_bands": 6, "msi_response": "ikonos3"}, "--msi-bands 6.*3"),
        ({"wavelengths": str(tmp_path / "w.npy")}, "--msi-response"),
        ({"test_region": "a,b"}, "row,col,height,width"),
    ):
        with pytest.raises(SystemExit, match=match):
            p.prepare(args(f, **{**fusion, **kw}))
    d = p.prepare(args(f, test_region="0, 0, 16, 32"))
    assert d["info"]["regions"]["test"] == [0, 0, 16, 32]


def test_prediction_says_when_a_new_cube_holds_values_that_were_invalid(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.syspath_prepend(str(D.__file__).rsplit("/", 1)[0])
    c = scene()
    c[50, 30, 2] = 65535.0
    d = build(c)
    new = scene(12, 12)
    new[0, 0, 0] = 65535.0
    np.save(tmp_path / "lr.npy", new)
    meta = {"preprocess": d["preprocess"]}
    inference.prepare_input(meta, {"data": {}}, str(tmp_path / "lr.npy"))
    assert "1 value(s)" in capsys.readouterr().out
    np.save(tmp_path / "lr.npy", scene(12, 12))
    inference.prepare_input(meta, {"data": {}}, str(tmp_path / "lr.npy"))
    assert "value" not in capsys.readouterr().out


# ------------------------------------------------------------------------------ back-projection


def test_back_projection_makes_the_estimate_agree_with_the_observation():
    """Irani and Peleg 1991: the simulated low-resolution image of the estimate goes to the given one."""
    d = build(scene(), degradation="gauss")
    y, scale = d["Xte"], 2
    low = lambda x: D.degrade(x, scale, "gauss")
    err = [float((low(x) - y).abs().mean()) for x in hsi_sr_ref.back_project(y, scale, low, 30)]
    assert (
        len(err) == 31
        and err[30] < 0.1 * err[0]
        and all(b <= a + 1e-7 for a, b in itertools.pairwise(err))
    )
    first = next(iter(hsi_sr_ref.back_project(y, scale, low, 0)))
    assert torch.equal(first, D.upsample(y, scale, "bicubic"))


def test_the_back_projection_reference_uses_the_known_kernel_and_validation(monkeypatch):
    d = build(scene(), degradation="airy", blur={"sigma": 1.5})
    ref = hsi_sr_ref.iterative_back_projection(d, core.sr_metrics)
    assert ref["name"] == "iterative_back_projection" and ref["iterations"] in hsi_sr_ref.STEPS
    bic = {k: core.sr_metrics(d["y" + k], D.upsample(d["X" + k], 2), 2) for k in ("va", "te")}
    assert ref["va"]["psnr"] > bic["va"]["psnr"] and ref["te"]["psnr"] > bic["te"]["psnr"]
    d["Xte"], d["yte"] = d["Xte"] * 0, d["yte"] * 0 + 0.5  # the test part does not choose
    again = hsi_sr_ref.iterative_back_projection(d, core.sr_metrics)
    assert again["iterations"] == ref["iterations"] and again["va"] == ref["va"]


def test_back_projection_stops_at_the_first_number_of_iterations_that_is_not_better(monkeypatch):
    d = build(scene(), degradation="airy", blur={"sigma": 1.5})
    seen, scores = [], {0: 1.0, 1: 2.0, 2: 3.0, 3: 2.5}

    def metrics(truth, estimate, scale):
        seen.append(len(truth))
        return {"score": scores.get(len(seen) - 1, 9.0)}

    ref = hsi_sr_ref.iterative_back_projection(d, metrics)
    assert ref["iterations"] == 2 and ref["va"] == {"score": 3.0}
    assert len(seen) == 5  # 0, 1, 2, 3 iterations on validation, then the test part once


def test_the_references_of_a_single_image_have_back_projection_with_a_record_per_tile():
    from dlnet import paired

    p = plugins.get_plugin("hsi_sr")
    d = build(scene(), degradation="gauss")
    refs = {r["name"]: r for r in p.reference(d)}
    ibp, bic = refs["iterative_back_projection"], refs["bicubic_interpolation"]
    assert next(iter(refs)) == "iterative_back_projection"  # the best one stands first
    for part in ("va", "te"):
        assert paired.score(ibp["samples"][part]) == pytest.approx(ibp[part]["psnr"], abs=1e-4)
        assert paired.compare([(ibp["samples"][part], bic["samples"][part])])["diff"] > 0


def test_the_module_is_the_one_of_the_package():
    assert plugins.get_plugin("hsi_sr").extra_files["hsi_sr_data.py"].samefile(hsi_sr_data.__file__)


def test_the_scaling_is_written_as_a_reader_writes_it():
    said = [D.scale_text({"lo": lo, "hi": 616}) for lo in (-27, 0, 12.5)]
    assert said == ["(x + 27) / 616", "x / 616", "(x - 12.5) / 616"]
