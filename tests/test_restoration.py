"""Image restoration (plugin `image_restoration`): the data, the noise, the metrics and the references."""

import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from scipy import ndimage, signal
from scipy.stats import bootstrap

from dlnet import core, paired
from dlnet import hsi_sr_data as D
from dlnet import restoration_data as R
from dlnet import restoration_ref as ref


def photos(n=8, side=48, channels=3, seed=0):
    """Smooth 8-bit images with edges."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:side, 0:side] / side
    out = np.empty((n, side, side, channels))
    for i in range(n):
        a, b, c = rng.uniform(2, 9, 3)
        base = 0.5 + 0.25 * np.sin(a * xx + b * yy) + 0.2 * (xx + yy > c / 6)
        out[i] = base[..., None] * rng.uniform(0.6, 1, channels)
    return (255 * out.clip(0, 1)).astype(np.uint8)


def scene(h=96, w=64, bands=9, seed=0):
    rng = np.random.default_rng(seed)
    smooth = ndimage.gaussian_filter(rng.random((h, w, 3)), (2, 2, 0))
    cube = smooth @ rng.random((3, bands)) + 0.2
    return (4000 * cube / cube.max()).astype(np.float32)


# ------------------------------------------------------------------------------------- noise


def test_white_noise_has_the_asked_level_on_the_0_255_scale():
    d = R.build(photos(10, 96), task="denoising", patch=32, noise_sigma="25")
    err = np.concatenate([(d["X" + p] - d["y" + p]).numpy().ravel() for p in ("va", "te")])
    assert err.std() * 255 == pytest.approx(25, rel=0.02) and abs(err.mean()) < 1e-3
    batch = d["Xtr"][torch.arange(len(d["Xtr"]))] - d["ytr"]
    assert batch.std() * 255 == pytest.approx(25, rel=0.02)
    assert (
        d["preprocess"]["hi"] == 255.0
    )  # an 8-bit image keeps its peak, whatever its largest value is


def test_values_of_another_range_take_the_level_relative_to_the_training_maximum():
    cube = scene()
    d = R.build(cube[None], task="denoising", patch=16, noise_sigma="25", degraded=None)
    hi = d["preprocess"]["hi"]
    assert hi == pytest.approx(float(d["ytr"].max()) * hi) and hi > 1000
    assert (d["Xte"] - d["yte"]).std() * 255 == pytest.approx(25, rel=0.03)


def test_noise_of_a_stated_snr():
    d = R.build(scene(160, 128)[None], task="denoising", patch=16, noise_snr=20.0)
    p = (d["ytr"] ** 2).mean((0, 2, 3))
    e = ((d["Xte"] - d["yte"]) ** 2).mean((0, 2, 3))
    assert np.allclose(10 * torch.log10(p / e), 20, atol=0.4)


def test_the_level_of_every_band_is_one_of_the_list():
    img = np.full((40, 300, 300), 0.5, np.float32)
    case = {"kind": "per-band", "levels": [10, 30, 50, 70]}
    out = D.corrupt(img, np.random.default_rng(0), case)
    got = (out - img).std((1, 2)) * 255
    want = np.array([10, 30, 50, 70])
    near = np.abs(got[:, None] - want).argmin(1)
    assert np.allclose(got, want[near], rtol=0.02) and set(near) == {0, 1, 2, 3}


@pytest.mark.parametrize("kind", ["stripes", "deadlines", "impulse"])
def test_structured_noise_hits_a_third_of_the_bands_at_the_documented_rate(kind):
    img = np.full((60, 200, 200), 0.5, np.float32)
    case = {"kind": kind, "levels": [1e-6]}  # only the structure is left
    out = D.corrupt(img, np.random.default_rng(1), case)
    hit = np.abs(out - img) > 1e-4
    bands = np.flatnonzero(hit.any((1, 2)))
    assert len(bands) == 20
    if kind == "impulse":
        rate = hit[bands].mean((1, 2))
        want = np.array([0.1, 0.3, 0.5, 0.7])
        assert np.abs(rate[:, None] - want).min(1).max() < 0.015
        assert set(np.unique(out[hit].round(3))) == {0.0, 1.0}
        assert out[hit].mean() == pytest.approx(0.5, abs=0.02)  # as much salt as pepper
        return
    columns = hit[bands].all(1)  # a whole column or nothing
    assert np.array_equal(columns, hit[bands].any(1))
    assert ((columns.mean(1) >= 0.05) & (columns.mean(1) <= 0.15)).all()
    if kind == "deadlines":
        assert (out[hit] == 0).all()
    else:
        off = (out - img)[bands][hit[bands]]
        assert np.abs(off).max() <= 0.2501 and np.abs(off).max() > 0.2


def test_the_mixture_gives_every_kind_its_own_third():
    img = np.full((30, 200, 200), 0.5, np.float32)
    out = D.corrupt(img, np.random.default_rng(2), {"kind": "mixture", "levels": [1e-6]})
    dead = (out == 0).all(1).any(1)
    salt = (out == 1).any((1, 2))
    stripe = (np.abs(out - img) > 1e-4).any((1, 2)) & ~dead & ~salt
    assert dead.sum() == salt.sum() == stripe.sum() == 10


def test_the_evaluation_noise_does_not_depend_on_the_seed_and_the_training_noise_is_new():
    cube = scene()[None]
    a = R.build(cube, task="denoising", patch=16, noise="mixture", seed=0)
    b = R.build(cube, task="denoising", patch=16, noise="mixture", seed=5)
    assert torch.equal(a["Xte"], b["Xte"]) and torch.equal(a["Xva"], b["Xva"])
    c = R.build(cube, task="denoising", patch=16, noise="mixture", place=1)
    assert not torch.equal(a["Xte"], c["Xte"])
    i = torch.arange(4)
    torch.manual_seed(3)
    one, two = a["Xtr"][i], a["Xtr"][i]
    assert not torch.equal(one, two)
    torch.manual_seed(3)
    assert torch.equal(one, a["Xtr"][i])  # a run repeats with its seed


def test_the_store_of_fresh_noise_behaves_like_a_tensor():
    d = R.build(photos(), task="denoising", patch=16)
    s = d["Xtr"]
    assert len(s) == len(d["ytr"]) and s.device.type == "cpu" and s.nbytes == d["ytr"].nbytes
    assert s.to("cpu") is s and s[[0]].dim() == 4 and tuple(s.shape) == tuple(d["ytr"].shape)
    assert np.array_equal(np.asarray(s), d["ytr"].numpy())  # without noise


@pytest.mark.parametrize(
    ("kw", "match"),
    [
        ({"noise": "snow"}, "unknown noise"),
        ({"noise_sigma": "ten"}, "--noise-sigma"),
        ({"noise_sigma": "-3"}, "--noise-sigma"),
        ({"noise_sigma": "10,20"}, "one number"),
        ({"noise_sigma": "10", "noise_snr": 20.0}, "one of them"),
        ({"noise": "stripes", "noise_snr": 20.0}, "--noise-snr"),
        ({"noise": "stripes"}, "at least 3 bands"),
        ({"degradation": "gauss"}, "--task deblurring"),
        ({"scale": 2}, "--task super_resolution"),
        ({"task": "deblurring"}, "--degrade"),
        ({"task": "super_resolution"}, "--scale"),
        ({"task": "inpainting"}, "unknown task"),
        ({"split": "tile"}, "--sr-split"),
        ({"stride": 0}, "--sr-stride"),
    ],
)
def test_refusals(kw, match):
    kw = {"task": "denoising", "patch": 16, "scale": 1, **kw}
    with pytest.raises(ValueError, match=match):
        R.build(photos(channels=1), **kw)


# ------------------------------------------------------------------------------ degradations


def test_a_kernel_of_one_pixel_gives_back_the_image():
    x = torch.rand(2, 3, 20, 24)
    for mode, blur in (("gauss", {"size": 1}), ("motion", {"length": 1}), ("bicubic", None)):
        assert torch.allclose(D.degrade(x, 1, mode, blur), x, atol=1e-6)


def test_motion_blur_is_a_line_of_the_asked_length_and_angle():
    k = D.blur_kernel("motion", 1, length=9, angle=0)
    assert (
        k.shape == (9, 9)
        and torch.allclose(k[4], torch.full((9,), 1 / 9))
        and k.sum() == pytest.approx(1)
    )
    assert torch.allclose(D.blur_kernel("motion", 1, length=9, angle=90), k.T, atol=1e-6)
    k = D.blur_kernel("motion", 1, length=15, angle=30).double()
    t = torch.arange(len(k)).double() - (len(k) - 1) / 2
    y, x = torch.meshgrid(t, t, indexing="ij")
    cxx, cyy, cxy = ((k * v).sum() for v in (x * x, y * y, x * y))
    angle = 0.5 * np.degrees(np.arctan2(float(2 * cxy), float(cxx - cyy)))
    assert angle == pytest.approx(30, abs=1)
    # variance of a uniform line of 15 pixels: (15^2 - 1) / 12; the anti-aliasing adds a little
    assert float(cxx + cyy) == pytest.approx((15**2 - 1) / 12, rel=0.08)
    even = D.blur_kernel("motion", 2, length=6, angle=0)
    assert len(even) % 2 == 0 and even.sum() == pytest.approx(1)


@pytest.mark.parametrize(
    ("mode", "blur", "match"),
    [
        ("motion", {"sigma": 2.0}, "--blur-length"),
        ("gauss", {"length": 5}, "--blur-length"),
        ("motion", {"length": 0.5}, "at least 1"),
    ],
)
def test_motion_refusals(mode, blur, match):
    with pytest.raises(ValueError, match=match):
        D.blur_params(mode, 1, blur)


def test_deblurring_blurs_the_whole_image_before_the_patches_are_cut():
    X = photos(6)
    d = R.build(
        X, task="deblurring", degradation="motion", blur={"length": 7, "angle": 20}, patch=16
    )
    i, r, c = d["tile_at"]["tr"][5]
    k = D.blur_kernel("motion", 1, length=7, angle=20, dtype=torch.float64).numpy()
    for ch in range(3):
        want = ndimage.convolve(X[i, :, :, ch] / 255.0, k, mode="mirror")
        assert np.allclose(d["Xtr"][5, ch], want[r : r + 16, c : c + 16], atol=1e-6)
    assert d["flips"] is False  # a flipped image would show another motion
    assert R.build(X, task="deblurring", degradation="gauss", patch=16)["flips"]


def test_super_resolution_of_colour_images():
    d = R.build(photos(6, 50), task="super_resolution", scale=3, patch=24)
    assert (
        d["shape"] == [3, 8, 8]
        and d["yte"].shape[2:] == (48, 48)
        and d["Xte"].shape[2:] == (16, 16)
    )
    m = R.metrics(d["yte"].numpy(), D.upsample(d["Xte"], 3).numpy(), 3)
    assert {"psnr", "ssim", "psnr_y", "rmse", "score"} == set(m)


# -------------------------------------------------------------------------- split and leakage


def test_whole_images_are_split_and_scored_whole():
    X = photos(10)
    d = R.build(X, task="denoising", patch=16)
    parts = {p: set(d["tile_at"][p][:, 0]) for p in ("tr", "va", "te")}
    assert [len(v) for v in parts.values()] == [6, 2, 2] and len(set.union(*parts.values())) == 10
    assert d["yte"].shape == (2, 3, 48, 48) and d["ytr"].shape == (6 * 9, 3, 16, 16)
    assert sorted(d["units"]["te"]) == sorted(parts["te"]) and d["info"]["split_by"] == "cube"
    assert np.allclose(d["yte"][0], X[d["tile_at"]["te"][0, 0]].transpose(2, 0, 1) / 255)


def test_a_group_stays_in_one_part():
    g = np.repeat(["a", "b", "c", "d", "e", "f"], 3)
    d = R.build(photos(18), task="denoising", patch=16, groups=g)
    parts = [set(g[d["tile_at"][p][:, 0]]) for p in ("tr", "va", "te")]
    assert not (parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
    assert len(np.unique(d["units"]["te"])) == len(parts[2]) and len(d["units"]["te"]) == 3 * len(
        parts[2]
    )
    with pytest.raises(ValueError, match="one group per image"):
        R.build(photos(6), task="denoising", patch=16, groups=g)
    with pytest.raises(ValueError, match="3 groups"):
        R.build(photos(6), task="denoising", patch=16, groups=np.repeat([0, 1], 3))


CASES = [
    ("denoising", {"noise": "mixture"}),
    ("deblurring", {"degradation": "motion", "blur": {"length": 9}, "noise_sigma": "5"}),
    ("super_resolution", {"scale": 2, "degradation": "gauss"}),
]


@pytest.mark.parametrize(("task", "kw"), CASES)
@pytest.mark.parametrize("many", [True, False])
def test_no_test_pixel_reaches_training(task, kw, many):
    x = np.stack([scene(seed=i) for i in range(6)]) if many else scene()[None]
    a = R.build(x, task=task, patch=16, **kw)
    y = x.copy()
    if many:
        for p in ("va", "te"):
            y[a["tile_at"][p][:, 0]] = 0.5 * y[a["tile_at"][p][:, 0]] + 9
    else:
        for r, c, h, w in a["info"]["regions"].values():
            y[:, r : r + h, c : c + w] = 0.5 * y[:, r : r + h, c : c + w] + 9
    b = R.build(y, task=task, patch=16, **kw)
    assert torch.equal(a["ytr"], b["ytr"]) and not torch.equal(a["yte"], b["yte"])
    assert np.array_equal(np.asarray(a["Xtr"]), np.asarray(b["Xtr"]))
    assert a["preprocess"] == b["preprocess"]
    i = torch.arange(len(a["ytr"]))
    torch.manual_seed(0)
    one = a["Xtr"][i]
    torch.manual_seed(0)
    assert torch.equal(one, b["Xtr"][i])


def test_one_image_without_room_for_regions_is_refused_with_the_next_step():
    with pytest.raises(ValueError, match="at least 5 images"):
        R.build(photos(1, 32), task="denoising", patch=16)
    with pytest.raises(ValueError, match="at least 5 images"):
        R.build(photos(2), task="denoising", patch=16, split="cube")
    with pytest.raises(
        ValueError, match="Give more images, or let `dlnet design` .* --sr-patch 24$"
    ):
        R.build(photos(1, 80), task="denoising", patch=32)
    assert R.build(photos(1, 80), task="denoising", patch=24)["info"]["split_by"] == "region"
    with pytest.raises(ValueError, match="Give more images$"):
        R.build(photos(1, 20), task="denoising", patch=16)


def test_small_images_make_the_patch_smaller_and_large_sets_are_thinned(monkeypatch):
    d = R.build(photos(6, 20), task="denoising", patch=32)
    assert d["shape"] == [3, 20, 20] and "20 x 20" in d["protocol"][1]
    monkeypatch.setattr(R, "MAX_TRAIN", 3 * 16 * 16 * 10)
    d = R.build(photos(10), task="denoising", patch=16)
    assert len(d["ytr"]) == 10 and "10 of 54" in " ".join(d["protocol"])
    monkeypatch.setattr(R, "MAX_EVAL", 2 * 40 * 40)
    d = R.build(photos(10), task="denoising", patch=16)
    assert d["yte"].shape[2:] == (40, 40) and "middle 40 x 40" in " ".join(d["protocol"])


def test_invalid_values_of_a_cube_are_left_out_and_nan_in_a_photo_is_refused():
    x = scene()
    x[50, 30, 2] = np.nan
    d = R.build(x[None], task="denoising", patch=16)
    assert d["info"]["invalid"] and "Invalid values" in " ".join(d["protocol"])
    many = np.stack([scene(seed=i) for i in range(6)])
    many[:, 3, 3] = np.nan
    with pytest.raises(ValueError, match="no test tile"):
        R.build(many, task="denoising", patch=16)
    bad = photos(6).astype(np.float32)
    bad[0, 0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        R.build(bad, task="denoising", patch=16)


def test_real_pairs_are_used_as_they_are():
    X = photos(8)
    noisy = (X + np.random.default_rng(0).normal(0, 9, X.shape)).astype(np.float32)
    d = R.build(X, noisy, task="denoising", patch=16)
    i = d["tile_at"]["te"][0, 0]
    assert np.allclose(d["Xte"][0], noisy[i].transpose(2, 0, 1) / 255) and torch.is_tensor(d["Xtr"])
    assert "real pairs" in " ".join(d["protocol"])
    for kw, match in (({"noise_sigma": "5"}, "simulate"), ({"task": "super_resolution", "scale": 2}, "same size"),
                      ({"task": "deblurring", "degradation": "gauss"}, "simulate")):  # fmt: skip
        with pytest.raises(ValueError, match=match):
            R.build(X, noisy, **{"task": "denoising", "patch": 16, **kw})
    with pytest.raises(ValueError, match="same shape"):
        R.build(X, noisy[:, :-1], task="denoising", patch=16)
    noisy[0, 0, 0, 0] = np.inf
    with pytest.raises(ValueError, match="NaN"):
        R.build(X, noisy, task="denoising", patch=16)
    d = R.build(X, X, task="deblurring", patch=16)  # nothing known about the blur
    assert "real pairs" in " ".join(d["protocol"])


# ------------------------------------------------------------------------------------ metrics


def _ssim_scipy(t, p):
    """Wang et al. 2004 with their 11 x 11 Gaussian window, by scipy."""
    g = np.exp(-(np.arange(-5, 6) ** 2) / (2 * 1.5**2))
    w = np.outer(g, g) / g.sum() ** 2
    f = lambda x: signal.convolve2d(x, w, mode="valid")
    mt, mp = f(t), f(p)
    vt, vp, cov = f(t * t) - mt**2, f(p * p) - mp**2, f(t * p) - mt * mp
    c1, c2 = 0.01**2, 0.03**2
    return (((2 * mt * mp + c1) * (2 * cov + c2)) / ((mt**2 + mp**2 + c1) * (vt + vp + c2))).mean()


def test_metrics_of_images_against_scipy():
    rng = np.random.default_rng(0)
    t = rng.random((4, 3, 24, 30))
    p = t + rng.normal(0, np.array([0.02, 0.05, 0.1, 0.2])[:, None, None, None], t.shape)
    m = R.metrics(t, p)
    each = [10 * np.log10(1 / ((a - b) ** 2).mean()) for a, b in zip(t, p, strict=True)]
    assert (
        m["psnr"] == m["score"] == pytest.approx(np.mean(each))
    )  # not the PSNR of the pooled error
    want = np.mean([_ssim_scipy(t[i, c], p[i, c]) for i in range(4) for c in range(3)])
    assert m["ssim"] == pytest.approx(want, abs=1e-9) and "sam" not in m and "psnr_y" not in m
    assert np.allclose(R.per_image(t, p)["psnr"], each)
    luma = lambda x: (65.481 * x[0] + 128.553 * x[1] + 24.966 * x[2] + 16) / 255
    y = [
        10 * np.log10(1 / ((luma(a) - luma(b))[2:-2, 2:-2] ** 2).mean())
        for a, b in zip(t, p, strict=True)
    ]
    assert R.metrics(t, p, 2)["psnr_y"] == pytest.approx(np.mean(y))
    assert 0 < R.metrics(t[..., :7, :7], p[..., :7, :7])["ssim"] < 1  # smaller than the window


def test_metrics_of_cubes():
    rng = np.random.default_rng(1)
    t = rng.random((3, 8, 16, 16)) + 0.2
    p = t + rng.normal(0, np.linspace(0.01, 0.1, 8)[None, :, None, None], t.shape)
    m = R.metrics(t, p)
    band = 10 * np.log10(1 / ((t - p) ** 2).mean((2, 3)))
    assert m["psnr"] == pytest.approx(band.mean())
    cos = (t * p).sum(1) / np.linalg.norm(t, axis=1) / np.linalg.norm(p, axis=1)
    assert m["sam"] == pytest.approx(np.degrees(np.arccos(cos)).mean())
    ergas = [
        100 * np.sqrt(np.mean(((a - b) ** 2).mean((1, 2)) / a.mean((1, 2)) ** 2))
        for a, b in zip(t, p, strict=True)
    ]
    assert m["ergas"] == pytest.approx(np.mean(ergas))
    assert R.metrics(t, 3 * t)["sam"] == pytest.approx(0, abs=1e-5)
    assert R.metrics(np.zeros_like(t), p)["sam"] == 0.0  # no angle where there is no spectrum


# --------------------------------------------------------------------------------- references


def test_total_variation_keeps_the_mean_and_solves_its_problem():
    x = torch.rand(2, 3, 20, 22, dtype=torch.float64)
    u = ref.total_variation(x, 0.1, 300)
    assert torch.allclose(u.mean((2, 3)), x.mean((2, 3)))
    energy = lambda v: ref.tv(v) + ((v - x) ** 2).sum() / (2 * 0.1)
    best = energy(u)
    for _ in range(20):  # a minimum: every step away costs
        assert energy(u + 0.01 * torch.randn_like(u)) > best
    assert energy(u) < energy(x) and torch.allclose(ref.total_variation(x, 1e-9, 5), x, atol=1e-6)


def test_total_variation_of_a_step_is_the_closed_form():
    """A step of height 1 in a strip of 2 n columns: both sides move by weight / n towards each other."""
    x = torch.zeros(1, 1, 8, 20, dtype=torch.float64)
    x[..., 10:] = 1
    u = ref.total_variation(x, 0.5, 4000)
    assert u[..., :10] == pytest.approx(0.05, abs=2e-3) and u[..., 10:] == pytest.approx(
        0.95, abs=2e-3
    )


def test_non_local_means_is_its_formula():
    rng = np.random.default_rng(0)
    x = rng.random((2, 9, 10))
    got = ref.non_local_means(torch.from_numpy(x)[None], 0.4, patch=3, window=5)[0].numpy()
    pad = np.pad(x, ((0, 0), (3, 3), (3, 3)), mode="reflect")
    want = np.empty_like(x)
    cut = lambda r, c: pad[:, r - 1 : r + 2, c - 1 : c + 2]
    for r in range(9):
        for c in range(10):
            i, j = r + 3, c + 3
            w, v = [], []
            for dr in range(-2, 3):
                for dc in range(-2, 3):
                    if dr or dc:
                        w.append(np.exp(-((cut(i, j) - cut(i + dr, j + dc)) ** 2).mean() / 0.4**2))
                        v.append(pad[:, i + dr, j + dc])
            w.append(max(w))
            v.append(pad[:, i, j])
            want[:, r, c] = np.average(v, axis=0, weights=w)
    assert np.allclose(got, want)


@pytest.mark.parametrize(
    ("mode", "blur"), [("gauss", {"sigma": 0.7, "size": 5}), ("moffat", {"sigma": 0.6, "size": 5})]
)
def test_wiener_without_noise_inverts_an_invertible_blur(mode, blur):
    x = torch.rand(1, 2, 24, 31, dtype=torch.float64)
    k = D.blur_kernel(mode, 1, **blur, dtype=torch.float64)
    assert torch.allclose(ref.wiener(D.degrade(x, 1, mode, blur), k, 0.0), x, atol=1e-6)


def test_wiener_and_richardson_lucy_sharpen_a_blurred_image():
    x = torch.from_numpy(photos(2)[..., :1]).permute(0, 3, 1, 2).double() / 255
    blur = {"length": 9, "angle": 30}
    y = D.degrade(x, 1, "motion", blur)
    k = D.blur_kernel("motion", 1, **blur, dtype=torch.float64)
    before = R.metrics(x.numpy(), y.numpy())["psnr"]
    assert R.metrics(x.numpy(), ref.wiener(y, k, 1e-3).numpy())["psnr"] > before + 1
    *_, est = ref.richardson_lucy(y, lambda v: D.degrade(v, 1, "motion", blur), 30)
    assert R.metrics(x.numpy(), est.numpy())["psnr"] > before + 1 and est.min() >= 0


def _names(d):
    out = ref.references(d)
    for r in out:
        assert set(r) >= {"name", "va", "te", "seconds"} and np.isfinite(r["te"]["score"])
    return {r["name"]: r for r in out}


def test_every_task_has_the_references_that_know_its_degradation():
    noise = {"gaussian_smoothing", "median_filter", "total_variation", "non_local_means"}
    r = _names(R.build(photos(10), task="denoising", patch=16))
    assert set(r) == {"degraded_input"} | noise
    assert all(r[n]["te"]["psnr"] > r["degraded_input"]["te"]["psnr"] + 2 for n in noise)
    r = _names(R.build(scene()[None], task="denoising", patch=16, noise_sigma="1"))
    assert set(r) == {"degraded_input", "lowrank_projection"} | noise
    assert r["lowrank_projection"]["parameter"] == 3  # the scene mixes three spectra
    assert max(r, key=lambda n: r[n]["va"]["score"]) == "lowrank_projection"
    X = photos(8)
    assert (
        set(_names(R.build(X, X.astype(np.float32) + 3, task="deblurring", patch=16)))
        == {"degraded_input"} | noise
    )
    r = _names(R.build(X, task="deblurring", degradation="gauss", noise_sigma="1", patch=16))
    assert set(r) == {"degraded_input", "wiener", "richardson_lucy"}
    assert r["wiener"]["te"]["psnr"] > r["degraded_input"]["te"]["psnr"]
    r = _names(R.build(X, task="super_resolution", scale=2, patch=16))
    assert set(r) == {f"{k}_interpolation" for k in ("nearest", "bilinear", "bicubic")} | {
        "iterative_back_projection"
    }


# ----------------------------------------------------------------------------- files, prediction


def test_files(tmp_path):
    X = photos(6)
    f = tmp_path / "a.npz"
    np.savez(f, X=X[..., 0])
    clean, bad, groups = R.read(f, {})
    assert (
        clean.shape == (6, 48, 48, 1) and clean.dtype == np.uint8 and bad is None and groups is None
    )
    np.savez(f, clean=X, noisy=X, video=np.arange(6))
    clean, bad, groups = R.read(f, {"group_key": "video"})
    assert bad.shape == clean.shape and list(groups) == list(range(6))
    np.savez(f, input=X, target=X)
    assert R.read(f, {})[1] is not None
    np.savez(f, a=X, b=X)
    assert (
        R.read(f, {"x_key": "a", "y_key": "b"})[1] is not None
        and R.read(f, {"x_key": "a"})[1] is None
    )
    np.savez(f, cube=scene())
    assert R.read(f, {"cube_key": "cube"})[0].shape == (1, 96, 64, 9)
    np.save(tmp_path / "c.npy", scene())
    assert R.read(tmp_path / "c.npy", {})[0].shape == (1, 96, 64, 9)
    for arrays, keys, match in (
        ({"a": X}, {}, "need images"), ({"X": X}, {"x_key": "q"}, "not found"), ({"X": X[0, 0]}, {}, "shape"),
        ({"X": X.transpose(0, 3, 1, 2)}, {}, "channels first"), ({"X": X.astype(complex)}, {}, "numbers"),
        ({"noisy": X}, {}, "clean"), ({"X": X}, {"group_key": "g"}, "not found"),
    ):  # fmt: skip
        np.savez(f, **arrays)
        with pytest.raises(ValueError, match=match):
            R.read(f, keys)
    with pytest.raises(ValueError, match="unsupported file type"):
        R.read(tmp_path / "x.png", {})


def test_the_config_repeats_the_data(tmp_path):
    f = tmp_path / "s.npy"
    np.save(f, scene())
    d = R.build(*R.read(f, {})[:2], task="denoising", patch=16, noise="stripes", place=2)
    dc = {"patch": 16, "scale": 1, "task": "denoising", "protocol": d["options"]}
    e = R.from_config(f, {}, dc, seed=0)
    assert all(torch.equal(d[k], e[k]) for k in ("Xva", "Xte", "ytr", "yte"))
    assert d["protocol"] == e["protocol"] and d["preprocess"] == e["preprocess"]


@pytest.mark.parametrize("scale", [1, 2])
@pytest.mark.parametrize("size", [(12, 20), (300, 40), (270, 300)])
def test_images_of_any_size_are_cut_and_put_together_again(scale, size):
    pre = {"scale": scale, "lo": 0.0, "hi": 255.0, "bands": 3, "tile": (16, 16)}
    x = np.random.default_rng(0).integers(0, 256, (2, *size, 3)).astype(np.float32)
    s = R.Images(x, pre)
    out = s.restore(lambda w: D.upsample(w.x, scale, "nearest"))
    whole = (max(size[0], 16), size[1])  # a side below the training tile is filled up
    assert (s.side == whole) == (size[0] * size[1] * scale**2 <= D.WINDOW)  # else large windows
    assert len(s) == 2 and s[:1].shape == (1, 3, *size)
    assert np.allclose(out, x.repeat(scale, 1).repeat(scale, 2), atol=1e-3)
    with pytest.raises(ValueError, match="3 channel"):
        R.Images(x[..., :1], pre)


def test_the_file_to_restore(tmp_path, capsys):
    pre = {"scale": 1, "lo": 0.0, "hi": 255.0, "bands": 3}
    X, f = photos(2), tmp_path / "a.npz"
    np.savez(f, noisy=X, clean=X)
    x, truth = R.read_input(f, {}, pre)
    assert x.shape == truth.shape == (2, 48, 48, 3)
    np.savez(f, X=X)
    assert R.read_input(f, {}, pre)[1] is None
    np.savez(f, mine=X)
    assert R.read_input(f, {"x_key": "mine"}, pre)[0].shape == X.shape
    with pytest.raises(ValueError, match="need the degraded image"):
        R.read_input(f, {}, pre)
    np.save(tmp_path / "b.npy", X[0])
    assert R.read_input(tmp_path / "b.npy", {}, pre)[0].shape == (1, 48, 48, 3)
    grey = {**pre, "bands": 1}
    np.save(tmp_path / "b.npy", X[..., 0])
    assert R.read_input(tmp_path / "b.npy", {}, grey)[0].shape == (2, 48, 48, 1)
    np.save(tmp_path / "b.npy", X[0, ..., 0])
    assert R.read_input(tmp_path / "b.npy", {}, grey)[0].shape == (1, 48, 48, 1)
    bad = X.astype(np.float32)
    bad[0, 0] = np.nan
    np.save(tmp_path / "b.npy", bad)
    with pytest.raises(ValueError, match="NaN"):
        R.read_input(tmp_path / "b.npy", {}, pre)
    np.save(tmp_path / "b.npy", X[0, 0])
    with pytest.raises(ValueError, match="3 channel"):
        R.read_input(tmp_path / "b.npy", {}, pre)


class _FakeImage:
    """The two calls of Pillow that are used."""

    def __init__(self, a):
        self.a, self.mode = np.asarray(a), "RGB" if np.ndim(a) == 3 else "L"

    def convert(self, mode):
        return _FakeImage(self.a if mode == self.mode else np.repeat(self.a[..., None], 3, -1))

    def __array__(self, dtype=None, copy=None):
        return self.a

    def save(self, path):
        with open(path, "wb") as f:
            np.save(f, self.a)


def test_pictures_are_read_and_written_with_pillow(tmp_path, monkeypatch):
    import sys

    f = tmp_path / "p.png"
    with open(f, "wb") as h:
        np.save(h, photos(1)[0])
    fake = types.SimpleNamespace(open=lambda p: _FakeImage(np.load(p)), fromarray=_FakeImage)
    monkeypatch.setitem(sys.modules, "PIL", types.SimpleNamespace(Image=fake))
    pre = {"scale": 1, "lo": 0.0, "hi": 255.0, "bands": 3}
    x, _ = R.read_input(f, {}, pre)
    assert np.array_equal(x[0], photos(1)[0])
    x, _ = R.read_input(f, {}, {**pre, "hi": 1.0})  # trained on numbers from 0 to 1
    assert np.allclose(x[0], photos(1)[0] / 255.0)
    with pytest.raises(ValueError, match="5 bands"):
        R.read_input(f, {}, {**pre, "bands": 5})
    R.write(tmp_path / "o.png", x, {**pre, "hi": 1.0})
    with open(tmp_path / "o.png", "rb") as h:
        assert np.array_equal(np.load(h), photos(1)[0])
    R.write(tmp_path / "o.png", x[..., :1], {**pre, "hi": 1.0})
    with pytest.raises(ValueError, match="one image"):
        R.write(tmp_path / "o.png", np.concatenate([x, x]), pre)
    R.write(tmp_path / "o.npy", x, pre)
    assert np.load(tmp_path / "o.npy").shape == x.shape
    R.write(tmp_path / "o.npz", x, pre)
    assert np.load(tmp_path / "o.npz")["restored"].shape == x.shape
    monkeypatch.setitem(sys.modules, "PIL", None)
    with pytest.raises(ValueError, match="pip install pillow"):
        R.read_input(f, {}, pre)


def test_references_of_enlarged_images_compare_the_same_middle():
    """The parameter is chosen on the middle of large images: the small and the large one must show the same part."""
    d = R.build(photos(5, 224), task="super_resolution", scale=2, patch=32)
    r = _names(d)
    assert r["bicubic_interpolation"]["te"]["psnr"] > r["nearest_interpolation"]["te"]["psnr"]
    part, small = ref._middle(d["Xva"], 2)
    want = d["yva"][part].unfold(2, 2, 2).unfold(3, 2, 2).mean((-1, -2))
    assert small.shape == want.shape and (small - want).abs().max() < 0.05


def test_the_truth_of_a_prediction(tmp_path):
    X, pre = photos(2), {"scale": 1, "lo": 0.0, "hi": 255.0, "bands": 3}
    np.savez(tmp_path / "t.npz", noisy=X // 2, clean=X)
    assert np.array_equal(R.read_truth(tmp_path / "t.npz", {}, pre), X)
    np.savez(tmp_path / "x.npz", X=X)
    assert np.array_equal(R.read_truth(tmp_path / "x.npz", {}, pre), X)
    np.save(tmp_path / "x.npy", X)
    assert np.array_equal(R.read_truth(tmp_path / "x.npy", {}, pre), X)
    np.savez(tmp_path / "n.npz", noisy=X)
    with pytest.raises(ValueError, match="clean images as the array"):
        R.read_truth(tmp_path / "n.npz", {}, pre)
    assert R.score(X, X, pre)["ssim"] == pytest.approx(1)
    with pytest.raises(ValueError, match="differ in shape"):
        R.score(X, X[:, :20], pre)


def test_a_group_array_needs_an_npz(tmp_path):
    np.save(tmp_path / "c.npy", scene())
    with pytest.raises(ValueError, match="--group-key names an array"):
        R.read(tmp_path / "c.npy", {"group_key": "who"})


# ------------------------------------------------------------------- the paired comparison


@pytest.mark.parametrize(("bands", "scale"), [(3, 1), (3, 2), (6, 1)])
def test_the_statistics_of_the_images_give_the_score(bands, scale):
    """The score is the mean of one PSNR per image; the PSNR of the pooled error is another number."""
    rng = np.random.default_rng(4)
    y = rng.random((14, bands, 16, 16), dtype=np.float32)
    level = np.linspace(0.02, 0.3, 14)[:, None, None, None]  # easy and hard images
    a, b = (y + rng.normal(0, 1, y.shape) * level * f for f in (1.0, 1.1))
    sa, sb = (core.image_stats(y, p, scale) for p in (a, b))
    want = core.compute_metrics(y, a, "restoration", "psnr", scale)["score"]
    assert paired.score(sa) == pytest.approx(want, abs=1e-9)
    assert abs(paired.score(core.sample_stats(y, a, "psnr")) - want) > 1
    one = {"units": None, "unit": "image"}
    res = paired.compare([({**sa, **one}, {**sb, **one})])
    each = R.per_image(y, a, scale)["psnr"] - R.per_image(y, b, scale)["psnr"]
    assert res["diff"] == pytest.approx(each.mean()) and res["units"] == 14
    assert (res["better_on"], res["worse_on"]) == ((each > 0).sum(), (each < 0).sum())
    # the interval is that of a mean: SciPy's bootstrap of the differences, with the same quantiles
    low, high = paired.quantiles(14)
    ref_ = bootstrap((each,), np.mean, confidence_level=high - low, method="percentile",
                     n_resamples=4000, random_state=1).confidence_interval  # fmt: skip
    spread = ref_.high - ref_.low
    assert (res["low"], res["high"]) == pytest.approx((ref_.low, ref_.high), abs=0.1 * spread)


@pytest.mark.parametrize("task", ["denoising", "deblurring", "super_resolution"])
def test_every_reference_keeps_what_it_did_on_every_image(task):
    kw = {"degradation": "gauss"} if task == "deblurring" else {}
    if task == "super_resolution":
        kw = {"scale": 2}
    groups = np.repeat(np.arange(6), 2)
    d = R.build(photos(12, 24), task=task, patch=16, groups=groups, **kw)
    for row in ref.references(d):
        for part in ("va", "te"):
            st = row["samples"][part]
            assert paired.score(st) == pytest.approx(row[part]["score"], abs=1e-9)
            assert st["unit"] == "group" and len(st["units"]) == len(d["y_raw"][part])
            assert len(np.unique(st["units"])) < len(st["units"])


def test_fresh_noise_of_no_image_is_no_image():
    """The zero-cost proxies ask for batches that a set of a few pictures does not have."""
    noisy = R.FreshNoise(torch.zeros(3, 1, 8, 8), {"kind": "white", "std": 0.1})
    assert noisy[torch.arange(0)].shape == (0, 1, 8, 8) and noisy[torch.arange(2)].std() > 0
