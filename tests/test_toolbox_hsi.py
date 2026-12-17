"""Hand-computed and analytical tests for dlnet.toolbox.hsi functions."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest


def test_read_cube_npy_mat_and_headers(tmp_path):
    from scipy.io import savemat

    from dlnet.toolbox.hsi import read_cube

    cube = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4)

    # .npy without header
    npy_path = tmp_path / "scene.npy"
    np.save(npy_path, cube)
    arr, meta = read_cube(npy_path)
    assert arr.dtype == np.float32
    assert arr.shape == (2, 3, 4)
    np.testing.assert_allclose(arr, cube.astype(np.float32))
    assert meta == {}

    # .npy with ENVI .hdr header (multiline braced values + comments + scalars)
    hdr_path = tmp_path / "scene.hdr"
    hdr_path.write_text(
        "ENVI\n"
        "; comment line\n"
        "samples = 3\n"
        "lines = 2\n"
        "bands = 4\n"
        "wavelength units = Nanometers\n"
        "wavelength = {\n"
        "  450.0, 550.0,\n"
        "  660.0, 850.0 }\n"
        "band names = {B1, B2, B3, B4}\n"
        "empty_braces = {}\n",
        encoding="utf-8",
    )
    arr2, meta2 = read_cube(npy_path, header=hdr_path)
    assert arr2.shape == (2, 3, 4)
    assert meta2["wavelength"] == [450.0, 550.0, 660.0, 850.0]
    assert meta2["band names"] == ["B1", "B2", "B3", "B4"]
    assert meta2["wavelength units"] == "Nanometers"
    assert meta2["empty_braces"] == []

    # .mat single 3D array + JSON header
    mat_path = tmp_path / "scene.mat"
    savemat(mat_path, {"cube": cube, "gt": np.zeros((2, 3), dtype=np.int32)})
    json_hdr = tmp_path / "scene.json"
    json_hdr.write_text(json.dumps({"wavelength": [450, 550, 660, 850]}), encoding="utf-8")
    arr3, meta3 = read_cube(mat_path, header=json_hdr)
    np.testing.assert_allclose(arr3, cube.astype(np.float32))
    assert meta3 == {"wavelength": [450, 550, 660, 850]}

    # .mat with two 3D arrays requires explicit key
    mat_multi = tmp_path / "multi.mat"
    savemat(mat_multi, {"a": cube, "b": cube + 1.0})
    with pytest.raises(ValueError, match="multiple 3D"):
        read_cube(mat_multi)
    arr_b, _ = read_cube(mat_multi, key="b")
    np.testing.assert_allclose(arr_b, (cube + 1.0).astype(np.float32))
    with pytest.raises(ValueError, match="not found"):
        read_cube(mat_multi, key="missing")

    # Error cases
    bad_ext = tmp_path / "scene.txt"
    bad_ext.write_text("hi", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported"):
        read_cube(bad_ext)

    bad_ndim = tmp_path / "flat.npy"
    np.save(bad_ndim, np.zeros((4, 4)))
    with pytest.raises(ValueError, match="3D"):
        read_cube(bad_ndim)

    bad_hdr = tmp_path / "scene.yaml"
    bad_hdr.write_text("a: 1", encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported header"):
        read_cube(npy_path, header=bad_hdr)

    bad_json = tmp_path / "list.json"
    bad_json.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="JSON object"):
        read_cube(npy_path, header=bad_json)


def test_colorize_rgb_cir_false_color_and_stretch():
    from dlnet.toolbox.hsi import colorize

    # 2x2 cube with 5 bands at [450, 550, 660, 850, 1650] nm
    wls = np.array([450.0, 550.0, 660.0, 850.0, 1650.0])
    cube = np.zeros((2, 2, 5), dtype=np.float32)
    cube[:, :, 0] = [[0.0, 1.0], [0.5, 0.5]]  # Blue (450)
    cube[:, :, 1] = [[0.0, 2.0], [1.0, 1.0]]  # Green (550)
    cube[:, :, 2] = [[0.0, 4.0], [2.0, 2.0]]  # Red (660)
    cube[:, :, 3] = [[0.0, 10.0], [10.0, 0.0]]  # NIR (850)
    cube[:, :, 4] = [[5.0, 5.0], [5.0, 5.0]]  # SWIR (1650, constant)

    # RGB without percentile clip (min-max): Red=band 2, Green=band 1, Blue=band 0
    rgb = colorize(cube, mode="rgb", wavelengths=wls, stretch=None)
    assert rgb.dtype == np.float32
    assert rgb.shape == (2, 2, 3)
    np.testing.assert_allclose(rgb[0, 1], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(rgb[1, 0], [0.5, 0.5, 0.5])

    # CIR: NIR (band 3) -> R, Red (band 2) -> G, Green (band 1) -> B
    cir = colorize(cube, mode="cir", wavelengths=wls, stretch=None)
    np.testing.assert_allclose(cir[1, 0], [1.0, 0.5, 0.5])
    np.testing.assert_allclose(cir[1, 1], [0.0, 0.5, 0.5])

    # False color: SWIR (constant -> 0.0) -> R, NIR -> G, Red -> B
    fc = colorize(cube, mode="false_color", wavelengths=wls, stretch=None)
    np.testing.assert_allclose(fc[:, :, 0], 0.0)
    np.testing.assert_allclose(fc[0, 1, 1], 1.0)

    # Explicit bands + percentile stretch
    custom = colorize(cube, bands=(3, 2, 0), stretch=(2.0, 98.0))
    assert custom.min() >= 0.0 and custom.max() <= 1.0

    # Fallback without wavelengths for all modes
    for mode in ("rgb", "cir", "false_color"):
        out = colorize(cube, mode=mode)
        assert out.shape == (2, 2, 3)

    # Validation errors
    with pytest.raises(ValueError, match="mode"):
        colorize(cube, mode="unknown")
    with pytest.raises(ValueError, match="bands"):
        colorize(cube, bands=(0, 1))
    with pytest.raises(ValueError, match="out of range"):
        colorize(cube, bands=(0, 1, 9))
    with pytest.raises(ValueError, match="stretch"):
        colorize(cube, stretch=(90.0, 10.0))
    with pytest.raises(ValueError, match="wavelengths"):
        colorize(cube, wavelengths=[450.0, 550.0])


def test_select_and_resample_bands():
    from dlnet.toolbox.hsi import resample_bands, select_bands

    wls = np.array([400.0, 600.0, 800.0])
    # Linear ramp spectrum f(w) = 2*w + 10 for every pixel
    cube = np.broadcast_to(2.0 * wls + 10.0, (2, 2, 3)).copy()

    # select_bands by indices, bool mask, and wavelength range
    sel_idx = select_bands(cube, indices=[0, 2])
    assert sel_idx.shape == (2, 2, 2)
    np.testing.assert_allclose(sel_idx[0, 0], [810.0, 1610.0])

    sel_mask = select_bands(cube, indices=np.array([False, True, True]))
    np.testing.assert_allclose(sel_mask[0, 0], [1210.0, 1610.0])

    sel_wl = select_bands(cube, wavelengths=wls, wl_range=(500.0, 800.0))
    np.testing.assert_allclose(sel_wl[0, 0], [1210.0, 1610.0])

    # select_bands errors
    with pytest.raises(ValueError, match="provide either"):
        select_bands(cube)
    with pytest.raises(ValueError, match="wavelengths"):
        select_bands(cube, wl_range=(500.0, 700.0))
    with pytest.raises(ValueError, match="length"):
        select_bands(cube, wavelengths=[400.0, 600.0], wl_range=(500.0, 700.0))
    with pytest.raises(ValueError, match="length"):
        select_bands(cube, indices=np.array([True, False]))
    with pytest.raises(ValueError, match="no bands"):
        select_bands(cube, wavelengths=wls, wl_range=(900.0, 1000.0))
    with pytest.raises(ValueError, match="out of range"):
        select_bands(cube, indices=[0, 5])

    # resample_bands linear: exact on affine function
    res_lin = resample_bands(cube, wls, [500.0, 700.0], method="linear")
    assert res_lin.shape == (2, 2, 2)
    np.testing.assert_allclose(res_lin[0, 0], [1010.0, 1410.0], atol=1e-6)

    # resample_bands gaussian: constant spectrum stays constant
    const_cube = np.full((2, 2, 3), 7.5, dtype=np.float64)
    res_gauss = resample_bands(const_cube, wls, [500.0, 700.0], method="gaussian", fwhm=50.0)
    np.testing.assert_allclose(res_gauss, 7.5, atol=1e-6)

    # resample_bands errors
    with pytest.raises(ValueError, match="match"):
        resample_bands(cube, [400.0, 600.0], [500.0])
    with pytest.raises(ValueError, match="strictly increasing"):
        resample_bands(cube, [600.0, 400.0, 800.0], [500.0])
    with pytest.raises(ValueError, match="non-empty"):
        resample_bands(cube, wls, [])
    with pytest.raises(ValueError, match="method"):
        resample_bands(cube, wls, [500.0], method="cubic")
    with pytest.raises(ValueError, match="fwhm"):
        resample_bands(cube, wls, [500.0], method="gaussian", fwhm=-5.0)


def test_pca_hand_computed_orthogonal_axes():
    from dlnet.toolbox.hsi import pca

    # Construct 4x4=16 pixels along orthogonal unit vectors u1=(3/5, 4/5, 0), u2=(-4/5, 3/5, 0)
    # with zero-mean amplitudes t (var = 100) and s (var = 1), orthogonal to each other.
    u1 = np.array([0.6, 0.8, 0.0])
    u2 = np.array([-0.8, 0.6, 0.0])
    t = np.array([-10.0, 10.0] * 8)
    s = np.array([-1.0, -1.0, 1.0, 1.0] * 4)
    pts = np.outer(t, u1) + np.outer(s, u2) + np.array([1.0, 2.0, 3.0])
    cube = pts.reshape(4, 4, 3)

    scores, comps, evr = pca(cube, n_components=2)
    assert scores.shape == (4, 4, 2)
    assert comps.shape == (2, 3)
    np.testing.assert_allclose(evr, [100.0 / 101.0, 1.0 / 101.0], atol=1e-12)
    # Reconstruction from 2 components is exact
    recon = scores.reshape(-1, 2) @ comps + pts.mean(axis=0)
    np.testing.assert_allclose(recon, pts, atol=1e-10)

    # Default n_components keeps all B bands
    scores_all, comps_all, evr_all = pca(cube)
    assert scores_all.shape == (4, 4, 3)
    assert comps_all.shape == (3, 3)
    np.testing.assert_allclose(evr_all.sum(), 1.0, atol=1e-12)

    # Constant cube has zero variance and zero evr (no NaN)
    _, _, evr_zero = pca(np.ones((2, 2, 3)))
    np.testing.assert_allclose(evr_zero, [0.0, 0.0, 0.0])

    # Invalid n_components
    with pytest.raises(ValueError, match="n_components"):
        pca(cube, n_components=0)
    with pytest.raises(ValueError, match="n_components"):
        pca(cube, n_components=4)


def test_mnf_snr_ordering_and_exact_generalized_eigenvalues():
    from dlnet.toolbox.hsi import mnf

    # 1. Exact hand-computed generalized eigenvalues with known diagonal covariances
    # Data: band 0 has var 10, band 1 has var 4 (uncorrelated). Noise cov = diag(2, 1).
    # Generalized eigenvalues of (Sigma_D, Sigma_N) are 10/2 = 5.0 and 4/1 = 4.0.
    t = np.array([-math.sqrt(10.0), math.sqrt(10.0)] * 8)
    s = np.array([-2.0, -2.0, 2.0, 2.0] * 4)
    # Sample covariance with ddof=1 scales by N/(N-1) = 16/15
    cube_exact = np.stack([t, s], axis=1).reshape(4, 4, 2)
    noise_cov = np.diag([2.0, 1.0])
    trans, mat, eigvals = mnf(cube_exact, noise_cov=noise_cov)
    assert trans.shape == (4, 4, 2)
    assert mat.shape == (2, 2)
    scale = 16.0 / 15.0
    np.testing.assert_allclose(eigvals, [5.0 * scale, 4.0 * scale], atol=1e-10)

    # 2. Spatial shift-difference noise estimator separates smooth signal from white noise
    rng = np.random.default_rng(42)
    h, w = 16, 16
    yy, xx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    signal = np.sin(2.0 * np.pi * xx) + np.cos(2.0 * np.pi * yy)
    noise1 = rng.normal(0.0, 1.0, size=(h, w))
    noise2 = rng.normal(0.0, 1.0, size=(h, w))
    cube_syn = np.stack([signal + 0.05 * noise1, noise2, 0.3 * signal + 0.5 * noise1], axis=-1)
    m_scores, _, m_eigs = mnf(cube_syn, n_components=2)
    assert m_scores.shape == (h, w, 2)
    assert m_eigs[0] > m_eigs[1]
    corr = abs(np.corrcoef(m_scores[:, :, 0].ravel(), signal.ravel())[0, 1])
    assert corr > 0.98

    # 1-row and 1-column strips exercise single-axis spatial shift-difference noise estimation
    strip_row = cube_syn[:1, :, :]
    strip_col = cube_syn[:, :1, :]
    assert mnf(strip_row, n_components=2)[0].shape == (1, w, 2)
    assert mnf(strip_col, n_components=2)[0].shape == (h, 1, 2)

    # Validation errors
    with pytest.raises(ValueError, match="n_components"):
        mnf(cube_exact, n_components=5)
    with pytest.raises(ValueError, match="noise_cov"):
        mnf(cube_exact, noise_cov=np.eye(3))
    with pytest.raises(ValueError, match="at least 2"):
        mnf(np.ones((1, 1, 2)))


def test_sam_and_sid_hand_computed():
    from dlnet.toolbox.hsi import sam, sid

    # SAM (Kruse et al. 1993)
    assert sam(np.array([1.0, 0.0, 0.0]), np.array([2.0, 0.0, 0.0])) == pytest.approx(
        0.0, abs=1e-12
    )
    assert sam(np.array([1.0, 0.0]), np.array([1.0, 1.0])) == pytest.approx(
        math.pi / 4.0, abs=1e-12
    )
    assert sam(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(
        math.pi / 2.0, abs=1e-12
    )
    assert sam(np.array([1.0, 0.0]), np.array([-1.0, 0.0])) == pytest.approx(math.pi, abs=1e-12)
    assert sam(np.array([0.0, 0.0]), np.array([1.0, 0.0])) == pytest.approx(
        math.pi / 2.0, abs=1e-12
    )

    cube = np.array([[[1.0, 0.0], [1.0, 1.0]], [[0.0, 1.0], [2.0, 0.0]]])
    ref = np.array([1.0, 0.0])
    ang_map = sam(cube, ref)
    assert ang_map.shape == (2, 2)
    np.testing.assert_allclose(ang_map, [[0.0, math.pi / 4.0], [math.pi / 2.0, 0.0]], atol=1e-12)
    # 2D batch and multi-reference [K, B]
    assert sam(cube.reshape(4, 2), ref).shape == (4,)
    multi = sam(cube, np.array([[1.0, 0.0], [0.0, 1.0]]))
    assert multi.shape == (2, 2, 2)
    assert multi[0, 0, 0] == pytest.approx(0.0, abs=1e-12)
    assert multi[0, 0, 1] == pytest.approx(math.pi / 2.0, abs=1e-12)

    # SID (Chang 2000): p=[0.25, 0.75], q=[0.75, 0.25] => SID = ln(3)
    x = np.array([1.0, 3.0])
    y = np.array([3.0, 1.0])
    assert sid(x, y) == pytest.approx(math.log(3.0), abs=1e-10)
    assert sid(x, y) == pytest.approx(sid(y, x), abs=1e-12)
    assert sid(x, 5.0 * x) == pytest.approx(0.0, abs=1e-12)

    cube_pos = np.array([[[1.0, 3.0], [3.0, 1.0]]])
    sid_map = sid(cube_pos, x)
    np.testing.assert_allclose(sid_map, [[0.0, math.log(3.0)]], atol=1e-10)
    assert sid(cube_pos.reshape(2, 2), x).shape == (2,)
    sid_multi = sid(cube_pos, np.array([[1.0, 3.0], [3.0, 1.0]]))
    assert sid_multi.shape == (1, 2, 2)

    # Validation errors
    with pytest.raises(ValueError, match="band"):
        sam(np.array([1.0, 0.0]), np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError, match="1D, 2D, or 3D"):
        sam(np.zeros((1, 1, 1, 2)), np.array([1.0, 0.0]))
    with pytest.raises(ValueError, match="1D or 2D"):
        sam(cube, np.zeros((1, 1, 2)))
    with pytest.raises(ValueError, match="non-negative"):
        sid(np.array([-1.0, 2.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="non-negative"):
        sid(np.array([1.0, 2.0]), np.array([1.0, -2.0]))


def test_spectral_index_hand_computed():
    from dlnet.toolbox.hsi import spectral_index

    wls = np.array([550.0, 660.0, 850.0, 1650.0, 2200.0])
    # Pixel (0,0): Green=0.2, Red=0.1, NIR=0.5, SWIR=0.3, SWIR2=0.1; Pixel (0,1): all zeros
    cube = np.array([[[0.2, 0.1, 0.5, 0.3, 0.1], [0.0, 0.0, 0.0, 0.0, 0.0]]])

    ndvi = spectral_index(cube, "ndvi", wavelengths=wls)
    np.testing.assert_allclose(ndvi, [[(0.5 - 0.1) / (0.5 + 0.1), 0.0]], atol=1e-12)

    ndwi = spectral_index(cube, "ndwi", wavelengths=wls)
    np.testing.assert_allclose(ndwi, [[(0.2 - 0.5) / (0.2 + 0.5), 0.0]], atol=1e-12)

    ndbi = spectral_index(cube, "ndbi", wavelengths=wls)
    np.testing.assert_allclose(ndbi, [[(0.3 - 0.5) / (0.3 + 0.5), 0.0]], atol=1e-12)

    nbr = spectral_index(cube, "nbr", wavelengths=wls)
    np.testing.assert_allclose(nbr, [[(0.5 - 0.1) / (0.5 + 0.1), 0.0]], atol=1e-12)

    # Explicit band pair
    custom = spectral_index(cube, bands=(2, 1))
    np.testing.assert_allclose(custom, ndvi, atol=1e-12)

    # Errors
    with pytest.raises(ValueError, match="unknown spectral index"):
        spectral_index(cube, "not_an_index", wavelengths=wls)
    with pytest.raises(ValueError, match="wavelengths"):
        spectral_index(cube, "ndvi")
    with pytest.raises(ValueError, match="two band"):
        spectral_index(cube, bands=(1,))
    with pytest.raises(ValueError, match="out of range"):
        spectral_index(cube, bands=(0, 9))


def test_nfindr_and_fcls_exact_unmixing():
    from dlnet.toolbox.hsi import fcls, nfindr

    # 3 pure endmembers in 4 bands
    true_e = np.array(
        [
            [1.0, 0.0, 0.0, 0.2],
            [0.0, 1.0, 0.0, 0.5],
            [0.0, 0.0, 1.0, 0.8],
        ],
        dtype=np.float64,
    )
    # 3x3 cube: 3 pure vertices + 6 strictly interior convex combinations
    abund_true = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.3, 0.2],
            [0.2, 0.6, 0.2],
            [0.1, 0.2, 0.7],
            [0.4, 0.4, 0.2],
            [0.3, 0.3, 0.4],
            [0.6, 0.2, 0.2],
        ],
        dtype=np.float64,
    )
    cube = (abund_true @ true_e).reshape(3, 3, 4)

    # N-FINDR (Winter 1999) recovers the exact 3 vertices
    est_e, coords = nfindr(cube, n_endmembers=3, seed=0)
    assert est_e.shape == (3, 4)
    assert coords.shape == (3, 2)
    # Sort by first column to match permutation
    est_sorted = est_e[np.argsort(est_e[:, 0])[::-1]]
    # Compare as a set of rows
    for row in true_e:
        dists = np.linalg.norm(est_sorted - row, axis=1)
        assert dists.min() < 1e-12

    # max_iter=1 runs one pass and exits the loop cleanly
    est_one, _ = nfindr(cube, n_endmembers=3, max_iter=1, seed=0)
    assert est_one.shape == (3, 4)

    # FCLS (Heinz & Chang 2001) recovers exact abundances including boundary & out-of-simplex
    abund_est = fcls(cube, true_e)
    assert abund_est.shape == (3, 3, 3)
    np.testing.assert_allclose(abund_est.reshape(9, 3), abund_true, atol=1e-10)
    assert abund_est.min() >= -1e-12
    np.testing.assert_allclose(abund_est.sum(axis=-1), 1.0, atol=1e-12)

    # Out-of-simplex pixel tests active non-negativity constraint
    outside = np.array([[[-0.5, 1.5, 0.0, 0.65]]])
    ab_out = fcls(outside, true_e)
    assert ab_out.min() >= -1e-12
    np.testing.assert_allclose(ab_out.sum(), 1.0, atol=1e-12)
    assert ab_out[0, 0, 1] > 0.9

    # N-FINDR & FCLS errors
    with pytest.raises(ValueError, match="n_endmembers"):
        nfindr(cube, n_endmembers=1)
    with pytest.raises(ValueError, match="n_endmembers"):
        nfindr(cube, n_endmembers=6)
    with pytest.raises(ValueError, match="max_iter"):
        nfindr(cube, n_endmembers=3, max_iter=0)
    with pytest.raises(ValueError, match="2D"):
        fcls(cube, true_e[0])
    with pytest.raises(ValueError, match="band"):
        fcls(cube, true_e[:, :2])


def test_rx_detector_hand_computed():
    from dlnet.toolbox.hsi import rx_detector

    # 4x4 cube: 15 background pixels around [1, 2], 1 anomaly at (0, 0) = [10, 20]
    rng = np.random.default_rng(7)
    cube = rng.normal(loc=[1.0, 2.0], scale=[0.1, 0.2], size=(4, 4, 2))
    cube[0, 0] = [10.0, 20.0]

    scores = rx_detector(cube, reg=1e-6)
    assert scores.shape == (4, 4)

    # Verify exact Mahalanobis squared distance formula from Reed & Yu (1990)
    flat = cube.reshape(-1, 2)
    mu = flat.mean(axis=0)
    diff = flat - mu
    cov = np.cov(flat, rowvar=False) + 1e-6 * np.eye(2)
    expected = np.einsum("ij,jk,ik->i", diff, np.linalg.inv(cov), diff).reshape(4, 4)
    np.testing.assert_allclose(scores, expected, atol=1e-10)
    assert np.unravel_index(int(np.argmax(scores)), scores.shape) == (0, 0)

    # Validation errors
    with pytest.raises(ValueError, match="reg"):
        rx_detector(cube, reg=-1.0)
    with pytest.raises(ValueError, match="at least 2"):
        rx_detector(np.ones((1, 1, 2)))


def test_isodata_clustering_split_merge_and_prune():
    from dlnet.toolbox.hsi import isodata

    # 1. Two clearly separated clusters
    c1 = np.tile([1.0, 0.0, 0.0], (2, 4, 1))
    c2 = np.tile([0.0, 0.0, 1.0], (2, 4, 1))
    cube = np.concatenate([c1, c2], axis=0)  # (4, 4, 3)

    labels, centroids = isodata(cube, n_clusters=2, seed=0)
    assert labels.shape == (4, 4)
    assert centroids.shape == (2, 3)
    assert len(np.unique(labels[:2, :])) == 1
    assert len(np.unique(labels[2:, :])) == 1
    assert labels[0, 0] != labels[2, 0]

    # 2. Split branch: start with 1 cluster on bimodal data with small split_std
    labels_s, cents_s = isodata(cube, n_clusters=1, split_std=0.2, max_iter=10, seed=0)
    assert cents_s.shape[0] >= 2
    assert len(np.unique(labels_s)) >= 2

    # 3. Merge branch: start with 3 clusters on 2-cluster data with large merge_dist
    cube_noisy = cube + np.random.default_rng(0).normal(0.0, 0.02, size=cube.shape)
    labels_m, cents_m = isodata(cube_noisy, n_clusters=3, merge_dist=0.5, max_iter=10, seed=0)
    assert cents_m.shape[0] <= 2
    assert labels_m.shape == (4, 4)

    # 4. Min-samples pruning branch: 1 outlier pixel + 15 background pixels
    cube_prune = np.zeros((4, 4, 2))
    cube_prune[0, 0] = [100.0, 100.0]
    labels_p, cents_p = isodata(cube_prune, n_clusters=2, min_samples=3, max_iter=10, seed=0)
    assert cents_p.shape[0] == 1
    assert np.all(labels_p == 0)

    # 5. All clusters below min_samples keeps the largest single cluster; max_iter=1 exits cleanly
    labels_keep, cents_keep = isodata(cube, n_clusters=2, min_samples=100, max_iter=1, seed=0)
    assert cents_keep.shape[0] == 1
    assert np.all(labels_keep == 0)

    # Validation errors
    with pytest.raises(ValueError, match="n_clusters"):
        isodata(cube, n_clusters=0)
    with pytest.raises(ValueError, match="n_clusters"):
        isodata(cube, n_clusters=100)
    with pytest.raises(ValueError, match="max_iter"):
        isodata(cube, n_clusters=2, max_iter=0)
    with pytest.raises(ValueError, match="min_samples"):
        isodata(cube, n_clusters=2, min_samples=0)
