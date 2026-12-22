"""Hand-computed and analytical tests for HSI toolbox group 2 (matching, bands, denoise, SLIC)."""

from __future__ import annotations

import numpy as np
import pytest


def _cube(seed=0, h=6, w=7, b=5):
    return np.random.default_rng(seed).normal(size=(h, w, b)) + 2.0


# ----------------------------------------------------------------------------- detectors


def test_cem_unit_response_on_target_and_validation():
    from dlnet.toolbox.hsi import cem

    cube = _cube()
    d = cube[2, 3].copy()
    out = cem(cube, d)
    assert out.shape == (6, 7)
    # CEM constraint: w^T d = 1, so the response at a pixel equal to d is exactly 1
    np.testing.assert_allclose(out[2, 3], 1.0, atol=1e-5)
    # hand check against the closed form w = R^-1 d / (d^T R^-1 d), R = (1/N) sum x x^T
    flat = cube.reshape(-1, 5)
    r = flat.T @ flat / flat.shape[0] + 1e-6 * np.eye(5)
    w = np.linalg.solve(r, d)
    w /= d @ w
    np.testing.assert_allclose(out, (flat @ w).reshape(6, 7), atol=1e-8)
    with pytest.raises(ValueError, match="target"):
        cem(cube, np.ones(4))
    with pytest.raises(ValueError, match="target"):
        cem(cube, np.ones((2, 5)))
    with pytest.raises(ValueError, match="reg"):
        cem(cube, d, reg=-1.0)
    with pytest.raises(ValueError, match="zero"):
        cem(cube, np.zeros(5))


def test_matched_filter_and_ace_closed_forms():
    from dlnet.toolbox.hsi import ace, matched_filter

    cube = _cube(1)
    flat = cube.reshape(-1, 5)
    mu = flat.mean(axis=0)
    d = cube[1, 1].copy()
    mf = matched_filter(cube, d)
    # MF is 1 at the target and 0 at the background mean
    np.testing.assert_allclose(mf[1, 1], 1.0, atol=1e-5)
    cov = np.cov(flat, rowvar=False) + 1e-6 * np.eye(5)
    s = d - mu
    expected = ((flat - mu) @ np.linalg.solve(cov, s)) / (s @ np.linalg.solve(cov, s))
    np.testing.assert_allclose(mf.ravel(), expected, atol=1e-8)

    a = ace(cube, d)
    assert a.shape == (6, 7)
    assert a.min() >= -1e-12 and a.max() <= 1.0 + 1e-9  # squared cosine in the whitened space
    np.testing.assert_allclose(a[1, 1], 1.0, atol=1e-5)
    # scale invariance of ACE in the whitened direction: sigma-scaled deviation gives same score
    x = flat - mu
    num = (x @ np.linalg.solve(cov, s)) ** 2
    den = (s @ np.linalg.solve(cov, s)) * np.einsum("ij,ij->i", x, np.linalg.solve(cov, x.T).T)
    np.testing.assert_allclose(a.ravel(), num / den, atol=1e-8)


def test_ace_mf_validation():
    from dlnet.toolbox.hsi import ace, matched_filter

    cube = _cube(2)
    with pytest.raises(ValueError, match="target"):
        ace(cube, np.ones(3))
    with pytest.raises(ValueError, match="reg"):
        matched_filter(cube, np.ones(5), reg=-1.0)
    with pytest.raises(ValueError, match="at least 2 pixels"):
        matched_filter(np.ones((1, 1, 5)), np.ones(5))
    with pytest.raises(ValueError, match="differs from the background"):
        ace(cube, cube.reshape(-1, 5).mean(axis=0))
    with pytest.raises(ValueError, match="differs from the background"):
        matched_filter(cube, cube.reshape(-1, 5).mean(axis=0))


def test_ace_zero_deviation_pixel_scores_zero():
    from dlnet.toolbox.hsi import ace

    # pixels a, b, c and m = (a + b + c) / 3, so the mean of the four is exactly m = (1, 2)
    cube = np.array([[[1.0, 0.0], [0.0, 1.0]], [[2.0, 5.0], [1.0, 2.0]]])
    out = ace(cube, np.array([3.0, 0.5]))
    assert out[1, 1] == 0.0
    assert np.all(out[:1] > 0.0)


# ----------------------------------------------------------------------------- SAM classifier


def test_sam_classify_labels_and_threshold():
    from dlnet.toolbox.hsi import sam_classify

    lib = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    cube = np.array([[[2.0, 0.1, 0.0], [0.0, 3.0, 0.1]], [[1.0, 1.0, 1.0], [5.0, 0.0, 0.0]]])
    labels, angles = sam_classify(cube, lib)
    assert labels.dtype == np.int64 and labels.shape == (2, 2)
    np.testing.assert_array_equal(labels, [[0, 1], [0, 0]])  # ties (1,1,1) go to the first class
    np.testing.assert_allclose(angles[1, 1], 0.0, atol=1e-7)
    np.testing.assert_allclose(angles[1, 0], np.arccos(1 / np.sqrt(3)), atol=1e-12)
    # threshold in radians: (1,1,1) is arccos(1/sqrt 3) = 0.955 rad away from both classes
    labels_t, _ = sam_classify(cube, lib, threshold=0.5)
    np.testing.assert_array_equal(labels_t, [[0, 1], [-1, 0]])
    with pytest.raises(ValueError, match="library"):
        sam_classify(cube, np.ones(3))
    with pytest.raises(ValueError, match="library"):
        sam_classify(cube, np.ones((2, 4)))
    with pytest.raises(ValueError, match="threshold"):
        sam_classify(cube, lib, threshold=-0.1)


# ----------------------------------------------------------------------------- PPI


def _simplex_cube(seed=0):
    rng = np.random.default_rng(seed)
    verts = np.array([[1.0, 0.0, 0.0, 0.2], [0.0, 1.0, 0.0, 0.5], [0.0, 0.0, 1.0, 0.9]])
    ab = rng.dirichlet(np.ones(3) * 3.0, size=60)
    pix = ab @ verts
    pix[0], pix[1], pix[2] = verts  # plant the three pure pixels
    return pix.reshape(6, 10, 4), verts


def test_ppi_finds_planted_vertices_and_counts():
    from dlnet.toolbox.hsi import ppi

    cube, verts = _simplex_cube()
    em, coords, counts = ppi(cube, 3, n_skewers=400, seed=0)
    assert em.shape == (3, 4) and coords.shape == (3, 2) and counts.shape == (6, 10)
    assert counts.dtype == np.int64
    # every skewer marks one maximum and one minimum pixel
    assert counts.sum() == 2 * 400
    found = {tuple(np.round(e, 6)) for e in em}
    assert found == {tuple(v) for v in verts}
    assert ppi(cube, 3, n_skewers=400, seed=0)[2].tolist() == counts.tolist()  # deterministic
    # coords index the endmember pixels
    for e, (r, c) in zip(em, coords, strict=True):
        np.testing.assert_array_equal(cube[r, c], e)


def test_ppi_validation():
    from dlnet.toolbox.hsi import ppi

    cube, _ = _simplex_cube()
    with pytest.raises(ValueError, match="n_endmembers"):
        ppi(cube, 0)
    with pytest.raises(ValueError, match="n_endmembers"):
        ppi(cube, 61)
    with pytest.raises(ValueError, match="n_skewers"):
        ppi(cube, 3, n_skewers=0)


# ----------------------------------------------------------------------------- band selection


def test_band_selection_variance():
    from dlnet.toolbox.hsi import band_selection

    cube = np.zeros((4, 4, 4))
    rng = np.random.default_rng(0)
    cube[..., 0] = rng.normal(size=(4, 4)) * 1.0
    cube[..., 1] = rng.normal(size=(4, 4)) * 5.0
    cube[..., 2] = rng.normal(size=(4, 4)) * 3.0
    # band 3 is constant
    idx, scores = band_selection(cube, 2)
    np.testing.assert_allclose(scores, cube.reshape(-1, 4).var(axis=0))
    assert idx.tolist() == sorted(idx.tolist())  # returned in spectral order
    assert set(idx.tolist()) == {1, 2}
    assert band_selection(cube, 4)[0].tolist() == [0, 1, 2, 3]


def test_band_selection_mutual_information_hand_computed():
    from dlnet.toolbox.hsi import band_selection

    labels = np.array([[0, 0, 1, 1], [0, 0, 1, 1]])
    cube = np.zeros((2, 4, 3))
    cube[..., 0] = labels * 10.0 + 1.0  # perfectly informative: I = H(y) = ln 2
    cube[..., 1] = np.array([[0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0]])  # independent of y
    cube[..., 2] = 7.0  # constant
    idx, scores = band_selection(cube, 1, method="mutual_info", labels=labels, n_bins=2)
    np.testing.assert_allclose(scores, [np.log(2.0), 0.0, 0.0], atol=1e-12)
    assert idx.tolist() == [0]


def test_band_selection_validation():
    from dlnet.toolbox.hsi import band_selection

    cube = _cube()
    with pytest.raises(ValueError, match="n_bands"):
        band_selection(cube, 0)
    with pytest.raises(ValueError, match="n_bands"):
        band_selection(cube, 6)
    with pytest.raises(ValueError, match="method"):
        band_selection(cube, 2, method="nope")
    with pytest.raises(ValueError, match="labels"):
        band_selection(cube, 2, method="mutual_info")
    with pytest.raises(ValueError, match="labels"):
        band_selection(cube, 2, method="mutual_info", labels=np.zeros((2, 2)))
    with pytest.raises(ValueError, match="n_bins"):
        band_selection(cube, 2, method="mutual_info", labels=np.zeros((6, 7)), n_bins=1)


# ----------------------------------------------------------------------------- MNF denoise


def test_mnf_denoise_full_rank_roundtrip_and_noise_reduction():
    from dlnet.toolbox.hsi import mnf_denoise

    rng = np.random.default_rng(3)
    h, w, b = 16, 16, 8
    gy, gx = np.meshgrid(np.linspace(0, 1, h), np.linspace(0, 1, w), indexing="ij")
    abund = np.stack([gx, gy], axis=2)  # spatially smooth, so shift differences measure noise
    spectra = rng.random((2, b)) + 0.5
    clean = abund @ spectra
    noisy = clean + rng.normal(scale=0.05, size=clean.shape)
    full = mnf_denoise(noisy, b)
    np.testing.assert_allclose(full, noisy, atol=1e-6)  # keeping every component is the identity
    den = mnf_denoise(noisy, 2)
    assert den.shape == noisy.shape
    assert np.linalg.norm(den - clean) < np.linalg.norm(noisy - clean)
    with pytest.raises(ValueError, match="n_components"):
        mnf_denoise(noisy, 0)
    with pytest.raises(ValueError, match="n_components"):
        mnf_denoise(noisy, b + 1)


# ----------------------------------------------------------------------------- pansharpen


def test_pansharpen_brovey_hand_computed():
    from dlnet.toolbox.hsi import pansharpen_brovey

    ms = np.array([[[2.0, 4.0]], [[1.0, 3.0]]])  # [2, 1, 2]
    pan = np.array([[6.0], [1.0]])
    out = pansharpen_brovey(ms, pan)
    # F_i = M_i * P / mean_b(M): pixel0 mean 3 -> x2, pixel1 mean 2 -> x0.5
    np.testing.assert_allclose(out, [[[4.0, 8.0]], [[0.5, 1.5]]])
    zero = pansharpen_brovey(np.zeros((1, 1, 2)), np.ones((1, 1)))
    np.testing.assert_array_equal(zero, np.zeros((1, 1, 2)))
    with pytest.raises(ValueError, match="same height and width"):
        pansharpen_brovey(ms, np.ones((3, 3)))
    with pytest.raises(ValueError, match="pan"):
        pansharpen_brovey(ms, np.ones((2, 1, 1)))


def test_pansharpen_pca_substitution():
    from dlnet.toolbox.hsi import pansharpen_pca, pca

    rng = np.random.default_rng(5)
    ms = rng.random((8, 8, 4))
    scores, _, _ = pca(ms, 4)
    pan_same = scores[..., 0] * 3.0 + 10.0  # a linear image of PC1: matching restores PC1
    out = pansharpen_pca(ms, pan_same)
    np.testing.assert_allclose(out, ms, atol=1e-9)
    flat_pan = np.full((8, 8), 4.0)  # constant pan: PC1 becomes constant (its mean)
    out2 = pansharpen_pca(ms, flat_pan)
    assert out2.shape == ms.shape and np.all(np.isfinite(out2))
    with pytest.raises(ValueError, match="same height and width"):
        pansharpen_pca(ms, np.ones((3, 3)))


# ----------------------------------------------------------------------------- SLIC


def test_slic_splits_two_flat_regions():
    from dlnet.toolbox.hsi import slic

    cube = np.zeros((8, 8, 3))
    cube[4:] = 1.0
    labels = slic(cube, 2, compactness=1.0, n_components=2)
    assert labels.shape == (8, 8) and labels.dtype == np.int64
    assert sorted(np.unique(labels).tolist()) == [0, 1]
    assert len(set(labels[:4].ravel())) == 1 and len(set(labels[4:].ravel())) == 1
    assert labels[0, 0] != labels[7, 0]


def test_slic_grid_labels_consecutive_and_validation():
    from dlnet.toolbox.hsi import slic

    cube = _cube(4, 12, 12, 6)
    labels = slic(cube, 9, compactness=100.0)  # very compact: close to a regular grid
    u = np.unique(labels)
    np.testing.assert_array_equal(u, np.arange(u.size))
    assert 4 <= u.size <= 16
    flat = slic(np.ones((5, 5, 4)), 4)  # zero spectral range: purely spatial grid
    assert flat.shape == (5, 5)
    one = slic(np.ones((3, 3, 2)), 1, n_components=5)  # n_components capped at B
    assert np.all(one == 0)
    slow = slic(cube, 9, compactness=0.1, max_iter=1)  # stops at max_iter, not by convergence
    assert slow.shape == (12, 12)
    with pytest.raises(ValueError, match="n_segments"):
        slic(cube, 0)
    with pytest.raises(ValueError, match="n_segments"):
        slic(cube, 145)
    with pytest.raises(ValueError, match="compactness"):
        slic(cube, 4, compactness=0.0)
    with pytest.raises(ValueError, match="max_iter"):
        slic(cube, 4, max_iter=0)
    with pytest.raises(ValueError, match="n_components"):
        slic(cube, 4, n_components=0)


# ----------------------------------------------------------------------------- registry


def test_group2_is_registered_with_citations():
    from dlnet import toolbox

    names = {
        "hsi.cem": "Harsanyi",
        "hsi.matched_filter": "Manolakis",
        "hsi.ace": "Kraut",
        "hsi.sam_classify": "Kruse",
        "hsi.ppi": "Boardman",
        "hsi.band_selection": "Guo",
        "hsi.mnf_denoise": "Green",
        "hsi.pansharpen_brovey": "Gillespie",
        "hsi.pansharpen_pca": "Chavez",
        "hsi.slic": "Achanta",
    }
    for name, author in names.items():
        entry = toolbox.get(name)
        assert author in entry.citation, name
        assert entry.example and entry.topic, name
