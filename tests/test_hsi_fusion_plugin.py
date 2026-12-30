"""HSI-MSI fusion in the `hsi_sr` plugin (`--task fusion`): families, head, references, inference.

The fusion network takes the packed [bicubic-upsampled low-resolution cube | MSI] on the
high-resolution grid and returns the cube (C bands). The `fuse` head adds the HSI part of its input
back (zero-initialised convolution), so an untrained network IS the bicubic baseline.
"""

import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("scipy")

from dlnet import hsi_sr_data, inference, plugins
from dlnet.plugins.hsi_sr import HSISuperResolutionPlugin
from dlnet.zoo import core as zcore
from dlnet.zoo import families, reach


def scene(h=32, w=32, bands=8, seed=0):
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w] / max(h, w)
    pats = np.stack(
        [np.sin(5 * xx * (k + 1) + 2 * yy) * np.cos(3 * yy * (k + 1)) for k in range(3)]
    )
    cube = np.einsum("khw,kb->hwb", pats, rng.random((3, bands))) + 0.05 * rng.random((h, w, bands))
    return (cube - cube.min()).astype(np.float32)


def args(path, **kw):
    a = {"data": str(path), "cube_key": None, "scale": 2, "sr_patch": 16, "degrade": "bicubic",
         "seed": 0, "task": "fusion", "msi_bands": 4, "msi_response": None}  # fmt: skip
    return types.SimpleNamespace(**{**a, **kw})


@pytest.fixture
def prepared(tmp_path):
    np.savez(tmp_path / "s.npz", hr=np.stack([scene(seed=s) for s in range(6)]))
    p = plugins.get_plugin("hsi_sr")
    return p, p.prepare(args(tmp_path / "s.npz")), tmp_path


# ------------------------------------------------------------------------------ head and families


def test_an_untrained_fusion_network_is_the_bicubic_baseline():
    cfg = {"family": "fusion_concat", "width": 16, "depth": 2, "dropout": 0.0, "scale": 2, "msi": 4}
    families.complete(cfg, "hsi_fusion", (12, 16, 16), 8)
    assert cfg["head"] == "fuse"
    model = zcore.build_model(cfg).eval()
    x = torch.rand(2, 12, 16, 16)
    out = model(x)
    assert out.shape == (2, 8, 16, 16)
    torch.testing.assert_close(out, x[:, :8], atol=1e-6, rtol=0)


@pytest.mark.parametrize("family", families.HSI_FUSION)
def test_every_fusion_family_builds_and_trains(family):
    cfg = {"family": family, "width": 16, "depth": 2, "dropout": 0.0, "scale": 2, "msi": 4}
    families.complete(cfg, "hsi_fusion", (12, 16, 16), 8)
    model = zcore.build_model(cfg)
    model(torch.rand(2, 12, 16, 16)).square().mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
    assert families.count_params(cfg) == sum(p.numel() for p in model.parameters())


def test_the_fusion_head_refuses_a_body_that_changes_the_spatial_size():
    cfg = {"input": {"kind": "map", "dims": [12, 16, 16]}, "head": "fuse", "out_dim": 8,
           "spec": {"op": "conv_bn_act", "out": 8, "k": 3, "s": 2}}  # fmt: skip
    with pytest.raises(ValueError):
        zcore.build_model(cfg)


def test_every_fusion_op_is_reachable_through_a_family():
    for name in ("fuse_concat", "fuse_gated", "fuse_cross_attn", "fuse_inject", "fusion_out"):
        assert name not in reach.unreachable_ops()
        assert name not in reach.OUTSIDE_THE_GRAMMAR


# ------------------------------------------------------------------------------ the plugin


def test_prepare_profile_generate_for_fusion(prepared):
    p, d, _ = prepared
    assert isinstance(p, HSISuperResolutionPlugin) and "fusion" in p.tasks
    assert d["shape"] == [12, 16, 16] and d["out_dim"] == 8
    assert p.zoo_input(d) is None  # the free zoo grammar would break the packed state
    prof = p.profile(d)
    assert prof["task"] == "fusion" and prof["msi_bands"] == 4 and prof["shape"] == [12, 16, 16]
    cands = p.generate(prof, 1, 0)
    assert {c["family"] for c in cands} == set(families.HSI_FUSION)
    for c in cands:
        assert c["params"] <= prof["max_params"]
        assert p.build_model(c, d["in_dim"], d["out_dim"])(d["Xva"][:2]).shape == (2, 8, 16, 16)
    cfgd = p.data_config(d)
    assert cfgd["task"] == "fusion" and cfgd["msi_bands"] == 4
    assert np.asarray(cfgd["response"]).shape == (4, 8)


def test_the_problem_spec_names_the_fusion_task(prepared):
    p, d, _ = prepared
    spec = p.profile(d)["problem_spec"]
    assert spec["independent_unit"] == p.split_unit
    assert "fusion" in str(spec["structure"]) or "fusion" in str(p.profile(d)["primary_metric"])


def test_a_response_file_and_the_msi_bands_option_reach_the_data(tmp_path):
    r = np.random.default_rng(0).random((3, 8)).astype(np.float32)
    np.save(tmp_path / "r.npy", r)
    np.savez(tmp_path / "s.npz", hr=np.stack([scene(seed=s) for s in range(6)]))
    d = plugins.get_plugin("hsi_sr").prepare(
        args(tmp_path / "s.npz", msi_bands=3, msi_response=str(tmp_path / "r.npy"))
    )
    np.testing.assert_allclose(np.asarray(d["preprocess"]["response"]), r)
    assert d["shape"][0] == 11


def test_unusable_fusion_input_is_a_data_error(tmp_path):
    np.savez(tmp_path / "s.npz", hr=np.stack([scene(seed=s) for s in range(6)]))
    p = plugins.get_plugin("hsi_sr")
    with pytest.raises(SystemExit, match="hsi_sr: .*msi"):
        p.prepare(args(tmp_path / "s.npz", msi_bands=20))
    with pytest.raises(SystemExit, match="hsi_sr: .*response"):
        np.save(tmp_path / "r.npy", np.ones((2, 8), np.float32))
        p.prepare(args(tmp_path / "s.npz", msi_response=str(tmp_path / "r.npy")))


def test_single_image_super_resolution_is_unchanged_by_the_task_option(tmp_path):
    np.savez(tmp_path / "s.npz", hr=np.stack([scene(seed=s) for s in range(6)]))
    p = plugins.get_plugin("hsi_sr")
    for task in ("auto", "super_resolution"):
        d = p.prepare(args(tmp_path / "s.npz", task=task))
        assert d["shape"] == [8, 8, 8] and "msi_bands" not in d["info"]
        assert p.zoo_input(d) == ("map", (8, 8, 8), "sr2")


# ------------------------------------------------------------------------------ the references


def test_the_low_rank_baseline_recovers_a_cube_of_exactly_low_rank():
    """cube = E A with rank 2 and an MSI that sees the subspace (R E invertible): the least-squares
    baseline with a tiny prior weight recovers the cube from the low-resolution cube and the MSI."""
    from dlnet import hsi_fusion_ref as ref

    rng = np.random.default_rng(0)
    e = np.linalg.qr(rng.normal(size=(8, 2)))[0].astype(np.float32)  # (bands, rank), orthonormal
    a = rng.random((2, 5, 16, 16)).astype(np.float32)
    hr = torch.from_numpy(np.einsum("cr,rnhw->nchw", e, a))
    r = torch.from_numpy(hsi_sr_data.spectral_response(4, 8))
    msi = torch.einsum("mc,nchw->nmhw", r, hr)
    lr = hsi_sr_data.degrade(hr, 2, "bicubic")
    basis = ref.fit_subspace(lr, rank=2)
    out = ref.fuse(basis, r, hsi_sr_data.upsample(lr, 2, "bicubic"), msi, prior=1e-9)
    torch.testing.assert_close(out, hr, atol=1e-3, rtol=1e-3)


def test_a_strong_prior_returns_the_projected_upsampled_cube():
    from dlnet import hsi_fusion_ref as ref

    rng = np.random.default_rng(1)
    lr = torch.from_numpy(rng.random((4, 8, 8, 8)).astype(np.float32))
    up = hsi_sr_data.upsample(lr, 2, "bicubic")
    r = torch.from_numpy(hsi_sr_data.spectral_response(4, 8))
    basis = ref.fit_subspace(lr, rank=3)
    out = ref.fuse(basis, r, up, torch.zeros(4, 4, 16, 16), prior=1e9)
    proj = torch.einsum("cr,dr,ndhw->nchw", basis, basis, up)
    torch.testing.assert_close(out, proj, atol=1e-4, rtol=1e-4)


def test_the_subspace_is_fitted_on_the_given_pixels_only():
    from dlnet import hsi_fusion_ref as ref

    x = torch.zeros(1, 4, 2, 2)
    x[0, 0] = 1.0  # all the energy in band 0
    basis = ref.fit_subspace(x, rank=1)
    assert basis.shape == (4, 1) and abs(float(basis[0, 0])) == pytest.approx(1.0, abs=1e-6)


def test_the_fusion_reference_selects_on_validation_and_reports_test(prepared):
    p, d, _ = prepared
    refs = p.reference(d)
    names = [r["name"] for r in refs]
    assert "lowrank_subspace_fusion" in names and "bicubic_interpolation" in names
    low = next(r for r in refs if r["name"] == "lowrank_subspace_fusion")
    assert low["rank"] >= 1 and low["prior"] > 0 and np.isfinite(low["va"]["score"]) and low["te"]
    assert refs == sorted(refs, key=lambda r: -r["va"]["score"])


def test_the_low_rank_baseline_beats_interpolation_on_a_low_rank_scene(prepared):
    p, d, _ = prepared
    refs = {r["name"]: r for r in p.reference(d)}
    assert (
        refs["lowrank_subspace_fusion"]["te"]["psnr"] > refs["bicubic_interpolation"]["te"]["psnr"]
    )


# ------------------------------------------------------------------------------ inference


def _pre(prepared):
    return prepared[1]["preprocess"]


def test_prepare_input_needs_the_msi_for_a_fusion_package(prepared, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(
        str(hsi_sr_data.__file__).rsplit("/", 1)[0]
    )  # the package's flat imports
    pre = _pre(prepared)
    meta, cfg = {"task": "super_resolution", "preprocess": pre}, {"data": {"cube_key": None}}
    np.save(tmp_path / "lr.npy", scene(10, 12, 8))
    np.save(tmp_path / "msi.npy", np.random.default_rng(0).random((20, 24, 4)).astype(np.float32))
    with pytest.raises(SystemExit, match="--msi"):
        inference.prepare_input(meta, cfg, str(tmp_path / "lr.npy"))
    X = inference.prepare_input(meta, cfg, str(tmp_path / "lr.npy"), str(tmp_path / "msi.npy"))
    assert X[0].shape == (12, 16, 16)
    model = torch.nn.Identity()  # not a real network: only the output size matters here
    out = inference.predict(model, meta, X, batch=4)
    assert out.shape == (20, 24, 12)


def test_the_msi_option_is_refused_for_single_image_packages(tmp_path):
    pre = {"type": "hsi_sr", "lo": 0.0, "hi": 1.0, "scale": 2, "tile": 4, "bands": 3}
    meta, cfg = {"task": "super_resolution", "preprocess": pre}, {"data": {"cube_key": None}}
    np.save(tmp_path / "lr.npy", np.zeros((6, 5, 3), np.float32))
    with pytest.raises(SystemExit, match="--msi"):
        inference.prepare_input(meta, cfg, str(tmp_path / "lr.npy"), str(tmp_path / "lr.npy"))


def test_a_wrong_msi_is_a_clear_error(prepared, tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(hsi_sr_data.__file__).rsplit("/", 1)[0])
    meta = {"task": "super_resolution", "preprocess": _pre(prepared)}
    np.save(tmp_path / "lr.npy", scene(10, 12, 8))
    np.save(tmp_path / "msi.npy", np.zeros((20, 24, 3), np.float32))
    with pytest.raises(SystemExit, match="MSI"):
        inference.prepare_input(
            meta, {"data": {}}, str(tmp_path / "lr.npy"), str(tmp_path / "msi.npy")
        )


# ------------------------------------------------------------------------------ small branches


def test_the_fusion_head_needs_a_map_and_the_diagram_draws_it():
    with pytest.raises(ValueError, match="needs a map"):
        zcore.Head("seq", (4, 8), 3, "fuse")
    from dlnet import diagram

    cfg = {"family": "fusion_concat", "width": 16, "depth": 1, "dropout": 0.0, "scale": 2, "msi": 4}
    families.complete(cfg, "hsi_fusion", (12, 16, 16), 8)
    text = diagram.svg(cfg)
    assert "zero start" in text and "upsampled HSI" in text


def test_a_table_cannot_be_fused(tmp_path):
    from dlnet.cli_util import CliError

    (tmp_path / "t.csv").write_text("a,b,y\n1,2,0\n3,4,1\n5,6,0\n7,8,1\n")
    a = types.SimpleNamespace(data=str(tmp_path / "t.csv"), target="y", task="fusion", seed=0)
    with pytest.raises(CliError, match="hyperspectral"):
        plugins.get_plugin("tabular").prepare(a)


def test_an_ambiguous_response_file_and_a_small_new_cube(tmp_path):
    np.savez(tmp_path / "two.npz", a=np.ones((3, 8), np.float32), b=np.ones((3, 8), np.float32))
    with pytest.raises(ValueError, match="name the array"):
        hsi_sr_data.spectral_response(3, 8, str(tmp_path / "two.npz"))
    np.savez(tmp_path / "one.npz", other=np.ones((3, 8), np.float32))  # one 2-D array: taken
    assert hsi_sr_data.spectral_response(3, 8, str(tmp_path / "one.npz")).shape == (3, 8)
    pre = {"type": "hsi_sr", "fusion": True, "lo": 0.0, "hi": 1.0, "scale": 2, "tile": 8, "bands": 2,
           "msi_bands": 1, "response": [[1.0, 0.0]]}  # fmt: skip
    t = hsi_sr_data.FusionTiles(
        np.zeros((3, 3, 2), np.float32), np.zeros((6, 6, 1), np.float32), pre
    )
    assert t[0].shape == (3, 16, 16) and t.restore(lambda w: w.x[:, :2]).shape == (6, 6, 2)


def test_the_notebook_rebuilds_fusion_data_and_shows_the_low_resolution_cube():
    from dlnet import notebook

    cell = notebook.DATA["hsi_sr"].format(data="cube.npz", cube_key=None)
    compile(cell, "<data>", "exec")
    assert '"msi_bands"' in cell and '"response"' in cell
    show = notebook.SHOW["hsi_sr"]
    compile(show, "<show>", "exec")
    assert 'data["Xlr"]["te"]' in show


def test_a_family_with_few_settings_runs_out_of_distinct_candidates(prepared):
    p, d, _ = prepared
    many = p.generate(
        p.profile(d), 200, 0
    )  # 2 widths x 3 depths x 12 training settings < 200 x 6 draws
    per = {f: sum(c["family"] == f for c in many) for f in families.HSI_FUSION}
    assert all(0 < n < 200 for n in per.values())
