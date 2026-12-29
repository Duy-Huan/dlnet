"""Failing regression tests for findings from hunter a3-paper on DLNet 2.19.1."""

from __future__ import annotations

import importlib.util
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from torch import nn
from torch.nn import functional as F

from dlnet import diagram, latex, paper, vendor
from dlnet.paper_import import card_of, draft, rebuild_check, to_yaml
from dlnet.toolbox import hsi, plot


def test_a3_paper_01_fcls_suboptimal_abundance():
    """Was: hsi.fcls greedily dropped active variables without KKT re-entry, giving suboptimal abundances."""
    rng = np.random.default_rng(121)
    em = rng.uniform(0.0, 1.0, size=(5, 8))
    em[1] = 0.7 * em[0] + 0.3 * rng.uniform(0.0, 1.0, size=8)
    em[2] = 0.5 * em[0] + 0.5 * em[3] + 0.05 * rng.normal(size=8)
    y = rng.uniform(0.0, 1.5, size=(1, 1, 8))

    got = hsi.fcls(y, em)[0, 0]
    loss_got = float(np.sum((em.T @ got - y[0, 0]) ** 2))
    sol = minimize(
        lambda a: float(np.sum((em.T @ a - y[0, 0]) ** 2)),
        np.full(5, 0.2),
        jac=lambda a: 2.0 * (em @ (em.T @ a - y[0, 0])),
        bounds=[(0.0, 1.0)] * 5,
        constraints={"type": "eq", "fun": lambda a: np.sum(a) - 1.0, "jac": lambda a: np.ones(5)},
        method="SLSQP",
        options={"ftol": 1e-14, "maxiter": 500},
    )
    assert loss_got <= float(sol.fun) + 1e-6


def test_a3_paper_02_paper_import_silently_drops_op_args():
    """Was: paper_import silently dropped add alpha, max_pool2d dilation, avg_pool2d divisor_override, interpolate antialias, and misread positional std/var unbiased."""

    class AddAlpha(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(8, 8)
            self.l2 = nn.Linear(8, 8)
            self.head = nn.Linear(8, 3)

        def forward(self, x):
            return self.head(torch.add(self.l1(x), self.l2(x), alpha=0.5))

    class DilatedMaxPool(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(3, 4, 3, padding=1)
            self.head = nn.Linear(4, 3)

        def forward(self, x):
            y = F.max_pool2d(self.c(x), kernel_size=3, stride=1, padding=1, dilation=2)
            return self.head(y.mean(dim=(2, 3)))

    class AvgPoolDivisor(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(3, 4, 3, padding=1)
            self.head = nn.Linear(4, 3)

        def forward(self, x):
            y = F.avg_pool2d(self.c(x), kernel_size=2, stride=2, divisor_override=2)
            return self.head(y.mean(dim=(2, 3)))

    class InterpAntialias(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv2d(3, 4, 3, padding=1)
            self.head = nn.Linear(4, 3)

        def forward(self, x):
            y = F.interpolate(self.c(x), size=(4, 4), mode="bilinear", align_corners=False, antialias=True)
            return self.head(y.mean(dim=(2, 3)))

    class StdPositional(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(8, 3)

        def forward(self, x):
            return self.head(x.std(1, False))

    torch.manual_seed(0)
    for mod, kind, dims in [
        (AddAlpha(), "vec", [8]),
        (DilatedMaxPool(), "map", [3, 8, 8]),
        (AvgPoolDivisor(), "map", [3, 8, 8]),
        (InterpAntialias(), "map", [3, 8, 8]),
        (StdPositional(), "seq", [6, 8]),
    ]:
        res = rebuild_check(mod.eval(), kind, dims, classes=3)
        assert res["level"] == "B", f"{type(mod).__name__} rebuilt as {res}"


def test_a3_paper_03_paper_import_paired_list_indexing():
    """Was: paper_import turned paired fancy indexing x[:, idx1, idx2] into sequential outer-product index_axis nodes."""

    class PairedIndexNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(4, 4)

        def forward(self, x):
            return self.head(x[:, [0, 1, 2, 3], [3, 2, 1, 0]])

    torch.manual_seed(0)
    res = rebuild_check(PairedIndexNet().eval(), "seq", [8, 8], classes=4)
    assert res["level"] == "B", f"expected exact rebuild or ImportUnsupported, got {res}"


def test_a3_paper_04_nfindr_scale_and_degenerate_init():
    """Was: hsi.nfindr used an absolute 1e-12 determinant threshold and stalled on degenerate initial simplices."""
    rng = np.random.default_rng(0)
    em_true = np.eye(6, 8) * 1e-3
    weights = rng.dirichlet(np.ones(6), size=(10, 10))
    for i in range(6):
        weights[0, i] = np.eye(6)[i]
    cube_small = weights @ em_true
    _, coords_small = hsi.nfindr(cube_small, n_endmembers=6, seed=0)
    found_small = sum(1 for r, c in coords_small if r == 0 and c < 6)
    assert found_small == 6, f"only found {found_small}/6 endmembers on 1e-3 scaled cube"


def test_a3_paper_05_paper_build_crashes_on_static_node(tmp_path):
    """Was: dlnet paper build crashed with standalone.Unsupported on any card with a static node due to ops_static._activation_table relative import."""

    class ConstNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.const = torch.ones(1, 4)
            self.fc = nn.Linear(4, 2)

        def forward(self, x):
            return self.fc(x + self.const)

    c = card_of(ConstNet().eval(), "vec", [4], classes=2, name="ConstNet")
    card_path = tmp_path / "const.yaml"
    card_path.write_text(to_yaml(c), encoding="utf-8")
    loaded = paper.load(card_path)
    pkg = paper.build(loaded, out=tmp_path / "out", log=lambda *_: None)
    assert (pkg / "model.py").is_file()


def test_a3_paper_06_diagram_crashes_on_graph_primitives():
    """Was: diagram.svg crashed on graph specs containing share, param, static, or merge ops other than concat/add/mul."""

    class GraphPrimNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.randn(1, 8))
            self.fc = nn.Linear(8, 8)
            self.head = nn.Linear(8, 4)

        def forward(self, x):
            h = self.fc(x + self.p)
            h = self.fc(h) - x
            return self.head(h)

    c = card_of(GraphPrimNet().eval(), "vec", [8], classes=4, name="GraphPrim")
    arch = paper.to_arch(c, 4)
    svg_text = diagram.svg(arch, title="GraphPrim")
    ET.fromstring(svg_text)


def test_a3_paper_07_paper_import_breaks_shared_weights():
    """Was: paper_import duplicated weights for shared F.linear, shared nn.MultiheadAttention, and a Linear reused as the head."""

    class SharedFuncLinear(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8) * 0.1)
            self.b = nn.Parameter(torch.zeros(8))
            self.head = nn.Linear(8, 4)

        def forward(self, x):
            x = F.relu(F.linear(x, self.w, self.b))
            x = F.relu(F.linear(x, self.w, self.b))
            return self.head(x)

    class SharedMHA(nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = nn.MultiheadAttention(8, 2, batch_first=True)
            self.head = nn.Linear(8, 4)

        def forward(self, x):
            x = x + self.attn(x, x, x)[0]
            x = x + self.attn(x, x, x)[0]
            return self.head(x.mean(dim=1))

    class SharedHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x):
            return self.fc(F.relu(self.fc(x)))

    torch.manual_seed(0)
    for mod, kind, dims, cls in [
        (SharedFuncLinear(), "vec", [8], 4),
        (SharedMHA(), "seq", [4, 8], 4),
        (SharedHead(), "vec", [8], 8),
    ]:
        res = rebuild_check(mod.eval(), kind, dims, classes=cls)
        assert res["level"] == "B" and res["params_card"] == res["params_official"], (
            f"{type(mod).__name__}: {res}"
        )


def test_a3_paper_08_paper_import_optional_none_arg():
    """Was: paper_import crashed on forward(self, x, mask=None) because plain _Tracer traced without concrete_args and took `if mask is not None`."""

    class OptionalMaskNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 4)

        def forward(self, x, mask=None):
            h = F.relu(self.fc1(x))
            if mask is not None:
                h = h * mask
            return self.fc2(h)

    res = rebuild_check(OptionalMaskNet().eval(), "vec", [8], classes=4)
    assert res["level"] == "B"


def test_a3_paper_09_official_model_py_stub_from_import_and_draft_method(tmp_path, monkeypatch):
    """Was: OFFICIAL_MODEL_PY created bare ModuleType stubs without __getattr__ (failing `from stub import X`), and draft() omitted official.method."""
    off_dir = tmp_path / "off"
    off_dir.mkdir()
    (off_dir / "m.py").write_text(
        "import torch.nn as nn\n"
        "from fake_opt_pkg import UnusedSymbol\n"
        "class Net(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.fc = nn.Linear(4, 2)\n"
        "    def forward(self, x):\n"
        "        return self.fc(x)\n"
        "    def predict(self, x):\n"
        "        return self.fc(x)\n",
        encoding="utf-8",
    )
    card_path = tmp_path / "c.yaml"
    card_path.write_text(
        "paper:\n  name: StubFromImport\n"
        f"official:\n  repo: https://example.com/r\n  commit: {'a' * 40}\n"
        "  entry: m.py:Net\n  stub_modules: [fake_opt_pkg]\n  method: predict\n"
        "input: {kind: vec, dims: [4]}\n",
        encoding="utf-8",
    )
    card = paper.load(card_path)
    pkg = paper.build(card, out=tmp_path / "out", log=lambda *_: None)

    monkeypatch.delitem(sys.modules, "fake_opt_pkg", raising=False)
    monkeypatch.setenv("DLNET_OFFICIAL_ROOT", str(off_dir))
    spec = importlib.util.spec_from_file_location("test_pkg_official_model", pkg / "model.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    net = mod.build_model()
    assert net(torch.randn(2, 4)).shape == (2, 2)

    drafted = draft(card["official"], off_dir, "vec", [4], "StubFromImport", classes=2)
    assert "method:" in drafted


def test_a3_paper_10_vendor_add_fails_on_core_ops_paper(tmp_path):
    """Was: dlnet vendor add failed on nn.conv, nn.maxpool, and nn.avgpool due to function-local relative imports in dlnet/zoo/ops_paper.py."""
    res = vendor.add(tmp_path, ["nn.conv", "nn.maxpool", "nn.avgpool"])
    assert set(res["targets"]) == {"nn.conv", "nn.maxpool", "nn.avgpool"}
    assert not [p for p in vendor.check(tmp_path) if p.severity == "error"]


def test_a3_paper_11_hsi_pca_crashes_when_pixels_lt_components():
    """Was: hsi.pca (and pansharpen_pca / slic) crashed with reshape ValueError when H * W < n_components."""
    rng = np.random.default_rng(0)
    patch = rng.normal(size=(2, 2, 10))
    scores, comps, evr = hsi.pca(patch)
    assert scores.shape == (2, 2, 10)
    assert comps.shape == (10, 10)
    assert evr.shape == (10,)


def test_a3_paper_12_paper_import_static_shape_size_and_batch2_const():
    """Was: paper_import crashed with KeyError on `self.p / x.shape[1]` and misclassified constant tensors with leading dim 2 as batch-sized."""

    class ParamDivSize(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = nn.Parameter(torch.rand(1, 8) + 0.5)
            self.head = nn.Linear(8, 3)

        def forward(self, x):
            return self.head(x + self.p / x.shape[1])

    class ConstDim0Is2(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(8, 3)

        def forward(self, x):
            w = torch.ones(2, 8, device=x.device)
            return self.head((x * w.unsqueeze(0)).sum(dim=1))

    assert rebuild_check(ParamDivSize().eval(), "vec", [8], classes=3)["level"] == "B"
    assert rebuild_check(ConstDim0Is2().eval(), "seq", [2, 8], classes=3)["level"] == "B"


def test_a3_paper_13_latex_label_unescaped_and_none_nan(tmp_path):
    """Was: latex.write stripped backslashes after esc() leaving unescaped %/#/$ in \\label{}, crashed on ref val=None, and dropped \\textbf on NaN test."""
    run = tmp_path / "run_50%_#1"
    run.mkdir()
    board = {
        "metric": "accuracy",
        "top_k": [
            {
                "name": "top1_div",
                "params": 1000,
                "val_mean": 0.9,
                "val_std": 0.0,
                "test": {"score": float("nan")},
                "test_std": 0.0,
                "n_runs": 1,
            },
            {
                "name": "top2_ok",
                "params": 1000,
                "val_mean": 0.85,
                "val_std": 0.0,
                "test": {"score": 0.85},
                "test_std": 0.0,
                "n_runs": 1,
            },
        ],
        "reference": [
            {"name": "SVM", "val": 0.80, "test": {"score": 0.79}},
            {"name": "RF", "val": None, "test": {"score": 0.75}},
        ],
    }
    (run / "leaderboard.json").write_text(json.dumps(board), encoding="utf-8")
    tex = latex.write(run).read_text(encoding="utf-8")
    lbl_line = next(ln for ln in tex.splitlines() if r"\label{" in ln)
    assert "%" not in lbl_line and "#" not in lbl_line
    assert r"\textbf{0.8500}" in tex


def test_a3_paper_14_plot_diagnostics_ndarray_float32_and_ref_none(tmp_path):
    """Was: toolbox.plot diagnostics crashed on NumPy ndarray / float32 inputs, and render_from_run crashed on ref val=None."""
    y_true = np.array([0, 1, 0, 1, 1, 0])
    y_pred = np.array([0, 1, 1, 1, 0, 0])
    y_prob = np.array([0.1, 0.9, 0.6, 0.8, 0.4, 0.2], dtype=np.float32)

    ET.fromstring(plot.confusion_matrix(y_true, y_pred).svg)
    ET.fromstring(plot.roc_curve(y_true, y_prob).svg)
    ET.fromstring(plot.pr_curve(y_true, y_prob).svg)
    ET.fromstring(plot.calibration_curve(y_true, y_prob).svg)

    (tmp_path / "leaderboard.json").write_text(
        json.dumps(
            {
                "metric": "accuracy",
                "top_k": [
                    {
                        "name": "top1_mlp",
                        "params": 1000,
                        "val_mean": 0.9,
                        "val_std": 0.01,
                        "runs": {"val": [0.9, 0.91]},
                    }
                ],
                "reference": [{"name": "SVM", "val": 0.85}, {"name": "RF", "val": None}],
            }
        ),
        encoding="utf-8",
    )
    ET.fromstring(plot.render_from_run("paired_difference", tmp_path).svg)


def test_a3_paper_15_hsi_resample_nan_and_colorize_mi_single_nan():
    """Was: resample_bands returned all-NaN on 1-band cubes or distant Gaussian targets; single NaN zeroed out colorize and mutual_info band_selection."""
    one_band = np.full((2, 2, 1), 5.0)
    res_lin = hsi.resample_bands(one_band, [500.0], [500.0], method="linear")
    assert np.allclose(res_lin, 5.0)

    rng = np.random.default_rng(0)
    cube = rng.uniform(0.1, 1.0, size=(10, 10, 4))
    labels = (cube[:, :, 0] > 0.5).astype(int)
    cube[0, 0, :] = np.nan

    rgb = hsi.colorize(cube)
    assert float(np.nanmax(rgb)) > 0.5

    _, scores = hsi.band_selection(cube, 2, method="mutual_info", labels=labels)
    assert scores[0] > 0.5


def test_a3_paper_16_hsi_mnf_2x1_and_spectral_index_wl_check():
    """Was: hsi.mnf crashed with NaN covariance on 2x1 cubes; hsi.spectral_index crashed with IndexError on mismatched wavelengths length."""
    rng = np.random.default_rng(0)
    t, mat, ev = hsi.mnf(rng.normal(size=(2, 1, 4)))
    assert t.shape == (2, 1, 4) and np.all(np.isfinite(t))

    with pytest.raises(ValueError, match="wavelengths"):
        hsi.spectral_index(np.ones((2, 2, 3)), "ndvi", wavelengths=[400, 500, 600, 700, 850])


def test_a3_paper_17_paper_import_swapaxes_kwargs_and_0d_param_stack():
    """Was: paper_import crashed with TypeError on torch.swapaxes(axis0=..., axis1=...) and RuntimeError on 0-D Parameters in torch.stack."""

    class SwapKwargs(nn.Module):
        def __init__(self):
            super().__init__()
            self.head = nn.Linear(6, 3)

        def forward(self, x):
            return self.head(torch.swapaxes(x, axis0=1, axis1=2).mean(dim=1))

    class Stack0DParam(nn.Module):
        def __init__(self):
            super().__init__()
            self.a = nn.Parameter(torch.tensor(0.5))
            self.b = nn.Parameter(torch.tensor(-0.3))
            self.head = nn.Linear(2, 3)

        def forward(self, x):
            return self.head(x * torch.stack([self.a, self.b]))

    assert rebuild_check(SwapKwargs().eval(), "seq", [6, 8], classes=3)["level"] == "B"
    assert rebuild_check(Stack0DParam().eval(), "vec", [2], classes=3)["level"] == "B"


def test_a3_paper_18_vendor_check_misses_local_var_import(tmp_path):
    """Was: vendor.check._bound_names walked function bodies, missing broken relative imports of function-local variables."""
    vendor.add(tmp_path, ["hsi.pca"])
    (tmp_path / "lib" / "hsi" / "broken_import.py").write_text(
        "from .transform import flat\n", encoding="utf-8"
    )
    probs = vendor.check(tmp_path)
    assert any(p.code == "VENDOR_BROKEN_IMPORT" for p in probs)


def test_a3_paper_19_isodata_split_merge_stale_counts():
    """Was: hsi.isodata indexed pre-split cluster counts during the post-split merge step, skewing merged centroids."""
    pts = np.zeros((100, 2))
    pts[:40, 0] = np.linspace(-0.8, 0.8, 40)
    pts[40:42] = [20.0, 0.0]
    pts[42:] = [20.0, 5.0]
    pts[0], pts[85] = pts[85].copy(), pts[0].copy()
    cube = pts.reshape(10, 10, 2)
    _, cen = hsi.isodata(
        cube, n_clusters=3, max_iter=1, min_samples=2, split_std=0.3, merge_dist=6.0, seed=0
    )
    # Cluster 0 is symmetric around (0, 0); splitting and re-merging its two halves must keep mean ~0.0
    near_zero = [c for c in cen if abs(c[0]) < 5.0]
    assert len(near_zero) == 1 and abs(float(near_zero[0][0])) < 1e-6

