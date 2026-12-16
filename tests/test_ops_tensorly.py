"""Zoo layers ported from TensorLy-Torch (dlnet/zoo/ops_tensorly.py): TT convolution, tensor contraction
layer, tensor regression layer. Closed-form checks against the dense tensors the factorisations stand
for (scripts/verify_tensorly.py compares with the original modules weight for weight)."""

import pytest

pytest.importorskip("torch")

import torch
import torch.nn.functional as F

from dlnet import zoo
from dlnet.zoo import catalog
from dlnet.zoo.core import _build


def _module(name, dims=(8, 12, 10), **params):
    return _build({"op": name, **params}, "map", dims)[0]


# ------------------------------------------------------------------------------------ tt_conv


def test_tt_conv_equals_the_dense_convolution_of_its_tensor_train_kernel():
    torch.manual_seed(0)
    m = _module("tt_conv", rank=4, k=3)
    e, d = m.pw_out.weight[:, :, 0, 0], m.conv_w.weight[:, :, 0, :]
    b, a = m.conv_h.weight[:, :, :, 0], m.pw_in.weight[:, :, 0, 0]
    kernel = torch.einsum("od,dbj,bai,ac->ocij", e, d, b, a)  # W[o, c, i, j]
    x = torch.randn(2, 8, 12, 10)
    ref = F.conv2d(x, kernel, padding=1) + m.pw_out.bias.view(1, -1, 1, 1)
    torch.testing.assert_close(m(x), ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(("c", "r", "k"), [(8, 4, 3), (6, 5, 5)])
def test_tt_conv_parameter_count_and_gradients(c, r, k):
    m = _module("tt_conv", dims=(c, 9, 9), rank=r, k=k)
    assert sum(p.numel() for p in m.parameters()) == c * r + 2 * r * r * k + r * c + c
    m(torch.randn(2, c, 9, 9)).square().mean().backward()
    assert all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize("params", [{"rank": 0, "k": 3}, {"rank": 4, "k": 4}, {"rank": 4, "k": 0}])
def test_tt_conv_refusals(params):
    with pytest.raises(ValueError, match="tt_conv"):
        zoo.check({"op": "tt_conv", **params}, "map", (8, 12, 10))


# ---------------------------------------------------------------------------------------- tcl


def test_tcl_is_the_mode_wise_product_with_its_factors():
    m = _module("tcl", ratio=0.5)
    x = torch.randn(3, 8, 12, 10)
    ref = torch.einsum("bchw,rc,sh,tw->brst", x, m.factor_0, m.factor_1, m.factor_2)
    out = m(x)
    assert out.shape == (3, 4, 6, 5)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
    out.square().mean().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_tcl_ranks_are_ceil_of_ratio_times_size_and_at_least_one():
    m = _module("tcl", dims=(3, 5, 7), ratio=0.25)
    assert [tuple(getattr(m, f"factor_{i}").shape) for i in range(3)] == [(1, 3), (2, 5), (2, 7)]


@pytest.mark.parametrize("ratio", [0.0, 1.5])
def test_tcl_refusals(ratio):
    with pytest.raises(ValueError, match="tcl"):
        zoo.check({"op": "tcl", "ratio": ratio}, "map", (8, 12, 10))


# ------------------------------------------------------------------------- tensor_regression


def _dense(m):
    f = [p for p in m.factors]
    if m.fact == "cp":
        w = sum(
            m.weights[r]
            * torch.einsum("a,b,c,o->abco", f[0][:, r], f[1][:, r], f[2][:, r], f[3][:, r])
            for r in range(m.weights.numel())
        )
        return w
    if m.fact == "tucker":
        w = m.core
        for mode, u in enumerate(f):
            w = torch.movedim(torch.tensordot(u, w, dims=([1], [mode])), 0, mode)
        return w
    w = f[0][0]  # (C, r1)
    for g in f[1:-1]:
        w = torch.tensordot(w, g, dims=([-1], [0]))  # (C, H, ..., r)
    return torch.tensordot(w, f[-1][:, :, 0], dims=([-1], [0]))


@pytest.mark.parametrize("fact", ["cp", "tucker", "tt"])
def test_tensor_regression_contracts_the_input_with_the_dense_weight_tensor(fact):
    torch.manual_seed(0)
    m = _module("tensor_regression", dims=(4, 5, 6), out=3, factorization=fact, rank=2)
    x = torch.randn(2, 4, 5, 6)
    dense = _dense(m)
    assert dense.shape == (4, 5, 6, 3)
    torch.testing.assert_close(m.full_weight(), dense, atol=1e-5, rtol=1e-5)
    ref = torch.einsum("bchw,chwo->bo", x, dense) + m.bias
    out = m(x)
    assert out.shape == (2, 3)
    torch.testing.assert_close(out, ref, atol=1e-4, rtol=1e-4)
    out.square().mean().backward()
    assert all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize(("fact", "rank", "expect"), [
    ("cp", 3, 3 + (4 + 5 + 6 + 2) * 3 + 2),
    ("tucker", 3, 3 * 3 * 3 * 2 + (4 * 3 + 5 * 3 + 6 * 3 + 2 * 2) + 2),
    ("tt", 3, 1 * 4 * 3 + 3 * 5 * 3 + 3 * 6 * 3 + 3 * 2 * 1 + 2),
])  # fmt: skip
def test_tensor_regression_parameter_counts(fact, rank, expect):
    m = _module("tensor_regression", dims=(4, 5, 6), out=2, factorization=fact, rank=rank)
    assert sum(p.numel() for p in m.parameters()) == expect


@pytest.mark.parametrize("fact", ["cp", "tucker", "tt"])
def test_the_initial_output_has_about_unit_variance_for_unit_variance_input(fact):
    torch.manual_seed(0)
    outs = []
    for _ in range(12):
        m = _module("tensor_regression", dims=(6, 8, 8), out=16, factorization=fact, rank=4)
        outs.append(m(torch.randn(32, 6, 8, 8)))
    var = torch.cat(outs).var().item()
    assert 0.3 < var < 3.0, var  # a loose bound: random low-rank weights are heavy-tailed


@pytest.mark.parametrize("params", [{"out": 0}, {"rank": 0}, {"factorization": "ring"}])
def test_tensor_regression_refusals(params):
    full = {"out": 3, "factorization": "cp", "rank": 2, **params}
    with pytest.raises(ValueError, match="tensor_regression"):
        zoo.check({"op": "tensor_regression", **full}, "map", (4, 5, 6))


def test_the_ops_are_registered_with_source_and_licence():
    for name in ("tt_conv", "tcl", "tensor_regression"):
        e = catalog.entry(name)
        assert "tensorly/tensorly-torch" in e["source"] and e["licence"] == "BSD-3-Clause"
