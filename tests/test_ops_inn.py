"""Invertible affine-coupling block (dlnet/zoo/ops_inn.py, CDDFuse eq. 4): exact inverse and closed form."""

import pytest

pytest.importorskip("torch")

import torch

from dlnet import zoo
from dlnet.zoo import catalog, ops_inn
from dlnet.zoo.core import _build


def _perturbed(m):
    """Random weights everywhere: a freshly built block starts as the identity."""
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * 0.3)
    return m


@pytest.mark.parametrize(("c", "layers", "expand"), [(8, 1, 2), (6, 3, 2), (10, 2, 4)])
def test_the_block_is_exactly_invertible_for_any_weights(c, layers, expand):
    m = _perturbed(ops_inn.InvertibleBlock(c, layers, expand)).eval()
    x = torch.randn(2, c, 9, 7)
    y = m(x)
    assert not torch.allclose(y, x)
    torch.testing.assert_close(m.inverse(y), x, atol=1e-4, rtol=1e-4)


def test_one_layer_is_the_published_coupling():
    layer = _perturbed(ops_inn.CouplingLayer(8, 2)).eval()
    x = torch.randn(2, 8, 5, 5)
    x1, x2 = x[:, :4], x[:, 4:]
    y2 = x2 + layer.i1(x1)
    s = layer.i2(y2)
    y1 = x1 * torch.exp(2.0 * torch.tanh(s / 2.0)) + layer.i3(y2)
    torch.testing.assert_close(layer(x), torch.cat([y1, y2], 1))


def test_a_fresh_block_starts_as_the_identity():
    m = ops_inn.InvertibleBlock(8, 3, 2).eval()
    x = torch.randn(2, 8, 6, 6)
    torch.testing.assert_close(m(x), x)


def test_the_soft_clamp_bounds_the_scale():
    layer = ops_inn.CouplingLayer(4, 2)
    s = layer.scale(torch.tensor([-1e4, 0.0, 1e4]))
    assert (
        s.min() >= torch.exp(torch.tensor(-2.0)) - 1e-6
        and s.max() <= torch.exp(torch.tensor(2.0)) + 1e-6
    )
    assert s[1] == 1.0


def test_the_op_keeps_the_shape_and_trains():
    m = _build({"op": "inn_coupling_block", "layers": 2, "expand": 2}, "map", (8, 12, 12))[0]
    x = torch.randn(2, 8, 12, 12)
    assert m(x).shape == x.shape
    _perturbed(m)(x).square().mean().backward()
    assert all(p.grad is not None for p in m.parameters())


@pytest.mark.parametrize(
    ("dims", "params"), [((7, 8, 8), {}), ((8, 8, 8), {"layers": 0}), ((8, 8, 8), {"expand": 0})]
)
def test_refusals(dims, params):
    with pytest.raises(ValueError, match="inn_coupling_block"):
        zoo.check({"op": "inn_coupling_block", "layers": 2, "expand": 2, **params}, "map", dims)


def test_the_op_is_declared_from_the_paper_without_a_licence():
    e = catalog.entry("inn_coupling_block")
    assert (
        "2211.14461" in e["source"]
        and e["licence"] == "original (written from the paper or by DLNet)"
    )
