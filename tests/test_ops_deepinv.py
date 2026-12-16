"""Zoo blocks ported from DeepInverse (dlnet/zoo/ops_deepinv.py): DnCNN and DRUNet denoisers.

Closed-form checks (no reference code needed; scripts/verify_deepinv.py compares with the original
modules weight for weight): DnCNN is a residual network, so zeroing its last convolution makes it
the identity; DRUNet has no biases and no norm layers, so it is positively homogeneous
f(a x) = a f(x) (a > 0), and zeroing its tail convolution makes it return zero; the parameter
counts follow the architecture's formulas; the input size need not be a multiple of 8.
"""

import pytest

pytest.importorskip("torch")

import torch

from dlnet import zoo
from dlnet.zoo import ops_deepinv as DI
from dlnet.zoo.core import _build


def _module(name, dims=(4, 16, 16), **params):
    return _build({"op": name, **params}, "map", dims)[0]


# ------------------------------------------------------------------------------------- DnCNN


@pytest.mark.parametrize("norm", ["none", "batch", "instance"])
def test_dncnn_keeps_the_shape_and_trains(norm):
    m = _module("dncnn_block", depth=4, nf=8, norm=norm)
    x = torch.randn(2, 4, 16, 16)
    out = m(x)
    assert out.shape == x.shape
    out.square().mean().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_dncnn_is_the_identity_when_its_last_convolution_is_zero():
    m = _module("dncnn_block", depth=5, nf=8)
    with torch.no_grad():
        m.out_conv.weight.zero_()
        m.out_conv.bias.zero_()
    x = torch.randn(2, 4, 12, 12)
    torch.testing.assert_close(m(x), x)


def test_dncnn_parameter_count_follows_the_architecture():
    c, nf, depth = 4, 8, 6
    m = _module("dncnn_block", dims=(c, 16, 16), depth=depth, nf=nf, norm="none")
    expect = (9 * c * nf + nf) + (depth - 2) * (9 * nf * nf + nf) + (9 * nf * c + c)
    assert sum(p.numel() for p in m.parameters()) == expect
    n = _module("dncnn_block", dims=(c, 16, 16), depth=depth, nf=nf, norm="batch")
    assert (
        sum(p.numel() for p in n.parameters()) == expect + (depth - 2) * 2 * nf
    )  # BN weight + bias


def test_dncnn_state_keys_are_the_originals():
    m = _module("dncnn_block", depth=4, nf=8, norm="batch")
    keys = set(m.state_dict())
    assert {"in_conv.weight", "in_conv.bias", "conv_list.0.weight", "out_conv.weight"} <= keys
    assert "norm_list.1.running_mean" in keys


@pytest.mark.parametrize(
    ("params", "match"),
    [({"depth": 1}, "depth"), ({"nf": 0}, "nf"), ({"norm": "layer"}, "norm")],
)
def test_dncnn_refusals(params, match):
    with pytest.raises(ValueError, match=match):
        zoo.check({"op": "dncnn_block", **params}, "map", (4, 16, 16))


# ------------------------------------------------------------------------------------- DRUNet


def _drunet_params(c, nc0, nb):
    ncs = [nc0 * 2**i for i in range(4)]
    head_tail = 2 * 9 * c * ncs[0]
    resblock = lambda w: 2 * 9 * w * w
    blocks = nb * (sum(resblock(w) for w in ncs[:3]) * 2 + resblock(ncs[3]))
    scales = 2 * sum(4 * ncs[i] * ncs[i + 1] for i in range(3))  # 2x2 stride-2 down and up
    return head_tail + blocks + scales


@pytest.mark.parametrize(("c", "nc0", "nb"), [(4, 8, 1), (3, 8, 2)])
def test_drunet_parameter_count_follows_the_architecture(c, nc0, nb):
    m = _module("drunet_body", dims=(c, 16, 16), nc0=nc0, nb=nb)
    assert sum(p.numel() for p in m.parameters()) == _drunet_params(c, nc0, nb)


@pytest.mark.parametrize("side", [(16, 16), (13, 10), (5, 7), (24, 8)])
def test_drunet_keeps_any_spatial_size(side):
    m = _module("drunet_body", dims=(4, *side), nc0=8, nb=1)
    x = torch.randn(2, 4, *side)
    out = m(x)
    assert out.shape == x.shape
    out.square().mean().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_drunet_is_positively_homogeneous_without_biases_and_norms():
    torch.manual_seed(0)
    m = _module("drunet_body", nc0=8, nb=1).eval()
    for p in m.parameters():
        torch.nn.init.normal_(p, 0, 0.1)
    x = torch.randn(1, 4, 16, 16)
    torch.testing.assert_close(m(3.0 * x), 3.0 * m(x), atol=1e-3, rtol=1e-3)
    assert not any("bias" in k for k in m.state_dict())


def test_drunet_returns_zero_when_its_tail_is_zero():
    m = _module("drunet_body", nc0=8, nb=1)
    with torch.no_grad():
        m.m_tail.weight.zero_()
    assert float(m(torch.randn(1, 4, 16, 16)).abs().max()) == 0.0


def test_drunet_state_keys_are_the_originals():
    keys = set(_module("drunet_body", nc0=8, nb=2).state_dict())
    assert {"m_head.weight", "m_tail.weight", "m_down1.0.res.0.weight", "m_down1.1.res.2.weight",
            "m_down1.2.weight", "m_body.1.res.0.weight", "m_up3.0.weight", "m_up3.1.res.0.weight",
            "m_up1.2.res.2.weight"} <= keys  # fmt: skip


def test_drunet_with_one_block_per_scale_keeps_the_unwrapped_body_key_of_the_original():
    assert "m_body.res.0.weight" in _module("drunet_body", nc0=8, nb=1).state_dict()


@pytest.mark.parametrize(("params", "match"), [({"nc0": 0}, "nc0"), ({"nb": 0}, "nb")])
def test_drunet_refusals(params, match):
    with pytest.raises(ValueError, match=match):
        zoo.check({"op": "drunet_body", **params}, "map", (4, 16, 16))


def test_the_ops_are_registered_with_source_and_licence():
    from dlnet.zoo import catalog

    for name in ("dncnn_block", "drunet_body"):
        e = catalog.entry(name)
        assert "deepinv/deepinv" in e["source"] and e["licence"] == "BSD-3-Clause"


def test_the_padding_helper_rounds_up_to_a_multiple_and_leaves_exact_sizes_alone():
    x = torch.randn(1, 2, 13, 10)
    y = DI.pad_to_multiple(x, 8)
    assert y.shape == (1, 2, 16, 16)
    torch.testing.assert_close(y[..., :13, :10], x)
    assert DI.pad_to_multiple(torch.randn(1, 2, 16, 8), 8).shape == (1, 2, 16, 8)
