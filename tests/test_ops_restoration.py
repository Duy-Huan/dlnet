"""NAFNet blocks (dlnet/zoo/ops_restoration.py) and the image restoration families: shapes, gradients,
closed forms. scripts/verify_nafnet.py compares with the authors' code."""

from __future__ import annotations

import pytest
import torch

from dlnet.zoo import catalog, core, families
from dlnet.zoo import ops_restoration as O

DIMS = (8, 16, 16)


def _build(op, dims=DIMS, **kw):
    return core.build_model({"spec": {"op": op, **kw}, "input": {"kind": "map", "dims": list(dims)},
                             "head": "sr1", "out_dim": 3}).body  # fmt: skip


def test_layer_norm_works_on_the_channels_of_each_pixel():
    x = torch.randn(2, 6, 5, 4)
    m = O.LayerNorm2d(6)
    want = torch.nn.functional.layer_norm(x.permute(0, 2, 3, 1), (6,), eps=1e-6)
    assert torch.allclose(m(x), want.permute(0, 3, 1, 2), atol=1e-5)
    m.weight.data[:] = 2.0
    m.bias.data[:] = 1.0
    assert torch.allclose(m(x), 2 * want.permute(0, 3, 1, 2) + 1, atol=1e-5)


def test_block_is_the_identity_at_the_start_and_trains():
    torch.manual_seed(0)
    m = O.NAFBlock(8, 2, 2)
    x = torch.randn(2, 8, 9, 7)
    assert torch.equal(m(x), x)  # beta = gamma = 0
    m.beta.data[:] = m.gamma.data[:] = 0.5
    y = m(x)
    assert y.shape == x.shape and not torch.allclose(y, x)
    y.square().sum().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def test_block_parameters_follow_the_paper():
    """Fig. 3 with expansions 2 and 2: 1x1 c->2c, 3x3 depth-wise 2c, SCA c->c, 1x1 c->c; 1x1 c->2c,
    1x1 c->c; two LayerNorms (2c each) and two scales (c each)."""
    c = 8
    conv = lambda i, o: i * o + o
    want = conv(c, 2 * c) + 2 * c * 10 + conv(c, c) * 2 + conv(c, 2 * c) + conv(c, c) + 6 * c
    assert sum(p.numel() for p in O.NAFBlock(c, 2, 2).parameters()) == want


@pytest.mark.parametrize("size", [(16, 16), (17, 21), (5, 3)])
def test_body_takes_every_size(size):
    torch.manual_seed(0)
    m = O.NAFNetBody(8, levels=2, blocks=1, middle=1)
    x = torch.randn(1, 8, *size)
    y = m(x)
    assert y.shape == x.shape
    y.square().sum().backward()
    assert all(p.grad is not None for p in m.parameters())


def test_ops_are_registered_with_their_source():
    for name in ("nafblock", "nafnet_body"):
        e = catalog.entry(name)
        assert (
            e["licence"] == "MIT"
            and "megvii-research/NAFNet" in e["source"]
            and "restoration" in e["domains"]
        )
        assert _build(name)(torch.randn(1, *DIMS)).shape == (1, *DIMS)


@pytest.mark.parametrize("op, kw", [("nafblock", {"dw_expand": 0}), ("nafnet_body", {"levels": 0}),
                                    ("nafnet_body", {"blocks": 0}), ("nafnet_body", {"middle": 0})])  # fmt: skip
def test_wrong_parameters_are_refused(op, kw):
    with pytest.raises(ValueError, match=op):
        _build(op, **kw)


@pytest.mark.parametrize(
    "bands, fams", [(3, families.RESTORATION), (12, families.RESTORATION_CUBE)]
)
def test_families_start_as_the_identity_and_take_other_sizes(bands, fams):
    for fam in fams:
        torch.manual_seed(0)
        cfg = {"family": fam, "width": 16, "depth": 1, "dropout": 0.0, "scale": 1}
        m = families.build(cfg, "restoration", (bands, 32, 32), bands).eval()
        for side in ((32, 32), (45, 38)):
            x = torch.rand(1, bands, *side)
            y = m(x)
            assert y.shape == x.shape, fam
            assert torch.allclose(y, x, atol=1e-6), fam  # the correction of the head starts at 0


def test_families_upscale():
    cfg = {"family": "nafnet", "width": 16, "depth": 1, "dropout": 0.0, "scale": 3}
    m = families.build(cfg, "restoration", (3, 16, 16), 3)
    assert m(torch.rand(1, 3, 16, 16)).shape == (1, 3, 48, 48)
