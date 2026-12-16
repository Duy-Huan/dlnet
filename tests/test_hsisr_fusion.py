"""HSI super-resolution, fusion line (dlnet/zoo/ops_hsisr_fusion.py): LR-HSI + HR-MSI.

The typed grammar passes ONE tensor, so the two inputs travel packed in channels: the state is
[hsi (C channels) | msi (m channels)] on the high-resolution grid (the low-resolution cube already
upsampled). The fusion ops update the HSI part and carry the MSI part unchanged; `fusion_out`
returns the HSI part. Invariants checked here: the packing round-trips; response-guided injection
with orthonormal response rows makes the result consistent with the MSI (R x' = msi, closed form
against a dense R); the gated unit is exactly its two branches at a closed / open gate; the
cross-attention equals an independent einsum reference and does not depend on the pixel order; a
packed network trains.
"""

import pytest

pytest.importorskip("torch")

import torch

from dlnet import zoo
from dlnet.zoo import ops_hsisr_fusion as FU
from dlnet.zoo.core import _build

C, M = 8, 4  # bands, MSI channels (the op defaults)


def _state(n=2, side=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(n, C + M, side, side, generator=g)


def _module(name, **params):
    return _build({"op": name, **params}, "map", (C + M, 8, 8))[0]


def test_pack_and_split_are_inverse():
    h, m = torch.randn(2, C, 8, 8), torch.randn(2, M, 8, 8)
    s = FU.pack_pair(h, m)
    assert s.shape == (2, C + M, 8, 8)
    h2, m2 = FU.split_pair(s, C)
    torch.testing.assert_close(h2, h)
    torch.testing.assert_close(m2, m)


def test_the_default_response_has_orthonormal_rows_that_sum_contiguous_bands():
    r = FU.default_response(M, C)
    assert r.shape == (M, C)
    torch.testing.assert_close(r @ r.T, torch.eye(M), atol=1e-6, rtol=0)
    assert torch.count_nonzero(r[0]) == C // M and torch.count_nonzero(r[:, 0]) == 1


def test_injection_makes_the_estimate_consistent_with_the_msi():
    m = _module("fuse_inject")
    s = _state()
    out = m(s)
    r = m.response.weight.flatten(1)  # (M, C) dense response
    hsi, msi = FU.split_pair(s, C)
    expect = hsi + m.eta * torch.einsum(
        "mc,bmhw->bchw", r, msi - torch.einsum("mc,bchw->bmhw", r, hsi)
    )
    torch.testing.assert_close(out[:, :C], expect, atol=1e-5, rtol=1e-5)
    # eta = 1 and R R^T = I: the corrected cube reproduces the MSI exactly
    torch.testing.assert_close(
        torch.einsum("mc,bchw->bmhw", r, out[:, :C]), msi, atol=1e-5, rtol=1e-5
    )
    torch.testing.assert_close(out[:, C:], msi)  # the MSI is carried unchanged


def test_injection_leaves_a_consistent_estimate_alone():
    m = _module("fuse_inject")
    r = m.response.weight.flatten(1)
    hsi = torch.randn(2, C, 8, 8)
    msi = torch.einsum("mc,bchw->bmhw", r, hsi)
    out = m(FU.pack_pair(hsi, msi))
    torch.testing.assert_close(out[:, :C], hsi, atol=1e-5, rtol=1e-5)


def test_gated_unit_is_its_msi_branch_when_closed_and_its_hsi_branch_when_open():
    m = _module("fuse_gated")
    s = _state()
    hsi, msi = FU.split_pair(s, C)
    with torch.no_grad():
        m.gate.weight.zero_()
        m.gate.bias.fill_(-60.0)  # z = 0
    torch.testing.assert_close(m(s)[:, :C], torch.tanh(m.from_msi(msi)), atol=1e-5, rtol=1e-5)
    with torch.no_grad():
        m.gate.bias.fill_(60.0)  # z = 1
    torch.testing.assert_close(m(s)[:, :C], torch.tanh(m.from_hsi(hsi)), atol=1e-5, rtol=1e-5)


def test_cross_attention_matches_an_independent_reference():
    torch.manual_seed(0)
    m = _module("fuse_cross_attn", heads=2, dim=8)
    s = _state()
    hsi, msi = FU.split_pair(s, C)
    b, _, h, w = hsi.shape
    q = m.to_q(hsi).reshape(b, 2, 4, h * w)
    k = m.to_k(msi).reshape(b, 2, 4, h * w)
    v = m.to_v(msi).reshape(b, 2, 4, h * w)
    q, k = torch.nn.functional.normalize(q, dim=-1), torch.nn.functional.normalize(k, dim=-1)
    att = torch.softmax(torch.einsum("bhdn,bhen->bhde", q, k) * m.temperature.view(1, 2, 1, 1), -1)
    ref = m.proj(torch.einsum("bhde,bhen->bhdn", att, v).reshape(b, 8, h, w))
    torch.testing.assert_close(m(s)[:, :C], hsi + ref, atol=1e-5, rtol=1e-5)


def test_cross_attention_does_not_depend_on_the_pixel_order():
    torch.manual_seed(1)
    m = _module("fuse_cross_attn", heads=2, dim=8)
    s = _state()
    perm = torch.randperm(64)
    flat = s.flatten(2)
    out = m(s).flatten(2)
    out_p = m(flat[:, :, perm].reshape_as(s)).flatten(2)
    torch.testing.assert_close(out_p, out[:, :, perm], atol=1e-5, rtol=1e-5)


def test_concat_fusion_is_a_residual_on_the_hsi_part():
    m = _module("fuse_concat")
    s = _state()
    with torch.no_grad():
        for p in m.parameters():
            p.zero_()
    torch.testing.assert_close(m(s), s)


def test_fusion_out_returns_the_hsi_part():
    s = _state()
    torch.testing.assert_close(_module("fusion_out")(s), s[:, :C])


@pytest.mark.parametrize(
    ("name", "params", "dims"),
    [
        ("fuse_inject", {}, (3, 8, 8)),  # fewer bands than MSI channels
        ("fuse_gated", {}, (4, 8, 8)),  # no bands at all
        ("fuse_concat", {"msi": 0}, (8, 8, 8)),
        ("fuse_cross_attn", {"heads": 3, "dim": 8}, (C + M, 8, 8)),  # dim % heads
        ("fusion_out", {}, (2, 8, 8)),
        ("fuse_inject", {"msi": 9}, (17, 8, 8)),  # more MSI channels than bands
    ],
)
def test_fusion_ops_refuse_a_state_that_is_not_the_packed_pair(name, params, dims):
    with pytest.raises(ValueError, match=name):
        zoo.check({"op": name, **params}, "map", dims)


def test_a_packed_fusion_network_trains_towards_the_hsi_target():
    torch.manual_seed(0)
    spec = {
        "op": "seq",
        "body": [
            {"op": "fuse_concat"},
            {"op": "fuse_gated"},
            {"op": "fuse_cross_attn", "heads": 2, "dim": 8},
            {"op": "fuse_inject"},
            {"op": "fusion_out"},
        ],
    }
    info = zoo.check(spec, "map", (C + M, 8, 8))
    assert (info["kind"], tuple(info["dims"])) == ("map", (C, 8, 8))
    model = _build(spec, "map", (C + M, 8, 8))[0]
    hsi = torch.randn(4, C, 8, 8)
    msi = torch.einsum("mc,bchw->bmhw", FU.default_response(M, C), hsi)
    x, y = FU.pack_pair(hsi + 0.5 * torch.randn_like(hsi), msi), hsi
    opt = torch.optim.Adam(model.parameters(), 1e-2)
    first = None
    for _ in range(60):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        first = first if first is not None else float(loss)
    assert float(loss) < 0.5 * first
