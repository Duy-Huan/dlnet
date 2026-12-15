"""HSI super-resolution, tensor line (dlnet/zoo/ops_hsisr_tensor.py): low-rank structure of the cube.

Closed-form tests: each block is compared with the single dense operator it factorises. Shape and
forward/backward of every op are swept by tests/test_zoo.py.
"""

import pytest

pytest.importorskip("torch")

import torch
import torch.nn.functional as F

from dlnet import zoo
from dlnet.zoo import families
from dlnet.zoo import ops_hsisr_tensor as T


def test_cp_conv_equals_the_dense_convolution_of_its_reconstructed_cp_kernel():
    torch.manual_seed(0)
    m = T.CPConv(6, rank=4, k=3).eval()
    a = m.pw_out.weight[:, :, 0, 0]  # (out, R)
    b = m.pw_in.weight[:, :, 0, 0]  # (R, in)
    u, v = m.dw_h.weight[:, 0, :, 0], m.dw_w.weight[:, 0, 0, :]  # (R, k) each
    kernel = torch.einsum("or,rc,ri,rj->ocij", a, b, u, v)  # sum_r A[o,r] B[r,c] u[r,i] v[r,j]
    x = torch.randn(2, 6, 9, 7)
    want = F.conv2d(x, kernel, m.pw_out.bias, padding=1)
    torch.testing.assert_close(m(x), want, atol=1e-5, rtol=1e-5)


def test_cp_conv_has_far_fewer_parameters_than_the_dense_convolution():
    c, k, rank = 32, 3, 8
    dense = c * c * k * k
    cp = sum(p.numel() for p in T.CPConv(c, rank=rank, k=k).parameters())
    assert cp == c * rank + rank * k + rank * k + rank * c + c  # in, two depthwise, out, bias
    assert cp < dense / 4


def test_spectral_subspace_is_a_rank_r_operator_on_every_pixel_spectrum():
    torch.manual_seed(0)
    m = T.SpectralSubspace(8, rank=3, residual=False).eval()
    p = m.up.weight[:, :, 0, 0] @ m.down.weight[:, :, 0, 0]  # (C, C) operator
    assert torch.linalg.matrix_rank(p) == 3
    x = torch.randn(2, 8, 5, 4)
    want = torch.einsum("oc,bchw->bohw", p, x)
    torch.testing.assert_close(m(x), want, atol=1e-5, rtol=1e-5)


def test_spectral_subspace_residual_adds_the_input():
    m = T.SpectralSubspace(8, rank=2, residual=True).eval()
    x = torch.randn(1, 8, 3, 3)
    torch.testing.assert_close(m(x), x + m.up(m.down(x)))


def test_spectral_subspace_output_lies_in_the_span_of_its_basis():
    m = T.SpectralSubspace(8, rank=2, residual=False).eval()
    y = m(torch.randn(1, 8, 6, 6)).reshape(8, -1)  # spectra as columns
    assert torch.linalg.matrix_rank(y, atol=1e-5) <= 2


@pytest.mark.parametrize(
    ("op", "params", "dims"),
    [
        ("cp_conv", {"rank": 0, "k": 3}, (8, 8, 8)),
        ("cp_conv", {"rank": 4, "k": 4}, (8, 8, 8)),
        ("spectral_subspace", {"rank": 0, "residual": 1}, (8, 8, 8)),
        ("spectral_subspace", {"rank": 9, "residual": 1}, (8, 8, 8)),
    ],
)
def test_tensor_ops_refuse_invalid_parameters(op, params, dims):
    with pytest.raises(ValueError, match=op):
        zoo.check({"op": op, **params}, "map", dims)


def test_tensor_family_builds_and_trains_a_super_resolution_net():
    cfg = {"family": "lowrank", "width": 16, "depth": 2, "dropout": 0.0, "scale": 2}
    families.complete(cfg, "hsi_sr", (8, 12, 12), 8)
    model = zoo.build_model(cfg)
    out = model(torch.randn(2, 8, 12, 12))
    assert out.shape == (2, 8, 24, 24)
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
