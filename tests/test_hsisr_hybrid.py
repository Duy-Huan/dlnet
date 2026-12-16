"""HSI super-resolution, hybrid line (dlnet/zoo/ops_hsisr_hybrid.py): unrolled proximal gradient.

The forward model is the function-form operator A = D B (circular blur B with a symmetric Gaussian
kernel, then decimation D by the scale). Invariants (skills/deep-unfolding): the operator and its
adjoint satisfy <A x, r> = <x, A^T r>; ||A|| <= 1; a stage whose learned prox is the identity IS
the classical gradient step x - eta A^T (A x - y), checked against the dense matrix of A.
"""

import pytest

pytest.importorskip("torch")

import torch

from dlnet import zoo
from dlnet.zoo import families
from dlnet.zoo import ops_hsisr_hybrid as H


def _dense_operator(c, side, scale, kernel):
    """Dense matrix of A on (c, side*scale, side*scale) -> (c, side, side), built column by column."""
    n_in, n_out = c * (side * scale) ** 2, c * side**2
    cols = []
    for i in range(n_in):
        e = torch.zeros(n_in)
        e[i] = 1.0
        cols.append(
            H.degrade(e.view(1, c, side * scale, side * scale), scale, kernel).reshape(n_out)
        )
    return torch.stack(cols, 1)  # (n_out, n_in)


def test_gaussian_kernel_is_normalised_symmetric_and_odd():
    k = H.gaussian_kernel(5, 1.0)
    assert k.shape == (5, 5) and abs(float(k.sum()) - 1.0) < 1e-6
    assert torch.allclose(k, k.flip(0)) and torch.allclose(k, k.flip(1)) and torch.allclose(k, k.T)


def test_the_adjoint_operator_is_the_transpose_of_the_degradation():
    torch.manual_seed(0)
    k = H.gaussian_kernel(5, 1.2)
    x, r = torch.randn(2, 3, 12, 12), torch.randn(2, 3, 6, 6)
    lhs = (H.degrade(x, 2, k) * r).sum()
    rhs = (x * H.degrade_adjoint(r, 2, k)).sum()
    torch.testing.assert_close(lhs, rhs, atol=1e-4, rtol=1e-4)


def test_the_degradation_has_spectral_norm_at_most_one_so_step_one_is_safe():
    a = _dense_operator(1, 4, 2, H.gaussian_kernel(3, 0.8))
    assert float(torch.linalg.matrix_norm(a, ord=2)) <= 1.0 + 1e-5


def test_pack_and_unpack_are_inverse_pixel_shuffles():
    x = torch.randn(2, 3, 8, 8)
    assert H.pack(x, 2).shape == (2, 12, 4, 4)
    torch.testing.assert_close(H.unpack(H.pack(x, 2), 2), x)


def test_a_stage_with_identity_prox_is_the_classical_gradient_step():
    torch.manual_seed(0)
    c, side, s = 2, 4, 2
    stage = H.PGStage(c, s, sigma=0.8, ksize=3, hidden=4).eval()
    x = torch.randn(1, c, side * s, side * s)
    y = torch.randn(1, c, side, side)
    a = _dense_operator(c, side, s, stage.kernel)
    xv, yv = x.reshape(-1), y.reshape(-1)
    want = (xv - float(stage.eta) * a.T @ (a @ xv - yv)).view_as(x)
    out = stage(torch.cat([H.pack(x, s), y], 1))
    torch.testing.assert_close(H.unpack(out[:, : c * s * s], s), want, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out[:, c * s * s :], y)  # the measurement is carried unchanged


def test_a_trained_prox_changes_the_step_but_not_the_carried_measurement():
    c, s = 2, 2
    stage = H.PGStage(c, s, sigma=0.8, ksize=3, hidden=4)
    torch.nn.init.normal_(stage.prox[2].weight, std=0.5)
    state = torch.randn(1, c * s * s + c, 4, 4)
    out = stage(state)
    assert not torch.allclose(
        out[:, : c * s * s], H.PGStage(c, s, 0.8, 3, 4).eval()(state)[:, : c * s * s]
    )
    torch.testing.assert_close(out[:, c * s * s :], state[:, c * s * s :])


def test_init_stacks_the_packed_bicubic_estimate_and_the_measurement():
    y = torch.randn(1, 3, 6, 6)
    out = H.UnfoldInit(2)(y)
    assert out.shape == (1, 3 * 4 + 3, 6, 6)
    torch.testing.assert_close(out[:, 12:], y)
    up = torch.nn.functional.interpolate(y, scale_factor=2, mode="bicubic", align_corners=False)
    torch.testing.assert_close(H.unpack(out[:, :12], 2), up)


@pytest.mark.parametrize(
    ("op", "params", "dims"),
    [
        (
            "sr_pg_stage",
            {"scale": 2, "sigma": 0.8, "ksize": 3, "hidden": 8},
            (7, 8, 8),
        ),  # 7 != 5 * C
        (
            "sr_pg_stage",
            {"scale": 2, "sigma": 0.8, "ksize": 4, "hidden": 8},
            (10, 8, 8),
        ),  # even kernel
        ("sr_pg_stage", {"scale": 2, "sigma": 0.0, "ksize": 3, "hidden": 8}, (10, 8, 8)),
        ("sr_unfold_out", {"scale": 2}, (7, 8, 8)),
        ("sr_unfold_init", {"scale": 1}, (4, 8, 8)),
    ],
)
def test_unfolding_ops_refuse_shapes_and_operators_they_cannot_build(op, params, dims):
    with pytest.raises(ValueError, match=op):
        zoo.check({"op": op, **params}, "map", dims)


@pytest.mark.parametrize("scale", [2, 4])
def test_unfolded_family_builds_and_trains_a_super_resolution_net(scale):
    cfg = {"family": "unfold", "width": 8, "depth": 2, "dropout": 0.0, "scale": scale}
    families.complete(cfg, "hsi_sr", (3, 8, 8), 3)
    model = zoo.build_model(cfg)
    out = model(torch.randn(2, 3, 8, 8))
    assert out.shape == (2, 3, 8 * scale, 8 * scale)
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
