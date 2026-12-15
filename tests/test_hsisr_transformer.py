"""HSI super-resolution, transformer line (dlnet/zoo/ops_hsisr_transformer.py).

The shape and forward/backward sweep of every op is tests/test_zoo.py; this file pins the defining
equations (each block recomputed with explicit formulas from its own weights) and the sizes the
blocks must accept. The numerical comparison with the authors' code is scripts/verify_hsisr.py.
"""

import pytest

pytest.importorskip("torch")

import torch
import torch.nn.functional as F

from dlnet import zoo
from dlnet.zoo import families
from dlnet.zoo import ops_hsisr_transformer as T


def _cfg(spec, dims, out=3, head="cls"):
    return {"spec": spec, "input": {"kind": "map", "dims": dims}, "head": head, "out_dim": out}


# ------------------------------------------------------------------------ spectral attention


def test_spectral_attention_matches_the_equation_written_with_explicit_loops():
    torch.manual_seed(0)
    m = T._SpectralMSA(dim=6, dim_head=3, heads=2).eval()
    x = torch.randn(2, 4, 5, 6)  # (b, h, w, c)
    n = 4 * 5
    tokens = x.reshape(2, n, 6)
    q, k, v = m.to_q(tokens), m.to_k(tokens), m.to_v(tokens)
    out_c = torch.zeros(2, n, 6)
    mixed = torch.zeros(2, n, 6)
    for b in range(2):
        for head in range(2):
            sl = slice(head * 3, head * 3 + 3)
            qh, kh, vh = q[b][:, sl].T, k[b][:, sl].T, v[b][:, sl].T  # (d, n): rows are channels
            qh, kh = F.normalize(qh, dim=-1), F.normalize(kh, dim=-1)
            a = torch.softmax((kh @ qh.T) * m.rescale[head], dim=-1)  # (d, d): channel to channel
            mixed[b][:, sl] = (a @ vh).T
    out_c = m.proj(mixed).view(2, 4, 5, 6)
    out_p = m.pos_emb(v.reshape(2, 4, 5, 6).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
    torch.testing.assert_close(m(x), out_c + out_p, atol=1e-5, rtol=1e-5)


def test_spectral_attention_cost_does_not_grow_with_a_quadratic_pixel_matrix():
    m = T._SpectralMSA(dim=8, dim_head=4, heads=2)
    big = torch.randn(1, 40, 40, 8)  # 1600 tokens: a pixel-by-pixel matrix would be 2.5M entries
    assert m(big).shape == big.shape


def test_msab_keeps_the_shape_and_has_the_state_dict_keys_of_the_original():
    m = T.MSAB(8, 4, 2, 2)
    keys = set(m.state_dict())
    assert {"blocks.1.0.to_q.weight", "blocks.0.0.rescale", "blocks.0.0.pos_emb.0.weight",
            "blocks.1.1.norm.weight", "blocks.0.1.fn.net.2.weight"} <= keys  # fmt: skip
    assert m(torch.randn(1, 8, 6, 7)).shape == (1, 8, 6, 7)


def test_spectral_msab_refuses_channels_that_the_heads_do_not_divide():
    with pytest.raises(ValueError, match="spectral_msab"):
        zoo.check({"op": "spectral_msab", "heads": 3, "blocks": 1}, "map", (8, 8, 8))


# ------------------------------------------------------------------------------ Swin RSTB


def test_shifted_window_mask_blocks_attention_across_regions_only():
    blk = T._SwinBlock(dim=8, heads=2, window=4, shift=2, mlp_ratio=2.0)
    mask = blk._mask(8, 8, torch.device("cpu"))
    assert mask.shape == (4, 16, 16)
    assert set(mask.unique().tolist()) <= {0.0, -100.0}
    assert torch.all(mask[0] == 0)  # the top-left window lies inside one region
    assert torch.any(mask[3] == -100.0)  # the bottom-right window wraps around the shift
    assert torch.equal(mask, mask.transpose(1, 2))  # symmetric: i may attend j iff j may attend i


def test_relative_position_index_covers_every_offset_of_the_window():
    att = T._WindowAttention(8, 4, 2)
    idx = att.relative_position_index
    assert idx.shape == (16, 16) and int(idx.max()) == (2 * 4 - 1) ** 2 - 1
    assert att.relative_position_bias_table.shape == ((2 * 4 - 1) ** 2, 2)
    assert torch.equal(idx.diagonal(), torch.full((16,), (4 - 1) * (2 * 4 - 1) + (4 - 1)))


def test_window_partition_and_reverse_are_inverses():
    x = torch.randn(2, 8, 12, 5)
    w = T._window_partition(x, 4)
    assert w.shape == (2 * 2 * 3, 4, 4, 5)
    torch.testing.assert_close(T._window_reverse(w, 4, 8, 12), x)


def test_rstb_is_the_residual_of_its_conv_over_the_swin_blocks():
    torch.manual_seed(0)
    m = T.RSTB(8, 2, 2, 4, 2.0).eval()
    x = torch.randn(1, 8, 8, 8)
    tokens = x.flatten(2).transpose(1, 2)
    y = m.residual_group(tokens, (8, 8)).transpose(1, 2).reshape(1, 8, 8, 8)
    torch.testing.assert_close(m(x), m.conv(y) + x, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("size", [(8, 8), (13, 11), (5, 5), (3, 20)])
def test_rstb_accepts_sizes_that_are_not_multiples_of_the_window(size):
    m = T.RSTB(8, 2, 2, 4, 2.0)
    x = torch.randn(1, 8, *size)
    y = m(x)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_a_window_larger_than_the_map_is_shrunk_and_not_shifted():
    m = T.RSTB(8, 2, 2, 8, 2.0, min_side=4)
    assert m.window == 4
    assert all(b.shift_size == 0 for b in m.residual_group.blocks)


def test_rstb_state_dict_keys_follow_swinir():
    keys = set(T.RSTB(8, 2, 2, 4, 2.0).state_dict())
    assert {"residual_group.blocks.0.norm1.weight", "residual_group.blocks.1.attn.qkv.bias",
            "residual_group.blocks.1.attn.relative_position_bias_table",
            "residual_group.blocks.0.mlp.fc2.weight", "conv.weight"} <= keys  # fmt: skip
    assert "conv.0.weight" in set(T.RSTB(8, 1, 2, 4, 2.0, "3conv").state_dict())


@pytest.mark.parametrize(
    ("params", "dims"),
    [
        ({"heads": 3}, (8, 8, 8)),
        ({"depth": 0}, (8, 8, 8)),
        ({"resi_connection": "3conv"}, (2, 8, 8)),
    ],
)
def test_swinir_rstb_refuses_shapes_it_cannot_build(params, dims):
    with pytest.raises(ValueError, match="swinir_rstb"):
        zoo.check({"op": "swinir_rstb", **params}, "map", dims)


# ---------------------------------------------------------------------------------- families


@pytest.mark.parametrize("family", ["swinir", "mst"])
def test_transformer_families_build_and_train_a_super_resolution_net(family):
    cfg = {"family": family, "width": 16, "depth": 2, "dropout": 0.0, "scale": 2}
    families.complete(cfg, "hsi_sr", (8, 12, 12), 8)
    model = zoo.build_model(cfg)
    out = model(torch.randn(2, 8, 12, 12))
    assert out.shape == (2, 8, 24, 24)
    out.mean().backward()
    assert all(p.grad is not None for p in model.parameters() if p.requires_grad)
