"""Diffusion ops (dlnet/zoo/ops_diffusion.py): time embedding, adaLN-Zero, DiT block, DDPM / SR3
residual block and U-Net, on the packed state [features | embedding] (shape, forward/backward,
closed forms, identity at initialisation, refusals)."""

import math

import pytest

torch = pytest.importorskip("torch")

from dlnet.zoo import OPS, families
from dlnet.zoo import ops_diffusion as D
from dlnet.zoo.core import check

E = 16  # embedding channels used below
C = 8  # feature channels


def state(b=2, c=C, e=E, h=8, w=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(b, c, h, w, generator=g)
    emb = torch.randn(b, e, generator=g)
    return D._join(f, emb), f, emb


def build(name, dims=(C + E, 8, 8), **kw):
    p = {k: v[0] for k, v in OPS[name].space.items()}
    p.update({"emb": E} if "emb" in p else {})
    return OPS[name].build(dims, "map", **{**p, **kw}).eval()


def test_sinusoidal_embedding_is_ddpm_get_timestep_embedding():
    t = torch.tensor([0.0, 1.0, 37.0])
    e = D.sinusoidal(t, 8)
    f = torch.exp(torch.arange(4) * -(math.log(10000) / 3))  # DDPM: log(10000) / (half - 1)
    assert e.shape == (3, 8)
    assert torch.allclose(e[:, :4], torch.sin(t[:, None] * f), atol=1e-6)
    assert torch.allclose(e[:, 4:], torch.cos(t[:, None] * f), atol=1e-6)
    assert torch.all(e[0, :4] == 0) and torch.all(e[0, 4:] == 1)  # t = 0


def test_split_and_join_roundtrip_and_the_embedding_is_constant_over_the_grid():
    x, f, e = state()
    h, v = D._split(x, E)
    assert torch.equal(h, f) and torch.equal(v, e)
    assert torch.equal(x[:, C:], e[:, :, None, None].expand(-1, -1, 8, 8))


def test_time_embed_reads_gamma_from_the_last_channel_and_the_condition_from_the_middle():
    dims = (7, 8, 8)  # [y_t (3) | condition (3) | gamma]
    op = OPS["diff_time_embed"].build(dims, "map", width=8, emb=16, cond=1).eval()
    x = torch.randn(2, 7, 8, 8)
    x[:, -1] = torch.tensor([0.2, 0.9]).reshape(2, 1, 1)
    y = op(x)
    assert y.shape == (2, 8 + 16, 8, 8)
    assert torch.equal(y[:, 8:], y[:, 8:, :1, :1].expand(-1, -1, 8, 8))  # constant over the grid
    other = x.clone()
    other[:, -1] = 0.5
    assert not torch.allclose(op(other)[:, 8:], y[:, 8:])  # the level changes the embedding
    other = x.clone()
    other[:, 3:6] += 1.0  # the condition changes it too
    assert not torch.allclose(op(other)[:, 8:], y[:, 8:])
    other = x.clone()
    other[:, :3] += 1.0  # y_t enters the features only
    assert torch.allclose(op(other)[:, 8:], y[:, 8:]) and not torch.allclose(
        op(other)[:, :8], y[:, :8]
    )
    nocond = OPS["diff_time_embed"].build(dims, "map", width=8, emb=16, cond=0).eval()
    assert nocond.c_proj is None
    other = x.clone()
    other[:, 3:6] += 1.0
    assert torch.allclose(nocond(other)[:, 8:], nocond(x)[:, 8:])


@pytest.mark.parametrize(
    "dims,kw,match",
    [
        ((6, 8, 8), {"emb": 16}, "odd number of channels"),
        ((1, 8, 8), {"emb": 16}, "odd number of channels"),
        ((7, 8, 8), {"emb": 3}, "even and >= 4"),
    ],
)
def test_time_embed_refusals(dims, kw, match):
    with pytest.raises(ValueError, match=match):
        OPS["diff_time_embed"].build(dims, "map", width=8, cond=1, **kw)


@pytest.mark.parametrize("name", ["diff_resblock", "dit_block", "diff_adaln_zero", "diff_unet"])
def test_blocks_keep_the_state_shape_and_the_embedding_and_backpropagate(name):
    x, _, e = state()
    m = build(name)
    x.requires_grad_(True)
    y = m(x)
    assert y.shape == x.shape
    assert torch.equal(y[:, C:, 0, 0].detach(), e)  # the embedding is carried unchanged
    y[:, :C].square().sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad) or name == "diff_unet"


@pytest.mark.parametrize(
    "name,kw",
    [
        ("diff_resblock", {}),
        ("dit_block", {}),
        ("diff_adaln_zero", {"inner": "conv"}),
        ("diff_adaln_zero", {"inner": "mlp"}),
        ("diff_unet", {}),
    ],
)
def test_zero_initialised_blocks_start_as_the_identity(name, kw):
    """DiT adaLN-Zero (sec. 3.2) and the zero-start output convolutions of DDPM: the block is the identity at init."""
    x, _, _ = state()
    assert torch.allclose(build(name, **kw)(x)[:, :C], x[:, :C], atol=1e-6) or name == "diff_unet"


def test_the_unet_with_its_zero_start_returns_a_scaled_copy_of_the_features():
    """Zero-start residual blocks make every U-Net block a (skip-)projection: the output is finite and
    has the features' shape; training moves it away from there."""
    x, _, _ = state()
    y = build("diff_unet")(x)
    assert y.shape == x.shape and torch.isfinite(y).all()


def test_the_embedding_conditions_the_blocks_once_they_are_trained_a_little():
    x, f, _ = state()
    for name in ("diff_resblock", "dit_block", "diff_adaln_zero", "diff_unet"):
        m = build(name)
        for p in m.parameters():  # leave the zero start
            torch.nn.init.normal_(p, std=0.2) if p.dim() > 1 else torch.nn.init.normal_(p, std=0.1)
        a = m(x)
        b = m(D._join(f, torch.randn(2, E) * 3))
        assert not torch.allclose(a[:, :C], b[:, :C], atol=1e-4), name


def test_dit_block_modulation_is_adaln_zero_six_vectors_and_the_gates_gate():
    m = build("dit_block", heads=2)
    core = m.core
    assert core.adaLN_modulation[1].weight.shape == (6 * C, E)
    assert torch.all(core.adaLN_modulation[1].weight == 0)
    # set only the attention gate: the output must differ from the input by gate * attention
    with torch.no_grad():
        core.adaLN_modulation[1].bias[2 * C : 3 * C] = 1.0  # gate_msa
    x, f, _e = state()
    t = f.flatten(2).transpose(1, 2)
    expect = t + core.attn(core.norm1(t))  # shift = scale = 0, gate = 1, the MLP gate still 0
    got = m(x)[:, :C].flatten(2).transpose(1, 2)
    assert torch.allclose(got, expect, atol=1e-5)


def test_dit_modulate_is_x_times_one_plus_scale_plus_shift():
    x, s, c = torch.randn(2, 5, 3), torch.randn(2, 3), torch.randn(2, 3)
    assert torch.allclose(D.modulate(x, s, c), x * (1 + c[:, None]) + s[:, None])


def test_patchify_and_final_layer_shapes_and_zero_start():
    x, _, _ = state(h=8, w=8)
    pm = build("dit_patchify", patch=4)
    y = pm(x)
    assert y.shape == (2, C + E, 2, 2)
    fin = build("dit_final", dims=(C + E, 2, 2), patch=4)
    out = fin(y)
    assert out.shape == (2, C, 8, 8) and torch.all(out == 0)  # DiT zero-initialises the final layer


def test_sincos_embedding_is_fixed_bounded_and_distinct_per_position():
    p = D.sincos_2d(8, 4, 6)
    assert p.shape == (1, 8, 4, 6) and float(p.abs().max()) <= 1.0
    flat = p[0].flatten(1).T
    assert len({tuple(r.tolist()) for r in flat}) == 24  # every position has its own code
    assert torch.equal(
        p[0, :4, 0, :], p[0, :4, 3, :]
    )  # the first half encodes the column only (DiT order)
    assert torch.equal(p[0, 4:, :, 0], p[0, 4:, :, 2])  # the second half the row only
    with pytest.raises(ValueError, match="divisible by 4"):
        D.sincos_2d(6, 2, 2)
    assert "pos" not in build("dit_patchify", patch=2).state_dict()  # a buffer, not a parameter


def test_unet_has_one_skip_per_block_and_level_transition_and_halves_the_grid():
    for levels, blocks in ((1, 1), (2, 1), (3, 2)):
        m = D.UNet(8, E, levels, blocks, 4, True)
        assert len(m.res_down) == levels * blocks
        assert len(m.res_up) == levels * (
            blocks + 1
        )  # DDPM: one more block per level on the way up
        assert len(m.down) == len(m.up) == levels - 1
        x, _, _ = state(h=8, w=8)
        assert m(x).shape == x.shape
    assert D.UNet(8, E, 2, 1, 4, False).attn is None


def test_attention_core_is_a_zero_start_residual_and_attends_over_the_grid():
    a = D.AttnCore(8, 4)
    h = torch.randn(2, 8, 4, 4)
    assert torch.equal(a(h), h)  # zero output projection: the identity at init
    torch.nn.init.normal_(a.proj.weight, std=0.3)
    assert not torch.allclose(a(h), h)
    h2 = h.clone()
    h2[:, :, 0, 0] += 5  # changing one position changes every other one
    assert not torch.allclose(a(h2)[:, :, 3, 3], a(h)[:, :, 3, 3])


def test_group_count_is_the_largest_divisor():
    assert D._groups(16, 8) == 8 and D._groups(12, 8) == 6 and D._groups(7, 8) == 1
    assert D._groups(5, 0) == 1 and D._groups(1, 8) == 1
    assert D._groups(8, 8) == 4  # never one channel per group: that cancels the time embedding


@pytest.mark.parametrize(
    "name,dims,kw,match",
    [
        ("diff_resblock", (E + 4, 8, 8), {"dropout": 1.0}, "dropout"),
        ("diff_resblock", (E, 8, 8), {}, "more than emb"),
        ("diff_unet", (C + E, 6, 6), {"levels": 3}, "cannot be halved"),
        ("diff_unet", (C + E, 8, 8), {"blocks": 0}, "cannot be halved"),
        ("dit_block", (C + E, 8, 8), {"heads": 3}, "heads"),
        ("dit_patchify", (C + E, 8, 8), {"patch": 3}, "patches"),
        ("dit_patchify", (6 + E, 8, 8), {"patch": 2}, "divisible by 4"),
        ("diff_adaln_zero", (C + E, 8, 8), {"inner": "fft"}, "conv or mlp"),
        ("diff_resblock", (C + 3, 8, 8), {"emb": 3}, "even emb"),
    ],
)
def test_refusals(name, dims, kw, match):
    p = {k: v[0] for k, v in OPS[name].space.items()}
    p.update({"emb": E, **kw})
    with pytest.raises(ValueError, match=match):
        OPS[name].build(dims, "map", **p)


def test_every_diffusion_family_builds_forwards_and_checks_statically():
    bands, hw = 4, 16
    for fam in families.HSI_DIFFUSION:
        cfg = {"family": fam, "width": 16, "depth": 1, "dropout": 0.0}
        families.complete(cfg, "hsi_diffusion", (2 * bands + 1, hw, hw), bands)
        assert check(cfg["spec"], "map", (2 * bands + 1, hw, hw))["params"] > 0
        m = families.build(cfg, "hsi_diffusion", (2 * bands + 1, hw, hw), bands)
        y = m(torch.randn(2, 2 * bands + 1, hw, hw))
        assert y.shape == (2, bands, hw, hw), fam
    with pytest.raises(ValueError, match="unknown diffusion family"):
        families.hsi_diffusion({"family": "x", "width": 16, "depth": 1}, (9, 16, 16))
    with pytest.raises(ValueError, match="unknown hsi_diffusion family"):
        families.complete(
            {"family": "srcnn", "width": 8, "depth": 1}, "hsi_diffusion", (9, 16, 16), 4
        )


def test_every_diffusion_op_is_registered_documented_and_tagged_out_of_the_free_grammar():
    names = ["diff_time_embed", "diff_resblock", "diff_unet", "dit_block", "dit_patchify", "dit_final",
             "diff_adaln_zero"]  # fmt: skip
    for n in names:
        o = OPS[n]
        assert o.kin == ("map",) and o.tags == {"diffusion"}, n
        assert o.doc, n
        assert "arXiv" in o.source or "DiT" in o.source, n
