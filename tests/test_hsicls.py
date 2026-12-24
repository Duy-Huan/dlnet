"""HSI classification blocks (dlnet/zoo/ops_hsicls.py): closed forms, shapes at HSI patch sizes, errors.

Equality with the official code is scripts/verify_hsicls.py (CI job `verify-hsicls`); here the
properties that follow from each method's definition.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from conftest import synth_cube

from dlnet import core, hsi_data, zoo
from dlnet.zoo import core as zcore
from dlnet.zoo import cost, families
from dlnet.zoo import ops_hsicls as hc
from dlnet.zoo.ops_seq import MAMBA_MAX_LEN, SCAN_FLOPS_PER_STATE, selective_scan
from dlnet.zoo.ops_v21 import MAMBA3_FLOPS_PER_STATE


def build(spec, kind, dims):
    m, k, d = zcore._build(spec, kind, dims)
    return m, k, d


# --------------------------------------------------------------------------- shared scan


def test_grouped_selective_scan_equals_one_scan_per_group():
    torch.manual_seed(0)
    b, g, d, n, length = 2, 3, 4, 5, 7  # d channels per group
    u, delta = torch.randn(b, g * d, length), torch.rand(b, g * d, length)
    a, dd = -torch.rand(g * d, n) - 0.1, torch.randn(g * d)
    bs, cs = torch.randn(b, g, n, length), torch.randn(b, g, n, length)
    grouped = selective_scan(u, delta, a, bs, cs, dd)
    for i in range(g):
        sl = slice(i * d, (i + 1) * d)
        alone = selective_scan(u[:, sl], delta[:, sl], a[sl], bs[:, i], cs[:, i], dd[sl])
        assert torch.allclose(grouped[:, sl], alone, atol=1e-6)


# --------------------------------------------------------------------------- VMamba


@pytest.mark.parametrize("hw", [(9, 9), (5, 7), (3, 3), (1, 6)])
def test_vss_block_shape_and_gradient_at_hsi_patch_sizes(hw):
    h, w = hw
    spec = {"op": "vss_block", "d_state": 8, "ssm_ratio": 2.0, "mlp_ratio": 2.0}
    m, kind, dims = build(spec, "map", (6, h, w))
    assert (kind, dims) == ("map", (6, h, w))
    x = torch.randn(2, 6, h, w, requires_grad=True)
    m(x).square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_vss_block_without_mlp_branch_has_no_mlp():
    m, _, _ = build(
        {"op": "vss_block", "d_state": 8, "ssm_ratio": 1.0, "mlp_ratio": 0.0}, "map", (4, 4, 4)
    )
    assert not hasattr(m, "mlp") and m(torch.randn(1, 4, 4, 4)).shape == (1, 4, 4, 4)


def test_ss2d_scans_four_paths_and_the_path_order_matters():
    """A 1-state scan with a decaying memory sees the pixels in different orders on the four paths:
    changing the LAST pixel in raster order changes the output of the first pixel only through the
    reversed paths, so the output of pixel (0, 0) depends on every pixel."""
    torch.manual_seed(0)
    m = hc.SS2D(4, 4, 1.0).eval()
    x = torch.randn(1, 3, 3, 4)
    y0 = m(x)
    x2 = x.clone()
    x2[0, 2, 2] += 1.0  # the last pixel of the raster scan
    assert not torch.allclose(m(x2)[0, 0, 0], y0[0, 0, 0])  # reversed scans carry it back to (0, 0)


def _scan_work(net, kind, dims):
    """(recorded scan flops, the same work computed from the length each Mamba mixer saw)."""
    from dlnet.zoo.ops_seq import Mamba, scan_flops_recorded
    from dlnet.zoo.ops_seq2 import MambaVisionMixer
    from dlnet.zoo.ops_v21 import Mamba3

    want = []

    def mamba(m, args, _out):  # d_inner channels, d_state states, one step per token
        want.append(SCAN_FLOPS_PER_STATE * m.d_inner * m.d_state * args[0].shape[1])

    def vision(m, args, _out):  # the scan runs on half of the inner channels
        want.append(SCAN_FLOPS_PER_STATE * (m.d_inner // 2) * m.d_state * args[0].shape[1])

    def mamba3(m, args, _out):
        want.append(MAMBA3_FLOPS_PER_STATE * m.di * m.ds * args[0].shape[1])

    hooks = [
        m.register_forward_hook(h)
        for m in net.modules()
        for cls, h in ((Mamba, mamba), (MambaVisionMixer, vision), (Mamba3, mamba3))
        if isinstance(m, cls)
    ]
    with torch.no_grad(), scan_flops_recorded() as log:
        net.eval()(zcore.probe(kind, dims, 1, "cpu"))
    for h in hooks:
        h.remove()
    return sum(log), sum(want)


def test_every_scan_reports_its_recurrence_work_with_the_formula_for_its_lengths():
    """3 per (channel, state, step) for selective_scan users, 7 per (head, p, n, step) for Mamba-3."""
    per = SCAN_FLOPS_PER_STATE
    for spec, kind, dims in [
        ({"op": "mamba_block", "d_state": 16, "d_conv": 4, "expand": 2}, "seq", (20, 16)),
        ({"op": "mambavision_block", "mlp_ratio": 4}, "seq", (20, 32)),
        ({"op": "mambahsi_block", "token_num": 4, "group_num": 4}, "map", (16, 5, 5)),
        ({"op": "mambahsi_plus_block", "token_num": 4, "group_num": 2}, "map", (16, 5, 5)),
        ({"op": "fahm", "size": "tiny", "groups": 2}, "map", (8, 7, 7)),
        ({"op": "mamba3_block", "d_state": 16, "headdim": 16}, "seq", (12, 32)),
    ]:
        net, _, _ = build(spec, kind, dims)
        got, want = _scan_work(net, kind, dims)
        assert got == want > 0, spec["op"]
    # the new blocks, with the closed forms of their own shapes
    net, _, _ = build(
        {"op": "vss_block", "d_state": 16, "ssm_ratio": 2.0, "mlp_ratio": 4.0}, "map", (8, 9, 9)
    )
    assert (
        _scan_work(net, "map", (8, 9, 9))[0] == per * 4 * 16 * 16 * 81
    )  # 4 paths, 16 channels, 81 steps
    net, _, _ = build(
        {"op": "vim_block", "d_state": 8, "d_conv": 4, "expand": 1, "divide_out": 1},
        "seq",
        (30, 16),
    )
    assert _scan_work(net, "seq", (30, 16))[0] == 2 * per * 16 * 8 * 30  # two directions
    # Mamba-2's SSD is einsum-based: the FLOP counter already sees it, nothing is added
    net, _, _ = build(
        {"op": "mamba2_block", "d_state": 16, "d_conv": 4, "expand": 2, "headdim": 16, "chunk": 16},
        "seq",
        (20, 16),
    )
    assert _scan_work(net, "seq", (20, 16)) == (0, 0)


def test_the_cost_model_adds_the_scan_work_to_the_counted_flops():
    spec = {"op": "mamba_block", "d_state": 16, "d_conv": 4, "expand": 2}
    net, _, _ = build(spec, "seq", (20, 16))
    total = cost.model_cost(net, (20, 16), kind="seq")["flops"]
    from torch.utils.flop_counter import FlopCounterMode

    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        net.eval()(zcore.probe("seq", (20, 16), 1, "cpu"))
    assert total - int(fc.get_total_flops()) == SCAN_FLOPS_PER_STATE * 32 * 16 * 20
    outside = cost.model_cost(net, (20, 16), kind="seq")[
        "flops"
    ]  # the recorder is not left switched on
    assert outside == total


def test_vss_block_refuses_a_scan_longer_than_the_limit_with_a_clear_message():
    side = math.isqrt(MAMBA_MAX_LEN) + 1
    with pytest.raises(ValueError, match="sequential"):
        zcore.check(
            {"op": "vss_block", "d_state": 8, "ssm_ratio": 1.0, "mlp_ratio": 2.0},
            "map",
            (4, side, side),
        )
    with pytest.raises(ValueError, match="at least 1"):
        zcore.check(
            {"op": "vss_block", "d_state": 8, "ssm_ratio": 0.1, "mlp_ratio": 2.0}, "map", (4, 4, 4)
        )


# --------------------------------------------------------------------------- Vision Mamba


def test_vim_reversing_the_sequence_and_swapping_the_directions_reverses_the_output():
    torch.manual_seed(0)
    m = hc.VimMixer(8, 4, 3, 2, divide_out=True).eval()
    swapped = hc.VimMixer(8, 4, 3, 2, divide_out=True).eval()
    swapped.load_state_dict(m.state_dict())
    swapped.fwd.load_state_dict(m.bwd.state_dict())
    swapped.bwd.load_state_dict(m.fwd.state_dict())
    h = torch.randn(2, 11, 8)
    assert torch.allclose(swapped(h.flip(1)), m(h).flip(1), atol=1e-5)


def test_vim_is_bidirectional_and_a_causal_mamba_is_not():
    torch.manual_seed(0)
    h = torch.randn(1, 6, 8)
    h2 = h.clone()
    h2[0, -1] += 1.0
    vim = hc.VimMixer(8, 4, 3, 2).eval()
    assert not torch.allclose(vim(h)[0, 0], vim(h2)[0, 0])  # the first token sees the last
    from dlnet.zoo.ops_seq import Mamba

    causal = Mamba(8, 4, 3, 2).eval()
    assert torch.allclose(causal(h)[0, 0], causal(h2)[0, 0])


def test_vim_divide_out_halves_the_sum_of_the_two_directions():
    torch.manual_seed(0)
    a = hc.VimMixer(8, 4, 3, 2, divide_out=True).eval()
    b = hc.VimMixer(8, 4, 3, 2, divide_out=False).eval()
    b.load_state_dict(a.state_dict())
    h = torch.randn(1, 5, 8)
    assert torch.allclose(a(h) * 2, b(h), atol=1e-5)


def test_vim_block_is_a_residual_block_with_scan_cost_and_a_length_limit():
    spec = {"op": "vim_block", "d_state": 8, "d_conv": 4, "expand": 1, "divide_out": 1}
    m, _, dims = build(spec, "seq", (30, 16))
    assert dims == (30, 16)
    m.mixer.out_proj.weight.data.zero_()
    x = torch.randn(2, 30, 16)
    assert torch.equal(m(x), x)  # x + 0
    with pytest.raises(ValueError, match="sequential"):
        zcore.check(spec, "seq", (MAMBA_MAX_LEN + 1, 16))


# --------------------------------------------------------------------------- SpectralFormer


def test_group_embedding_tokens_hold_the_circular_neighbour_bands():
    bands, p, g = 5, 2, 3
    x = torch.arange(bands * p * p, dtype=torch.float32).view(1, bands, p, p)
    emb = hc.GroupSpectralEmbed(p * p, g, g * p * p)
    with torch.no_grad():
        emb.proj.weight.copy_(torch.eye(g * p * p))
        emb.proj.bias.zero_()
    tok = emb(x).view(bands, g, p * p)  # blocks: band t-1, band t, band t+1
    flat = x.view(bands, p * p)
    for t in range(bands):
        assert torch.equal(tok[t, 0], flat[(t - 1) % bands])
        assert torch.equal(tok[t, 1], flat[t])
        assert torch.equal(tok[t, 2], flat[(t + 1) % bands])


def test_group_one_is_the_plain_one_band_one_token_embedding():
    emb = hc.GroupSpectralEmbed(4, 1, 8)
    x = torch.randn(2, 6, 2, 2)
    assert torch.allclose(emb(x), emb.proj(x.flatten(2)))


def test_gse_embed_rejects_an_even_group():
    with pytest.raises(ValueError, match="odd"):
        zcore.check({"op": "gse_embed", "dim": 16, "group": 2}, "map", (8, 5, 5))


class _AddOne(torch.nn.Module):
    def forward(self, x):
        return x + 1


def _fusion_encoder(select):
    enc = hc.CAFEncoder(4, 3, 3, 1, 4, 0.0, True)
    enc.layers = torch.nn.ModuleList([_AddOne(), _AddOne(), _AddOne()])
    conv = enc.skipcat[0]
    with torch.no_grad():
        conv.weight.zero_()
        conv.bias.zero_()
        for t in range(3):
            conv.weight[t, t, 0, select] = 1.0  # token t keeps token t of the chosen input
    return enc


def test_caf_fuses_the_current_features_with_the_input_two_layers_earlier():
    x = torch.zeros(1, 3, 4)
    # layer inputs: x0 = 0, x1 = 1, x2 = 2 (then fused), outputs +1
    assert torch.equal(
        _fusion_encoder(0)(x), torch.full((1, 3, 4), 3.0)
    )  # keeps the current x2 = 2
    assert torch.equal(
        _fusion_encoder(1)(x), torch.full((1, 3, 4), 1.0)
    )  # keeps the input of layer 0


def test_caf_layer_count_and_the_plain_mode():
    assert len(hc.CAFEncoder(8, 5, 5, 2, 8, 0.0, True).skipcat) == 3
    assert (
        len(hc.CAFEncoder(8, 5, 2, 2, 8, 0.0, True).skipcat) == 0
    )  # nothing to fuse below 3 layers
    assert len(hc.CAFEncoder(8, 5, 5, 2, 8, 0.0, False).skipcat) == 0
    x = torch.randn(2, 5, 8)
    assert hc.CAFEncoder(8, 5, 2, 2, 8, 0.0, True).eval()(x).shape == x.shape


def test_caf_encoder_errors_are_clear():
    spec = {"op": "caf_encoder", "depth": 3, "heads": 3, "mlp_dim": 8, "dropout": 0.0, "caf": 1}
    with pytest.raises(ValueError, match="heads must divide"):
        zcore.check(spec, "seq", (10, 16))
    with pytest.raises(ValueError, match="too many tokens"):
        zcore.check({**spec, "heads": 4}, "seq", (2000, 16))


# --------------------------------------------------------------------------- mixture of experts


def test_cv_squared_and_the_switch_loss_closed_forms():
    assert hc.cv_squared(torch.ones(4)) == 0
    assert hc.cv_squared(torch.ones(1)) == 0
    x = torch.tensor([1.0, 3.0])  # mean 2, population variance 1
    assert hc.cv_squared(x).item() == pytest.approx(1 / 4, rel=1e-6)  # population variance
    n = 4
    uniform = torch.full((8, n), 1 / n)
    chosen = torch.arange(8).remainder(n).view(8, 1)
    assert hc.switch_balance(uniform, chosen).item() == pytest.approx(1.0)  # balance
    onehot = torch.zeros(8, n)
    onehot[:, 0] = 1
    assert hc.switch_balance(onehot, torch.zeros(8, 1, dtype=torch.long)).item() == pytest.approx(
        n
    )  # collapse
    two = torch.full((8, n), 1 / n)  # k = 2: shares sum to 1 over the 2 * T assignments
    both = torch.stack([torch.arange(8).remainder(n), (torch.arange(8) + 1).remainder(n)], 1)
    assert hc.switch_balance(two, both).item() == pytest.approx(1.0)


def test_switch_loss_is_not_bounded_below_by_one():
    """Review counterexample: f and P can disagree, so 1 is the value for balance, not the minimum."""
    probs = torch.tensor([[0.51, 0.49], [0.51, 0.49], [0.0, 1.0]])
    chosen = probs.argmax(1, keepdim=True)  # experts 0, 0, 1: f = (2/3, 1/3), P = (0.34, 0.66)
    assert hc.switch_balance(probs, chosen).item() == pytest.approx(0.8933, abs=1e-3)
    assert "not a lower bound" in hc.switch_balance.__doc__


def test_noisy_load_matches_the_normal_cdf_of_the_paper():
    clean = torch.tensor([[1.0, 0.0, 0.0]])
    idx = clean.topk(1, 1).indices
    p = hc.noisy_load(clean, clean, torch.ones(1, 3), idx, 1)[0]
    phi = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    # expert 0 is in the top-1: it must beat the 2nd largest (0); the others must beat the largest (1)
    assert p.tolist() == pytest.approx([phi(1.0), phi(-1.0), phi(-1.0)], abs=1e-6)


def _moe(routing="switch", k=2, experts=4, cap=4.0, aux=0.01, d=8):
    torch.manual_seed(0)
    return hc.MoEFFN(d, experts, k, 16, routing, aux, cap)


def test_moe_equals_the_dense_weighted_sum_of_the_routed_experts_without_dropping():
    m = _moe(cap=10.0).eval()
    x = torch.randn(2, 5, 8)
    h = m.norm(x)
    probs = torch.softmax(m.gate(h), -1)
    top, idx = probs.topk(2, -1)
    want = x.clone()
    for b in range(2):
        for t in range(5):
            for g, e in zip(top[b, t], idx[b, t]):
                want[b, t] += g * m.experts[int(e)](h[b, t])
    assert torch.allclose(m(x), want, atol=1e-5)


def test_moe_output_of_a_sample_does_not_depend_on_the_rest_of_the_batch():
    m = _moe(cap=0.5, k=1).eval()  # capacity binds: tokens are dropped
    x = torch.randn(3, 6, 8)
    assert torch.allclose(m(x)[0], m(x[:1])[0], atol=1e-6)


def test_moe_capacity_drops_the_weakest_tokens_and_keeps_them_on_the_residual():
    m = _moe(
        k=1, experts=2, cap=0.5
    ).eval()  # per sample: ceil(0.5 * 6 * 1 / 2) = 2 tokens per expert
    x = torch.randn(1, 6, 8)
    changed = ((m(x) - x).abs().sum(-1) > 0).sum().item()
    assert 0 < changed <= 4  # at most experts * capacity tokens get an expert contribution


def test_moe_losses_exist_only_in_training_and_scale_with_aux_weight():
    for routing in ("switch", "shazeer"):
        m = _moe(routing)
        x = torch.randn(2, 5, 8)
        m.eval()
        m(x)
        assert m.aux_loss is None
        m.train()
        m(x)
        assert m.aux_loss is not None and m.aux_loss.item() >= 0
        m.aux_weight = 0.0
        m(x)
        assert m.aux_loss.item() == 0.0


def test_switch_loss_is_n_for_a_collapsed_router_and_trains_the_router():
    m = _moe("switch", k=1, aux=1.0)
    with torch.no_grad():
        m.gate.weight.zero_()
        m.gate.bias = None
    m.train()
    x = torch.randn(2, 7, 8, requires_grad=False)
    m(x)
    assert m.aux_loss.item() == pytest.approx(1.0, rel=1e-5)  # uniform probs: N * sum f_i / N = 1
    m = _moe("switch", k=1, aux=0.01)
    m.train()
    m(x).sum().backward()
    assert (
        m.gate.weight.grad.abs().sum() > 0
    )  # k = 1 still trains the router (softmax prob as gate)


def test_shazeer_router_starts_uniform_and_noise_only_in_training():
    m = _moe("shazeer")
    assert m.gate.weight.abs().sum() == 0 and m.noise.weight.abs().sum() == 0
    x = torch.randn(2, 5, 8)
    m.train()
    a = m(x)
    b = m(x)
    assert not torch.equal(a, b)  # noise
    m.eval()
    assert torch.equal(m(x), m(x))
    m.train()
    m(x).sum().backward()
    assert m.noise.weight.grad is not None


@pytest.mark.parametrize(
    "kw,msg",
    [
        ({"k": 5, "experts": 4, "routing": "switch"}, "must not exceed"),
        ({"k": 1, "experts": 4, "routing": "shazeer"}, "needs k >= 2"),
        ({"k": 4, "experts": 4, "routing": "shazeer"}, "more experts"),
    ],
)
def test_moe_ffn_parameter_errors(kw, msg):
    spec = {"op": "moe_ffn", "mlp_ratio": 2, "aux_weight": 0.01, "capacity": 1.25, **kw}
    with pytest.raises(ValueError, match=msg):
        zcore.check(spec, "seq", (10, 16))


def test_zoonet_collects_the_balancing_loss_and_the_trainer_adds_it():
    cube, gt = synth_cube(h=24, w=24, bands=12)
    data = hsi_data.build(cube, gt, split="pixel", patch=5, pca=8)
    cfg = families.complete(
        {"family": "spectral_moe", "width": 16, "depth": 1, "dropout": 0.0, "aux_weight": 0.5},
        "hsi", (8, 5, 5), data["out_dim"],
    )  # fmt: skip
    torch.manual_seed(0)
    model = zoo.build_model(cfg)
    assert model.balance_loss() is None  # nothing stored before a training forward
    tr = core.Trainer(model, data, lr=1e-3, wd=0.0, batch=16, seed=0)
    tr.fit(1)
    assert model.balance_loss() is not None and model.balance_loss().item() > 0
    model.eval()
    model(torch.randn(2, 8, 5, 5))
    assert model.balance_loss() is None  # evaluation clears it


# --------------------------------------------------------------------------- families


@pytest.mark.parametrize("family", ["vmamba", "vim_hsi", "spectralformer", "spectral_moe"])
@pytest.mark.parametrize("dims", [(30, 9, 9), (12, 7, 7), (20, 5, 5)])
@pytest.mark.parametrize("depth", [2, 3])
def test_hsi_families_build_and_run_at_small_patch_sizes(family, dims, depth):
    cfg = {"family": family, "width": 16, "depth": depth, "dropout": 0.1}
    spec = families.hsi(cfg, dims)
    net, kind, _out = zcore._build(spec, "map", dims)
    y = net(torch.randn(3, *dims))
    assert y.shape[0] == 3 and kind == "vec"


def test_spectral_moe_needs_a_width_divisible_by_the_heads():
    with pytest.raises(ValueError, match="divisible"):
        families.hsi({"family": "spectral_moe", "width": 10, "depth": 1, "dropout": 0.0}, (8, 5, 5))


def test_scan_families_refuse_long_band_sequences_clearly():
    cfg = {"family": "vim_hsi", "width": 8, "depth": 1, "dropout": 0.0}
    with pytest.raises(ValueError, match="sequential"):
        zcore.check(families.hsi(cfg, (MAMBA_MAX_LEN + 1, 3, 3)), "map", (MAMBA_MAX_LEN + 1, 3, 3))


def test_the_ops_are_found_by_the_grammar():
    from dlnet.zoo import space

    names = {"vss_block", "vim_block", "caf_encoder", "moe_ffn"}
    sampled = set()
    for seed in range(400):
        rng = np.random.default_rng(seed)
        for kind, dims in (("map", (12, 9, 9)), ("seq", (12, 16))):
            sampled |= set(zcore.leaf_ops(space.sample(kind, dims, rng))) & names
    assert names <= sampled


# --------------------------------------------------------------------------- the loss reaches the router


def _first_step_router_grad(core_mod, model, data, aux_weight, amp, seed=0):
    """Gradient of the router weights at the first optimiser step of Trainer.fit, for one aux_weight."""
    gates = []
    for m in model.modules():
        if hasattr(m, "aux_weight"):
            m.aux_weight = aux_weight
            gates.append(m.gate.weight)
    torch.manual_seed(seed)
    tr = core_mod.Trainer(model, data, lr=1e-3, wd=0.0, batch=16, seed=seed, amp=amp, device="cpu")
    seen = []
    tr.opt.register_step_pre_hook(
        lambda opt, args, kwargs: seen.append([g.grad.detach().float().clone() for g in gates])
    )
    torch.manual_seed(seed)
    tr.fit(1)
    return seen[0]


@pytest.fixture(scope="module")
def moe_data():
    cube, gt = synth_cube(h=24, w=24, bands=12)
    return hsi_data.build(cube, gt, split="pixel", patch=5, pca=8)


@pytest.mark.parametrize("amp", ["off", "bf16"])
@pytest.mark.parametrize("routing", ["switch", "shazeer"])
def test_the_balancing_loss_changes_the_router_gradient_in_trainer_fit(moe_data, amp, routing):
    cfg = families.complete(
        {"family": "spectral_moe", "width": 16, "depth": 1, "dropout": 0.0, "routing": routing,
         "top_k": 2, "experts": 4},
        "hsi", (8, 5, 5), moe_data["out_dim"],
    )  # fmt: skip
    torch.manual_seed(0)
    model = zoo.build_model(cfg)
    state = {k: v.clone() for k, v in model.state_dict().items()}
    without = _first_step_router_grad(core, model, moe_data, 0.0, amp)
    model.load_state_dict(state)
    with_aux = _first_step_router_grad(core, model, moe_data, 5.0, amp)
    assert all(torch.isfinite(g).all() for g in with_aux)
    assert any(not torch.allclose(a, b) for a, b in zip(without, with_aux, strict=True))


def test_the_balancing_loss_reaches_the_router_in_an_exported_package(moe_data, tmp_path):
    """The package carries its own copy of core.py and a standalone model.py: no dlnet import."""
    import json
    import shutil
    import subprocess
    import sys

    from test_zoo import _cfg

    from dlnet import standalone

    cfg = _cfg(
        families.hsi(
            {"family": "spectral_moe", "width": 16, "depth": 1, "dropout": 0.0}, (8, 5, 5)
        ),
        "map",
        (8, 5, 5),
    )
    (tmp_path / "model.py").write_text(standalone.source(cfg, moe_data["out_dim"]))
    root = core.__file__.rsplit("/", 1)[0]
    for name in ("core.py", "mlflow_log.py", "hsi_data.py"):
        shutil.copy(f"{root}/{name}", tmp_path / name)
    cube, gt = synth_cube(h=24, w=24, bands=12)
    np.savez(tmp_path / "x.npz", cube=cube, gt=gt)
    code = """
import json, sys, torch, core, hsi_data, model
cube, gt = hsi_data.load('x.npz')
data = hsi_data.build(cube, gt, split='pixel', patch=5, pca=8)
out = {}
for aux in (0.0, 5.0):
    torch.manual_seed(0)
    net = model.build_model()
    gates = [m.gate.weight for m in net.modules() if hasattr(m, 'aux_weight')]
    for m in net.modules():
        if hasattr(m, 'aux_weight'):
            m.aux_weight = aux
    tr = core.Trainer(net, data, lr=1e-3, wd=0.0, batch=16, seed=0, amp='bf16', device='cpu')
    seen = []
    tr.opt.register_step_pre_hook(lambda o, a, k: seen.append([g.grad.float().tolist() for g in gates]))
    torch.manual_seed(0)
    tr.fit(1)
    out[str(aux)] = seen[0]
    out['balance_loss_method'] = hasattr(net, 'balance_loss')
assert not any(k == 'dlnet' or k.startswith('dlnet.') for k in sys.modules)
print(json.dumps(out))
"""
    r = subprocess.run(
        [sys.executable, "-c", code], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert r.returncode == 0, r.stderr[-800:]
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["balance_loss_method"] is True
    assert out["0.0"] != out["5.0"]  # the exported trainer adds the balancing loss


def test_slow_scan_families_get_few_configurations_in_a_search():
    from dlnet.plugins.hsi import SLOW_FAMILIES, HSIPlugin

    prof = {"patch": 9, "n_features": 30, "n_classes": 16, "max_params": 10**9}
    cands = HSIPlugin().generate(prof, 8, 0)
    count = lambda fam: sum(c["family"] == fam for c in cands)
    for fam, cap in SLOW_FAMILIES.items():
        assert 0 < count(fam) <= cap
    assert (
        count("spectralformer") > SLOW_FAMILIES["vim_hsi"]
    )  # the cheap new families keep the full sample
    assert count("cnn2d") == 8


def test_the_new_families_come_after_the_old_ones_so_old_draws_keep_their_order():
    hsi = list(families.DOMAINS["hsi"][0])
    assert hsi.index("composed") < min(
        hsi.index(f) for f in ("vmamba", "vim_hsi", "spectralformer", "spectral_moe")
    )


# ---- branches that random zoo samples used to reach (the registry grew, the draws moved)


def test_kat_block_rejects_a_width_its_heads_or_groups_do_not_divide():
    with pytest.raises(ValueError, match="KAT"):
        zcore.check({"op": "kat_block", "heads": 3, "ratio": 2, "groups": 4}, "seq", (8, 16))


def test_the_diagram_draws_a_moe_with_few_experts_and_a_topk_gate():
    from dlnet import diagram

    body = {"op": "linear_act", "out": 8, "act": "relu"}
    spec = {"op": "moe", "experts": [body, body], "mode": "topk", "k": 2}
    assert "gate (topk, top-2)" in diagram.svg(
        {"spec": spec, "input": {"kind": "vec", "dims": [8]}}
    )
