"""Linear-time mixers ported from flash-linear-attention (dlnet/zoo/ops_fla.py): each recurrence is
compared with the parallel (quadratic) form of the same rule. scripts/verify_fla.py compares them with
the originals' own reference functions."""

import pytest

pytest.importorskip("torch")

import torch

from dlnet import zoo
from dlnet.zoo import catalog, ops_fla
from dlnet.zoo.core import _build

B, H, L, K, V = 2, 3, 7, 4, 5


def _qkv(seed=0):
    g = torch.Generator().manual_seed(seed)
    return tuple(torch.randn(B, H, L, d, generator=g) for d in (K, K, V))


def test_gla_recurrence_equals_its_parallel_form():
    q, k, v = _qkv()
    gk = -torch.rand(B, H, L, K) * 0.5  # log decays <= 0
    cum = gk.cumsum(2)
    # o_t = sum_{s<=t} sum_c q_t,c exp(cum_t,c - cum_s,c) k_s,c v_s   (q scaled by K^-0.5)
    att = torch.einsum(
        "bhtc,bhsc,bhtsc->bhts", q * K**-0.5, k, torch.exp(cum[:, :, :, None] - cum[:, :, None])
    )
    att = att * torch.tril(torch.ones(L, L))
    ref = torch.einsum("bhts,bhsv->bhtv", att, v)
    torch.testing.assert_close(ops_fla.recurrent_gla(q, k, v, gk), ref, atol=1e-5, rtol=1e-5)


def test_gla_without_decay_is_causal_linear_attention():
    q, k, v = _qkv(1)
    out = ops_fla.recurrent_gla(q, k, v, torch.zeros(B, H, L, K))
    att = torch.tril(torch.einsum("bhtc,bhsc->bhts", q * K**-0.5, k))
    torch.testing.assert_close(out, torch.einsum("bhts,bhsv->bhtv", att, v), atol=1e-5, rtol=1e-5)


def test_retention_recurrence_equals_the_decay_matrix_form():
    q, k, v = _qkv(2)
    gamma = ops_fla.retention_decay(H)
    n = torch.arange(L, dtype=torch.float32)
    d = gamma.view(H, 1, 1) ** (n[:, None] - n[None]).clamp(min=0) * (n[:, None] >= n[None])
    att = torch.einsum("bhtc,bhsc,hts->bhts", q * K**-0.5, k, d)
    torch.testing.assert_close(
        ops_fla.recurrent_retention(q, k, v),
        torch.einsum("bhts,bhsv->bhtv", att, v),
        atol=1e-5,
        rtol=1e-5,
    )


def test_retention_decays_are_the_published_ones():
    assert ops_fla.retention_decay(3).tolist() == pytest.approx([1 - 2**-5, 1 - 2**-6, 1 - 2**-7])


def test_rotary_preserves_norm_and_makes_scores_depend_on_the_offset_only():
    x = torch.randn(1, 1, 6, 8)
    r = ops_fla.rotary(x)
    torch.testing.assert_close(r.norm(dim=-1), x.norm(dim=-1), atol=1e-5, rtol=1e-5)
    u = torch.randn(1, 1, 1, 8)
    seq = u.expand(1, 1, 6, 8)
    s = torch.einsum("bhtd,bhsd->ts", ops_fla.rotary(seq), ops_fla.rotary(seq))
    torch.testing.assert_close(s[1, 0], s[3, 2], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    "name",
    [
        "gla_block",
        "retention_block",
        "hgrn2_block",
        "linear_attn_block",
        "gsa_block",
        "rebased_block",
    ],
)
def test_blocks_are_causal_residual_and_trainable(name):
    extra = {
        "hgrn2_block": {"f_dim": 4},
        "linear_attn_block": {"feature": "elu", "normalize": True},
        "gsa_block": {"slots": 4},
        "rebased_block": {"feature_dim": 4},
    }.get(name, {})
    m = _build({"op": name, "heads": 2, "ratio": 2, **extra}, "seq", (9, 16))[0].eval()
    x = torch.randn(2, 9, 16)
    y = m(x)
    assert y.shape == x.shape
    x2 = x.clone()
    x2[:, 6:] += 1.0  # a change after step 5 must not alter the outputs up to step 5
    torch.testing.assert_close(m(x2)[:, :6], y[:, :6], atol=1e-5, rtol=1e-5)
    m.train()
    m(x).square().mean().backward()
    assert all(p.grad is not None for n, p in m.named_parameters())


@pytest.mark.parametrize(
    ("name", "width", "heads"),
    [
        ("gla_block", 15, 1),
        ("gla_block", 16, 3),
        ("retention_block", 10, 4),
        ("retention_block", 6, 2),
        ("hgrn2_block", 15, 4),
        ("linear_attn_block", 10, 4),
        ("gsa_block", 10, 4),
        ("rebased_block", 10, 4),
    ],
)
def test_widths_that_do_not_fit_are_refused(name, width, heads):
    extra = {
        "hgrn2_block": {"f_dim": 4},
        "linear_attn_block": {"feature": "elu", "normalize": False},
        "gsa_block": {"slots": 4},
        "rebased_block": {"feature_dim": 4},
    }.get(name, {})
    with pytest.raises(ValueError, match=name):
        zoo.check({"op": name, "heads": heads, "ratio": 2, **extra}, "seq", (5, width))


def test_hgrn2_is_gla_with_the_key_tied_to_the_forget_gate():
    m = _build({"op": "hgrn2_block", "heads": 2, "f_dim": 4, "ratio": 2}, "seq", (6, 8))[0].eval()
    h = m.attn
    x = torch.randn(2, 6, 8)
    g = torch.nn.functional.logsigmoid(h.f_proj(x))
    sp = lambda t: t.view(2, 6, 2, -1).transpose(1, 2)
    q = sp(torch.nn.functional.silu(h.q_proj(x)))
    o = ops_fla.recurrent_gla(q, sp(1 - g.exp()), sp(h.i_proj(x)), sp(g))
    o = o.transpose(1, 2).reshape(2, 6, 8)
    torch.testing.assert_close(h(x), h.o_proj(h.g_norm(o)), atol=1e-5, rtol=1e-5)
    with pytest.raises(ValueError, match="f_dim"):
        zoo.check({"op": "hgrn2_block", "heads": 2, "f_dim": 0, "ratio": 2}, "seq", (6, 8))


@pytest.mark.parametrize("normalize", [False, True])
def test_linear_attention_equals_its_parallel_form(normalize):
    q, k, v = (t.abs() for t in _qkv(3))
    att = torch.tril(torch.einsum("bhtc,bhsc->bhts", q * K**-0.5, k))
    ref = torch.einsum("bhts,bhsv->bhtv", att, v)
    if normalize:
        ref = ref / (att.sum(-1, keepdim=True) + 1e-10)
    out = ops_fla.recurrent_linear_attn(q, k, v, normalize)
    torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)


def test_linear_attention_refuses_an_unknown_feature_map():
    spec = {"op": "linear_attn_block", "heads": 2, "feature": "exp", "normalize": False, "ratio": 2}
    with pytest.raises(ValueError, match="feature"):
        zoo.check(spec, "seq", (6, 8))


@pytest.mark.parametrize("feature", ["elu", "relu", "identity"])
def test_every_feature_map_builds_and_runs(feature):
    spec = {
        "op": "linear_attn_block",
        "heads": 2,
        "feature": feature,
        "normalize": True,
        "ratio": 2,
    }
    m = _build(spec, "seq", (6, 8))[0]
    assert m(torch.randn(2, 6, 8)).shape == (2, 6, 8)


def test_gsa_recurrence_equals_its_closed_form():
    m_slots = 3
    q, k, v = _qkv(4)
    s = torch.rand(B, H, L, m_slots)
    g = -torch.rand(B, H, L, m_slots) * 0.5
    cum = g.cumsum(2)
    dec = torch.exp(cum[:, :, :, None] - cum[:, :, None])  # (b, h, t, s, m)
    mask = torch.tril(torch.ones(L, L))[:, :, None]
    ok = torch.einsum("bhtc,bhsc,bhtsm,bhsm->bhtm", q, k, dec * mask, s)
    qv = ok.softmax(-1)
    ref = torch.einsum("bhtm,bhtsm,bhsm,bhsv->bhtv", qv, dec * mask, s, v)
    torch.testing.assert_close(ops_fla.recurrent_gsa(q, k, v, s, g), ref, atol=1e-5, rtol=1e-5)


def test_gsa_refuses_zero_slots():
    with pytest.raises(ValueError, match="slots"):
        zoo.check({"op": "gsa_block", "heads": 2, "slots": 0, "ratio": 2}, "seq", (6, 8))


def test_rebased_is_squared_score_attention_normalised_by_the_row_sum():
    q, k, v = _qkv(5)
    att = torch.tril(torch.einsum("bhtc,bhsc->bhts", q * K**-0.5, k) ** 2)
    ref = torch.einsum("bhts,bhsv->bhtv", att, v) / (att.sum(-1, keepdim=True) + 1e-5)
    torch.testing.assert_close(ops_fla.rebased_attention(q, k, v), ref, atol=1e-5, rtol=1e-5)
    weights = att / att.sum(-1, keepdim=True)
    assert (weights >= 0).all() and torch.allclose(weights.sum(-1), torch.ones(B, H, L), atol=1e-4)


def test_rebased_refuses_zero_feature_dim():
    with pytest.raises(ValueError, match="feature_dim"):
        zoo.check({"op": "rebased_block", "heads": 2, "feature_dim": 0, "ratio": 2}, "seq", (6, 8))


def test_the_ops_carry_source_and_licence():
    for name in (
        "gla_block",
        "retention_block",
        "hgrn2_block",
        "linear_attn_block",
        "gsa_block",
        "rebased_block",
        "rwkv7_block",
    ):
        e = catalog.entry(name)
        assert "fla-org/flash-linear-attention" in e["source"] and e["licence"] == "MIT"
