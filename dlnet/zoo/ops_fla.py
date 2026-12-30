"""Linear-time token mixers from flash-linear-attention, in plain PyTorch (v2.10.0, sequence track).

Source: fla-org/flash-linear-attention (MIT, commit e84f38985618), `fla/layers/*.py`. The Triton and
CUDA kernels are replaced by the reference recurrence of each rule (the repository's own
`fla/ops/<rule>/naive.py`), run step by step: meant for the short sequences DLNet builds. What is the
original's: the state update rule and its parameterisation of the gates. What is written here:
the projections, norms and the block wrapper (pre-RMSNorm, residual, SwiGLU MLP, as `gated_deltanet_block`),
so a layer's weights are DLNet's own; `scripts/verify_fla.py` checks the recurrences against the originals'
reference functions. Not taken: caches, padding masks, GQA, short convolutions (`use_short_conv` is off in
the original defaults), feature maps.

- gla_block: Gated Linear Attention (Yang et al., ICML 2024, arXiv:2312.06635). S_t = diag(a_t) S_{t-1}
  + k_t v_t^T with a_t = sigmoid(W x_t)^(1/16) per key channel, W a rank-16 bottleneck; o_t = (q_t / sqrt(d_k))^T S_t.
- retention_block: Multi-scale retention (RetNet, Sun et al., 2023, arXiv:2307.08621). S_t = gamma_h S_{t-1}
  + k_t v_t^T with the fixed per-head decay gamma_h = 1 - 2^(-5-h) and rotary position on q and k.
- hgrn2_block: HGRN2 (Qin et al., COLM 2024, arXiv:2404.07904): the GLA recurrence with the key tied to the
  forget gate, k = 1 - a, q = silu(W x), input v = W' x, per-head forget width `f_dim` (the original's expand_ratio).
- linear_attn_block: kernel linear attention (Katharopoulos et al., ICML 2020, arXiv:2006.16236): S_t = S_{t-1}
  + phi(k_t) v_t^T, o_t = (phi(q_t) / sqrt(d_k))^T S_t, optionally divided by the running sum of phi(k) (`normalize`);
  feature maps elu + 1 (the paper's), relu, identity. Not taken: hadamard, hedgehog, t2r, dpfp feature maps.
- gsa_block: Gated Slot Attention (Zhang et al., NeurIPS 2024, arXiv:2409.07146): two gated-linear-attention
  passes through `slots` memory slots, softmax over the slots in between; swish feature map on q and k, silu on v,
  slot gate f = logsigmoid(W x) / 8, input s = 1 - exp(f), swish on the output, RMSNorm, o_proj.
- rebased_block: ReBased (Aksenov et al., ACL 2024, arXiv:2402.10644): causal attention with the squared score
  (q . k)^2 after a learned layer-norm of q and k (gamma, beta), normalised by the row sum; this is the original's
  `parallel` mode, quadratic in the length like softmax attention.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .core import op
from .ops_next import RMSNorm, SwiGLU
from .ops_seq import constant_time_probe
from .ops_seq2 import FusedRMSNormSwishGate

SRC = "fla-org/flash-linear-attention e84f389 fla/layers"


@constant_time_probe((2, 2, 2, 2), 2)
def recurrent_gla(q, k, v, gk):
    """fla ops/gla/naive.py naive_recurrent_gla. q, k, gk (B, H, L, K), v (B, H, L, V); gk is a log decay."""
    q, k, v, gk = (x.float() for x in (q, k, v, gk))
    q = q * q.shape[-1] ** -0.5
    s = q.new_zeros(*q.shape[:2], q.shape[-1], v.shape[-1])
    out = []
    for q_i, k_i, v_i, g_i in zip(*(x.unbind(2) for x in (q, k, v, gk))):
        s = s * g_i.exp()[..., None] + k_i[..., None] * v_i[..., None, :]
        out.append((q_i[..., None] * s).sum(-2))
    return torch.stack(out, 2)


def retention_decay(heads):
    """gamma_h = 1 - 2^(-5 - h), as fla ops/retention/naive.py."""
    return 1 - 2.0 ** (-5 - torch.arange(heads, dtype=torch.float32))


@constant_time_probe((2, 2, 2), 2)
def recurrent_retention(q, k, v):
    """fla ops/retention/naive.py naive_retention in its recurrent form. q, k (B, H, L, K), v (B, H, L, V)."""
    q, k, v = (x.float() for x in (q, k, v))
    q = q * q.shape[-1] ** -0.5
    gamma = retention_decay(q.shape[1]).to(q.device)[None, :, None, None]
    s = q.new_zeros(*q.shape[:2], q.shape[-1], v.shape[-1])
    out = []
    for q_i, k_i, v_i in zip(*(x.unbind(2) for x in (q, k, v))):
        s = s * gamma + k_i[..., None] * v_i[..., None, :]
        out.append((q_i[..., None] * s).sum(-2))
    return torch.stack(out, 2)


def rotary(x, base=10000.0):
    """GPT-NeoX rotary (fla RotaryEmbedding, not interleaved, no xPos scale). x (B, H, L, D), D even."""
    n, d = x.shape[2], x.shape[-1]
    inv = 1.0 / (base ** (torch.arange(0, d, 2, dtype=torch.float32, device=x.device) / d))
    ang = torch.arange(n, dtype=torch.float32, device=x.device)[:, None] * inv
    cos, sin = ang.cos().repeat(1, 2), ang.sin().repeat(1, 2)
    x1, x2 = x[..., : d // 2], x[..., d // 2 :]
    return x * cos.to(x.dtype) + torch.cat([-x2, x1], -1) * sin.to(x.dtype)


class Mixer(nn.Module):
    """Shared shell of the mixers: q/k/v/g projections, per-head output norm with swish gate, o_proj."""

    def __init__(self, d, heads, expand_k, expand_v, name):
        super().__init__()
        kd, vd = d * expand_k, d * expand_v
        if kd != int(kd) or int(kd) % heads or vd != int(vd) or int(vd) % heads:
            raise ValueError(
                f"{name}: key/value widths {kd}/{vd} of width {d} not divisible by {heads} heads"
            )
        self.h, self.kd, self.vd = heads, int(kd), int(vd)
        self.q_proj = nn.Linear(d, self.kd, bias=False)
        self.k_proj = nn.Linear(d, self.kd, bias=False)
        self.v_proj = nn.Linear(d, self.vd, bias=False)
        self.g_proj = nn.Linear(d, self.vd, bias=False)
        self.g_norm_swish_gate = FusedRMSNormSwishGate(self.vd // heads)
        self.o_proj = nn.Linear(self.vd, d, bias=False)

    def split(self, t):
        b, n, _ = t.shape
        return t.view(b, n, self.h, -1).transpose(1, 2)

    def finish(self, o, x):
        b, n = x.shape[:2]
        o = self.g_norm_swish_gate(
            o.to(x.dtype).transpose(1, 2), self.g_proj(x).view(b, n, self.h, -1)
        )
        return self.o_proj(o.reshape(b, n, -1))


class GatedLinearAttention(Mixer):
    """fla GatedLinearAttention (expand_k 0.5, expand_v 1, rank-16 gate, normaliser 16, no conv)."""

    def __init__(self, d, heads=4, gate_rank=16, normalizer=16):
        super().__init__(d, heads, 0.5, 1.0, "gla_block")
        self.gk_proj = nn.Sequential(
            nn.Linear(d, gate_rank, bias=False), nn.Linear(gate_rank, self.kd)
        )
        self.normalizer = normalizer

    def forward(self, x):
        q, k, v = (self.split(f(x)) for f in (self.q_proj, self.k_proj, self.v_proj))
        gk = self.split(F.logsigmoid(self.gk_proj(x).float()) / self.normalizer)
        return self.finish(recurrent_gla(q, k, v, gk), x)


class MultiScaleRetention(Mixer):
    """fla MultiScaleRetention (expand_k 1, expand_v 2, rotary on q and k, no conv)."""

    def __init__(self, d, heads=4):
        super().__init__(d, heads, 1.0, 2.0, "retention_block")
        if (self.kd // heads) % 2:
            raise ValueError(
                f"retention_block: head width {self.kd // heads} must be even (rotary)"
            )

    def forward(self, x):
        q, k, v = (self.split(f(x)) for f in (self.q_proj, self.k_proj, self.v_proj))
        return self.finish(recurrent_retention(rotary(q), rotary(k), v), x)


class HGRN2(nn.Module):
    """fla HGRN2Attention (no conv): o = o_proj(RMSNorm(GLA(silu q, k = 1 - a, i; log a = logsigmoid f)))."""

    def __init__(self, d, heads=4, f_dim=16):
        super().__init__()
        if d % heads:
            raise ValueError(f"hgrn2_block: width {d} not divisible by {heads} heads")
        self.h, self.f_dim = heads, f_dim
        self.q_proj = nn.Linear(d, heads * f_dim, bias=False)
        self.f_proj = nn.Linear(d, heads * f_dim, bias=False)
        self.i_proj = nn.Linear(d, d, bias=False)
        self.g_norm = RMSNorm(d, eps=1e-5)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        b, n, d = x.shape
        sp = lambda t: t.view(b, n, self.h, -1).transpose(1, 2)
        g = F.logsigmoid(self.f_proj(x).float())
        q, k, g, i = sp(F.silu(self.q_proj(x))), sp(1 - g.exp()), sp(g), sp(self.i_proj(x))
        o = recurrent_gla(q, k.to(i), i, g).to(x.dtype).transpose(1, 2).reshape(b, n, d)
        return self.o_proj(self.g_norm(o))


@constant_time_probe((2, 2, 2), 2)
def recurrent_linear_attn(q, k, v, normalize=False):
    """fla ops/linear_attn/naive.py naive_recurrent_linear_attn. q, k (B, H, L, K), v (B, H, L, V)."""
    q, k, v = (x.float() for x in (q, k, v))
    q = q * q.shape[-1] ** -0.5
    s = q.new_zeros(*q.shape[:2], q.shape[-1], v.shape[-1])
    out = []
    for q_i, k_i, v_i in zip(*(x.unbind(2) for x in (q, k, v))):
        s = s + k_i[..., None] * v_i[..., None, :]
        out.append(torch.einsum("bhkv,bhk->bhv", s, q_i))
    o = torch.stack(out, 2)
    if normalize:
        o = o / ((q * k.cumsum(2)).sum(-1, keepdim=True) + 1e-10)
    return o


FEATURES = {"elu": lambda x: F.elu(x) + 1, "relu": F.relu, "identity": lambda x: x}


class LinearAttention(Mixer):
    """fla LinearAttention (expand 1 / 1, RMSNorm per head on the output, no gate)."""

    def __init__(self, d, heads=4, feature="elu", normalize=False):
        super().__init__(d, heads, 1.0, 1.0, "linear_attn_block")
        del self.g_proj, self.g_norm_swish_gate
        self.norm = RMSNorm(self.vd // heads, eps=1e-5)
        self.feature, self.normalize = FEATURES[feature], normalize

    def forward(self, x):
        q, k, v = (self.split(f(x)) for f in (self.q_proj, self.k_proj, self.v_proj))
        o = recurrent_linear_attn(self.feature(q), self.feature(k), v, self.normalize).to(x.dtype)
        return self.o_proj(self.norm(o.transpose(1, 2)).reshape(*x.shape[:2], -1))


@constant_time_probe((2, 2, 2, 2, 2), 2)
def recurrent_gsa(q, k, v, s, g, scale=1.0):
    """fla ops/gsa/naive.py naive_recurrent_gsa. q, k (B, H, L, K), v (B, H, L, V), s, g (B, H, L, M)."""
    q, k, v, s, g = (x.float() for x in (q, k, v, s, g))
    b, h, dk = q.shape[0], q.shape[1], q.shape[-1]
    hk = q.new_zeros(b, h, dk, s.shape[-1])
    ok = []
    for q_i, k_i, s_i, g_i in zip(*(x.unbind(2) for x in (q * scale, k, s, g))):
        hk = hk * g_i.exp()[..., None, :] + k_i[..., None] * s_i[..., None, :]
        ok.append((q_i[..., None] * hk).sum(-2))
    qv = torch.stack(ok, 2).softmax(-1)
    hv = q.new_zeros(b, h, s.shape[-1], v.shape[-1])
    out = []
    for q_i, s_i, v_i, g_i in zip(*(x.unbind(2) for x in (qv, s, v, g))):
        hv = hv * g_i.exp()[..., :, None] + s_i[..., None] * v_i[..., None, :]
        out.append((q_i[..., None] * hv).sum(-2))
    return torch.stack(out, 2)


class GatedSlotAttention(nn.Module):
    """fla GatedSlotAttention (expand 1 / 1, swish feature map, no conv, no output gate, scale 1)."""

    def __init__(self, d, heads=4, slots=16, normalizer=8):
        super().__init__()
        if d % heads:
            raise ValueError(f"gsa_block: width {d} not divisible by {heads} heads")
        self.h, self.slots, self.normalizer = heads, slots, normalizer
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.f_proj = nn.Linear(d, heads * slots, bias=False)
        self.g_norm = RMSNorm(d, eps=1e-5)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        b, n, d = x.shape
        sp = lambda t: t.view(b, n, self.h, -1).transpose(1, 2)
        f = F.logsigmoid(sp(self.f_proj(x).float())) / self.normalizer
        q, k, v = sp(F.silu(self.q_proj(x))), sp(F.silu(self.k_proj(x))), sp(F.silu(self.v_proj(x)))
        o = recurrent_gsa(q, k, v, 1 - f.exp(), f).to(x.dtype).transpose(1, 2).reshape(b, n, d)
        return self.o_proj(self.g_norm(F.silu(o)))


def rebased_attention(q, k, v, eps=1e-5):
    """fla ops/rebased/naive.py naive_parallel_rebased (use_norm). q, k (B, H, L, F), v (B, H, L, V)."""
    q, k, v = (x.float() for x in (q, k, v))
    att = (q * q.shape[-1] ** -0.5 @ k.transpose(-2, -1)) ** 2
    att = att * torch.tril(torch.ones(q.shape[2], q.shape[2], device=q.device))
    return (att @ v) / (att.sum(-1, keepdim=True) + eps)


class ReBased(nn.Module):
    """fla ReBasedLinearAttention in `parallel` mode (gamma, beta, normalize; as many kv heads as heads)."""

    def __init__(self, d, heads=4, feature_dim=16):
        super().__init__()
        if d % heads:
            raise ValueError(f"rebased_block: width {d} not divisible by {heads} heads")
        self.h, self.f = heads, feature_dim
        self.gamma, self.beta = (
            nn.Parameter(torch.ones(feature_dim)),
            nn.Parameter(torch.zeros(feature_dim)),
        )
        self.q_proj = nn.Linear(d, heads * feature_dim, bias=False)
        self.k_proj = nn.Linear(d, heads * feature_dim, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        b, n, d = x.shape
        sp = lambda t: t.view(b, n, self.h, -1).transpose(1, 2)
        fm = lambda t: F.layer_norm(sp(t), (self.f,), self.gamma, self.beta)
        o = rebased_attention(fm(self.q_proj(x)), fm(self.k_proj(x)), sp(self.v_proj(x)))
        return self.o_proj(o.to(x.dtype).transpose(1, 2).reshape(b, n, d))


class MixerBlock(nn.Module):
    """x + mixer(RMSNorm x); x + SwiGLU(RMSNorm x) (the block of `gated_deltanet_block`)."""

    def __init__(self, mixer, d, ratio):
        super().__init__()
        self.attn_norm, self.attn = RMSNorm(d), mixer
        self.mlp_norm, self.mlp = RMSNorm(d), SwiGLU(d, d * ratio)

    def forward(self, x):
        x = x + self.attn(self.attn_norm(x))
        return x + self.mlp(self.mlp_norm(x))


@op("gla_block", "seq", space={"heads": [4, 2, 1], "ratio": [2, 4]}, tags={"block"},
    source=f"{SRC}/gla.py GatedLinearAttention (Yang et al., ICML 2024), recurrent reference naive_recurrent_gla")  # fmt: skip
def _gla(dims, kind, heads, ratio):
    """Gated linear attention block: data-dependent per-channel decay of a matrix state."""
    return MixerBlock(GatedLinearAttention(dims[1], int(heads)), dims[1], int(ratio))


@op("retention_block", "seq", space={"heads": [4, 2, 1], "ratio": [2, 4]}, tags={"block"},
    source=f"{SRC}/multiscale_retention.py MultiScaleRetention (RetNet), recurrent form of naive_retention")  # fmt: skip
def _retention(dims, kind, heads, ratio):
    """Multi-scale retention block: fixed per-head decay, rotary position on q and k."""
    return MixerBlock(MultiScaleRetention(dims[1], int(heads)), dims[1], int(ratio))


@op("hgrn2_block", "seq", space={"heads": [4, 2, 1], "f_dim": [16, 8, 32], "ratio": [2, 4]}, tags={"block"},
    source=f"{SRC}/hgrn2.py HGRN2Attention (Qin et al., COLM 2024), recurrent reference naive_recurrent_gla")  # fmt: skip
def _hgrn2(dims, kind, heads, f_dim, ratio):
    """HGRN2 block: gated linear attention with the key tied to the forget gate (k = 1 - a)."""
    if int(f_dim) < 1:
        raise ValueError("hgrn2_block needs f_dim >= 1")
    return MixerBlock(HGRN2(dims[1], int(heads), int(f_dim)), dims[1], int(ratio))


@op("linear_attn_block", "seq",
    space={"heads": [4, 2, 1], "feature": ["elu", "relu", "identity"], "normalize": [False, True], "ratio": [2, 4]},
    tags={"block"},
    source=f"{SRC}/linear_attn.py LinearAttention (Katharopoulos et al., ICML 2020), recurrent reference naive_recurrent_linear_attn")  # fmt: skip
def _linear_attn(dims, kind, heads, feature, normalize, ratio):
    """Kernel linear attention block: phi(q)^T sum phi(k) v^T, feature map elu + 1 / relu / identity."""
    if feature not in FEATURES:
        raise ValueError(f"linear_attn_block: unknown feature map {feature!r}")
    return MixerBlock(
        LinearAttention(dims[1], int(heads), feature, bool(normalize)), dims[1], int(ratio)
    )


@op("gsa_block", "seq", space={"heads": [4, 2, 1], "slots": [16, 8, 32], "ratio": [2, 4]}, tags={"block"},
    source=f"{SRC}/gsa.py GatedSlotAttention (Zhang et al., NeurIPS 2024), recurrent reference naive_recurrent_gsa")  # fmt: skip
def _gsa(dims, kind, heads, slots, ratio):
    """Gated slot attention block: two gated linear passes through a bounded set of memory slots."""
    if int(slots) < 1:
        raise ValueError("gsa_block needs slots >= 1")
    return MixerBlock(GatedSlotAttention(dims[1], int(heads), int(slots)), dims[1], int(ratio))


@op("rebased_block", "seq", space={"heads": [4, 2, 1], "feature_dim": [16, 8, 32], "ratio": [2, 4]}, tags={"block"},
    source=f"{SRC}/rebased.py ReBasedLinearAttention (Aksenov et al., ACL 2024), parallel form naive_parallel_rebased")  # fmt: skip
def _rebased(dims, kind, heads, feature_dim, ratio):
    """ReBased block: squared-score causal attention after a learned layer-norm of q and k."""
    if int(feature_dim) < 1:
        raise ValueError("rebased_block needs feature_dim >= 1")
    return MixerBlock(ReBased(dims[1], int(heads), int(feature_dim)), dims[1], int(ratio))
