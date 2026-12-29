"""Drop-in operators of 2023-2025 written from their OFFICIAL code (v1.0; THIRD_PARTY.md).

Numerical check with weights copied across: scripts/verify_next.py (GitHub Actions job
`verify-next`). Each class keeps the parameter names of the original so that a state_dict copies.

Attention / normalisation (kind `seq`, or `map` flattened to tokens):
- Gated Attention (Qiu et al., NeurIPS 2025, arXiv:2505.06708; qiuzh20/gated_attention
  modeling_qwen3.py Qwen3Attention): sigmoid gate on the SDPA output, per head or per element.
- Differential attention (Ye et al., ICLR 2025, arXiv:2410.05258; microsoft/unilm
  Diff-Transformer/multihead_diffattn.py MultiheadDiffAttn): softmax(Q1K1) - lambda softmax(Q2K2).
- DyT (Zhu, Chen, He, LeCun, Liu, CVPR 2025, arXiv:2503.10622; jiachenzhu/DyT dynamic_tanh.py):
  normalisation layer replaced by weight * tanh(alpha x) + bias.
- 2-D RoPE (Heo et al., ECCV 2024, arXiv:2403.13298; naver-ai/rope-vit models/vit_rope.py):
  axial or mixed (learned) rotary position embedding inside a ViT block on a map.
Convolutional blocks (kind `map`):
- WTConv (Finder et al., ECCV 2024, arXiv:2407.05848; BGU-CS-VIL/WTConv wtconv2d.py, wtconvnext.py):
  depthwise convolutions on Haar wavelet sub-bands, large receptive field with few parameters.
- MobileNetV4 UIB and Mobile MQA (Qin et al., ECCV 2024, arXiv:2404.10518; timm 1.0.31
  _efficientnet_blocks.UniversalInvertedResidual, MobileAttention, layers MultiQueryAttention2d).
- LSNet LS convolution (Wang et al., CVPR 2025, arXiv:2503.23135; jameslahm/lsnet model/lsnet.py
  LKP, LSConv, Block; the Triton SKA kernel is rewritten with unfold).
- StarNet block (Ma et al., CVPR 2024, arXiv:2403.19967; ma-xu/Rewrite-the-Stars imagenet/starnet.py).
- EfficientViT block with ReLU linear attention (Cai et al., ICCV 2023, arXiv:2205.14756;
  mit-han-lab/efficientvit models/nn/ops.py LiteMLA, MBConv, EfficientViTBlock).
- SegNeXt MSCA (Guo et al., NeurIPS 2022, arXiv:2209.08575; Visual-Attention-Network/SegNeXt
  mmseg/models/backbones/mscan.py AttentionModule, SpatialAttention, Block; SyncBN -> BatchNorm).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .core import ND, op

# ------------------------------------------------------------------------------- DyT


class DynamicTanh(nn.Module):
    """dynamic_tanh.DynamicTanh: weight * tanh(alpha * x) + bias (channels last or first, any nd)."""

    def __init__(self, normalized_shape, channels_last, alpha_init_value=0.5, nd=2):
        super().__init__()
        self.channels_last, self.nd = channels_last, nd
        self.alpha = nn.Parameter(torch.ones(1) * alpha_init_value)
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))

    def forward(self, x):
        x = torch.tanh(self.alpha * x)
        if self.channels_last:
            return x * self.weight + self.bias
        shape = (-1,) + (1,) * self.nd
        return x * self.weight.view(shape) + self.bias.view(shape)


@op("dyt", ("vec", "seq", "ser", "map", "vol"), space={"alpha": [0.5, 1.0, 0.1]}, tags={"norm"},
    source="jiachenzhu/DyT dynamic_tanh.py DynamicTanh (Zhu et al., arXiv:2503.10622)")  # fmt: skip
def _dyt(dims, kind, alpha):
    last = kind in ("vec", "seq")
    return DynamicTanh(dims[-1] if last else dims[0], last, alpha, ND.get(kind, 0))


class RMSNorm(nn.Module):
    """Diff-Transformer rms_norm.RMSNorm / Qwen3RMSNorm (float32 statistics)."""

    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)
        return y.type_as(x) * self.weight


class SwiGLU(nn.Module):
    """Qwen3MLP / LLaMA FFN: down(silu(gate(x)) * up(x))."""

    def __init__(self, d, hidden):
        super().__init__()
        self.gate_proj = nn.Linear(d, hidden, bias=False)
        self.up_proj = nn.Linear(d, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


# --------------------------------------------------------------------- gated attention


class GatedAttention(nn.Module):
    """Qwen3Attention with `headwise_attn_output_gate` / `elementwise_attn_output_gate`, MHA
    (num_key_value_heads = num_heads), without the rotary embedding (DLNet adds positions with
    its own `pos` op), optional q/k RMSNorm, optional causal mask. Input/output (B, T, D)."""

    def __init__(self, d, heads, gate="headwise", qk_norm=True, causal=False):
        super().__init__()
        if d % heads:
            raise ValueError(f"width {d} not divisible by {heads} heads")
        self.h, self.hd, self.gate, self.causal = heads, d // heads, gate, causal
        extra = {"headwise": heads, "elementwise": d, "none": 0}[gate]
        self.q_proj = nn.Linear(d, d + extra, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.use_qk_norm = qk_norm
        if qk_norm:
            self.q_norm, self.k_norm = RMSNorm(self.hd), RMSNorm(self.hd)

    def forward(self, x):
        b, t, _ = x.shape
        q = self.q_proj(x)
        if self.gate == "headwise":
            q = q.view(b, t, self.h, -1)
            q, g = torch.split(q, [self.hd, 1], dim=-1)
        elif self.gate == "elementwise":
            q = q.view(b, t, self.h, -1)
            q, g = torch.split(q, [self.hd, self.hd], dim=-1)
        q = q.reshape(b, t, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(x).view(b, t, self.h, self.hd).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.h, self.hd).transpose(1, 2)
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        a = torch.matmul(q, k.transpose(2, 3)) / math.sqrt(self.hd)
        if self.causal:
            a = a.masked_fill(
                torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1), float("-inf")
            )
        a = F.softmax(a, dim=-1, dtype=torch.float32).to(q.dtype)
        o = torch.matmul(a, v).transpose(1, 2)  # (b, t, h, hd)
        if self.gate != "none":
            o = o * torch.sigmoid(g)
        return self.o_proj(o.reshape(b, t, -1))


class GatedBlock(nn.Module):
    """Qwen3DecoderLayer: x + attn(RMSNorm(x)); x + SwiGLU(RMSNorm(x))."""

    def __init__(self, d, heads, ratio, gate, causal):
        super().__init__()
        self.input_layernorm = RMSNorm(d)
        self.self_attn = GatedAttention(d, heads, gate, True, causal)
        self.post_attention_layernorm = RMSNorm(d)
        self.mlp = SwiGLU(d, d * ratio)

    def forward(self, x):
        x = x + self.self_attn(self.input_layernorm(x))
        return x + self.mlp(self.post_attention_layernorm(x))


@op("gated_attn_block", "seq", space={"heads": [4, 2, 8], "ratio": [4, 2], "gate": ["headwise", "elementwise", "none"],
    "causal": [0, 1]}, tags={"block"},
    source="qiuzh20/gated_attention modeling_qwen3.py Qwen3Attention/DecoderLayer (Qiu et al., NeurIPS 2025)")  # fmt: skip
def _gated_block(dims, kind, heads, ratio, gate, causal):
    return GatedBlock(dims[1], heads, ratio, gate, bool(causal))


# ---------------------------------------------------------------- differential attention


def lambda_init_fn(depth):
    return 0.8 - 0.6 * math.exp(-0.3 * depth)


class MultiheadDiffAttn(nn.Module):
    """multihead_diffattn.MultiheadDiffAttn (MHA, no rotary, optional causal mask)."""

    def __init__(self, embed_dim, depth, num_heads, causal=False):
        super().__init__()
        if embed_dim % (2 * num_heads):
            raise ValueError(f"width {embed_dim} not divisible by 2 x {num_heads} heads")
        self.num_heads, self.causal = num_heads, causal
        self.head_dim = embed_dim // num_heads // 2
        self.scaling = self.head_dim**-0.5
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=False)
        self.lambda_init = lambda_init_fn(depth)
        p = lambda: nn.Parameter(torch.zeros(self.head_dim).normal_(mean=0, std=0.1))
        self.lambda_q1, self.lambda_k1, self.lambda_q2, self.lambda_k2 = p(), p(), p(), p()
        self.subln = RMSNorm(2 * self.head_dim, eps=1e-5)

    def forward(self, x):
        b, t, d = x.shape
        q = self.q_proj(x).view(b, t, 2 * self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(b, t, 2 * self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(b, t, self.num_heads, 2 * self.head_dim).transpose(1, 2)
        w = torch.matmul(q * self.scaling, k.transpose(-1, -2))
        if self.causal:
            w = w.masked_fill(
                torch.ones(t, t, dtype=torch.bool, device=x.device).triu(1), float("-inf")
            )
        w = F.softmax(torch.nan_to_num(w), dim=-1, dtype=torch.float32).type_as(w)
        l1 = torch.exp(torch.sum(self.lambda_q1 * self.lambda_k1, dim=-1).float()).type_as(q)
        l2 = torch.exp(torch.sum(self.lambda_q2 * self.lambda_k2, dim=-1).float()).type_as(q)
        lam = l1 - l2 + self.lambda_init
        w = w.view(b, self.num_heads, 2, t, t)
        w = w[:, :, 0] - lam * w[:, :, 1]
        o = self.subln(torch.matmul(w, v)) * (1 - self.lambda_init)
        return self.out_proj(o.transpose(1, 2).reshape(b, t, d))


class DiffBlock(nn.Module):
    """Diff-Transformer layer: x + DiffAttn(RMSNorm(x)); x + SwiGLU(RMSNorm(x))."""

    def __init__(self, d, heads, ratio, depth, causal):
        super().__init__()
        self.norm1, self.attn = RMSNorm(d, 1e-5), MultiheadDiffAttn(d, depth, heads, causal)
        self.norm2, self.ffn = RMSNorm(d, 1e-5), SwiGLU(d, d * ratio)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ffn(self.norm2(x))


@op("diff_attn_block", "seq", space={"heads": [2, 4, 1], "ratio": [4, 2], "depth": [1, 2, 4, 8], "causal": [0, 1]},
    tags={"block"}, source="microsoft/unilm Diff-Transformer/multihead_diffattn.py MultiheadDiffAttn (Ye et al., ICLR 2025)")  # fmt: skip
def _diff_block(dims, kind, heads, ratio, depth, causal):
    return DiffBlock(dims[1], heads, ratio, depth, bool(causal))


# ------------------------------------------------------------------------- 2-D RoPE


def init_random_2d_freqs(dim, num_heads, theta=10.0, rotate=True):
    """vit_rope.init_random_2d_freqs -> (2, heads, dim // 2)."""
    mag = 1 / (theta ** (torch.arange(0, dim, 4)[: (dim // 4)].float() / dim))
    fx, fy = [], []
    for _ in range(num_heads):
        a = torch.rand(1) * 2 * torch.pi if rotate else torch.zeros(1)
        fx.append(torch.cat([mag * torch.cos(a), mag * torch.cos(torch.pi / 2 + a)], dim=-1))
        fy.append(torch.cat([mag * torch.sin(a), mag * torch.sin(torch.pi / 2 + a)], dim=-1))
    return torch.stack([torch.stack(fx), torch.stack(fy)])


def init_t_xy(end_x, end_y, device=None):
    t = torch.arange(end_x * end_y, dtype=torch.float32, device=device)
    return (t % end_x).float(), torch.div(t, end_x, rounding_mode="floor").float()


def compute_axial_cis(dim, end_x, end_y, theta=100.0, device=None):
    f = 1.0 / (theta ** (torch.arange(0, dim, 4, device=device)[: (dim // 4)].float() / dim))
    t_x, t_y = init_t_xy(end_x, end_y, device)
    fx, fy = torch.outer(t_x, f), torch.outer(t_y, f)
    return torch.cat(
        [torch.polar(torch.ones_like(fx), fx), torch.polar(torch.ones_like(fy), fy)], dim=-1
    )


def apply_rotary_emb(xq, xk, freqs_cis):
    """vit_rope.apply_rotary_emb; freqs_cis (N, hd/2) or (heads, N, hd/2)."""
    q_ = torch.view_as_complex(xq.float().reshape(*xq.shape[:-1], -1, 2))
    k_ = torch.view_as_complex(xk.float().reshape(*xk.shape[:-1], -1, 2))
    f = freqs_cis.view((1,) * (q_.ndim - freqs_cis.ndim) + tuple(freqs_cis.shape))
    return torch.view_as_real(q_ * f).flatten(3).type_as(xq), torch.view_as_real(k_ * f).flatten(
        3
    ).type_as(xk)


class RoPEAttention(nn.Module):
    """vit_rope.RoPEAttention (DeiT Attention with rotary q, k; no class token here)."""

    def __init__(self, dim, num_heads, qkv_bias=True):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, freqs_cis):
        B, N, C = x.shape
        qkv = (
            self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
        )
        q, k = apply_rotary_emb(qkv[0], qkv[1], freqs_cis)
        a = ((q * self.scale) @ k.transpose(-2, -1)).softmax(dim=-1)
        return self.proj((a @ qkv[2]).transpose(1, 2).reshape(B, N, C))


class Mlp(nn.Module):
    """timm-style Mlp (GFNet, AFNO, PVT): fc1, GELU, dropout, fc2, dropout."""

    def __init__(self, d, hidden, drop=0.0):
        super().__init__()
        self.fc1, self.act, self.fc2, self.drop = (
            nn.Linear(d, hidden),
            nn.GELU(),
            nn.Linear(hidden, d),
            nn.Dropout(drop),
        )

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class RoPEBlock(nn.Module):
    """RoPE_Layer_scale_init_Block on a map (C, H, W): tokens = pixels, rotary from (x, y)."""

    def __init__(self, dim, heads, h, w, mode="mixed", mlp_ratio=4, init_values=1e-4, theta=None):
        super().__init__()
        hd = dim // heads
        self.mode, self.heads, self.hw = mode, heads, (h, w)
        self.norm1, self.attn = nn.LayerNorm(dim), RoPEAttention(dim, heads)
        self.norm2, self.mlp = nn.LayerNorm(dim), Mlp(dim, int(dim * mlp_ratio))
        self.gamma_1 = nn.Parameter(init_values * torch.ones(dim))
        self.gamma_2 = nn.Parameter(init_values * torch.ones(dim))
        t_x, t_y = init_t_xy(w, h)
        self.register_buffer("t_x", t_x, persistent=False)
        self.register_buffer("t_y", t_y, persistent=False)
        if mode == "mixed":
            self.freqs = nn.Parameter(init_random_2d_freqs(hd, heads, theta or 10.0))
        else:  # computed in `freqs_cis`: a complex buffer would lose its imaginary part in .to(dtype)
            self.axial = (hd, w, h, theta or 100.0)

    def freqs_cis(self):
        if self.mode != "mixed":
            return compute_axial_cis(*self.axial, device=self.t_x.device)
        fx = self.t_x.unsqueeze(-1).unsqueeze(0) * self.freqs[0].unsqueeze(1)  # (heads, N, hd/2)
        fy = self.t_y.unsqueeze(-1).unsqueeze(0) * self.freqs[1].unsqueeze(1)
        ang = (fx + fy).float()
        return torch.polar(torch.ones_like(ang), ang)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)
        cis = self.freqs_cis()
        x = x + self.gamma_1 * self.attn(self.norm1(x), cis)
        x = x + self.gamma_2 * self.mlp(self.norm2(x))
        return x.transpose(1, 2).reshape(b, c, h, w)


@op("rope_vit_block", "map", space={"heads": [2, 4, 8], "mode": ["mixed", "axial"], "mlp_ratio": [4, 2]}, tags={"block"},
    source="naver-ai/rope-vit models/vit_rope.py RoPEAttention + RoPE-Mixed / axial (Heo et al., ECCV 2024)")  # fmt: skip
def _rope_block(dims, kind, heads, mode, mlp_ratio):
    c, h, w = dims
    if c % heads or (c // heads) % 4:
        raise ValueError(f"RoPE: head width {c}/{heads} must be a multiple of 4")
    return RoPEBlock(c, heads, h, w, mode, mlp_ratio)


# ---------------------------------------------------------------------------- WTConv

_S = 1 / math.sqrt(2)
HAAR = {
    "dec_lo": [_S, _S],
    "dec_hi": [-_S, _S],
    "rec_lo": [_S, _S],
    "rec_hi": [_S, -_S],
}  # pywt db1


def haar_2d_filters(c):
    """wavelet.create_2d_wavelet_filter('db1', c, c) without pywt."""
    dl, dh = torch.tensor(HAAR["dec_lo"][::-1]), torch.tensor(HAAR["dec_hi"][::-1])
    rl, rh = torch.tensor(HAAR["rec_lo"]), torch.tensor(HAAR["rec_hi"])
    dec = torch.stack(
        [
            dl[None] * dl[:, None],
            dl[None] * dh[:, None],
            dh[None] * dl[:, None],
            dh[None] * dh[:, None],
        ]
    )
    rec = torch.stack(
        [
            rl[None] * rl[:, None],
            rl[None] * rh[:, None],
            rh[None] * rl[:, None],
            rh[None] * rh[:, None],
        ]
    )
    return dec[:, None].repeat(c, 1, 1, 1), rec[:, None].repeat(c, 1, 1, 1)


class _ScaleModule(nn.Module):
    def __init__(self, dims, init_scale=1.0):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(*dims) * init_scale)

    def forward(self, x):
        return self.weight * x


class WTConv2d(nn.Module):
    """wtconv2d.WTConv2d (stride 1, Haar): depthwise conv + depthwise convs on wavelet levels."""

    def __init__(self, c, kernel_size=5, bias=True, wt_levels=1):
        super().__init__()
        self.wt_levels = wt_levels
        dec, rec = haar_2d_filters(c)
        self.register_buffer("wt_filter", dec)
        self.register_buffer("iwt_filter", rec)
        self.base_conv = nn.Conv2d(c, c, kernel_size, padding="same", groups=c, bias=bias)
        self.base_scale = _ScaleModule([1, c, 1, 1])
        self.wavelet_convs = nn.ModuleList(
            nn.Conv2d(c * 4, c * 4, kernel_size, padding="same", groups=c * 4, bias=False)
            for _ in range(wt_levels)
        )
        self.wavelet_scale = nn.ModuleList(
            _ScaleModule([1, c * 4, 1, 1], 0.1) for _ in range(wt_levels)
        )

    def _wt(self, x):
        b, c, h, w = x.shape
        return F.conv2d(x, self.wt_filter, stride=2, groups=c).reshape(b, c, 4, h // 2, w // 2)

    def _iwt(self, x):
        b, c, _, h, w = x.shape
        return F.conv_transpose2d(x.reshape(b, c * 4, h, w), self.iwt_filter, stride=2, groups=c)

    def forward(self, x):
        lls, hs, shapes = [], [], []
        cur = x
        for i in range(self.wt_levels):
            shapes.append(cur.shape)
            if cur.shape[2] % 2 or cur.shape[3] % 2:
                cur = F.pad(cur, (0, cur.shape[3] % 2, 0, cur.shape[2] % 2))
            t = self._wt(cur)
            cur = t[:, :, 0]
            s = t.shape
            tag = self.wavelet_scale[i](
                self.wavelet_convs[i](t.reshape(s[0], s[1] * 4, s[3], s[4]))
            ).reshape(s)
            lls.append(tag[:, :, 0])
            hs.append(tag[:, :, 1:4])
        nxt = 0
        for _ in range(self.wt_levels):
            ll, hh, sh = lls.pop(), hs.pop(), shapes.pop()
            nxt = self._iwt(torch.cat([(ll + nxt).unsqueeze(2), hh], dim=2))[:, :, : sh[2], : sh[3]]
        return self.base_scale(self.base_conv(x)) + nxt


class WTConvNeXtBlock(nn.Module):
    """wtconvnext.WTConvNeXtBlock (conv_mlp False): WTConv, LayerNorm, Mlp, layer scale, residual."""

    def __init__(self, c, kernel_size=5, wt_levels=3, mlp_ratio=4, ls_init_value=1e-6):
        super().__init__()
        self.conv_dw = WTConv2d(c, kernel_size, True, wt_levels)
        self.norm = nn.LayerNorm(c, eps=1e-6)
        self.mlp = Mlp(c, int(mlp_ratio * c))
        self.gamma = nn.Parameter(ls_init_value * torch.ones(c))

    def forward(self, x):
        y = self.mlp(self.norm(self.conv_dw(x).permute(0, 2, 3, 1))).permute(0, 3, 1, 2)
        return x + y * self.gamma.reshape(1, -1, 1, 1)


def _wt_levels_ok(h, w, levels):
    for _ in range(levels):
        if min(h, w) < 2:
            return False
        h, w = (h + 1) // 2, (w + 1) // 2
    return True


@op("wtconv", "map", space={"k": [5, 3], "levels": [1, 2, 3]}, tags={"attn"},
    source="BGU-CS-VIL/WTConv wtconv/wtconv2d.py WTConv2d, db1 (Finder et al., ECCV 2024)")  # fmt: skip
def _wtconv(dims, kind, k, levels):
    if not _wt_levels_ok(dims[1], dims[2], levels):
        raise ValueError(f"WTConv: {levels} wavelet levels need a larger map than {dims[1:]}")
    return WTConv2d(dims[0], k, True, levels)


@op("wtconvnext_block", "map", space={"k": [5, 3], "levels": [2, 1, 3], "mlp_ratio": [4, 2]}, tags={"block"},
    source="BGU-CS-VIL/WTConv wtconvnext/wtconvnext.py WTConvNeXtBlock")  # fmt: skip
def _wtconvnext(dims, kind, k, levels, mlp_ratio):
    if not _wt_levels_ok(dims[1], dims[2], levels):
        raise ValueError(f"WTConv: {levels} wavelet levels need a larger map than {dims[1:]}")
    return WTConvNeXtBlock(dims[0], k, levels, mlp_ratio)


# Registration order is part of the zoo listing: the split-off ops follow the ones above.
from . import ops_next_mobile  # noqa: F401
from .ops_next_mobile import (  # noqa: F401  (re-exported: the old import path stays valid)
    LKP,
    LSFFN,
    UIB,
    UIB_VARIANTS,
    AttentionModule,
    Conv2d_BN,
    ConvBN,
    ConvNormAct,
    DWConv,
    EfficientViTBlock,
    EVConv,
    EVMBConv,
    LayerScale2d,
    LiteMLA,
    LSBlock,
    LSConv,
    MobileMQA,
    MSCABlock,
    MSCAMlp,
    MultiQueryAttention2d,
    RepVGGDW,
    SpatialAttention,
    SqueezeExcite,
    StarBlock,
    _evit,
    _ls,
    _mqa,
    _msca,
    _msca_block,
    _Res,
    _ResMain,
    _star,
    _uib,
    ska,
)
