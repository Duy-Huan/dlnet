"""v1.4 image blocks: InceptionNeXt, FocalNet, non-local, PVTv2, BlurPool, SimAM, GeM.

Split out of ops_more.py (through ops_more_fields).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .core import op
from .ops_img import LayerNorm2d, make_divisible
from .ops_next import LayerScale2d

# ----------------------------------------------------------------------------- images


class InceptionDWConv2d(nn.Module):
    """timm InceptionDWConv2d: channels split into identity / k x k / 1 x band / band x 1 depthwise."""

    def __init__(self, c, square=3, band=11, branch_ratio=0.125):
        super().__init__()
        gc = int(c * branch_ratio)
        if gc < 1:
            raise ValueError(
                f"inception_next_block: {c} channels x branch_ratio {branch_ratio} leaves no branch"
            )
        self.dwconv_hw = nn.Conv2d(gc, gc, square, padding=square // 2, groups=gc)
        self.dwconv_w = nn.Conv2d(gc, gc, (1, band), padding=(0, band // 2), groups=gc)
        self.dwconv_h = nn.Conv2d(gc, gc, (band, 1), padding=(band // 2, 0), groups=gc)
        self.split_indexes = (c - 3 * gc, gc, gc, gc)

    def forward(self, x):
        i, hw, w, h = torch.split(x, self.split_indexes, dim=1)
        return torch.cat((i, self.dwconv_hw(hw), self.dwconv_w(w), self.dwconv_h(h)), dim=1)


class _ConvMlp(nn.Module):
    def __init__(self, c, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Conv2d(c, hidden, 1), nn.Conv2d(hidden, c, 1)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class MetaNeXtBlock(nn.Module):
    """timm MetaNeXtBlock: Inception depthwise mixer -> BatchNorm -> 1x1 MLP, layer scale, residual."""

    def __init__(self, c, band=11, branch_ratio=0.125, mlp_ratio=4.0, ls_init=1e-6):
        super().__init__()
        self.token_mixer = InceptionDWConv2d(c, 3, band, branch_ratio)
        self.norm = nn.BatchNorm2d(c)
        self.mlp = _ConvMlp(c, int(mlp_ratio * c))
        self.gamma = nn.Parameter(ls_init * torch.ones(c))

    def forward(self, x):
        return self.mlp(self.norm(self.token_mixer(x))) * self.gamma.reshape(1, -1, 1, 1) + x


@op("inception_next_block", "map", space={"band": [11, 7, 9], "branch_ratio": [0.125, 0.25], "mlp_ratio": [4.0, 3.0, 2.0]},
    tags={"block"}, source="timm.models.inception_next MetaNeXtBlock 1.0.31 (InceptionNeXt, Yu et al., CVPR 2024)")  # fmt: skip
def _inception_next_block(dims, kind, band, branch_ratio, mlp_ratio):
    return MetaNeXtBlock(dims[0], band, branch_ratio, mlp_ratio)


class FocalModulation(nn.Module):
    """timm FocalModulation: hierarchical depthwise contexts, gated per level plus a global one,
    modulate the query (no attention matrix)."""

    def __init__(self, c, focal_window=3, focal_level=2, focal_factor=2):
        super().__init__()
        self.focal_level = focal_level
        self.input_split = [c, c, focal_level + 1]
        self.f = nn.Conv2d(c, 2 * c + focal_level + 1, 1)
        self.h = nn.Conv2d(c, c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        self.focal_layers = nn.ModuleList()
        for k in range(focal_level):
            ks = focal_factor * k + focal_window
            self.focal_layers.append(
                nn.Sequential(nn.Conv2d(c, c, ks, groups=c, padding=ks // 2, bias=False), nn.GELU())
            )

    def forward(self, x):
        q, ctx, gates = torch.split(self.f(x), self.input_split, 1)
        ctx_all = 0
        for i, layer in enumerate(self.focal_layers):
            ctx = layer(ctx)
            ctx_all = ctx_all + ctx * gates[:, i : i + 1]
        ctx_all = ctx_all + F.gelu(ctx.mean((2, 3), keepdim=True)) * gates[:, self.focal_level :]
        return self.proj(q * self.h(ctx_all))


class FocalNetBlock(nn.Module):
    """timm FocalNetBlock (pre-norm, layer scale): x + ls(modulation(norm x)); x + ls(mlp(norm x))."""

    def __init__(self, c, focal_window=3, focal_level=2, mlp_ratio=4.0, ls_init=1e-4):
        super().__init__()
        self.norm1 = LayerNorm2d(c, eps=1e-6)
        self.modulation = FocalModulation(c, focal_window, focal_level)
        self.ls1 = LayerScale2d(c, ls_init)
        self.norm2 = LayerNorm2d(c, eps=1e-6)
        self.mlp = _ConvMlp(c, int(c * mlp_ratio))
        self.ls2 = LayerScale2d(c, ls_init)

    def forward(self, x):
        x = x + self.ls1(self.modulation(self.norm1(x)))
        return x + self.ls2(self.mlp(self.norm2(x)))


@op("focal_block", "map", space={"focal_window": [3, 5], "focal_level": [2, 1, 3], "mlp_ratio": [4.0, 2.0]},
    tags={"block"}, source="timm.models.focalnet FocalNetBlock 1.0.31 (FocalNet, Yang et al., NeurIPS 2022)")  # fmt: skip
def _focal_block(dims, kind, focal_window, focal_level, mlp_ratio):
    return FocalNetBlock(dims[0], focal_window, focal_level, mlp_ratio)


class NonLocalAttn(nn.Module):
    """timm NonLocalAttn: embedded dot-product non-local block; BatchNorm starts at zero so the
    block starts as the identity."""

    def __init__(self, c, use_scale=True, rd_ratio=1 / 8):
        super().__init__()
        rd = make_divisible(c * rd_ratio, 8)
        self.scale = c**-0.5 if use_scale else 1.0
        self.t, self.p, self.g = nn.Conv2d(c, rd, 1), nn.Conv2d(c, rd, 1), nn.Conv2d(c, rd, 1)
        self.z = nn.Conv2d(rd, c, 1)
        self.norm = nn.BatchNorm2d(c)
        for m in (self.t, self.p, self.g, self.z):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            nn.init.zeros_(m.bias)
        nn.init.zeros_(self.norm.weight)

    def forward(self, x):
        b, _, h, w = x.shape
        t, p, g = (
            self.t(x).flatten(2).transpose(1, 2),
            self.p(x).flatten(2),
            self.g(x).flatten(2).transpose(1, 2),
        )
        att = F.softmax(torch.bmm(t, p) * self.scale, dim=2)
        y = torch.bmm(att, g).transpose(1, 2).reshape(b, -1, h, w)
        return self.norm(self.z(y)) + x


@op("non_local", "map", space={"rd_ratio": [0.125, 0.25, 0.5], "use_scale": [1, 0]}, tags={"attn"},
    source="timm.layers.NonLocalAttn 1.0.31 (Non-local Neural Networks, Wang et al., CVPR 2018)")  # fmt: skip
def _non_local(dims, kind, rd_ratio, use_scale):
    return NonLocalAttn(dims[0], bool(use_scale), rd_ratio)


class SRAttention(nn.Module):
    """timm pvt_v2 Attention: keys and values come from the map reduced by a strided convolution."""

    def __init__(self, d, heads=8, sr_ratio=1, qkv_bias=True):
        super().__init__()
        self.num_heads, self.head_dim = heads, d // heads
        self.q, self.kv = nn.Linear(d, d, bias=qkv_bias), nn.Linear(d, 2 * d, bias=qkv_bias)
        self.proj = nn.Linear(d, d)
        self.sr = nn.Conv2d(d, d, sr_ratio, stride=sr_ratio) if sr_ratio > 1 else None
        self.norm = nn.LayerNorm(d) if sr_ratio > 1 else None

    def forward(self, x, hw):
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.num_heads, -1).permute(0, 2, 1, 3)
        if self.sr is not None:
            x = self.norm(
                self.sr(x.permute(0, 2, 1).reshape(b, c, *hw)).reshape(b, c, -1).permute(0, 2, 1)
            )
        k, v = (
            self.kv(x)
            .reshape(b, -1, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        return self.proj(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c))


class _DWMlp(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d, hidden), nn.Linear(hidden, d)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, 1, 1, groups=hidden)

    def forward(self, x, hw):
        x = self.fc1(x)
        b, _, c = x.shape
        x = self.dwconv(x.transpose(1, 2).reshape(b, c, *hw)).flatten(2).transpose(1, 2)
        return self.fc2(F.gelu(x))


class PVTv2Block(nn.Module):
    """timm pvt_v2 Block on an NCHW map (tokens inside): spatial-reduction attention, then an MLP
    with a 3x3 depthwise convolution; LayerNorm eps 1e-6."""

    def __init__(self, c, heads=2, sr_ratio=2, mlp_ratio=4.0):
        super().__init__()
        if c % heads:
            raise ValueError("pvt_block: heads must divide the channels")
        self.norm1 = nn.LayerNorm(c, eps=1e-6)
        self.attn = SRAttention(c, heads, sr_ratio)
        self.norm2 = nn.LayerNorm(c, eps=1e-6)
        self.mlp = _DWMlp(c, int(c * mlp_ratio))

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        t = t + self.attn(self.norm1(t), (h, w))
        t = t + self.mlp(self.norm2(t), (h, w))
        return t.transpose(1, 2).reshape(b, c, h, w)


@op("pvt_block", "map", space={"heads": [2, 1, 4], "sr_ratio": [2, 1, 4], "mlp_ratio": [4.0, 8.0, 2.0]},
    tags={"attn", "block"}, source="timm.models.pvt_v2 Block 1.0.31 (PVT v2, Wang et al., CVMJ 2022)")  # fmt: skip
def _pvt_block(dims, kind, heads, sr_ratio, mlp_ratio):
    if min(dims[1:]) < sr_ratio:
        raise ValueError(f"pvt_block: a {dims[1]}x{dims[2]} map cannot be reduced by {sr_ratio}")
    return PVTv2Block(dims[0], heads, sr_ratio, mlp_ratio)


class BlurPool2d(nn.Module):
    """timm BlurPool2d: reflect-pad, binomial low-pass filter, stride (anti-aliased down-sampling)."""

    def __init__(self, c, filt_size=3, stride=2):
        super().__init__()
        self.stride, self.c = stride, c
        self.padding = [((stride - 1) + (filt_size - 1)) // 2] * 4
        k = torch.tensor(
            [math.comb(filt_size - 1, i) for i in range(filt_size)], dtype=torch.float32
        )
        k = k / 2 ** (filt_size - 1)
        self.register_buffer(
            "filt", (k[:, None] * k[None, :])[None, None].repeat(c, 1, 1, 1), persistent=False
        )

    def forward(self, x):
        return F.conv2d(
            F.pad(x, self.padding, mode="reflect"), self.filt, stride=self.stride, groups=self.c
        )


@op("blur_pool", "map", space={"filt_size": [3, 5], "stride": [2, 1]}, tags={"down"},
    source="timm.layers.BlurPool2d 1.0.31 (Making Convolutional Networks Shift-Invariant Again, Zhang, ICML 2019)")  # fmt: skip
def _blur_pool(dims, kind, filt_size, stride):
    if min(dims[1:]) <= filt_size // 2:
        raise ValueError("blur_pool: the map is smaller than the reflect padding")
    return BlurPool2d(dims[0], filt_size, stride)


class SimAM(nn.Module):
    """SimAM: parameter-free 3-D attention from the energy of every neuron within its channel."""

    def __init__(self, e_lambda=1e-4):
        super().__init__()
        self.e_lambda = e_lambda

    def forward(self, x):
        n = x.shape[2] * x.shape[3] - 1
        d = (x - x.mean(dim=[2, 3], keepdim=True)).pow(2)
        y = d / (4 * (d.sum(dim=[2, 3], keepdim=True) / n + self.e_lambda)) + 0.5
        return x * torch.sigmoid(y)


@op("simam", "map", space={"e_lambda": [1e-4, 1e-3, 1e-5]}, tags={"attn"},
    source="ZjjConan/SimAM networks/attentions/simam_module.py (Yang et al., ICML 2021)")  # fmt: skip
def _simam(dims, kind, e_lambda):
    if dims[1] * dims[2] < 2:
        raise ValueError("simam needs more than one position")
    return SimAM(e_lambda)


class GeM(nn.Module):
    """Generalised-mean pooling with a learned exponent: (mean x^p)^(1/p) over the positions."""

    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):
        return (
            F.avg_pool2d(x.clamp(min=self.eps).pow(self.p), (x.size(-2), x.size(-1)))
            .pow(1.0 / self.p)
            .flatten(1)
        )


@op("gem", "map", "vec", space={"p": [3.0, 2.0, 4.0]}, tags={"adapt"},
    source="filipradenovic/cnnimageretrieval-pytorch cirtorch/layers/pooling.py GeM (Radenovic et al., TPAMI 2018)")  # fmt: skip
def _gem(dims, kind, p):
    return GeM(p)
