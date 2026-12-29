"""HSI super-resolution, CST line: cross-window spatial attention + spectral attention (v2.10.0, HSI extras).

Source: Tomchenshi/CST (MIT, commit 23974f8a517b), `network/CST.py` (Cstage, CSMA, CSE, FeedForward,
BSConvU), `network/csa.py` (CSA, Attention_regular, DynamicPosBias) and `common.py` (CALayer,
ResAttentionBlock); Chen et al., "Cross-Scope Spatial-Spectral Transformer for Hyperspectral Image
Super-Resolution" (CST, arXiv:2311.17340). Rewritten in plain PyTorch for the zoo; the whole network
(shallow conv, upsampler, `lms` skip) is not ported: the block is meant to run inside the HSI-SR families.

- cst_block: CSMA = pre-norm, cross-window spatial attention (CSA: two rectangular-window attentions,
  h x w and w x h windows, on the two channel halves, with a window-pooled query, dynamic relative
  position bias, optional shifted windows with the Swin mask, and a depthwise-conv locality term), then
  CSE (spectral attention on channels with a strided depthwise-separable q/k), residual, then a
  gated depthwise-separable feed-forward with its own pre-norm.
- cst_stage: Cstage = `depth` CSMA blocks (shifted windows on every second one), a 1x1 conv, plus a
  parallel channel-attention residual block, and the stage residual.

Deviations from the original, on purpose:
- the pooled query is tiled per sample (`repeat_interleave`); the original's `q.repeat(...)` pairs
  window j with sample j mod B, so for a batch larger than 1 the windows of a sample use another
  sample's query; identical for a batch of 1 (what `scripts/verify_cst.py` compares);
- the Swin attention mask is built for the actual input size at call time (the original builds one for
  a fixed 32 x 32 and rebuilds it for other sizes);
- stochastic depth is not ported (drop_path 0).
Windows must tile the map: height and width divisible by both window sides.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .core import op
from .numeric import normalize

SRC = "Tomchenshi/CST 23974f8 network"


class BSConvU(nn.Module):
    """CST BSConvU: pointwise (no bias) then depthwise."""

    def __init__(self, c_in, c_out, k=3, stride=1, padding=1, bias=True):
        super().__init__()
        self.pw = nn.Conv2d(c_in, c_out, 1, bias=False)
        self.dw = nn.Conv2d(c_out, c_out, k, stride, padding, groups=c_out, bias=bias)

    def forward(self, x):
        return self.dw(self.pw(x))


class DynamicPosBias(nn.Module):
    """csa.DynamicPosBias (CrossFormer), residual=False: 2 -> pos_dim -> ... -> heads."""

    def __init__(self, dim, heads):
        super().__init__()
        p = dim // 4
        self.pos_proj = nn.Linear(2, p)
        self.pos1 = nn.Sequential(nn.LayerNorm(p), nn.ReLU(inplace=True), nn.Linear(p, p))
        self.pos2 = nn.Sequential(nn.LayerNorm(p), nn.ReLU(inplace=True), nn.Linear(p, p))
        self.pos3 = nn.Sequential(nn.LayerNorm(p), nn.ReLU(inplace=True), nn.Linear(p, heads))

    def forward(self, biases):
        return self.pos3(self.pos2(self.pos1(self.pos_proj(biases))))


def img2windows(img, hs, ws):
    b, c, h, w = img.shape
    img = img.view(b, c, h // hs, hs, w // ws, ws)
    return img.permute(0, 2, 4, 3, 5, 1).contiguous().reshape(-1, hs * ws, c)


def windows2img(win, hs, ws, h, w):
    b = int(win.shape[0] / (h * w / hs / ws))
    img = win.view(b, h // hs, w // ws, hs, ws, -1)
    return img.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, w, -1)


class RwinAttention(nn.Module):
    """csa.Attention_regular: one rectangular-window attention with a window-pooled query."""

    def __init__(self, dim, idx, split, heads):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.hs, self.ws = (split[0], split[1]) if idx == 0 else (split[1], split[0])
        self.scale = (
            dim // heads
        ) ** -0.5  # the original divides the full width by the per-pair heads
        self.pos = DynamicPosBias(dim // 4, heads)
        ph, pw = torch.arange(1 - self.hs, self.hs), torch.arange(1 - self.ws, self.ws)
        self.register_buffer(
            "rpe_biases", torch.stack(torch.meshgrid(ph, pw, indexing="ij")).flatten(1).T.float()
        )
        coords = torch.stack(
            torch.meshgrid(torch.arange(self.hs), torch.arange(self.ws), indexing="ij")
        ).flatten(1)
        rel = (coords[:, :, None] - coords[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += self.hs - 1
        rel[:, :, 1] += self.ws - 1
        rel[:, :, 0] *= 2 * self.ws - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.pool = nn.AdaptiveAvgPool2d((self.hs, self.ws))
        self.pool2 = nn.AdaptiveMaxPool2d((self.hs, self.ws))

    def im2win(self, x, h, w):
        b, c = x.shape[0], x.shape[2]
        x = img2windows(x.transpose(-2, -1).contiguous().view(b, c, h, w), self.hs, self.ws)
        return (
            x.reshape(-1, self.hs * self.ws, self.heads, c // self.heads)
            .permute(0, 2, 1, 3)
            .contiguous()
        )

    def forward(self, qkv, h, w, mask=None):
        q, k, v = qkv[0], qkv[1], qkv[2]  # (B, L, C)
        b, _, c = q.shape
        qi = q.transpose(-2, -1).view(b, c, h, w)
        q = torch.cat([self.pool(qi[:, : c // 2]), self.pool2(qi[:, c // 2 :])], dim=1)
        q = q.reshape(b, self.heads, c // self.heads, self.hs, self.ws).flatten(3).transpose(-2, -1)
        q = q.repeat_interleave(
            h * w // (self.hs * self.ws), dim=0
        )  # per-sample tiling (see the docstring)
        k, v = self.im2win(k, h, w), self.im2win(v, h, w)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        pos = self.pos(self.rpe_biases)
        bias = pos[self.relative_position_index.view(-1)].view(
            self.hs * self.ws, self.hs * self.ws, -1
        )
        attn = attn + bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            n = attn.shape[3]
            attn = (
                attn.view(b, mask.shape[0], self.heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            ).view(-1, self.heads, n, n)
        x = attn.softmax(-1) @ v
        x = x.transpose(1, 2).reshape(-1, self.hs * self.ws, c)
        return windows2img(x, self.hs, self.ws, h, w)


def shift_masks(h, w, split, shift):
    """csa.CSA.calculate_mask: the Swin masks of the two window shapes."""
    s0, s1 = split
    t0, t1 = shift
    out = []
    for hs, ws, hsl, wsl in (
        (s0, s1, (s0, t0), (s1, t1)),
        (s1, s0, (s1, t1), (s0, t0)),
    ):
        img = torch.zeros(1, h, w, 1)
        cnt = 0
        for sh in (slice(0, -hsl[0]), slice(-hsl[0], -hsl[1]), slice(-hsl[1], None)):
            for sw in (slice(0, -wsl[0]), slice(-wsl[0], -wsl[1]), slice(-wsl[1], None)):
                img[:, sh, sw, :] = cnt
                cnt += 1
        # the original views the mask with the (s0, s1) window for both shapes
        img = (
            img.view(1, h // hs, hs, w // ws, ws, 1)
            .permute(0, 1, 3, 2, 4, 5)
            .contiguous()
            .view(-1, s0, s1, 1)
        )
        win = img.view(-1, s0 * s1)
        m = win.unsqueeze(1) - win.unsqueeze(2)
        out.append(m.masked_fill(m != 0, -100.0).masked_fill(m == 0, 0.0))
    return out


class CSA(nn.Module):
    """csa.CSA: cross-window attention (H-window on the first half of the channels, W-window on the
    second), locality complement (depthwise conv of v), projection, residual."""

    def __init__(self, dim, heads, split, shift):
        super().__init__()
        self.dim, self.split, self.shift = dim, tuple(split), tuple(shift)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.attns = nn.ModuleList(RwinAttention(dim, i, split, heads // 2) for i in range(2))
        self.get_v = nn.Conv2d(dim, dim, 3, 1, 1, groups=dim)

    def forward(self, x, size):
        h, w = size
        b, n, c = x.shape
        qkv = self.qkv(x).reshape(b, -1, 3, c).permute(2, 0, 1, 3)  # 3, B, L, C
        v = qkv[2].transpose(-2, -1).contiguous().view(b, c, h, w)
        s0, s1 = self.shift
        if s0 > 0 or s1 > 0:
            qkv = qkv.view(3, b, h, w, c)
            qkv0 = torch.roll(qkv[..., : c // 2], (-s0, -s1), (2, 3)).reshape(3, b, n, c // 2)
            qkv1 = torch.roll(qkv[..., c // 2 :], (-s1, -s0), (2, 3)).reshape(3, b, n, c // 2)
            m0, m1 = (m.to(x.device) for m in shift_masks(h, w, self.split, self.shift))
            x1 = torch.roll(self.attns[0](qkv0, h, w, m0), (s0, s1), (1, 2)).reshape(b, n, c // 2)
            x2 = torch.roll(self.attns[1](qkv1, h, w, m1), (s1, s0), (1, 2)).reshape(b, n, c // 2)
        else:
            x1 = self.attns[0](qkv[..., : c // 2], h, w).reshape(b, n, c // 2)
            x2 = self.attns[1](qkv[..., c // 2 :], h, w).reshape(b, n, c // 2)
        att = torch.cat([x1, x2], dim=2) + self.get_v(v).permute(0, 2, 3, 1).reshape(b, n, c)
        return x + self.proj(att)


class CSE(nn.Module):
    """CST.CSE: global spectral attention on k = dim / 2 channels, q and k from a strided BSConvU."""

    def __init__(self, dim, heads, k=0.5, sr_ratio=2):
        super().__init__()
        self.heads, self.k = heads, int(k * dim)
        self.temperature = nn.Parameter(torch.ones(heads, 1, 1))
        self.v = nn.Conv2d(dim, self.k, 1, bias=False)
        self.qk = BSConvU(dim, 2 * self.k, sr_ratio, sr_ratio, 0, bias=True)
        self.project_out = nn.Conv2d(self.k, dim, 1, bias=False)
        self.norm = nn.LayerNorm(dim)  # declared by the original, unused in its forward
        self.norm.requires_grad_(False)

    def forward(self, x):
        b, h, w = x.shape[0], x.shape[2], x.shape[3]
        q, k = self.qk(x).chunk(2, dim=1)
        v = self.v(x)
        q, k, v = (t.reshape(b, self.heads, self.k // self.heads, -1) for t in (q, k, v))
        q, k = normalize(q), normalize(k)
        attn = ((q @ k.transpose(-2, -1)) * self.temperature).softmax(-1)
        out = (attn @ v).reshape(b, self.k, h, w)
        return self.project_out(out)


class FeedForward(nn.Module):
    """CST.FeedForward: BSConvU to 2 x hidden, GELU gate, 1x1 out (expansion 2.66, no bias)."""

    def __init__(self, dim, factor=2.66):
        super().__init__()
        hidden = int(dim * factor)
        self.bsconv = BSConvU(dim, hidden * 2, 3, 1, 1, bias=False)
        self.project_out = nn.Conv2d(hidden, dim, 1, bias=False)

    def forward(self, x):
        a, g = self.bsconv(x).chunk(2, dim=1)
        return self.project_out(F.gelu(a) * g)


class CSMA(nn.Module):
    """CST.CSMA: cross-window attention, spectral attention, feed-forward (maps in and out)."""

    def __init__(self, dim, heads, split, shift):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ffn = FeedForward(dim)
        self.attns = CSA(dim, heads, split, shift)
        self.spectral_attn = CSE(dim, heads)

    def forward(self, x):
        b, c, h, w = x.shape
        t = x.flatten(2).transpose(1, 2)
        y = self.attns(self.norm1(t), (h, w))
        y = self.spectral_attn(y.transpose(1, 2).view(b, c, h, w)).flatten(2).transpose(1, 2)
        t = t + y
        f = self.ffn(self.norm2(t).transpose(1, 2).view(b, c, h, w)).flatten(2).transpose(1, 2)
        return (t + f).transpose(1, 2).view(b, c, h, w)


class CALayer(nn.Module):
    """common.CALayer: squeeze-excitation channel attention (reduction 16)."""

    def __init__(self, c, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(c, c // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(c // reduction, c, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.conv_du(self.avg_pool(x))


class ResAttentionBlock(nn.Module):
    """common.ResAttentionBlock with kernel 1, res_scale 0.1: conv, ReLU, conv, CALayer, scaled residual."""

    def __init__(self, c, res_scale=0.1):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 1), nn.ReLU(True), nn.Conv2d(c, c, 1), CALayer(c, 16)
        )
        self.res_scale = res_scale

    def forward(self, x):
        return self.body(x).mul(self.res_scale) + x


class Cstage(nn.Module):
    """CST.Cstage: depth CSMA blocks (shifted windows on the odd ones) + channel-attention branch."""

    def __init__(self, dim, heads, depth, split):
        super().__init__()
        self.layers1 = nn.ModuleList(
            CSMA(dim, heads, split, (0, 0) if i % 2 == 0 else (split[0] // 2, split[1] // 2))
            for i in range(depth)
        )
        self.layers2 = ResAttentionBlock(dim)
        self.conv = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        x1 = x
        for layer in self.layers1:
            x1 = layer(x1)
        return x + self.conv(x1) + self.layers2(x)


def _check(dims, heads, win_h, win_w):
    c, h, w = dims
    if c % 16 or heads < 2 or heads % 2 or (c // 2) % heads:
        raise ValueError(
            f"cst: width {c} must be a multiple of 16 and half of it divisible by the even heads {heads}"
        )
    if win_h < 1 or win_w < 1:
        raise ValueError("cst: windows must be at least 1")
    for side in (win_h, win_w):
        if h % side or w % side:
            raise ValueError(f"cst: the {h} x {w} map is not tiled by windows of side {side}")


@op("cst_block", "map", space={"heads": [4, 2, 6], "win_h": [2, 4], "win_w": [16, 8], "shift": [0, 1]},
    tags={"block"}, source=f"{SRC}/CST.py CSMA + csa.py CSA (Chen et al., arXiv:2311.17340)")  # fmt: skip
def _cst_block(dims, kind, heads, win_h, win_w, shift):
    """CST block: cross-window spatial attention + spectral attention + gated feed-forward."""
    _check(dims, int(heads), int(win_h), int(win_w))
    sh = (int(win_h) // 2, int(win_w) // 2) if shift else (0, 0)
    return CSMA(dims[0], int(heads), (int(win_h), int(win_w)), sh)


@op("cst_stage", "map", space={"heads": [4, 2, 6], "depth": [2, 4, 6], "win_h": [2, 4], "win_w": [16, 8]},
    tags={"block"}, source=f"{SRC}/CST.py Cstage (Chen et al., arXiv:2311.17340)")  # fmt: skip
def _cst_stage(dims, kind, heads, depth, win_h, win_w):
    """CST stage: depth CSMA blocks (shifted on every second one), 1x1 conv, channel-attention branch, residual."""
    _check(dims, int(heads), int(win_h), int(win_w))
    if int(depth) < 1:
        raise ValueError("cst_stage needs depth >= 1")
    return Cstage(dims[0], int(heads), int(depth), (int(win_h), int(win_w)))
