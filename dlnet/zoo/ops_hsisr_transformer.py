"""HSI super-resolution, transformer line (v2.6.0): window attention and spectral-wise attention.

Both blocks keep the shape of their input (kind `map`: features, H, W), so they sit inside the
`srN` trunk like `edsr_block` (tag `sr`: not in the random grammar of the other domains).

- swinir_rstb, module axis: aggregation by shifted-window attention. Residual Swin Transformer
  Block of SwinIR (Liang et al., ICCVW 2021): `depth` Swin blocks (window attention with a relative
  position bias, a cyclic shift on every second block, an MLP), a 3x3 convolution, and a residual
  connection. Ported from JingyunLiang/SwinIR models/network_swinir.py (Apache-2.0); state_dict keys
  equal the original's `RSTB` (`residual_group.blocks.i.*`, `conv.*`) except the `attn_mask` buffer,
  which is computed from the size at each call. No dropout and no stochastic depth. The original
  pads the image to a multiple of the window outside the network; here the block pads (reflect,
  replicate when the map is smaller than the pad) and crops, which changes nothing at sizes that
  are already multiples.
- spectral_msab, module axis: aggregation across channels (bands). Multi-stage Spectral-wise
  Attention Block of MST++ (Cai et al., CVPRW 2022): `blocks` x (spectral-wise multi-head
  self-attention, then LayerNorm + feed-forward), each with a residual. The attention matrix is
  (channels per head) x (channels per head), so its cost is linear in the number of pixels. Ported
  from caiyuanhao1998/MST-plus-plus predict_code/architecture/MST_Plus_Plus.py `MSAB` (MIT);
  state_dict keys equal the original's.

Cross-checked numerically with `scripts/verify_hsisr.py` (THIRD_PARTY.md, "v2.6.0").
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .core import op
from .numeric import normalize

SR = {"sr"}


# ------------------------------------------------------------------------------ SwinIR RSTB


def _window_partition(x, w):
    """(B, H, W, C) -> (B * H/w * W/w, w, w, C)."""
    b, h, wd, c = x.shape
    x = x.view(b, h // w, w, wd // w, w, c)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(-1, w, w, c)


def _window_reverse(windows, w, h, wd):
    """(B * H/w * W/w, w, w, C) -> (B, H, W, C)."""
    b = int(windows.shape[0] / (h * wd / w / w))
    x = windows.view(b, h // w, wd // w, w, w, -1)
    return x.permute(0, 1, 3, 2, 4, 5).contiguous().view(b, h, wd, -1)


class _Mlp(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class _WindowAttention(nn.Module):
    """W-MSA with a learned relative position bias; the mask (0 / -100) selects shifted windows."""

    def __init__(self, dim, window, heads):
        super().__init__()
        self.window, self.num_heads = window, heads
        self.scale = (dim // heads) ** -0.5
        self.relative_position_bias_table = nn.Parameter(torch.zeros((2 * window - 1) ** 2, heads))
        coords = torch.stack(
            torch.meshgrid(torch.arange(window), torch.arange(window), indexing="ij")
        )
        flat = torch.flatten(coords, 1)
        rel = (flat[:, :, None] - flat[:, None, :]).permute(1, 2, 0).contiguous()
        rel[:, :, 0] += window - 1
        rel[:, :, 1] += window - 1
        rel[:, :, 0] *= 2 * window - 1
        self.register_buffer("relative_position_index", rel.sum(-1))
        self.qkv, self.proj = nn.Linear(dim, dim * 3), nn.Linear(dim, dim)
        nn.init.trunc_normal_(self.relative_position_bias_table, std=0.02)

    def forward(self, x, mask=None):
        b_, n, c = x.shape
        qkv = (
            self.qkv(x)
            .reshape(b_, n, 3, self.num_heads, c // self.num_heads)
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0] * self.scale, qkv[1], qkv[2]
        attn = q @ k.transpose(-2, -1)
        bias = self.relative_position_bias_table[self.relative_position_index.view(-1)]
        attn = attn + bias.view(n, n, -1).permute(2, 0, 1).contiguous().unsqueeze(0)
        if mask is not None:
            nw = mask.shape[0]
            attn = attn.view(b_ // nw, nw, self.num_heads, n, n) + mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, self.num_heads, n, n)
        x = (attn.softmax(-1) @ v).transpose(1, 2).reshape(b_, n, c)
        return self.proj(x)


class _SwinBlock(nn.Module):
    def __init__(self, dim, heads, window, shift, mlp_ratio):
        super().__init__()
        self.window, self.shift_size = window, shift
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = _WindowAttention(dim, window, heads)
        self.mlp = _Mlp(dim, int(dim * mlp_ratio))

    def _mask(self, h, w, device):
        """SW-MSA mask: tokens of different regions of the shifted map must not attend to each other."""
        ws, ss = self.window, self.shift_size
        img = torch.zeros((1, h, w, 1), device=device)
        cuts = (slice(0, -ws), slice(-ws, -ss), slice(-ss, None))
        for cnt, (hs, wsl) in enumerate((a, b) for a in cuts for b in cuts):
            img[:, hs, wsl, :] = cnt
        win = _window_partition(img, ws).view(-1, ws * ws)
        diff = win.unsqueeze(1) - win.unsqueeze(2)
        return diff.masked_fill(diff != 0, -100.0).masked_fill(diff == 0, 0.0)

    def forward(self, x, size):
        h, w = size
        b, _, c = x.shape
        shortcut = x
        x = self.norm1(x).view(b, h, w, c)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))
        windows = _window_partition(x, self.window).view(-1, self.window * self.window, c)
        mask = self._mask(h, w, x.device) if self.shift_size > 0 else None
        windows = self.attn(windows, mask=mask).view(-1, self.window, self.window, c)
        x = _window_reverse(windows, self.window, h, w)
        if self.shift_size > 0:
            x = torch.roll(x, shifts=(self.shift_size, self.shift_size), dims=(1, 2))
        x = shortcut + x.view(b, h * w, c)
        return x + self.mlp(self.norm2(x))


class _SwinLayer(nn.Module):
    """SwinIR BasicLayer: `depth` blocks, a cyclic shift of window // 2 on every second one."""

    def __init__(self, dim, depth, heads, window, shift, mlp_ratio):
        super().__init__()
        self.blocks = nn.ModuleList(
            _SwinBlock(dim, heads, window, shift if i % 2 else 0, mlp_ratio) for i in range(depth)
        )

    def forward(self, x, size):
        for blk in self.blocks:
            x = blk(x, size)
        return x


class RSTB(nn.Module):
    """SwinIR Residual Swin Transformer Block on a (B, C, H, W) map."""

    def __init__(
        self, dim, depth, heads, window, mlp_ratio, resi_connection="1conv", min_side=None
    ):
        super().__init__()
        shift = window // 2
        if (
            min_side is not None and min_side <= window
        ):  # a window larger than the map: no partition
            window, shift = min_side, 0
        self.window = window
        self.residual_group = _SwinLayer(dim, depth, heads, window, shift, mlp_ratio)
        if resi_connection == "1conv":
            self.conv = nn.Conv2d(dim, dim, 3, 1, 1)
        else:  # "3conv": the lighter convolutional residual path of SwinIR (classical SR)
            self.conv = nn.Sequential(
                nn.Conv2d(dim, dim // 4, 3, 1, 1), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(dim // 4, dim // 4, 1, 1, 0), nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(dim // 4, dim, 3, 1, 1),
            )  # fmt: skip

    @staticmethod
    def _pad(x, h, w, ws):
        ph, pw = (ws - h % ws) % ws, (ws - w % ws) % ws
        if not ph and not pw:
            return x
        mode = "reflect" if ph < h and pw < w else "replicate"
        return F.pad(x, (0, pw, 0, ph), mode=mode)

    def forward(self, x):
        b, c, h, w = x.shape
        xp = self._pad(x, h, w, self.window)
        hp, wp = xp.shape[-2:]
        tokens = xp.flatten(2).transpose(1, 2)
        y = self.residual_group(tokens, (hp, wp))
        y = y.transpose(1, 2).reshape(b, c, hp, wp)[:, :, :h, :w]
        return self.conv(y) + x


@op("swinir_rstb", "map",
    space={"depth": [2, 4, 1], "heads": [2, 4, 1], "window": [8, 4, 2], "mlp_ratio": [2.0, 4.0],
           "resi_connection": ["1conv", "3conv"]},
    tags=SR, source="JingyunLiang/SwinIR models/network_swinir.py RSTB (Liang et al., ICCVW 2021)")  # fmt: skip
def _swinir_rstb(dims, kind, depth, heads, window, mlp_ratio, resi_connection):
    """Residual Swin Transformer Block: windowed attention with a relative position bias, shifted
    on every second block, then a convolution and a residual. Cost: attention is quadratic in the
    window (window^2 tokens), linear in the number of pixels; the cost model counts the matmuls."""
    c = dims[0]
    if c % int(heads):
        raise ValueError(f"swinir_rstb: {c} channels are not divisible by {heads} heads")
    if int(depth) < 1 or int(window) < 2:
        raise ValueError("swinir_rstb needs depth >= 1 and window >= 2")
    if resi_connection == "3conv" and c < 4:
        raise ValueError("swinir_rstb: the 3conv residual path needs at least 4 channels")
    return RSTB(c, int(depth), int(heads), int(window), float(mlp_ratio), resi_connection,
                min_side=min(dims[1:]))  # fmt: skip


# ----------------------------------------------------------------------------- MST++ MSAB


class _PreNorm(nn.Module):
    def __init__(self, dim, fn):
        super().__init__()
        self.fn, self.norm = fn, nn.LayerNorm(dim)

    def forward(self, x):
        return self.fn(self.norm(x))


class _FeedForward(nn.Module):
    """1x1 conv, GELU, depthwise 3x3, GELU, 1x1 conv, on a (B, H, W, C) tensor."""

    def __init__(self, dim, mult=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(dim, dim * mult, 1, 1, bias=False), nn.GELU(),
            nn.Conv2d(dim * mult, dim * mult, 3, 1, 1, bias=False, groups=dim * mult), nn.GELU(),
            nn.Conv2d(dim * mult, dim, 1, 1, bias=False),
        )  # fmt: skip

    def forward(self, x):
        return self.net(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)


class _SpectralMSA(nn.Module):
    """MS_MSA: attention between the channels of each head (A = softmax(rescale * K^T Q) on
    L2-normalised rows), plus a depthwise-conv positional branch computed from V."""

    def __init__(self, dim, dim_head, heads):
        super().__init__()
        self.num_heads, self.dim_head = heads, dim_head
        self.to_q = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_k = nn.Linear(dim, dim_head * heads, bias=False)
        self.to_v = nn.Linear(dim, dim_head * heads, bias=False)
        self.rescale = nn.Parameter(torch.ones(heads, 1, 1))
        self.proj = nn.Linear(dim_head * heads, dim, bias=True)
        self.pos_emb = nn.Sequential(
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim), nn.GELU(),
            nn.Conv2d(dim, dim, 3, 1, 1, bias=False, groups=dim),
        )  # fmt: skip

    def forward(self, x_in):
        b, h, w, c = x_in.shape
        x = x_in.reshape(b, h * w, c)
        q_inp, k_inp, v_inp = self.to_q(x), self.to_k(x), self.to_v(x)

        def heads(t):  # (b, n, heads * d) -> (b, heads, d, n)
            return t.reshape(b, h * w, self.num_heads, self.dim_head).permute(0, 2, 3, 1)

        q, k, v = heads(q_inp), heads(k_inp), heads(v_inp)
        q, k = normalize(q), normalize(k)
        attn = (k @ q.transpose(-2, -1)) * self.rescale
        x = (attn.softmax(dim=-1) @ v).permute(0, 3, 1, 2).reshape(b, h * w, -1)
        out_c = self.proj(x).view(b, h, w, c)
        out_p = self.pos_emb(v_inp.reshape(b, h, w, c).permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return out_c + out_p


class MSAB(nn.Module):
    """MST++ MSAB on a (B, C, H, W) map: `num_blocks` x (spectral attention, feed-forward), residual."""

    def __init__(self, dim, dim_head, heads, num_blocks):
        super().__init__()
        self.blocks = nn.ModuleList(
            nn.ModuleList([_SpectralMSA(dim, dim_head, heads), _PreNorm(dim, _FeedForward(dim))])
            for _ in range(num_blocks)
        )

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        for attn, ff in self.blocks:
            x = attn(x) + x
            x = ff(x) + x
        return x.permute(0, 3, 1, 2)


@op("spectral_msab", "map", space={"heads": [1, 2, 4], "blocks": [1, 2, 3]}, tags=SR,
    source="caiyuanhao1998/MST-plus-plus predict_code/architecture/MST_Plus_Plus.py MSAB (Cai et al., CVPRW 2022)")  # fmt: skip
def _spectral_msab(dims, kind, heads, blocks):
    """Spectral-wise attention block: the channels (bands) are the tokens of attention, so cost is
    linear in H * W. `heads` splits the channels into groups of C / heads."""
    c = dims[0]
    if c % int(heads) or int(blocks) < 1:
        raise ValueError(f"spectral_msab: {c} channels, {heads} heads, {blocks} blocks")
    return MSAB(c, c // int(heads), int(heads), int(blocks))
