"""Diffusion blocks for conditional denoising networks (v2.13.0): time embedding, adaLN-Zero, DiT
block, DDPM / SR3 residual block and U-Net.

A diffusion network needs the noise level next to the image, and the zoo's ops take one tensor. The
level travels inside the tensor, as the fusion line carries its MSI: the network input is
`[y_t | upsampled condition | gamma]` (2 x bands + 1 channels, `dlnet/diffusion.py pack`), and after
`diff_time_embed` every op sees the packed state `[features (C) | embedding (E channels, constant
over the grid)]`. An op reads the embedding as `x[:, C:, 0, 0]`, transforms the C feature channels
and writes the embedding back unchanged, so the ops compose by the ordinary grammar and the
network stays a plain `nn.Module` with one input (checkpoints, export, cost model, standalone
`model.py` need nothing special). The condition of SR3 (the bicubic-upsampled low-resolution cube)
is concatenated with the noisy target at the input; the embedding also receives a global descriptor
of it (the spectral mean), the way DiT adds its label embedding to the timestep embedding.

Module axes: noise-level conditioning (`diff_time_embed`, `diff_adaln_zero`), transformer block with
adaptive layer norm (`dit_block`, `dit_patchify`, `dit_final`), convolutional residual block with a
time projection (`diff_resblock`), encoder-decoder with skip connections (`diff_unet`).

Sources and what was checked (THIRD_PARTY.md, "v2.13.0: diffusion blocks"):
  - sinusoidal embedding: `get_timestep_embedding` of hojonathanho/diffusion (no licence file:
    read, written from the paper's description): [sin, cos] halves, frequencies
    exp(-i log(10000) / (half - 1)).
  - residual block, attention block, up- and down-sampling: `diffusion_tf/models/unet.py` of the
    same repository (read, not copied), DDPM appendix B; SR3 (arXiv:2104.07636 sec. 2.4) rescales
    the skip connections by 1/sqrt(2), done here; the BigGAN residual blocks of SR3 are not.
  - DiT block, adaLN-Zero, final layer, 2-D sine-cosine positional embedding: DiT paper
    (arXiv:2212.09748 sec. 3.2). The DiT repository is CC-BY-NC, so its code is not copied; the
    weight names (`norm1`, `attn.qkv`, `attn.proj`, `mlp.fc1`, `adaLN_modulation.1`) follow it so
    that `scripts/verify_diffusion.py` can load the same weights into both.
Cost model: attention (scaled dot product) and the group norms are not counted as FLOPs.
"""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .core import op

DIFF = {"diffusion"}
GAMMA_SCALE = 1000.0  # gamma in (0, 1) is embedded as 1000 gamma, the range DDPM's t has (T = 1000)


def _zero(t: Any) -> None:
    nn.init.zeros_(t)


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Transformer sinusoidal embedding of a (B,) tensor, DDPM's `get_timestep_embedding`:
    [sin(t f_i), cos(t f_i)] with f_i = exp(-i log(10000) / (dim/2 - 1)); `dim` even."""
    half = dim // 2
    f = torch.exp(
        torch.arange(half, dtype=torch.float32, device=t.device)
        * -(math.log(10000.0) / max(half - 1, 1))
    )
    a = t.float()[:, None] * f[None, :]
    return torch.cat([a.sin(), a.cos()], dim=1)


def _groups(c: int, want: int) -> int:
    """GroupNorm groups: the largest divisor of c that is at most `want` and leaves at least two
    channels per group. With one channel per group the norm is an instance norm, which removes
    exactly the per-channel offset the time embedding adds (the conditioning would do nothing)."""
    return max(g for g in range(1, max(min(int(want), c // 2), 1) + 1) if c % g == 0)


def _state(dims, emb: int, who: str) -> int:
    """Feature channels C of a packed state (C + emb channels)."""
    c = dims[0] - int(emb)
    if int(emb) < 2 or int(emb) % 2 or c < 1:
        raise ValueError(f"{who}: needs an even emb >= 2 and more than emb channels, got "
                         f"{dims[0]} channels with emb={emb}")  # fmt: skip
    return c


def _split(x: torch.Tensor, emb: int):
    """(features, embedding vector) of a packed state; the embedding is constant over the grid."""
    c = x.shape[1] - emb
    return x[:, :c], x[:, c:, 0, 0]


def _join(h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
    return torch.cat([h, e[:, :, None, None].expand(-1, -1, *h.shape[-2:])], dim=1)


# ------------------------------------------------------------------------- time embedding


class TimeEmbed(nn.Module):
    """[y_t | condition | gamma] -> [3x3 conv of (y_t, condition) | embedding of gamma (+ condition)]."""

    def __init__(self, in_ch: int, width: int, emb: int, cond: bool):
        super().__init__()
        b = (in_ch - 1) // 2
        self.emb, self.cond_bands = emb, b
        self.stem = nn.Conv2d(2 * b, width, 3, padding=1)
        self.t_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.c_proj = nn.Linear(b, emb) if cond else None

    def forward(self, x):
        b = self.cond_bands
        e = self.t_mlp(sinusoidal(x[:, -1, 0, 0] * GAMMA_SCALE, self.emb).to(x.dtype))
        if self.c_proj is not None:  # the spectral mean of the upsampled low-resolution cube
            e = e + self.c_proj(x[:, b : 2 * b].mean(dim=(2, 3)))
        return _join(self.stem(x[:, : 2 * b]), e)


@op("diff_time_embed", "map", space={"width": [32, 64], "emb": [64, 128], "cond": [1, 0]}, tags=DIFF,
    source="DDPM (Ho et al. 2020, arXiv:2006.11239) sinusoidal time embedding + MLP, SR3 (arXiv:2104.07636) noise-level conditioning; hojonathanho/diffusion get_timestep_embedding read, written from the paper")  # fmt: skip
def _time_embed(dims, kind, width, emb, cond):
    """Sinusoidal embedding of the noise level gamma (DDPM / SR3), an MLP, and the input stem.

    Input `[y_t | condition | gamma]` (2 b + 1 channels); output the packed state `[width
    features | emb embedding]`. With `cond` the embedding also gets a projection of the spectral
    mean of the condition (DiT adds its class embedding to the timestep embedding the same way)."""
    if dims[0] < 3 or dims[0] % 2 == 0:
        raise ValueError(f"diff_time_embed: input is [y_t | condition | gamma], an odd number of channels >= 3, got {dims[0]}")  # fmt: skip
    if int(emb) < 4 or int(emb) % 2:
        raise ValueError(f"diff_time_embed: emb must be even and >= 4, got {emb}")
    return TimeEmbed(dims[0], int(width), int(emb), bool(cond))


# ----------------------------------------------------------------------------- DDPM blocks


class ResCore(nn.Module):
    """DDPM `resnet_block` on features and an embedding vector: GN-SiLU-conv, + Linear(SiLU(e)),
    GN-SiLU-dropout-conv (zero start), 1x1 shortcut when the width changes."""

    def __init__(self, c_in: int, c_out: int, emb: int, groups: int, dropout: float):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(c_in, groups), c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.temb = nn.Linear(emb, c_out)
        self.norm2 = nn.GroupNorm(_groups(c_out, groups), c_out)
        self.drop = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        _zero(self.conv2.weight)
        _zero(self.conv2.bias)
        self.skip = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

    def forward(self, h, e):
        y = self.conv1(F.silu(self.norm1(h)))
        y = y + self.temb(F.silu(e))[:, :, None, None]
        y = self.conv2(self.drop(F.silu(self.norm2(y))))
        return self.skip(h) + y


class AttnCore(nn.Module):
    """DDPM `attn_block`: single-head self-attention over the grid, zero-start output projection."""

    def __init__(self, c: int, groups: int):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(c, groups), c)
        self.qkv = nn.Conv2d(c, 3 * c, 1)
        self.proj = nn.Conv2d(c, c, 1)
        _zero(self.proj.weight)
        _zero(self.proj.bias)

    def forward(self, h):
        b, c, hh, ww = h.shape
        q, k, v = self.qkv(self.norm(h)).reshape(b, 3, c, hh * ww).transpose(2, 3).unbind(1)
        o = F.scaled_dot_product_attention(q[:, None], k[:, None], v[:, None])[:, 0]
        return h + self.proj(o.transpose(1, 2).reshape(b, c, hh, ww))


class DiffRes(nn.Module):
    def __init__(self, c: int, emb: int, groups: int, dropout: float):
        super().__init__()
        self.emb, self.core = emb, ResCore(c, c, emb, groups, dropout)

    def forward(self, x):
        h, e = _split(x, self.emb)
        return _join(self.core(h, e), e)


@op("diff_resblock", "map", space={"emb": [64, 128], "groups": [8, 16], "dropout": [0.0, 0.1]}, tags=DIFF,
    source="DDPM (Ho et al. 2020, arXiv:2006.11239) appendix B residual block; hojonathanho/diffusion unet.py resnet_block read, written from the paper")  # fmt: skip
def _diff_resblock(dims, kind, emb, groups, dropout):
    """DDPM / SR3 conditional residual block: time embedding projected into the feature map."""
    c = _state(dims, emb, "diff_resblock")
    if not 0.0 <= float(dropout) < 1.0:
        raise ValueError("diff_resblock: dropout must be in [0, 1)")
    return DiffRes(c, int(emb), int(groups), float(dropout))


class UNet(nn.Module):
    """DDPM / SR3 U-Net on a packed state: `blocks` residual blocks per level (widths C, 2C, 4C,
    ...), strided-convolution down-sampling, a middle with attention, nearest-neighbour up-sampling
    with a convolution, skips concatenated after a 1/sqrt(2) rescale (SR3 sec. 2.4)."""

    def __init__(self, c: int, emb: int, levels: int, blocks: int, groups: int, attn: bool):
        super().__init__()
        self.emb = emb
        widths = [c * 2 ** min(i, 2) for i in range(levels)]
        self.down = nn.ModuleList()
        self.res_down = nn.ModuleList()
        cur, skips = c, [c]  # the stem features are the first skip, as in DDPM
        for i, w in enumerate(widths):
            for _ in range(blocks):
                self.res_down.append(ResCore(cur, w, emb, groups, 0.0))
                cur = w
                skips.append(cur)
            if i < levels - 1:
                self.down.append(nn.Conv2d(cur, cur, 3, stride=2, padding=1))
                skips.append(cur)
        self.mid1 = ResCore(cur, cur, emb, groups, 0.0)
        self.attn = AttnCore(cur, groups) if attn else None
        self.mid2 = ResCore(cur, cur, emb, groups, 0.0)
        self.res_up = nn.ModuleList()
        self.up = nn.ModuleList()
        for i in reversed(range(levels)):
            for _ in range(blocks + 1):  # one more than down: it takes the level's input as skip
                self.res_up.append(ResCore(cur + skips.pop(), widths[i], emb, groups, 0.0))
                cur = widths[i]
            if i > 0:
                self.up.append(nn.Conv2d(cur, cur, 3, padding=1))
        self.out = ResCore(cur, c, emb, groups, 0.0)
        self.levels, self.blocks = levels, blocks
        self.skip_scale = 2**-0.5

    def forward(self, x):
        h, e = _split(x, self.emb)
        hs, k = [h], 0
        for i in range(self.levels):
            for _ in range(self.blocks):
                h = self.res_down[k](h, e)
                k += 1
                hs.append(h)
            if i < self.levels - 1:
                h = self.down[i](h)
                hs.append(h)
        h = self.mid1(h, e)
        if self.attn is not None:
            h = self.attn(h)
        h = self.mid2(h, e)
        k = 0
        for n, i in enumerate(reversed(range(self.levels))):
            for _ in range(self.blocks + 1):
                h = self.res_up[k](torch.cat([h, hs.pop() * self.skip_scale], dim=1), e)
                k += 1
            if i > 0:
                h = self.up[n](F.interpolate(h, scale_factor=2, mode="nearest"))
        return _join(self.out(h, e), e)


@op("diff_unet", "map", space={"emb": [64, 128], "levels": [2, 3], "blocks": [1, 2], "groups": [8, 16], "attn": [1, 0]}, tags=DIFF,
    source="DDPM / SR3 U-Net (Ho et al. 2020, arXiv:2006.11239 appendix B; Saharia et al. 2021, arXiv:2104.07636 sec. 2.4 and table A.1); unet.py read, written from the papers")  # fmt: skip
def _diff_unet(dims, kind, emb, levels, blocks, groups, attn):
    """Conditional U-Net with time-embedding residual blocks, attention in the middle and
    1/sqrt(2)-rescaled skips. The grid must be divisible by 2^(levels - 1)."""
    c = _state(dims, emb, "diff_unet")
    f = 2 ** (int(levels) - 1)
    if int(levels) < 1 or int(blocks) < 1 or dims[1] % f or dims[2] % f:
        raise ValueError(f"diff_unet: a {dims[1]}x{dims[2]} grid cannot be halved {int(levels) - 1} times with {blocks} block(s)")  # fmt: skip
    return UNet(c, int(emb), int(levels), int(blocks), int(groups), bool(attn))


# ------------------------------------------------------------------------ adaLN-Zero / DiT


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """x (1 + scale) + shift, shift and scale of shape (B, C) broadcast over the tokens (DiT eq. in sec. 3.2)."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class _Attention(nn.Module):
    """Multi-head self-attention with a fused qkv projection (names as timm's `Attention`)."""

    def __init__(self, c: int, heads: int):
        super().__init__()
        self.heads = heads
        self.qkv = nn.Linear(c, 3 * c)
        self.proj = nn.Linear(c, c)

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.qkv(x).reshape(b, n, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        o = F.scaled_dot_product_attention(q, k, v)
        return self.proj(o.transpose(1, 2).reshape(b, n, c))


class _Mlp(nn.Module):
    def __init__(self, c: int, hidden: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(c, hidden), nn.Linear(hidden, c)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class DiTCore(nn.Module):
    """DiT block with adaLN-Zero on tokens (B, N, C) and a conditioning vector (B, E):
    x += gate_a * Attn(modulate(LN(x))), x += gate_m * MLP(modulate(LN(x))); the six modulation
    vectors come from Linear(SiLU(e)), zero-initialised, so the block starts as the identity."""

    def __init__(self, c: int, emb: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(c, elementwise_affine=False, eps=1e-6)
        self.attn = _Attention(c, heads)
        self.norm2 = nn.LayerNorm(c, elementwise_affine=False, eps=1e-6)
        self.mlp = _Mlp(c, int(c * mlp_ratio))
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(emb, 6 * c))
        _zero(self.adaLN_modulation[1].weight)
        _zero(self.adaLN_modulation[1].bias)

    def forward(self, x, e):
        sa, ca, ga, sm, cm, gm = self.adaLN_modulation(e).chunk(6, dim=1)
        x = x + ga.unsqueeze(1) * self.attn(modulate(self.norm1(x), sa, ca))
        return x + gm.unsqueeze(1) * self.mlp(modulate(self.norm2(x), sm, cm))


class DiTBlock(nn.Module):
    def __init__(self, c: int, emb: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.emb, self.core = emb, DiTCore(c, emb, heads, mlp_ratio)

    def forward(self, x):
        h, e = _split(x, self.emb)
        b, c, hh, ww = h.shape
        t = self.core(h.flatten(2).transpose(1, 2), e)
        return _join(t.transpose(1, 2).reshape(b, c, hh, ww), e)


@op("dit_block", "map", space={"emb": [64, 128], "heads": [2, 4], "mlp_ratio": [4.0, 2.0]}, tags=DIFF,
    source="DiT (Peebles & Xie, ICCV 2023, arXiv:2212.09748) sec. 3.2 adaLN-Zero block, written from the paper (the DiT repository is CC-BY-NC: not copied)")  # fmt: skip
def _dit_block(dims, kind, emb, heads, mlp_ratio):
    """DiT block with adaLN-Zero conditioning, self-attention over the whole grid (every grid
    position is a token; put `dit_patchify` before it to make tokens of patches)."""
    c = _state(dims, emb, "dit_block")
    if c % int(heads):
        raise ValueError(f"dit_block: {c} channels do not split into {heads} heads")
    return DiTBlock(c, int(emb), int(heads), float(mlp_ratio))


def sincos_2d(c: int, h: int, w: int) -> torch.Tensor:
    """Fixed 2-D sine-cosine positional embedding (1, c, h, w): the first half of the channels
    encodes the column, the second half the row (the order DiT uses), each as [sin, cos] of
    pos / 10000^(i / (c/4)) (the ViT / MAE frequency set)."""
    if c % 4:
        raise ValueError(f"2-D sine-cosine embedding needs channels divisible by 4, got {c}")
    q = c // 4
    f = 1.0 / 10000 ** (torch.arange(q, dtype=torch.float64) / q)
    rows, cols = torch.arange(h, dtype=torch.float64), torch.arange(w, dtype=torch.float64)
    ry, cx = rows[:, None] * f[None, :], cols[:, None] * f[None, :]  # (h, q), (w, q)
    ey = torch.cat([ry.sin(), ry.cos()], dim=1)  # (h, c/2)
    ex = torch.cat([cx.sin(), cx.cos()], dim=1)  # (w, c/2)
    grid = torch.cat(
        [ex[None, :, :].expand(h, w, c // 2), ey[:, None, :].expand(h, w, c // 2)], dim=2
    )
    return grid.permute(2, 0, 1)[None].float()


class Patchify(nn.Module):
    def __init__(self, c: int, emb: int, patch: int, size: tuple[int, int]):
        super().__init__()
        self.emb = emb
        self.proj = nn.Conv2d(c, c, patch, stride=patch)
        self.register_buffer(
            "pos", sincos_2d(c, size[0] // patch, size[1] // patch), persistent=False
        )

    def forward(self, x):
        h, e = _split(x, self.emb)
        return _join(self.proj(h) + self.pos, e)


@op("dit_patchify", "map", space={"emb": [64, 128], "patch": [2, 4]}, tags=DIFF,
    source="DiT (arXiv:2212.09748) sec. 3.2 patchify with fixed sine-cosine positional embedding, written from the paper")  # fmt: skip
def _dit_patchify(dims, kind, emb, patch):
    """Non-overlapping p x p patches become tokens (a strided convolution), plus a fixed 2-D
    sine-cosine positional embedding; the grid shrinks by p."""
    c = _state(dims, emb, "dit_patchify")
    p = int(patch)
    if p < 1 or dims[1] % p or dims[2] % p or c % 4:
        raise ValueError(f"dit_patchify: a {dims[1]}x{dims[2]} grid with {c} channels does not take {p}x{p} patches (channels must be divisible by 4)")  # fmt: skip
    return Patchify(c, int(emb), p, (dims[1], dims[2]))


class Unpatchify(nn.Module):
    """DiT final layer: adaLN (shift, scale) -> LayerNorm -> Linear to p * p * C -> grid, zero start."""

    def __init__(self, c: int, emb: int, patch: int):
        super().__init__()
        self.emb, self.p = emb, patch
        self.norm_final = nn.LayerNorm(c, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(c, patch * patch * c)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(emb, 2 * c))
        for m in (self.linear, self.adaLN_modulation[1]):
            _zero(m.weight)
            _zero(m.bias)

    def forward(self, x):
        h, e = _split(x, self.emb)
        b, c, hh, ww = h.shape
        shift, scale = self.adaLN_modulation(e).chunk(2, dim=1)
        t = self.linear(modulate(self.norm_final(h.flatten(2).transpose(1, 2)), shift, scale))
        t = t.transpose(1, 2).reshape(b, c * self.p**2, hh, ww)
        return F.pixel_shuffle(t, self.p)


@op("dit_final", "map", space={"emb": [64, 128], "patch": [2, 4]}, tags=DIFF,
    source="DiT (arXiv:2212.09748) sec. 3.2 decoder: adaptive layer norm + linear, zero-initialised, written from the paper")  # fmt: skip
def _dit_final(dims, kind, emb, patch):
    """Tokens back to the grid: adaLN, a linear layer to p x p x C values per token (zero start,
    as DiT initialises it), rearranged to the full grid. Drops the embedding channels."""
    c = _state(dims, emb, "dit_final")
    return Unpatchify(c, int(emb), int(patch))


class AdaLNZero(nn.Module):
    """x + gate(e) * F(modulate(LN(x))) on a feature map, F = pointwise MLP or two 3x3 convolutions."""

    def __init__(self, c: int, emb: int, inner: str):
        super().__init__()
        self.emb, self.inner = emb, inner
        self.norm = nn.LayerNorm(c, elementwise_affine=False, eps=1e-6)
        self.modulation = nn.Sequential(nn.SiLU(), nn.Linear(emb, 3 * c))
        _zero(self.modulation[1].weight)
        _zero(self.modulation[1].bias)
        if inner == "conv":
            self.f = nn.Sequential(
                nn.Conv2d(c, c, 3, padding=1), nn.GELU(), nn.Conv2d(c, c, 3, padding=1)
            )
        else:
            self.f = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.GELU(), nn.Conv2d(2 * c, c, 1))

    def forward(self, x):
        h, e = _split(x, self.emb)
        shift, scale, gate = self.modulation(e).chunk(3, dim=1)
        t = self.norm(h.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        t = t * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        return _join(h + gate[:, :, None, None] * self.f(t), e)


@op("diff_adaln_zero", "map", space={"emb": [64, 128], "inner": ["conv", "mlp"]}, tags=DIFF,
    source="DiT (arXiv:2212.09748) sec. 3.2 adaLN-Zero conditioning applied to a convolutional / pointwise branch, written from the paper")  # fmt: skip
def _diff_adaln_zero(dims, kind, emb, inner):
    """Residual branch conditioned by adaLN-Zero: shift, scale and gate regressed from the
    embedding, the gate starting at zero so the block starts as the identity."""
    c = _state(dims, emb, "diff_adaln_zero")
    if inner not in ("conv", "mlp"):
        raise ValueError(f"diff_adaln_zero: inner is conv or mlp, got {inner!r}")
    return AdaLNZero(c, int(emb), inner)
