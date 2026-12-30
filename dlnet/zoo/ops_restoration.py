"""NAFNet: a U-Net of blocks without nonlinear activation functions (v2.21.0, restoration track).

Source: Chen, Chu, Zhang and Sun, "Simple Baselines for Image Restoration", ECCV 2022
(arXiv:2204.04676); megvii-research/NAFNet (MIT, commit 2b4af71), `basicsr/models/archs/NAFNet_arch.py`,
rewritten for maps (kind `map`, shape kept). State-dict keys are those of the original, so
scripts/verify_nafnet.py copies weights by name.

- nafblock, module axis: gating instead of an activation. y = x + beta SCA(SG(DW(PW(LN(x))))), then
  y + gamma PW(SG(PW(LN(y)))). SimpleGate SG halves the channels and multiplies the halves; the simplified
  channel attention SCA multiplies by a 1x1 convolution of the channel means; LN normalises the channels of
  each pixel. beta and gamma start at 0, so a new block is the identity.
- nafnet_body, module axis: multi-scale computation. `levels` times (blocks, 2x2 stride-2 convolution that
  doubles the channels), blocks in the middle, then the way back with 1x1 convolution + pixel shuffle and
  additive skips. Without the first and last convolution and the image residual of the original: the
  recipe's convolution and the `srN` head of DLNet do that. Sizes that are not a multiple of 2^levels are
  padded with zeros and cropped, as in the original.

Left out: the test-time local converter (NAFNetLocal), which computes the channel means over windows of the
training size when the image is larger. Cost: convolutions only; FLOP counting sees all of it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .core import op

BLOCK = {"block"}
SRC = "megvii-research/NAFNet basicsr/models/archs/NAFNet_arch.py (Chen et al., ECCV 2022), commit 2b4af71"


class LayerNorm2d(nn.Module):
    """Layer normalisation over the channels of each pixel."""

    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight, self.bias = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c))
        self.eps = eps

    def forward(self, x):
        d = x - x.mean(1, keepdim=True)
        y = d / (d.square().mean(1, keepdim=True) + self.eps).sqrt()
        return self.weight.view(1, -1, 1, 1) * y + self.bias.view(1, -1, 1, 1)


def gate(x):
    """SimpleGate: the first half of the channels times the second half."""
    a, b = x.chunk(2, dim=1)
    return a * b


class NAFBlock(nn.Module):
    def __init__(self, c, dw_expand, ffn_expand):
        super().__init__()
        d, f = c * dw_expand, c * ffn_expand
        self.conv1 = nn.Conv2d(c, d, 1)
        self.conv2 = nn.Conv2d(d, d, 3, padding=1, groups=d)
        self.conv3 = nn.Conv2d(d // 2, c, 1)
        self.sca = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Conv2d(d // 2, d // 2, 1))
        self.conv4 = nn.Conv2d(c, f, 1)
        self.conv5 = nn.Conv2d(f // 2, c, 1)
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.gamma = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        h = gate(self.conv2(self.conv1(self.norm1(x))))
        x = x + self.beta * self.conv3(h * self.sca(h))
        return x + self.gamma * self.conv5(gate(self.conv4(self.norm2(x))))


class NAFNetBody(nn.Module):
    def __init__(self, c, levels, blocks, middle):
        super().__init__()
        stack = lambda w, n: nn.Sequential(*[NAFBlock(w, 2, 2) for _ in range(n)])
        wide = [c * 2**i for i in range(levels + 1)]
        self.encoders = nn.ModuleList([stack(w, blocks) for w in wide[:-1]])
        self.downs = nn.ModuleList([nn.Conv2d(w, 2 * w, 2, 2) for w in wide[:-1]])
        self.middle_blks = stack(wide[-1], middle)
        self.ups = nn.ModuleList(
            [
                nn.Sequential(nn.Conv2d(w, 2 * w, 1, bias=False), nn.PixelShuffle(2))
                for w in wide[:0:-1]
            ]
        )
        self.decoders = nn.ModuleList([stack(w, blocks) for w in wide[-2::-1]])

    def forward(self, x):
        h, w = x.shape[-2:]
        m = 2 ** len(self.encoders)
        x = F.pad(x, (0, -w % m, 0, -h % m))
        skips = []
        for enc, down in zip(self.encoders, self.downs, strict=True):
            skips.append(enc(x))
            x = down(skips[-1])
        x = self.middle_blks(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips), strict=True):
            x = dec(up(x) + skip)
        return x[..., :h, :w]


@op(
    "nafblock",
    "map",
    space={"dw_expand": [2], "ffn_expand": [2, 4]},
    tags=BLOCK,
    source=f"{SRC}, NAFBlock",
)
def _nafblock(dims, kind, dw_expand, ffn_expand):
    """NAFNet block: depth-wise convolution, SimpleGate and simplified channel attention, then a gated 1x1 pair."""
    if (
        int(dw_expand) < 1
        or int(ffn_expand) < 1
        or dims[0] * int(dw_expand) % 2
        or dims[0] * int(ffn_expand) % 2
    ):
        raise ValueError(
            "nafblock needs dw_expand and ffn_expand >= 1 that give an even number of channels"
        )
    return NAFBlock(dims[0], int(dw_expand), int(ffn_expand))


@op("nafnet_body", "map", space={"levels": [2, 1, 3], "blocks": [1, 2], "middle": [1, 2, 4]}, tags=BLOCK,
    source=f"{SRC}, NAFNet without the first and last convolution")  # fmt: skip
def _nafnet(dims, kind, levels, blocks, middle):
    """NAFNet body: a U-Net of NAFNet blocks, channels c * (1, 2, 4, ...), additive skips."""
    if min(int(levels), int(blocks), int(middle)) < 1:
        raise ValueError("nafnet_body needs levels, blocks and middle >= 1")
    return NAFNetBody(dims[0], int(levels), int(blocks), int(middle))
