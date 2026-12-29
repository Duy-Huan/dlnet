"""2023-2025 CNN drop-ins: MobileNetV4 (UIB, MQA), LSNet, StarNet, EfficientViT, SegNeXt MSCA.

Split out of ops_next.py; the names stay importable from there.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .core import op
from .numeric import at_least_float32
from .ops_img import make_divisible

# ------------------------------------------------------------------- MobileNetV4 (timm)


class ConvNormAct(nn.Module):
    """timm ConvNormAct (conv, BatchNormAct2d) with the same parameter names."""

    def __init__(self, cin, cout, k, groups=1, act=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, 1, (k - 1) // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.act = nn.ReLU() if act else nn.Identity()

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class UIB(nn.Module):
    """timm UniversalInvertedResidual (stride 1, depthwise groups, ReLU, layer scale 1e-5)."""

    def __init__(self, c, start=0, mid=3, end=0, exp_ratio=4.0, layer_scale_init_value=1e-5):
        super().__init__()
        mid_c = make_divisible(c * exp_ratio)
        self.dw_start = ConvNormAct(c, c, start, c, act=False) if start else nn.Identity()
        self.pw_exp = ConvNormAct(c, mid_c, 1)
        self.dw_mid = ConvNormAct(mid_c, mid_c, mid, mid_c) if mid else nn.Identity()
        self.pw_proj = ConvNormAct(mid_c, c, 1, act=False)
        self.dw_end = ConvNormAct(c, c, end, c, act=False) if end else nn.Identity()
        self.layer_scale = LayerScale2d(c, layer_scale_init_value)

    def forward(self, x):
        y = self.dw_end(self.pw_proj(self.dw_mid(self.pw_exp(self.dw_start(x)))))
        return x + self.layer_scale(y)


class LayerScale2d(nn.Module):
    def __init__(self, dim, init_values=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(init_values * torch.ones(dim))

    def forward(self, x):
        return x * self.gamma.view(1, -1, 1, 1)


UIB_VARIANTS = {"extra_dw": (3, 3, 0), "ib": (0, 3, 0), "convnext": (3, 0, 0), "ffn": (0, 0, 0)}


@op("uib", "map", space={"variant": list(UIB_VARIANTS), "exp_ratio": [4.0, 2.0, 6.0], "k": [3, 5]}, tags={"block"},
    source="timm 1.0.31 _efficientnet_blocks.UniversalInvertedResidual (MobileNetV4, Qin et al., ECCV 2024)")  # fmt: skip
def _uib(dims, kind, variant, exp_ratio, k):
    s, m, e = (k if v else 0 for v in UIB_VARIANTS[variant])
    return UIB(dims[0], s, m, e, exp_ratio)


class MultiQueryAttention2d(nn.Module):
    """timm layers.MultiQueryAttention2d (query stride 1): one shared key/value head."""

    def __init__(self, dim, num_heads, key_dim, value_dim, kv_stride=1, dw_kernel_size=3):
        super().__init__()
        self.num_heads, self.key_dim, self.value_dim = num_heads, key_dim, value_dim
        self.scale = key_dim**-0.5
        self.query = nn.Sequential()
        self.query.add_module("proj", nn.Conv2d(dim, num_heads * key_dim, 1, bias=False))
        self.key, self.value = nn.Sequential(), nn.Sequential()
        for seq, out in ((self.key, key_dim), (self.value, value_dim)):
            if kv_stride > 1:
                seq.add_module(
                    "down_conv",
                    nn.Conv2d(
                        dim,
                        dim,
                        dw_kernel_size,
                        kv_stride,
                        (dw_kernel_size - 1) // 2,
                        groups=dim,
                        bias=False,
                    ),
                )
                seq.add_module("norm", nn.BatchNorm2d(dim))
            seq.add_module("proj", nn.Conv2d(dim, out, 1, bias=False))
        self.output = nn.Sequential()
        self.output.add_module("proj", nn.Conv2d(value_dim * num_heads, dim, 1, bias=False))
        for m in (self.query.proj, self.key.proj, self.value.proj, self.output.proj):
            nn.init.xavier_uniform_(m.weight)

    def forward(self, x):
        b, _, h, w = x.shape
        q = self.query(x).reshape(b, self.num_heads, self.key_dim, -1).transpose(-1, -2)  # b h n k
        k = self.key(x).reshape(b, self.key_dim, -1).transpose(1, 2).unsqueeze(1)  # b 1 p k
        v = self.value(x).reshape(b, self.value_dim, -1).transpose(1, 2).unsqueeze(1)
        a = (q @ k.transpose(-1, -2) * self.scale).softmax(dim=-1)
        o = (a @ v).transpose(1, 2).reshape(b, h, w, -1).permute(0, 3, 1, 2)
        return self.output(o)


class MobileMQA(nn.Module):
    """timm MobileAttention(use_multi_query=True): BN, MQA, layer scale, residual."""

    def __init__(self, c, heads, key_dim, kv_stride):
        super().__init__()
        self.norm = nn.BatchNorm2d(c)
        self.attn = MultiQueryAttention2d(c, heads, key_dim, key_dim, kv_stride)
        self.layer_scale = LayerScale2d(c, 1e-5)

    def forward(self, x):
        return x + self.layer_scale(self.attn(self.norm(x)))


@op("mobile_mqa", "map", space={"heads": [4, 2, 8], "key_dim": [16, 32, 64], "kv_stride": [1, 2]}, tags={"attn"},
    source="timm 1.0.31 MobileAttention + MultiQueryAttention2d (MobileNetV4 Mobile MQA)")  # fmt: skip
def _mqa(dims, kind, heads, key_dim, kv_stride):
    if kv_stride > 1 and min(dims[1:]) < 2:
        raise ValueError("MQA: kv_stride 2 needs a map of at least 2x2")
    return MobileMQA(dims[0], heads, key_dim, kv_stride)


# ------------------------------------------------------------------------------ LSNet


class Conv2d_BN(nn.Sequential):
    def __init__(self, a, b, ks=1, stride=1, pad=0, groups=1, bn_weight_init=1):
        super().__init__()
        self.add_module("c", nn.Conv2d(a, b, ks, stride, pad, 1, groups, bias=False))
        self.add_module("bn", nn.BatchNorm2d(b))
        nn.init.constant_(self.bn.weight, bn_weight_init)
        nn.init.constant_(self.bn.bias, 0)


def ska(x, w):
    """LSNet SKA (Triton in the original): out[n,c,i,j] = sum_k x[n,c,i+di,j+dj] * w[n, c % G, k, i, j],
    zero padding, k over the ks x ks window; w (n, G, ks*ks, h, w)."""
    n, c, h, wd = x.shape
    g, kk = w.shape[1], w.shape[2]
    ks = math.isqrt(kk)
    cols = F.unfold(x, ks, padding=(ks - 1) // 2).view(n, c, kk, h, wd)
    return (cols * w.repeat(1, c // g, 1, 1, 1)).sum(2)


class LKP(nn.Module):
    def __init__(self, dim, lks, sks, groups):
        super().__init__()
        self.cv1 = Conv2d_BN(dim, dim // 2)
        self.act = nn.ReLU()
        self.cv2 = Conv2d_BN(dim // 2, dim // 2, ks=lks, pad=(lks - 1) // 2, groups=dim // 2)
        self.cv3 = Conv2d_BN(dim // 2, dim // 2)
        self.cv4 = nn.Conv2d(dim // 2, sks**2 * dim // groups, kernel_size=1)
        self.norm = nn.GroupNorm(num_groups=dim // groups, num_channels=sks**2 * dim // groups)
        self.sks, self.groups, self.dim = sks, groups, dim

    def forward(self, x):
        x = self.act(self.cv3(self.cv2(self.act(self.cv1(x)))))
        w = self.norm(self.cv4(x))
        b, _, h, width = w.size()
        return w.view(b, self.dim // self.groups, self.sks**2, h, width)


class LSConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lkp = LKP(dim, lks=7, sks=3, groups=8)
        self.bn = nn.BatchNorm2d(dim)

    def forward(self, x):
        return self.bn(ska(x, self.lkp(x))) + x


class SqueezeExcite(nn.Module):
    """timm SEModule (rd_ratio 0.25, divisor 8, ReLU, sigmoid)."""

    def __init__(self, c, rd_ratio=0.25):
        super().__init__()
        rd = make_divisible(c * rd_ratio, 8, round_limit=0.0)
        self.fc1, self.act, self.fc2 = (
            nn.Conv2d(c, rd, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(rd, c, 1),
        )

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(self.act(self.fc1(x.mean((2, 3), keepdim=True)))))


class RepVGGDW(nn.Module):
    def __init__(self, ed):
        super().__init__()
        self.conv = Conv2d_BN(ed, ed, 3, 1, 1, groups=ed)
        self.conv1 = Conv2d_BN(ed, ed, 1, 1, 0, groups=ed)

    def forward(self, x):
        return self.conv(x) + self.conv1(x) + x


class _Res(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, x):
        return x + self.m(x)


class LSFFN(nn.Module):
    def __init__(self, ed, h):
        super().__init__()
        self.pw1, self.act, self.pw2 = (
            Conv2d_BN(ed, h),
            nn.ReLU(),
            Conv2d_BN(h, ed, bn_weight_init=0),
        )

    def forward(self, x):
        return self.pw2(self.act(self.pw1(x)))


class LSBlock(nn.Module):
    """lsnet.Block (stage < 3): even depth = RepVGG-DW + SE, odd depth = LS convolution; FFN."""

    def __init__(self, ed, mixer="ls"):
        super().__init__()
        if mixer == "repvgg":
            self.mixer, self.se = RepVGGDW(ed), SqueezeExcite(ed, 0.25)
        else:
            self.mixer, self.se = LSConv(ed), nn.Identity()
        self.ffn = _Res(LSFFN(ed, int(ed * 2)))

    def forward(self, x):
        return self.ffn(self.se(self.mixer(x)))


@op("lsnet_block", "map", space={"mixer": ["ls", "repvgg"]}, tags={"block"},
    source="jameslahm/lsnet model/lsnet.py Block, LSConv, LKP, SKA (Wang et al., CVPR 2025)")  # fmt: skip
def _ls(dims, kind, mixer):
    if mixer == "ls" and (dims[0] % 8):
        raise ValueError(
            "LS conv needs channels divisible by 8 (its kernels are shared by groups of 8)"
        )
    return LSBlock(dims[0], mixer)


# ---------------------------------------------------------------------------- StarNet


class ConvBN(nn.Sequential):
    def __init__(self, a, b, k=1, s=1, p=0, groups=1, with_bn=True):
        super().__init__()
        self.add_module("conv", nn.Conv2d(a, b, k, s, p, 1, groups))
        if with_bn:
            self.add_module("bn", nn.BatchNorm2d(b))
            nn.init.constant_(self.bn.weight, 1)
            nn.init.constant_(self.bn.bias, 0)


class StarBlock(nn.Module):
    """starnet.Block: dw7, two 1x1 branches, ReLU6(x1) * x2 (the star), 1x1, dw7, residual."""

    def __init__(self, dim, mlp_ratio=3):
        super().__init__()
        self.dwconv = ConvBN(dim, dim, 7, 1, 3, groups=dim, with_bn=True)
        self.f1 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.f2 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.g = ConvBN(mlp_ratio * dim, dim, 1, with_bn=True)
        self.dwconv2 = ConvBN(dim, dim, 7, 1, 3, groups=dim, with_bn=False)
        self.act = nn.ReLU6()

    def forward(self, x):
        y = self.dwconv(x)
        return x + self.dwconv2(self.g(self.act(self.f1(y)) * self.f2(y)))


@op("star_block", "map", space={"mlp_ratio": [3, 4, 2]}, tags={"block"},
    source="ma-xu/Rewrite-the-Stars imagenet/starnet.py Block (Ma et al., CVPR 2024)")  # fmt: skip
def _star(dims, kind, mlp_ratio):
    return StarBlock(dims[0], mlp_ratio)


# ------------------------------------------------------------------------ EfficientViT


class EVConv(nn.Module):
    """efficientvit ConvLayer (conv, optional BN, optional act) with the same names."""

    def __init__(self, cin, cout, k=1, groups=1, use_bias=False, norm=True, act=None):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, 1, k // 2, groups=groups, bias=use_bias)
        self.norm = nn.BatchNorm2d(cout) if norm else None
        self.act = act

    def forward(self, x):
        x = self.conv(x)
        if self.norm is not None:
            x = self.norm(x)
        return self.act(x) if self.act is not None else x


class LiteMLA(nn.Module):
    """efficientvit LiteMLA: multi-scale q/k/v (aggregation by 5x5 dw conv), ReLU linear attention."""

    def __init__(self, c, dim=8, scales=(5,), eps=1.0e-15):
        super().__init__()
        heads = c // dim
        if heads < 1:
            raise ValueError(f"LiteMLA: {c} channels < head dim {dim}")
        total = heads * dim
        self.eps, self.dim = eps, dim
        self.qkv = EVConv(c, 3 * total, 1, norm=False)
        self.aggreg = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(3 * total, 3 * total, s, padding=s // 2, groups=3 * total, bias=False),
                nn.Conv2d(3 * total, 3 * total, 1, groups=3 * heads, bias=False),
            )
            for s in scales
        )
        self.proj = EVConv(total * (1 + len(scales)), c, 1, norm=True)

    def _linear(self, qkv):
        """Linear attention in float32: the original (efficientvit LiteMLA.relu_linear_att) switches
        autocast off too, or matmul goes back to float16, where eps is 0 and 0 / 0 is NaN."""
        if qkv.device.type != "meta" and torch.is_autocast_enabled(qkv.device.type):
            with torch.autocast(qkv.device.type, enabled=False):
                return self._linear(qkv)
        b, _, h, w = qkv.shape
        qkv = at_least_float32(qkv).reshape(b, -1, 3 * self.dim, h * w)
        q, k, v = (
            F.relu(qkv[:, :, : self.dim]),
            F.relu(qkv[:, :, self.dim : 2 * self.dim]),
            qkv[:, :, 2 * self.dim :],
        )
        v = F.pad(v, (0, 0, 0, 1), mode="constant", value=1)
        out = torch.matmul(torch.matmul(v, k.transpose(-1, -2)), q)
        out = out[:, :, :-1] / (out[:, :, -1:] + self.eps)
        return out.reshape(b, -1, h, w)

    def _quadratic(self, qkv):
        b, _, h, w = qkv.shape
        qkv = qkv.reshape(b, -1, 3 * self.dim, h * w)
        q, k, v = (
            F.relu(qkv[:, :, : self.dim]),
            F.relu(qkv[:, :, self.dim : 2 * self.dim]),
            qkv[:, :, 2 * self.dim :],
        )
        m = torch.matmul(k.transpose(-1, -2), q)
        m = (m.float() / (torch.sum(m.float(), dim=2, keepdim=True) + self.eps)).to(m.dtype)
        return torch.matmul(v, m).reshape(b, -1, h, w)

    def forward(self, x):
        qkv = self.qkv(x)
        qkv = torch.cat([qkv] + [op(qkv) for op in self.aggreg], dim=1)
        h, w = qkv.shape[-2:]
        out = self._linear(qkv).to(qkv.dtype) if h * w > self.dim else self._quadratic(qkv)
        return self.proj(out)


class EVMBConv(nn.Module):
    """efficientvit MBConv with use_bias (True, True, False), norm (None, None, bn), hswish."""

    def __init__(self, c, expand_ratio=4):
        super().__init__()
        mid = round(c * expand_ratio)
        self.inverted_conv = EVConv(c, mid, 1, use_bias=True, norm=False, act=nn.Hardswish())
        self.depth_conv = EVConv(
            mid, mid, 3, groups=mid, use_bias=True, norm=False, act=nn.Hardswish()
        )
        self.point_conv = EVConv(mid, c, 1, use_bias=False, norm=True)

    def forward(self, x):
        return self.point_conv(self.depth_conv(self.inverted_conv(x)))


class _ResMain(nn.Module):  # efficientvit ResidualBlock(main, IdentityLayer())
    def __init__(self, main):
        super().__init__()
        self.main = main

    def forward(self, x):
        return self.main(x) + x


class EfficientViTBlock(nn.Module):
    def __init__(self, c, dim=8, expand_ratio=4):
        super().__init__()
        self.context_module = _ResMain(LiteMLA(c, dim))
        self.local_module = _ResMain(EVMBConv(c, expand_ratio))

    def forward(self, x):
        return self.local_module(self.context_module(x))


@op("efficientvit_block", "map", space={"dim": [8, 16, 32], "expand_ratio": [4, 2]}, tags={"block"},
    source="mit-han-lab/efficientvit models/nn/ops.py EfficientViTBlock + LiteMLA (Cai et al., ICCV 2023)")  # fmt: skip
def _evit(dims, kind, dim, expand_ratio):
    return EfficientViTBlock(dims[0], dim, expand_ratio)


# ---------------------------------------------------------------------------- SegNeXt


class AttentionModule(nn.Module):
    """mscan.AttentionModule: 5x5 dw, strip convs 1x7/7x1, 1x11/11x1, 1x21/21x1, 1x1, multiply."""

    def __init__(self, dim):
        super().__init__()
        dw = lambda k: nn.Conv2d(dim, dim, k, padding=tuple((s - 1) // 2 for s in k), groups=dim)
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv0_1, self.conv0_2 = dw((1, 7)), dw((7, 1))
        self.conv1_1, self.conv1_2 = dw((1, 11)), dw((11, 1))
        self.conv2_1, self.conv2_2 = dw((1, 21)), dw((21, 1))
        self.conv3 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        a = self.conv0(x)
        a = (
            a
            + self.conv0_2(self.conv0_1(a))
            + self.conv1_2(self.conv1_1(a))
            + self.conv2_2(self.conv2_1(a))
        )
        return self.conv3(a) * x


class SpatialAttention(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.proj_1, self.activation = nn.Conv2d(d, d, 1), nn.GELU()
        self.spatial_gating_unit, self.proj_2 = AttentionModule(d), nn.Conv2d(d, d, 1)

    def forward(self, x):
        return self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x)))) + x


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class MSCAMlp(nn.Module):
    def __init__(self, d, hidden):
        super().__init__()
        self.fc1, self.dwconv, self.act, self.fc2 = (
            nn.Conv2d(d, hidden, 1),
            DWConv(hidden),
            nn.GELU(),
            nn.Conv2d(hidden, d, 1),
        )

    def forward(self, x):
        return self.fc2(self.act(self.dwconv(self.fc1(x))))


class MSCABlock(nn.Module):
    """mscan.Block on a map: BN, SpatialAttention (MSCA), layer scale; BN, Mlp with dw conv."""

    def __init__(self, dim, mlp_ratio=4.0):
        super().__init__()
        self.norm1, self.attn = nn.BatchNorm2d(dim), SpatialAttention(dim)
        self.norm2, self.mlp = nn.BatchNorm2d(dim), MSCAMlp(dim, int(dim * mlp_ratio))
        self.layer_scale_1 = nn.Parameter(1e-2 * torch.ones(dim))
        self.layer_scale_2 = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x):
        x = x + self.layer_scale_1.view(1, -1, 1, 1) * self.attn(self.norm1(x))
        return x + self.layer_scale_2.view(1, -1, 1, 1) * self.mlp(self.norm2(x))


@op("msca", "map", space={}, tags={"attn"},
    source="Visual-Attention-Network/SegNeXt mmseg/models/backbones/mscan.py SpatialAttention (Guo et al., NeurIPS 2022)")  # fmt: skip
def _msca(dims, kind):
    return SpatialAttention(dims[0])


@op("msca_block", "map", space={"mlp_ratio": [4, 8, 2]}, tags={"block"},
    source="Visual-Attention-Network/SegNeXt mmseg/models/backbones/mscan.py Block (MSCAN)")  # fmt: skip
def _msca_block(dims, kind, mlp_ratio):
    return MSCABlock(dims[0], mlp_ratio)
