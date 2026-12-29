"""Modules that the zoo lacked before v1.4, written from their OFFICIAL code (THIRD_PARTY.md).

Numerical check with weights copied across: scripts/verify_more.py (job `verify-more`).

Time series (kind `ser`, channels x time):
- DLinear (Zeng et al., AAAI 2023, arXiv:2205.13504; thuml/Time-Series-Library models/DLinear.py,
  `encoder`: moving-average decomposition, one linear map per component over the time axis).
- TSMixer (Chen et al., TMLR 2023, arXiv:2303.06053; Time-Series-Library models/TSMixer.py ResBlock).
- TiDE residual block (Das et al., TMLR 2023, arXiv:2304.08424; Time-Series-Library models/TiDE.py
  ResBlock), on the last axis of a vector or a token sequence.
Graphs (kind `graph`, dense (N, F + N); the PyG layers rewritten on a dense adjacency):
- GATv2 (Brody et al., ICLR 2022, arXiv:2105.14491; torch_geometric GATv2Conv),
  GCNII (Chen et al., ICML 2020, arXiv:2007.02133; GCN2Conv with shared weights),
  APPNP (Gasteiger et al., ICLR 2019, arXiv:1810.05997; APPNP),
  SGC (Wu et al., ICML 2019, arXiv:1902.07153; SGConv).
Field embeddings (kind `seq`, fields x embedding; reczoo/FuxiCTR fuxictr/pytorch/layers):
- CIN of xDeepFM (Lian et al., KDD 2018; CompressedInteractionNet), the interacting layer of AutoInt
  (Song et al., CIKM 2019; MultiHeadSelfAttention), and FiBiNET's SENET + bilinear interaction
  (Huang et al., RecSys 2019; SqueezeExcitation, BilinearInteractionV2).
Sets and token pooling (kind `seq`):
- Set Transformer ISAB / PMA (Lee et al., ICML 2019; juho-lee/set_transformer modules.py),
  attention pooling with a learned latent query (timm.layers.AttentionPoolLatent, the MAP head of
  SigLIP / "Better plain ViT baselines").
Images (kind `map`):
- InceptionNeXt block (Yu et al., CVPR 2024; timm.models.inception_next MetaNeXtBlock),
  FocalNet block (Yang et al., NeurIPS 2022; timm.models.focalnet FocalNetBlock),
  non-local block (Wang et al., CVPR 2018; timm.layers.NonLocalAttn),
  PVTv2 block with spatial-reduction attention (Wang et al., CVMJ 2022; timm.models.pvt_v2 Block),
  anti-aliased down-sampling (Zhang, ICML 2019; timm.layers.BlurPool2d),
  SimAM (Yang et al., ICML 2021; ZjjConan/SimAM simam_module), GeM pooling (Radenovic et al.,
  TPAMI 2018; filipradenovic/cnnimageretrieval-pytorch GeM).
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .core import op
from .ops_basic import act
from .ops_domain import SeriesDecomp, check_moving_avg
from .ops_graph import GraphLayer, _feat, renormalize

# ----------------------------------------------------------------------------- time series


class DLinear(nn.Module):
    """TSLib DLinear.encoder on (B, C, T): seasonal and trend parts each go through a linear map
    over time (shared by the channels, or one per channel with `individual`)."""

    def __init__(self, c, t, moving_avg=25, individual=False):
        super().__init__()
        self.individual = individual
        self.decompsition = SeriesDecomp(moving_avg)

        def lin():
            m = nn.Linear(t, t)
            m.weight = nn.Parameter(torch.ones(t, t) / t)
            return m

        if individual:
            self.Linear_Seasonal = nn.ModuleList(lin() for _ in range(c))
            self.Linear_Trend = nn.ModuleList(lin() for _ in range(c))
        else:
            self.Linear_Seasonal, self.Linear_Trend = lin(), lin()

    def forward(self, x):
        s, t = self.decompsition(x.transpose(1, 2))
        s, t = s.transpose(1, 2), t.transpose(1, 2)
        if self.individual:
            s = torch.stack([m(s[:, i]) for i, m in enumerate(self.Linear_Seasonal)], 1)
            t = torch.stack([m(t[:, i]) for i, m in enumerate(self.Linear_Trend)], 1)
            return s + t
        return self.Linear_Seasonal(s) + self.Linear_Trend(t)


@op("dlinear", "ser", space={"moving_avg": [25, 5, 13], "individual": [0, 1]}, tags={"block"},
    source="thuml/Time-Series-Library models/DLinear.py encoder (Zeng et al., AAAI 2023)")  # fmt: skip
def _dlinear(dims, kind, moving_avg, individual):
    check_moving_avg("dlinear", moving_avg)
    return DLinear(dims[0], dims[1], moving_avg, bool(individual))


class TSMixerBlock(nn.Module):
    """TSLib TSMixer ResBlock on (B, C, T): an MLP over time, then an MLP over the channels."""

    def __init__(self, c, t, d_model=64, dropout=0.1):
        super().__init__()
        self.temporal = nn.Sequential(
            nn.Linear(t, d_model), nn.ReLU(), nn.Linear(d_model, t), nn.Dropout(dropout)
        )
        self.channel = nn.Sequential(
            nn.Linear(c, d_model), nn.ReLU(), nn.Linear(d_model, c), nn.Dropout(dropout)
        )

    def forward(self, x):
        x = x + self.temporal(x)
        return x + self.channel(x.transpose(1, 2)).transpose(1, 2)


@op("tsmixer_block", "ser", space={"d_model": [64, 32, 128], "dropout": [0.1, 0.0]}, tags={"block"},
    source="thuml/Time-Series-Library models/TSMixer.py ResBlock (Chen et al., TMLR 2023)")  # fmt: skip
def _tsmixer_block(dims, kind, d_model, dropout):
    return TSMixerBlock(dims[0], dims[1], d_model, dropout)


class TiDEBlock(nn.Module):
    """TSLib TiDE ResBlock: LayerNorm(fc2(relu(fc1 x)) + fc3 x) on the last axis."""

    def __init__(self, i, hidden, o, dropout=0.1):
        super().__init__()
        self.fc1, self.fc2, self.fc3 = nn.Linear(i, hidden), nn.Linear(hidden, o), nn.Linear(i, o)
        self.dropout = nn.Dropout(dropout)
        self.ln = nn.LayerNorm(o)

    def forward(self, x):
        return self.ln(self.dropout(self.fc2(torch.relu(self.fc1(x)))) + self.fc3(x))


@op("tide_block", ("vec", "seq"), space={"hidden": [128, 64, 256], "out": [64, 32, 128], "dropout": [0.1, 0.0]},
    tags={"block"}, source="thuml/Time-Series-Library models/TiDE.py ResBlock (Das et al., TMLR 2023)")  # fmt: skip
def _tide_block(dims, kind, hidden, out, dropout):
    return TiDEBlock(dims[-1], hidden, out, dropout)


# ----------------------------------------------------------------------------- graphs


class GATv2(GraphLayer):
    """PyG GATv2Conv (concat heads, self loops) on a dense adjacency:
    e_ij = att . LeakyReLU(lin_r x_i + lin_l x_j), softmax over the neighbours j of i and i itself."""

    def __init__(self, n, i, o, heads=1, nonlinearity="identity"):
        super().__init__(n)
        if o % heads:
            raise ValueError("gatv2: heads must divide out")
        self.h, self.d = heads, o // heads
        self.act = act(nonlinearity)
        self.lin_l, self.lin_r = nn.Linear(i, o), nn.Linear(i, o)
        self.att = nn.Parameter(torch.empty(1, heads, self.d))
        self.bias = nn.Parameter(torch.zeros(o))
        nn.init.xavier_uniform_(self.att)

    def nodes(self, h, a):
        b, n, _ = h.shape
        xl = self.lin_l(h).view(b, n, self.h, self.d)
        xr = self.lin_r(h).view(b, n, self.h, self.d)
        e = (F.leaky_relu(xr.unsqueeze(2) + xl.unsqueeze(1), 0.2) * self.att).sum(-1)  # b i j h
        eye = torch.eye(n, device=a.device, dtype=torch.bool)
        mask = ((a > 0) | eye).unsqueeze(-1)
        alpha = torch.softmax(e.masked_fill(~mask, float("-inf")), dim=2)
        return self.act(torch.einsum("bijh,bjhd->bihd", alpha, xl).reshape(b, n, -1) + self.bias)


@op("gatv2", "graph", space={"out": [32, 64, 16], "heads": [1, 2, 4], "act": ["elu", "relu", "identity"]}, tags={"block"},
    source="torch_geometric GATv2Conv 2.6.1 (Brody et al., ICLR 2022), dense adjacency")  # fmt: skip
def _gatv2(dims, kind, out, heads, act):
    n, f = _feat(dims)
    return GATv2(n, f, out, heads, act)


class GCN2Layer(nn.Module):
    """PyG GCN2Conv with shared weights: h = (1 - alpha) A_hat x + alpha x0,
    out = (1 - beta) h + beta h W, beta = log(theta / layer + 1)."""

    def __init__(self, c, alpha, theta, layer):
        super().__init__()
        self.alpha, self.beta = alpha, math.log(theta / layer + 1)
        self.weight1 = nn.Parameter(torch.empty(c, c))
        nn.init.xavier_uniform_(self.weight1)

    def forward(self, x, x0, a_hat):
        h = (1 - self.alpha) * (a_hat @ x) + self.alpha * x0
        return (1 - self.beta) * h + self.beta * (h @ self.weight1)


class GCNII(GraphLayer):
    """The deep stack of PyG's examples/gcn2_cora.py without its classifier:
    x0 = relu(lin x); x = relu(conv_l(dropout x, x0)) for every layer."""

    def __init__(self, n, i, hidden=64, layers=8, alpha=0.1, theta=0.5, dropout=0.0):
        super().__init__(n)
        self.lin = nn.Linear(i, hidden)
        self.convs = nn.ModuleList(GCN2Layer(hidden, alpha, theta, k + 1) for k in range(layers))
        self.dropout = nn.Dropout(dropout)

    def nodes(self, h, a):
        a_hat = renormalize(a)
        x = x0 = torch.relu(self.lin(self.dropout(h)))
        for conv in self.convs:
            x = torch.relu(conv(self.dropout(x), x0, a_hat))
        return x


@op("gcnii", "graph", space={"hidden": [64, 32, 128], "layers": [8, 4, 16], "alpha": [0.1, 0.2, 0.5],
    "theta": [0.5, 1.0, 1.5], "dropout": [0.0, 0.2, 0.5]}, tags={"block"},
    source="torch_geometric GCN2Conv 2.6.1 + examples/gcn2_cora.py (Chen et al., ICML 2020), dense adjacency")  # fmt: skip
def _gcnii(dims, kind, hidden, layers, alpha, theta, dropout):
    n, f = _feat(dims)
    return GCNII(n, f, hidden, layers, alpha, theta, dropout)


class APPNP(GraphLayer):
    """Predict then propagate (PyG APPNP after the MLP of its examples/citation code):
    h = lin2(relu(lin1 x)), then K steps x <- (1 - alpha) A_hat x + alpha h."""

    def __init__(self, n, i, hidden, o, k=10, alpha=0.1, dropout=0.0):
        super().__init__(n)
        self.lin1, self.lin2 = nn.Linear(i, hidden), nn.Linear(hidden, o)
        self.dropout = nn.Dropout(dropout)
        self.k, self.alpha = k, alpha

    def propagate(self, h, a):
        a_hat, x = renormalize(a), h
        for _ in range(self.k):
            x = (1 - self.alpha) * (a_hat @ x) + self.alpha * h
        return x

    def nodes(self, h, a):
        h = self.lin2(self.dropout(torch.relu(self.lin1(self.dropout(h)))))
        return self.propagate(h, a)


@op("appnp", "graph", space={"hidden": [64, 32, 128], "out": [32, 64, 16], "k": [10, 5, 20], "alpha": [0.1, 0.2, 0.05],
    "dropout": [0.0, 0.2, 0.5]}, tags={"block"},
    source="torch_geometric APPNP 2.6.1 (Gasteiger et al., ICLR 2019) after a two-layer MLP, dense adjacency")  # fmt: skip
def _appnp(dims, kind, hidden, out, k, alpha, dropout):
    n, f = _feat(dims)
    return APPNP(n, f, hidden, out, k, alpha, dropout)


class SGC(GraphLayer):
    """Simplified graph convolution: lin(A_hat^K x) (PyG SGConv)."""

    def __init__(self, n, i, o, k=2):
        super().__init__(n)
        self.lin = nn.Linear(i, o)
        self.k = k

    def nodes(self, h, a):
        a_hat = renormalize(a)
        for _ in range(self.k):
            h = a_hat @ h
        return self.lin(h)


@op("sgc", "graph", space={"out": [32, 64, 16], "k": [2, 1, 3]}, tags={"block"},
    source="torch_geometric SGConv 2.6.1 (Wu et al., ICML 2019), dense adjacency")  # fmt: skip
def _sgc(dims, kind, out, k):
    n, f = _feat(dims)
    return SGC(n, f, out, k)


# Registration order is part of the zoo listing: the split-off ops follow the ones above.
from . import ops_more_fields  # noqa: F401
from .ops_more_fields import (  # noqa: F401
    CIN,
    ISAB,
    PMA,
    AttentionPoolLatent,
    AutoIntAttention,
    BilinearInteraction,
    FieldSE,
)
from .ops_more_img import (  # noqa: F401
    BlurPool2d,
    FocalNetBlock,
    GeM,
    InceptionDWConv2d,
    MetaNeXtBlock,
    NonLocalAttn,
    PVTv2Block,
    SimAM,
)
