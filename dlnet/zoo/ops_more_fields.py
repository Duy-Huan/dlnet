"""v1.4 additions: CTR field interactions (CIN, AutoInt, FiBiNET), set models (Set Transformer, attention pooling) and image blocks.

Split out of ops_more.py.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .core import op

# ----------------------------------------------------------------------------- field embeddings


class CIN(nn.Module):
    """FuxiCTR CompressedInteractionNet without its final linear layer: the sum-pooled feature
    maps of every layer, concatenated (B, sum(units))."""

    def __init__(self, fields, units=(16, 16)):
        super().__init__()
        self.units = list(units)
        self.cin_layer = nn.ModuleDict()
        for i, u in enumerate(self.units):
            cin = fields * self.units[i - 1] if i > 0 else fields**2
            self.cin_layer[f"layer_{i + 1}"] = nn.Conv1d(cin, u, kernel_size=1)

    def forward(self, e):
        b, _, d = e.shape
        pooled, x = [], e
        for i in range(len(self.units)):
            h = torch.einsum("bhd,bmd->bhmd", e, x).reshape(b, -1, d)
            x = self.cin_layer[f"layer_{i + 1}"](h)
            pooled.append(x.sum(-1))
        return torch.cat(pooled, -1)


@op("cin", "seq", "vec", space={"units": [16, 32, 64], "layers": [2, 1, 3]}, tags={"block", "interaction"},
    source="reczoo/FuxiCTR layers/interactions CompressedInteractionNet (xDeepFM, Lian et al., KDD 2018), without the output layer")  # fmt: skip
def _cin(dims, kind, units, layers):
    return CIN(dims[0], [units] * layers)


class AutoIntAttention(nn.Module):
    """FuxiCTR MultiHeadSelfAttention as AutoInt uses it (no bias, residual, ReLU, optional scale)."""

    def __init__(self, i, o=None, heads=1, dropout=0.0, use_scale=False, layer_norm=False):
        super().__init__()
        o = o or i
        if o % heads:
            raise ValueError("autoint_attn: heads must divide out")
        self.heads, self.head_dim = heads, o // heads
        self.scale = self.head_dim**0.5 if use_scale else None
        self.W_q, self.W_k, self.W_v = (nn.Linear(i, o, bias=False) for _ in range(3))
        self.W_res = nn.Linear(i, o, bias=False) if i != o else None
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(o) if layer_norm else None

    def forward(self, x):
        b = x.shape[0]
        q, k, v = (
            w(x).view(b, -1, self.heads, self.head_dim).transpose(1, 2)
            for w in (self.W_q, self.W_k, self.W_v)
        )
        s = q @ k.transpose(-1, -2)
        if self.scale:
            s = s / self.scale
        out = (
            (self.dropout(s.softmax(-1)) @ v)
            .transpose(1, 2)
            .reshape(b, -1, self.heads * self.head_dim)
        )
        out = out + (self.W_res(x) if self.W_res is not None else x)
        if self.layer_norm is not None:
            out = self.layer_norm(out)
        return out.relu()


@op("autoint_attn", "seq", space={"out": [32, 16, 64], "heads": [2, 1, 4], "dropout": [0.0, 0.1],
    "use_scale": [0, 1], "layer_norm": [0, 1]}, tags={"attn", "interaction"},
    source="reczoo/FuxiCTR model_zoo/AutoInt MultiHeadSelfAttention (Song et al., CIKM 2019)")  # fmt: skip
def _autoint_attn(dims, kind, out, heads, dropout, use_scale, layer_norm):
    return AutoIntAttention(dims[-1], out, heads, dropout, bool(use_scale), bool(layer_norm))


class FieldSE(nn.Module):
    """FuxiCTR SqueezeExcitation (FiBiNET SENET): one weight per field from the mean of its embedding."""

    def __init__(self, fields, reduction=3, act="relu"):
        super().__init__()
        r = max(1, int(fields / reduction))
        self.excitation = nn.Sequential(
            nn.Linear(fields, r, bias=False), nn.ReLU(), nn.Linear(r, fields, bias=False),
            nn.ReLU() if act == "relu" else nn.Sigmoid(),
        )  # fmt: skip

    def forward(self, e):
        return e * self.excitation(e.mean(-1)).unsqueeze(-1)


@op("senet_fields", "seq", space={"reduction": [3, 2, 4], "act": ["relu", "sigmoid"]}, tags={"attn"},
    source="reczoo/FuxiCTR layers/attentions SqueezeExcitation (FiBiNET, Huang et al., RecSys 2019)")  # fmt: skip
def _senet_fields(dims, kind, reduction, act):
    return FieldSE(dims[0], reduction, act)


class BilinearInteraction(nn.Module):
    """FuxiCTR BilinearInteractionV2: (v_i W) * v_j for every pair i < j; W shared (`field_all`),
    one per left field (`field_each`) or one per pair (`field_interaction`)."""

    def __init__(self, fields, emb, bilinear_type="field_interaction"):
        super().__init__()
        self.bilinear_type = bilinear_type
        shape = {
            "field_all": (emb, emb),
            "field_each": (fields, emb, emb),
            "field_interaction": (fields * (fields - 1) // 2, emb, emb),
        }[bilinear_type]
        self.bilinear_W = nn.Parameter(torch.empty(shape))
        nn.init.xavier_normal_(self.bilinear_W)
        self.register_buffer(
            "triu_index", torch.triu_indices(fields, fields, offset=1), persistent=False
        )

    def forward(self, e):
        i, j = self.triu_index[0], self.triu_index[1]
        if self.bilinear_type == "field_interaction":
            left = (e.index_select(1, i).unsqueeze(2) @ self.bilinear_W).squeeze(2)
        elif self.bilinear_type == "field_all":
            left = (e @ self.bilinear_W).index_select(1, i)
        else:
            left = (e.unsqueeze(2) @ self.bilinear_W).squeeze(2).index_select(1, i)
        return left * e.index_select(1, j)


@op("bilinear_fields", "seq", space={"bilinear_type": ["field_interaction", "field_all", "field_each"]},
    tags={"block", "interaction"},
    source="reczoo/FuxiCTR layers/interactions BilinearInteractionV2 (FiBiNET, Huang et al., RecSys 2019)")  # fmt: skip
def _bilinear_fields(dims, kind, bilinear_type):
    if dims[0] < 2:
        raise ValueError("bilinear_fields needs at least two fields")
    return BilinearInteraction(dims[0], dims[1], bilinear_type)


# ----------------------------------------------------------------------------- sets, token pooling


class MAB(nn.Module):
    """Set Transformer multihead attention block (the official one: scores scaled by sqrt(dim_V),
    the projected query added back, then a ReLU feed-forward residual)."""

    def __init__(self, dq, dk, dv, heads, ln=False):
        super().__init__()
        if dv % heads:
            raise ValueError("set transformer: heads must divide the width")
        self.dim_V, self.num_heads = dv, heads
        self.fc_q, self.fc_k, self.fc_v = nn.Linear(dq, dv), nn.Linear(dk, dv), nn.Linear(dk, dv)
        self.ln0 = nn.LayerNorm(dv) if ln else None
        self.ln1 = nn.LayerNorm(dv) if ln else None
        self.fc_o = nn.Linear(dv, dv)

    def forward(self, q, k):
        q = self.fc_q(q)
        k, v = self.fc_k(k), self.fc_v(k)
        s = self.dim_V // self.num_heads
        q_, k_, v_ = (torch.cat(t.split(s, 2), 0) for t in (q, k, v))
        a = torch.softmax(q_.bmm(k_.transpose(1, 2)) / math.sqrt(self.dim_V), 2)
        o = torch.cat((q_ + a.bmm(v_)).split(q.size(0), 0), 2)
        o = o if self.ln0 is None else self.ln0(o)
        o = o + F.relu(self.fc_o(o))
        return o if self.ln1 is None else self.ln1(o)


class ISAB(nn.Module):
    """Induced set attention: the set attends to `num_inds` learned points and back (O(N m))."""

    def __init__(self, i, o, heads, num_inds, ln=False):
        super().__init__()
        self.I = nn.Parameter(torch.empty(1, num_inds, o))
        nn.init.xavier_uniform_(self.I)
        self.mab0 = MAB(o, i, o, heads, ln)
        self.mab1 = MAB(i, o, o, heads, ln)

    def forward(self, x):
        return self.mab1(x, self.mab0(self.I.repeat(x.size(0), 1, 1), x))


@op("isab", "seq", space={"out": [64, 32, 128], "heads": [4, 2, 1], "num_inds": [16, 8, 32], "ln": [0, 1]},
    tags={"attn", "block"}, source="juho-lee/set_transformer modules.py ISAB (Lee et al., ICML 2019)")  # fmt: skip
def _isab(dims, kind, out, heads, num_inds, ln):
    return ISAB(dims[-1], out, heads, num_inds, bool(ln))


class PMA(nn.Module):
    """Pooling by multihead attention with `num_seeds` learned seeds; the seeds are flattened."""

    def __init__(self, d, heads, num_seeds=1, ln=False):
        super().__init__()
        self.S = nn.Parameter(torch.empty(1, num_seeds, d))
        nn.init.xavier_uniform_(self.S)
        self.mab = MAB(d, d, d, heads, ln)

    def forward(self, x):
        return self.mab(self.S.repeat(x.size(0), 1, 1), x).flatten(1)


@op("pma", "seq", "vec", space={"heads": [4, 2, 1], "num_seeds": [1, 2, 4], "ln": [0, 1]}, tags={"adapt"},
    source="juho-lee/set_transformer modules.py PMA (Lee et al., ICML 2019), seeds flattened")  # fmt: skip
def _pma(dims, kind, heads, num_seeds, ln):
    return PMA(dims[-1], heads, num_seeds, bool(ln))


class AttentionPoolLatent(nn.Module):
    """timm AttentionPoolLatent (pool 'token', one latent query): attention of a learned query over
    the tokens, projection, then x + MLP(norm(x))."""

    def __init__(self, d, heads=8, mlp_ratio=4.0, norm=True):
        super().__init__()
        if d % heads:
            raise ValueError("attn_pool: heads must divide the width")
        self.num_heads, self.head_dim = heads, d // heads
        self.latent = nn.Parameter(torch.zeros(1, 1, d))
        nn.init.trunc_normal_(self.latent, std=d**-0.5)
        self.q, self.kv = nn.Linear(d, d), nn.Linear(d, 2 * d)
        self.proj = nn.Linear(d, d)
        self.norm = nn.LayerNorm(d) if norm else nn.Identity()
        self.mlp = nn.Module()
        self.mlp.fc1, self.mlp.fc2 = (
            nn.Linear(d, int(d * mlp_ratio)),
            nn.Linear(int(d * mlp_ratio), d),
        )

    def forward(self, x):
        b, n, c = x.shape
        q = (
            self.q(self.latent.expand(b, -1, -1))
            .reshape(b, 1, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        k, v = (
            self.kv(x)
            .reshape(b, n, 2, self.num_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        x = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, 1, c)
        x = self.proj(x)
        x = x + self.mlp.fc2(F.gelu(self.mlp.fc1(self.norm(x))))
        return x[:, 0]


@op("attn_pool", "seq", "vec", space={"heads": [8, 4, 2], "mlp_ratio": [4.0, 2.0], "norm": [1, 0]}, tags={"adapt"},
    source="timm.layers.AttentionPoolLatent 1.0.31 (MAP head of SigLIP / Beyer et al., arXiv:2205.01580)")  # fmt: skip
def _attn_pool(dims, kind, heads, mlp_ratio, norm):
    return AttentionPoolLatent(dims[-1], heads, mlp_ratio, bool(norm))


# Registration order is part of the zoo listing: the split-off ops follow the ones above.
from . import ops_more_img  # noqa: F401
