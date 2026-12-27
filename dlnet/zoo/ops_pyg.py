"""PyTorch Geometric layers on a dense adjacency (batch 1 of the graph track).

Same kind and layout as `ops_graph.py`: a sample is (N, F + N), node features then the adjacency row,
and every op returns new node features with the adjacency appended again. The adjacency is symmetric
and may carry edge weights; `a[i, j] > 0` means that j is a neighbour of i. Each layer is a dense
translation of the PyG layer of the same name (pyg-team/pytorch_geometric 2.6.1, MIT) and is compared
against it on the same weights in `scripts/verify_pyg.py`. Parameters carry the PyG names, so the
state dict maps one to one. Not translated: dropout, edge features, cached propagation, bipartite
inputs and the sparse/`SparseTensor` paths.

Paper axis per layer: Chebyshev spectral filters (Defferrard et al. 2016), topology adaptive
filters (Du et al. 2017), ARMA filters (Bianchi et al. 2019), higher-order GraphConv (Morris et al.
2019), residual gated graph convnets (Bresson & Laurent 2017), the unified message-passing
transformer (Shi et al. 2021), gated graph sequence networks (Li et al. 2016), simple spectral
graph convolution (Zhu & Koniusz 2021), attention-based GNN (Thekumparampil et al. 2018) and local
extremum pooling's LEConv (Ranjan et al. 2020).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .core import op
from .ops_graph import GraphLayer, _feat


def sym_norm(a, self_loops=False):
    """PyG `gcn_norm`: D^-1/2 A D^-1/2, optionally with unit self loops; isolated nodes give 0."""
    if self_loops:
        a = a * (1 - torch.eye(a.shape[-1], device=a.device, dtype=a.dtype))
        a = a + torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    d = a.sum(-1)
    d = torch.where(d > 0, d.clamp_min(1e-12).pow(-0.5), torch.zeros_like(d))
    return d.unsqueeze(-1) * a * d.unsqueeze(-2)


def _neighbours(a, self_loops=False):
    mask = a > 0
    if self_loops:
        mask = mask | torch.eye(a.shape[-1], device=a.device, dtype=torch.bool)
    return mask


def _masked_softmax(e, mask, dim):
    """Softmax over the masked entries; a row without any entry gives zeros (PyG: empty sum)."""
    fill = torch.finfo(e.dtype).min / 2 if e.is_floating_point() else -1e30
    w = torch.softmax(e.masked_fill(~mask, fill), dim=dim)
    return w * mask


class ChebConv(GraphLayer):
    """PyG ChebConv: sum_k lins[k](T_k(L~) x) + bias, L~ = -D^-1/2 A D^-1/2 (lambda_max = 2)."""

    def __init__(self, n, i, o, k):
        super().__init__(n)
        if k < 1:
            raise ValueError("cheb_conv: k must be at least 1")
        self.lins = nn.ModuleList(nn.Linear(i, o, bias=False) for _ in range(k))
        self.bias = nn.Parameter(torch.zeros(o))

    def nodes(self, h, a):
        lap = -sym_norm(a)
        t0 = h
        out = self.lins[0](t0)
        if len(self.lins) > 1:
            t1 = lap @ h
            out = out + self.lins[1](t1)
            for lin in self.lins[2:]:
                t0, t1 = t1, 2 * (lap @ t1) - t0
                out = out + lin(t1)
        return out + self.bias


class TAGConv(GraphLayer):
    """PyG TAGConv: sum_{k=0..K} lins[k](A_hat^k x) + bias, A_hat = D^-1/2 A D^-1/2."""

    def __init__(self, n, i, o, k):
        super().__init__(n)
        self.lins = nn.ModuleList(nn.Linear(i, o, bias=False) for _ in range(k + 1))
        self.bias = nn.Parameter(torch.zeros(o))

    def nodes(self, h, a):
        a_hat = sym_norm(a)
        out = self.lins[0](h)
        for lin in self.lins[1:]:
            h = a_hat @ h
            out = out + lin(h)
        return out + self.bias


class ARMAConv(GraphLayer):
    """PyG ARMAConv: the mean of `stacks` parallel recursions of `layers` steps
    x <- act(A_hat x W + x V + b), A_hat = D^-1/2 A D^-1/2 (no self loops)."""

    def __init__(self, n, i, o, stacks, layers, shared, nonlinearity="relu"):
        super().__init__(n)
        if stacks < 1 or layers < 1:
            raise ValueError("arma_conv: stacks and layers must be at least 1")
        self.layers, self.shared = layers, shared
        t = 1 if shared else layers
        # PyG always allocates `weight`, but a single layer never reads it: leave it out then
        self.weight = nn.Parameter(torch.empty(max(1, t - 1), stacks, o, o)) if layers > 1 else None
        self.init_weight = nn.Parameter(torch.empty(stacks, i, o))
        self.root_weight = nn.Parameter(torch.empty(t, stacks, i, o))
        self.bias = nn.Parameter(torch.zeros(t, stacks, 1, o))
        for p in (self.weight, self.init_weight, self.root_weight):
            if p is not None:
                self._glorot(p)
        self.act = nn.ReLU() if nonlinearity == "relu" else nn.Identity()

    @staticmethod
    def _glorot(p):
        bound = (6.0 / (p.size(-2) + p.size(-1))) ** 0.5
        nn.init.uniform_(p, -bound, bound)

    def nodes(self, h, a):
        a_hat = sym_norm(a).unsqueeze(1)  # b 1 n n
        x = h.unsqueeze(1)  # b 1 n f
        out = x
        for t in range(self.layers):
            w = self.init_weight if t == 0 else self.weight[0 if self.shared else t - 1]
            out = a_hat @ (out @ w)
            out = out + x @ self.root_weight[0 if self.shared else t]
            out = self.act(out + self.bias[0 if self.shared else t])
        return out.mean(1)


class GraphConv(GraphLayer):
    """PyG GraphConv (Morris et al.): lin_rel(sum_j w_ij x_j) + lin_root(x)."""

    def __init__(self, n, i, o):
        super().__init__(n)
        self.lin_rel = nn.Linear(i, o)
        self.lin_root = nn.Linear(i, o, bias=False)

    def nodes(self, h, a):
        return self.lin_rel(a @ h) + self.lin_root(h)


class ResGatedGraphConv(GraphLayer):
    """PyG ResGatedGraphConv: sum_j sigmoid(k_i + q_j) * v_j + lin_skip(x) + bias (edge weights are
    ignored, as in PyG: a neighbour is an entry > 0)."""

    def __init__(self, n, i, o):
        super().__init__(n)
        self.lin_key, self.lin_query, self.lin_value = (nn.Linear(i, o) for _ in range(3))
        self.lin_skip = nn.Linear(i, o, bias=False)
        self.bias = nn.Parameter(torch.zeros(o))

    def nodes(self, h, a):
        k, q, v = self.lin_key(h), self.lin_query(h), self.lin_value(h)
        gate = torch.sigmoid(k.unsqueeze(2) + q.unsqueeze(1))  # b i j f
        msg = (_neighbours(a).unsqueeze(-1) * gate * v.unsqueeze(1)).sum(2)
        return msg + self.lin_skip(h) + self.bias


class TransformerConv(GraphLayer):
    """PyG TransformerConv: multi-head dot-product attention over the neighbours (no self loop),
    out = skip(x) + sum_j softmax_j(q_i . k_j / sqrt(C)) v_j, optionally gated by `beta`."""

    def __init__(self, n, i, o, heads, concat, beta):
        super().__init__(n)
        if concat and o % heads:
            raise ValueError("transformer_conv: heads must divide out when concatenating")
        self.heads, self.concat = heads, concat
        c = o // heads if concat else o
        self.c = c
        self.lin_key, self.lin_query, self.lin_value = (nn.Linear(i, heads * c) for _ in range(3))
        self.lin_skip = nn.Linear(i, heads * c if concat else c)
        self.lin_beta = nn.Linear(3 * (heads * c if concat else c), 1, bias=False) if beta else None

    def nodes(self, h, a):
        b, n, _ = h.shape
        q = self.lin_query(h).view(b, n, self.heads, self.c)
        k = self.lin_key(h).view(b, n, self.heads, self.c)
        v = self.lin_value(h).view(b, n, self.heads, self.c)
        e = torch.einsum("bihc,bjhc->bijh", q, k) / self.c**0.5
        alpha = _masked_softmax(e, _neighbours(a).unsqueeze(-1), 2)
        out = torch.einsum("bijh,bjhc->bihc", alpha, v)
        out = out.reshape(b, n, -1) if self.concat else out.mean(2)
        skip = self.lin_skip(h)
        if self.lin_beta is None:
            return out + skip
        gate = torch.sigmoid(self.lin_beta(torch.cat([out, skip, out - skip], -1)))
        return gate * skip + (1 - gate) * out


class GatedGraphConv(GraphLayer):
    """PyG GatedGraphConv (Li et al.): `layers` steps of x <- GRU(A (x W_l), x); the input is
    zero-padded to the output width."""

    def __init__(self, n, i, o, layers):
        super().__init__(n)
        if layers < 1:
            raise ValueError("gated_graph_conv: layers must be at least 1")
        if i > o:
            raise ValueError("gated_graph_conv: the output width must be at least the input width")
        self.o, self.layers = o, layers
        self.weight = nn.Parameter(torch.empty(layers, o, o))
        bound = (6.0 / (2 * o)) ** 0.5
        nn.init.uniform_(self.weight, -bound, bound)
        self.rnn = nn.GRUCell(o, o)

    def nodes(self, h, a):
        b, n, f = h.shape
        x = F.pad(h, (0, self.o - f))
        for step in range(self.layers):
            m = a @ (x @ self.weight[step])
            x = self.rnn(m.reshape(b * n, -1), x.reshape(b * n, -1)).view(b, n, -1)
        return x


class SSGConv(GraphLayer):
    """PyG SSGConv: lin(alpha x + (1 - alpha) / K sum_{k=1..K} A_hat^k x), A_hat with self loops."""

    def __init__(self, n, i, o, alpha, k):
        super().__init__(n)
        if k < 1:
            raise ValueError("ssg_conv: k must be at least 1")
        self.alpha, self.k = alpha, k
        self.lin = nn.Linear(i, o)

    def nodes(self, h, a):
        a_hat = sym_norm(a, self_loops=True)
        out, x = self.alpha * h, h
        for _ in range(self.k):
            x = a_hat @ x
            out = out + (1 - self.alpha) / self.k * x
        return self.lin(out)


class AGNNConv(GraphLayer):
    """PyG AGNNConv: attention from the cosine of the raw features,
    out_i = sum_j softmax_j(beta cos(x_i, x_j)) x_j over the neighbours and i itself."""

    def __init__(self, n):
        super().__init__(n)
        self.beta = nn.Parameter(torch.ones(1))

    def nodes(self, h, a):
        xn = F.normalize(h, p=2.0, dim=-1)
        e = self.beta * (xn @ xn.transpose(-1, -2))
        return _masked_softmax(e, _neighbours(a, True), 2) @ h


class LEConv(GraphLayer):
    """PyG LEConv (ASAP local extremum convolution): sum_j w_ij (lin1 x_j - lin2 x_i) + lin3 x_i."""

    def __init__(self, n, i, o):
        super().__init__(n)
        self.lin1 = nn.Linear(i, o)
        self.lin2 = nn.Linear(i, o, bias=False)
        self.lin3 = nn.Linear(i, o)

    def nodes(self, h, a):
        deg = a.sum(-1, keepdim=True)
        return a @ self.lin1(h) - deg * self.lin2(h) + self.lin3(h)


_SRC = "torch_geometric {} 2.6.1 (pyg-team/pytorch_geometric, MIT), dense adjacency"


@op("cheb_conv", "graph", space={"out": [32, 64, 16], "k": [3, 2, 4]}, tags={"block"},
    source=_SRC.format("ChebConv"))  # fmt: skip
def _cheb(dims, kind, out, k):
    n, f = _feat(dims)
    return ChebConv(n, f, out, k)


@op("tag_conv", "graph", space={"out": [32, 64, 16], "k": [3, 2, 4]}, tags={"block"},
    source=_SRC.format("TAGConv"))  # fmt: skip
def _tag(dims, kind, out, k):
    n, f = _feat(dims)
    return TAGConv(n, f, out, k)


@op("arma_conv", "graph", space={"out": [32, 64, 16], "stacks": [2, 1, 3], "layers": [1, 2, 3], "shared": [False, True], "act": ["relu", "identity"]}, tags={"block"},
    source=_SRC.format("ARMAConv"))  # fmt: skip
def _arma(dims, kind, out, stacks, layers, shared, act):
    n, f = _feat(dims)
    return ARMAConv(n, f, out, stacks, layers, shared, act)


@op("graph_conv", "graph", space={"out": [32, 64, 16]}, tags={"block"},
    source=_SRC.format("GraphConv"))  # fmt: skip
def _graph_conv(dims, kind, out):
    n, f = _feat(dims)
    return GraphConv(n, f, out)


@op("res_gated_graph_conv", "graph", space={"out": [32, 64, 16]}, tags={"block"},
    source=_SRC.format("ResGatedGraphConv"))  # fmt: skip
def _res_gated(dims, kind, out):
    n, f = _feat(dims)
    return ResGatedGraphConv(n, f, out)


@op("transformer_conv", "graph", space={"out": [32, 64, 16], "heads": [2, 1, 4], "concat": [True, False], "beta": [False, True]}, tags={"block"},
    source=_SRC.format("TransformerConv"))  # fmt: skip
def _transformer(dims, kind, out, heads, concat, beta):
    n, f = _feat(dims)
    return TransformerConv(n, f, out, heads, concat, beta)


@op("gated_graph_conv", "graph", space={"out": [32, 64, 16], "layers": [2, 1, 3]}, tags={"block"},
    source=_SRC.format("GatedGraphConv"))  # fmt: skip
def _gated(dims, kind, out, layers):
    n, f = _feat(dims)
    return GatedGraphConv(n, f, max(out, f), layers)


@op("ssg_conv", "graph", space={"out": [32, 64, 16], "alpha": [0.1, 0.05, 0.2], "k": [2, 1, 3]}, tags={"block"},
    source=_SRC.format("SSGConv"))  # fmt: skip
def _ssg(dims, kind, out, alpha, k):
    n, f = _feat(dims)
    return SSGConv(n, f, out, alpha, k)


@op("agnn_conv", "graph", space={}, tags={"block"},
    source=_SRC.format("AGNNConv"))  # fmt: skip
def _agnn(dims, kind):
    _feat(dims)
    return AGNNConv(dims[0])


@op("le_conv", "graph", space={"out": [32, 64, 16]}, tags={"block"},
    source=_SRC.format("LEConv"))  # fmt: skip
def _le(dims, kind, out):
    n, f = _feat(dims)
    return LEConv(n, f, out)
