"""The nn.Module building blocks of a compiled zoo network: residual / gated / parallel / shared /
mixture-of-experts / graph combinators, the output `Head` and `ZooNet`.

Split out of core.py (which keeps the registry, the static shape checker and the spec compiler);
the names stay importable from there.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class Residual(nn.Module):
    def __init__(self, body, proj=None, drop_path=0.0):
        super().__init__()
        if not 0 <= drop_path < 1:
            raise ValueError(f"res: drop_path must be in [0, 1), got {drop_path}")
        self.body, self.proj, self.p = body, proj, drop_path

    def forward(self, x):
        y = self.body(x)
        if self.training and self.p > 0:  # stochastic depth (Huang et al., arXiv:1603.09382)
            keep = (torch.rand(y.shape[0], *[1] * (y.dim() - 1), device=y.device) >= self.p).to(y)
            y = y * keep / (1 - self.p)
        return (x if self.proj is None else self.proj(x)) + y


class GatedFusion(nn.Module):
    """Gated fusion of two vectors: g * A(a) + (1 - g) * B(b), g = sigmoid(W [a, b]) (earlier HSI `Gated`)."""

    def __init__(self, da, db, d):
        super().__init__()
        self.a, self.b, self.g = nn.Linear(da, d), nn.Linear(db, d), nn.Linear(da + db, d)

    def forward(self, a, b):
        g = torch.sigmoid(self.g(torch.cat([a, b], 1)))
        return g * self.a(a) + (1 - g) * self.b(b)


class Par(nn.Module):
    def __init__(self, branches, merge, dim, gated=None):
        super().__init__()
        self.branches, self.merge, self.dim, self.fuse = nn.ModuleList(branches), merge, dim, gated
        if merge == "gate":
            self.w = nn.Parameter(torch.zeros(len(branches)))

    def forward(self, x):
        ys = [b(x) for b in self.branches]
        if self.merge == "gated":
            return self.fuse(*ys)
        if self.merge == "concat":
            return torch.cat(ys, self.dim)
        if self.merge == "sum":
            return sum(ys)
        w = torch.softmax(self.w, 0)  # "gate": learned convex combination of the branches
        return sum(wi * y for wi, y in zip(w, ys, strict=True))


class Shared(nn.Module):
    def __init__(self, body, n):
        super().__init__()
        self.body, self.n = body, n

    def forward(self, x):
        for _ in range(self.n):
            x = self.body(x)
        return x


class MoE(nn.Module):
    """Mixture of experts (paper 2302.11529: learned routing + aggregation of functions).

    soft:    sum_e softmax(g(x))_e * expert_e(x)
    topk:    the same with all but the k largest gate logits set to -inf before the softmax
    product: product of experts for vector outputs: sum_e log_softmax(expert_e(x))
    Method of yamsgithub/modular_deep_learning (soft = their expectation model, topk = top-k model);
    re-implemented for any tensor kind and mixing outputs as they are, not after a softmax.
    """

    def __init__(self, experts, gate_in, mode="soft", k=2):
        super().__init__()
        if mode == "topk" and k < 1:
            raise ValueError(f"moe: top-k routing needs k >= 1, got {k}")
        self.experts, self.mode, self.k = nn.ModuleList(experts), mode, k
        self.gate = None if mode == "product" else nn.Linear(gate_in, len(experts))
        self.gate_probs = None

    def forward(self, x):
        y = torch.stack([e(x) for e in self.experts], 1)  # (B, E, ...)
        if self.mode == "product":
            return torch.log_softmax(y, -1).sum(1)
        if x.dim() == 2:
            g = x
        elif self._seq:
            g = x.mean(1)
        else:
            g = x.mean(tuple(range(2, x.dim())))
        logits = self.gate(g)
        if self.mode == "topk" and self.k < logits.shape[1]:
            keep = torch.topk(logits, self.k, 1).indices
            mask = torch.ones_like(logits, dtype=torch.bool).scatter(1, keep, False)
            logits = logits.masked_fill(mask, float("-inf"))
        p = torch.softmax(logits, 1)
        self.gate_probs = p.detach()
        return (p.view(*p.shape, *[1] * (y.dim() - 2)) * y).sum(1)

    _seq = False


class Graph(nn.Module):
    """A directed acyclic graph of blocks, as drawn in a paper: every node reads the output of one
    earlier node, or merges several. Written by `{"op": "graph", "nodes": [{"id", "from", "op", ...},
    ...], "out": id}` (dlnet/paper.py). Merges (ops_prim.MERGES): add, mul, sub, div, maximum,
    minimum (broadcasting), concat / stack on an axis, matmul, attention (scaled dot-product), mha
    (torch.nn.MultiheadAttention), where. A `param` node has no input: a learned tensor.

    `wiring[i] = (how, sources)`: how is "op" (mods[i] applied to its one source), "merge"
    (mods[i] applied to all its sources) or "param" (mods[i] alone); a source is the index of an
    earlier node, -1 for the input of the graph."""

    def __init__(self, mods, wiring, axis=1, out=-1):
        super().__init__()
        self.mods = nn.ModuleList([nn.Identity() if m is None else m for m in mods])
        self.wiring, self.axis, self.out = [(h, tuple(s)) for h, s in wiring], axis, out

    def forward(self, x):
        n = len(self.wiring)
        last = list(
            range(n)
        )  # the node after which each output is no longer read (memory: free it then)
        for i, (_, src) in enumerate(self.wiring):
            for j in src:
                if j >= 0:
                    last[j] = i
        last[self.out if self.out >= 0 else n + self.out] = n
        ys = []
        for k, (m, (how, src)) in enumerate(zip(self.mods, self.wiring, strict=True)):
            xs = [x if i < 0 else ys[i] for i in src]
            for i in src:
                if i >= 0 and last[i] == k:
                    ys[i] = None
            if how == "param":
                ys.append(m())
            elif how == "merge":
                ys.append(m(*xs))
            else:
                ys.append(m(xs[0]))
            if last[k] == k:  # read by no later node (and not the output)
                ys[k] = None
        return ys[self.out]


class Head(nn.Module):
    """Global pooling + dropout + linear (cls), a 1x1 convolution per pixel (dense), one output
    layer per ensemble member (ensemble: TabM, arXiv:2410.24210), or a super-resolution upsampler
    (sr2, sr3, sr4, ...: 3x3 convolution to out_dim * r^2 channels, pixel shuffle by r (ESPCN, Shi
    et al. 2016), plus the bicubic upsampling of the input as global residual (VDSR, Kim et al. 2016),
    or the image that the module `base` makes of the input, as iterative back-projection does),
    or the fusion head (`fuse`: the same zero-initialised 3x3 convolution on the high-resolution grid,
    plus the first `out_dim` channels of the packed input [upsampled HSI | MSI] as global residual).

    `task` (classification, regression, multilabel) says how an ensemble head combines its members
    in evaluation, as the official TabM code does (yandex-research/tabm, example.ipynb): the mean of
    the predictions for regression, the mean of the probabilities for classification (returned as
    log probability). Multilabel is one binary classification per label: the mean of the sigmoid
    probabilities, returned as logit. None (a config written before 2.19.2): one output is a
    regression, several are class scores."""

    TASKS = (None, "classification", "regression", "multilabel")

    def __init__(self, kind, dims, out_dim, mode="cls", dropout=0.0, task=None, base=None):
        super().__init__()
        self.kind, self.mode, self.task = kind, mode, task
        self.base = base
        if mode.startswith("sr"):
            if kind != "map":
                raise ValueError("super-resolution needs a map feature")
            self.mode, self.scale = "sr", int(mode[2:])
            conv = nn.Conv2d(dims[0], out_dim * self.scale**2, 3, padding=1)
            # zero start: the untrained network IS bicubic interpolation and training only adds detail
            # (a random start was 8 dB below bicubic after 10 epochs on Salinas x2, 0.9 dB after 60)
            nn.init.zeros_(conv.weight)
            nn.init.zeros_(conv.bias)
            self.f = nn.Sequential(conv, nn.PixelShuffle(self.scale))
            return
        if mode == "fuse":
            if kind != "map":
                raise ValueError("fusion needs a map feature")
            self.f = nn.Conv2d(dims[0], out_dim, 3, padding=1)
            nn.init.zeros_(self.f.weight)  # the untrained network IS the upsampled HSI
            nn.init.zeros_(self.f.bias)
            return
        if mode == "ensemble":
            # tabm.LinearEnsemble: k separate linear layers on the k member representations (k, d).
            # Training: (B, k, out), one loss per member (core.Trainer); eval: see `task` above.
            if kind != "seq":
                raise ValueError("an ensemble head needs (members, features)")
            if task not in self.TASKS:
                raise ValueError(f"ensemble head: unknown task {task!r}, one of {self.TASKS[1:]}")
            k, d = dims
            b = d**-0.5
            self.drop = nn.Dropout(dropout)
            self.weight = nn.Parameter(torch.empty(k, d, out_dim).uniform_(-b, b))
            self.bias = nn.Parameter(torch.empty(k, out_dim).uniform_(-b, b))
            self.k = k
            return
        if mode == "dense":
            if kind != "map":
                raise ValueError("dense prediction needs a map feature")
            self.f = nn.Sequential(nn.Dropout2d(dropout), nn.Conv2d(dims[0], out_dim, 1))
        else:
            feat = dims[1] if kind == "seq" else dims[0]
            self.f = nn.Sequential(nn.Dropout(dropout), nn.Linear(feat, out_dim))

    def forward(self, x, size=None, inp=None):
        if self.mode == "fuse":
            return self.f(x) + inp[:, : self.f.out_channels]
        if self.mode == "sr":
            if self.base is not None:
                return self.f(x) + self.base(inp)
            up = nn.functional.interpolate(
                inp, scale_factor=self.scale, mode="bicubic", align_corners=False
            )
            return self.f(x) + up
        if self.mode == "ensemble":
            y = (self.drop(x).transpose(0, 1) @ self.weight).transpose(
                0, 1
            ) + self.bias  # (B, k, out)
            if self.training:
                return y
            if self.task == "multilabel":  # logit(mean p) = log(sum p) - log(sum (1 - p))
                log_p, log_q = nn.functional.logsigmoid(y), nn.functional.logsigmoid(-y)
                return torch.logsumexp(log_p, 1) - torch.logsumexp(log_q, 1)
            if self.task == "regression" or y.shape[-1] == 1:
                return y.mean(1)
            return torch.logsumexp(torch.log_softmax(y, -1), 1) - math.log(self.k)  # log mean prob
        if self.mode == "dense":
            y = self.f(x)
            return nn.functional.interpolate(y, size=size, mode="bilinear", align_corners=False) \
                if size is not None and y.shape[-2:] != size else y  # fmt: skip
        if self.kind == "seq":
            x = x.mean(1)
        elif self.kind != "vec" and x.dim() > 2:  # mean(()) would reduce every axis, the batch too
            x = x.mean(tuple(range(2, x.dim())))
        return self.f(x)


class ZooNet(nn.Module):
    def __init__(self, body, head, in_dims, kl_weight=0.0):
        super().__init__()
        self.body, self.head, self.size, self.kl_weight = body, head, tuple(in_dims[-2:]), kl_weight
        # members of an ensemble head: in training the output is (B, k, out), one loss per member
        self.ensemble_k = head.k if head.mode == "ensemble" else 0

    def kl_loss(self):
        """Sum of the KL terms stored by variational modules in the last training forward pass (0 if none)."""
        kls = [m.last_kl for m in self.modules() if getattr(m, "last_kl", None) is not None]
        return sum(kls) if kls else None

    def balance_loss(self):
        """Sum of the (already weighted) balancing losses that mixture-of-experts layers stored in the
        last training forward pass (None if there are none): the trainer adds it to the loss."""
        aux = [
            m.aux_loss
            for m in self.modules()
            if isinstance(getattr(m, "aux_loss", None), torch.Tensor)
        ]
        return sum(aux) if aux else None

    def forward(self, x):
        z = self.body(x)
        if self.head.mode in ("sr", "fuse"):
            return self.head(z, inp=x)
        return self.head(z, x.shape[-2:]) if self.head.mode == "dense" else self.head(z)
