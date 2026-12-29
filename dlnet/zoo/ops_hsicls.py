"""Building blocks for hyperspectral image CLASSIFICATION (pure PyTorch, no CUDA-only kernel).

Four blocks, each a distinct axis (agent.md 13.6, upgrade/v2.12.0.md scope 8, `hsi-modules`):

  vss_block     VMamba (Liu et al., arXiv:2401.10166): SS2D, the 2-D selective scan over FOUR scan
                paths (rows, columns, and both reversed: "cross-scan"), merged by summation, inside
                the VSS block (SS2D + MLP, each pre-LayerNorm with a residual). Axis: spatial
                mixing of a (C, H, W) map by a state-space scan instead of convolution/attention.
  vim_block     Vision Mamba (Zhu et al., arXiv:2401.09417): the BIDIRECTIONAL Mamba block
                (`bimamba_type = "v2"`): a forward and a backward scan with their own conv, x_proj,
                dt_proj, A and D, sharing in_proj/out_proj, outputs summed (and halved:
                `if_divide_out`). Axis: non-causal sequence mixing by a state-space model, on any
                token sequence (band tokens or pixel tokens).
  gse_embed +   SpectralFormer (Hong et al., IEEE TGRS 2022, arXiv:2107.02988): group-wise spectral
  caf_encoder   embedding (every band token holds the patch of that band and of its neighbouring
                bands, wrapped around) and the cross-layer adaptive fusion (a learned 1x2 mix of
                the current features with the input of the layer two blocks earlier). Axis: spectral
                locality in the token, and a skip across blocks.
  moe_ffn       Sparse mixture of experts as the feed-forward layer of a token sequence: per-token
                top-k routing, Shazeer et al. 2017 (arXiv:1701.06538: noisy top-k gating, importance
                and load losses) or Switch Transformers (Fedus et al. 2021, arXiv:2101.03961:
                softmax router, loss N * sum_i f_i P_i). The balancing loss is stored in
                `aux_loss` and `ZooNet.balance_loss()` hands it to the trainer (core.py). Axis:
                conditional computation per token. The older `moe` combinator routes one gate per
                SAMPLE over whole sub-networks and has no balancing loss: it is not this.

Sources and licences are in THIRD_PARTY.md. VMamba (MIT) and Vim (Apache-2.0) are cross-checked
against their official code by `scripts/verify_hsicls.py`; SpectralFormer has no licence file, so it
is written from the paper and only RUN (never copied) by that script; the MoE has no official
PyTorch code and is checked against closed forms of its formulas (tests/test_hsicls.py).

Cost: the scans are sequential Python loops (length H*W for SS2D, the token count for Vim): a block
refuses sequences longer than `MAMBA_MAX_LEN` and reports its scan work to `cost.model_cost`
(`ops_seq.note_scan_flops`: the FLOP counter does not see the recurrence);
`Trainer.probe_epoch_seconds` measures the real time per epoch for budgeted searches.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .core import op
from .numeric import safe_eps
from .ops_seq import MAMBA_MAX_LEN, RMSNorm, selective_scan


def _check_scan_len(length: int, what: str) -> None:
    if length > MAMBA_MAX_LEN:
        raise ValueError(
            f"{what}: the selective scan is sequential, length {length} > {MAMBA_MAX_LEN} "
            "(reduce the patch size or the number of bands, e.g. with PCA)"
        )


def _dt_bias(d_inner: int, dt_min=0.001, dt_max=0.1, dt_floor=1e-4) -> torch.Tensor:
    """Inverse softplus of dt drawn log-uniformly in [dt_min, dt_max] (mamba / VMamba / Vim init)."""
    dt = torch.exp(
        torch.rand(d_inner) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
    ).clamp(min=dt_floor)
    return dt + torch.log(-torch.expm1(-dt))


# ----------------------------------------------------------------------------- VMamba


class SS2D(nn.Module):
    """VMamba SS2D (MzeroMiko/VMamba `SS2Dv0`, forward_type "v0"), channel-last (b, h, w, d).

    in_proj -> (x, z); x: depthwise 3x3 conv, SiLU; four scans (row-major, column-major, and both
    reversed) each with its own x_proj / dt_proj / A / D; the four outputs are put back in image
    order and summed; LayerNorm; times SiLU(z); out_proj.
    """

    K = 4

    def __init__(self, d_model, d_state=16, ssm_ratio=2.0, d_conv=3):
        super().__init__()
        self.d_inner, self.d_state = int(ssm_ratio * d_model), d_state
        self.dt_rank = math.ceil(d_model / 16)
        self.in_proj = nn.Linear(d_model, 2 * self.d_inner, bias=False)
        self.conv2d = nn.Conv2d(
            self.d_inner, self.d_inner, d_conv, padding=(d_conv - 1) // 2, groups=self.d_inner
        )
        r, n, d, k = self.dt_rank, d_state, self.d_inner, self.K
        self.x_proj_weight = nn.Parameter(torch.empty(k, r + 2 * n, d))
        for w in self.x_proj_weight:  # nn.Linear default init, one per direction
            nn.init.kaiming_uniform_(w, a=math.sqrt(5))
        std = r**-0.5
        self.dt_projs_weight = nn.Parameter(torch.empty(k, d, r).uniform_(-std, std))
        self.dt_projs_bias = nn.Parameter(torch.stack([_dt_bias(d) for _ in range(k)]))
        self.A_logs = nn.Parameter(
            torch.log(torch.arange(1, n + 1, dtype=torch.float32)).repeat(k * d, 1)
        )
        self.Ds = nn.Parameter(torch.ones(k * d))
        self.out_norm = nn.LayerNorm(d)
        self.out_proj = nn.Linear(d, d_model, bias=False)

    def forward(self, x):
        b, h, w, _ = x.shape
        length, k, d, n = h * w, self.K, self.d_inner, self.d_state
        x, z = self.in_proj(x).chunk(2, -1)
        z = F.silu(z)
        x = F.silu(self.conv2d(x.permute(0, 3, 1, 2)))  # (b, d, h, w)
        hw = torch.stack([x.reshape(b, d, length), x.transpose(2, 3).reshape(b, d, length)], 1)
        xs = torch.cat([hw, hw.flip(-1)], 1)  # (b, 4, d, l): the cross-scan
        dbl = torch.einsum("bkdl,kcd->bkcl", xs, self.x_proj_weight)
        dts, bs, cs = dbl.split([self.dt_rank, n, n], 2)
        dts = torch.einsum("bkrl,kdr->bkdl", dts, self.dt_projs_weight)
        delta = F.softplus(dts + self.dt_projs_bias.view(1, k, d, 1)).reshape(b, k * d, length)
        y = selective_scan(
            xs.reshape(b, k * d, length), delta, -torch.exp(self.A_logs), bs, cs, self.Ds
        ).view(b, k, d, length)
        inv = y[:, 2:].flip(-1)  # the reversed scans, back in forward order
        wh = y[:, 1].reshape(b, d, w, h).transpose(2, 3).reshape(b, d, length)
        inv_wh = inv[:, 1].reshape(b, d, w, h).transpose(2, 3).reshape(b, d, length)
        y = (y[:, 0] + inv[:, 0] + wh + inv_wh).transpose(1, 2)  # (b, l, d)
        y = self.out_norm(y).view(b, h, w, d) * z
        return self.out_proj(y)


class VSSBlock(nn.Module):
    """VMamba VSSBlock on a (b, c, h, w) map: x + SS2D(LN x), then x + MLP(LN x) (GELU, ratio)."""

    def __init__(self, c, d_state, ssm_ratio, mlp_ratio):
        super().__init__()
        self.norm, self.op = nn.LayerNorm(c), SS2D(c, d_state, ssm_ratio)
        self.mlp_branch = mlp_ratio > 0
        if self.mlp_branch:
            self.norm2 = nn.LayerNorm(c)
            self.mlp = nn.Sequential(
                nn.Linear(c, int(c * mlp_ratio)), nn.GELU(), nn.Linear(int(c * mlp_ratio), c)
            )

    def forward(self, x):
        x = x.permute(0, 2, 3, 1)
        x = x + self.op(self.norm(x))
        if self.mlp_branch:
            x = x + self.mlp(self.norm2(x))
        return x.permute(0, 3, 1, 2)


@op("vss_block", "map", space={"d_state": [16, 8], "ssm_ratio": [2.0, 1.0], "mlp_ratio": [4.0, 2.0, 0.0]},
    tags={"block"}, source="MzeroMiko/VMamba vmamba.py SS2D (SS2Dv0, forward_type v0) + VSSBlock; selective scan = DLNet's PyTorch scan (no CUDA/Triton kernel)")  # fmt: skip
def _vss(dims, kind, d_state, ssm_ratio, mlp_ratio):
    c, h, w = dims
    _check_scan_len(h * w, "vss_block")
    if int(ssm_ratio * c) < 1:
        raise ValueError("ssm_ratio * channels must be at least 1")
    return VSSBlock(c, d_state, ssm_ratio, mlp_ratio)


# ----------------------------------------------------------------------------- Vision Mamba


class _Direction(nn.Module):
    """One scan direction of Vim: depthwise causal conv, x_proj, dt_proj, A, D (no in/out proj)."""

    def __init__(self, d_inner, d_state, d_conv, dt_rank):
        super().__init__()
        self.d_state, self.dt_rank = d_state, dt_rank
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner, padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, dt_rank + 2 * d_state, bias=False)
        self.dt_proj = nn.Linear(dt_rank, d_inner, bias=True)
        std = dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -std, std)
        with torch.no_grad():
            self.dt_proj.bias.copy_(_dt_bias(d_inner))
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32).repeat(d_inner, 1))
        )
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x, z):  # (b, d, l) each; returns the gated scan output (b, d, l)
        x = F.silu(self.conv1d(x)[..., : x.shape[-1]])
        dt, bm, cm = self.x_proj(x.transpose(1, 2)).split(
            [self.dt_rank, self.d_state, self.d_state], -1
        )
        delta = F.softplus(self.dt_proj(dt).transpose(1, 2))
        y = selective_scan(
            x, delta, -torch.exp(self.A_log), bm.transpose(1, 2), cm.transpose(1, 2), self.D
        )
        return y * F.silu(z)


class VimMixer(nn.Module):
    """Vision Mamba bidirectional mixer (hustvl/Vim `Mamba(bimamba_type="v2")`)."""

    def __init__(self, d, d_state=16, d_conv=4, expand=2, divide_out=True):
        super().__init__()
        self.d_inner, self.divide_out = expand * d, divide_out
        rank = math.ceil(d / 16)
        self.in_proj = nn.Linear(d, 2 * self.d_inner, bias=False)
        self.fwd = _Direction(self.d_inner, d_state, d_conv, rank)
        self.bwd = _Direction(self.d_inner, d_state, d_conv, rank)
        self.out_proj = nn.Linear(self.d_inner, d, bias=False)

    def forward(self, h):  # (b, l, d)
        x, z = self.in_proj(h).transpose(1, 2).chunk(2, 1)
        y = self.fwd(x, z) + self.bwd(x.flip(-1), z.flip(-1)).flip(-1)
        y = y.transpose(1, 2)
        return self.out_proj(y / 2 if self.divide_out else y)


class VimBlock(nn.Module):
    """x + VimMixer(RMSNorm x): the residual stream of Vim's Block without the fused add-norm."""

    def __init__(self, d, d_state, d_conv, expand, divide_out):
        super().__init__()
        self.norm, self.mixer = RMSNorm(d), VimMixer(d, d_state, d_conv, expand, divide_out)

    def forward(self, x):
        return x + self.mixer(self.norm(x))


@op("vim_block", "seq", space={"d_state": [16, 8], "d_conv": [4, 3], "expand": [2, 1], "divide_out": [1, 0]},
    tags={"block"}, source="hustvl/Vim mamba_simple.Mamba (bimamba_type v2, if_divide_out) + Block (pre-RMSNorm, residual); selective scan = selective_scan_ref form, no CUDA kernel")  # fmt: skip
def _vim(dims, kind, d_state, d_conv, expand, divide_out):
    _check_scan_len(dims[0], "vim_block")
    return VimBlock(dims[1], d_state, d_conv, expand, bool(divide_out))


# ----------------------------------------------------------------------------- SpectralFormer


class GroupSpectralEmbed(nn.Module):
    """Group-wise spectral embedding (SpectralFormer, sec. III-B): (b, bands, h, w) -> (b, bands, dim).

    The token of band t is the flattened patch of band t and of its (group - 1) / 2 neighbours on
    each side (circular wrap-around at the ends), blocks ordered -1, -2, ..., -g', 0, +1, ..., +g',
    projected by one linear layer. group = 1 is the plain "one band, one token" ViT embedding.
    """

    def __init__(self, pixels, group, dim):
        super().__init__()
        half = group // 2
        self.shifts = [-i for i in range(1, half + 1)] + [0] + list(range(1, half + 1))
        self.proj = nn.Linear(group * pixels, dim)

    def forward(self, x):
        flat = x.flatten(2)  # (b, bands, h * w)
        # out[t] = x[(t + s) mod bands]
        tokens = torch.cat([torch.roll(flat, -s, 1) for s in self.shifts], -1)
        return self.proj(tokens)


@op("gse_embed", "map", "seq", space={"dim": [64, 32, 128], "group": [3, 1, 5]}, tags={"adapt", "stem"},
    source="SpectralFormer (Hong et al., IEEE TGRS 2022, arXiv:2107.02988) group-wise spectral embedding, written from the paper (danfenghong/IEEE_TGRS_SpectralFormer has no licence file)")  # fmt: skip
def _gse(dims, kind, dim, group):
    if group % 2 == 0:
        raise ValueError("gse_embed: the band group must be odd (centre band + equal neighbours)")
    return GroupSpectralEmbed(dims[1] * dims[2], group, dim)


class _SFAttention(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.h = heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out = nn.Sequential(nn.Linear(d, d), nn.Dropout(dropout))

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = (
            z.view(b, t, self.h, d // self.h).transpose(1, 2) for z in self.qkv(x).chunk(3, -1)
        )
        y = F.scaled_dot_product_attention(q, k, v)
        return self.out(y.transpose(1, 2).reshape(b, t, d))


class _SFLayer(nn.Module):
    """Pre-LN attention and feed-forward, each with a residual (SpectralFormer `Transformer.layers`)."""

    def __init__(self, d, heads, mlp_dim, dropout):
        super().__init__()
        self.norm1, self.attn = nn.LayerNorm(d), _SFAttention(d, heads, dropout)
        self.norm2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(
            nn.Linear(d, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, d),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class CAFEncoder(nn.Module):
    """Transformer encoder with the cross-layer adaptive fusion (CAF) of SpectralFormer.

    Before layer l >= 2 the features are replaced by a learned 1 x 2 mix of themselves and of the
    INPUT of layer l - 2: `Conv2d(tokens, tokens, (1, 2))` over the stacked pair, so every output
    token is a weighted sum of both tensors at all token positions. caf = 0 gives the plain
    encoder ("ViT" mode of the paper). Fewer than 3 layers have nothing to fuse.
    """

    def __init__(self, d, tokens, depth, heads, mlp_dim, dropout, caf):
        super().__init__()
        self.layers = nn.ModuleList(_SFLayer(d, heads, mlp_dim, dropout) for _ in range(depth))
        self.skipcat = nn.ModuleList(
            nn.Conv2d(tokens, tokens, (1, 2)) for _ in range(max(depth - 2, 0) if caf else 0)
        )

    def forward(self, x):
        inputs = []
        for i, layer in enumerate(self.layers):
            inputs.append(x)
            if self.skipcat and i > 1:
                pair = torch.stack([x, inputs[i - 2]], 3)  # (b, t, d, 2)
                x = self.skipcat[i - 2](pair).squeeze(3)
            x = layer(x)
        return x


@op("caf_encoder", "seq", space={"depth": [3, 5, 2], "heads": [4, 2, 8], "mlp_dim": [64, 8, 128],
    "dropout": [0.1, 0.0], "caf": [1, 0]}, tags={"block"},
    source="SpectralFormer (arXiv:2107.02988) transformer with CAF (mode 'CAF'), written from the paper (no licence file in danfenghong/IEEE_TGRS_SpectralFormer)")  # fmt: skip
def _caf(dims, kind, depth, heads, mlp_dim, dropout, caf):
    t, d = dims
    if d % heads:
        raise ValueError("caf_encoder: heads must divide the feature size")
    if caf and depth > 2 and t > 1024:
        raise ValueError("caf_encoder: the fusion conv has tokens^2 weights, too many tokens")
    return CAFEncoder(d, t, depth, heads, mlp_dim, dropout, bool(caf))


# ----------------------------------------------------------------------------- mixture of experts


def cv_squared(x: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """Squared coefficient of variation (Shazeer et al. 2017, eq. 7 and 11), 0 for one element.

    As the reference `cv_squared` of tensor2tensor: the POPULATION variance (divided by N, not by
    N - 1) over mean^2 + eps (BUG-040: the unbiased variance made the losses N / (N - 1) too large).
    """
    if x.numel() <= 1:
        return x.new_zeros(())
    return x.float().var(unbiased=False) / (x.float().mean() ** 2 + eps)


def switch_balance(probs: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """Switch Transformers eq. 4-6: N * sum_i f_i P_i.

    probs (T, N): softmax router; chosen (T, k): routed experts. f_i is the share of the T * k
    assignments sent to expert i (the fraction of tokens for k = 1), P_i the mean router probability.
    A uniform router with uniform assignments gives 1, a collapsed one (every token to one expert
    with probability 1) gives N. 1 is the value for balance, not a lower bound: when f and P
    disagree (an expert that receives few tokens carries a high mean probability) the product
    can fall below 1, e.g. N = 2, tokens p = (.51, .49), (.51, .49), (0, 1) give f = (2/3, 1/3),
    P = (.34, .66) and 0.893.
    """
    n = probs.shape[1]
    f = F.one_hot(chosen, n).float().sum(1).mean(0) / chosen.shape[1]
    return n * (f * probs.mean(0)).sum()


def noisy_load(clean, noisy, std, topk_idx, k) -> torch.Tensor:
    """Smooth load estimate of Shazeer et al. appendix A: P(x, i) = Phi((clean_i - kth_excluding_i) / std_i).

    kth_excluding_i is the k-th largest noisy logit when i is outside the top-k, and the (k+1)-th
    when it is inside (the threshold i would have to beat if its noise were redrawn). Returns (T, N).
    """
    n = clean.shape[1]
    top = noisy.topk(min(k + 1, n), 1).values
    kth, k1th = top[:, k - 1 : k], top[:, k : k + 1]
    inside = F.one_hot(topk_idx, n).sum(1).bool()
    threshold = torch.where(inside, k1th, kth)
    z = (clean - threshold) / std.clamp_min(safe_eps(std, 1e-9))
    return 0.5 * (1 + torch.erf(z / math.sqrt(2)))


class MoEFFN(nn.Module):
    """Token-level sparse mixture-of-experts feed-forward layer: x + sum_{e in topk} g_e E_e(LN x).

    routing "switch": g = softmax(x W_g) read at the top-k experts (no renormalisation, so k = 1
    still trains the router), loss `aux_weight * N * sum f_i P_i`.
    routing "shazeer": noisy top-k gating, g = softmax over the k kept logits of
    x W_g + N(0, 1) softplus(x W_noise) (noise only in training; W_g and W_noise start at 0 as in
    the paper), loss `aux_weight * (CV^2(importance) + CV^2(load))`, load by `noisy_load`.
    Capacity (Switch sec. 2.2): per sample, each expert processes at most
    ceil(capacity * tokens * k / experts) tokens, the ones with the largest gate; the others get no
    contribution from that expert (token dropping, the residual keeps them). This keeps every shape
    static (the zoo traces shapes on the meta device, and the FLOP counter then sees the real
    expert work) and makes a sample's output independent of the other samples of its batch.
    Deviation, not cross-checked: Switch drops the LAST tokens of an overfull expert (priority by
    position), this keeps the strongest. `aux_loss` is set by every training forward pass and is
    None in evaluation.
    """

    def __init__(self, d, experts, k, hidden, routing, aux_weight, capacity=1.25):
        super().__init__()
        self.k, self.routing, self.aux_weight, self.capacity = k, routing, aux_weight, capacity
        self.norm = nn.LayerNorm(d)
        self.gate = nn.Linear(d, experts, bias=False)
        self.noise = nn.Linear(d, experts, bias=False) if routing == "shazeer" else None
        if routing == "shazeer":
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.noise.weight)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Linear(hidden, d))
            for _ in range(experts)
        )
        self.aux_loss = None

    def __getstate__(self):  # a copy goes without the loss: it belongs to one forward pass
        return {**self.__dict__, "aux_loss": None}

    def route(self, flat):
        """(gates (T, k), experts (T, k), aux loss or None) for tokens (T, d)."""
        clean = self.gate(flat)
        if self.routing == "switch":
            probs = torch.softmax(clean, -1)
            gates, idx = probs.topk(self.k, -1)
            aux = switch_balance(probs, idx) if self.training else None
            return gates, idx, aux
        std, noisy = None, clean
        if self.training:
            std = F.softplus(self.noise(flat))
            noisy = clean + torch.randn_like(clean) * std
        vals, idx = noisy.topk(self.k, -1)
        gates = torch.softmax(vals, -1)
        if std is None:
            return gates, idx, None
        full = torch.zeros_like(clean).scatter(1, idx, gates)
        load = noisy_load(clean, noisy, std, idx, self.k).sum(0)
        return gates, idx, cv_squared(full.sum(0)) + cv_squared(load)

    def forward(self, x):
        b, t, d = x.shape
        h = self.norm(x)
        gates, idx, aux = self.route(h.reshape(-1, d))
        self.aux_loss = None if aux is None else self.aux_weight * aux
        n = len(self.experts)
        full = torch.zeros(b * t, n, dtype=gates.dtype, device=x.device).scatter(1, idx, gates)
        full = full.view(b, t, n)
        cap = min(t, math.ceil(self.capacity * t * self.k / n))
        out = torch.zeros_like(h)
        for e, expert in enumerate(self.experts):
            g, ti = full[..., e].topk(cap, 1)  # the cap tokens this expert weighs most, per sample
            ti = ti.unsqueeze(-1).expand(-1, -1, d)
            y = expert(h.gather(1, ti)) * g.unsqueeze(
                -1
            )  # under autocast the experts answer in bf16
            out = out.scatter_add(1, ti, y.to(out.dtype))
        return x + out


@op("moe_ffn", "seq", space={"experts": [4, 8, 2], "k": [2, 1], "mlp_ratio": [2, 4],
    "routing": ["switch", "shazeer"], "aux_weight": [0.01, 0.1, 0.0], "capacity": [1.25, 2.0]}, tags={"block"},
    source="Shazeer et al. 2017 (arXiv:1701.06538) noisy top-k gating with importance and load losses; Switch Transformers (arXiv:2101.03961) router and balancing loss; written from the papers (official code is TensorFlow, tensor2tensor / mesh-tensorflow, not run here)")  # fmt: skip
def _moe_ffn(dims, kind, experts, k, mlp_ratio, routing, aux_weight, capacity):
    if k > experts:
        raise ValueError("moe_ffn: k must not exceed the number of experts")
    if routing == "shazeer" and k < 2:
        raise ValueError(
            "moe_ffn: Shazeer gating needs k >= 2 (softmax over one logit is constant)"
        )
    if routing == "shazeer" and k >= experts:
        raise ValueError("moe_ffn: Shazeer load estimate needs more experts than k")
    return MoEFFN(dims[1], experts, k, mlp_ratio * dims[1], routing, aux_weight, capacity)
