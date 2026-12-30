"""Cost model: parameters, forward FLOPs, activation memory and training VRAM (torch only).

Measured, not guessed, on the `meta` device (no memory, no time), so every candidate can be
costed before any training:

  flops     forward matrix-multiply and convolution FLOPs of ONE sample, counted by
            torch.utils.flop_counter.FlopCounterMode (2 x multiply-accumulates). Elementwise
            operations, normalisation and activations are NOT counted, so this under-estimates
            models dominated by them. The elementwise work of a sequential scan is the exception,
            because it dominates the model: `selective_scan` (Mamba, MambaVision, MambaHSI, FAHM,
            VMamba SS2D, Vision Mamba) and Mamba-3's recurrence report it (`ops_seq.note_scan_flops`,
            3 per channel, state and step; 7 per head, p, n and step for Mamba-3) and it is added.
            Mamba-2's SSD is einsum-based, so the counter sees it: nothing is added for it. The
            other recurrences (xLSTM, Gated DeltaNet, RWKV-7, Kimi) are still under-counted.
  act_mb    bytes (MB) of the outputs of all leaf modules for one sample, float32. A proxy for what
            autograd keeps for the backward pass; fused kernels and in-place ops make real use
            lower, modules that reuse tensors make it higher.
  vram_mb   training estimate for batch size b: weights + gradients + two Adam moments
            (4 x 4 bytes per parameter) + 2 x b x act bytes. It ignores the CUDA context, the
            allocator's fragmentation and workspace buffers: treat it as a lower bound of +-30%.
  results_mb  bytes (MB) of every tensor the forward pass of one sample creates; the attention kernel
            of torch counts as its output only, because it does not keep the attention matrix. With
            the batch it is an upper estimate of the memory of a training step: 0.5 to 0.9 of it was
            used on a CPU by nine sequence and image networks.
  loop_steps  rounds of the Python loops of the recurrences (length x scans), which take their time
            however small the network is; `rnn_steps`: the same for nn.GRU / LSTM / RNN.
Nothing here has been checked against measured GPU memory (no GPU in this environment).
"""

from __future__ import annotations

import itertools
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils.flop_counter import FlopCounterMode

from .core import probe
from .ops_seq import scan_flops_recorded


class Results(TorchDispatchMode):
    """Adds up the bytes of every tensor that an operation creates (a view creates none): what a
    training step holds at most, because the backward pass reads the intermediate results again."""

    bytes = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        read = {
            t.untyped_storage()._cdata
            for t in tree_leaves((args, kwargs))
            if isinstance(t, torch.Tensor)
        }
        made = {
            t.untyped_storage()._cdata: t.untyped_storage().nbytes()
            for t in tree_leaves(out)
            if isinstance(t, torch.Tensor)
        }
        self.bytes += sum(n for key, n in made.items() if key not in read)
        return out


class _Attention(TorchFunctionMode):
    """The attention kernel of torch works in blocks: only its output stays in memory, but on the
    `meta` device it is computed with the whole attention matrix."""

    def __init__(self, results):
        super().__init__()
        self.results = results

    def __torch_function__(self, func, types, args=(), kwargs=None):
        before = self.results.bytes
        out = func(*args, **(kwargs or {}))
        if func is F.scaled_dot_product_attention:
            self.results.bytes = before + out.untyped_storage().nbytes()
        return out


# Typical speeds of one training step (forward + backward = 3 forward passes): measured on 4 CPU threads
# 20 to 60 GFLOP/s, and 0.9 to 4 ms per round of a Python loop,
# 0.24 to 0.66 ms per step of nn.GRU (fast on a GPU). On an RTX 3060 (PaviaU, 26 families) ResNet runs at
# 4.5 TFLOP/s and a round takes 0.17 to 0.6 ms; values five times slower refused networks of 0.4 s per
# epoch (BUG-353). Rough on purpose: they only tell a network that needs minutes per epoch from one
# that needs seconds.
CPU_FLOPS, GPU_FLOPS, LOOP_SECONDS, RNN_SECONDS = 5e10, 5e12, 1e-3, 3e-4
GPU_LOOP_SECONDS = 2e-4


def epoch_seconds(c: dict, n: int, batch: int, gpu: bool = False) -> float:
    """Rough seconds of one training epoch over `n` samples of a candidate with the costs `c`."""
    work = 3 * (c.get("flops") or 0) * n / (GPU_FLOPS if gpu else CPU_FLOPS)
    rounds = (c.get("loop_steps") or 0) * (GPU_LOOP_SECONDS if gpu else LOOP_SECONDS)
    if not gpu:
        rounds += (c.get("rnn_steps") or 0) * RNN_SECONDS
    return work + math.ceil(n / batch) * rounds


def _first_tensor(o):
    if isinstance(o, torch.Tensor):
        return o
    if isinstance(o, (tuple, list)) and o:
        return _first_tensor(o[0])
    return None


def model_cost(model: nn.Module, dims, batch: int = 64, kind: str = "vec") -> dict:
    """Cost of an already built model (meta or real) for per-sample input shape `dims`."""
    was = model.training
    model.eval()
    p = next(itertools.chain(model.parameters(), model.buffers()), None)
    dev = p.device if p is not None else torch.device("cpu")
    act = [0]

    def hook(_m, _i, out):
        t = _first_tensor(out)
        if t is not None:
            act[0] += t.numel()

    counted = [0]

    def before(_m, _i):
        counted[0] = res.bytes

    def after(_m, _i, out):  # only the result stays: nothing inside it has a gradient
        res.bytes = counted[0] + out.untyped_storage().nbytes()

    hooks = [m.register_forward_hook(hook) for m in model.modules() if not list(m.children())]
    for m in model.modules():
        if getattr(m, "transient", False):
            hooks += [m.register_forward_pre_hook(before), m.register_forward_hook(after)]
    # the counter tracks modules with autograd hooks and raises on a VIEW of a parameter that goes
    # into a layer (a learned token: `attn_pool`), because without gradients the view has no graph
    # node. Nothing needs a gradient here, so no parameter asks for one while it counts (BUG-057)
    trained = [q for q in model.parameters() if q.requires_grad]
    for q in trained:
        q.requires_grad_(False)
    try:
        x = probe(kind, dims, 1, dev)
        counters = FlopCounterMode(display=False), scan_flops_recorded(), Results()
        with torch.no_grad(), counters[2] as res, counters[0] as fc, counters[1] as scan:
            scan.results = res
            with _Attention(res):
                model(x)
    finally:
        for h in hooks:
            h.remove()
        for q in trained:
            q.requires_grad_(True)
        model.train(was)
    n = sum(q.numel() for q in model.parameters())
    act_bytes = 4 * act[0]
    return {
        "params": n,
        "flops": int(fc.get_total_flops()) + sum(scan),
        "act_mb": act_bytes / 1e6,
        "vram_mb": (16 * n + 2 * batch * act_bytes) / 1e6,
        "results_mb": res.bytes / 1e6,
        "loop_steps": scan.steps,
        "rnn_steps": scan.rnn_steps,
    }


def estimate(
    build_fn,
    cfg: dict,
    in_dim: int,
    out_dim: int,
    dims,
    batch: int | None = None,
    kind: str = "vec",
) -> dict:
    """Cost of the model `build_fn(cfg, in_dim, out_dim)`; meta device first, CPU if an op needs real data."""
    batch = batch or cfg.get("batch", 64)
    try:
        with torch.device("meta"):
            return model_cost(build_fn(cfg, in_dim, out_dim), dims, batch, kind)
    except (RuntimeError, NotImplementedError, TypeError, ValueError):
        return model_cost(build_fn(cfg, in_dim, out_dim), dims, batch, kind)


def parse_size(s: str | None) -> float | None:
    """'50M' -> 5e7, '2G' -> 2e9, '1500' -> 1500 (also for MB limits: '4G' = 4000 MB is written 4000)."""
    if s is None or s == "":
        return None
    s = str(s).strip().upper()
    mult = {"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
    return float(s[:-1]) * mult[s[-1]] if s[-1] in mult else float(s)


def within(c: dict, max_flops: float | None, max_vram_mb: float | None) -> bool:
    return (max_flops is None or c["flops"] <= max_flops) and (
        max_vram_mb is None or c["vram_mb"] <= max_vram_mb
    )
