"""Numerical equivalence of the flash-linear-attention recurrences (dlnet/zoo/ops_fla.py) with the originals.

    git clone https://github.com/fla-org/flash-linear-attention /tmp/fla && git -C /tmp/fla checkout e84f389  # MIT
    python scripts/verify_fla.py --fla /tmp/fla

The originals' own pure-PyTorch reference functions (`fla/ops/<rule>/naive.py`, which import only torch and
einops) are loaded by path, so neither Triton nor the `fla` package is imported. Each rule is run on random
inputs and compared with DLNet's recurrence. The layers around the rules (projections, norms, block wrapper)
are DLNet's own and are not compared here.
"""

from __future__ import annotations

import argparse
import os

import torch
from _verify_common import load, report

from dlnet.zoo import ops_fla


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--fla", required=True)
    a = ap.parse_args(argv)
    ops = os.path.join(a.fla, "fla", "ops")
    gla = load(os.path.join(ops, "gla", "naive.py"), "fla_gla_naive")
    ret = load(os.path.join(ops, "retention", "naive.py"), "fla_retention_naive")
    lin = load(os.path.join(ops, "linear_attn", "naive.py"), "fla_linear_naive")
    gsa = load(os.path.join(ops, "gsa", "naive.py"), "fla_gsa_naive")
    reb = load(os.path.join(ops, "rebased", "naive.py"), "fla_rebased_naive")
    torch.manual_seed(0)
    ok = True
    for b, h, n, k, v in [(2, 3, 17, 8, 6), (1, 4, 33, 16, 16)]:
        q, kk, vv = torch.randn(b, h, n, k), torch.randn(b, h, n, k), torch.randn(b, h, n, v)
        gk = -torch.rand(b, h, n, k)
        t = lambda x: x.transpose(1, 2)
        ref, _ = gla.naive_recurrent_gla(t(q), t(kk), t(vv), t(gk))
        ok &= report(
            f"GLA b={b} h={h} L={n} K={k} V={v}", t(ref), ops_fla.recurrent_gla(q, kk, vv, gk)
        )
        ok &= report(
            f"retention b={b} h={h} L={n}",
            ret.naive_retention(q, kk, vv),
            ops_fla.recurrent_retention(q, kk, vv),
        )
        for norm in (False, True):
            ref, _ = lin.naive_recurrent_linear_attn(t(q.abs()), t(kk.abs()), t(vv), normalize=norm)
            mine = ops_fla.recurrent_linear_attn(q.abs(), kk.abs(), vv, norm)
            ok &= report(f"linear attention normalize={norm} L={n}", t(ref), mine)
    for b, h, n, k, v, m in [(2, 3, 17, 8, 6, 5), (1, 2, 33, 16, 16, 8)]:
        q, kk, vv = torch.randn(b, h, n, k), torch.randn(b, h, n, k), torch.randn(b, h, n, v)
        g = torch.nn.functional.logsigmoid(torch.randn(b, h, n, m)) / 8
        t = lambda x: x.transpose(1, 2)
        ref, _ = gsa.naive_recurrent_gsa(t(q), t(kk), t(vv), t(1 - g.exp()), t(g), scale=1.0)
        ok &= report(
            f"GSA b={b} h={h} L={n} slots={m}",
            t(ref),
            ops_fla.recurrent_gsa(q, kk, vv, 1 - g.exp(), g),
        )
        ref = reb.naive_parallel_rebased(q, kk, vv)  # the original's 1e-6 in the denominator
        ok &= report(f"ReBased L={n}", ref, ops_fla.rebased_attention(q, kk, vv, eps=1e-6))
    print("ALL MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
