"""Numerical equivalence of the TensorLy-Torch layers (dlnet/zoo/ops_tensorly.py) with the originals.

    git clone https://github.com/tensorly/tensorly /tmp/tensorly && git -C /tmp/tensorly checkout <tag>
    git clone https://github.com/tensorly/tensorly-torch /tmp/tltorch && git -C /tmp/tltorch checkout 25c915d
    python scripts/verify_tensorly.py --tensorly /tmp/tensorly --tltorch /tmp/tltorch   # BSD-3, both

The original `tltorch.TCL`, `tltorch.TRL` (CP, Tucker, TT) and the functional `tt_conv` run unchanged
(random weights, PyTorch backend). Weights are copied into DLNet's layers by name or by the documented
permutation; the outputs on one random input are compared.
"""

from __future__ import annotations

import argparse
import sys

import torch
from _verify_common import report

from dlnet.zoo import ops_tensorly as T


def check_tt_conv(tltorch, tl):
    from tensorly.tt_tensor import TTTensor

    ok = True
    for c, r, k in [(6, 4, 3), (5, 3, 5)]:
        f = [torch.randn(1, c, r), torch.randn(r, k, r), torch.randn(r, k, r), torch.randn(r, c, 1)]
        bias = torch.randn(c)
        x = torch.randn(2, c, 12, 10)
        ref = tltorch.functional.convolution.tt_conv(x, TTTensor(f), bias=bias, padding=k // 2)
        mine = T.TTConv(c, r, r, r, k).eval()
        with torch.no_grad():
            mine.pw_in.weight.copy_(f[0][0].T[:, :, None, None])
            mine.conv_h.weight.copy_(f[1].permute(2, 0, 1)[..., None])
            mine.conv_w.weight.copy_(f[2].permute(2, 0, 1)[:, :, None, :])
            mine.pw_out.weight.copy_(f[3][:, :, 0].T[:, :, None, None])
            mine.pw_out.bias.copy_(bias)
            ok &= report(f"tt_conv c={c} rank={r} k={k}", ref, mine(x))
    return ok


def check_tcl(tltorch):
    ok = True
    for shape, ranks in [((3, 5, 6), (2, 3, 3)), ((8, 12, 10), (4, 6, 5))]:
        ref = tltorch.TCL(shape, ranks).eval()
        mine = T.TCL(shape, ranks).eval()
        with torch.no_grad():
            for p in ref.parameters():
                p.normal_()
        mine.load_state_dict(ref.state_dict(), strict=True)
        x = torch.randn(2, *shape)
        with torch.no_grad():
            ok &= report(f"TCL shape={shape} ranks={ranks}", ref(x), mine(x))
    return ok


def check_trl(tltorch):
    ok = True
    shape, out = (4, 5, 6), 3
    for fact, rank in [("cp", 2), ("tucker", (2, 2, 2, 2)), ("tt", (1, 2, 2, 2, 1))]:
        ref = tltorch.TRL(shape, (out,), bias=True, factorization=fact, rank=rank).eval()
        mine = T.TensorRegression(shape, out, fact, 2).eval()
        with torch.no_grad():
            for p in ref.parameters():
                p.normal_()
        sd = {
            n.replace("weight.factors.factor_", "factors.").replace("weight.", ""): p
            for n, p in ref.state_dict().items()
        }
        mine.load_state_dict(sd, strict=True)
        x = torch.randn(2, *shape)
        with torch.no_grad():
            ok &= report(f"TRL {fact} rank={rank}", ref(x), mine(x))
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tensorly", required=True)
    ap.add_argument("--tltorch", required=True)
    a = ap.parse_args(argv)
    sys.path[:0] = [a.tltorch, a.tensorly]
    import tensorly as tl
    import tltorch

    tl.set_backend("pytorch")
    ok = check_tt_conv(tltorch, tl) & check_tcl(tltorch) & check_trl(tltorch)
    print("ALL MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
