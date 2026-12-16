"""Numerical equivalence of the CST blocks (dlnet/zoo/ops_hsisr_cst.py) with the original modules.

    git clone https://github.com/Tomchenshi/CST /tmp/CST && git -C /tmp/CST checkout 23974f8  # MIT
    python scripts/verify_cst.py --cst /tmp/CST       # needs einops, scipy (timm is stubbed)

The original `CSMA` and `Cstage` run unchanged (random weights, eval mode, a batch of 1: the original
tiles the pooled query with `repeat`, which pairs windows with the wrong sample for a larger batch, and
DLNet tiles it per sample, see the module docstring). Weights are copied by name with `strict=True`.
"""

from __future__ import annotations

import argparse
import sys

import torch
from _verify_common import module
from torch import nn

from dlnet.zoo import ops_hsisr_cst as C


class _DropPath(nn.Identity):
    """timm DropPath is never active here (eval mode, drop rate 0): a stand-in avoids installing timm."""

    def __init__(self, p=0.0):
        super().__init__()


def _report(name, ref, out):
    err = (ref - out).abs().max().item()
    ok = err < 1e-5 * max(1.0, ref.abs().max().item())
    print(f"{name:<52} max|diff| = {err:.2e}  {'OK' if ok else 'MISMATCH'}")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--cst", required=True)
    a = ap.parse_args(argv)
    module("timm")
    module("timm.models")
    module("timm.models.layers", DropPath=_DropPath, trunc_normal_=nn.init.trunc_normal_)
    sys.path.insert(0, a.cst)
    from network.CST import CSMA, Cstage

    torch.manual_seed(0)
    ok = True
    for dim, heads, split, hw in [(32, 4, (2, 16), 32), (48, 6, (2, 8), 16)]:
        for shift in ((0, 0), (split[0] // 2, split[1] // 2)):
            ref = CSMA(dim, input_resolution=(hw, hw), num_heads=heads, split_size=list(split),
                       shift_size=list(shift), mlp_ratio=2).eval()  # fmt: skip
            with torch.no_grad():
                for p in ref.parameters():
                    p.add_(torch.randn_like(p) * 0.1)
            mine = C.CSMA(dim, heads, split, shift).eval()
            sd = {k: v for k, v in ref.state_dict().items() if "attn_mask" not in k}
            mine.load_state_dict(sd, strict=True)
            x = torch.randn(1, dim, hw, hw)
            with torch.no_grad():
                ok &= _report(
                    f"CSMA dim={dim} heads={heads} win={split} shift={shift}", ref(x), mine(x)
                )
    ref = Cstage(
        dim=32, split_size=(2, 16), depth=3, num_head=4, mlp_ratio=2, drop_path=[0.0] * 3
    ).eval()
    with torch.no_grad():
        for p in ref.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    mine = C.Cstage(32, 4, 3, (2, 16)).eval()
    sd = {k: v for k, v in ref.state_dict().items() if "attn_mask" not in k}
    mine.load_state_dict(sd, strict=True)
    x = torch.randn(1, 32, 32, 32)
    with torch.no_grad():
        ok &= _report("Cstage dim=32 depth=3 win=(2, 16)", ref(x), mine(x))
    print("ALL MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
