"""Numerical equivalence of the HSI super-resolution blocks (dlnet/zoo/ops_hsisr_*.py) with the authors' code.

    git clone https://github.com/caiyuanhao1998/MST-plus-plus /tmp/MST   # fd96df0 (MIT)
    git clone https://github.com/JingyunLiang/SwinIR /tmp/SwinIR        # 6545850 (Apache-2.0)
    python scripts/verify_hsisr.py --mst /tmp/MST --swinir /tmp/SwinIR

The reference modules are run unchanged (timm's DropPath / helpers and the one einops call of MSAB
are replaced by stand-ins that do the same). Weights are copied by name with `strict=True`
(only the SwinIR `attn_mask` buffer is absent from DLNet's state: it is computed per call) and the
outputs on one random input are compared in eval mode. Repos without a licence file (SSPSR, MCNet,
MMIF-CDDFuse) are not run here: their ops are written from the papers.
"""

from __future__ import annotations

import argparse
import sys
import types

import torch
from _verify_common import load, module, report
from torch import nn

from dlnet.zoo import ops_hsisr_transformer as T


def copy_by_name(src, dst, ignore=()):
    sd = {k: v for k, v in src.state_dict().items() if not any(i in k for i in ignore)}
    missing = [k for k in dst.state_dict() if k not in sd]
    assert not missing, f"DLNet keys without a reference tensor: {missing[:3]}"
    dst.load_state_dict(sd, strict=True)


def check_mst(repo):
    def rearrange(t, pattern, h):  # the one einops call MSAB makes; the real einops gives the same
        assert pattern == "b n (h d) -> b h n d"
        b, n, hd = t.shape
        return t.reshape(b, n, h, hd // h).permute(0, 2, 1, 3)

    sys.modules.setdefault("einops", types.SimpleNamespace(rearrange=rearrange))
    ref = load(f"{repo}/predict_code/architecture/MST_Plus_Plus.py", "mst_ref")
    ok = True
    for dim, dim_head, heads, blocks in [(8, 8, 1, 1), (8, 4, 2, 2), (12, 4, 3, 1)]:
        a = ref.MSAB(dim=dim, dim_head=dim_head, heads=heads, num_blocks=blocks).eval()
        b = T.MSAB(dim, dim_head, heads, blocks).eval()
        with torch.no_grad():
            for p in a.parameters():
                p.normal_(0, 0.3)
        copy_by_name(a, b)
        x = torch.randn(2, dim, 9, 7)
        with torch.no_grad():
            ok &= report(
                f"MSAB dim={dim} dim_head={dim_head} heads={heads} blocks={blocks}", a(x), b(x)
            )
    return ok


def check_swinir(repo):
    stub = module("timm.models.layers", DropPath=lambda p=0.0: nn.Identity(),
                  to_2tuple=lambda v: (v, v), trunc_normal_=nn.init.trunc_normal_)  # fmt: skip
    module("timm", models=module("timm.models", layers=stub))
    ref = load(f"{repo}/models/network_swinir.py", "swinir_ref")
    ok = True
    for dim, depth, heads, window, side, conv in [
        (8, 2, 2, 4, (8, 8), "1conv"), (16, 3, 4, 4, (12, 16), "3conv"), (8, 2, 2, 8, (16, 8), "1conv"),
    ]:  # fmt: skip
        a = ref.RSTB(dim=dim, input_resolution=side, depth=depth, num_heads=heads, window_size=window,
                     resi_connection=conv, img_size=side[0], patch_size=1).eval()  # fmt: skip
        b = T.RSTB(dim, depth, heads, window, 4.0, conv, min_side=min(side)).eval()
        with torch.no_grad():
            for p in a.parameters():
                p.normal_(0, 0.2)
        copy_by_name(a, b, ignore=("attn_mask",))
        x = torch.randn(2, dim, *side)
        tokens = x.flatten(2).transpose(1, 2)
        with torch.no_grad():
            want = a(tokens, side).transpose(1, 2).reshape(x.shape)
            ok &= report(
                f"RSTB dim={dim} depth={depth} heads={heads} window={window} {side} {conv}",
                want,
                b(x),
            )
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mst")
    ap.add_argument("--swinir")
    a = ap.parse_args()
    ok = True
    if a.mst:
        ok &= check_mst(a.mst)
    if a.swinir:
        ok &= check_swinir(a.swinir)
    print("ALL MATCH" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
