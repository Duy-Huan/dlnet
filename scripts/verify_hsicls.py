"""Numerical equivalence of the HSI classification blocks (dlnet/zoo/ops_hsicls.py) with OFFICIAL code.

Run on GitHub Actions (job `verify-hsicls`), repositories cloned at pinned commits into one folder:

    python scripts/verify_hsicls.py --root /tmp/hsicls     # MzeroMiko/VMamba, hustvl/Vim, SpectralFormer

Same weights in, same output out (eval mode, float32), tolerance 1e-5 relative to max(1, |ref|).

  VMamba SS2D / VSSBlock   official `SS2D(forward_type="v0")` and `VSSBlock` run as they are. Its
                           `selective_scan_fn` falls back to the repository's own `selective_scan_torch`
                           (csms6s.py) when no CUDA extension is built; the Triton file and the
                           timm / fvcore imports are replaced by stand-ins that the v0 path never uses.
  Vim bimamba v2 + Block   official `Mamba(bimamba_type="v2")` (mamba_simple.py) and `Block`. Its fused
                           CUDA function `mamba_inner_fn_no_out_proj` is replaced by the unfused
                           composition of the repository's OWN reference pieces (conv1d + SiLU, x_proj,
                           dt_proj, `selective_scan_ref` with the z gate), the same maths the kernel
                           implements (transcribed from `mamba_inner_ref`, so this is checked against the
                           reference path, not against the kernel). The RMSNorm of Block is DLNet's.
  SpectralFormer           official `Transformer(mode="CAF")` (vit_pytorch.py) and
                           `gain_neighborhood_band` (demo.py, cut out of the script with `ast`: the file
                           trains a network at import). The repository has NO licence file: it is run
                           here, never copied into DLNet.
  MoE                      not cross-checked against official code: the official implementations are
                           TensorFlow (tensor2tensor, mesh-tensorflow). Closed forms of its formulas
                           are tested in tests/test_hsicls.py.
"""

from __future__ import annotations

import argparse
import ast
import re
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from _verify_common import load, module, report
from torch import nn

from dlnet.zoo import ops_hsicls as hc
from dlnet.zoo.ops_seq import RMSNorm


def perturb(m, scale=0.1):
    with torch.no_grad():
        for p in m.parameters():
            p.add_(torch.randn_like(p) * scale)


def copy(ref, mine, rename=(), skip=()):
    sd = {}
    for n, x in ref.state_dict().items():
        if n.startswith(tuple(skip)):
            continue
        for pat, rep in rename:
            n = re.sub(pat, rep, n)
        sd[n] = x
    missing, unexpected = mine.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise ValueError(f"state_dict mismatch: missing {missing} unexpected {unexpected}")


# ------------------------------------------------------------------------------- VMamba


def check_vmamba(root):
    models = f"{root}/VMamba/classification/models"

    class DropPath(nn.Identity):
        def __init__(self, p=0.0):
            super().__init__()
            self.drop_prob = p

    module("timm")
    module("timm.models")
    module("timm.models.layers", DropPath=DropPath, trunc_normal_=nn.init.trunc_normal_)
    module("fvcore")
    module(
        "fvcore.nn",
        FlopCountAnalysis=None,
        flop_count_str=None,
        flop_count=None,
        parameter_count=None,
    )
    module("csm_triton", cross_scan_fn=None, cross_merge_fn=None)
    module("mamba2")
    module("mamba2.ssd_minimal", selective_scan_chunk_fn=None)
    load(f"{models}/csms6s.py", "csms6s")
    vm = load(f"{models}/vmamba.py", "vmamba_official")
    ok = True
    torch.manual_seed(0)
    for c, h, w, n, ratio, mlp in (
        (16, 9, 9, 16, 2.0, 4.0),
        (12, 5, 7, 8, 1.0, 2.0),
        (8, 4, 4, 16, 2.0, 0.0),
    ):
        ref = vm.VSSBlock(
            hidden_dim=c, ssm_d_state=n, ssm_ratio=ratio, mlp_ratio=mlp, forward_type="v0"
        ).eval()
        perturb(ref)
        mine = hc.VSSBlock(c, h, w, n, ratio, mlp).eval()
        copy(ref, mine, [(r"^mlp\.fc1", "mlp.0"), (r"^mlp\.fc2", "mlp.2")])
        x = torch.randn(2, h, w, c)
        y = mine(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        ok &= report(
            f"VMamba VSSBlock c={c} {h}x{w} d_state={n} ssm_ratio={ratio} mlp={mlp}", ref(x), y
        )
        ssm_ref = ref.op
        ssm = hc.SS2D(c, n, ratio).eval()
        copy(ssm_ref, ssm)
        ok &= report(f"VMamba SS2D     c={c} {h}x{w}", ssm_ref(x), ssm(x))
    return ok


# ------------------------------------------------------------------------------- Vim


def check_vim(root):
    src = f"{root}/Vim/mamba-1p1p1/mamba_ssm"
    module("selective_scan_cuda")
    module("mamba_ssm")
    module("mamba_ssm.ops")
    module("mamba_ssm.modules")
    module("mamba_ssm.ops.triton")
    interface = load(
        f"{src}/ops/selective_scan_interface.py", "mamba_ssm.ops.selective_scan_interface"
    )

    def inner_no_out_proj(
        xz,
        conv_w,
        conv_b,
        x_proj_w,
        dt_proj_w,
        A,
        B=None,
        C=None,
        D=None,
        delta_bias=None,
        B_proj_bias=None,
        C_proj_bias=None,
        delta_softplus=True,
    ):
        """mamba_inner_ref without causal_conv1d (a CUDA package) and without out_proj."""
        length = xz.shape[-1]
        rank, nstate = dt_proj_w.shape[1], A.shape[-1]
        x, z = xz.chunk(2, dim=1)
        x = F.silu(
            F.conv1d(x, conv_w, conv_b, padding=conv_w.shape[-1] - 1, groups=conv_w.shape[0])[
                ..., :length
            ]
        )
        dbl = F.linear(x.transpose(1, 2).reshape(-1, x.shape[1]), x_proj_w)
        delta = (dt_proj_w @ dbl[:, :rank].t()).reshape(x.shape[1], -1, length).transpose(0, 1)
        bm = dbl[:, rank : rank + nstate].reshape(-1, length, nstate).transpose(1, 2).contiguous()
        cm = dbl[:, -nstate:].reshape(-1, length, nstate).transpose(1, 2).contiguous()
        return interface.selective_scan_ref(
            x, delta, A, bm, cm, D, z=z, delta_bias=delta_bias, delta_softplus=True
        )

    interface.selective_scan_fn = interface.selective_scan_ref
    interface.mamba_inner_fn_no_out_proj = inner_no_out_proj
    for name in ("mamba_inner_fn", "bimamba_inner_fn"):
        setattr(interface, name, None)
    sys.modules["mamba_ssm.ops"].selective_scan_interface = interface
    module("mamba_ssm.ops.triton.selective_state_update", selective_state_update=None)
    module("mamba_ssm.ops.triton.layer_norm", RMSNorm=None, layer_norm_fn=None, rms_norm_fn=None)
    module("causal_conv1d", causal_conv1d_fn=None, causal_conv1d_update=None)
    ms = load(f"{src}/modules/mamba_simple.py", "mamba_ssm.modules.mamba_simple")
    ok = True
    torch.manual_seed(0)
    for d, n, k, e, div, length in ((32, 16, 4, 2, True, 30), (24, 8, 3, 1, False, 17)):
        ref = ms.Block(
            d,
            lambda dim, n=n, k=k, e=e, div=div: ms.Mamba(
                dim,
                d_state=n,
                d_conv=k,
                expand=e,
                bimamba_type="v2",
                if_divide_out=div,
                use_fast_path=True,
            ),
            norm_cls=RMSNorm,
            fused_add_norm=False,
        ).eval()
        perturb(ref)
        mine = hc.VimBlock(d, length, n, k, e, div).eval()
        sd = {}
        for key, v in ref.state_dict().items():
            key = re.sub(r"^mixer\.(conv1d|x_proj|dt_proj|A_log|D)(\.|$)", r"mixer.fwd.\1\2", key)
            key = re.sub(r"^mixer\.(conv1d|x_proj|dt_proj)_b\.", r"mixer.bwd.\1.", key)
            key = key.replace("mixer.A_b_log", "mixer.bwd.A_log").replace(
                "mixer.D_b", "mixer.bwd.D"
            )
            sd[key] = v
        missing, unexpected = mine.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValueError(f"state_dict mismatch: missing {missing} unexpected {unexpected}")
        x = torch.randn(2, length, d)
        hidden, residual = ref(x)  # official Block returns (mixer output, residual stream)
        ok &= report(
            f"Vim Block d={d} d_state={n} d_conv={k} expand={e} divide_out={div} L={length}",
            hidden + residual, mine(x),
        )  # fmt: skip
    return ok


# ------------------------------------------------------------------------------- SpectralFormer


def cut_function(path, name):
    """The source of one top-level function of a script that cannot be imported (it trains at import)."""
    tree = ast.parse(Path(path).read_text())
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = {"np": np}
    exec(compile(ast.Module([node], []), path, "exec"), ns)  # noqa: S102 (the pinned official file)
    return ns[name]


def check_spectralformer(root):
    sf = f"{root}/IEEE_TGRS_SpectralFormer"
    vit = load(f"{sf}/vit_pytorch.py", "spectralformer_official")
    ok = True
    torch.manual_seed(0)
    for d, heads, depth, mlp, bands, caf in (
        (64, 4, 5, 8, 30, "CAF"),
        (32, 2, 4, 16, 12, "CAF"),
        (32, 2, 2, 16, 9, "CAF"),
        (32, 4, 4, 16, 9, "ViT"),
    ):
        ref = vit.Transformer(d, depth, heads, d // heads, mlp, 0.1, bands, caf).eval()
        perturb(ref)
        mine = hc.CAFEncoder(d, bands + 1, depth, heads, mlp, 0.1, caf == "CAF").eval()
        copy(
            ref,
            mine,
            [
                (r"^layers\.(\d+)\.0\.fn\.norm\.", r"layers.\1.norm1."),
                (r"^layers\.(\d+)\.0\.fn\.fn\.to_qkv\.", r"layers.\1.attn.qkv."),
                (r"^layers\.(\d+)\.0\.fn\.fn\.to_out\.0\.", r"layers.\1.attn.out.0."),
                (r"^layers\.(\d+)\.1\.fn\.norm\.", r"layers.\1.norm2."),
                (r"^layers\.(\d+)\.1\.fn\.fn\.net\.", r"layers.\1.ff."),
            ],
            skip=() if caf == "CAF" else ("skipcat",),
        )  # fmt: skip  (the official ViT mode builds the unused convs)
        x = torch.randn(2, bands + 1, d)
        ok &= report(
            f"SpectralFormer {caf} encoder d={d} heads={heads} depth={depth} tokens={bands + 1}",
            ref(x),
            mine(x),
        )
    # group-wise spectral embedding: the official token layout, then one shared linear projection
    gather = cut_function(f"{sf}/demo.py", "gain_neighborhood_band")
    for bands, patch, group in ((12, 3, 3), (10, 5, 5), (8, 1, 3), (9, 3, 1)):
        x = torch.randn(3, patch, patch, bands)
        official = (
            torch.from_numpy(gather(x.reshape(3, -1).numpy().astype(float), bands, group, patch))
            .float()
            .transpose(1, 2)
        )  # (n, bands, patch^2 * group), as demo.py feeds the model
        mine = hc.GroupSpectralEmbed(patch * patch, group, official.shape[-1]).eval()
        with torch.no_grad():
            mine.proj.weight.copy_(torch.eye(official.shape[-1]))
            mine.proj.bias.zero_()
        # the official gather reshapes the patch as (patch^2, bands): pixel-major, so the map is (b, bands, h, w)
        out = mine(x.permute(0, 3, 1, 2))
        ok &= report(
            f"SpectralFormer GSE tokens bands={bands} patch={patch} group={group}", official, out
        )
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    a = ap.parse_args()
    good = True
    for chk in (check_vmamba, check_vim, check_spectralformer):
        try:
            good &= chk(a.root)
        except Exception as e:  # noqa: BLE001  (report every block, then fail)
            print(f"{chk.__name__:<44} ERROR {type(e).__name__}: {e}")
            good = False
    print("ALL OK" if good else "SOME MISMATCH")
    raise SystemExit(0 if good else 1)
