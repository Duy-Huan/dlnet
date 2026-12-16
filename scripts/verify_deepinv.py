"""Numerical equivalence of the DeepInverse blocks (dlnet/zoo/ops_deepinv.py) with the original modules.

    git clone https://github.com/deepinv/deepinv /tmp/deepinv && git -C /tmp/deepinv checkout 4379445  # BSD-3
    python scripts/verify_deepinv.py --deepinv /tmp/deepinv

The original `deepinv.models.DnCNN` / `DRUNet` are run unchanged (random initial weights, no download);
weights are copied by name with `strict=True` and the outputs on one random input are compared in eval
mode. DRUNet takes a noise-level channel: the reference runs with sigma = 0, so that channel is zero
and DLNet's blind variant (no such channel) gets the reference head weight without that input column.
The test size is 32 x 32, where DeepInverse takes its plain path (no padding or splitting).
"""

from __future__ import annotations

import argparse
import importlib.metadata as md
import sys

import torch

from dlnet.zoo import ops_deepinv as DI


def _import_deepinv(repo):
    real = (
        md.metadata
    )  # deepinv reads its own package metadata at import; the clone is not installed
    md.metadata = lambda n: (
        {"Name": "deepinv", "Summary": "", "Version": "0", "Author": "", "Project-URL": ""}
        if n == "deepinv" else real(n)
    )  # fmt: skip
    sys.path.insert(0, repo)
    import deepinv  # needs: numpy matplotlib tqdm torchvision torchmetrics einops requests h5py natsort

    return deepinv


def check_dncnn(models):
    ok = True
    for c, depth, nf, norm in [(3, 5, 8, "none"), (4, 4, 8, "batch"), (2, 6, 4, "instance")]:
        ref = models.DnCNN(in_channels=c, out_channels=c, depth=depth, nf=nf, pretrained=None,
                           norm={"none": None, "batch": "batch_norm", "instance": "instance_norm"}[norm]).eval()  # fmt: skip
        mine = DI.DnCNN(c, depth, nf, norm).eval()
        with torch.no_grad():
            for p in ref.parameters():
                p.normal_(0, 0.2)
        mine.load_state_dict(ref.state_dict(), strict=True)
        x = torch.randn(2, c, 32, 32)
        with torch.no_grad():
            ok &= _report(f"DnCNN c={c} depth={depth} nf={nf} norm={norm}", ref(x), mine(x))
    return ok


def check_drunet(models):
    ok = True
    for c, nc0, nb in [(3, 8, 1), (4, 8, 2)]:
        ref = models.DRUNet(in_channels=c, out_channels=c, nc=(nc0, 2 * nc0, 4 * nc0, 8 * nc0), nb=nb,
                            pretrained=None).eval()  # fmt: skip
        mine = DI.DRUNet(c, nc0, nb).eval()
        with torch.no_grad():
            for p in ref.parameters():
                p.normal_(0, 0.1)
        sd = dict(ref.state_dict())
        sd["m_head.weight"] = sd["m_head.weight"][:, :c]  # drop the noise-level input channel
        mine.load_state_dict(sd, strict=True)
        x = torch.randn(2, c, 32, 32)
        with torch.no_grad():
            ok &= _report(f"DRUNet c={c} nc0={nc0} nb={nb}", ref(x, 0.0), mine(x))
    return ok


def _report(name, ref, out, tol=1e-4):
    err = (ref - out).abs().max().item()
    good = err < tol * max(1.0, ref.abs().max().item())
    print(f"{name:<40} max|diff| = {err:.2e}  {'OK' if good else 'MISMATCH'}")
    return good


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deepinv", required=True, help="path of the deepinv clone")
    a = ap.parse_args()
    models = _import_deepinv(a.deepinv).models
    torch.manual_seed(0)
    ok = check_dncnn(models) & check_drunet(models)
    print("all match" if ok else "MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
