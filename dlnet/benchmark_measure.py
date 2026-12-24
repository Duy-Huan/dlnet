"""Parameters and FLOPs of the network of a package, measured the same way for every network of a
benchmark (`dlnet benchmark` copies this file into each package as `bench_measure.py` and runs it
there): `python bench_measure.py` prints one JSON line `{params, flops, shape}`. FLOPs are the
matrix-multiply and convolution FLOPs of ONE sample in evaluation mode
(`torch.utils.flop_counter.FlopCounterMode`, 2 x multiply-accumulates), the same counter the design
cost model uses. Self-contained: PyTorch only."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode


def measure(here: Path) -> dict:
    from model import build_model  # the model.py next to this script

    cfg = json.loads((here / "config.yaml").read_text(encoding="utf-8"))
    net = build_model(cfg["arch"], cfg["in_dim"], cfg["out_dim"]).eval()
    out: dict = {"params": sum(p.numel() for p in net.parameters()), "flops": None, "shape": None}
    dims = (cfg["arch"].get("input") or {}).get("dims")
    if dims:
        out["shape"] = [1, *dims]
        # the counter raises on a view of a parameter that goes into a layer (a learned token)
        net.requires_grad_(False)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            net(torch.zeros(*out["shape"]))
        out["flops"] = int(fc.get_total_flops())
    return out


if __name__ == "__main__":  # pragma: no cover - runs inside a package (tested in a subprocess)
    print("DLNET_MEASURE " + json.dumps(measure(Path(__file__).resolve().parent)))
