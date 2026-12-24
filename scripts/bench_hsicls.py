"""HSI classification blocks (v2.12.0) vs the best existing HSI family, same split / epochs / seeds.

    python scripts/bench_hsicls.py --data examples/hsi/indian_pines/input/Indian_pines_corrected.mat \
        --gt examples/hsi/indian_pines/input/Indian_pines_gt.mat --pca 30 --seeds 0 1 2 --epochs 20 \
        --out qa/reports/2.12.0/bench_hsicls_indian_pines.json

Every entry: width 64 (VMamba 32), depth 2, dropout 0.2, AdamW lr 1e-3, wd 1e-4, batch 64, the
`plain` recipe of core.train_full (best-validation checkpoint), the same pixel split per seed.
`label=family:key=value,...` overrides the recipe's configuration (ablations: `moe_aux0=spectral_moe:aux_weight=0.0`).
Reports test OA / AA / kappa, parameters, seconds per epoch, and mean +- std over the seeds; the
noise threshold for calling a difference real is `2 * max(std)` of the two entries compared.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from dlnet import core, hsi_data
from dlnet.zoo import build_model, count_params, families

DEFAULT = (
    "resnet2d", "cnn2d", "spec_transformer", "mambahsi", "vmamba:width=32", "vim_hsi",
    "spectralformer:depth=3", "spectral_moe", "moe_aux0=spectral_moe:aux_weight=0.0",
)  # fmt: skip


def parse(entry: str):
    label, _, rest = entry.partition("=") if "=" in entry.split(":")[0] else ("", "", entry)
    fam, _, over = (rest or entry).partition(":")
    cfg = {"family": fam, "width": 64, "depth": 2, "dropout": 0.2}
    for kv in filter(None, over.split(",")):
        k, v = kv.split("=")
        cfg[k] = float(v) if "." in v else int(v)
    return label or entry, cfg


def run(data, label, cfg, seed, epochs):
    dims = (data["in_dim"], data["patch"], data["patch"])
    spec = families.hsi(cfg, dims)
    torch.manual_seed(seed)
    model = build_model({"spec": spec, "input": {"kind": "map", "dims": list(dims)}, "head": "cls",
                         "out_dim": data["out_dim"], "dropout": cfg["dropout"]})  # fmt: skip
    t = time.time()
    tr, _ = core.train_full(model, data, 1e-3, 1e-4, 64, epochs, seed=seed, recipe="plain")
    sec = time.time() - t
    m = tr.evaluate("te")
    return {"label": label, "seed": seed, "params": count_params(model), "seconds": round(sec, 1),
            "sec_per_epoch": round(sec / epochs, 2),
            **{k: round(float(m[k]), 4) for k in ("accuracy", "balanced_accuracy", "kappa")}}  # fmt: skip


def step_times(entries, bands, patch, batch, reps):
    """Median seconds of one training step (forward + backward) per entry on random data, per band count."""
    rows = []
    for e in entries:
        label, cfg = parse(e)
        for b in bands:
            try:
                spec = families.hsi(cfg, (b, patch, patch))
                model = build_model({"spec": spec, "input": {"kind": "map", "dims": [b, patch, patch]},
                                     "head": "cls", "out_dim": 16, "dropout": cfg["dropout"]})  # fmt: skip
            except (
                ValueError
            ) as err:  # a length limit: report it, as the limit is part of the result
                rows.append({"label": label, "bands": b, "error": str(err)[:90]})
                continue
            x, ts = torch.randn(batch, b, patch, patch), []
            model.train()
            for i in range(reps + 1):
                t = time.perf_counter()
                model(x).float().sum().backward()
                ts.append(time.perf_counter() - t)
            rows.append({"label": label, "bands": b, "params": count_params(model),
                         "step_seconds": round(float(np.median(ts[1:])), 3)})  # fmt: skip
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data")
    ap.add_argument("--gt")
    ap.add_argument(
        "--time-only",
        action="store_true",
        help="time one training step per entry instead of training",
    )
    ap.add_argument("--bands", type=int, nargs="+", default=[30, 100, 200, 300])
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--pca", type=int, default=30)
    ap.add_argument("--patch", type=int, default=9)
    ap.add_argument("--split", default="pixel", choices=["pixel", "block"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--entries", nargs="+", default=list(DEFAULT))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.time_only:
        out = step_times(a.entries, a.bands, a.patch, a.batch, a.reps)
        with open(a.out, "w") as fh:
            json.dump({"args": vars(a), "rows": out}, fh, indent=1)
        for r in out:
            print(json.dumps(r))
        raise SystemExit(0)
    if not (a.data and a.gt):
        ap.error("--data and --gt are required unless --time-only")
    cube, gt = hsi_data.load(a.data, a.gt)
    rows = []
    for seed in a.seeds:
        data = hsi_data.build(cube, gt, a.split, seed, a.patch, a.pca)
        for e in a.entries:
            label, cfg = parse(e)
            r = run(data, label, cfg, seed, a.epochs)
            rows.append(r)
            print(json.dumps(r), flush=True)
    summary = {}
    for e in a.entries:
        label = parse(e)[0]
        mine = [r for r in rows if r["label"] == label]
        summary[label] = {
            "oa_mean": round(float(np.mean([r["accuracy"] for r in mine])), 4),
            "oa_std": round(float(np.std([r["accuracy"] for r in mine])), 4),
            "aa_mean": round(float(np.mean([r["balanced_accuracy"] for r in mine])), 4),
            "kappa_mean": round(float(np.mean([r["kappa"] for r in mine])), 4),
            "params": mine[0]["params"],
            "sec_per_epoch": round(float(np.mean([r["sec_per_epoch"] for r in mine])), 2),
        }
    with open(a.out, "w") as fh:
        json.dump({"args": vars(a), "rows": rows, "summary": summary}, fh, indent=1)
    for f, s in sorted(summary.items(), key=lambda kv: -kv[1]["oa_mean"]):
        print(f"{f:<22} OA {s['oa_mean']:.4f} ± {s['oa_std']:.4f}  AA {s['aa_mean']:.4f}  kappa {s['kappa_mean']:.4f}  "
              f"params {s['params']:,}  {s['sec_per_epoch']} s/epoch")  # fmt: skip
