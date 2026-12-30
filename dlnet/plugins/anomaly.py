"""Anomaly-detection plugin (upgrade/v2.8.0.md, Tier 1: a task on an existing kind).

File: `.npz` with images `X` (N, H, W[, C]) and `anomaly` (N,) of 0/1 (1 = anomalous). The model
is an autoencoder from the reconstruction families, trained on the NORMAL images of the training
split only; an image's anomaly score is its reconstruction error and the metric is the AUROC of
that score against the labels on validation / test (`array_data.build_anomaly`). The references
are an isolation forest and a PCA residual, both fit on the same normal training images.
"""

from __future__ import annotations

import time

import numpy as np

from .. import array_data, core
from .arrays import ImageReconstructionPlugin

ANOMALY_TRAIN_PY = '''"""Full training recipe for this autoencoder. Usage:
    python train.py --data images.npz [--x-key X] [--epochs 100] [--seed 0] [--device auto] [--amp auto] [--lr 1e-3] [--wd 1e-2] [--batch 64]
Requires: torch, numpy.
"""
import argparse
import json
from pathlib import Path

import torch
import array_data
import core
from model import build_model, count_params

HERE = Path(__file__).resolve().parent  # runs from any folder
cfg = json.load(open(HERE / "config.yaml"))  # JSON is valid YAML
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--x-key", default=cfg["data"]["x_key"])
ap.add_argument("--y-key", default=cfg["data"]["y_key"], help="array of 0/1 labels (1 = anomalous)")
ap.add_argument("--epochs", type=int, default=cfg["recipe"]["epochs"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
ap.add_argument("--lr", type=float, default=cfg["arch"]["lr"], help="learning rate (default: the searched one)")
ap.add_argument("--wd", type=float, default=cfg["arch"]["wd"], help="weight decay")
ap.add_argument("--batch", type=int, default=cfg["arch"]["batch"], help="batch size")
a = ap.parse_args()

data = array_data.build_anomaly(
    array_data.load_x(a.data, a.x_key), array_data.load_x(a.data, a.y_key), seed=cfg["split_seed"]
)
torch.manual_seed(a.seed)  # BEFORE the weights are made, as the search does: --seed repeats
model = build_model(cfg["arch"], data["in_dim"], data["out_dim"])
print(f"params={count_params(model):,} epochs={a.epochs}")
tr, best_val = core.train_full(
    model, data, a.lr, a.wd, a.batch, a.epochs, seed=a.seed,
    device=a.device, amp=a.amp, recipe=cfg["recipe"].get("name"),
)
core.report_final(tr)
core.save_artifacts(model, data, HERE)
print(f"saved {HERE / 'model.pt'} and preprocess.json; predict with: python predict.py --data <new file>")
'''


class AnomalyPlugin(ImageReconstructionPlugin):
    """Images with a 0/1 anomaly label; a reconstruction autoencoder trained on normal images."""

    name = "anomaly"
    train_template = ANOMALY_TRAIN_PY
    metric_keys: tuple[str, ...] = ("auroc", "average_precision")
    tasks = ("anomaly",)
    split_unit = "image (stratified on the anomaly label)"
    label_key = "anomaly"

    def detect(self, path):
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            with np.load(path) as z:
                ok = {"X", self.label_key} <= set(z.files) and z["X"].ndim in (3, 4)
        except (OSError, ValueError):
            return 0.0
        return 0.97 if ok else 0.0

    def prepare(self, args):
        xk = getattr(args, "x_key", None) or "X"
        yk = getattr(args, "y_key", None) or self.label_key
        d = array_data.build_anomaly(
            array_data.load_x(args.data, xk), array_data.load_x(args.data, yk), seed=args.seed
        )
        d["keys"] = {"x_key": xk, "y_key": yk}
        return d

    def reference(self, data):
        """Isolation forest and the residual after a PCA of 8 components, fit on the normal training images."""
        from sklearn.ensemble import IsolationForest

        Xtr = data["Xnp"]["tr"]
        mu = Xtr.mean(0)
        k = min(8, *Xtr.shape)
        _, _, vt = np.linalg.svd(Xtr - mu, full_matrices=False)
        V = vt[:k]
        forest = IsolationForest(n_estimators=200, random_state=0).fit(Xtr)
        scorers = {
            "isolation_forest": lambda X: -forest.score_samples(X),
            "pca_residual": lambda X: ((X - mu) - (X - mu) @ V.T @ V).__pow__(2).mean(1),
        }
        out = []
        for name, score in scorers.items():
            t0 = time.time()
            res: dict = {"name": name, "seconds": 0.0, "samples": {}}
            for sp in ("va", "te"):
                pred = score(data["Xnp"][sp])
                res[sp] = core.compute_metrics(data["y_raw"][sp], pred, "anomaly", "auroc")
                res["samples"][sp] = core.samples_from(data, sp, pred)
            res["seconds"] = round(time.time() - t0, 2)
            out.append(res)
        out.sort(key=lambda r: -r["va"]["score"])
        return out

    def data_config(self, data):
        return {"kind": "reconstruction", "shape": data["shape"], **data["keys"]}
