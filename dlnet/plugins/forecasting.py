"""Forecasting plugin: windows of one long series, split IN TIME ORDER (upgrade/v2.8.0.md, Tier 1).

File: `.npz` with `series` (T,) or (T, C): one long multichannel series. Options `--lookback` (L
samples in) and `--horizon` (H samples out). The network reads a window (C, L) and returns the next
H samples of every channel (H * C numbers, a multi-output regression). The split is train |
gap | validation | gap | test in time order (`array_data.build_forecast`): a random split of
overlapping windows would show the model its own future. The classical reference is persistence
(the last value repeated) plus ridge and a random forest on the same window.
"""

from __future__ import annotations

import argparse
import math

import numpy as np

from .. import array_data, reference
from ..cli_util import CliError
from ..zoo import families as recipes
from .arrays import ArrayPlugin

FORECAST_TRAIN_PY = '''"""Full training recipe for this forecaster. Usage:
    python train.py --data series.npz [--x-key series] [--lookback L] [--horizon H] [--epochs 100] [--seed 0] [--device auto] [--amp auto] [--lr 1e-3] [--wd 1e-2] [--batch 64]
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
ap.add_argument("--lookback", type=int, default=cfg["data"]["lookback"])
ap.add_argument("--horizon", type=int, default=cfg["data"]["horizon"])
ap.add_argument("--epochs", type=int, default=cfg["recipe"]["epochs"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
ap.add_argument("--lr", type=float, default=cfg["arch"]["lr"], help="learning rate (default: the searched one)")
ap.add_argument("--wd", type=float, default=cfg["arch"]["wd"], help="weight decay")
ap.add_argument("--batch", type=int, default=cfg["arch"]["batch"], help="batch size")
a = ap.parse_args()

series = array_data.load_x(a.data, a.x_key)
data = array_data.build_forecast(series, a.lookback, a.horizon, seed=cfg["split_seed"])
torch.manual_seed(a.seed)  # BEFORE the weights are made, as the search does: --seed repeats
model = build_model(cfg["arch"], data["in_dim"], data["out_dim"])
print(f"params={count_params(model):,} epochs={a.epochs}")
tr, best_val = core.train_full(
    model, data, a.lr, a.wd, a.batch, a.epochs, seed=a.seed,
    device=a.device, amp=a.amp, recipe=cfg["recipe"].get("name"),
)
core.report_final(tr)
core.save_artifacts(model, data, HERE)
print(f"saved {HERE / 'model.pt'} and preprocess.json; forecast with: python predict.py --data <series file>")
'''


class _Persistence(reference.Persistence):
    """`reference.Persistence`, with the shape (N,) of the targets for one step of one channel."""

    def predict(self, X):
        out = super().predict(X)
        return out[:, 0] if out.shape[1] == 1 else out


FOREST_WINDOWS, FOREST_VALUES = 50_000, 500_000


def _forest(windows: int, lags: int):
    """The random forest on windows of `lags` values. Each split looks at all of them while windows x lags
    is at most FOREST_VALUES, then at a random part, at least the square root (Breiman's rule for
    classification); a tree draws at most FOREST_WINDOWS windows. All values of 7000 windows of 2000 took
    18 minutes before the first training (BUG-337)."""
    from sklearn.ensemble import RandomForestRegressor

    rows = min(windows, FOREST_WINDOWS)
    share = min(1.0, max(lags**-0.5, FOREST_VALUES / (rows * lags)))
    return RandomForestRegressor(100, n_jobs=1, random_state=0, max_features=share,
                                 max_samples=rows if rows < windows else None)  # fmt: skip


class ForecastingPlugin(ArrayPlugin):
    """Multi-step forecasting of one long series, time-ordered split with a gap."""

    name = "forecasting"
    splits_groups = False
    kind = "forecast"
    domain = "timeseries"  # the recipes of the series families
    families = recipes.TIMESERIES
    train_template = FORECAST_TRAIN_PY
    metric_keys: tuple[str, ...] = ("rmse", "r2")
    tasks = ("forecasting",)
    split_unit = "time block (train | gap | validation | gap | test, in time order)"
    default_lookback, default_horizon = 48, 12

    def add_arguments(self, parser):
        for flag, kw in (
            (
                "--lookback",
                {
                    "type": int,
                    "default": self.default_lookback,
                    "help": "[forecasting] samples the model reads",
                },
            ),
            (
                "--horizon",
                {
                    "type": int,
                    "default": self.default_horizon,
                    "help": "[forecasting] samples it forecasts (also the gap between splits)",
                },
            ),
            (
                "--series",
                {
                    "help": "[forecasting] series identifier column when importing a multi-series CSV (e.g. store)",
                },
            ),
        ):
            try:
                parser.add_argument(flag, **kw)
            except argparse.ArgumentError:
                pass

    def zoo_input(self, data):
        return "ser", tuple(data["shape"]), self.head

    def detect(self, path):
        if not str(path).lower().endswith(".npz"):
            return 0.0
        try:
            with np.load(path) as z:
                ok = "series" in z.files and z["series"].ndim in (1, 2)
        except (OSError, ValueError):
            return 0.0
        return 0.97 if ok else 0.0

    def prepare(self, args):
        import zipfile

        from ..cli_util import EXIT_DATA, command_line

        if not zipfile.is_zipfile(args.data):
            raise CliError(
                f"{args.data!r} is not a .npz file; convert a time-series CSV using: "
                + command_line("dlnet", "import", str(args.data), "--as", "forecasting"),
                EXIT_DATA,
                error_id="E-DATA-UNUSABLE",
            )
        key = getattr(args, "x_key", None) or "series"
        asked = {k: getattr(args, k, None) for k in ("lookback", "horizon")}
        for k, v in asked.items():
            if v is not None and v < 1:
                raise CliError(f"--{k} must be at least 1, got {v}", error_id="E-OPTION-VALUE")
        lookback = asked["lookback"] or self.default_lookback
        horizon = asked["horizon"] or self.default_horizon
        d = array_data.build_forecast(
            array_data.load_x(args.data, key), lookback, horizon, seed=args.seed
        )
        d["keys"] = {"x_key": key, "lookback": lookback, "horizon": horizon}
        return d

    def profile(self, data):
        p = super().profile(data)
        p.update(lookback=data["info"]["lookback"], horizon=data["info"]["horizon"],
                 out_dim=data["out_dim"], samples=data["info"]["samples"])  # fmt: skip
        return p

    def reference(self, data):
        from sklearn.linear_model import Ridge

        pre = data["preprocess"]
        return reference.run_models(
            data,
            {
                "persistence": _Persistence(pre["mean"], pre["std"], pre["horizon"]),
                "ridge": Ridge(),
                "random_forest": _forest(len(data["Xtr"]), math.prod(data["Xtr"].shape[1:])),
            },
        )

    def data_config(self, data):
        return {"kind": self.kind, "shape": data["shape"], **data["keys"]}
