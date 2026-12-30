"""Tabular plugin (CSV with one target column)."""

from __future__ import annotations

import argparse
import warnings as _warnings
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from .. import core, generate, profile, reference, zoo
from ..cli_util import EXIT_DATA, CliError, command_line
from . import DomainPlugin, pick_task

HERE = Path(__file__).parent.parent

TRAIN_PY = '''"""Full training recipe for this baseline. Usage:
    python train.py --data data.csv --target <column> [--epochs 100] [--seed 0] [--device auto] [--amp auto] [--lr 1e-3] [--wd 1e-2] [--batch 64]
Requires: torch, numpy, pandas.
"""
import argparse
import json
from pathlib import Path

import torch
import core
from model import build_model, count_params

HERE = Path(__file__).resolve().parent  # runs from any folder
cfg = json.load(open(HERE / "config.yaml"))  # JSON is valid YAML
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--target", required=True)
ap.add_argument("--epochs", type=int, default=cfg["recipe"]["epochs"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
ap.add_argument("--lr", type=float, default=cfg["arch"]["lr"], help="learning rate (default: the searched one)")
ap.add_argument("--wd", type=float, default=cfg["arch"]["wd"], help="weight decay")
ap.add_argument("--batch", type=int, default=cfg["arch"]["batch"], help="batch size")
a = ap.parse_args()

X, y, cols = core.load_csv(a.data, a.target)
data = core.prepare(X, y, cfg["task"], seed=cfg["split_seed"])
data["preprocess"].update(columns=cols, target=a.target)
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

TEST_PY = """import json
from pathlib import Path

import torch

from model import build_model


def test_forward_shape():
    cfg = json.load(open(Path(__file__).parent.parent / "config.yaml"))
    m = build_model(cfg["arch"], cfg["in_dim"], cfg["out_dim"]).eval()
    out = m(torch.randn(4, cfg["in_dim"]))
    assert out.shape == (4, cfg["out_dim"])
"""


class TabularPlugin(DomainPlugin):
    name = "tabular"
    model_file = HERE / "zoo_model.py"
    extra_dirs: ClassVar[dict[str, Path]] = {"zoo": HERE / "zoo"}
    train_template = TRAIN_PY
    test_template = TEST_PY
    metric_keys = ("accuracy", "balanced_accuracy", "rmse", "r2")
    formats = (".csv", ".tsv")
    tasks = ("classification", "regression", "multilabel")
    split_unit = "row"

    def add_arguments(self, parser):
        parser.add_argument("-t", "--target", help="[tabular] target column (the label)")
        parser.add_argument(
            "--task",
            default="auto",
            choices=["auto", "classification", "regression", "multilabel", "fusion"],
            help="[tabular] task kind (auto: from the label column); [hsi_sr] `fusion`: LR-HSI + simulated HR-MSI",
        )
        try:
            parser.add_argument(
                "--time",
                help="[tabular] date/time column: sort oldest-to-newest and split 60/20/20 in time order "
                "(no future leakage); [forecasting] date/time column for CSV import",
            )
        except argparse.ArgumentError:
            pass

    def detect(self, path):
        return 0.9 if str(path).lower().endswith((".csv", ".tsv")) else 0.0

    def _prepare_time_ordered(self, path: str, target: str, time_col: str, args) -> dict:
        """Sort rows by `time_col` ascending and split 60/20/20 in time order (train oldest, test newest)."""
        import pandas as pd

        warns: list[str] = []

        def warn(msg: str) -> None:
            print(f"[load] {msg}")
            warns.append(msg)

        df = core.read_table(path)
        targets = core.target_names(target)
        for t in targets:
            if t not in df.columns:
                raise CliError(
                    f"--target {t!r} is not a column of {path}; columns: {list(df.columns)}",
                    error_id="E-TARGET-UNKNOWN",
                )
        if time_col not in df.columns:
            raise CliError(
                f"--time {time_col!r} is not a column of {path}; columns: {list(df.columns)}",
                error_id="E-OPTION-VALUE",
            )
        if time_col in targets:
            raise CliError(
                f"--time {time_col!r} cannot be the same as --target {target!r}",
                error_id="E-OPTION-VALUE",
            )
        df = df.dropna(subset=targets)
        if pd.api.types.is_numeric_dtype(df[time_col]):
            ts = pd.to_numeric(df[time_col], errors="coerce")
        else:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                ts = pd.to_datetime(df[time_col], errors="coerce")
        bad_t = int(ts.isna().sum())
        if bad_t:
            warn(f"column {time_col!r}: {bad_t} row(s) with unparseable time value dropped")
            df = df[ts.notna()].copy()
            ts = ts[ts.notna()]
        if ts.nunique() < 3:
            raise CliError(
                f"--time {time_col!r}: need at least 3 distinct timestamps for a time-ordered split",
                EXIT_DATA,
                error_id="E-DATA-UNUSABLE",
            )
        order = np.argsort(ts.to_numpy(), kind="mergesort")
        df = df.iloc[order].reset_index(drop=True)
        ts_sorted = ts.iloc[order]
        # Convert the time column to numeric elapsed units so it never explodes into one-hot strings
        if pd.api.types.is_datetime64_any_dtype(ts_sorted):
            elapsed = (ts_sorted - ts_sorted.iloc[0]).dt.total_seconds().to_numpy(dtype=np.float32)
        else:
            elapsed = (ts_sorted - ts_sorted.iloc[0]).to_numpy(dtype=np.float32)
        y = df[targets[0]].to_numpy() if len(targets) == 1 else df[targets].to_numpy(np.float32)
        feats = df.drop(columns=targets).copy()
        feats[time_col] = elapsed
        X_df = pd.get_dummies(feats).apply(pd.to_numeric, errors="coerce").astype("float32")
        X = X_df.to_numpy(dtype=np.float32)
        X[core._no_number(X)] = np.nan
        cols = list(X_df.columns)
        task, notes = pick_task(y, args)
        yt, classes = core.encode_target(y, task)
        n = len(yt)
        a, b = int(0.6 * n), int(0.8 * n)
        tr, va, te = np.arange(0, a), np.arange(a, b), np.arange(b, n)
        X = X.astype(np.float32, copy=True)
        med = np.nanmedian(X[tr], axis=0)
        med = np.where(np.isnan(med), 0.0, med)
        bad = np.isnan(X)
        X[bad] = np.take(med, np.nonzero(bad)[1])
        mu = X[tr].mean(0, dtype=np.float64).astype(np.float32)
        sd = core.spread(X[tr], constant=core.LEFT_OUT)
        Xs = ((X - mu) / sd).astype(np.float32)
        d: dict = {
            "task": task,
            "classes": classes,
            "in_dim": X.shape[1],
            "seed": args.seed,
            "preprocess": {
                "type": "table",
                "median": med,
                "mean": mu,
                "std": sd,
                "columns": cols,
                "target": target,
                "time_column": time_col,
            },
        }
        if task == "multilabel":
            d["y_raw"] = {
                k: yt[i].astype(np.int64) for k, i in zip(("tr", "va", "te"), (tr, va, te))
            }
            d["out_dim"] = yt.shape[1]
            d["primary"] = "f1_macro"
            y_tensor = yt
        elif task == "regression":
            if yt.ndim == 2 and yt.shape[1] > 1:
                d["y_raw"] = {k: yt[i] for k, i in zip(("tr", "va", "te"), (tr, va, te))}
                d["y_mean"] = yt[tr].mean(0, dtype=np.float64).tolist()
                d["y_std"] = core.spread(yt[tr]).tolist()
                d["out_dim"] = yt.shape[1]
            else:
                yt = yt.reshape(len(yt))
                d["y_raw"] = {k: yt[i] for k, i in zip(("tr", "va", "te"), (tr, va, te))}
                d["y_mean"] = float(yt[tr].mean(dtype=np.float64))
                d["y_std"] = float(core.spread(yt[tr]))
                d["out_dim"] = 1
            d["primary"] = "neg_rmse"
            y_tensor = ((yt - np.asarray(d["y_mean"])) / np.asarray(d["y_std"])).astype(np.float32)
        else:
            d["y_raw"] = {k: yt[i] for k, i in zip(("tr", "va", "te"), (tr, va, te))}
            d["out_dim"] = len(classes)
            counts = np.bincount(yt[tr], minlength=len(classes))
            cmin, cmax = int(np.min(counts)), int(np.max(counts))
            d["primary"] = "accuracy" if cmin / max(cmax, 1) > 0.3 else "balanced_accuracy"
            y_tensor = yt
        d["Xnp"] = {k: Xs[i] for k, i in zip(("tr", "va", "te"), (tr, va, te))}
        for k, i in zip(("tr", "va", "te"), (tr, va, te)):
            d["X" + k] = torch.from_numpy(Xs[i])
            d["y" + k] = torch.from_numpy(y_tensor[i])
        warn(
            f"split in time order by {time_col!r} (oldest 60% train, next 20% val, newest 20% test)"
        )
        d["warnings"] = warns + notes
        return d

    def prepare(self, args):
        if not args.target:
            from ..cli_tools import _csv_columns, name_some

            names = name_some(_csv_columns(Path(args.data)))  # an agent sees only this message
            raise CliError(
                f"tabular data (CSV) needs --target <column>; columns: {names}; the last is usually "
                "the label",
                error_id="E-TARGET-REQUIRED",
            )
        time_col = getattr(args, "time", None)
        if time_col:
            return self._prepare_time_ordered(args.data, args.target, time_col, args)
        warns = []
        # BUG-334: never split a table with a date-like column at random silently
        from ..importers.tables import detect_date_columns

        sample = core.read_table(args.data, nrows=200)
        targets = set(core.target_names(args.target))
        date_cols = [c for c in detect_date_columns(sample) if c not in targets]
        if date_cols:
            import pandas as pd

            dc = date_cols[0]
            cat_cols = [
                str(c)
                for c in sample.columns
                if str(c) not in (*targets, dc) and not pd.api.types.is_numeric_dtype(sample[c])
            ]
            fc_argv = [
                "dlnet",
                "design",
                "--data",
                str(args.data),
                "--plugin",
                "forecasting",
                "--time",
                dc,
            ]
            if cat_cols:
                fc_argv += ["--series", cat_cols[0]]
            fc_argv += ["--target", str(args.target)]
            note = (
                f"column {dc!r} looks like a date/time, so a random split uses future rows to predict "
                f"the past. For a time-ordered tabular split pass `--time {dc}`; for multi-step "
                f"forecasting run: {command_line(*fc_argv)}"
            )
            print(f"[load] {note}")
            warns.append(note)
        X, y, cols = core.load_csv(args.data, args.target, warns)
        task, notes = pick_task(y, args)
        d = core.prepare(X, y, task, seed=args.seed)
        d["warnings"] = warns + d.get("warnings", []) + notes
        d["preprocess"].update(columns=cols, target=args.target)
        return d

    def profile(self, data):
        return profile.profile(data)

    def generate(self, prof, n_per_family, seed):
        return generate.generate(prof, n_per_family=n_per_family, seed=seed)

    def zoo_input(self, data):
        return "vec", (data["in_dim"],), "cls"

    def build_model(self, cfg, in_dim, out_dim):
        return zoo.build_model(cfg, in_dim, out_dim)

    def reference(self, data):
        return reference.run_reference(data)
