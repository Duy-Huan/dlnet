"""Tabular plugin (CSV with one target column)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import ClassVar

from .. import core, generate, profile, reference, tabular_time, zoo
from ..cli_util import EXIT_DATA, CliError, command_line
from . import RESTORATION_TASKS, DomainPlugin, pick_task

HERE = Path(__file__).parent.parent

TRAIN_PY = '''"""Full training recipe for this baseline. Usage:
    python train.py --data data.csv [--target <column>] [--time <column>] [--date-format auto] [--epochs 100] [--seed 0] [--device auto] [--amp auto] [--lr 1e-3] [--wd 1e-2] [--batch 64]
Requires: torch, numpy, pandas.
"""
import argparse
import json
from pathlib import Path

import torch
import core
import tabular_time
from model import build_model, count_params

HERE = Path(__file__).resolve().parent  # runs from any folder
cfg = json.load(open(HERE / "config.yaml"))  # JSON is valid YAML
data_cfg = cfg.get("data") or {}
ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--target", default=data_cfg.get("target"))
ap.add_argument("--time", default=data_cfg.get("time_column"))
ap.add_argument("--date-format", default=data_cfg.get("date_format", "auto"))
ap.add_argument("--epochs", type=int, default=cfg["recipe"]["epochs"])
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="auto", help="auto | cpu | cuda | cuda:1 | mps")
ap.add_argument("--amp", default="auto", choices=["auto", "off", "bf16", "fp16"])
ap.add_argument("--lr", type=float, default=cfg["arch"]["lr"], help="learning rate (default: the searched one)")
ap.add_argument("--wd", type=float, default=cfg["arch"]["wd"], help="weight decay")
ap.add_argument("--batch", type=int, default=cfg["arch"]["batch"], help="batch size")
a = ap.parse_args()
if not a.target:
    raise SystemExit("error: --target is required (not recorded in config.yaml)")

if a.time:
    data = tabular_time.prepare_time_ordered(
        a.data, a.target, a.time, cfg["task"],
        seed=cfg["split_seed"], date_format=a.date_format, core_mod=core,
    )
else:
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
    extra_files: ClassVar[dict[str, Path]] = {"tabular_time.py": HERE / "tabular_time.py"}
    extra_dirs: ClassVar[dict[str, Path]] = {"zoo": HERE / "zoo"}
    train_template = TRAIN_PY
    test_template = TEST_PY
    metric_keys = ("accuracy", "balanced_accuracy", "rmse", "r2")
    formats = (".csv", ".tsv")
    tasks = ("classification", "regression", "multilabel")
    split_unit = "row"

    def data_config(self, data):
        pre = data.get("preprocess") or {}
        return {k: pre[k] for k in ("target", "time_column", "date_format") if pre.get(k)}

    def add_arguments(self, parser):
        parser.add_argument("-t", "--target", help="[tabular] target column (the label)")
        parser.add_argument(
            "--task",
            default="auto",
            choices=[
                "auto",
                "classification",
                "regression",
                "multilabel",
                "fusion",
                *RESTORATION_TASKS,
            ],
            help="[tabular] task kind (auto: from the label column); [hsi_sr] `fusion`: LR-HSI + simulated HR-MSI; "
            "[image_restoration] what to learn: denoising, deblurring or super_resolution",
        )
        try:
            parser.add_argument(
                "--time",
                help="[tabular] date/time column: sort oldest-to-newest and split 60/20/20 in time order "
                "(no future leakage); [forecasting] date/time column for CSV import",
            )
        except argparse.ArgumentError:
            pass
        try:
            parser.add_argument(
                "--date-format",
                default="auto",
                help="[tabular/forecasting] date order for --time: auto (infer from column), dmy "
                "(day/month/year), mdy (month/day/year), ymd, or a strftime pattern",
            )
        except argparse.ArgumentError:
            pass

    def detect(self, path):
        return 0.9 if str(path).lower().endswith((".csv", ".tsv")) else 0.0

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
            date_fmt = getattr(args, "date_format", None) or "auto"
            try:
                return tabular_time.prepare_time_ordered(
                    args.data,
                    args.target,
                    time_col,
                    lambda y: pick_task(y, args),
                    seed=args.seed,
                    date_format=date_fmt,
                    core_mod=core,
                )
            except ValueError as e:
                msg = str(e)
                if msg.startswith("--target "):
                    raise CliError(msg, error_id="E-TARGET-UNKNOWN") from None
                if msg.startswith("--time ") and "need at least" not in msg:
                    raise CliError(msg, error_id="E-OPTION-VALUE") from None
                if "--date-format" in msg:
                    raise CliError(msg, EXIT_DATA, error_id="E-OPTION-VALUE") from None
                raise CliError(msg, EXIT_DATA, error_id="E-DATA-UNUSABLE") from None
        warns = []
        # BUG-334: never split a table with a date-like column at random silently
        sample = core.read_table(args.data, nrows=200)
        targets = set(core.target_names(args.target))
        date_cols = [c for c in tabular_time.detect_date_columns(sample) if c not in targets]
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
