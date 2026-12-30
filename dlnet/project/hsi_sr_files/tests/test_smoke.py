"""A short train + eval + figures run on the synthetic scene, in a scratch copy of the project."""

from __future__ import annotations

import csv
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from __PKG__.cli import eval_main, figures_main, split_main, train_main
from __PKG__.lib import explog

ROOT = Path(__file__).resolve().parent.parent
# its own small scene: this test must pass when the project reads real files, too
SPLIT = {"kind": "hsi_sr", "seed": 0, "scale": 2, "patch": 16, "stride": None, "degradation": "bicubic",
         "blur": None, "noise_snr": None, "valid_max": None, "keep_invalid": False, "place": 0,
         "scenes": {"synthetic": {"file": None, "cube_key": None, "shape": [96, 48, 4]}}}  # fmt: skip
SMOKE = """id: E001
hypothesis: "smoke"
seeds: [1, 2]
data: {scenes: [synthetic], splits: splits/splits.json}
model: {name: small_edsr, small_edsr: {width: 8, blocks: 1}}
train: {epochs: 2, loss: l1, batch_size: 16}
"""


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)  # a test is not a run to record
    shutil.copytree(ROOT / "configs", tmp_path / "configs")
    base = tmp_path / "configs" / "base.yaml"
    base.write_text("data: {dir: data, splits: splits/splits.json, scenes: [synthetic]}\n"
                    "train: {lr: 0.001}\n", encoding="utf-8")  # fmt: skip
    for name in ("splits", "data", "experiments"):
        (tmp_path / name).mkdir()
    (tmp_path / "splits" / "splits.json").write_text(json.dumps(SPLIT), encoding="utf-8")
    (tmp_path / "data" / "manifest.json").write_text(
        '{"version": 1, "files": {}}\n', encoding="utf-8"
    )
    log = tmp_path / "experiments" / "LOG.md"
    explog.new_log(log)
    for name, text in (
        ("E001", SMOKE),
        ("E002", SMOKE.replace("small_edsr, ", "back_projection, ")),
    ):
        (tmp_path / "configs" / "exp" / f"{name}.yaml").write_text(text, encoding="utf-8")
        explog.append_row(log, {"ID": name, "hypothesis": "smoke", "config": f"configs/exp/{name}.yaml",
                                "status": "planned"})  # fmt: skip
    assert split_main(["--root", str(tmp_path)]) == 0  # fills in the regions
    return tmp_path


def test_a_dirty_tree_is_refused_unless_allowed(scratch):
    with pytest.raises(RuntimeError, match="uncommitted"):
        train_main(["E001", "--root", str(scratch)])


def test_train_eval_and_figures(scratch):
    where = ["--root", str(scratch)]
    for name in ("E001", "E002"):
        assert train_main([name, *where, "--allow-dirty", "--device", "cpu"]) == 0
    seed = scratch / "runs" / "E001" / "seed-2"
    assert (
        "te"
        not in json.loads((seed / "scores.json").read_text(encoding="utf-8"))["synthetic"]["model"]
    )
    for name in ("E001", "E002"):
        assert eval_main([name, *where, "--device", "cpu"]) == 0
    row = explog.read_rows(scratch / "experiments" / "LOG.md")[0]
    assert row["status"] == "done" and row["commit"].endswith("+dirty")
    assert "val_psnr=" in row["result"] and "test_psnr=" in row["result"]
    assert row["result"].endswith("seeds=2")
    with np.load(seed / "synthetic" / "samples.npz") as z:
        assert len(z["te.se"]) == len(z["te.psnr"]) == len(z["te.units"])
    assert figures_main(where) == 0
    rows = list(csv.DictReader((scratch / "paper" / "tables" / "results.csv").open()))
    assert [r["method"] for r in rows] == ["bicubic", "back_projection", "E001", "E002"]
    assert rows[3]["psnr"] == rows[1]["psnr"] and float(rows[3]["psnr_sd"]) == 0
    assert "SYNTHETIC" in (scratch / "paper" / "tables" / "results.tex").read_text(encoding="utf-8")
    for name in ("learning_curves", "E001_synthetic_tile", "E001_synthetic_spectrum"):
        assert (scratch / "paper" / "figures" / f"{name}.svg").is_file()


def test_eval_needs_a_model_trained_on_this_split(scratch):
    where = ["--root", str(scratch)]
    with pytest.raises(FileNotFoundError):
        eval_main(["E001", *where])
    train_main(["E001", *where, "--seeds", "1", "--allow-dirty", "--device", "cpu"])
    split_main([*where, "--place", "1"])
    with pytest.raises(RuntimeError, match="test region"):
        eval_main(["E001", *where, "--seeds", "1"])
