"""scripts/bench_design_vs_baseline.py: the verdict rule, the offline datasets and a tiny real run."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pandas")
pytest.importorskip("sklearn")

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "bench_dvb", ROOT / "scripts" / "bench_design_vs_baseline.py"
)
bench = importlib.util.module_from_spec(spec)
sys.modules["bench_dvb"] = bench
spec.loader.exec_module(bench)


def _verdicts(a, b, noise):
    return bench.decide([bench.judge(a, b, noise)])[0]["verdict"]


def test_a_clear_and_consistent_gain_is_a_win():
    a = [0.90, 0.91, 0.92, 0.90, 0.93]
    b = [0.80, 0.82, 0.81, 0.79, 0.80]
    assert _verdicts(a, b, noise=0.02) == "win"


def test_a_clear_and_consistent_deficit_is_a_loss():
    a = [0.70, 0.72, 0.71, 0.69, 0.71]
    b = [0.80, 0.82, 0.81, 0.79, 0.80]
    assert _verdicts(a, b, noise=0.02) == "loss"


def test_a_significant_gain_inside_the_sampling_noise_is_a_tie():
    a = [0.801, 0.812, 0.803, 0.806, 0.810]
    b = [0.800, 0.810, 0.800, 0.805, 0.808]  # always a bit better, but 0.002 is under the noise
    assert _verdicts(a, b, noise=0.05) == "tie"


def test_a_noisy_difference_is_a_tie_and_equal_runs_are_a_tie():
    assert _verdicts([0.9, 0.7, 0.85, 0.6, 0.95], [0.8, 0.8, 0.8, 0.8, 0.8], noise=0.01) == "tie"
    assert _verdicts([0.8] * 5, [0.8] * 5, noise=0.01) == "tie"  # no variance: p is None


def test_holm_makes_the_second_comparison_stricter():
    a = [0.90, 0.91, 0.92, 0.90, 0.93]
    rows = bench.decide([bench.judge(a, [0.85, 0.91, 0.90, 0.89, 0.90], 0.0),
                         bench.judge(a, [0.60, 0.65, 0.62, 0.58, 0.66], 0.0)])  # fmt: skip
    assert rows[1]["p_adj"] is not None and rows[0]["p_adj"] >= rows[0]["p"]
    assert rows[1]["verdict"] == "win"


@pytest.mark.parametrize("name", ["wine", "breast_cancer", "digits", "diabetes"])
def test_the_tabular_datasets_are_written_offline(tmp_path, name):
    path, extra = bench.builders()[name](tmp_path)
    import pandas as pd

    df = pd.read_csv(path)
    assert extra == ["--target", "y"] and "y" in df and len(df) > 100 and df.shape[1] > 5


def test_the_image_series_and_scene_datasets_have_the_shapes_the_plugins_read(tmp_path):
    b = bench.builders()
    p, extra = b["digits_image"](tmp_path)
    z = np.load(p)
    assert z["X"].shape == (1797, 8, 8) and extra == []
    p, _ = b["series"](tmp_path)
    z = np.load(p)
    assert z["X"].shape == (360, 64, 1) and set(z["y"]) == {0, 1, 2}
    p, extra = b["hsi_scene"](tmp_path)
    z = np.load(p)
    assert z["cube"].shape == (48, 48, 40) and z["gt"].max() == 4 and extra == ["--split", "block"]


def test_every_dataset_is_routed_to_the_plugin_it_is_meant_for(tmp_path):
    from dlnet import plugins

    want = {
        "wine": "tabular",
        "digits_image": "image_classification",
        "series": "timeseries",
        "hsi_scene": "hsi",
    }
    for name, plugin in want.items():
        path, _ = bench.builders()[name](tmp_path)
        assert plugins.route(str(path)).name == plugin, name


def test_an_unknown_dataset_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="unknown dataset"):
        bench.main(["--datasets", "nope", "--out-dir", str(tmp_path)])


def test_a_quick_run_writes_the_json_and_the_markdown(tmp_path):
    assert bench.main(["--quick", "--out-dir", str(tmp_path)]) == 0
    raw = json.loads((tmp_path / "design-vs-baseline.json").read_text())
    (ds,) = raw["datasets"]
    assert ds["dataset"] == "wine" and ds["seeds"] == 2 and len(ds["runs"]) == 2
    run = ds["runs"][0]
    assert run["top1"]["params"] > 0 and run["top1"]["flops"] > 0 and run["classical"]["name"]
    assert run["standard"] and {"mlp", "resmlp"} >= {n["name"] for n in run["standard"]}
    assert all(n["params"] > 0 and n["flops"] > 0 for n in run["standard"])
    assert set(ds["comparisons"]) == {"classical", "standard"}
    assert all(c["verdict"] in ("win", "tie", "loss") for c in ds["comparisons"].values())
    md = (tmp_path / "design-vs-baseline.md").read_text()
    assert "| wine |" in md and "Where DLNet does not win" in md and "Tally" in md


def test_a_large_gap_that_is_not_significant_is_flagged_as_behind():
    r = bench.decide([bench.judge([0.9, 0.5, 0.95, 0.4, 0.85], [0.99] * 5, noise=0.01)])[0]
    assert r["verdict"] == "tie" and r["note"] == "behind, not significant"
    r = bench.decide([bench.judge([0.8] * 5, [0.8] * 5, noise=0.01)])[0]
    assert "note" not in r


def test_the_markdown_is_rebuilt_from_the_json_without_training(tmp_path):
    assert bench.main(["--quick", "--out-dir", str(tmp_path)]) == 0
    md = tmp_path / "design-vs-baseline.md"
    first = md.read_text()
    md.unlink()
    assert bench.main(["--redo-md", "--out-dir", str(tmp_path)]) == 0
    assert md.read_text() == first
    assert "## Per seed" in first and "## Reading the table" in first


def test_a_final_share_run_scores_the_top1_after_the_retrain(tmp_path):
    out = tmp_path / "o"
    assert bench.main(["--quick", "--final-share", "0.4", "--out-dir", str(out)]) == 0
    raw = json.loads((out / "design-vs-baseline.json").read_text())
    top = raw["datasets"][0]["runs"][0]["top1"]
    assert top["final_epochs"] > top["search_epochs"] and top["epochs"] == top["final_epochs"]
    assert "--final-share 0.4" in raw["meta"]["design_args"]
    plain = tmp_path / "p"
    assert bench.main(["--quick", "--out-dir", str(plain)]) == 0
    t0 = json.loads((plain / "design-vs-baseline.json").read_text())["datasets"][0]["runs"][0][
        "top1"
    ]
    assert "final_epochs" not in t0 and t0["epochs"] == t0["search_epochs"]
