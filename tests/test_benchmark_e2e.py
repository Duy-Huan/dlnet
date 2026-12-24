"""v2.19.0 `dlnet benchmark` through the real CLI, once per kind of data: tabular, image, series and
HSI patches. The user's file is the TEMPLATE `dlnet benchmark --template KIND` prints, unchanged,
as a new user would start; the baselines are a real `dlnet design`. Real trainings, a few minutes."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

pytestmark = pytest.mark.e2e

DATA_KINDS = ("tabular", "image", "series", "hsi")


def _dlnet(cwd, *argv, timeout=900):
    return subprocess.run([sys.executable, "-m", "dlnet", *argv], cwd=cwd, capture_output=True, text=True,
                          timeout=timeout, check=False)  # fmt: skip


def _images(n=240, s=8, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(scale=0.5, size=(n, s, s)).astype(np.float32)
    y = rng.integers(0, 2, n)
    for i in range(n):
        k = rng.integers(1, s - 1)
        if y[i]:
            X[i, k, :] += 2.0
        else:
            X[i, :, k] += 2.0
    return X, y


def _series(n=240, t=32, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    tt = np.arange(t)[None, :, None]
    freq = np.where(y, 0.9, 0.3)[:, None, None]
    X = np.sin(freq * tt + rng.uniform(0, 6.28, (n, 1, 1))) + rng.normal(scale=0.3, size=(n, t, 2))
    return X.astype(np.float32), y


@pytest.mark.parametrize("kind", DATA_KINDS)
def test_the_template_of_a_kind_benchmarks_against_a_real_design(
    kind, tmp_path, tabular_csv, hsi_npz
):
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    extra_design: list[str] = []
    extra_bench: list[str] = []
    if kind == "tabular":
        data = "data/d.csv"
        (ws / data).write_text(tabular_csv.read_text())
        extra_design = extra_bench = ["--target", "y"]
    elif kind == "image":
        data = "data/d.npz"
        X, y = _images()
        np.savez(ws / data, X=X, y=y)
    elif kind == "series":
        data = "data/d.npz"
        X, y = _series()
        np.savez(ws / data, X=X, y=y)
    else:
        data = "data/d.npz"
        (ws / data).write_bytes(hsi_npz.read_bytes())
        extra_design = ["--patch", "5", "--pca", "12"]
    d = _dlnet(ws, "design", "--data", data, "--budget", "60s", "--topk", "2", "--per-family", "1", *extra_design,
               "--out", "runs/r")  # fmt: skip
    assert d.returncode == 0, d.stdout + d.stderr
    t = _dlnet(ws, "benchmark", "--template", kind)
    assert t.returncode == 0 and "class Net(nn.Module)" in t.stdout
    (ws / "mymodel.py").write_text(t.stdout)  # the file as printed: no edit
    common = ["--model", "mymodel.py:Net", "--against", "runs/r", "--data", data, *extra_bench]
    chk = _dlnet(ws, "benchmark", "check", *common, "--device", "cpu")
    assert chk.returncode == 0 and "mymodel.py:Net: ok" in chk.stdout, chk.stdout + chk.stderr
    cmd = ["benchmark", *common, "--epochs", "2", "--seeds", "3", "--lr-grid", "0.003", "--device", "cpu", "--amp", "off",
           "--jobs", "3", "--run-name", "e2e", "--json"]  # fmt: skip
    p = _dlnet(ws, *cmd)
    assert p.returncode == 0, p.stdout + p.stderr
    out = json.loads(p.stdout)
    res = out["analysis"]
    kinds = [t["kind"] for t in res["table"]]
    assert kinds[0] == "yours" and kinds.count("baseline") == 2 and "reference" in kinds
    assert (
        res["table"][0]["val"]["n"] == 3
        and res["table"][0]["flops"]
        and res["table"][0]["sec_per_epoch"] > 0
    )
    words = ("better", "worse", "not distinguishable", "identical scores", "constant difference")
    assert all(r["verdict"] in words for r in res["rows"]), [r["verdict"] for r in res["rows"]]
    # Holm over every baseline and classical reference that has a p-value (a difference that is the same on
    # every seed has no variance to test: its verdict says so)
    assert res["family"] == sum(r["p"] is not None for r in res["rows"])
    folder = ws / "benchmarks" / "e2e"
    md = (folder / "benchmark.md").read_text()
    assert "## Result" in md and "Validation decides" in md
    if kind == "hsi":
        assert "| OA | AA | kappa |" in md.replace("test (reported) | ", "") or "OA" in md
        assert "## Accuracy per class" in md
    assert r"\toprule" in (folder / "benchmark.tex").read_text()
    n = len(list((ws / "trials").glob("tr-*")))
    q = _dlnet(ws, *cmd)  # the same command: nothing is trained again
    assert q.returncode == 0 and len(list((ws / "trials").glob("tr-*"))) == n


def test_a_network_in_two_files_goes_through_the_real_cli(tmp_path, tabular_csv):
    ws = tmp_path / "ws"
    (ws / "data").mkdir(parents=True)
    (ws / "data" / "d.csv").write_text(tabular_csv.read_text())
    d = _dlnet(ws, "design", "--data", "data/d.csv", "--target", "y", "--budget", "60s", "--topk", "1",
               "--out", "runs/r")  # fmt: skip
    assert d.returncode == 0, d.stdout + d.stderr
    body = _dlnet(ws, "benchmark", "--template", "tabular").stdout
    (ws / "blocks.py").write_text(body)  # the class lives in a helper file
    (ws / "mymodel.py").write_text("from blocks import Net\n")
    cmd = ["benchmark", "--model", "mymodel.py:Net", "--against", "runs/r", "--data", "data/d.csv", "--target", "y",
           "--epochs", "2", "--seeds", "3", "--lr-grid", "0.003", "--device", "cpu", "--amp", "off", "--jobs", "3",
           "--run-name", "two", "--json"]  # fmt: skip
    p = _dlnet(ws, *cmd)
    assert p.returncode == 0, p.stdout + p.stderr
    shown = json.loads(p.stdout)
    assert sorted(shown["nets"][0]["user"]["files"]) == ["blocks.py", "mymodel.py"]
    assert (ws / "benchmarks" / "two" / "nets" / "original" / "blocks.py").is_file()
    (ws / "blocks.py").write_text(body + "\n# edited\n")
    q = _dlnet(ws, *cmd)
    assert (
        q.returncode != 0
        and "blocks.py (changed)" in q.stdout + q.stderr
        and "--run-name" in q.stdout + q.stderr
    )
