"""Failing tests of the DLNet 2.19.1 bug hunt, hunter o1-core (one per finding, see o1-core.md)."""

import json
import math
import sys
import types

import numpy as np
import pandas as pd
import pytest

from dlnet import advisor, cli, core, design_run, dse_run, plan, search


def _table(path, X, y):
    pd.DataFrame(X, columns=list("abcde")).assign(y=y).to_csv(path, index=False)
    return str(path)


def _data(n=200):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(n, 5))
    return X, X[:, 0] * 2 + np.sin(3 * X[:, 1]) + 0.1 * rng.normal(size=n)


def _design(csv, out, *extra, budget="40ep", zoo="0", topk="2"):
    argv = ["design", "--data", csv, "--target", "y", "--out", str(out), "--budget", budget]
    argv += ["--per-family", "1", "--zoo", zoo, "--topk", topk, *extra]
    assert cli.main(argv) == 0
    return json.loads((out / "leaderboard.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("part", ["test labels", "test inputs", "validation inputs"])
def test_o1_core_01_cache_of_other_data(part):
    """Was: scores of the old validation / test rows were returned for a corrected data file."""
    X, y = _data()
    old = core.prepare(X, y, "regression")
    X2, y2 = X.copy(), y.copy()
    if part == "test labels":
        y2[old["split"]["test"]] += 50
    else:
        X2[old["split"]["test" if part == "test inputs" else "val"]] = 0
    new = core.prepare(X2, y2, "regression")
    cfg = {"family": "mlp"}
    assert search.RunCache.key(cfg, old, 1, 4) != search.RunCache.key(cfg, new, 1, 4)


def test_o1_core_02_non_finite_test_prediction(tmp_path):
    """Was: one test row of 1e30 ended a finished design with KeyError 'rmse' (2.19.0 finished)."""
    X, y = _data()
    te = core.stratified_split(y.astype(np.float32), "regression", 0)[2]
    X[te[0], 2] = 1e30
    csv = _table(tmp_path / "a.csv", X, y)
    board = _design(csv, tmp_path / "o", budget="400ep", zoo="12", topk="6")
    assert board["top_k"]


def test_o1_core_03_noise_of_a_minority_class():
    """Was: the noise of a balanced accuracy ignored the class sizes (10 of 200: 2.3x too small)."""
    rng = np.random.default_rng(0)
    y = np.r_[np.ones(10, int), np.zeros(190, int)]
    scores = [
        core.compute_metrics(
            y, np.where(rng.random(200) < 0.8, y, 1 - y), "classification", "balanced_accuracy"
        )["score"]
        for _ in range(2000)
    ]
    r = {"val_mean": 0.8, "val_std": 0.0, "n_seeds": 3}
    search.annotate_noise([r], {"yva": y, "primary": "balanced_accuracy"})
    assert r["val_noise"] >= 0.7 * np.std(scores)


def test_o1_core_04_same_command_same_leaderboard(tmp_path):
    """Was: the second run of the same `--budget 150ep` command gave another top-1."""
    csv = _table(tmp_path / "a.csv", *_data())
    a, b = (_design(csv, tmp_path / "o", budget="150ep") for _ in range(2))
    rows = [[(r["name"], r["val_mean"], r["test"]) for r in x["top_k"]] for x in (a, b)]
    assert rows[0] == rows[1]


def test_o1_core_05_no_data_value_of_float32(tmp_path):
    """Was: the no-data value -3.4028235e38 in one test row ended in a scikit-learn traceback."""
    X, y = _data()
    te = core.stratified_split(y.astype(np.float32), "regression", 0)[2]
    X[te[0], 2] = -3.4028235e38
    Xf, yf, _ = core.load_csv(_table(tmp_path / "a.csv", X, y), "y")
    d = core.prepare(Xf, yf, "regression")
    assert all(np.isfinite(v).all() for v in d["Xnp"].values())


def test_o1_core_06_advisor_repeats_a_known_design():
    """Was: --dse predictor + an advisor that proposes a trained design again: LeakError."""

    def cand(width):
        spec = {"op": "seq", "body": [{"op": "conv_bn_act", "out": width, "k": 3, "s": 1}]}
        return {"family": "z", "spec": spec, "params": 100 * width}

    ex = dse_run.Explorer(types.SimpleNamespace(dse="predictor", seed=0), "d", [])
    known = [(cand(8 * (i + 1)), i / 12) for i in range(12)]
    ex.sync(known)
    kids = [known[0][0]] + [cand(8 * (i + 40)) for i in range(5)]
    assert len(ex.choose(kids, 3, 1)) == 3


def test_o1_core_07_advisor_answers_one_proposal_without_a_list(tmp_path):
    """Was: `"proposals": {...}` instead of `[{...}]` ended the design with KeyError: slice."""
    reply = {"ranking": ["c0"], "proposals": {"op": "seq", "body": []}}
    script = tmp_path / "ai.py"
    script.write_text(f"print({json.dumps(json.dumps(reply))})", encoding="utf-8")
    out = advisor.advise(
        f"{sys.executable} {script}", {}, "", "accuracy", [{"family": "a"}], "image", (1, 16, 16),
        3, "cls", {}, 1e6, np.random.default_rng(0),
    )  # fmt: skip
    assert out is None or out["ranking"] == [0]


def test_o1_core_08_evolution_compares_equal_epochs(tmp_path, monkeypatch):
    """Was: hyperband + --rungs 12,36: parents drawn from 4-epoch and 12-epoch scores together."""
    seen, breed = [], design_run._breed

    def spy(run, population, known, g):
        at = {id(c): run.trace["rung1_epochs"] for c, _ in run.trace["rung1"]}
        for ep, rows in run.trace.get("by_rung", []):
            for c, _, _ in rows:
                at.setdefault(id(c), ep)
        seen.append({at[id(c)] for c, _ in population})
        return breed(run, population, known, g)

    monkeypatch.setattr(design_run, "_breed", spy)
    csv = _table(tmp_path / "a.csv", *_data())
    _design(csv, tmp_path / "o", "--scheduler", "hyperband", "--rungs", "12,36", "--evolve", "2",
            budget="900ep", zoo="10")  # fmt: skip
    assert len(seen) == 2 and all(len(epochs) == 1 for epochs in seen), seen


def test_o1_core_09_average_precision_of_ties():
    """Was: average precision of a constant score was 1.0 when the anomalies come first."""
    from sklearn.metrics import average_precision_score

    y, s = np.r_[np.ones(5), np.zeros(95)], np.ones(100)
    got = core.anomaly_metrics(y, s)["average_precision"]
    assert math.isclose(got, average_precision_score(y, s))


def test_o1_core_10_plan_names_the_limit(tmp_path):
    """Was: `dlnet plan --max-params 10` blamed the data instead of the limit."""
    csv = _table(tmp_path / "a.csv", *_data())
    args = cli.build_parser().parse_args(
        ["plan", "--data", csv, "--target", "y", "--budget", "100ep", "--max-params", "10",
         "--per-family", "1", "--zoo", "0"]
    )  # fmt: skip
    text = " ".join(w["text"] for w in plan.make(args)["warnings"])
    assert "max-params" in text, text
