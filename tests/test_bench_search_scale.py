"""scripts/bench_search_scale.py: the replay of searches on stored results (v2.14.0)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location(
    "bench_ss", ROOT / "scripts" / "bench_search_scale.py"
)
bench = importlib.util.module_from_spec(spec)
sys.modules["bench_ss"] = bench
spec.loader.exec_module(bench)

E = 8


@pytest.fixture(autouse=True)
def _keep_torch_threads():
    """A design run pins torch to one thread (an epoch budget on a CPU); give the setting back so
    later tests that compare float outputs across processes see the default reduction order."""
    import torch

    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def synthetic(name, seed, n=30):
    """A table in which candidates with the op 'good' end higher, learning curves rise."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        good = i % 3 == 0
        spec_ = {
            "op": "seq",
            "body": [{"op": "stem"}, {"op": "good" if good else f"o{i % 4}", "k": i}],
        }
        final = 0.6 + 0.3 * good + 0.05 * rng.random()
        ep = np.arange(1, E + 1)
        val = final - 0.4 * (1 - good * 0.3) * ep**-0.8
        rows.append({"id": i, "spec": spec_, "family": f"fam{i % 3}", "origin": "random",
                     "params": 1000 + 10 * i, "lr": 1e-3, "wd": 1e-4, "batch": 32,
                     "val": val.tolist(), "loss": (2 - val).tolist(), "test": float(final - 0.01),
                     "zc": {}})  # fmt: skip
    return {"dataset": name, "epochs": E, "n_val": 200, "primary": "accuracy", "split": "x",
            "candidates": rows}  # fmt: skip


@pytest.fixture
def tables(tmp_path):
    for k, n in enumerate(["a", "b", "c"]):
        (tmp_path / f"{n}.json").write_text(json.dumps(synthetic(n, k)))
    (tmp_path / "results.json").write_text("{}")  # not a table
    return bench.load_tables(tmp_path)


def test_tables_load_and_rungs_scale(tables):
    assert [t.name for t in tables] == ["a", "b", "c"] and len(tables[0]) == 30
    assert bench.rungs_for(16) == (2, 6, 16) and bench.rungs_for(8) == (1, 3, 8)
    assert tables[0].final.shape == (30,) and tables[0].val.shape == (30, E)


def test_halving_respects_the_budget_and_returns_the_best_it_trained(tables):
    t = tables[0]
    rungs = bench.rungs_for(E)
    prop = bench.Proposer("random", t, tables[1:], 0, rungs[0])
    res = bench.halving(t, prop, bench.make_promoter("val", t, tables[1:], rungs), 60, rungs)
    assert res["spent"] <= 60 and res["regret"] >= 0 and res["last_rung"] in rungs
    again = bench.halving(t, bench.Proposer("random", t, tables[1:], 0, rungs[0]),
                          bench.make_promoter("val", t, tables[1:], rungs), 60, rungs)  # fmt: skip
    assert res == again  # deterministic
    big = bench.halving(t, bench.Proposer("random", t, tables[1:], 0, rungs[0]),
                        bench.make_promoter("val", t, tables[1:], rungs), 400, rungs)  # fmt: skip
    assert big["regret"] <= res["regret"] + 1e-9 and big["last_rung"] == E


@pytest.mark.parametrize("order,prom", [("bananas", "val"), ("bananas_online", "val"),
                                        ("bohb", "val"), ("random", "lc"), ("random", "qd"),
                                        ("bananas", "lc+qd")])  # fmt: skip
def test_every_strategy_runs(tables, order, prom):
    from dlnet import dse

    t, others, rungs = tables[0], tables[1:], bench.rungs_for(E)
    rep = dse.SearchReport()
    prop = bench.Proposer(order, t, others, 1, rungs[0], rep, k=5,
                          fit_kw={"members": 2, "layers": 2, "width": 8, "epochs": 15})  # fmt: skip
    res = bench.halving(
        t, prop, bench.make_promoter(prom, t, others, rungs), 120, rungs, report=rep
    )
    assert 0 <= res["chosen"] < len(t) and res["spent"] <= 120
    assert sum(rep.fidelity_epochs.values()) == pytest.approx(res["spent"])
    if order.startswith("bananas"):
        assert rep.proposals  # the proposals and (later) their measurements are logged
        assert all(p["fidelity"] == rungs[0] for p in rep.proposals)


def test_the_predictor_is_trained_on_other_datasets_only(tables):
    obs = bench.store_observations(tables[1:], [2])
    assert {o.dataset for o in obs} == {"b", "c"} and len(obs) == 60


def test_verdicts_use_paired_gains_and_the_noise_threshold(tables):
    seeds, budgets = [0, 1, 2, 3, 4], [60]
    runs = {}
    for t in tables:
        for kind in bench.STRATEGIES:
            for s in seeds:
                base = 0.7 + 0.001 * s
                gain = {"bananas": 0.1, "bohb": -0.1, "default": 0.0}.get(kind, 0.0)
                guided = 4 if kind in ("bananas", "bohb") else 0
                runs[f"{kind}|60|{s}"] = {"final": base + gain, "test": base + gain - 0.01,
                                          "slots": 10, "guided": guided, "rung0": 15}  # fmt: skip
    results = [{"dataset": t.name, "runs": runs} for t in tables]
    v = bench.verdicts(results, tables, seeds, budgets)
    assert v["bananas|60"]["wins"] == 3 and v["bananas|60"]["beats_default"]
    assert v["bohb|60"]["losses"] == 3 and not v["bohb|60"]["beats_default"]
    assert v["qd|60"]["wins"] == 0 and not v["qd|60"]["beats_default"]  # equal: no conclusion
    assert v["default|60"]["beats_default"] is False
    dec = bench.default_decision(v, budgets)
    assert dec["bananas"] and not dec["bohb"] and "default" not in dec
    md = bench.render(v, dec, tables, seeds, budgets)
    assert "| bananas | 60 |" in md and "Default changes for: bananas" in md
    assert "| bananas | 60 | +0.1000 | 3 / 0 | 4.0 / 10.0 | yes |" in md
    # no proposal came from a model: the row says so instead of "no"
    assert (
        v["qd|60"]["exercised"] is False
        and "| qd | 60 | +0.0000 | 0 / 0 | 0.0 / 10.0 | not exercised |" in md
    )
    assert v["bohb|60"]["rung0"] == 0.5 and "60 epochs: 50% of the pool" in md
    none = bench.render(v, {k: False for k in dec}, tables, seeds, budgets)
    assert none.endswith("Default changes for: none")


def test_run_dataset_returns_every_strategy_seed_and_budget(tables):
    out = bench.run_dataset((tables, "a", [0, 1], [60], {"members": 2, "layers": 2, "width": 8,
                                                          "epochs": 10}))  # fmt: skip
    assert out["dataset"] == "a" and len(out["runs"]) == len(bench.STRATEGIES) * 2
    assert "report" in out["runs"]["bananas|60|0"] and "report" not in out["runs"]["bananas|60|1"]


def test_run_writes_results_and_reports(tmp_path, tables):
    import types

    out = tmp_path / "out"
    a = types.SimpleNamespace(table_dir=str(tables and tmp_path), out=str(out), seeds=2,
                              budgets=["60"], procs=1, fit_epochs=10)  # fmt: skip
    # the fixture wrote the tables into tmp_path
    assert bench.run(a) == 0
    res = json.loads((out / "results.json").read_text())
    assert (
        res["seeds"] == [0, 1]
        and res["tables"] == ["a", "b", "c"]
        and "bananas|60" in res["verdicts"]
    )
    assert (out / "results.md").read_text().startswith("| strategy")
    assert list(out.glob("search_report_*.json"))


def test_noise_is_the_binomial_standard_error(tables):
    assert bench.noise(tables[0], 0.5) == pytest.approx((0.25 / 200) ** 0.5)
    assert bench.noise(tables[0], 1.5) == pytest.approx((0.99 * 0.01 / 200) ** 0.5)


def test_a_model_proposes_only_once_it_has_enough_observations(tables, tmp_path):
    """BOHB needs 2 x (dim + 1) = 36 observations: a 30-candidate pool never gets a guided
    proposal, a 90-candidate pool does after 36 trained ones; the counters tell which is which."""
    from dlnet import dse

    rungs = bench.rungs_for(E)
    small = bench.Proposer("bohb", tables[0], tables[1:], 1, rungs[0], k=10)
    obs, remaining = [], list(range(len(tables[0])))
    while remaining:
        got = small(remaining, obs)
        obs += [(i, 0.5 + 0.01 * i) for i in got]
        remaining = [i for i in remaining if i not in got]
    assert len(obs) == 30 and small.guided_ids == set()

    (tmp_path / "big.json").write_text(json.dumps(synthetic("big", 9, n=90)))
    big_t = next(t for t in bench.load_tables(tmp_path) if t.name == "big")
    dim = len(dse.bohb_vector(big_t.cfgs[0])[0])
    big = bench.Proposer("bohb", big_t, [], 1, rungs[0], k=10)
    obs, remaining = [], list(range(len(big_t)))
    while remaining:
        got = big(remaining, obs)
        obs += [(i, 0.5 + 0.01 * i) for i in got]
        remaining = [i for i in remaining if i not in got]
    assert len(obs) == 90 and 0 < len(big.guided_ids) < 90 - (dse.BohbModel.needed(dim) - 10)


def test_bohb_needs_two_times_dim_plus_one_observations_and_the_number_is_the_models(rng=None):
    """`BohbModel.needed(dim)` is exactly where `fit` starts to return a model."""
    from dlnet import dse

    rng = np.random.default_rng(0)
    dim = 5
    need = dse.BohbModel.needed(dim)
    assert need == 12
    X, loss = rng.random((need, dim)), rng.random(need)
    assert dse.BohbModel.fit(X[: need - 1], loss[: need - 1], "c" * dim) is None
    assert dse.BohbModel.fit(X, loss, "c" * dim) is not None
    assert dse.BohbModel.needed(len(dse.bohb_vector({})[0])) == 36
