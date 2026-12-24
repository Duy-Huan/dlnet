"""v2.14.0: the explorer that connects dlnet/dse.py to design and search (dlnet/dse_run.py)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest

from dlnet import dse_run, search
from dlnet.zoo import motifs, space
from dlnet.zoo.presets import N, S

FAST = {"members": 2, "layers": 2, "width": 8, "epochs": 20, "batch": 32}


@pytest.fixture(autouse=True)
def _keep_torch_threads():
    """A design run pins torch to one thread (an epoch budget on a CPU); give the setting back so
    later tests that compare float outputs across processes see the default reduction order."""
    import torch

    n = torch.get_num_threads()
    yield
    torch.set_num_threads(n)


def cfg(spec=None, family="f", params=1000, lr=1e-3, wd=1e-4, batch=32, **kw):
    c = {"family": family, "params": params, "lr": lr, "wd": wd, "batch": batch, **kw}
    if spec is not None:
        c["spec"] = spec
    return c


def ex_(flags="all", records=(), dataset="t", log=None, seed=0):
    e = dse_run.Explorer(SimpleNamespace(dse=flags, seed=seed), dataset, list(records),
                         log=log or (lambda *_: None))  # fmt: skip
    e.guide.kw.update(FAST)
    return e


def store_records(n_ds=2, n=24, fid=4, with_loss=False, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    for d in range(n_ds):
        rows = []
        for i in range(n):
            spec = S(N(str(rng.choice(list("xyz")))), N("good") if i % 2 else N("w"))
            c = cfg(spec, params=1000 + 100 * i)
            v = 0.8 * (i % 2) + 0.1 * rng.random()
            o = {"cfg": {k: c[k] for k in ("spec", "family", "params", "lr", "wd", "batch")},
                 "fidelity": fid, "val": v}  # fmt: skip
            if with_loss:
                o["loss"] = [2.0 - v - 0.01 * k for k in range(fid)]
                rows.append({**o, "fidelity": fid * 3, "val": min(v + 0.1, 1.0), "loss": []})
            rows.append(o)
        recs.append({"name": f"d{d}", "dse": rows})
    return recs


def pool(n=12, seed=1):
    rng = np.random.default_rng(seed)
    return [cfg(S(N(str(rng.choice(list("xyzw")))), N("good") if i % 2 else N("w")),
                family=f"f{i % 3}", params=1000 + 50 * i, origin="random") for i in range(n)]  # fmt: skip


def test_everything_off_changes_nothing():
    e = ex_("")
    assert not e and e.flags == frozenset()
    p = pool()
    assert e.order_pool(p) is p
    assert e.promoter() is None
    assert e.hyperband_hooks() == (None, None)
    pop = [(c, 0.5) for c in p]
    assert e.parents(pop) is pop
    assert e.n_generate(8) == 8
    assert e.motif_kids(p, 4, 0, 10**6, None, ()) == []
    assert e.choose(p, 4, 1) is p


def test_predictor_orders_the_pool_from_the_store_or_falls_back_with_a_note():
    logs = []
    p = pool()
    e = ex_("predictor", log=logs.append)
    assert e.order_pool(p) == p  # no store: the present order
    assert e.report.notes and "fallback" in e.report.notes[0] and "fallback" in logs[0]
    assert e.order_pool(p[:1]) == p[:1]  # a single candidate: nothing to order
    e = ex_("predictor", store_records(), log=logs.append)
    assert e.n_generate(8) == 8 * dse_run.OVERSAMPLE
    got = e.order_pool(p)
    assert sorted(map(id, got)) == sorted(map(id, p)) and got != p
    again = ex_("predictor", store_records()).order_pool(p)
    assert [id(c) for c in got] == [id(c) for c in again]  # same seed, same proposals
    top = [c for c in got[:4] if "good" in json.dumps(c["spec"])]
    assert len(top) >= 3  # the store says 'good' wins: the planted rule is used
    assert any("ordered by the path-encoding ensemble" in x for x in logs)
    assert e.report.to_json()["proposals"][0]["fidelity"] == 4


def test_the_target_dataset_is_left_out_of_the_store():
    e = ex_("predictor", store_records(), dataset="d0")
    assert {o.dataset for o in e.guide.store} == {"d1"}


def test_choose_keeps_n_by_the_ensemble_or_the_first_n():
    kids = pool(14)
    e = ex_("predictor")
    assert e.choose(kids, 4, 1) == kids[:4]  # not ready: the first n
    assert ex_("predictor").choose(kids[:3], 4, 1) == kids[:3]  # fewer than n: all
    e = ex_("predictor", store_records())
    got = e.choose(kids, 4, 1)
    assert len(got) == 4 and set(map(id, got)) <= set(map(id, kids))
    assert [id(c) for c in got] == [
        id(c) for c in ex_("predictor", store_records()).choose(kids, 4, 1)
    ]


def test_promoter_lc_falls_back_without_curves_and_uses_them_with_a_store():
    class Tr:
        def __init__(self, losses):
            self.epoch_losses = losses

    alive = [{"cfg": cfg(S(N("w")), params=1000 + i), "val0": 0.9 - 0.1 * i,
              "tr": Tr([2.0 - 0.05 * i * k for k in range(4)])} for i in range(5)]  # fmt: skip
    e = ex_("lc")
    assert [a["val0"] for a in e.promoter()(alive, 0, 4)] == [a["val0"] for a in alive]
    assert "lc:" in e.report.notes[0]
    e.promoter()(alive, 0, 4)  # the second call reuses the (missing) model, one note only
    assert len(e.report.notes) == 1
    assert e.promoter()(alive[:1], 0, 4) == alive[:1]
    e = ex_("lc", store_records(with_loss=True))
    out = e.promoter()(alive, 0, 4)
    assert sorted(map(id, out)) == sorted(map(id, alive))
    assert not e.report.notes  # the model exists


def test_promoter_qd_puts_one_elite_per_cell_first():
    class Tr:
        epoch_losses = (1.0,)

    conv = lambda i: {
        "cfg": cfg(S(N("basic_block")), family="a", params=1000, lr=1e-3 * (i + 1)),
        "val0": 0.9 - 0.01 * i,
        "tr": Tr(),
    }
    att = {"cfg": cfg(S(N("transformer_block")), family="b", params=1000), "val0": 0.1, "tr": Tr()}
    alive = [conv(i) for i in range(4)] + [att]
    out = ex_("qd").promoter()(alive, 0, 4)
    assert out[0] is alive[0] and out[1] is att  # the best of each cell first
    assert len(out) == 5


def test_hyperband_hooks_fall_back_then_order_by_the_density_ratio():
    logs = []
    e = ex_("bohb", log=logs.append)
    order, observe = e.hyperband_hooks()
    p = pool(8)
    assert order(p, 6) is p and e.report.guidance["bohb"] == {"slots": 6, "guided": 0, "have": 0,
                                                               "need": 36}  # fmt: skip
    assert e.report_json({})["notes"][-1] == (
        "bohb: 0 of 6 proposals were guided: 0 observations, 36 needed; "
        "the bracket order is the present one"
    )
    rng = np.random.default_rng(0)
    for _ in range(40):  # many observations at 4 epochs: the density model exists
        c = cfg(
            S(N("w")), params=int(10 ** (2 + 3 * rng.random())), lr=10 ** (-4 + 2 * rng.random())
        )
        observe(c, 4, 0.9 if c["params"] > 10**3.5 else 0.2)
    got = order(p, 5)
    assert sorted(map(id, got)) == sorted(map(id, p))
    for _ in range(3):  # a larger budget with too few points: the model of the smaller one is used
        observe(cfg(S(N("w")), params=500), 12, 0.5)
    assert sorted(map(id, order(p, 20))) == sorted(map(id, p))
    assert any("bohb: bracket pool ordered" in x for x in logs)
    g = e.report.guidance["bohb"]
    # what the bracket takes is counted (6 + 5 + all 8), not the whole pool that was ordered
    assert g["slots"] == 6 + 5 + 8 and 0 < g["guided"] < g["slots"] and g["have"] == 40
    assert e.report_json({})["notes"][-1].startswith(f"bohb: {g['guided']} of 19 proposals")
    assert not e.report_json({})["notes"][-1].endswith("present one")


def test_sync_feeds_the_library_the_archive_and_the_predictor():
    e = ex_("all")
    pop = [(cfg(S(N("conv_bn_act", out=4 + i), S(N("basic_block", out=4))), family=f"f{i}",
                params=1000 * (i + 1)), 0.9 - 0.1 * i) for i in range(4)]  # fmt: skip
    e.sync(pop)
    e.sync(pop)  # the same candidates again: counted once
    assert len(e.guide.observations) == 4 and len(e.archive.cells) >= 1
    assert e.library.items
    e.sync([(cfg(S(N("glu"))), float("nan"))])  # a diverged candidate is ignored
    assert len(e.guide.observations) == 4
    # qd parents: only the archive elites of the population
    pops = [(c, -i) for i, (c, _) in enumerate(pop)]
    assert 1 <= len(e.parents(pops)) <= 4
    assert ex_("qd").parents(pops) == pops  # an empty archive: all
    # motif children need a library, then use it
    kids = e.motif_kids([{**c, "input": {"kind": "map", "dims": [3, 8, 8]}, "out_dim": 2,
                          "spec": c["spec"]} for c, _ in pop[:2]], 4, 0, 10**8, None, ())  # fmt: skip
    assert isinstance(kids, list)
    assert ex_("motifs").motif_kids(pop, 4, 0, 10**8, None, ()) == []  # empty library
    e4 = ex_("predictor")
    e4.sync(pop)
    assert len(e4.guide.observations) == 4 and not e4.library.items  # motifs are off
    e3 = ex_("motifs")
    e3.sync([(cfg(None, family="cnn1d"), 0.9)])  # a candidate without a spec has no motifs
    assert not e3.library.items


def test_observations_and_budget_and_report():
    e = ex_("predictor")
    c1, c2 = cfg(S(N("a")), origin="random"), cfg(S(N("b")), origin="random")
    trace = {"by_rung": [(4, [(c1, 0.5, [1.0] * 4), (c2, 0.4, [1.0] * 4)]),
                         (12, [(c1, 0.7, [1.0] * 12)]),
                         (4, [(c2, 0.3, [1.0] * 4)])]}  # fmt: skip
    obs = e.observations(trace)
    assert [(o["fidelity"], len(o.get("loss", []))) for o in obs] == [
        (4, 4),
        (4, 4),
        (12, 12),
        (4, 4),
    ]
    e.budget(trace)
    rep = e.report_json({"pool": 3})
    assert rep["budget_per_fidelity"] == {"4": 12, "12": 8} and rep["pool"] == 3
    assert rep["flags"] == ["predictor"] and rep["archive"] == {"cells": 0, "families": 0}
    assert rep["motif_library"] == []
    e2 = ex_("motifs")
    e2.sync([(cfg(S(N("conv_bn_act", out=4), S(N("basic_block", out=4)))), 0.9)] * 2)
    assert e2.report_json({})["motif_library"][0]["ops"]


def test_set_rungs_and_note_once():
    e = ex_("all")
    e.set_rungs((2, 6, 16))
    assert (e.f0, e.horizon) == (2, 16)
    e.note("x")
    e.note("x")
    assert e.report.notes == ["x"]


# ---------------------------------------------------------------- the hooks in search.py


def test_motif_children_are_valid_candidates_with_the_parents_recipe():
    parent = space.population("vec", (6,), 2, 3, 0, 10**6, use_presets=False)[0]
    lib = motifs.Library()
    lib.add_spec(S(N("glu", out=8), S(N("mlp", width=8, depth=1), N("glu", out=8))), 1.0)
    kids = space.motif_children([parent], 5, 1, 10**6, lib, exclude={"x"})
    assert kids and all(k["origin"].startswith(("motif_", "motif")) for k in kids)
    assert all((k["lr"], k["wd"], k["batch"]) == (parent["lr"], parent["wd"], parent["batch"])
               for k in kids)  # fmt: skip
    assert space.motif_children([], 3, 0, 10**6, lib) == []
    assert space.motif_children([parent], 3, 0, 10**6, motifs.Library()) == []
    two = space.population("vec", (6,), 2, 6, 3, 10**6, use_presets=False)
    lib2 = motifs.Library()
    for c in two:
        lib2.add_spec(c["spec"], 0.5)
    assert all(
        k["origin"].startswith("motif") for k in space.motif_children(two, 8, 2, 10**6, lib2)
    )


def test_run_search_hook_defaults_are_none():
    import inspect

    assert inspect.signature(search.run_search).parameters["promote"].default is None
    p = inspect.signature(search.run_hyperband).parameters
    assert p["order"].default is None and p["observe"].default is None


def test_a_flag_that_is_not_known_is_a_usage_error(tmp_path):
    from dlnet.cli import main
    from dlnet.cli_util import CliError

    csv = tmp_path / "d.csv"
    csv.write_text("a,y\n" + "\n".join(f"{i},{i % 2}" for i in range(40)))
    with pytest.raises(CliError, match="unknown --dse part 'magic'") as e:
        main(["design", "--data", str(csv), "--target", "y", "--budget", "10ep",
              "--dse", "magic", "--out", str(tmp_path / "o")])  # fmt: skip
    assert e.value.error_id == "E-OPTION-VALUE"


@pytest.mark.parametrize("scheduler", ["sh", "hyperband"])
def test_design_with_dse_writes_a_report_and_is_repeatable(tmp_path, scheduler):
    import pandas as pd

    from dlnet.cli import main

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5))
    y = (X[:, 0] * X[:, 1] + X[:, 2] > 0).astype(int)
    csv = tmp_path / "a.csv"
    pd.DataFrame({**{f"x{i}": X[:, i] for i in range(5)}, "y": y}).to_csv(csv, index=False)
    store = tmp_path / "store.jsonl"
    base = ["design", "--data", str(csv), "--target", "y", "--budget", "150ep", "--topk", "1",
            "--zoo", "12", "--per-family", "1", "--evolve", "1", "--evolve-pop", "4",
            "--scheduler", scheduler, "--seed", "3", "--meta-store", str(store)]  # fmt: skip
    outs = []
    for k in range(2):
        out = tmp_path / f"o{k}"
        assert main([*base, "--dse", "all", "--out", str(out)]) == 0
        outs.append(out)
        store.unlink()  # the store of run 0 must not leak into run 1: same inputs
    reps = [json.loads((o / "search_report.json").read_text()) for o in outs]
    assert reps[0]["flags"] == ["bohb", "lc", "motifs", "predictor", "qd"]
    assert reps[0]["notes"] and "fallback" in " ".join(reps[0]["notes"])
    assert reps[0]["budget_per_fidelity"] if scheduler == "sh" else True
    if scheduler == "hyperband":  # a normal budget gives too few points: the report says so
        g = reps[0]["guidance"]["bohb"]
        assert g["guided"] == 0 and g["have"] < g["need"] == 36
        assert any(n.startswith(f"bohb: 0 of {g['slots']} proposals were guided: ")
                   for n in reps[0]["notes"])  # fmt: skip
    assert reps[0]["proposals"] == reps[1]["proposals"] and reps[0]["notes"] == reps[1]["notes"]
    board = json.loads((outs[0] / "leaderboard.json").read_text())
    assert board["dse"]["report"] == "search_report.json"
    lib = board["search_coverage"]["library"]
    assert (
        set(lib) == {"ops", "tags", "kinds", "by_tag", "by_kind"} and lib["ops"]["registered"] >= 0
    )
    # without --dse: no report file, the coverage is still reported
    plain = tmp_path / "plain"
    assert main([*base, "--out", str(plain)]) == 0
    assert not (plain / "search_report.json").exists()
    assert "dse" not in json.loads((plain / "leaderboard.json").read_text())
    assert "library" in json.loads((plain / "leaderboard.json").read_text())["search_coverage"]
