"""Long series (BUG-337): probes whose work does not grow with the length, and a budget that holds
in the stages before the first training."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from dlnet import clock, design_run, proxies, standalone
from dlnet.plugins import get_plugin
from dlnet.plugins.arrays import SPACE
from dlnet.zoo import core, cost, families, ops_seq, space

LOOPS = [
    *("mamba3_block", "rwkv7_block", "kda_block", "gated_deltanet_block", "mambavision_block"),
    *("gla_block", "retention_block", "hgrn2_block", "linear_attn_block", "gsa_block"),
]
SPECS = [{"op": n} for n in LOOPS] + [
    {"op": "linear_attn_block", "normalize": True},
    {"op": "rnn", "cell": "gru", "layers": 2},
    {"op": "rnn", "cell": "lstm"},
    {"op": "rnn", "cell": "rnn"},
    {"op": "rnn", "bidir": 0},
    *({"op": "recurrent", "cell": c, "batch_first": b} for c in ("gru", "lstm") for b in (1, 0)),
]
RECURRENT = ("gru", "gated_deltanet", "rwkv7", "kimi_linear", "mamba3")


def network(spec, length):
    return {"spec": spec, "input": {"kind": "seq", "dims": (length, 32)}, "head": "cls", "out_dim": 3}  # fmt: skip


def family(name, length):
    cfg = {"family": name, **{k: v[0] for k, v in SPACE[name].items()}}
    return families.complete(cfg, "timeseries", (1, length), 2)


def measured(cfg):
    """(costs, output shape) on the meta device."""
    kind, dims = cfg["input"]["kind"], cfg["input"]["dims"]
    with torch.device("meta"):
        m = core.build_model(cfg)
        c = cost.model_cost(m, dims, 8, kind)
        return c, tuple(m(core.probe(kind, dims, 2, "meta")).shape)


# ------------------------------------------------------------------ constant-time probes


@pytest.mark.parametrize("length", [16, 64, 200])
@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_the_short_probe_gives_the_numbers_of_the_whole_loop(spec, length, monkeypatch):
    short, shape = measured(network(spec, length))
    monkeypatch.setattr(ops_seq, "PROBE_STEPS", 10**9)  # the loop runs over all steps
    full, full_shape = measured(network(spec, length))
    assert shape == full_shape == (2, 3)
    for key in ("params", "flops", "act_mb", "vram_mb"):
        assert short[key] == full[key], key
    assert full["loop_steps"] == full["rnn_steps"] == 0  # only a shortened loop is counted
    counter = "rnn_steps" if spec["op"] in ("rnn", "recurrent") else "loop_steps"
    # without batch_first the RNN reads the one sample as a series of one step
    assert short[counter] == (length if spec.get("batch_first", 1) else 0)
    # the state before the first step is counted once in the whole loop and half n times here
    assert short["results_mb"] == pytest.approx(full["results_mb"], rel=0.6)


@pytest.mark.parametrize("name", RECURRENT)
def test_the_short_probe_of_a_series_family(name, monkeypatch):
    short, _ = measured(family(name, 64))
    monkeypatch.setattr(ops_seq, "PROBE_STEPS", 10**9)
    full, _ = measured(family(name, 64))
    assert [short[k] for k in ("params", "flops", "act_mb")] == [full[k] for k in ("params", "flops", "act_mb")]  # fmt: skip


@pytest.mark.parametrize("spec", SPECS, ids=str)
def test_real_tensors_take_the_whole_loop(spec, monkeypatch):
    def run():
        torch.manual_seed(0)
        m = core.build_model(network(spec, 24))
        y = m(torch.randn(2, 24, 32, generator=torch.Generator().manual_seed(1)))
        y.square().sum().backward()
        return [y.detach(), *(p.grad for p in m.parameters() if p.grad is not None)]

    now = run()
    monkeypatch.setattr(ops_seq, "constant_time_probe", None)  # nothing of it is used from here
    undecorated(monkeypatch)
    assert all(torch.equal(a, b) for a, b in zip(now, run(), strict=True))


def undecorated(monkeypatch):
    from dlnet.zoo import ops_fla, ops_seq2, ops_v21

    for mod in (ops_seq, ops_seq2, ops_fla, ops_v21):
        for name, f in list(vars(mod).items()):
            if hasattr(f, "__wrapped__") and "constant_time_probe" in f.__code__.co_qualname:
                monkeypatch.setattr(mod, name, f.__wrapped__)


def test_steps_are_counted_without_a_memory_measurement():
    with ops_seq.scan_flops_recorded() as log:
        y = ops_seq.run_rnn(torch.nn.GRU(4, 5, device="meta"), torch.zeros(9, 2, 4, device="meta"))
    assert y.shape == (9, 2, 5) and log.rnn_steps == 9 and log.results is None and sum(log) > 0


def test_an_unbatched_sequence_and_a_short_one():
    rnn = torch.nn.GRU(4, 5, batch_first=True, device="meta")
    assert ops_seq.run_rnn(rnn, torch.zeros(9, 4, device="meta")).shape == (9, 5)
    assert ops_seq.run_rnn(rnn, torch.zeros(3, 2, 4, device="meta")).shape == (3, 2, 5)
    assert "forward" not in vars(rnn)


def test_a_step_that_raises_leaves_no_counter_switched_on():
    @ops_seq.constant_time_probe((1,), 1)
    def broken(x):
        raise RuntimeError("a bad step")

    before = _get_current_dispatch_mode()
    with ops_seq.scan_flops_recorded() as log:
        with pytest.raises(RuntimeError, match="a bad step"):
            broken(torch.zeros(2, 50, 3, device="meta"))
        assert _get_current_dispatch_mode() is before and ops_seq._scan_log is log
        assert log == [] and log.steps == 0
    assert ops_seq._scan_log is None
    rnn = torch.nn.GRU(4, 5, batch_first=True, device="meta")
    with pytest.raises(RuntimeError):
        ops_seq.run_rnn(rnn, torch.zeros(2, 9, 7, device="meta"))
    assert "forward" not in vars(rnn)


@pytest.mark.parametrize("name", ["gru", "mamba3"])
def test_the_exported_source_gives_the_same_output(name):
    cfg = families.complete({**family(name, 32), "width": 32, "depth": 1}, "timeseries", (1, 32), 2)
    text, same = standalone.verified_source(cfg, 2)  # compares outputs with the zoo model
    assert same == "identical" and "constant_time_probe" in text


# ----------------------------------------------------------------- memory and time estimates


def test_the_results_of_a_forward_pass_are_counted_once_each():
    m = torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.ReLU(), torch.nn.Flatten())
    assert cost.model_cost(m, (4,))["results_mb"] == pytest.approx(4 * (6 + 6) / 1e6)  # no view


def test_an_attention_kernel_does_not_count_the_attention_matrix():
    def mb(length):
        return measured(network({"op": "transformer_block"}, length))[0]["results_mb"]

    assert mb(400) == pytest.approx(4 * mb(100), rel=0.05)  # linear, not quadratic


def test_the_seconds_of_an_epoch():
    c = {"flops": 1e9, "loop_steps": 100, "rnn_steps": 1000}
    cpu = 3 * 1e9 * 10 / cost.CPU_FLOPS + 3 * (100 * cost.LOOP_SECONDS + 1000 * cost.RNN_SECONDS)
    assert cost.epoch_seconds(c, 10, 4) == pytest.approx(cpu)
    gpu = 3 * 1e9 * 10 / cost.GPU_FLOPS + 3 * 100 * cost.GPU_LOOP_SECONDS
    assert cost.epoch_seconds(c, 10, 4, gpu=True) == pytest.approx(gpu)
    assert cost.epoch_seconds({"family": "not costed"}, 10, 4) == 0


# ------------------------------------------------------------- the stages before the search


@pytest.fixture
def ticks(monkeypatch):
    """A clock that only moves when a test says so."""
    now = SimpleNamespace(t=1000.0)
    monkeypatch.setattr(clock, "time", SimpleNamespace(time=lambda: now.t, monotonic=lambda: now.t))
    yield now
    monkeypatch.undo()
    clock.start("time")


class Plugin:
    """Ten families; every candidate takes `price` seconds."""

    name = "fake"

    def __init__(self, ticks, price):
        self.ticks, self.price, self.asked = ticks, price, []

    def generate(self, prof, n, seed):
        self.asked.append(n)
        self.ticks.t += self.price * 10 * n
        return [{"family": f"f{i}", "k": k, "batch": 8} for i in range(10) for k in range(n)]

    def generate_zoo(self, data, prof, n, seed, presets, width):
        self.asked.append(f"zoo {n}")
        return []

    def zoo_input(self, data):
        return "vec", (4,), "cls"

    build_model = None


def make_run(plugin, budget=100.0, mode="time", **kw):
    args = SimpleNamespace(**{
        "per_family": 8, "zoo": 12, "seed": 0, "no_zoo_presets": False, "zoo_width": 16, "topk": 3,
        "budget": "100s", "max_flops": None, "max_vram": None, "max_params": None, "meta_store": None,
        "evolve": 1, "scheduler": "halving", "rungs": "4,12,30", "no_proxies": False,
        "seed_proxies": False, **kw,
    })  # fmt: skip
    clock.start(mode)
    return design_run._Run(args, 1, budget=budget, clock_mode=mode, plugin=plugin,
                           data={"Xtr": np.zeros((24, 4)), "in_dim": 4, "out_dim": 2},
                           search_deadline=clock.now() + 0.8 * budget)  # fmt: skip


@pytest.fixture
def priced(monkeypatch, ticks):
    """Costing takes 1 s; `price.heavy` are the costs of the family f3."""
    price = SimpleNamespace(seconds=1.0, heavy={})

    def estimate(build, c, *a, **k):
        ticks.t += price.seconds
        return {"params": 5, "flops": 10, **(price.heavy if c["family"] == "f3" else {})}

    monkeypatch.setattr(cost, "estimate", estimate)
    return price


def test_a_fast_plugin_makes_every_candidate(ticks, priced):
    priced.seconds = 0.0
    p = Plugin(ticks, 0.001)
    run = make_run(p)
    design_run._generate(run)
    assert p.asked == [1, 8, "zoo 12"] and len(run.cands) == 80 and run.notes == []


def test_a_slow_plugin_makes_fewer_and_the_report_says_so(ticks, priced):
    p = Plugin(ticks, 0.2)  # 2 s per round of all families; the stage has 20 s
    run = make_run(p)
    design_run._generate(run)
    assert p.asked == [1, 4, "zoo 12"]  # half of the 18 s that are left
    assert "4 instead of 8 candidates per family were made" in run.notes[0]
    assert "module zoo" not in run.notes[0]
    # costs end with the share: 20 - 2 - 8 = 10 s, but the least is 12 candidates; every family is there
    assert len(run.cands) == 12 and len({c["family"] for c in run.cands}) == 10
    assert run.cands == sorted(run.cands, key=lambda c: int(c["family"][1:]))  # the old order
    assert "12 of 40 candidates are in the search" in run.notes[1]


def test_a_very_slow_plugin_keeps_one_candidate_per_family(ticks, priced):
    p = Plugin(ticks, 5.0)
    run = make_run(p)
    design_run._generate(run)
    assert p.asked == [1, "zoo 4"] and len(run.cands) == 10
    assert "1 instead of 8 candidates per family and 0 instead of 12 networks" in run.notes[0]


@pytest.mark.parametrize("price", [0.0, 50.0])
def test_an_epoch_budget_makes_the_same_candidates_on_a_slow_machine(ticks, priced, price):
    priced.seconds = price
    p = Plugin(ticks, price)
    run = make_run(p, budget=40, mode="work")
    design_run._generate(run)
    assert p.asked == [8, "zoo 12"] and len(run.cands) == 80 and run.notes == []


def test_one_candidate_per_family_needs_no_trial_round(ticks, priced):
    p = Plugin(ticks, 0.001)
    design_run._generate(make_run(p, per_family=1))
    assert p.asked == [1, "zoo 12"]


@pytest.mark.parametrize("scheduler", ["halving", "hyperband"])
def test_a_network_that_cannot_train_in_time_is_not_tried(ticks, priced, scheduler):
    priced.seconds, priced.heavy = 0.0, {"loop_steps": 10**5}  # 100 s per step
    run = make_run(Plugin(ticks, 0.0), scheduler=scheduler, evolve=0)
    design_run._generate(run)
    assert "f3" not in {c["family"] for c in run.cands} and len(run.cands) == 72
    assert "8 candidate(s) were not tried because they would need longer" in run.notes[0]
    work = make_run(Plugin(ticks, 0.0), scheduler=scheduler, mode="work")
    design_run._generate(work)
    assert len(work.cands) == 80


@pytest.mark.parametrize("mode", ["time", "work"])
def test_a_network_that_does_not_fit_the_memory_is_not_tried(ticks, priced, mode, monkeypatch):
    priced.seconds, priced.heavy = 0.0, {"results_mb": 1000.0}  # 8 samples: at least 4 GB
    monkeypatch.setattr(design_run, "machine_memory", lambda dev: 3e9)
    run = make_run(Plugin(ticks, 0.0), mode=mode)
    design_run._generate(run)
    assert "f3" not in {c["family"] for c in run.cands}
    assert "more memory for a training step than the 3 GB of this machine: f3." in run.notes[0]
    # the lightest stay even when nothing fits, so that the design can say what happened
    heavy = [{"family": f"h{i}", "results_mb": 1e4 + i} for i in range(12)]
    kept = design_run._trainable(run, heavy, math.inf, 2)
    assert [c["family"] for c in kept] == ["h0", "h1"] and "and more" in run.notes[-1]


def test_a_light_network_is_tried_with_no_budget_left(ticks, priced):
    run = make_run(Plugin(ticks, 0.0))
    ticks.t += 500
    assert design_run._first_rung_seconds(run, run.search_deadline) == design_run.LIGHT_SECONDS


def test_the_memory_of_the_machine(monkeypatch, tmp_path):
    import os
    import pathlib

    cpu, limit = torch.device("cpu"), tmp_path / "memory.max"
    real = pathlib.Path
    monkeypatch.setattr(pathlib, "Path", lambda p: limit if "cgroup" in str(p) else real(p))
    monkeypatch.setattr(os, "sysconf", lambda name: {"SC_PHYS_PAGES": 1000, "SC_PAGE_SIZE": 4}[name], raising=False)  # fmt: skip
    assert design_run.machine_memory(cpu) == 4000  # no such file
    limit.write_text("max\n")
    assert design_run.machine_memory(cpu) == 4000
    limit.write_text("1500\n")
    assert design_run.machine_memory(cpu) == 1500
    limit.unlink()
    monkeypatch.delattr(os, "sysconf")
    assert design_run.machine_memory(cpu) == math.inf
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: SimpleNamespace(total_memory=7))  # fmt: skip
    assert design_run.machine_memory(torch.device("cuda")) == 7


def test_the_share_of_an_evolution_that_cannot_run_goes_to_the_search(ticks, capsys):
    run = make_run(None, evolve_pop=8)  # 36 s for the evolution: 0.375 s per epoch
    run.cands = [{"family": "f", "loop_steps": s} for s in (1, 300, 9000)]
    assert design_run._can_evolve(run) and capsys.readouterr().err == ""
    run.cands[1]["loop_steps"] = 400
    assert not design_run._can_evolve(run) and "[evolve] off" in capsys.readouterr().err
    run.clock_mode = "work"
    assert design_run._can_evolve(run)


def test_the_zoo_sampler_stops_when_the_time_is_over(ticks, monkeypatch):
    checked = []

    def check(spec, kind, dims):
        checked.append(spec)
        ticks.t += 1
        if ticks.valid:
            return {"params": 5000, "kind": "vec", "dims": (4,)}
        raise ValueError("does not fit")

    monkeypatch.setattr(space.core, "check", check)
    space._checked.cache_clear()
    pool = lambda: space.population("vec", (8,), 2, 40, 0, 10**6)
    for ticks.valid in (True, False):
        start = ticks.t
        with space.until(lambda made, start=start: ticks.t > start + 9):
            made = pool()
        assert len(checked) == 10 and len(made) == (10 if ticks.valid else 0)
        checked.clear()
        space._checked.cache_clear()
    assert space._enough(10**9) is False
    pool()  # outside: to the end of the tries, and each network is checked once
    specs = [core.signature(s) for s in checked]
    assert len(specs) > 40 and len(set(specs)) == len(specs)
    space._checked.cache_clear()


def test_the_zoo_of_a_plugin_that_is_out_of_time(ticks, priced):
    class Slow(Plugin):
        def generate_zoo(self, data, prof, n, seed, presets, width):
            made = []
            while len(made) < n and not space._enough(len(made)):
                self.ticks.t += 5
                made.append({"family": f"z{len(made)}", "origin": "random", "batch": 8})
            return made

    run = make_run(Slow(ticks, 0.0))
    design_run._generate(run)
    assert len(run.zoo_cands) == 5 and "5 instead of 12 networks of the module zoo" in run.notes[0]
    Slow.generate_zoo = lambda self, *a: (
        [self.ticks.__setattr__("t", self.ticks.t + 1)] * 0
        or ([] if space._enough(0) else self.generate_zoo(*a))
    )  # nothing is valid: ends at twice the share
    run = make_run(Slow(ticks, 0.0))
    t0 = ticks.t
    design_run._make_candidates(run, t0 + 20)
    assert 40 <= ticks.t - t0 <= 42 and run.zoo_cands == []


def test_the_probe_of_many_embedding_tables_draws_no_numbers(monkeypatch):
    def tables():
        with torch.device("meta"):
            return core.build_model({"spec": {"op": "embed_fields", "dim": 8}, "out_dim": 2,
                                     "input": {"kind": "ids", "dims": [3, 4, 5]}})  # fmt: skip

    shapes = [tuple(p.shape) for p in tables().parameters()]
    assert shapes[:3] == [(3, 8), (4, 8), (5, 8)]
    drawn = []
    monkeypatch.setattr(torch.nn.init, "normal_", lambda t, *a, **k: drawn.append(t) or t)
    tables()
    assert drawn == []


# -------------------------------------------------------------------------------- proxies


@pytest.fixture
def scored(monkeypatch, ticks):
    """Runs the proxy stage; every scored network takes 1 s. Returns the scored families."""
    monkeypatch.setattr(proxies, "score", lambda *a, **k: setattr(ticks, "t", ticks.t + 1) or {})

    def run(cands, **kw):
        r = make_run(SimpleNamespace(build_model=lambda *a: None), **kw)
        r.cands = cands
        design_run._score_proxies(r)
        return [c["family"] for c in cands if id(c) in r.zc]

    return run


def test_the_proxies_of_a_slow_network_do_not_eat_the_budget(scored):
    slow, light = {"family": "slow", "loop_steps": 16000}, {"family": "light"}
    assert scored([slow, light]) == ["light"]  # 80 s of proxies in a share of 10 s
    assert scored([slow, light], mode="work") == ["light"]
    assert scored([slow, light], mode="work", seed_proxies=True) == ["slow", "light"]
    assert scored([slow, light], no_proxies=True) == []
    assert len(scored([{"family": f"l{i}"} for i in range(30)])) == 11  # the share is 10 s


def test_the_audio_plugin_generates_long_networks_with_an_epoch_budget():
    prof = {"shape": [1, 2000], "n_classes": 2, "max_params": 10**6}
    once, again = (get_plugin("audio").generate(prof, 1, 0) for _ in range(2))
    assert once == again and {"gru", "mamba3", "rwkv7"} <= {c["family"] for c in once}


def test_the_forest_of_a_forecast_looks_at_a_part_of_very_long_windows():
    from dlnet.plugins.forecasting import _forest

    asked = lambda *size: (_forest(*size).max_features, _forest(*size).max_samples)
    assert asked(5000, 96) == (1.0, None)  # as before
    assert asked(6989, 2000) == (pytest.approx(0.0358, abs=1e-4), None)  # 72 of 2000
    assert asked(50_000, 2000) == (2000**-0.5, None)
    assert asked(10_000, 100) == (0.5, None)
    assert asked(80_000, 24) == (pytest.approx(0.4167, abs=1e-4), 50_000)
