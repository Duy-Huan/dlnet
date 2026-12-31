"""Where the paired comparison decides: the verdict of a design, the groups of the ranking, the adoption of an
estimated setting, the diffusion comparison, the table of a benchmark, and how each of them is written."""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pytest
from test_benchmark import _runs, _state
from test_diffusion_design import PLUGIN, _results, cube_file, data  # noqa: F401  (a small SR split)

from dlnet import (
    benchmark,
    benchmark_stats,
    core,
    export,
    hparams,
    latex,
    mcp_tools_explore,
    pack,
    paired,
    search,
)


def tiles(err: float, seed: int, n: int = 38, units=None, level_seed: int = 0) -> dict:
    """What a model with the mean squared error `err` did on `n` tiles of very unequal difficulty."""
    level = np.exp(np.random.default_rng(level_seed).normal(size=n))
    own = np.random.default_rng(seed + 100).normal(0, 0.05, n)
    return {"kind": "psnr", "truth": f"t{level_seed}", "units": units, "unit": "tile",
            "se": (level * np.exp(own) * err)[:, None]}  # fmt: skip


def parts(err, seed, **kw):
    return {"va": tiles(err, seed, **kw), "te": tiles(err, seed + 50, level_seed=1, **kw)}


def result(err, seeds=(0, 1, 2), splits=1, epochs=4, **kw) -> dict:
    """A finalist as `search.summarize` writes it, its scores those of its own statistics."""
    did = [parts(err, s, **kw) for s in seeds]
    vals, tests = ([paired.score(d[sp]) for d in did] for sp in ("va", "te"))
    out = search.summarize(vals, [{"score": t, "psnr": t} for t in tests], list(seeds), splits, did)
    return {"cfg": {"family": "net"}, "epochs": epochs, **out}


def reference(name, err, seed=9, **kw) -> dict:
    did = parts(err, seed, **kw)
    return {"name": name, "seconds": 0.0, "samples": did,
            **{sp: {"score": paired.score(d), "psnr": paired.score(d)} for sp, d in did.items()}}  # fmt: skip


def judge(top, refs, **kw):
    return export.verdict(top, refs, 38, "sr", "psnr", 38, **kw)


# ------------------------------------------------------------------------- the verdict


def test_a_small_but_sure_gain_is_a_win_and_its_noise_says_so():
    v = judge(result(0.9e-3), [reference("bicubic", 1e-3), reference("nearest", 1.5e-3)])
    assert v["beats_reference"] and 0.3 < v["val_margin"] < 0.6
    assert v["val_noise"] < v["val_margin"] and v["test_noise"] < v["test_margin"]
    assert v["val_noise"] < search.sampling_noise(30, "psnr", 38) / 3
    val = v["paired"]["val"]
    assert val["reference"] == "bicubic" and val["low"] > 0 and val["better_on"] >= 36
    assert [p["reference"] for p in v["paired"]["test"]] == ["bicubic", "nearest"]


def test_every_reference_must_be_beaten_on_test():
    """`nearest` is worse on validation and better on test than the network: no win."""
    bad = reference("nearest", 1.5e-3)
    bad["samples"]["te"] = tiles(0.5e-3, 3, level_seed=1)
    bad["te"] = {"score": paired.score(bad["samples"]["te"])}
    v = judge(result(0.9e-3), [reference("bicubic", 1e-3), bad])
    assert not v["beats_reference"] and v["test_margin"] < 0
    assert v["paired"]["test"][0]["reference"] == "nearest" and v["paired"]["test"][0]["high"] < 0


def test_the_spread_over_the_runs_and_the_other_rules_still_hold():
    refs = [reference("bicubic", 1e-3)]
    top = result(0.9e-3)
    assert not judge({**top, "val_std": 2.0}, refs)["beats_reference"]
    for flag in ("test_optimistic", "leaky_split"):
        assert not judge(top, refs, **{flag: True})["beats_reference"]
    single = judge(result(0.9e-3, seeds=(0,)), refs, seed_counts=[1])
    assert single["indicative_win"] and not single["beats_reference"]


def test_nine_cubes_are_too_few_and_ten_are_enough():
    for n_units, wins in ((9, False), (10, True)):
        u = np.arange(38) % n_units
        v = judge(result(0.5e-3, units=u), [reference("bicubic", 1e-3, units=u)])
        assert v["beats_reference"] is wins and v["few_units"] is not wins


def test_one_cube_or_no_record_falls_back_to_the_error_of_one_score():
    one = np.zeros(38, dtype=int)
    v = judge(result(0.5e-3, units=one), [reference("bicubic", 1e-3, units=one)])
    assert v["few_units"] and not v["beats_reference"] and v["paired"]["val"]["low"] is None
    want = search.sampling_noise(0, "psnr", 38)
    assert v["val_noise"] == pytest.approx(want, abs=0.2)
    for broken in ("va", "te"):
        ref = reference("bicubic", 1e-3)
        ref["samples"] = {k: x for k, x in ref["samples"].items() if k != broken}
        v = judge(result(0.5e-3), [ref])
        assert v["paired"] is None and not v["few_units"] and v["beats_reference"]


def test_a_run_meets_the_reference_of_its_own_split():
    folds = [[reference("bicubic", 1e-3)] for s in (0, 1)]
    for s, fold in enumerate(folds):  # the network halves the error of every tile of each split
        fold[0]["samples"] = {
            "va": tiles(1e-3, 5, level_seed=s),
            "te": tiles(1e-3, 6, level_seed=s),
        }
    refs = export.mean_reference(folds)
    top = result(0.5e-3, seeds=(0, 1), splits=2)
    top["samples"] = [{"va": tiles(0.5e-3, 1, level_seed=s), "te": tiles(0.5e-3, 2, level_seed=s)} for s in (0, 1)]  # fmt: skip
    res = paired.against(top, refs[0], "va")
    assert res["units"] == 76 and res["diff"] == pytest.approx(3.0, abs=0.2)
    top["runs"]["split"] = [0, 5]  # a split the references were not scored on
    assert paired.against(top, refs[0], "va") is None
    assert "samples" not in json.dumps(export._numbers(refs[0]))


# ------------------------------------------------------------------------- groups and settings


def test_neighbours_are_told_apart_on_the_samples_they_share():
    close, far = result(1e-3, seeds=(0, 1, 2)), result(1e-3, seeds=(3, 4, 5))
    clear = result(0.9e-3, seeds=(6, 7, 8))
    rows = search.assign_groups([clear, far, close], ordered=True)
    assert [r["group"] for r in rows] == [0, 1, 1]
    for r in rows:  # without a record the old rule: 1 dB is not reached
        r.pop("samples")
        r["val_noise"] = 1.0
    assert [r["group"] for r in search.assign_groups(rows, ordered=True)] == [0, 0, 0]


def test_the_cache_keeps_the_record_and_an_old_entry_has_none(data, tmp_path):  # noqa: F811
    cfg = _results(data)[0]
    cache = search.RunCache(tmp_path / "c.json")
    first, again, old = [], [], []
    for kept in (first, again):
        search.eval_runs(
            cfg, [data], PLUGIN.build_model, 1, 1, float("inf"), cache=cache, samples=kept
        )
    assert cache.hits == 1 and paired.compare([(first[0]["va"], again[0]["va"])])["diff"] == 0
    for f in (tmp_path / search.RunCache.SAMPLES).glob("*.npz"):
        f.unlink()
    search.eval_runs(cfg, [data], PLUGIN.build_model, 1, 1, float("inf"), cache=cache, samples=old)
    assert old == [None]


def test_single_runs_also_need_the_error_of_one_score():
    a, b = result(0.9e-3, seeds=(0,)), result(1e-3, seeds=(0,))
    for r in (a, b):
        r["val_noise"] = 1.0
    assert not search.told_apart(a, b)
    assert search.told_apart(result(0.5e-3, seeds=(0,)) | {"val_noise": 1.0}, b)


@pytest.mark.parametrize("err, seeds, adopted", [(0.9e-3, (0, 1, 2), True), (0.997e-3, (0, 1, 2), False),
                                                 (0.9e-3, (0,), False)])  # fmt: skip
def test_an_estimated_setting_is_adopted_only_on_a_paired_difference(
    monkeypatch, err, seeds, adopted
):
    """0.46 dB on every tile counts, although one PSNR is uncertain by 1 dB; a hundredth of a dB does not, and
    neither does a single run, whose spread over the seeds is unknown."""
    r = result(1e-3, seeds=seeds)
    r["cfg"] = {"family": "net", "lr": 1e-3, "batch": 8, "wd": 0.0}
    new = result(err, seeds=seeds)

    def runs(*a, ran, samples, **k):
        ran.extend(seeds)
        samples.extend(new["samples"])
        return new["runs"]["val"], [{"score": t} for t in new["runs"]["test"]], 0.0, 0

    monkeypatch.setattr(search, "eval_runs", runs)
    monkeypatch.setattr(hparams, "estimate", lambda *a, **k: {"lr": 1e-2, "batch": 8, "wd": 0.0})
    monkeypatch.setattr(hparams, "_refine_cost", lambda *a: (0.0, 0.0))
    monkeypatch.setattr(hparams, "_estimate_epochs", lambda *a: 0)
    d = {"primary": "psnr", "yva": np.zeros(38)}
    out = hparams.refine([r], d, None, float("inf"), log=lambda *_: None, mode="on")[0]
    assert (out["hparams"]["adopted"] == "estimated") is adopted
    assert out["cfg"]["lr"] == (1e-2 if adopted else 1e-3)


@pytest.mark.parametrize("errs, units, verdict", [
    ((0.9e-3, 1e-3), None, "diffusion better"), ((1e-3, 0.9e-3), None, "baseline better"),
    ((1e-3, 1e-3), None, "no difference beyond the noise"),
    ((0.5e-3, 1e-3), 4, "not reliable: only 4 independent samples in a split")])  # fmt: skip
def test_the_diffusion_comparison_is_paired(data, monkeypatch, errs, units, verdict):  # noqa: F811
    u = None if units is None else np.arange(38) % units
    side = {True: result(errs[0], units=u), False: result(errs[1], seeds=(5, 6, 7), units=u)}

    def runs(cfg, *a, ran, samples, **k):
        r = side[bool(cfg.get("diffusion"))]
        ran.extend((0, 1, 2))
        samples.extend(r["samples"])
        keys = {"sam": 1.0, "ssim": 0.9, "ergas": 1.0, "rmse": 0.1}
        return (
            r["runs"]["val"],
            [{"psnr": t, "score": t, **keys} for t in r["runs"]["test"]],
            1.0,
            0,
        )

    monkeypatch.setattr(search, "eval_runs", runs)
    out = search.compare_diffusion(_results(data)[2], {}, [data], PLUGIN.build_model, float("inf"))
    assert out["verdict"] == verdict and out["paired"]["val"]["units"] == (units or 38)
    md = "\n".join(export._diffusion_md(out))
    assert "- val, diffusion minus baseline:" in md and "- test, diffusion minus baseline:" in md
    assert not any(
        "diffusion minus" in x for x in export._diffusion_md({**out, "paired": {"val": None}})
    )


# ------------------------------------------------------------------------- how a design writes it


def test_the_leaderboard_says_the_interval_in_words():
    v = judge(result(0.9e-3), [reference("bicubic", 1e-3)])
    md = "\n".join(export._paired_md(v))
    assert "validation, top1 minus bicubic: +0.4" in md and "of 38 samples" in md
    assert "95 % interval" in md and "38 independent units" in md
    assert "sampling error of one score" in export._paired_md({"paired": None})[0]
    assert export._against_line(None) == ""
    line = export._against_line(v)
    assert line.startswith("- Against the classical references") and line.count("\n  - ") == 2


def test_too_few_units_are_the_reason_the_leaderboard_gives():
    u = np.arange(38) % 4
    top = result(0.5e-3, units=u)
    v = judge(top, [reference("bicubic", 1e-3, units=u)])
    assert not export._worse(v)  # it says neither "win" nor "below"
    md = "\n".join(export._paired_md(v))
    assert "not reliable: only 4 independent tiles, at least 10 are needed" in md


def test_a_leaderboard_with_too_few_units_declares_no_win():
    u = np.arange(38) % 4
    v = judge(result(0.5e-3, units=u), [reference("bicubic", 1e-3, units=u)])
    info = {"primary": "accuracy", "yva": np.array([0, 1])}
    row = {"rank": 1, "name": "m", "roles": [], "group": 0, "epochs": 1, "n_runs": 1, "params": 1, "flops": None,
           "vram_mb": None, "val_mean": 0.9, "val_noise": 0.01, "test_std": 0.0, "n_splits": 1,
           "hyperparameters": {"lr": 1e-3, "weight_decay": 1e-2, "batch_size": 8},
           "test": {"score": 0.9, "accuracy": 0.9, "balanced_accuracy": 0.9}}  # fmt: skip
    md = "\n".join(export._leaderboard_md("classification", info, [row], [], v, {}))
    text = md.split("## Verdict")[-1]
    assert "No win declared: too few independent samples" in text
    assert "has 4 independent units (tile); below 10" in text


def test_a_segmentation_reference_and_a_forest_without_a_record_can_be_exported(tmp_path):
    """Every reference keeps what it did on each image; a design whose references have no record (a plugin
    of somebody else) is exported without the file."""
    from dlnet import cli

    rng = np.random.default_rng(0)
    y = np.zeros((40, 16, 16), dtype=int)
    y[:, 4:10, 4:10] = 1
    np.savez(tmp_path / "s.npz", X=(y + rng.normal(0, 0.4, y.shape)).astype("f4"), y=y)
    argv = ["design", "--data", str(tmp_path / "s.npz"), "--plugin", "image_segmentation", "--budget", "8ep",
            "--zoo", "0", "--per-family", "1", "--evolve", "0", "--no-proxies", "--topk", "1", "--threads", "1",
            "--device", "cpu"]  # fmt: skip
    assert cli.main([*argv, "--out", str(tmp_path / "a")]) == 0
    kept = export.reference_samples(tmp_path / "a")
    assert kept and all(
        x["te"]["kind"] == "miou" and len(x["te"]["hit"]) == 8 for x in kept.values()
    )
    from dlnet.plugins.arrays import ImageSegmentationPlugin

    real = ImageSegmentationPlugin.reference
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ImageSegmentationPlugin, "reference",
                   lambda *a, **k: [export._numbers(r) for r in real(*a, **k)])  # fmt: skip
        assert cli.main([*argv, "--out", str(tmp_path / "b")]) == 0
    assert not (tmp_path / "b" / export.REFERENCE_SAMPLES).exists()
    assert "No record of what each model did" in (tmp_path / "b" / "leaderboard.md").read_text()


def test_the_latex_caption_has_the_interval_and_says_when_it_is_not_reliable():
    v = judge(result(0.9e-3), [reference("bicubic", 1e-3)])
    text = latex._against(v)
    assert "DLNet top-1 on the same samples: validation +0.4" in text and "bicubic" in text
    assert re.search(r"95\\,\\% interval \+0\.\d+ to \+0\.\d+", text)
    assert latex._against({}) == "" and "not reliable" not in text
    for n, want in ((4, "only 4 independent units, not reliable"), (1, "")):
        u = np.arange(38) % n
        got = latex._against(judge(result(0.5e-3, units=u), [reference("b", 1e-3, units=u)]))
        assert (want in got) if want else got == ""


def test_the_rows_of_the_top_k_are_compared_with_the_first_and_the_one_above():
    rows = [result(0.8e-3), result(0.9e-3), result(1e-3), result(1e-3, epochs=2)]
    got = export._paired_rows(rows)
    assert got[0] == {"vs_top1": None, "vs_above": None} == got[3]
    assert got[2]["vs_top1"]["diff"] < got[2]["vs_above"]["diff"] < 0
    assert got[1]["vs_top1"] == got[1]["vs_above"]


def test_the_references_keep_their_record_in_the_run_folder(tmp_path):
    assert export.reference_samples(tmp_path) == {}
    (tmp_path / "reference").mkdir()
    refs = [reference("a", 1e-3), {"name": "b"}]
    core.save_samples(tmp_path / export.REFERENCE_SAMPLES, {f"0.{k}": x for k, x in refs[0]["samples"].items()})  # fmt: skip
    (tmp_path / "reference" / "results.json").write_text(json.dumps([{"name": "a"}, {"name": "b"}]))
    got = export.reference_samples(tmp_path)
    assert list(got) == ["a"] and set(got["a"]) == {"va", "te"}


def test_the_run_page_shows_the_comparison():
    ui = Path(export.__file__).parent / "ui"
    page = (ui / "js" / "pages" / "run.js").read_text(encoding="utf-8")
    assert "pairedText(r.vs_top1)" in page and "pairedList(v)" in page
    for key in ("better_on", "worse_on", "reliable", "low", "high"):
        assert f"p.{key}" in page
    text = json.loads((ui / "i18n" / "en.json").read_text(encoding="utf-8"))
    assert text["run.pair.diff"] == "{d} on the same samples (95 % interval {l} to {h})"


def test_explain_says_the_paired_difference_of_the_neighbours():
    pair = paired.tidy(paired.between(result(1e-3), result(0.9e-3), "va"))
    rows = [{"rank": 1, "name": "one", "val_mean": 30.4, "group": 0},
            {"rank": 2, "name": "two", "val_mean": 30.0, "group": 1, "vs_above": pair}]  # fmt: skip
    for row in rows:
        facts, st = {}, []
        mcp_tools_explore._explain_neighbours(row, rows, facts, st)
        assert "two minus the one above it is -0.4" in st[-1] and "different group" in st[-1]
        assert [f["paired"] for k, f in facts.items() if k.endswith("_neighbour")] == [pair]
    rows[1]["group"] = 0
    st = []
    mcp_tools_explore._explain_neighbours(rows[0], rows, {}, st)
    assert "same indistinguishable group" in st[-1] and "trained only once" in st[-1]
    rows[1]["vs_above"] = {**pair, "high": 0.1}  # the interval holds 0
    mcp_tools_explore._explain_neighbours(rows[0], rows, {}, st)
    assert "the order between them is not significant" in st[-1]


# ------------------------------------------------------------------------- the benchmark


@pytest.fixture
def recorded(tmp_path):
    """`make(errors)`: a benchmark state and the files of what every network did, scores that agree."""

    def make(errs: dict, **kw):
        samples, runs = {}, {}
        for i, (net, err) in enumerate(errs.items()):
            for s in range(5):
                f = tmp_path / f"{net}{s}.npz"
                did = parts(err, 10 * i + s, **kw)
                core.save_samples(f, did)
                samples.setdefault(net, {})[s] = (str(f), f.stat().st_mtime_ns)
                runs.setdefault(net, {})[s] = {"val": paired.score(did["va"]), "test": paired.score(did["te"])}  # fmt: skip
        state = _state()
        state["nets"][3].update(val=runs["r1"][0]["val"], test=runs["r1"][0]["test"])
        samples["r1"] = dict.fromkeys(range(5), samples["r1"][0])
        runs.pop("r1")
        return state, runs, samples

    return make


def test_both_tests_say_better_and_the_words_have_the_interval(recorded):
    state, runs, samples = recorded({"original": 0.9e-3, "b1": 1e-3, "b2": 0.8e-3, "r1": 1.2e-3})
    res = benchmark_stats.analyze(state, runs, {}, {}, samples)
    assert [r["verdict"] for r in res["rows"]] == ["better", "worse", "better"]
    assert "; on the validation samples: +0.4" in res["rows"][0]["words"]
    assert res["rows"][0]["test_interval"]["low"] > 0
    assert any("beyond the seed noise and on the samples." in h for h in res["headline"])
    md = benchmark_stats.markdown(state, res)
    assert re.search(r"\| resnet \| 5 \| [\d.]+ \| \+0\.4\d+ \[\+0\.\d+, \+0\.\d+\]", md)
    assert "The interval in brackets" in md and "No per-sample record" not in md
    assert "paired bootstrap interval" in benchmark_stats.latex_table(state, res)


def test_a_difference_the_samples_do_not_confirm_is_not_called_better(recorded):
    """BUG-330: the same gain on every seed, but only because of a handful of samples."""
    state, runs, samples = recorded({"original": 1e-3, "b1": 1e-3, "b2": 1e-3, "r1": 1e-3})
    runs["b1"] = {
        s: {k: x - 0.2 - s / 1000 for k, x in r.items()} for s, r in runs["original"].items()
    }
    res = benchmark_stats.analyze(state, runs, {}, {}, samples)
    row = res["rows"][0]
    assert row["p_adj"] < 0.05 and row["verdict"] == "not distinguishable"
    assert (
        "the validation samples do not confirm it" in row["words"] and "includes 0" in row["words"]
    )
    assert any("with these seeds and samples the data" in h for h in res["headline"])


def test_few_samples_and_seeds_that_disagree_are_named(recorded):
    u = np.arange(38) % 5
    state, runs, samples = recorded(
        {"original": 0.5e-3, "b1": 1e-3, "b2": 1e-3, "r1": 1e-3}, units=u
    )
    row = benchmark_stats.analyze(state, runs, {}, {}, samples)["rows"][0]
    assert row["verdict"] == "not distinguishable" and "too few independent samples" in row["words"]
    state, runs, samples = recorded({"original": 0.9e-3, "b1": 1e-3, "b2": 1e-3, "r1": 1e-3})
    noisy = [3.0, -3.0, 2.5, -2.0, 0.4]
    runs["b1"] = {s: {k: x + noisy[s] for k, x in r.items()} for s, r in runs["b1"].items()}
    row = benchmark_stats.analyze(state, runs, {}, {}, samples)["rows"][0]
    assert row["verdict"] == "not distinguishable"
    assert "the seeds do not confirm what these samples show: +0.4" in row["words"]


def test_without_records_the_seeds_decide_in_the_old_words_and_the_notes_say_so(recorded):
    y = [0.90, 0.91, 0.90, 0.92, 0.91]
    runs = _runs(y, [0.80, 0.81, 0.79, 0.80, 0.82], y)
    res = benchmark_stats.analyze(_state(), runs, {}, {})
    row = res["rows"][0]
    assert row["words"] == "yours is better than resnet on validation (beyond the seed noise)"
    assert row["val_interval"] is None and res["rows"][1]["verdict"] == "identical scores"
    md = benchmark_stats.markdown(_state(), res)
    assert "No per-sample record for resnet, mlp, svm" in md and "interval in brackets" not in md
    state, runs, samples = recorded({"original": 0.9e-3, "b1": 1e-3, "b2": 1e-3, "r1": 1e-3})
    samples["b1"].pop(2)  # one training of an older version: no interval for that network
    rows = benchmark_stats.analyze(state, runs, {}, {}, samples)["rows"]
    assert rows[0]["val_interval"] is None and rows[1]["val_interval"]


def test_a_benchmark_finds_the_records_of_trials_packs_and_references(tmp_path):
    class Ws:
        root = tmp_path

    b = benchmark.Benchmarks.__new__(benchmark.Benchmarks)
    b.ws, d = Ws(), tmp_path / "benchmarks" / "x"
    (d / "samples").mkdir(parents=True)
    for t in ("t1", "t2"):
        (tmp_path / "trials" / t).mkdir(parents=True)
        (tmp_path / "trials" / t / core.SAMPLES).write_bytes(b"x")
    (d / "samples" / "t2.npz").write_bytes(b"y")
    refs = [
        {"id": "r1", "kind": "reference", "val": 1.0},
        {"id": "r2", "kind": "reference", "val": None},
    ]
    benchmark._hold_samples(d, refs, [{"samples": parts(1e-3, 0)}, {"samples": parts(1e-3, 0)}])
    items = [{"variant": "original", "seed": s, "phase": p, "trial": t}
             for s, p, t in ((0, "eval", "t1"), (1, "eval", "t2"), (2, "eval", "t3"), (9, "tune", "t1"), (3, "eval", "t4"))]  # fmt: skip
    s = {"items": items, "nets": [{"id": "original", "kind": "yours"}, *refs], "seeds": [0, 1, 2]}
    got = b._samples(d, s, {"original": {0: {}, 1: {}, 2: {}}})
    names = {net: {k: f.split("/")[-2:] for k, (f, _) in x.items()} for net, x in got.items()}
    assert names["original"] == {0: ["t1", "samples.npz"], 1: ["samples", "t2.npz"]}
    assert set(names["r1"]) == {0, 1, 2} and "r2" not in names
    benchmark._hold_samples(d, refs[:1], [{}])  # a design of an older version kept none
    assert pack.SAMPLES == core.SAMPLES
