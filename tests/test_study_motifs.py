"""v2.15.0 `dlnet study motifs`: which ops, op pairs and skip patterns recur in the well ranked
designs of the stored runs (dlnet/study_motifs.py). A planted store has a known answer."""

from __future__ import annotations

import json

import pytest

from dlnet import study_motifs as sm

N = lambda op, **kw: {"op": op, **kw}


def seq(*body):
    return {"op": "seq", "body": list(body)}


NOISE = ["dw_sep", "mbconv", "bottleneck", "convnext_block", "regnet_block", "fire", "inception",
         "vgg_stage", "mixer", "dense_block"]  # fmt: skip


def make_run(root, name, designs, plugin="image_classification", kind="map", dims=(3, 16, 16)):
    """A run folder as `dlnet design` leaves it: leaderboard.json and one package per design."""
    run = root / name
    run.mkdir(parents=True)
    top = []
    for i, (spec, val) in enumerate(designs, 1):
        pkg = f"top{i}_x"
        (run / pkg).mkdir()
        cfg = {
            "plugin": plugin,
            "arch": {"spec": spec, "input": {"kind": kind, "dims": list(dims)}},
        }
        (run / pkg / "config.yaml").write_text(json.dumps(cfg))
        top.append({"rank": i, "name": pkg, "val_mean": val})
    (run / "leaderboard.json").write_text(json.dumps({"top_k": top}))
    return run


def planted(root, n_runs=10, with_motif=9):
    """`n_runs` runs; the pair `se` -> `basic_block` and a skip around `basic_block` are in the
    top-K of `with_motif` of them, the other ops differ from run to run."""
    for r in range(n_runs):
        a, b = NOISE[r % len(NOISE)], NOISE[(r * 3 + 1) % len(NOISE)]
        win = r < with_motif
        top1 = seq(N("conv_bn_act", out=8, k=3, s=1, act="relu", norm="batch"),
                   N("se", ratio=0.25) if win else N(a),
                   {"op": "res", "body": N("basic_block", out=8, s=1, act="relu", norm="batch")} if win else N(b))  # fmt: skip
        top2 = seq(N("conv_bn_act", out=8, k=3, s=1, act="relu", norm="batch"), N(b), N(a))
        make_run(root, f"run{r:02d}", [(top1, 0.9), (top2, 0.8)])


def test_the_planted_motif_is_recovered_with_counts_and_an_interval(tmp_path):
    planted(tmp_path)
    res = sm.analyze(sm.scan([tmp_path]))
    kind = res["kinds"]["image_classification/map"]
    assert kind["status"] == "ok" and kind["runs"] == 10 and kind["designs"] == 20
    by = {m["motif"]: m for m in kind["motifs"]}
    pair = by["se -> basic_block"]
    assert pair["runs"] == 9 and pair["of"] == 10 and pair["top1"] == 9
    assert pair["share"] == pytest.approx(0.9)
    # Wilson 95% interval of 9/10: (0.5958, 0.9821)
    assert pair["low"] == pytest.approx(0.5958, abs=1e-3) and pair["high"] == pytest.approx(
        0.9821, abs=1e-3
    )
    assert by["res(basic_block)"]["runs"] == 9 and by["se"]["runs"] == 9
    # the glue ops every design has are not motifs: they would drown the rest
    assert "conv_bn_act" in by and "act" not in by
    # a noise motif is far below the planted one, and the planted ones lead the list
    lead = {m["motif"] for m in kind["motifs"][:7]}
    assert {"se -> basic_block", "res(basic_block)", "se"} <= lead
    assert all(m["runs"] <= 4 for m in kind["motifs"] if m["motif"] not in ("se", "basic_block", "se -> basic_block", "res(basic_block)", "conv_bn_act", "conv_bn_act -> se", "conv_bn_act -> basic_block"))  # fmt: skip
    # a design with the motif ranks better than one without (descriptive: top1 vs top2 here)
    assert pair["rank_with"] < pair["rank_without"]


def test_few_runs_say_so_and_rank_nothing(tmp_path):
    planted(tmp_path, n_runs=3, with_motif=3)
    res = sm.analyze(sm.scan([tmp_path]))
    kind = res["kinds"]["image_classification/map"]
    assert kind["status"] == "too few runs" and kind["motifs"] == [] and kind["runs"] == 3
    assert "too few runs" in sm.markdown(res) and "at least 5" in sm.markdown(res)
    assert "too few runs (3)" in sm.latex_table(res)
    ok = sm.analyze(sm.scan([tmp_path]), min_runs=3)
    assert ok["kinds"]["image_classification/map"]["status"] == "ok"
    with pytest.raises(ValueError, match="at least 2"):
        sm.analyze([], min_runs=1)


def test_kinds_are_kept_apart_and_a_run_that_cannot_be_read_is_listed(tmp_path):
    planted(tmp_path, n_runs=5, with_motif=5)
    for r in range(5):
        make_run(tmp_path, f"tab{r}", [(seq(N("linear_act", out=8, act="gelu"), N("tt_linear", out=8, rank=4)), 0.9)],
                 plugin="tabular", kind="vec", dims=(6,))  # fmt: skip
    (tmp_path / "broken").mkdir()
    (tmp_path / "broken" / "leaderboard.json").write_text("{not json")
    r2 = make_run(
        tmp_path,
        "nopkg",
        [(seq(N("linear_act", out=8, act="gelu")), 0.9)],
        plugin="tabular",
        kind="vec",
    )
    (r2 / "top1_x" / "config.yaml").unlink()
    (tmp_path / "empty").mkdir()  # not a run: no leaderboard.json, not an error
    res = sm.analyze(sm.scan([tmp_path]))
    assert set(res["kinds"]) == {"image_classification/map", "tabular/vec"}
    assert res["kinds"]["tabular/vec"]["runs"] == 5
    assert {x["run"].rsplit("/", 1)[-1] for x in res["skipped"]} == {"broken", "nopkg"}
    assert all(x["reason"] for x in res["skipped"])
    assert any("tt_linear" in m["motif"] for m in res["kinds"]["tabular/vec"]["motifs"])
    assert "broken" in sm.markdown(res)


def test_a_run_folder_given_directly_and_the_unit_is_the_run(tmp_path):
    planted(tmp_path, n_runs=1, with_motif=1)
    one = tmp_path / "run00"
    found = sm.scan([one])
    assert len(found["designs"]) == 2 and {d["run"] for d in found["designs"]} == {str(one)}
    # three designs of one run count once: the run is the unit, not the design
    make_run(
        tmp_path,
        "many",
        [(seq(N("se", ratio=0.25), N("basic_block", out=8, s=1, act="relu", norm="batch")), 0.9)]
        * 3,
    )
    res = sm.analyze(sm.scan([tmp_path / "many"]), min_runs=2)
    assert res["kinds"]["image_classification/map"]["runs"] == 1
    assert res["kinds"]["image_classification/map"]["status"] == "too few runs"


def test_tables_are_written_and_escape_latex(tmp_path):
    planted(tmp_path)
    res = sm.analyze(sm.scan([tmp_path]))
    md, tex = sm.markdown(res), sm.latex_table(res)
    assert "se -> basic_block" in md and "9/10" in md and "do not show" in md
    assert r"basic\_block" in tex and r"\toprule" in tex and "[0.60, 0.98]" in tex
    assert "no cause" in md or "not a cause" in md


def test_a_mixture_given_as_shorthand_is_a_wrapped_motif():
    spec = seq(N("linear_act", out=8, act="gelu"),
               {"op": "moe", "experts": {"n": 3, "body": N("mlp", width=8, depth=1, act="gelu", dropout=0.0)},
                "mode": "soft", "k": 2})  # fmt: skip
    found = sm.motifs_of(spec)
    assert {"moe(mlp)", "linear_act -> mlp", "mlp"} <= found


def test_the_motif_arrow_is_a_latex_arrow(tmp_path):
    planted(tmp_path)
    tex = sm.latex_table(sm.analyze(sm.scan([tmp_path])))
    assert r"se $\to$ basic\_block" in tex and "->" not in tex


def test_a_path_that_is_not_a_folder_holds_no_run(tmp_path):
    (tmp_path / "file.txt").write_text("x")
    res = sm.analyze(sm.scan([tmp_path / "file.txt"]))
    assert res["kinds"] == {} and res["skipped"] == []
    assert "Motifs" in sm.markdown(res)
