"""`dlnet/claims.py`: one made-up suite per rule, and the texts of the plugins the rules read."""

from __future__ import annotations

import inspect

import pytest

from dlnet import benchmark_suite as bsu
from dlnet import benchmark_suite_stats as suite_stats
from dlnet import claims, hsi_sr_data, paired
from dlnet.exp.verdict import MIN_SEEDS
from dlnet.plugins import hsi, hsi_sr

PLACE = "Split: fixed regions (row, column, height, width), place 0: test {}, validation 1,2,3,4"
CONDITIONS = ("x2", "x4")
# psnr on validation of the methods of `_suite`, yours first
SCORES = {"net.py:Net": 33.0, "edsr": 31.0, "bicubic": 28.0}


def method(name, score, kind="baseline", outcome="win", **kw):
    """One row of a cell; `versus` is that of a clear win unless told otherwise."""
    one = {"score": {"mean": score, "sd": 0.1, "n": 3}, "psnr": {"mean": score, "sd": 0.1, "n": 3},
           "sam": {"mean": 40 - score, "sd": 0.1, "n": 3}}  # fmt: skip
    iv = {"diff": 1.0, "low": 0.5, "high": 1.5, "units": 20}
    row = {"name": name, "kind": kind, "complete": True, "seeds": [] if kind == "reference" else [0, 1, 2],
           "val": one, "test": one, "params": None if kind == "reference" else 1_000_000, "lr": 0.001,
           "lr_how": None if kind == "reference" else "searched on validation",
           "versus": None if kind == "yours" else {"outcome": outcome, "why": None, "val": iv, "test": iv}}  # fmt: skip
    return {**row, **kw}


def cell(scene, condition, scores=SCORES, outcome="win", rows=None, **result):
    kinds = {"net.py:Net": "yours", "bicubic": "reference"}
    rows = rows or [method(n, s, kinds.get(n, "baseline"), outcome) for n, s in scores.items()]
    place = PLACE.format("0,0,9,9" if condition == "x2" else "9,9,9,9")
    return {"cell": f"{scene}.{condition}", "scene": scene, "condition": condition, "status": "done", "error": None,
            "benchmark": "b", "result": {"methods": rows, "device": "RTX 3060", "env": {"dlnet": "2.22.0", "torch": "2.9"},
                                         "about": {"primary": "psnr", "warnings": [], "protocol": [place]}, **result}}  # fmt: skip


def suite(cells=None, today=None, **spec):
    cells = cells or [cell(f"s{i}", c) for i in range(8) for c in CONDITIONS]
    paper = {"name": "edsr", "source": "Lim et al. 2017", "note": ""}
    spec = {"name": "s", "conditions": {c: {} for c in CONDITIONS}, "baselines": [paper], "epochs": 50, "lr": [3e-4, 1e-3, 3e-3], **spec}  # fmt: skip
    return {"id": "s", "spec": spec, "cells": cells, "today": today, **bsu.summary(cells)}


def found(g, ident):
    rows = [r for r in claims.findings(g) if r["id"] == ident]
    assert len(rows) <= 1
    return rows[0] if rows else None


def test_a_suite_without_a_weak_point_has_only_the_note_on_the_papers():
    rows = claims.findings(suite(today={"scene s0": "same"}))
    assert [r["id"] for r in rows if r["state"] != "ok"] == ["papers"]
    assert {r["id"] for r in rows} == {
        "classical", "versus:edsr", "over-scenes:edsr", "over-scenes:bicubic", "test", "scenes", "samples", "conditions",
        "metrics", "place", "cells", "seeds", "effort", "rates", "size", "papers", "files", "versions", "devices",
    }  # fmt: skip
    assert all(set(r) == {"id", "state", "text", "numbers", "next"} for r in rows)
    assert all(bool(r["next"]) == (r["state"] != "ok") for r in rows)
    text = "\n".join(claims.lines(rows))
    assert text.startswith("0 against the claim, 1 open, 18 ok.") and "- OPEN: The baselines were" in text  # fmt: skip


def test_the_limits_are_those_of_the_statistics():
    assert (
        claims.MIN_SCENES is suite_stats.MIN_SCENES
        and claims.MIN_UNITS is paired.MIN_UNITS
        and claims.MIN_SEEDS is MIN_SEEDS
    )


def test_nothing_finished_says_only_that():
    c = {**cell("a", "x2"), "status": "running", "result": None}
    rows = claims.findings(suite([c]))
    assert [r["id"] for r in rows] == ["cells"] and "0 of 1 cells are finished" in rows[0]["text"]


def test_an_unfinished_cell_is_named():
    late = {**cell("s9", "x2"), "status": "failed", "result": None}
    row = found(suite([cell("a", "x2"), late]), "cells")
    assert row["state"] == "open" and "s9.x2 (failed)" in row["text"]
    assert row["numbers"] == {"done": 1, "total": 2}


@pytest.mark.parametrize(
    ("net", "edsr", "says", "ask"),
    [
        ([0, 1], [0, 1, 2], "net.py:Net: 2 finished seed(s)", "seeds: 3"),
        ([0, 1, 2], [0, 1, 2, 3, 4], "net.py:Net with 3, others with 5", "seeds: 5"),
    ],
)
def test_too_few_or_unequal_seeds(net, edsr, says, ask):
    rows = [method("net.py:Net", 33, "yours", seeds=net), method("edsr", 31, seeds=edsr)]
    row = found(suite([cell("a", "x2", rows=rows)]), "seeds")
    assert row["state"] == "open" and says in row["text"] and ask in row["next"]


def test_the_same_effort_for_yours_and_the_baselines():
    for mine, other, says in (("fixed by --lr", "searched on x", "of the baselines was searched, that of yours was not"),
                              ("searched on x", "recipe", "of yours was searched, that of the baselines was not")):  # fmt: skip
        rows = [method("n", 33, "yours", lr_how=mine), method("edsr", 31, lr_how=other)]
        row = found(suite([cell("a", "x2", rows=rows)]), "effort")
        assert row["state"] == "open" and says in row["text"]
    rows = [method("n", 33, "yours", lr_how="recipe"), method("edsr", 31, lr_how="recipe")]
    g = suite([cell("a", "x2", rows=rows)], lr="recipe")
    assert "no learning rate was searched" in found(g, "effort")["text"]
    assert found(g, "rates") is None
    assert "searched in the same 3 rates" in found(suite(), "effort")["text"]


def test_a_learning_rate_at_the_end_of_the_range():
    rows = [method("n", 33, "yours", lr=3e-3), method("edsr", 31)]
    row = found(suite([cell("a", "x2", rows=rows)]), "rates")
    assert row["state"] == "open" and row["numbers"]["networks"] == ["n"]


def test_too_few_scenes_says_how_many_are_missing():
    row = found(suite([cell(f"s{i}", c) for i in range(5) for c in CONDITIONS]), "scenes")
    assert row["state"] == "open"
    assert row["numbers"] == {"scenes": 5, "needed": 6, "missing": 1, "methods": 2, "clear": 7}
    assert "5 scenes with every score" in row["text"] and "1 more" in row["text"]
    assert "Against 2 methods it can reach p < 0.05 from 7 scenes on." in row["text"]


def test_enough_scenes_for_a_test_can_be_too_few_for_all_the_methods():
    """The smallest p of six scenes is 2/64; Holm doubles it for two methods."""
    assert suite_stats.wilcoxon([1, 2, 3, 4, 5, 6])["p"] == 2 / 64
    g = suite(
        [cell(f"s{i}", "x2", {"net.py:Net": 33 + i, "edsr": 31, "bicubic": 28}) for i in range(6)]
    )
    row = found(g, "scenes")
    assert g["val"]["wilcoxon"][0]["p_adj"] == 4 / 64 and row["state"] == "open"
    assert "even with yours better on every scene; from 7 scenes on it can." in row["text"]
    pair = suite([cell(f"s{i}", "x2", {"net.py:Net": 33, "edsr": 31}) for i in range(6)])
    assert found(pair, "scenes")["state"] == "ok"
    few = suite([cell("a", "x2", {"net.py:Net": 33, "edsr": 31})])
    assert "from" not in found(few, "scenes")["text"]


def test_the_test_over_scenes_can_be_for_against_or_open():
    def over(scores):
        cells = [cell(f"s{i}", "x2", {"n": 33.0, "edsr": s}) for i, s in enumerate(scores)]
        for c in cells:
            c["result"]["methods"][0].update(kind="yours", versus=None)
        return found(suite(cells), "over-scenes:edsr")

    assert over([31 + i / 10 for i in range(8)])["state"] == "ok"
    worse = over([35 + i / 10 for i in range(8)])
    assert worse["state"] == "against" and "yours is worse (signed-rank test, Holm p" in worse["text"]  # fmt: skip
    mixed = over([31, 35, 32, 34, 32.5, 33.6])
    assert mixed["state"] == "open" and "no difference is shown" in mixed["text"]


def test_the_best_classical_method_is_looked_at_on_its_own():
    rows = [method("n", 33, "yours"), method("edsr", 31), method("nearest", 25, "reference"),
            method("bicubic", 32.9, "reference", outcome="tie")]  # fmt: skip
    g = suite([cell("a", "x2", rows=rows)])
    row = found(g, "classical")
    assert claims.best_classical(g) == "bicubic"
    assert row["state"] == "against" and "bicubic, the best classical method: better in 0" in row["text"]  # fmt: skip
    assert found(g, "versus:nearest")["state"] == "ok" and found(g, "versus:bicubic") is None
    without = suite([cell("a", "x2", {"net.py:Net": 33, "edsr": 31})])
    assert claims.best_classical(without) is None
    assert found(without, "classical")["state"] == "open"


def test_wins_ties_and_losses_against_each_method():
    def against(*outcomes, kind="baseline"):
        cells = [cell(f"s{i}", "x2", rows=[method("n", 33, "yours"), method("edsr", 31, kind, o)])
                 for i, o in enumerate(outcomes)]  # fmt: skip
        return found(suite(cells), "versus:edsr")

    assert against("win", "win")["state"] == "ok"
    assert against("win", "tie")["state"] == "open"
    assert against("tie", "tie")["state"] == "open"
    row = against("win", "loss", "tie")
    assert row["state"] == "against"
    assert "better in 1, no clear difference in 1, worse in 1 of 3 judged cells" in row["text"]
    other = against("loss", kind="yours")
    assert "edsr, your other network" in other["text"]
    none = against(None, None)
    assert none["state"] == "open" and "no cell could be judged" in none["text"]
    assert none["numbers"]["not_judged"] == 2 and none["numbers"]["ties"] == 0


def test_too_few_independent_samples_are_not_ties():
    few = {"outcome": None, "why": claims.FEW, "val": {"diff": 1, "low": None, "high": None, "units": 4}, "test": None}  # fmt: skip
    rows = [method("n", 33, "yours"), method("edsr", 31, versus=few)]
    row = found(suite([cell("pines", "x2", rows=rows), cell("a", "x2")]), "samples")
    assert row["state"] == "open" and "pines.x2 (4)" in row["text"] and "not ties" in row["text"]
    assert row["numbers"] == {"needed": 10, "cells": {"pines.x2": 4}}
    assert claims.FEW in inspect.getsource(paired) + inspect.getsource(bsu)


def test_a_win_on_validation_that_test_does_not_confirm():
    def judged(test):
        v = {"outcome": "win", "why": None, "val": {"diff": 1, "low": 0.5, "high": 2}, "test": test}
        rows = [method("n", 33, "yours"), method("edsr", 31, versus=v)]
        return found(suite([cell("a", "x2", rows=rows)]), "test")

    turned = judged({"diff": -0.2, "low": -1.0, "high": 0.4})
    assert turned["state"] == "against" and "other sign in: a.x2 against edsr" in turned["text"]
    assert judged({"diff": 0.2, "low": -0.1, "high": 0.4})["state"] == "open"
    assert judged(None)["state"] == "open"
    assert judged({"diff": 0.2, "low": 0.1, "high": 0.4})["state"] == "ok"
    assert found(suite([cell("a", "x2", outcome="tie")]), "test") is None


def test_the_order_of_the_methods_under_each_condition():
    one = found(suite([cell("a", "x2")]), "conditions")
    assert one["state"] == "open" and "One condition only" in one["text"]
    turned = suite([cell("a", "x2"), cell("a", "x4", {**SCORES, "edsr": 40.0})])
    row = found(turned, "conditions")
    assert row["state"] == "open"
    assert "x2: best net.py:Net, ahead of yours: none; x4: best edsr, ahead of yours: edsr" in row["text"]  # fmt: skip
    unfinished = [cell("a", "x2"), {**cell("a", "x4"), "status": "failed", "result": None}]
    assert "cannot be compared" in found(suite(unfinished), "conditions")["text"]


def test_a_network_of_yours_without_a_result_in_one_cell_does_not_break_the_list():
    """It is then in no ranking, so there is no order to compare."""
    rest = [method("edsr", 31), method("bicubic", 28, "reference")]
    g = suite([cell("a", "x2"), cell("a", "x4", rows=[method("other", 30, "yours"), *rest])])
    assert "net.py:Net" not in g["common"]
    assert "cannot be compared" in found(g, "conditions")["text"]


def test_the_best_method_depends_on_the_metric():
    rows = [method("n", 33, "yours"), method("edsr", 31)]
    rows[0]["test"] = {**rows[0]["test"], "sam": {"mean": 20, "sd": 0, "n": 3}}
    row = found(suite([cell("a", "x2", rows=rows)]), "metrics")
    assert row["state"] == "open" and "PSNR: n, SAM: edsr" in row["text"]
    for r in rows:
        r["test"] = {k: r["test"][k] for k in ("score", "psnr")}
    assert found(suite([cell("a", "x2", rows=rows)]), "metrics") is None  # one metric only


def test_neighbouring_pixels_and_one_test_region():
    for warning in (hsi_sr.WARNINGS["tile"], _hsi_warnings()[0]):
        about = {"primary": "psnr", "warnings": [warning], "protocol": []}
        g = suite([cell("a", "x2", about=about)])
        assert found(g, "split")["state"] == "against" and found(g, "place") is None
    region = {"primary": "psnr", "warnings": [hsi_sr.WARNINGS["region"]], "protocol": ["Scale: 4", PLACE.format("0,0,9,9")]}  # fmt: skip
    g = suite([cell("a", c, about=region) for c in CONDITIONS])
    assert found(g, "split") is None
    row = found(g, "place")
    assert row["state"] == "open" and row["numbers"] == {"regions": {"a": ["0,0,9,9"]}}


def _hsi_warnings():
    """The warning of a pixel split, as the plugin writes it."""
    info = {"overlap": {"val": 0.9, "test": 0.99}}
    return hsi._split_warnings({"info": info, "split_mode": "pixel", "leaky_split": True}, 9)


def test_the_line_on_the_split_is_the_one_the_loader_writes():
    source = inspect.getsource(hsi_sr_data)
    assert 'f"Split: fixed regions ({_BOX}), place {place}: test {box(' in source
    line = f"Split: fixed regions ({hsi_sr_data._BOX}), place 0: test 0,0,64,40, validation 1,1,2,2"
    assert claims.REGION.match(line)[1] == "0,0,64,40"


def test_a_gain_may_come_from_the_size():
    small = [method("n", 33, "yours", params=500_000), method("edsr", 31)]
    large = [method("n", 33, "yours", params=3_000_000), method("edsr", 31)]
    assert found(suite([cell("a", "x2", rows=small)]), "size")["state"] == "ok"
    row = found(suite([cell("a", "x2", rows=small), cell("b", "x2", rows=large)]), "size")
    assert row["state"] == "open" and "3.00 M parameters" in row["text"] and "(b.x2)" in row["text"]
    unknown = [method("n", 33, "yours", params=None), method("edsr", 31)]
    assert found(suite([cell("a", "x2", rows=unknown)]), "size") is None


def test_the_baselines_are_not_those_of_their_papers():
    paper = {"name": "edsr", "source": "Lim et al. 2017", "note": "half the width"}
    own = {"name": "cnn", "source": claims.OWN, "note": ""}
    text = found(suite(baselines=[paper, own]), "papers")["text"]
    assert "edsr (half the width)" in text and "No paper to cite: cnn." in text
    assert "No baseline comes from a paper: cnn" in found(suite(baselines=[own]), "papers")["text"]
    assert found(suite(baselines=[]), "papers") is None


def test_files_that_changed_or_are_gone():
    assert found(suite(), "files") is None  # nothing was compared
    row = found(suite(today={"network net.py:Net": "changed", "scene a": "missing"}), "files")
    assert row["state"] == "open" and "Changed since the training: network net.py:Net" in row["text"]  # fmt: skip
    row = found(suite(today={"scene a": "missing"}), "files")
    assert "Cannot be read any more" in row["text"] and row["numbers"]["missing"] == ["scene a"]


def test_different_versions_and_devices_are_named_with_their_cells():
    other = cell("b", "x2", device="cpu", env={"dlnet": "2.20.0", "torch": "2.9"})
    g = suite([cell("a", "x2"), other])
    assert "DLNet 2.20.0, torch 2.9: b.x2" in found(g, "versions")["text"]
    assert "cpu: b.x2" in found(g, "devices")["text"]
    bare = suite([cell("a", "x2", device=None, env=None)])
    assert found(bare, "versions") is None and found(bare, "devices") is None
