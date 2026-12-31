"""v2.15.0 `dlnet study ablate`: the variants of a design, the statistics and the words
(dlnet/study_variants.py, dlnet/study.py, dlnet/study_cli.py)."""

from __future__ import annotations

import pytest

from dlnet.exp import verdict


def test_one_rule_decides_the_gate_and_the_study():
    """`decide` (merge gate) and the study use the same `judge`; the study asks for the noise margin
    in both directions, the gate only for a win (a constant loss is still a loss there)."""
    # significant and larger than the noise: both directions are claims
    assert verdict.judge(0.05, 0.001, 0.002, 0.01)[0] == "better"
    assert verdict.judge(-0.05, 0.001, 0.002, 0.01)[0] == "worse"
    # significant but inside the noise: a win needs the margin; so does a loss in the symmetric rule
    assert verdict.judge(0.005, 0.001, 0.002, 0.01)[0] == "tie"
    assert verdict.judge(-0.005, 0.001, 0.002, 0.01)[0] == "worse"  # gate: no margin for a loss
    v, why = verdict.judge(-0.005, 0.001, 0.002, 0.01, symmetric=True)
    assert v == "tie" and "noise" in why
    # not significant: tie with the words of stats.verdict
    v, why = verdict.judge(0.05, 0.4, 0.4, 0.01)
    assert v == "tie" and "cannot be told from noise" in why
    # no variance in the differences: a constant loss is a loss (gate), untestable in the study
    assert verdict.judge(-0.02, None, None, 0.0)[0] == "worse"
    v, why = verdict.judge(-0.02, None, None, 0.0, symmetric=True)
    assert v == "tie" and "cannot be computed" in why
    assert verdict.judge(0.0, None, None, 0.0)[0] == "tie"


# ------------------------------------------------------------------------------- the variants

import dlnet.zoo  # noqa: F401  (registers the ops)
from dlnet import study_variants as sv
from dlnet.zoo import core

N = lambda op, **kw: {"op": op, **kw}


def seq(*body):
    return {"op": "seq", "body": list(body)}


VEC = seq(
    N("linear_act", out=32, act="gelu"),
    {"op": "res", "body": seq(N("norm", norm="layer"), N("tt_linear", out=32, rank=8),
                              N("act", act="gelu"), N("linear_act", out=32, act="identity"))},
    N("norm", norm="batch"),
    N("mlp", width=64, depth=2, act="gelu", dropout=0.0),
)  # fmt: skip


def by(vs, change, op):
    return [v for v in vs if v["change"] == change and v["op"] == op]


def test_a_vector_design_is_taken_apart_with_real_ops_only():
    vs = sv.variants(VEC, "vec", (6,))
    assert [v["id"] for v in vs] == [f"v{i:02d}" for i in range(1, len(vs) + 1)]
    # every variant says what it does, where, and (for a replacement) which op and why
    for v in vs:
        assert v["text"] and v["status"] in ("ok", "not_possible", "duplicate")
        if v["status"] == "ok":
            assert core.check(v["spec"], "vec", (6,))["params"] == v["params"]
        else:
            assert v["spec"] is None and v["reason"]
    # remove: a norm leaves the sequence; the others stay in place
    rm = by(vs, "remove", "norm")
    assert len(rm) == 2 and all(v["status"] == "ok" for v in rm)
    first = next(v for v in rm if v["path"] == "body.2")
    assert [n["op"] for n in first["spec"]["body"]] == ["linear_act", "res", "mlp"]
    # replace: the factorised layer becomes the dense layer of the same shape
    (tt,) = by(vs, "replace", "tt_linear")
    assert tt["plain_op"] == "linear_act" and tt["status"] == "ok"
    assert "dense" in tt["why"] and "same" in tt["why"]
    node = core.check(tt["spec"], "vec", (6,))
    assert node["dims"] == core.check(VEC, "vec", (6,))["dims"]
    # replace the mlp by one dense layer; the skip connection by its body alone
    (ml,) = by(vs, "replace", "mlp")
    assert ml["plain_op"] == "linear_act" and ml["spec"]["body"][3] == {
        "op": "linear_act", "out": 64, "act": "gelu"}  # fmt: skip
    (rs,) = by(vs, "replace", "res")
    assert rs["plain_op"] is None and "skip" in rs["why"] and rs["spec"]["body"][1]["op"] == "seq"
    # shrink: width halves, depth loses one layer; never below the floor
    assert any(v["change"] == "shrink" and "64 -> 32" in v["text"] for v in by(vs, "shrink", "mlp"))
    assert any("depth 2 -> 1" in v["text"] for v in by(vs, "shrink", "mlp"))
    assert not any("4 ->" in v["text"] and v["op"] == "tt_linear" and "rank" in v["text"]
                   for v in vs)  # fmt: skip
    # nothing is invented: every op a variant puts in exists in the registry
    for v in vs:
        if v["plain_op"]:
            assert v["plain_op"] in core.OPS


def test_the_original_is_never_changed_and_ids_are_stable():
    import copy

    before = copy.deepcopy(VEC)
    a, b = sv.variants(VEC, "vec", (6,)), sv.variants(VEC, "vec", (6,))
    assert VEC == before
    assert [(v["id"], v["text"]) for v in a] == [(v["id"], v["text"]) for v in b]


def test_a_variant_that_does_not_build_is_listed_with_the_reason():
    spec = seq(
        N("conv_bn_act", out=8, k=3, s=1, act="relu", norm="batch"),
        N("tokens"),
        N("transformer_block", heads=2, ratio=2, out=0, dropout=0.0, causal=0, bias=0, cortex_skip=0),
    )  # fmt: skip
    vs = sv.variants(spec, "map", (3, 8, 8))
    (tok,) = by(vs, "remove", "tokens")
    assert tok["status"] == "not_possible" and tok["spec"] is None
    assert "seq" in tok["reason"] or "kind" in tok["reason"]
    # the only module of a sequence cannot be removed: said, not dropped
    lone = sv.variants(seq(N("linear_act", out=8, act="gelu")), "vec", (4,))
    (gone,) = by(lone, "remove", "linear_act")
    assert gone["status"] == "not_possible" and "only module" in gone["reason"]
    # the root of a spec that is a single op has no parent to remove it from
    (root,) = by(sv.variants(N("mlp", width=64, depth=1, act="gelu", dropout=0.0), "vec", (4,)),
                 "remove", "mlp")  # fmt: skip
    assert root["status"] == "not_possible"


def test_attention_and_blocks_get_the_plain_op_of_the_same_kind_and_shape():
    img = seq(
        N("conv_bn_act", out=8, k=3, s=1, act="relu", norm="batch"),
        N("se", ratio=0.25),
        N("basic_block", out=16, s=2, act="relu", norm="batch"),
    )  # fmt: skip
    vs = sv.variants(img, "map", (3, 8, 8))
    (se,) = by(vs, "replace", "se")
    assert se["plain_op"] == "conv_bn_act" and se["spec"]["body"][1]["out"] == 8
    assert "attention" in se["why"] and "3x3" in se["why"]
    (bb,) = by(vs, "replace", "basic_block")
    assert bb["spec"]["body"][2]["s"] == 2 and bb["spec"]["body"][2]["out"] == 16
    assert not by(vs, "replace", "conv_bn_act")  # a plain conv has no plainer op
    tokens = seq(
        N("patchify", dim=16, patch=2),
        N("attn_seq", heads=2, dropout=0.0, causal=0),
        N("transformer_block", heads=2, ratio=2, out=0, dropout=0.0, causal=0, bias=0, cortex_skip=0),
    )  # fmt: skip
    vt = sv.variants(tokens, "map", (3, 8, 8))
    (a,) = by(vt, "replace", "attn_seq")
    (t,) = by(vt, "replace", "transformer_block")
    assert a["plain_op"] == t["plain_op"] == "ffn"
    assert "token" in a["why"] and "token" in t["why"]


def test_moe_and_parallel_branches_and_repeats():
    spec = seq(
        N("linear_act", out=16, act="gelu"),
        {"op": "moe", "experts": {"n": 3, "body": N("linear_act", out=16, act="gelu")},
         "mode": "soft", "k": 2},
        {"op": "par", "branches": [N("linear_act", out=8, act="gelu"), N("linear_act", out=8, act="relu")],
         "merge": "concat"},
        {"op": "rep", "n": 3, "body": N("linear_act", out=16, act="gelu"), "share": False},
    )  # fmt: skip
    vs = sv.variants(spec, "vec", (6,))
    (moe,) = by(vs, "replace", "moe")
    assert moe["spec"]["body"][1] == N("linear_act", out=16, act="gelu") and "expert" in moe["why"]
    assert len(by(vs, "remove", "linear_act")) >= 3  # each branch of the par is a variant
    res = sv.variants(
        seq(
            N("linear_act", out=8, act="gelu"),
            {"op": "res", "body": N("linear_act", out=8, act="gelu")},
        ),
        "vec",
        (6,),
    )
    inner = [v for v in res if v["path"] == "body.1.body"]
    assert inner and all(v["status"] == "not_possible" for v in inner if v["change"] == "remove")
    rep = [v for v in vs if v["change"] == "shrink" and v["op"] == "rep"]
    assert len(rep) == 1 and "3 -> 2" in rep[0]["text"]
    # a mixture given as a list of experts: the first expert stands in
    gone = [v for v in vs if v["path"].startswith("body.2.branches")]
    assert gone and all(v["status"] == "not_possible" and "par needs" in v["reason"] for v in gone
                        if v["change"] == "remove")  # fmt: skip
    lst = seq(N("linear_act", out=16, act="gelu"),
              {"op": "moe", "experts": [N("linear_act", out=16, act="gelu"),
                                        N("linear_act", out=16, act="relu")],
               "mode": "soft", "k": 2})  # fmt: skip
    vl = sv.variants(lst, "vec", (6,))
    (moe2,) = by(vl, "replace", "moe")
    assert any("expert of a mixture" in v["reason"] for v in vl)
    assert moe2["spec"]["body"][1] == N("linear_act", out=16, act="gelu")


def test_two_edits_that_build_the_same_network_are_listed_once():
    spec = seq(N("linear_act", out=16, act="gelu"), N("linear_act", out=16, act="gelu"),
               N("act", act="relu"))  # fmt: skip
    vs = sv.variants(spec, "vec", (6,))
    ok = [v for v in vs if v["status"] == "ok"]
    sigs = [core.signature(v["spec"]) for v in ok]
    assert len(sigs) == len(set(sigs))
    dup = [v for v in vs if v["status"] == "duplicate"]
    assert dup and "same network as" in dup[0]["reason"]


def test_the_limit_lists_what_it_does_not_run_and_only_filters_by_op():
    vs = sv.variants(VEC, "vec", (6,))
    cut = sv.limit(vs, 3)
    assert sum(v["status"] == "ok" for v in cut) == 3
    over = [v for v in cut if v["status"] == "not_run"]
    assert over and all("--max-variants 3" in v["reason"] for v in over)
    only = sv.limit(vs, 99, only=["norm"])
    assert {v["op"] for v in only if v["status"] == "ok"} == {"norm"}
    assert all("--only" in v["reason"] for v in only if v["status"] == "not_run")
    assert sv.limit(vs, 99) == vs


def test_an_encoder_decoder_is_threaded_stage_by_stage():
    import numpy as np

    from dlnet.zoo import space

    spec = space.sample("map", (3, 16, 16), np.random.default_rng(1), head="dense")
    vs = sv.variants(spec, "map", (3, 16, 16))
    assert any("stage of an encoder-decoder" in v["reason"] for v in vs)
    assert any(v["status"] == "ok" for v in vs)


# --------------------------------------------------------------------------------- the numbers

from dlnet import study_stats as ss


def _variant(i, op="se", change="remove", status="ok", **kw):
    return {"id": f"v{i:02d}", "change": change, "path": "body.1", "op": op,
            "text": f"{change} {op}", "plain_op": None, "why": "", "status": status,
            "reason": kw.pop("reason", ""), "params": 900 - i, "flops": 1000 - i, **kw}  # fmt: skip


def _runs(vals, tests=None):
    return {
        s: {"val": v, "test": (tests or vals)[s] if tests else v - 0.01} for s, v in enumerate(vals)
    }


ORIG = [0.90, 0.91, 0.89, 0.92, 0.90]


def test_an_important_part_a_noise_part_and_a_better_variant_get_their_words():
    vs = [_variant(1, "attn"), _variant(2, "norm"), _variant(3, "act")]
    runs = {
        "original": _runs(ORIG),
        "v01": _runs([x - 0.10 + e for x, e in zip(ORIG, (0.004, -0.004, 0.002, -0.002, 0.0))]),
        "v02": _runs([x + e for x, e in zip(ORIG, (0.02, -0.02, 0.015, -0.015, 0.0))]),
        "v03": _runs([x + 0.05 + e for x, e in zip(ORIG, (0.004, -0.004, 0.002, -0.002, 0.0))]),
    }
    res = ss.analyze(vs, runs, {}, seeds=[0, 1, 2, 3, 4])
    rows = {r["id"]: r for r in res["variants"]}
    # v01: 0.10 lower on every seed, with a tiny spread: lower than the original
    assert rows["v01"]["verdict"] == "lower" and rows["v01"]["diff"] == pytest.approx(-0.10)
    assert rows["v01"]["sd_diff"] == pytest.approx(0.0031622776, rel=1e-6)
    assert rows["v01"]["g"] < -10  # a huge effect, reported with its sign
    assert rows["v01"]["p_adj"] < 0.05
    # v02: the mean difference is ~0 and the spread is large: not distinguishable
    assert rows["v02"]["verdict"] == "not distinguishable" and abs(rows["v02"]["diff"]) < 0.01
    # v03: higher than the original, with the margin
    assert rows["v03"]["verdict"] == "higher" and rows["v03"]["diff"] == pytest.approx(0.05)
    # the order is the mean difference, most negative first
    assert [r["id"] for r in res["ranking"]] == ["v01", "v02", "v03"]
    assert res["family"] == 3 and res["seeds"] == [0, 1, 2, 3, 4]
    # test scores are carried along and never decide
    assert rows["v01"]["test_mean"] == pytest.approx(
        sum(runs["v01"][s]["test"] for s in range(5)) / 5
    )
    assert "test_diff" in rows["v01"]


def test_the_holm_adjustment_covers_every_variant_and_a_small_gap_is_not_a_finding():
    import numpy as np

    from dlnet import stats

    rng = np.random.default_rng(0)
    vs = [_variant(i, "norm") for i in range(1, 7)]
    runs = {"original": _runs(ORIG)}
    for i in range(1, 7):  # six small, noisy changes
        runs[f"v{i:02d}"] = _runs([x + rng.normal(0, 0.01) - 0.004 * i for x in ORIG])
    res = ss.analyze(vs, runs, {}, seeds=[0, 1, 2, 3, 4])
    p = [r["p"] for r in res["variants"]]
    adj = stats.holm(p)
    assert [r["p_adj"] for r in res["variants"]] == adj
    # inside the noise nothing is called important, and no row says "useless"
    for r in res["variants"]:
        assert r["verdict"] in ("not distinguishable", "lower", "higher")
    text = " ".join(r["words"] for r in res["variants"])
    assert "useless" not in text and "win" not in text and "contribut" not in text


def test_variants_that_cannot_be_compared_say_why():
    vs = [
        _variant(1, "a"), _variant(2, "b"), _variant(3, "c"),
        _variant(4, "d", status="not_possible", reason="ValueError: kind"),
        _variant(5, "e", status="duplicate", reason="builds the same network as v01"),
        _variant(6, "f", status="not_run", reason="over --max-variants 3"),
        _variant(7, "g"),
    ]  # fmt: skip
    runs = {
        "original": _runs(ORIG),
        "v01": _runs(ORIG[:2]),  # two seeds finished: too few for a paired test
        "v02": {},  # every seed crashed
        "v03": _runs([x - 0.1 + e for x, e in zip(ORIG[:4], (0.004, -0.004, 0.002, -0.002))]),
        "v07": _runs([x - 0.1 + e for x, e in zip(ORIG, (0.004, -0.004, 0.002, -0.002, 0.0))]),
    }
    failed = {"v02": {s: "RuntimeError: boom" for s in range(5)}, "v03": {4: "RuntimeError: boom"}}
    res = ss.analyze(vs, runs, failed, seeds=[0, 1, 2, 3, 4])
    rows = {r["id"]: r for r in res["variants"]}
    assert rows["v01"]["verdict"] == "too few seeds" and rows["v01"]["n"] == 2
    assert rows["v02"]["verdict"] == "failed" and "boom" in rows["v02"]["reason"]
    assert (
        rows["v03"]["n"] == 4 and rows["v03"]["n_failed"] == 1 and rows["v03"]["verdict"] == "lower"
    )
    assert rows["v04"]["verdict"] == "not possible" and "kind" in rows["v04"]["reason"]
    assert rows["v05"]["verdict"] == "duplicate"
    assert rows["v06"]["verdict"] == "not run"
    assert rows["v07"]["verdict"] == "lower"
    # none of them is dropped, only the compared ones are ranked
    assert len(res["variants"]) == 7 and next(r["id"] for r in res["ranking"]) in ("v03", "v07")
    assert res["family"] == 2


def test_a_constant_difference_has_no_variance_and_no_verdict_from_the_test():
    vs = [_variant(1, "a")]
    runs = {"original": _runs(ORIG), "v01": _runs([x - 0.05 for x in ORIG])}
    (r,) = ss.analyze(vs, runs, {}, seeds=list(range(5)))["variants"]
    assert r["p"] is None and r["g"] is None and r["verdict"] == "constant difference"
    assert "cannot be computed" not in r["reason"]


def test_the_original_row_and_the_recipe_notes():
    res = ss.analyze(
        [_variant(1, "a")], {"original": _runs(ORIG), "v01": _runs(ORIG)}, {}, seeds=list(range(5))
    )
    o = res["original"]
    assert o["n"] == 5 and o["val_mean"] == pytest.approx(0.904) and o["val_sd"] > 0
    assert o["test_mean"] == pytest.approx(0.894)


# ------------------------------------------------------------------- real trainings (a designed package)

import json
import time

from test_trials import ws  # noqa: F401  (a workspace with one designed tabular package)

from dlnet import service, study, trials
from dlnet.service import ServiceError

HP = {"target": "y", "epochs": 2, "device": "cpu", "amp": "off"}


@pytest.fixture
def st(ws):  # noqa: F811
    root, pkg = ws
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 2)
    s = study.Studies(trials.Trials(wsp, jobs))
    s.poll = 0.2
    yield s, pkg, root
    jobs.shutdown()


def _wait(s, name, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        g = s.get(name)
        if g["status"] != "running":
            return g
        time.sleep(0.3)
    raise AssertionError("study did not end")


def test_plan_lists_every_variant_and_trains_nothing(st):
    s, pkg, root = st
    p = s.plan(pkg, HP, seeds=3, max_variants=2)
    assert p["seeds"] == [0, 1, 2] and p["epochs"] == 2
    assert sum(v["status"] == "ok" for v in p["variants"]) == 2
    assert any(v["status"] == "not_run" for v in p["variants"])
    assert p["trials"] == 3 * 3 and p["original"]["params"] > 0 and p["original"]["flops"] > 0
    assert all("spec" not in v for v in p["variants"])
    assert not (root / "studies").exists() or not list((root / "studies").iterdir())
    # a run folder gives its top package; so does a rank
    run = pkg.rsplit("/", 1)[0]
    assert s.plan(run, HP, seeds=3, max_variants=1)["package"] == pkg
    with pytest.raises(ServiceError, match="leaderboard"):
        s.plan(run, HP, seeds=3, rank=9)
    with pytest.raises(ServiceError, match="not a package or a run folder"):
        s.plan("data", HP)
    with pytest.raises(ServiceError, match="at least 3 seeds"):
        s.plan(pkg, HP, seeds=2)


def test_a_study_trains_the_original_and_every_variant_on_the_same_seeds(st):
    s, pkg, root = st
    g = s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=2, driver=False)
    name = g["id"]
    assert g["status"] == "running" and (root / "studies" / name / "variants" / "original").is_dir()
    done = None
    end = time.time() + 300
    while time.time() < end:
        done = s.advance(name)
        if done["status"] != "running":
            break
        time.sleep(0.3)
    assert done["status"] == "done"
    got = s.get(name)
    ok = [v for v in got["analysis"]["variants"] if v["status"] == "ok"]
    assert len(ok) == 2 and all(v["n"] == 3 for v in ok)
    assert got["analysis"]["original"]["n"] == 3
    # one trial per (variant, seed); the recipe, the data and the epochs are the same everywhere
    tr = s.trials
    rows = [tr.get(i["trial"]) for i in got["items"]]
    assert len(rows) == 9 and {r["hparams"]["epochs"] for r in rows} == {2}
    assert {r["data"] for r in rows} == {"data/t.csv"} and not any(r["promote"] for r in rows)
    assert sorted({r["hparams"]["seed"] for r in rows}) == [0, 1, 2]
    searched = {json.dumps(r["searched"], sort_keys=True) for r in rows}
    assert len(searched) == 1  # the same lr, wd and batch as the design
    # the variant package holds the variant's spec, the original package the original's
    cfg0 = json.loads((root / pkg / "config.yaml").read_text())
    org = json.loads(
        (root / "studies" / name / "variants" / "original" / "config.yaml").read_text()
    )
    assert org["arch"]["spec"] == cfg0["arch"]["spec"]
    v1 = json.loads(
        (root / "studies" / name / "variants" / ok[0]["id"] / "config.yaml").read_text()
    )
    assert (
        v1["arch"]["spec"] != cfg0["arch"]["spec"] and v1["arch"]["study"]["variant"] == ok[0]["id"]
    )
    # the exports exist and agree with each other
    d = root / "studies" / name
    js = json.loads((d / "study.json").read_text())
    assert js["analysis"]["family"] == got["analysis"]["family"]
    md, tex = (d / "study.md").read_text(), (d / "study.tex").read_text()
    assert "do not add up" in md and ok[0]["id"] in md and "booktabs" in tex
    # asking again for the same study goes on from the saved state: nothing is trained twice
    n_trials = len(list((root / "trials").glob("tr-*")))
    again = s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=2, driver=False)
    assert again["id"] == name and again["status"] == "done"
    assert len(list((root / "trials").glob("tr-*"))) == n_trials
    assert (
        s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=2, name=name, driver=False)["id"]
        == name
    )
    # the same name with other settings is refused, not silently mixed
    with pytest.raises(ServiceError, match="other settings"):
        s.start(pkg, "data/t.csv", HP, seeds=4, max_variants=2, name=name, driver=False)
    assert name in [x["id"] for x in s.listing()]


def test_a_stopped_study_goes_on_where_it_was(st):
    s, pkg, root = st
    name = s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=1, name="t-stopped", driver=False)[
        "id"
    ]
    _wait_adv(s, name)
    d = root / "studies" / name
    state = json.loads((d / "state.json").read_text())
    done_trials = [i["trial"] for i in state["items"]]
    # stop it as a killed process would: two trials `lost` (one has its checkpoint, one has not),
    # the study still `running`
    lost_a, lost_b = done_trials[0], done_trials[1]
    for tid in (lost_a, lost_b):
        f = root / "trials" / tid / "trial.json"
        t = json.loads(f.read_text())
        t["status"] = "lost"
        f.write_text(json.dumps(t))
    assert (root / "trials" / lost_a / "last.pt").exists()
    (root / "trials" / lost_b / "last.pt").unlink()
    state["status"] = "running"
    (d / "state.json").write_text(json.dumps(state))
    out = _wait_adv(s, name)
    assert out["status"] == "done"
    items = {i["trial"]: i for i in json.loads((d / "state.json").read_text())["items"]}
    assert lost_a in items  # resumed from its checkpoint: the same trial
    assert lost_b not in items  # no checkpoint: trained again as a new trial
    assert all(s.trials.get(i["trial"])["status"] == "succeeded" for i in items.values())


def _wait_adv(s, name, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        g = s.advance(name)
        if g["status"] != "running":
            return g
        time.sleep(0.3)
    raise AssertionError("study did not end")


def test_a_crashed_variant_is_listed_as_failed_and_the_rest_is_compared(st):
    s, pkg, root = st
    name = s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=2, name="t-crash", driver=False)[
        "id"
    ]
    ok = [v["id"] for v in s.get(name)["analysis"]["variants"] if v["status"] == "ok"]
    mf = root / "studies" / name / "variants" / ok[0] / "model.py"
    mf.write_text(
        mf.read_text() + "\n# edited after the export\n"
    )  # the manifest refuses to run it
    out = _wait_adv(s, name)
    assert out["status"] == "done"
    rows = {r["id"]: r for r in s.get(name)["analysis"]["variants"]}
    assert rows[ok[0]]["verdict"] == "failed" and rows[ok[0]]["reason"]
    assert rows[ok[0]]["words"].startswith("failed:")
    assert rows[ok[1]]["n"] == 3 and rows[ok[1]]["verdict"] != "failed"


def test_when_the_original_does_not_train_the_study_stops_at_once(st):
    s, pkg, root = st
    bad = {**HP, "target": "no_such_column"}
    name = s.start(pkg, "data/t.csv", bad, seeds=3, max_variants=1, name="t-orig", driver=False)[
        "id"
    ]
    out = _wait_adv(s, name)
    assert out["status"] == "failed" and "original" in out["error"]
    started = [
        i
        for i in json.loads((root / "studies" / name / "state.json").read_text())["items"]
        if i["trial"]
    ]
    assert len(started) <= 2  # nothing else was started once the original had failed
    # asking again after the cause is fixed means another study (the settings changed)
    assert (
        s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=1, name="t-orig2", driver=False)["id"]
        != name
    )


def test_cancel_stops_the_trials_and_a_new_call_goes_on(st):
    s, pkg, _ = st
    name = s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=1, name="t-cancel", driver=False)[
        "id"
    ]
    out = s.cancel(name)
    assert out["status"] == "cancelled"
    again = s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=1, name="t-cancel", driver=False)
    assert again["id"] == name and again["status"] == "running"
    assert _wait_adv(s, name)["status"] == "done"


# ------------------------------------------------------------------------------------- the CLI

from dlnet import cli, study_cli


def _cli(root, *argv):
    args = cli.build_parser().parse_args(["study", *argv, "--workspace", str(root)])
    return study_cli.run(args)


@pytest.mark.e2e
def test_cli_plan_ablate_show_export_list(ws, capsys):  # noqa: F811
    root, pkg = ws
    assert _cli(root, "plan", pkg, "--seeds", "3", "--max-variants", "2") == 0
    out = capsys.readouterr().out
    assert (
        "variants + the original, 3 seeds, 100 epochs each: 9 trainings" in out and "not_run" in out
    )
    assert "the design was ranked on" in out  # the recipe of the package is longer than the search
    assert (
        _cli(root, "plan", pkg, "--seeds", "3", "--max-variants", "1", "--epochs", "2", "--json")
        == 0
    )
    assert json.loads(capsys.readouterr().out)["trials"] == 6
    common = ["--data", "data/t.csv", "--target", "y", "--epochs", "2", "--device", "cpu", "--amp", "off",
              "--seeds", "3", "--max-variants", "2", "--name", "cli-study"]  # fmt: skip
    assert _cli(root, "ablate", pkg, *common) == 0
    out = capsys.readouterr().out
    assert "do not add up" in out and "files:" in out and "| variant |" in out
    assert _cli(root, "ablate", pkg, *common, "--json") == 0  # again: nothing is trained twice
    js = json.loads(capsys.readouterr().out)
    assert js["status"] == "done" and js["files"]["md"].endswith("study.md")
    assert _cli(root, "show", "cli-study") == 0 and "Ablation study" in capsys.readouterr().out
    assert _cli(root, "show", "cli-study", "--json") == 0
    assert json.loads(capsys.readouterr().out)["analysis"]["seeds"] == [0, 1, 2]
    assert _cli(root, "export", "cli-study") == 0 and "study.tex" in capsys.readouterr().out
    assert _cli(root, "export", "cli-study", "--json") == 0
    assert _cli(root, "list") == 0 and "cli-study" in capsys.readouterr().out
    assert _cli(root, "list", "--json") == 0
    assert _cli(root, "cancel", "cli-study") == 0 and "done" in capsys.readouterr().out
    assert _cli(root, "cancel", "cli-study", "--json") == 0


def test_cli_errors_are_one_line_and_exit_2(ws, capsys):  # noqa: F811
    root, pkg = ws
    assert _cli(root, "ablate", pkg) == 2 and "needs --data" in capsys.readouterr().err
    assert _cli(root, "show") == 2 and "exactly one study name" in capsys.readouterr().err
    assert _cli(root, "show", "nope") == 2 and "unknown study" in capsys.readouterr().err
    assert (
        _cli(root, "plan", pkg, "--seeds", "2") == 2
        and "at least 3 seeds" in capsys.readouterr().err
    )
    assert _cli(root, "plan") == 2 and "exactly one package" in capsys.readouterr().err


def test_cli_a_failed_study_exits_1_and_ctrl_c_stops_it_cleanly(ws, capsys, monkeypatch):  # noqa: F811
    root, pkg = ws
    bad = ["--data", "data/t.csv", "--target", "no_such_column", "--epochs", "2", "--device", "cpu",
           "--seeds", "3", "--max-variants", "1", "--name", "cli-bad"]  # fmt: skip
    assert _cli(root, "ablate", pkg, *bad) == 1
    cap = capsys.readouterr()
    assert "the original did not train" in cap.err
    ok = ["--data", "data/t.csv", "--target", "y", "--epochs", "2", "--device", "cpu", "--seeds", "3",
          "--max-variants", "1", "--name", "cli-int"]  # fmt: skip

    def boom(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(study_cli.time, "sleep", boom)
    assert _cli(root, "ablate", pkg, *ok) == 130
    assert "run the same command again to go on" in capsys.readouterr().err
    monkeypatch.undo()
    assert _cli(root, "ablate", pkg, *ok) == 0  # and it goes on


def test_cli_motifs_reads_the_runs_of_the_workspace(ws, capsys):  # noqa: F811
    root = ws[0]
    assert _cli(root, "motifs") == 0  # runs/: one run of this workspace
    out = capsys.readouterr().out
    assert "too few runs" in out
    assert (root / "studies" / "motifs" / "motifs.md").exists()
    assert _cli(root, "motifs", "runs/r", "--min-runs", "2", "--json") == 0
    assert "kinds" in json.loads(capsys.readouterr().out)


# ----------------------------------------------------- the acceptance test, through the real CLI


@pytest.mark.e2e
def test_the_needed_module_is_ranked_first_over_five_seeds(ws):  # noqa: F811
    """XOR of two features: a linear model stays at chance, so the hidden nonlinear layer is the
    one module the problem needs; the study of a hand-written design must rank its removal first
    and call it lower than the original. Real CLI, real trainings, 5 seeds."""
    import subprocess
    import sys

    import numpy as np
    import pandas as pd

    root, pkg = ws
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 6))
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["y"] = (X[:, 0] * X[:, 1] > 0).astype(int)
    df.to_csv(root / "data" / "xor.csv", index=False)
    wsp = service.Workspace(root)
    jobs = service.Jobs(wsp, 1)
    try:
        s = study.Studies(trials.Trials(wsp, jobs))
        src, cfg = s.source(pkg)
        spec = seq(N("linear_act", out=32, act="gelu"), N("norm", norm="layer"),
                   N("linear_act", out=16, act="identity"))  # fmt: skip
        s._make_package(src, root / "runs" / "hand" / "top1_hand", cfg, {"spec": spec, "flops": 0, "id": "hand", "text": "hand"})  # fmt: skip
    finally:
        jobs.shutdown()
    cmd = [sys.executable, "-m", "dlnet", "study", "ablate", "runs/hand/top1_hand", "--data", "data/xor.csv",
           "--target", "y", "--epochs", "40", "--lr", "0.01", "--seeds", "5", "--device", "cpu", "--amp", "off",
           "--jobs", "3", "--name", "xor", "--json"]  # fmt: skip
    p = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=900, check=False)
    assert p.returncode == 0, p.stdout + p.stderr
    out = json.loads(p.stdout)
    res = out["analysis"]
    first = res["ranking"][0]
    assert first["text"].startswith("remove linear_act at body.0"), [
        r["text"] for r in res["ranking"]
    ]
    assert first["verdict"] == "lower" and first["diff"] < -0.1 and first["p_adj"] < 0.05
    assert res["original"]["n"] == 5 and all(r["n"] == 5 for r in res["variants"])
    # a variant that changes little is not called anything but "not distinguishable"
    assert all(r["verdict"] in ("lower", "higher", "not distinguishable") for r in res["variants"])
    assert (root / "studies" / "xor" / "study.tex").exists()
    # the same command goes on from the saved study: nothing is trained again
    n = len(list((root / "trials").glob("tr-*")))
    q = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=300, check=False)
    assert q.returncode == 0 and len(list((root / "trials").glob("tr-*"))) == n


# --------------------------------------------------------------------------- the MCP tool, limits


def test_the_mcp_tool_plans_starts_shows_and_refuses_what_it_cannot_do(ws):  # noqa: F811
    import time as _t

    from dlnet import mcp_tools

    root, pkg = ws
    svc = mcp_tools.Service(root)
    try:
        assert svc.call("dlnet_study", {})["studies"] is not None
        plan = svc.call(
            "dlnet_study", {"action": "plan", "package": pkg, "seeds": 3, "max_variants": 1}
        )
        assert plan["trials"] == 6 and plan["variants"]
        with pytest.raises(ServiceError, match="needs `package`"):
            svc.call("dlnet_study", {"action": "plan"})
        with pytest.raises(ServiceError, match="start needs `data`"):
            svc.call("dlnet_study", {"action": "start", "package": pkg})
        with pytest.raises(ServiceError, match="needs `study`"):
            svc.call("dlnet_study", {"action": "show"})
        with pytest.raises(ServiceError, match="over this server's limit"):
            svc.call("dlnet_study", {"action": "plan", "package": pkg, "epochs": 99999999})
        with pytest.raises(ServiceError, match="more than the limit of 400"):
            svc.call(
                "dlnet_study", {"action": "plan", "package": pkg, "seeds": 400, "max_variants": 5}
            )
        g = svc.call("dlnet_study", {"action": "start", "package": pkg, "data": "data/t.csv", "target": "y",
                                     "epochs": 2, "seeds": 3, "max_variants": 1, "name": "mcp-study"})  # fmt: skip
        end = _t.time() + 300
        while (
            _t.time() < end
            and svc.call("dlnet_study", {"action": "show", "study": g["id"]})["status"] == "running"
        ):
            _t.sleep(0.5)
        shown = svc.call("dlnet_study", {"action": "show", "study": g["id"]})
        assert shown["status"] == "done" and "do not add up" in shown["markdown"]
        assert svc.call("dlnet_study", {"action": "export", "study": g["id"]})["tex"].endswith(
            "study.tex"
        )
        assert svc.call("dlnet_study", {"action": "cancel", "study": g["id"]})["status"] == "done"
        assert g["id"] in [x["id"] for x in svc.call("dlnet_study", {"action": "list"})["studies"]]
        m = svc.call("dlnet_study", {"action": "motifs", "runs": ["runs/r"], "min_runs": 2})
        assert "kinds" in m and "Motifs" in m["markdown"]
        assert svc.call("dlnet_study", {"action": "motifs"})["min_runs"] == 5
        # the folder holds executed code: a client may not write into it through the file tools
        assert service.Workspace(root).write_protected(root / "studies" / "mcp-study" / "x")
    finally:
        svc.close()


# ------------------------------------------------------------------- edges of the runner and the tables


def test_a_package_without_a_zoo_spec_and_bad_names_are_refused(st):
    import shutil

    s, pkg, root = st
    bare = root / "runs" / "r" / "bare"
    shutil.copytree(root / pkg, bare)
    cfg = json.loads((bare / "config.yaml").read_text())
    del cfg["arch"]["spec"]
    (bare / "config.yaml").write_text(json.dumps(cfg))
    with pytest.raises(ServiceError, match="no zoo spec"):
        s.plan("runs/r/bare")
    with pytest.raises(ServiceError, match="not a study name"):
        s.get("bad name")
    with pytest.raises(ServiceError, match="1-100 characters"):
        s.start(pkg, "data/t.csv", HP, seeds=3, name="bad name", driver=False)
    with pytest.raises(ServiceError, match="unknown study"):
        s.get("no-such-study")


def test_the_driver_thread_says_why_it_stopped(st, monkeypatch):
    import threading

    s, pkg, root = st
    name = s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=1, name="t-driver", driver=False)[
        "id"
    ]

    def boom(_name):
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(s, "advance", boom)
    s._drive(name)
    s._drivers[name].join(30)
    state = json.loads((root / "studies" / name / "state.json").read_text())
    assert (
        state["status"] == "failed"
        and "the study driver stopped: RuntimeError: disk on fire" in state["error"]
    )
    s._stop(name, "cancelled", "late")  # a study that already ended keeps its words
    assert json.loads((root / "studies" / name / "state.json").read_text())["status"] == "failed"
    # a driver that is still alive is not started twice
    stop = threading.Event()
    alive = threading.Thread(target=stop.wait, daemon=True)
    alive.start()
    s._drivers["other"] = alive
    s._drive("other")
    assert s._drivers["other"] is alive
    stop.set()
    # a study that vanished ends its driver without a word (and without touching anything)
    monkeypatch.setattr(s, "advance", lambda n: (_ for _ in ()).throw(ServiceError("gone")))
    s._drive("gone-study")
    s._drivers["gone-study"].join(30)
    assert not s._drivers["gone-study"].is_alive()


def test_lost_too_often_and_no_score_are_failures_listed_not_dropped(st):
    s, pkg, root = st
    name = s.start(pkg, "data/t.csv", HP, seeds=3, max_variants=1, name="t-edge", driver=False)[
        "id"
    ]
    _wait_adv(s, name)
    assert s.advance(name)["status"] == "done"  # asked again: the state, nothing started
    d = root / "studies" / name
    state = json.loads((d / "state.json").read_text())
    v = next(i["variant"] for i in state["items"] if i["variant"] != "original")
    mine = [i for i in state["items"] if i["variant"] == v]
    lost, empty = mine[0], mine[1]
    tf = root / "trials" / lost["trial"] / "trial.json"
    t = json.loads(tf.read_text())
    t["status"] = "lost"
    tf.write_text(json.dumps(t))
    lost["attempts"] = study.MAX_ATTEMPTS - 1
    (root / "trials" / empty["trial"] / "metrics.jsonl").write_text("")
    state["status"] = "running"
    (d / "state.json").write_text(json.dumps(state))
    assert _wait_adv(s, name)["status"] == "done"
    row = next(r for r in s.get(name)["analysis"]["variants"] if r["id"] == v)
    assert row["n"] == 1 and row["n_failed"] == 2 and row["verdict"] == "too few seeds"
    assert "stopped 3 times" in str(row["failed_seeds"])
    assert "without a validation score" in str(row["failed_seeds"])
    # a folder that is not a study is not listed
    (root / "studies" / "stray").mkdir()
    (root / "studies" / "stray" / "state.json").write_text(json.dumps({"id": "other"}))
    assert "stray" not in [x["id"] for x in s.listing()]


def test_numbers_are_counted_in_words_and_missing_tests_stay_missing():
    assert [ss.count(x) for x in (None, 999, 12345, 2.5e6, 3e9)] == [
        "-",
        "999",
        "12.3K",
        "2.50M",
        "3.00G",
    ]
    runs = {"original": {s: {"val": v, "test": None} for s, v in enumerate(ORIG)},
            "v01": {s: {"val": v - 0.05 + e, "test": None} for s, (v, e) in enumerate(zip(ORIG, (0.004, -0.004, 0.002, -0.002, 0)))}}  # fmt: skip
    (r,) = ss.analyze([_variant(1, "a")], runs, {}, seeds=list(range(5)))["variants"]
    assert r["test_mean"] is None and r["test_diff"] is None and r["verdict"] == "lower"
    md = ss.markdown({"package": "p", "data": "d", "epochs": 5, "metric": "m", "ranked_epochs": None},
                     ss.analyze([_variant(1, "a")], runs, {}, seeds=list(range(5))))  # fmt: skip
    assert "short recipe" not in md and "| 1 | v01 |" in md


def test_a_replacement_that_changes_the_output_shape_is_not_possible():
    spec = seq(N("patchify", dim=16, patch=2),
               N("transformer_block", heads=2, ratio=2, out=64, dropout=0.0, causal=0, bias=0, cortex_skip=0))  # fmt: skip
    (rep,) = [v for v in sv.variants(spec, "map", (3, 8, 8)) if v["change"] == "replace"]
    assert rep["status"] == "not_possible" and "output shape would change" in rep["reason"]


def test_the_latex_table_is_safe_text_and_the_notes_say_when_the_epochs_differ():
    v = _variant(
        1, "gfnet_block", change="shrink", text="shrink layers 3 -> 2 (wukong_x at body.3)"
    )
    runs = {
        "original": _runs(ORIG),
        "v01": _runs([x - 0.05 + e for x, e in zip(ORIG, (0.004, -0.004, 0.002, -0.002, 0.0))]),
        "v02": _runs([x + 0.05 + e for x, e in zip(ORIG, (0.004, -0.004, 0.002, -0.002, 0.0))]),
    }
    res = ss.analyze([v, _variant(2, "x")], runs, {}, seeds=list(range(5)))
    study_meta = {"package": "runs/a_b", "data": "d", "epochs": 5, "metric": "m", "ranked_epochs": 30,
                  "params": 1500, "flops": 2.5e6}  # fmt: skip
    tex = ss.latex_table(study_meta, res)
    assert r"layers 3 $\to$ 2" in tex and "wukong\\_x" in tex and "runs/a\\_b" in tex
    assert r"$-$0.05" in tex and r"$\pm$ 0.00" in tex and "textbackslash" not in tex
    assert "->" not in tex and "1.5K" in tex and "2.50M" in tex
    assert "only 5, so the original scores below its leaderboard value" in ss.markdown(
        study_meta, res
    )
    longer = {**study_meta, "epochs": 100}
    assert "ranked on a short recipe (30 epochs)" in ss.markdown(longer, res)


def test_the_original_that_fails_cancels_what_is_still_running(st):
    s, pkg, root = st
    name = s.start(
        pkg,
        "data/t.csv",
        {**HP, "epochs": 300},
        seeds=3,
        max_variants=1,
        name="t-settle",
        driver=False,
    )["id"]
    d = root / "studies" / name
    state = json.loads((d / "state.json").read_text())
    first = state["items"][0]
    assert first["variant"] == "original" and first["trial"]
    first["error"] = "planted failure"
    (d / "state.json").write_text(json.dumps(state))
    out = s.advance(name)
    assert out["status"] == "failed" and "planted failure" in out["error"]
    assert s.trials.get(first["trial"])["status"] == "cancelled"


def test_cli_only_picks_the_ops_to_train(ws, capsys):  # noqa: F811
    root, pkg = ws
    assert _cli(root, "plan", pkg, "--only", "norm,act", "--seeds", "3") == 0
    out = capsys.readouterr().out
    assert "is not in --only norm,act" in out


# ---- review of ee06fe2: params from one function, constant differences, the weakest detectable effect


def test_params_and_flops_of_every_row_come_from_the_model_the_package_builds(st):

    s, pkg, _ = st
    _, cfg = s.source(pkg)
    base = s._cost(cfg, cfg["arch"]["spec"])
    arch = cfg["arch"]
    inp = arch["input"]
    built = core.build_model(arch, cfg["in_dim"], cfg["out_dim"])
    assert base["params"] == sum(p.numel() for p in built.parameters())
    vs = s.variants(cfg, 24, None)
    ok = [v for v in vs if v["status"] == "ok"]
    assert ok
    for v in ok:
        m = core.build_model({**arch, "spec": v["spec"]}, cfg["in_dim"], cfg["out_dim"])
        assert v["params"] == sum(p.numel() for p in m.parameters()), v["id"]
        assert v["params"] > 0 and inp["kind"]
    p = s.plan(pkg, HP, seeds=3)
    assert {v["id"]: v["params"] for v in p["variants"] if v["status"] == "ok"} == {
        v["id"]: v["params"] for v in ok
    }
    # the same modules, the same count: the original's own spec through the same function
    assert s._cost(cfg, json.loads(json.dumps(arch["spec"])))["params"] == base["params"]


def test_a_constant_loss_is_not_called_not_distinguishable():
    vs = [_variant(1, "a"), _variant(2, "b")]
    runs = {"original": _runs([1.0] * 5), "v01": _runs([0.25] * 5), "v02": _runs([1.0] * 5)}
    res = ss.analyze(vs, runs, {}, seeds=list(range(5)))
    a, b = res["variants"]
    assert a["verdict"] == "constant difference" and a["p"] is None and a["p_adj"] is None
    assert a["diff"] == pytest.approx(-0.75)
    assert "0.75" in a["words"].replace("\u2212", "-") and "no test" in a["words"]
    assert "not distinguishable" not in a["words"]
    assert b["verdict"] == "identical scores" and b["diff"] == 0
    assert "identical" in b["words"] and "every seed" in b["words"]
    notes = " ".join(ss.notes({"metric": "val_acc", "epochs": 2}, res))
    assert "constant difference" in notes and "identical scores" in notes
    assert [r["id"] for r in res["ranking"]] == ["v01", "v02"]


def _passes(ratio, n, m):
    """Holm-adjusted p of a variant whose per-seed differences have mean/sd == ratio, among m."""
    import numpy as np

    from dlnet import stats

    z = np.linspace(-1.0, 1.0, n)
    z = (z - z.mean()) / z.std(ddof=1)
    p = stats.paired(ratio + z, np.zeros(n))["p"]
    return stats.holm([p] + [0.9] * (m - 1))[0] < verdict.ALPHA


@pytest.mark.parametrize("n,m", [(5, 11), (3, 2), (5, 1), (10, 24)])
def test_the_weakest_detectable_effect_matches_the_paired_test_and_holm(n, m):
    d = ss.min_effect(n, m)
    assert d > 0
    assert _passes(d * 1.02, n, m) and not _passes(d * 0.98, n, m)


def test_the_weakest_detectable_effect_is_said_before_and_after_training(st):
    assert ss.min_effect(5, 0) is None and ss.min_effect(1, 3) is None
    assert ss.weak_words(5, 0) == ""
    w = ss.weak_words(5, 11)
    assert "5 seeds" in w and "11 variants" in w and "--seeds" in w and "--only" in w
    assert "second look" in w
    s, pkg, _ = st
    p = s.plan(pkg, HP, seeds=3, max_variants=2)
    assert p["min_effect"] == pytest.approx(ss.min_effect(3, 2)) and "3 seeds" in p["weak"]


def test_the_plan_text_has_no_weakness_note_without_variants():
    p = {"package": "p", "original": {"params": 1, "flops": 2}, "variants": [], "seeds": [0, 1, 2],
         "epochs": 1, "trials": 3, "ranked_epochs": None, "weak": ""}  # fmt: skip
    assert "note:" not in study_cli.plan_text(p)
    assert "note: With 3 seeds" in study_cli.plan_text({**p, "weak": "With 3 seeds"})


def test_a_failed_study_tries_the_failed_trainings_again_on_the_same_data_only(st, monkeypatch):
    """BUG-063, BUG-062: the same command after a passing cause, and after the data file changed."""
    s, pkg, root = st
    data = root / "data" / "again.csv"
    data.write_text((root / "data" / "t.csv").read_text())
    n = iter(range(100))

    def start(package, data, hp, title="", view=None):
        return {"id": f"tr-x{next(n)}"}

    status = {"tr-x0": "failed"}
    real_get = s.trials.get
    monkeypatch.setattr(s.trials, "start", start)
    monkeypatch.setattr(s.trials, "cancel", lambda tid: None)
    monkeypatch.setattr(
        s.trials,
        "get",
        lambda tid: (
            {"id": tid, "status": status.get(tid, "running"), "error": "No space left"}
            if tid.startswith("tr-x")
            else real_get(tid)
        ),
    )
    args = {"seeds": 3, "max_variants": 1, "name": "t-again", "driver": False}
    s.start(pkg, "data/again.csv", HP, **args)
    out = s.advance("t-again")
    assert out["status"] == "failed" and "No space left" in out["error"]
    again = s.start(pkg, "data/again.csv", HP, **args)
    assert again["status"] == "running" and again["items"][0]["trial"] != "tr-x0"
    data.write_text(data.read_text() + "\n")
    with pytest.raises(ServiceError, match=r"again\.csv changed since .*choose another --name"):
        s.start(pkg, "data/again.csv", HP, **args)
