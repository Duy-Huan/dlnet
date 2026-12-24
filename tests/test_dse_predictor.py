"""v2.14.0: predictor-guided exploration (BANANAS ensemble, BOHB KDE, learning curves, QD)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from dlnet import dse
from dlnet.zoo.presets import N, R, S


def cfg(spec=None, family="f", params=1000, lr=1e-3, wd=1e-4, batch=32, **kw):
    c = {"family": family, "params": params, "lr": lr, "wd": wd, "batch": batch, **kw}
    if spec is not None:
        c["spec"] = spec
    return c


# ------------------------------------------------------------------------------ encoding


def test_flags_parse():
    assert dse.parse_flags("") == frozenset()
    assert dse.parse_flags("off") == frozenset()
    assert dse.parse_flags("motifs,qd") == {"motifs", "qd"}
    assert dse.parse_flags("all") == set(dse.FLAGS)
    with pytest.raises(ValueError, match="unknown"):
        dse.parse_flags("motifs,magic")


def test_routes_of_the_combinators():
    a, b, c = N("a"), N("b"), N("c")
    assert dse.routes(a) == [("a",)]
    assert dse.routes(S(a, b)) == [("a", "b")]
    assert dse.routes(R(a)) == [("a",), ()]  # a residual block: the body or the skip
    assert sorted(dse.routes({"op": "par", "branches": [a, S(b, c)]})) == [("a",), ("b", "c")]
    moe = {"op": "moe", "experts": {"n": 2, "body": a}}
    assert dse.routes(moe) == [("a",)]
    assert dse.routes({"op": "moe", "experts": [a, b]}) == [("a",), ("b",)]
    assert dse.routes({"op": "rep", "body": a, "n": 2}) == [("a",)]
    assert dse.routes({"op": "encdec", "stages": [a, b], "dec": "unet"}) == [("a", "b", "unet")]
    g = {"op": "graph", "nodes": [{"id": "x", "op": "a"}, {"id": "y", "op": "b", "from": ["x"]}]}
    assert dse.routes(g) == [("a", "b")]


def test_routes_are_capped_and_truncated():
    wide = S(*[R(N(f"o{i}")) for i in range(10)])  # 2^10 routes: cap
    assert len(dse.routes(wide)) == dse.MAX_ROUTES
    deep = S(*[N(f"o{i}") for i in range(20)])
    assert all(len(r) <= dse.MAX_LEN for r in dse.routes(deep))


def test_cfg_paths_use_cells_and_fall_back_to_the_family():
    spec = S(N("stem"), S(N("a"), N("b")), N("head"))
    assert dse.cfg_paths(cfg(spec)) == {("stem",), ("a", "b"), ("head",)}
    assert dse.cfg_paths(cfg(None, family="cnn1d")) == {("family:cnn1d",)}
    assert dse.cfg_paths(cfg(N("solo"))) == {("solo",)}  # not a sequence: one cell


def test_numeric_features_are_logs_of_size_and_recipe():
    v = dse.numeric(cfg(S(N("a"), N("b")), params=1000, lr=1e-3, wd=1e-2, batch=64))
    assert v == pytest.approx([3.0, -3.0, -2.0, 6.0, math.log10(3)])
    assert dse.numeric(cfg(None, params=None))[0] == 0.0  # unknown size: neutral


def test_encoder_orders_by_frequency_truncates_and_ignores_unseen():
    cs = [cfg(S(N("a"), N("b"))), cfg(S(N("a"))), cfg(S(N("a"), N("c")))]
    enc = dse.Encoder(size=2).fit(cs)
    assert enc.vocab[0] == ("a",) and len(enc.vocab) == 2  # most frequent first
    x = enc.encode([cs[0], cfg(S(N("zzz")))])
    assert x.shape == (2, 2 + 5)
    assert x[0, 0] == 1.0 and x[1, :2].sum() == 0.0  # the unseen path sets nothing
    assert dse.Encoder(size=8).fit(cs).vocab == dse.Encoder(size=8).fit(cs[::-1]).vocab  # ties


# ----------------------------------------------------------------------- BANANAS ensemble


def _planted(n, rng):
    """Configs whose score is high when the path ('good',) is present (+ small noise)."""
    cs, y = [], []
    for _ in range(n):
        ops = [N(str(rng.choice(["x", "y", "z", "w"]))) for _ in range(2)]
        good = bool(rng.random() < 0.5)
        if good:
            ops.append(N("good"))
        cs.append(cfg(S(*ops)))
        y.append(0.8 * good + 0.1 * rng.random())
    return cs, np.array(y)


def test_ensemble_learns_a_planted_path_and_is_deterministic():
    rng = np.random.default_rng(0)
    tr, ytr = _planted(60, rng)
    te, yte = _planted(40, rng)
    kw = {"members": 3, "layers": 2, "width": 16, "epochs": 80, "seed": 4}
    m = dse.PathEnsemble(**kw).fit(tr, ytr)
    mean, std = m.predict(te)
    assert mean.shape == std.shape == (40,) and (std >= 0).all()
    assert dse.spearman(mean, yte) > 0.7
    mean2, _ = dse.PathEnsemble(**kw).fit(tr, ytr).predict(te)
    assert np.allclose(mean, mean2)
    other, _ = dse.PathEnsemble(**{**kw, "seed": 5}).fit(tr, ytr).predict(te)
    assert not np.allclose(mean, other)  # the members differ by seed


def test_ensemble_needs_two_points():
    with pytest.raises(ValueError, match="at least 2"):
        dse.PathEnsemble().fit([cfg(S(N("a")))], np.array([0.5]))


def test_its_is_a_normal_sample_per_candidate():
    mean, std = np.array([0.1, 0.5, 0.9]), np.zeros(3)
    assert np.allclose(dse.its(mean, std, np.random.default_rng(0)), mean)  # sigma 0: the mean
    s = np.array([dse.its(np.array([0.0]), np.array([1.0]), np.random.default_rng(i))[0]
                  for i in range(400)])  # fmt: skip
    assert abs(s.mean()) < 0.15 and 0.85 < s.std() < 1.15
    a = dse.its(mean, std + 0.3, np.random.default_rng(7))
    assert np.allclose(a, dse.its(mean, std + 0.3, np.random.default_rng(7)))


def test_propose_takes_the_best_its_samples():
    mean = np.array([0.1, 0.9, 0.5, 0.7])
    got = dse.propose(mean, np.zeros(4), 2, np.random.default_rng(0))
    assert list(got) == [1, 3]
    assert list(dse.propose(mean, np.zeros(4), 9, np.random.default_rng(0))) == [1, 3, 2, 0]


# --------------------------------------------------------------------------- BOHB density


def test_bandwidth_is_the_normal_reference_rule_with_a_floor():
    X = np.array([[0.0, 5.0], [2.0, 5.0], [4.0, 5.0], [6.0, 5.0]])
    bw = dse.normal_reference_bw(X, min_bw=1e-3)
    assert bw[0] == pytest.approx(1.06 * np.std(X[:, 0]) * 4 ** (-1 / (4 + 2)))
    assert bw[1] == pytest.approx(1e-3)  # a constant column: the floor keeps diversity


def test_kde_matches_the_product_kernel_formula():
    X = np.array([[0.0, 0], [1.0, 1], [2.0, 0]])
    kde = dse.Kde(X, "cu", bw=np.array([0.5, 0.2]), levels=np.array([0, 2]))
    x = np.array([0.5, 1.0])
    gauss = lambda m: math.exp(-((m - 0.5) ** 2) / (2 * 0.25)) / math.sqrt(2 * math.pi)
    aa = lambda xi: (1 - 0.2) if xi == 1 else 0.2 / (2 - 1)
    want = sum(gauss(m) * aa(d) for m, d in X) / 3 / 0.5
    assert kde.pdf(x) == pytest.approx(want)
    assert kde.pdf(np.array([[0.5, 1.0], [0.5, 0.0]])).shape == (2,)


def test_bohb_model_waits_for_dim_plus_one_points_then_prefers_good_regions():
    rng = np.random.default_rng(0)
    dim = 3
    X = rng.random((40, dim))
    loss = X[:, 0]  # the first coordinate decides: small is good
    assert dse.BohbModel.fit(X[:dim], loss[:dim], "ccc") is None  # fewer than dim + 1 points
    model = dse.BohbModel.fit(X, loss, "ccc")
    assert model.n_good == max(dim + 1, 40 * 15 // 100)
    lo, hi = np.array([[0.05, 0.5, 0.5]]), np.array([[0.95, 0.5, 0.5]])
    assert model.ei(lo)[0] > model.ei(hi)[0]  # l(x) / g(x): larger where the good points are


def test_bohb_order_mixes_random_picks_and_is_deterministic():
    rng = np.random.default_rng(1)
    X = rng.random((30, 2))
    loss = X[:, 0]
    model = dse.BohbModel.fit(X, loss, "cc")
    pool = rng.random((12, 2))
    a = dse.bohb_order(model, pool, np.random.default_rng(3), random_fraction=0.0)
    assert sorted(a) == list(range(12)) and pool[a[0], 0] < np.median(pool[:, 0])
    assert list(a) == list(dse.bohb_order(model, pool, np.random.default_rng(3), 0.0))
    b = dse.bohb_order(model, pool, np.random.default_rng(3), random_fraction=1.0)
    assert sorted(b) == list(range(12)) and list(b) != list(a)
    assert sorted(dse.bohb_order(None, pool, np.random.default_rng(3))) == list(range(12))


# ----------------------------------------------------------------------- learning curves


def test_pow3_recovers_a_planted_curve_and_extrapolates():
    x = np.arange(1, 7)
    y = 0.9 - 0.5 * x**-0.8  # Domhan et al. pow3: c - a x^-alpha
    c, a, alpha = dse.fit_pow3(x, y)
    assert (c, a, alpha) == pytest.approx((0.9, 0.5, 0.8), abs=1e-2)
    assert dse.extrapolate(x, y, 16) == pytest.approx(0.9 - 0.5 * 16**-0.8, abs=1e-2)


def test_extrapolation_falls_back_to_the_last_value():
    assert dse.extrapolate([1, 2], [0.2, 0.3], 16) == 0.3  # fewer than 3 points
    assert dse.extrapolate([1, 2, 3, 4], [0.5, 0.4, 0.3, 0.2], 16) == 0.2  # a falling "score"
    assert dse.extrapolate([1, 2, 3], [0.3, 0.3, 0.3], 16) == 0.3  # flat


def test_curve_features_and_model_learn_the_final_ordering():
    rng = np.random.default_rng(0)
    rows, finals = [], []
    for _ in range(80):
        a, c = rng.random() * 0.5 + 0.2, rng.random() * 0.5 + 0.4
        ep = np.arange(1, 17)
        val = c - a * ep**-0.9 + 0.01 * rng.normal(size=16)
        loss = 2 - val
        rows.append(dse.curve_features(val[3], loss[:4], np.log10(1000), 16))
        finals.append(val[-1])
    X, y = np.array(rows), np.array(finals)
    assert X.shape[1] == len(dse.curve_features(0.2, [1.0, 0.9], 3.0))
    m = dse.CurveModel().fit(X[:60], y[:60])
    assert dse.spearman(m.predict(X[60:]), y[60:]) > 0.7
    with pytest.raises(ValueError, match="at least 3"):
        dse.CurveModel().fit(X[:2], y[:2])


def test_curve_features_of_a_one_epoch_run_do_not_crash():
    f = dse.curve_features(0.3, [1.2], 3.0, 10)
    assert f[1] == 1.2 and f[3] == 0.0 and f[4] == 1.2  # nothing to extrapolate: the last loss


# ----------------------------------------------------------------------- quality-diversity


def test_cells_by_family_size_and_cost():
    a = cfg(
        S(N("conv_bn_act"), N("basic_block")), family="zoo_basic_block", params=2_000, flops=1e5
    )
    b = cfg(S(N("transformer_block")), family="zoo_t", params=900_000, flops=1e8)
    ca, cb = dse.cell_of(a), dse.cell_of(b)
    assert ca[0] == "local_conv" and cb[0] == "global_attention" and ca != cb and len(ca) == 3
    assert dse.cell_of(a) == ca
    assert dse.cell_of(cfg(S(N("glu", out=4))))[0] == "other"
    assert dse.cell_of(cfg(None, family="cnn1d", params=None))[0] == "cnn1d"


def test_archive_keeps_the_best_per_cell_and_selection_does_not_collapse():
    arc = dse.Archive()
    conv = lambda **kw: cfg(S(N("basic_block")), family="fam_a", params=1000, **kw)
    big = [conv(lr=1e-3 * (1 + i)) for i in range(20)]
    for i, c in enumerate(big):
        arc.add(c, 0.9 - 0.001 * i)  # 20 candidates of one cell, all very good
    arc.add(cfg(S(N("transformer_block")), family="fam_b", params=1000), 0.5)
    arc.add(cfg(S(N("window_attn")), family="fam_c", params=10**6), 0.4)
    assert len(arc.cells) == 3  # one elite per cell
    top3 = [x[0]["family"] for x in arc.select(3, np.random.default_rng(0))]
    assert set(top3) == {"fam_a", "fam_b", "fam_c"}  # the plain top-3 would be fam_a x3
    assert len(arc.select(10, np.random.default_rng(0))) == 3  # at most one per cell
    better = conv()
    arc.add(better, 0.99)
    assert arc.cells[dse.cell_of(better)][0] is better
    assert arc.coverage(big + [better]) == pytest.approx(1.0)
    far = cfg(S(N("basic_block")), family="x", params=10**8)
    assert arc.coverage([far]) == 0.0  # an empty cell
    assert arc.coverage([far, better]) == 0.5
    assert arc.coverage([]) == 0.0
    assert dse.Archive().select(3, np.random.default_rng(0)) == []


# ---------------------------------------------------------------------------- coverage


def test_coverage_report_counts_kinds_tags_and_ops():
    fake_ops = {
        "a": type("O", (), {"kin": ("vec",), "tags": {"block"}})(),
        "b": type("O", (), {"kin": ("vec", "map"), "tags": {"attn"}})(),
        "c": type("O", (), {"kin": ("map",), "tags": {"block", "norm"}})(),
    }
    cands = [cfg(S(N("a"), N("a"))), cfg(S(N("b"))), cfg(None, family="cnn1d")]
    rep = dse.coverage(cands, "vec", fake_ops)
    assert rep["ops"] == {"registered": 2, "sampled": 2, "share": 1.0, "missing": []}
    assert rep["tags"]["sampled"] == 2 and rep["tags"]["registered"] == 2
    assert rep["kinds"] == {"registered": 2, "sampled": 2, "share": 1.0}
    assert rep["by_tag"] == {
        "attn": {"registered": 1, "sampled": 1},
        "block": {"registered": 1, "sampled": 1},
    }
    assert rep["by_kind"] == {
        "map": {"registered": 1, "sampled": 1},
        "vec": {"registered": 2, "sampled": 2},
    }
    rep2 = dse.coverage([cfg(S(N("a")))], "vec", fake_ops)
    assert rep2["ops"]["missing"] == ["b"] and rep2["ops"]["share"] == 0.5
    # a tag or a kind no candidate touched is a cell with 0 sampled: an empty region of the map
    assert rep2["by_tag"]["attn"] == {"registered": 1, "sampled": 0}
    assert rep2["by_kind"]["map"] == {"registered": 1, "sampled": 0}
    assert dse.coverage([], "vec", {})["ops"]["share"] == 0.0
    assert dse.coverage([], "vec", {})["by_tag"] == {} == dse.coverage([], None)["by_kind"]


# ----------------------------------------------------------------- store, leakage, report


def _obs(name, n, rng, fid=4):
    out = []
    for i in range(n):
        spec = S(N(str(rng.choice(list("xyz")))), N("good") if i % 2 else N("w"))
        out.append(dse.Obs(cfg(spec), name, fid, 0.8 * (i % 2) + 0.1 * rng.random()))
    return out


def test_store_records_round_trip_and_drop_test_scores():
    c = cfg(S(N("a")), family="fam", params=10, lr=1e-3, wd=1e-4, batch=32, test=0.99, tr="x")
    rec = dse.make_observations([(c, 0.5)], 4)
    assert rec == [{"cfg": {"spec": S(N("a")), "family": "fam", "params": 10, "lr": 1e-3,
                            "wd": 1e-4, "batch": 32}, "fidelity": 4, "val": 0.5}]  # fmt: skip
    with_loss = dse.make_observations([(c, 0.5), (c, float("nan"))], 4, {id(c): [1.0, 0.5]})
    assert len(with_loss) == 1 and with_loss[0]["loss"] == [1.0, 0.5]
    back = dse.observations_from_records([{"name": "d", "dse": with_loss}])
    assert back[0].loss == (1.0, 0.5)
    got = dse.observations_from_records(
        [{"name": "d1", "dse": rec}, {"name": "d2"}, {"name": "d3", "dse": rec}], exclude="d3"
    )
    assert [o.dataset for o in got] == ["d1"] and got[0].score == 0.5
    assert not hasattr(got[0], "test")


def test_the_target_dataset_never_reaches_the_store_model():
    rng = np.random.default_rng(0)
    obs = _obs("a", 20, rng) + _obs("b", 20, rng) + _obs("target", 20, rng)
    g = dse.Guide(store=obs, dataset="target", seed=0, members=2, layers=2, width=8, epochs=20)
    assert {o.dataset for o in g.store} == {"a", "b"}


def test_a_candidate_is_never_predicted_from_its_own_score():
    rng = np.random.default_rng(0)
    store = _obs("a", 30, rng) + _obs("b", 30, rng)
    pool = [o.cfg for o in _obs("t", 6, rng)]
    kw = {"store": store, "dataset": "t", "seed": 3, "members": 2, "layers": 2, "width": 8,
          "epochs": 30}  # fmt: skip
    g = dse.Guide(**kw)
    g.observe(pool[0], 4, 0.9)
    with pytest.raises(dse.LeakError, match="own"):
        g.predict(pool, 4)  # pool[0] already has its score at this fidelity
    mean, _ = g.predict(pool[1:], 4)  # the others: fine
    assert mean.shape == (5,)
    assert not g.ready(8)  # the score at 4 epochs is no data at 8 epochs
    # same data and seed: same numbers (the prediction is a function of the other candidates only)
    g2 = dse.Guide(**kw)
    g2.observe(pool[0], 4, 0.9)
    assert np.allclose(mean, g2.predict(pool[1:], 4)[0])


def test_observations_carry_no_test_score():
    assert {f.name for f in __import__("dataclasses").fields(dse.Obs)} == {
        "cfg", "dataset", "fidelity", "score", "loss"}  # fmt: skip


def test_guide_without_enough_data_says_it_falls_back():
    g = dse.Guide(store=[], dataset="t", seed=0)
    assert not g.ready(4)
    assert g.order([cfg(S(N("a")))], 4, np.random.default_rng(0)) is None
    assert "fallback" in g.report.notes[0]
    assert g.report.notes[0].startswith("predictor")
    for i in range(dse.MIN_OBSERVATIONS):
        g.observe(cfg(S(N(f"o{i}"))), 4, i / 10)
    assert g.ready(4) and not g.ready(8)


def test_guide_orders_a_pool_best_first_and_logs_proposals_and_measurements():
    rng = np.random.default_rng(0)
    store = _obs("a", 40, rng) + _obs("b", 40, rng)
    pool = [o.cfg for o in _obs("t", 10, rng)]
    g = dse.Guide(store=store, dataset="t", seed=1, members=3, layers=2, width=8, epochs=60)
    order = g.order(pool, 4, np.random.default_rng(0))
    assert sorted(order) == list(range(10))
    again = dse.Guide(store=store, dataset="t", seed=1, members=3, layers=2, width=8, epochs=60)
    assert list(again.order(pool, 4, np.random.default_rng(0))) == list(order)  # same seed
    for i in order[:3]:
        g.observe(pool[i], 4, 0.5)
    g.report.spent(4, 12)
    rep = g.report.to_json()
    assert len(rep["proposals"]) == 10 and rep["measured"] == 3
    few = dse.Guide(store=store, dataset="t", seed=1, members=3, layers=2, width=8, epochs=60)
    few.order(pool, 4, np.random.default_rng(0), take=4)
    assert len(few.report.proposals) == 4  # only what the search is told to train first
    assert rep["budget_per_fidelity"] == {"4": 12}
    assert set(rep["proposals"][0]) >= {"candidate", "fidelity", "predicted", "std", "measured"}
    assert rep["mae"] is not None and rep["spearman"] is not None


def test_report_with_no_predictions_has_no_error_figures():
    r = dse.SearchReport()
    r.spent(4, 8)
    r.spent(4, 4)
    j = r.to_json()
    assert j["mae"] is None and j["spearman"] is None and j["proposals"] == []
    assert j["budget_per_fidelity"] == {"4": 12} and j["flags"] == []
    r.flags = ["predictor"]
    assert r.to_json()["flags"] == ["predictor"]


def test_spearman_helper():
    assert dse.spearman([1, 2, 3], [10, 20, 30]) == pytest.approx(1.0)
    assert dse.spearman([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert dse.spearman([1, 1, 1], [1, 2, 3]) == 0.0
    assert dse.spearman([1], [1]) == 0.0


# ------------------------------------------------------------------- the remaining branches


def test_bohb_model_needs_dim_plus_one_points_in_each_half():
    rng = np.random.default_rng(0)
    X = rng.random((4, 3))  # exactly dim + 1 rows: the good half takes them all, no bad point left
    assert dse.BohbModel.fit(X, X[:, 0], "ccc") is None


def test_extrapolation_survives_a_failed_fit():
    assert dse.extrapolate([1, 2, 3], [0.1, float("nan"), 0.3], 16) == 0.3


def test_archive_selection_runs_a_family_dry_before_the_others():
    arc = dse.Archive()
    arc.add(cfg(S(N("basic_block")), params=1000), 0.9)
    arc.add(cfg(S(N("basic_block")), params=10**5), 0.8)
    arc.add(cfg(S(N("basic_block")), params=10**7), 0.7)
    arc.add(cfg(S(N("transformer_block")), params=1000), 0.6)
    got = [round(s, 1) for _, s in arc.select(4, np.random.default_rng(0))]
    assert sorted(got) == [0.6, 0.7, 0.8, 0.9] and len(got) == 4


def test_curve_pairs_need_a_loss_curve_a_higher_fidelity_and_three_runs():
    def o(ds, i, fid, score, loss=()):
        return dse.Obs(cfg(S(N(f"o{i}")), params=1000 + i), ds, fid, score, loss)

    store = []
    for i in range(5):  # dataset a: a 4-epoch run with a curve, then 12 epochs
        store += [o("a", i, 4, 0.1 * i, (1.0, 0.9, 0.8, 0.7)), o("a", i, 12, 0.1 * i + 0.1)]
    store += [o("b", 0, 4, 0.5, (1.0,) * 4), o("b", 0, 12, 0.6)]  # dataset b: one run only
    store += [o("c", i, 4, 0.5) for i in range(3)]  # dataset c: no loss curves, no later fidelity
    g = dse.Guide(store, "t")
    X, y, horizon = g.curve_pairs(4)
    assert X.shape[0] == 5 and len(y) == 5 and horizon == 12  # only dataset a counts
    assert dse.Guide([], "t").curve_pairs(4)[0] is None
    assert g.curve_model(4) is None and "lc:" in g.report.notes[0]  # 5 pairs < 10
    more = store + [o("d", i, 4, 0.1 * i, (1.0, 0.9, 0.8, 0.7)) for i in range(6)] \
        + [o("d", i, 12, 0.1 * i + 0.1) for i in range(6)]  # fmt: skip
    model, h = dse.Guide(more, "t").curve_model(4)
    assert h == 12 and model.predict(np.zeros((1, 6))).shape == (1,)


def test_a_candidate_without_a_spec_has_a_stable_key():
    a = cfg(None, family="cnn1d", params=5)
    assert dse._key(a) == dse._key(dict(a)) and dse._key(a) != dse._key(cfg(None, family="cnn2d"))


def test_the_model_is_fitted_once_per_data_state():
    rng = np.random.default_rng(0)
    g = dse.Guide(_obs("a", 30, rng), "t", seed=0, members=2, layers=2, width=8, epochs=10)
    pool = [o.cfg for o in _obs("t", 4, rng)]
    first, _ = g.predict(pool, 4)
    again, _ = g.predict(pool, 4)
    assert len(g._models) == 1 and np.allclose(first, again)
    g.observe(cfg(S(N("zz"))), 4, 0.5)  # new data: a new model
    g.predict(pool, 4)
    assert len(g._models) == 2


def test_guidance_counts_what_a_model_proposed_and_what_the_fallback_did():
    rng = np.random.default_rng(0)
    X, loss = rng.random((40, 3)), rng.random(40)
    model = dse.BohbModel.fit(X, loss, "ccc")
    picks: list = []
    out = dse.bohb_order(model, rng.random((12, 3)), np.random.default_rng(1), 0.0, picks)
    assert len(out) == 12 and picks == [True] * 12
    picks = []
    dse.bohb_order(model, rng.random((12, 3)), np.random.default_rng(1), 1.0, picks)
    assert picks == [False] * 12
    rep = dse.SearchReport()
    rep.guided("bohb", 8, 0, 20, 36)
    rep.guided("bohb", 4, 3, 30, 36)
    assert rep.to_json()["guidance"]["bohb"] == {"slots": 12, "guided": 3, "have": 30, "need": 36}
