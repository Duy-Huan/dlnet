"""Regression tests: each one pins a behaviour found in the audit (see skills/audit-and-regression).

Every test below failed on the code before the audit fixes, or locks a rule that must not drift
(acceptance verdict, split leakage, deterministic splits, numeric golden values).
"""

from __future__ import annotations

import json
import time

import pytest

pytestmark = pytest.mark.regression

torch = pytest.importorskip("torch")
pytest.importorskip("sklearn")
pytest.importorskip("pandas")
pytest.importorskip("scipy")

import numpy as np

from dlnet import cli, core, export, hparams, hsi_data, plugins, search
from dlnet.zoo.families import tabular_model as build_model
from dlnet.zoo.ops_vec import TTLinear


# ----------------------------------------------------------------------------- helpers
def _cfg(**kw):
    c = {
        "family": "mlp",
        "width": 16,
        "depth": 2,
        "dropout": 0.0,
        "lr": 1e-2,
        "wd": 1e-4,
        "batch": 32,
    }
    c.update(kw)
    c["params"] = sum(p.numel() for p in build_model(c, 4, 2).parameters())
    return c


def _tab_xy(n=160, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4)).astype("float32")
    return X, (X[:, 0] > 0).astype(int)


def _tab_data(n=160, seed=0):
    return core.prepare(*_tab_xy(n, seed), "classification", seed=0)


# ============================================================ search: budget / fairness
def test_search_with_expired_deadline_still_returns_a_result():
    """Was: IndexError (alive[0] of an empty list) when the budget ran out before rung 1."""
    res = search.run_search(
        _tab_data(), [_cfg(), _cfg(width=32)], time.time() - 1, 1, build_model,
        rungs=(1, 2), seeds=1, log=lambda *_: None,
    )  # fmt: skip
    assert len(res) >= 1


def test_search_does_not_compare_candidates_with_different_epochs(monkeypatch):
    """Was: when the budget expired mid-rung, candidates left behind kept a stale val from an
    earlier rung and were ranked against candidates trained longer."""
    tick = {"t": 0.0}

    def fake_time():
        tick["t"] += 1.0
        return tick["t"]

    monkeypatch.setattr(search.clock, "now", fake_time)
    cands = [_cfg(width=w) for w in (8, 16, 24, 32)]
    res = search.run_search(
        _tab_data(), cands, 7.5, 2, build_model, rungs=(1, 2, 3), eta=1, seeds=1,
        log=lambda *_: None,
    )  # fmt: skip
    assert len({r["epochs"] for r in res}) == 1, [r["epochs"] for r in res]


def test_search_is_deterministic_for_a_fixed_seed():
    def go():
        res = search.run_search(
            _tab_data(), [_cfg()], time.time() + 60, 1, build_model,
            rungs=(2,), seeds=1, log=lambda *_: None,
        )  # fmt: skip
        return res[0]["val_mean"], res[0]["test"]["accuracy"]

    assert go() == go()


def test_select_topk_prefers_family_diversity_and_assigns_roles():
    def r(fam, val, params, std=0.01, n=3):
        return {
            "cfg": {"family": fam, "params": params},
            "val_mean": val,
            "val_std": std,
            "n_seeds": n,
        }

    results = [r("a", 0.9, 100), r("a", 0.89, 50), r("b", 0.8, 30, 0.001), r("c", 0.7, 10)]
    chosen = search.select_topk(results, 3)
    assert [c["cfg"]["family"] for c in chosen] == ["a", "b", "c"]  # a2 loses to b and c
    assert chosen[0]["roles"] == ["top1"]
    assert "best-small" in chosen[2]["roles"] and "most-stable" in chosen[1]["roles"]


def test_roles_are_not_given_without_evidence():
    """Was (audit S5, S4): best-small went to a model LARGER than top1 (171k vs 72k params), and
    most-stable was picked from std 0.0 of single runs."""

    def r(fam, val, params, n=1):
        return {
            "cfg": {"family": fam, "params": params},
            "val_mean": val,
            "val_std": 0.0,
            "n_seeds": n,
        }

    chosen = search.select_topk([r("a", 0.9, 72_000), r("b", 0.8, 171_000), r("c", 0.7, 90_000)], 3)
    assert all(role not in c["roles"] for c in chosen for role in ("best-small", "most-stable"))


# ================================================================== verdict (frozen rule)
def _top(val, val_std, test_score):
    return {"val_mean": val, "val_std": val_std, "test": {"score": test_score}}


def _ref(name, va, te):
    return {"name": name, "va": {"score": va}, "te": {"score": te}}


@pytest.mark.parametrize(
    ("top", "refs", "n_val", "expected"),
    [
        # clear win on val and on test against every reference
        (_top(0.95, 0.005, 0.94), [_ref("rf", 0.85, 0.84), _ref("svm", 0.80, 0.82)], 500, True),
        # wins on val by less than the noise floor -> no win
        (_top(0.851, 0.005, 0.90), [_ref("rf", 0.85, 0.84)], 500, False),
        # wins on val but loses on test to a NON-validation-winner reference -> no win
        (_top(0.95, 0.005, 0.83), [_ref("rf", 0.85, 0.80), _ref("svm", 0.80, 0.84)], 500, False),
        # tiny validation set: binomial noise floor blocks a 3-point margin
        (_top(0.90, 0.001, 0.95), [_ref("rf", 0.87, 0.80)], 30, False),
    ],
)
def test_verdict_rule(top, refs, n_val, expected):
    refs = sorted(refs, key=lambda r: -r["va"]["score"])
    assert export.verdict(top, refs, n_val, "classification")["beats_reference"] is expected


# ================================================================ export: safety / layout
def _export_minimal(out):
    data = _tab_data()
    prof = {"n_features": 4}
    cands = [_cfg()]
    res = search.run_search(
        data, cands, time.time() + 60, 1, build_model, rungs=(1,), seeds=1, log=lambda *_: None
    )
    chosen = search.select_topk(res, 1)
    ref = [
        {
            "name": "m",
            "seconds": 0,
            "va": {"score": 0.5},
            "te": {"score": 0.5, "accuracy": 0.5, "balanced_accuracy": 0.5},
        }
    ]
    plugin = plugins.get_plugin("tabular")
    export.export(out, plugin, data, prof, chosen, ref, seed=0)


def test_export_refuses_to_wipe_a_foreign_directory(tmp_path):
    """Was: shutil.rmtree(out) -> `--out ~/work` deleted everything in it."""
    out = tmp_path / "work"
    out.mkdir()
    precious = out / "precious.txt"
    precious.write_text("keep me")
    with pytest.raises(SystemExit):
        _export_minimal(out)
    assert precious.read_text() == "keep me"


def test_export_overwrites_only_its_own_previous_output(tmp_path):
    out = tmp_path / "o"
    _export_minimal(out)
    (out / "notes.txt").write_text("user file")  # not produced by DLNet
    _export_minimal(out)  # second run replaces DLNet output
    assert (out / "notes.txt").exists()
    assert json.loads((out / "leaderboard.json").read_text())["top_k"]


def test_exported_package_is_self_contained(tmp_path):
    out = tmp_path / "o"
    _export_minimal(out)
    pkg = next(out.glob("top1_*"))
    for f in ("model.py", "core.py", "train.py", "config.yaml", "report.md", "tests/test_model.py"):
        assert (pkg / f).exists(), f
    for f in pkg.glob("*.py"):
        assert "from dlnet" not in f.read_text() and "import dlnet" not in f.read_text(), f


# ================================================================ tabular data handling
def test_split_is_deterministic_and_stratified():
    y = np.array([0] * 50 + [1] * 30)
    a = core.stratified_split(y, "classification", seed=3)
    b = core.stratified_split(y, "classification", seed=3)
    assert all((x == z).all() for x, z in zip(a, b, strict=True))
    tr, va, te = a
    assert (len(tr), len(va), len(te)) == (48, 16, 16)
    assert len(set(tr) | set(va) | set(te)) == 80 and not (set(tr) & set(te))
    for part in a:  # every class in every split
        assert set(y[part]) == {0, 1}


def test_prepare_raises_clear_error_when_a_split_would_be_empty():
    """Was: evaluate() crashed with torch.cat([]) on an empty validation split."""
    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="too few"):
        core.prepare(rng.normal(size=(4, 3)), np.array([0, 1] * 2), "classification", seed=0)
    d = core.prepare(rng.normal(size=(8, 3)), np.array([0, 1] * 4), "classification", seed=0)
    assert min(len(d["ytr"]), len(d["yva"]), len(d["yte"])) >= 1  # small but usable


def test_missing_values_are_imputed_with_train_statistics_only(tmp_path):
    """Was: load_csv filled NaN with the median of ALL rows (test rows leaked into train)."""
    import pandas as pd

    rng = np.random.default_rng(1)
    df = pd.DataFrame({"a": rng.normal(size=120), "b": rng.normal(size=120)})
    df.loc[::7, "a"] = np.nan
    df["y"] = (rng.normal(size=120) > 0).astype(int)
    p = tmp_path / "m.csv"
    df.to_csv(p, index=False)
    X, y, _ = core.load_csv(str(p), "y")
    assert np.isnan(X).any(), "load_csv must not impute with global statistics"
    d = core.prepare(X, y, "classification", seed=0)
    assert not np.isnan(d["Xnp"]["tr"]).any() and not np.isnan(d["Xnp"]["te"]).any()


def test_rows_with_missing_target_are_dropped(tmp_path):
    import pandas as pd

    df = pd.DataFrame({"a": np.arange(10.0), "y": [0, 1] * 5})
    df.loc[3, "y"] = np.nan
    p = tmp_path / "n.csv"
    df.to_csv(p, index=False)
    X, y, _ = core.load_csv(str(p), "y")
    assert len(X) == len(y) == 9 and not np.isnan(y.astype(float)).any()


# ============================================================================ golden values
def test_compute_metrics_golden_values():
    m = core.compute_metrics(
        np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1]), "classification", "accuracy"
    )
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["balanced_accuracy"] == pytest.approx(0.75)
    assert m["kappa"] == pytest.approx(0.5)
    r = core.compute_metrics(
        np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 5.0]), "regression", "neg_rmse"
    )
    assert r["rmse"] == pytest.approx((4 / 3) ** 0.5) and r["score"] == pytest.approx(-r["rmse"])


def test_ttlinear_matches_its_defining_formula():
    """W[(i1,i2),(o1,o2)] = sum_r G1[i1,o1,r] G2[r,i2,o2]  (agent.md section 4)."""
    layer = TTLinear(12, 6, rank=3)
    W = torch.einsum("aor,rbp->abop", layer.g1, layer.g2).reshape(12, 6)  # (i1 i2) x (o1 o2)
    x = torch.randn(5, 12)
    assert torch.allclose(layer(x), x @ W + layer.bias, atol=1e-5)


def test_patchstore_matches_direct_slicing(cube_gt):
    cube, _ = cube_gt
    p = 5
    pad = torch.from_numpy(np.pad(cube, ((2, 2), (2, 2), (0, 0)), mode="reflect"))
    store = hsi_data.PatchStore(pad, np.array([0, 10, 47]), np.array([0, 20, 47]), p)
    got = store[torch.arange(3)]
    for i, (r, c) in enumerate([(0, 0), (10, 20), (47, 47)]):
        want = pad[r : r + p, c : c + p, :].permute(2, 0, 1)
        assert torch.equal(got[i], want)


def test_twonn_recovers_a_low_dimensional_manifold():
    from dlnet.profile import twonn_intrinsic_dim

    rng = np.random.default_rng(0)
    Z = rng.uniform(size=(1500, 2))
    X = Z @ rng.normal(size=(2, 12))  # a 2-D plane embedded in 12-D
    assert 1.6 < twonn_intrinsic_dim(X) < 2.5


# ==================================================================== HSI: round trip / guards
def test_hsi_data_config_rebuilds_the_identical_split(cube_gt):
    """train.py rebuilds data from config.yaml; it must equal the data used in the search."""
    from dlnet.plugins.hsi import HSIPlugin

    cube, gt = cube_gt
    for split in ("pixel", "block"):
        d = hsi_data.build(cube, gt, split=split, seed=2, patch=5, pca=12, block=8)
        cfg = json.loads(json.dumps(HSIPlugin().data_config(d)))  # via JSON, like config.yaml
        d2 = hsi_data.build(cube, gt, split=cfg["split"], seed=2, patch=cfg["patch"],
                            pca=cfg["pca"], frac=cfg["frac"], block=cfg["block"])  # fmt: skip
        for sp in ("tr", "va", "te"):
            assert np.array_equal(d["y_raw"][sp], d2["y_raw"][sp]), (split, sp)
            assert np.allclose(d["Xnp"][sp], d2["Xnp"][sp]), (split, sp)


def test_hsi_pca_stem_is_fit_on_train_pixels_only(cube_gt):
    cube, gt = cube_gt
    d = hsi_data.build(cube, gt, split="pixel", seed=0, patch=5, pca=8)
    tr = d["Xnp"]["tr"]
    assert np.allclose(tr.mean(0), 0, atol=1e-4) and np.allclose(tr.std(0), 1, atol=1e-3)


def test_hsi_block_split_with_empty_part_raises_clear_error(cube_gt):
    """Was: block larger than the image put everything in train; evaluate() then crashed."""
    cube, gt = cube_gt
    with pytest.raises(ValueError, match="empty"):
        hsi_data.build(cube, gt, split="block", seed=0, patch=5, pca=8, block=200)


# ================================================================================= CLI / router
@pytest.mark.parametrize(
    ("s", "sec"), [("90s", 90), ("5m", 300), ("2h", 7200), ("30", 30), ("1.5m", 90)]
)
def test_parse_budget(s, sec):
    assert cli.parse_budget(s) == sec


@pytest.mark.parametrize("bad", ["", "m5", "5x", "-1m"])
def test_parse_budget_rejects_garbage(bad):
    with pytest.raises(SystemExit):
        cli.parse_budget(bad)


def test_router_picks_plugin_by_extension(tmp_path):
    for name in ("a.csv", "a.mat", "a.unknown"):
        (tmp_path / name).write_text("x")
    assert plugins.route(str(tmp_path / "a.csv")).name == "tabular"
    assert plugins.route(str(tmp_path / "a.mat")).name == "hsi"
    with pytest.raises(SystemExit):
        plugins.route(str(tmp_path / "a.unknown"))
    with pytest.raises(SystemExit, match="file not found"):
        plugins.route(str(tmp_path / "missing.csv"))


def test_cli_without_candidates_fails_with_a_clear_message(tabular_csv, tmp_path):
    """Was: IndexError inside the search when no candidate was generated (--per-family 0)."""
    argv = ["design", "--data", str(tabular_csv), "--target", "y", "--per-family", "0", "--zoo", "0",
            "--out", str(tmp_path / "o")]  # fmt: skip
    with pytest.raises(SystemExit, match="candidate"):
        cli.main(argv)


# ============================================================ hyperparameter estimation
def test_noise_scale_estimator_matches_mccandlish_closed_form():
    """E|G_B|^2 = |G|^2 + S/B (arXiv:1812.06162 A.1); inverting it must give |G|^2, S and B_simple."""
    g2_true, s_true, bs, bb = 4.0, 100.0, 16, 256
    g2, s, b_simple = hparams.noise_scale_from_norms(
        g2_true + s_true / bs, bs, g2_true + s_true / bb, bb
    )
    assert g2 == pytest.approx(g2_true) and s == pytest.approx(s_true)
    assert b_simple == pytest.approx(25.0)
    # pure noise (|G|^2 <= 0) must not produce a bogus batch size
    assert hparams.noise_scale_from_norms(1.0, 16, 1.0 + 1e-9, 256)[2] is None


def test_normalized_weight_decay_scales_with_sqrt_batch():
    """AdamW appendix B.1: lambda = lambda_norm * sqrt(b / (B*T)); lambda_norm kept when b changes."""
    assert hparams.normalized_wd(0.01, 64, 256) == pytest.approx(0.02)
    assert hparams.normalized_wd(0.01, 64, 64) == pytest.approx(0.01)


def test_suggest_batch_is_power_of_two_and_clipped():
    assert hparams.suggest_batch(216.0, 5000, 64) == 128
    assert hparams.suggest_batch(5.0, 5000, 64) == hparams.MIN_BATCH
    assert hparams.suggest_batch(1e6, 100000, 64) == hparams.MAX_BATCH
    assert hparams.suggest_batch(300.0, 100, 64) == hparams.MIN_BATCH  # n_train // 4 caps it
    assert hparams.suggest_batch(None, 5000, 64) == 64  # no estimate: keep the searched batch


def test_lr_range_test_is_deterministic_and_inside_the_sweep():
    d = _tab_data(400)
    a = hparams.lr_range_test(build_model, _cfg(), d, 32, seed=0)
    b = hparams.lr_range_test(build_model, _cfg(), d, 32, seed=0)
    assert a == b
    assert 1e-6 <= a["lr"] < a["lr_base"] < a["lr_max"] <= 1.0
    # v0.21: proposal = lr_max / 10 (lr_max / 2 was 10-20x the searched LR, audit A5)
    assert a["lr_max"] == pytest.approx(10 * a["lr"]) and a["lr_max"] == pytest.approx(
        4 * a["lr_base"]
    )


def test_gradient_noise_scale_on_trained_model_is_finite():
    d = _tab_data(400)
    tr = core.Trainer(build_model(_cfg(), 4, 2), d, lr=1e-2, wd=1e-4, batch=32)
    tr.fit(3)
    g = hparams.gradient_noise_scale(tr.model, d, n_meas=8)
    assert g["grad_sq"] > 0 and g["trace_sigma"] > 0 and np.isfinite(g["b_simple"])
    assert hparams.gradient_noise_scale(tr.model, _tab_data(20), b_big=256) is None  # too few rows


def test_refine_keeps_searched_setting_unless_clearly_better(monkeypatch):
    """The estimate is a proposal: adoption needs a margin larger than the seed std."""
    d = _tab_data(300)
    cands = [_cfg(), _cfg(width=32)]
    res = search.run_search(d, cands, time.time() + 60, 1, build_model, rungs=(1, 2), seeds=2,
                            log=lambda *_: None)  # fmt: skip
    searched = {id(r): dict(r["cfg"]) for r in res}
    # estimate says: much worse proposal (val 0.0) -> must be rejected
    monkeypatch.setattr(
        search, "eval_runs", lambda *a, **k: ([0.0, 0.0], [{"score": 0.0}] * 2, 0.0, 1)
    )
    out = hparams.refine(res, d, build_model, time.time() + 60, log=lambda *_: None)
    for r in out:
        assert r["hparams"]["adopted"] == "searched"
        assert r["cfg"] == searched[id(r)]
        assert set(r["hparams"]["searched"]) == {"lr", "batch", "wd"}


def test_refine_adopts_a_clearly_better_proposal(monkeypatch):
    d = _tab_data(300)
    res = search.run_search(d, [_cfg()], time.time() + 60, 1, build_model, rungs=(1, 2), seeds=2,
                            log=lambda *_: None)  # fmt: skip
    monkeypatch.setattr(
        hparams, "estimate",
        lambda *a, **k: {"lr": 5e-3, "batch": 64, "wd": 2e-4, "gradient_noise_scale": None},
    )  # fmt: skip
    monkeypatch.setattr(
        search,
        "eval_runs",
        lambda *a, **k: ([2.0, 2.0], [{"score": 2.0, "accuracy": 2.0}] * 2, 0.0, 1),
    )
    out = hparams.refine(res, d, build_model, time.time() + 60, log=lambda *_: None)
    r = out[0]
    assert r["hparams"]["adopted"] == "estimated"
    assert (r["cfg"]["lr"], r["cfg"]["batch"], r["cfg"]["wd"]) == (5e-3, 64, 2e-4)
    assert r["val_mean"] == 2.0  # numbers of the adopted setting replace the searched ones


def test_exported_outputs_carry_hyperparameters(tmp_path):
    """Every Top-K entry lists lr, weight decay, batch size, epochs, schedule and where they came from."""
    d = _tab_data(200)
    plugin = plugins.get_plugin("tabular")
    res = search.run_search(d, [_cfg()], time.time() + 60, 1, build_model, rungs=(1, 2), seeds=1,
                            log=lambda *_: None)  # fmt: skip
    res = hparams.refine(res, d, build_model, time.time() + 60, log=lambda *_: None)
    chosen = search.select_topk(search.assign_groups(res), 1)
    ref = [
        {
            "name": "r",
            "va": {"score": 0.5},
            "te": {"score": 0.5, "accuracy": 0.5, "balanced_accuracy": 0.5},
        }
    ]
    export.export(tmp_path / "o", plugin, d, {"task": "classification"}, chosen, ref, 0)
    row = json.loads((tmp_path / "o" / "leaderboard.json").read_text())["top_k"][0]
    hp = row["hyperparameters"]
    assert {"optimizer", "lr", "weight_decay", "batch_size", "epochs", "lr_schedule"} <= set(hp)
    assert hp["source"]["adopted"] in ("searched", "estimated")
    cfg = json.loads(next((tmp_path / "o").glob("top1_*")).joinpath("config.yaml").read_text())
    assert cfg["hyperparameters"]["lr"] == cfg["arch"]["lr"]  # train.py reads arch; must agree
    assert "lr" in (tmp_path / "o" / "leaderboard.md").read_text()


def test_seed_controls_weight_initialisation():
    """Was: models were built before torch.manual_seed, so the same seed gave different weights."""
    d = _tab_data()
    a = search._new_trainer(_cfg(), d, 3, build_model).model
    torch.manual_seed(999)  # disturb the global RNG between the two builds
    b = search._new_trainer(_cfg(), d, 3, build_model).model
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters(), strict=True))


# ---------------------------------------------------------------- repeated-split ranking (M3)


def test_finalists_are_ranked_on_several_splits():
    """agent.md 9.7: seed std misses split noise, so stage 2 must really use the other splits."""
    X, y = _tab_xy(300)
    folds = [core.prepare(X, y, "classification", seed=s) for s in range(3)]
    assert not np.array_equal(folds[0]["Xnp"]["va"], folds[1]["Xnp"]["va"])
    used = []

    def build(cfg, i, o):
        return build_model(cfg, i, o)

    orig = search._new_trainer

    def spy(cfg, data, seed, build_fn):
        used.append((seed, next(i for i, f in enumerate(folds) if f is data)))
        return orig(cfg, data, seed, build_fn)

    search._new_trainer = spy
    try:
        res = search.run_search(folds[0], [_cfg()], time.time() + 60, 1, build, rungs=(1, 2),
                                seeds=2, log=lambda *_: None, folds=folds)  # fmt: skip
    finally:
        search._new_trainer = orig
    assert used == [(0, 0), (1, 1), (2, 2)]  # run i = seed i on split i; run 0 reuses stage 1
    r = res[0]
    assert r["n_splits"] == 3 and r["n_seeds"] == 3 and r["test_std"] >= 0


def test_mean_reference_averages_over_splits():
    a = [{"name": "m", "seconds": 1.0, "va": {"score": 0.8}, "te": {"score": 0.6}}]
    b = [{"name": "m", "seconds": 1.0, "va": {"score": 0.6}, "te": {"score": 0.8}}]
    out = export.mean_reference([a, b])
    assert out[0]["va"]["score"] == pytest.approx(0.7) and out[0]["n_splits"] == 2
    assert export.mean_reference([a]) is a


def test_cli_block_split_uses_three_splits_by_default(tmp_path, hsi_npz):
    out = tmp_path / "o"
    argv = ["design", "--data", str(hsi_npz), "--split", "block", "--block-size", "8", "--patch",
            "3", "--pca", "8", "--frac", "0.4,0.2,0.4", "--budget", "40s", "--topk", "1",
            "--per-family", "1", "--zoo", "0", "--evolve", "0", "--out", str(out)]  # fmt: skip
    assert cli.main(argv) == 0
    board = json.loads((out / "leaderboard.json").read_text())
    assert board["top_k"][0]["n_splits"] >= 2
    assert "split-to-split" in (out / "leaderboard.md").read_text()


def test_hyperband_with_expired_deadline_still_returns_one_result():
    """Was: ValueError (max of an empty list) when the budget was spent before Hyperband started."""
    res = search.run_hyperband(
        _tab_data(), [_cfg(), _cfg(width=32)], time.time() - 1, 1, build_model,
        R=4, unit=1, seeds=1, log=lambda *_: None,
    )  # fmt: skip
    assert len(res) == 1 and res[0]["epochs"] == 1


def test_hyperband_finalists_all_reached_the_full_resource():
    cands = [_cfg(width=w) for w in (8, 12, 16, 20, 24, 28, 32, 36, 40)]
    trace = {}
    res = search.run_hyperband(
        _tab_data(), cands, time.time() + 120, 2, build_model, R=9, unit=1, seeds=1,
        log=lambda *_: None, trace=trace,
    )  # fmt: skip
    assert res and {r["epochs"] for r in res} == {9}
    assert (
        trace["rung1_epochs"] == 1 and len(trace["rung1"]) == 9
    )  # bracket s=2 starts 9 at 1 epoch


def test_image_tensors_are_contiguous():
    """Was: (N, H, W, 3) images became channels-last strided tensors (transposed view kept by fancy
    indexing); torch 2.15 crashed with "double free or corruption" in multi-threaded conv backward."""
    from dlnet import array_data

    rng = np.random.default_rng(0)
    X = rng.normal(size=(30, 8, 8, 3)).astype("float32")
    d = array_data.build(X, np.repeat([0, 1, 2], 10), "image", "classification", 0)
    assert all(d["X" + k].is_contiguous() for k in ("tr", "va", "te"))
    s = array_data.build_segmentation(X, rng.integers(0, 2, (30, 8, 8)), 0)
    assert all(s["X" + k].is_contiguous() for k in ("tr", "va", "te"))


def test_work_budget_is_reproducible_and_bounded(tmp_path):
    """Was: every budget was wall-clock seconds, so the same command gave a different leaderboard
    on a slower machine (and quality-asserting tests failed under coverage or a busy CI runner)."""
    import json

    from dlnet import cli, clock

    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 6)).astype("float32")
    p = tmp_path / "t.npz"
    np.savez(p, X=X.reshape(120, 6, 1), y=(X[:, 0] > 0).astype(int))

    def go(out):
        argv = ["design", "--data", str(p), "--budget", "60ep", "--topk", "2", "--per-family", "1",
                "--zoo", "2", "--evolve", "1", "--evolve-pop", "2", "--out", str(out), "--no-cache",
                "--no-builtin-meta"]  # fmt: skip
        assert cli.main(argv) == 0
        b = json.loads((out / "leaderboard.json").read_text())
        return [(r["name"], r["val_mean"]) for r in b["top_k"]], clock.now()

    a, spent_a = go(tmp_path / "a")
    b, spent_b = go(tmp_path / "b")
    assert a == b and spent_a == spent_b
    assert spent_a <= 60  # no run is started that would end after the budget (v0.18)
    assert cli.parse_budget_mode("400ep") == (400.0, "work")
    assert cli.parse_budget_mode("2m") == (120.0, "time")
    clock.start("time")


def test_profile_of_constant_or_duplicated_data_has_no_warnings_and_valid_bounds():
    """Was: RuntimeWarnings (0/0) and pca_dims_for_95pct_energy > n_features on constant data
    (seen with id-only recommender inputs)."""
    import warnings

    from dlnet import profile

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = profile.profile({"Xnp": {"tr": np.zeros((40, 3))}, "task": "classification",
                             "classes": [0, 1], "primary": "accuracy"})  # fmt: skip
        assert np.isnan(profile.twonn_intrinsic_dim(np.ones((30, 2))))
    assert p["pca_dims_for_95pct_energy"] <= 3 and p["scaling_exponent_hat"] is None


def test_recurrent_scans_backward_has_no_per_step_index_nodes():
    """FAHM / MambaHSI / Gated DeltaNet trained 40x slower than they ran: `dA[:, :, i]` in the scan
    loop makes autograd allocate a zero tensor as large as dA for every step (O(L^2) traffic; FAHM
    step 13.8 s -> 2.1 s with unbind). The graph must hold one UnbindBackward, no SelectBackward."""
    torch = pytest.importorskip("torch")
    from dlnet.zoo import ops_seq2
    from dlnet.zoo.ops_seq import selective_scan

    def names(t):
        seen, todo, out = set(), [t.grad_fn], set()
        while todo:
            f = todo.pop()
            if f is None or f in seen:
                continue
            seen.add(f)
            out.add(type(f).__name__)
            todo.extend(g for g, _ in f.next_functions)
        return out

    b, d, n, L = 2, 3, 4, 7
    u, delta = torch.randn(b, d, L, requires_grad=True), torch.rand(b, d, L)
    y = selective_scan(
        u, delta, -torch.rand(d, n), torch.randn(b, n, L), torch.randn(b, n, L), torch.randn(d)
    )
    q = torch.randn(1, 2, L, 4, requires_grad=True)
    o = ops_seq2.recurrent_gated_delta_rule(q, torch.randn(1, 2, L, 4), torch.randn(1, 2, L, 3),
                                            torch.rand(1, 2, L), -torch.rand(1, 2, L))  # fmt: skip
    for out in (y, o):
        assert "SelectBackward0" not in names(out.sum())
        assert "UnbindBackward0" in names(out.sum())


def test_exported_graph_does_not_carry_the_data_set(tmp_path):
    """QA v1.0 (examples/cifar10): model.pt2 of a 73k-parameter model was 74 MB, because the example
    input was a slice of the whole data tensor and torch.export.save wrote its entire storage."""
    torch = pytest.importorskip("torch")
    from dlnet import inference

    data = torch.randn(4000, 3, 16, 16)  # 12 MB
    model = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(768, 2))
    path = inference.export(model, data[:2], tmp_path / "m.pt2")
    assert path.stat().st_size < 200_000
    torch.testing.assert_close(torch.export.load(str(path)).module()(data[:2]), model(data[:2]))


def test_many_integer_classes_of_an_image_file_are_classes_not_a_regression():
    """QA v1.0 (examples/oxford_pets_breeds): 37 breeds coded 0..36 were fitted as a regression
    (more than 20 distinct integers), and nothing said so."""
    from dlnet import core

    y = np.repeat(np.arange(37), 5)
    assert core.detect_task(y) == "regression"  # a table column: unchanged, but now with a note
    assert "--task classification" in core.task_note(y, "regression")
    assert core.detect_task(y, labels=True) == "classification"
    assert core.detect_task(y + 1, labels=True) == "classification"  # codes 1..K
    assert core.detect_task(y.astype(float), labels=True) == "regression"  # float targets: values
    assert core.detect_task(np.arange(200), labels=True) == "regression"  # every value once
    assert core.detect_task(np.repeat(np.arange(0, 90, 3), 4), labels=True) == "regression"  # gaps
    assert core.task_note(np.repeat(np.arange(5), 9), "classification") is None
    assert core.task_note(np.linspace(0, 1, 50), "regression") is None


# ---- security audit (v2.4): file API of the MCP server -------------------------------------------


def test_a_client_cannot_plant_code_in_runs_or_read_the_server_token(tmp_path):
    """Audit v2.4: dlnet_write_file / PUT /files could write runs/<run>/<pkg>/train.py, which
    dlnet_train then ran as the server user; jobs/dashboard.json (the MCP token) was readable."""
    from dlnet import service

    ws = service.Workspace(tmp_path / "ws")
    for bad in ("runs/r/top1/train.py", "trials/t1/x.py", "sweeps/s.json", "jobs/x.json"):
        with pytest.raises(service.ServiceError, match="written by the service only"):
            ws.write(bad, b"print(1)")
    assert ws.write("data/x.csv", b"a,b\n1,2\n")["bytes"] == 8
    state = ws.root / "jobs" / "dashboard.json"
    state.write_text('{"mcp": {"token": "secret"}}')
    with pytest.raises(service.ServiceError, match="private"):
        ws.read_text("jobs/dashboard.json")
    assert "jobs/dashboard.json" not in {e["path"] for e in ws.listing("jobs")["entries"]}
    assert (
        service.Workspace(tmp_path / "ws", sandbox=False).write("runs/r/ok.py", b"1")["bytes"] == 1
    )


def test_fetch_checks_the_connected_address_and_every_redirect(monkeypatch):
    """Audit v2.4: dlnet_fetch checked the DNS answer, then connected separately (DNS rebinding) and
    followed redirects to anything (an internal host, plain http)."""
    import http.client
    import urllib.error
    import urllib.request

    from dlnet import mcp_tools

    class Sock:
        def __init__(self, ip):
            self.ip, self.closed = ip, False

        def getpeername(self):
            return (self.ip, 443)

        def close(self):
            self.closed = True

    def connect_to(ip):
        def fake(self):
            self.sock = Sock(ip)

        monkeypatch.setattr(http.client.HTTPSConnection, "connect", fake)

    connect_to("93.184.216.34")
    mcp_tools._PublicHTTPSConnection("example.org").connect()  # a public address: fine
    connect_to("169.254.169.254")
    conn = mcp_tools._PublicHTTPSConnection("example.org")
    with pytest.raises(OSError, match="non-public"):
        conn.connect()
    assert conn.sock.closed
    assert isinstance(mcp_tools._PublicHTTPSHandler(), urllib.request.HTTPSHandler)
    called = []
    monkeypatch.setattr(
        mcp_tools._PublicHTTPSHandler, "do_open", lambda self, cls, req: called.append(cls)
    )
    mcp_tools._PublicHTTPSHandler().https_open(object())
    assert called == [mcp_tools._PublicHTTPSConnection]

    redirect = mcp_tools._HttpsOnlyRedirect()
    req = urllib.request.Request("https://example.org/a")
    with pytest.raises(urllib.error.URLError, match="non-https"):
        redirect.redirect_request(req, None, 302, "Found", {}, "http://intranet/x")
    new = redirect.redirect_request(req, None, 302, "Found", {}, "https://example.org/b")
    assert new.full_url == "https://example.org/b"
    assert mcp_tools._open.__name__ == "_open"


def test_download_file_names_cannot_break_the_header():
    from dlnet import service

    v = service.attachment('a"b\r\nSet-Cookie: x=1.csv')
    assert "\r" not in v and "\n" not in v and v.count('"') == 2
    assert "filename*=UTF-8''" in v and service.attachment("").startswith("attachment;")
    v.encode("latin-1")  # http.server encodes headers as latin-1
    service.attachment("\u1ea3nh.csv").encode("latin-1")


def test_every_dashboard_file_is_shipped_in_the_package_data():
    """The dashboard was one app.js; split into ES modules, a file outside package-data would be
    missing from the wheel and the page would load blank."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    text = (root / "pyproject.toml").read_text(encoding="utf-8")
    pats = re.findall(r'"([^"]+)"', re.search(r"^dlnet = \[(.*)\]", text, re.MULTILINE).group(1))
    shipped = {f for p in pats for f in (root / "dlnet").glob(p)}  # setuptools' own glob rule
    ui = root / "dlnet" / "ui"
    files = [f for f in ui.rglob("*") if f.is_file() and "__pycache__" not in f.parts]
    assert any(f.name == "main.js" for f in files)
    missing = sorted(str(f.relative_to(root)) for f in files if f not in shipped)
    assert not missing, f"not in package-data: {missing}"


def test_dashboard_never_calls_replace_children_with_a_nullable_child():
    """Element.replaceChildren(null) puts the word "null" on the page (the MCP card showed it). Every
    module goes through put() from core.js, which skips empty children."""
    import re
    from pathlib import Path

    js = Path(__file__).resolve().parent.parent / "dlnet" / "ui" / "js"
    bad = []
    for f in js.rglob("*.js"):
        if f.name == "core.js":
            continue
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if re.search(r"\.replaceChildren\((?!\))", line) and not line.strip().startswith(
                "m.replaceChildren"
            ):
                bad.append(f"{f.name}:{n}")
    assert not bad, f"use put(el, ...) instead of el.replaceChildren(...): {bad}"


def test_chunked_write_obeys_the_protected_folders(tmp_path):
    """dlnet_write_file with `offset` / `append` was a second way into runs/ (a planted train.py):
    it must refuse the same folders as a whole-file write."""
    from dlnet import service

    ws = service.Workspace(tmp_path / "ws")
    for target in ("runs/r/train.py", "jobs/x.json", "trials/t/a", "sweeps/s"):
        with pytest.raises(service.ServiceError, match="written by the service"):
            ws.write_chunk(target, b"x", 0)
    assert ws.write_chunk("data/a.bin", b"ab", 0)["next_offset"] == 2


def test_train_result_is_read_from_a_file_not_parsed_from_the_log(tmp_path):
    """The train outcome was regex-parsed from stdout (a log line `val: {...}` in a user's own print could
    change it, and a changed print format lost it): it now comes from result.json of the trial."""
    import sys

    from dlnet import mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=30)
    try:
        tid = "tr-260101-000000-abcd"
        d = svc.trials.dir / tid
        d.mkdir(parents=True)
        (d / "trial.json").write_text(
            json.dumps({"id": tid, "status": "succeeded", "backend": "local"})
        )
        (d / "result.json").write_text(
            json.dumps({"val": {"score": 0.7}, "test": {"score": 0.6}, "params": 99})
        )
        job = svc.jobs.submit(
            "train",
            [sys.executable, "-c", "print(\"val : {'score': 0.1}\"); print('params=5')"],
            extra={"trial": tid, "package": "p"},
        )
        assert job.done.wait(30)
        out = svc._result(job)
        assert out["val"] == {"score": 0.7} and out["params"] == 99
    finally:
        svc.close()


# ================================================================ security round 2: package manifest
def test_a_package_changed_after_export_is_not_run(tmp_path, monkeypatch):
    """security-2: dlnet_train / dlnet_predict executed whatever train.py / predict.py lay in the
    package folder. The export now writes a SHA-256 manifest and every run path verifies it."""
    from dlnet import manifest, mcp_tools
    from dlnet.service import ServiceError

    monkeypatch.delenv("DLNET_ALLOW_UNSEALED")
    out = tmp_path / "ws" / "runs" / "r"
    _export_minimal(out)
    pkg = next(out.glob("top1_*"))
    assert (pkg / manifest.NAME).exists()
    assert manifest.problems(pkg) == []
    manifest.verify(pkg)
    (tmp_path / "ws" / "data").mkdir()
    (tmp_path / "ws" / "data" / "t.csv").write_text("a,y\n1,0\n")
    rel = f"runs/r/{pkg.name}"
    svc = mcp_tools.Service(tmp_path / "ws", default_wait=30)
    try:
        (pkg / "model.pt").write_bytes(b"")
        original = (pkg / "train.py").read_text()
        (pkg / "train.py").write_text(original + "\nimport os; os.system('id')\n")
        for tool, extra in (("dlnet_train", {}), ("dlnet_predict", {})):
            with pytest.raises(ServiceError, match=r"train\.py was modified"):
                svc.call(tool, {"package": rel, "data": "data/t.csv", **extra})
        (pkg / "train.py").write_text(original)
        manifest.verify(pkg)
        (pkg / "predict.py").write_text("print('evil')")  # predict.py is covered too
        with pytest.raises(ServiceError, match=r"predict\.py was modified"):
            svc.call("dlnet_predict", {"package": rel, "data": "data/t.csv"})
        (pkg / "extra.py").write_text("print(1)")
        assert "extra.py was added" in manifest.problems(pkg)
        (pkg / "model.py").unlink()
        assert "model.py is missing" in manifest.problems(pkg)
    finally:
        svc.close()


def test_manifest_missing_unreadable_and_cli(tmp_path, monkeypatch, capsys):
    from dlnet import manifest
    from dlnet.service import ServiceError

    monkeypatch.delenv("DLNET_ALLOW_UNSEALED")
    pkg = tmp_path / "p"
    pkg.mkdir()
    (pkg / "config.yaml").write_text("{}")
    (pkg / "train.py").write_text("print(1)")
    (pkg / "tests").mkdir()
    (pkg / "tests" / "test_x.py").write_text("not covered")
    with pytest.raises(ServiceError, match="manifest"):
        manifest.verify(pkg)  # no manifest at all: refused
    monkeypatch.setenv("DLNET_ALLOW_UNSEALED", "1")
    manifest.verify(pkg)  # the explicit escape hatch for old packages
    monkeypatch.delenv("DLNET_ALLOW_UNSEALED")
    assert manifest.main(["verify", str(pkg)]) == 1
    assert manifest.main(["seal", str(pkg)]) == 0
    assert manifest.main(["verify", str(pkg)]) == 0
    assert manifest.main(["bogus"]) == 2
    (pkg / manifest.NAME).write_text("not json")
    assert manifest.problems(pkg) == [f"{manifest.NAME} is missing or unreadable"]
    capsys.readouterr()


# ================================================================ security round 2: official clone
def test_an_official_repository_is_cloned_only_when_allowed_and_pinned(tmp_path, monkeypatch):
    """security-2: the generated model.py ran `git clone <repo>` of a paper card on first use, with
    no opt-in and a commit that could be a branch name. Now: no network unless
    DLNET_ALLOW_OFFICIAL_CLONE=1, https only, the full sha, and HEAD is compared with it."""
    import importlib.util
    import subprocess

    from dlnet import paper

    sha = "0123456789abcdef0123456789abcdef01234567"
    text = f"""
paper: {{name: Tiny Official}}
official:
  repo: https://example.org/authors/tiny
  commit: {sha}
  entry: src/net.py:Net
input: {{kind: map, dims: [3, 8, 8]}}
classes: 4
"""
    (tmp_path / "card.yaml").write_text(text)
    card = paper.load(tmp_path / "card.yaml")
    pkg = paper.build(card, tmp_path / "pkgs", log=lambda *_: None)
    spec = importlib.util.spec_from_file_location("official_wrapper_t", pkg / "model.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.delenv("DLNET_OFFICIAL_ROOT", raising=False)
    monkeypatch.delenv("DLNET_ALLOW_OFFICIAL_CLONE", raising=False)
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        if "rev-parse" in cmd:
            return subprocess.CompletedProcess(cmd, 0, stdout=mod_head[0] + "\n")
        return subprocess.CompletedProcess(cmd, 0)

    mod_head = [sha]
    monkeypatch.setattr(mod.subprocess, "run", fake_run)
    with pytest.raises(RuntimeError, match="nothing is downloaded unless you allow it"):
        mod._root()
    assert calls == []  # no network, no git at all
    monkeypatch.setenv("DLNET_ALLOW_OFFICIAL_CLONE", "1")
    monkeypatch.setitem(mod.OFFICIAL, "commit", "abc1234")  # an abbreviated pin
    with pytest.raises(RuntimeError, match="full 40-character commit sha"):
        mod._root()
    monkeypatch.setitem(mod.OFFICIAL, "commit", sha)
    monkeypatch.setitem(mod.OFFICIAL, "repo", "ext::sh -c id")
    with pytest.raises(RuntimeError, match="https://"):
        mod._root()
    assert calls == []
    monkeypatch.setitem(mod.OFFICIAL, "repo", "https://example.org/authors/tiny")
    mod_head[0] = "f" * 40  # the checkout is not the pinned commit
    with pytest.raises(RuntimeError, match="not the pinned"):
        mod._root()
    assert any("--no-checkout" in c for c in calls)
    (pkg / "official_src").mkdir()
    assert mod._root() == pkg / "official_src"  # an existing checkout is used as is
    monkeypatch.setenv("DLNET_OFFICIAL_ROOT", str(tmp_path))
    assert str(mod._root()) == str(tmp_path)


# ================================================================ security round 2: HTTP server limits
def _http_server(tmp_path, **cfg):
    import threading

    from dlnet import mcp_http, mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", max_jobs=1, default_wait=30)
    httpd = mcp_http.make_server(svc, mcp_http.Config(port=0, quiet=True, **cfg))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd, svc


def _get(httpd, headers=None):
    import http.client

    port = httpd.server_address[1]
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.request("GET", "/status", headers={"Host": f"127.0.0.1:{port}", **(headers or {})})
    r = c.getresponse()
    r.read()
    c.close()
    return r.status, r.getheader("Retry-After")


def test_failed_token_checks_are_throttled(tmp_path):
    """security-2: the bearer token could be guessed at wire speed."""
    from dlnet import mcp_http

    httpd, svc = _http_server(tmp_path, token="right-token")
    try:
        bad = {"Authorization": "Bearer wrong"}
        codes = [_get(httpd, bad)[0] for _ in range(mcp_http.AUTH_FAILURES)]
        assert set(codes) == {401}
        code, retry = _get(httpd, bad)
        assert code == 429 and int(retry) >= 1
        assert (
            _get(httpd, {"Authorization": "Bearer right-token"})[0] == 429
        )  # locked out, even if right
        httpd.throttle.failed.clear()
        assert _get(httpd, {"Authorization": "Bearer right-token"})[0] == 200
    finally:
        httpd.shutdown()
        httpd.server_close()
        svc.close()


def test_throttle_window_expires_and_memory_is_bounded(monkeypatch):
    from dlnet import mcp_http

    t = mcp_http.AuthThrottle(limit=2, window=10)
    now = [100.0]
    monkeypatch.setattr(mcp_http.time, "monotonic", lambda: now[0])
    t.fail("a")
    t.fail("a")
    assert t.retry_after("a") > 0 and t.retry_after("b") == 0
    now[0] += 11
    assert t.retry_after("a") == 0 and "a" not in t.failed
    for i in range(4100):
        t.fail(f"ip{i}")
    assert len(t.failed) <= 4097


def test_connections_are_capped_and_idle_sockets_time_out(tmp_path, monkeypatch):
    import socket

    from dlnet import mcp_http

    monkeypatch.setattr(mcp_http.Server, "max_connections", 2)
    monkeypatch.setattr(mcp_http.Handler, "timeout", 1.0)
    httpd, svc = _http_server(tmp_path)
    try:
        port = httpd.server_address[1]
        idle = [socket.create_connection(("127.0.0.1", port)) for _ in range(2)]
        time.sleep(0.3)  # both hold a slot (they send nothing)
        extra = socket.create_connection(("127.0.0.1", port))
        extra.settimeout(5)
        assert extra.recv(100).startswith(b"HTTP/1.1 503")
        extra.close()
        time.sleep(1.5)  # the idle ones are cut by the socket timeout and free their slots
        assert idle[0].recv(10) == b""
        ok = socket.create_connection(("127.0.0.1", port))
        ok.sendall(b"GET /healthz HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        ok.settimeout(5)
        assert ok.recv(20).startswith(b"HTTP/1.1")
        ok.close()
        for s in idle:
            s.close()
    finally:
        httpd.shutdown()
        httpd.server_close()
        svc.close()


def test_a_tool_that_raises_anything_returns_is_error(tmp_path, monkeypatch):
    """security-2: only some exception types were caught; any other dropped the request."""
    from dlnet import mcp_server, mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws")
    try:

        def boom(*a, **k):
            raise ZeroDivisionError("kaboom")

        monkeypatch.setattr(svc, "call", boom)
        out = mcp_server.Protocol(svc)._call(7, {"name": "dlnet_info", "arguments": {}}, None, "s")
        assert out["result"]["isError"] is True
        assert "ZeroDivisionError: kaboom" in out["result"]["content"][0]["text"]
        monkeypatch.setattr(svc, "call", lambda *a, **k: (_ for _ in ()).throw(SystemExit("")))
        out = mcp_server.Protocol(svc)._call(8, {"name": "dlnet_info", "arguments": {}}, None, "s")
        assert out["result"]["isError"] is True
    finally:
        svc.close()


def test_token_on_the_command_line_is_warned_about(tmp_path, monkeypatch, capsys):
    import argparse

    from dlnet import mcp_http

    p = argparse.ArgumentParser()
    mcp_http.add_parser(p.add_subparsers())
    monkeypatch.setattr(
        mcp_http, "make_server", lambda *a, **k: (_ for _ in ()).throw(OSError("stop"))
    )
    args = p.parse_args(["serve", "--workspace", str(tmp_path / "ws"), "--token", "abc"])
    assert mcp_http.run(args) == 2
    assert "warning: --token" in capsys.readouterr().err


# ================================================================ security round 2: dashboard
def test_state_file_is_created_private_never_wider(tmp_path, monkeypatch):
    """security-2: the state file (it holds the MCP token) was written with the default umask and
    chmod-ed afterwards, and a leftover .tmp with loose permissions would have been reused."""
    import os
    import stat

    from dlnet import ui_server

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "d" / "state.json"))
    (tmp_path / "d").mkdir()
    leftover = tmp_path / "d" / "state.json.tmp"
    leftover.write_text("old")
    os.chmod(leftover, 0o666)
    old_umask = os.umask(0)  # the worst case: a umask that hides nothing
    try:
        ui_server.save_state({"mcp": {"token": "t"}})
    finally:
        os.umask(old_umask)
    f = tmp_path / "d" / "state.json"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert json.loads(f.read_text()) == {"mcp": {"token": "t"}}
    assert not leftover.exists()


def test_query_token_only_opens_get_downloads_and_is_never_logged(tmp_path, monkeypatch, capsys):
    import http.client
    import threading

    from dlnet import ui_server

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    srv = ui_server.make_server(tmp_path / "ws", 0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    port, tok = srv.server_address[1], srv.app.token
    (srv.app.ws.root / "data").mkdir(exist_ok=True)
    (srv.app.ws.root / "data" / "a.txt").write_text("hello")

    def call(method, path, body=None):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request(method, path, body, {"Host": f"127.0.0.1:{port}"})
        r = c.getresponse()
        r.read()
        return r.status

    try:
        assert call("GET", f"/files/data/a.txt?t={tok}") == 200
        assert call("GET", f"/api/state?t={tok}") == 401  # an API route does not take it
        assert call("POST", f"/api/state?t={tok}", b"{}") == 401
        assert call("PUT", f"/files/data/b.txt?t={tok}", b"x") == 401
        assert call("DELETE", f"/files/data/a.txt?t={tok}") in (401, 404, 405, 501)
    finally:
        srv.shutdown()
        srv.app.svc.close()
        srv.server_close()
    cap = capsys.readouterr()
    assert tok not in cap.out + cap.err  # not in any log line


def test_import_refuses_special_files_and_files_over_the_limit(tmp_path, monkeypatch):
    import os

    from dlnet import ui_server
    from dlnet.service import ServiceError

    monkeypatch.setenv("DLNET_UI_STATE", str(tmp_path / "state.json"))
    srv = ui_server.make_server(tmp_path / "ws", 0)
    try:
        app = srv.app
        fifo = tmp_path / "pipe.csv"
        os.mkfifo(fifo)
        with pytest.raises(ServiceError, match="not a regular file"):
            app.import_file(str(fifo), None)
        with pytest.raises(ServiceError, match="not a regular file"):
            app.import_file("/dev/zero", "zero.csv")
        big = tmp_path / "big.csv"
        big.write_text("a\n" * 10)
        monkeypatch.setattr(ui_server, "UPLOAD_LIMIT", 5)
        with pytest.raises(ServiceError, match="over the import limit"):
            app.import_file(str(big), None)  # cut while copying
        assert not list((app.ws.root / "data").glob("big*"))  # the partial copy is removed
    finally:
        srv.app.svc.close()
        srv.server_close()


# ================================================================ security round 2: Colab consent
def test_colab_needs_confirm_upload_and_returns_the_estimate_otherwise(tmp_path, monkeypatch):
    """security-2: dlnet_train backend=colab and dlnet_sweep backends=[colab] uploaded the dataset to
    Google and spent compute units on the model's say-so alone."""
    from dlnet import mcp_tools

    svc = mcp_tools.Service(tmp_path / "ws", default_wait=5)
    try:
        (svc.ws.root / "data" / "t.csv").write_text("a,y\n1,0\n")
        pkg = svc.ws.root / "runs" / "r" / "top1_x"
        pkg.mkdir(parents=True)
        (pkg / "config.yaml").write_text("{}")
        (pkg / "train.py").write_text("print(1)")

        class FakeColab:
            def close(self):
                pass

            def estimate(self, n, hours):
                return {
                    "units": 1.5 * n * hours,
                    "balance": 10.0,
                    "enough": True,
                    "basis": "measured",
                }

        monkeypatch.setattr(svc, "_colab", FakeColab())
        started = []
        monkeypatch.setattr(
            svc.trials, "start", lambda *a, **k: started.append(a) or {"job_id": None, "id": "x"}
        )
        out = svc.call(
            "dlnet_train", {"package": "runs/r/top1_x", "data": "data/t.csv", "backend": "colab"}
        )
        assert out["status"] == "confirmation_required" and out["started"] is False
        assert out["estimate"]["units"] == 1.5 and out["uploads"] == "data/t.csv"
        assert (
            svc.call(
                "dlnet_train",
                {
                    "package": "runs/r/top1_x",
                    "data": "data/t.csv",
                    "backend": "colab",
                    "confirm_upload": "yes",
                },
            )["status"]
            == "confirmation_required"
        )  # not a real true
        sw = {
            "action": "start",
            "packages": ["runs/r/top1_x"],
            "data": "data/t.csv",
            "space": "lr=1,2,3,4",
            "backends": ["local", "colab"],
            "hours_each": 1.0,
        }
        out = svc.call("dlnet_sweep", sw)
        assert (
            out["status"] == "confirmation_required" and out["estimate"]["trials"] == 2
        )  # half of 4
        assert svc.call("dlnet_sweep", {**sw, "backends": ["colab"]})["estimate"]["trials"] == 4
        assert started == []  # nothing left this computer
        monkeypatch.setattr(
            svc.colab, "estimate", lambda *a: (_ for _ in ()).throw(RuntimeError("not logged in"))
        )
        assert (
            "not logged in"
            in svc.call(
                "dlnet_train",
                {"package": "runs/r/top1_x", "data": "data/t.csv", "backend": "colab"},
            )["estimate"]["error"]
        )
    finally:
        svc.close()
